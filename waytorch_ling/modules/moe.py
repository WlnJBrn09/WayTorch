"""Drop-in Hopper Grouped MoE + Grouped LoRA module matching BailingMoeV3SparseMoeBlock."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..context import WayTorchConfig
from ..debug import debug_mark
from ..kernels.lora_linear import ExtractedLinearLoRA, cast_lora, extract_linear_and_lora
from ..kernels.moe_grouped_lora import grouped_moe_lora_forward
from ..kernels.router import WayTorchBailingGate
from .mlp import WayTorchDenseMLP

_SHARED_EXPERT_STREAMS: Dict[int, torch.cuda.Stream] = {}


def _get_shared_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _SHARED_EXPERT_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _SHARED_EXPERT_STREAMS[idx] = stream
    return stream


class WayTorchSparseMoeBlock(nn.Module):
    """Drop-in replacement for `BailingMoeV3SparseMoeBlock`.

    Packs all 128 routed experts' frozen base weights and trainable LoRA A/B weights
    into 3D tensors for Hopper `torch._grouped_mm` execution, while preserving:
      - Exact FP32 `BailingMoeV3Gate` group-limited top-8 routing & router gradients
      - Exact mathematical equivalence to the 128-expert loop + PEFT LoRA
      - Exact PEFT adapter state_dict export (`experts.{i}.{gate,up,down}_proj.lora_{A,B}`)
      - Zero dependence on layer index or outer forward pass structure
    """

    def __init__(
        self,
        config,
        gate: nn.Module,
        shared_experts: Optional[WayTorchDenseMLP],
        W_gate_up: nn.Parameter,
        W_down: nn.Parameter,
        A_gate_up: Optional[nn.Parameter],
        B_gate: Optional[nn.Parameter],
        B_up: Optional[nn.Parameter],
        A_down: Optional[nn.Parameter],
        B_down: Optional[nn.Parameter],
        scale_gate: float,
        scale_up: float,
        scale_down: float,
        adapter_name: str,
        wt_config: WayTorchConfig,
        dropout_gate: float = 0.0,
        dropout_up: float = 0.0,
        dropout_down: float = 0.0,
    ):
        super().__init__()
        self.config = config
        self.wt_config = wt_config
        self.num_experts_per_tok = config.num_experts_per_tok
        self.num_experts = W_gate_up.shape[0]
        self.gate = gate
        self.shared_experts = shared_experts

        self.W_gate_up = W_gate_up
        self.W_down = W_down
        self.A_gate_up = A_gate_up
        self.B_gate = B_gate
        self.B_up = B_up
        self.A_down = A_down
        self.B_down = B_down

        self.scale_gate = float(scale_gate)
        self.scale_up = float(scale_up)
        self.scale_down = float(scale_down)
        self.dropout_gate = float(dropout_gate)
        self.dropout_up = float(dropout_up)
        self.dropout_down = float(dropout_down)
        self.adapter_name = adapter_name

    @classmethod
    def from_bailing_moe(
        cls,
        orig: nn.Module,
        wt_config: Optional[WayTorchConfig] = None,
    ) -> "WayTorchSparseMoeBlock":
        wt_config = wt_config or WayTorchConfig()
        experts: nn.ModuleList = orig.experts
        num_experts = len(experts)

        gate_exts: List[ExtractedLinearLoRA] = []
        up_exts: List[ExtractedLinearLoRA] = []
        down_exts: List[ExtractedLinearLoRA] = []

        for exp in experts:
            gate_exts.append(extract_linear_and_lora(exp.gate_proj))
            up_exts.append(extract_linear_and_lora(exp.up_proj))
            down_exts.append(extract_linear_and_lora(exp.down_proj))

        any_gu_base_grad = any(e.base_requires_grad for e in gate_exts) or any(e.base_requires_grad for e in up_exts)
        any_down_base_grad = any(e.base_requires_grad for e in down_exts)

        # Pack base weights: W_gate_up [E, 2*I, H], W_down [E, H, I]
        w_gu = torch.stack(
            [torch.cat([g.weight.detach(), u.weight.detach()], dim=0) for g, u in zip(gate_exts, up_exts)],
            dim=0,
        ).contiguous()
        w_down = torch.stack([d.weight.detach() for d in down_exts], dim=0).contiguous()

        W_gate_up = nn.Parameter(w_gu, requires_grad=any_gu_base_grad)
        W_down = nn.Parameter(w_down, requires_grad=any_down_base_grad)

        # Pack LoRA weights if present on routed experts
        has_gu_lora = all(g.lora_A is not None and u.lora_A is not None for g, u in zip(gate_exts, up_exts))
        has_down_lora = all(d.lora_A is not None for d in down_exts)

        adapter_name = gate_exts[0].adapter_name
        scale_gate = gate_exts[0].scaling
        scale_up = up_exts[0].scaling
        scale_down = down_exts[0].scaling
        dropout_gate = gate_exts[0].dropout_p if has_gu_lora else 0.0
        dropout_up = up_exts[0].dropout_p if has_gu_lora else 0.0
        dropout_down = down_exts[0].dropout_p if has_down_lora else 0.0

        if has_gu_lora:
            if any(g.dropout_p != dropout_gate for g in gate_exts) or any(u.dropout_p != dropout_up for u in up_exts):
                raise ValueError("All routed experts must share the same lora_dropout per projection.")
        if has_down_lora and any(d.dropout_p != dropout_down for d in down_exts):
            raise ValueError("All routed experts must share the same lora_dropout per projection.")

        if has_gu_lora:
            a_gu = torch.stack(
                [torch.cat([g.lora_A.detach(), u.lora_A.detach()], dim=0) for g, u in zip(gate_exts, up_exts)],
                dim=0,
            ).contiguous()
            b_g = torch.stack([g.lora_B.detach() for g in gate_exts], dim=0).contiguous()
            b_u = torch.stack([u.lora_B.detach() for u in up_exts], dim=0).contiguous()
            A_gate_up: Optional[nn.Parameter] = nn.Parameter(a_gu, requires_grad=True)
            B_gate: Optional[nn.Parameter] = nn.Parameter(b_g, requires_grad=True)
            B_up: Optional[nn.Parameter] = nn.Parameter(b_u, requires_grad=True)
        else:
            A_gate_up = None
            B_gate = None
            B_up = None

        if has_down_lora:
            a_d = torch.stack([d.lora_A.detach() for d in down_exts], dim=0).contiguous()
            b_d = torch.stack([d.lora_B.detach() for d in down_exts], dim=0).contiguous()
            A_down: Optional[nn.Parameter] = nn.Parameter(a_d, requires_grad=True)
            B_down: Optional[nn.Parameter] = nn.Parameter(b_d, requires_grad=True)
        else:
            A_down = None
            B_down = None

        shared = None
        if hasattr(orig, "shared_experts") and orig.shared_experts is not None:
            shared = (
                orig.shared_experts
                if isinstance(orig.shared_experts, WayTorchDenseMLP)
                else WayTorchDenseMLP.from_bailing_mlp(orig.shared_experts)
            )

        gate_mod = orig.gate if isinstance(orig.gate, WayTorchBailingGate) else WayTorchBailingGate(orig.gate)

        return cls(
            config=orig.config,
            gate=gate_mod,
            shared_experts=shared,
            W_gate_up=W_gate_up,
            W_down=W_down,
            A_gate_up=A_gate_up,
            B_gate=B_gate,
            B_up=B_up,
            A_down=A_down,
            B_down=B_down,
            scale_gate=scale_gate,
            scale_up=scale_up,
            scale_down=scale_down,
            adapter_name=adapter_name,
            wt_config=wt_config,
            dropout_gate=dropout_gate,
            dropout_up=dropout_up,
            dropout_down=dropout_down,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        debug_label: str = "MoE",
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, h = hidden_states.shape
        x_2d = hidden_states.reshape(-1, h)
        res_2d = residual.reshape(-1, h) if residual is not None else None

        use_overlap = (
            self.shared_experts is not None
            and self.wt_config.overlap_shared_expert
            and x_2d.is_cuda
        )

        if use_overlap:
            main_stream = torch.cuda.current_stream(x_2d.device)
            side_stream = _get_shared_stream(x_2d.device)
            side_stream.wait_stream(main_stream)
            with torch.cuda.stream(side_stream):
                x_2d.record_stream(side_stream)
                shared_out = self.shared_experts(x_2d)
            topk_idx, topk_weight, router_logits = self.gate(hidden_states)
            main_stream.wait_stream(side_stream)
            shared_out.record_stream(main_stream)
        else:
            topk_idx, topk_weight, router_logits = self.gate(hidden_states)
            shared_out = self.shared_experts(x_2d) if self.shared_experts is not None else None

        shared_out = debug_mark(shared_out, f"{debug_label} shared expert output")
        topk_weight = debug_mark(topk_weight, f"{debug_label} router top-k weights")

        y_2d = grouped_moe_lora_forward(
            x=x_2d,
            topk_idx=topk_idx,
            topk_weight=topk_weight,
            shared_out=shared_out,
            W_gate_up=self.W_gate_up,
            W_down=self.W_down,
            A_gate_up=cast_lora(self.A_gate_up, x_2d.dtype),
            B_gate=cast_lora(self.B_gate, x_2d.dtype),
            B_up=cast_lora(self.B_up, x_2d.dtype),
            A_down=cast_lora(self.A_down, x_2d.dtype),
            B_down=cast_lora(self.B_down, x_2d.dtype),
            scale_gate=self.scale_gate,
            scale_up=self.scale_up,
            scale_down=self.scale_down,
            dropout_gate=self.dropout_gate,
            dropout_up=self.dropout_up,
            dropout_down=self.dropout_down,
            training=self.training,
            use_grouped_mm=self.wt_config.use_grouped_mm,
            use_fused_epilogue=self.wt_config.use_fused_moe_lora_epilogue,
            use_triton_skinny=self.wt_config.use_triton_skinny_grouped_mm,
            recompute_down_for_router_grad=self.wt_config.recompute_moe_down_for_router_grad,
            residual=res_2d,
            debug_label=debug_label,
        )

        y = y_2d.view(bsz, seq_len, h)
        return y, (router_logits.view(bsz, seq_len, -1), topk_idx.view(bsz, seq_len, -1))

    def export_peft_weights(self, prefix: str) -> Dict[str, torch.Tensor]:
        """Unpack 3D grouped LoRA parameters back to exact standard per-expert PEFT keys."""
        out: Dict[str, torch.Tensor] = {}
        adapter = self.adapter_name

        if self.A_gate_up is not None and self.B_gate is not None and self.B_up is not None:
            r_gu = self.B_gate.shape[2]
            A_gu = self.A_gate_up.detach()
            B_g = self.B_gate.detach()
            B_u = self.B_up.detach()
            for i in range(self.num_experts):
                base = f"{prefix}.experts.{i}" if prefix else f"experts.{i}"
                out[f"{base}.gate_proj.lora_A.{adapter}.weight"] = A_gu[i, :r_gu].contiguous()
                out[f"{base}.gate_proj.lora_B.{adapter}.weight"] = B_g[i].contiguous()
                out[f"{base}.up_proj.lora_A.{adapter}.weight"] = A_gu[i, r_gu:].contiguous()
                out[f"{base}.up_proj.lora_B.{adapter}.weight"] = B_u[i].contiguous()

        if self.A_down is not None and self.B_down is not None:
            A_d = self.A_down.detach()
            B_d = self.B_down.detach()
            for i in range(self.num_experts):
                base = f"{prefix}.experts.{i}" if prefix else f"experts.{i}"
                out[f"{base}.down_proj.lora_A.{adapter}.weight"] = A_d[i].contiguous()
                out[f"{base}.down_proj.lora_B.{adapter}.weight"] = B_d[i].contiguous()

        if self.shared_experts is not None:
            sh_prefix = f"{prefix}.shared_experts" if prefix else "shared_experts"
            out.update(self.shared_experts.export_peft_weights(sh_prefix))

        return out

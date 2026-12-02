"""Drop-in Hopper/Triton Kimi Delta Attention (KDA) matching BailingMoeV3KimiDeltaAttention.

Key optimizations (100% mathematically equivalent):
  1. Fuses all 6 input projections (`q_proj, k_proj, v_proj, f_proj, g_proj, b_proj`) into
     ONE Hopper WGMMA base GEMM (`1536 -> 10256`) + ONE packed LoRA A GEMM + batched BMM
     for the 5 equal-width 2048 projections.
  2. Fuses `q_conv1d`, `k_conv1d`, `v_conv1d` into ONE 6144-channel Triton causal depthwise
     ShortConv1d + SiLU kernel with strict `cu_seqlens` sequence-boundary isolation.
  3. Fixes stock line 872 (`output_final_state=True` -> `output_final_state=use_cache`),
     avoiding wasted recurrent-state HBM writes during training.
  4. Reads `cu_seqlens` automatically from `PackedSequenceContext` (or kwargs), making
     packed-sequence training work regardless of outer layer-addition experiments.
"""

from __future__ import annotations

import inspect
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..context import WayTorchConfig, get_packed_state
from ..debug import debug_mark
from ..kernels.conv1d import fused_varlen_qkv_split_short_conv1d_silu
from ..kernels.kda_prep import fused_kda_unpack_fgb
from ..kernels.lora_linear import FastLoRALinear, FusedMultiLoRALinear

try:
    from fla.ops.kda import chunk_kda, fused_recurrent_kda

    HAS_FLA = True
    _CHUNK_KDA_HAS_DISABLE_RECOMPUTE = "disable_recompute" in inspect.signature(chunk_kda).parameters
except ImportError:
    HAS_FLA = False
    _CHUNK_KDA_HAS_DISABLE_RECOMPUTE = False


class WayTorchKimiDeltaAttention(nn.Module):
    """Drop-in replacement for `BailingMoeV3KimiDeltaAttention`."""

    def __init__(
        self,
        orig: nn.Module,
        wt_config: Optional[WayTorchConfig] = None,
    ):
        super().__init__()
        self.wt_config = wt_config or WayTorchConfig()
        self.config = orig.config
        self.mode = orig.mode
        self.hidden_size = orig.hidden_size
        self.conv_size = orig.conv_size
        self.head_dim = orig.head_dim
        self.num_heads = orig.num_heads
        self.head_k_dim = orig.head_k_dim
        self.num_k_heads = orig.num_k_heads
        self.no_kda_lora = orig.no_kda_lora
        self.safe_gate = orig.safe_gate
        self.lower_bound = orig.lower_bound
        self.layer_idx = orig.layer_idx

        self.projection_k_size = self.head_k_dim * self.num_k_heads
        self.projection_size = self.head_dim * self.num_heads

        # Fuse all input projections sharing `hidden_states` into one multi-LoRA GEMM
        if self.no_kda_lora:
            # Order places the 5 equal-width 2048 projections contiguously for single batched BMM:
            # [q (2048), k (2048), v (2048), f (2048), g (2048), b (16)]
            self.in_proj = FusedMultiLoRALinear.from_modules(
                [
                    ("q_proj", orig.q_proj),
                    ("k_proj", orig.k_proj),
                    ("v_proj", orig.v_proj),
                    ("f_proj", orig.f_proj),
                    ("g_proj", orig.g_proj),
                    ("b_proj", orig.b_proj),
                ],
                use_fused_multi_lora_b=self.wt_config.use_fused_multi_lora_b,
            )
            self.f_b_proj = None
            self.g_b_proj = None
        else:
            # no_kda_lora=False variant: fuse [q, k, v, f_a, g_a, b] and keep f_b, g_b as FastLoRALinear
            self.in_proj = FusedMultiLoRALinear.from_modules(
                [
                    ("q_proj", orig.q_proj),
                    ("k_proj", orig.k_proj),
                    ("v_proj", orig.v_proj),
                    ("f_a_proj", orig.f_a_proj),
                    ("g_a_proj", orig.g_a_proj),
                    ("b_proj", orig.b_proj),
                ]
            )
            self.f_b_proj = FastLoRALinear.from_module(orig.f_b_proj)
            self.g_b_proj = FastLoRALinear.from_module(orig.g_b_proj)

        # Keep original ShortConvolution modules for use_cache=True inference,
        # and pack frozen [q, k, v] conv weights into [6144, K] for 1-kernel training!
        self.q_conv1d = orig.q_conv1d
        self.k_conv1d = orig.k_conv1d
        self.v_conv1d = orig.v_conv1d

        conv_requires_grad = (
            orig.q_conv1d.weight.requires_grad
            or orig.k_conv1d.weight.requires_grad
            or orig.v_conv1d.weight.requires_grad
        )
        w_qkv_conv = torch.cat(
            [
                orig.q_conv1d.weight.detach().reshape(self.projection_k_size, self.conv_size),
                orig.k_conv1d.weight.detach().reshape(self.projection_k_size, self.conv_size),
                orig.v_conv1d.weight.detach().reshape(self.projection_size, self.conv_size),
            ],
            dim=0,
        ).contiguous()
        self.register_buffer("qkv_conv_weight", w_qkv_conv, persistent=False)
        self._conv_frozen = not conv_requires_grad

        has_conv_bias = (
            orig.q_conv1d.bias is not None
            or orig.k_conv1d.bias is not None
            or orig.v_conv1d.bias is not None
        )
        if has_conv_bias:
            b_q = orig.q_conv1d.bias.detach() if orig.q_conv1d.bias is not None else torch.zeros(self.projection_k_size, device=w_qkv_conv.device, dtype=w_qkv_conv.dtype)
            b_k = orig.k_conv1d.bias.detach() if orig.k_conv1d.bias is not None else torch.zeros(self.projection_k_size, device=w_qkv_conv.device, dtype=w_qkv_conv.dtype)
            b_v = orig.v_conv1d.bias.detach() if orig.v_conv1d.bias is not None else torch.zeros(self.projection_size, device=w_qkv_conv.device, dtype=w_qkv_conv.dtype)
            self.register_buffer("qkv_conv_bias", torch.cat([b_q, b_k, b_v], dim=0).contiguous(), persistent=False)
        else:
            self.qkv_conv_bias = None

        self.A_log = orig.A_log
        self.dt_bias = orig.dt_bias
        self.o_norm = orig.o_norm
        self.o_proj = FastLoRALinear.from_module(orig.o_proj)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value=None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], object]:
        use_cache = past_key_value is not None
        batch_size, q_len, _ = hidden_states.shape

        packed = get_packed_state()
        cu_seqlens = kwargs.get("cu_seqlens")
        max_seqlen = kwargs.get("max_seqlen")
        if cu_seqlens is None and packed is not None:
            cu_seqlens = packed.cu_seqlens
            max_seqlen = packed.max_seqlen

        # 1) Single fused Hopper GEMM + packed LoRA for all 6 input projections
        dbg = f"layer {self.layer_idx} KDA"
        fused = debug_mark(self.in_proj(hidden_states), f"{dbg} fused input projection output")  # [B, T, 10256]

        pk = self.projection_k_size
        ps = self.projection_size
        qkv_size = pk + pk + ps

        # One split instead of separate slices: backward then assembles d_fused with a single cat rather than
        # a zero-filled full-width buffer per slice plus an add.
        if self.no_kda_lora:
            qkv_raw, tail = fused.split([qkv_size, fused.shape[-1] - qkv_size], dim=-1)
            # Single fused Triton kernel unpacks strided [f, g_gate, b] -> contiguous f, g_gate & FP32 sigmoid(b)!
            tail_2d = tail.reshape(batch_size * q_len, 2 * ps + self.num_heads)
            f_2d, g_gate_2d, beta_2d = fused_kda_unpack_fgb(tail_2d, ps, self.num_heads)
            f_raw = f_2d.view(batch_size, q_len, ps)
            g_gate_raw = g_gate_2d.view(batch_size, q_len, ps)
            beta = beta_2d.view(batch_size, q_len, self.num_heads)
        else:
            b_size = fused.shape[-1] - qkv_size - 2 * self.head_dim
            qkv_raw, f_a, g_a, b_raw = fused.split([qkv_size, self.head_dim, self.head_dim, b_size], dim=-1)
            f_raw = self.f_b_proj(f_a)
            g_gate_raw = self.g_b_proj(g_a)
            beta = b_raw.float().sigmoid()

        # 2) Causal ShortConv1d + SiLU on q, k, v
        conv_state_q, conv_state_k, conv_state_v = None, None, None
        recurrent_state = None
        if use_cache and hasattr(past_key_value, "layers"):
            from transformers import DynamicLayer

            while len(past_key_value.layers) <= self.layer_idx:
                past_key_value.layers.append(DynamicLayer())
            if past_key_value.layers[self.layer_idx].keys is not None:
                recurrent_state = past_key_value.layers[self.layer_idx].keys.to(hidden_states.device).contiguous()
            if past_key_value.layers[self.layer_idx].values is not None:
                conv_state_q, conv_state_k, conv_state_v = past_key_value.layers[self.layer_idx].values

        if (
            not use_cache
            and self.wt_config.fuse_kda_short_conv
            and self._conv_frozen
            and self.conv_size == 4
            and pk == ps
            and (batch_size == 1 or cu_seqlens is None)
        ):
            if batch_size == 1:
                # Zero-copy strided read from fused [1, T, 10256] -> 3 contiguous [T, 2048] tensors
                # Eliminates ALL hidden @input_guard .contiguous() copies inside fla chunk_kda!
                q_2d, k_2d, v_2d = fused_varlen_qkv_split_short_conv1d_silu(
                    qkv_raw.squeeze(0),
                    self.qkv_conv_weight,
                    self.qkv_conv_bias,
                    c_part=pk,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                )
                q, k, v = q_2d.unsqueeze(0), k_2d.unsqueeze(0), v_2d.unsqueeze(0)
            else:
                cu_uniform = torch.arange(
                    0, (batch_size + 1) * q_len, q_len, device=hidden_states.device, dtype=torch.int32
                )
                q_2d, k_2d, v_2d = fused_varlen_qkv_split_short_conv1d_silu(
                    qkv_raw.reshape(batch_size * q_len, qkv_size),
                    self.qkv_conv_weight,
                    self.qkv_conv_bias,
                    c_part=pk,
                    cu_seqlens=cu_uniform,
                    max_seqlen=q_len,
                )
                q = q_2d.view(batch_size, q_len, pk)
                k = k_2d.view(batch_size, q_len, pk)
                v = v_2d.view(batch_size, q_len, ps)
        else:
            q_in, k_in, v_in = qkv_raw.split([pk, pk, ps], dim=-1)
            q, conv_state_q = self.q_conv1d(
                x=q_in, cache=conv_state_q, output_final_state=use_cache, cu_seqlens=cu_seqlens
            )
            k, conv_state_k = self.k_conv1d(
                x=k_in, cache=conv_state_k, output_final_state=use_cache, cu_seqlens=cu_seqlens
            )
            v, conv_state_v = self.v_conv1d(
                x=v_in, cache=conv_state_v, output_final_state=use_cache, cu_seqlens=cu_seqlens
            )

        q = debug_mark(q, f"{dbg} short-conv q output (backward: after chunk_kda bwd)")

        # 3) KDA chunkwise Triton kernel (fla-core) with already-contiguous inputs
        q = q.view(batch_size, q_len, self.num_k_heads, self.head_k_dim)
        k = k.view(batch_size, q_len, self.num_k_heads, self.head_k_dim)
        v = v.view(batch_size, q_len, self.num_heads, self.head_dim)
        g = f_raw.view(batch_size, q_len, self.num_heads, self.head_dim)

        mode = "fused_recurrent" if (not self.training and q_len <= 64) else self.mode
        if not HAS_FLA:
            raise ImportError("fla-core is required for Kimi Delta Attention (`pip install -U fla-core`).")

        if mode == "chunk":
            extra = {}
            if self.wt_config.kda_disable_recompute and _CHUNK_KDA_HAS_DISABLE_RECOMPUTE:
                extra["disable_recompute"] = True
            o, recurrent_state = chunk_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=use_cache,  # Fixed: don't materialize final state in training!
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                safe_gate=self.safe_gate,
                lower_bound=self.lower_bound,
                cu_seqlens=cu_seqlens,
                **extra,
            )
        else:
            o, recurrent_state = fused_recurrent_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                lower_bound=self.lower_bound,
                cu_seqlens=cu_seqlens,
            )

        if use_cache and hasattr(past_key_value, "layers"):
            past_key_value.layers[self.layer_idx].keys = recurrent_state
            past_key_value.layers[self.layer_idx].values = (conv_state_q, conv_state_k, conv_state_v)

        o = debug_mark(o, f"{dbg} chunk_kda output (backward: before chunk_kda bwd)")

        # 4) FusedRMSNormGated + FastLoRALinear output projection (g_gate_raw is already contiguous!)
        g_gate = g_gate_raw.view(batch_size, q_len, self.num_heads, self.head_dim)
        o = self.o_norm(o, g_gate)
        o = debug_mark(o, f"{dbg} gated RMSNorm output (backward: before o_norm bwd)")
        o = o.reshape(batch_size, q_len, self.projection_size)
        o = self.o_proj(o)
        return o, None, past_key_value

    def export_peft_weights(self, prefix: str) -> Dict[str, torch.Tensor]:
        out = self.in_proj.export_peft_weights(prefix)
        if self.f_b_proj is not None:
            out.update(self.f_b_proj.export_peft_weights(f"{prefix}.f_b_proj" if prefix else "f_b_proj"))
        if self.g_b_proj is not None:
            out.update(self.g_b_proj.export_peft_weights(f"{prefix}.g_b_proj" if prefix else "g_b_proj"))
        out.update(self.o_proj.export_peft_weights(f"{prefix}.o_proj" if prefix else "o_proj"))
        return out

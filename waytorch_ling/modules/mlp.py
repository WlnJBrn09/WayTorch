"""Drop-in fused Dense / Shared-Expert MLP matching BailingMoeV3MLP exactly."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..kernels.lora_linear import FastLoRALinear, FusedMultiLoRALinear
from ..kernels.swiglu import fused_swiglu


class WayTorchDenseMLP(nn.Module):
    """Replaces BailingMoeV3MLP (layer-0 dense MLP and all 23 MoE shared_experts).

    Fuses `gate_proj` + `up_proj` into one Hopper GEMM + batched LoRA, applies
    recomputing Triton SwiGLU, and executes `down_proj` with `FastLoRALinear`.
    """

    def __init__(
        self,
        gate_up_proj: FusedMultiLoRALinear,
        down_proj: FastLoRALinear,
        hidden_size: int,
        intermediate_size: int,
    ):
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

    @classmethod
    def from_bailing_mlp(cls, orig: nn.Module) -> "WayTorchDenseMLP":
        gate_up = FusedMultiLoRALinear.from_modules(
            [("gate_proj", orig.gate_proj), ("up_proj", orig.up_proj)]
        )
        down = FastLoRALinear.from_module(orig.down_proj)
        return cls(
            gate_up_proj=gate_up,
            down_proj=down,
            hidden_size=orig.hidden_size,
            intermediate_size=orig.intermediate_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up_proj(x)
        h = fused_swiglu(gu)
        return self.down_proj(h)

    def export_peft_weights(self, prefix: str) -> Dict[str, torch.Tensor]:
        out = self.gate_up_proj.export_peft_weights(prefix)
        down_prefix = f"{prefix}.down_proj" if prefix else "down_proj"
        out.update(self.down_proj.export_peft_weights(down_prefix))
        return out

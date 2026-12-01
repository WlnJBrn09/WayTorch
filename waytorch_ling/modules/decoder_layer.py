"""1-to-1 drop-in DecoderLayer fusing Residual-Add + RMSNorm without any pass dependence.

Replaces individual `BailingMoeV3DecoderLayer` instances while making ZERO assumptions
about total layer count, layer indices, or outer forward passes—experiments that
dynamically append, insert, wrap, or reorder layers continue working identically.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..context import WayTorchConfig
from ..debug import debug_mark
from ..kernels.rmsnorm import WayTorchRMSNorm, fused_add_rmsnorm
from .kda import WayTorchKimiDeltaAttention
from .mla import WayTorchMultiLatentAttention
from .mlp import WayTorchDenseMLP
from .moe import WayTorchSparseMoeBlock


class WayTorchDecoderLayer(nn.Module):
    """Drop-in replacement for `BailingMoeV3DecoderLayer` with fused Add-RMSNorm."""

    def __init__(
        self,
        orig: nn.Module,
        wt_config: Optional[WayTorchConfig] = None,
    ):
        super().__init__()
        self.wt_config = wt_config or WayTorchConfig()
        self.hidden_size = orig.hidden_size
        self.layer_idx = orig.layer_idx
        self.attention_layer_type = orig.attention_layer_type

        if isinstance(orig.attention, (WayTorchMultiLatentAttention, WayTorchKimiDeltaAttention)):
            self.attention = orig.attention
        elif self.attention_layer_type == "attention":
            self.attention = WayTorchMultiLatentAttention(orig.attention, self.wt_config)
        else:
            self.attention = WayTorchKimiDeltaAttention(orig.attention, self.wt_config)

        if isinstance(orig.mlp, (WayTorchSparseMoeBlock, WayTorchDenseMLP)):
            self.mlp = orig.mlp
        elif hasattr(orig.mlp, "experts"):
            self.mlp = WayTorchSparseMoeBlock.from_bailing_moe(orig.mlp, self.wt_config)
        else:
            self.mlp = WayTorchDenseMLP.from_bailing_mlp(orig.mlp)

        self.input_layernorm = (
            orig.input_layernorm
            if isinstance(orig.input_layernorm, WayTorchRMSNorm)
            else WayTorchRMSNorm.from_bailing_rmsnorm(orig.input_layernorm)
        )
        self.post_attention_layernorm = (
            orig.post_attention_layernorm
            if isinstance(orig.post_attention_layernorm, WayTorchRMSNorm)
            else WayTorchRMSNorm.from_bailing_rmsnorm(orig.post_attention_layernorm)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value=None,
        cache_position: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = False,
        output_router_logits: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ):
        dbg = f"layer {self.layer_idx}"
        hidden_states = debug_mark(hidden_states, f"{dbg} input")
        residual = hidden_states
        normed_attn_in = self.input_layernorm(hidden_states)

        if self.attention_layer_type == "attention":
            attn_out, self_attn_weights, present_key_value = self.attention(
                hidden_states=normed_attn_in,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_value,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        else:
            # Skip allocating dummy [B, S] int32 mask (stock line 1080) since KDA reads PackedSequenceContext
            attn_out, self_attn_weights, present_key_value = self.attention(
                hidden_states=normed_attn_in,
                attention_mask=None,
                past_key_value=past_key_value,
                position_ids=position_ids,
                use_cache=use_cache,
                output_attentions=output_attentions,
                **kwargs,
            )

        attn_kind = "MLA" if self.attention_layer_type == "attention" else "KDA"
        attn_out = debug_mark(attn_out, f"{dbg} {attn_kind} attention output")

        # Fused Residual-Add + Post-Attention RMSNorm in ONE HBM pass (forward & backward!)
        normed_mlp_in, residual = fused_add_rmsnorm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.variance_epsilon,
        )

        # Fuse `residual + mlp_out` directly inside MoE unpermute kernel (saves 13.8 GB/step HBM3!)
        if isinstance(self.mlp, WayTorchSparseMoeBlock):
            normed_mlp_in = debug_mark(normed_mlp_in, f"{dbg} MoE input (post-attention RMSNorm output)")
            hidden_states, router_logits = self.mlp(normed_mlp_in, residual=residual, debug_label=f"{dbg} MoE")
        else:
            mlp_out = self.mlp(normed_mlp_in)
            if isinstance(mlp_out, tuple):
                mlp_out, router_logits = mlp_out
            else:
                router_logits = None
            hidden_states = residual + mlp_out
        hidden_states = debug_mark(hidden_states, f"{dbg} output")

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        if output_router_logits:
            outputs += (router_logits,)
        return outputs

    def export_peft_weights(self, prefix: str) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        attn_prefix = f"{prefix}.attention" if prefix else "attention"
        mlp_prefix = f"{prefix}.mlp" if prefix else "mlp"
        if hasattr(self.attention, "export_peft_weights"):
            out.update(self.attention.export_peft_weights(attn_prefix))
        if hasattr(self.mlp, "export_peft_weights"):
            out.update(self.mlp.export_peft_weights(mlp_prefix))
        return out

"""Drop-in Hopper FlashAttention-3 / FA2 / SDPA Multi-Head Latent Attention (MLA).

Fixes the catastrophic bug in stock `BailingMoeV3MultiLatentAttention.forward` (line 693)
which hardcodes `eager_attention_forward` and materializes full O(S^2) FP32 attention
matrices in VRAM!

Key optimizations (100% mathematically equivalent):
  1. Fuses `q_a_proj`, `kv_a_proj_with_mqa`, and `g_proj` into ONE `FusedMultiLoRALinear`.
  2. Uses Triton `WayTorchRMSNorm` for `q_a_layernorm` and `kv_a_layernorm`.
  3. Uses Triton `fused_interleaved_rope` (zero view/transpose/reshape copies).
  4. Dispatches to Hopper FlashAttention-3 (native asymmetric `headdim_qk=192, headdim_v=128`
     with zero V-padding!) -> FlashAttention-2 -> PyTorch cuDNN SDPA, with automatic
     varlen `cu_seqlens` support from `PackedSequenceContext`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..context import WayTorchConfig, get_packed_state
from ..debug import debug_mark
from ..kernels.lora_linear import FastLoRALinear, FusedMultiLoRALinear
from ..kernels.rmsnorm import WayTorchRMSNorm
from ..kernels.rope import fused_mla_rope_assemble

# Probe Hopper FlashAttention-3 (flash_attn_interface) and FlashAttention-2 (flash_attn)
_FA3_VARLEN = None
_FA3_FUNC = None
try:
    import flash_attn_interface as _fai

    _FA3_VARLEN = getattr(_fai, "flash_attn_varlen_func", None)
    _FA3_FUNC = getattr(_fai, "flash_attn_func", None)
except ImportError:
    pass

_FA2_VARLEN = None
_FA2_FUNC = None
try:
    import flash_attn as _fa2

    _FA2_VARLEN = getattr(_fa2, "flash_attn_varlen_func", None)
    _FA2_FUNC = getattr(_fa2, "flash_attn_func", None)
except ImportError:
    pass


def _call_fa3(fn, *args, **kwargs):
    """Handle FA3 return tuple variations (some builds return `(out, lse)` or just `out`)."""
    res = fn(*args, **kwargs)
    return res[0] if isinstance(res, tuple) else res


class WayTorchMultiLatentAttention(nn.Module):
    """Drop-in replacement for `BailingMoeV3MultiLatentAttention`."""

    def __init__(
        self,
        orig: nn.Module,
        wt_config: Optional[WayTorchConfig] = None,
    ):
        super().__init__()
        self.wt_config = wt_config or WayTorchConfig()
        self.config = orig.config
        self.layer_idx = orig.layer_idx
        self.num_key_value_groups = orig.num_key_value_groups
        self.attention_dropout = orig.attention_dropout
        self.num_heads = orig.num_heads
        self.rope_theta = orig.rope_theta
        self.q_lora_rank = orig.q_lora_rank
        self.qk_rope_head_dim = orig.qk_rope_head_dim
        self.kv_lora_rank = orig.kv_lora_rank
        self.v_head_dim = orig.v_head_dim
        self.qk_nope_head_dim = orig.qk_nope_head_dim
        self.qk_head_dim = orig.qk_head_dim
        self.gated_attention_proj_granularity_type = orig.gated_attention_proj_granularity_type
        self.scaling = orig.scaling
        self.is_causal = True

        # Fuse all projections consuming `hidden_states` into a single GEMM + packed LoRA
        in_projs = []
        if self.q_lora_rank is None:
            in_projs.append(("q_proj", orig.q_proj))
            self.q_a_layernorm = None
            self.q_b_proj = None
        else:
            in_projs.append(("q_a_proj", orig.q_a_proj))
            self.q_a_layernorm = (
                orig.q_a_layernorm
                if isinstance(orig.q_a_layernorm, WayTorchRMSNorm)
                else WayTorchRMSNorm.from_bailing_rmsnorm(orig.q_a_layernorm)
            )
            self.q_b_proj = FastLoRALinear.from_module(orig.q_b_proj)

        in_projs.append(("kv_a_proj_with_mqa", orig.kv_a_proj_with_mqa))
        if orig.g_proj is not None:
            in_projs.append(("g_proj", orig.g_proj))
            self._has_g_proj = True
        else:
            self._has_g_proj = False

        self.in_proj = FusedMultiLoRALinear.from_modules(
            in_projs, use_fused_multi_lora_b=self.wt_config.use_fused_multi_lora_b
        )
        self._in_split_sizes = [m.weight.shape[0] if hasattr(m, "weight") else m.base_layer.weight.shape[0] for _, m in in_projs]

        self.kv_a_layernorm = (
            orig.kv_a_layernorm
            if isinstance(orig.kv_a_layernorm, WayTorchRMSNorm)
            else WayTorchRMSNorm.from_bailing_rmsnorm(orig.kv_a_layernorm)
        )
        self.kv_b_proj = FastLoRALinear.from_module(orig.kv_b_proj)
        self.dense = FastLoRALinear.from_module(orig.dense)

    def _run_attention(
        self,
        q: torch.Tensor,  # [B, S, H, D_qk]
        k: torch.Tensor,  # [B, S, H, D_qk]
        v: torch.Tensor,  # [B, S, H, D_v]
        attention_mask: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor],
        max_seqlen: Optional[int],
    ) -> torch.Tensor:
        """Dispatch causal MLA attention: Hopper FA3 (native 192/128) -> FA2 -> SDPA."""
        B, S, H, D_qk = q.shape
        D_v = v.shape[-1]
        dropout_p = 0.0 if not self.training else self.attention_dropout

        # Path 1: Packed sequence varlen attention (`B == 1`, `cu_seqlens` provided)
        if cu_seqlens is not None and B == 1:
            q_flat = q.squeeze(0).contiguous()  # [T, H, 192]
            k_flat = k.squeeze(0).contiguous()  # [T, H, 192]
            v_flat = v.squeeze(0).contiguous()  # [T, H, 128]
            max_sl = int(max_seqlen) if max_seqlen is not None else int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

            if self.wt_config.use_flash_attn_3 and _FA3_VARLEN is not None and q.is_cuda:
                # Hopper FA3 natively supports D_qk=192, D_v=128 without V padding;
                # fall back to padded V=192 cleanly if a particular FA3 wheel omits asymmetric headdim.
                try:
                    out = _call_fa3(
                        _FA3_VARLEN,
                        q_flat,
                        k_flat,
                        v_flat,
                        cu_seqlens,
                        cu_seqlens,
                        max_sl,
                        max_sl,
                        softmax_scale=self.scaling,
                        causal=True,
                    )
                except RuntimeError:
                    v_in = F.pad(v_flat, (0, D_qk - D_v)) if D_qk != D_v else v_flat
                    out = _call_fa3(
                        _FA3_VARLEN,
                        q_flat,
                        k_flat,
                        v_in,
                        cu_seqlens,
                        cu_seqlens,
                        max_sl,
                        max_sl,
                        softmax_scale=self.scaling,
                        causal=True,
                    )
                    if D_qk != D_v:
                        out = out[..., :D_v]
                return out.unsqueeze(0)

            if _FA2_VARLEN is not None and q.is_cuda:
                v_in = F.pad(v_flat, (0, D_qk - D_v)) if D_qk != D_v else v_flat
                out = _FA2_VARLEN(
                    q_flat,
                    k_flat,
                    v_in,
                    cu_seqlens,
                    cu_seqlens,
                    max_sl,
                    max_sl,
                    dropout_p=dropout_p,
                    softmax_scale=self.scaling,
                    causal=True,
                )
                if D_qk != D_v:
                    out = out[..., :D_v]
                return out.unsqueeze(0)

            # Exact per-sequence SDPA fallback for packed sequences (CPU / no flash-attn)
            cu_list = cu_seqlens.tolist()
            outs = []
            for idx in range(len(cu_list) - 1):
                bos, eos = cu_list[idx], cu_list[idx + 1]
                qs = q_flat[bos:eos].transpose(0, 1).unsqueeze(0)  # [1, H, L, D_qk]
                ks = k_flat[bos:eos].transpose(0, 1).unsqueeze(0)
                vs = v_flat[bos:eos].transpose(0, 1).unsqueeze(0)
                os_ = F.scaled_dot_product_attention(
                    qs, ks, vs, dropout_p=dropout_p, is_causal=True, scale=self.scaling
                )
                outs.append(os_.squeeze(0).transpose(0, 1))
            return torch.cat(outs, dim=0).unsqueeze(0)

        # Path 2: Unpacked dense causal batch (no arbitrary 4D padding mask)
        can_use_causal_flash = (
            q.is_cuda
            and (attention_mask is None or attention_mask.dim() != 4)
            and q.shape[1] == k.shape[1]
        )
        if can_use_causal_flash:
            if self.wt_config.use_flash_attn_3 and _FA3_FUNC is not None:
                return _call_fa3(
                    _FA3_FUNC,
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    softmax_scale=self.scaling,
                    causal=True,
                )
            if _FA2_FUNC is not None:
                v_in = F.pad(v, (0, D_qk - D_v)) if D_qk != D_v else v
                out = _FA2_FUNC(
                    q.contiguous(),
                    k.contiguous(),
                    v_in.contiguous(),
                    dropout_p=dropout_p,
                    softmax_scale=self.scaling,
                    causal=True,
                )
                return out[..., :D_v] if D_qk != D_v else out

        # Path 3: PyTorch SDPA (cuDNN / Flash / Math)
        qt = q.transpose(1, 2)  # [B, H, S, D_qk]
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        if attention_mask is not None and attention_mask.dim() == 4:
            causal_mask = attention_mask[:, :, :, : kt.shape[-2]]
            out = F.scaled_dot_product_attention(
                qt, kt, vt, attn_mask=causal_mask, dropout_p=dropout_p, is_causal=False, scale=self.scaling
            )
        else:
            out = F.scaled_dot_product_attention(
                qt, kt, vt, dropout_p=dropout_p, is_causal=(q.shape[1] == k.shape[1] and q.shape[1] > 1), scale=self.scaling
            )
        return out.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], object]:
        if past_key_values is None:
            past_key_values = kwargs.get("past_key_value")
        batch_size, seq_length, _ = hidden_states.shape
        T = batch_size * seq_length

        packed = get_packed_state()
        cu_seqlens = kwargs.get("cu_seqlens")
        max_seqlen = kwargs.get("max_seqlen")
        if cu_seqlens is None and packed is not None:
            cu_seqlens = packed.cu_seqlens
            max_seqlen = packed.max_seqlen

        # 1) Single fused input projection: [q_a (or q), kv_a_with_mqa, g]
        fused_in = debug_mark(self.in_proj(hidden_states), f"layer {self.layer_idx} MLA fused input projection output")
        parts = fused_in.split(self._in_split_sizes, dim=-1)
        q_part = parts[0]
        compressed_kv = parts[1]
        gate_raw = parts[2] if self._has_g_proj else None

        if self.q_lora_rank is None:
            q_states = q_part.view(T, self.num_heads, self.qk_head_dim)
        else:
            q_states = self.q_b_proj(self.q_a_layernorm(q_part)).view(T, self.num_heads, self.qk_head_dim)

        k_compressed, k_rot = compressed_kv.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass_v = self.kv_b_proj(self.kv_a_layernorm(k_compressed)).view(
            T, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )

        # 2) Single fused Triton Interleaved RoPE + contiguous (Q, K, V) assembly (zero torch.cat / copies!)
        cos, sin = position_embeddings
        cos_2d = cos.expand(batch_size, seq_length, -1).reshape(T, self.qk_rope_head_dim)
        sin_2d = sin.expand(batch_size, seq_length, -1).reshape(T, self.qk_rope_head_dim)
        q_2d, k_2d, v_2d = fused_mla_rope_assemble(
            q_states,
            k_pass_v,
            k_rot.reshape(T, self.qk_rope_head_dim),
            cos_2d,
            sin_2d,
            d_nope=self.qk_nope_head_dim,
            d_v=self.v_head_dim,
        )

        query_states = q_2d.view(batch_size, seq_length, self.num_heads, self.qk_head_dim)
        key_states = k_2d.view(batch_size, seq_length, self.num_heads, self.qk_head_dim)
        value_states = v_2d.view(batch_size, seq_length, self.num_heads, self.v_head_dim)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            # Cache expects [B, H, S, D]
            ks_c, vs_c = past_key_values.update(
                key_states.transpose(1, 2), value_states.transpose(1, 2), self.layer_idx, cache_kwargs
            )
            key_states = ks_c.transpose(1, 2)
            value_states = vs_c.transpose(1, 2)

        # 3) Hopper FA3 / FA2 / SDPA causal attention
        dbg = f"layer {self.layer_idx} MLA"
        query_states = debug_mark(query_states, f"{dbg} attention q input (backward: after attention kernel bwd)")
        attn_output = self._run_attention(
            query_states, key_states, value_states, attention_mask, cu_seqlens, max_seqlen
        )
        attn_output = debug_mark(attn_output, f"{dbg} attention kernel output (backward: before attention kernel bwd)")

        # 4) Head-wise or element-wise sigmoid gate (exact FP32 sigmoid -> BF16 cast)
        if gate_raw is not None:
            gate = F.sigmoid(gate_raw.float()).type_as(hidden_states)
            if self.gated_attention_proj_granularity_type == "head_wise":
                attn_output = attn_output * gate[:, :, :, None]
            else:
                attn_output = attn_output * gate.view(batch_size, seq_length, self.num_heads, self.v_head_dim)

        attn_output = attn_output.reshape(batch_size, seq_length, -1)
        attn_output = self.dense(attn_output)
        return attn_output, None, past_key_values

    def export_peft_weights(self, prefix: str) -> Dict[str, torch.Tensor]:
        out = self.in_proj.export_peft_weights(prefix)
        if self.q_b_proj is not None:
            out.update(self.q_b_proj.export_peft_weights(f"{prefix}.q_b_proj" if prefix else "q_b_proj"))
        out.update(self.kv_b_proj.export_peft_weights(f"{prefix}.kv_b_proj" if prefix else "kv_b_proj"))
        out.update(self.dense.export_peft_weights(f"{prefix}.dense" if prefix else "dense"))
        return out

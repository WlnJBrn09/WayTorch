"""Fused single-projection and multi-projection Base + LoRA linear modules.

Designed for Ling-3.0-tiny BF16 LoRA on H100:
  - Skips frozen base `dW` graph construction and computation.
  - Uses in-place `addmm_` epilogues to eliminate intermediate `[T, out]` / `[T, in]` writes.
  - `FusedMultiLoRALinear` merges multiple sibling projections sharing the same input `x`
    (e.g., KDA's 6 projections q/k/v/f/g/b, MLA's q_a/kv_a/g, MLP's gate/up) into a SINGLE
    Hopper WGMMA base GEMM + SINGLE packed LoRA `A` GEMM + batched `bmm` for equal-width
    LoRA `B` matrices, preserving 100% exact mathematical equivalence and PEFT exportability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

from .lora_dropout import (
    lora_dropout_a_dw,
    lora_dropout_a_fwd,
    lora_dropout_dx_add_,
    sample_dropout_seed,
    supports_fused_lora_dropout,
)
from .triton_grouped_lora import AUTOTUNE_CACHE_KWARGS


def _next_pow2_ge16(n: int) -> int:
    p = 16
    while p < n:
        p <<= 1
    return p


if HAS_TRITON:
    _MULTI_LORA_B_FWD_CONFIGS = [
        triton.Config({"BLOCK_T": 64, "BLOCK_D": 128, "SPLIT_T": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_T": 128, "BLOCK_D": 128, "SPLIT_T": 4}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_T": 64, "BLOCK_D": 128, "SPLIT_T": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_T": 128, "BLOCK_D": 64, "SPLIT_T": 4}, num_warps=4, num_stages=4),
    ]
    _MULTI_LORA_BWD_DH_CONFIGS = [
        triton.Config({"BLOCK_T": 64, "BLOCK_D": 64, "SPLIT_T": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_T": 128, "BLOCK_D": 64, "SPLIT_T": 4}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_T": 64, "BLOCK_D": 128, "SPLIT_T": 4}, num_warps=8, num_stages=3),
    ]

    @triton.autotune(configs=_MULTI_LORA_B_FWD_CONFIGS, key=["out_dim", "R"], restore_value=["Y_ptr"], **AUTOTUNE_CACHE_KWARGS)
    @triton.jit
    def _batched_lora_b_add_inplace_kernel(
        Y_ptr,  # [T, total_out] bf16 (updated in-place)
        H_ptr,  # [T, total_r] bf16
        B_ptr,  # [G, out_dim, R] bf16
        stride_y_t,
        stride_h_t,
        stride_b_g,
        stride_b_d,
        T,
        out_off,
        out_dim,
        r_off,
        R,
        scale,
        SPLIT_T: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Hopper-autotuned in-place Tensor-Core batched LoRA B epilogue for FusedMultiLoRALinear.

        Computes for each group g in [0..G-1]:
            Y[:, out_off + g*out_dim : out_off + (g+1)*out_dim] += scale * H[:, r_off + g*R : r_off + (g+1)*R] @ B[g]^T
        Eliminates the `[G, T, out_dim]` bmm output buffer (335 MB/layer in KDA!), `mul_`, and `add_`!
        """
        pid_g = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_ts = tl.program_id(2)

        num_tiles = (T + BLOCK_T - 1) // BLOCK_T
        tiles_per_split = (num_tiles + SPLIT_T - 1) // SPLIT_T
        t_start = pid_ts * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
        if t_start >= t_end:
            return

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        r_offs = tl.arange(0, BLOCK_R)
        d_mask = d_offs < out_dim
        r_mask = r_offs < R

        g_i64 = pid_g.to(tl.int64)
        b_ptrs = B_ptr + g_i64 * stride_b_g + d_offs[None, :].to(tl.int64) * stride_b_d + r_offs[:, None]
        b_tile = tl.load(b_ptrs, mask=r_mask[:, None] & d_mask[None, :], other=0.0)

        y_col_base = out_off + pid_g * out_dim + d_offs
        h_col_base = r_off + pid_g * R + r_offs

        for tile_idx in range(t_start, t_end):
            t_offs = tile_idx * BLOCK_T + tl.arange(0, BLOCK_T)
            t_mask = t_offs < T
            t_i64 = t_offs[:, None].to(tl.int64)

            h_tile = tl.load(
                H_ptr + t_i64 * stride_h_t + h_col_base[None, :],
                mask=t_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            delta = tl.dot(h_tile, b_tile)

            y_ptrs = Y_ptr + t_i64 * stride_y_t + y_col_base[None, :]
            yd_mask = t_mask[:, None] & d_mask[None, :]
            y_cur = tl.load(y_ptrs, mask=yd_mask, other=0.0).to(tl.float32)
            tl.store(y_ptrs, (y_cur + scale * delta).to(Y_ptr.dtype.element_ty), mask=yd_mask)

    @triton.autotune(configs=_MULTI_LORA_BWD_DH_CONFIGS, key=["out_dim", "R"], **AUTOTUNE_CACHE_KWARGS)
    @triton.jit
    def _batched_lora_bwd_dh_kernel(
        DY_ptr,  # [T, total_out] bf16
        B_ptr,  # [G, out_dim, R] bf16
        DH_ptr,  # [T, total_r] bf16 (written directly into [:, r_off + g*R : ...])
        stride_dy_t,
        stride_b_g,
        stride_b_d,
        stride_dh_t,
        T,
        out_off,
        out_dim,
        r_off,
        R,
        scale,
        SPLIT_T: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Hopper-autotuned batched `d_h_scaled[:, r_off + g*R : ...] = scale * (dy_g @ B[g])`.

        Eliminates intermediate `[G, T, R]` bmm allocation, `mul_(scaling)`, `transpose`, and scatter!
        """
        pid_g = tl.program_id(0)
        pid_ts = tl.program_id(1)

        num_tiles = (T + BLOCK_T - 1) // BLOCK_T
        tiles_per_split = (num_tiles + SPLIT_T - 1) // SPLIT_T
        t_start = pid_ts * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
        if t_start >= t_end:
            return

        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        g_i64 = pid_g.to(tl.int64)
        b_base = B_ptr + g_i64 * stride_b_g
        dy_col_base = out_off + pid_g * out_dim
        dh_col_base = r_off + pid_g * R + r_offs

        for tile_idx in range(t_start, t_end):
            t_offs = tile_idx * BLOCK_T + tl.arange(0, BLOCK_T)
            t_mask = t_offs < T
            t_i64 = t_offs[:, None].to(tl.int64)

            acc = tl.zeros([BLOCK_T, BLOCK_R], dtype=tl.float32)
            for d_start in range(0, out_dim, BLOCK_D):
                d_offs = d_start + tl.arange(0, BLOCK_D)
                d_mask = d_offs < out_dim

                dy_tile = tl.load(
                    DY_ptr + t_i64 * stride_dy_t + (dy_col_base + d_offs)[None, :],
                    mask=t_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                b_tile = tl.load(
                    b_base + d_offs[:, None].to(tl.int64) * stride_b_d + r_offs[None, :],
                    mask=d_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc += tl.dot(dy_tile, b_tile)

            tl.store(
                DH_ptr + t_i64 * stride_dh_t + dh_col_base[None, :],
                (acc * scale).to(DH_ptr.dtype.element_ty),
                mask=t_mask[:, None] & r_mask[None, :],
            )


def _triton_batched_lora_b_add_inplace(
    y: torch.Tensor,
    h_all: torch.Tensor,
    B_t: torch.Tensor,
    out_off: int,
    out_dim: int,
    r_off: int,
    rank: int,
    scaling: float,
) -> None:
    T = y.shape[0]
    G = B_t.shape[0]
    B_c = B_t.contiguous()
    block_r = _next_pow2_ge16(rank)
    grid = lambda meta: (G, triton.cdiv(out_dim, meta["BLOCK_D"]), meta["SPLIT_T"])
    _batched_lora_b_add_inplace_kernel[grid](
        y,
        h_all,
        B_c,
        y.stride(0),
        h_all.stride(0),
        B_c.stride(0),
        B_c.stride(1),
        T,
        out_off,
        out_dim,
        r_off,
        rank,
        float(scaling),
        BLOCK_R=block_r,
    )


def _triton_batched_lora_bwd_dh(
    dy_2d: torch.Tensor,
    B_t: torch.Tensor,
    d_h_scaled: torch.Tensor,
    out_off: int,
    out_dim: int,
    r_off: int,
    rank: int,
    scaling: float,
) -> None:
    T = dy_2d.shape[0]
    G = B_t.shape[0]
    B_c = B_t.contiguous()
    block_r = _next_pow2_ge16(rank)
    grid = lambda meta: (G, meta["SPLIT_T"])
    _batched_lora_bwd_dh_kernel[grid](
        dy_2d,
        B_c,
        d_h_scaled,
        dy_2d.stride(0),
        B_c.stride(0),
        B_c.stride(1),
        d_h_scaled.stride(0),
        T,
        out_off,
        out_dim,
        r_off,
        rank,
        float(scaling),
        BLOCK_R=block_r,
    )


def cast_lora(t: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
    """Cast an FP32 master LoRA weight to the activation dtype; autograd casts its grad back to FP32.

    PEFT keeps LoRA weights in FP32 when the base layer is BF16, but the fused GEMMs require
    matching operand dtypes.
    """
    return t if t is None or t.dtype == dtype else t.to(dtype)


@dataclass
class ExtractedLinearLoRA:
    """Normalized representation extracted from an nn.Linear or PEFT LoraLayer."""

    weight: torch.Tensor  # [out_features, in_features]
    bias: Optional[torch.Tensor]  # [out_features] or None
    lora_A: Optional[torch.Tensor]  # [r, in_features] or None
    lora_B: Optional[torch.Tensor]  # [out_features, r] or None
    scaling: float = 1.0
    dropout_p: float = 0.0
    adapter_name: str = "default"
    base_requires_grad: bool = False


def extract_linear_and_lora(module: nn.Module) -> ExtractedLinearLoRA:
    """Extract base weight/bias and active LoRA A/B/scaling from a stock Linear or PEFT LoRA layer."""
    # PEFT LoraLayer exposes `base_layer`, `lora_A`, `lora_B`, `scaling`, `active_adapters`
    if hasattr(module, "base_layer") and hasattr(module, "lora_A") and hasattr(module, "lora_B"):
        base = module.base_layer
        active = getattr(module, "active_adapters", None)
        if active is None:
            active = getattr(module, "active_adapter", "default")
        adapter_name = active[0] if isinstance(active, (list, tuple)) else active

        lora_A_mod = module.lora_A[adapter_name] if adapter_name in module.lora_A else None
        lora_B_mod = module.lora_B[adapter_name] if adapter_name in module.lora_B else None
        scaling_map = getattr(module, "scaling", {})
        scaling = float(scaling_map[adapter_name]) if isinstance(scaling_map, dict) and adapter_name in scaling_map else 1.0

        dropout_p = 0.0
        dropout_map = getattr(module, "lora_dropout", None)
        if dropout_map is not None and adapter_name in dropout_map:
            drop_mod = dropout_map[adapter_name]
            dropout_p = float(getattr(drop_mod, "p", 0.0))

        return ExtractedLinearLoRA(
            weight=base.weight,
            bias=base.bias,
            lora_A=lora_A_mod.weight if lora_A_mod is not None else None,
            lora_B=lora_B_mod.weight if lora_B_mod is not None else None,
            scaling=scaling,
            dropout_p=dropout_p,
            adapter_name=adapter_name,
            base_requires_grad=bool(base.weight.requires_grad),
        )

    if isinstance(module, FastLoRALinear):
        return ExtractedLinearLoRA(
            weight=module.weight,
            bias=module.bias,
            lora_A=module.lora_A,
            lora_B=module.lora_B,
            scaling=module.scaling,
            dropout_p=module.dropout_p,
            adapter_name=module.adapter_name,
            base_requires_grad=bool(module.weight.requires_grad),
        )

    if isinstance(module, nn.Linear):
        return ExtractedLinearLoRA(
            weight=module.weight,
            bias=module.bias,
            lora_A=None,
            lora_B=None,
            scaling=1.0,
            dropout_p=0.0,
            adapter_name="default",
            base_requires_grad=bool(module.weight.requires_grad),
        )

    raise TypeError(f"Unsupported linear module type: {type(module)}")


class _FastLoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        lora_A: Optional[torch.Tensor],
        lora_B: Optional[torch.Tensor],
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        y = F.linear(x_2d, weight, bias)

        has_lora = lora_A is not None and lora_B is not None
        p = float(dropout_p) if (training and has_lora) else 0.0
        h = None
        keep_bits = None
        if has_lora:
            # With dropout only packed keep bits are saved, never the dropped copy of x.
            if p > 0.0:
                h, keep_bits = lora_dropout_a_fwd(x_2d, lora_A, 1, lora_A.shape[0], sample_dropout_seed(), p)
            else:
                h = torch.mm(x_2d, lora_A.t())
            y.addmm_(h, lora_B.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x_2d if (weight.requires_grad or has_lora) else None, h, keep_bits, weight, lora_A, lora_B)
        ctx.orig_shape = orig_shape
        ctx.scaling = scaling
        ctx.has_bias = bias is not None
        ctx.p = p
        return y.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, h, keep_bits, weight, lora_A, lora_B = ctx.saved_tensors
        dy_2d = dy.reshape(-1, weight.shape[0]).contiguous()

        dx = None
        dweight = None
        dbias = None
        dA = None
        dB = None

        if ctx.needs_input_grad[0]:
            dx = torch.mm(dy_2d, weight)

        if ctx.needs_input_grad[1] and x_2d is not None:
            dweight = torch.mm(dy_2d.t(), x_2d)

        if ctx.has_bias and ctx.needs_input_grad[2]:
            dbias = dy_2d.sum(dim=0)

        if lora_A is not None and lora_B is not None:
            scaling = ctx.scaling
            rank = lora_A.shape[0]

            # Fold `scaling` directly into cuBLAS epilogue (beta=0.0, alpha=scaling) -> zero separate mul_()!
            zero_s = dy_2d.new_zeros(())
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[3]:
                d_h_scaled = torch.empty((dy_2d.shape[0], lora_B.shape[1]), device=dy_2d.device, dtype=dy_2d.dtype)
                torch.addmm(zero_s.expand_as(d_h_scaled), dy_2d, lora_B, beta=0.0, alpha=scaling, out=d_h_scaled)
            else:
                d_h_scaled = None

            if ctx.needs_input_grad[4]:
                dB = torch.empty_like(lora_B)
                torch.addmm(zero_s.expand_as(dB), dy_2d.t(), h, beta=0.0, alpha=scaling, out=dB)

            if ctx.needs_input_grad[3]:
                if ctx.p > 0.0:
                    dA = lora_dropout_a_dw(d_h_scaled, x_2d, 1, rank, ctx.p, keep_bits)
                else:
                    dA = torch.mm(d_h_scaled.t(), x_2d)

            if ctx.needs_input_grad[0] and d_h_scaled is not None:
                if ctx.p > 0.0:
                    lora_dropout_dx_add_(dx, d_h_scaled, lora_A, 1, rank, ctx.p, keep_bits)
                else:
                    dx.addmm_(d_h_scaled, lora_A, beta=1.0, alpha=1.0)

        if dx is not None:
            dx = dx.view(ctx.orig_shape)
        return dx, dweight, dbias, dA, dB, None, None, None


class FastLoRALinear(nn.Module):
    """Drop-in replacement for a single nn.Linear or PEFT LoRA Linear."""

    def __init__(
        self,
        weight: nn.Parameter,
        bias: Optional[nn.Parameter] = None,
        lora_A: Optional[nn.Parameter] = None,
        lora_B: Optional[nn.Parameter] = None,
        scaling: float = 1.0,
        dropout_p: float = 0.0,
        adapter_name: str = "default",
    ):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.lora_A = lora_A
        self.lora_B = lora_B
        self.scaling = float(scaling)
        self.dropout_p = float(dropout_p)
        self.adapter_name = adapter_name
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]

    @classmethod
    def from_module(cls, module: nn.Module) -> "FastLoRALinear":
        ext = extract_linear_and_lora(module)
        return cls(
            weight=ext.weight,
            bias=ext.bias,
            lora_A=ext.lora_A,
            lora_B=ext.lora_B,
            scaling=ext.scaling,
            dropout_p=ext.dropout_p,
            adapter_name=ext.adapter_name,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lora_A = cast_lora(self.lora_A, x.dtype)
        lora_B = cast_lora(self.lora_B, x.dtype)
        dropout = self.dropout_p > 0.0 and self.training and lora_A is not None
        if dropout and not supports_fused_lora_dropout(x, lora_A.shape[0]):
            y = F.linear(x, self.weight, self.bias)
            x_drop = F.dropout(x, p=self.dropout_p, training=True)
            return y + F.linear(F.linear(x_drop, lora_A), lora_B) * self.scaling
        return _FastLoRALinearFn.apply(
            x,
            self.weight,
            self.bias,
            lora_A,
            lora_B,
            self.scaling,
            self.dropout_p,
            self.training,
        )

    def export_peft_weights(self, prefix: str) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if self.lora_A is not None and self.lora_B is not None:
            out[f"{prefix}.lora_A.{self.adapter_name}.weight"] = self.lora_A.detach()
            out[f"{prefix}.lora_B.{self.adapter_name}.weight"] = self.lora_B.detach()
        return out


class _FusedMultiLoRAFn(torch.autograd.Function):
    """Fused multi-projection Base + LoRA forward and backward.

    Computes for P projections sharing input x `[T, K]`:
      - Base: ONE GEMM `y = x @ W_fused.t()` (`[T, sum(out_dims)]`)
      - LoRA A: ONE GEMM `h_all = x @ A_fused.t()` (`[T, sum(ranks)]`)
      - LoRA B: Batched `bmm` for equal-width groups + `addmm_` for singleton projections
    Backward computes:
      - Base dx: ONE GEMM `dx = dy @ W_fused`
      - LoRA dB & d_h_all: Batched `bmm` for equal-width groups + matmuls for singletons
      - LoRA dA: ONE GEMM `dA_fused = d_h_all_scaled.t() @ x`
      - LoRA dx: ONE in-place `dx.addmm_(d_h_all_scaled, A_fused, beta=1.0, alpha=1.0)`
    With `lora_dropout = (num_proj, rank, p)` the A-side GEMMs are the fused-dropout Triton kernels instead,
    each projection drawing its own mask from `seed + j` and saving it as packed bits.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        W_fused: torch.Tensor,
        bias_fused: Optional[torch.Tensor],
        A_fused: Optional[torch.Tensor],
        # Packing spec for B tensors passed as *B_tensors
        b_specs: Tuple[Tuple[bool, int, int, int, int, float, int], ...],
        use_fused_multi_lora_b: bool,
        lora_dropout: Optional[Tuple[int, int, float]],
        *B_tensors: torch.Tensor,
    ) -> torch.Tensor:
        # Each b_spec entry: (is_batched, group_size, out_offset, out_dim, r_offset, scaling, rank)
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        T = x_2d.shape[0]

        y = F.linear(x_2d, W_fused, bias_fused)

        keep_bits = None
        if A_fused is not None and len(B_tensors) > 0:
            if lora_dropout is not None:
                n_proj, rank, p = lora_dropout
                h_all, keep_bits = lora_dropout_a_fwd(x_2d, A_fused, n_proj, rank, sample_dropout_seed(), p)
            else:
                h_all = torch.mm(x_2d, A_fused.t())  # [T, R_total]
            for spec, B_t in zip(b_specs, B_tensors):
                is_batched, g_size, out_off, out_dim, r_off, scaling, rank = spec
                if is_batched:
                    if use_fused_multi_lora_b and HAS_TRITON and y.is_cuda and y.dtype == torch.bfloat16 and rank <= 64:
                        _triton_batched_lora_b_add_inplace(
                            y, h_all, B_t, out_off, out_dim, r_off, rank, scaling
                        )
                    else:
                        # h_sub: [T, G * r] -> [G, T, r]
                        h_g = h_all[:, r_off : r_off + g_size * rank].view(T, g_size, rank).transpose(0, 1)
                        # B_t: [G, out_dim, r] -> bmm([G, T, r], [G, r, out_dim]) = [G, T, out_dim]
                        delta = torch.bmm(h_g, B_t.transpose(1, 2))
                        if scaling != 1.0:
                            delta.mul_(scaling)
                        y_slice = y[:, out_off : out_off + g_size * out_dim].view(T, g_size, out_dim)
                        y_slice.add_(delta.transpose(0, 1))
                else:
                    h_s = h_all[:, r_off : r_off + rank]
                    y[:, out_off : out_off + out_dim].addmm_(h_s, B_t.t(), beta=1.0, alpha=scaling)
        else:
            h_all = None

        ctx.save_for_backward(x_2d, W_fused, A_fused, h_all, keep_bits, *B_tensors)
        ctx.orig_shape = orig_shape
        ctx.b_specs = b_specs
        ctx.has_bias = bias_fused is not None
        ctx.use_fused_multi_lora_b = use_fused_multi_lora_b
        ctx.lora_dropout = lora_dropout
        return y.view(*orig_shape[:-1], W_fused.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        x_2d, W_fused, A_fused, h_all, keep_bits = saved[:5]
        B_tensors = saved[5:]

        T = x_2d.shape[0]
        dy_2d = dy.reshape(T, W_fused.shape[0]).contiguous()

        dx = torch.mm(dy_2d, W_fused) if ctx.needs_input_grad[0] else None
        dW = torch.mm(dy_2d.t(), x_2d) if ctx.needs_input_grad[1] else None
        dbias = dy_2d.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None

        dA = None
        dB_list: List[Optional[torch.Tensor]] = [None] * len(B_tensors)

        if A_fused is not None and len(B_tensors) > 0:
            need_dh = ctx.needs_input_grad[0] or ctx.needs_input_grad[3]
            d_h_scaled = torch.empty_like(h_all) if need_dh else None
            zero_s = dy_2d.new_zeros(())

            for idx, (spec, B_t) in enumerate(zip(ctx.b_specs, B_tensors)):
                is_batched, g_size, out_off, out_dim, r_off, scaling, rank = spec
                need_dB = ctx.needs_input_grad[7 + idx]
                if is_batched:
                    if need_dB:
                        dy_g = dy_2d[:, out_off : out_off + g_size * out_dim].view(T, g_size, out_dim).transpose(0, 1)
                        h_g = h_all[:, r_off : r_off + g_size * rank].view(T, g_size, rank).transpose(0, 1)
                        dB_t = torch.empty_like(B_t)
                        torch.baddbmm(zero_s.expand_as(dB_t), dy_g.transpose(1, 2), h_g, beta=0.0, alpha=scaling, out=dB_t)
                        dB_list[idx] = dB_t
                    if need_dh:
                        if ctx.use_fused_multi_lora_b and HAS_TRITON and dy_2d.is_cuda and dy_2d.dtype == torch.bfloat16 and rank <= 64:
                            _triton_batched_lora_bwd_dh(
                                dy_2d, B_t, d_h_scaled, out_off, out_dim, r_off, rank, scaling
                            )
                        else:
                            dy_g = dy_2d[:, out_off : out_off + g_size * out_dim].view(T, g_size, out_dim).transpose(0, 1)
                            dh_g = torch.empty((g_size, T, rank), device=dy_2d.device, dtype=dy_2d.dtype)
                            torch.baddbmm(zero_s.expand_as(dh_g), dy_g, B_t, beta=0.0, alpha=scaling, out=dh_g)
                            d_h_scaled[:, r_off : r_off + g_size * rank] = dh_g.transpose(0, 1).reshape(T, g_size * rank)
                else:
                    dy_s = dy_2d[:, out_off : out_off + out_dim]
                    if need_dB:
                        h_s = h_all[:, r_off : r_off + rank]
                        dB_t = torch.empty_like(B_t)
                        torch.addmm(zero_s.expand_as(dB_t), dy_s.t(), h_s, beta=0.0, alpha=scaling, out=dB_t)
                        dB_list[idx] = dB_t
                    if need_dh:
                        dh_slice = d_h_scaled[:, r_off : r_off + rank]
                        torch.addmm(zero_s.expand_as(dh_slice), dy_s, B_t, beta=0.0, alpha=scaling, out=dh_slice)

            drop = ctx.lora_dropout
            if ctx.needs_input_grad[3] and d_h_scaled is not None:
                if drop is not None:
                    dA = lora_dropout_a_dw(d_h_scaled, x_2d, drop[0], drop[1], drop[2], keep_bits)
                else:
                    dA = torch.mm(d_h_scaled.t(), x_2d)

            if ctx.needs_input_grad[0] and dx is not None and d_h_scaled is not None:
                if drop is not None:
                    lora_dropout_dx_add_(dx, d_h_scaled, A_fused, drop[0], drop[1], drop[2], keep_bits)
                else:
                    dx.addmm_(d_h_scaled, A_fused, beta=1.0, alpha=1.0)

        if dx is not None:
            dx = dx.view(ctx.orig_shape)
        return (dx, dW, dbias, dA, None, None, None, *dB_list)


class FusedMultiLoRALinear(nn.Module):
    """Fuses multiple sibling nn.Linear / PEFT LoRA modules sharing a single input tensor.

    Contiguous equal-width + equal-rank + equal-scaling projections are automatically
    batched into 3D `B` parameters for single-call `torch.bmm` execution, while preserving
    100% exact forward/backward math and exact PEFT adapter export.
    """

    def __init__(
        self,
        names: Sequence[str],
        extracted: Sequence[ExtractedLinearLoRA],
        use_fused_multi_lora_b: bool = True,
    ):
        super().__init__()
        self.use_fused_multi_lora_b = bool(use_fused_multi_lora_b)
        if len(names) == 0 or len(names) != len(extracted):
            raise ValueError("names and extracted must be non-empty and equal length.")

        self.proj_names: Tuple[str, ...] = tuple(names)
        self.out_dims: Tuple[int, ...] = tuple(e.weight.shape[0] for e in extracted)
        self.in_features: int = extracted[0].weight.shape[1]
        self.adapter_names: Tuple[str, ...] = tuple(e.adapter_name for e in extracted)
        self.dropout_ps: Tuple[float, ...] = tuple(e.dropout_p for e in extracted)
        self.has_dropout: bool = any(p > 0.0 for p in self.dropout_ps)

        # Pack base weights (frozen unless any base requires grad)
        any_base_grad = any(e.base_requires_grad for e in extracted)
        w_cat = torch.cat([e.weight.detach() for e in extracted], dim=0).contiguous()
        self.W_fused = nn.Parameter(w_cat, requires_grad=any_base_grad)

        if any(e.bias is not None for e in extracted):
            biases = [
                e.bias.detach()
                if e.bias is not None
                else torch.zeros(e.weight.shape[0], device=w_cat.device, dtype=w_cat.dtype)
                for e in extracted
            ]
            self.bias_fused: Optional[nn.Parameter] = nn.Parameter(
                torch.cat(biases, dim=0).contiguous(),
                requires_grad=any(e.bias is not None and e.bias.requires_grad for e in extracted),
            )
        else:
            self.bias_fused = None

        # Pack LoRA A and grouped B parameters
        # Record per-projection slice metadata for exact PEFT export
        self._lora_proj_meta: List[Optional[Tuple[int, int, int, int, int]]] = []
        # Each entry if has LoRA: (r_off, rank, b_param_idx, b_sub_idx, out_dim)

        a_chunks: List[torch.Tensor] = []
        b_params: List[nn.Parameter] = []
        b_specs: List[Tuple[bool, int, int, int, int, float, int]] = []

        r_cursor = 0
        out_cursor = 0
        i = 0
        n = len(extracted)
        while i < n:
            e = extracted[i]
            out_d = e.weight.shape[0]
            if e.lora_A is None or e.lora_B is None:
                self._lora_proj_meta.append(None)
                out_cursor += out_d
                i += 1
                continue

            rank = e.lora_A.shape[0]
            scaling = e.scaling

            # Check how many contiguous sibling projections share (out_d, rank, scaling)
            j = i + 1
            while j < n:
                ej = extracted[j]
                if (
                    ej.lora_A is not None
                    and ej.lora_B is not None
                    and ej.weight.shape[0] == out_d
                    and ej.lora_A.shape[0] == rank
                    and ej.scaling == scaling
                    and ej.lora_A.dtype == e.lora_A.dtype
                ):
                    j += 1
                else:
                    break

            group_size = j - i
            b_param_idx = len(b_params)
            group_r_off = r_cursor
            group_out_off = out_cursor

            for g in range(group_size):
                eg = extracted[i + g]
                a_chunks.append(eg.lora_A.detach())
                self._lora_proj_meta.append((r_cursor, rank, b_param_idx, g, out_d))
                r_cursor += rank
                out_cursor += out_d

            if group_size > 1:
                b_stack = torch.stack([extracted[i + g].lora_B.detach() for g in range(group_size)], dim=0).contiguous()
                b_params.append(nn.Parameter(b_stack, requires_grad=True))
                b_specs.append((True, group_size, group_out_off, out_d, group_r_off, scaling, rank))
            else:
                b_params.append(nn.Parameter(e.lora_B.detach().clone().contiguous(), requires_grad=True))
                b_specs.append((False, 1, group_out_off, out_d, group_r_off, scaling, rank))

            i = j

        # One fused A-side dropout kernel covers every LoRA projection when they share rank and probability.
        lora_ranks = {meta[1] for meta in self._lora_proj_meta if meta is not None}
        lora_ps = {p for p, meta in zip(self.dropout_ps, self._lora_proj_meta) if meta is not None}
        self.uniform_lora_dropout: Optional[Tuple[int, int, float]] = None
        if self.has_dropout and len(lora_ranks) == 1 and len(lora_ps) == 1:
            self.uniform_lora_dropout = (len(a_chunks), lora_ranks.pop(), lora_ps.pop())

        if a_chunks:
            self.A_fused: Optional[nn.Parameter] = nn.Parameter(
                torch.cat(a_chunks, dim=0).contiguous(),
                requires_grad=True,
            )
            self.B_params = nn.ParameterList(b_params)
            self.b_specs: Tuple[Tuple[bool, int, int, int, int, float, int], ...] = tuple(b_specs)
        else:
            self.A_fused = None
            self.B_params = nn.ParameterList()
            self.b_specs = ()

    @classmethod
    def from_modules(
        cls,
        named_modules: Sequence[Tuple[str, nn.Module]],
        use_fused_multi_lora_b: bool = True,
    ) -> "FusedMultiLoRALinear":
        names = [name for name, _ in named_modules]
        extracted = [extract_linear_and_lora(mod) for _, mod in named_modules]
        return cls(names, extracted, use_fused_multi_lora_b=use_fused_multi_lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        A_fused = cast_lora(self.A_fused, x.dtype)
        B_params = [cast_lora(b, x.dtype) for b in self.B_params]
        dropout = self.has_dropout and self.training and A_fused is not None
        uniform = self.uniform_lora_dropout
        if dropout and (uniform is None or not supports_fused_lora_dropout(x, uniform[1])):
            # Mixed ranks/probabilities or no Triton: exact per-projection dropout while keeping base fused
            y = F.linear(x, self.W_fused, self.bias_fused)
            out_cursor = 0
            outs = []
            for idx, (out_d, meta, dp) in enumerate(zip(self.out_dims, self._lora_proj_meta, self.dropout_ps)):
                y_slice = y[..., out_cursor : out_cursor + out_d]
                if meta is not None:
                    r_off, rank, b_idx, b_sub, _ = meta
                    spec = self.b_specs[b_idx]
                    scaling = spec[5]
                    A_p = A_fused[r_off : r_off + rank]
                    B_p = B_params[b_idx][b_sub] if spec[0] else B_params[b_idx]
                    x_d = F.dropout(x, p=dp, training=True) if dp > 0.0 else x
                    y_slice = y_slice + F.linear(F.linear(x_d, A_p), B_p) * scaling
                outs.append(y_slice)
                out_cursor += out_d
            return torch.cat(outs, dim=-1)

        return _FusedMultiLoRAFn.apply(
            x,
            self.W_fused,
            self.bias_fused,
            A_fused,
            self.b_specs,
            self.use_fused_multi_lora_b,
            uniform if dropout else None,
            *B_params,
        )

    def export_peft_weights(self, parent_prefix: str) -> Dict[str, torch.Tensor]:
        """Export exact standard PEFT adapter weights for every fused child projection."""
        out: Dict[str, torch.Tensor] = {}
        if self.A_fused is None:
            return out
        for name, adapter, meta in zip(self.proj_names, self.adapter_names, self._lora_proj_meta):
            if meta is None:
                continue
            r_off, rank, b_idx, b_sub, _ = meta
            is_batched = self.b_specs[b_idx][0]
            A_w = self.A_fused[r_off : r_off + rank].detach().contiguous()
            B_w = (self.B_params[b_idx][b_sub] if is_batched else self.B_params[b_idx]).detach().contiguous()
            key_base = f"{parent_prefix}.{name}" if parent_prefix else name
            out[f"{key_base}.lora_A.{adapter}.weight"] = A_w
            out[f"{key_base}.lora_B.{adapter}.weight"] = B_w
        return out

"""Fused Triton RMSNorm and Residual-Add + RMSNorm matching BailingMoeV3RMSNorm exactly.

Stock BailingMoeV3RMSNorm semantics:
    x_f32 = x.to(torch.float32)
    rstd = torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + eps)
    out = weight * (x_f32 * rstd).to(x.dtype)

Our kernels preserve the exact FP32 variance accumulation and BF16 cast before weight
multiplication, while skipping dweight computation entirely when `weight.requires_grad`
is False (standard for LoRA SFT).
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        Rstd_ptr,
        stride_x,
        stride_y,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x_ptrs = X_ptr + row * stride_x + cols
        x_raw = tl.load(x_ptrs, mask=mask, other=0.0)
        x = x_raw.to(tl.float32)

        var = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        tl.store(Rstd_ptr + row, rstd)

        w = tl.load(W_ptr + cols, mask=mask, other=0.0)
        x_norm = (x * rstd).to(x_raw.dtype)
        y = x_norm * w
        tl.store(Y_ptr + row * stride_y + cols, y, mask=mask)

    @triton.jit
    def _add_rmsnorm_fwd_kernel(
        X_ptr,
        Res_ptr,
        W_ptr,
        Y_ptr,
        ResOut_ptr,
        Rstd_ptr,
        stride_x,
        stride_res,
        stride_y,
        stride_res_out,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x_raw = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0)
        res_raw = tl.load(Res_ptr + row * stride_res + cols, mask=mask, other=0.0)
        summed = x_raw + res_raw
        tl.store(ResOut_ptr + row * stride_res_out + cols, summed, mask=mask)

        x = summed.to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        tl.store(Rstd_ptr + row, rstd)

        w = tl.load(W_ptr + cols, mask=mask, other=0.0)
        x_norm = (x * rstd).to(summed.dtype)
        y = x_norm * w
        tl.store(Y_ptr + row * stride_y + cols, y, mask=mask)

    @triton.jit
    def _add_rmsnorm_bwd_kernel(
        DY_ptr,
        DResOut_ptr,
        ResOut_ptr,
        W_ptr,
        Rstd_ptr,
        DX_ptr,
        PartialDW_ptr,
        stride_dy,
        stride_dro,
        stride_ro,
        stride_dx,
        M,
        N,
        HAS_DRO: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Fused backward for `(res_out = x + residual, y = rmsnorm(res_out))`.

        Since `d(x + residual)/dx == d(x + residual)/dresidual == 1`, both `dx` and
        `dresidual` equal `d_res_out + rmsnorm_bwd(dy, res_out)`. One single tensor is
        written and returned for both inputs, eliminating an extra HBM add kernel!
        """
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        col_mask = cols < N

        w = tl.load(W_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

        row_start = pid * ROWS_PER_PROG
        row_end = tl.minimum(row_start + ROWS_PER_PROG, M)

        for row in range(row_start, row_end):
            row_i64 = row.to(tl.int64)
            ro_raw = tl.load(ResOut_ptr + row_i64 * stride_ro + cols, mask=col_mask, other=0.0)
            dy_raw = tl.load(DY_ptr + row_i64 * stride_dy + cols, mask=col_mask, other=0.0)
            rstd = tl.load(Rstd_ptr + row_i64)

            ro = ro_raw.to(tl.float32)
            dy = dy_raw.to(tl.float32)
            x_hat = ro * rstd
            dy_w = dy * w

            c = tl.sum(dy_w * x_hat, axis=0) / N
            d_sum = rstd * (dy_w - x_hat * c)
            if HAS_DRO:
                dro = tl.load(DResOut_ptr + row_i64 * stride_dro + cols, mask=col_mask, other=0.0).to(tl.float32)
                d_sum = d_sum + dro
            tl.store(DX_ptr + row_i64 * stride_dx + cols, d_sum.to(ro_raw.dtype), mask=col_mask)

            if COMPUTE_DW:
                dw_acc += dy * x_hat

        if COMPUTE_DW:
            tl.store(PartialDW_ptr + pid.to(tl.int64) * N + cols, dw_acc, mask=col_mask)

    @triton.jit
    def _rmsnorm_bwd_dx_kernel(
        DY_ptr,
        X_ptr,
        W_ptr,
        Rstd_ptr,
        DX_ptr,
        PartialDW_ptr,
        stride_dy,
        stride_x,
        stride_dx,
        M,
        N,
        COMPUTE_DW: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        col_mask = cols < N

        w = tl.load(W_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

        row_start = pid * ROWS_PER_PROG
        row_end = tl.minimum(row_start + ROWS_PER_PROG, M)

        for row in range(row_start, row_end):
            row_i64 = row.to(tl.int64)
            x_raw = tl.load(X_ptr + row_i64 * stride_x + cols, mask=col_mask, other=0.0)
            dy_raw = tl.load(DY_ptr + row_i64 * stride_dy + cols, mask=col_mask, other=0.0)
            rstd = tl.load(Rstd_ptr + row_i64)

            x = x_raw.to(tl.float32)
            dy = dy_raw.to(tl.float32)
            x_hat = x * rstd
            dy_w = dy * w

            c = tl.sum(dy_w * x_hat, axis=0) / N
            dx = rstd * (dy_w - x_hat * c)
            tl.store(DX_ptr + row_i64 * stride_dx + cols, dx.to(x_raw.dtype), mask=col_mask)

            if COMPUTE_DW:
                dw_acc += dy * x_hat

        if COMPUTE_DW:
            tl.store(PartialDW_ptr + pid.to(tl.int64) * N + cols, dw_acc, mask=col_mask)


def _next_power_of_2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.reshape(-1, N).contiguous()
        M = x_2d.shape[0]

        y = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)

        block_size = _next_power_of_2(N)
        num_warps = 4 if block_size <= 1024 else 8
        _rmsnorm_fwd_kernel[(M,)](
            x_2d,
            weight,
            y,
            rstd,
            x_2d.stride(0),
            y.stride(0),
            N,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        M, N = x_2d.shape
        dy_2d = dy.reshape(M, N).contiguous()
        dx = torch.empty_like(x_2d)

        compute_dw = ctx.needs_input_grad[1]
        # Target ~264 programs on H100 (132 SMs x 2 waves) for low-overhead partial reduction
        num_progs = min(M, 264) if compute_dw else min(M, 1056)
        rows_per_prog = (M + num_progs - 1) // num_progs
        grid_size = (M + rows_per_prog - 1) // rows_per_prog

        partial_dw = (
            torch.empty((grid_size, N), device=x_2d.device, dtype=torch.float32)
            if compute_dw
            else torch.empty((1,), device=x_2d.device, dtype=torch.float32)
        )

        _rmsnorm_bwd_dx_kernel[(grid_size,)](
            dy_2d,
            x_2d,
            weight,
            rstd,
            dx,
            partial_dw,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx.stride(0),
            M,
            N,
            COMPUTE_DW=compute_dw,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK_SIZE=ctx.block_size,
            num_warps=ctx.num_warps,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype) if compute_dw else None
        return dx.view(ctx.orig_shape), dw, None


class _FusedAddRMSNormFn(torch.autograd.Function):
    """Fused `(res_out = x + residual, norm_out = rmsnorm(res_out, weight, eps))`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.reshape(-1, N).contiguous()
        res_2d = residual.reshape(-1, N).contiguous()
        M = x_2d.shape[0]

        y = torch.empty_like(x_2d)
        res_out = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)

        block_size = _next_power_of_2(N)
        num_warps = 4 if block_size <= 1024 else 8
        _add_rmsnorm_fwd_kernel[(M,)](
            x_2d,
            res_2d,
            weight,
            y,
            res_out,
            rstd,
            x_2d.stride(0),
            res_2d.stride(0),
            y.stride(0),
            res_out.stride(0),
            N,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        ctx.save_for_backward(res_out, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y.view(orig_shape), res_out.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor, d_res_out: torch.Tensor):
        res_out, weight, rstd = ctx.saved_tensors
        M, N = res_out.shape
        dy_2d = dy.reshape(M, N).contiguous()
        has_dro = d_res_out is not None
        dro_2d = (
            d_res_out.reshape(M, N).contiguous()
            if has_dro
            else torch.empty((1,), device=res_out.device, dtype=res_out.dtype)
        )
        dx = torch.empty_like(res_out)

        compute_dw = ctx.needs_input_grad[2]
        num_progs = min(M, 264) if compute_dw else min(M, 1056)
        rows_per_prog = (M + num_progs - 1) // num_progs
        grid_size = (M + rows_per_prog - 1) // rows_per_prog
        partial_dw = (
            torch.empty((grid_size, N), device=res_out.device, dtype=torch.float32)
            if compute_dw
            else torch.empty((1,), device=res_out.device, dtype=torch.float32)
        )

        _add_rmsnorm_bwd_kernel[(grid_size,)](
            dy_2d,
            dro_2d,
            res_out,
            weight,
            rstd,
            dx,
            partial_dw,
            dy_2d.stride(0),
            dro_2d.stride(0) if has_dro else 0,
            res_out.stride(0),
            dx.stride(0),
            M,
            N,
            HAS_DRO=has_dro,
            COMPUTE_DW=compute_dw,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK_SIZE=ctx.block_size,
            num_warps=ctx.num_warps,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype) if compute_dw else None
        dx_view = dx.view(ctx.orig_shape)
        return (
            dx_view if ctx.needs_input_grad[0] else None,
            dx_view if ctx.needs_input_grad[1] else None,
            dw,
            None,
        )


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    """Compute `(rmsnorm(x + residual, weight, eps), x + residual)` in ONE HBM pass."""
    if HAS_TRITON and x.is_cuda and x.shape[-1] <= 8192:
        return _FusedAddRMSNormFn.apply(x, residual, weight, eps)
    res_out = x + residual
    return rmsnorm_reference(res_out, weight, eps), res_out


def rmsnorm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(-1, keepdim=True)
    x_norm = x_f32 * torch.rsqrt(variance + eps)
    return weight * x_norm.to(input_dtype)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if HAS_TRITON and x.is_cuda and x.shape[-1] <= 8192:
        return _FusedRMSNormFn.apply(x, weight, eps)
    return rmsnorm_reference(x, weight, eps)


class WayTorchRMSNorm(nn.Module):
    """Drop-in replacement for BailingMoeV3RMSNorm using Triton fused RMSNorm."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    @classmethod
    def from_bailing_rmsnorm(cls, orig: nn.Module) -> "WayTorchRMSNorm":
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.weight = orig.weight
        mod.variance_epsilon = getattr(orig, "variance_epsilon", getattr(orig, "eps", 1e-6))
        return mod

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return fused_rmsnorm(hidden_states, self.weight, self.variance_epsilon)

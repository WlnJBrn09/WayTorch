"""Fused Triton SwiGLU forward and activation-recomputing backward.

Takes concatenated `gate_up` of shape `[M, 2 * I]` (gate = [:I], up = [I:]) and produces
`h = silu(gate) * up` of shape `[M, I]`.

In backward, `silu(gate)` and optionally `h` itself are recomputed on the fly from
`gate_up`, eliminating HBM storage of `h` across all 23 MoE layers (~3-6 GB saved).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _swiglu_fwd_kernel(
        GU_ptr,
        Out_ptr,
        stride_gu,
        stride_out,
        I,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_i = tl.program_id(1)
        cols = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = cols < I

        g_raw = tl.load(GU_ptr + row * stride_gu + cols, mask=mask, other=0.0)
        u_raw = tl.load(GU_ptr + row * stride_gu + I + cols, mask=mask, other=0.0)

        g = g_raw.to(tl.float32)
        u = u_raw.to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        # Match PyTorch BF16 F.silu(gate) * up
        h = (silu_g.to(g_raw.dtype) * u_raw)
        tl.store(Out_ptr + row * stride_out + cols, h, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        DH_ptr,
        GU_ptr,
        DGU_ptr,
        HOut_ptr,
        stride_dh,
        stride_gu,
        stride_dgu,
        stride_hout,
        I,
        RECOMPUTE_H: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_i = tl.program_id(1)
        cols = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = cols < I

        dh_raw = tl.load(DH_ptr + row * stride_dh + cols, mask=mask, other=0.0)
        g_raw = tl.load(GU_ptr + row * stride_gu + cols, mask=mask, other=0.0)
        u_raw = tl.load(GU_ptr + row * stride_gu + I + cols, mask=mask, other=0.0)

        dh = dh_raw.to(tl.float32)
        g = g_raw.to(tl.float32)
        u = u_raw.to(tl.float32)

        sig = tl.sigmoid(g)
        silu_g = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))

        dg = dh * u * dsilu
        du = dh * silu_g

        tl.store(DGU_ptr + row * stride_dgu + cols, dg.to(g_raw.dtype), mask=mask)
        tl.store(DGU_ptr + row * stride_dgu + I + cols, du.to(u_raw.dtype), mask=mask)

        if RECOMPUTE_H:
            h = silu_g.to(g_raw.dtype) * u_raw
            tl.store(HOut_ptr + row * stride_hout + cols, h, mask=mask)


def fused_swiglu_fwd(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute `silu(gate_up[..., :I]) * gate_up[..., I:]`."""
    orig_shape = gate_up.shape
    two_I = orig_shape[-1]
    I = two_I // 2
    if not (HAS_TRITON and gate_up.is_cuda):
        g, u = gate_up.split(I, dim=-1)
        return F.silu(g) * u

    gu_2d = gate_up.reshape(-1, two_I).contiguous()
    M = gu_2d.shape[0]
    out = torch.empty((M, I), device=gate_up.device, dtype=gate_up.dtype)
    block_i = 512 if I >= 512 else 256
    grid = (M, triton.cdiv(I, block_i))
    _swiglu_fwd_kernel[grid](
        gu_2d,
        out,
        gu_2d.stride(0),
        out.stride(0),
        I,
        BLOCK_I=block_i,
        num_warps=4,
    )
    return out.view(*orig_shape[:-1], I)


def fused_swiglu_bwd(
    dh: torch.Tensor,
    gate_up: torch.Tensor,
    recompute_h: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    """Compute `d_gate_up` and optionally recompute `h = silu(g) * u` in a single pass."""
    orig_shape = gate_up.shape
    two_I = orig_shape[-1]
    I = two_I // 2
    if not (HAS_TRITON and gate_up.is_cuda):
        g, u = gate_up.split(I, dim=-1)
        g_f = g.float()
        u_f = u.float()
        dh_f = dh.float()
        sig = torch.sigmoid(g_f)
        silu_g = g_f * sig
        dg = (dh_f * u_f * sig * (1.0 + g_f * (1.0 - sig))).to(gate_up.dtype)
        du = (dh_f * silu_g).to(gate_up.dtype)
        dgu = torch.cat([dg, du], dim=-1)
        h = (silu_g.to(gate_up.dtype) * u) if recompute_h else None
        return dgu, h

    gu_2d = gate_up.reshape(-1, two_I).contiguous()
    dh_2d = dh.reshape(-1, I).contiguous()
    M = gu_2d.shape[0]
    dgu = torch.empty_like(gu_2d)
    h_out = (
        torch.empty((M, I), device=gate_up.device, dtype=gate_up.dtype)
        if recompute_h
        else torch.empty((1,), device=gate_up.device, dtype=gate_up.dtype)
    )
    block_i = 512 if I >= 512 else 256
    grid = (M, triton.cdiv(I, block_i))
    _swiglu_bwd_kernel[grid](
        dh_2d,
        gu_2d,
        dgu,
        h_out,
        dh_2d.stride(0),
        gu_2d.stride(0),
        dgu.stride(0),
        h_out.stride(0) if recompute_h else 0,
        I,
        RECOMPUTE_H=recompute_h,
        BLOCK_I=block_i,
        num_warps=4,
    )
    return (
        dgu.view(orig_shape),
        h_out.view(*orig_shape[:-1], I) if recompute_h else None,
    )


class _FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(gate_up)
        return fused_swiglu_fwd(gate_up)

    @staticmethod
    def backward(ctx, dh: torch.Tensor) -> torch.Tensor:
        (gate_up,) = ctx.saved_tensors
        dgu, _ = fused_swiglu_bwd(dh, gate_up, recompute_h=False)
        return dgu


def fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Autograd-enabled fused SwiGLU on concatenated `[..., 2 * I]` tensor."""
    return _FusedSwiGLUFn.apply(gate_up)

"""Fused Triton KDA tail-slice unpacker: strided `(f, g_gate, b)` -> contiguous `(f, g_gate, sigmoid(b.float()))`.

Replaces 4 separate eager ops per KDA layer (`f_raw.contiguous()`, `g_gate_raw.contiguous()`,
`b_raw.float()`, `.sigmoid()`) and their backward counterparts across all 18 KDA layers
with ONE forward + ONE backward Triton kernel.
"""

from __future__ import annotations

from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _kda_unpack_fgb_fwd_kernel(
        Tail_ptr,  # [T, 2*PS + H] strided view into fused KDA output (stride_t = 10256)
        FOut_ptr,  # [T, PS] contiguous bf16
        GOut_ptr,  # [T, PS] contiguous bf16
        BetaOut_ptr,  # [T, H] contiguous fp32 = sigmoid(b.float())
        stride_tail_t,
        stride_f_t,
        stride_g_t,
        stride_b_t,
        PS,
        H,
        BLOCK_C: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < PS

        f_val = tl.load(Tail_ptr + t * stride_tail_t + c_offs, mask=c_mask, other=0.0)
        g_val = tl.load(Tail_ptr + t * stride_tail_t + PS + c_offs, mask=c_mask, other=0.0)
        tl.store(FOut_ptr + t * stride_f_t + c_offs, f_val, mask=c_mask)
        tl.store(GOut_ptr + t * stride_g_t + c_offs, g_val, mask=c_mask)

        # First column block also computes FP32 beta = sigmoid(b.float()) for all H heads (H=16 <= BLOCK_C)
        if pid_c == 0:
            h_mask = c_offs < H
            b_val = tl.load(Tail_ptr + t * stride_tail_t + 2 * PS + c_offs, mask=h_mask, other=0.0).to(tl.float32)
            beta = tl.sigmoid(b_val)
            tl.store(BetaOut_ptr + t * stride_b_t + c_offs, beta, mask=h_mask)

    @triton.jit
    def _kda_unpack_fgb_bwd_kernel(
        DF_ptr,  # [T, PS] bf16
        DG_ptr,  # [T, PS] bf16
        DBeta_ptr,  # [T, H] fp32
        Beta_ptr,  # [T, H] fp32
        DTail_ptr,  # [T, 2*PS + H] bf16
        stride_df_t,
        stride_dg_t,
        stride_db_t,
        stride_b_t,
        stride_dt_t,
        PS,
        H,
        BLOCK_C: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < PS

        df = tl.load(DF_ptr + t * stride_df_t + c_offs, mask=c_mask, other=0.0)
        dg = tl.load(DG_ptr + t * stride_dg_t + c_offs, mask=c_mask, other=0.0)
        tl.store(DTail_ptr + t * stride_dt_t + c_offs, df, mask=c_mask)
        tl.store(DTail_ptr + t * stride_dt_t + PS + c_offs, dg, mask=c_mask)

        if pid_c == 0:
            h_mask = c_offs < H
            dbeta = tl.load(DBeta_ptr + t * stride_db_t + c_offs, mask=h_mask, other=0.0).to(tl.float32)
            beta = tl.load(Beta_ptr + t * stride_b_t + c_offs, mask=h_mask, other=0.0).to(tl.float32)
            db = (dbeta * beta * (1.0 - beta)).to(DTail_ptr.dtype.element_ty)
            tl.store(DTail_ptr + t * stride_dt_t + 2 * PS + c_offs, db, mask=h_mask)


class _FusedKDAUnpackFGBFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tail_strided: torch.Tensor, ps: int, num_heads: int):
        T = tail_strided.shape[0]
        f_out = torch.empty((T, ps), device=tail_strided.device, dtype=tail_strided.dtype)
        g_out = torch.empty((T, ps), device=tail_strided.device, dtype=tail_strided.dtype)
        beta_out = torch.empty((T, num_heads), device=tail_strided.device, dtype=torch.float32)

        block_c = 512 if ps >= 512 else 256
        grid = (T, triton.cdiv(ps, block_c))
        _kda_unpack_fgb_fwd_kernel[grid](
            tail_strided,
            f_out,
            g_out,
            beta_out,
            tail_strided.stride(0),
            f_out.stride(0),
            g_out.stride(0),
            beta_out.stride(0),
            ps,
            num_heads,
            BLOCK_C=block_c,
            num_warps=4,
        )
        ctx.save_for_backward(beta_out)
        ctx.ps = ps
        ctx.num_heads = num_heads
        ctx.in_dtype = tail_strided.dtype
        return f_out, g_out, beta_out

    @staticmethod
    def backward(ctx, df: torch.Tensor, dg: torch.Tensor, dbeta: torch.Tensor):
        (beta_out,) = ctx.saved_tensors
        T = df.shape[0]
        ps = ctx.ps
        num_heads = ctx.num_heads
        df_c = df.contiguous()
        dg_c = dg.contiguous()
        db_c = dbeta.contiguous()
        d_tail = torch.empty((T, 2 * ps + num_heads), device=df.device, dtype=ctx.in_dtype)

        block_c = 512 if ps >= 512 else 256
        grid = (T, triton.cdiv(ps, block_c))
        _kda_unpack_fgb_bwd_kernel[grid](
            df_c,
            dg_c,
            db_c,
            beta_out,
            d_tail,
            df_c.stride(0),
            dg_c.stride(0),
            db_c.stride(0),
            beta_out.stride(0),
            d_tail.stride(0),
            ps,
            num_heads,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return d_tail, None, None


def fused_kda_unpack_fgb(
    tail_strided: torch.Tensor,
    ps: int,
    num_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack strided `[T, 2*ps + H]` -> contiguous `(f [T, ps], g_gate [T, ps], beta [T, H] fp32)`."""
    if HAS_TRITON and tail_strided.is_cuda and tail_strided.stride(-1) == 1 and num_heads <= 256:
        return _FusedKDAUnpackFGBFn.apply(tail_strided, ps, num_heads)
    f_raw = tail_strided[:, :ps].contiguous()
    g_raw = tail_strided[:, ps : 2 * ps].contiguous()
    beta = tail_strided[:, 2 * ps :].float().sigmoid()
    return f_raw, g_raw, beta

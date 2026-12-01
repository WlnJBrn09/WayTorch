"""Fused 3-way Causal Depthwise ShortConv1d + SiLU kernel for KDA (q, k, v).

Stock BailingMoeV3KimiDeltaAttention invokes 3 separate ShortConvolution modules
(q_conv1d, k_conv1d, v_conv1d, each C=2048, K=4, activation='silu').
When paired with our fused KDA input projection (`[q, k, v, ...]`), the first 6144
channels are already contiguous `[T, 6144]`. This kernel processes all 6144 channels
in ONE Triton launch with strict `cu_seqlens` sequence-boundary isolation so packed
sequences never bleed across boundaries.
"""

from __future__ import annotations

from typing import Optional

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
    def _varlen_short_conv1d_silu_fwd_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        Y_ptr,
        CuSeqlens_ptr,
        stride_xt,
        stride_yt,
        C,
        HAS_BIAS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Specialized K=4 causal depthwise conv1d + SiLU with varlen cu_seqlens."""
        pid_seq = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c = tl.program_id(2)

        bos = tl.load(CuSeqlens_ptr + pid_seq)
        eos = tl.load(CuSeqlens_ptr + pid_seq + 1)
        seq_len = eos - bos
        t_start = pid_t * BLOCK_T
        if t_start >= seq_len:
            return

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        # Load K=4 depthwise weights [C, 4]
        w0 = tl.load(W_ptr + c_offs * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + c_offs * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + c_offs * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + c_offs * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(B_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros([BLOCK_C], dtype=tl.float32)

        t_offs = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_offs < seq_len
        global_t = (bos + t_offs).to(tl.int64)

        # Load 4 shifted taps strictly clamped to [bos, eos)
        x0 = tl.load(
            X_ptr + (global_t[:, None] - 3) * stride_xt + c_offs[None, :],
            mask=(t_offs[:, None] >= 3) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x1 = tl.load(
            X_ptr + (global_t[:, None] - 2) * stride_xt + c_offs[None, :],
            mask=(t_offs[:, None] >= 2) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x2 = tl.load(
            X_ptr + (global_t[:, None] - 1) * stride_xt + c_offs[None, :],
            mask=(t_offs[:, None] >= 1) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x3 = tl.load(
            X_ptr + global_t[:, None] * stride_xt + c_offs[None, :],
            mask=t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        z = bias[None, :] + x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]
        y = z * tl.sigmoid(z)

        tl.store(
            Y_ptr + global_t[:, None] * stride_yt + c_offs[None, :],
            y.to(X_ptr.dtype.element_ty),
            mask=t_mask[:, None] & c_mask[None, :],
        )

    @triton.jit
    def _varlen_short_conv1d_silu_bwd_dx_kernel(
        DY_ptr,
        X_ptr,
        W_ptr,
        B_ptr,
        DX_ptr,
        CuSeqlens_ptr,
        stride_dyt,
        stride_xt,
        stride_dxt,
        C,
        HAS_BIAS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Recomputing backward for K=4 causal depthwise conv1d + SiLU (exact dx, zero atomics)."""
        pid_seq = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c = tl.program_id(2)

        bos = tl.load(CuSeqlens_ptr + pid_seq)
        eos = tl.load(CuSeqlens_ptr + pid_seq + 1)
        seq_len = eos - bos
        t_start = pid_t * BLOCK_T
        if t_start >= seq_len:
            return

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        w0 = tl.load(W_ptr + c_offs * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + c_offs * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + c_offs * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + c_offs * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(B_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros([BLOCK_C], dtype=tl.float32)

        t_offs = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_offs < seq_len

        dx_acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)

        # dx[t] = sum_{d=0}^{3} w[3 - d] * dz[t + d]  for t + d < seq_len
        for d in tl.static_range(0, 4):
            td = t_offs + d
            td_mask = td < seq_len
            g_td = (bos + td).to(tl.int64)

            dy = tl.load(
                DY_ptr + g_td[:, None] * stride_dyt + c_offs[None, :],
                mask=td_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            # Recompute z[td] = bias + sum_k w[k] * x[td - (3 - k)]
            xa = tl.load(
                X_ptr + (g_td[:, None] - 3) * stride_xt + c_offs[None, :],
                mask=(td[:, None] >= 3) & td_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            xb = tl.load(
                X_ptr + (g_td[:, None] - 2) * stride_xt + c_offs[None, :],
                mask=(td[:, None] >= 2) & td_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            xc = tl.load(
                X_ptr + (g_td[:, None] - 1) * stride_xt + c_offs[None, :],
                mask=(td[:, None] >= 1) & td_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            xd = tl.load(
                X_ptr + g_td[:, None] * stride_xt + c_offs[None, :],
                mask=td_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            z = bias[None, :] + xa * w0[None, :] + xb * w1[None, :] + xc * w2[None, :] + xd * w3[None, :]
            sig = tl.sigmoid(z)
            dz = dy * sig * (1.0 + z * (1.0 - sig))

            w_tap = w3 if d == 0 else (w2 if d == 1 else (w1 if d == 2 else w0))
            dx_acc += dz * w_tap[None, :]

        global_t = (bos + t_offs).to(tl.int64)
        tl.store(
            DX_ptr + global_t[:, None] * stride_dxt + c_offs[None, :],
            dx_acc.to(X_ptr.dtype.element_ty),
            mask=t_mask[:, None] & c_mask[None, :],
        )


    @triton.jit
    def _varlen_qkv_split_short_conv1d_silu_fwd_kernel(
        X_ptr,  # [T, >= 3*C_part] strided view directly into fused KDA output (stride_xt = 10256!)
        W_ptr,  # [3*C_part, 4]
        B_ptr,  # [3*C_part]
        QOut_ptr,  # [T, C_part] contiguous!
        KOut_ptr,  # [T, C_part] contiguous!
        VOut_ptr,  # [T, C_part] contiguous!
        CuSeqlens_ptr,
        stride_xt,
        stride_qt,
        stride_kt,
        stride_vt,
        C_part,
        HAS_BIAS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-copy strided-read, contiguous-split-write 3-way K=4 ShortConv1d + SiLU.

        Reads Q/K/V directly from the strided `[T, 10256]` fused KDA projection output
        and writes directly to 3 contiguous `[T, 2048]` outputs (q, k, v), eliminating
        ALL hidden `.contiguous()` copies inside `fla.ops.kda.chunk_kda`'s `@input_guard`!
        """
        pid_seq = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c_all = tl.program_id(2)

        blocks_per_part = (C_part + BLOCK_C - 1) // BLOCK_C
        part_id = pid_c_all // blocks_per_part  # 0=Q, 1=K, 2=V
        pid_c = pid_c_all % blocks_per_part

        bos = tl.load(CuSeqlens_ptr + pid_seq)
        eos = tl.load(CuSeqlens_ptr + pid_seq + 1)
        seq_len = eos - bos
        t_start = pid_t * BLOCK_T
        if t_start >= seq_len:
            return

        c_local = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_local < C_part
        c_global = part_id * C_part + c_local

        w0 = tl.load(W_ptr + c_global * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + c_global * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + c_global * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + c_global * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(B_ptr + c_global, mask=c_mask, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros([BLOCK_C], dtype=tl.float32)

        t_offs = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_offs < seq_len
        global_t = (bos + t_offs).to(tl.int64)

        x0 = tl.load(
            X_ptr + (global_t[:, None] - 3) * stride_xt + c_global[None, :],
            mask=(t_offs[:, None] >= 3) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x1 = tl.load(
            X_ptr + (global_t[:, None] - 2) * stride_xt + c_global[None, :],
            mask=(t_offs[:, None] >= 2) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x2 = tl.load(
            X_ptr + (global_t[:, None] - 1) * stride_xt + c_global[None, :],
            mask=(t_offs[:, None] >= 1) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x3 = tl.load(
            X_ptr + global_t[:, None] * stride_xt + c_global[None, :],
            mask=t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        z = bias[None, :] + x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]
        y = (z * tl.sigmoid(z)).to(X_ptr.dtype.element_ty)

        if part_id == 0:
            tl.store(QOut_ptr + global_t[:, None] * stride_qt + c_local[None, :], y, mask=t_mask[:, None] & c_mask[None, :])
        elif part_id == 1:
            tl.store(KOut_ptr + global_t[:, None] * stride_kt + c_local[None, :], y, mask=t_mask[:, None] & c_mask[None, :])
        else:
            tl.store(VOut_ptr + global_t[:, None] * stride_vt + c_local[None, :], y, mask=t_mask[:, None] & c_mask[None, :])

    @triton.jit
    def _varlen_qkv_split_short_conv1d_silu_bwd_kernel(
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        X_ptr,  # [T, >= 3*C_part] strided view
        W_ptr,
        B_ptr,
        DX_ptr,  # [T, 3*C_part] contiguous (or strided view directly into d_fused!)
        CuSeqlens_ptr,
        stride_dqt,
        stride_dkt,
        stride_dvt,
        stride_xt,
        stride_dxt,
        C_part,
        HAS_BIAS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Recomputing backward reading contiguous (dq, dk, dv) and writing directly to dx."""
        pid_seq = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c_all = tl.program_id(2)

        blocks_per_part = (C_part + BLOCK_C - 1) // BLOCK_C
        part_id = pid_c_all // blocks_per_part
        pid_c = pid_c_all % blocks_per_part

        bos = tl.load(CuSeqlens_ptr + pid_seq)
        eos = tl.load(CuSeqlens_ptr + pid_seq + 1)
        seq_len = eos - bos
        t_start = pid_t * BLOCK_T
        if t_start >= seq_len:
            return

        c_local = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_local < C_part
        c_global = part_id * C_part + c_local

        w0 = tl.load(W_ptr + c_global * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + c_global * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + c_global * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + c_global * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(B_ptr + c_global, mask=c_mask, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros([BLOCK_C], dtype=tl.float32)

        t_offs = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_offs < seq_len
        dx_acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)

        for d in tl.static_range(0, 4):
            td = t_offs + d
            td_mask = td < seq_len
            g_td = (bos + td).to(tl.int64)

            if part_id == 0:
                dy = tl.load(DQ_ptr + g_td[:, None] * stride_dqt + c_local[None, :], mask=td_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            elif part_id == 1:
                dy = tl.load(DK_ptr + g_td[:, None] * stride_dkt + c_local[None, :], mask=td_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            else:
                dy = tl.load(DV_ptr + g_td[:, None] * stride_dvt + c_local[None, :], mask=td_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

            xa = tl.load(X_ptr + (g_td[:, None] - 3) * stride_xt + c_global[None, :], mask=(td[:, None] >= 3) & td_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            xb = tl.load(X_ptr + (g_td[:, None] - 2) * stride_xt + c_global[None, :], mask=(td[:, None] >= 2) & td_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            xc = tl.load(X_ptr + (g_td[:, None] - 1) * stride_xt + c_global[None, :], mask=(td[:, None] >= 1) & td_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            xd = tl.load(X_ptr + g_td[:, None] * stride_xt + c_global[None, :], mask=td_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

            z = bias[None, :] + xa * w0[None, :] + xb * w1[None, :] + xc * w2[None, :] + xd * w3[None, :]
            sig = tl.sigmoid(z)
            dz = dy * sig * (1.0 + z * (1.0 - sig))

            w_tap = w3 if d == 0 else (w2 if d == 1 else (w1 if d == 2 else w0))
            dx_acc += dz * w_tap[None, :]

        global_t = (bos + t_offs).to(tl.int64)
        tl.store(
            DX_ptr + global_t[:, None] * stride_dxt + c_global[None, :],
            dx_acc.to(X_ptr.dtype.element_ty),
            mask=t_mask[:, None] & c_mask[None, :],
        )


def _reference_varlen_short_conv1d_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor],
) -> torch.Tensor:
    """Exact PyTorch reference for causal depthwise conv1d + SiLU on `[T, C]`."""
    T, C = x.shape
    K = weight.shape[-1]
    w_conv = weight.view(C, 1, K)
    if cu_seqlens is None:
        xt = x.transpose(0, 1).unsqueeze(0)  # [1, C, T]
        z = F.conv1d(F.pad(xt, (K - 1, 0)), w_conv, bias=bias, groups=C)
        return F.silu(z.squeeze(0).transpose(0, 1))

    outs = []
    cu = cu_seqlens.tolist()
    for s in range(len(cu) - 1):
        bos, eos = cu[s], cu[s + 1]
        seg = x[bos:eos].transpose(0, 1).unsqueeze(0)
        z = F.conv1d(F.pad(seg, (K - 1, 0)), w_conv, bias=bias, groups=C)
        outs.append(F.silu(z.squeeze(0).transpose(0, 1)))
    return torch.cat(outs, dim=0)


class _FusedVarlenShortConv1dSiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        # x: [T, C], weight: [C, 4], bias: [C] or None, cu_seqlens: [N+1] int32
        x_c = x.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous() if bias is not None else torch.empty((1,), device=x.device, dtype=x.dtype)
        T, C = x_c.shape
        num_seqs = cu_seqlens.shape[0] - 1
        y = torch.empty_like(x_c)

        block_t = 64
        block_c = 64
        grid = (num_seqs, triton.cdiv(max_seqlen, block_t), triton.cdiv(C, block_c))
        _varlen_short_conv1d_silu_fwd_kernel[grid](
            x_c,
            w_c,
            b_c,
            y,
            cu_seqlens,
            x_c.stride(0),
            y.stride(0),
            C,
            HAS_BIAS=bias is not None,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=4,
        )
        ctx.save_for_backward(x_c, w_c, b_c, cu_seqlens)
        ctx.has_bias = bias is not None
        ctx.max_seqlen = max_seqlen
        ctx.num_seqs = num_seqs
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c, b_c, cu_seqlens = ctx.saved_tensors
        if ctx.needs_input_grad[1] or (ctx.has_bias and ctx.needs_input_grad[2]):
            # If conv weights are unfrozen (rare in LoRA), fall back to exact autograd for dw/db
            with torch.enable_grad():
                x_req = x_c.detach().requires_grad_(ctx.needs_input_grad[0])
                w_req = w_c.detach().requires_grad_(ctx.needs_input_grad[1])
                b_req = b_c.detach().requires_grad_(ctx.needs_input_grad[2]) if ctx.has_bias else None
                y_ref = _reference_varlen_short_conv1d_silu(x_req, w_req, b_req, cu_seqlens)
                grads = torch.autograd.grad(
                    y_ref,
                    [t for t in (x_req, w_req, b_req) if t is not None and t.requires_grad],
                    dy,
                )
            it = iter(grads)
            dx = next(it) if ctx.needs_input_grad[0] else None
            dw = next(it) if ctx.needs_input_grad[1] else None
            db = next(it) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
            return dx, dw, db, None, None

        dy_c = dy.contiguous()
        T, C = x_c.shape
        dx = torch.empty_like(x_c)
        block_t = 64
        block_c = 64
        grid = (ctx.num_seqs, triton.cdiv(ctx.max_seqlen, block_t), triton.cdiv(C, block_c))
        _varlen_short_conv1d_silu_bwd_dx_kernel[grid](
            dy_c,
            x_c,
            w_c,
            b_c,
            dx,
            cu_seqlens,
            dy_c.stride(0),
            x_c.stride(0),
            dx.stride(0),
            C,
            HAS_BIAS=ctx.has_bias,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return dx, None, None, None, None


class _FusedVarlenQKVSplitConv1dSiLUFn(torch.autograd.Function):
    """Zero-copy KDA QKV conv1d+SiLU: reads strided fused `[T, >=3*C]` and outputs 3 contiguous `[T, C]` tensors."""

    @staticmethod
    def forward(
        ctx,
        fused_in: torch.Tensor,  # [T, total_dim] with QKV in [:, :3*C_part]
        weight: torch.Tensor,  # [3*C_part, 4]
        bias: Optional[torch.Tensor],
        c_part: int,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ):
        T = fused_in.shape[0]
        w_c = weight.contiguous()
        b_c = bias.contiguous() if bias is not None else torch.empty((1,), device=fused_in.device, dtype=fused_in.dtype)
        num_seqs = cu_seqlens.shape[0] - 1

        q_out = torch.empty((T, c_part), device=fused_in.device, dtype=fused_in.dtype)
        k_out = torch.empty((T, c_part), device=fused_in.device, dtype=fused_in.dtype)
        v_out = torch.empty((T, c_part), device=fused_in.device, dtype=fused_in.dtype)

        block_t = 64
        block_c = 64
        grid = (num_seqs, triton.cdiv(max_seqlen, block_t), 3 * triton.cdiv(c_part, block_c))
        _varlen_qkv_split_short_conv1d_silu_fwd_kernel[grid](
            fused_in,
            w_c,
            b_c,
            q_out,
            k_out,
            v_out,
            cu_seqlens,
            fused_in.stride(0),
            q_out.stride(0),
            k_out.stride(0),
            v_out.stride(0),
            c_part,
            HAS_BIAS=bias is not None,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=4,
        )
        ctx.save_for_backward(fused_in, w_c, b_c, cu_seqlens)
        ctx.has_bias = bias is not None
        ctx.c_part = c_part
        ctx.max_seqlen = max_seqlen
        ctx.num_seqs = num_seqs
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        fused_in, w_c, b_c, cu_seqlens = ctx.saved_tensors
        T, total_dim = fused_in.shape
        c_part = ctx.c_part
        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        dv_c = dv.contiguous()

        # Allocate dx matching fused_in[:, :3*c_part] cleanly (zero extra scatter!)
        dx_qkv = torch.empty((T, 3 * c_part), device=fused_in.device, dtype=fused_in.dtype)
        block_t = 64
        block_c = 64
        grid = (ctx.num_seqs, triton.cdiv(ctx.max_seqlen, block_t), 3 * triton.cdiv(c_part, block_c))
        _varlen_qkv_split_short_conv1d_silu_bwd_kernel[grid](
            dq_c,
            dk_c,
            dv_c,
            fused_in,
            w_c,
            b_c,
            dx_qkv,
            cu_seqlens,
            dq_c.stride(0),
            dk_c.stride(0),
            dv_c.stride(0),
            fused_in.stride(0),
            dx_qkv.stride(0),
            c_part,
            HAS_BIAS=ctx.has_bias,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=4,
        )
        if total_dim == 3 * c_part:
            return dx_qkv, None, None, None, None, None
        # Zero tail columns if caller passed full fused tensor directly
        dx_full = torch.zeros((T, total_dim), device=fused_in.device, dtype=fused_in.dtype)
        dx_full[:, : 3 * c_part] = dx_qkv
        return dx_full, None, None, None, None, None


def fused_varlen_qkv_split_short_conv1d_silu(
    qkv_strided: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    c_part: int,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: Optional[int] = None,
):
    """Apply K=4 causal depthwise conv1d+SiLU on strided `[T, 3*c_part]` and return 3 contiguous `[T, c_part]` tensors."""
    T = qkv_strided.shape[0]
    K = weight.shape[-1]
    if HAS_TRITON and qkv_strided.is_cuda and K == 4 and qkv_strided.stride(-1) == 1 and qkv_strided.shape[1] == 3 * c_part:
        if cu_seqlens is None:
            cu_seqlens = torch.tensor([0, T], device=qkv_strided.device, dtype=torch.int32)
            max_seqlen = T
        elif max_seqlen is None:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        return _FusedVarlenQKVSplitConv1dSiLUFn.apply(
            qkv_strided,
            weight.view(3 * c_part, 4),
            bias,
            c_part,
            cu_seqlens,
            int(max_seqlen),
        )
    y = fused_varlen_short_conv1d_silu(qkv_strided, weight, bias, cu_seqlens, max_seqlen)
    q, k, v = y.split([c_part, c_part, c_part], dim=-1)
    return q.contiguous(), k.contiguous(), v.contiguous()


def fused_varlen_short_conv1d_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: Optional[int] = None,
) -> torch.Tensor:
    """Apply causal depthwise K=4 conv1d + SiLU on `[T, C]` with optional packed `cu_seqlens`."""
    T = x.shape[0]
    K = weight.shape[-1]
    if HAS_TRITON and x.is_cuda and K == 4:
        if cu_seqlens is None:
            cu_seqlens = torch.tensor([0, T], device=x.device, dtype=torch.int32)
            max_seqlen = T
        elif max_seqlen is None:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        return _FusedVarlenShortConv1dSiLUFn.apply(
            x,
            weight.view(x.shape[1], 4),
            bias,
            cu_seqlens,
            int(max_seqlen),
        )
    return _reference_varlen_short_conv1d_silu(x, weight, bias, cu_seqlens)

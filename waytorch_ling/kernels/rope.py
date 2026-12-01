"""Fused Triton Interleaved RoPE matching BailingMoeV3MultiLatentAttention exactly.

Stock `apply_rotary_pos_emb_interleave` does:
    q = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
    q_embed = (q * cos) + (rotate_half(q) * sin)

For each index i in [0, d//2), with q_even = q_in[2*i], q_odd = q_in[2*i + 1]:
    out[i]          = q_even * cos[i] - q_odd  * sin[i]
    out[i + d // 2] = q_odd  * cos[i] + q_even * sin[i]

This kernel performs de-interleaving + rotation in registers in ONE kernel launch
without intermediate transposes, reshapes, or concatenations.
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
    def _interleaved_rope_fwd_kernel(
        Q_ptr,
        K_ptr,
        Cos_ptr,
        Sin_ptr,
        QOut_ptr,
        KOut_ptr,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_cost,
        stride_qot,
        stride_qoh,
        stride_kot,
        stride_koh,
        H_Q: tl.constexpr,
        H_K: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, HALF_D)
        even_offs = offs * 2
        odd_offs = offs * 2 + 1

        cos = tl.load(Cos_ptr + t * stride_cost + offs)
        sin = tl.load(Sin_ptr + t * stride_cost + offs)

        # Rotate all Q heads for token t
        for h in range(H_Q):
            base_in = Q_ptr + t * stride_qt + h * stride_qh
            q_e = tl.load(base_in + even_offs)
            q_o = tl.load(base_in + odd_offs)

            out_0 = q_e * cos - q_o * sin
            out_1 = q_o * cos + q_e * sin

            base_out = QOut_ptr + t * stride_qot + h * stride_qoh
            tl.store(base_out + offs, out_0)
            tl.store(base_out + HALF_D + offs, out_1)

        # Rotate K heads (H_K == 1 in MLA) for token t
        for h in range(H_K):
            base_in = K_ptr + t * stride_kt + h * stride_kh
            k_e = tl.load(base_in + even_offs)
            k_o = tl.load(base_in + odd_offs)

            out_0 = k_e * cos - k_o * sin
            out_1 = k_o * cos + k_e * sin

            base_out = KOut_ptr + t * stride_kot + h * stride_koh
            tl.store(base_out + offs, out_0)
            tl.store(base_out + HALF_D + offs, out_1)

    @triton.jit
    def _interleaved_rope_bwd_kernel(
        DQOut_ptr,
        DKOut_ptr,
        Cos_ptr,
        Sin_ptr,
        DQ_ptr,
        DK_ptr,
        stride_dqot,
        stride_dqoh,
        stride_dkot,
        stride_dkoh,
        stride_cost,
        stride_dqt,
        stride_dqh,
        stride_dkt,
        stride_dkh,
        H_Q: tl.constexpr,
        H_K: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, HALF_D)
        even_offs = offs * 2
        odd_offs = offs * 2 + 1

        cos = tl.load(Cos_ptr + t * stride_cost + offs)
        sin = tl.load(Sin_ptr + t * stride_cost + offs)

        for h in range(H_Q):
            base_in = DQOut_ptr + t * stride_dqot + h * stride_dqoh
            d0 = tl.load(base_in + offs)
            d1 = tl.load(base_in + HALF_D + offs)

            dq_e = d0 * cos + d1 * sin
            dq_o = -d0 * sin + d1 * cos

            base_out = DQ_ptr + t * stride_dqt + h * stride_dqh
            tl.store(base_out + even_offs, dq_e)
            tl.store(base_out + odd_offs, dq_o)

        for h in range(H_K):
            base_in = DKOut_ptr + t * stride_dkot + h * stride_dkoh
            d0 = tl.load(base_in + offs)
            d1 = tl.load(base_in + HALF_D + offs)

            dk_e = d0 * cos + d1 * sin
            dk_o = -d0 * sin + d1 * cos

            base_out = DK_ptr + t * stride_dkt + h * stride_dkh
            tl.store(base_out + even_offs, dk_e)
            tl.store(base_out + odd_offs, dk_o)

    @triton.jit
    def _mla_rope_assemble_fwd_kernel(
        QIn_ptr,  # [T, H, D_NOPE + D_ROPE]
        KPV_ptr,  # [T, H, D_NOPE + D_V]
        KRot_ptr,  # [T, D_ROPE] (strided view directly from compressed_kv!)
        Cos_ptr,  # [T, D_ROPE]
        Sin_ptr,  # [T, D_ROPE]
        QOut_ptr,  # [T, H, D_NOPE + D_ROPE] contiguous
        KOut_ptr,  # [T, H, D_NOPE + D_ROPE] contiguous
        VOut_ptr,  # [T, H, D_V] contiguous
        stride_qin_t,
        stride_qin_h,
        stride_kpv_t,
        stride_kpv_h,
        stride_krot_t,
        stride_cos_t,
        stride_qo_t,
        stride_qo_h,
        stride_ko_t,
        stride_ko_h,
        stride_vo_t,
        stride_vo_h,
        H: tl.constexpr,
        D_NOPE: tl.constexpr,
        D_V: tl.constexpr,
        HALF_R: tl.constexpr,
    ):
        """Fused MLA interleaved-RoPE + Q/K/V contiguous assembly in ONE kernel (zero torch.cat!)."""
        t = tl.program_id(0).to(tl.int64)
        r_offs = tl.arange(0, HALF_R)
        even_r = r_offs * 2
        odd_r = r_offs * 2 + 1
        nope_offs = tl.arange(0, D_NOPE)
        v_offs = tl.arange(0, D_V)

        cos = tl.load(Cos_ptr + t * stride_cos_t + r_offs)
        sin = tl.load(Sin_ptr + t * stride_cos_t + r_offs)

        # Rotate shared k_rot ONCE per token and reuse across all H heads in registers!
        k_e = tl.load(KRot_ptr + t * stride_krot_t + even_r)
        k_o = tl.load(KRot_ptr + t * stride_krot_t + odd_r)
        k_rot_0 = k_e * cos - k_o * sin
        k_rot_1 = k_o * cos + k_e * sin

        for h in range(H):
            # Q: copy nope + rotate rope
            q_in_base = QIn_ptr + t * stride_qin_t + h * stride_qin_h
            q_out_base = QOut_ptr + t * stride_qo_t + h * stride_qo_h
            q_nope = tl.load(q_in_base + nope_offs)
            tl.store(q_out_base + nope_offs, q_nope)

            q_e = tl.load(q_in_base + D_NOPE + even_r)
            q_o = tl.load(q_in_base + D_NOPE + odd_r)
            tl.store(q_out_base + D_NOPE + r_offs, q_e * cos - q_o * sin)
            tl.store(q_out_base + D_NOPE + HALF_R + r_offs, q_o * cos + q_e * sin)

            # K & V: split k_pass_v -> write K = [k_pass, rotated k_rot] and contiguous V
            kpv_base = KPV_ptr + t * stride_kpv_t + h * stride_kpv_h
            k_out_base = KOut_ptr + t * stride_ko_t + h * stride_ko_h
            v_out_base = VOut_ptr + t * stride_vo_t + h * stride_vo_h

            k_nope = tl.load(kpv_base + nope_offs)
            v_val = tl.load(kpv_base + D_NOPE + v_offs)
            tl.store(k_out_base + nope_offs, k_nope)
            tl.store(k_out_base + D_NOPE + r_offs, k_rot_0)
            tl.store(k_out_base + D_NOPE + HALF_R + r_offs, k_rot_1)
            tl.store(v_out_base + v_offs, v_val)

    @triton.jit
    def _mla_rope_assemble_bwd_kernel(
        DQOut_ptr,  # [T, H, D_NOPE + D_ROPE]
        DKOut_ptr,  # [T, H, D_NOPE + D_ROPE]
        DVOut_ptr,  # [T, H, D_V]
        Cos_ptr,
        Sin_ptr,
        DQIn_ptr,  # [T, H, D_NOPE + D_ROPE]
        DKPV_ptr,  # [T, H, D_NOPE + D_V]
        DKRot_ptr,  # [T, D_ROPE]
        stride_dqo_t,
        stride_dqo_h,
        stride_dko_t,
        stride_dko_h,
        stride_dvo_t,
        stride_dvo_h,
        stride_cos_t,
        stride_dqi_t,
        stride_dqi_h,
        stride_dkpv_t,
        stride_dkpv_h,
        stride_dkr_t,
        H: tl.constexpr,
        D_NOPE: tl.constexpr,
        D_V: tl.constexpr,
        HALF_R: tl.constexpr,
    ):
        """Fused MLA assemble + inverse-RoPE backward (reduces d_k_rot across H heads in FP32 registers!)."""
        t = tl.program_id(0).to(tl.int64)
        r_offs = tl.arange(0, HALF_R)
        even_r = r_offs * 2
        odd_r = r_offs * 2 + 1
        nope_offs = tl.arange(0, D_NOPE)
        v_offs = tl.arange(0, D_V)

        cos = tl.load(Cos_ptr + t * stride_cos_t + r_offs)
        sin = tl.load(Sin_ptr + t * stride_cos_t + r_offs)
        cos_f = cos.to(tl.float32)
        sin_f = sin.to(tl.float32)

        dk_rot0_acc = tl.zeros([HALF_R], dtype=tl.float32)
        dk_rot1_acc = tl.zeros([HALF_R], dtype=tl.float32)

        for h in range(H):
            dqo_base = DQOut_ptr + t * stride_dqo_t + h * stride_dqo_h
            dqi_base = DQIn_ptr + t * stride_dqi_t + h * stride_dqi_h
            tl.store(dqi_base + nope_offs, tl.load(dqo_base + nope_offs))

            dq0 = tl.load(dqo_base + D_NOPE + r_offs)
            dq1 = tl.load(dqo_base + D_NOPE + HALF_R + r_offs)
            tl.store(dqi_base + D_NOPE + even_r, dq0 * cos + dq1 * sin)
            tl.store(dqi_base + D_NOPE + odd_r, -dq0 * sin + dq1 * cos)

            dko_base = DKOut_ptr + t * stride_dko_t + h * stride_dko_h
            dvo_base = DVOut_ptr + t * stride_dvo_t + h * stride_dvo_h
            dkpv_base = DKPV_ptr + t * stride_dkpv_t + h * stride_dkpv_h

            tl.store(dkpv_base + nope_offs, tl.load(dko_base + nope_offs))
            tl.store(dkpv_base + D_NOPE + v_offs, tl.load(dvo_base + v_offs))

            dk_rot0_acc += tl.load(dko_base + D_NOPE + r_offs).to(tl.float32)
            dk_rot1_acc += tl.load(dko_base + D_NOPE + HALF_R + r_offs).to(tl.float32)

        dk_e = (dk_rot0_acc * cos_f + dk_rot1_acc * sin_f).to(DKRot_ptr.dtype.element_ty)
        dk_o = (-dk_rot0_acc * sin_f + dk_rot1_acc * cos_f).to(DKRot_ptr.dtype.element_ty)
        tl.store(DKRot_ptr + t * stride_dkr_t + even_r, dk_e)
        tl.store(DKRot_ptr + t * stride_dkr_t + odd_r, dk_o)


def _interleaved_rope_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference for [T, H, D] tensors and [T, D] cos/sin."""
    half = q.shape[-1] // 2
    q_e, q_o = q[..., 0::2], q[..., 1::2]
    k_e, k_o = k[..., 0::2], k[..., 1::2]
    c = cos[:, None, :half]
    s = sin[:, None, :half]
    q_out = torch.cat([q_e * c - q_o * s, q_o * c + q_e * s], dim=-1)
    k_out = torch.cat([k_e * c - k_o * s, k_o * c + k_e * s], dim=-1)
    return q_out, k_out


class _FusedInterleavedRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        # q: [T, H_q, D], k: [T, H_k, D], cos/sin: [T, D]
        T, H_q, D = q.shape
        H_k = k.shape[1]
        half_d = D // 2

        q_out = torch.empty_like(q)
        k_out = torch.empty_like(k)

        cos_c = cos.contiguous()
        sin_c = sin.contiguous()

        _interleaved_rope_fwd_kernel[(T,)](
            q,
            k,
            cos_c,
            sin_c,
            q_out,
            k_out,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            cos_c.stride(0),
            q_out.stride(0),
            q_out.stride(1),
            k_out.stride(0),
            k_out.stride(1),
            H_Q=H_q,
            H_K=H_k,
            HALF_D=half_d,
            num_warps=4,
        )
        ctx.save_for_backward(cos_c, sin_c)
        ctx.H_q = H_q
        ctx.H_k = H_k
        ctx.half_d = half_d
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        T = dq_out.shape[0]
        dq = torch.empty_like(dq_out)
        dk = torch.empty_like(dk_out)

        _interleaved_rope_bwd_kernel[(T,)](
            dq_out,
            dk_out,
            cos_c,
            sin_c,
            dq,
            dk,
            dq_out.stride(0),
            dq_out.stride(1),
            dk_out.stride(0),
            dk_out.stride(1),
            cos_c.stride(0),
            dq.stride(0),
            dq.stride(1),
            dk.stride(0),
            dk.stride(1),
            H_Q=ctx.H_q,
            H_K=ctx.H_k,
            HALF_D=ctx.half_d,
            num_warps=4,
        )
        return dq, dk, None, None


class _FusedMLARoPEAssembleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,  # [T, H, D_NOPE + D_ROPE]
        k_pass_v: torch.Tensor,  # [T, H, D_NOPE + D_V]
        k_rot: torch.Tensor,  # [T, D_ROPE] (strided OK!)
        cos: torch.Tensor,  # [T, D_ROPE]
        sin: torch.Tensor,  # [T, D_ROPE]
        d_nope: int,
        d_v: int,
    ):
        T, H, d_qk = q_in.shape
        d_rope = d_qk - d_nope
        half_r = d_rope // 2

        q_out = torch.empty((T, H, d_qk), device=q_in.device, dtype=q_in.dtype)
        k_out = torch.empty((T, H, d_qk), device=q_in.device, dtype=q_in.dtype)
        v_out = torch.empty((T, H, d_v), device=q_in.device, dtype=q_in.dtype)

        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        _mla_rope_assemble_fwd_kernel[(T,)](
            q_in,
            k_pass_v,
            k_rot,
            cos_c,
            sin_c,
            q_out,
            k_out,
            v_out,
            q_in.stride(0),
            q_in.stride(1),
            k_pass_v.stride(0),
            k_pass_v.stride(1),
            k_rot.stride(0),
            cos_c.stride(0),
            q_out.stride(0),
            q_out.stride(1),
            k_out.stride(0),
            k_out.stride(1),
            v_out.stride(0),
            v_out.stride(1),
            H=H,
            D_NOPE=d_nope,
            D_V=d_v,
            HALF_R=half_r,
            num_warps=4,
        )
        ctx.save_for_backward(cos_c, sin_c)
        ctx.H = H
        ctx.d_nope = d_nope
        ctx.d_v = d_v
        ctx.half_r = half_r
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor, dv_out: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        T, H, d_qk = dq_out.shape
        d_nope = ctx.d_nope
        d_v = ctx.d_v
        d_rope = ctx.half_r * 2

        dqo_c = dq_out.contiguous()
        dko_c = dk_out.contiguous()
        dvo_c = dv_out.contiguous()

        dq_in = torch.empty((T, H, d_qk), device=dq_out.device, dtype=dq_out.dtype)
        dk_pv = torch.empty((T, H, d_nope + d_v), device=dq_out.device, dtype=dq_out.dtype)
        dk_rot = torch.empty((T, d_rope), device=dq_out.device, dtype=dq_out.dtype)

        _mla_rope_assemble_bwd_kernel[(T,)](
            dqo_c,
            dko_c,
            dvo_c,
            cos_c,
            sin_c,
            dq_in,
            dk_pv,
            dk_rot,
            dqo_c.stride(0),
            dqo_c.stride(1),
            dko_c.stride(0),
            dko_c.stride(1),
            dvo_c.stride(0),
            dvo_c.stride(1),
            cos_c.stride(0),
            dq_in.stride(0),
            dq_in.stride(1),
            dk_pv.stride(0),
            dk_pv.stride(1),
            dk_rot.stride(0),
            H=H,
            D_NOPE=d_nope,
            D_V=d_v,
            HALF_R=ctx.half_r,
            num_warps=4,
        )
        return dq_in, dk_pv, dk_rot, None, None, None, None


def fused_mla_rope_assemble(
    q_in: torch.Tensor,
    k_pass_v: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    d_nope: int,
    d_v: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused MLA interleaved RoPE + contiguous `(Q, K, V)` assembly with zero `torch.cat`."""
    d_rope = q_in.shape[-1] - d_nope
    is_pow2_nope = d_nope > 0 and (d_nope & (d_nope - 1) == 0)
    is_pow2_v = d_v > 0 and (d_v & (d_v - 1) == 0)
    is_pow2_hr = (d_rope // 2) > 0 and ((d_rope // 2) & ((d_rope // 2) - 1) == 0)
    if (
        HAS_TRITON
        and q_in.is_cuda
        and is_pow2_nope
        and is_pow2_v
        and is_pow2_hr
        and q_in.stride(-1) == 1
        and k_pass_v.stride(-1) == 1
        and k_rot.stride(-1) == 1
    ):
        return _FusedMLARoPEAssembleFn.apply(q_in, k_pass_v, k_rot, cos, sin, d_nope, d_v)

    # Exact fallback
    q_pass, q_rot = q_in.split([d_nope, d_rope], dim=-1)
    k_pass, v_out = k_pass_v.split([d_nope, d_v], dim=-1)
    q_rot_o, k_rot_o = fused_interleaved_rope(q_rot, k_rot.unsqueeze(1), cos, sin)
    q_out = torch.cat((q_pass, q_rot_o), dim=-1)
    k_out = torch.cat((k_pass, k_rot_o.expand(-1, q_in.shape[1], -1)), dim=-1)
    return q_out, k_out, v_out.contiguous()


def fused_interleaved_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply interleaved RoPE to `q: [T, H_q, D]` and `k: [T, H_k, D]` with `cos, sin: [T, D]`."""
    D = q.shape[-1]
    is_pow2_half = (D // 2) > 0 and ((D // 2) & ((D // 2) - 1) == 0)
    if HAS_TRITON and q.is_cuda and is_pow2_half and q.stride(-1) == 1 and k.stride(-1) == 1:
        return _FusedInterleavedRoPEFn.apply(q, k, cos, sin)
    return _interleaved_rope_reference(q, k, cos, sin)

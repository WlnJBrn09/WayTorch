"""Hopper Grouped MoE + Grouped LoRA Engine for Ling-3.0-tiny (128 experts, top-8).

Replaces stock `BailingMoeV3SparseMoeBlock`'s 128-iteration Python boolean-mask loop
(which triggers 256 CPU-GPU syncs and 1,152 tiny GEMMs per layer) with:
  - Zero-sync GPU int32 radix sort + Triton permute gather
  - PyTorch Hopper sm_90a CUTLASS WGMMA `torch._grouped_mm` for base + LoRA GEMMs
  - Fused in-place LoRA B epilogue + SwiGLU forward and activation-recomputing backward
  - Deterministic zero-atomic Triton weighted unpermute + exact router grad (`d_topk_weight`)
  - Exact empty-expert zero-masking in 2D x 2D weight-gradient grouped GEMMs
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .lora_dropout import (
    lora_dropout_a_dw,
    lora_dropout_a_fwd,
    lora_dropout_dx_add_,
    sample_dropout_seed,
    supports_fused_lora_dropout,
)
from .swiglu import fused_swiglu_bwd, fused_swiglu_fwd
from .triton_grouped_lora import (
    triton_moe_bwd_dgu_to_dhgu,
    triton_moe_fused_lora_add_inplace,
    triton_moe_fused_lora_b_swiglu_fwd,
    triton_moe_grouped_mm_2d2d_dw,
    triton_moe_grouped_mm_2d3d,
    triton_moe_skinny_n_grouped_mm,
)

from ..debug import debug_checkpoint

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _moe_permute_gather_kernel(
        X_ptr,
        SortedIdx_ptr,
        XPerm_ptr,
        InvIdx_ptr,
        stride_x,
        stride_xp,
        M,
        H,
        TOP_K: tl.constexpr,
        WRITE_INV: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Coarsened full-row permute gather: cuts 589K blocks -> 49K blocks on H100."""
        pid = tl.program_id(0)
        h_offs = tl.arange(0, BLOCK_H)
        mask = h_offs < H

        row_start = pid * ROWS_PER_PROG
        row_end = tl.minimum(row_start + ROWS_PER_PROG, M)
        for pos in range(row_start, row_end):
            orig_slot = tl.load(SortedIdx_ptr + pos)
            if WRITE_INV:
                tl.store(InvIdx_ptr + orig_slot.to(tl.int64), pos)

            tok_id = (orig_slot // TOP_K).to(tl.int64)
            val = tl.load(X_ptr + tok_id * stride_x + h_offs, mask=mask, other=0.0)
            tl.store(XPerm_ptr + pos.to(tl.int64) * stride_xp + h_offs, val, mask=mask)

    @triton.jit
    def _moe_permute_gather_bwd_kernel(
        DXPerm_ptr,
        InvIdx_ptr,
        DX_ptr,
        stride_dxp,
        stride_dx,
        H,
        TOP_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Full-row deterministic zero-atomic gather-sum: `dx[t] = sum_{j=0..TOP_K-1} dx_perm[inv_idx[t, j]]`."""
        tok_id = tl.program_id(0).to(tl.int64)
        h_offs = tl.arange(0, BLOCK_H)
        mask = h_offs < H

        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for j in tl.static_range(0, TOP_K):
            perm_pos = tl.load(InvIdx_ptr + tok_id * TOP_K + j).to(tl.int64)
            v = tl.load(DXPerm_ptr + perm_pos * stride_dxp + h_offs, mask=mask, other=0.0).to(tl.float32)
            acc += v

        tl.store(DX_ptr + tok_id * stride_dx + h_offs, acc.to(DX_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _moe_unpermute_weighted_add_kernel(
        OutPerm_ptr,
        InvIdx_ptr,
        Weights_ptr,
        Shared_ptr,
        Res_ptr,
        Y_ptr,
        stride_op,
        stride_sh,
        stride_res,
        stride_y,
        H,
        TOP_K: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_RES: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Full-row exact FP32 weighted reduction + fused shared expert + fused residual add!

        Eliminates 13.8 GB/step of separate `residual + mlp_out` HBM3 traffic across 23 MoE layers
        while preserving exact `(routed + shared) + residual` BF16 addition order.
        """
        tok_id = tl.program_id(0).to(tl.int64)
        h_offs = tl.arange(0, BLOCK_H)
        mask = h_offs < H

        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for j in tl.static_range(0, TOP_K):
            perm_pos = tl.load(InvIdx_ptr + tok_id * TOP_K + j).to(tl.int64)
            w = tl.load(Weights_ptr + tok_id * TOP_K + j).to(tl.float32)
            v = tl.load(OutPerm_ptr + perm_pos * stride_op + h_offs, mask=mask, other=0.0).to(tl.float32)
            acc += v * w

        out = acc.to(Y_ptr.dtype.element_ty)
        if HAS_SHARED:
            sh = tl.load(Shared_ptr + tok_id * stride_sh + h_offs, mask=mask, other=0.0)
            out = out + sh
        if HAS_RES:
            res = tl.load(Res_ptr + tok_id * stride_res + h_offs, mask=mask, other=0.0)
            out = res + out
        tl.store(Y_ptr + tok_id * stride_y + h_offs, out, mask=mask)

    @triton.jit
    def _moe_unpermute_weighted_bwd_kernel(
        DY_ptr,
        OutPerm_ptr,
        InvIdx_ptr,
        Weights_ptr,
        DOutPerm_ptr,
        DWeights_ptr,
        stride_dy,
        stride_op,
        stride_dop,
        H,
        TOP_K: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Single-pass backward computing both `d_out_perm` and exact FP32 `d_topk_weight`."""
        tok_id = tl.program_id(0).to(tl.int64)
        h_offs = tl.arange(0, BLOCK_H)
        mask = h_offs < H

        dy = tl.load(DY_ptr + tok_id * stride_dy + h_offs, mask=mask, other=0.0).to(tl.float32)

        for j in tl.static_range(0, TOP_K):
            perm_pos = tl.load(InvIdx_ptr + tok_id * TOP_K + j).to(tl.int64)
            w = tl.load(Weights_ptr + tok_id * TOP_K + j).to(tl.float32)

            d_op = (dy * w).to(DOutPerm_ptr.dtype.element_ty)
            tl.store(DOutPerm_ptr + perm_pos * stride_dop + h_offs, d_op, mask=mask)

            if COMPUTE_DW:
                op = tl.load(OutPerm_ptr + perm_pos * stride_op + h_offs, mask=mask, other=0.0).to(tl.float32)
                dw_j = tl.sum(dy * op, axis=0)
                tl.store(DWeights_ptr + tok_id * TOP_K + j, dw_j)

    @triton.jit
    def _moe_lora_b_add_swiglu_fwd_kernel(
        GUBase_ptr,
        LoraG_ptr,
        LoraU_ptr,
        MidOut_ptr,
        stride_gu,
        stride_lg,
        stride_lu,
        stride_mid,
        I,
        scale_g,
        scale_u,
        BLOCK_I: tl.constexpr,
    ):
        """In-place `gu_base += [scale_g * lora_g, scale_u * lora_u]` fused with `mid = silu(g) * u`."""
        row = tl.program_id(0).to(tl.int64)
        pid_i = tl.program_id(1)
        cols = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = cols < I

        g_base = tl.load(GUBase_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        u_base = tl.load(GUBase_ptr + row * stride_gu + I + cols, mask=mask, other=0.0).to(tl.float32)
        lg = tl.load(LoraG_ptr + row * stride_lg + cols, mask=mask, other=0.0).to(tl.float32)
        lu = tl.load(LoraU_ptr + row * stride_lu + cols, mask=mask, other=0.0).to(tl.float32)

        g_tot_raw = (g_base + scale_g * lg).to(GUBase_ptr.dtype.element_ty)
        u_tot_raw = (u_base + scale_u * lu).to(GUBase_ptr.dtype.element_ty)

        # Overwrite GUBase in-place so zero extra [T*k, 2*I] buffer is allocated
        tl.store(GUBase_ptr + row * stride_gu + cols, g_tot_raw, mask=mask)
        tl.store(GUBase_ptr + row * stride_gu + I + cols, u_tot_raw, mask=mask)

        g_f = g_tot_raw.to(tl.float32)
        silu_g = (g_f * tl.sigmoid(g_f)).to(GUBase_ptr.dtype.element_ty)
        mid = silu_g * u_tot_raw
        tl.store(MidOut_ptr + row * stride_mid + cols, mid, mask=mask)

    @triton.jit
    def _seeded_dropout_kernel(
        X_ptr,
        Out_ptr,
        n_elements,
        row_width,
        p,
        inv_keep,
        seed,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Stateless Philox dropout (the unfused LoRA dropout path; masks are regenerated from the seed).

        Element `(r, c)` of a row-major `[*, row_width]` tensor takes lane `c % 4` of the draw at counter
        `r * ceil(row_width / 4) + c // 4`: the mapping the fused LoRA dropout kernels use.
        """
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        row = offs // row_width
        col = offs % row_width
        r0, r1, r2, r3 = tl.rand4x(seed, (row * ((row_width + 3) // 4) + col // 4).to(tl.uint32))
        lane = col % 4
        rand_val = tl.where(lane == 0, r0, tl.where(lane == 1, r1, tl.where(lane == 2, r2, r3)))
        keep = rand_val >= p
        out = tl.where(keep, x * inv_keep, 0.0).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + offs, out, mask=mask)


def _seeded_dropout(
    x: torch.Tensor,
    p: float,
    seed: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply deterministic inverted dropout with probability `p` using `seed` (zero saved mask memory)."""
    if p <= 0.0:
        if out is not None and out is not x:
            out.copy_(x)
            return out
        return x
    if p >= 1.0:
        if out is not None:
            out.zero_()
            return out
        return torch.zeros_like(x)

    inv_keep = 1.0 / (1.0 - p)
    if HAS_TRITON and x.is_cuda:
        x_c = x.contiguous()
        n_elements = x_c.numel()
        if out is not None and out.is_contiguous() and out.shape == x_c.shape and out.dtype == x_c.dtype:
            y = out
        else:
            y = torch.empty_like(x_c)
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, 1024),)
            _seeded_dropout_kernel[grid](
                x_c,
                y,
                n_elements,
                x_c.shape[-1] if x_c.dim() > 0 else 1,
                float(p),
                float(inv_keep),
                int(seed),
                BLOCK_SIZE=1024,
                num_warps=4,
            )
        if out is not None and y is not out:
            out.copy_(y)
            return out
        return y

    gen = torch.Generator(device=x.device)
    gen.manual_seed(int(seed))
    keep = torch.rand(x.shape, device=x.device, dtype=torch.float32, generator=gen) >= p
    res = (x.float() * keep.to(torch.float32) * inv_keep).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _get_grouped_mm_op():
    """Resolve PyTorch's native grouped GEMM op across PyTorch 2.7/2.8/2.9+."""
    fn = getattr(torch, "_grouped_mm", None)
    if fn is not None:
        return fn
    fn = getattr(F, "grouped_mm", None)
    if fn is not None:
        return fn
    aten = getattr(getattr(torch, "ops", None), "aten", None)
    fn = getattr(aten, "_grouped_mm", None) if aten is not None else None
    if fn is not None:
        return getattr(fn, "default", fn)
    return None


# Before the CUTLASS upgrade in PyTorch 2.9 (pytorch/pytorch#157903), the sm90 2D x 2D grouped GEMM can hang
# when a group has K == 0, i.e. an expert that received no tokens (pytorch/pytorch#152668). Expert counts live
# on the GPU, so empty experts cannot be detected without a sync; older PyTorch uses the Triton kernel instead.
_GROUPED_MM_2D2D_HANDLES_EMPTY_GROUPS = torch.__version__ >= (2, 9)


def _next_power_of_2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


_EXPERT_IDS = {}


def moe_sort_by_expert(topk_idx: torch.Tensor, num_experts: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(sorted_idx, offs)`: slots grouped by expert, and each expert's int32 cumulative end offset.

    `torch.bincount` is not used because its CUDA kernel reads the input min/max back to the host
    (two syncs per MoE layer). A stable sort keeps each expert's tokens in ascending token order.
    """
    key = (num_experts, topk_idx.device)
    expert_ids = _EXPERT_IDS.get(key)
    if expert_ids is None:
        expert_ids = torch.arange(num_experts, device=topk_idx.device, dtype=torch.int32)
        _EXPERT_IDS[key] = expert_ids
    sorted_experts, sorted_idx = torch.sort(topk_idx.reshape(-1).to(torch.int32), stable=True)
    offs = torch.searchsorted(sorted_experts, expert_ids, right=True, out_int32=True)
    return sorted_idx, offs


def _ensure_tma_row_major(t: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Ensure 2D BF16 tensor satisfies Hopper TMA row-major 16-byte stride alignment with zero copy if already valid."""
    d = t.shape[1]
    rem = d & 7
    if rem == 0:
        if (
            t.stride(1) == 1
            and (t.stride(0) & 7) == 0
            and t.stride(0) >= max(1, d)
            and (t.data_ptr() & 15) == 0
        ):
            return t, 0
        return t.contiguous(), 0
    pad = 8 - rem
    return F.pad(t.contiguous(), (0, pad)), pad


def _grouped_mm_2d3d(
    mat_a: torch.Tensor,  # [M_total, K]
    mat_b: torch.Tensor,  # [E, K, N] (either contiguous or transpose(-2, -1) of [E, N, K])
    offs: torch.Tensor,  # [E] int32 cumulative end offsets
    use_grouped_mm: bool = True,
) -> torch.Tensor:
    """2D x 3D grouped GEMM dispatching to Hopper CUTLASS grouped_mm, zero-sync Triton, or CPU."""
    grouped_mm_op = _get_grouped_mm_op() if use_grouped_mm else None
    if grouped_mm_op is not None and mat_a.is_cuda and mat_a.dtype == torch.bfloat16:
        N = mat_b.shape[2]
        a_in, pad_k = _ensure_tma_row_major(mat_a)
        b_in = mat_b
        if pad_k > 0:
            b_in = F.pad(b_in.contiguous(), (0, 0, 0, pad_k))
        if (N & 7) != 0:
            pad_n = 8 - (N & 7)
            b_in = F.pad(b_in.contiguous(), (0, pad_n))
            out = grouped_mm_op(a_in, b_in, offs=offs)
            return out[:, :N].contiguous()
        s0, s1, s2 = b_in.stride()
        valid_rm = (s2 == 1) and ((s1 & 7) == 0) and ((s0 & 7) == 0) and ((b_in.data_ptr() & 15) == 0)
        valid_cm = (s1 == 1) and ((s2 & 7) == 0) and ((s0 & 7) == 0) and ((b_in.data_ptr() & 15) == 0)
        if not (valid_rm or valid_cm):
            b_in = b_in.contiguous()
        return grouped_mm_op(a_in, b_in, offs=offs)

    if HAS_TRITON and mat_a.is_cuda:
        return triton_moe_grouped_mm_2d3d(mat_a, mat_b, offs)

    # Pure PyTorch CPU fallback (offs is already on host memory; zero GPU sync)
    M_total = mat_a.shape[0]
    N = mat_b.shape[2]
    out = torch.empty((M_total, N), device=mat_a.device, dtype=mat_a.dtype)
    offs_list = offs.tolist()
    prev = 0
    for e, end in enumerate(offs_list):
        if end > prev:
            torch.mm(mat_a[prev:end], mat_b[e], out=out[prev:end])
        prev = end
    return out


def _grouped_mm_2d2d_dw(
    mat_a: torch.Tensor,  # [M_total, M_out] -> computes [E, M_out, N_out] = mat_a^T @ mat_b per group
    mat_b: torch.Tensor,  # [M_total, N_out]
    offs: torch.Tensor,  # [E] int32
    use_grouped_mm: bool = True,
) -> torch.Tensor:
    """2D^T x 2D grouped weight-gradient GEMM with zero-sync Triton fallback and empty-expert zero-masking."""
    E = offs.shape[0]
    M_out = mat_a.shape[1]
    N_out = mat_b.shape[1]

    use_grouped_mm = use_grouped_mm and _GROUPED_MM_2D2D_HANDLES_EMPTY_GROUPS
    grouped_mm_op = _get_grouped_mm_op() if use_grouped_mm else None
    if grouped_mm_op is not None and mat_a.is_cuda and mat_a.dtype == torch.bfloat16:
        a_in, pad_m = _ensure_tma_row_major(mat_a)
        b_in, pad_n = _ensure_tma_row_major(mat_b)
        out = grouped_mm_op(a_in.t(), b_in, offs=offs)
        if pad_m > 0 or pad_n > 0:
            out = out[:, :M_out, :N_out].contiguous()
        empty = torch.diff(offs, prepend=offs.new_zeros(1)).eq(0).view(E, 1, 1)
        return out.masked_fill_(empty, 0)

    if HAS_TRITON and mat_a.is_cuda:
        return triton_moe_grouped_mm_2d2d_dw(mat_a, mat_b, offs)

    # Pure PyTorch CPU fallback
    out = torch.zeros((E, M_out, N_out), device=mat_a.device, dtype=mat_a.dtype)
    offs_list = offs.tolist()
    prev = 0
    for e, end in enumerate(offs_list):
        if end > prev:
            torch.mm(mat_a[prev:end].t(), mat_b[prev:end], out=out[e])
        prev = end
    return out


def _skinny_grouped_mm(
    X: torch.Tensor,
    W: torch.Tensor,
    offs: torch.Tensor,
    w_transposed: bool,
    use_triton_skinny: bool,
    use_grouped_mm: bool,
    scale: float = 1.0,
) -> torch.Tensor:
    """Dispatch skinny-N grouped GEMM (`R <= 64`) to Hopper Triton or `torch._grouped_mm`."""
    R = W.shape[1] if w_transposed else W.shape[2]
    if use_triton_skinny and HAS_TRITON and X.is_cuda and X.dtype == torch.bfloat16 and R <= 64 and X.stride(1) == 1:
        return triton_moe_skinny_n_grouped_mm(X, W, offs, w_transposed=w_transposed, scale=scale)
    W_eff = W.transpose(1, 2) if w_transposed else W
    out = _grouped_mm_2d3d(X, W_eff, offs, use_grouped_mm)
    if scale != 1.0:
        out.mul_(scale)
    return out


def moe_permute_gather(
    x: torch.Tensor,
    sorted_idx: torch.Tensor,
    top_k: int,
    compute_inv: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Permute tokens `[T, H]` -> `[T * top_k, H]` without materializing `repeat_interleave`."""
    T, H = x.shape
    M = sorted_idx.shape[0]
    if HAS_TRITON and x.is_cuda and H <= 4096:
        x_c = x.contiguous()
        s_c = sorted_idx.contiguous()
        x_perm = torch.empty((M, H), device=x.device, dtype=x.dtype)
        inv_idx = (
            torch.empty((M,), device=x.device, dtype=torch.int32)
            if compute_inv
            else torch.empty((1,), device=x.device, dtype=torch.int32)
        )
        block_h = _next_power_of_2(H)
        num_warps = 4 if block_h <= 1024 else 8
        rows_per_prog = 4
        grid = (triton.cdiv(M, rows_per_prog),)
        _moe_permute_gather_kernel[grid](
            x_c,
            s_c,
            x_perm,
            inv_idx,
            x_c.stride(0),
            x_perm.stride(0),
            M,
            H,
            TOP_K=top_k,
            WRITE_INV=compute_inv,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return x_perm, (inv_idx.view(T, top_k) if compute_inv else None)

    tok_ids = torch.div(sorted_idx, top_k, rounding_mode="floor").long()
    x_perm = x.index_select(0, tok_ids)
    inv_idx = None
    if compute_inv:
        inv_idx = torch.empty((M,), device=x.device, dtype=torch.int32)
        inv_idx.scatter_(
            0,
            sorted_idx.long(),
            torch.arange(M, device=x.device, dtype=torch.int32),
        )
        inv_idx = inv_idx.view(T, top_k)
    return x_perm, inv_idx


def moe_permute_gather_bwd(
    dx_perm: torch.Tensor,
    inv_idx: torch.Tensor,
) -> torch.Tensor:
    """Deterministic zero-atomic gather-sum `[T * top_k, H]` -> `[T, H]`."""
    T, top_k = inv_idx.shape
    H = dx_perm.shape[1]
    if HAS_TRITON and dx_perm.is_cuda and H <= 4096:
        dxp_c = dx_perm.contiguous()
        inv_c = inv_idx.contiguous()
        dx = torch.empty((T, H), device=dx_perm.device, dtype=dx_perm.dtype)
        block_h = _next_power_of_2(H)
        num_warps = 4 if block_h <= 1024 else 8
        _moe_permute_gather_bwd_kernel[(T,)](
            dxp_c,
            inv_c,
            dx,
            dxp_c.stride(0),
            dx.stride(0),
            H,
            TOP_K=top_k,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return dx

    gathered = dx_perm.index_select(0, inv_idx.reshape(-1).long()).view(T, top_k, H)
    return gathered.float().sum(dim=1).to(dx_perm.dtype)


def moe_unpermute_weighted(
    out_perm: torch.Tensor,
    inv_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    shared_out: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weighted unpermute in FP32 cast to input dtype + optional fused shared expert & residual add."""
    T, top_k = inv_idx.shape
    H = out_perm.shape[1]
    if HAS_TRITON and out_perm.is_cuda and H <= 4096:
        op_c = out_perm.contiguous()
        inv_c = inv_idx.contiguous()
        w_c = topk_weight.contiguous()
        sh_c = shared_out.contiguous() if shared_out is not None else torch.empty((1,), device=out_perm.device, dtype=out_perm.dtype)
        res_c = residual.contiguous() if residual is not None else torch.empty((1,), device=out_perm.device, dtype=out_perm.dtype)
        y = torch.empty((T, H), device=out_perm.device, dtype=out_perm.dtype)
        block_h = _next_power_of_2(H)
        num_warps = 4 if block_h <= 1024 else 8
        _moe_unpermute_weighted_add_kernel[(T,)](
            op_c,
            inv_c,
            w_c,
            sh_c,
            res_c,
            y,
            op_c.stride(0),
            sh_c.stride(0) if shared_out is not None else 0,
            res_c.stride(0) if residual is not None else 0,
            y.stride(0),
            H,
            TOP_K=top_k,
            HAS_SHARED=shared_out is not None,
            HAS_RES=residual is not None,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return y

    gathered = out_perm.index_select(0, inv_idx.reshape(-1).long()).view(T, top_k, H)
    y = (gathered.float() * topk_weight.float().unsqueeze(-1)).sum(dim=1).to(out_perm.dtype)
    if shared_out is not None:
        y = y + shared_out
    if residual is not None:
        y = residual + y
    return y


def moe_unpermute_weighted_bwd(
    dy: torch.Tensor,
    out_perm: Optional[torch.Tensor],
    inv_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    compute_dw: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute `d_out_perm` and exact FP32 `d_topk_weight` in a single pass."""
    T, top_k = inv_idx.shape
    H = dy.shape[1]
    M = T * top_k
    if HAS_TRITON and dy.is_cuda and H <= 4096:
        dy_c = dy.contiguous()
        op_c = out_perm.contiguous() if (compute_dw and out_perm is not None) else torch.empty((1,), device=dy.device, dtype=dy.dtype)
        inv_c = inv_idx.contiguous()
        w_c = topk_weight.contiguous()
        d_out_perm = torch.empty((M, H), device=dy.device, dtype=dy.dtype)
        d_weights = (
            torch.empty((T, top_k), device=dy.device, dtype=torch.float32)
            if compute_dw
            else torch.empty((1,), device=dy.device, dtype=torch.float32)
        )
        block_h = _next_power_of_2(H)
        num_warps = 4 if block_h <= 1024 else 8
        _moe_unpermute_weighted_bwd_kernel[(T,)](
            dy_c,
            op_c,
            inv_c,
            w_c,
            d_out_perm,
            d_weights,
            dy_c.stride(0),
            op_c.stride(0) if (compute_dw and out_perm is not None) else 0,
            d_out_perm.stride(0),
            H,
            TOP_K=top_k,
            COMPUTE_DW=compute_dw,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return d_out_perm, (d_weights.to(topk_weight.dtype) if compute_dw else None)

    # Pure PyTorch fallback
    d_out_perm = torch.empty((M, H), device=dy.device, dtype=dy.dtype)
    scaled_dy = (dy.float().unsqueeze(1) * topk_weight.float().unsqueeze(-1)).to(dy.dtype)
    d_out_perm.index_copy_(0, inv_idx.reshape(-1).long(), scaled_dy.reshape(M, H))
    d_weights = None
    if compute_dw and out_perm is not None:
        gathered = out_perm.index_select(0, inv_idx.reshape(-1).long()).view(T, top_k, H)
        d_weights = (gathered.float() * dy.float().unsqueeze(1)).sum(dim=-1).to(topk_weight.dtype)
    return d_out_perm, d_weights


class _WayTorchGroupedMoELoRAFn(torch.autograd.Function):
    """End-to-end Hopper Grouped MoE + Grouped LoRA forward and backward.

    Base weights:
      - `W_gate_up`: [E, 2*I, H] (frozen BF16)
      - `W_down`:    [E, H, I]   (frozen BF16)
    Optional LoRA weights (all 128 experts packed into 3D tensors):
      - `A_gate_up`: [E, 2*r_gu, H] (first r_gu = gate, second r_gu = up)
      - `B_gate`:    [E, I, r_gu]
      - `B_up`:      [E, I, r_gu]
      - `A_down`:    [E, r_down, I]
      - `B_down`:    [E, H, r_down]
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,  # [T, H]
        topk_idx: torch.Tensor,  # [T, top_k] int64/int32
        topk_weight: torch.Tensor,  # [T, top_k] fp32
        shared_out: Optional[torch.Tensor],  # [T, H] or None
        residual: Optional[torch.Tensor],  # [T, H] or None (fused into unpermute!)
        W_gate_up: torch.Tensor,  # [E, 2*I, H]
        W_down: torch.Tensor,  # [E, H, I]
        A_gate_up: Optional[torch.Tensor],  # [E, 2*r_gu, H]
        B_gate: Optional[torch.Tensor],  # [E, I, r_gu]
        B_up: Optional[torch.Tensor],  # [E, I, r_gu]
        A_down: Optional[torch.Tensor],  # [E, r_down, I]
        B_down: Optional[torch.Tensor],  # [E, H, r_down]
        scale_gate: float,
        scale_up: float,
        scale_down: float,
        dropout_gate: float,
        dropout_up: float,
        dropout_down: float,
        training: bool,
        use_grouped_mm: bool,
        use_fused_epilogue: bool,
        use_triton_skinny: bool,
        recompute_down_for_router_grad: bool,
        debug_label: str = "MoE",
    ) -> torch.Tensor:
        T, H = x.shape
        top_k = topk_idx.shape[1]
        E = W_gate_up.shape[0]
        I = W_down.shape[2]
        fused_gu = False
        fused_down = False
        bits_gu = None
        bits_down = None

        p_gate = float(dropout_gate) if training else 0.0
        p_up = float(dropout_up) if training else 0.0
        p_down = float(dropout_down) if training else 0.0
        seed_gu = 0
        seed_down = 0

        sorted_idx, offs = moe_sort_by_expert(topk_idx, E)

        # Permute tokens [T, H] -> [T * top_k, H] + build inv_idx [T, top_k]
        x_perm, inv_idx = moe_permute_gather(x, sorted_idx, top_k, compute_inv=True)

        debug_checkpoint(f"forward: {debug_label} routing sort + permute gather")

        # 1) Gate+Up grouped base GEMM: [M, H] @ [E, H, 2*I] -> [M, 2*I]
        gu = _grouped_mm_2d3d(x_perm, W_gate_up.transpose(1, 2), offs, use_grouped_mm)
        debug_checkpoint(f"forward: {debug_label} gate/up base grouped_mm")

        # 2) Gate+Up grouped LoRA + SwiGLU (Tensor-Core fused epilogue eliminates lora_g & lora_u HBM traffic!)
        h_gu = None
        if A_gate_up is not None and B_gate is not None and B_up is not None:
            r_gu = B_gate.shape[2]
            # Gate and up share one fused launch (gate masks from seed_gu, up from seed_gu + 1) when their
            # dropout probabilities match, as with a single PEFT `lora_dropout`.
            fused_gu = p_gate == p_up and use_triton_skinny and supports_fused_lora_dropout(x_perm, r_gu)
            if p_gate > 0.0 and fused_gu:
                seed_gu = sample_dropout_seed()
                h_gu, bits_gu = lora_dropout_a_fwd(x_perm, A_gate_up, 2, r_gu, seed_gu, p_gate, offs=offs)
            elif p_gate > 0.0 or p_up > 0.0:
                seed_gu = sample_dropout_seed()
                x_perm_gate = _seeded_dropout(x_perm, p_gate, seed_gu)
                x_perm_up = _seeded_dropout(x_perm, p_up, seed_gu + 1)
                h_g = _skinny_grouped_mm(
                    x_perm_gate, A_gate_up[:, :r_gu, :], offs, True, use_triton_skinny, use_grouped_mm
                )
                h_u = _skinny_grouped_mm(
                    x_perm_up, A_gate_up[:, r_gu:, :], offs, True, use_triton_skinny, use_grouped_mm
                )
                h_gu = torch.cat([h_g, h_u], dim=-1)
            else:
                h_gu = _skinny_grouped_mm(x_perm, A_gate_up, offs, True, use_triton_skinny, use_grouped_mm)

            if use_fused_epilogue and HAS_TRITON and gu.is_cuda and gu.dtype == torch.bfloat16 and r_gu <= 64:
                mid = triton_moe_fused_lora_b_swiglu_fwd(
                    gu,
                    h_gu,
                    B_gate.contiguous(),
                    B_up.contiguous(),
                    offs,
                    scale_gate,
                    scale_up,
                )
            else:
                h_g = h_gu[:, :r_gu]
                h_u = h_gu[:, r_gu:]
                lora_g = _grouped_mm_2d3d(h_g, B_gate.transpose(1, 2), offs, use_grouped_mm)
                lora_u = _grouped_mm_2d3d(h_u, B_up.transpose(1, 2), offs, use_grouped_mm)
                gu[:, :I].add_(lora_g, alpha=scale_gate)
                gu[:, I:].add_(lora_u, alpha=scale_up)
                mid = fused_swiglu_fwd(gu)
        else:
            mid = fused_swiglu_fwd(gu)
        debug_checkpoint(f"forward: {debug_label} gate/up LoRA + SwiGLU")

        # 3) Down grouped base GEMM + Down grouped LoRA (in-place Tensor-Core epilogue eliminates 402 MB lora_down!)
        out_perm = _grouped_mm_2d3d(mid, W_down.transpose(1, 2), offs, use_grouped_mm)
        h_down = None
        if A_down is not None and B_down is not None:
            r_down = B_down.shape[2]
            fused_down = use_triton_skinny and supports_fused_lora_dropout(mid, r_down)
            if p_down > 0.0:
                seed_down = sample_dropout_seed()
            if p_down > 0.0 and fused_down:
                h_down, bits_down = lora_dropout_a_fwd(mid, A_down, 1, r_down, seed_down, p_down, offs=offs)
            else:
                mid_for_lora = _seeded_dropout(mid, p_down, seed_down) if p_down > 0.0 else mid
                h_down = _skinny_grouped_mm(mid_for_lora, A_down, offs, True, use_triton_skinny, use_grouped_mm)
            if use_fused_epilogue and HAS_TRITON and out_perm.is_cuda and out_perm.dtype == torch.bfloat16 and r_down <= 64:
                triton_moe_fused_lora_add_inplace(
                    out_perm,
                    h_down,
                    B_down,
                    offs,
                    scale=scale_down,
                    w_transposed=True,
                )
            else:
                lora_down = _grouped_mm_2d3d(h_down, B_down.transpose(1, 2), offs, use_grouped_mm)
                out_perm.add_(lora_down, alpha=scale_down)

        debug_checkpoint(f"forward: {debug_label} down base grouped_mm + down LoRA")

        # 4) Weighted unpermute + optional fused shared expert & residual add
        y = moe_unpermute_weighted(out_perm, inv_idx, topk_weight, shared_out, residual)
        debug_checkpoint(f"forward: {debug_label} weighted unpermute")

        # Save minimal tensors (NEVER save x_perm, mid, or separate h_g/h_u!)
        need_router_grad = bool(ctx.needs_input_grad is not None and ctx.needs_input_grad[2])
        save_out_perm = out_perm if (need_router_grad and not recompute_down_for_router_grad) else None
        ctx.save_for_backward(
            x,
            sorted_idx,
            inv_idx,
            offs,
            topk_weight,
            gu,
            h_gu,
            h_down,
            save_out_perm,
            bits_gu,
            bits_down,
            W_gate_up,
            W_down,
            A_gate_up,
            B_gate,
            B_up,
            A_down,
            B_down,
        )
        ctx.top_k = top_k
        ctx.has_shared = shared_out is not None
        ctx.has_residual = residual is not None
        ctx.scale_gate = scale_gate
        ctx.scale_up = scale_up
        ctx.scale_down = scale_down
        ctx.p_gate = p_gate
        ctx.p_up = p_up
        ctx.p_down = p_down
        ctx.seed_gu = seed_gu
        ctx.seed_down = seed_down
        ctx.fused_gu = fused_gu
        ctx.fused_down = fused_down
        ctx.use_grouped_mm = use_grouped_mm
        ctx.use_fused_epilogue = use_fused_epilogue
        ctx.use_triton_skinny = use_triton_skinny
        ctx.recompute_down_for_router_grad = recompute_down_for_router_grad
        ctx.debug_label = debug_label
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (
            x,
            sorted_idx,
            inv_idx,
            offs,
            topk_weight,
            gu,
            h_gu,
            h_down,
            saved_out_perm,
            bits_gu,
            bits_down,
            W_gate_up,
            W_down,
            A_gate_up,
            B_gate,
            B_up,
            A_down,
            B_down,
        ) = ctx.saved_tensors

        use_gmm = ctx.use_grouped_mm
        use_epi = ctx.use_fused_epilogue
        use_skinny = ctx.use_triton_skinny
        I = W_down.shape[2]
        dbg = f"backward: {ctx.debug_label}"
        debug_checkpoint(f"{dbg} start (all downstream backward work done)")
        # Note input indices shifted by +1 from index 4 onward because `residual` is input 4:
        # 0:x, 1:topk_idx, 2:topk_weight, 3:shared_out, 4:residual,
        # 5:W_gate_up, 6:W_down, 7:A_gate_up, 8:B_gate, 9:B_up, 10:A_down, 11:B_down
        need_d_topk_weight = ctx.needs_input_grad[2]
        need_d_shared = ctx.has_shared and ctx.needs_input_grad[3]
        need_d_residual = ctx.has_residual and ctx.needs_input_grad[4]

        # If router grad is needed and out_perm wasn't saved, recompute down_proj from mid
        mid_recomputed = None
        out_perm_for_bwd = saved_out_perm
        if need_d_topk_weight and out_perm_for_bwd is None:
            mid_recomputed = fused_swiglu_fwd(gu)
            out_perm_for_bwd = _grouped_mm_2d3d(mid_recomputed, W_down.transpose(1, 2), offs, use_gmm)
            if A_down is not None and B_down is not None:
                if use_epi and HAS_TRITON and out_perm_for_bwd.is_cuda and out_perm_for_bwd.dtype == torch.bfloat16 and B_down.shape[2] <= 64:
                    triton_moe_fused_lora_add_inplace(
                        out_perm_for_bwd, h_down, B_down, offs, scale=ctx.scale_down, w_transposed=True
                    )
                else:
                    lora_down = _grouped_mm_2d3d(h_down, B_down.transpose(1, 2), offs, use_gmm)
                    out_perm_for_bwd.add_(lora_down, alpha=ctx.scale_down)

        # 1) Unpermute backward -> d_out_perm [M, H] and exact FP32 d_topk_weight [T, top_k]
        d_out_perm, d_topk_weight = moe_unpermute_weighted_bwd(
            dy,
            out_perm_for_bwd,
            inv_idx,
            topk_weight,
            compute_dw=need_d_topk_weight,
        )
        d_shared = dy if need_d_shared else None
        d_residual = dy if need_d_residual else None
        debug_checkpoint(f"{dbg} down recompute for router grad + weighted unpermute bwd")

        # 2) Down proj backward: d_mid = d_out_perm @ W_down + scale_down * (d_out_perm @ B_down) @ A_down
        d_mid = _grouped_mm_2d3d(d_out_perm, W_down, offs, use_gmm)
        debug_checkpoint(f"{dbg} down base dgrad grouped_mm")
        d_W_down = None
        d_A_down = None
        d_B_down = None
        d_h_down = None

        if A_down is not None and B_down is not None:
            if ctx.needs_input_grad[11]:  # B_down
                d_B_down = _grouped_mm_2d2d_dw(d_out_perm, h_down, offs, use_gmm)
                if ctx.scale_down != 1.0:
                    d_B_down.mul_(ctx.scale_down)
                debug_checkpoint(f"{dbg} B_down wgrad grouped_mm (2d x 2d)")

            if (
                ctx.needs_input_grad[10]
                or ctx.needs_input_grad[0]
                or ctx.needs_input_grad[5]
                or ctx.needs_input_grad[7]
                or ctx.needs_input_grad[8]
                or ctx.needs_input_grad[9]
            ):
                d_h_down = _skinny_grouped_mm(
                    d_out_perm, B_down, offs, False, use_skinny, use_gmm, scale=ctx.scale_down
                )
                if ctx.p_down > 0.0 and ctx.fused_down:
                    lora_dropout_dx_add_(d_mid, d_h_down, A_down, 1, A_down.shape[1], ctx.p_down, bits_down, offs=offs)
                elif ctx.p_down > 0.0:
                    d_mid_lora = _grouped_mm_2d3d(d_h_down, A_down, offs, use_gmm)
                    _seeded_dropout(d_mid_lora, ctx.p_down, ctx.seed_down, out=d_mid_lora)
                    d_mid.add_(d_mid_lora)
                elif use_epi and HAS_TRITON and d_mid.is_cuda and d_mid.dtype == torch.bfloat16 and A_down.shape[1] <= 64:
                    triton_moe_fused_lora_add_inplace(
                        d_mid, d_h_down, A_down, offs, scale=1.0, w_transposed=False
                    )
                else:
                    d_mid.add_(_grouped_mm_2d3d(d_h_down, A_down, offs, use_gmm))
                debug_checkpoint(f"{dbg} down LoRA dgrad (dropout={ctx.p_down > 0.0})")

        # 3) Fused SwiGLU backward (recomputes `mid` in the same kernel pass if needed!)
        need_mid = (A_down is not None and ctx.needs_input_grad[10]) or ctx.needs_input_grad[6]
        recompute_mid_now = need_mid and (mid_recomputed is None)
        d_gu, mid_from_bwd = fused_swiglu_bwd(d_mid, gu, recompute_h=recompute_mid_now)
        if mid_from_bwd is not None:
            mid_recomputed = mid_from_bwd
        debug_checkpoint(f"{dbg} SwiGLU bwd")

        if ctx.needs_input_grad[6]:  # W_down (usually frozen)
            d_W_down = _grouped_mm_2d2d_dw(d_out_perm, mid_recomputed, offs, use_gmm)

        if A_down is not None and ctx.needs_input_grad[10] and d_h_down is not None:
            if ctx.fused_down:
                r_down = A_down.shape[1]
                d_A_down = lora_dropout_a_dw(d_h_down, mid_recomputed, 1, r_down, ctx.p_down, bits_down, offs=offs)
            else:
                mid_for_lora = _seeded_dropout(mid_recomputed, ctx.p_down, ctx.seed_down)
                d_A_down = _grouped_mm_2d2d_dw(d_h_down, mid_for_lora, offs, use_gmm)
            debug_checkpoint(f"{dbg} W_down / A_down wgrad grouped_mm (2d x 2d)")

        # 4) Gate+Up proj backward (zero-copy strided slices dg/du/h_g/h_u + in-place Triton LoRA dx add!)
        d_x_perm = _grouped_mm_2d3d(d_gu, W_gate_up, offs, use_gmm) if ctx.needs_input_grad[0] else None
        debug_checkpoint(f"{dbg} gate/up base dgrad grouped_mm")
        d_W_gate_up = None
        d_A_gate_up = None
        d_B_gate = None
        d_B_up = None

        need_x_perm = ctx.needs_input_grad[5] or (A_gate_up is not None and ctx.needs_input_grad[7] and not ctx.fused_gu)
        x_perm = None
        if need_x_perm:
            x_perm, _ = moe_permute_gather(x, sorted_idx, ctx.top_k, compute_inv=False)

        if ctx.needs_input_grad[5]:  # W_gate_up (usually frozen)
            d_W_gate_up = _grouped_mm_2d2d_dw(d_gu, x_perm, offs, use_gmm)

        if A_gate_up is not None and B_gate is not None and B_up is not None:
            r_gu = B_gate.shape[2]
            dg = d_gu[:, :I]
            du = d_gu[:, I:]
            h_g = h_gu[:, :r_gu]
            h_u = h_gu[:, r_gu:]

            if ctx.needs_input_grad[8]:  # B_gate
                d_B_gate = _grouped_mm_2d2d_dw(dg, h_g, offs, use_gmm)
                if ctx.scale_gate != 1.0:
                    d_B_gate.mul_(ctx.scale_gate)

            if ctx.needs_input_grad[9]:  # B_up
                d_B_up = _grouped_mm_2d2d_dw(du, h_u, offs, use_gmm)
                if ctx.scale_up != 1.0:
                    d_B_up.mul_(ctx.scale_up)
            debug_checkpoint(f"{dbg} x_perm regather + B_gate / B_up wgrad grouped_mm (2d x 2d)")

            if ctx.needs_input_grad[7] or ctx.needs_input_grad[0]:
                if use_skinny and HAS_TRITON and d_gu.is_cuda and d_gu.dtype == torch.bfloat16 and r_gu <= 64:
                    d_h_gu = triton_moe_bwd_dgu_to_dhgu(
                        d_gu, B_gate.contiguous(), B_up.contiguous(), offs, ctx.scale_gate, ctx.scale_up
                    )
                else:
                    d_hg = _skinny_grouped_mm(dg, B_gate, offs, False, use_skinny, use_gmm, scale=ctx.scale_gate)
                    d_hu = _skinny_grouped_mm(du, B_up, offs, False, use_skinny, use_gmm, scale=ctx.scale_up)
                    d_h_gu = torch.cat([d_hg, d_hu], dim=-1)
                debug_checkpoint(f"{dbg} d_h_gate_up (dg @ B_gate, du @ B_up)")

                dropout_gu = ctx.p_gate > 0.0 or ctx.p_up > 0.0
                if ctx.needs_input_grad[7]:
                    if ctx.fused_gu:
                        d_A_gate_up = lora_dropout_a_dw(
                            d_h_gu, x, 2, r_gu, ctx.p_gate, bits_gu, offs=offs, gather_idx=sorted_idx, top_k=ctx.top_k
                        )
                    elif dropout_gu:
                        x_perm_gate = _seeded_dropout(x_perm, ctx.p_gate, ctx.seed_gu)
                        x_perm_up = _seeded_dropout(x_perm, ctx.p_up, ctx.seed_gu + 1)
                        d_A_gate = _grouped_mm_2d2d_dw(d_h_gu[:, :r_gu], x_perm_gate, offs, use_gmm)
                        d_A_up = _grouped_mm_2d2d_dw(d_h_gu[:, r_gu:], x_perm_up, offs, use_gmm)
                        d_A_gate_up = torch.cat([d_A_gate, d_A_up], dim=1)
                    else:
                        d_A_gate_up = _grouped_mm_2d2d_dw(d_h_gu, x_perm, offs, use_gmm)
                    debug_checkpoint(f"{dbg} A_gate_up wgrad (dropout={dropout_gu})")

                if ctx.needs_input_grad[0] and d_x_perm is not None:
                    if dropout_gu and ctx.fused_gu:
                        lora_dropout_dx_add_(d_x_perm, d_h_gu, A_gate_up, 2, r_gu, ctx.p_gate, bits_gu, offs=offs)
                    elif dropout_gu:
                        dx_g = _grouped_mm_2d3d(d_h_gu[:, :r_gu], A_gate_up[:, :r_gu, :], offs, use_gmm)
                        d_x_perm.add_(_seeded_dropout(dx_g, ctx.p_gate, ctx.seed_gu, out=dx_g))
                        dx_u = _grouped_mm_2d3d(d_h_gu[:, r_gu:], A_gate_up[:, r_gu:, :], offs, use_gmm)
                        d_x_perm.add_(_seeded_dropout(dx_u, ctx.p_up, ctx.seed_gu + 1, out=dx_u))
                    elif use_epi and HAS_TRITON and d_x_perm.is_cuda and d_x_perm.dtype == torch.bfloat16 and A_gate_up.shape[1] <= 64:
                        triton_moe_fused_lora_add_inplace(
                            d_x_perm, d_h_gu, A_gate_up, offs, scale=1.0, w_transposed=False
                        )
                    else:
                        d_x_perm.add_(_grouped_mm_2d3d(d_h_gu, A_gate_up, offs, use_gmm))
                    debug_checkpoint(f"{dbg} gate/up LoRA dgrad (dropout={dropout_gu})")

        # 5) Deterministic zero-atomic gather-sum back to [T, H]
        d_x = moe_permute_gather_bwd(d_x_perm, inv_idx) if d_x_perm is not None else None
        debug_checkpoint(f"{dbg} permute gather bwd (end)")

        return (
            d_x,
            None,
            d_topk_weight,
            d_shared,
            d_residual,
            d_W_gate_up,
            d_W_down,
            d_A_gate_up,
            d_B_gate,
            d_B_up,
            d_A_down,
            d_B_down,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def grouped_moe_lora_forward(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    shared_out: Optional[torch.Tensor],
    W_gate_up: torch.Tensor,
    W_down: torch.Tensor,
    A_gate_up: Optional[torch.Tensor] = None,
    B_gate: Optional[torch.Tensor] = None,
    B_up: Optional[torch.Tensor] = None,
    A_down: Optional[torch.Tensor] = None,
    B_down: Optional[torch.Tensor] = None,
    scale_gate: float = 1.0,
    scale_up: float = 1.0,
    scale_down: float = 1.0,
    dropout_gate: float = 0.0,
    dropout_up: float = 0.0,
    dropout_down: float = 0.0,
    training: bool = True,
    use_grouped_mm: bool = True,
    use_fused_epilogue: bool = True,
    use_triton_skinny: bool = True,
    recompute_down_for_router_grad: bool = False,
    residual: Optional[torch.Tensor] = None,
    debug_label: str = "MoE",
) -> torch.Tensor:
    """Invoke the Hopper Grouped MoE + Grouped LoRA autograd function."""
    return _WayTorchGroupedMoELoRAFn.apply(
        x,
        topk_idx,
        topk_weight,
        shared_out,
        residual,
        W_gate_up,
        W_down,
        A_gate_up,
        B_gate,
        B_up,
        A_down,
        B_down,
        float(scale_gate),
        float(scale_up),
        float(scale_down),
        float(dropout_gate),
        float(dropout_up),
        float(dropout_down),
        bool(training),
        bool(use_grouped_mm),
        bool(use_fused_epilogue),
        bool(use_triton_skinny),
        bool(recompute_down_for_router_grad),
        str(debug_label),
    )

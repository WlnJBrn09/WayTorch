"""LoRA `A`-side GEMMs with the dropout mask generated inside the kernel.

PEFT computes `lora_B(lora_A(dropout(x)))`. The unfused path writes `dropout(x)` to HBM in
forward, keeps the mask (or the dropped copy) for backward, and needs separate masked copies
and adds for `dx`. Here forward draws the keep-mask with Philox inside the `A` GEMM and stores it
as packed bits (1 bit per element instead of a dropped copy of `x`); backward reads the bits:

  - `lora_dropout_a_fwd`:   `h[:, p] = dropout_p(x) @ A_p^T`, returning the packed keep bits
  - `lora_dropout_a_dw`:    `dA_p = dh[:, p]^T @ dropout_p(x)` (optionally gathering MoE rows of `x`)
  - `lora_dropout_dx_add_`: `dx += sum_p dropout_p(dh[:, p] @ A_p)` in place

Element `(row, col)` of a `[*, W]` input of projection `p` takes lane `col % 4` of the 4-lane
Philox draw at counter `row * ceil(W / 4) + col // 4` under key `seed + p`: one draw per four
elements, and the same mapping `_seeded_dropout` uses on a contiguous tensor. Keep bits are an
int32 tensor `[P, M, ceil(W / 32)]` whose bit `b` of word `w` is column `32 * w + b`.

Each works on a dense `[M, K]` input or on expert-grouped rows (`offs` = int32 cumulative
expert end offsets, `A` = `[E, P * R, K]`). Projection `p` owns rows `[p * R, (p + 1) * R)` of
`A` and the matching columns of `h` / `dh`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

from .triton_grouped_lora import AUTOTUNE_CACHE_KWARGS


def _next_pow2_ge16(n: int) -> int:
    p = 16
    while p < n:
        p <<= 1
    return p


if HAS_TRITON:
    # Column tiles must stay multiples of 32 so each tile owns whole keep-bit words.
    _A_FWD_CONFIGS = [
        triton.Config({"BLOCK_M": 32, "BLOCK_K": 128, "SPLIT_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "SPLIT_M": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "SPLIT_M": 2}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 128, "SPLIT_M": 4}, num_warps=8, num_stages=3),
    ]
    _DX_CONFIGS = [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "SPLIT_M": 2}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "SPLIT_M": 2}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "SPLIT_M": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "SPLIT_M": 2}, num_warps=4, num_stages=4),
    ]
    _DW_CONFIGS = [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=8, num_stages=3),
    ]

    @triton.jit
    def _keep_mask(seed, rows, col0, row_quads, p_drop, BLOCK: tl.constexpr):
        """Keep-mask for columns `[col0, col0 + BLOCK)` of `rows`; `col0` must be a multiple of 4."""
        quads = col0 // 4 + tl.arange(0, BLOCK // 4)
        r0, r1, r2, r3 = tl.rand4x(seed, (rows[:, None] * row_quads + quads[None, :]).to(tl.uint32))
        return tl.interleave(tl.interleave(r0, r2), tl.interleave(r1, r3)) >= p_drop

    @triton.jit
    def _load_keep_bits(Bits_ptr, rows, cols, row_words, mask):
        words = tl.load(Bits_ptr + rows[:, None] * row_words + (cols // 32)[None, :], mask=mask, other=0)
        return ((words >> (cols % 32)[None, :]) & 1) != 0

    @triton.jit
    def _row_range(Offs_ptr, pid_g, M, GROUPED: tl.constexpr):
        if GROUPED:
            start = tl.load(Offs_ptr + pid_g - 1, mask=pid_g > 0, other=0)
            end = tl.load(Offs_ptr + pid_g)
        else:
            start = pid_g * 0
            end = start + M
        return start, end

    @triton.autotune(configs=_A_FWD_CONFIGS, key=["K", "R", "GROUPED", "HAS_DROPOUT"], **AUTOTUNE_CACHE_KWARGS)
    @triton.jit(do_not_specialize=["seed"])
    def _lora_dropout_a_fwd_kernel(
        X_ptr,  # [M, K]
        A_ptr,  # [E, P * R, K] (stride_a_e = 0 when dense)
        H_ptr,  # [M, P * R] (columns of projection p at p * R)
        Bits_ptr,  # [P, M, ceil(K / 32)] int32 keep bits (written when HAS_DROPOUT)
        Offs_ptr,  # [E] int32 (unused when dense)
        stride_x_m,
        stride_a_e,
        stride_a_r,
        stride_h_m,
        M,
        K,
        R,
        seed,
        p_drop,
        inv_keep,
        GROUPED: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        proj = tl.program_id(0)
        pid_g = tl.program_id(1)
        pid_s = tl.program_id(2)
        n_split = tl.num_programs(2)

        start_m, end_m = _row_range(Offs_ptr, pid_g, M, GROUPED)
        num_tiles = (end_m - start_m + BLOCK_M - 1) // BLOCK_M
        tiles_per_split = (num_tiles + n_split - 1) // n_split
        t_start = pid_s * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, num_tiles)

        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        col = proj * R + r_offs
        a_base = A_ptr + pid_g.to(tl.int64) * stride_a_e + col[None, :].to(tl.int64) * stride_a_r
        seed_p = seed + proj
        row_words = (K + 31) // 32
        bits_base = Bits_ptr + proj.to(tl.int64) * M * row_words
        shifts = tl.arange(0, 32)

        for tile_idx in range(t_start, t_end):
            m_offs = start_m + tile_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < end_m
            m_i64 = m_offs.to(tl.int64)

            acc = tl.zeros([BLOCK_M, BLOCK_R], dtype=tl.float32)
            for k_start in range(0, K, BLOCK_K):
                k_offs = k_start + tl.arange(0, BLOCK_K)
                k_mask = k_offs < K
                x = tl.load(
                    X_ptr + m_i64[:, None] * stride_x_m + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                if HAS_DROPOUT:
                    keep = _keep_mask(seed_p, m_i64, k_start, (K + 3) // 4, p_drop, BLOCK_K)
                    x = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype)
                    # Bits are distinct powers of two, so the sum is their OR.
                    words = tl.sum(tl.reshape(keep.to(tl.int32), [BLOCK_M, BLOCK_K // 32, 32]) << shifts, axis=2)
                    w_offs = k_start // 32 + tl.arange(0, BLOCK_K // 32)
                    tl.store(
                        bits_base + m_i64[:, None] * row_words + w_offs[None, :],
                        words,
                        mask=m_mask[:, None] & (w_offs < row_words)[None, :],
                    )
                a = tl.load(a_base + k_offs[:, None], mask=k_mask[:, None] & r_mask[None, :], other=0.0)
                acc += tl.dot(x, a)

            tl.store(
                H_ptr + m_i64[:, None] * stride_h_m + col[None, :],
                acc.to(H_ptr.dtype.element_ty),
                mask=m_mask[:, None] & r_mask[None, :],
            )

    @triton.autotune(
        configs=_DX_CONFIGS,
        key=["N", "R", "NUM_PROJ", "GROUPED"],
        restore_value=["Y_ptr"],
        **AUTOTUNE_CACHE_KWARGS,
    )
    @triton.jit
    def _lora_dropout_dx_add_inplace_kernel(
        Y_ptr,  # [M, N] updated in place
        DH_ptr,  # [M, P * R]
        A_ptr,  # [E, P * R, N]
        Bits_ptr,  # [P, M, ceil(N / 32)] int32 keep bits
        Offs_ptr,
        stride_y_m,
        stride_dh_m,
        stride_a_e,
        stride_a_r,
        M,
        N,
        R,
        inv_keep,
        NUM_PROJ: tl.constexpr,
        GROUPED: tl.constexpr,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_n = tl.program_id(2)
        n_split = tl.num_programs(1)

        start_m, end_m = _row_range(Offs_ptr, pid_g, M, GROUPED)
        num_tiles = (end_m - start_m + BLOCK_M - 1) // BLOCK_M
        tiles_per_split = (num_tiles + n_split - 1) // n_split
        t_start = pid_s * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, num_tiles)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        a_e = A_ptr + pid_g.to(tl.int64) * stride_a_e
        row_words = (N + 31) // 32

        for tile_idx in range(t_start, t_end):
            m_offs = start_m + tile_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < end_m
            m_i64 = m_offs.to(tl.int64)

            y_ptrs = Y_ptr + m_i64[:, None] * stride_y_m + n_offs[None, :]
            y_mask = m_mask[:, None] & n_mask[None, :]
            acc = tl.load(y_ptrs, mask=y_mask, other=0.0).to(tl.float32)
            for p in tl.static_range(NUM_PROJ):
                col = p * R + r_offs
                dh = tl.load(
                    DH_ptr + m_i64[:, None] * stride_dh_m + col[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                a = tl.load(
                    a_e + col[:, None].to(tl.int64) * stride_a_r + n_offs[None, :],
                    mask=r_mask[:, None] & n_mask[None, :],
                    other=0.0,
                )
                delta = tl.dot(dh, a)
                keep = _load_keep_bits(Bits_ptr + p * M * row_words, m_i64, n_offs, row_words, y_mask)
                acc += tl.where(keep, delta * inv_keep, 0.0)
            tl.store(y_ptrs, acc.to(Y_ptr.dtype.element_ty), mask=y_mask)

    @triton.autotune(configs=_DW_CONFIGS, key=["N", "R", "GROUPED", "GATHER", "HAS_DROPOUT"], **AUTOTUNE_CACHE_KWARGS)
    @triton.jit(do_not_specialize=["rows_per_split"])
    def _lora_dropout_a_dw_kernel(
        DH_ptr,  # [M, P * R]
        X_ptr,  # [M, N], or [T, N] rows gathered through Gather_ptr
        Gather_ptr,  # [M] permuted slot ids (row of x = slot // TOP_K) when GATHER
        Bits_ptr,  # [P, M, ceil(N / 32)] int32 keep bits when HAS_DROPOUT
        DA_ptr,  # [G, P * R, N]: G = experts (GROUPED) or row splits (dense)
        Offs_ptr,
        stride_dh_m,
        stride_x_m,
        stride_da_g,
        stride_da_r,
        M,
        N,
        R,
        rows_per_split,
        inv_keep,
        TOP_K: tl.constexpr,
        GATHER: tl.constexpr,
        GROUPED: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        proj = tl.program_id(0)
        pid_g = tl.program_id(1)
        pid_n = tl.program_id(2)

        if GROUPED:
            start_m, end_m = _row_range(Offs_ptr, pid_g, M, GROUPED)
        else:
            start_m = pid_g * rows_per_split
            end_m = tl.minimum(start_m + rows_per_split, M)
        num_tiles = tl.maximum(end_m - start_m + BLOCK_M - 1, 0) // BLOCK_M

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        col = proj * R + r_offs
        row_words = (N + 31) // 32
        bits_p = Bits_ptr + proj.to(tl.int64) * M * row_words

        acc = tl.zeros([BLOCK_R, BLOCK_N], dtype=tl.float32)
        for tile_idx in range(0, num_tiles):
            m_offs = start_m + tile_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < end_m
            m_i64 = m_offs.to(tl.int64)
            x_mask = m_mask[:, None] & n_mask[None, :]

            dh_t = tl.load(
                DH_ptr + m_i64[None, :] * stride_dh_m + col[:, None],
                mask=r_mask[:, None] & m_mask[None, :],
                other=0.0,
            )
            if GATHER:
                src = (tl.load(Gather_ptr + m_offs, mask=m_mask, other=0) // TOP_K).to(tl.int64)
            else:
                src = m_i64
            x = tl.load(X_ptr + src[:, None] * stride_x_m + n_offs[None, :], mask=x_mask, other=0.0)
            if HAS_DROPOUT:
                keep = _load_keep_bits(bits_p, m_i64, n_offs, row_words, x_mask)
                x = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype)
            acc += tl.dot(dh_t, x)

        tl.store(
            DA_ptr + pid_g.to(tl.int64) * stride_da_g + col[:, None].to(tl.int64) * stride_da_r + n_offs[None, :],
            acc.to(DA_ptr.dtype.element_ty),
            mask=r_mask[:, None] & n_mask[None, :],
        )


def sample_dropout_seed() -> int:
    """Sample a seed from PyTorch's CPU RNG (deterministic under torch.manual_seed, zero GPU sync).

    Kept below 2**30 so kernels can add a small projection index without leaving int32.
    """
    return int(torch.randint(0, 1 << 30, (), dtype=torch.int64).item())


def supports_fused_lora_dropout(x: torch.Tensor, rank: int) -> bool:
    return HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and rank <= 128


def _unit_col(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def lora_dropout_a_fwd(
    x: torch.Tensor,
    A: torch.Tensor,
    num_proj: int,
    rank: int,
    seed: int,
    p: float,
    offs: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """`out[:, j*R:(j+1)*R] = dropout_j(x) @ A[e, j*R:(j+1)*R, :]^T` for each row's group `e`.

    `x`: `[M, K]`. `A`: `[P * R, K]` (dense) or `[E, P * R, K]` (grouped by `offs`). `out` may be a
    column slice of a wider buffer. Returns `(out, keep_bits)`; `keep_bits` is None when `p == 0`.
    """
    M, K = x.shape
    grouped = offs is not None
    x = _unit_col(x)
    A3 = _unit_col(A if grouped else A.unsqueeze(0))
    if out is None:
        out = torch.empty((M, num_proj * rank), device=x.device, dtype=x.dtype)
    bits = torch.empty((num_proj, M, (K + 31) // 32), device=x.device, dtype=torch.int32) if p > 0.0 else None
    if M == 0:
        return out, bits
    grid = lambda meta: (  # noqa: E731
        num_proj,
        A3.shape[0],
        meta["SPLIT_M"] if grouped else triton.cdiv(M, meta["BLOCK_M"]),
    )
    _lora_dropout_a_fwd_kernel[grid](
        x,
        A3,
        out,
        bits if bits is not None else out,
        offs if grouped else x,
        x.stride(0),
        A3.stride(0) if grouped else 0,
        A3.stride(1),
        out.stride(0),
        M,
        K,
        rank,
        int(seed),
        float(p),
        1.0 / (1.0 - p),
        GROUPED=grouped,
        HAS_DROPOUT=bits is not None,
        BLOCK_R=_next_pow2_ge16(rank),
    )
    return out, bits


def lora_dropout_dx_add_(
    y: torch.Tensor,
    d_h: torch.Tensor,
    A: torch.Tensor,
    num_proj: int,
    rank: int,
    p: float,
    keep_bits: torch.Tensor,
    offs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In place `y += sum_j dropout_j(d_h[:, j*R:(j+1)*R] @ A[e, j*R:(j+1)*R, :])`; `y` is `[M, N]`."""
    M, N = y.shape
    if y.stride(-1) != 1:
        raise ValueError(f"lora_dropout_dx_add_ needs a unit column stride, got strides {y.stride()}")
    if M == 0:
        return y
    grouped = offs is not None
    d_h = _unit_col(d_h)
    A3 = _unit_col(A if grouped else A.unsqueeze(0))
    grid = lambda meta: (  # noqa: E731
        A3.shape[0],
        meta["SPLIT_M"] if grouped else triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(N, meta["BLOCK_N"]),
    )
    _lora_dropout_dx_add_inplace_kernel[grid](
        y,
        d_h,
        A3,
        keep_bits,
        offs if grouped else y,
        y.stride(0),
        d_h.stride(0),
        A3.stride(0) if grouped else 0,
        A3.stride(1),
        M,
        N,
        rank,
        1.0 / (1.0 - p),
        NUM_PROJ=num_proj,
        GROUPED=grouped,
        BLOCK_R=_next_pow2_ge16(rank),
    )
    return y


def lora_dropout_a_dw(
    d_h: torch.Tensor,
    x: torch.Tensor,
    num_proj: int,
    rank: int,
    p: float,
    keep_bits: Optional[torch.Tensor],
    offs: Optional[torch.Tensor] = None,
    gather_idx: Optional[torch.Tensor] = None,
    top_k: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """`dA[e, j*R:(j+1)*R, :] = d_h[rows_e, j*R:(j+1)*R]^T @ dropout_j(x_rows_e)`.

    Dense (`offs is None`): returns `[P * R, N]`. Grouped: returns `[E, P * R, N]`, exactly zero for
    experts without rows. With `gather_idx`, row `m` of `x` is `x[gather_idx[m] // top_k]` (the MoE
    permutation), so the permuted copy of `x` is never materialized. No dropout when `keep_bits` is None.
    """
    M = d_h.shape[0]
    N = x.shape[1]
    grouped = offs is not None
    P_R = num_proj * rank
    d_h = _unit_col(d_h)
    x = _unit_col(x)
    if out is None:
        out = torch.empty((offs.shape[0], P_R, N) if grouped else (P_R, N), device=x.device, dtype=x.dtype)
    out3 = out if grouped else out.unsqueeze(0)
    if grouped:
        splits, rows_per_split, dst = out3.shape[0], 0, out3
    else:
        # Split the row reduction so a few skinny projections still fill the GPU; partials are fp32.
        n_tiles = num_proj * triton.cdiv(N, 64)
        splits = max(1, min(triton.cdiv(264, n_tiles), triton.cdiv(M, 256)))
        rows_per_split = triton.cdiv(triton.cdiv(M, splits), 128) * 128
        splits = max(1, triton.cdiv(M, rows_per_split))
        dst = out3 if splits == 1 else torch.empty((splits, P_R, N), device=x.device, dtype=torch.float32)
    gather = gather_idx is not None
    grid = lambda meta: (num_proj, splits, triton.cdiv(N, meta["BLOCK_N"]))  # noqa: E731
    _lora_dropout_a_dw_kernel[grid](
        d_h,
        x,
        gather_idx if gather else d_h,
        keep_bits if keep_bits is not None else d_h,
        dst,
        offs if grouped else d_h,
        d_h.stride(0),
        x.stride(0),
        dst.stride(0),
        dst.stride(1),
        M,
        N,
        rank,
        rows_per_split,
        1.0 / (1.0 - p),
        TOP_K=top_k,
        GATHER=gather,
        GROUPED=grouped,
        HAS_DROPOUT=keep_bits is not None,
        BLOCK_R=_next_pow2_ge16(rank),
    )
    if dst is not out3:
        out3[0].copy_(dst.sum(dim=0))
    return out

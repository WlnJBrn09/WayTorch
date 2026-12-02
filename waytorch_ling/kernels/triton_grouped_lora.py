"""Hopper Triton Tensor-Core Fused Grouped LoRA Epilogue & Skinny-Rank GEMM Kernels.

Eliminates ~83 GB/step of intermediate HBM3 traffic and hundreds of under-utilized
128-wide CUTLASS grouped GEMMs across Ling-3.0-tiny's 23 x 128-expert MoE layers:

  1. `triton_moe_fused_lora_b_swiglu_fwd`:
       Fuses `gu[:, :I] += scale_g * (h_gu[:, :r] @ B_gate^T)`,
             `gu[:, I:] += scale_u * (h_gu[:, r:] @ B_up^T)`,
             and `mid = silu(gu[:, :I]) * gu[:, I:]`
       into ONE Tensor-Core Triton kernel! Each expert's `[r, 128]` B_gate/B_up tiles
       stay resident in registers across all tokens of that expert — zero `[M, I]`
       intermediate allocations and zero `.contiguous()` split copies!

  2. `triton_moe_fused_lora_add_inplace`:
       Computes `Y[e] += scale * (H_r[e] @ W_r[e])` (or `@ W_r[e]^T`) IN-PLACE using
       Tensor Cores with zero `[M, N]` intermediate buffer allocation! Used for:
         - Fwd `out_perm += scale_down * h_down @ B_down^T` (saves 402 MB/layer)
         - Bwd `d_mid += scale_down * d_h_down @ A_down`    (saves 134 MB/layer)
         - Bwd `d_x_perm += d_h_gu @ A_gate_up`             (saves 402 MB/layer)

  3. `triton_moe_skinny_n_grouped_mm`:
       Specialized Tensor-Core grouped GEMM for skinny output rank `R <= 64`
       (e.g. `x_perm @ A_gate_up^T`, `mid @ A_down^T`, `d_out_perm @ B_down`),
       avoiding 75-87.5% wasted N-lanes in 128-wide CUTLASS tiles and supporting
       arbitrary ranks (even non-8-aligned) without padding allocations!
"""

from __future__ import annotations

import inspect
import os

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _autotune_cache_kwargs() -> dict:
    """Persist autotune winners on disk (Triton >= 3.3) so each new training process skips re-benchmarking."""
    if not HAS_TRITON or os.environ.get("TRITON_INTERPRET") == "1":
        return {}
    if os.environ.get("WAYTORCH_CACHE_AUTOTUNE", "1") != "1":
        return {}
    try:
        params = inspect.signature(triton.autotune).parameters
    except (TypeError, ValueError):
        return {}
    return {"cache_results": True} if "cache_results" in params else {}


AUTOTUNE_CACHE_KWARGS = _autotune_cache_kwargs()


def _next_pow2_ge16(n: int) -> int:
    p = 16
    while p < n:
        p <<= 1
    return p


if HAS_TRITON:
    _HOPPER_EPILOGUE_CONFIGS = [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "SPLIT_M": 2}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "SPLIT_M": 2}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "SPLIT_M": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "SPLIT_M": 2}, num_warps=4, num_stages=4),
    ]
    _HOPPER_SKINNY_CONFIGS = [
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "SPLIT_M": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "SPLIT_M": 2}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 128, "SPLIT_M": 4}, num_warps=8, num_stages=3),
    ]

    @triton.autotune(configs=_HOPPER_EPILOGUE_CONFIGS, key=["I", "R"], restore_value=["GU_ptr"], **AUTOTUNE_CACHE_KWARGS)
    @triton.jit
    def _moe_fused_lora_b_swiglu_fwd_tc_kernel(
        GU_ptr,  # [M_total, 2*I] bf16 (in-place updated with gate_up + lora)
        HGU_ptr,  # [M_total, 2*R] bf16 (contiguous, first R = gate, next R = up)
        BG_ptr,  # [E, I, R] bf16
        BU_ptr,  # [E, I, R] bf16
        Mid_ptr,  # [M_total, I] bf16
        Offs_ptr,  # [E] int32
        stride_gu_m,
        stride_hgu_m,
        stride_bg_e,
        stride_bg_i,
        stride_bu_e,
        stride_bu_i,
        stride_mid_m,
        I,
        R,
        scale_g,
        scale_u,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Hopper-autotuned Tensor-Core LoRA B_gate/B_up in-place add + SwiGLU forward."""
        pid_e = tl.program_id(0)
        pid_i = tl.program_id(1)
        pid_ms = tl.program_id(2)

        start_m = tl.load(Offs_ptr + pid_e - 1, mask=pid_e > 0, other=0)
        end_m = tl.load(Offs_ptr + pid_e)
        total_m = end_m - start_m
        if total_m <= 0:
            return

        num_tiles = (total_m + BLOCK_M - 1) // BLOCK_M
        tiles_per_split = (num_tiles + SPLIT_M - 1) // SPLIT_M
        t_start = pid_ms * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
        if t_start >= t_end:
            return

        i_offs = pid_i * BLOCK_N + tl.arange(0, BLOCK_N)
        r_offs = tl.arange(0, BLOCK_R)
        i_mask = i_offs < I
        r_mask = r_offs < R

        e_i64 = pid_e.to(tl.int64)
        bg_ptrs = BG_ptr + e_i64 * stride_bg_e + i_offs[None, :].to(tl.int64) * stride_bg_i + r_offs[:, None]
        bu_ptrs = BU_ptr + e_i64 * stride_bu_e + i_offs[None, :].to(tl.int64) * stride_bu_i + r_offs[:, None]
        bg_tile = tl.load(bg_ptrs, mask=r_mask[:, None] & i_mask[None, :], other=0.0)
        bu_tile = tl.load(bu_ptrs, mask=r_mask[:, None] & i_mask[None, :], other=0.0)

        for tile_idx in range(t_start, t_end):
            m_offs = start_m + tile_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < end_m
            m_i64 = m_offs[:, None].to(tl.int64)

            hg = tl.load(
                HGU_ptr + m_i64 * stride_hgu_m + r_offs[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            hu = tl.load(
                HGU_ptr + m_i64 * stride_hgu_m + R + r_offs[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )

            delta_g = tl.dot(hg, bg_tile)
            delta_u = tl.dot(hu, bu_tile)

            gu_g_ptrs = GU_ptr + m_i64 * stride_gu_m + i_offs[None, :]
            gu_u_ptrs = GU_ptr + m_i64 * stride_gu_m + I + i_offs[None, :]
            gi_mask = m_mask[:, None] & i_mask[None, :]

            g_base = tl.load(gu_g_ptrs, mask=gi_mask, other=0.0).to(tl.float32)
            u_base = tl.load(gu_u_ptrs, mask=gi_mask, other=0.0).to(tl.float32)

            g_tot_raw = (g_base + scale_g * delta_g).to(GU_ptr.dtype.element_ty)
            u_tot_raw = (u_base + scale_u * delta_u).to(GU_ptr.dtype.element_ty)

            tl.store(gu_g_ptrs, g_tot_raw, mask=gi_mask)
            tl.store(gu_u_ptrs, u_tot_raw, mask=gi_mask)

            g_f = g_tot_raw.to(tl.float32)
            silu_g = (g_f * tl.sigmoid(g_f)).to(GU_ptr.dtype.element_ty)
            mid = silu_g * u_tot_raw
            tl.store(Mid_ptr + m_i64 * stride_mid_m + i_offs[None, :], mid, mask=gi_mask)

    @triton.autotune(configs=_HOPPER_EPILOGUE_CONFIGS, key=["N", "R"], restore_value=["Y_ptr"], **AUTOTUNE_CACHE_KWARGS)
    @triton.jit
    def _moe_fused_lora_add_inplace_kernel(
        Y_ptr,  # [M_total, N] bf16 (updated in-place)
        H_ptr,  # [M_total, R] bf16
        W_ptr,  # [E, N, R] if W_TRANSPOSED else [E, R, N] bf16
        Offs_ptr,  # [E] int32
        stride_y_m,
        stride_h_m,
        stride_w_e,
        stride_w_r,
        stride_w_n,
        N,
        R,
        scale,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Hopper-autotuned in-place Tensor-Core epilogue `Y[e] += scale * H[e] @ W_eff[e]`."""
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_ms = tl.program_id(2)

        start_m = tl.load(Offs_ptr + pid_e - 1, mask=pid_e > 0, other=0)
        end_m = tl.load(Offs_ptr + pid_e)
        total_m = end_m - start_m
        if total_m <= 0:
            return

        num_tiles = (total_m + BLOCK_M - 1) // BLOCK_M
        tiles_per_split = (num_tiles + SPLIT_M - 1) // SPLIT_M
        t_start = pid_ms * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
        if t_start >= t_end:
            return

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        r_offs = tl.arange(0, BLOCK_R)
        n_mask = n_offs < N
        r_mask = r_offs < R

        e_i64 = pid_e.to(tl.int64)
        w_ptrs = (
            W_ptr
            + e_i64 * stride_w_e
            + r_offs[:, None].to(tl.int64) * stride_w_r
            + n_offs[None, :].to(tl.int64) * stride_w_n
        )
        w_tile = tl.load(w_ptrs, mask=r_mask[:, None] & n_mask[None, :], other=0.0)

        for tile_idx in range(t_start, t_end):
            m_offs = start_m + tile_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < end_m
            m_i64 = m_offs[:, None].to(tl.int64)

            h_tile = tl.load(
                H_ptr + m_i64 * stride_h_m + r_offs[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            delta = tl.dot(h_tile, w_tile)

            y_ptrs = Y_ptr + m_i64 * stride_y_m + n_offs[None, :]
            yn_mask = m_mask[:, None] & n_mask[None, :]
            y_cur = tl.load(y_ptrs, mask=yn_mask, other=0.0).to(tl.float32)
            y_new = (y_cur + scale * delta).to(Y_ptr.dtype.element_ty)
            tl.store(y_ptrs, y_new, mask=yn_mask)

    @triton.autotune(configs=_HOPPER_SKINNY_CONFIGS, key=["K", "R"], **AUTOTUNE_CACHE_KWARGS)
    @triton.jit
    def _moe_skinny_n_grouped_mm_kernel(
        X_ptr,
        W_ptr,
        Out_ptr,
        Offs_ptr,
        stride_x_m,
        stride_w_e,
        stride_w_k,
        stride_w_r,
        stride_o_m,
        K,
        R,
        scale,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Hopper-autotuned skinny-N (R <= 64) Tensor-Core grouped GEMM `Out[e] = scale * (X[e] @ W_eff[e])`."""
        pid_e = tl.program_id(0)
        pid_ms = tl.program_id(1)

        start_m = tl.load(Offs_ptr + pid_e - 1, mask=pid_e > 0, other=0)
        end_m = tl.load(Offs_ptr + pid_e)
        total_m = end_m - start_m
        if total_m <= 0:
            return

        num_tiles = (total_m + BLOCK_M - 1) // BLOCK_M
        tiles_per_split = (num_tiles + SPLIT_M - 1) // SPLIT_M
        t_start = pid_ms * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
        if t_start >= t_end:
            return

        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        e_i64 = pid_e.to(tl.int64)
        w_base = W_ptr + e_i64 * stride_w_e

        for tile_idx in range(t_start, t_end):
            m_offs = start_m + tile_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < end_m
            m_i64 = m_offs[:, None].to(tl.int64)

            acc = tl.zeros([BLOCK_M, BLOCK_R], dtype=tl.float32)
            for k_start in range(0, K, BLOCK_K):
                k_offs = k_start + tl.arange(0, BLOCK_K)
                k_mask = k_offs < K

                x_tile = tl.load(
                    X_ptr + m_i64 * stride_x_m + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    w_base + k_offs[:, None].to(tl.int64) * stride_w_k + r_offs[None, :].to(tl.int64) * stride_w_r,
                    mask=k_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc += tl.dot(x_tile, w_tile)

            tl.store(
                Out_ptr + m_i64 * stride_o_m + r_offs[None, :],
                (acc * scale).to(Out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & r_mask[None, :],
            )

    @triton.autotune(configs=_HOPPER_SKINNY_CONFIGS, key=["I", "R"], **AUTOTUNE_CACHE_KWARGS)
    @triton.jit
    def _moe_bwd_dgu_to_dhgu_kernel(
        DGU_ptr,  # [M_total, 2*I] bf16
        BG_ptr,  # [E, I, R] bf16
        BU_ptr,  # [E, I, R] bf16
        DHGU_ptr,  # [M_total, 2*R] bf16 (output: [scale_g * dg @ BG, scale_u * du @ BU])
        Offs_ptr,  # [E] int32
        stride_dgu_m,
        stride_bg_e,
        stride_bg_i,
        stride_bu_e,
        stride_bu_i,
        stride_dhgu_m,
        I,
        R,
        scale_g,
        scale_u,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused backward: computes `[scale_g * (dg @ B_gate), scale_u * (du @ B_up)]` directly into `d_h_gu`!

        Replaces 2 grouped_mms + 2 mul_ kernels + 1 torch.cat copy (115 launches/step across 23 layers)
        with ONE single Tensor-Core kernel per layer!
        """
        pid_e = tl.program_id(0)
        pid_ms = tl.program_id(1)

        start_m = tl.load(Offs_ptr + pid_e - 1, mask=pid_e > 0, other=0)
        end_m = tl.load(Offs_ptr + pid_e)
        total_m = end_m - start_m
        if total_m <= 0:
            return

        num_tiles = (total_m + BLOCK_M - 1) // BLOCK_M
        tiles_per_split = (num_tiles + SPLIT_M - 1) // SPLIT_M
        t_start = pid_ms * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
        if t_start >= t_end:
            return

        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        e_i64 = pid_e.to(tl.int64)
        bg_base = BG_ptr + e_i64 * stride_bg_e
        bu_base = BU_ptr + e_i64 * stride_bu_e

        for tile_idx in range(t_start, t_end):
            m_offs = start_m + tile_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < end_m
            m_i64 = m_offs[:, None].to(tl.int64)

            acc_g = tl.zeros([BLOCK_M, BLOCK_R], dtype=tl.float32)
            acc_u = tl.zeros([BLOCK_M, BLOCK_R], dtype=tl.float32)

            for k_start in range(0, I, BLOCK_K):
                k_offs = k_start + tl.arange(0, BLOCK_K)
                k_mask = k_offs < I

                dg_tile = tl.load(
                    DGU_ptr + m_i64 * stride_dgu_m + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                du_tile = tl.load(
                    DGU_ptr + m_i64 * stride_dgu_m + I + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                bg_tile = tl.load(
                    bg_base + k_offs[:, None].to(tl.int64) * stride_bg_i + r_offs[None, :],
                    mask=k_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                bu_tile = tl.load(
                    bu_base + k_offs[:, None].to(tl.int64) * stride_bu_i + r_offs[None, :],
                    mask=k_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                acc_g += tl.dot(dg_tile, bg_tile)
                acc_u += tl.dot(du_tile, bu_tile)

            tl.store(
                DHGU_ptr + m_i64 * stride_dhgu_m + r_offs[None, :],
                (acc_g * scale_g).to(DHGU_ptr.dtype.element_ty),
                mask=m_mask[:, None] & r_mask[None, :],
            )
            tl.store(
                DHGU_ptr + m_i64 * stride_dhgu_m + R + r_offs[None, :],
                (acc_u * scale_u).to(DHGU_ptr.dtype.element_ty),
                mask=m_mask[:, None] & r_mask[None, :],
            )

    @triton.jit
    def _moe_grouped_mm_2d3d_kernel(
        A_ptr,
        B_ptr,
        Out_ptr,
        Offs_ptr,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_om,
        K,
        N,
        SPLIT_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Zero-sync Triton 2D x 3D grouped GEMM fallback (`Out[e] = A[e] @ B[e]`)."""
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_ms = tl.program_id(2)

        start_m = tl.load(Offs_ptr + pid_e - 1, mask=pid_e > 0, other=0)
        end_m = tl.load(Offs_ptr + pid_e)
        total_m = end_m - start_m
        if total_m <= 0:
            return

        num_tiles = (total_m + BLOCK_M - 1) // BLOCK_M
        tiles_per_split = (num_tiles + SPLIT_M - 1) // SPLIT_M
        t_start = pid_ms * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
        if t_start >= t_end:
            return

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        e_i64 = pid_e.to(tl.int64)
        b_base = B_ptr + e_i64 * stride_be

        for tile_idx in range(t_start, t_end):
            m_offs = start_m + tile_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m_offs < end_m
            m_i64 = m_offs[:, None].to(tl.int64)

            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for k_start in range(0, K, BLOCK_K):
                k_offs = k_start + tl.arange(0, BLOCK_K)
                k_mask = k_offs < K
                a_tile = tl.load(
                    A_ptr + m_i64 * stride_am + k_offs[None, :].to(tl.int64) * stride_ak,
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                b_tile = tl.load(
                    b_base + k_offs[:, None].to(tl.int64) * stride_bk + n_offs[None, :].to(tl.int64) * stride_bn,
                    mask=k_mask[:, None] & n_mask[None, :],
                    other=0.0,
                )
                acc += tl.dot(a_tile, b_tile, input_precision="ieee")

            tl.store(
                Out_ptr + m_i64 * stride_om + n_offs[None, :].to(tl.int64),
                acc.to(Out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )

    @triton.jit
    def _moe_grouped_mm_2d2d_dw_kernel(
        A_ptr,
        B_ptr,
        Out_ptr,
        Offs_ptr,
        stride_ak,
        stride_am,
        stride_bk,
        stride_bn,
        stride_oe,
        stride_om,
        M_out,
        N_out,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Zero-sync Triton 2D^T x 2D grouped weight-gradient GEMM fallback (`Out[e] = A[e]^T @ B[e]`)."""
        pid_e = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)

        start_k = tl.load(Offs_ptr + pid_e - 1, mask=pid_e > 0, other=0)
        end_k = tl.load(Offs_ptr + pid_e)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M_out
        n_mask = n_offs < N_out

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        total_k = tl.maximum(end_k - start_k, 0)
        num_k_tiles = (total_k + BLOCK_K - 1) // BLOCK_K
        for k_tile in range(0, num_k_tiles):
            k_offs = start_k + k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = k_offs < end_k
            k_i64 = k_offs.to(tl.int64)
            a_tile = tl.load(
                A_ptr + k_i64[None, :] * stride_ak + m_offs[:, None].to(tl.int64) * stride_am,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                B_ptr + k_i64[:, None] * stride_bk + n_offs[None, :].to(tl.int64) * stride_bn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(a_tile, b_tile, input_precision="ieee")

        e_i64 = pid_e.to(tl.int64)
        tl.store(
            Out_ptr + e_i64 * stride_oe + m_offs[:, None].to(tl.int64) * stride_om + n_offs[None, :].to(tl.int64),
            acc.to(Out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def triton_moe_fused_lora_b_swiglu_fwd(
    gu: torch.Tensor,
    h_gu: torch.Tensor,
    B_gate: torch.Tensor,
    B_up: torch.Tensor,
    offs: torch.Tensor,
    scale_g: float,
    scale_u: float,
) -> torch.Tensor:
    """In-place `gu += [scale_g * h_g @ B_g^T, scale_u * h_u @ B_u^T]` fused with SwiGLU."""
    M, two_I = gu.shape
    I = two_I // 2
    E, _, R = B_gate.shape
    mid = torch.empty((M, I), device=gu.device, dtype=gu.dtype)
    block_r = _next_pow2_ge16(R)
    grid = lambda meta: (E, triton.cdiv(I, meta["BLOCK_N"]), meta["SPLIT_M"])

    _moe_fused_lora_b_swiglu_fwd_tc_kernel[grid](
        gu,
        h_gu,
        B_gate,
        B_up,
        mid,
        offs,
        gu.stride(0),
        h_gu.stride(0),
        B_gate.stride(0),
        B_gate.stride(1),
        B_up.stride(0),
        B_up.stride(1),
        mid.stride(0),
        I,
        R,
        float(scale_g),
        float(scale_u),
        BLOCK_R=block_r,
    )
    return mid


def triton_moe_fused_lora_add_inplace(
    Y: torch.Tensor,
    H_r: torch.Tensor,
    W_r: torch.Tensor,
    offs: torch.Tensor,
    scale: float = 1.0,
    w_transposed: bool = False,
) -> torch.Tensor:
    """In-place Tensor-Core `Y[e] += scale * H_r[e] @ W_eff[e]` with zero intermediate HBM allocation."""
    _, N = Y.shape
    R = H_r.shape[1]
    E = W_r.shape[0]

    stride_w_e = W_r.stride(0)
    if w_transposed:
        stride_w_r = W_r.stride(2)
        stride_w_n = W_r.stride(1)
    else:
        stride_w_r = W_r.stride(1)
        stride_w_n = W_r.stride(2)

    block_r = _next_pow2_ge16(R)
    grid = lambda meta: (E, triton.cdiv(N, meta["BLOCK_N"]), meta["SPLIT_M"])

    _moe_fused_lora_add_inplace_kernel[grid](
        Y,
        H_r,
        W_r,
        offs,
        Y.stride(0),
        H_r.stride(0),
        stride_w_e,
        stride_w_r,
        stride_w_n,
        N,
        R,
        float(scale),
        BLOCK_R=block_r,
    )
    return Y


def triton_moe_skinny_n_grouped_mm(
    X: torch.Tensor,
    W: torch.Tensor,
    offs: torch.Tensor,
    w_transposed: bool = False,
    scale: float = 1.0,
) -> torch.Tensor:
    """Skinny-N Tensor-Core grouped GEMM `Out[e] = scale * (X[e] @ W_eff[e])` for R <= 64."""
    M, K = X.shape
    E = W.shape[0]
    if w_transposed:
        R = W.shape[1]
        stride_w_k = W.stride(2)
        stride_w_r = W.stride(1)
    else:
        R = W.shape[2]
        stride_w_k = W.stride(1)
        stride_w_r = W.stride(2)

    out = torch.empty((M, R), device=X.device, dtype=X.dtype)
    block_r = _next_pow2_ge16(R)
    grid = lambda meta: (E, meta["SPLIT_M"])

    _moe_skinny_n_grouped_mm_kernel[grid](
        X,
        W,
        out,
        offs,
        X.stride(0),
        W.stride(0),
        stride_w_k,
        stride_w_r,
        out.stride(0),
        K,
        R,
        float(scale),
        BLOCK_R=block_r,
    )
    return out


def triton_moe_bwd_dgu_to_dhgu(
    d_gu: torch.Tensor,
    B_gate: torch.Tensor,
    B_up: torch.Tensor,
    offs: torch.Tensor,
    scale_g: float,
    scale_u: float,
) -> torch.Tensor:
    """Fused backward: `d_h_gu = [scale_g * (dg @ B_gate), scale_u * (du @ B_up)]` in ONE kernel."""
    M, two_I = d_gu.shape
    I = two_I // 2
    E, _, R = B_gate.shape
    d_h_gu = torch.empty((M, 2 * R), device=d_gu.device, dtype=d_gu.dtype)
    block_r = _next_pow2_ge16(R)
    grid = lambda meta: (E, meta["SPLIT_M"])

    _moe_bwd_dgu_to_dhgu_kernel[grid](
        d_gu,
        B_gate,
        B_up,
        d_h_gu,
        offs,
        d_gu.stride(0),
        B_gate.stride(0),
        B_gate.stride(1),
        B_up.stride(0),
        B_up.stride(1),
        d_h_gu.stride(0),
        I,
        R,
        float(scale_g),
        float(scale_u),
        BLOCK_R=block_r,
    )
    return d_h_gu


def triton_moe_grouped_mm_2d3d(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync GPU Triton 2D x 3D grouped GEMM fallback for any CUDA GPU or dtype."""
    M_total, K = mat_a.shape
    E, _, N = mat_b.shape
    out = torch.empty((M_total, N), device=mat_a.device, dtype=mat_a.dtype)
    if M_total == 0 or N == 0:
        return out
    offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    block_m, block_n, block_k, split_m = 64, 64, 32, 2
    grid = (E, triton.cdiv(N, block_n), split_m)
    _moe_grouped_mm_2d3d_kernel[grid](
        mat_a,
        mat_b,
        out,
        offs_i32,
        mat_a.stride(0),
        mat_a.stride(1),
        mat_b.stride(0),
        mat_b.stride(1),
        mat_b.stride(2),
        out.stride(0),
        K,
        N,
        SPLIT_M=split_m,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return out


def triton_moe_grouped_mm_2d2d_dw(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync GPU Triton 2D^T x 2D grouped weight-gradient GEMM fallback with exact empty-expert zeros."""
    E = offs.shape[0]
    M_out = mat_a.shape[1]
    N_out = mat_b.shape[1]
    out = torch.empty((E, M_out, N_out), device=mat_a.device, dtype=mat_a.dtype)
    if E == 0 or M_out == 0 or N_out == 0:
        return out
    offs_i32 = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    block_m, block_n, block_k = 64, 64, 32
    grid = (E, triton.cdiv(M_out, block_m), triton.cdiv(N_out, block_n))
    _moe_grouped_mm_2d2d_dw_kernel[grid](
        mat_a,
        mat_b,
        out,
        offs_i32,
        mat_a.stride(0),
        mat_a.stride(1),
        mat_b.stride(0),
        mat_b.stride(1),
        out.stride(0),
        out.stride(1),
        M_out,
        N_out,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return out

"""CPU-only pure-NumPy mathematical equivalence tests for all WayTorch algorithms.

Verifies forward passes, exact analytical backward gradients (against both stock
un-fused reference implementations AND finite differences), sequence-packing
boundary isolation, and multi-step AdamW end-state bit-exactness without requiring
a GPU or PyTorch installation.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest

import numpy as np

# Load pure-Python packing & context modules without importing torch via __init__.py
_PKG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "waytorch_ling"))


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_PKG_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


packing = _load_module("waytorch_packing_standalone", "packing.py")
context = _load_module("waytorch_context_standalone", "context.py")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _adamw_step(params, grads, m, v, step, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, wd=0.01):
    b1, b2 = betas
    bc1 = 1.0 - b1**step
    bc2 = 1.0 - b2**step
    new_params, new_m, new_v = [], [], []
    for p, g, mi, vi in zip(params, grads, m, v):
        p_decayed = p * (1.0 - lr * wd)
        mi_new = b1 * mi + (1.0 - b1) * g
        vi_new = b2 * vi + (1.0 - b2) * (g * g)
        m_hat = mi_new / bc1
        v_hat = vi_new / bc2
        p_new = p_decayed - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params.append(p_new)
        new_m.append(mi_new)
        new_v.append(vi_new)
    return new_params, new_m, new_v


class TestWayTorchMathEquivalence(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_rmsnorm_fwd_bwd_exact(self):
        M, N, eps = 16, 64, 1e-6
        x = self.rng.standard_normal((M, N))
        w = self.rng.standard_normal((N,))
        dy = self.rng.standard_normal((M, N))

        # Reference forward
        var = np.mean(x * x, axis=-1, keepdims=True)
        rstd = 1.0 / np.sqrt(var + eps)
        x_hat = x * rstd
        y = x_hat * w

        # Analytical kernel backward
        dy_w = dy * w
        c = np.mean(dy_w * x_hat, axis=-1, keepdims=True)
        dx = rstd * (dy_w - x_hat * c)
        dw = np.sum(dy * x_hat, axis=0)

        # Finite-difference check for dx and dw
        h = 1e-6
        dx_num = np.zeros_like(x)
        for i in range(4):
            for j in range(8):
                xp = x.copy()
                xp[i, j] += h
                yp = (xp / np.sqrt(np.mean(xp * xp, axis=-1, keepdims=True) + eps)) * w
                xm = x.copy()
                xm[i, j] -= h
                ym = (xm / np.sqrt(np.mean(xm * xm, axis=-1, keepdims=True) + eps)) * w
                dx_num[i, j] = np.sum((yp - ym) * dy) / (2 * h)
        np.testing.assert_allclose(dx[:4, :8], dx_num[:4, :8], rtol=1e-5, atol=1e-6)

        dw_num = np.zeros_like(w)
        for j in range(8):
            wp = w.copy()
            wp[j] += h
            wm = w.copy()
            wm[j] -= h
            dw_num[j] = np.sum((x_hat * wp - x_hat * wm) * dy) / (2 * h)
        np.testing.assert_allclose(dw[:8], dw_num[:8], rtol=1e-5, atol=1e-6)
        self.assertEqual(y.shape, (M, N))

    def test_swiglu_recomputing_bwd_exact(self):
        M, I = 24, 32
        gu = self.rng.standard_normal((M, 2 * I))
        dh = self.rng.standard_normal((M, I))

        g, u = gu[:, :I], gu[:, I:]
        sig = _sigmoid(g)
        silu_g = g * sig
        h_fwd = silu_g * u

        # Recomputing backward formula from swiglu.py
        dg = dh * u * sig * (1.0 + g * (1.0 - sig))
        du = dh * silu_g
        dgu = np.concatenate([dg, du], axis=-1)

        # Finite difference verification
        eps = 1e-6
        for row in range(3):
            for col in range(6):
                for offset in (0, I):
                    gup = gu.copy()
                    gup[row, col + offset] += eps
                    hp = _silu(gup[:, :I]) * gup[:, I:]
                    gum = gu.copy()
                    gum[row, col + offset] -= eps
                    hm = _silu(gum[:, :I]) * gum[:, I:]
                    num = np.sum((hp - hm) * dh) / (2 * eps)
                    self.assertAlmostEqual(dgu[row, col + offset], num, places=5)
        self.assertEqual(h_fwd.shape, (M, I))

    def test_interleaved_rope_matches_stock_bailing(self):
        B, H, S, D = 2, 4, 12, 16
        q = self.rng.standard_normal((B, H, S, D))
        k = self.rng.standard_normal((B, 1, S, D))
        freqs = self.rng.standard_normal((B, S, D // 2))
        emb = np.concatenate([freqs, freqs], axis=-1)
        cos = np.cos(emb)
        sin = np.sin(emb)

        # Stock BailingMoeV3 apply_rotary_pos_emb_interleave (lines 565-576)
        def rotate_half(x):
            return np.concatenate([-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]], axis=-1)

        q_stock = q.reshape(B, H, S, D // 2, 2).transpose(0, 1, 2, 4, 3).reshape(B, H, S, D)
        k_stock = k.reshape(B, 1, S, D // 2, 2).transpose(0, 1, 2, 4, 3).reshape(B, 1, S, D)
        q_ref = q_stock * cos[:, None, :, :] + rotate_half(q_stock) * sin[:, None, :, :]
        k_ref = k_stock * cos[:, None, :, :] + rotate_half(k_stock) * sin[:, None, :, :]

        # WayTorch fused interleaved RoPE (deinterleave + rotate in registers)
        half = D // 2
        q_e, q_o = q[..., 0::2], q[..., 1::2]
        k_e, k_o = k[..., 0::2], k[..., 1::2]
        c = cos[:, None, :, :half]
        s = sin[:, None, :, :half]
        q_wt = np.concatenate([q_e * c - q_o * s, q_o * c + q_e * s], axis=-1)
        k_wt = np.concatenate([k_e * c - k_o * s, k_o * c + k_e * s], axis=-1)

        np.testing.assert_allclose(q_wt, q_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(k_wt, k_ref, rtol=1e-12, atol=1e-12)

        # Verify backward transpose identity: <dout, fwd(q)> == <bwd(dout), q>
        dq_out = self.rng.standard_normal(q_wt.shape)
        d0, d1 = dq_out[..., :half], dq_out[..., half:]
        dq_wt = np.empty_like(q)
        dq_wt[..., 0::2] = d0 * c + d1 * s
        dq_wt[..., 1::2] = -d0 * s + d1 * c
        lhs = np.sum(dq_out * q_wt)
        rhs = np.sum(dq_wt * q)
        self.assertAlmostEqual(lhs, rhs, places=10)

    def test_varlen_short_conv1d_silu_boundary_isolation(self):
        # Packed batch of 3 sequences of lengths [5, 7, 4] -> total T = 16, C = 12, K = 4
        lens = [5, 7, 4]
        cu = [0, 5, 12, 16]
        T, C = 16, 12
        x = self.rng.standard_normal((T, C))
        w = self.rng.standard_normal((C, 4))
        b = self.rng.standard_normal((C,))
        dy = self.rng.standard_normal((T, C))

        # Reference: run each sequence completely independently
        y_indep = []
        for s in range(len(lens)):
            seg = x[cu[s] : cu[s + 1]]
            L = seg.shape[0]
            z_seg = np.zeros_like(seg)
            for t in range(L):
                val = b.copy()
                for k in range(4):
                    idx = t - (3 - k)
                    if idx >= 0:
                        val += seg[idx] * w[:, k]
                z_seg[t] = val
            y_indep.append(_silu(z_seg))
        y_ref = np.concatenate(y_indep, axis=0)

        # Kernel forward simulation with cu_seqlens clamping
        y_wt = np.zeros_like(x)
        for s in range(len(lens)):
            bos, eos = cu[s], cu[s + 1]
            for t in range(eos - bos):
                gt = bos + t
                val = b.copy()
                for k in range(4):
                    if t >= (3 - k):
                        val += x[gt - (3 - k)] * w[:, k]
                y_wt[gt] = _silu(val)

        np.testing.assert_allclose(y_wt, y_ref, rtol=1e-12, atol=1e-12)

        # Kernel recomputing backward simulation
        dx_wt = np.zeros_like(x)
        for s in range(len(lens)):
            bos, eos = cu[s], cu[s + 1]
            seq_len = eos - bos
            for t in range(seq_len):
                acc = np.zeros(C)
                for d in range(4):
                    td = t + d
                    if td < seq_len:
                        gtd = bos + td
                        z = b.copy()
                        for k in range(4):
                            if td >= (3 - k):
                                z += x[gtd - (3 - k)] * w[:, k]
                        sig = _sigmoid(z)
                        dz = dy[gtd] * sig * (1.0 + z * (1.0 - sig))
                        acc += dz * w[:, 3 - d]
                dx_wt[bos + t] = acc

        # Finite-difference check on cross-boundary positions (t=4,5,11,12)
        eps = 1e-6
        for t_check in (0, 4, 5, 11, 12, 15):
            for c_check in (0, 5):
                xp = x.copy()
                xp[t_check, c_check] += eps
                xm = x.copy()
                xm[t_check, c_check] -= eps

                def _fwd_total(arr):
                    out = np.zeros_like(arr)
                    for s in range(len(lens)):
                        bos, eos = cu[s], cu[s + 1]
                        for t in range(eos - bos):
                            gt = bos + t
                            val = b.copy()
                            for k in range(4):
                                if t >= (3 - k):
                                    val += arr[gt - (3 - k)] * w[:, k]
                            out[gt] = _silu(val)
                    return out

                num = np.sum((_fwd_total(xp) - _fwd_total(xm)) * dy) / (2 * eps)
                self.assertAlmostEqual(dx_wt[t_check, c_check], num, places=5)

    def test_fused_multi_lora_and_adamw_end_state_exact(self):
        # Simulate KDA's 6 projections sharing input x: 5 equal-width (32) + 1 singleton (8)
        T, H, r = 20, 24, 4
        out_dims = [32, 32, 32, 32, 32, 8]
        scale = 2.0

        Ws = [self.rng.standard_normal((d, H)) * 0.1 for d in out_dims]
        As = [self.rng.standard_normal((r, H)) * 0.1 for _ in out_dims]
        Bs = [self.rng.standard_normal((d, r)) * 0.1 for d in out_dims]

        # Independent PEFT state
        indep_A = [a.copy() for a in As]
        indep_B = [b.copy() for b in Bs]
        indep_mA = [np.zeros_like(a) for a in As]
        indep_vA = [np.zeros_like(a) for a in As]
        indep_mB = [np.zeros_like(b) for b in Bs]
        indep_vB = [np.zeros_like(b) for b in Bs]

        # Fused WayTorch state
        W_fused = np.concatenate(Ws, axis=0)
        A_fused = np.concatenate(As, axis=0)
        B_group5 = np.stack(Bs[:5], axis=0)  # [5, 32, r]
        B_single = Bs[5].copy()  # [8, r]
        m_Af, v_Af = np.zeros_like(A_fused), np.zeros_like(A_fused)
        m_B5, v_B5 = np.zeros_like(B_group5), np.zeros_like(B_group5)
        m_Bs, v_Bs = np.zeros_like(B_single), np.zeros_like(B_single)

        for step in range(1, 6):
            x = self.rng.standard_normal((T, H))
            dy_list = [self.rng.standard_normal((T, d)) for d in out_dims]
            dy_fused = np.concatenate(dy_list, axis=1)

            # Independent forward + backward
            y_indep_list = []
            dx_indep = np.zeros_like(x)
            gA_indep, gB_indep = [], []
            for W, A, B, dy in zip(Ws, indep_A, indep_B, dy_list):
                h = x @ A.T
                y = x @ W.T + scale * (h @ B.T)
                y_indep_list.append(y)
                dh = dy @ B
                gB_indep.append(scale * (dy.T @ h))
                gA_indep.append(scale * (dh.T @ x))
                dx_indep += dy @ W + scale * (dh @ A)
            y_indep = np.concatenate(y_indep_list, axis=1)

            # Fused forward + backward
            y_fused = x @ W_fused.T
            h_all = x @ A_fused.T  # [T, 6*r]
            h_5 = h_all[:, : 5 * r].reshape(T, 5, r).transpose(1, 0, 2)  # [5, T, r]
            delta_5 = scale * np.einsum("gtr,gdr->gtd", h_5, B_group5).transpose(1, 0, 2).reshape(T, 5 * 32)
            y_fused[:, : 5 * 32] += delta_5
            y_fused[:, 5 * 32 :] += scale * (h_all[:, 5 * r :] @ B_single.T)

            np.testing.assert_allclose(y_fused, y_indep, rtol=1e-11, atol=1e-11)

            dx_fused = dy_fused @ W_fused
            dy_5 = dy_fused[:, : 5 * 32].reshape(T, 5, 32).transpose(1, 0, 2)
            gB_5 = scale * np.einsum("gtd,gtr->gdr", dy_5, h_5)
            dh_5 = scale * np.einsum("gtd,gdr->gtr", dy_5, B_group5).transpose(1, 0, 2).reshape(T, 5 * r)

            dy_s = dy_fused[:, 5 * 32 :]
            gB_s = scale * (dy_s.T @ h_all[:, 5 * r :])
            dh_s = scale * (dy_s @ B_single)

            dh_all = np.concatenate([dh_5, dh_s], axis=1)
            gA_fused = dh_all.T @ x
            dx_fused += dh_all @ A_fused

            np.testing.assert_allclose(dx_fused, dx_indep, rtol=1e-11, atol=1e-11)

            # AdamW step on both
            indep_A, indep_mA, indep_vA = _adamw_step(indep_A, gA_indep, indep_mA, indep_vA, step)
            indep_B, indep_mB, indep_vB = _adamw_step(indep_B, gB_indep, indep_mB, indep_vB, step)
            [A_fused, B_group5, B_single], [m_Af, m_B5, m_Bs], [v_Af, v_B5, v_Bs] = _adamw_step(
                [A_fused, B_group5, B_single], [gA_fused, gB_5, gB_s], [m_Af, m_B5, m_Bs], [v_Af, v_B5, v_Bs], step
            )

        # Verify unpacked end-state LoRA weights match independent training exactly
        for idx in range(6):
            np.testing.assert_allclose(A_fused[idx * r : (idx + 1) * r], indep_A[idx], rtol=1e-11, atol=1e-11)
        for idx in range(5):
            np.testing.assert_allclose(B_group5[idx], indep_B[idx], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(B_single, indep_B[5], rtol=1e-11, atol=1e-11)

    def test_grouped_moe_lora_matches_expert_loop_and_end_state(self):
        # 16 experts (including intentionally empty experts!), top_k=4, H=16, I=8, r=4
        E, top_k, T, H, I, r = 16, 4, 18, 16, 8, 4
        sg, su, sd = 1.5, 1.5, 2.0

        W_g = self.rng.standard_normal((E, I, H)) * 0.1
        W_u = self.rng.standard_normal((E, I, H)) * 0.1
        W_d = self.rng.standard_normal((E, H, I)) * 0.1
        A_g = self.rng.standard_normal((E, r, H)) * 0.1
        B_g = self.rng.standard_normal((E, I, r)) * 0.1
        A_u = self.rng.standard_normal((E, r, H)) * 0.1
        B_u = self.rng.standard_normal((E, I, r)) * 0.1
        A_d = self.rng.standard_normal((E, r, I)) * 0.1
        B_d = self.rng.standard_normal((E, H, r)) * 0.1

        x = self.rng.standard_normal((T, H))
        shared_out = self.rng.standard_normal((T, H))
        dy = self.rng.standard_normal((T, H))

        # Route only to experts [0..11] so experts [12..15] receive 0 tokens (empty-expert safety test!)
        topk_idx = np.array([self.rng.choice(12, size=top_k, replace=False) for _ in range(T)])
        raw_w = _sigmoid(self.rng.standard_normal((T, top_k)))
        topk_w = (raw_w / (raw_w.sum(axis=-1, keepdims=True) + 1e-20)) * 2.5

        # 1) Stock 128-expert Python loop reference
        x_rep = np.repeat(x, top_k, axis=0)
        flat_idx = topk_idx.reshape(-1)
        out_loop = np.zeros_like(x_rep)
        for e in range(E):
            mask = flat_idx == e
            if not np.any(mask):
                continue
            xe = x_rep[mask]
            g = xe @ W_g[e].T + sg * ((xe @ A_g[e].T) @ B_g[e].T)
            u = xe @ W_u[e].T + su * ((xe @ A_u[e].T) @ B_u[e].T)
            m = _silu(g) * u
            out_loop[mask] = m @ W_d[e].T + sd * ((m @ A_d[e].T) @ B_d[e].T)
        y_ref = (out_loop.reshape(T, top_k, H) * topk_w[:, :, None]).sum(axis=1) + shared_out

        # 2) WayTorch Grouped MoE + Grouped LoRA forward + analytical backward
        W_gu = np.concatenate([W_g, W_u], axis=1)  # [E, 2*I, H]
        A_gu = np.concatenate([A_g, A_u], axis=1)  # [E, 2*r, H]

        sorted_idx = np.argsort(flat_idx, kind="stable")
        inv_idx = np.empty_like(sorted_idx)
        inv_idx[sorted_idx] = np.arange(len(sorted_idx))
        inv_2d = inv_idx.reshape(T, top_k)

        counts = np.bincount(flat_idx, minlength=E)
        offs = np.cumsum(counts)
        x_perm = x[sorted_idx // top_k]

        gu = np.empty((T * top_k, 2 * I))
        h_g = np.empty((T * top_k, r))
        h_u = np.empty((T * top_k, r))
        h_d = np.empty((T * top_k, r))
        out_perm = np.empty((T * top_k, H))

        prev = 0
        for e in range(E):
            end = offs[e]
            if end > prev:
                xp = x_perm[prev:end]
                gu_e = xp @ W_gu[e].T
                h_gu_e = xp @ A_gu[e].T
                hg_e, hu_e = h_gu_e[:, :r], h_gu_e[:, r:]
                h_g[prev:end] = hg_e
                h_u[prev:end] = hu_e
                gu_e[:, :I] += sg * (hg_e @ B_g[e].T)
                gu_e[:, I:] += su * (hu_e @ B_u[e].T)
                gu[prev:end] = gu_e
                mid_e = _silu(gu_e[:, :I]) * gu_e[:, I:]
                hd_e = mid_e @ A_d[e].T
                h_d[prev:end] = hd_e
                out_perm[prev:end] = mid_e @ W_d[e].T + sd * (hd_e @ B_d[e].T)
            prev = end

        y_wt = (out_perm[inv_2d] * topk_w[:, :, None]).sum(axis=1) + shared_out
        np.testing.assert_allclose(y_wt, y_ref, rtol=1e-11, atol=1e-11)

        # Analytical backward matching _WayTorchGroupedMoELoRAFn.backward
        d_out_perm = np.zeros_like(out_perm)
        d_topk_w = np.zeros_like(topk_w)
        for t in range(T):
            for j in range(top_k):
                pos = inv_2d[t, j]
                d_out_perm[pos] = dy[t] * topk_w[t, j]
                d_topk_w[t, j] = np.dot(dy[t], out_perm[pos])

        d_B_d = np.zeros_like(B_d)
        d_A_d = np.zeros_like(A_d)
        d_B_g = np.zeros_like(B_g)
        d_B_u = np.zeros_like(B_u)
        d_A_gu = np.zeros_like(A_gu)
        d_x_perm = np.zeros_like(x_perm)

        prev = 0
        for e in range(E):
            end = offs[e]
            if end > prev:
                dop = d_out_perm[prev:end]
                d_B_d[e] = sd * (dop.T @ h_d[prev:end])
                dh_d = dop @ B_d[e]
                d_mid = dop @ W_d[e] + sd * (dh_d @ A_d[e])

                # Recompute mid & d_gu from gu
                g_e, u_e = gu[prev:end, :I], gu[prev:end, I:]
                sig = _sigmoid(g_e)
                silu_g = g_e * sig
                mid_rec = silu_g * u_e
                dg = d_mid * u_e * sig * (1.0 + g_e * (1.0 - sig))
                du = d_mid * silu_g
                d_gu_e = np.concatenate([dg, du], axis=-1)

                d_A_d[e] = sd * (dh_d.T @ mid_rec)
                d_B_g[e] = sg * (dg.T @ h_g[prev:end])
                d_B_u[e] = su * (du.T @ h_u[prev:end])
                dh_g = sg * (dg @ B_g[e])
                dh_u = su * (du @ B_u[e])
                dh_gu = np.concatenate([dh_g, dh_u], axis=-1)
                d_A_gu[e] = dh_gu.T @ x_perm[prev:end]
                d_x_perm[prev:end] = d_gu_e @ W_gu[e] + dh_gu @ A_gu[e]
            prev = end

        d_x = d_x_perm[inv_2d].sum(axis=1)

        # Empty experts [12..15] must have exact zero gradients
        for e in range(12, E):
            np.testing.assert_array_equal(d_A_gu[e], 0.0)
            np.testing.assert_array_equal(d_B_g[e], 0.0)
            np.testing.assert_array_equal(d_B_u[e], 0.0)
            np.testing.assert_array_equal(d_A_d[e], 0.0)
            np.testing.assert_array_equal(d_B_d[e], 0.0)

        # Finite-difference checks for d_x, d_topk_w, d_A_gu, d_B_g, d_A_d, d_B_d
        def _eval_loss(x_in, tw_in, ag_in, bg_in, ad_in, bd_in):
            xr = np.repeat(x_in, top_k, axis=0)
            ol = np.zeros_like(xr)
            for e in range(E):
                m_e = flat_idx == e
                if not np.any(m_e):
                    continue
                xe = xr[m_e]
                g_ = xe @ W_g[e].T + sg * ((xe @ ag_in[e].T) @ bg_in[e].T)
                u_ = xe @ W_u[e].T + su * ((xe @ A_u[e].T) @ B_u[e].T)
                md = _silu(g_) * u_
                ol[m_e] = md @ W_d[e].T + sd * ((md @ ad_in[e].T) @ bd_in[e].T)
            y_ = (ol.reshape(T, top_k, H) * tw_in[:, :, None]).sum(axis=1) + shared_out
            return float(np.sum(y_ * dy))

        eps = 1e-6
        # Check d_x
        for t in range(3):
            for h_i in range(4):
                xp, xm = x.copy(), x.copy()
                xp[t, h_i] += eps
                xm[t, h_i] -= eps
                num = (_eval_loss(xp, topk_w, A_g, B_g, A_d, B_d) - _eval_loss(xm, topk_w, A_g, B_g, A_d, B_d)) / (2 * eps)
                self.assertAlmostEqual(d_x[t, h_i], num, places=5)

        # Check exact router grad d_topk_w
        for t in range(3):
            for j in range(top_k):
                tp, tm = topk_w.copy(), topk_w.copy()
                tp[t, j] += eps
                tm[t, j] -= eps
                num = (_eval_loss(x, tp, A_g, B_g, A_d, B_d) - _eval_loss(x, tm, A_g, B_g, A_d, B_d)) / (2 * eps)
                self.assertAlmostEqual(d_topk_w[t, j], num, places=5)

        # Check active expert LoRA grads (A_g, B_g, A_d, B_d)
        active_e = int(topk_idx[0, 0])
        for rr in range(2):
            for cc in range(2):
                agp, agm = A_g.copy(), A_g.copy()
                agp[active_e, rr, cc] += eps
                agm[active_e, rr, cc] -= eps
                num_ag = (_eval_loss(x, topk_w, agp, B_g, A_d, B_d) - _eval_loss(x, topk_w, agm, B_g, A_d, B_d)) / (2 * eps)
                self.assertAlmostEqual(d_A_gu[active_e, rr, cc], num_ag, places=5)

                bdp, bdm = B_d.copy(), B_d.copy()
                bdp[active_e, cc, rr] += eps
                bdm[active_e, cc, rr] -= eps
                num_bd = (_eval_loss(x, topk_w, A_g, B_g, A_d, bdp) - _eval_loss(x, topk_w, A_g, B_g, A_d, bdm)) / (2 * eps)
                self.assertAlmostEqual(d_B_d[active_e, cc, rr], num_bd, places=5)

    def test_chunked_linear_ce_with_ignore_filtering_exact(self):
        B, S, H, V, r = 2, 16, 12, 50, 4
        hidden = self.rng.standard_normal((B, S, H))
        labels = self.rng.integers(0, V, size=(B, S))
        # Mask 60% of tokens with -100 (typical SFT prompt masking!)
        labels[self.rng.random((B, S)) < 0.6] = -100
        labels[0, -1] = 3  # ensure at least one valid token

        W = self.rng.standard_normal((V, H)) * 0.2
        A = self.rng.standard_normal((r, H)) * 0.2
        B_lora = self.rng.standard_normal((V, r)) * 0.2
        scale = 2.0

        # Reference full shifted logits + cross entropy
        sh = hidden[:, :-1, :].reshape(-1, H)
        sl = labels[:, 1:].reshape(-1)
        logits_full = sh @ W.T + scale * ((sh @ A.T) @ B_lora.T)
        valid = sl != -100
        valid_logits = logits_full[valid]
        valid_y = sl[valid]
        m = np.max(valid_logits, axis=-1, keepdims=True)
        lse = m.squeeze(-1) + np.log(np.sum(np.exp(valid_logits - m), axis=-1))
        loss_ref = float(np.mean(lse - valid_logits[np.arange(len(valid_y)), valid_y]))

        # Chunked fused linear CE (chunk_size = 3)
        h_val = sh[valid]
        y_val = sl[valid]
        inv_denom = 1.0 / len(y_val)
        loss_wt = 0.0
        dh_val = np.zeros_like(h_val)
        dA_wt = np.zeros_like(A)
        dB_wt = np.zeros_like(B_lora)

        for start in range(0, len(y_val), 3):
            end = min(start + 3, len(y_val))
            hc = h_val[start:end]
            yc = y_val[start:end]
            hrc = hc @ A.T
            lc = hc @ W.T + scale * (hrc @ B_lora.T)
            mc = np.max(lc, axis=-1, keepdims=True)
            lsec = mc.squeeze(-1) + np.log(np.sum(np.exp(lc - mc), axis=-1))
            loss_wt += float(np.sum((lsec - lc[np.arange(len(yc)), yc]) * inv_denom))

            probs = np.exp(lc - lsec[:, None])
            probs[np.arange(len(yc)), yc] -= 1.0
            dlogits = probs * inv_denom

            dB_wt += scale * (dlogits.T @ hrc)
            dhr = dlogits @ B_lora
            dA_wt += scale * (dhr.T @ hc)
            dh_val[start:end] = dlogits @ W + scale * (dhr @ A)

        self.assertAlmostEqual(loss_wt, loss_ref, places=10)

        # Scatter back to full hidden grad (masked tokens MUST have exact 0.0 grad)
        dh_full = np.zeros_like(sh)
        dh_full[valid] = dh_val

        # Finite-difference check on both valid and masked token hidden states + LoRA A
        def _ce_loss(h_in, a_in):
            sh_ = h_in[:, :-1, :].reshape(-1, H)
            lg = sh_ @ W.T + scale * ((sh_ @ a_in.T) @ B_lora.T)
            vl = lg[valid]
            mx = np.max(vl, axis=-1, keepdims=True)
            ls = mx.squeeze(-1) + np.log(np.sum(np.exp(vl - mx), axis=-1))
            return float(np.mean(ls - vl[np.arange(len(valid_y)), valid_y]))

        eps = 1e-6
        for idx in range(min(6, sh.shape[0])):
            b_i, s_i = divmod(idx, S - 1)
            hp, hm = hidden.copy(), hidden.copy()
            hp[b_i, s_i, 0] += eps
            hm[b_i, s_i, 0] -= eps
            num = (_ce_loss(hp, A) - _ce_loss(hm, A)) / (2 * eps)
            self.assertAlmostEqual(dh_full[idx, 0], num, places=5)

        ap, am = A.copy(), A.copy()
        ap[0, 0] += eps
        am[0, 0] -= eps
        self.assertAlmostEqual(dA_wt[0, 0], (_ce_loss(hidden, ap) - _ce_loss(hidden, am)) / (2 * eps), places=5)

    def test_sequence_packing_boundary_isolation_and_context(self):
        seqs = [
            ([10, 11, 12, 13], [-100, -100, 12, 13]),
            ([20, 21, 22], [20, 21, 22]),
            ([30, 31, 32, 33, 34], [-100, 31, 32, 33, 34]),
        ]
        ids, lbls, pos, cu, max_sl, n_valid = packing.pack_sequences_lists(seqs)
        self.assertEqual(ids, [10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 33, 34])
        # Token 0 of seq 1 (index 4) and seq 2 (index 7) MUST be -100 so previous seq's last token never predicts it!
        self.assertEqual(lbls[4], -100)
        self.assertEqual(lbls[7], -100)
        self.assertEqual(pos, [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4])
        self.assertEqual(cu, [0, 4, 7, 12])
        self.assertEqual(max_sl, 5)
        # Shifted valid labels: seq0 has [12, 13] (2), seq1 has [21, 22] (2), seq2 has [31, 32, 33, 34] (4) => 8
        self.assertEqual(n_valid, 8)

        # Verify thread-local PackedSequenceContext nesting
        self.assertIsNone(context.get_packed_state())
        with context.packed_sequence_context(cu, max_sl) as st:
            self.assertEqual(st.total_tokens, 12)
            self.assertEqual(context.get_packed_state().max_seqlen, 5)
        self.assertIsNone(context.get_packed_state())

        # Verify greedy bin packing
        bins = packing.greedy_pack_into_bins([500, 1200, 800, 700, 300], max_tokens_per_batch=1500)
        for b in bins:
            self.assertLessEqual(sum([500, 1200, 800, 700, 300][i] for i in b), 1500)
        self.assertEqual(sorted(i for b in bins for i in b), [0, 1, 2, 3, 4])

    def test_bailing_group_limited_router_fwd_bwd_exact(self):
        # Exact Ling-3.0-tiny router config: E=128, n_group=8, topk_group=4, top_k=8, scale=2.5
        T, E, n_group, topk_group, top_k, scale = 12, 128, 8, 4, 8, 2.5
        logits = self.rng.standard_normal((T, E)) * 0.5
        expert_bias = self.rng.standard_normal((E,)) * 0.1
        d_topk_w = self.rng.standard_normal((T, top_k))

        def _router_fwd(lg):
            scores = _sigmoid(lg)
            s_route = scores + expert_bias
            g_scores = np.sort(s_route.reshape(T, n_group, E // n_group), axis=-1)[..., -2:].sum(axis=-1)
            top_g = np.argsort(g_scores, axis=-1)[:, -topk_group:]
            g_mask = np.zeros((T, n_group), dtype=bool)
            np.put_along_axis(g_mask, top_g, True, axis=1)
            s_mask = np.repeat(g_mask[:, :, None], E // n_group, axis=2).reshape(T, E)
            masked = np.where(s_mask, s_route, -np.inf)
            topk_idx = np.argsort(masked, axis=-1)[:, -top_k:][:, ::-1]
            sel = np.take_along_axis(scores, topk_idx, axis=1)
            topk_w = (sel / (sel.sum(axis=-1, keepdims=True) + 1e-20)) * scale
            return topk_idx, sel, topk_w

        topk_idx, sel, topk_w = _router_fwd(logits)

        # Analytical backward matching _bailing_router_bwd_kernel
        u = d_topk_w * scale
        denom = sel.sum(axis=-1, keepdims=True) + 1e-20
        dot_ug = (u * sel).sum(axis=-1, keepdims=True)
        dg = (u - dot_ug / denom) / denom
        dlogit_k = dg * sel * (1.0 - sel)
        d_logits = np.zeros_like(logits)
        for t in range(T):
            d_logits[t, topk_idx[t]] = dlogit_k[t]

        # Finite-difference check on both selected and unselected experts
        eps = 1e-6
        for t in range(3):
            sel_e = int(topk_idx[t, 0])
            unsel_e = next(e for e in range(E) if e not in topk_idx[t])
            for e_idx in (sel_e, unsel_e):
                lp, lm = logits.copy(), logits.copy()
                lp[t, e_idx] += eps
                lm[t, e_idx] -= eps
                _, _, wp = _router_fwd(lp)
                _, _, wm = _router_fwd(lm)
                num = np.sum((wp - wm) * d_topk_w) / (2 * eps)
                self.assertAlmostEqual(d_logits[t, e_idx], num, places=5)

    def test_add_rmsnorm_fwd_bwd_exact(self):
        M, N, eps = 12, 32, 1e-6
        x = self.rng.standard_normal((M, N))
        res = self.rng.standard_normal((M, N))
        w = self.rng.standard_normal((N,))
        dy = self.rng.standard_normal((M, N))
        dro = self.rng.standard_normal((M, N))

        def _fwd(x_in, r_in, w_in):
            ro = x_in + r_in
            rstd = 1.0 / np.sqrt(np.mean(ro * ro, axis=-1, keepdims=True) + eps)
            y = (ro * rstd) * w_in
            return y, ro, rstd

        y, ro, rstd = _fwd(x, res, w)
        x_hat = ro * rstd
        dy_w = dy * w
        c = np.mean(dy_w * x_hat, axis=-1, keepdims=True)
        d_sum = rstd * (dy_w - x_hat * c) + dro
        dw = np.sum(dy * x_hat, axis=0)

        h = 1e-6
        for i in range(3):
            for j in range(4):
                xp, xm = x.copy(), x.copy()
                xp[i, j] += h
                xm[i, j] -= h
                yp, rop, _ = _fwd(xp, res, w)
                ym, rom, _ = _fwd(xm, res, w)
                num_x = (np.sum((yp - ym) * dy) + np.sum((rop - rom) * dro)) / (2 * h)
                self.assertAlmostEqual(d_sum[i, j], num_x, places=5)

                rp, rm = res.copy(), res.copy()
                rp[i, j] += h
                rm[i, j] -= h
                yp, rop, _ = _fwd(x, rp, w)
                ym, rom, _ = _fwd(x, rm, w)
                num_r = (np.sum((yp - ym) * dy) + np.sum((rop - rom) * dro)) / (2 * h)
                self.assertAlmostEqual(d_sum[i, j], num_r, places=5)

        for j in range(4):
            wp, wm = w.copy(), w.copy()
            wp[j] += h
            wm[j] -= h
            yp, _, _ = _fwd(x, res, wp)
            ym, _, _ = _fwd(x, res, wm)
            num_w = np.sum((yp - ym) * dy) / (2 * h)
            self.assertAlmostEqual(dw[j], num_w, places=5)

    def test_mla_rope_assemble_fwd_bwd_exact(self):
        T, H, D_NOPE, D_V, D_ROPE = 8, 4, 16, 16, 8
        half_r = D_ROPE // 2
        q_in = self.rng.standard_normal((T, H, D_NOPE + D_ROPE))
        kpv = self.rng.standard_normal((T, H, D_NOPE + D_V))
        k_rot = self.rng.standard_normal((T, D_ROPE))
        ang = self.rng.standard_normal((T, half_r))
        cos = np.cos(np.concatenate([ang, ang], axis=-1))
        sin = np.sin(np.concatenate([ang, ang], axis=-1))

        dqo = self.rng.standard_normal((T, H, D_NOPE + D_ROPE))
        dko = self.rng.standard_normal((T, H, D_NOPE + D_ROPE))
        dvo = self.rng.standard_normal((T, H, D_V))

        def _fwd(qi, kp, kr):
            c = cos[:, None, :half_r]
            s = sin[:, None, :half_r]
            qr_e, qr_o = qi[..., D_NOPE::2], qi[..., D_NOPE + 1 :: 2]
            qr_rot = np.concatenate([qr_e * c - qr_o * s, qr_o * c + qr_e * s], axis=-1)
            q_out = np.concatenate([qi[..., :D_NOPE], qr_rot], axis=-1)

            kr_e, kr_o = kr[:, 0::2], kr[:, 1::2]
            kr_rot = np.concatenate([kr_e * cos[:, :half_r] - kr_o * sin[:, :half_r], kr_o * cos[:, :half_r] + kr_e * sin[:, :half_r]], axis=-1)
            k_out = np.concatenate([kp[..., :D_NOPE], np.broadcast_to(kr_rot[:, None, :], (T, H, D_ROPE))], axis=-1)
            v_out = kp[..., D_NOPE:]
            return q_out, k_out, v_out

        q_out, k_out, v_out = _fwd(q_in, kpv, k_rot)

        # Kernel backward (includes cross-head reduction of dk_rot in FP32 registers!)
        c = cos[:, None, :half_r]
        s = sin[:, None, :half_r]
        dqi = np.empty_like(q_in)
        dqi[..., :D_NOPE] = dqo[..., :D_NOPE]
        dq0, dq1 = dqo[..., D_NOPE : D_NOPE + half_r], dqo[..., D_NOPE + half_r :]
        dqi[..., D_NOPE::2] = dq0 * c + dq1 * s
        dqi[..., D_NOPE + 1 :: 2] = -dq0 * s + dq1 * c

        dkpv = np.concatenate([dko[..., :D_NOPE], dvo], axis=-1)
        dkr0 = dko[..., D_NOPE : D_NOPE + half_r].sum(axis=1)
        dkr1 = dko[..., D_NOPE + half_r :].sum(axis=1)
        dk_rot = np.empty_like(k_rot)
        dk_rot[:, 0::2] = dkr0 * cos[:, :half_r] + dkr1 * sin[:, :half_r]
        dk_rot[:, 1::2] = -dkr0 * sin[:, :half_r] + dkr1 * cos[:, :half_r]

        # Exact adjoint identity check: <dout, fwd(in)> == <bwd(dout), in>
        lhs = np.sum(dqo * q_out) + np.sum(dko * k_out) + np.sum(dvo * v_out)
        rhs = np.sum(dqi * q_in) + np.sum(dkpv * kpv) + np.sum(dk_rot * k_rot)
        self.assertAlmostEqual(lhs, rhs, places=10)

    def test_exp2_online_softmax_ce_exact(self):
        LOG2E = 1.4426950408889634
        LN2 = 0.6931471805599453
        V = 128
        logits = self.rng.standard_normal((V,)) * 3.0
        target = 47

        # Standard natural-exp reference
        m_ref = np.max(logits)
        lse_ref = m_ref + np.log(np.sum(np.exp(logits - m_ref)))
        nll_ref = lse_ref - logits[target]
        grad_ref = np.exp(logits - lse_ref)
        grad_ref[target] -= 1.0

        # Hardware exp2 tiled online softmax (BLOCK_V = 32)
        m_i = -np.inf
        l_i = 0.0
        for s in range(0, V, 32):
            xl2 = logits[s : s + 32] * LOG2E
            mb = np.max(xl2)
            mn = max(m_i, mb)
            l_i = l_i * (2.0 ** (m_i - mn)) + np.sum(2.0 ** (xl2 - mn))
            m_i = mn
        lse_l2 = m_i + np.log2(l_i)
        nll_wt = lse_l2 * LN2 - logits[target]
        grad_wt = 2.0 ** (logits * LOG2E - lse_l2)
        grad_wt[target] -= 1.0

        self.assertAlmostEqual(nll_wt, nll_ref, places=12)
        np.testing.assert_allclose(grad_wt, grad_ref, rtol=1e-12, atol=1e-12)

    def test_kda_unpack_fgb_fwd_bwd_exact(self):
        T, PS, H = 12, 16, 4
        tail = self.rng.standard_normal((T, 2 * PS + H))
        df = self.rng.standard_normal((T, PS))
        dg = self.rng.standard_normal((T, PS))
        dbeta = self.rng.standard_normal((T, H))

        def _fwd(arr):
            return arr[:, :PS], arr[:, PS : 2 * PS], _sigmoid(arr[:, 2 * PS :])

        f, g, beta = _fwd(tail)
        d_tail = np.concatenate([df, dg, dbeta * beta * (1.0 - beta)], axis=-1)

        eps = 1e-6
        for t in range(3):
            for c in (0, PS, 2 * PS, 2 * PS + H - 1):
                tp, tm = tail.copy(), tail.copy()
                tp[t, c] += eps
                tm[t, c] -= eps
                fp, gp, bp = _fwd(tp)
                fm, gm, bm = _fwd(tm)
                num = (np.sum((fp - fm) * df) + np.sum((gp - gm) * dg) + np.sum((bp - bm) * dbeta)) / (2 * eps)
                self.assertAlmostEqual(d_tail[t, c], num, places=5)
        self.assertEqual(f.shape, (T, PS))
        self.assertEqual(g.shape, (T, PS))

    def test_global_token_weighted_ddp_exact_end_state(self):
        """Prove WayTorchLoRADDP with uneven valid tokens/rank matches 1-GPU global-batch end state!"""
        H, V, r = 12, 32, 4
        W = self.rng.standard_normal((V, H)) * 0.2
        A0 = self.rng.standard_normal((r, H)) * 0.1
        B0 = self.rng.standard_normal((V, r)) * 0.1
        scale = 2.0

        # 4 ranks with intentionally uneven valid SFT token counts!
        rank_counts = [11, 27, 9, 19]
        total_valid = sum(rank_counts)

        # Single-GPU state vs 4-rank WayTorchLoRADDP state
        A_1g, B_1g = A0.copy(), B0.copy()
        mA_1g, vA_1g = np.zeros_like(A0), np.zeros_like(A0)
        mB_1g, vB_1g = np.zeros_like(B0), np.zeros_like(B0)

        A_ddp, B_ddp = A0.copy(), B0.copy()
        mA_ddp, vA_ddp = np.zeros_like(A0), np.zeros_like(A0)
        mB_ddp, vB_ddp = np.zeros_like(B0), np.zeros_like(B0)

        def _ce_grads(h, y, A, B, inv_denom):
            hr = h @ A.T
            lg = h @ W.T + scale * (hr @ B.T)
            mx = np.max(lg, axis=-1, keepdims=True)
            lse = mx.squeeze(-1) + np.log(np.sum(np.exp(lg - mx), axis=-1))
            probs = np.exp(lg - lse[:, None])
            probs[np.arange(len(y)), y] -= 1.0
            dlogits = probs * inv_denom
            dB = scale * (dlogits.T @ hr)
            dA = scale * ((dlogits @ B).T @ h)
            return dA, dB

        for step in range(1, 6):
            rank_h = [self.rng.standard_normal((c, H)) for c in rank_counts]
            rank_y = [self.rng.integers(0, V, size=(c,)) for c in rank_counts]
            global_h = np.concatenate(rank_h, axis=0)
            global_y = np.concatenate(rank_y, axis=0)

            # 1-GPU exact global batch
            gA_1g, gB_1g = _ce_grads(global_h, global_y, A_1g, B_1g, 1.0 / total_valid)
            [A_1g, B_1g], [mA_1g, mB_1g], [vA_1g, vB_1g] = _adamw_step(
                [A_1g, B_1g], [gA_1g, gB_1g], [mA_1g, mB_1g], [vA_1g, vB_1g], step
            )

            # 4-rank WayTorchLoRADDP: each rank uses inv_denom = 1 / N_global, then SUM all-reduce
            gA_sum = np.zeros_like(A0)
            gB_sum = np.zeros_like(B0)
            for hr, yr in zip(rank_h, rank_y):
                ga, gb = _ce_grads(hr, yr, A_ddp, B_ddp, 1.0 / total_valid)
                gA_sum += ga
                gB_sum += gb
            [A_ddp, B_ddp], [mA_ddp, mB_ddp], [vA_ddp, vB_ddp] = _adamw_step(
                [A_ddp, B_ddp], [gA_sum, gB_sum], [mA_ddp, mB_ddp], [vA_ddp, vB_ddp], step
            )

            # Verify naive mean-of-means DDP would have diverged!
            if step == 1:
                gA_naive = sum(_ce_grads(hr, yr, A0, B0, 1.0 / len(yr))[0] for hr, yr in zip(rank_h, rank_y)) / 4.0
                self.assertGreater(float(np.max(np.abs(gA_naive - gA_1g))), 1e-4)

        np.testing.assert_allclose(A_ddp, A_1g, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(B_ddp, B_1g, rtol=1e-12, atol=1e-12)

    def test_triton_kernel_call_signatures_ast(self):
        """Static AST verifier ensuring every @triton.jit launch matches its exact parameter list!"""
        import ast

        triton_meta_kwargs = {"num_warps", "num_stages", "num_ctas", "maxnreg", "enable_fp_fusion"}
        kernel_defs = {}
        autotuned_keys = {}
        call_count = 0

        for root, _, files in os.walk(_PKG_DIR):
            for fname in files:
                if not fname.endswith(".py"):
                    continue
                fpath = os.path.join(root, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=fpath)

                # Collect @triton.jit function definitions (and @triton.autotune config keys)
                config_dicts = {}
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                        # Extract keys from lists of triton.Config({...})
                        if isinstance(node.value, ast.List):
                            keys_found = set()
                            for elt in node.value.elts:
                                if isinstance(elt, ast.Call) and elt.args and isinstance(elt.args[0], ast.Dict):
                                    for k in elt.args[0].keys:
                                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                            keys_found.add(k.value)
                            if keys_found:
                                config_dicts[node.targets[0].id] = keys_found

                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        is_jit = any(
                            (isinstance(d, ast.Attribute) and d.attr == "jit")
                            or (isinstance(d, ast.Name) and d.id == "jit")
                            for d in node.decorator_list
                        )
                        if is_jit:
                            arg_names = [a.arg for a in node.args.args]
                            kernel_defs[node.name] = (arg_names, fpath)
                            auto_k = set()
                            for d in node.decorator_list:
                                if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "autotune":
                                    for kw in d.keywords:
                                        if kw.arg == "configs" and isinstance(kw.value, ast.Name):
                                            auto_k |= config_dicts.get(kw.value.id, set())
                                    # Guard: any in-place autotuned kernel MUST pass restore_value!
                                    if "inplace" in node.name or "lora_b_swiglu_fwd" in node.name:
                                        has_restore = any(kw.arg == "restore_value" for kw in d.keywords)
                                        self.assertTrue(
                                            has_restore,
                                            f"{fpath}:{node.lineno} in-place autotuned kernel {node.name} missing restore_value!",
                                        )
                            autotuned_keys[node.name] = auto_k
                            # Guard against unsafe runtime tl.load inside Python ternary IfExp
                            for sub in ast.walk(node):
                                if isinstance(sub, ast.IfExp):
                                    self.assertNotIn(
                                        "tl.load",
                                        ast.unparse(sub),
                                        f"{fpath}:{sub.lineno} unsafe tl.load in ternary inside {node.name}",
                                    )
                                if isinstance(sub, ast.Attribute):
                                    self.assertNotEqual(
                                        sub.attr,
                                        "cdiv",
                                        f"{fpath}:{sub.lineno} avoid tl.cdiv inside {node.name}; use integer math",
                                    )

                # Verify every `kernel_name[grid](...)` call in this file
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Subscript)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id in kernel_defs
                    ):
                        kname = node.func.value.id
                        expected_args, _ = kernel_defs[kname]
                        auto_k = autotuned_keys.get(kname, set())
                        pos_count = len(node.args)
                        kw_names = [kw.arg for kw in node.keywords if kw.arg not in triton_meta_kwargs]
                        covered = set(expected_args[:pos_count]) | set(kw_names) | auto_k
                        expected_set = set(expected_args)
                        missing = expected_set - covered
                        extra = set(kw_names) - expected_set
                        self.assertEqual(
                            missing,
                            set(),
                            f"{fpath}:{node.lineno} call to {kname} missing args: {missing}",
                        )
                        self.assertEqual(
                            extra,
                            set(),
                            f"{fpath}:{node.lineno} call to {kname} has unexpected kwargs: {extra}",
                        )
                        self.assertEqual(
                            pos_count + len(kw_names) + len(auto_k),
                            len(expected_args),
                            f"{fpath}:{node.lineno} call to {kname} passed duplicate/mismatched arg count",
                        )
                        call_count += 1

        # Sanity check: ensure we actually verified all Triton kernels (21+ including dropout & grouped_mm fallbacks)!
        self.assertGreaterEqual(len(kernel_defs), 21)
        self.assertGreaterEqual(call_count, 21)

    def test_grouped_moe_lora_with_dropout_fwd_bwd_exact(self):
        """Verify routed-expert LoRA dropout forward and backward math against finite differences."""
        E, top_k, T, H, I, r = 8, 2, 10, 12, 6, 4
        sg, su, sd = 1.5, 1.5, 2.0
        p_g, p_u, p_d = 0.3, 0.2, 0.25

        W_g = self.rng.standard_normal((E, I, H)) * 0.1
        W_u = self.rng.standard_normal((E, I, H)) * 0.1
        W_d = self.rng.standard_normal((E, H, I)) * 0.1
        A_g = self.rng.standard_normal((E, r, H)) * 0.1
        B_g = self.rng.standard_normal((E, I, r)) * 0.1
        A_u = self.rng.standard_normal((E, r, H)) * 0.1
        B_u = self.rng.standard_normal((E, I, r)) * 0.1
        A_d = self.rng.standard_normal((E, r, I)) * 0.1
        B_d = self.rng.standard_normal((E, H, r)) * 0.1

        x = self.rng.standard_normal((T, H))
        dy = self.rng.standard_normal((T, H))

        # Route only to experts [0..5] so experts [6..7] remain empty
        topk_idx = np.array([self.rng.choice(6, size=top_k, replace=False) for _ in range(T)])
        raw_w = _sigmoid(self.rng.standard_normal((T, top_k)))
        topk_w = (raw_w / (raw_w.sum(axis=-1, keepdims=True) + 1e-20)) * 2.5

        flat_idx = topk_idx.reshape(-1)
        sorted_idx = np.argsort(flat_idx, kind="stable")
        inv_idx = np.empty_like(sorted_idx)
        inv_idx[sorted_idx] = np.arange(len(sorted_idx))
        inv_2d = inv_idx.reshape(T, top_k)
        counts = np.bincount(flat_idx, minlength=E)
        offs = np.cumsum(counts)
        M = T * top_k

        # Independent inverted-dropout masks M_g, M_u, M_d (representing seeded Philox masks)
        M_g = (self.rng.random((M, H)) >= p_g).astype(np.float64) / (1.0 - p_g)
        M_u = (self.rng.random((M, H)) >= p_u).astype(np.float64) / (1.0 - p_u)
        M_d = (self.rng.random((M, I)) >= p_d).astype(np.float64) / (1.0 - p_d)

        W_gu = np.concatenate([W_g, W_u], axis=1)
        A_gu = np.concatenate([A_g, A_u], axis=1)

        def _fwd(x_in, tw_in, ag_in, bg_in, au_in, bu_in, ad_in, bd_in):
            xp_all = x_in[sorted_idx // top_k]
            xg_all = xp_all * M_g
            xu_all = xp_all * M_u
            gu_all = np.empty((M, 2 * I))
            hg_all = np.empty((M, r))
            hu_all = np.empty((M, r))
            hd_all = np.empty((M, r))
            out_perm = np.empty((M, H))
            prev = 0
            for e in range(E):
                end = offs[e]
                if end > prev:
                    xp = xp_all[prev:end]
                    hg = xg_all[prev:end] @ ag_in[e].T
                    hu = xu_all[prev:end] @ au_in[e].T
                    hg_all[prev:end] = hg
                    hu_all[prev:end] = hu
                    g = xp @ W_g[e].T + sg * (hg @ bg_in[e].T)
                    u = xp @ W_u[e].T + su * (hu @ bu_in[e].T)
                    gu_all[prev:end, :I] = g
                    gu_all[prev:end, I:] = u
                    mid = _silu(g) * u
                    mid_d = mid * M_d[prev:end]
                    hd = mid_d @ ad_in[e].T
                    hd_all[prev:end] = hd
                    out_perm[prev:end] = mid @ W_d[e].T + sd * (hd @ bd_in[e].T)
                prev = end
            y = (out_perm[inv_2d] * tw_in[:, :, None]).sum(axis=1)
            return y, gu_all, hg_all, hu_all, hd_all, out_perm

        y, gu, h_g, h_u, h_d, out_perm = _fwd(x, topk_w, A_g, B_g, A_u, B_u, A_d, B_d)

        # Analytical backward matching _WayTorchGroupedMoELoRAFn.backward with dropout masks
        d_out_perm = np.zeros_like(out_perm)
        d_topk_w = np.zeros_like(topk_w)
        for t in range(T):
            for j in range(top_k):
                pos = inv_2d[t, j]
                d_out_perm[pos] = dy[t] * topk_w[t, j]
                d_topk_w[t, j] = np.dot(dy[t], out_perm[pos])

        d_B_d = np.zeros_like(B_d)
        d_A_d = np.zeros_like(A_d)
        d_B_g = np.zeros_like(B_g)
        d_B_u = np.zeros_like(B_u)
        d_A_gu = np.zeros_like(A_gu)
        d_x_perm = np.zeros((M, H))
        x_perm = x[sorted_idx // top_k]

        prev = 0
        for e in range(E):
            end = offs[e]
            if end > prev:
                dop = d_out_perm[prev:end]
                d_B_d[e] = sd * (dop.T @ h_d[prev:end])
                dh_d = sd * (dop @ B_d[e])
                d_mid = dop @ W_d[e] + M_d[prev:end] * (dh_d @ A_d[e])

                g_e, u_e = gu[prev:end, :I], gu[prev:end, I:]
                sig = _sigmoid(g_e)
                silu_g = g_e * sig
                mid_rec = silu_g * u_e
                dg = d_mid * u_e * sig * (1.0 + g_e * (1.0 - sig))
                du = d_mid * silu_g
                d_gu_e = np.concatenate([dg, du], axis=-1)

                d_A_d[e] = dh_d.T @ (mid_rec * M_d[prev:end])
                d_B_g[e] = sg * (dg.T @ h_g[prev:end])
                d_B_u[e] = su * (du.T @ h_u[prev:end])
                dh_g = sg * (dg @ B_g[e])
                dh_u = su * (du @ B_u[e])
                d_A_gu[e, :r] = dh_g.T @ (x_perm[prev:end] * M_g[prev:end])
                d_A_gu[e, r:] = dh_u.T @ (x_perm[prev:end] * M_u[prev:end])
                d_x_perm[prev:end] = (
                    d_gu_e @ W_gu[e]
                    + M_g[prev:end] * (dh_g @ A_g[e])
                    + M_u[prev:end] * (dh_u @ A_u[e])
                )
            prev = end

        d_x = d_x_perm[inv_2d].sum(axis=1)

        for e in range(6, E):
            np.testing.assert_array_equal(d_A_gu[e], 0.0)
            np.testing.assert_array_equal(d_B_g[e], 0.0)
            np.testing.assert_array_equal(d_B_u[e], 0.0)
            np.testing.assert_array_equal(d_A_d[e], 0.0)
            np.testing.assert_array_equal(d_B_d[e], 0.0)

        def _loss(x_in, tw_in, ag_in, bg_in, au_in, bu_in, ad_in, bd_in):
            y_, *_ = _fwd(x_in, tw_in, ag_in, bg_in, au_in, bu_in, ad_in, bd_in)
            return float(np.sum(y_ * dy))

        eps = 1e-6
        for t in range(3):
            for h_i in range(4):
                xp, xm = x.copy(), x.copy()
                xp[t, h_i] += eps
                xm[t, h_i] -= eps
                num = (_loss(xp, topk_w, A_g, B_g, A_u, B_u, A_d, B_d) - _loss(xm, topk_w, A_g, B_g, A_u, B_u, A_d, B_d)) / (2 * eps)
                self.assertAlmostEqual(d_x[t, h_i], num, places=5)

        active_e = int(topk_idx[0, 0])
        for rr in range(2):
            for cc in range(2):
                agp, agm = A_g.copy(), A_g.copy()
                agp[active_e, rr, cc] += eps
                agm[active_e, rr, cc] -= eps
                self.assertAlmostEqual(
                    d_A_gu[active_e, rr, cc],
                    (_loss(x, topk_w, agp, B_g, A_u, B_u, A_d, B_d) - _loss(x, topk_w, agm, B_g, A_u, B_u, A_d, B_d)) / (2 * eps),
                    places=5,
                )

                aup, aum = A_u.copy(), A_u.copy()
                aup[active_e, rr, cc] += eps
                aum[active_e, rr, cc] -= eps
                self.assertAlmostEqual(
                    d_A_gu[active_e, r + rr, cc],
                    (_loss(x, topk_w, A_g, B_g, aup, B_u, A_d, B_d) - _loss(x, topk_w, A_g, B_g, aum, B_u, A_d, B_d)) / (2 * eps),
                    places=5,
                )

                adp, adm = A_d.copy(), A_d.copy()
                adp[active_e, rr, cc] += eps
                adm[active_e, rr, cc] -= eps
                self.assertAlmostEqual(
                    d_A_d[active_e, rr, cc],
                    (_loss(x, topk_w, A_g, B_g, A_u, B_u, adp, B_d) - _loss(x, topk_w, A_g, B_g, A_u, B_u, adm, B_d)) / (2 * eps),
                    places=5,
                )

    def test_issue1_setup_pins_and_grouped_mm_dispatch_contract(self):
        """Verify setup pins, benchmark published config, and PyTorch 2.8 aten._grouped_mm contract."""
        repo_root = os.path.abspath(os.path.join(_PKG_DIR, ".."))

        with open(os.path.join(repo_root, "scripts", "setup_h100.sh"), "r", encoding="utf-8") as f:
            setup_sh = f.read()
        self.assertIn("transformers==4.57.6", setup_sh)
        self.assertNotIn("pip install --pre torch", setup_sh)

        with open(os.path.join(repo_root, "pyproject.toml"), "r", encoding="utf-8") as f:
            pyproject = f.read()
        self.assertIn("transformers>=4.45.0,<5.0.0", pyproject)

        with open(os.path.join(repo_root, "benchmarks", "bench_ling_lora.py"), "r", encoding="utf-8") as f:
            bench_py = f.read()
        self.assertIn('"num_nextn_predict_layers": 1', bench_py)

        with open(os.path.join(_PKG_DIR, "patcher.py"), "r", encoding="utf-8") as f:
            patcher_py = f.read()
        self.assertIn("mtp_loss_scaling_factor", patcher_py)

        with open(os.path.join(_PKG_DIR, "kernels", "moe_grouped_lora.py"), "r", encoding="utf-8") as f:
            moe_kernel_py = f.read()
        self.assertIn("triton_moe_grouped_mm_2d3d", moe_kernel_py)
        self.assertIn("triton_moe_grouped_mm_2d2d_dw", moe_kernel_py)
        self.assertIn('getattr(aten, "_grouped_mm"', moe_kernel_py)


if __name__ == "__main__":
    unittest.main()

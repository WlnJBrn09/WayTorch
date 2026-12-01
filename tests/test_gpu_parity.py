"""PyTorch & Hopper CUDA end-to-end parity tests for WayTorch-Ling.

Run on the H100 (or any CUDA GPU / CPU PyTorch environment):
    pytest -v tests/test_gpu_parity.py

Verifies:
  1. Every Triton kernel (RMSNorm, SwiGLU, Interleaved RoPE, Varlen ShortConv1d+SiLU,
     Fused Chunked Linear CE, Grouped MoE + Grouped LoRA) matches stock PyTorch forward
     and backward gradients within BF16 tolerance.
  2. Multi-step AdamW end-state LoRA weights match stock PEFT bit/numerically.
  3. Pass-independence & dynamic layer addition: adding new decoder layers mid-run and
     re-calling `patch_ling_model(model)` upgrades ONLY the new layers idempotently.
  4. `extract_peft_state_dict(model)` produces exact standard PEFT adapter keys.
"""

from __future__ import annotations

import copy
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from waytorch_ling import (
    WayTorchConfig,
    create_fused_optimizer,
    extract_peft_state_dict,
    pack_sequences,
    packed_sequence_context,
    patch_ling_model,
)
from waytorch_ling.kernels.conv1d import (
    _reference_varlen_short_conv1d_silu,
    fused_varlen_qkv_split_short_conv1d_silu,
    fused_varlen_short_conv1d_silu,
)
from waytorch_ling.kernels.fused_ce import fused_causal_lm_cross_entropy
from waytorch_ling.kernels.kda_prep import fused_kda_unpack_fgb
from waytorch_ling.kernels.lora_linear import FastLoRALinear, FusedMultiLoRALinear
from waytorch_ling.kernels.moe_grouped_lora import grouped_moe_lora_forward
from waytorch_ling.kernels.rmsnorm import fused_add_rmsnorm, fused_rmsnorm, rmsnorm_reference
from waytorch_ling.kernels.rope import _interleaved_rope_reference, fused_interleaved_rope, fused_mla_rope_assemble
from waytorch_ling.kernels.router import WayTorchBailingGate
from waytorch_ling.kernels.swiglu import fused_swiglu

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
ATOL = 2e-2 if DTYPE == torch.bfloat16 else 1e-5
RTOL = 2e-2 if DTYPE == torch.bfloat16 else 1e-4


class _MockPEFTLinear(nn.Module):
    """Minimal PEFT LoraLayer-compatible wrapper for dependency-free unit testing."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base_layer = base
        self.base_layer.weight.requires_grad_(False)
        self.active_adapters = ["default"]
        self.scaling = {"default": alpha / r}
        self.lora_dropout = nn.ModuleDict({"default": nn.Identity()})
        a = nn.Linear(base.in_features, r, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        b = nn.Linear(r, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        nn.init.normal_(a.weight, std=0.05)
        nn.init.normal_(b.weight, std=0.05)
        self.lora_A = nn.ModuleDict({"default": a})
        self.lora_B = nn.ModuleDict({"default": b})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x)) * self.scaling["default"]


class _MockBailingMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, r: int = 8):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = _MockPEFTLinear(nn.Linear(hidden_size, intermediate_size, bias=False, device=DEVICE, dtype=DTYPE), r=r)
        self.up_proj = _MockPEFTLinear(nn.Linear(hidden_size, intermediate_size, bias=False, device=DEVICE, dtype=DTYPE), r=r)
        self.down_proj = _MockPEFTLinear(nn.Linear(intermediate_size, hidden_size, bias=False, device=DEVICE, dtype=DTYPE), r=r)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _MockBailingGate(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_size, device=DEVICE, dtype=DTYPE) * 0.05, requires_grad=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts, device=DEVICE, dtype=torch.float32))
        self.routed_scaling_factor = 2.5

    def forward(self, hidden_states: torch.Tensor):
        h = hidden_states.view(-1, hidden_states.shape[-1])
        logits = F.linear(h.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        _, topk_idx = torch.topk(scores + self.expert_bias, k=self.top_k, dim=-1)
        sel = torch.gather(scores, dim=1, index=topk_idx)
        topk_weight = (sel / (sel.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor
        return topk_idx, topk_weight, logits


class _MockBailingSparseMoeBlock(nn.Module):
    def __init__(self, hidden_size: int, moe_intermediate: int, num_experts: int, top_k: int, r: int = 8):
        super().__init__()
        self.config = type("Cfg", (), {"num_experts_per_tok": top_k, "num_shared_experts": 1})()
        self.num_experts_per_tok = top_k
        self.gate = _MockBailingGate(hidden_size, num_experts, top_k)
        self.experts = nn.ModuleList([_MockBailingMLP(hidden_size, moe_intermediate, r=r) for _ in range(num_experts)])
        self.shared_experts = _MockBailingMLP(hidden_size, moe_intermediate, r=r)

    def forward(self, hidden_states: torch.Tensor):
        identity = hidden_states
        bsz, seq_len, h = hidden_states.shape
        topk_idx, topk_weight, router_logits = self.gate(hidden_states)
        x = hidden_states.view(-1, h).repeat_interleave(self.num_experts_per_tok, dim=0)
        flat_topk = topk_idx.view(-1)
        y = torch.empty_like(x)
        for i, expert in enumerate(self.experts):
            mask = flat_topk == i
            if mask.any():
                y[mask] = expert(x[mask])
        y = (y.view(*topk_weight.shape, -1).float() * topk_weight.unsqueeze(-1)).sum(dim=1).to(hidden_states.dtype)
        y = y.view(bsz, seq_len, h) + self.shared_experts(identity)
        return y, (router_logits.view(bsz, seq_len, -1), topk_idx.view(bsz, seq_len, -1))


class TestWayTorchGPUParity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def test_rmsnorm_parity(self):
        x = torch.randn(32, 1536, device=DEVICE, dtype=DTYPE, requires_grad=True)
        w = torch.randn(1536, device=DEVICE, dtype=DTYPE, requires_grad=False)
        dy = torch.randn_like(x)

        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = rmsnorm_reference(x_ref, w, 1e-6)
        y_ref.backward(dy)

        y_wt = fused_rmsnorm(x, w, 1e-6)
        y_wt.backward(dy)

        torch.testing.assert_close(y_wt, y_ref, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(x.grad, x_ref.grad, atol=ATOL, rtol=RTOL)

    def test_swiglu_parity(self):
        gu = torch.randn(128, 1024, device=DEVICE, dtype=DTYPE, requires_grad=True)
        dh = torch.randn(128, 512, device=DEVICE, dtype=DTYPE)

        gu_ref = gu.detach().clone().requires_grad_(True)
        g, u = gu_ref.chunk(2, dim=-1)
        h_ref = F.silu(g) * u
        h_ref.backward(dh)

        h_wt = fused_swiglu(gu)
        h_wt.backward(dh)

        torch.testing.assert_close(h_wt, h_ref, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(gu.grad, gu_ref.grad, atol=ATOL, rtol=RTOL)

    def test_interleaved_rope_parity(self):
        T, H, D = 64, 16, 64
        q = torch.randn(T, H, D, device=DEVICE, dtype=DTYPE, requires_grad=True)
        k = torch.randn(T, 1, D, device=DEVICE, dtype=DTYPE, requires_grad=True)
        ang = torch.randn(T, D // 2, device=DEVICE, dtype=torch.float32)
        emb = torch.cat([ang, ang], dim=-1)
        cos, sin = emb.cos().to(DTYPE), emb.sin().to(DTYPE)
        dq_o, dk_o = torch.randn_like(q), torch.randn_like(k)

        q_ref = q.detach().clone().requires_grad_(True)
        k_ref = k.detach().clone().requires_grad_(True)
        qr, kr = _interleaved_rope_reference(q_ref, k_ref, cos, sin)
        (qr * dq_o).sum().add((kr * dk_o).sum()).backward()

        qw, kw = fused_interleaved_rope(q, k, cos, sin)
        (qw * dq_o).sum().add((kw * dk_o).sum()).backward()

        torch.testing.assert_close(qw, qr, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(kw, kr, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(q.grad, q_ref.grad, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(k.grad, k_ref.grad, atol=ATOL, rtol=RTOL)

    def test_varlen_short_conv1d_parity(self):
        T, C = 48, 256
        cu = torch.tensor([0, 12, 30, 48], device=DEVICE, dtype=torch.int32)
        x = torch.randn(T, C, device=DEVICE, dtype=DTYPE, requires_grad=True)
        w = torch.randn(C, 4, device=DEVICE, dtype=DTYPE, requires_grad=False) * 0.2
        b = torch.randn(C, device=DEVICE, dtype=DTYPE, requires_grad=False) * 0.1
        dy = torch.randn_like(x)

        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = _reference_varlen_short_conv1d_silu(x_ref, w, b, cu)
        y_ref.backward(dy)

        y_wt = fused_varlen_short_conv1d_silu(x, w, b, cu_seqlens=cu, max_seqlen=18)
        y_wt.backward(dy)

        torch.testing.assert_close(y_wt, y_ref, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(x.grad, x_ref.grad, atol=ATOL, rtol=RTOL)

    def test_fused_causal_lm_ce_parity(self):
        B, S, H, V, r = 1, 64, 128, 2048, 8
        hidden = torch.randn(B, S, H, device=DEVICE, dtype=DTYPE, requires_grad=True)
        labels = torch.randint(0, V, (B, S), device=DEVICE)
        labels[:, :30] = -100  # 47% prompt masking
        W = torch.randn(V, H, device=DEVICE, dtype=DTYPE) * 0.05
        A = nn.Parameter(torch.randn(r, H, device=DEVICE, dtype=DTYPE) * 0.05)
        B_l = nn.Parameter(torch.randn(V, r, device=DEVICE, dtype=DTYPE) * 0.05)

        h_ref = hidden.detach().clone().requires_grad_(True)
        A_ref = nn.Parameter(A.detach().clone())
        B_ref = nn.Parameter(B_l.detach().clone())

        logits = (F.linear(h_ref, W) + F.linear(F.linear(h_ref, A_ref), B_ref) * 2.0).float()
        loss_ref = F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
        loss_ref.backward()

        loss_wt = fused_causal_lm_cross_entropy(
            hidden, labels, W, lora_A=A, lora_B=B_l, scaling=2.0, chunk_size=16
        )
        loss_wt.backward()

        torch.testing.assert_close(loss_wt, loss_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(hidden.grad, h_ref.grad, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(A.grad, A_ref.grad, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(B_l.grad, B_ref.grad, atol=ATOL, rtol=RTOL)

    def test_moe_grouped_lora_end_to_end_and_dynamic_layer_addition(self):
        # Build a 2-layer mock container, clone it, patch one with WayTorch, verify exact forward/bwd/PEFT export,
        # then dynamically append a 3rd MoE layer and verify idempotent re-patching!
        class _MiniModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList(
                    [
                        _MockBailingSparseMoeBlock(hidden_size=64, moe_intermediate=32, num_experts=16, top_k=4, r=8)
                        for _ in range(2)
                    ]
                )

            def forward(self, x):
                for layer in self.layers:
                    out, _ = layer(x)
                    x = x + out
                return x

        ref_model = _MiniModel()
        wt_model = copy.deepcopy(ref_model)
        stats = patch_ling_model(wt_model, WayTorchConfig())
        self.assertEqual(stats.moe_blocks_patched, 2)

        x_ref = torch.randn(1, 32, 64, device=DEVICE, dtype=DTYPE, requires_grad=True)
        x_wt = x_ref.detach().clone().requires_grad_(True)
        dy = torch.randn_like(x_ref)

        # 3-step AdamW end-state parity check
        opt_ref = torch.optim.AdamW([p for p in ref_model.parameters() if p.requires_grad], lr=1e-3)
        opt_wt = create_fused_optimizer(wt_model, lr=1e-3)

        for _ in range(3):
            x_step = torch.randn(1, 32, 64, device=DEVICE, dtype=DTYPE)
            xr = x_step.clone().requires_grad_(True)
            xw = x_step.clone().requires_grad_(True)

            opt_ref.zero_grad()
            yr = ref_model(xr)
            (yr * dy).sum().backward()
            opt_ref.step()

            opt_wt.zero_grad()
            yw = wt_model(xw)
            (yw * dy).sum().backward()
            opt_wt.step()

            torch.testing.assert_close(yw, yr, atol=ATOL * 2, rtol=RTOL * 2)
            torch.testing.assert_close(xw.grad, xr.grad, atol=ATOL * 2, rtol=RTOL * 2)

        # Export PEFT adapter weights and compare against stock PEFT parameters!
        peft_sd = extract_peft_state_dict(wt_model)
        ref_sd = {k: v for k, v in ref_model.state_dict().items() if "lora_" in k}
        self.assertEqual(set(peft_sd.keys()), set(ref_sd.keys()))
        for k in ref_sd:
            torch.testing.assert_close(peft_sd[k], ref_sd[k], atol=ATOL * 2, rtol=RTOL * 2)

        # Also verify fused residual path (`moe(x, residual=res)`) matches `res + moe(x)`
        res_r = torch.randn(1, 32, 64, device=DEVICE, dtype=DTYPE, requires_grad=True)
        res_w = res_r.detach().clone().requires_grad_(True)
        xr2 = torch.randn(1, 32, 64, device=DEVICE, dtype=DTYPE, requires_grad=True)
        xw2 = xr2.detach().clone().requires_grad_(True)
        y_res_r = res_r + ref_model.layers[0](xr2)[0]
        y_res_w = wt_model.layers[0](xw2, residual=res_w)[0]
        (y_res_r * dy).sum().backward()
        (y_res_w * dy).sum().backward()
        torch.testing.assert_close(y_res_w, y_res_r, atol=ATOL * 2, rtol=RTOL * 2)
        torch.testing.assert_close(res_w.grad, res_r.grad, atol=ATOL * 2, rtol=RTOL * 2)

        # Dynamic layer addition experiment: append a brand-new 3rd layer mid-run and re-patch!
        wt_model.layers.append(_MockBailingSparseMoeBlock(hidden_size=64, moe_intermediate=32, num_experts=16, top_k=4, r=8))
        stats2 = patch_ling_model(wt_model, WayTorchConfig())
        self.assertEqual(stats2.moe_blocks_patched, 1)  # Only the newly added layer was patched!

        out3 = wt_model(torch.randn(1, 16, 64, device=DEVICE, dtype=DTYPE))
        self.assertEqual(out3.shape, (1, 16, 64))

    def test_add_rmsnorm_parity(self):
        x = torch.randn(32, 1536, device=DEVICE, dtype=DTYPE, requires_grad=True)
        res = torch.randn(32, 1536, device=DEVICE, dtype=DTYPE, requires_grad=True)
        w = torch.randn(1536, device=DEVICE, dtype=DTYPE, requires_grad=False)
        dy = torch.randn_like(x)
        dro = torch.randn_like(x)

        xr = x.detach().clone().requires_grad_(True)
        rr = res.detach().clone().requires_grad_(True)
        ro_ref = xr + rr
        y_ref = rmsnorm_reference(ro_ref, w, 1e-6)
        (y_ref * dy + ro_ref * dro).sum().backward()

        y_wt, ro_wt = fused_add_rmsnorm(x, res, w, 1e-6)
        (y_wt * dy + ro_wt * dro).sum().backward()

        torch.testing.assert_close(y_wt, y_ref, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(ro_wt, ro_ref, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(x.grad, xr.grad, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(res.grad, rr.grad, atol=ATOL, rtol=RTOL)

    def test_mla_rope_assemble_parity(self):
        T, H, d_nope, d_v, d_rope = 32, 16, 128, 128, 64
        q_in = torch.randn(T, H, d_nope + d_rope, device=DEVICE, dtype=DTYPE, requires_grad=True)
        kpv = torch.randn(T, H, d_nope + d_v, device=DEVICE, dtype=DTYPE, requires_grad=True)
        k_rot = torch.randn(T, d_rope, device=DEVICE, dtype=DTYPE, requires_grad=True)
        ang = torch.randn(T, d_rope // 2, device=DEVICE, dtype=torch.float32)
        emb = torch.cat([ang, ang], dim=-1)
        cos, sin = emb.cos().to(DTYPE), emb.sin().to(DTYPE)
        dqo, dko = torch.randn_like(q_in), torch.randn_like(q_in)
        dvo = torch.randn(T, H, d_v, device=DEVICE, dtype=DTYPE)

        qi_r = q_in.detach().clone().requires_grad_(True)
        kp_r = kpv.detach().clone().requires_grad_(True)
        kr_r = k_rot.detach().clone().requires_grad_(True)
        qp, qr = qi_r.split([d_nope, d_rope], dim=-1)
        kp, vp = kp_r.split([d_nope, d_v], dim=-1)
        qr_o, kr_o = _interleaved_rope_reference(qr, kr_r.unsqueeze(1), cos, sin)
        q_ref = torch.cat([qp, qr_o], dim=-1)
        k_ref = torch.cat([kp, kr_o.expand(-1, H, -1)], dim=-1)
        (q_ref * dqo + k_ref * dko).sum().add((vp * dvo).sum()).backward()

        q_wt, k_wt, v_wt = fused_mla_rope_assemble(q_in, kpv, k_rot, cos, sin, d_nope=d_nope, d_v=d_v)
        (q_wt * dqo + k_wt * dko).sum().add((v_wt * dvo).sum()).backward()

        torch.testing.assert_close(q_wt, q_ref, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(k_wt, k_ref, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(v_wt, vp, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(q_in.grad, qi_r.grad, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(kpv.grad, kp_r.grad, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(k_rot.grad, kr_r.grad, atol=ATOL * 2, rtol=RTOL * 2)

    def test_qkv_split_varlen_conv1d_parity(self):
        T, C = 48, 128
        cu = torch.tensor([0, 16, 48], device=DEVICE, dtype=torch.int32)
        fused = torch.randn(T, 5 * C, device=DEVICE, dtype=DTYPE, requires_grad=True)
        w = torch.randn(3 * C, 4, device=DEVICE, dtype=DTYPE) * 0.2
        b = torch.randn(3 * C, device=DEVICE, dtype=DTYPE) * 0.1
        dq, dk, dv = [torch.randn(T, C, device=DEVICE, dtype=DTYPE) for _ in range(3)]

        f_ref = fused.detach().clone().requires_grad_(True)
        y_ref = _reference_varlen_short_conv1d_silu(f_ref[:, : 3 * C], w, b, cu)
        qr, kr, vr = y_ref.split([C, C, C], dim=-1)
        (qr * dq + kr * dk + vr * dv).sum().backward()

        qw, kw, vw = fused_varlen_qkv_split_short_conv1d_silu(fused[:, : 3 * C], w, b, c_part=C, cu_seqlens=cu, max_seqlen=32)
        self.assertTrue(qw.is_contiguous() and kw.is_contiguous() and vw.is_contiguous())
        (qw * dq + kw * dk + vw * dv).sum().backward()

        torch.testing.assert_close(qw, qr, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(kw, kr, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(vw, vr, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(fused.grad, f_ref.grad, atol=ATOL, rtol=RTOL)

    def test_bailing_group_limited_router_parity(self):
        # Exact 128-expert 8-group top-4-group top-8 router parity
        class _OrigGate(nn.Module):
            def __init__(self):
                super().__init__()
                self.top_k = 8
                self.num_experts = 128
                self.n_group = 8
                self.topk_group = 4
                self.gating_dim = 64
                self.routed_scaling_factor = 2.5
                self.weight = nn.Parameter(torch.randn(128, 64, device=DEVICE, dtype=DTYPE) * 0.1, requires_grad=False)
                self.register_buffer("expert_bias", torch.randn(128, device=DEVICE, dtype=torch.float32) * 0.05)

            def forward(self, h):
                x = h.view(-1, h.shape[-1])
                logits = F.linear(x.float(), self.weight.float())
                scores = torch.sigmoid(logits)
                s_r = scores + self.expert_bias
                gs = s_r.view(x.shape[0], self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
                gi = torch.topk(gs, k=self.topk_group, dim=-1, sorted=False)[1]
                gm = torch.zeros_like(gs)
                gm.scatter_(1, gi, 1)
                sm = gm.unsqueeze(-1).expand(x.shape[0], self.n_group, self.num_experts // self.n_group).reshape(x.shape[0], -1)
                _, idx = torch.topk(s_r.masked_fill(~sm.bool(), float("-inf")), k=self.top_k, dim=-1)
                sel = torch.gather(scores, dim=1, index=idx)
                tw = (sel / (sel.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor
                return idx, tw, logits

        orig = _OrigGate()
        wt = WayTorchBailingGate(orig)
        x = torch.randn(1, 32, 64, device=DEVICE, dtype=DTYPE, requires_grad=True)
        xr = x.detach().clone().requires_grad_(True)
        dtw = torch.randn(32, 8, device=DEVICE, dtype=torch.float32)

        idx_r, tw_r, _ = orig(xr)
        (tw_r * dtw).sum().backward()

        idx_w, tw_w, _ = wt(x)
        (tw_w * dtw).sum().backward()

        torch.testing.assert_close(idx_w, idx_r)
        torch.testing.assert_close(tw_w, tw_r, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(x.grad, xr.grad, atol=ATOL, rtol=RTOL)

    def test_kda_unpack_fgb_parity(self):
        T, PS, H = 64, 512, 16
        fused = torch.randn(T, 3 * PS + 2 * PS + H, device=DEVICE, dtype=DTYPE, requires_grad=True)
        df = torch.randn(T, PS, device=DEVICE, dtype=DTYPE)
        dg = torch.randn(T, PS, device=DEVICE, dtype=DTYPE)
        db = torch.randn(T, H, device=DEVICE, dtype=torch.float32)

        f_ref = fused.detach().clone().requires_grad_(True)
        tail_r = f_ref[:, 3 * PS :]
        fr = tail_r[:, :PS]
        gr = tail_r[:, PS : 2 * PS]
        br = tail_r[:, 2 * PS :].float().sigmoid()
        (fr * df + gr * dg).sum().add((br * db).sum()).backward()

        fw, gw, bw = fused_kda_unpack_fgb(fused[:, 3 * PS :], PS, H)
        self.assertTrue(fw.is_contiguous() and gw.is_contiguous() and bw.is_contiguous())
        (fw * df + gw * dg).sum().add((bw * db).sum()).backward()

        torch.testing.assert_close(fw, fr, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(gw, gr, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(bw, br, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(fused.grad, f_ref.grad, atol=ATOL, rtol=RTOL)


if __name__ == "__main__":
    unittest.main()

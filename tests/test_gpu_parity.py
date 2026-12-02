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
import io
import threading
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
from waytorch_ling import debug as wt_debug
from waytorch_ling.kernels.conv1d import (
    _reference_varlen_short_conv1d_silu,
    fused_varlen_qkv_split_short_conv1d_silu,
    fused_varlen_short_conv1d_silu,
)
from waytorch_ling.kernels.fused_ce import fused_causal_lm_cross_entropy
from waytorch_ling.kernels.kda_prep import fused_kda_unpack_fgb
from waytorch_ling.kernels.lora_linear import FastLoRALinear, FusedMultiLoRALinear
from waytorch_ling.kernels.moe_grouped_lora import (
    _get_grouped_mm_op,
    _grouped_mm_2d2d_dw,
    _grouped_mm_2d3d,
    _seeded_dropout,
    grouped_moe_lora_forward,
)
from waytorch_ling.kernels.rmsnorm import fused_add_rmsnorm, fused_rmsnorm, rmsnorm_reference
from waytorch_ling.kernels.rope import _interleaved_rope_reference, fused_interleaved_rope, fused_mla_rope_assemble
from waytorch_ling.kernels.router import WayTorchBailingGate
from waytorch_ling.kernels.swiglu import fused_swiglu

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
ATOL = 2e-2 if DTYPE == torch.bfloat16 else 1e-5
RTOL = 2e-2 if DTYPE == torch.bfloat16 else 1e-4


def _dropout_ref(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """Differentiable reference for WayTorch's seeded dropout (the raw Triton kernel has no autograd)."""
    keep_scale = _seeded_dropout(torch.ones(x.shape, device=x.device, dtype=torch.float32), p, seed)
    return (x.float() * keep_scale).to(x.dtype)


class _MockPEFTLinear(nn.Module):
    """Minimal PEFT LoraLayer-compatible wrapper for dependency-free unit testing."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, lora_dropout: float = 0.0):
        super().__init__()
        self.base_layer = base
        self.base_layer.weight.requires_grad_(False)
        self.active_adapters = ["default"]
        self.scaling = {"default": alpha / r}
        self.lora_dropout = nn.ModuleDict(
            {"default": nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()}
        )
        a = nn.Linear(base.in_features, r, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        b = nn.Linear(r, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        nn.init.normal_(a.weight, std=0.05)
        nn.init.normal_(b.weight, std=0.05)
        self.lora_A = nn.ModuleDict({"default": a})
        self.lora_B = nn.ModuleDict({"default": b})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_d = self.lora_dropout["default"](x)
        return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x_d)) * self.scaling["default"]


class _MockBailingMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, r: int = 8, lora_dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = _MockPEFTLinear(
            nn.Linear(hidden_size, intermediate_size, bias=False, device=DEVICE, dtype=DTYPE),
            r=r,
            lora_dropout=lora_dropout,
        )
        self.up_proj = _MockPEFTLinear(
            nn.Linear(hidden_size, intermediate_size, bias=False, device=DEVICE, dtype=DTYPE),
            r=r,
            lora_dropout=lora_dropout,
        )
        self.down_proj = _MockPEFTLinear(
            nn.Linear(intermediate_size, hidden_size, bias=False, device=DEVICE, dtype=DTYPE),
            r=r,
            lora_dropout=lora_dropout,
        )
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
    def __init__(
        self,
        hidden_size: int,
        moe_intermediate: int,
        num_experts: int,
        top_k: int,
        r: int = 8,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.config = type("Cfg", (), {"num_experts_per_tok": top_k, "num_shared_experts": 1})()
        self.num_experts_per_tok = top_k
        self.gate = _MockBailingGate(hidden_size, num_experts, top_k)
        self.experts = nn.ModuleList(
            [_MockBailingMLP(hidden_size, moe_intermediate, r=r, lora_dropout=lora_dropout) for _ in range(num_experts)]
        )
        self.shared_experts = _MockBailingMLP(hidden_size, moe_intermediate, r=r, lora_dropout=lora_dropout)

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
        # Same hyperparameters as create_fused_optimizer's defaults (its beta2 is 0.95, not AdamW's 0.999).
        opt_ref = torch.optim.AdamW([p for p in ref_model.parameters() if p.requires_grad], lr=1e-3, betas=(0.9, 0.95))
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

    def test_fp32_peft_lora_with_bf16_activations(self):
        # Real PEFT keeps LoRA weights in FP32 when the base layer is BF16 (issue #3).
        def make_lora_fp32(m: nn.Module) -> nn.Module:
            for name, p in m.named_parameters():
                if "lora_" in name:
                    p.data = p.data.float()
            return m

        ref_root = nn.ModuleList([_MockBailingSparseMoeBlock(hidden_size=64, moe_intermediate=32, num_experts=16, top_k=4, r=8)])
        fp32_root = make_lora_fp32(copy.deepcopy(ref_root))
        self.assertEqual(patch_ling_model(ref_root, WayTorchConfig()).moe_blocks_patched, 1)
        self.assertEqual(patch_ling_model(fp32_root, WayTorchConfig()).moe_blocks_patched, 1)
        ref_moe, fp32_moe = ref_root[0], fp32_root[0]

        ref_lin = _MockPEFTLinear(nn.Linear(64, 96, bias=False, device=DEVICE, dtype=DTYPE))
        fast_ref = FastLoRALinear.from_module(ref_lin)
        fast_fp32 = FastLoRALinear.from_module(make_lora_fp32(copy.deepcopy(ref_lin)))

        for training in (False, True):
            for ref, mod in ((ref_moe, fp32_moe), (fast_ref, fast_fp32)):
                ref.train(training)
                mod.train(training)
                x = torch.randn(1, 32, 64, device=DEVICE, dtype=DTYPE)
                y_ref = ref(x)
                y = mod(x)
                y_ref, y = (y_ref[0], y[0]) if isinstance(y, tuple) else (y_ref, y)
                self.assertEqual(y.dtype, DTYPE)
                torch.testing.assert_close(y, y_ref, atol=ATOL, rtol=RTOL)
                (y * torch.randn_like(y)).sum().backward()
                lora_params = [p for p in mod.parameters() if p.requires_grad]
                self.assertTrue(lora_params)
                for p in lora_params:
                    self.assertEqual(p.dtype, torch.float32)
                    self.assertIsNotNone(p.grad)
                    self.assertEqual(p.grad.dtype, torch.float32)
                mod.zero_grad(set_to_none=True)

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

    def test_moe_routed_expert_lora_dropout(self):
        class _Wrapper(nn.Module):
            def __init__(self, moe_block: nn.Module):
                super().__init__()
                self.moe = moe_block

            def forward(self, x):
                return self.moe(x)

        ref_wrap = _Wrapper(
            _MockBailingSparseMoeBlock(
                hidden_size=64, moe_intermediate=32, num_experts=8, top_k=2, r=8, lora_dropout=0.25
            )
        )
        wt_wrap = copy.deepcopy(ref_wrap)
        stats = patch_ling_model(wt_wrap, WayTorchConfig())
        self.assertEqual(stats.moe_blocks_patched, 1)
        wt_moe = wt_wrap.moe

        # Patching must preserve routed-expert LoRA dropout probabilities
        self.assertAlmostEqual(wt_moe.dropout_gate, 0.25)
        self.assertAlmostEqual(wt_moe.dropout_up, 0.25)
        self.assertAlmostEqual(wt_moe.dropout_down, 0.25)

        # eval() disables dropout and matches stock PEFT eval() output
        ref_wrap.eval()
        wt_wrap.eval()
        x = torch.randn(1, 24, 64, device=DEVICE, dtype=DTYPE)
        y_ref_eval, _ = ref_wrap(x)
        y_wt_eval, _ = wt_wrap(x)
        torch.testing.assert_close(y_wt_eval, y_ref_eval, atol=ATOL * 2, rtol=RTOL * 2)

        # train() applies stochastic dropout (two passes differ from eval and from each other)
        wt_wrap.train()
        y_tr1, _ = wt_wrap(x)
        y_tr2, _ = wt_wrap(x)
        self.assertFalse(torch.allclose(y_tr1, y_tr2))
        self.assertFalse(torch.allclose(y_tr1, y_wt_eval))

        # Exact forward & backward gradient parity under fixed dropout seeds against explicit autograd.
        # Unequal gate/up probabilities take the unfused path; equal ones (one PEFT lora_dropout) the fused kernels.
        for p_gate, p_up, p_down in ((0.3, 0.2, 0.25), (0.25, 0.25, 0.0)):
            with self.subTest(p_gate=p_gate, p_up=p_up, p_down=p_down):
                self._check_moe_dropout_parity(wt_moe, x, p_gate, p_up, p_down)

    def _check_moe_dropout_parity(self, wt_moe, x, p_gate, p_up, p_down):
        from unittest.mock import patch as mock_patch

        from waytorch_ling.kernels.moe_grouped_lora import moe_sort_by_expert

        wt_moe.zero_grad(set_to_none=True)
        x_wt = x.detach().clone().requires_grad_(True)
        x_ref = x.detach().clone().requires_grad_(True)
        dy = torch.randn_like(x)

        topk_idx, topk_weight_wt, _ = wt_moe.gate(x_wt)
        topk_weight_wt = topk_weight_wt.detach().clone().requires_grad_(True)
        topk_weight_ref = topk_weight_wt.detach().clone().requires_grad_(True)

        A_gu_ref = wt_moe.A_gate_up.detach().clone().requires_grad_(True)
        B_g_ref = wt_moe.B_gate.detach().clone().requires_grad_(True)
        B_u_ref = wt_moe.B_up.detach().clone().requires_grad_(True)
        A_d_ref = wt_moe.A_down.detach().clone().requires_grad_(True)
        B_d_ref = wt_moe.B_down.detach().clone().requires_grad_(True)

        # Gate draws from seed_gu, up from seed_gu + 1, down from its own seed.
        seed_gu, seed_down = 101, 303
        with mock_patch(
            "waytorch_ling.kernels.moe_grouped_lora.sample_dropout_seed", side_effect=[seed_gu, seed_down]
        ):
            y_wt = grouped_moe_lora_forward(
                x=x_wt.reshape(-1, 64),
                topk_idx=topk_idx,
                topk_weight=topk_weight_wt,
                shared_out=None,
                W_gate_up=wt_moe.W_gate_up,
                W_down=wt_moe.W_down,
                A_gate_up=wt_moe.A_gate_up,
                B_gate=wt_moe.B_gate,
                B_up=wt_moe.B_up,
                A_down=wt_moe.A_down,
                B_down=wt_moe.B_down,
                scale_gate=wt_moe.scale_gate,
                scale_up=wt_moe.scale_up,
                scale_down=wt_moe.scale_down,
                dropout_gate=p_gate,
                dropout_up=p_up,
                dropout_down=p_down,
                training=True,
            ).view_as(x_wt)
        (y_wt * dy).sum().backward()

        # Reference autograd with identical permuted masks
        sorted_idx, offs_t = moe_sort_by_expert(topk_idx, 8)
        offs = offs_t.tolist()
        tok_ids = torch.div(sorted_idx, 2, rounding_mode="floor").long()
        x_perm = x_ref.reshape(-1, 64).index_select(0, tok_ids)
        x_perm_g = _dropout_ref(x_perm, p_gate, seed_gu)
        x_perm_u = _dropout_ref(x_perm, p_up, seed_gu + 1)
        r_gu = B_g_ref.shape[2]
        I = wt_moe.W_down.shape[2]

        mid_chunks = []
        prev = 0
        for e, end in enumerate(offs):
            if end > prev:
                xp = x_perm[prev:end]
                g = F.linear(xp, wt_moe.W_gate_up[e, :I]) + wt_moe.scale_gate * F.linear(
                    F.linear(x_perm_g[prev:end], A_gu_ref[e, :r_gu]), B_g_ref[e]
                )
                u = F.linear(xp, wt_moe.W_gate_up[e, I:]) + wt_moe.scale_up * F.linear(
                    F.linear(x_perm_u[prev:end], A_gu_ref[e, r_gu:]), B_u_ref[e]
                )
                mid_chunks.append(F.silu(g) * u)
            prev = end
        mid_perm = torch.cat(mid_chunks, dim=0)
        mid_perm_d = _dropout_ref(mid_perm, p_down, seed_down)

        out_chunks = []
        prev = 0
        for e, end in enumerate(offs):
            if end > prev:
                out_chunks.append(
                    F.linear(mid_perm[prev:end], wt_moe.W_down[e])
                    + wt_moe.scale_down * F.linear(F.linear(mid_perm_d[prev:end], A_d_ref[e]), B_d_ref[e])
                )
            prev = end
        out_perm = torch.cat(out_chunks, dim=0)
        inv_idx = torch.empty_like(sorted_idx)
        inv_idx.scatter_(0, sorted_idx.long(), torch.arange(sorted_idx.numel(), device=DEVICE, dtype=sorted_idx.dtype))
        gathered = out_perm.index_select(0, inv_idx.long()).view(24, 2, 64)
        y_ref = (gathered.float() * topk_weight_ref.float().unsqueeze(-1)).sum(dim=1).to(DTYPE).view_as(x_ref)
        (y_ref * dy).sum().backward()

        torch.testing.assert_close(y_wt, y_ref, atol=ATOL * 2, rtol=RTOL * 2)
        torch.testing.assert_close(x_wt.grad, x_ref.grad, atol=ATOL * 2, rtol=RTOL * 2)
        torch.testing.assert_close(topk_weight_wt.grad, topk_weight_ref.grad, atol=ATOL * 2, rtol=RTOL * 2)
        torch.testing.assert_close(wt_moe.A_gate_up.grad, A_gu_ref.grad, atol=ATOL * 2, rtol=RTOL * 2)
        torch.testing.assert_close(wt_moe.B_gate.grad, B_g_ref.grad, atol=ATOL * 2, rtol=RTOL * 2)
        torch.testing.assert_close(wt_moe.B_up.grad, B_u_ref.grad, atol=ATOL * 2, rtol=RTOL * 2)
        torch.testing.assert_close(wt_moe.A_down.grad, A_d_ref.grad, atol=ATOL * 2, rtol=RTOL * 2)
        torch.testing.assert_close(wt_moe.B_down.grad, B_d_ref.grad, atol=ATOL * 2, rtol=RTOL * 2)

    @unittest.skipUnless(torch.cuda.is_available(), "fused LoRA dropout kernels run on CUDA only")
    def test_dense_lora_fused_dropout_matches_seeded_masks(self):
        from unittest.mock import patch as mock_patch

        p, seed, T, K = 0.1, 4242, 300, 64
        mocks = [_MockPEFTLinear(nn.Linear(K, n, bias=False, device=DEVICE, dtype=DTYPE), lora_dropout=p) for n in (96, 96, 40)]
        fast = FastLoRALinear.from_module(mocks[2]).train()
        multi = FusedMultiLoRALinear.from_modules([(f"p{i}", m) for i, m in enumerate(mocks)]).train()
        self.assertEqual(multi.uniform_lora_dropout, (3, 8, p))

        for mod, srcs in ((fast, mocks[2:]), (multi, mocks)):
            with self.subTest(module=type(mod).__name__):
                x = torch.randn(1, T, K, device=DEVICE, dtype=DTYPE, requires_grad=True)
                with mock_patch("waytorch_ling.kernels.lora_linear.sample_dropout_seed", return_value=seed):
                    y = mod(x)
                dy = torch.randn_like(y)
                (y * dy).sum().backward()

                x_ref = x.detach().clone().requires_grad_(True)
                A_refs = [m.lora_A["default"].weight.detach().clone().requires_grad_(True) for m in srcs]
                B_refs = [m.lora_B["default"].weight.detach().clone().requires_grad_(True) for m in srcs]
                outs = []
                for j, (m, A, B) in enumerate(zip(srcs, A_refs, B_refs)):
                    x_d = _dropout_ref(x_ref[0], p, seed + j)
                    outs.append(m.base_layer(x_ref[0]) + F.linear(F.linear(x_d, A), B) * m.scaling["default"])
                y_ref = torch.cat(outs, dim=-1).unsqueeze(0)
                (y_ref * dy).sum().backward()

                torch.testing.assert_close(y, y_ref, atol=ATOL, rtol=RTOL)
                torch.testing.assert_close(x.grad, x_ref.grad, atol=ATOL, rtol=RTOL)
                if mod is fast:
                    dA, dB = [fast.lora_A.grad], [fast.lora_B.grad]
                else:
                    dA, dB = [multi.A_fused.grad], [*multi.B_params[0].grad, multi.B_params[1].grad]
                torch.testing.assert_close(torch.cat(dA), torch.cat([A.grad for A in A_refs]), atol=ATOL, rtol=RTOL)
                for got, B in zip(dB, B_refs):
                    torch.testing.assert_close(got, B.grad, atol=ATOL, rtol=RTOL)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_lora_dropout_train_step_has_no_host_sync(self):
        root = nn.ModuleList(
            [_MockBailingSparseMoeBlock(hidden_size=64, moe_intermediate=32, num_experts=16, top_k=4, r=8, lora_dropout=0.05)]
        )
        patch_ling_model(root, WayTorchConfig())
        moe = root[0].train()
        mocks = [_MockPEFTLinear(nn.Linear(64, n, bias=False, device=DEVICE, dtype=DTYPE), lora_dropout=0.05) for n in (64, 64)]
        multi = FusedMultiLoRALinear.from_modules([("a", mocks[0]), ("b", mocks[1])]).train()
        fast = FastLoRALinear.from_module(_MockPEFTLinear(nn.Linear(128, 64, bias=False, device=DEVICE, dtype=DTYPE), lora_dropout=0.05)).train()
        x = torch.randn(1, 96, 64, device=DEVICE, dtype=DTYPE)

        def step():
            y = fast(multi(moe(x.clone().requires_grad_(True))[0]))
            y.float().square().mean().backward()

        step()  # Triton compile + autotune may sync
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            step()
        finally:
            torch.cuda.set_sync_debug_mode("default")

    def test_causal_lm_fused_ce_with_zero_scaled_mtp(self):
        from types import SimpleNamespace

        H, V = 64, 256

        class _MockModelOutput:
            def __init__(self, last_hidden_state, mtp_hidden_states):
                self.last_hidden_state = last_hidden_state
                self.mtp_hidden_states = mtp_hidden_states
                self.past_key_values = None
                self.hidden_states = None
                self.attentions = None
                self.router_logits = None

            def __getitem__(self, idx):
                return self.last_hidden_state if idx == 0 else None

        class _MockInnerModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(V, H, device=DEVICE, dtype=DTYPE)
                self.main_proj = nn.Linear(H, H, bias=False, device=DEVICE, dtype=DTYPE)
                self.mtp_proj = nn.Linear(H, H, bias=False, device=DEVICE, dtype=DTYPE)
                self.mtp_calls = 0

            def forward(self, input_ids=None, **kwargs):
                h = self.main_proj(self.embed(input_ids))
                self.mtp_calls += 1
                mtp_h = self.mtp_proj(h)
                return _MockModelOutput(h, [mtp_h])

        class _MockCausalLM(nn.Module):
            def __init__(self, mtp_scale: float):
                super().__init__()
                self.config = SimpleNamespace(
                    vocab_size=V,
                    output_attentions=False,
                    output_hidden_states=False,
                    output_router_logits=False,
                    use_return_dict=True,
                    mtp_loss_scaling_factor=mtp_scale,
                )
                self.model = _MockInnerModel()
                self.lm_head = nn.Linear(H, V, bias=False, device=DEVICE, dtype=DTYPE)
                self.lm_head.weight.requires_grad_(False)
                self.num_nextn_predict_layers = 1
                self.mtp_loss_scaling_factor = mtp_scale
                self.orig_forward_calls = 0

            def forward(self, input_ids=None, labels=None, **kwargs):
                self.orig_forward_calls += 1
                out = self.model(input_ids=input_ids, **kwargs)
                logits = self.lm_head(out.last_hidden_state).float()
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
                mtp_logits = self.lm_head(out.mtp_hidden_states[0]).float()
                shift_mtp = torch.cat([labels[:, 1:], torch.full_like(labels[:, :1], -100)], dim=-1)
                mtp_loss = F.cross_entropy(
                    mtp_logits[:, :-1].reshape(-1, V), shift_mtp[:, 1:].reshape(-1), ignore_index=-100
                )
                loss = loss + self.mtp_loss_scaling_factor * mtp_loss
                return SimpleNamespace(loss=loss, logits=logits)

        # Published Ling-3.0-tiny-base config: num_nextn_predict_layers=1, mtp_loss_scaling_factor=0
        ref_lm = _MockCausalLM(mtp_scale=0.0)
        wt_lm = copy.deepcopy(ref_lm)
        stats = patch_ling_model(wt_lm, WayTorchConfig(use_cce_if_available=False))
        self.assertTrue(stats.causal_lm_ce_patched)

        input_ids = torch.randint(0, V, (1, 32), device=DEVICE)
        labels = input_ids.clone()
        labels[:, :12] = -100

        out_ref = ref_lm(input_ids=input_ids, labels=labels)
        out_ref.loss.backward()

        out_wt = wt_lm(input_ids=input_ids, labels=labels)
        out_wt.loss.backward()

        # Fused CE path must run (not orig_forward), MTP layer must still execute, and loss/grads must match
        self.assertEqual(wt_lm.orig_forward_calls, 0)
        self.assertEqual(wt_lm.model.mtp_calls, 1)
        self.assertIsNone(out_wt.logits)
        torch.testing.assert_close(out_wt.loss, out_ref.loss, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(wt_lm.model.main_proj.weight.grad, ref_lm.model.main_proj.weight.grad, atol=ATOL, rtol=RTOL)

        # Nonzero mtp_loss_scaling_factor must preserve stock orig_forward MTP loss
        wt_lm.mtp_loss_scaling_factor = 0.3
        out_nz = wt_lm(input_ids=input_ids, labels=labels)
        self.assertEqual(wt_lm.orig_forward_calls, 1)
        self.assertIsNotNone(out_nz.logits)

    def test_grouped_mm_aten_dispatch_and_zero_sync_fallback(self):
        from unittest.mock import patch as mock_patch

        # Simulate PyTorch 2.8.0+cu128 where torch._grouped_mm & F.grouped_mm are absent
        # but torch.ops.aten._grouped_mm exists
        sentinel_op = object()
        fake_aten_pkt = type("_Pkt", (), {"default": sentinel_op})()
        fake_ops = type("_Ops", (), {"aten": type("_Aten", (), {"_grouped_mm": fake_aten_pkt})()})()
        with (
            mock_patch.object(torch, "_grouped_mm", None, create=True),
            mock_patch.object(F, "grouped_mm", None, create=True),
            mock_patch.object(torch, "ops", fake_ops),
        ):
            self.assertIs(_get_grouped_mm_op(), sentinel_op)

        # Verify fallback 2d3d and 2d2d_dw numerics (with empty experts) and zero GPU sync on CUDA
        E, M, K, N = 8, 40, 32, 24
        counts = torch.tensor([8, 0, 12, 0, 6, 14, 0, 0], device=DEVICE, dtype=torch.int64)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        mat_a = torch.randn(M, K, device=DEVICE, dtype=DTYPE)
        mat_b = torch.randn(E, K, N, device=DEVICE, dtype=DTYPE)
        mat_c = torch.randn(M, N, device=DEVICE, dtype=DTYPE)

        # Reference on CPU
        ref_2d3d = torch.empty((M, N), device=DEVICE, dtype=DTYPE)
        ref_dw = torch.zeros((E, N, K), device=DEVICE, dtype=DTYPE)
        prev = 0
        for e, end in enumerate(offs.tolist()):
            if end > prev:
                ref_2d3d[prev:end] = mat_a[prev:end] @ mat_b[e]
                ref_dw[e] = mat_c[prev:end].t() @ mat_a[prev:end]
            prev = end

        if DEVICE.type == "cuda":
            # Warm up Triton compilation before enabling strict zero-sync enforcement
            _ = _grouped_mm_2d3d(mat_a, mat_b, offs, use_grouped_mm=False)
            _ = _grouped_mm_2d2d_dw(mat_c, mat_a, offs, use_grouped_mm=False)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                out_2d3d = _grouped_mm_2d3d(mat_a, mat_b, offs, use_grouped_mm=False)
                out_dw = _grouped_mm_2d2d_dw(mat_c, mat_a, offs, use_grouped_mm=False)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        else:
            out_2d3d = _grouped_mm_2d3d(mat_a, mat_b, offs, use_grouped_mm=False)
            out_dw = _grouped_mm_2d2d_dw(mat_c, mat_a, offs, use_grouped_mm=False)

        torch.testing.assert_close(out_2d3d, ref_2d3d, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(out_dw, ref_dw, atol=ATOL, rtol=RTOL)
        for empty_e in (1, 3, 6, 7):
            self.assertEqual(out_dw[empty_e].abs().max().item(), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_2d2d_dw_avoids_native_grouped_mm_before_torch_2_9(self):
        # Issues #5/#7/#8: torch 2.8's CUTLASS 2d x 2d grouped_mm hangs on empty experts (K == 0 groups).
        from unittest.mock import patch as mock_patch

        from waytorch_ling.kernels import moe_grouped_lora

        def _native_grouped_mm_must_not_run(*args, **kwargs):
            raise AssertionError("native 2d x 2d grouped_mm called on a PyTorch version that can hang on empty groups")

        E, M, R, N = 8, 48, 16, 512
        counts = torch.tensor([8, 0, 16, 0, 8, 16, 0, 0], device=DEVICE, dtype=torch.int64)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        d_h = torch.randn(M, R, device=DEVICE, dtype=torch.bfloat16)
        mid = torch.randn(M, N, device=DEVICE, dtype=torch.bfloat16)
        ref = torch.zeros((E, R, N), device=DEVICE, dtype=torch.float32)
        prev = 0
        for e, end in enumerate(offs.tolist()):
            ref[e] = d_h[prev:end].float().t() @ mid[prev:end].float()
            prev = end

        with (
            mock_patch.object(moe_grouped_lora, "_GROUPED_MM_2D2D_HANDLES_EMPTY_GROUPS", False),
            mock_patch.object(moe_grouped_lora, "_get_grouped_mm_op", lambda: _native_grouped_mm_must_not_run),
        ):
            out = _grouped_mm_2d2d_dw(d_h, mid, offs, use_grouped_mm=True)

        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
        self.assertEqual(out[[1, 3, 6, 7]].abs().max().item(), 0.0)


class TestSyncDebug(unittest.TestCase):
    """Hang locator used to localize GPU stalls such as issue #5."""

    def tearDown(self):
        wt_debug.disable_sync_debug()
        wt_debug._device_available = torch.cuda.is_available
        wt_debug._synchronize = torch.cuda.synchronize

    def test_watchdog_reports_stalled_checkpoint(self):
        release = threading.Event()
        wt_debug._device_available = lambda: True
        wt_debug._synchronize = release.wait
        buf = io.StringIO()
        wt_debug.enable_sync_debug(timeout_s=0.2, stream=buf)

        release.set()
        wt_debug.debug_checkpoint("fast stage")
        release.clear()
        threading.Timer(0.8, release.set).start()
        wt_debug.debug_checkpoint("stalled stage")

        out = buf.getvalue()
        self.assertEqual(out.count("GPU STALL"), 1)
        self.assertIn("checkpoint 'stalled stage'", out)
        self.assertIn("Last checkpoint that completed: 'fast stage'", out)
        self.assertIn("test_watchdog_reports_stalled_checkpoint", out)  # Python stack of the blocked thread
        self.assertIn("slow, not hung", out)
        self.assertEqual(wt_debug.last_completed_checkpoint(), "stalled stage")

    def test_enabled_checkpoints_preserve_moe_outputs_and_grads(self):
        root = nn.ModuleList([_MockBailingSparseMoeBlock(hidden_size=64, moe_intermediate=32, num_experts=16, top_k=4, r=8)])
        patch_ling_model(root, WayTorchConfig())
        moe = root[0].train()
        x = torch.randn(1, 48, 64, device=DEVICE, dtype=DTYPE)
        dy = torch.randn(1, 48, 64, device=DEVICE, dtype=DTYPE)

        def run():
            moe.zero_grad(set_to_none=True)
            x_in = x.clone().requires_grad_(True)
            y = moe(x_in)[0]
            (y * dy).sum().backward()
            return y.detach(), x_in.grad, [p.grad.clone() for p in moe.parameters() if p.grad is not None]

        y_ref, dx_ref, g_ref = run()
        buf = io.StringIO()
        wt_debug.enable_sync_debug(timeout_s=60, verbose=True, stream=buf)
        y_dbg, dx_dbg, g_dbg = run()
        wt_debug.disable_sync_debug()

        torch.testing.assert_close(y_dbg, y_ref, atol=0, rtol=0)
        torch.testing.assert_close(dx_dbg, dx_ref, atol=0, rtol=0)
        self.assertEqual(len(g_dbg), len(g_ref))
        for a, b in zip(g_dbg, g_ref):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        if torch.cuda.is_available():
            out = buf.getvalue()
            self.assertIn("forward: MoE weighted unpermute", out)
            self.assertIn("backward: MoE permute gather bwd (end)", out)


if __name__ == "__main__":
    unittest.main()

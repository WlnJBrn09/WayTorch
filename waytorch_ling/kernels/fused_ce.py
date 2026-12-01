"""Exact Fused Chunked Linear Cross-Entropy for Ling-3.0-tiny (vocab_size = 157,184).

Why this is mandatory for 50,000 tok/s on an 80GB H100:
  1. Stock `BailingMoeV3ForCausalLM.forward` computes `lm_head(hidden_states).float()`,
     allocating 20.6 GB for `logits` + 20.6 GB for `dlogits` = 41.2 GB at T=32,768!
  2. `lm_head` (1536 x 157,184 = 241.4M params) is 21.2% of ALL active FLOPs in Ling-3.0-tiny.
  3. In SFT, prompt tokens are masked with `ignore_index = -100` (often 40-70% of tokens).
     Filtering out `-100` tokens BEFORE `lm_head` has 100% mathematically identical loss and
     gradients while slashing `lm_head` FLOPs by 1.5x-3x.
  4. Computing chunked logits + in-place Triton online-softmax cross-entropy + immediate
     chunk `d_hidden` accumulation avoids BOTH the 41 GB logit tensor AND double-recomputing
     `lm_head` in backward (saving another ~10% of total model FLOPs!).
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

try:
    from cut_cross_entropy import linear_cross_entropy as _cce_linear_cross_entropy

    HAS_CCE = True
except ImportError:
    _cce_linear_cross_entropy = None
    HAS_CCE = False


if HAS_TRITON:

    @triton.jit
    def _ce_fwd_bwd_inplace_kernel(
        Logits_ptr,
        Targets_ptr,
        Loss_ptr,
        stride_row,
        V,
        inv_denom,
        BLOCK_V: tl.constexpr,
    ):
        """Online FP32 logsumexp (Hopper exp2) + exact NLL + in-place BF16 softmax gradient.

        Overwrites `Logits_ptr[row, :]` IN-PLACE with:
            dlogits[v] = (exp(logit[v] - lse) - 1_{v == target}) * inv_denom
        so zero extra `[chunk_size, V]` memory is ever allocated.
        """
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453

        row = tl.program_id(0).to(tl.int64)
        target = tl.load(Targets_ptr + row)
        row_ptr = Logits_ptr + row * stride_row

        # Pass 1: online max and sum(exp2(x*log2(e) - m)) in explicit FP32 accumulators
        m_i = tl.full((), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x_l2 = tl.load(row_ptr + offs, mask=mask, other=float("-inf")).to(tl.float32) * LOG2E
            m_block = tl.max(x_l2, axis=0)
            m_new = tl.maximum(m_i, m_block)
            l_i = l_i * tl.math.exp2(m_i - m_new) + tl.sum(tl.math.exp2(x_l2 - m_new), axis=0)
            m_i = m_new

        lse_l2 = m_i + tl.math.log2(l_i)
        target_logit = tl.load(row_ptr + target.to(tl.int64)).to(tl.float32)
        nll = (lse_l2 * LN2 - target_logit) * inv_denom
        tl.store(Loss_ptr + row, nll)

        # Pass 2: compute exact softmax gradient with hardware exp2 and overwrite row in-place
        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x_l2 = tl.load(row_ptr + offs, mask=mask, other=float("-inf")).to(tl.float32) * LOG2E
            probs = tl.math.exp2(x_l2 - lse_l2)
            grad = (probs - tl.where(offs == target, 1.0, 0.0)) * inv_denom
            tl.store(row_ptr + offs, grad.to(Logits_ptr.dtype.element_ty), mask=mask)


def _chunk_ce_fwd_bwd_inplace(
    logits_chunk: torch.Tensor,
    targets_chunk: torch.Tensor,
    inv_denom: float,
) -> torch.Tensor:
    """Compute per-row scaled NLL and overwrite `logits_chunk` in-place with `dlogits`."""
    C, V = logits_chunk.shape
    if HAS_TRITON and logits_chunk.is_cuda:
        losses = torch.empty((C,), device=logits_chunk.device, dtype=torch.float32)
        _ce_fwd_bwd_inplace_kernel[(C,)](
            logits_chunk,
            targets_chunk,
            losses,
            logits_chunk.stride(0),
            V,
            inv_denom,
            BLOCK_V=8192,
            num_warps=8,
        )
        return losses.sum()

    # Exact PyTorch fallback (CPU / non-Triton)
    logits_f32 = logits_chunk.float()
    lse = torch.logsumexp(logits_f32, dim=-1)
    target_logits = logits_f32.gather(1, targets_chunk.unsqueeze(1)).squeeze(1)
    loss_sum = ((lse - target_logits) * inv_denom).sum()

    probs = torch.exp(logits_f32 - lse.unsqueeze(1))
    probs.scatter_add_(
        1,
        targets_chunk.unsqueeze(1),
        torch.full((C, 1), -1.0, device=logits_chunk.device, dtype=torch.float32),
    )
    probs.mul_(inv_denom)
    logits_chunk.copy_(probs.to(logits_chunk.dtype))
    return loss_sum


class _FusedChunkedLinearCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_valid: torch.Tensor,  # [M, H]
        targets_valid: torch.Tensor,  # [M] int64, all != ignore_index
        weight: torch.Tensor,  # [V, H]
        bias: Optional[torch.Tensor],
        lora_A: Optional[torch.Tensor],  # [r, H]
        lora_B: Optional[torch.Tensor],  # [V, r]
        scaling: float,
        chunk_size: int,
        inv_denom: float,
    ) -> torch.Tensor:
        M, H = hidden_valid.shape
        V = weight.shape[0]
        nig = ctx.needs_input_grad
        need_h = bool(nig is not None and nig[0])
        need_w = bool(nig is not None and nig[2])
        need_b = bool(nig is not None and bias is not None and nig[3])
        need_a = bool(nig is not None and lora_A is not None and nig[4])
        need_lb = bool(nig is not None and lora_B is not None and nig[5])
        need_grad = need_h or need_w or need_b or need_a or need_lb

        d_hidden = torch.empty_like(hidden_valid) if need_h else None
        d_weight = torch.zeros_like(weight) if need_w else None
        d_bias = torch.zeros_like(bias) if need_b else None
        d_A = torch.zeros_like(lora_A) if need_a else None
        d_B = torch.zeros_like(lora_B) if need_lb else None

        total_loss = torch.zeros((), device=hidden_valid.device, dtype=torch.float32)

        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            h_c = hidden_valid[start:end]  # [C, H]
            y_c = targets_valid[start:end]  # [C]

            logits_c = F.linear(h_c, weight, bias)  # [C, V]
            h_r_c = None
            if lora_A is not None and lora_B is not None:
                h_r_c = torch.mm(h_c, lora_A.t())  # [C, r]
                logits_c.addmm_(h_r_c, lora_B.t(), beta=1.0, alpha=scaling)

            if need_grad:
                total_loss += _chunk_ce_fwd_bwd_inplace(logits_c, y_c, inv_denom)
                # logits_c now holds dlogits_c in-place!
                dlogits_c = logits_c

                if d_hidden is not None:
                    dh_c = torch.mm(dlogits_c, weight)
                else:
                    dh_c = None

                if d_weight is not None:
                    d_weight.addmm_(dlogits_c.t(), h_c)

                if d_bias is not None:
                    d_bias.add_(dlogits_c.sum(dim=0))

                if lora_A is not None and lora_B is not None:
                    if d_B is not None:
                        d_B.addmm_(dlogits_c.t(), h_r_c, beta=1.0, alpha=scaling)
                    if d_A is not None or dh_c is not None:
                        d_hr_c = torch.mm(dlogits_c, lora_B)
                        if d_A is not None:
                            d_A.addmm_(d_hr_c.t(), h_c, beta=1.0, alpha=scaling)
                        if dh_c is not None:
                            dh_c.addmm_(d_hr_c, lora_A, beta=1.0, alpha=scaling)

                if d_hidden is not None and dh_c is not None:
                    d_hidden[start:end] = dh_c
            else:
                logits_f32 = logits_c.float()
                lse = torch.logsumexp(logits_f32, dim=-1)
                t_logits = logits_f32.gather(1, y_c.unsqueeze(1)).squeeze(1)
                total_loss += ((lse - t_logits) * inv_denom).sum()

        ctx.save_for_backward(d_hidden, d_weight, d_bias, d_A, d_B)
        return total_loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        d_hidden, d_weight, d_bias, d_A, d_B = ctx.saved_tensors
        g = grad_output.to(torch.float32)

        def _scale(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            # Fast path when grad_output is 1.0 (standard loss.backward())
            return t * g.to(t.dtype)

        return (
            _scale(d_hidden),
            None,
            _scale(d_weight),
            _scale(d_bias),
            _scale(d_A),
            _scale(d_B),
            None,
            None,
            None,
        )


def fused_causal_lm_cross_entropy(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor] = None,
    lora_A: Optional[torch.Tensor] = None,
    lora_B: Optional[torch.Tensor] = None,
    scaling: float = 1.0,
    ignore_index: int = -100,
    chunk_size: int = 4096,
    reduction: str = "mean",
    filter_ignored: bool = True,
    num_items_in_batch: Optional[int] = None,
    use_cce_if_available: bool = True,
) -> torch.Tensor:
    """Exact causal LM shifted cross-entropy without materializing `[T, vocab]` FP32 logits.

    Matches HuggingFace's:
        shift_logits = lm_head(hidden_states[..., :-1, :]).float()
        shift_labels = labels[..., 1:]
        loss = F.cross_entropy(shift_logits.view(-1, V), shift_labels.view(-1), ignore_index=-100)
    """
    H = hidden_states.shape[-1]
    shift_hidden = hidden_states[..., :-1, :].reshape(-1, H)
    shift_labels = labels[..., 1:].reshape(-1)

    from ..context import get_packed_state

    packed = get_packed_state()
    if (
        packed is not None
        and packed.valid_label_indices is not None
        and packed.total_tokens == hidden_states.shape[0] * hidden_states.shape[1]
    ):
        # Zero-sync path: reuse precomputed CPU-built valid shifted label indices!
        valid_indices = packed.valid_label_indices
        num_valid = int(packed.num_valid_tokens) if packed.num_valid_tokens is not None else int(valid_indices.shape[0])
    else:
        valid_mask = shift_labels != ignore_index
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        num_valid = int(valid_indices.numel())

    if num_valid == 0:
        return (shift_hidden.sum() * 0.0).float()

    if reduction == "sum":
        inv_denom = 1.0
    elif reduction == "mean":
        denom = float(num_items_in_batch) if num_items_in_batch is not None else float(num_valid)
        inv_denom = 1.0 / denom
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")

    # Always gather valid rows when any ignore_index tokens exist so target indexing is in-bounds
    # and masked SFT prompt tokens skip the 241M-param lm_head GEMM completely (exact zero grad).
    if num_valid < shift_labels.numel():
        h_valid = shift_hidden.index_select(0, valid_indices).contiguous()
        y_valid = shift_labels.index_select(0, valid_indices).contiguous()
    else:
        h_valid = shift_hidden.contiguous()
        y_valid = shift_labels.contiguous()

    # Optional Apple Cut Cross-Entropy fast path for frozen lm_head (zero [C, V] HBM buffer!)
    if (
        use_cce_if_available
        and HAS_CCE
        and h_valid.is_cuda
        and lm_head_bias is None
        and lora_A is None
        and lora_B is None
        and not lm_head_weight.requires_grad
    ):
        cce_loss = _cce_linear_cross_entropy(h_valid, lm_head_weight, y_valid, reduction="sum")
        return (cce_loss * inv_denom).float()

    return _FusedChunkedLinearCEFn.apply(
        h_valid,
        y_valid,
        lm_head_weight,
        lm_head_bias,
        lora_A,
        lora_B,
        float(scaling),
        int(chunk_size),
        float(inv_denom),
    )

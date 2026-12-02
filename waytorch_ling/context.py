"""Pass-independent configuration and packed-sequence execution context.

The PackedSequenceContext allows every KDA and MLA layer to automatically consume
varlen sequence packing metadata (`cu_seqlens`, `max_seqlen`) without depending
on any specific outer model forward loop, layer count, or pass structure.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional


@dataclass
class WayTorchConfig:
    """Configuration controlling WayTorch drop-in Hopper/Triton optimizations."""

    # Enable Triton fused kernels (RMSNorm, SwiGLU, Interleaved RoPE, ShortConv1d)
    use_triton_kernels: bool = True

    # Use PyTorch Hopper sm_90a torch._grouped_mm for 128-expert MoE base GEMMs
    use_grouped_mm: bool = True

    # Use Hopper Triton Tensor-Core fused in-place LoRA epilogues (eliminates ~83 GB/step HBM traffic)
    use_fused_moe_lora_epilogue: bool = True

    # Use specialized Triton skinny-N grouped GEMM for LoRA rank <= 64 instead of 128-wide CUTLASS
    use_triton_skinny_grouped_mm: bool = True

    # Overlap MoE shared_experts on a dedicated CUDA side stream while router/sort/permute runs
    overlap_shared_expert: bool = True

    # Replace BailingMoeV3DecoderLayer with WayTorchDecoderLayer (fused Add-RMSNorm, 1-to-1 per-layer)
    fuse_decoder_layer_add_rmsnorm: bool = True

    # Use fused Triton multi-LoRA B in-place epilogue in KDA/MLA/MLP (eliminates bmm temp buffers)
    use_fused_multi_lora_b: bool = True

    # Prefer FlashAttention-3 (Hopper native asymmetric 192/128 headdim) -> FA2 -> SDPA
    use_flash_attn_3: bool = True

    # Replace full [T, vocab] FP32 logits with exact chunked fused linear cross-entropy
    use_fused_ce: bool = True
    ce_chunk_size: int = 4096

    # Use Apple cut-cross-entropy (if installed) when lm_head is frozen for zero-logit HBM traffic
    use_cce_if_available: bool = True

    # Filter out ignore_index (-100) tokens before lm_head (exact zero grad, huge SFT speedup)
    ce_filter_ignored: bool = True

    # Activation memory trade-off for MoE router grad (d_topk_weight):
    # False: save down_proj output for zero GEMM recomputation (fits in 80GB up to ~20K tokens)
    # True:  recompute down_proj in backward to save ~9GB VRAM at 32K+ microbatch tokens
    recompute_moe_down_for_router_grad: bool = False

    # Fuse multi-projection layers sharing the same input (KDA qkvfgb, MLA q_a/kv_a/g, MLP gate/up)
    fuse_multi_projections: bool = True

    # Fuse 3x ShortConvolution (q_conv1d, k_conv1d, v_conv1d) in KDA into one 6144-ch kernel
    fuse_kda_short_conv: bool = True

    # Keep fla chunk_kda forward intermediates (w, u, qg, kg, v_new, h) for backward instead of recomputing
    # them, including the sequential chunk-state pass (fla-core `disable_recompute`). Costs roughly
    # 36 KB/token per KDA layer; turn off if activation memory is the limit.
    kda_disable_recompute: bool = True

    # Default LoRA scaling / dropout handling
    allow_tf32: bool = False  # Keep exact BF16/FP32 math without TF32 truncation


@dataclass
class PackedSequenceState:
    """Active varlen sequence-packing metadata for the current forward pass."""

    cu_seqlens: Any  # torch.IntTensor of shape [num_seqs + 1] on device
    max_seqlen: int
    total_tokens: int
    valid_label_indices: Any = None  # Optional precomputed torch.LongTensor of valid shifted label indices (zero-sync CE!)
    num_valid_tokens: Optional[int] = None


_TLS = threading.local()


def get_packed_state() -> Optional[PackedSequenceState]:
    """Return the active PackedSequenceState if inside packed_sequence_context, else None."""
    stack = getattr(_TLS, "packed_stack", None)
    if not stack:
        return None
    return stack[-1]


@contextmanager
def packed_sequence_context(
    cu_seqlens: Any,
    max_seqlen: int,
    total_tokens: Optional[int] = None,
    valid_label_indices: Any = None,
    num_valid_tokens: Optional[int] = None,
) -> Iterator[PackedSequenceState]:
    """Attach varlen packing metadata to the current thread for all inner KDA/MLA/CE layers.

    This decouples sequence packing from the outer model forward pass, so experiments
    that dynamically add, wrap, or reorder decoder layers still receive exact `cu_seqlens`
    in every attention and short-convolution block, and zero-sync `valid_label_indices` in CE.
    """
    stack = getattr(_TLS, "packed_stack", None)
    if stack is None:
        stack = []
        _TLS.packed_stack = stack

    if total_tokens is None:
        total_tokens = int(cu_seqlens[-1].item()) if hasattr(cu_seqlens, "item") else int(cu_seqlens[-1])

    state = PackedSequenceState(
        cu_seqlens=cu_seqlens,
        max_seqlen=int(max_seqlen),
        total_tokens=int(total_tokens),
        valid_label_indices=valid_label_indices,
        num_valid_tokens=num_valid_tokens,
    )
    stack.append(state)
    try:
        yield state
    finally:
        stack.pop()

# WayTorch

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**WayTorch** (`waytorch_ling`) is a drop-in Hopper (`sm_90a` / H100) + Triton acceleration library for exact **BF16 LoRA supervised fine-tuning (SFT)** of **`inclusionAI/Ling-3.0-tiny`** (`BailingMoeV3ForCausalLM` — 7.9B total / ~1.14B active parameters, 128 routed experts top-8 + 1 shared expert, 3:1 Kimi Delta Attention + Multi-Head Latent Attention).

It is built for pure **speedmaxxing without affecting the LoRA end state**:
- **Exact BF16 / FP32 math** — zero quantization shortcuts, exact FP32 variance/router/softmax accumulation, exact AdamW end-state weight parity with stock HuggingFace + PEFT, and 100% standard PEFT checkpoint export.
- **Pass-independent & dynamic layer-addition safe** — zero hardcoded layer counts, layer indices, or whole-model static CUDA graphs. Designed for research experiments that dynamically add, insert, reorder, or wrap decoder layers mid-training.
- **Zero CPU-GPU synchronizations** — eliminates all 5,888+ host syncs from stock MoE training and precomputes packed valid-label indices on CPU so an entire forward + backward + optimizer step executes asynchronously on GPU.

---

## Why Stock `Ling-3.0-tiny` LoRA SFT Is Slow (and What WayTorch Fixes)

| Component | Stock `modeling_bailing_moe_v3.py` Bottleneck | WayTorch Drop-In Solution |
| :--- | :--- | :--- |
| **128-Expert MoE + All-Expert LoRA** (23 layers) | 128-iteration Python loop with boolean masks (`flat_topk_idx == i`), triggering **5,888 CPU-GPU syncs** and **~26,496 tiny GEMMs** per forward pass + 8,832 separate LoRA optimizer tensors. | Hopper CUTLASS WGMMA `torch._grouped_mm` for base weights + custom **Hopper-autotuned Triton Tensor-Core fused in-place LoRA epilogues** (`triton_moe_fused_lora_b_swiglu_fwd`, `triton_moe_fused_lora_add_inplace`, `triton_moe_bwd_dgu_to_dhgu`) & skinny-rank GEMM (`r <= 64`) + coarsened full-row permute/unpermute with fused `residual + shared_out` add + side-stream `shared_experts` overlap + fused Triton FP32 group-limited top-8 router backward. |
| **LM Head & Cross-Entropy** (`vocab=157,184`) | Materializes full `[T, 157184]` FP32 `logits` + `dlogits` (**41.2 GB VRAM** at `T=32K`) and runs the 241M-param `lm_head` on every `-100` masked SFT prompt token. | **Zero-sync Fused Linear Cross-Entropy**: filters `-100` tokens *before* `lm_head` using CPU-precomputed `valid_label_indices` (exact zero gradient, 1.5x–3x speedup on 21% of model FLOPs), runs Hopper hardware `exp2`/`log2` online softmax + in-place `dlogits`, and auto-dispatches to Apple `cut-cross-entropy` (`cce`) when installed. Frees ~40 GB VRAM so 16K–24K+ packed batches fit with **zero gradient checkpointing** (`~4N` FLOPs/tok instead of `6N`). |
| **Multi-Head Latent Attention (MLA)** (6 layers) | Stock line 693 **hardcodes `eager_attention_forward`**, materializing $O(S^2)$ FP32 attention matrices in VRAM, plus 7 copy/transpose/cat ops for interleaved RoPE. | **Hopper FlashAttention-3** (native asymmetric `headdim_qk=192, headdim_v=128`, with automatic padded FA3/FA2/SDPA fallback), fused `q_a/kv_a/g` input GEMM, and single-kernel Triton `fused_mla_rope_assemble` (zero `torch.cat`). |
| **Kimi Delta Attention (KDA)** (18 layers) | 6 separate input projections (`q, k, v, f, g, b`), 3 separate `ShortConvolution` calls, non-contiguous slices forcing hidden `@input_guard` `.contiguous()` copies inside `fla`, and `output_final_state=True` during training. | Single fused 6-way GEMM + **autotuned in-place Triton batched LoRA `B` epilogue** + fused backward `d_h`, zero-copy strided-read / 3-way contiguous-split-write 6144-ch `ShortConv1d + SiLU`, fused `kda_unpack_fgb` kernel, `output_final_state=use_cache`, and `chunk_kda(disable_recompute=True)` so backward reuses the forward's intermediates instead of re-running the sequential chunk-state pass (`kda_disable_recompute`). |
| **LoRA Dropout** (`lora_dropout > 0`) | PEFT runs `nn.Dropout` on the input of every adapted projection, materializing and saving one dropped copy of `x` per projection (6 for KDA's input projections), and backward needs separate masked copies and adds. | The keep-mask is drawn with Philox inside the forward LoRA `A` GEMM and saved as packed bits (1 bit per element), which `dA` and an in-place masked `dx` accumulate read back, so dropped inputs are never written or saved; MoE `dA` gathers routed tokens on the fly instead of re-permuting `x`. Seeds come from PyTorch's CPU RNG (no GPU sync). |
| **Decoder Layers & Norms** | Separate residual-add + 5-op RMSNorm kernels + dummy `[B, S]` mask allocations on KDA layers. | 1-to-1 `WayTorchDecoderLayer` fusing `residual + attn_out` with `post_attention_layernorm` (`fused_add_rmsnorm`) and `residual + mlp_out` inside MoE unpermute, with zero assumptions on layer count or outer passes. |
| **Multi-GPU Scaling** | Stock DDP averages per-rank mean losses, silently skewing token weights when packed SFT batches have uneven valid-token counts. | **`WayTorchLoRADDP`**: normalizes CE by the exact global valid token count across all ranks (`num_items_in_batch = global_valid_tokens`) and asynchronously SUM-reduces only the ~610 MB packed LoRA grads over NVLink (<0.8 ms on H100 SXM). |

---

## Hardware Roofline (Exact BF16 LoRA, All Linear Layers)

`inclusionAI/Ling-3.0-tiny` exact BF16 LoRA (zero activation checkpointing, rank `r=16` on all KDA, MLA, Dense MLP, Shared Expert, and 128 Routed Expert linears) requires **~4.51 GFLOPs/token** (at 50% SFT answer ratio) to **~4.99 GFLOPs/token** (at 100% valid tokens):

| Hardware | BF16 Tensor Peak | Practical Sustained BF16 Target (~59–62% MFU) |
| :--- | :---: | :---: |
| **1× H100 SXM (80 GB)** | 989.4 TFLOPS | **~117,000 – 135,000 tok/s** (H100 max − 5%) |
| **1× B200 (`sm_100`)** | 2,250 TFLOPS | **~250,000 – 300,000+ tok/s** |
| **4× H100 SXM (NVLink `WayTorchLoRADDP`)** | 3,958 TFLOPS | **~380,000 – 480,000+ tok/s** (exact single-GPU global-batch end state) |

---

## Quick Start (Rented H100)

### 1. One-Command Setup, Parity Verification & Auto-Tuning

```bash
git clone https://github.com/WlnJBrn09/WayTorch.git
cd WayTorch
bash scripts/setup_h100.sh
```

`scripts/setup_h100.sh` preserves a preinstalled CUDA PyTorch >= 2.7 image (or installs stable CUDA 12.8 PyTorch >= 2.7), pins `transformers==4.57.6` for `modeling_bailing_moe_v3.py` compatibility, installs `fla-core`, FlashAttention-3 (with FA2/SDPA fallback), optional Apple `cut-cross-entropy`, installs `waytorch-ling`, runs the full GPU numerical parity suite, checks for zero CPU-GPU syncs, and sweeps batch/kernel settings to find your H100's peak sustainable tokens/sec.

### 2. Drop-In Usage in Any SFT or Layer-Addition Training Loop

```python
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from waytorch_ling import (
    WayTorchConfig,
    create_fused_optimizer,
    extract_peft_state_dict,
    pack_sequences,
    packed_sequence_context,
    patch_ling_model,
)

model = AutoModelForCausalLM.from_pretrained(
    "inclusionAI/Ling-3.0-tiny",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    device_map="cuda",
)
model.config.use_cache = False

model = get_peft_model(
    model,
    LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "b_proj", "o_proj",
            "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "dense",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type="CAUSAL_LM",
    ),
)

# Patch in-place (100% pass-independent and idempotent)
patch_ling_model(model, WayTorchConfig())
optimizer = create_fused_optimizer(model, lr=2e-4)

# Pack variable-length (input_ids, labels) sequences with zero padding & exact boundary isolation
batch = pack_sequences(sequences, device="cuda")

optimizer.zero_grad(set_to_none=True)
with packed_sequence_context(
    batch.cu_seqlens,
    batch.max_seqlen,
    total_tokens=batch.input_ids.shape[1],
    valid_label_indices=batch.valid_label_indices,
    num_valid_tokens=batch.num_valid_tokens,
):
    loss = model(
        input_ids=batch.input_ids,
        position_ids=batch.position_ids,
        labels=batch.labels,
        use_cache=False,
    ).loss
    loss.backward()
optimizer.step()

# Export 100% standard HuggingFace PEFT adapter weights (compatible with PEFT / vLLM / SGLang)
peft_state_dict = extract_peft_state_dict(model)
```

### 3. Dynamically Adding Layers Mid-Experiment

Because every replacement is per-module and `patch_ling_model` is idempotent, you can add new layers at any stage without touching existing layers or optimizer state:

```python
model.base_model.model.model.layers.append(new_decoder_layer)
patch_ling_model(model, wt_config)  # Upgrades ONLY the newly added layer(s)
optimizer.add_param_group({"params": [p for p in new_decoder_layer.parameters() if p.requires_grad]})
```

### 4. Multi-H100 Exact Global-Batch NVLink DDP

```bash
torchrun --nproc_per_node=4 benchmarks/bench_ling_lora.py --synthetic --tokens 24576
```

---

## Repository Layout

```text
WayTorch/
├── waytorch_ling/
│   ├── context.py                 # WayTorchConfig & thread-local PackedSequenceContext
│   ├── packing.py                 # Zero-padding boundary-isolated SFT sequence packer & FFD bin packer
│   ├── patcher.py                 # Pass-independent idempotent model patcher, PEFT exporter, fused AdamW
│   ├── distributed.py             # WayTorchLoRADDP (exact global-token-weighted async NVLink DDP)
│   ├── debug.py                   # Opt-in GPU hang locator (WAYTORCH_DEBUG_SYNC=1)
│   ├── kernels/
│   │   ├── moe_grouped_lora.py    # Hopper CUTLASS grouped MoE + coarsened permute/unpermute + fused residual
│   │   ├── triton_grouped_lora.py # Autotuned Hopper Tensor-Core MoE LoRA epilogues & skinny-rank GEMM
│   │   ├── lora_linear.py         # FastLoRALinear & FusedMultiLoRALinear (autotuned Triton B & bwd dh)
│   │   ├── lora_dropout.py        # LoRA A-side GEMMs with in-kernel Philox dropout (dense & expert-grouped)
│   │   ├── fused_ce.py            # Zero-sync exp2 Triton chunked linear CE + optional Apple CCE
│   │   ├── router.py              # Fused Triton FP32 group-limited top-8 router backward
│   │   ├── rmsnorm.py             # Fused Triton RMSNorm & Add-RMSNorm (exact BF16 cast semantics)
│   │   ├── swiglu.py              # Fused Triton SwiGLU forward & activation-recomputing backward
│   │   ├── rope.py                # Fused Triton interleaved RoPE & single-kernel MLA QKV assembly
│   │   ├── conv1d.py              # Zero-copy strided-read, 3-way contiguous-split varlen ShortConv1d+SiLU
│   │   └── kda_prep.py            # Fused Triton KDA (f, g_gate, sigmoid(b)) unpacker
│   └── modules/
│       ├── decoder_layer.py       # 1-to-1 drop-in WayTorchDecoderLayer
│       ├── moe.py                 # Drop-in WayTorchSparseMoeBlock with side-stream shared_experts overlap
│       ├── mlp.py                 # Drop-in WayTorchDenseMLP
│       ├── kda.py                 # Drop-in WayTorchKimiDeltaAttention
│       └── mla.py                 # Drop-in WayTorchMultiLatentAttention (FA3 -> FA2 -> SDPA)
├── tests/
│   ├── test_math_numpy.py         # CPU-only NumPy finite-diff, AdamW/DDP end-state & 18-kernel AST audit
│   └── test_gpu_parity.py         # Full PyTorch/CUDA/H100 kernel, module & dynamic-layer parity suite
├── benchmarks/
│   └── bench_ling_lora.py         # Single-H100 / multi-H100 throughput benchmark, profiler & auto-tuner
├── scripts/
│   └── setup_h100.sh              # One-command H100 setup, parity check & benchmark runner
├── pyproject.toml
└── LICENSE                        # MIT License
```

---

## Repeated Runs and Multi-Pass LoRA

- **Autotune results persist.** Every WayTorch autotuned kernel passes `cache_results=True` (Triton >= 3.3), so
  benchmark winners are stored in the Triton cache (`TRITON_CACHE_DIR`, default `~/.triton/cache`) next to
  the compiled kernels. Later processes skip both compilation and autotuning; keep that directory on
  persistent storage between runs. Set `WAYTORCH_CACHE_AUTOTUNE=0` to re-benchmark every process.
- **KDA activation memory.** `kda_disable_recompute=True` (default) keeps roughly 36 KB/token per KDA layer
  of `chunk_kda` intermediates. If activations no longer fit, set it to `False` (or pass `--kda-recompute`
  to the benchmark) before lowering the token budget.
- **Packing.** Steps are short at a few thousand tokens, so kernel launches rather than FLOPs bound the
  step. Filling each step closer to the token budget raises tok/s more than any single kernel change,
  if your training recipe allows different batch composition.

---

## Testing & Verification

- **CPU math, finite-difference, DDP end-state & Triton AST signature audit** (no GPU required):
  ```bash
  python3 tests/test_math_numpy.py -v
  ```
- **GPU numerical parity & dynamic layer-addition suite** (on H100 / CUDA):
  ```bash
  pytest -v tests/test_gpu_parity.py
  ```
- **Single-H100 zero-sync check, profiler & auto-tuner**:
  ```bash
  python benchmarks/bench_ling_lora.py --synthetic --check-zero-sync --autotune
  python benchmarks/bench_ling_lora.py --synthetic --tokens 24576 --profile --extra-layers 4
  ```

---

## Debugging a GPU Hang

Kernels launch asynchronously, so if one never finishes, Python blocks at a *later* sync
point (often a Triton autotune benchmark), and the newest Triton cache entry points at an
innocent kernel. To find the real one, rerun the failing step with GPU sync checkpoints:

```bash
WAYTORCH_DEBUG_SYNC=1 WAYTORCH_DEBUG_SYNC_TIMEOUT=120 python your_train_script.py
```

WayTorch then synchronizes at labelled checkpoints in the forward and backward of every
decoder layer, attention call (MLA/FlashAttention, KDA/`chunk_kda`/gated norm), MoE stage
(grouped GEMMs, LoRA, SwiGLU, router, shared expert) and the fused CE. If a checkpoint waits
longer than the timeout, a watchdog thread prints:

```text
[waytorch-debug] GPU STALL: GPU work queued before checkpoint '<stuck>' has not finished after 120.0s.
[waytorch-debug] Last checkpoint that completed: '<last ok>'.
```

followed by the Python stack of every thread. The stack is read inside the process, so it
works where `py-spy` cannot attach. The hung kernel was launched between the two named
checkpoints. If the checkpoint finishes late, it is reported as slow rather than hung.
Set `WAYTORCH_DEBUG_SYNC_VERBOSE=1` to also print the sync time of every checkpoint, or call
`waytorch_ling.enable_sync_debug(timeout_s=..., verbose=...)` from Python. Checkpoints make
training much slower, so leave them off for normal runs; when off they cost one boolean check.

---

## License

Released under the [MIT License](LICENSE).

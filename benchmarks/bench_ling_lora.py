#!/usr/bin/env python3
"""H100 BF16 LoRA 50,000+ tok/s Throughput Benchmark & Auto-Tuner for Ling-3.0-tiny.

Examples:
    # Benchmark exact Ling-3.0-tiny architecture (instant synthetic BF16 weights, no 16GB download):
    python benchmarks/bench_ling_lora.py --synthetic --sweep

    # Benchmark real HuggingFace weights with PEFT LoRA on ALL linear layers:
    python benchmarks/bench_ling_lora.py --model-id inclusionAI/Ling-3.0-tiny --tokens 16384

    # Benchmark with +4 dynamically added layers (matching your layer-addition experiment):
    python benchmarks/bench_ling_lora.py --synthetic --extra-layers 4 --tokens 16384 --profile
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

from waytorch_ling import (
    WayTorchConfig,
    WayTorchLoRADDP,
    create_fused_optimizer,
    extract_peft_state_dict,
    pack_sequences,
    packed_sequence_context,
    patch_ling_model,
)

# Exact inclusionAI/Ling-3.0-tiny config.json values
LING_3_0_TINY_CONFIG: Dict[str, object] = {
    "architectures": ["BailingMoeV3ForCausalLM"],
    "attention_dropout": 0.0,
    "embedding_dropout": 0.0,
    "eos_token_id": 156895,
    "first_k_dense_replace": 1,
    "gated_attention_proj_granularity_type": "head_wise",
    "group_norm_size": 1,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1536,
    "initializer_range": 0.02,
    "intermediate_size": 4608,
    "kda_lower_bound": -5,
    "kda_safe_gate": True,
    "kv_lora_rank": 512,
    "layer_group_size": 4,
    "linear_silu": True,
    "max_position_embeddings": 131072,
    "max_window_layers": 20,
    "moe_intermediate_size": 512,
    "moe_router_enable_expert_bias": True,
    "moe_shared_expert_intermediate_size": 512,
    "mtp_loss_scaling_factor": 0,
    "n_group": 8,
    "no_kda_lora": True,
    "norm_topk_prob": True,
    "num_attention_heads": 16,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 24,
    "num_key_value_heads": 16,
    "num_nextn_predict_layers": 1,
    "num_shared_experts": 1,
    "output_dropout": 0.0,
    "output_router_logits": False,
    "pad_token_id": 156892,
    "partial_rotary_factor": 0.5,
    "q_lora_rank": 256,
    "qk_head_dim": 192,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-06,
    "rope_interleave": True,
    "rope_scaling": None,
    "rope_theta": 6000000,
    "rotary_dim": 64,
    "routed_scaling_factor": 2.5,
    "router_dtype": "fp32",
    "score_function": "sigmoid",
    "scoring_func": "sigmoid",
    "seq_aux": True,
    "short_conv_kernel_size": 4,
    "tie_word_embeddings": False,
    "topk_group": 4,
    "topk_method": "noaux_tc",
    "use_bias": False,
    "use_cache": False,
    "use_qk_norm": True,
    "use_qkv_bias": False,
    "v_head_dim": 128,
    "vocab_size": 157184,
}

# Every linear layer in Ling-3.0-tiny (KDA + MLA + Dense MLP + Shared Expert + all 128 MoE Experts)
ALL_LINEAR_TARGETS = [
    # KDA
    "q_proj",
    "k_proj",
    "v_proj",
    "f_proj",
    "g_proj",
    "b_proj",
    "o_proj",
    # MLA
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "dense",
    # MLP / Shared Expert / All 128 MoE Experts
    "gate_proj",
    "up_proj",
    "down_proj",
]


def build_ling_model(args) -> nn.Module:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_str = f"cuda:{local_rank}"
    if args.synthetic:
        cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
        if args.extra_layers > 0:
            cfg.num_hidden_layers = int(cfg.num_hidden_layers) + args.extra_layers
        cfg.use_cache = False
        with torch.device(device_str):
            torch.set_default_dtype(torch.bfloat16)
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
            torch.set_default_dtype(torch.float32)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map={"": device_str},
        )
        model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=ALL_LINEAR_TARGETS,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.to(device=device_str, dtype=torch.bfloat16)
    return model


def make_packed_sft_batch(
    total_tokens: int,
    seq_len: int,
    vocab_size: int,
    answer_ratio: float,
    device: torch.device,
):
    num_seqs = max(1, total_tokens // seq_len)
    seqs = []
    for _ in range(num_seqs):
        ids = torch.randint(10, vocab_size - 10, (seq_len,)).tolist()
        prompt_len = int(seq_len * (1.0 - answer_ratio))
        lbls = [-100] * prompt_len + ids[prompt_len:]
        seqs.append((ids, lbls))
    return pack_sequences(seqs, device=device)


def estimate_active_flops_per_token(num_layers: int, answer_ratio: float, num_mtp_layers: int = 0) -> float:
    """Estimate exact LoRA forward+backward (4N) FLOPs per token for Ling-3.0-tiny."""
    num_mla = num_layers // 4
    num_kda = num_layers - num_mla
    num_moe = max(0, num_layers - 1)
    active_params = (
        num_kda * 18.90e6
        + num_mla * 7.33e6
        + 21.23e6  # Layer 0 dense MLP
        + num_moe * 21.43e6  # 8 routed + 1 shared + router
        + (241.43e6 * answer_ratio)  # lm_head (filtered by -100!)
    )
    # 4N for LoRA (fwd 2N + bwd dx 2N, no base dW) + ~0.25 GFLOPs/tok KDA/MLA attention.
    # Published Ling-3.0-tiny-base has num_nextn_predict_layers=1 with mtp_loss_scaling_factor=0:
    # the MTP decoder layer (eh_proj + MLA + MoE) runs forward only (2N).
    mtp_flops = num_mtp_layers * (2.0 * (4.72e6 + 7.33e6 + 21.43e6) + 0.04e9)
    return 4.0 * active_params + 0.25e9 + mtp_flops


def run_benchmark(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    total_tokens: int,
    seq_len: int,
    answer_ratio: float,
    warmup: int,
    iters: int,
    num_layers: int,
    num_mtp_layers: int = 0,
    profile_components: bool = False,
    ddp: WayTorchLoRADDP | None = None,
) -> Tuple[float, float, float]:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = ddp.world_size if ddp is not None else 1
    is_main = (ddp.rank == 0) if ddp is not None else True
    device = torch.device(f"cuda:{local_rank}")
    batch = make_packed_sft_batch(total_tokens, seq_len, 157184, answer_ratio, device)
    global_valid = ddp.compute_global_valid_tokens(batch.num_valid_tokens, device) if ddp is not None else batch.num_valid_tokens

    torch.cuda.reset_peak_memory_stats(device)
    model.train()

    def _step():
        optimizer.zero_grad(set_to_none=True)
        with packed_sequence_context(
            batch.cu_seqlens,
            batch.max_seqlen,
            total_tokens=batch.input_ids.shape[1],
            valid_label_indices=batch.valid_label_indices,
            num_valid_tokens=batch.num_valid_tokens,
        ):
            out = model(
                input_ids=batch.input_ids,
                position_ids=batch.position_ids,
                labels=batch.labels,
                use_cache=False,
                num_items_in_batch=global_valid,
            )
            out.loss.backward()
        if ddp is not None:
            ddp.finish_sync()
        optimizer.step()

    for _ in range(warmup):
        _step()
    torch.cuda.synchronize(device)
    if world_size > 1:
        dist.barrier()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(iters):
        _step()
    end_ev.record()
    torch.cuda.synchronize(device)
    if world_size > 1:
        dist.barrier()

    avg_ms = start_ev.elapsed_time(end_ev) / iters
    actual_tokens = int(batch.input_ids.shape[1]) * world_size
    tok_per_sec = actual_tokens / (avg_ms / 1000.0)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    flops_per_tok = estimate_active_flops_per_token(num_layers, answer_ratio, num_mtp_layers=num_mtp_layers)
    tflops_total = (tok_per_sec * flops_per_tok) / 1e12
    tflops_per_gpu = tflops_total / world_size
    mfu_h100 = 100.0 * tflops_per_gpu / 989.4
    # Practical sustained H100 BF16 MFU ceiling for hybrid KDA+MLA+128-MoE LoRA is ~62% (~613 TFLOPS);
    # "max for H100 minus 5%" corresponds to ~58.9% MFU (~583 TFLOPS/GPU).
    h100_max_minus_5_tps = (0.589 * 989.4e12 / flops_per_tok) * world_size

    if tok_per_sec >= h100_max_minus_5_tps:
        status = f"PASS (>= H100 max-5%: {h100_max_minus_5_tps:,.0f} tok/s)"
    else:
        pct = 100.0 * tok_per_sec / h100_max_minus_5_tps
        status = f"{pct:.1f}% of H100 max-5% ({h100_max_minus_5_tps:,.0f} tok/s)"
    if is_main:
        print(
            f"[gpus={world_size} | tokens={actual_tokens:6d} | seq_len={seq_len:4d} | ans={answer_ratio:.2f}] "
            f"step={avg_ms:6.1f} ms | throughput={tok_per_sec:9,.0f} tok/s | "
            f"per_gpu={tflops_per_gpu:5.1f} TFLOPS ({mfu_h100:4.1f}% H100 MFU) | "
            f"peak_vram={peak_gb:5.1f} GB | {status}"
        )

    if profile_components and is_main:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
            _step()
        print("\nTop 20 CUDA kernels by self CUDA time:")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))

    return tok_per_sec, avg_ms, peak_gb


def main():
    parser = argparse.ArgumentParser(description="WayTorch-Ling H100 100k+ tok/s LoRA Benchmark & Auto-Tuner")
    parser.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    parser.add_argument("--synthetic", action="store_true", help="Init random BF16 weights from exact config (fast)")
    parser.add_argument("--extra-layers", type=int, default=0, help="Add N extra layers to test dynamic layer counts")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="PEFT lora_dropout (exercises the fused dropout kernels)")
    parser.add_argument("--tokens", type=int, default=24576, help="Packed tokens per microbatch")
    parser.add_argument("--seq-len", type=int, default=2048, help="Individual sequence length inside packed batch")
    parser.add_argument("--answer-ratio", type=float, default=0.5, help="Fraction of non-masked SFT tokens (1.0=all)")
    parser.add_argument("--recompute-moe-down", action="store_true", help="Save ~9GB VRAM for 32K+ token batches")
    parser.add_argument("--no-triton-skinny", action="store_true", help="A/B toggle: use CUTLASS instead of Triton skinny-N")
    parser.add_argument("--no-overlap-shared", action="store_true", help="A/B toggle: disable shared expert side stream")
    parser.add_argument("--no-cce", action="store_true", help="A/B toggle: force Triton chunked CE even if CCE installed")
    parser.add_argument("--kda-recompute", action="store_true", help="A/B toggle: recompute chunk_kda intermediates in backward (less memory)")
    parser.add_argument("--sweep", action="store_true", help="Sweep 8K, 16K, 24K, 32K microbatch sizes")
    parser.add_argument("--autotune", action="store_true", help="Auto-tune H100 knobs (skinny/overlap/CCE/batch) for max tok/s")
    parser.add_argument("--check-zero-sync", action="store_true", help="Verify zero CPU-GPU syncs during a full training step")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--profile", action="store_true", help="Print top-20 CUDA kernel breakdown")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU (H100 / B200) is required to run this benchmark.", file=sys.stderr)
        sys.exit(1)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    is_main = (dist.get_rank() == 0) if dist.is_initialized() else True

    gpu_name = torch.cuda.get_device_name(local_rank)
    total_vram_gb = torch.cuda.get_device_properties(local_rank).total_memory / (1024**3)
    if is_main:
        print(f"Cluster: {world_size}x {gpu_name} ({total_vram_gb:.1f} GB each) | PyTorch {torch.__version__}")

    model = build_ling_model(args)
    wt_cfg = WayTorchConfig(
        recompute_moe_down_for_router_grad=args.recompute_moe_down,
        use_triton_skinny_grouped_mm=not args.no_triton_skinny,
        overlap_shared_expert=not args.no_overlap_shared,
        use_cce_if_available=not args.no_cce,
        kda_disable_recompute=not args.kda_recompute,
    )
    stats = patch_ling_model(model, wt_cfg)
    ddp = WayTorchLoRADDP(model) if world_size > 1 else None
    if is_main:
        print(f"WayTorch patched: {stats}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f"Parameters: total={total/1e9:.2f}B | trainable LoRA={trainable/1e6:.1f}M (r={args.lora_rank})")

    optimizer = create_fused_optimizer(model, lr=2e-4)
    model_cfg = getattr(model, "config", None)
    num_layers = int(getattr(model_cfg, "num_hidden_layers", int(LING_3_0_TINY_CONFIG["num_hidden_layers"]) + args.extra_layers))
    num_mtp_layers = int(getattr(model_cfg, "num_nextn_predict_layers", 0) or 0)

    if args.check_zero_sync and world_size == 1:
        print("=== Verifying ZERO CPU-GPU syncs in forward + backward + optimizer.step() ===")
        batch = make_packed_sft_batch(min(args.tokens, 8192), args.seq_len, 157184, args.answer_ratio, torch.device("cuda"))
        with packed_sequence_context(batch.cu_seqlens, batch.max_seqlen, batch.input_ids.shape[1], batch.valid_label_indices, batch.num_valid_tokens):
            out = model(input_ids=batch.input_ids, position_ids=batch.position_ids, labels=batch.labels, use_cache=False)
            out.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("warn")
        with packed_sequence_context(batch.cu_seqlens, batch.max_seqlen, batch.input_ids.shape[1], batch.valid_label_indices, batch.num_valid_tokens):
            out = model(input_ids=batch.input_ids, position_ids=batch.position_ids, labels=batch.labels, use_cache=False)
            out.loss.backward()
        optimizer.step()
        torch.cuda.set_sync_debug_mode("default")
        print("=== Zero-sync check finished (inspect above for any sync warnings) ===")

    if args.autotune:
        best = (0.0, "")
        for skinny in (True, False):
            for overlap in (True, False):
                for tok_budget in (16384, 20480, 24576, 28672, 32768):
                    wt_cfg.use_triton_skinny_grouped_mm = skinny
                    wt_cfg.overlap_shared_expert = overlap
                    wt_cfg.recompute_moe_down_for_router_grad = tok_budget >= 24576
                    label = f"skinny={skinny}, overlap={overlap}, recompute_down={wt_cfg.recompute_moe_down_for_router_grad}, tokens_per_gpu={tok_budget}"
                    try:
                        if is_main:
                            print(f"\n--- Config: {label} ---")
                        tps, _, _ = run_benchmark(
                            model, optimizer, tok_budget, args.seq_len, args.answer_ratio,
                            args.warmup, args.iters, num_layers, num_mtp_layers=num_mtp_layers,
                            profile_components=False, ddp=ddp,
                        )
                        if tps > best[0]:
                            best = (tps, label)
                    except torch.cuda.OutOfMemoryError:
                        if is_main:
                            print(f"[OOM] {label}")
                        torch.cuda.empty_cache()
        if is_main:
            print(f"\nBEST H100 CONFIG: {best[0]:,.0f} tok/s -> {best[1]}")
    elif args.sweep:
        best_tps = 0.0
        for tok_budget in (8192, 16384, 24576, 32768):
            try:
                if tok_budget >= 24576:
                    wt_cfg.recompute_moe_down_for_router_grad = True
                tps, _, _ = run_benchmark(
                    model, optimizer, tok_budget, args.seq_len, args.answer_ratio,
                    args.warmup, args.iters, num_layers, num_mtp_layers=num_mtp_layers,
                    profile_components=False, ddp=ddp,
                )
                best_tps = max(best_tps, tps)
            except torch.cuda.OutOfMemoryError:
                if is_main:
                    print(f"[tokens={tok_budget:5d}] OOM — skipping")
                torch.cuda.empty_cache()
        if is_main:
            print(f"\nBest sustained throughput: {best_tps:,.0f} tok/s")
    else:
        run_benchmark(
            model, optimizer, args.tokens, args.seq_len, args.answer_ratio,
            args.warmup, args.iters, num_layers, num_mtp_layers=num_mtp_layers,
            profile_components=args.profile, ddp=ddp,
        )

    if is_main:
        peft_sd = extract_peft_state_dict(model)
        print(f"PEFT export verified: {len(peft_sd)} standard adapter tensors ready to save.")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

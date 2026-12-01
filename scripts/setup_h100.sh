#!/usr/bin/env bash
# One-command H100 environment setup + parity check + 50k+ tok/s benchmark for WayTorch-Ling.
set -euo pipefail

echo "=== Checking H100 GPU ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ]; then
  echo "=== Creating virtual environment (preserving preinstalled system PyTorch if present) ==="
  python3 -m venv --system-site-packages .venv_h100
  source .venv_h100/bin/activate
fi
pip install --upgrade pip wheel packaging ninja

if python3 -c "import torch; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); assert v >= (2, 7) and torch.cuda.is_available()" 2>/dev/null; then
  echo "=== Keeping existing CUDA PyTorch ($(python3 -c 'import torch; print(torch.__version__)')) ==="
else
  echo "=== Installing PyTorch >= 2.7 (CUDA 12.8, Hopper sm_90a _grouped_mm) & Triton ==="
  pip install "torch>=2.7.0" --index-url https://download.pytorch.org/whl/cu128
fi

echo "=== Installing Ling-3.0-tiny & LoRA dependencies ==="
# Pin transformers to 4.57.6: modeling_bailing_moe_v3.py imports is_torch_fx_available, removed in transformers 5.x.
pip install "transformers==4.57.6" fla-core peft safetensors einops pytest

echo "=== Installing FlashAttention-3 (Hopper native asymmetric 192/128 MLA) & Apple Cut Cross-Entropy ==="
pip install flash-attn-3 --no-build-isolation 2>/dev/null || \
  pip install flash-attn --no-build-isolation 2>/dev/null || \
  echo "Note: FlashAttention wheel unavailable; WayTorch MLA will use PyTorch cuDNN SDPA."
pip install "cut-cross-entropy @ git+https://github.com/apple/ml-cross-entropy.git" 2>/dev/null || \
  echo "Note: cut-cross-entropy unavailable; WayTorch will use its built-in Hopper exp2 Triton chunked CE."

echo "=== Installing waytorch-ling (editable) ==="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pip install -e "${SCRIPT_DIR}" --no-deps

echo "=== Running GPU numerical parity & dynamic-layer tests ==="
pytest -v "${SCRIPT_DIR}/tests/test_gpu_parity.py"

echo "=== Running H100 100,000+ tok/s zero-sync & auto-tune benchmark ==="
python "${SCRIPT_DIR}/benchmarks/bench_ling_lora.py" --synthetic --check-zero-sync --autotune

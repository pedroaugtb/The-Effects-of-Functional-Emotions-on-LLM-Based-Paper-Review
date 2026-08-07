#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-$ROOT/.venv/bin/python}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-1800}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

"$PYTHON_BIN" src/review_bias.py \
  --manifest_path data/papers/papers_manifest_sanitized.csv \
  --out_dir outputs/review_bias_expanded_sanitized \
  --target_papers_per_label 30 \
  --models llama31_8b qwen3_14b gpt_oss_20b \
  --seeds 0,1,2 \
  --readout chat_user_final_token \
  --layers_by_model llama31_8b=29,qwen3_14b=39,gpt_oss_20b=16 \
  --require_affect \
  --resume

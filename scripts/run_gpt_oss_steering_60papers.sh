#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

PYTHON_BIN="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
OUT_DIR="${OUT_DIR:-outputs/steering_gpt_oss_60papers}"

"$PYTHON_BIN" src/run_steering_experiment.py \
  --models gpt_oss_20b \
  --conditions blind_no_metadata \
  --families aversive_hostility epistemic_doubt positive_approval calm_regulation affiliative_warmth \
  --strengths -2 -1 -0.5 0 0.5 1 2 \
  --seeds 0 1 \
  --max_papers 60 \
  --paper_root data/papers \
  --manifest_path data/papers/papers_manifest.csv \
  --vectors_root outputs/model_affect_vectors \
  --out_dir "$OUT_DIR" \
  --dtype bfloat16 \
  --device_map auto \
  --temperature 0.7 \
  --top_p 0.95 \
  --max_new_tokens 1200 \
  --generation_max_length 4096 \
  --paper_packet_words 1700 \
  --steering_scope generated_only \
  --norm_mode prompt_mean_rms \
  --resume \
  "$@"

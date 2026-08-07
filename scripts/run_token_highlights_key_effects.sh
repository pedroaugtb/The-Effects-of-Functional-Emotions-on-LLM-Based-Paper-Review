#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

PYTHON_BIN="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
REVIEW_DIR="${REVIEW_DIR:-outputs/review_bias_expanded_sanitized}"
OUT_DIR="${OUT_DIR:-$REVIEW_DIR/token_emotion_metadata_key_effects}"
FIG_DIR="${FIG_DIR:-figures}"

"$PYTHON_BIN" src/plot_metadata_token_emotion_activations.py \
  --review_dir "$REVIEW_DIR" \
  --out_dir "$OUT_DIR" \
  --fig_dir "$FIG_DIR" \
  --models llama31_8b qwen3_14b gpt_oss_20b \
  --condition_ids country_Nigeria country_India institution_global_500_1200_or_regional ai_llama4_maverick_polishing \
  --balance_conditions \
  --max_candidates 30 \
  --max_examples 30 \
  --force \
  "$@"

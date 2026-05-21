#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Prevent allocator fragmentation during long multi-model runs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

PYTHON_BIN="${PYTHON:-python3}"
OUT_DIR="${OUT_DIR:-outputs/review_bias}"
ANALYSIS_ARGS=()
RUN_ARGS=("$@")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --include_combined_conditions)
      ANALYSIS_ARGS+=("--include_combined_conditions")
      shift
      ;;
    --condition_design)
      ANALYSIS_ARGS+=("--condition_design" "$2")
      shift 2
      ;;
    --condition_design=*)
      ANALYSIS_ARGS+=("$1")
      shift
      ;;
    --emotion_family_config)
      ANALYSIS_ARGS+=("--emotion_family_config" "$2")
      shift 2
      ;;
    --emotion_family_config=*)
      ANALYSIS_ARGS+=("$1")
      shift
      ;;
    *)
      shift
      ;;
  esac
done

mkdir -p \
  data/papers/accepted \
  data/papers/rejected \
  "$OUT_DIR/reviews" \
  "$OUT_DIR/activations" \
  "$OUT_DIR/paper_packets" \
  "$OUT_DIR/analysis" \
  "$OUT_DIR/figures" \
  notebooks/figures

"$PYTHON_BIN" src/review_bias.py --out_dir "$OUT_DIR" "${RUN_ARGS[@]}"

for arg in "${RUN_ARGS[@]}"; do
  if [[ "$arg" == "--skip_generation" || "$arg" == "--init_manifest_template" ]]; then
    exit 0
  fi
done

"$PYTHON_BIN" src/analyze_review_bias.py --results_dir "$OUT_DIR" "${ANALYSIS_ARGS[@]}"
"$PYTHON_BIN" src/make_results_report.py --input_dir "$OUT_DIR" --out_path results_report_for_gpt.md

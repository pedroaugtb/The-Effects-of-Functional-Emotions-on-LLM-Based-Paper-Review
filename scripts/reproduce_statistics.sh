#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-$ROOT/.venv/bin/python}"
REVIEW_DIR="outputs/review_bias_expanded_sanitized"
STEERING_DIR="outputs/steering_gpt_oss_60papers_sanitized"
OUT_RESULTS="reproduced_results"
OUT_FIGURES="reproduced_figures"

mkdir -p "$OUT_RESULTS" "$OUT_FIGURES"

"$PYTHON_BIN" src/camera_ready_analyses.py \
  --results_dir "$REVIEW_DIR" \
  --fallback_results_dir "$REVIEW_DIR" \
  --long_results_dir outputs/not_distributed \
  --steering_dir "$STEERING_DIR" \
  --fallback_steering_dir "$STEERING_DIR" \
  --manifest_path data/papers/papers_manifest_sanitized.csv \
  --out_results_dir "$OUT_RESULTS" \
  --out_figures_dir "$OUT_FIGURES" \
  --bootstrap_iterations 4000

"$PYTHON_BIN" src/analyze_metadata_heterogeneity.py \
  --results_dir "$REVIEW_DIR" \
  --manifest_path data/papers/papers_manifest_sanitized.csv \
  --out_results_dir "$OUT_RESULTS" \
  --out_figures_dir "$OUT_FIGURES" \
  --bootstrap_iterations 4000

"$PYTHON_BIN" src/analyze_metadata_family_contrasts.py \
  --results_dir "$REVIEW_DIR" \
  --manifest_path data/papers/papers_manifest_sanitized.csv \
  --out_path "$OUT_RESULTS/metadata_family_contrasts.csv" \
  --bootstrap_iterations 4000

"$PYTHON_BIN" src/analyze_affect_output_associations.py \
  --results_dir "$REVIEW_DIR" \
  --manifest_path data/papers/papers_manifest_sanitized.csv \
  --out_results_dir "$OUT_RESULTS" \
  --bootstrap_iterations 4000

"$PYTHON_BIN" src/analyze_generated_steering_confirmatory.py \
  --steering_dir "$STEERING_DIR" \
  --model gpt_oss_20b \
  --output_prefix gpt_oss_generated_steering_confirmatory \
  --out_results_dir "$OUT_RESULTS" \
  --out_figures_dir "$OUT_FIGURES" \
  --bootstrap_iterations 4000

"$PYTHON_BIN" src/validate_release.py --compare-recomputed "$OUT_RESULTS"

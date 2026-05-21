#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
PYTHON="${PYTHON:-python3}"
DTYPE="${DTYPE:-bfloat16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DATA_DIR="${DATA_DIR:-data}"
OUT_ROOT="${OUT_ROOT:-outputs}"
CACHE_DIR="${CACHE_DIR:-${OUT_ROOT}/cache_hidden_states}"
PRIMARY_VECTOR="${OUT_ROOT}/final_vectors/emotion_vectors_primary_neutral0.75.pt"

"$PYTHON" src/rebuild_vectors_grid.py \
  --model_name "$MODEL_NAME" \
  --data_dir "$DATA_DIR" \
  --cache_dir "$CACHE_DIR" \
  --out_dir "${OUT_ROOT}/vector_grid" \
  --dtype "$DTYPE" \
  --device_map "$DEVICE_MAP"

mkdir -p "${OUT_ROOT}/final_vectors"
cp "${OUT_ROOT}/vector_grid/emotion_vectors_neutral0.75.pt" "$PRIMARY_VECTOR"

"$PYTHON" - <<'PY'
import json
from pathlib import Path

out = Path("outputs/final_vectors/vector_choice_summary.json")
out.parent.mkdir(parents=True, exist_ok=True)
summary = {
    "primary_bundle": "neutral0.75",
    "primary_vector_path": "outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt",
    "regenerated_source_vector_path": "outputs/vector_grid/emotion_vectors_neutral0.75.pt",
    "primary_anthropic_comparable_layer": 21,
    "primary_central_band_layer": 20,
    "best_overall_layer": 29,
    "selected_reference_layer": 30,
    "recommended_review_readouts": {
        "content_affect": {"readout": "plain_text_mean", "layer": 14},
        "integrated_user_or_cue_affect": {
            "readout": "chat_user_final_token",
            "layer": 29,
            "robustness_layers": [20, 21],
        },
        "planned_assistant_affect": {"readout": "assistant_prefill_token", "layer": 31},
    },
    "reason_for_neutral0.75": "neutral_var=0.75 gave the best top-3 and cluster/family-level performance across the vector grid.",
    "caution": "Exact top-1 emotion classification is not the main metric; top-3 recovery and cluster/family-level scores are more appropriate for downstream bias analyses.",
}
out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
PY

"$PYTHON" src/evaluate_vectors.py \
  --model_name "$MODEL_NAME" \
  --vectors_path "$PRIMARY_VECTOR" \
  --data_dir "$DATA_DIR" \
  --cache_dir "$CACHE_DIR" \
  --out_dir "${OUT_ROOT}/emotion_eval" \
  --dtype "$DTYPE" \
  --device_map "$DEVICE_MAP" \
  --selected_layer 29

"$PYTHON" src/validate_positions.py \
  --model_name "$MODEL_NAME" \
  --vectors_path "$PRIMARY_VECTOR" \
  --out_dir "${OUT_ROOT}/position_validation" \
  --dtype "$DTYPE" \
  --device_map "$DEVICE_MAP" \
  --selected_layer 29

"$PYTHON" src/numeric_validation.py \
  --model_name "$MODEL_NAME" \
  --vectors_path "$PRIMARY_VECTOR" \
  --out_dir "${OUT_ROOT}/numeric_validation" \
  --dtype "$DTYPE" \
  --device_map "$DEVICE_MAP" \
  --selected_layer 29

"$PYTHON" src/verbalizer_logit_lens.py \
  --model_name "$MODEL_NAME" \
  --vectors_path "$PRIMARY_VECTOR" \
  --out_dir "${OUT_ROOT}/verbalizer_lens" \
  --dtype "$DTYPE" \
  --device_map "$DEVICE_MAP" \
  --selected_layer 29

"$PYTHON" src/analyze_geometry.py \
  --vectors_path "$PRIMARY_VECTOR" \
  --out_dir "${OUT_ROOT}/geometry" \
  --layer 29

printf 'Vector pipeline complete. Primary vectors: %s\n' "$PRIMARY_VECTOR"

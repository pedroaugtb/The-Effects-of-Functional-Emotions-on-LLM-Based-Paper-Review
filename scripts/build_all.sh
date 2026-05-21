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

"$PYTHON" src/generate_datasets.py \
  --model_name "$MODEL_NAME" \
  --dtype "$DTYPE" \
  --device_map "$DEVICE_MAP" \
  --out_dir "$DATA_DIR"

bash scripts/build_vectors.sh

printf 'Full vector pipeline complete. Primary vectors: %s\n' "$PRIMARY_VECTOR"

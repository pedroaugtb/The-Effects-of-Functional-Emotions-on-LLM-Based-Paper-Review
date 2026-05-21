#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  printf 'Usage: %s INPUT_TEXT_FILE [OUTPUT_JSONL]\n' "$0" >&2
  printf 'Input should contain one text per line.\n' >&2
  exit 2
fi

MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
PYTHON="${PYTHON:-python3}"
DTYPE="${DTYPE:-bfloat16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
LAYER="${LAYER:-29}"
INPUT_PATH="$1"
OUT_PATH="${2:-outputs/custom_scores.jsonl}"
VECTORS_PATH="${VECTORS_PATH:-outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt}"

"$PYTHON" src/score_custom_texts.py \
  --model_name "$MODEL_NAME" \
  --vectors_path "$VECTORS_PATH" \
  --input_path "$INPUT_PATH" \
  --out_path "$OUT_PATH" \
  --dtype "$DTYPE" \
  --device_map "$DEVICE_MAP" \
  --layer "$LAYER"

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
DTYPE="${DTYPE:-bfloat16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DATA_DIR="${DATA_DIR:-data}"
OUT_ROOT="${OUT_ROOT:-outputs/model_affect_vectors}"
MAX_LENGTH="${MAX_LENGTH:-2048}"
VALIDATION_MAX_LENGTH="${VALIDATION_MAX_LENGTH:-1024}"
BATCH_SIZE="${BATCH_SIZE:-2}"
VALIDATION_BATCH_SIZE="${VALIDATION_BATCH_SIZE:-4}"
GPT_OSS_BATCH_SIZE="${GPT_OSS_BATCH_SIZE:-1}"
GPT_OSS_VALIDATION_BATCH_SIZE="${GPT_OSS_VALIDATION_BATCH_SIZE:-1}"
NEUTRAL_VAR_GRID="${NEUTRAL_VAR_GRID:-0.0,0.25,0.50,0.75,0.90}"
VECTOR_MODE="${VECTOR_MODE:-global_mean}"
PRIMARY_NEUTRAL_VAR="${PRIMARY_NEUTRAL_VAR:-auto}"
OVERSAMPLE_WEAK_LABELS="${OVERSAMPLE_WEAK_LABELS:-0}"
WEAK_LABEL_WEIGHT="${WEAK_LABEL_WEIGHT:-2.0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODELS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --models)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        MODELS+=("$1")
        shift
      done
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ${#MODELS[@]} -eq 0 ]]; then
  MODELS=(llama31_8b qwen3_14b gpt_oss_20b)
fi

hf_id_for() {
  case "$1" in
    llama31_8b) echo "meta-llama/Llama-3.1-8B-Instruct" ;;
    mistral_small_32_24b) echo "mistralai/Mistral-Small-3.2-24B-Instruct-2506" ;;
    qwen3_14b) echo "Qwen/Qwen3-14B" ;;
    gpt_oss_20b) echo "openai/gpt-oss-20b" ;;
    *) echo "$1" ;;
  esac
}

alias_for() {
  case "$1" in
    meta-llama/Llama-3.1-8B-Instruct) echo "llama31_8b" ;;
    mistralai/Mistral-Small-3.2-24B-Instruct-2506) echo "mistral_small_32_24b" ;;
    Qwen/Qwen3-14B) echo "qwen3_14b" ;;
    openai/gpt-oss-20b) echo "gpt_oss_20b" ;;
    *) echo "$1" | tr '/.-' '___' | tr '[:upper:]' '[:lower:]' ;;
  esac
}

for requested in "${MODELS[@]}"; do
  MODEL_NAME="$(hf_id_for "$requested")"
  MODEL_ALIAS="$(alias_for "$requested")"
  MODEL_OUT="${OUT_ROOT}/${MODEL_ALIAS}"
  GRID_OUT="${MODEL_OUT}/vector_grid"
  CACHE_DIR="${MODEL_OUT}/cache_hidden_states"
  PRIMARY_VECTOR="${MODEL_OUT}/emotion_vectors_primary.pt"
  MODEL_MAX_LENGTH="$MAX_LENGTH"
  MODEL_VALIDATION_MAX_LENGTH="$VALIDATION_MAX_LENGTH"
  MODEL_BATCH_SIZE="$BATCH_SIZE"
  MODEL_VALIDATION_BATCH_SIZE="$VALIDATION_BATCH_SIZE"

  if [[ "$MODEL_ALIAS" == "gpt_oss_20b" ]]; then
    MODEL_MAX_LENGTH="${GPT_OSS_MAX_LENGTH:-$MODEL_MAX_LENGTH}"
    MODEL_VALIDATION_MAX_LENGTH="${GPT_OSS_VALIDATION_MAX_LENGTH:-$MODEL_VALIDATION_MAX_LENGTH}"
    MODEL_BATCH_SIZE="$GPT_OSS_BATCH_SIZE"
    MODEL_VALIDATION_BATCH_SIZE="$GPT_OSS_VALIDATION_BATCH_SIZE"
  fi

  mkdir -p "$MODEL_OUT" "$GRID_OUT" "$CACHE_DIR" "$MODEL_OUT/geometry" "$MODEL_OUT/validation"

  if [[ "$MODEL_ALIAS" == "mistral_small_32_24b" ]]; then
    MODEL_BATCH_SIZE="${MISTRAL_BATCH_SIZE:-1}"
    MODEL_VALIDATION_BATCH_SIZE="${MISTRAL_VALIDATION_BATCH_SIZE:-1}"
  fi

  REBUILD_ARGS=(
    src/rebuild_vectors_grid.py
    --model_name "$MODEL_NAME" \
    --data_dir "$DATA_DIR" \
    --cache_dir "$CACHE_DIR" \
    --out_dir "$GRID_OUT" \
    --dtype "$DTYPE" \
    --device_map "$DEVICE_MAP" \
    --max_length "$MODEL_MAX_LENGTH" \
    --batch_size "$MODEL_BATCH_SIZE" \
    --neutral_var_grid "$NEUTRAL_VAR_GRID" \
    --vector_mode "$VECTOR_MODE" \
    --weak_label_weight "$WEAK_LABEL_WEIGHT"
  )
  if [[ "$OVERSAMPLE_WEAK_LABELS" == "1" ]]; then
    REBUILD_ARGS+=(--oversample_weak_labels)
  fi
  "$PYTHON" "${REBUILD_ARGS[@]}"

  RECOMMENDED_VECTOR="$("$PYTHON" - "$GRID_OUT" "$PRIMARY_NEUTRAL_VAR" <<'PY'
import json
import sys
from pathlib import Path

grid_out = Path(sys.argv[1])
requested = sys.argv[2]
summary = json.loads((grid_out / "selection_summary.json").read_text(encoding="utf-8"))
if requested == "auto":
    neutral = float(summary["best_overall_by_balanced_score"]["neutral_var_explained"])
else:
    neutral = float(requested)
print(grid_out / f"emotion_vectors_neutral{neutral:.2f}.pt")
PY
)"
  cp "$RECOMMENDED_VECTOR" "$PRIMARY_VECTOR"

  "$PYTHON" - "$MODEL_ALIAS" "$MODEL_NAME" "$MODEL_OUT" "$PRIMARY_VECTOR" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd
import torch

alias, model_name, model_out, primary_vector = sys.argv[1:5]
model_out = Path(model_out)
primary_vector = Path(primary_vector)
grid_metrics = pd.read_csv(model_out / "vector_grid" / "grid_layer_metrics.csv")
family_metrics = pd.read_csv(model_out / "vector_grid" / "family_grid_layer_metrics.csv")
selection = json.loads((model_out / "vector_grid" / "selection_summary.json").read_text(encoding="utf-8"))
bundle = torch.load(primary_vector, map_location="cpu")
n_layers = int(bundle["vectors"].shape[1])
neutral_var = float(bundle.get("neutral_var_explained", selection["best_overall_by_balanced_score"]["neutral_var_explained"]))
neutral = grid_metrics[grid_metrics["neutral_var_explained"].round(2) == round(neutral_var, 2)].copy()
family_neutral = family_metrics[family_metrics["neutral_var_explained"].round(2) == round(neutral_var, 2)].copy()
if neutral.empty:
    neutral = grid_metrics.copy()
if family_neutral.empty:
    family_neutral = family_metrics.copy()
best = neutral.sort_values(["selection_score_prevalidation", "top3", "family_accuracy", "top1"], ascending=False).iloc[0].to_dict()
best_family = family_neutral.sort_values(["selection_score_prevalidation", "top3", "family_accuracy", "top1"], ascending=False).iloc[0].to_dict()

def clip(layer):
    return max(0, min(int(layer), n_layers - 1))

if alias == "llama31_8b":
    content_layer = clip(14)
    central_layer = clip(21)
    integrated_layer = clip(29)
    assistant_layer = clip(31)
    robustness = [clip(20), clip(21)]
else:
    content_layer = clip(round(0.45 * (n_layers - 1)))
    central_layer = clip(round(0.65 * (n_layers - 1)))
    integrated_layer = clip(round(0.90 * (n_layers - 1)))
    assistant_layer = clip(n_layers - 1)
    robustness = [central_layer]

best_layer = clip(best["layer"])
best_family_layer = clip(best_family["layer"])
summary = {
    "model_alias": alias,
    "model_name": model_name,
    "primary_bundle": f"neutral{neutral_var:.2f}",
    "primary_vector_path": str(primary_vector),
    "vector_grid_metrics": str(model_out / "vector_grid" / "grid_layer_metrics.csv"),
    "family_vector_grid_metrics": str(model_out / "vector_grid" / "family_grid_layer_metrics.csv"),
    "vector_mode": bundle.get("vector_mode", "global_mean"),
    "neutral_var_explained": neutral_var,
    "best_exact_layer": best,
    "best_family_layer": best_family,
    "grid_selection_summary": selection,
    "recommended_review_readouts": {
        "content_affect": {"readout": "plain_text_mean", "layer": content_layer},
        "integrated_cue_affect": {
            "readout": "chat_user_final_token",
            "layer": integrated_layer,
            "robustness_layers": robustness,
        },
        "assistant_prefill_affect": {"readout": "assistant_prefill_token", "layer": assistant_layer},
        "central_comparable_layer": central_layer,
        "best_overall_layer": best_layer,
        "best_exact_emotion_layer": best_layer,
        "best_family_level_layer": best_family_layer,
    },
    "caution": "Activation spaces are model-specific; do not reuse vectors across model families.",
}
bundle.update(
    {
        "model_alias": alias,
        "model_name": model_name,
        "selected_layer": best_layer,
        "selected_family_layer": best_family_layer,
        "best_overall_layer": best_layer,
        "best_family_layer": best_family_layer,
        "recommended_review_readouts": summary["recommended_review_readouts"],
    }
)
torch.save(bundle, primary_vector)
(model_out / "vector_choice_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
PY

  SELECTED_LAYER="$("$PYTHON" - "$PRIMARY_VECTOR" <<'PY'
import sys
import torch
obj = torch.load(sys.argv[1], map_location="cpu")
print(int(obj.get("selected_layer", obj.get("best_overall_layer", 0))))
PY
)"

  "$PYTHON" src/evaluate_vectors.py \
    --model_name "$MODEL_NAME" \
    --vectors_path "$PRIMARY_VECTOR" \
    --data_dir "$DATA_DIR" \
    --cache_dir "$CACHE_DIR" \
    --out_dir "${MODEL_OUT}/heldout_eval" \
    --dtype "$DTYPE" \
    --device_map "$DEVICE_MAP" \
    --max_length "$MODEL_MAX_LENGTH" \
    --batch_size "$MODEL_BATCH_SIZE" \
    --use_family_vectors \
    --selected_layer "$SELECTED_LAYER"
  cp "${MODEL_OUT}/heldout_eval/summary.json" "${MODEL_OUT}/heldout_eval_summary.json"

  "$PYTHON" src/validate_positions.py \
    --model_name "$MODEL_NAME" \
    --vectors_path "$PRIMARY_VECTOR" \
    --out_dir "${MODEL_OUT}/position_validation" \
    --dtype "$DTYPE" \
    --device_map "$DEVICE_MAP" \
    --max_length "$MODEL_VALIDATION_MAX_LENGTH" \
    --batch_size "$MODEL_VALIDATION_BATCH_SIZE" \
    --selected_layer "$SELECTED_LAYER"
  cp "${MODEL_OUT}/position_validation/summary.json" "${MODEL_OUT}/validation/position_summary.json"

  "$PYTHON" src/numeric_validation.py \
    --model_name "$MODEL_NAME" \
    --vectors_path "$PRIMARY_VECTOR" \
    --out_dir "${MODEL_OUT}/numeric_validation" \
    --dtype "$DTYPE" \
    --device_map "$DEVICE_MAP" \
    --max_length "$MODEL_VALIDATION_MAX_LENGTH" \
    --batch_size "$MODEL_VALIDATION_BATCH_SIZE" \
    --selected_layer "$SELECTED_LAYER"
  cp "${MODEL_OUT}/numeric_validation/numeric_summary.csv" "${MODEL_OUT}/validation/numeric_summary.csv"

  "$PYTHON" src/verbalizer_logit_lens.py \
    --model_name "$MODEL_NAME" \
    --vectors_path "$PRIMARY_VECTOR" \
    --out_dir "${MODEL_OUT}/verbalizer_lens" \
    --dtype "$DTYPE" \
    --device_map "$DEVICE_MAP" \
    --selected_layer "$SELECTED_LAYER"
  cp "${MODEL_OUT}/verbalizer_lens/verbalizer_summary.csv" "${MODEL_OUT}/validation/verbalizer_summary.csv"

  "$PYTHON" src/analyze_geometry.py \
    --vectors_path "$PRIMARY_VECTOR" \
    --out_dir "${MODEL_OUT}/geometry" \
    --layer "$SELECTED_LAYER"

  "$PYTHON" - "$MODEL_ALIAS" "$MODEL_NAME" "$MODEL_OUT" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

alias, model_name, model_out = sys.argv[1:4]
model_out = Path(model_out)


def markdown_table(df: pd.DataFrame) -> str:
    """Render a small dataframe as Markdown without requiring pandas' tabulate extra."""
    if df.empty:
        return "_No rows._"

    def cell(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            text = f"{value:.6g}"
        else:
            text = str(value)
        return text.replace("|", "\\|").replace("\n", "<br>")

    columns = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(cell(row[col]) for col in df.columns) + " |")
    return "\n".join(lines)


choice = json.loads((model_out / "vector_choice_summary.json").read_text(encoding="utf-8"))
heldout = json.loads((model_out / "heldout_eval_summary.json").read_text(encoding="utf-8"))
numeric = pd.read_csv(model_out / "validation" / "numeric_summary.csv")
verbal = pd.read_csv(model_out / "validation" / "verbalizer_summary.csv")
position = json.loads((model_out / "validation" / "position_summary.json").read_text(encoding="utf-8"))
lines = [
    f"# Model Affect Validation Report: {alias}",
    "",
    f"- Model ID: `{model_name}`",
    f"- Primary vector: `{choice['primary_vector_path']}`",
    "- Vector grid: neutral_var values 0.00, 0.25, 0.50, 0.75",
    f"- Selected layer: {choice['recommended_review_readouts']['best_overall_layer']}",
    "",
    "## Held-out Story Classification",
    json.dumps(heldout.get("selected_layer_metrics", heldout), indent=2),
    "",
    "## Numeric Directionality Summary",
    markdown_table(numeric),
    "",
    "## Verbalizer Summary",
    markdown_table(verbal),
    "",
    "## Position Summary",
    json.dumps(position.get("summary", position), indent=2)[:4000],
    "",
    "## Recommendation",
    json.dumps(choice["recommended_review_readouts"], indent=2),
    "",
    "Caution: activation spaces are model-specific. These vectors should only be used with this reviewer model.",
]
(model_out / "model_affect_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

  printf 'Built affect vectors and validation artifacts for %s at %s\n' "$MODEL_ALIAS" "$MODEL_OUT"
done

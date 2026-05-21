from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from emotion_setup import EMOTION_SUBSET
from io_utils import read_jsonl, write_json
from model_utils import load_hf_model, pooled_hidden_states_for_texts
from eval_utils import (
    FAMILY_ORDER,
    anthropic_style_layer,
    central_band_layers,
    cosine_score,
    family_of,
    layer_metrics_from_scores,
    per_example_predictions,
    save_confusion,
    selected_layer_from_bundle,
    to_float_cpu,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--vectors_path", type=str, default="outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--out_dir", type=str, default="outputs/emotion_eval")
    p.add_argument("--cache_dir", type=str, default="outputs/cache_hidden_states")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--start_token", type=int, default=50)
    p.add_argument("--selected_layer", type=int, default=-1)
    p.add_argument("--use_family_vectors", action="store_true", help="Also evaluate family vectors saved in the bundle.")
    return p.parse_args()


def recall_tables(pred_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    per_emotion = (
        pred_df.groupby("target")
        .agg(
            n=("target", "size"),
            top1_recall=("target_rank", lambda s: float((s == 1).mean())),
            top3_recall=("target_rank", lambda s: float((s <= 3).mean())),
            top5_recall=("target_rank", lambda s: float((s <= 5).mean())),
            median_rank=("target_rank", "median"),
        )
        .reset_index()
    )
    family_df = pred_df.assign(family_hit=pred_df["target_cluster"] == pred_df["top1_cluster"])
    per_family = (
        family_df.groupby("target_cluster")
        .agg(
            n=("target_cluster", "size"),
            family_recall=("family_hit", "mean"),
            median_rank=("target_rank", "median"),
        )
        .reset_index()
        .rename(columns={"target_cluster": "family"})
    )
    pred_counts = pred_df["top1"].value_counts().rename_axis("prediction").reset_index(name="n")
    pred_counts["fraction"] = pred_counts["n"] / max(1, len(pred_df))
    pred_counts["collapsed_at_0.35"] = pred_counts["fraction"] >= 0.35
    return per_emotion, per_family, pred_counts


def evaluate_vector_set(
    pooled_val: torch.Tensor,
    vectors: torch.Tensor,
    class_order: list[str],
    val_labels: list[str],
    val_rows: list[dict],
    out_dir: Path,
    prefix: str,
    selected_layer: int,
    anth_layer: int,
    band: list[int],
) -> dict:
    scores = cosine_score(pooled_val, vectors)
    metrics = layer_metrics_from_scores(scores, val_labels, class_order, prefix=f"{prefix}_heldout_stories")
    metrics.to_csv(out_dir / f"{prefix}_layer_sweep_metrics.csv", index=False)

    summary_layers = [("selected", selected_layer), ("anthropic_style", anth_layer)]
    for name, layer in summary_layers:
        pred_df = per_example_predictions(
            scores,
            val_labels,
            class_order,
            layer=layer,
            extra=[{"topic": r.get("topic", ""), "text": r.get("text", "")[:500]} for r in val_rows],
        )
        pred_df.to_csv(out_dir / f"{prefix}_{name}_layer{layer}_predictions.csv", index=False)
        save_confusion(pred_df, out_dir, f"{prefix}_{name}_layer{layer}")
        per_emotion, per_family, pred_counts = recall_tables(pred_df)
        per_emotion.to_csv(out_dir / f"{prefix}_{name}_layer{layer}_per_emotion_recall.csv", index=False)
        per_family.to_csv(out_dir / f"{prefix}_{name}_layer{layer}_per_family_recall.csv", index=False)
        pred_counts.to_csv(out_dir / f"{prefix}_{name}_layer{layer}_prediction_distribution.csv", index=False)

    best = metrics.sort_values(["selection_score_prevalidation" if "selection_score_prevalidation" in metrics else "top3", "family_accuracy", "top1"], ascending=False).iloc[0].to_dict()
    best_top3 = metrics.sort_values(["top3", "family_accuracy", "top1"], ascending=False).iloc[0].to_dict()
    best_band = metrics[metrics["layer"].isin(band)].sort_values(["top3", "family_accuracy", "top1"], ascending=False).iloc[0].to_dict()
    selected_row = metrics[metrics["layer"] == selected_layer].iloc[0].to_dict()
    anth_row = metrics[metrics["layer"] == anth_layer].iloc[0].to_dict()
    return {
        "selected_layer_metrics": selected_row,
        "anthropic_style_layer_metrics": anth_row,
        "best_by_balanced_available_score": best,
        "best_overall_by_top3_family_top1": best_top3,
        "best_central_band_by_top3_family_top1": best_band,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.vectors_path, map_location="cpu")
    vectors = to_float_cpu(bundle["vectors"])
    class_order = bundle.get("class_order", EMOTION_SUBSET)
    selected_layer = args.selected_layer if args.selected_layer >= 0 else selected_layer_from_bundle(bundle, vectors.shape[1])

    val_rows = read_jsonl(Path(args.data_dir) / "affect_validation.jsonl")
    val_texts = [r["text"] for r in val_rows]
    val_labels = [r["label"] for r in val_rows]

    cache_path = Path(args.cache_dir) / "affect_validation.pt"
    if cache_path.exists():
        pooled_val = to_float_cpu(torch.load(cache_path, map_location="cpu"))
    else:
        loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)
        pooled_val = pooled_hidden_states_for_texts(
            loaded,
            val_texts,
            max_length=args.max_length,
            batch_size=args.batch_size,
            start_token=args.start_token,
        )
        pooled_val = to_float_cpu(pooled_val)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pooled_val, cache_path)

    n_layers = int(vectors.shape[1])
    anth_layer = anthropic_style_layer(n_layers)
    band = central_band_layers(n_layers)
    exact_summary = evaluate_vector_set(
        pooled_val, vectors, class_order, val_labels, val_rows, out_dir, "exact", selected_layer, anth_layer, band
    )
    # Keep legacy filenames for downstream scripts.
    (out_dir / "exact_layer_sweep_metrics.csv").replace(out_dir / "layer_sweep_metrics.csv")
    for path in out_dir.glob("exact_selected_layer*"):
        path.rename(out_dir / path.name.replace("exact_selected_", "selected_"))
    for path in out_dir.glob("exact_anthropic_style_layer*"):
        path.rename(out_dir / path.name.replace("exact_anthropic_style_", "anthropic_style_"))

    family_summary = None
    if args.use_family_vectors or "family_vectors" in bundle:
        family_vectors = to_float_cpu(bundle.get("family_vectors", torch.empty(0)))
        if family_vectors.numel() > 0:
            family_order = list(bundle.get("family_order", FAMILY_ORDER))
            family_summary = evaluate_vector_set(
                pooled_val,
                family_vectors,
                family_order,
                val_labels,
                val_rows,
                out_dir,
                "family",
                selected_layer,
                anth_layer,
                band,
            )

    write_json(out_dir / "summary.json", {
        "selected_layer_from_bundle": selected_layer,
        "anthropic_style_layer": anth_layer,
        "central_band_layers": band,
        "selected_layer_metrics": exact_summary["selected_layer_metrics"],
        "anthropic_style_layer_metrics": exact_summary["anthropic_style_layer_metrics"],
        "best_overall_by_top3_cluster_top1": exact_summary["best_overall_by_top3_family_top1"],
        "best_central_band_by_top3_cluster_top1": exact_summary["best_central_band_by_top3_family_top1"],
        "exact": exact_summary,
        "family": family_summary,
        "interpretation": {
            "top1": "Strict exact emotion classification. This is harsh for semantically adjacent emotions.",
            "top3": "Recommended robustness metric because nearby concepts cluster strongly.",
            "top5": "Useful robustness metric for exact-emotion neighborhoods.",
            "family_accuracy": "Primary scientific metric for downstream bias analyses because Phase II prioritizes affective families.",
            "macro_family_recall": "Collapse-resistant family metric; each family contributes equally.",
            "anthropic_style_layer": "Two-thirds depth, used as the Anthropic-comparable layer.",
        },
    })
    print(f"Saved vector evaluation to {out_dir}")


if __name__ == "__main__":
    main()

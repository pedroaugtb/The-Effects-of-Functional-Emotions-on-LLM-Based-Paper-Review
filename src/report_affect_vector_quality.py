from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from eval_utils import EMOTION_CLUSTERS
from io_utils import read_jsonl


MODELS = ["llama31_8b", "qwen3_14b", "gpt_oss_20b"]
REQUIRED_FILES = [
    "vector_choice_summary.json",
    "vector_grid/grid_layer_metrics.csv",
    "vector_grid/family_grid_layer_metrics.csv",
    "heldout_eval_summary.json",
    "heldout_eval/layer_sweep_metrics.csv",
    "validation/numeric_summary.csv",
    "validation/verbalizer_summary.csv",
    "validation/position_summary.json",
    "geometry/geometry_summary.json",
    "geometry/cosine_similarity.csv",
]


def primary_vector_path(model_dir: Path) -> Path:
    primary = model_dir / "emotion_vectors_primary.pt"
    if primary.exists():
        return primary
    return model_dir / "emotion_vectors_primary_neutral0.75.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/model_affect_vectors"))
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--out_path", type=Path, default=Path("outputs/model_affect_vectors/affect_vector_quality_report.md"))
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except TypeError:
        pass
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.{digits}f}"
    return str(x)


def markdown_table(df: pd.DataFrame, digits: int = 3) -> str:
    if df.empty:
        return "_No rows._"
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [fmt(row[c], digits).replace("|", "\\|").replace("\n", "<br>") for c in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def artifact_table(root: Path) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        model_dir = root / model
        missing = [rel for rel in REQUIRED_FILES if not (model_dir / rel).exists()]
        if not primary_vector_path(model_dir).exists():
            missing.append("emotion_vectors_primary.pt or emotion_vectors_primary_neutral0.75.pt")
        rows.append(
            {
                "model": model,
                "complete": len(missing) == 0,
                "missing_files": ", ".join(missing) if missing else "",
            }
        )
    return pd.DataFrame(rows)


def validation_counts(data_dir: Path) -> tuple[int, dict[str, int], dict[str, int]]:
    rows = read_jsonl(data_dir / "affect_validation.jsonl")
    label_counts = Counter(str(row["label"]) for row in rows)
    cluster_counts = Counter(EMOTION_CLUSTERS.get(label, label) for label in label_counts for _ in range(label_counts[label]))
    return len(rows), dict(label_counts), dict(cluster_counts)


def vector_bundle_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    bundle = torch.load(path, map_location="cpu")
    vectors = bundle["vectors"].detach().to(dtype=torch.float32, device="cpu")
    norms = vectors.norm(dim=-1)
    return {
        "shape": tuple(int(x) for x in vectors.shape),
        "selected_layer": int(bundle.get("selected_layer", bundle.get("best_overall_layer", -1))),
        "class_order_n": len(bundle.get("class_order", [])),
        "norm_min": float(norms.min().item()),
        "norm_median": float(norms.median().item()),
        "norm_max": float(norms.max().item()),
        "finite": bool(torch.isfinite(vectors).all().item()),
    }


def best_grid_summary(grid: pd.DataFrame) -> dict[str, Any]:
    if grid.empty:
        return {}
    out = {}
    sort_cols = ["top3", "cluster_accuracy", "top1"]
    best = grid.sort_values(sort_cols, ascending=False).iloc[0]
    out["best_any"] = best.to_dict()
    for neutral in sorted(grid["neutral_var_explained"].dropna().unique()):
        sub = grid[grid["neutral_var_explained"] == neutral]
        row = sub.sort_values(sort_cols, ascending=False).iloc[0]
        out[f"best_neutral_{neutral:.2f}"] = row.to_dict()
    return out


def selected_prediction_path(model_dir: Path, selected_layer: int) -> Path:
    path = model_dir / "heldout_eval" / f"selected_layer{selected_layer}_predictions.csv"
    if path.exists():
        return path
    candidates = sorted((model_dir / "heldout_eval").glob("selected_layer*_predictions.csv"))
    return candidates[0] if candidates else path


def per_model_summary(root: Path) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    rows = []
    details: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        model_dir = root / model
        choice = read_json(model_dir / "vector_choice_summary.json")
        heldout = read_json(model_dir / "heldout_eval_summary.json")
        geometry = read_json(model_dir / "geometry" / "geometry_summary.json")
        numeric = read_csv(model_dir / "validation" / "numeric_summary.csv")
        verbal = read_csv(model_dir / "validation" / "verbalizer_summary.csv")
        grid = read_csv(model_dir / "vector_grid" / "grid_layer_metrics.csv")
        bundle = vector_bundle_summary(primary_vector_path(model_dir))

        selected = heldout.get("selected_layer_metrics", {})
        anthropic = heldout.get("anthropic_style_layer_metrics", {})
        best_central = heldout.get("best_central_band_by_top3_cluster_top1", {})
        position = read_json(model_dir / "validation" / "position_summary.json").get("summary", [])
        pos_best = {
            item.get("readout", ""): item.get("best", {})
            for item in position
            if isinstance(item, dict)
        }
        pos_selected = {
            item.get("readout", ""): item.get("selected_layer", {})
            for item in position
            if isinstance(item, dict)
        }

        selected_layer = int(selected.get("layer", bundle.get("selected_layer", -1)))
        pred = read_csv(selected_prediction_path(model_dir, selected_layer))
        rank_by_target = pd.DataFrame()
        pred_dist = pd.DataFrame()
        cluster_recall = pd.DataFrame()
        if not pred.empty:
            rank_by_target = (
                pred.groupby("target")
                .agg(
                    n=("target", "size"),
                    top1=("target_rank", lambda s: float((s == 1).mean())),
                    top3=("target_rank", lambda s: float((s <= 3).mean())),
                    median_rank=("target_rank", "median"),
                )
                .reset_index()
                .sort_values(["top3", "top1", "target"], ascending=[True, True, True])
            )
            pred_dist = (
                pred["top1"]
                .value_counts()
                .rename_axis("predicted_emotion")
                .reset_index(name="n")
                .assign(frac=lambda df: df["n"] / len(pred))
            )
            cluster_recall = (
                pred.assign(cluster_hit=pred["target_cluster"] == pred["top1_cluster"])
                .groupby("target_cluster")
                .agg(n=("target_cluster", "size"), cluster_recall=("cluster_hit", "mean"))
                .reset_index()
                .sort_values(["cluster_recall", "target_cluster"], ascending=[True, True])
            )

        numeric_mean = float(numeric["fraction_expected_direction_passed"].mean()) if "fraction_expected_direction_passed" in numeric else np.nan
        numeric_min = float(numeric["fraction_expected_direction_passed"].min()) if "fraction_expected_direction_passed" in numeric else np.nan
        verbal_top5 = float(verbal["target_in_top5"].mean()) if "target_in_top5" in verbal else np.nan
        verbal_top10 = float(verbal["target_in_top10"].mean()) if "target_in_top10" in verbal else np.nan
        pca2 = float(sum(geometry.get("explained_variance_ratio", [])[:2])) if geometry else np.nan

        grid_summary = best_grid_summary(grid)
        best_any = grid_summary.get("best_any", {})
        best_neutral075 = grid_summary.get("best_neutral_0.75", {})

        rows.append(
            {
                "model": model,
                "vector_shape": "x".join(str(x) for x in bundle.get("shape", ())),
                "selected_layer": selected_layer,
                "top1": selected.get("top1", np.nan),
                "top3": selected.get("top3", np.nan),
                "mrr": selected.get("mrr", np.nan),
                "median_rank": selected.get("median_target_rank", np.nan),
                "cluster_acc": selected.get("cluster_accuracy", np.nan),
                "central_top3": best_central.get("top3", np.nan),
                "anthropic_top3": anthropic.get("top3", np.nan),
                "numeric_mean": numeric_mean,
                "numeric_min": numeric_min,
                "verbal_top5": verbal_top5,
                "verbal_top10": verbal_top10,
                "pca2_var": pca2,
                "best_any_neutral": best_any.get("neutral_var_explained", np.nan),
                "best_any_layer": best_any.get("layer", np.nan),
                "best_any_top3": best_any.get("top3", np.nan),
                "neutral075_top3": best_neutral075.get("top3", np.nan),
                "finite_vectors": bundle.get("finite", False),
                "norm_min": bundle.get("norm_min", np.nan),
                "norm_max": bundle.get("norm_max", np.nan),
            }
        )
        details[model] = {
            "choice": choice,
            "heldout": heldout,
            "geometry": geometry,
            "numeric": numeric,
            "verbal": verbal,
            "grid_summary": grid_summary,
            "bundle": bundle,
            "rank_by_target": rank_by_target,
            "pred_dist": pred_dist,
            "cluster_recall": cluster_recall,
            "position_best": pos_best,
            "position_selected": pos_selected,
        }
    return pd.DataFrame(rows), details


def status_for(row: pd.Series) -> tuple[str, str]:
    complete = bool(row.get("finite_vectors")) and row.get("vector_shape", "").startswith("15x")
    coherent = (
        row["top3"] >= 0.40
        and row["cluster_acc"] >= 0.40
        and row["numeric_mean"] >= 0.65
        and row["verbal_top5"] >= 0.90
        and row["pca2_var"] >= 0.50
    )
    strong = row["top3"] >= 0.50 and row["cluster_acc"] >= 0.48 and row["numeric_mean"] >= 0.70
    if complete and strong:
        return "sufficient", "Good enough for downstream affect-family analyses; exact labels remain noisy."
    if complete and coherent:
        return "usable_with_caution", "Coherent above chance, but weaker margins require sensitivity analyses."
    if complete:
        return "borderline", "Artifacts exist, but validation is too weak for stand-alone exact-emotion claims."
    return "incomplete", "Required artifacts or finite vectors are missing."


def main() -> None:
    args = parse_args()
    args.out_path.parent.mkdir(parents=True, exist_ok=True)

    artifacts = artifact_table(args.root)
    n_val, label_counts, cluster_counts = validation_counts(args.data_dir)
    summary, details = per_model_summary(args.root)
    summary[["status", "status_reason"]] = summary.apply(lambda row: pd.Series(status_for(row)), axis=1)

    chance_top1 = 1 / 15
    chance_top3 = 3 / 15
    cluster_probs = np.array(list(cluster_counts.values()), dtype=float) / max(sum(cluster_counts.values()), 1)
    chance_cluster_majority = float(cluster_probs.max()) if len(cluster_probs) else np.nan

    lines = [
        "# Affect Vector Quality Report",
        "",
        "## Scope",
        "",
        f"- Vector root: `{args.root}`",
        f"- Validation set size: {n_val} held-out affect stories.",
        f"- Emotion labels: 15 exact emotions grouped into {len(cluster_counts)} affective clusters.",
        f"- Chance reference: exact top-1 ~= {chance_top1:.3f}; exact top-3 ~= {chance_top3:.3f}; majority-cluster baseline ~= {chance_cluster_majority:.3f}.",
        "",
        "## Artifact Completeness",
        "",
        markdown_table(artifacts),
        "",
        "## Cross-Model Summary",
        "",
        markdown_table(
            summary[
                [
                    "model",
                    "status",
                    "vector_shape",
                    "selected_layer",
                    "top1",
                    "top3",
                    "cluster_acc",
                    "mrr",
                    "median_rank",
                    "numeric_mean",
                    "numeric_min",
                    "verbal_top5",
                    "verbal_top10",
                    "pca2_var",
                    "best_any_neutral",
                    "best_any_top3",
                ]
            ]
        ),
        "",
        "## Scientific Judgment",
        "",
    ]

    for _, row in summary.iterrows():
        model = str(row["model"])
        lines.extend(
            [
                f"### {model}",
                "",
                f"- Status: **{row['status']}**. {row['status_reason']}",
                f"- Held-out exact retrieval: top-1={row['top1']:.3f}, top-3={row['top3']:.3f}, MRR={row['mrr']:.3f}, median target rank={row['median_rank']:.1f}.",
                f"- Affective-family retrieval: cluster accuracy={row['cluster_acc']:.3f}.",
                f"- Directionality: mean numeric pass={row['numeric_mean']:.3f}, weakest readout/layer pass={row['numeric_min']:.3f}.",
                f"- Verbalizer lens: target emotion family in top-5={row['verbal_top5']:.3f}, top-10={row['verbal_top10']:.3f}.",
                f"- Geometry: first two PCs explain {row['pca2_var']:.3f} of selected-layer vector variance.",
            ]
        )

        d = details[model]
        weak_emotions = d["rank_by_target"].head(5)
        dominant_predictions = d["pred_dist"].head(5)
        weak_clusters = d["cluster_recall"].head(5)
        lines.extend(
            [
                "",
                "Weakest exact-emotion recalls at the selected layer:",
                "",
                markdown_table(weak_emotions[["target", "n", "top1", "top3", "median_rank"]] if not weak_emotions.empty else weak_emotions),
                "",
                "Most frequent top-1 predictions at the selected layer:",
                "",
                markdown_table(dominant_predictions if not dominant_predictions.empty else dominant_predictions),
                "",
                "Cluster recall by target cluster, worst first:",
                "",
                markdown_table(weak_clusters if not weak_clusters.empty else weak_clusters),
                "",
                "Position/readout validation best layers:",
                "",
            ]
        )
        pos_rows = []
        for readout, metrics in d["position_best"].items():
            selected_metrics = d["position_selected"].get(readout, {})
            pos_rows.append(
                {
                    "readout": readout,
                    "best_layer": metrics.get("layer", np.nan),
                    "best_top3": metrics.get("top3", np.nan),
                    "best_cluster": metrics.get("cluster_accuracy", np.nan),
                    "selected_top3": selected_metrics.get("top3", np.nan),
                    "selected_cluster": selected_metrics.get("cluster_accuracy", np.nan),
                }
            )
        lines.extend([markdown_table(pd.DataFrame(pos_rows)), ""])

    lines.extend(
        [
            "## Interpretation Across Models",
            "",
            "- The vector spaces are coherent in the sense that all models are above exact-label chance, all have finite normalized vector bundles, all show high verbalizer alignment, and all produce interpretable low-dimensional geometry.",
            "- The vectors are not equally strong. Llama-3.1-8B is the most reliable package: it has the best held-out top-3 and cluster accuracy, good numeric directionality, and plausible readout-layer behavior.",
            "- GPT-OSS-20B is usable for downstream affect-family scoring, especially at the selected layer, but it has weaker position/readout transfer for chat-final and assistant-prefill readouts. Treat exact emotion identities as noisy.",
            "- Qwen3-14B is the weakest for held-out affect retrieval. It remains above chance and has strong verbalizer/numeric checks, but its selected-layer predictions collapse heavily toward threat/anxiety-like labels. Use it as a sensitivity model, not as the primary affect-vector evidence.",
            "- Across all three models, exact top-1 classification should not be reported as the main validation target. The more defensible target is top-3 recovery plus cluster/family accuracy, with numeric directionality as an external sanity check.",
            "",
            "## Recommendation",
            "",
            "Use the vectors for exploratory and downstream reviewer-bias analyses, but frame them as **model-specific affect-family probes**, not as high-precision exact emotion classifiers. For the main paper/report, use Llama as the primary affect-vector model and present Qwen/GPT-OSS as cross-model sensitivity analyses. Require conclusions to hold directionally across at least two models or across affective clusters rather than relying on a single exact emotion label.",
            "",
            "## Files Consulted",
            "",
            "- `vector_grid/grid_layer_metrics.csv`",
            "- `heldout_eval_summary.json` and selected-layer prediction/confusion files",
            "- `validation/numeric_summary.csv`",
            "- `validation/verbalizer_summary.csv`",
            "- `validation/position_summary.json`",
            "- `geometry/geometry_summary.json` and `geometry/cosine_similarity.csv`",
            "- `emotion_vectors_primary_neutral0.75.pt`",
            "",
        ]
    )

    args.out_path.write_text("\n".join(lines), encoding="utf-8")
    summary.to_csv(args.out_path.with_suffix(".summary.csv"), index=False)
    print(f"Wrote {args.out_path}")
    print(f"Wrote {args.out_path.with_suffix('.summary.csv')}")


if __name__ == "__main__":
    main()

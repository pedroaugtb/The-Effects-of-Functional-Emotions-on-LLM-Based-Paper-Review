from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from emotion_setup import EMOTION_SUBSET
from io_utils import read_jsonl, write_json
from model_utils import load_hf_model, pooled_hidden_states_for_texts
from eval_utils import (
    FAMILY_ORDER,
    WEAK_EMOTIONS,
    anthropic_style_layer,
    central_band_layers,
    cosine_score,
    family_of,
    layer_metrics_from_scores,
    to_float_cpu,
)


VECTOR_MODES = ["global_mean", "pairwise_cluster_contrast", "family_mean", "one_vs_rest"]

CONTRASTS = {
    "skeptical": ["suspicious", "threat_tension", "calm"],
    "suspicious": ["skeptical", "threat_tension", "hostile"],
    "nervous": ["anxious", "afraid"],
    "contemptuous": ["angry", "hostile", "disgusted"],
    "empathetic": ["calm", "positive_approval"],
    "surprised": ["threat_tension", "anxious"],
}

FAMILY_CONTRASTS = {
    "epistemic_doubt": ["threat_tension", "aversive_hostility", "calm_regulation"],
    "threat_tension": ["epistemic_doubt", "calm_regulation"],
    "aversive_hostility": ["threat_tension", "epistemic_doubt"],
    "affiliative_warmth": ["calm_regulation", "positive_approval"],
    "surprise_expectation_violation": ["threat_tension"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--out_dir", type=str, default="outputs/vector_grid")
    p.add_argument("--cache_dir", type=str, default="outputs/cache_hidden_states")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--start_token", type=int, default=50)
    p.add_argument("--neutral_var_grid", type=str, default="0.0,0.25,0.50,0.75,0.90")
    p.add_argument("--vector_mode", choices=VECTOR_MODES, default="global_mean")
    p.add_argument("--weak_examples_path", type=str, default="", help="Optional JSONL with extra general affect examples for weak labels.")
    p.add_argument("--oversample_weak_labels", action="store_true")
    p.add_argument("--weak_label_weight", type=float, default=2.0)
    p.add_argument("--force_recompute", action="store_true")
    return p.parse_args()


def load_or_compute_pooled(name: str, texts: list[str], args, loaded=None) -> torch.Tensor:
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}.pt"
    legacy_candidates = [
        cache_dir / f"pooled_{name}.pt",
        cache_dir / f"{name}_pooled.pt",
        cache_dir / f"{name}_hidden_states.pt",
    ]
    if (not args.force_recompute) and path.exists():
        x = to_float_cpu(torch.load(path, map_location="cpu"))
        if x.shape[0] == len(texts):
            return x
    for cand in legacy_candidates:
        if (not args.force_recompute) and cand.exists():
            x = to_float_cpu(torch.load(cand, map_location="cpu"))
            if x.shape[0] == len(texts):
                torch.save(x, path)
                return x
    if loaded is None:
        loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)
    x = pooled_hidden_states_for_texts(
        loaded,
        texts,
        max_length=args.max_length,
        batch_size=args.batch_size,
        start_token=args.start_token,
    )
    x = to_float_cpu(x)
    torch.save(x, path)
    return x


def fit_neutral_projectors(neutral_pooled: torch.Tensor, target_var: float):
    if target_var <= 0:
        return [np.zeros((0, neutral_pooled.shape[-1]), dtype=np.float32) for _ in range(neutral_pooled.shape[1])], [0] * neutral_pooled.shape[1]
    comps = []
    n_components_each = []
    for layer in range(neutral_pooled.shape[1]):
        X = neutral_pooled[:, layer, :].float().cpu().numpy()
        pca = PCA(svd_solver="full")
        pca.fit(X)
        cum = np.cumsum(pca.explained_variance_ratio_)
        k = int(np.searchsorted(cum, target_var) + 1)
        comps.append(pca.components_[:k].astype(np.float32).copy())
        n_components_each.append(k)
    return comps, n_components_each


def project_out_layerwise(vectors: torch.Tensor, comps):
    out = vectors.clone().float()
    for layer in range(out.shape[1]):
        if comps[layer].size == 0:
            continue
        C = torch.from_numpy(comps[layer]).float()
        V = out[:, layer, :]
        out[:, layer, :] = V - (V @ C.T) @ C
    return out


def weighted_mean(x: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    w = weights[mask].to(dtype=x.dtype, device=x.device)
    return (x[mask] * w[:, None, None]).sum(dim=0) / w.sum().clamp_min(1e-8)


def contrast_mask(labels: list[str], target: str, class_order: list[str], is_family_space: bool) -> torch.Tensor:
    if is_family_space:
        contrasts = FAMILY_CONTRASTS.get(target, [])
        return torch.tensor([lab in contrasts for lab in labels], dtype=torch.bool)
    contrasts = CONTRASTS.get(target, [])
    return torch.tensor([(lab in contrasts) or (family_of(lab) in contrasts) for lab in labels], dtype=torch.bool)


def build_vectors(
    pooled: torch.Tensor,
    labels: list[str],
    class_order: list[str],
    neutral_comps,
    mode: str = "global_mean",
    neutral_pooled: torch.Tensor | None = None,
    oversample_weak_labels: bool = False,
    weak_label_weight: float = 2.0,
):
    pooled = pooled.float().cpu()
    is_family_space = all(c in FAMILY_ORDER for c in class_order)
    weights = torch.ones(len(labels), dtype=torch.float32)
    if oversample_weak_labels and not is_family_space:
        for i, lab in enumerate(labels):
            if lab in WEAK_EMOTIONS:
                weights[i] = float(weak_label_weight)
    if oversample_weak_labels and is_family_space:
        weak_families = {family_of(x) for x in WEAK_EMOTIONS}
        for i, lab in enumerate(labels):
            if lab in weak_families:
                weights[i] = float(weak_label_weight)
    grand_mean = (pooled * weights[:, None, None]).sum(dim=0) / weights.sum().clamp_min(1e-8)
    vecs = []
    for c in class_order:
        mask = torch.tensor([lab == c for lab in labels], dtype=torch.bool)
        if int(mask.sum()) == 0:
            raise ValueError(f"No rows for class {c}")
        target_mean = weighted_mean(pooled, mask, weights)
        if mode == "global_mean":
            reference = grand_mean
        elif mode == "one_vs_rest":
            rest = ~mask
            if neutral_pooled is not None and neutral_pooled.numel() > 0:
                rest_values = torch.cat([pooled[rest], neutral_pooled.float().cpu()], dim=0)
                reference = rest_values.mean(dim=0)
            else:
                reference = weighted_mean(pooled, rest, weights)
        elif mode == "family_mean":
            if is_family_space:
                rest = torch.tensor([lab != c for lab in labels], dtype=torch.bool)
            else:
                target_family = family_of(c)
                rest = torch.tensor([family_of(lab) != target_family for lab in labels], dtype=torch.bool)
            reference = weighted_mean(pooled, rest, weights) if int(rest.sum()) else grand_mean
        elif mode == "pairwise_cluster_contrast":
            ref_mask = contrast_mask(labels, c, class_order, is_family_space)
            reference = weighted_mean(pooled, ref_mask, weights) if int(ref_mask.sum()) else grand_mean
        else:
            raise ValueError(f"Unsupported vector mode: {mode}")
        vecs.append(target_mean - reference)
    vectors = torch.stack(vecs, dim=0)
    vectors = project_out_layerwise(vectors, neutral_comps)
    vectors = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return vectors.float().cpu()


def add_selection_score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    entropy = out.get("prediction_entropy", 0.0)
    collapse_penalty = 1.0 - out.get("max_prediction_frac", 0.0)
    out["selection_score_prevalidation"] = (
        0.25 * out["top3"]
        + 0.20 * out["top5"]
        + 0.25 * out["family_accuracy"]
        + 0.20 * out["macro_family_recall"]
        + 0.05 * entropy
        + 0.05 * collapse_penalty
    )
    return out


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(Path(args.data_dir) / "affect_train.jsonl")
    val_rows = read_jsonl(Path(args.data_dir) / "affect_validation.jsonl")
    neutral_rows = read_jsonl(Path(args.data_dir) / "neutral_train.jsonl")
    weak_path = Path(args.weak_examples_path) if args.weak_examples_path else Path(args.data_dir) / "affect_weak_extra.jsonl"
    if weak_path.exists():
        train_rows = train_rows + read_jsonl(weak_path)

    train_texts = [r["text"] for r in train_rows]
    train_labels = [r["label"] for r in train_rows]
    train_family_labels = [family_of(x) for x in train_labels]
    val_texts = [r["text"] for r in val_rows]
    val_labels = [r["label"] for r in val_rows]
    neutral_texts = [r["text"] for r in neutral_rows]

    loaded = None
    if not all((Path(args.cache_dir) / f"{n}.pt").exists() for n in ["affect_train", "affect_validation", "neutral_train"]):
        loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)

    pooled_train = load_or_compute_pooled("affect_train", train_texts, args, loaded)
    pooled_val = load_or_compute_pooled("affect_validation", val_texts, args, loaded)
    pooled_neutral = load_or_compute_pooled("neutral_train", neutral_texts, args, loaded)

    grid = [float(x) for x in args.neutral_var_grid.split(",")]
    all_metrics = []
    all_family_metrics = []
    bundle_paths = []
    for neutral_var in grid:
        comps, neutral_k = fit_neutral_projectors(pooled_neutral, neutral_var)
        vectors = build_vectors(
            pooled_train,
            train_labels,
            EMOTION_SUBSET,
            comps,
            mode=args.vector_mode,
            neutral_pooled=pooled_neutral,
            oversample_weak_labels=args.oversample_weak_labels,
            weak_label_weight=args.weak_label_weight,
        )
        family_vectors = build_vectors(
            pooled_train,
            train_family_labels,
            FAMILY_ORDER,
            comps,
            mode=args.vector_mode,
            neutral_pooled=pooled_neutral,
            oversample_weak_labels=args.oversample_weak_labels,
            weak_label_weight=args.weak_label_weight,
        )
        scores = cosine_score(pooled_val, vectors)
        family_scores = cosine_score(pooled_val, family_vectors)
        metrics = layer_metrics_from_scores(scores, val_labels, EMOTION_SUBSET, prefix=f"neutral_var={neutral_var:.2f}")
        family_metrics = layer_metrics_from_scores(family_scores, val_labels, FAMILY_ORDER, prefix=f"family_neutral_var={neutral_var:.2f}")
        metrics["neutral_var_explained"] = neutral_var
        family_metrics["neutral_var_explained"] = neutral_var
        metrics["vector_level"] = "exact"
        family_metrics["vector_level"] = "family"
        all_metrics.append(metrics)
        all_family_metrics.append(family_metrics)
        bundle_path = out_dir / f"emotion_vectors_neutral{neutral_var:.2f}.pt"
        torch.save({
            "vectors": vectors,
            "class_order": EMOTION_SUBSET,
            "family_vectors": family_vectors,
            "family_order": FAMILY_ORDER,
            "neutral_var_explained": neutral_var,
            "neutral_n_components": neutral_k,
            "model_name": args.model_name,
            "start_token": args.start_token,
            "vector_mode": args.vector_mode,
            "oversample_weak_labels": bool(args.oversample_weak_labels),
            "weak_label_weight": float(args.weak_label_weight),
        }, bundle_path)
        bundle_paths.append(str(bundle_path))

    df = add_selection_score(pd.concat(all_metrics, ignore_index=True))
    family_df = add_selection_score(pd.concat(all_family_metrics, ignore_index=True))
    df.to_csv(out_dir / "grid_layer_metrics.csv", index=False)
    family_df.to_csv(out_dir / "family_grid_layer_metrics.csv", index=False)
    pd.concat([df, family_df], ignore_index=True).to_csv(out_dir / "combined_grid_layer_metrics.csv", index=False)

    n_layers = int(pooled_val.shape[1])
    anth_layer = anthropic_style_layer(n_layers)
    band = central_band_layers(n_layers)

    best_row = df.sort_values(["selection_score_prevalidation", "top3", "family_accuracy"], ascending=False).iloc[0].to_dict()
    best_family_row = family_df.sort_values(["selection_score_prevalidation", "top3", "family_accuracy"], ascending=False).iloc[0].to_dict()
    band_df = df[df["layer"].isin(band)].copy()
    best_band_row = band_df.sort_values(["selection_score_prevalidation", "top3", "family_accuracy"], ascending=False).iloc[0].to_dict()
    anth_rows = df[df["layer"] == anth_layer].sort_values(["selection_score_prevalidation", "top3", "family_accuracy"], ascending=False)
    best_anth_row = anth_rows.iloc[0].to_dict()

    write_json(out_dir / "selection_summary.json", {
        "n_layers": n_layers,
        "vector_mode": args.vector_mode,
        "neutral_var_grid": grid,
        "oversample_weak_labels": bool(args.oversample_weak_labels),
        "weak_label_weight": float(args.weak_label_weight),
        "anthropic_style_layer": anth_layer,
        "central_band_layers": band,
        "best_overall_by_balanced_score": best_row,
        "best_overall_by_top3_cluster_top1": best_row,
        "best_family_by_balanced_score": best_family_row,
        "best_central_band_by_balanced_score": best_band_row,
        "best_central_band_by_top3_cluster_top1": best_band_row,
        "best_at_anthropic_style_layer": best_anth_row,
        "bundle_paths": bundle_paths,
        "recommendation": "Use balanced score for primary vector setting; report exact and family-vector sensitivity.",
    })
    print(f"Saved vector-grid metrics to {out_dir}")
    print("Best overall:", best_row)
    print("Best central band:", best_band_row)
    print("Best Anthropic-style layer:", best_anth_row)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from eval_utils import EMOTION_CLUSTERS, FAMILY_ORDER, FAMILY_TO_EMOTIONS, family_of


TARGET_MODELS = ["llama31_8b", "qwen3_14b", "gpt_oss_20b"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze whether semantic emotion families align with learned vector geometry.")
    p.add_argument("--vectors_root", type=str, default="outputs/model_affect_vectors")
    p.add_argument("--out_dir", type=str, default="outputs/model_affect_vectors/family_structure")
    p.add_argument("--models", nargs="+", default=TARGET_MODELS)
    p.add_argument("--neighbor_k", type=int, default=3)
    p.add_argument("--move_margin", type=float, default=0.08)
    p.add_argument("--vote_threshold", type=float, default=0.75)
    return p.parse_args()


def load_bundle(vectors_root: Path, model: str) -> dict:
    path = vectors_root / model / "emotion_vectors_primary.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing vector bundle for {model}: {path}")
    return torch.load(path, map_location="cpu")


def selected_exact_layer(bundle: dict) -> int:
    rec = bundle.get("recommended_review_readouts", {})
    return int(rec.get("best_exact_emotion_layer", bundle.get("selected_layer", bundle.get("best_overall_layer", 0))))


def normalized_exact_vectors(bundle: dict, layer: int) -> torch.Tensor:
    vectors = bundle["vectors"][:, layer, :].detach().float().cpu()
    return vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-8)


def cluster_name_map(labels: list[str]) -> dict[int, str]:
    out = {}
    for idx, label in enumerate(labels):
        out[idx] = label
    return out


def consensus_cluster_report(consensus: np.ndarray, emotions: list[str]) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, float]]:
    true_families = [family_of(e) for e in emotions]
    family_names = list(FAMILY_ORDER)
    family_index = {family: i for i, family in enumerate(family_names)}
    y_true = np.array([family_index[family] for family in true_families])
    distance = np.clip(1.0 - consensus, 0.0, None)
    clustering = AgglomerativeClustering(n_clusters=len(family_names), metric="precomputed", linkage="average")
    y_pred = clustering.fit_predict(distance)
    cluster_rows = []
    clusters = {}
    for emotion, cluster_id in zip(emotions, y_pred):
        clusters.setdefault(f"cluster_{int(cluster_id)}", []).append(emotion)
        cluster_rows.append({"emotion": emotion, "semantic_family": family_of(emotion), "empirical_cluster": f"cluster_{int(cluster_id)}"})
    scores = {
        "adjusted_rand_index": float(adjusted_rand_score(y_true, y_pred)),
        "normalized_mutual_info": float(normalized_mutual_info_score(y_true, y_pred)),
        "silhouette_precomputed_distance": float(silhouette_score(distance, y_pred, metric="precomputed")),
    }
    return pd.DataFrame(cluster_rows), clusters, scores


def family_similarity_summary(
    consensus: np.ndarray,
    emotions: list[str],
    model_neighbors: dict[str, dict[str, list[tuple[str, str, float]]]],
    neighbor_k: int,
    move_margin: float,
    vote_threshold: float,
) -> pd.DataFrame:
    rows = []
    emotion_to_idx = {emotion: idx for idx, emotion in enumerate(emotions)}
    total_votes = len(model_neighbors) * min(2, neighbor_k)
    for emotion in emotions:
        idx = emotion_to_idx[emotion]
        current_family = family_of(emotion)
        same_family = [emo for emo in FAMILY_TO_EMOTIONS[current_family] if emo != emotion]
        current_avg = float(np.mean([consensus[idx, emotion_to_idx[emo]] for emo in same_family])) if same_family else np.nan
        family_means = {}
        for family, members in FAMILY_TO_EMOTIONS.items():
            vals = [consensus[idx, emotion_to_idx[emo]] for emo in members if emo != emotion]
            if vals:
                family_means[family] = float(np.mean(vals))
        best_alt_family = max((family for family in family_means if family != current_family), key=lambda family: family_means[family])
        best_alt_mean = family_means[best_alt_family]
        vote_counter: Counter[str] = Counter()
        flat_neighbors: list[str] = []
        for model, neighbor_map in model_neighbors.items():
            top = neighbor_map[emotion][: min(2, neighbor_k)]
            for neighbor_emotion, neighbor_family, sim in top:
                vote_counter[neighbor_family] += 1
                flat_neighbors.append(f"{model}:{neighbor_emotion}:{neighbor_family}:{sim:.3f}")
        dominant_vote_family, dominant_votes = vote_counter.most_common(1)[0]
        vote_share = dominant_votes / max(1, total_votes)
        status = "keep"
        rationale = "semantic family retained"
        if np.isnan(current_avg):
            if dominant_vote_family == best_alt_family and vote_share >= vote_threshold and best_alt_mean >= 0.25:
                status = "review_singleton"
                rationale = "singleton family is repeatedly attracted to another family in vector space"
        else:
            if best_alt_mean - current_avg >= move_margin and dominant_vote_family == best_alt_family and vote_share >= vote_threshold:
                status = "review_multimember"
                rationale = "alternative family has materially stronger consensus similarity than current family"
            elif best_alt_mean - current_avg >= max(0.04, 0.5 * move_margin):
                status = "borderline"
                rationale = "alternative family is somewhat closer, but evidence is not strong enough for reassignment"
        high_confidence_move = bool(
            status.startswith("review")
            and best_alt_mean - (current_avg if not np.isnan(current_avg) else 0.0) >= 0.12
            and vote_share >= vote_threshold
            and current_family in FAMILY_TO_EMOTIONS
            and len(FAMILY_TO_EMOTIONS[current_family]) > 1
        )
        rows.append(
            {
                "emotion": emotion,
                "current_family": current_family,
                "current_family_mean_similarity": current_avg,
                "best_alternative_family": best_alt_family,
                "best_alternative_mean_similarity": best_alt_mean,
                "alternative_minus_current": best_alt_mean - current_avg if not np.isnan(current_avg) else np.nan,
                "dominant_neighbor_family": dominant_vote_family,
                "dominant_neighbor_votes": dominant_votes,
                "dominant_neighbor_vote_share": vote_share,
                "status": status,
                "high_confidence_move": high_confidence_move,
                "rationale": rationale,
                "neighbor_evidence": " | ".join(flat_neighbors),
            }
        )
    return pd.DataFrame(rows).sort_values(["high_confidence_move", "dominant_neighbor_vote_share", "emotion"], ascending=[False, False, True])


def main() -> None:
    args = parse_args()
    vectors_root = Path(args.vectors_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundles = {}
    model_layers = {}
    emotions = None
    sims_by_model = {}
    model_neighbors: dict[str, dict[str, list[tuple[str, str, float]]]] = {}
    for model in args.models:
        bundle = load_bundle(vectors_root, model)
        bundles[model] = bundle
        layer = selected_exact_layer(bundle)
        model_layers[model] = layer
        class_order = [str(x) for x in bundle["class_order"]]
        if emotions is None:
            emotions = class_order
        elif class_order != emotions:
            raise ValueError(f"Class order mismatch for {model}.")
        vectors = normalized_exact_vectors(bundle, layer)
        sims = (vectors @ vectors.T).cpu().numpy()
        sims_by_model[model] = sims
        neighbor_map = {}
        for i, emotion in enumerate(emotions):
            order = np.argsort(-sims[i])
            neighbor_map[emotion] = [
                (emotions[j], family_of(emotions[j]), float(sims[i, j]))
                for j in order[1 : 1 + args.neighbor_k]
            ]
        model_neighbors[model] = neighbor_map

    assert emotions is not None
    consensus = np.mean(list(sims_by_model.values()), axis=0)
    consensus_df = pd.DataFrame(consensus, index=emotions, columns=emotions)
    consensus_df.to_csv(out_dir / "consensus_cosine_similarity.csv")

    neighbor_rows = []
    for model, neighbor_map in model_neighbors.items():
        for emotion, neighbors in neighbor_map.items():
            for rank, (neighbor_emotion, neighbor_family, sim) in enumerate(neighbors, start=1):
                neighbor_rows.append(
                    {
                        "model": model,
                        "layer": model_layers[model],
                        "emotion": emotion,
                        "neighbor_rank": rank,
                        "neighbor_emotion": neighbor_emotion,
                        "neighbor_family": neighbor_family,
                        "cosine_similarity": sim,
                    }
                )
    pd.DataFrame(neighbor_rows).to_csv(out_dir / "nearest_neighbors_by_model.csv", index=False)

    cluster_df, empirical_clusters, scores = consensus_cluster_report(consensus, emotions)
    cluster_df.to_csv(out_dir / "semantic_vs_empirical_cluster_labels.csv", index=False)
    (out_dir / "empirical_consensus_clusters.json").write_text(json.dumps(empirical_clusters, indent=2), encoding="utf-8")

    summary = family_similarity_summary(
        consensus,
        emotions,
        model_neighbors,
        args.neighbor_k,
        args.move_margin,
        args.vote_threshold,
    )
    summary.to_csv(out_dir / "emotion_family_reassignment_summary.csv", index=False)

    proposed = {family: list(members) for family, members in FAMILY_TO_EMOTIONS.items()}
    moves = summary[summary["high_confidence_move"]].copy()
    for _, row in moves.iterrows():
        emotion = str(row["emotion"])
        old_family = str(row["current_family"])
        new_family = str(row["best_alternative_family"])
        proposed[old_family] = [emo for emo in proposed[old_family] if emo != emotion]
        proposed.setdefault(new_family, []).append(emotion)
    proposed_payload = {
        "method": "empirical_consensus_candidate_v1",
        "description": "Conservative candidate reassignments derived from cross-model exact-emotion vector geometry.",
        "family_order": FAMILY_ORDER,
        "families": proposed,
        "high_confidence_moves": moves[["emotion", "current_family", "best_alternative_family", "dominant_neighbor_vote_share", "alternative_minus_current"]].to_dict(orient="records"),
        "semantic_config": str(Path("config/emotion_families.semantic.json")),
    }
    (out_dir / "proposed_family_mapping.json").write_text(json.dumps(proposed_payload, indent=2), encoding="utf-8")

    lines = []
    lines.append("# Emotion Family Structure Analysis")
    lines.append("")
    lines.append("This report compares the current semantic emotion families against empirical structure from the saved exact-emotion vectors.")
    lines.append("")
    lines.append("## Current Basis")
    lines.append("")
    lines.append("The default family mapping is semantic and hand-specified. It is now stored explicitly in `config/emotion_families.semantic.json` rather than buried only in code.")
    lines.append("")
    lines.append("## Consensus Clustering")
    lines.append("")
    lines.append(f"- Adjusted Rand index vs. current families: {scores['adjusted_rand_index']:.3f}")
    lines.append(f"- Normalized mutual information vs. current families: {scores['normalized_mutual_info']:.3f}")
    lines.append(f"- Silhouette score of empirical 7-cluster solution: {scores['silhouette_precomputed_distance']:.3f}")
    lines.append("")
    lines.append("Empirical consensus clusters:")
    for cluster_name, members in empirical_clusters.items():
        lines.append(f"- {cluster_name}: {', '.join(members)}")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("The current family map is not arbitrary, but it is also not strongly recovered by the exact-emotion vector geometry. Agreement is moderate rather than near-perfect.")
    lines.append("Singleton semantic families such as `calm`, `empathetic`, and `surprised` deserve extra scrutiny because they cannot be validated with within-family cohesion alone.")
    lines.append("Several emotions act more like cross-family bridges or unstable outliers than clean members of one family.")
    lines.append("")
    lines.append("## Conservative Recommendation")
    lines.append("")
    if moves.empty:
        lines.append("No high-confidence automatic family reassignments were found under the conservative thresholds used here.")
        lines.append("The robust methodological move is therefore not to manually rewrite the families yet, but to report the semantic map as the prior and include empirical family-structure sensitivity analyses.")
    else:
        lines.append("High-confidence candidate moves:")
        for _, row in moves.iterrows():
            lines.append(
                f"- {row['emotion']}: {row['current_family']} -> {row['best_alternative_family']} "
                f"(vote_share={row['dominant_neighbor_vote_share']:.2f}, margin={row['alternative_minus_current']:.3f})"
            )
    lines.append("")
    lines.append("Detailed per-emotion evidence is saved in `emotion_family_reassignment_summary.csv`.")
    (out_dir / "family_structure_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote family-structure analysis to {out_dir}")


if __name__ == "__main__":
    main()

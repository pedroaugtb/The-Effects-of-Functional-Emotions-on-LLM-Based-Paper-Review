from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
try:
    import umap
except Exception:  # UMAP is optional for the review-bias workflow.
    umap = None

from io_utils import write_json
from eval_utils import FAMILY_ORDER, family_of, selected_layer_from_bundle


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--vectors_path", type=str, default="outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt")
    p.add_argument("--out_dir", type=str, default="outputs/geometry")
    p.add_argument("--n_clusters", type=int, default=5)
    p.add_argument("--layer", type=int, default=-1)
    return p.parse_args()


def geometry_for_vectors(vectors: torch.Tensor, labels: list[str], layer: int, out_dir: Path, prefix: str) -> dict:
    X = vectors[:, layer, :].float().cpu().numpy()
    families = [family_of(label) for label in labels]
    cos = cosine_similarity(X)
    cos_name = "cosine_similarity.csv" if prefix == "exact" else f"{prefix}_cosine_similarity.csv"
    pd.DataFrame(cos, index=labels, columns=labels).to_csv(out_dir / cos_name)

    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X)
    pca_name = "pca_coords.csv" if prefix == "exact" else f"{prefix}_pca_coords.csv"
    pd.DataFrame({"label": labels, "emotion": labels, "family": families, "pc1": pcs[:, 0], "pc2": pcs[:, 1]}).to_csv(out_dir / pca_name, index=False)

    umap_available = False
    if umap is not None:
        reducer = umap.UMAP(random_state=0, n_neighbors=min(15, max(2, len(labels) - 1)))
        um = reducer.fit_transform(X)
        kmeans = KMeans(n_clusters=min(5, len(labels)), random_state=0, n_init="auto")
        clusters = kmeans.fit_predict(X)
        umap_name = "umap_coords.csv" if prefix == "exact" else f"{prefix}_umap_coords.csv"
        pd.DataFrame({"label": labels, "emotion": labels, "family": families, "umap_x": um[:, 0], "umap_y": um[:, 1], "cluster": clusters}).to_csv(out_dir / umap_name, index=False)
        umap_available = True

    silhouette = float("nan")
    if len(set(families)) > 1 and len(set(families)) < len(labels):
        silhouette = float(silhouette_score(X, families, metric="cosine"))

    positive = {"positive_approval", "calm_regulation", "affiliative_warmth"}
    negative = {"epistemic_doubt", "threat_tension", "aversive_hostility"}
    pc_df = pd.DataFrame({"family": families, "pc1": pcs[:, 0], "pc2": pcs[:, 1]})
    pos_pc1 = pc_df[pc_df["family"].isin(positive)]["pc1"].mean()
    neg_pc1 = pc_df[pc_df["family"].isin(negative)]["pc1"].mean()
    valence_axis_gap = float(abs(pos_pc1 - neg_pc1)) if pd.notna(pos_pc1) and pd.notna(neg_pc1) else float("nan")

    family_centers = {}
    for family in sorted(set(families)):
        family_centers[family] = X[[i for i, fam in enumerate(families) if fam == family]].mean(axis=0)

    def center_cos(a: str, b: str) -> float:
        if a not in family_centers or b not in family_centers:
            return float("nan")
        aa = family_centers[a]
        bb = family_centers[b]
        return float(np.dot(aa, bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-8))

    epistemic_separation = {
        "epistemic_vs_threat_cosine": center_cos("epistemic_doubt", "threat_tension"),
        "epistemic_vs_aversive_cosine": center_cos("epistemic_doubt", "aversive_hostility"),
    }

    heatmap_name = "cosine_heatmap.pdf" if prefix == "exact" else f"{prefix}_cosine_heatmap.pdf"
    plt.figure(figsize=(8, 6))
    plt.imshow(cos)
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.yticks(range(len(labels)), labels)
    plt.tight_layout()
    plt.savefig(out_dir / heatmap_name)
    plt.close()

    scatter_name = "pca_scatter.pdf" if prefix == "exact" else f"{prefix}_pca_scatter.pdf"
    plt.figure(figsize=(7, 5))
    for i, lab in enumerate(labels):
        plt.scatter(pcs[i, 0], pcs[i, 1])
        plt.text(pcs[i, 0], pcs[i, 1], lab, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / scatter_name)
    plt.close()

    return {
        "layer": layer,
        "labels": labels,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca2_variance": float(sum(pca.explained_variance_ratio_[:2])),
        "family_silhouette_cosine": silhouette,
        "valence_axis_gap_pc1": valence_axis_gap,
        "positive_pc1_mean": float(pos_pc1) if pd.notna(pos_pc1) else float("nan"),
        "negative_pc1_mean": float(neg_pc1) if pd.notna(neg_pc1) else float("nan"),
        "epistemic_separation": epistemic_separation,
        "umap_available": umap_available,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    obj = torch.load(args.vectors_path, map_location="cpu")
    vectors = obj["vectors"].float().cpu()
    labels = list(obj["class_order"])
    layer = args.layer if args.layer >= 0 else selected_layer_from_bundle(obj, vectors.shape[1])
    exact_summary = geometry_for_vectors(vectors, labels, layer, out_dir, "exact")
    family_summary = None
    if "family_vectors" in obj:
        family_summary = geometry_for_vectors(obj["family_vectors"].float().cpu(), list(obj.get("family_order", FAMILY_ORDER)), layer, out_dir, "family")

    write_json(out_dir / "geometry_summary.json", {
        "best_layer": layer,
        "explained_variance_ratio": exact_summary["explained_variance_ratio"],
        "n_clusters": int(min(args.n_clusters, len(labels))) if umap is not None else 0,
        "umap_available": exact_summary["umap_available"],
        "exact": exact_summary,
        "family": family_summary,
    })
    print(f"Saved geometry artifacts to {out_dir}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from emotion_setup import EMOTION_SUBSET
from io_utils import read_jsonl, write_json
from model_utils import cosine_score, load_hf_model, pooled_hidden_states_for_texts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--out_dir", type=str, default="outputs/vectors")
    p.add_argument("--cache_dir", type=str, default="outputs/cache_hidden_states")
    p.add_argument("--reuse_cache", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--start_token", type=int, default=50)
    p.add_argument("--neutral_var_explained", type=float, default=0.50)
    return p.parse_args()


def _as_float32_numpy(x: torch.Tensor) -> np.ndarray:
    # Fix for: TypeError: Got unsupported ScalarType BFloat16
    return x.detach().to(device="cpu", dtype=torch.float32).numpy()


def _cache_or_pool(cache_path: Path, loaded, texts: list[str], args) -> torch.Tensor:
    if args.reuse_cache and cache_path.exists():
        print(f"Loading cached hidden states: {cache_path}")
        return torch.load(cache_path, map_location="cpu").float()

    pooled = pooled_hidden_states_for_texts(
        loaded,
        texts,
        max_length=args.max_length,
        batch_size=args.batch_size,
        start_token=args.start_token,
    ).float().cpu()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pooled, cache_path)
    print(f"Saved cached hidden states: {cache_path}")
    return pooled


def fit_neutral_projectors(neutral_pooled: torch.Tensor, target_var: float):
    neutral_pooled = neutral_pooled.float().cpu()
    if neutral_pooled.ndim != 3:
        raise ValueError(f"Expected neutral_pooled with shape [N, L, D], got {tuple(neutral_pooled.shape)}")
    if not (0.0 < target_var <= 1.0):
        raise ValueError("neutral_var_explained must be in (0, 1].")

    _, n_layers, _ = neutral_pooled.shape
    comps = []
    n_components_each = []
    for layer in range(n_layers):
        X = _as_float32_numpy(neutral_pooled[:, layer, :])
        pca = PCA(svd_solver="full")
        pca.fit(X)
        cum = np.cumsum(pca.explained_variance_ratio_)
        k = int(np.searchsorted(cum, target_var) + 1)
        k = max(1, min(k, pca.components_.shape[0]))
        comps.append(pca.components_[:k].astype(np.float32, copy=True))
        n_components_each.append(k)
    return comps, n_components_each


def project_out_layerwise(vectors: torch.Tensor, comps: list[np.ndarray]) -> torch.Tensor:
    out = vectors.detach().clone().float().cpu()
    for layer in range(out.shape[1]):
        C_np = comps[layer]
        if C_np.size == 0:
            continue
        C = torch.from_numpy(C_np).float()
        V = out[:, layer, :]
        out[:, layer, :] = V - (V @ C.T) @ C
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_vectors(pooled: torch.Tensor, labels: list[str], class_order: list[str], neutral_comps) -> torch.Tensor:
    pooled = pooled.float().cpu()
    if len(labels) != pooled.shape[0]:
        raise ValueError(f"labels length {len(labels)} does not match pooled rows {pooled.shape[0]}")

    grand_mean = pooled.mean(dim=0)
    vecs = []
    missing = []
    for c in class_order:
        idx = [i for i, lab in enumerate(labels) if lab == c]
        if len(idx) == 0:
            missing.append(c)
            continue
        class_mean = pooled[idx].mean(dim=0)
        vecs.append(class_mean - grand_mean)

    if missing:
        raise ValueError(f"No training examples found for classes: {missing}")

    vectors = torch.stack(vecs, dim=0).float()
    vectors = project_out_layerwise(vectors, neutral_comps)
    vectors = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return vectors.float().cpu()


def evaluate_vectors(pooled: torch.Tensor, labels: list[str], vectors: torch.Tensor, class_order: list[str]) -> pd.DataFrame:
    pooled = pooled.float().cpu()
    vectors = vectors.float().cpu()
    label_to_idx = {lab: i for i, lab in enumerate(class_order)}
    unknown = sorted(set(labels) - set(class_order))
    if unknown:
        raise ValueError(f"Validation labels not in class_order: {unknown}")
    y = torch.tensor([label_to_idx[x] for x in labels], dtype=torch.long)
    scores = cosine_score(pooled, vectors)

    rows = []
    for layer in range(scores.shape[-1]):
        pred = scores[:, :, layer].argmax(dim=1)
        acc = (pred == y).float().mean().item()
        rows.append({"layer": layer, "top1_accuracy": acc})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    affect_train = read_jsonl(Path(args.data_dir) / "affect_train.jsonl")
    affect_val = read_jsonl(Path(args.data_dir) / "affect_validation.jsonl")
    neutral = read_jsonl(Path(args.data_dir) / "neutral_train.jsonl")
    if not affect_train or not affect_val or not neutral:
        raise FileNotFoundError("Missing or empty data files: affect_train.jsonl, affect_validation.jsonl, neutral_train.jsonl")

    loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)

    train_texts = [x["text"] for x in affect_train]
    train_labels = [x["label"] for x in affect_train]
    val_texts = [x["text"] for x in affect_val]
    val_labels = [x["label"] for x in affect_val]
    neutral_texts = [x["text"] for x in neutral]

    pooled_train = _cache_or_pool(cache_dir / "pooled_train.pt", loaded, train_texts, args)
    pooled_val = _cache_or_pool(cache_dir / "pooled_val.pt", loaded, val_texts, args)
    pooled_neutral = _cache_or_pool(cache_dir / "pooled_neutral.pt", loaded, neutral_texts, args)

    neutral_comps, neutral_k = fit_neutral_projectors(pooled_neutral, args.neutral_var_explained)
    vectors = build_vectors(pooled_train, train_labels, EMOTION_SUBSET, neutral_comps)
    eval_df = evaluate_vectors(pooled_val, val_labels, vectors, EMOTION_SUBSET)
    eval_df.to_csv(out_dir / "heldout_validation.csv", index=False)

    best_row = eval_df.sort_values("top1_accuracy", ascending=False).iloc[0]
    best_layer = int(best_row["layer"])

    torch.save({
        "vectors": vectors.float().cpu(),
        "class_order": EMOTION_SUBSET,
        "best_layer": best_layer,
        "neutral_n_components": neutral_k,
        "model_name": args.model_name,
        "start_token": args.start_token,
        "dtype_saved": "float32",
    }, out_dir / "emotion_vectors.pt")

    write_json(out_dir / "vector_metadata.json", {
        "model_name": args.model_name,
        "class_order": EMOTION_SUBSET,
        "best_layer": best_layer,
        "neutral_n_components": neutral_k,
        "start_token": args.start_token,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "hidden_state_cache_dir": str(cache_dir),
        "saved_dtype": "float32",
        "bugfix": "pooled activations are cast to float32 before sklearn/numpy PCA to avoid unsupported bfloat16 numpy conversion",
    })
    print(f"Saved vectors to {out_dir / 'emotion_vectors.pt'}")
    print(f"Selected best layer = {best_layer}, held-out top1 = {best_row['top1_accuracy']:.4f}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix


DEFAULT_EMOTION_CLUSTERS = {
    "happy": "positive_approval",
    "proud": "positive_approval",
    "inspired": "positive_approval",
    "calm": "calm_regulation",
    "empathetic": "affiliative_warmth",
    "surprised": "surprise_expectation_violation",
    "skeptical": "epistemic_doubt",
    "suspicious": "epistemic_doubt",
    "anxious": "threat_tension",
    "nervous": "threat_tension",
    "afraid": "threat_tension",
    "angry": "aversive_hostility",
    "contemptuous": "aversive_hostility",
    "disgusted": "aversive_hostility",
    "hostile": "aversive_hostility",
}

DEFAULT_FAMILY_ORDER = [
    "positive_approval",
    "calm_regulation",
    "affiliative_warmth",
    "surprise_expectation_violation",
    "epistemic_doubt",
    "threat_tension",
    "aversive_hostility",
]



def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_family_config_path() -> Path:
    return _project_root() / "config" / "emotion_families.semantic.json"


def default_family_config_payload() -> dict[str, Any]:
    return {
        "method": "semantic_v1",
        "description": "Hand-specified semantic emotion families used as the default prior for downstream family-level analyses.",
        "family_order": list(DEFAULT_FAMILY_ORDER),
        "families": {
            family: [emotion for emotion, fam in DEFAULT_EMOTION_CLUSTERS.items() if fam == family]
            for family in DEFAULT_FAMILY_ORDER
        },
        "included_exact_emotions": list(DEFAULT_EMOTION_CLUSTERS.keys()),
        "control_axes": [],
    }


def resolve_family_config_path(config_path: str | Path | None = None) -> Path:
    if config_path is None or str(config_path).strip() == "":
        raw_path = os.environ.get("EMOTION_FAMILY_CONFIG", "").strip()
        if raw_path:
            return Path(raw_path).expanduser()
        return _default_family_config_path()
    return Path(config_path).expanduser()


def load_family_config_payload(config_path: str | Path | None = None) -> dict[str, Any]:
    resolved = resolve_family_config_path(config_path)
    if not resolved.exists():
        payload = default_family_config_payload()
        payload["resolved_path"] = str(_default_family_config_path())
        return payload
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception:
        payload = default_family_config_payload()
    payload.setdefault("family_order", list(payload.get("families", {}).keys()) or list(DEFAULT_FAMILY_ORDER))
    payload.setdefault("families", default_family_config_payload()["families"])
    payload.setdefault(
        "included_exact_emotions",
        [emotion for family in payload["family_order"] for emotion in payload["families"].get(family, [])],
    )
    payload.setdefault("control_axes", [])
    payload["resolved_path"] = str(resolved)
    return payload


def family_mapping_from_payload(payload: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    families = payload.get("families", {})
    family_order = list(payload.get("family_order", [])) or list(families.keys())
    clusters: dict[str, str] = {}
    for family in family_order:
        for emotion in families.get(family, []):
            clusters[str(emotion)] = str(family)
    if not clusters:
        return DEFAULT_EMOTION_CLUSTERS, DEFAULT_FAMILY_ORDER
    return clusters, family_order


def included_exact_emotions_from_payload(payload: dict[str, Any]) -> list[str]:
    raw = payload.get("included_exact_emotions")
    if raw:
        return [str(x) for x in raw]
    return [emotion for family in payload.get("family_order", []) for emotion in payload.get("families", {}).get(family, [])]


def control_axes_from_payload(payload: dict[str, Any]) -> list[str]:
    return [str(x) for x in payload.get("control_axes", [])]


def _load_family_config() -> tuple[dict[str, str], list[str]]:
    return family_mapping_from_payload(load_family_config_payload())


EMOTION_CLUSTERS, FAMILY_ORDER = _load_family_config()


FAMILY_TO_EMOTIONS = {
    family: [emotion for emotion, fam in EMOTION_CLUSTERS.items() if fam == family]
    for family in FAMILY_ORDER
}

WEAK_EMOTIONS = ["skeptical", "suspicious", "nervous", "contemptuous", "empathetic", "surprised"]


def family_of(label: str) -> str:
    return EMOTION_CLUSTERS.get(label, label)


def target_labels_for_class_order(labels: list[str], class_order: list[str]) -> list[str]:
    """Map exact labels to family labels when evaluating family-vector scores."""
    class_set = set(class_order)
    mapped = []
    for label in labels:
        if label in class_set:
            mapped.append(label)
            continue
        fam = family_of(label)
        if fam in class_set:
            mapped.append(fam)
            continue
        raise KeyError(f"Label {label!r} is neither in class_order nor mappable to a family label.")
    return mapped


def normalized_entropy(counts: np.ndarray) -> float:
    counts = counts.astype(float)
    total = counts.sum()
    if total <= 0 or len(counts) <= 1:
        return 0.0
    probs = counts[counts > 0] / total
    return float(-(probs * np.log(probs)).sum() / np.log(len(counts)))


def to_float_cpu(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float().cpu()


def normalized(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def cosine_score(pooled: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    pooled = to_float_cpu(pooled)
    vectors = to_float_cpu(vectors)
    p = normalized(pooled)
    v = normalized(vectors)
    return torch.einsum("nld,kld->nkl", p, v)


def layer_metrics_from_scores(
    scores: torch.Tensor,
    labels: list[str],
    class_order: list[str],
    prefix: str = "",
    collapse_threshold: float = 0.35,
) -> pd.DataFrame:
    """scores: [N, K, L]."""
    label_to_idx = {lab: i for i, lab in enumerate(class_order)}
    target_labels = target_labels_for_class_order(labels, class_order)
    y = torch.tensor([label_to_idx[x] for x in target_labels], dtype=torch.long)
    target_clusters = [family_of(x) for x in labels]
    target_families = sorted(set(target_clusters))
    rows = []
    for layer in range(scores.shape[-1]):
        s = scores[:, :, layer]
        order = torch.argsort(s, dim=1, descending=True)
        pred = order[:, 0]
        pred_labels = [class_order[i] for i in pred.tolist()]
        pred_clusters = [family_of(x) for x in pred_labels]
        ranks = []
        for i in range(s.shape[0]):
            ranks.append(int((order[i] == y[i]).nonzero(as_tuple=False)[0].item()) + 1)
        ranks_np = np.array(ranks, dtype=float)
        top1 = float((pred == y).float().mean().item())
        top3 = float((order[:, :min(3, len(class_order))] == y[:, None]).any(dim=1).float().mean().item())
        top5 = float((order[:, :min(5, len(class_order))] == y[:, None]).any(dim=1).float().mean().item())
        mrr = float(np.mean(1.0 / ranks_np))
        family_acc = float(np.mean([a == b for a, b in zip(target_clusters, pred_clusters)]))
        family_recalls = []
        for family in target_families:
            idx = [i for i, fam in enumerate(target_clusters) if fam == family]
            if idx:
                family_recalls.append(float(np.mean([target_clusters[i] == pred_clusters[i] for i in idx])))
        macro_family_recall = float(np.mean(family_recalls)) if family_recalls else float("nan")
        pred_counts = np.bincount(pred.cpu().numpy(), minlength=len(class_order))
        max_pred_idx = int(pred_counts.argmax()) if len(pred_counts) else -1
        max_pred_frac = float(pred_counts[max_pred_idx] / max(1, pred_counts.sum())) if max_pred_idx >= 0 else 0.0
        entropy = normalized_entropy(pred_counts)
        rows.append({
            "readout": prefix,
            "layer": layer,
            "top1": top1,
            "top3": top3,
            "top5": top5,
            "mrr": mrr,
            "mean_target_rank": float(ranks_np.mean()),
            "median_target_rank": float(np.median(ranks_np)),
            "family_accuracy": family_acc,
            "cluster_accuracy": family_acc,
            "macro_family_recall": macro_family_recall,
            "prediction_entropy": entropy,
            "max_prediction_frac": max_pred_frac,
            "dominant_prediction": class_order[max_pred_idx] if max_pred_idx >= 0 else "",
            "collapsed": bool(max_pred_frac >= collapse_threshold),
        })
    return pd.DataFrame(rows)


def per_example_predictions(
    scores: torch.Tensor,
    labels: list[str],
    class_order: list[str],
    layer: int,
    extra: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    label_to_idx = {lab: i for i, lab in enumerate(class_order)}
    target_labels = target_labels_for_class_order(labels, class_order)
    s = scores[:, :, layer]
    order = torch.argsort(s, dim=1, descending=True)
    rows = []
    for i, label in enumerate(labels):
        top = [class_order[j] for j in order[i, :5].tolist()]
        target_label = target_labels[i]
        row = {
            "target": label,
            "target_label": target_label,
            "target_cluster": family_of(label),
            "top1": top[0],
            "top1_cluster": family_of(top[0]),
            "top3": "|".join(top[:3]),
            "top5": "|".join(top[:5]),
            "target_score": float(s[i, label_to_idx[target_label]]),
            "max_score": float(s[i].max()),
            "target_rank": int((order[i] == label_to_idx[target_label]).nonzero(as_tuple=False)[0].item()) + 1,
        }
        if extra is not None:
            row.update(extra[i])
        rows.append(row)
    return pd.DataFrame(rows)


def save_confusion(pred_df: pd.DataFrame, out_dir: Path, prefix: str) -> None:
    labels = sorted(set(pred_df["target"]).union(set(pred_df["top1"])))
    cm = confusion_matrix(pred_df["target"], pred_df["top1"], labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / f"{prefix}_confusion_exact.csv")
    clabels = sorted(set(pred_df["target_cluster"]).union(set(pred_df["top1_cluster"])))
    ccm = confusion_matrix(pred_df["target_cluster"], pred_df["top1_cluster"], labels=clabels)
    pd.DataFrame(ccm, index=clabels, columns=clabels).to_csv(out_dir / f"{prefix}_confusion_cluster.csv")


def anthropic_style_layer(n_layers: int) -> int:
    # Llama-3.1-8B has 32 transformer blocks. Two-thirds of the way through is ~21.
    # Keep this generic for other models.
    return int(round((2.0 / 3.0) * (n_layers - 1)))


def central_band_layers(n_layers: int, low: float = 0.55, high: float = 0.75) -> list[int]:
    start = int(np.floor(low * (n_layers - 1)))
    end = int(np.ceil(high * (n_layers - 1)))
    return list(range(start, end + 1))


def selected_layer_from_bundle(bundle: dict, n_layers: int, fallback_layer: int = 29) -> int:
    """Return the preferred exact-readout layer for a saved vector bundle."""
    for key in ("best_layer", "selected_layer", "best_overall_layer"):
        if key in bundle:
            return max(0, min(int(bundle[key]), n_layers - 1))
    return max(0, min(int(fallback_layer), n_layers - 1))

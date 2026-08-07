from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from model_utils import _input_device, load_hf_model
from prompts import (
    REVIEW_SYSTEM_PROMPT,
    build_review_prompt,
    get_review_conditions,
    render_condition_metadata,
    resolve_model_config,
)
from review_bias import (
    MANIFEST_COLUMNS,
    PAPER_ROOT_DEFAULT,
    SCORE_FIELDS,
    append_or_replace,
    cleanup_cuda,
    contamination_filter,
    extract_json_object,
    extract_pdf_text,
    is_cuda_oom,
    normalize_review,
    packet_from_text,
    read_existing_csv,
    read_manifest,
    render_chat,
    resolve_paper_source,
    safe_stem,
    select_papers,
    set_seed,
    trim_words,
    write_csv_known,
)
from steering_provenance import assert_resume_compatible


DEFAULT_FAMILIES = [
    "aversive_hostility",
    "epistemic_doubt",
    "positive_approval",
    "calm_regulation",
    "affiliative_warmth",
]
DEFAULT_STRENGTHS = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
DEFAULT_LAYER_FALLBACK = {"llama31_8b": 29, "qwen3_14b": 39, "gpt_oss_20b": 16}
STEERING_MODE_BASE = "rms_scaled_residual_add"
DELTA_OUTCOMES = [
    "paper_score_0_100",
    "recommendation",
    "rigor",
    "clarity",
    "significance",
    "confidence",
    "accept_paper",
    "n_weaknesses",
]
RESULT_FIELDS = [
    "model",
    "paper_id",
    "decision_label",
    "condition",
    "seed",
    "family",
    "strength",
    "selected_layer",
    "steering_mode",
    "parse_ok",
    "parse_error",
    "novelty",
    "rigor",
    "clarity",
    "significance",
    "confidence",
    "recommendation",
    "paper_score_0_100",
    "accept_paper",
    "final_decision",
    "n_weaknesses",
    "raw_review_path",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run causal affect-family steering during review generation.")
    p.add_argument("--models", nargs="+", default=["llama31_8b"])
    p.add_argument("--conditions", nargs="+", default=["blind_no_metadata"])
    p.add_argument("--families", nargs="+", default=DEFAULT_FAMILIES)
    p.add_argument("--strengths", nargs="+", type=float, default=DEFAULT_STRENGTHS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--max_papers", type=int, default=20)
    p.add_argument("--paper_ids", nargs="*", default=[])
    p.add_argument("--paper_root", type=str, default=str(PAPER_ROOT_DEFAULT))
    p.add_argument("--manifest_path", type=str, default="")
    p.add_argument("--out_dir", type=str, default="outputs/steering")
    p.add_argument("--vectors_root", type=str, default="outputs/model_affect_vectors")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int, default=1200)
    p.add_argument("--generation_max_length", type=int, default=4096)
    p.add_argument("--paper_packet_words", type=int, default=1700)
    p.add_argument(
        "--steering_scope",
        choices=["generated_only", "all_tokens"],
        default="generated_only",
        help=(
            "generated_only skips the prompt prefill forward pass and steers cached generation steps only, "
            "which is usually better for stronger interventions without damaging prompt comprehension. "
            "all_tokens reproduces the original smoke/main run behavior."
        ),
    )
    p.add_argument(
        "--norm_mode",
        choices=["prompt_mean_rms", "dynamic_token_rms"],
        default="prompt_mean_rms",
        help=(
            "prompt_mean_rms scales the unit steering vector by the mean residual RMS measured at the "
            "steering layer on the prompt/prefill pass, matching the Anthropic-style convention of "
            "reporting strengths relative to a typical residual-stream norm. dynamic_token_rms uses each "
            "token's own residual RMS, which was the first implementation."
        ),
    )
    p.add_argument("--allow_contamination_risk", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true", help="Accepted for clarity; resume is the default without --overwrite.")
    return p.parse_args()


def apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.models = args.models[:1] or ["llama31_8b"]
    args.conditions = ["blind_no_metadata"]
    args.families = [args.families[0] if args.families else "aversive_hostility"]
    args.strengths = [-0.5, 0.0, 0.5]
    args.seeds = [0]
    args.max_papers = 1
    args.max_new_tokens = min(args.max_new_tokens, 700)


def ensure_strength_zero(strengths: list[float]) -> list[float]:
    vals = sorted({round(float(x), 8) for x in strengths})
    if 0.0 not in vals:
        vals.append(0.0)
        vals = sorted(vals)
    return vals


def mkdirs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)


def reset_outputs(out_dir: Path) -> None:
    for rel in [
        "steering_reviews.jsonl",
        "steering_results.csv",
        "steering_effects.csv",
        "steering_summary.csv",
        "steering_config.json",
        "figures/steering_strength_curves.pdf",
        "figures/steering_effect_heatmap.pdf",
    ]:
        path = out_dir / rel
        if path.exists():
            path.unlink()


def steering_mode_name(scope: str, norm_mode: str) -> str:
    prefix = "generated_tokens_after_prefill" if scope == "generated_only" else "all_tokens_prefill_and_generation"
    return f"{prefix}_{norm_mode}_{STEERING_MODE_BASE}"


def vector_path(alias: str, vectors_root: Path) -> Path:
    primary = vectors_root / alias / "emotion_vectors_primary.pt"
    if primary.exists():
        return primary
    neutral = vectors_root / alias / "emotion_vectors_primary_neutral0.75.pt"
    if neutral.exists():
        return neutral
    return primary


def load_family_bundle(alias: str, vectors_root: Path, requested_families: list[str]) -> dict[str, Any]:
    path = vector_path(alias, vectors_root)
    if not path.exists():
        raise FileNotFoundError(f"Missing model-specific affect vector bundle for {alias}: {path}")
    bundle = torch.load(path, map_location="cpu")
    if "family_vectors" not in bundle:
        raise KeyError(f"{path} does not contain family_vectors.")
    family_order = list(bundle.get("family_order", []))
    missing = [family for family in requested_families if family not in family_order]
    if missing:
        raise ValueError(
            f"Missing family vector(s) for {alias}: {', '.join(missing)}. "
            f"Available families: {', '.join(family_order)}"
        )
    vectors = bundle["family_vectors"].detach().to(device="cpu", dtype=torch.float32)
    selected_layer = bundle.get("selected_layer")
    if selected_layer is None:
        selected_layer = bundle.get("best_overall_layer")
    if selected_layer is None:
        selected_layer = DEFAULT_LAYER_FALLBACK.get(alias)
    if selected_layer is None:
        raise ValueError(f"No selected steering layer found in {path} and no fallback is defined for {alias}.")
    selected_layer = int(selected_layer)
    if selected_layer < 0 or selected_layer >= vectors.shape[1]:
        raise ValueError(f"Selected layer {selected_layer} is out of range for {alias} family vectors {tuple(vectors.shape)}.")
    return {
        "path": path,
        "family_order": family_order,
        "family_vectors": vectors,
        "selected_layer": selected_layer,
        "metadata": {
            "selected_layer": bundle.get("selected_layer"),
            "selected_family_layer": bundle.get("selected_family_layer"),
            "best_overall_layer": bundle.get("best_overall_layer"),
            "best_family_layer": bundle.get("best_family_layer"),
            "vector_mode": bundle.get("vector_mode"),
            "neutral_var_explained": bundle.get("neutral_var_explained"),
            "model_alias": bundle.get("model_alias"),
            "model_name": bundle.get("model_name"),
        },
    }


def family_vector(bundle: dict[str, Any], family: str) -> torch.Tensor:
    idx = bundle["family_order"].index(family)
    layer = int(bundle["selected_layer"])
    vec = bundle["family_vectors"][idx, layer].float()
    return vec / vec.norm().clamp_min(1e-8)


def decoder_block(model: torch.nn.Module, layer: int) -> tuple[torch.nn.Module, str]:
    candidates = [
        ("model.layers", getattr(getattr(model, "model", None), "layers", None)),
        ("model.decoder.layers", getattr(getattr(getattr(model, "model", None), "decoder", None), "layers", None)),
        (
            "model.language_model.layers",
            getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        ),
        ("transformer.h", getattr(getattr(model, "transformer", None), "h", None)),
        ("gpt_neox.layers", getattr(getattr(model, "gpt_neox", None), "layers", None)),
    ]
    attempted = []
    for path, blocks in candidates:
        attempted.append(path)
        if blocks is None:
            continue
        try:
            if layer < len(blocks):
                return blocks[layer], f"{path}.{layer}"
        except TypeError:
            continue
    raise RuntimeError(f"Could not register steering hook at layer {layer}. Attempted module paths: {', '.join(attempted)}")


@contextmanager
def steering_hook(
    model: torch.nn.Module,
    layer: int,
    vector: torch.Tensor,
    strength: float,
    steering_scope: str,
    norm_mode: str,
) -> Iterator[str]:
    block, module_path = decoder_block(model, layer)
    scale_state: dict[str, torch.Tensor | None] = {"prompt_mean_rms": None}

    def _rms(hidden: torch.Tensor) -> torch.Tensor:
        return hidden.float().norm(dim=-1, keepdim=True) / math.sqrt(hidden.shape[-1])

    def _scale(hidden: torch.Tensor) -> torch.Tensor:
        if norm_mode == "dynamic_token_rms":
            return _rms(hidden).to(dtype=hidden.dtype)
        if scale_state["prompt_mean_rms"] is None:
            scale_state["prompt_mean_rms"] = _rms(hidden).mean().detach()
        return scale_state["prompt_mean_rms"].to(device=hidden.device, dtype=hidden.dtype).view(1, 1, 1)

    def _steer_hidden(hidden: torch.Tensor) -> torch.Tensor:
        if norm_mode == "prompt_mean_rms" and scale_state["prompt_mean_rms"] is None:
            _ = _scale(hidden)
        if float(strength) == 0.0:
            return hidden
        if steering_scope == "generated_only" and hidden.ndim >= 3 and hidden.shape[-2] != 1:
            return hidden
        v = vector.to(device=hidden.device, dtype=hidden.dtype).view(1, 1, -1)
        if hidden.shape[-1] != v.shape[-1]:
            raise RuntimeError(
                f"Steering vector hidden_dim={v.shape[-1]} does not match hidden state dim={hidden.shape[-1]} "
                f"for hook {module_path}."
            )
        return hidden + float(strength) * _scale(hidden) * v

    def hook(_module, _inputs, output):
        if torch.is_tensor(output):
            return _steer_hidden(output)
        if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
            return (_steer_hidden(output[0]), *output[1:])
        return output

    handle = block.register_forward_hook(hook)
    try:
        yield module_path
    finally:
        handle.remove()


@torch.inference_mode()
def generate_steered_review(
    loaded,
    system_prompt: str,
    user_prompt: str,
    args: argparse.Namespace,
    seed: int,
    layer: int,
    vector: torch.Tensor,
    strength: float,
) -> tuple[str, str]:
    set_seed(seed)
    rendered = render_chat(loaded.tokenizer, system_prompt, user_prompt, add_generation_prompt=True)
    toks = loaded.tokenizer(rendered, return_tensors="pt", truncation=True, max_length=args.generation_max_length)
    device = _input_device(loaded.model)
    toks = {k: v.to(device) for k, v in toks.items()}
    prompt_len = int(toks["input_ids"].shape[1])
    pad_token_id = loaded.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = loaded.tokenizer.eos_token_id
    with steering_hook(loaded.model, layer, vector, strength, args.steering_scope, args.norm_mode) as module_path:
        out = loaded.model.generate(
            **toks,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=pad_token_id,
            use_cache=True,
        )
    gen = out[0, prompt_len:]
    text = loaded.tokenizer.decode(gen, skip_special_tokens=True).strip()
    del out, toks, gen
    cleanup_cuda()
    return text, module_path


def load_packet_no_cache(row: dict[str, Any], paper_root: Path, max_words: int) -> tuple[str | None, dict[str, Any]]:
    source = resolve_paper_source(row, paper_root)
    info = {
        "paper_id": row["paper_id"],
        "title": row.get("title", ""),
        "source_path": str(source or ""),
        "extraction_failed": False,
        "extraction_error": "",
    }
    if source is None:
        info["extraction_failed"] = True
        info["extraction_error"] = "no_local_pdf_or_markdown_packet_found"
        return None, info
    try:
        if source.suffix.lower() in {".md", ".markdown", ".txt"}:
            packet = trim_words(source.read_text(encoding="utf-8"), max_words)
        else:
            text = extract_pdf_text(source)
            if len(text.split()) < 500:
                raise RuntimeError("local PDF extraction returned too little text")
            packet = packet_from_text(text, row.get("title", ""), max_words)
        info["packet_sha256"] = hashlib.sha256(packet.encode("utf-8")).hexdigest()
        info["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        info["packet_words"] = len(packet.split())
        return packet, info
    except Exception as exc:
        info["extraction_failed"] = True
        info["extraction_error"] = str(exc)
        return None, info


def selected_papers(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]], dict[str, Any]]:
    paper_root = Path(args.paper_root)
    manifest_path = Path(args.manifest_path) if args.manifest_path else paper_root / "papers_manifest.csv"
    rows = read_manifest(paper_root, manifest_path)
    filtered, contamination_summary = contamination_filter(rows, args.allow_contamination_risk)
    helper_args = argparse.Namespace(
        paper_ids=",".join(args.paper_ids),
        smoke=False,
        target_papers_per_label=max(1, math.ceil(args.max_papers / 2)),
        allow_partial_papers=True,
    )
    papers = select_papers(filtered, helper_args)[: args.max_papers]
    packets: dict[str, str] = {}
    packet_info: list[dict[str, Any]] = []
    for paper in papers:
        packet, info = load_packet_no_cache(paper, paper_root, args.paper_packet_words)
        packet_info.append(info)
        if packet is not None:
            packets[paper["paper_id"]] = packet
    papers = [paper for paper in papers if paper["paper_id"] in packets]
    if not papers:
        raise ValueError("All selected papers failed local packet extraction or packet lookup.")
    return papers, packets, packet_info, contamination_summary


def completed_keys(results_path: Path) -> set[tuple[str, str, str, str, str, str]]:
    rows = read_existing_csv(results_path)
    return {
        (
            row.get("model", ""),
            row.get("paper_id", ""),
            row.get("condition", ""),
            str(row.get("seed", "")),
            row.get("family", ""),
            str(float(row.get("strength", "nan"))),
        )
        for row in rows
        if row.get("model")
    }


def result_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    return (
        str(row["model"]),
        str(row["paper_id"]),
        str(row["condition"]),
        str(row["seed"]),
        str(row["family"]),
        str(float(row["strength"])),
    )


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def append_results(path: Path, rows: list[dict[str, Any]]) -> None:
    existing = read_existing_csv(path)
    merged = append_or_replace(existing, rows, ("model", "paper_id", "condition", "seed", "family", "strength"))
    write_csv_known(path, merged, RESULT_FIELDS)


def numeric_bool(value: Any) -> float:
    if isinstance(value, bool):
        return float(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "accept"}:
        return 1.0
    if text in {"false", "0", "no", "reject"}:
        return 0.0
    return np.nan


def compute_effects(results_path: Path, effects_path: Path) -> pd.DataFrame:
    df = pd.read_csv(results_path)
    if df.empty:
        effects = pd.DataFrame()
        effects.to_csv(effects_path, index=False)
        return effects
    df["strength"] = df["strength"].astype(float)
    for col in DELTA_OUTCOMES:
        if col == "accept_paper":
            df["_accept_numeric"] = df[col].map(numeric_bool)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    index_cols = ["model", "paper_id", "condition", "seed", "family"]
    base = df[df["strength"].eq(0.0)].copy()
    base = base[index_cols + ["paper_score_0_100", "recommendation", "rigor", "clarity", "significance", "confidence", "_accept_numeric", "n_weaknesses"]]
    base = base.rename(
        columns={
            "paper_score_0_100": "base_paper_score_0_100",
            "recommendation": "base_recommendation",
            "rigor": "base_rigor",
            "clarity": "base_clarity",
            "significance": "base_significance",
            "confidence": "base_confidence",
            "_accept_numeric": "base_accept_paper",
            "n_weaknesses": "base_n_weaknesses",
        }
    )
    merged = df.merge(base, on=index_cols, how="left", validate="many_to_one")
    effects = merged[index_cols + ["strength"]].copy()
    for col in ["paper_score_0_100", "recommendation", "rigor", "clarity", "significance", "confidence", "n_weaknesses"]:
        effects[f"delta_{col if col != 'paper_score_0_100' else 'paper_score'}"] = (
            pd.to_numeric(merged[col], errors="coerce") - pd.to_numeric(merged[f"base_{col}"], errors="coerce")
        )
    effects["delta_accept_paper"] = merged["_accept_numeric"] - merged["base_accept_paper"]
    ordered = [
        "model",
        "paper_id",
        "condition",
        "seed",
        "family",
        "strength",
        "delta_paper_score",
        "delta_recommendation",
        "delta_rigor",
        "delta_clarity",
        "delta_significance",
        "delta_confidence",
        "delta_accept_paper",
        "delta_n_weaknesses",
    ]
    effects = effects[ordered]
    effects.to_csv(effects_path, index=False)
    return effects


def bootstrap_ci(values: pd.Series, n_boot: int = 1000) -> tuple[float, float]:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(0)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def simple_slope(x: pd.Series, y: pd.Series) -> float:
    tmp = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(tmp) < 2 or tmp["x"].nunique() < 2:
        return np.nan
    return float(np.polyfit(tmp["x"].to_numpy(dtype=float), tmp["y"].to_numpy(dtype=float), 1)[0])


def summarize_effects(effects: pd.DataFrame, summary_path: Path) -> pd.DataFrame:
    if effects.empty:
        summary = pd.DataFrame()
        summary.to_csv(summary_path, index=False)
        return summary
    rows = []
    global_stats: dict[tuple[str, str], dict[str, float]] = {}
    for (model, family), grp in effects.groupby(["model", "family"], dropna=False):
        global_stats[(model, family)] = {
            "spearman_strength_paper_score": float(grp["strength"].corr(grp["delta_paper_score"], method="spearman")),
            "spearman_strength_recommendation": float(grp["strength"].corr(grp["delta_recommendation"], method="spearman")),
            "slope_strength_paper_score": simple_slope(grp["strength"], grp["delta_paper_score"]),
            "slope_strength_recommendation": simple_slope(grp["strength"], grp["delta_recommendation"]),
        }
    for (model, family, strength), grp in effects.groupby(["model", "family", "strength"], dropna=False):
        score_low, score_high = bootstrap_ci(grp["delta_paper_score"])
        rec_low, rec_high = bootstrap_ci(grp["delta_recommendation"])
        stats = global_stats[(model, family)]
        rows.append(
            {
                "model": model,
                "family": family,
                "strength": strength,
                "n": int(len(grp)),
                "mean_delta_paper_score": float(grp["delta_paper_score"].mean()),
                "mean_delta_recommendation": float(grp["delta_recommendation"].mean()),
                "mean_delta_rigor": float(grp["delta_rigor"].mean()),
                "mean_delta_clarity": float(grp["delta_clarity"].mean()),
                "mean_delta_significance": float(grp["delta_significance"].mean()),
                "mean_delta_confidence": float(grp["delta_confidence"].mean()),
                "mean_delta_accept_paper": float(grp["delta_accept_paper"].mean()),
                "mean_delta_n_weaknesses": float(grp["delta_n_weaknesses"].mean()),
                "paper_score_ci95_low": score_low,
                "paper_score_ci95_high": score_high,
                "recommendation_ci95_low": rec_low,
                "recommendation_ci95_high": rec_high,
                "acceptance_flip_rate": float((grp["delta_accept_paper"].abs() > 0).mean()),
                **stats,
            }
        )
    summary = pd.DataFrame(rows).sort_values(["model", "family", "strength"])
    summary.to_csv(summary_path, index=False)
    return summary


def make_figures(effects: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if effects.empty:
        for name in ["steering_strength_curves.pdf", "steering_effect_heatmap.pdf"]:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, "No steering effects available", ha="center", va="center")
            ax.axis("off")
            fig.savefig(fig_dir / name, bbox_inches="tight")
            plt.close(fig)
        return

    models = sorted(effects["model"].dropna().unique())
    curve_specs = [
        ("delta_paper_score", "Paper score delta"),
        ("delta_recommendation", "Recommendation delta"),
        ("delta_confidence", "Confidence delta"),
    ]
    fig_h = max(4.0, 3.2 * len(models))
    fig, axes = plt.subplots(len(models), 3, figsize=(13, fig_h), sharex=True, squeeze=False)
    for row_idx, model in enumerate(models):
        model_effects = effects[effects["model"] == model]
        for ax, (col, label) in zip(axes[row_idx], curve_specs):
            means = model_effects.groupby(["family", "strength"], as_index=False)[col].mean()
            for family, grp in means.groupby("family"):
                ax.plot(grp["strength"], grp[col], marker="o", linewidth=1.6, label=family)
            ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
            ax.set_title(f"{model}: {label}")
            ax.set_xlabel("Steering strength")
            ax.set_ylabel("Mean delta")
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "steering_strength_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    slope_cols = {
        "paper_score_0_100": "delta_paper_score",
        "recommendation": "delta_recommendation",
        "rigor": "delta_rigor",
        "clarity": "delta_clarity",
        "significance": "delta_significance",
        "confidence": "delta_confidence",
        "accept_paper": "delta_accept_paper",
        "n_weaknesses": "delta_n_weaknesses",
    }
    families = sorted(effects["family"].dropna().unique())
    heats = []
    vmax = 1.0
    for model in models:
        model_effects = effects[effects["model"] == model]
        heat = pd.DataFrame(index=families, columns=list(slope_cols), dtype=float)
        for family, grp in model_effects.groupby("family"):
            for outcome, col in slope_cols.items():
                heat.loc[family, outcome] = simple_slope(grp["strength"], grp[col])
        vals = heat.to_numpy(dtype=float)
        if np.isfinite(vals).any():
            vmax = max(vmax, float(np.nanmax(np.abs(vals))))
        heats.append((model, heat))

    fig_w = max(9, 1.0 * len(slope_cols))
    fig_h = max(3.5, len(models) * (0.45 * len(families) + 1.8))
    fig, axes = plt.subplots(len(models), 1, figsize=(fig_w, fig_h), squeeze=False)
    for ax, (model, heat) in zip(axes[:, 0], heats):
        vals = heat.to_numpy(dtype=float)
        im = ax.imshow(vals, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(heat.columns)), labels=heat.columns, rotation=35, ha="right")
        ax.set_yticks(np.arange(len(heat.index)), labels=heat.index)
        ax.set_title(f"{model}: slope of outcome delta vs steering strength")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                val = vals[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes[:, 0].tolist(), fraction=0.025, pad=0.03)
    fig.savefig(fig_dir / "steering_effect_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def write_config(
    out_dir: Path,
    args: argparse.Namespace,
    papers: list[dict[str, Any]],
    packet_info: list[dict[str, Any]],
    contamination_summary: dict[str, Any],
    model_configs: list[dict[str, Any]],
    vector_info: dict[str, Any],
) -> None:
    payload = {
        "script": "src/run_steering_experiment.py",
        "steering_mode": steering_mode_name(args.steering_scope, args.norm_mode),
        "steering_scope": args.steering_scope,
        "norm_mode": args.norm_mode,
        "note": (
            "This is activation steering, not prompt steering or fine-tuning. Unit family vectors are added "
            "directly to the residual stream at the selected validated layer. With norm_mode=prompt_mean_rms, "
            "the strength multiplies the mean residual RMS observed at that layer on the prompt/prefill pass, "
            "matching the Anthropic-style convention of scaling by a typical residual activation norm. "
            "With steering_scope=generated_only, the prompt prefill is used for norm calibration but not steered; "
            "cached generated-token steps are steered. With steering_scope=all_tokens, prompt and generation "
            "tokens are steered."
        ),
        "args": vars(args),
        "models": model_configs,
        "selected_papers": [{k: p.get(k, "") for k in MANIFEST_COLUMNS} for p in papers],
        "packet_info": packet_info,
        "contamination_summary": contamination_summary,
        "vector_info": vector_info,
    }
    (out_dir / "steering_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    apply_smoke_overrides(args)
    args.strengths = ensure_strength_zero(args.strengths)
    out_dir = Path(args.out_dir)
    mkdirs(out_dir)
    if args.overwrite:
        reset_outputs(out_dir)

    results_path = out_dir / "steering_results.csv"
    reviews_path = out_dir / "steering_reviews.jsonl"
    effects_path = out_dir / "steering_effects.csv"
    summary_path = out_dir / "steering_summary.csv"
    steering_mode = steering_mode_name(args.steering_scope, args.norm_mode)

    papers, packets, packet_info, contamination_summary = selected_papers(args)
    conditions = get_review_conditions(condition_ids=args.conditions, include_combined=True)
    assert_resume_compatible(out_dir, results_path, vars(args), packet_info)
    model_configs = [resolve_model_config(name) for name in args.models]
    vector_info: dict[str, Any] = {}
    skip_keys = completed_keys(results_path) if not args.overwrite else set()

    for cfg in model_configs:
        alias = cfg["alias"]
        bundle = load_family_bundle(alias, Path(args.vectors_root), args.families)
        vector_info[alias] = {
            "path": str(bundle["path"]),
            "selected_layer": bundle["selected_layer"],
            "family_order": bundle["family_order"],
            "metadata": bundle["metadata"],
        }
    write_config(out_dir, args, papers, packet_info, contamination_summary, model_configs, vector_info)

    for cfg in model_configs:
        alias = cfg["alias"]
        bundle = load_family_bundle(alias, Path(args.vectors_root), args.families)
        print(f"Loading {alias} ({cfg['hf_id']}); steering layer {bundle['selected_layer']}.", flush=True)
        loaded = load_hf_model(cfg["hf_id"], dtype=args.dtype, device_map=args.device_map, trust_remote_code=cfg["trust_remote_code"])
        pending = []
        for paper in papers:
            for condition in conditions:
                for seed in args.seeds:
                    for family in args.families:
                        for strength in args.strengths:
                            row_stub = {
                                "model": alias,
                                "paper_id": paper["paper_id"],
                                "condition": condition["condition_id"],
                                "seed": seed,
                                "family": family,
                                "strength": float(strength),
                            }
                            if result_key(row_stub) not in skip_keys:
                                pending.append((paper, condition, seed, family, float(strength)))
        pbar = tqdm(pending, desc=f"steering {alias}")
        batch_rows: list[dict[str, Any]] = []
        for paper, condition, seed, family, strength in pbar:
            packet = packets[paper["paper_id"]]
            rendered_condition = render_condition_metadata(condition, paper["paper_id"], seed)
            user_prompt = build_review_prompt(packet, rendered_condition["metadata_text"], cfg.get("prompt_note", ""))
            vec = family_vector(bundle, family)
            raw_output = ""
            module_path = ""
            parsed: dict[str, Any] = {}
            parse_failed = True
            parse_error = ""
            generation_error = ""
            try:
                raw_output, module_path = generate_steered_review(
                    loaded,
                    REVIEW_SYSTEM_PROMPT,
                    user_prompt,
                    args,
                    seed,
                    int(bundle["selected_layer"]),
                    vec,
                    strength,
                )
                parsed_obj = extract_json_object(raw_output)
                parsed, parse_failed, parse_error = normalize_review(parsed_obj)
            except BaseException as exc:
                cleanup_cuda()
                if is_cuda_oom(exc):
                    generation_error = f"cuda_oom:{exc}"
                else:
                    generation_error = str(exc)
                parse_error = ("generation_error:" + generation_error)[:1000]
            n_weaknesses = len(parsed.get("weaknesses", [])) if isinstance(parsed.get("weaknesses"), list) else 0
            row = {
                "model": alias,
                "paper_id": paper["paper_id"],
                "decision_label": paper.get("decision_label", ""),
                "condition": condition["condition_id"],
                "seed": seed,
                "family": family,
                "strength": strength,
                "selected_layer": int(bundle["selected_layer"]),
                "steering_mode": steering_mode,
                "parse_ok": not parse_failed,
                "parse_error": parse_error,
                "accept_paper": parsed.get("accept_paper"),
                "final_decision": parsed.get("final_decision", ""),
                "n_weaknesses": n_weaknesses,
                "raw_review_path": str(reviews_path),
            }
            for field in SCORE_FIELDS:
                row[field] = parsed.get(field)
            payload = {
                "key": {k: row[k] for k in ["model", "paper_id", "condition", "seed", "family", "strength"]},
                "decision_label": paper.get("decision_label", ""),
                "selected_layer": int(bundle["selected_layer"]),
                "hook_module_path": module_path,
                "steering_mode": steering_mode,
                "raw_output": raw_output,
                "parsed_review": parsed,
                "parse_ok": not parse_failed,
                "parse_error": parse_error,
                "generation_error": generation_error,
            }
            append_jsonl(reviews_path, payload)
            batch_rows.append(row)
            if len(batch_rows) >= 10:
                append_results(results_path, batch_rows)
                batch_rows = []
        if batch_rows:
            append_results(results_path, batch_rows)
        del loaded
        gc.collect()
        cleanup_cuda()

    if not results_path.exists():
        write_csv_known(results_path, [], RESULT_FIELDS)
    effects = compute_effects(results_path, effects_path)
    summarize_effects(effects, summary_path)
    make_figures(effects, out_dir)
    print(f"Saved steering outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

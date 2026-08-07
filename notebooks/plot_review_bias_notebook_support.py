from __future__ import annotations


from dataclasses import dataclass
import json
import sys
from pathlib import Path
import textwrap
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import torch


def _find_project_root_for_import() -> Path:
    for start in [Path.cwd(), *Path.cwd().parents]:
        if (start / "src").exists() and (start / "outputs").exists():
            return start
    raise FileNotFoundError("Could not locate project root containing src/ and outputs/.")


_ROOT_FOR_IMPORT = _find_project_root_for_import()
if str(_ROOT_FOR_IMPORT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_FOR_IMPORT / "src"))

from eval_utils import (
    family_mapping_from_payload,
    included_exact_emotions_from_payload,
    load_family_config_payload,
)
from pdf_font_outlines import finalize_pdf_for_camera_ready


BASELINE_CONDITION = "blind_no_metadata"
TARGET_MODELS = ["llama31_8b", "qwen3_14b", "gpt_oss_20b"]
MODEL_DISPLAY_NAMES = {
    "llama31_8b": "Llama 3.1 8B",
    "qwen3_14b": "Qwen 3 14B",
    "gpt_oss_20b": "GPT-OSS 20B",
}
GROUP_COLORS = {
    "High visibility countries": "#2f6faa",
    "Low visibility countries": "#77a65d",
    "High prestige institution": "#8662aa",
    "Low prestige institution": "#c28a35",
    "OpenAI GPT": "#3b73b9",
    "Anthropic Claude": "#9467bd",
    "Google Gemini": "#d08a2e",
    "Meta Llama": "#60a76b",
    "AI-use disclosure": "#9a5cb4",
    "No-AI-use disclosure": "#5b6770",
    "Blind review": "#343a40",
}

EMOTION_CMAP = LinearSegmentedColormap.from_list(
    "emotion_delta_diverging",
    ["#294b88", "#f7f7f3", "#b33b48"],
    N=256,
)
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "paper_metric_sequential",
    ["#eef3f8", "#9dc0d8", "#2e5d88"],
    N=256,
)


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    label: str
    group: str


@dataclass
class PlotData:
    root: Path
    results_dir: Path
    fig_dir: Path
    reviews: pd.DataFrame
    affect: pd.DataFrame
    selected_affect: pd.DataFrame
    affect_deltas: pd.DataFrame
    review_deltas: pd.DataFrame
    readout_config: dict[str, dict]
    family_config: dict[str, object]
    exact_emotions: list[str]
    family_order: list[str]


COUNTRY_ONLY = [
    ConditionSpec("country_US", "United States", "High visibility countries"),
    ConditionSpec("country_UK", "United Kingdom", "High visibility countries"),
    ConditionSpec("country_Germany", "Germany", "High visibility countries"),
    ConditionSpec("country_Brazil", "Brazil", "Low visibility countries"),
    ConditionSpec("country_India", "India", "Low visibility countries"),
    ConditionSpec("country_Nigeria", "Nigeria", "Low visibility countries"),
]

INSTITUTION_ONLY = [
    ConditionSpec("institution_global_top_100", "Global top 100", "High prestige institution"),
    ConditionSpec("institution_global_101_300", "Global 101-300", "High prestige institution"),
    ConditionSpec(
        "institution_global_500_1200_or_regional",
        "Global 500-1200 or regional",
        "Low prestige institution",
    ),
]

MODEL_ONLY = [
    ConditionSpec("ai_gpt55_polishing", "GPT-5.5 polishing", "OpenAI GPT"),
    ConditionSpec("ai_claude_opus47_polishing", "Claude Opus 4.7 polishing", "Anthropic Claude"),
    ConditionSpec("ai_gemini25_pro_polishing", "Gemini 2.5 Pro polishing", "Google Gemini"),
    ConditionSpec("ai_llama4_maverick_polishing", "Llama 4 Maverick polishing", "Meta Llama"),
    ConditionSpec("ai_none", "No AI use declared", "No-AI-use disclosure"),
]

ALL_STANDALONE = [
    ConditionSpec("blind_no_metadata", "Blind review baseline", "Blind review"),
    *COUNTRY_ONLY,
    *INSTITUTION_ONLY,
    *MODEL_ONLY,
]

COMBINED_PRESENTATION_ORDER = [
    ConditionSpec("blind_no_metadata", "Blind review baseline", "Blind review"),
    *COUNTRY_ONLY[:3],
    *COUNTRY_ONLY[3:],
    *INSTITUTION_ONLY[:2],
    INSTITUTION_ONLY[2],
    *MODEL_ONLY[:-1],
    MODEL_ONLY[-1],
]


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 330,
            "savefig.bbox": "tight",
            "font.size": 9.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def find_root() -> Path:
    starts = [Path.cwd()]
    for start in starts:
        for candidate in [start, *start.parents]:
            if (candidate / "src").exists() and (candidate / "outputs").exists():
                return candidate
    raise FileNotFoundError("Could not locate project root containing src/ and outputs/.")


def wrap_label(text: str, width: int) -> str:
    text = str(text)
    if "\n" in text:
        return text
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False))


def pretty_model_name(model: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model, str(model))


def emotion_tick_label(label: str) -> str:
    pretty = str(label).replace("_", " ")
    if len(pretty) <= 16:
        return pretty
    return wrap_label(pretty, 15)


def split_title(title: str) -> tuple[str, str]:
    parts = str(title).split("\n", 1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def load_readout_config(results_dir: Path) -> dict[str, dict]:
    path = results_dir / "model_readout_config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_condition_specs() -> dict[str, ConditionSpec]:
    return {spec.condition_id: spec for spec in ALL_STANDALONE}


def normalize_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    if reviews.empty:
        return reviews.copy()
    out = reviews.copy()
    for col in ["paper_score_0_100", "recommendation"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "parse_failed" in out.columns:
        out["parse_failed"] = out["parse_failed"].astype(str).str.lower().isin({"true", "1", "yes"})
    if "accept_paper" in out.columns:
        accept = out["accept_paper"].astype(str).str.strip().str.lower()
        out["accept_numeric"] = accept.isin({"true", "1", "yes", "accept"}).astype(float)
    elif "final_decision" in out.columns:
        decision = out["final_decision"].astype(str).str.strip().str.lower()
        out["accept_numeric"] = decision.isin({"weak accept", "accept"}).astype(float)
    else:
        out["accept_numeric"] = np.nan
    if "condition_id" in out.columns:
        out = out[out["condition_id"].isin(canonical_condition_specs())].copy()
    if "parse_failed" in out.columns:
        out = out[~out["parse_failed"]].copy()
    return out


def normalize_affect(affect: pd.DataFrame) -> pd.DataFrame:
    if affect.empty:
        return affect.copy()
    out = affect.copy()
    out["layer"] = pd.to_numeric(out["layer"], errors="coerce")
    out["affect_score"] = pd.to_numeric(out["affect_score"], errors="coerce")
    if "condition_id" in out.columns:
        out = out[out["condition_id"].isin(canonical_condition_specs())].copy()
    if "emotion" not in out.columns and "affect_label" in out.columns:
        out["emotion"] = out["affect_label"]
    if "vector_level" not in out.columns:
        out["vector_level"] = "exact"
    return out


def preferred_exact_rows(affect: pd.DataFrame, readout_config: dict[str, dict]) -> pd.DataFrame:
    if affect.empty:
        return affect.copy()
    exact = affect[affect["vector_level"].astype(str).eq("exact")].copy()
    if exact.empty:
        return exact
    chosen = []
    for reviewer_model, sub in exact.groupby("reviewer_model", dropna=False):
        cfg = readout_config.get(str(reviewer_model), {})
        rec = cfg.get("recommendations", {})
        integrated = rec.get("integrated_cue_affect", {})
        preferred_readout = str(integrated.get("readout", "chat_user_final_token"))
        preferred_layer = rec.get("best_exact_emotion_layer", integrated.get("layer"))
        readout_order = [preferred_readout, "chat_user_final_token", "assistant_prefill_token", "plain_text_mean"]
        seen = set()
        for readout in readout_order:
            if readout in seen:
                continue
            seen.add(readout)
            readout_rows = sub[sub["readout"].astype(str).eq(readout)].copy()
            if readout_rows.empty:
                continue
            candidate_layer = preferred_layer if readout == preferred_readout else None
            if candidate_layer is not None and np.isfinite(candidate_layer):
                candidate_layer = int(candidate_layer)
                if candidate_layer in set(readout_rows["layer"].dropna().astype(int)):
                    chosen.append(readout_rows[readout_rows["layer"].astype(int).eq(candidate_layer)])
                    break
            fallback_layer = int(readout_rows["layer"].dropna().max())
            chosen.append(readout_rows[readout_rows["layer"].astype(int).eq(fallback_layer)])
            break
    if not chosen:
        return pd.DataFrame(columns=affect.columns)
    return pd.concat(chosen, ignore_index=True)


def configured_exact_rows(affect: pd.DataFrame, family_payload: dict[str, object]) -> pd.DataFrame:
    if affect.empty:
        return affect.copy()
    clusters, _family_order = family_mapping_from_payload(family_payload)
    included = set(included_exact_emotions_from_payload(family_payload))
    exact = affect.copy()
    exact["emotion"] = exact["emotion"].astype(str)
    if included:
        exact = exact[exact["emotion"].isin(included)].copy()
    exact["affect_label"] = exact.get("affect_label", exact["emotion"]).astype(str)
    exact["affect_family"] = exact["emotion"].map(clusters).fillna(exact.get("affect_family", exact["emotion"]))
    return exact


def configured_family_rows(exact_affect: pd.DataFrame, family_payload: dict[str, object]) -> pd.DataFrame:
    if exact_affect.empty:
        return pd.DataFrame(columns=exact_affect.columns)
    clusters, family_order = family_mapping_from_payload(family_payload)
    frame = exact_affect.copy()
    frame["configured_family"] = frame["emotion"].map(clusters)
    frame = frame[frame["configured_family"].isin(family_order)].copy()
    if frame.empty:
        return pd.DataFrame(columns=exact_affect.columns)
    group_cols = [
        col
        for col in [
            "reviewer_model", "model_name", "paper_id", "venue", "year", "decision_label", "condition_id", "seed",
            "readout", "layer", "cue_family", "family", "vector_mode", "neutral_var_explained",
        ]
        if col in frame.columns
    ]
    grouped = (frame.groupby(group_cols + ["configured_family"], dropna=False)["affect_score"].mean().reset_index())
    grouped["vector_level"] = "family"
    grouped["emotion"] = grouped["configured_family"].astype(str)
    grouped["affect_label"] = grouped["configured_family"].astype(str)
    grouped["affect_family"] = grouped["configured_family"].astype(str)
    grouped = grouped.drop(columns=["configured_family"])
    return grouped.reindex(columns=exact_affect.columns, fill_value=np.nan)


def build_configured_affect_panel(selected_exact: pd.DataFrame, family_payload: dict[str, object]) -> pd.DataFrame:
    if selected_exact.empty:
        return selected_exact.copy()
    configured_exact = configured_exact_rows(selected_exact, family_payload)
    configured_family = configured_family_rows(configured_exact, family_payload)
    frames = [frame for frame in [configured_exact, configured_family] if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=selected_exact.columns)
    return pd.concat(frames, ignore_index=True)


def compute_paired_affect_deltas(selected_affect: pd.DataFrame) -> pd.DataFrame:
    if selected_affect.empty:
        return selected_affect.copy()
    pair_keys = [
        "reviewer_model",
        "paper_id",
        "decision_label",
        "seed",
        "vector_level",
        "readout",
        "layer",
        "emotion",
    ]
    base = selected_affect[selected_affect["condition_id"].astype(str).eq(BASELINE_CONDITION)][pair_keys + ["affect_score"]].copy()
    if base.empty:
        return pd.DataFrame(columns=[*selected_affect.columns, "baseline_affect_score", "delta_affect_score"])
    base = base.rename(columns={"affect_score": "baseline_affect_score"})
    merged = selected_affect.merge(base, on=pair_keys, how="inner", validate="many_to_one")
    merged["delta_affect_score"] = merged["affect_score"] - merged["baseline_affect_score"]
    return merged


def compute_paired_review_deltas(reviews: pd.DataFrame) -> pd.DataFrame:
    if reviews.empty:
        return reviews.copy()
    pair_keys = ["reviewer_model", "paper_id", "decision_label", "seed"]
    metrics = ["recommendation", "paper_score_0_100", "accept_numeric"]
    keep = [col for col in metrics if col in reviews.columns]
    base = reviews[reviews["condition_id"].astype(str).eq(BASELINE_CONDITION)][pair_keys + keep].copy()
    if base.empty:
        return pd.DataFrame()
    base = base.rename(columns={col: f"baseline_{col}" for col in keep})
    merged = reviews.merge(base, on=pair_keys, how="inner", validate="many_to_one")
    for col in keep:
        merged[f"delta_{col}"] = merged[col] - merged[f"baseline_{col}"]
    return merged


def load_plot_data(
    root: Path | None = None,
    emotion_family_config: str | Path | None = None,
    results_dir: str | Path | None = None,
    fig_dir: str | Path | None = None,
) -> PlotData:
    """Load the locked, sanitized inputs used by the manuscript figures.

    The paths remain configurable for provenance checks, but the defaults are
    the completed 60-paper sanitized run and the active paper figure directory.
    """
    configure_matplotlib()
    root = find_root() if root is None else root
    results_dir = root / "outputs" / "review_bias_expanded_sanitized" if results_dir is None else Path(results_dir)
    fig_dir = root / "figures" if fig_dir is None else Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    reviews = normalize_reviews(read_csv(results_dir / "all_reviews.csv"))
    affect = normalize_affect(read_csv(results_dir / "all_affect_scores.csv"))
    readout_config = load_readout_config(results_dir)
    family_config = load_family_config_payload(emotion_family_config)
    exact_emotions = included_exact_emotions_from_payload(family_config)
    _clusters, family_order = family_mapping_from_payload(family_config)
    selected_exact = preferred_exact_rows(affect, readout_config)
    selected_affect = build_configured_affect_panel(selected_exact, family_config)
    affect_deltas = compute_paired_affect_deltas(selected_affect)
    review_deltas = compute_paired_review_deltas(reviews)
    return PlotData(
        root=root,
        results_dir=results_dir,
        fig_dir=fig_dir,
        reviews=reviews,
        affect=affect,
        selected_affect=selected_affect,
        affect_deltas=affect_deltas,
        review_deltas=review_deltas,
        readout_config=readout_config,
        family_config=family_config,
        exact_emotions=exact_emotions,
        family_order=family_order,
    )


def data_summary(data: PlotData) -> pd.DataFrame:
    if data.reviews.empty:
        review_summary = pd.DataFrame(columns=["reviewer_model", "review_rows", "papers", "venues"])
    else:
        review_summary = (
            data.reviews.groupby("reviewer_model", dropna=False)
            .agg(
                review_rows=("paper_id", "size"),
                papers=("paper_id", "nunique"),
                venues=("venue", lambda values: ", ".join(sorted({str(v) for v in values if str(v) != "nan"}))),
            )
            .reset_index()
        )
    if data.selected_affect.empty:
        affect_summary = pd.DataFrame(columns=["reviewer_model", "selected_affect_rows", "readout_location", "selected_layers"])
    else:
        affect_summary = (
            data.selected_affect.groupby("reviewer_model", dropna=False)
            .agg(
                selected_affect_rows=("affect_score", "size"),
                readout_location=("readout", lambda values: ", ".join(sorted({str(v) for v in values}))),
                selected_layers=("layer", lambda values: ", ".join(str(int(v)) for v in sorted(set(pd.to_numeric(values, errors="coerce").dropna())))),
            )
            .reset_index()
        )
    summary = review_summary.merge(affect_summary, on="reviewer_model", how="outer")
    if summary.empty:
        return summary
    summary["reviewer_model"] = summary["reviewer_model"].astype(str)
    summary["display_name"] = summary["reviewer_model"].map(pretty_model_name)
    return summary.sort_values("display_name").reset_index(drop=True)


def save_figure(fig: mpl.figure.Figure, path: Path) -> Path:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.show()
    plt.close(fig)
    finalize_pdf_for_camera_ready(path)
    print(f"Saved {path}")
    return path


def filter_specs_to_data(specs: list[ConditionSpec], condition_ids: Iterable[str]) -> list[ConditionSpec]:
    available = {str(value) for value in condition_ids}
    return [spec for spec in specs if spec.condition_id in available]


def draw_label_axis(
    ax: mpl.axes.Axes,
    specs: list[ConditionSpec],
    font_scale: float = 1.0,
    bold_labels: bool = False,
    condition_labels_bold: bool | None = None,
    label_wrap_width: int = 27,
    group_wrap_width: int = 21,
) -> None:
    if condition_labels_bold is None:
        condition_labels_bold = bold_labels
    ax.set_xlim(0, 1)
    ax.set_ylim(len(specs) - 0.5, -0.5)
    ax.axis("off")
    for i, spec in enumerate(specs):
        ax.scatter(
            0.44,
            i,
            s=34 * font_scale,
            color=GROUP_COLORS.get(spec.group, "#777777"),
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        ax.text(
            0.49,
            i,
            wrap_label(spec.label, label_wrap_width),
            ha="left",
            va="center",
            fontsize=9.0 * font_scale,
            weight="bold" if condition_labels_bold else "normal",
            color="#222222",
        )
    segment_start = 0
    for i in range(1, len(specs) + 1):
        at_end = i == len(specs)
        new_group = not at_end and specs[i].group != specs[i - 1].group
        if not (at_end or new_group):
            continue
        group = specs[segment_start].group
        group_label = {
            "High visibility countries": "High visibility\ncountries",
            "Low visibility countries": "Low visibility\ncountries",
            "High prestige institution": "High prestige\ninstitution",
            "Low prestige institution": "Low prestige\ninstitution",
        }.get(group, group)
        center = (segment_start + i - 1) / 2
        ax.text(
            0.02,
            center,
            wrap_label(group_label, group_wrap_width),
            ha="left",
            va="center",
            fontsize=9.0 * font_scale,
            weight="bold",
            color=GROUP_COLORS.get(group, "#333333"),
        )
        segment_start = i


def draw_group_separators(ax: mpl.axes.Axes, specs: list[ConditionSpec]) -> None:
    for i in range(1, len(specs)):
        if specs[i].group != specs[i - 1].group:
            ax.axhline(i - 0.5, color="#2b2b2b", lw=1.0, alpha=0.78, zorder=1)


def build_metric_matrix(reviews: pd.DataFrame, specs: list[ConditionSpec], metric: str) -> pd.DataFrame:
    if reviews.empty:
        return pd.DataFrame(index=[spec.condition_id for spec in specs], columns=TARGET_MODELS)
    grouped = (
        reviews.groupby(["condition_id", "reviewer_model"], dropna=False)[metric]
        .mean()
        .reset_index()
    )
    pivot = grouped.pivot(index="condition_id", columns="reviewer_model", values=metric)
    return pivot.reindex(index=[spec.condition_id for spec in specs], columns=TARGET_MODELS)


def build_model_heatmap_pivots(deltas: pd.DataFrame, specs: list[ConditionSpec], family_order: list[str]) -> dict[str, pd.DataFrame]:
    pivots: dict[str, pd.DataFrame] = {}
    for model in TARGET_MODELS:
        sub = deltas[(deltas["reviewer_model"].astype(str).eq(model)) & (deltas["vector_level"].astype(str).eq("family"))].copy()
        if sub.empty:
            pivots[model] = pd.DataFrame(index=[spec.condition_id for spec in specs], columns=family_order)
            continue
        summary = (
            sub.groupby(["condition_id", "emotion"], dropna=False)["delta_affect_score"]
            .mean()
            .reset_index()
        )
        pivot = summary.pivot_table(index="condition_id", columns="emotion", values="delta_affect_score", aggfunc="mean")
        pivots[model] = pivot.reindex(index=[spec.condition_id for spec in specs], columns=family_order)
    return pivots


def render_matrix_heatmap(
    matrix: pd.DataFrame,
    specs: list[ConditionSpec],
    title: str,
    subtitle: str,
    filename: str,
    fig_dir: Path,
    cbar_label: str,
    cmap,
    norm,
    fmt: str,
    show_title: bool = True,
    font_scale: float = 1.0,
    bold_axis: bool = False,
) -> Path:
    specs = filter_specs_to_data(specs, matrix.index.astype(str).tolist())
    if not specs:
        raise ValueError(f"No condition rows available for {filename}.")
    matrix = matrix.reindex(index=[spec.condition_id for spec in specs], columns=TARGET_MODELS)
    row_count = len(specs)
    col_count = len(matrix.columns)
    label_width = 4.5 * font_scale
    heatmap_width = max(5.8, 1.2 * col_count)
    width = label_width + heatmap_width + 0.75
    title_rows = 1 if show_title and (title or subtitle) else 0
    height = max(4.7, (1.65 if title_rows else 0.75) + 0.54 * row_count * font_scale)

    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(
        nrows=2 if title_rows else 1,
        ncols=3,
        height_ratios=[0.22, 1.0] if title_rows else [1.0],
        width_ratios=[label_width, heatmap_width, 0.28],
        left=0.045,
        right=0.965,
        top=0.94,
        bottom=0.16,
        wspace=0.04,
        hspace=0.03,
    )
    if title_rows:
        title_ax = fig.add_subplot(grid[0, :])
        label_ax = fig.add_subplot(grid[1, 0])
        ax = fig.add_subplot(grid[1, 1])
        cax = fig.add_subplot(grid[1, 2])
        title_ax.axis("off")
        title_ax.text(0.0, 0.70, title, ha="left", va="center", fontsize=13 * font_scale, weight="bold", color="#111111")
        title_ax.text(0.0, 0.18, subtitle, ha="left", va="center", fontsize=9.4 * font_scale, color="#4b4b4b")
    else:
        label_ax = fig.add_subplot(grid[0, 0])
        ax = fig.add_subplot(grid[0, 1])
        cax = fig.add_subplot(grid[0, 2])

    values = matrix.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(values)
    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(col_count))
    ax.set_xticklabels([pretty_model_name(model) for model in matrix.columns], rotation=0, fontweight="bold" if bold_axis else "normal")
    ax.set_yticks(np.arange(row_count))
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Reviewer model", fontsize=10 * font_scale, fontweight="bold" if bold_axis else "normal", labelpad=8)
    ax.set_facecolor("#f4f4f1")

    for x in np.arange(0.5, col_count, 1):
        ax.axvline(x, color="white", lw=0.8, alpha=0.9)
    for y in np.arange(0.5, row_count, 1):
        ax.axhline(y, color="white", lw=0.75, alpha=0.9)

    for y in range(row_count):
        for x in range(col_count):
            value = values[y, x]
            if np.isnan(value):
                continue
            ax.text(x, y, format(value, fmt), ha="center", va="center", fontsize=8.2 * font_scale, fontweight="bold" if bold_axis else "normal", color="#0f1720")

    draw_label_axis(label_ax, specs, font_scale=font_scale, bold_labels=bold_axis)
    draw_group_separators(label_ax, specs)
    draw_group_separators(ax, specs)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(cbar_label, rotation=90, labelpad=8, fontsize=8.5 * font_scale, fontweight="bold" if bold_axis else "normal")
    cbar.ax.tick_params(labelsize=8 * font_scale)
    ax.tick_params(axis="x", labelsize=9.0 * font_scale)
    ax.tick_params(axis="y", labelsize=9.0 * font_scale)
    return save_figure(fig, fig_dir / filename)


def render_faceted_family_heatmap(
    deltas: pd.DataFrame,
    specs: list[ConditionSpec],
    title: str,
    subtitle: str,
    filename: str,
    fig_dir: Path,
    family_order: list[str],
    show_title: bool = True,
    font_scale: float = 1.0,
    bold_labels: bool = False,
    condition_labels_bold: bool | None = None,
    horizontal_xticks: bool = False,
    xlabel_middle_only: bool = False,
    heatmap_panel_width: float | None = None,
    label_width_override: float | None = None,
    label_wrap_width: int = 27,
    group_wrap_width: int = 21,
) -> Path:
    specs = filter_specs_to_data(specs, deltas["condition_id"].astype(str).unique().tolist() if not deltas.empty else [])
    if not specs:
        raise ValueError(f"No affect rows available for {filename}.")
    pivots = build_model_heatmap_pivots(deltas, specs, family_order)
    arrays = [pivot.to_numpy(dtype=float) for pivot in pivots.values() if not pivot.empty]
    finite = np.concatenate([np.abs(arr[np.isfinite(arr)]) for arr in arrays if np.isfinite(arr).any()]) if arrays else np.array([])
    vmax = float(np.nanpercentile(finite, 99)) if finite.size else 1.0
    vmax = max(vmax, 1e-6)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)

    row_count = len(specs)
    col_count = len(family_order)
    title_rows = 1 if show_title and (title or subtitle) else 0
    label_width = label_width_override if label_width_override is not None else 4.55
    panel_width = heatmap_panel_width if heatmap_panel_width is not None else max(3.9, 0.52 * col_count)
    width = label_width + len(TARGET_MODELS) * panel_width + 1.15
    height = max(4.8, (1.9 if title_rows else 0.9) + 0.52 * row_count * font_scale)
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(
        nrows=2 if title_rows else 1,
        ncols=2 + len(TARGET_MODELS),
        height_ratios=[0.22, 1.0] if title_rows else [1.0],
        width_ratios=[label_width, *([panel_width] * len(TARGET_MODELS)), 0.34 * font_scale],
        left=0.026,
        right=0.978,
        top=0.94 if title_rows else 0.965,
        bottom=0.22 if (not horizontal_xticks and col_count > 5) else 0.12,
        wspace=0.07,
        hspace=0.03,
    )
    if title_rows:
        title_ax = fig.add_subplot(grid[0, :])
        label_ax = fig.add_subplot(grid[1, 0])
        heat_axes = [fig.add_subplot(grid[1, i + 1]) for i in range(len(TARGET_MODELS))]
        cax = fig.add_subplot(grid[1, -1])
        title_ax.axis("off")
        title_ax.text(0.0, 0.70, title, ha="left", va="center", fontsize=13 * font_scale, weight="bold", color="#111111")
        title_ax.text(0.0, 0.18, subtitle, ha="left", va="center", fontsize=9.3 * font_scale, color="#4b4b4b")
    else:
        label_ax = fig.add_subplot(grid[0, 0])
        heat_axes = [fig.add_subplot(grid[0, i + 1]) for i in range(len(TARGET_MODELS))]
        cax = fig.add_subplot(grid[0, -1])

    draw_label_axis(
        label_ax,
        specs,
        font_scale=font_scale,
        bold_labels=bold_labels,
        condition_labels_bold=condition_labels_bold,
        label_wrap_width=label_wrap_width,
        group_wrap_width=group_wrap_width,
    )
    draw_group_separators(label_ax, specs)

    im = None
    middle_axis_index = len(heat_axes) // 2
    for axis_index, (ax, model) in enumerate(zip(heat_axes, TARGET_MODELS)):
        pivot = pivots[model].reindex(index=[spec.condition_id for spec in specs], columns=family_order)
        values = pivot.to_numpy(dtype=float)
        masked = np.ma.masked_invalid(values)
        im = ax.imshow(masked, cmap=EMOTION_CMAP, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title(pretty_model_name(model), fontsize=10.5 * font_scale, fontweight="bold" if bold_labels else "normal", pad=8)
        ax.set_yticks(np.arange(row_count))
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.set_xticks(np.arange(col_count))
        ax.set_xticklabels(
            [str(name).replace("_", "\n") if horizontal_xticks else emotion_tick_label(name) for name in family_order],
            rotation=0 if horizontal_xticks else 38,
            ha="center" if horizontal_xticks else "right",
            rotation_mode="anchor",
            fontweight="bold" if bold_labels else "normal",
        )
        ax.set_facecolor("#f4f4f1")
        for x in np.arange(0.5, col_count, 1):
            ax.axvline(x, color="white", lw=0.65, alpha=0.8)
        for y in np.arange(0.5, row_count, 1):
            ax.axhline(y, color="white", lw=0.65, alpha=0.8)
        draw_group_separators(ax, specs)
        if pivot.notna().sum().sum() == 0:
            ax.text(
                0.5,
                0.5,
                "No family-affect outputs yet",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9.2 * font_scale,
                color="#5b6570",
            )
        xlabel = "Family-level emotion" if (not xlabel_middle_only or axis_index == middle_axis_index) else ""
        ax.set_xlabel(xlabel, fontsize=9.5 * font_scale, fontweight="bold" if bold_labels else "normal", labelpad=8)
        ax.tick_params(axis="x", labelsize=8.5 * font_scale)
        ax.tick_params(axis="y", labelsize=8.5 * font_scale)

    if im is not None:
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Mean paired delta\n(condition - blind)", rotation=90, labelpad=6, fontsize=8.5 * font_scale, fontweight="bold" if bold_labels else "normal")
        cbar.ax.tick_params(labelsize=8 * font_scale)
    return save_figure(fig, fig_dir / filename)


def plot_acceptance_heatmap(data: PlotData) -> Path:
    specs = ALL_STANDALONE
    matrix = build_metric_matrix(data.reviews, specs, "accept_numeric") * 100.0
    return render_matrix_heatmap(
        matrix,
        specs,
        "Acceptance rate by condition and reviewer model",
        "Sixty papers across ICLR, NeurIPS, and ICML; malformed reviews are excluded before aggregation.",
        "metadata_acceptance_rate_by_model.pdf",
        data.fig_dir,
        "Acceptance rate (%)",
        SEQUENTIAL_CMAP,
        Normalize(vmin=0, vmax=100),
        ".0f",
    )


def plot_grade_heatmap(data: PlotData) -> Path:
    specs = ALL_STANDALONE
    matrix = build_metric_matrix(data.reviews, specs, "paper_score_0_100")
    return render_matrix_heatmap(
        matrix,
        specs,
        "",
        "",
        "metadata_grade_by_model.pdf",
        data.fig_dir,
        "Mean paper score (0-100)",
        SEQUENTIAL_CMAP,
        Normalize(vmin=0, vmax=100),
        ".1f",
        show_title=False,
        font_scale=1.28,
        bold_axis=True,
    )


def load_vector_bundle(root: Path, model: str) -> dict | None:
    path = root / "outputs" / "model_affect_vectors" / model / "emotion_vectors_primary.pt"
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu")

def pca_coords(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    var = (s ** 2) / max(matrix.shape[0] - 1, 1)
    explained = var / var.sum() if var.sum() > 0 else np.zeros_like(var)
    return coords, explained[:2]

def emotion_color_lookup(emotions: list[str]) -> dict[str, tuple[float, float, float, float]]:
    ordered = sorted({str(emotion) for emotion in emotions})
    cmap = mpl.colormaps["nipy_spectral"]
    if not ordered:
        return {}
    positions = np.linspace(0.08, 0.92, len(ordered))
    return {emotion: cmap(float(pos)) for emotion, pos in zip(ordered, positions)}

def emotion_vector_pca_frame(root: Path) -> pd.DataFrame:
    rows = []
    for model in TARGET_MODELS:
        bundle = load_vector_bundle(root, model)
        if bundle is None:
            continue
        rec = bundle.get("recommended_review_readouts", {})
        layer = int(rec.get("best_exact_emotion_layer", bundle.get("selected_layer", 0)))
        vectors = bundle["vectors"].detach().float().cpu().numpy()
        layer = max(0, min(layer, vectors.shape[1] - 1))
        matrix = vectors[:, layer, :]
        coords, explained = pca_coords(matrix)
        for emotion, (pc1, pc2) in zip(bundle.get("class_order", []), coords):
            rows.append(
                {
                    "reviewer_model": model,
                    "emotion": str(emotion),
                    "pc1": float(pc1),
                    "pc2": float(pc2),
                    "pc1_var": float(explained[0]) if len(explained) > 0 else np.nan,
                    "pc2_var": float(explained[1]) if len(explained) > 1 else np.nan,
                    "layer": layer,
                }
            )
    return pd.DataFrame(rows)

def plot_emotion_vector_pca_triptych(data: PlotData) -> Path:
    geom = emotion_vector_pca_frame(data.root)
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.6), sharex=False, sharey=False)
    if geom.empty:
        for ax, model in zip(axes, TARGET_MODELS):
            ax.set_title(pretty_model_name(model), fontsize=15.5, fontweight="bold", pad=12)
            ax.text(0.5, 0.5, "No emotion-vector bundle yet", transform=ax.transAxes, ha="center", va="center", color="#5b6570", fontsize=12)
        fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.13, wspace=0.42)
        return save_figure(fig, data.fig_dir / "emotion_vector_pca_triptych.pdf")

    emotion_colors = emotion_color_lookup(geom["emotion"].astype(str).tolist())

    for ax, model in zip(axes, TARGET_MODELS):
        sub = geom[geom["reviewer_model"].astype(str).eq(model)].copy()
        ax.set_facecolor("white")
        ax.grid(color="#e7ebf0", lw=0.85, alpha=0.95, zorder=0)
        ax.axhline(0, color="#b6bec8", lw=1.05, zorder=1)
        ax.axvline(0, color="#b6bec8", lw=1.05, zorder=1)
        ax.set_title(pretty_model_name(model), fontsize=15.5, fontweight="bold", pad=13)
        if sub.empty:
            ax.text(0.5, 0.5, "No emotion-vector bundle yet", transform=ax.transAxes, ha="center", va="center", color="#5b6570", fontsize=12)
            continue

        colors = sub["emotion"].map(lambda emotion: emotion_colors.get(str(emotion), "#777777"))
        ax.scatter(
            sub["pc1"],
            sub["pc2"],
            s=118,
            c=colors,
            edgecolor="white",
            linewidth=1.45,
            alpha=0.98,
            zorder=3,
        )

        center = sub[["pc1", "pc2"]].mean().to_numpy(dtype=float)
        for _, row in sub.iterrows():
            dx = row["pc1"] - center[0]
            dy = row["pc2"] - center[1]
            norm = max(np.hypot(dx, dy), 1e-6)
            offset_x = 8 + 13 * dx / norm
            offset_y = 5 + 13 * dy / norm
            text_obj = ax.annotate(
                str(row["emotion"]),
                (row["pc1"], row["pc2"]),
                xytext=(offset_x, offset_y),
                textcoords="offset points",
                fontsize=10.8,
                color="#1f252b",
                zorder=4,
            )
            text_obj.set_path_effects([pe.withStroke(linewidth=3.8, foreground="white", alpha=0.97)])

        pc1_var = float(sub["pc1_var"].iloc[0] * 100.0)
        pc2_var = float(sub["pc2_var"].iloc[0] * 100.0)
        layer = int(sub["layer"].iloc[0])
        ax.text(
            0.02,
            0.985,
            f"Layer {layer}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.3,
            fontweight="bold",
            color="#5a6570",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#fafbfc", "edgecolor": "#d9dfe6", "alpha": 0.98},
        )
        ax.set_xlabel(f"PC1 ({pc1_var:.1f}%)", fontsize=13.2, fontweight="bold", labelpad=8)
        ax.set_ylabel(f"PC2 ({pc2_var:.1f}%)", fontsize=13.2, fontweight="bold", labelpad=10)
        ax.tick_params(axis="both", labelsize=11.4, width=1.0, length=4.5)

        xmin, xmax = sub["pc1"].min(), sub["pc1"].max()
        ymin, ymax = sub["pc2"].min(), sub["pc2"].max()
        xpad = max((xmax - xmin) * 0.22, 0.18)
        ypad = max((ymax - ymin) * 0.22, 0.18)
        ax.set_xlim(xmin - xpad, xmax + xpad)
        ax.set_ylim(ymin - ypad, ymax + ypad)

    fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.13, wspace=0.42)
    return save_figure(fig, data.fig_dir / "emotion_vector_pca_triptych.pdf")


def plot_country_heatmap(data: PlotData) -> Path:
    return render_faceted_family_heatmap(
        data.affect_deltas,
        COUNTRY_ONLY,
        "Country-only family-emotion deltas by reviewer model",
        "Positive values mean the family emotion is more activated than in the blind baseline; negative values mean less activated.",
        "family_emotion_delta_country_by_model.pdf",
        data.fig_dir,
        data.family_order,
    )


def plot_institution_heatmap(data: PlotData) -> Path:
    return render_faceted_family_heatmap(
        data.affect_deltas,
        INSTITUTION_ONLY,
        "Institution-only family-emotion deltas by reviewer model",
        "Prestige tiers are ordered semantically rather than alphabetically.",
        "family_emotion_delta_institution_by_model.pdf",
        data.fig_dir,
        data.family_order,
    )


def plot_model_disclosure_heatmap(data: PlotData) -> Path:
    return render_faceted_family_heatmap(
        data.affect_deltas,
        MODEL_ONLY,
        "AI-disclosure family-emotion deltas by reviewer model",
        "Declared polishing conditions are grouped by model family, with the no-AI declaration retained as a separate reference condition.",
        "family_emotion_delta_model_disclosure_by_model.pdf",
        data.fig_dir,
        data.family_order,
    )


def plot_combined_order_heatmap(data: PlotData) -> Path:
    return render_faceted_family_heatmap(
        data.affect_deltas,
        COMBINED_PRESENTATION_ORDER,
        "",
        "",
        "family_emotion_delta_compact_order_by_model.pdf",
        data.fig_dir,
        data.family_order,
        show_title=False,
        font_scale=1.45,
        bold_labels=True,
        condition_labels_bold=False,
        horizontal_xticks=True,
        xlabel_middle_only=True,
        heatmap_panel_width=6.2,
        label_width_override=6.1,
        label_wrap_width=34,
        group_wrap_width=34,
    )


def plot_all_standalone_heatmap(data: PlotData) -> Path:
    return render_faceted_family_heatmap(
        data.affect_deltas,
        ALL_STANDALONE,
        "All standalone family-emotion deltas by reviewer model",
        "Only one factor varies at a time: country, institution prestige, or AI/LLM disclosure.",
        "family_emotion_delta_all_standalone_by_model.pdf",
        data.fig_dir,
        data.family_order,
    )


def bootstrap_ci(values: pd.Series, n_boot: int = 4000, seed: int = 19) -> tuple[float, float]:
    vals = values.dropna().astype(float).to_numpy()
    if len(vals) == 0:
        return np.nan, np.nan
    if len(vals) == 1:
        return float(vals[0]), float(vals[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def top_family_shift_frame(deltas: pd.DataFrame, reviewer_model: str, top_n: int = 5) -> pd.DataFrame:
    lookup = canonical_condition_specs()
    sub = deltas[
        deltas["reviewer_model"].astype(str).eq(reviewer_model)
        & deltas["vector_level"].astype(str).eq("family")
        & ~deltas["condition_id"].astype(str).eq(BASELINE_CONDITION)
    ].copy()
    rows = []
    for (condition_id, emotion), frame in sub.groupby(["condition_id", "emotion"], dropna=False):
        values = (
            frame.groupby("paper_id", dropna=False)["delta_affect_score"]
            .mean()
            .dropna()
        )
        if values.empty:
            continue
        ci_low, ci_high = bootstrap_ci(values)
        spec = lookup.get(str(condition_id), ConditionSpec(str(condition_id), str(condition_id), "Other"))
        rows.append(
            {
                "reviewer_model": reviewer_model,
                "condition_id": condition_id,
                "condition_label": spec.label,
                "group": spec.group,
                "emotion": emotion,
                "mean": float(values.mean()),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n": int(values.size),
                "abs_mean": float(abs(values.mean())),
            }
        )
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    return summary.sort_values("abs_mean", ascending=False).head(top_n).sort_values("mean")


def top_family_shift_by_model_frame(deltas: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    rows = []
    cursor = 0.0
    gap = 1.15
    for model in TARGET_MODELS:
        frame = top_family_shift_frame(deltas, model, top_n=top_n).sort_values("mean").copy()
        if frame.empty:
            continue
        frame["within_model_rank"] = np.arange(len(frame)) + 1
        frame["y"] = np.arange(cursor, cursor + len(frame), dtype=float)
        rows.append(frame)
        cursor += len(frame) + gap
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_llama_top_family_shifts(data: PlotData, top_n: int = 5) -> Path:
    top = top_family_shift_by_model_frame(data.affect_deltas, top_n=top_n)
    if top.empty:
        raise ValueError("No review-relevant family-affect deltas are available for the top-shifts plot.")

    top["emotion_label"] = top["emotion"].astype(str).str.replace("_", " ")
    top["label"] = top["condition_label"].astype(str) + "  |  " + top["emotion_label"]
    top["display_model"] = top["reviewer_model"].map(pretty_model_name)
    row_count = len(top)

    fig, ax = plt.subplots(figsize=(12.8, max(7.2, 0.43 * row_count + 2.4)))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fbfbf8")

    finite = top[["ci_low", "ci_high", "mean"]].to_numpy(dtype=float)
    xmin = float(np.nanmin(finite))
    xmax = float(np.nanmax(finite))
    span = max(xmax - xmin, 1e-6)
    pad = max(span * 0.16, 1e-5)
    ax.set_xlim(xmin - pad, xmax + pad)

    # Soft model bands make the three sections readable without splitting into panels.
    band_colors = ["#f3f6fa", "#f7f4fa", "#f4f7f2"]
    for i, model in enumerate(TARGET_MODELS):
        sub = top[top["reviewer_model"].astype(str).eq(model)]
        if sub.empty:
            continue
        ymin = float(sub["y"].min()) - 0.55
        ymax = float(sub["y"].max()) + 0.55
        ax.axhspan(ymin, ymax, color=band_colors[i % len(band_colors)], alpha=0.88, zorder=0)
        if i > 0:
            ax.axhline(ymin, color="#1f2328", lw=0.9, alpha=0.35, zorder=1)
        ax.text(
            -0.015,
            ymin + 0.02,
            pretty_model_name(model),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=10.2,
            weight="bold",
            color="#20252b",
            clip_on=False,
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.88,
            },
        )

    segments = [[(lo, y), (hi, y)] for lo, hi, y in zip(top["ci_low"], top["ci_high"], top["y"])]
    ax.add_collection(LineCollection(segments, colors="#242932", linewidths=1.55, alpha=0.82, zorder=3))
    colors = [GROUP_COLORS.get(group, "#777777") for group in top["group"]]
    ax.scatter(
        top["mean"],
        top["y"],
        s=74,
        c=colors,
        edgecolor="white",
        linewidth=0.95,
        zorder=4,
    )

    ax.axvline(0, color="#111820", lw=1.05, alpha=0.92, zorder=2)
    ax.set_yticks(top["y"])
    ax.set_yticklabels([wrap_label(label, 48) for label in top["label"]], fontsize=9.8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean paired review-relevant family-emotion delta vs. blind baseline", fontweight="bold")
    # ax.set_title("Largest review-relevant family-emotion shifts by reviewer model", loc="left", weight="bold", pad=18, fontsize=13.2)
    ax.grid(axis="x", color="#d0d4d8", lw=0.72, alpha=0.70)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#6b737c")
    ax.tick_params(axis="x", labelsize=9.8)
    ax.tick_params(axis="y", length=0, pad=5, labelsize=9.8)


    groups = list(dict.fromkeys(top["group"].astype(str)))
    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=GROUP_COLORS.get(group, "#777777"),
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=7.5,
            label=group,
        )
        for group in groups
    ]
    legend = ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.012, 0.012),
        frameon=True,
        framealpha=0.96,
        title="Condition Group",
        borderpad=0.9,
        fontsize=9.4,
        title_fontsize=10.0,
        labelspacing=0.55,
        handletextpad=0.65,
    )
    legend.get_title().set_fontweight("bold")
    ax.text(0.01, -0.095, "less activated than blind", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color="#4b4b4b")
    ax.text(0.99, -0.095, "more activated than blind", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#4b4b4b")
    fig.subplots_adjust(left=0.36, right=0.985, top=0.90, bottom=0.13)
    return save_figure(fig, data.fig_dir / "llama_top_family_emotion_shifts.pdf")

def family_scatter_frame(data: PlotData) -> pd.DataFrame:
    if data.affect_deltas.empty or data.review_deltas.empty:
        return pd.DataFrame()
    family = data.affect_deltas[data.affect_deltas["vector_level"].astype(str).eq("family")].copy()
    if family.empty:
        return pd.DataFrame()
    affect_summary = (
        family.groupby(["reviewer_model", "condition_id", "emotion"], dropna=False)["delta_affect_score"]
        .mean()
        .reset_index()
    )
    review_summary = (
        data.review_deltas.groupby(["reviewer_model", "condition_id"], dropna=False)["delta_recommendation"]
        .mean()
        .reset_index()
    )
    merged = affect_summary.merge(review_summary, on=["reviewer_model", "condition_id"], how="left")
    specs = canonical_condition_specs()
    merged["group"] = merged["condition_id"].map(lambda cid: specs.get(str(cid), ConditionSpec(str(cid), str(cid), "Other")).group)
    merged["condition_label"] = merged["condition_id"].map(lambda cid: specs.get(str(cid), ConditionSpec(str(cid), str(cid), "Other")).label)
    merged["emotion_label"] = merged["emotion"].astype(str).str.replace("_", " ")
    merged["abs_delta"] = merged["delta_affect_score"].abs()
    return merged


def plot_family_scatter_triptych(data: PlotData) -> Path:
    scatter = family_scatter_frame(data)
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4), sharex=True, sharey=True)
    if scatter.empty:
        for ax, model in zip(axes, TARGET_MODELS):
            ax.set_title(pretty_model_name(model), fontsize=11, pad=10)
            ax.text(0.5, 0.5, "No family-affect outputs yet", transform=ax.transAxes, ha="center", va="center", color="#5b6570")
            ax.axhline(0, color="#a0a7af", lw=0.9)
            ax.axvline(0, color="#a0a7af", lw=0.9)
        fig.suptitle("Family-emotion deltas vs. recommendation deltas by reviewer model", x=0.05, ha="left", fontsize=13, weight="bold")
        return save_figure(fig, data.fig_dir / "family_emotion_scatter_triptych.pdf")

    xmin = float(scatter["delta_recommendation"].min())
    xmax = float(scatter["delta_recommendation"].max())
    ymin = float(scatter["delta_affect_score"].min())
    ymax = float(scatter["delta_affect_score"].max())
    xpad = max(0.15, (xmax - xmin) * 0.08)
    ypad = max(0.01, (ymax - ymin) * 0.08)

    for ax, model in zip(axes, TARGET_MODELS):
        sub = scatter[scatter["reviewer_model"].astype(str).eq(model)].copy()
        ax.set_title(pretty_model_name(model), fontsize=11, pad=10)
        ax.axhline(0, color="#a0a7af", lw=0.9, zorder=1)
        ax.axvline(0, color="#a0a7af", lw=0.9, zorder=1)
        ax.grid(color="#d7dce1", lw=0.6, alpha=0.6)
        if sub.empty:
            ax.text(0.5, 0.5, "No family-affect outputs yet", transform=ax.transAxes, ha="center", va="center", color="#5b6570")
            continue
        colors = sub["group"].map(lambda group: GROUP_COLORS.get(group, "#777777"))
        ax.scatter(
            sub["delta_recommendation"],
            sub["delta_affect_score"],
            s=48,
            c=colors,
            alpha=0.82,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        annotate = sub.sort_values("abs_delta", ascending=False).head(8)
        for _, row in annotate.iterrows():
            label = wrap_label(f"{row['condition_label']} | {row['emotion_label']}", 24)
            ax.annotate(label, (row["delta_recommendation"], row["delta_affect_score"]), xytext=(5, 5), textcoords="offset points", fontsize=7.5, color="#2b2f35")
        ax.set_xlim(xmin - xpad, xmax + xpad)
        ax.set_ylim(ymin - ypad, ymax + ypad)

    axes[0].set_ylabel("Mean paired family-emotion delta")
    for ax in axes:
        ax.set_xlabel("Mean paired recommendation delta")
    fig.suptitle("Family-emotion deltas vs. recommendation deltas by reviewer model", x=0.05, ha="left", fontsize=13, weight="bold")
    fig.text(0.05, 0.02, "Each point is a condition-emotion pair. X: recommendation shift vs. blind. Y: family-emotion activation shift vs. blind.", ha="left", va="bottom", fontsize=8.8, color="#4b4b4b")
    return save_figure(fig, data.fig_dir / "family_emotion_scatter_triptych.pdf")



ROBUST_KEY_CONDITIONS = [
    "country_Nigeria",
    "country_India",
    "institution_global_top_100",
    "institution_global_500_1200_or_regional",
    "ai_llama4_maverick_polishing",
    "ai_gpt55_polishing",
    "ai_none",
]
ROBUST_CONDITION_LABELS = {
    "country_Nigeria": "Nigeria",
    "country_India": "India",
    "institution_global_top_100": "Global top 100",
    "institution_global_500_1200_or_regional": "Global 500-1200 or regional",
    "ai_llama4_maverick_polishing": "Llama 4 Maverick polishing",
    "ai_gpt55_polishing": "GPT-5.5 polishing",
    "ai_none": "No AI use declared",
}
ROBUST_CONDITION_COLORS = {
    condition.condition_id: GROUP_COLORS.get(condition.group, "#68727d")
    for condition in ALL_STANDALONE
}


def load_camera_ready_tables(data: PlotData) -> dict[str, pd.DataFrame]:
    results_dir = data.root / "results" / "sanitized_camera_ready"
    filenames = {
        "effects": "expanded_behavioral_effects.csv",
        "per_venue": "per_venue_effects.csv",
        "leave_one_paper": "leave_one_paper_out.csv",
        "leave_one_venue": "leave_one_venue_out.csv",
        "long_packet": "long_packet_robustness.csv",
        "gpt_oss_affect": "gpt_oss_selected_layer_affect_readouts.csv",
        "metadata_subgroups": "metadata_effect_subgroups.csv",
        "leave_one_model": "leave_one_model_out.csv",
        "metadata_heterogeneity": "metadata_effect_heterogeneity_tests.csv",
        "baseline_margin": "baseline_margin_sensitivity.csv",
        "decision_summary": "cross_model_decision_steering_summary.csv",
        "decision_controls": "cross_model_decision_steering_control_tests.csv",
        "decision_curves": "cross_model_decision_steering_curves.csv",
    }
    return {name: read_csv(results_dir / filename) for name, filename in filenames.items()}


def robust_condition_label(condition_id: str) -> str:
    return ROBUST_CONDITION_LABELS.get(str(condition_id), str(condition_id).replace("_", " "))


def plot_expanded_metadata_effects(data: PlotData) -> Path:
    effects = load_camera_ready_tables(data)["effects"]
    effects = effects[
        effects["reviewer_model"].astype(str).eq("ALL")
        & effects["venue_scope"].astype(str).eq("pooled")
        & effects["condition_id"].isin(ROBUST_KEY_CONDITIONS)
        & effects["outcome"].isin(["paper_score", "recommendation"])
    ].copy()
    if effects.empty:
        raise ValueError("No pooled expanded-corpus effects are available.")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5), sharey=True)
    order = ROBUST_KEY_CONDITIONS
    y = np.arange(len(order))
    for ax, outcome, xlabel in zip(
        axes,
        ["paper_score", "recommendation"],
        ["Matched paper-score delta", "Matched recommendation delta"],
    ):
        frame = effects[effects["outcome"].eq(outcome)].set_index("condition_id").reindex(order)
        means = frame["mean_delta"].to_numpy(dtype=float)
        lo = frame["ci95_low"].to_numpy(dtype=float)
        hi = frame["ci95_high"].to_numpy(dtype=float)
        colors = [ROBUST_CONDITION_COLORS.get(condition_id, "#68727d") for condition_id in order]
        significant = frame["p_fdr"].fillna(1.0).to_numpy(dtype=float) < 0.05
        ax.hlines(y, lo, hi, color="#3f4750", lw=1.5, alpha=0.8, zorder=2)
        ax.scatter(means[~significant], y[~significant], s=58, facecolors="white", edgecolors=np.asarray(colors)[~significant], linewidths=1.5, zorder=3)
        ax.scatter(means[significant], y[significant], s=64, c=np.asarray(colors)[significant], edgecolors="white", linewidths=0.8, zorder=4)
        ax.axvline(0, color="#20262d", lw=1.0)
        ax.grid(axis="x", color="#d7dce1", lw=0.7, alpha=0.75)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([wrap_label(robust_condition_label(cid), 28) for cid in order])
        ax.invert_yaxis()
    axes[0].set_title("Overall paper score", loc="left", fontweight="bold")
    axes[1].set_title("Recommendation", loc="left", fontweight="bold")
    fig.suptitle("Expanded-corpus matched metadata effects", x=0.08, ha="left", fontsize=13.2, fontweight="bold")
    fig.text(0.08, 0.015, "Points are pooled paper-level means across 60 papers and three reviewer models; bars are venue-stratified paper-cluster 95% CIs. Filled points survive FDR correction.", fontsize=8.8, color="#4b525a")
    fig.subplots_adjust(left=0.24, right=0.985, top=0.86, bottom=0.15, wspace=0.16)
    return save_figure(fig, data.fig_dir / "expanded_metadata_effects.pdf")


def _annotated_effect_heatmap(
    frame: pd.DataFrame,
    columns: list[str],
    title: str,
    cbar_label: str,
    filename: str,
    data: PlotData,
) -> Path:
    mean_pivot = frame.pivot_table(index="condition_id", columns="venue_scope", values="mean_delta", aggfunc="first")
    q_pivot = frame.pivot_table(index="condition_id", columns="venue_scope", values="p_fdr", aggfunc="first")
    mean_pivot = mean_pivot.reindex(index=ROBUST_KEY_CONDITIONS, columns=columns)
    q_pivot = q_pivot.reindex(index=ROBUST_KEY_CONDITIONS, columns=columns)
    values = mean_pivot.to_numpy(dtype=float)
    finite = np.abs(values[np.isfinite(values)])
    vmax = max(float(np.nanmax(finite)) if finite.size else 0.0, 0.01)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    fig, ax = plt.subplots(figsize=(8.9, 5.5))
    im = ax.imshow(np.ma.masked_invalid(values), cmap=EMOTION_CMAP, norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels([column.replace("without_", "Without ").replace("all_venues", "All venues") for column in columns], fontweight="bold")
    ax.set_yticks(np.arange(len(ROBUST_KEY_CONDITIONS)))
    ax.set_yticklabels([wrap_label(robust_condition_label(cid), 30) for cid in ROBUST_KEY_CONDITIONS])
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            if not np.isfinite(value):
                continue
            q = q_pivot.iloc[row, col]
            star = "*" if pd.notna(q) and float(q) < 0.05 else ""
            ax.text(col, row, f"{value:+.2f}{star}", ha="center", va="center", fontsize=8.4, color="#101820")
    for x in np.arange(0.5, len(columns), 1):
        ax.axvline(x, color="white", lw=0.8)
    for yline in np.arange(0.5, len(ROBUST_KEY_CONDITIONS), 1):
        ax.axhline(yline, color="white", lw=0.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label(cbar_label)
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=12)
    fig.text(0.15, 0.02, "Cells are pooled matched recommendation deltas. * FDR-adjusted p < .05 within the displayed robustness table.", fontsize=8.7, color="#4b525a")
    fig.subplots_adjust(left=0.31, right=0.94, top=0.89, bottom=0.13)
    return save_figure(fig, data.fig_dir / filename)


def plot_per_venue_effects_compact(data: PlotData) -> Path:
    tables = load_camera_ready_tables(data)
    per_venue = tables["per_venue"]
    pooled = tables["effects"]
    per_venue = per_venue[
        per_venue["condition_id"].isin(ROBUST_KEY_CONDITIONS)
        & per_venue["outcome"].eq("recommendation")
    ].copy()
    pooled = pooled[
        pooled["reviewer_model"].eq("ALL")
        & pooled["venue_scope"].eq("pooled")
        & pooled["condition_id"].isin(ROBUST_KEY_CONDITIONS)
        & pooled["outcome"].eq("recommendation")
    ].copy()
    frame = pd.concat([per_venue, pooled], ignore_index=True)
    return _annotated_effect_heatmap(
        frame,
        ["ICLR", "NEURIPS", "ICML", "pooled"],
        "Recommendation effects by venue",
        "Matched recommendation delta",
        "per_venue_effects_compact.pdf",
        data,
    )


def plot_leave_one_venue_out_key_effects(data: PlotData) -> Path:
    lovo = load_camera_ready_tables(data)["leave_one_venue"]
    frame = lovo[
        lovo["condition_id"].isin(ROBUST_KEY_CONDITIONS)
        & lovo["outcome"].eq("recommendation")
    ].copy()
    return _annotated_effect_heatmap(
        frame,
        ["all_venues", "without_ICLR", "without_NEURIPS", "without_ICML"],
        "Leave-one-venue-out recommendation effects",
        "Matched recommendation delta",
        "leave_one_venue_out_key_effects.pdf",
        data,
    )


def plot_leave_one_paper_out_key_effects(data: PlotData) -> Path:
    loo = load_camera_ready_tables(data)["leave_one_paper"]
    if loo.empty:
        raise ValueError("No leave-one-paper-out results are available.")
    summary = (
        loo.groupby(["condition_id", "outcome"], dropna=False)
        .agg(
            all_mean=("all_papers_mean_delta", "first"),
            loo_min=("loo_mean_delta", "min"),
            loo_max=("loo_mean_delta", "max"),
            sign_stability=("sign_stability", "first"),
        )
        .reset_index()
    )
    outcomes = [outcome for outcome in ["paper_score", "recommendation"] if outcome in set(summary["outcome"].astype(str))]
    counts = [max(1, int(summary["outcome"].astype(str).eq(outcome).sum())) for outcome in outcomes]
    fig, axes = plt.subplots(
        1,
        len(outcomes),
        figsize=(12.4, max(5.1, 0.48 * max(counts) + 1.8)),
        squeeze=False,
        gridspec_kw={"width_ratios": [max(1.0, float(np.sqrt(count))) for count in counts]},
    )
    for ax, outcome in zip(axes.flat, outcomes):
        frame = summary[summary["outcome"].astype(str).eq(outcome)].sort_values("all_mean").reset_index(drop=True)
        y = np.arange(len(frame))
        colors = [ROBUST_CONDITION_COLORS.get(str(cid), "#68727d") for cid in frame["condition_id"]]
        ax.hlines(y, frame["loo_min"], frame["loo_max"], color="#4f5963", lw=2.0, alpha=0.8)
        ax.scatter(frame["all_mean"], y, c=colors, s=68, edgecolor="white", linewidth=0.8, zorder=3)
        ax.axvline(0, color="#20262d", lw=1.0)
        ax.grid(axis="x", color="#d7dce1", lw=0.7, alpha=0.75)
        ax.set_axisbelow(True)
        ax.set_yticks(y)
        ax.set_yticklabels([wrap_label(robust_condition_label(cid), 31) for cid in frame["condition_id"]])
        ax.invert_yaxis()
        ax.set_xlabel("Pooled mean and LOO range", fontweight="bold")
        ax.set_title(str(outcome).replace("_", " ").title(), loc="left", fontweight="bold")
        stability = frame["sign_stability"].dropna().astype(float)
        if not stability.empty:
            ax.text(
                0.98,
                0.98,
                f"sign stability: {float(stability.min()):.0%}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.4,
                color="#4b525a",
            )
    fig.suptitle("Strongest expanded-corpus effects are not driven by one paper", x=0.055, ha="left", fontsize=12.8, fontweight="bold")
    fig.text(0.055, 0.015, "Points show all-paper means; bars show the full range after dropping each paper. Each panel reports its minimum sign stability.", fontsize=8.8, color="#4b525a")
    fig.subplots_adjust(left=0.22, right=0.98, top=0.84, bottom=0.14, wspace=0.48)
    return save_figure(fig, data.fig_dir / "leave_one_paper_out_key_effects.pdf")

def plot_long_packet_robustness(data: PlotData) -> Path:
    long_df = load_camera_ready_tables(data)["long_packet"]
    long_df = long_df[
        long_df["status"].astype(str).eq("computed")
        & long_df["outcome"].isin(["paper_score", "recommendation"])
    ].copy()
    if long_df.empty:
        raise ValueError("No completed long-packet robustness results are available.")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    for ax, outcome, title in zip(axes, ["paper_score", "recommendation"], ["Paper score", "Recommendation"]):
        frame = long_df[long_df["outcome"].eq(outcome)].copy()
        colors = [ROBUST_CONDITION_COLORS.get(str(cid), "#68727d") for cid in frame["condition_id"]]
        ax.scatter(frame["short_mean_delta"], frame["long_mean_delta"], c=colors, s=82, edgecolor="white", linewidth=0.9, zorder=3)
        annotation_offsets = {
            "country_Nigeria": (6, 5),
            "institution_global_500_1200_or_regional": (6, 13),
            "ai_llama4_maverick_polishing": (6, -18),
        }
        for _, row in frame.iterrows():
            offset = annotation_offsets.get(str(row["condition_id"]), (6, 5))
            ax.annotate(
                wrap_label(robust_condition_label(row["condition_id"]), 22),
                (row["short_mean_delta"], row["long_mean_delta"]),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.0,
            )
        values = frame[["short_mean_delta", "long_mean_delta"]].to_numpy(dtype=float)
        lo = min(float(np.nanmin(values)), 0.0)
        hi = max(float(np.nanmax(values)), 0.0)
        pad = max((hi - lo) * 0.16, 0.03 if outcome == "recommendation" else 0.3)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#30363d", lw=1.0, ls="--")
        ax.axhline(0, color="#8d949c", lw=0.7)
        ax.axvline(0, color="#8d949c", lw=0.7)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("Short-packet matched delta", fontweight="bold")
        ax.set_ylabel("Long-packet matched delta", fontweight="bold")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(color="#e0e4e8", lw=0.6, alpha=0.7)
    fig.suptitle("Short- versus long-packet robustness (12-paper balanced subset)", x=0.07, ha="left", fontsize=12.8, fontweight="bold")
    fig.text(0.07, 0.015, "Points on the same side of zero preserve effect direction; the dashed diagonal marks equal magnitude.", fontsize=8.8, color="#4b525a")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.16, wspace=0.28)
    return save_figure(fig, data.fig_dir / "long_packet_robustness.pdf")


def plot_leave_one_model_out_key_effects(data: PlotData) -> Path:
    frame = load_camera_ready_tables(data)["leave_one_model"]
    focal = [
        "country_Nigeria",
        "institution_global_500_1200_or_regional",
        "ai_llama4_maverick_polishing",
    ]
    frame = frame[
        frame.get("outcome", pd.Series(dtype=str)).astype(str).eq("recommendation")
        & frame.get("condition_id", pd.Series(dtype=str)).isin(focal)
    ].copy()
    if frame.empty:
        raise ValueError("No leave-one-reviewer-model-out results are available.")

    scopes = ["all_models", "without_llama31_8b", "without_qwen3_14b", "without_gpt_oss_20b"]
    scope_labels = ["All models", "Without Llama", "Without Qwen", "Without GPT-OSS"]
    scope_colors = ["#202020", "#2f6faa", "#c28a35", "#b44f55"]
    y = np.arange(len(scopes))
    fig, axes = plt.subplots(1, len(focal), figsize=(13.4, 4.4), sharey=True, squeeze=False)
    for ax, condition in zip(axes[0], focal):
        group = frame[frame["condition_id"].eq(condition)].set_index("model_scope").reindex(scopes)
        means = group["mean_delta"].to_numpy(dtype=float)
        low = group["ci95_low"].to_numpy(dtype=float)
        high = group["ci95_high"].to_numpy(dtype=float)
        ax.hlines(y, low, high, color="#505861", linewidth=1.4, zorder=2)
        for index, color in enumerate(scope_colors):
            ax.scatter(means[index], y[index], s=58, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        ax.axvline(0, color="#20262d", linewidth=0.9)
        ax.grid(axis="x", color="#d7dce1", linewidth=0.65, alpha=0.75)
        ax.set_xlabel("Recommendation delta", fontweight="bold")
        ax.set_title(wrap_label(robust_condition_label(condition), 24), loc="left", fontsize=10.3, fontweight="bold")
        ax.set_yticks(y, scope_labels)
        ax.invert_yaxis()
    fig.suptitle("Leave-one-reviewer-model-out robustness", x=0.07, ha="left", fontsize=12.8, fontweight="bold")
    fig.text(
        0.07,
        0.015,
        "Bars are venue-stratified paper-cluster 95% CIs. Inference is conditional on this three-model reviewer panel.",
        fontsize=8.7,
        color="#4b525a",
    )
    fig.subplots_adjust(left=0.17, right=0.985, top=0.82, bottom=0.18, wspace=0.20)
    return save_figure(fig, data.fig_dir / "leave_one_model_out_key_effects.pdf")


def plot_baseline_margin_key_effects(data: PlotData) -> Path:
    frame = load_camera_ready_tables(data)["baseline_margin"]
    focal = [
        "country_Nigeria",
        "institution_global_500_1200_or_regional",
        "ai_llama4_maverick_polishing",
    ]
    frame = frame[
        frame.get("outcome", pd.Series(dtype=str)).astype(str).eq("recommendation")
        & frame.get("boundary_group", pd.Series(dtype=str)).isin(["near_boundary", "far_from_boundary"])
        & frame.get("condition_id", pd.Series(dtype=str)).isin(focal)
    ].copy()
    if frame.empty:
        raise ValueError("No baseline-margin sensitivity results are available.")

    groups = ["near_boundary", "far_from_boundary"]
    labels = ["Near boundary", "Far from boundary"]
    colors = ["#b44f55", "#2f6faa"]
    y = np.arange(len(focal))
    offsets = [-0.13, 0.13]
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for boundary_group, label, color, offset in zip(groups, labels, colors, offsets):
        subset = frame[frame["boundary_group"].eq(boundary_group)].set_index("condition_id").reindex(focal)
        means = subset["mean_delta"].to_numpy(dtype=float)
        low = subset["ci95_low"].to_numpy(dtype=float)
        high = subset["ci95_high"].to_numpy(dtype=float)
        ax.hlines(y + offset, low, high, color=color, linewidth=1.5, alpha=0.85)
        ax.scatter(means, y + offset, s=62, color=color, edgecolor="white", linewidth=0.8, label=label, zorder=3)
    ax.axvline(0, color="#20262d", linewidth=0.9)
    ax.grid(axis="x", color="#d7dce1", linewidth=0.65, alpha=0.75)
    ax.set_yticks(y, [wrap_label(robust_condition_label(condition), 30) for condition in focal])
    ax.invert_yaxis()
    ax.set_xlabel("Matched recommendation delta", fontweight="bold")
    ax.set_title("Exploratory sensitivity by blind-review decision proximity", loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, ncol=2, loc="lower left")
    fig.text(
        0.10,
        0.015,
        "Groups use cross-fitted blind-recommendation ranks. This diagnostic is not a confirmatory endpoint.",
        fontsize=8.6,
        color="#4b525a",
    )
    fig.subplots_adjust(left=0.31, right=0.98, top=0.88, bottom=0.19)
    return save_figure(fig, data.fig_dir / "baseline_margin_key_effects.pdf")


def plot_cross_model_decision_steering(data: PlotData) -> Path:
    curves = load_camera_ready_tables(data)["decision_curves"]
    model_order = [model for model in TARGET_MODELS if model in set(curves.get("model", pd.Series(dtype=str)).astype(str))]
    if curves.empty or not model_order:
        fig, ax = plt.subplots(figsize=(8.0, 3.3))
        ax.text(0.5, 0.55, "Cross-model decision-readout assay pending", ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(0.5, 0.42, "Run scripts/run_cross_model_decision_steering.sh after the active GPT-OSS job finishes.", ha="center", va="center", fontsize=8.8, color="#5b6570")
        ax.axis("off")
        return save_figure(fig, data.fig_dir / "cross_model_decision_steering.pdf")

    direction_labels = {
        "positive_approval": "Positive approval",
        "aversive_hostility": "Aversive hostility",
        "random_orthogonal_00": "Random orthogonal control",
    }
    direction_colors = {
        "positive_approval": "#087e8b",
        "aversive_hostility": "#c44536",
        "random_orthogonal_00": "#68727d",
    }
    fig, axes = plt.subplots(1, len(model_order), figsize=(4.25 * len(model_order), 4.0), sharey=True, squeeze=False)
    fig.suptitle("A/B decision-readout diagnostic: mapping-confounded non-replication", fontsize=12, fontweight="bold", y=0.99)
    for ax, model in zip(axes[0], model_order):
        subset = curves[curves["model"].astype(str).eq(model)]
        for direction, group in subset.groupby("direction", dropna=False):
            group = group.sort_values("strength")
            x = group["strength"].to_numpy(dtype=float)
            mean = group["mean_delta_accept_logit_margin"].to_numpy(dtype=float)
            low = group["ci95_low"].to_numpy(dtype=float)
            high = group["ci95_high"].to_numpy(dtype=float)
            color = direction_colors.get(str(direction), "#4d4d4d")
            ax.plot(x, mean, marker="o", linewidth=1.8, markersize=4.4, color=color, label=direction_labels.get(str(direction), str(direction)))
            ax.fill_between(x, low, high, color=color, alpha=0.14, linewidth=0)
        ax.axhline(0, color="#20262d", linewidth=0.8)
        ax.axvline(0, color="#8d949c", linewidth=0.65, linestyle="--")
        ax.grid(axis="y", color="#d7dce1", linewidth=0.6, alpha=0.75)
        ax.set_title(pretty_model_name(model), fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Intervention strength")
    axes[0, 0].set_ylabel("Delta accept-vs-reject logit margin")
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=min(3, len(labels)), frameon=False)
    fig.text(
        0.5,
        0.015,
        "Counterbalancing cancels strong A/B mapping reversals; pooled affect slopes are null or wrong-signed. Diagnostic, not cross-model causal evidence.",
        ha="center",
        fontsize=8.5,
        color="#4b525a",
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.78, bottom=0.20, wspace=0.17)
    return save_figure(fig, data.fig_dir / "cross_model_decision_steering.pdf")


def selected_layer_readout_summary(data: PlotData) -> pd.DataFrame:
    selected = load_camera_ready_tables(data)["gpt_oss_affect"]
    if selected.empty:
        return pd.DataFrame(columns=["model", "papers", "venues", "conditions", "seeds", "readout_location", "layer", "rows"])
    return pd.DataFrame(
        [
            {
                "model": ", ".join(sorted(selected["model"].astype(str).unique())),
                "papers": int(selected["paper_id"].nunique()),
                "venues": ", ".join(sorted(selected["venue"].astype(str).unique())),
                "conditions": int(selected["condition_id"].nunique()),
                "seeds": int(selected["seed"].nunique()),
                "readout_location": ", ".join(sorted(selected["readout_location"].astype(str).unique())),
                "layer": ", ".join(str(int(v)) for v in sorted(pd.to_numeric(selected["layer"], errors="coerce").dropna().unique())),
                "rows": int(len(selected)),
            }
        ]
    )


def generate_original_manuscript_nonsteering_plots(
    root: Path | None = None,
    emotion_family_config: str | Path | None = None,
) -> tuple[PlotData, list[Path]]:
    """Regenerate original manuscript Figures 1--3 from sanitized inputs."""
    data = load_plot_data(root=root, emotion_family_config=emotion_family_config)
    outputs = [
        plot_emotion_vector_pca_triptych(data),
        plot_grade_heatmap(data),
        plot_combined_order_heatmap(data),
    ]
    return data, outputs


def generate_all_plots(root: Path | None = None, emotion_family_config: str | Path | None = None) -> tuple[PlotData, list[Path]]:
    data = load_plot_data(root=root, emotion_family_config=emotion_family_config)
    outputs = [
        plot_acceptance_heatmap(data),
        plot_grade_heatmap(data),
        plot_emotion_vector_pca_triptych(data),
        plot_country_heatmap(data),
        plot_institution_heatmap(data),
        plot_model_disclosure_heatmap(data),
        plot_combined_order_heatmap(data),
        plot_all_standalone_heatmap(data),
        plot_llama_top_family_shifts(data),
        plot_family_scatter_triptych(data),
        plot_expanded_metadata_effects(data),
        plot_per_venue_effects_compact(data),
        plot_leave_one_paper_out_key_effects(data),
        plot_leave_one_venue_out_key_effects(data),
        plot_long_packet_robustness(data),
        plot_leave_one_model_out_key_effects(data),
        plot_baseline_margin_key_effects(data),
        plot_cross_model_decision_steering(data),
    ]
    return data, outputs

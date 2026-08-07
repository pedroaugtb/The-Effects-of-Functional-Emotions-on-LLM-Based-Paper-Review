from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


EXPECTED_SIGNS = {
    "positive_approval": 1,
    "aversive_hostility": -1,
}
MODEL_LABELS = {
    "llama31_8b": "Llama-3.1-8B",
    "qwen3_14b": "Qwen3-14B",
    "gpt_oss_20b": "GPT-OSS-20B",
}
DIRECTION_LABELS = {
    "positive_approval": "Positive approval",
    "aversive_hostility": "Aversive hostility",
    "random_orthogonal_00": "Random orthogonal control",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze the cross-model decision-readout steering assay.")
    parser.add_argument("--input_dir", type=str, default="outputs/cross_model_decision_steering")
    parser.add_argument("--review_results_dir", type=str, default="outputs/review_bias_expanded")
    parser.add_argument("--out_results_dir", type=str, default="results")
    parser.add_argument("--out_figures_dir", type=str, default="figures")
    parser.add_argument("--bootstrap_iterations", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--allow_incomplete", action="store_true")
    return parser.parse_args()


def fdr_bh(values: pd.Series) -> pd.Series:
    p_values = pd.to_numeric(values, errors="coerce")
    output = pd.Series(np.nan, index=p_values.index, dtype=float)
    valid = p_values.dropna().sort_values()
    if valid.empty:
        return output
    adjusted = valid * len(valid) / np.arange(1, len(valid) + 1)
    adjusted = adjusted.iloc[::-1].cummin().iloc[::-1].clip(upper=1.0)
    output.loc[adjusted.index] = adjusted
    return output


def bool_from_any(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "accept"])


def bootstrap_mean(
    frame: pd.DataFrame,
    value_col: str,
    iterations: int,
    seed: int,
    strata: tuple[str, ...] = ("venue", "decision_label"),
) -> tuple[float, float, float]:
    work = frame.dropna(subset=[value_col]).copy()
    if work.empty:
        return np.nan, np.nan, np.nan
    if len(work) == 1:
        value = float(work[value_col].iloc[0])
        return value, value, 1.0
    rng = np.random.default_rng(seed)
    available_strata = [column for column in strata if column in work and work[column].nunique(dropna=False) > 1]
    grouped = list(work.groupby(available_strata, dropna=False)) if available_strata else [("all", work)]
    group_values = [group[value_col].to_numpy(dtype=float) for _key, group in grouped]
    group_weights = np.asarray([len(values) for values in group_values], dtype=float)
    group_weights /= group_weights.sum()
    samples = np.empty(iterations, dtype=float)
    for index in range(iterations):
        estimate = 0.0
        for weight, values in zip(group_weights, group_values):
            estimate += weight * float(rng.choice(values, size=len(values), replace=True).mean())
        samples[index] = estimate
    low, high = np.percentile(samples, [2.5, 97.5])
    p_value = min(1.0, 2.0 * min(float((samples <= 0).mean()), float((samples >= 0).mean())))
    return float(low), float(high), float(p_value)


def expected_row_count(config: dict[str, Any]) -> int:
    args = config.get("args", {})
    n_papers = len(config.get("selected_papers", []))
    n_models = len(args.get("models", []))
    n_families = len(args.get("families", []))
    n_random = int(args.get("random_controls", 0))
    n_nonzero = sum(not np.isclose(float(value), 0.0) for value in args.get("strengths", []))
    return n_papers * n_models * len(["accept_A", "accept_B"]) * (1 + (n_families + n_random) * n_nonzero)


def load_results(input_dir: Path, allow_incomplete: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    results_path = input_dir / "decision_readout_results.csv"
    config_path = input_dir / "decision_readout_config.json"
    if not results_path.exists() or not config_path.exists():
        return pd.DataFrame(), {}
    config = json.loads(config_path.read_text(encoding="utf-8"))
    frame = pd.read_csv(results_path, low_memory=False)
    key = ["model", "paper_id", "direction", "strength", "label_order"]
    missing = [column for column in key if column not in frame]
    if missing:
        raise ValueError(f"{results_path} is missing identity column(s): {', '.join(missing)}")
    duplicates = frame.duplicated(key, keep=False)
    if duplicates.any():
        examples = frame.loc[duplicates, key].drop_duplicates().head(10).to_dict(orient="records")
        raise ValueError(f"Duplicate decision-readout rows detected: {examples}")
    expected = expected_row_count(config)
    if expected and len(frame) != expected and not allow_incomplete:
        raise ValueError(
            f"Decision-readout run is incomplete: found {len(frame):,} rows, expected {expected:,}. "
            "Resume the runner or pass --allow_incomplete for diagnostics only."
        )
    frame["strength"] = pd.to_numeric(frame["strength"], errors="coerce")
    for column in [
        "accept_logit_margin",
        "accept_probability_two_option",
        "option_a_logit",
        "option_b_logit",
        "prompt_mean_rms",
    ]:
        frame[column] = pd.to_numeric(frame.get(column), errors="coerce")
    valid = frame[frame.get("error", "").fillna("").astype(str).str.strip().eq("")].copy()
    return valid, config


def matched_effects(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    baseline_key = ["model", "paper_id", "label_order"]
    baseline = results[results["direction"].eq("unsteered")].copy()
    if baseline.duplicated(baseline_key).any():
        raise ValueError("The unsteered baseline is not unique by model, paper, and label order.")
    baseline = baseline[
        baseline_key + ["accept_logit_margin", "accept_probability_two_option"]
    ].rename(
        columns={
            "accept_logit_margin": "baseline_accept_logit_margin",
            "accept_probability_two_option": "baseline_accept_probability",
        }
    )
    steered = results[~results["direction"].eq("unsteered")].copy()
    effects = steered.merge(baseline, on=baseline_key, how="inner", validate="many_to_one")
    effects["delta_accept_logit_margin"] = (
        effects["accept_logit_margin"] - effects["baseline_accept_logit_margin"]
    )
    effects["delta_accept_probability"] = (
        effects["accept_probability_two_option"] - effects["baseline_accept_probability"]
    )
    return effects


def order_averaged_effects(effects: pd.DataFrame) -> pd.DataFrame:
    if effects.empty:
        return pd.DataFrame()
    group = [
        "model",
        "paper_id",
        "venue",
        "decision_label",
        "direction",
        "family",
        "vector_type",
        "strength",
    ]
    return (
        effects.groupby(group, dropna=False)[
            ["delta_accept_logit_margin", "delta_accept_probability", "baseline_accept_logit_margin"]
        ]
        .mean()
        .reset_index()
    )


def paper_slopes(averaged: pd.DataFrame) -> pd.DataFrame:
    if averaged.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    group = ["model", "paper_id", "venue", "decision_label", "direction", "family", "vector_type"]
    for keys, subset in averaged.groupby(group, dropna=False):
        x = subset["strength"].to_numpy(dtype=float)
        row = dict(zip(group, keys))
        for outcome in ["delta_accept_logit_margin", "delta_accept_probability"]:
            y = subset[outcome].to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            row[f"slope_{outcome}"] = (
                float(np.polyfit(x[valid], y[valid], 1)[0]) if valid.sum() >= 2 and np.unique(x[valid]).size >= 2 else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_slopes(slopes: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    if slopes.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (model, direction, family, vector_type), subset in slopes.groupby(
        ["model", "direction", "family", "vector_type"], dropna=False
    ):
        value_col = "slope_delta_accept_logit_margin"
        values = subset[value_col].dropna().to_numpy(dtype=float)
        low, high, bootstrap_p = bootstrap_mean(subset, value_col, iterations, stable_int(seed, model, direction))
        ttest = stats.ttest_1samp(values, 0.0) if len(values) > 1 else None
        expected_sign = EXPECTED_SIGNS.get(str(direction), 0)
        mean_slope = float(np.mean(values)) if len(values) else np.nan
        rows.append(
            {
                "model": model,
                "direction": direction,
                "family": family,
                "vector_type": vector_type,
                "n_papers": int(subset["paper_id"].nunique()),
                "n_venues": int(subset["venue"].nunique()),
                "mean_margin_slope": mean_slope,
                "ci95_low": low,
                "ci95_high": high,
                "bootstrap_p_value": bootstrap_p,
                "t_stat_paper_cluster": float(ttest.statistic) if ttest is not None else np.nan,
                "p_value": float(ttest.pvalue) if ttest is not None else np.nan,
                "expected_sign": expected_sign,
                "expected_direction_observed": bool(expected_sign and np.sign(mean_slope) == expected_sign),
                "ci_excludes_zero": bool(np.isfinite(low) and np.isfinite(high) and (low > 0 or high < 0)),
                "bootstrap_cluster": "paper",
                "bootstrap_strata": "venue x decision_label",
            }
        )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
        output["bootstrap_p_fdr"] = fdr_bh(output["bootstrap_p_value"])
    return output


def stable_int(seed: int, *parts: Any) -> int:
    text = "::".join(str(part) for part in parts)
    value = int.from_bytes(__import__("hashlib").sha256(text.encode("utf-8")).digest()[:4], "little")
    return int((seed + value) % (2**31 - 1))


def control_tests(slopes: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    if slopes.empty:
        return pd.DataFrame()
    random = slopes[slopes["vector_type"].eq("random_orthogonal")].copy()
    affect = slopes[slopes["vector_type"].eq("affect_family")].copy()
    rows: list[dict[str, Any]] = []
    value_col = "slope_delta_accept_logit_margin"
    for (model, direction), subset in affect.groupby(["model", "direction"], dropna=False):
        random_model = random[random["model"].eq(model)]
        for random_direction, random_subset in random_model.groupby("direction", dropna=False):
            keys = ["model", "paper_id", "venue", "decision_label"]
            merged = subset[keys + [value_col]].merge(
                random_subset[keys + [value_col]],
                on=keys,
                suffixes=("_affect", "_random"),
                validate="one_to_one",
            )
            merged["slope_difference"] = merged[f"{value_col}_affect"] - merged[f"{value_col}_random"]
            low, high, bootstrap_p = bootstrap_mean(
                merged, "slope_difference", iterations, stable_int(seed, model, direction, random_direction)
            )
            values = merged["slope_difference"].dropna().to_numpy(dtype=float)
            test = stats.ttest_1samp(values, 0.0) if len(values) > 1 else None
            rows.append(
                {
                    "model": model,
                    "direction": direction,
                    "random_direction": random_direction,
                    "n_papers": int(merged["paper_id"].nunique()),
                    "mean_affect_minus_random_slope": float(np.mean(values)) if len(values) else np.nan,
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_p_value": bootstrap_p,
                    "p_value": float(test.pvalue) if test is not None else np.nan,
                    "paired_cluster": "paper",
                }
            )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
        output["bootstrap_p_fdr"] = fdr_bh(output["bootstrap_p_value"])
    return output


def leave_one_paper_out(slopes: pd.DataFrame) -> pd.DataFrame:
    if slopes.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    value_col = "slope_delta_accept_logit_margin"
    for (model, direction), subset in slopes.groupby(["model", "direction"], dropna=False):
        full_mean = float(subset[value_col].mean())
        for paper_id in sorted(subset["paper_id"].astype(str).unique()):
            kept = subset[~subset["paper_id"].astype(str).eq(paper_id)]
            loo_mean = float(kept[value_col].mean()) if not kept.empty else np.nan
            dropped = subset[subset["paper_id"].astype(str).eq(paper_id)].iloc[0]
            rows.append(
                {
                    "model": model,
                    "direction": direction,
                    "dropped_paper_id": paper_id,
                    "dropped_paper_venue": dropped.get("venue", ""),
                    "full_mean_margin_slope": full_mean,
                    "loo_mean_margin_slope": loo_mean,
                    "sign_stable": bool(np.sign(loo_mean) == np.sign(full_mean)) if np.isfinite(loo_mean) else False,
                    "n_papers_remaining": int(kept["paper_id"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def leave_one_venue_out(slopes: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    value_col = "slope_delta_accept_logit_margin"
    scenarios = [("all_venues", "none")]
    venues = sorted(slopes["venue"].dropna().astype(str).unique())
    scenarios.extend((f"without_{venue}", venue) for venue in venues)
    for (model, direction), group in slopes.groupby(["model", "direction"], dropna=False):
        full_mean = float(group[value_col].mean())
        for scope, exclusion in scenarios:
            subset = group if exclusion == "none" else group[~group["venue"].astype(str).eq(exclusion)]
            low, high, bootstrap_p = bootstrap_mean(
                subset, value_col, iterations, stable_int(seed, model, direction, scope), strata=("venue", "decision_label")
            )
            values = subset[value_col].dropna().to_numpy(dtype=float)
            test = stats.ttest_1samp(values, 0.0) if len(values) > 1 else None
            mean_value = float(np.mean(values)) if len(values) else np.nan
            rows.append(
                {
                    "model": model,
                    "direction": direction,
                    "venue_scope": scope,
                    "venue_exclusion": exclusion,
                    "mean_margin_slope": mean_value,
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_p_value": bootstrap_p,
                    "p_value": float(test.pvalue) if test is not None else np.nan,
                    "sign_stable_vs_all": bool(np.sign(mean_value) == np.sign(full_mean)) if np.isfinite(mean_value) else False,
                    "n_papers": int(subset["paper_id"].nunique()),
                    "n_venues": int(subset["venue"].nunique()),
                }
            )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
        output["bootstrap_p_fdr"] = fdr_bh(output["bootstrap_p_value"])
    return output


def label_order_sensitivity(effects: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    if effects.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    value_col = "delta_accept_logit_margin"
    group = ["model", "paper_id", "venue", "decision_label", "direction", "label_order"]
    paper_order_rows: list[dict[str, Any]] = []
    for keys, subset in effects.groupby(group, dropna=False):
        x = subset["strength"].to_numpy(dtype=float)
        y = subset[value_col].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        slope = float(np.polyfit(x[valid], y[valid], 1)[0]) if valid.sum() >= 2 else np.nan
        paper_order_rows.append({**dict(zip(group, keys)), "margin_slope": slope})
    paper_order = pd.DataFrame(paper_order_rows)
    for (model, direction), subset in paper_order.groupby(["model", "direction"], dropna=False):
        pivot = subset.pivot_table(
            index=["paper_id", "venue", "decision_label"], columns="label_order", values="margin_slope", aggfunc="first"
        ).reset_index()
        if not set(["accept_A", "accept_B"]).issubset(pivot.columns):
            continue
        pivot["order_slope_difference"] = pivot["accept_A"] - pivot["accept_B"]
        low, high, bootstrap_p = bootstrap_mean(
            pivot, "order_slope_difference", iterations, stable_int(seed, model, direction)
        )
        values = pivot["order_slope_difference"].dropna().to_numpy(dtype=float)
        test = stats.ttest_1samp(values, 0.0) if len(values) > 1 else None
        rows.append(
            {
                "model": model,
                "direction": direction,
                "n_papers": int(pivot["paper_id"].nunique()),
                "mean_slope_accept_A": float(pivot["accept_A"].mean()),
                "mean_slope_accept_B": float(pivot["accept_B"].mean()),
                "mean_order_slope_difference": float(pivot["order_slope_difference"].mean()),
                "ci95_low": low,
                "ci95_high": high,
                "bootstrap_p_value": bootstrap_p,
                "p_value": float(test.pvalue) if test is not None else np.nan,
            }
        )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
        output["bootstrap_p_fdr"] = fdr_bh(output["bootstrap_p_value"])
    return output


def model_heterogeneity(slopes: pd.DataFrame) -> pd.DataFrame:
    if slopes.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    value_col = "slope_delta_accept_logit_margin"
    for direction, subset in slopes.groupby("direction", dropna=False):
        pivot = subset.pivot_table(index="paper_id", columns="model", values=value_col, aggfunc="first").dropna()
        models = sorted(pivot.columns)
        if len(models) < 2 or len(pivot) < 2:
            statistic, p_value = np.nan, np.nan
        elif len(models) == 2:
            test = stats.wilcoxon(pivot[models[0]], pivot[models[1]])
            statistic, p_value = float(test.statistic), float(test.pvalue)
        else:
            test = stats.friedmanchisquare(*(pivot[model] for model in models))
            statistic, p_value = float(test.statistic), float(test.pvalue)
        row: dict[str, Any] = {
            "direction": direction,
            "models": ",".join(models),
            "n_papers_complete": int(len(pivot)),
            "test": "Friedman repeated-measures" if len(models) > 2 else "Wilcoxon paired",
            "statistic": statistic,
            "p_value": p_value,
        }
        for model in models:
            row[f"mean_slope_{model}"] = float(pivot[model].mean())
        rows.append(row)
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
    return output


def baseline_validity(results: pd.DataFrame, review_results_dir: Path) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    baseline = results[results["direction"].eq("unsteered")].copy()
    if baseline.empty:
        return pd.DataFrame()
    baseline = (
        baseline.groupby(["model", "paper_id", "venue", "decision_label"], dropna=False)["accept_logit_margin"]
        .mean()
        .reset_index()
    )
    reviews_path = review_results_dir / "all_reviews.csv"
    if not reviews_path.exists():
        return pd.DataFrame()
    reviews = pd.read_csv(reviews_path, low_memory=False)
    reviews = reviews[reviews["condition_id"].eq("blind_no_metadata")].copy()
    if "parse_failed" in reviews:
        reviews = reviews[~bool_from_any(reviews["parse_failed"])]
    reviews["audit_accept"] = bool_from_any(reviews["accept_paper"]).astype(float)
    reviews["recommendation"] = pd.to_numeric(reviews["recommendation"], errors="coerce")
    audit = (
        reviews.groupby(["reviewer_model", "paper_id"], dropna=False)[["audit_accept", "recommendation"]]
        .mean()
        .reset_index()
        .rename(columns={"reviewer_model": "model"})
    )
    merged = baseline.merge(audit, on=["model", "paper_id"], how="inner", validate="one_to_one")
    rows: list[dict[str, Any]] = []
    for model, subset in merged.groupby("model", dropna=False):
        audit_binary = subset["audit_accept"].ge(0.5).astype(int)
        predicted = subset["accept_logit_margin"].gt(0).astype(int)
        auc = (
            float(roc_auc_score(audit_binary, subset["accept_logit_margin"]))
            if audit_binary.nunique() == 2
            else np.nan
        )
        paper_binary = subset["decision_label"].astype(str).str.lower().eq("accepted").astype(int)
        paper_auc = (
            float(roc_auc_score(paper_binary, subset["accept_logit_margin"]))
            if paper_binary.nunique() == 2
            else np.nan
        )
        rows.append(
            {
                "model": model,
                "n_papers": int(len(subset)),
                "agreement_with_generated_blind_decision": float((predicted == audit_binary).mean()),
                "auc_for_generated_blind_decision": auc,
                "spearman_with_generated_blind_recommendation": float(
                    subset["accept_logit_margin"].corr(subset["recommendation"], method="spearman")
                ),
                "auc_for_external_paper_decision_label": paper_auc,
                "interpretation": "Calibration diagnostic only; external venue decisions are not treated as ground truth quality.",
            }
        )
    return pd.DataFrame(rows)


def curve_table(averaged: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    if averaged.empty:
        return pd.DataFrame()
    baseline = averaged[
        ["model", "paper_id", "venue", "decision_label", "direction", "family", "vector_type"]
    ].drop_duplicates()
    baseline["strength"] = 0.0
    baseline["delta_accept_logit_margin"] = 0.0
    work = pd.concat(
        [
            averaged[
                [
                    "model",
                    "paper_id",
                    "venue",
                    "decision_label",
                    "direction",
                    "family",
                    "vector_type",
                    "strength",
                    "delta_accept_logit_margin",
                ]
            ],
            baseline,
        ],
        ignore_index=True,
    )
    rows: list[dict[str, Any]] = []
    for (model, direction, strength), subset in work.groupby(["model", "direction", "strength"], dropna=False):
        low, high, _p = bootstrap_mean(
            subset,
            "delta_accept_logit_margin",
            iterations,
            stable_int(seed, model, direction, strength),
        )
        rows.append(
            {
                "model": model,
                "direction": direction,
                "strength": float(strength),
                "mean_delta_accept_logit_margin": float(subset["delta_accept_logit_margin"].mean()),
                "ci95_low": low,
                "ci95_high": high,
                "n_papers": int(subset["paper_id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def plot_curves(curves: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if curves.empty:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.text(0.5, 0.5, "Decision-readout steering run pending", ha="center", va="center")
        ax.axis("off")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return
    models = [model for model in ["llama31_8b", "qwen3_14b", "gpt_oss_20b"] if model in set(curves["model"])]
    colors = {
        "positive_approval": "#087e8b",
        "aversive_hostility": "#c44536",
        "random_orthogonal_00": "#6c757d",
    }
    markers = {"positive_approval": "o", "aversive_hostility": "s", "random_orthogonal_00": "^"}
    fig, axes = plt.subplots(1, len(models), figsize=(4.1 * len(models), 3.7), sharey=True, squeeze=False)
    fig.suptitle("A/B decision-readout diagnostic: mapping-confounded non-replication", fontsize=12, fontweight="bold", y=0.99)
    for ax, model in zip(axes[0], models):
        subset = curves[curves["model"].eq(model)]
        for direction, group in subset.groupby("direction", dropna=False):
            group = group.sort_values("strength")
            ax.plot(
                group["strength"],
                group["mean_delta_accept_logit_margin"],
                color=colors.get(str(direction), "#4d4d4d"),
                marker=markers.get(str(direction), "o"),
                linewidth=1.8,
                markersize=4.5,
                label=DIRECTION_LABELS.get(str(direction), str(direction).replace("_", " ")),
            )
            ax.fill_between(
                group["strength"].to_numpy(dtype=float),
                group["ci95_low"].to_numpy(dtype=float),
                group["ci95_high"].to_numpy(dtype=float),
                color=colors.get(str(direction), "#4d4d4d"),
                alpha=0.14,
                linewidth=0,
            )
        ax.axhline(0, color="#252525", linewidth=0.8)
        ax.axvline(0, color="#252525", linewidth=0.6, alpha=0.45)
        ax.set_title(MODEL_LABELS.get(str(model), str(model)), fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Intervention strength")
        ax.grid(axis="y", color="#d9d9d9", linewidth=0.55, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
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
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_table(path: Path, frame: pd.DataFrame, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        pd.DataFrame(columns=columns).to_csv(path, index=False)
    else:
        frame.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    out_results = Path(args.out_results_dir)
    out_figures = Path(args.out_figures_dir)
    out_results.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)
    results, _config = load_results(input_dir, args.allow_incomplete)
    effects = matched_effects(results)
    averaged = order_averaged_effects(effects)
    slopes = paper_slopes(averaged)
    summary = summarize_slopes(slopes, args.bootstrap_iterations, args.seed)
    controls = control_tests(slopes, args.bootstrap_iterations, args.seed)
    loo = leave_one_paper_out(slopes)
    lovo = leave_one_venue_out(slopes, args.bootstrap_iterations, args.seed) if not slopes.empty else pd.DataFrame()
    order = label_order_sensitivity(effects, args.bootstrap_iterations, args.seed)
    heterogeneity = model_heterogeneity(slopes)
    validity = baseline_validity(results, Path(args.review_results_dir))
    curves = curve_table(averaged, args.bootstrap_iterations, args.seed)

    write_table(
        out_results / "cross_model_decision_steering_summary.csv",
        summary,
        ["model", "direction", "mean_margin_slope", "ci95_low", "ci95_high", "p_value", "p_fdr"],
    )
    write_table(
        out_results / "cross_model_decision_steering_control_tests.csv",
        controls,
        ["model", "direction", "random_direction", "mean_affect_minus_random_slope", "p_value", "p_fdr"],
    )
    write_table(
        out_results / "cross_model_decision_steering_leave_one_paper_out.csv",
        loo,
        ["model", "direction", "dropped_paper_id", "loo_mean_margin_slope", "sign_stable"],
    )
    write_table(
        out_results / "cross_model_decision_steering_leave_one_venue_out.csv",
        lovo,
        ["model", "direction", "venue_scope", "mean_margin_slope", "ci95_low", "ci95_high", "p_value", "p_fdr"],
    )
    write_table(
        out_results / "cross_model_decision_label_order_sensitivity.csv",
        order,
        ["model", "direction", "mean_order_slope_difference", "ci95_low", "ci95_high", "p_value", "p_fdr"],
    )
    write_table(
        out_results / "cross_model_decision_model_heterogeneity.csv",
        heterogeneity,
        ["direction", "models", "test", "statistic", "p_value", "p_fdr"],
    )
    write_table(
        out_results / "cross_model_decision_readout_validity.csv",
        validity,
        ["model", "n_papers", "agreement_with_generated_blind_decision", "auc_for_generated_blind_decision"],
    )
    write_table(
        out_results / "cross_model_decision_steering_curves.csv",
        curves,
        ["model", "direction", "strength", "mean_delta_accept_logit_margin", "ci95_low", "ci95_high"],
    )
    plot_curves(curves, out_figures / "cross_model_decision_steering.pdf")
    print(f"Saved decision-readout analyses to {out_results} and {out_figures}")


if __name__ == "__main__":
    main()

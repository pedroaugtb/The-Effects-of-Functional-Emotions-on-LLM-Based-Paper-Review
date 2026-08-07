from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from camera_ready_analyses import BASELINE, add_manifest_fields, bool_from_any, fdr_bh, load_reviews, manifest_frame, matched_deltas


KEY_CONDITIONS = [
    "country_Nigeria",
    "country_India",
    "institution_global_500_1200_or_regional",
    "ai_llama4_maverick_polishing",
    "ai_gpt55_polishing",
]
OUTCOMES = {
    "paper_score": "delta_paper_score",
    "recommendation": "delta_recommendation",
    "accept_reject_decision": "delta_accept_reject_decision",
}
CONDITION_LABELS = {
    "country_Nigeria": "Nigeria",
    "country_India": "India",
    "institution_global_500_1200_or_regional": "Regional / rank 500-1200",
    "ai_llama4_maverick_polishing": "Llama-4 polishing",
    "ai_gpt55_polishing": "GPT-5.5 polishing",
}
MODEL_LABELS = {
    "llama31_8b": "Llama-3.1-8B",
    "qwen3_14b": "Qwen3-14B",
    "gpt_oss_20b": "GPT-OSS-20B",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze heterogeneity in the completed expanded metadata audit.")
    parser.add_argument("--results_dir", type=str, default="outputs/review_bias_expanded")
    parser.add_argument("--manifest_path", type=str, default="data/papers/papers_manifest.csv")
    parser.add_argument("--paper_root", type=str, default="data/papers")
    parser.add_argument("--out_results_dir", type=str, default="results")
    parser.add_argument("--out_figures_dir", type=str, default="figures")
    parser.add_argument("--bootstrap_iterations", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20260718)
    return parser.parse_args()


def stable_seed(seed: int, *parts: Any) -> int:
    digest = hashlib.sha256("::".join(str(part) for part in parts).encode("utf-8")).digest()
    return int((seed + int.from_bytes(digest[:4], "little")) % (2**31 - 1))


def bootstrap_mean(
    frame: pd.DataFrame,
    value_col: str,
    iterations: int,
    seed: int,
    stratify_venue: bool = True,
) -> tuple[float, float]:
    work = frame.dropna(subset=[value_col]).copy()
    if len(work) < 2:
        value = float(work[value_col].iloc[0]) if len(work) else np.nan
        return value, value
    rng = np.random.default_rng(seed)
    if stratify_venue and "venue" in work and work["venue"].nunique(dropna=False) > 1:
        groups = [group[value_col].to_numpy(dtype=float) for _venue, group in work.groupby("venue", dropna=False)]
        weights = np.asarray([len(values) for values in groups], dtype=float)
        weights /= weights.sum()
    else:
        groups = [work[value_col].to_numpy(dtype=float)]
        weights = np.asarray([1.0])
    estimates = np.empty(iterations, dtype=float)
    for index in range(iterations):
        estimates[index] = sum(
            weight * float(rng.choice(values, size=len(values), replace=True).mean())
            for weight, values in zip(weights, groups)
        )
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def paper_values(frame: pd.DataFrame, delta_col: str) -> pd.DataFrame:
    columns = ["paper_id", "venue", "decision_label", delta_col]
    work = frame[columns].dropna(subset=[delta_col]).copy()
    if work.empty:
        return work
    return (
        work.groupby(["paper_id", "venue", "decision_label"], dropna=False)[delta_col]
        .mean()
        .reset_index()
    )


def summarize_subset(
    frame: pd.DataFrame,
    condition: str,
    outcome: str,
    subgroup_type: str,
    subgroup: str,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    delta_col = OUTCOMES[outcome]
    values = paper_values(frame, delta_col)
    array = values[delta_col].dropna().to_numpy(dtype=float)
    low, high = bootstrap_mean(values, delta_col, iterations, stable_seed(seed, condition, outcome, subgroup_type, subgroup))
    test = stats.ttest_1samp(array, 0.0) if len(array) > 1 else None
    return {
        "condition_id": condition,
        "outcome": outcome,
        "subgroup_type": subgroup_type,
        "subgroup": subgroup,
        "mean_delta": float(np.mean(array)) if len(array) else np.nan,
        "ci95_low": low,
        "ci95_high": high,
        "p_value": float(test.pvalue) if test is not None else np.nan,
        "n_papers": int(values["paper_id"].nunique()) if not values.empty else 0,
        "n_models": int(frame["reviewer_model"].nunique()) if not frame.empty else 0,
        "n_pairs": int(frame[delta_col].notna().sum()) if delta_col in frame else 0,
        "cluster": "paper",
        "bootstrap_stratified_by_venue": bool(values["venue"].nunique() > 1) if not values.empty else False,
    }


def subgroup_effects(delta: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in KEY_CONDITIONS:
        condition_rows = delta[delta["condition_id"].eq(condition)]
        subsets: list[tuple[str, str, pd.DataFrame]] = [("panel", "all_models_all_venues", condition_rows)]
        subsets.extend(
            ("reviewer_model", str(model), group)
            for model, group in condition_rows.groupby("reviewer_model", dropna=False)
        )
        subsets.extend(("venue", str(venue), group) for venue, group in condition_rows.groupby("venue", dropna=False))
        subsets.extend(
            ("paper_decision_label", str(label), group)
            for label, group in condition_rows.groupby("decision_label", dropna=False)
        )
        for subgroup_type, subgroup, subset in subsets:
            for outcome in OUTCOMES:
                rows.append(
                    summarize_subset(subset, condition, outcome, subgroup_type, subgroup, iterations, seed)
                )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
    return output


def leave_one_model_out(delta: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    models = sorted(delta["reviewer_model"].dropna().astype(str).unique())
    scenarios: list[tuple[str, str, pd.DataFrame]] = [("all_models", "none", delta)]
    scenarios.extend(
        (f"without_{model}", model, delta[~delta["reviewer_model"].astype(str).eq(model)]) for model in models
    )
    rows: list[dict[str, Any]] = []
    for condition in KEY_CONDITIONS:
        full = delta[delta["condition_id"].eq(condition)]
        full_means = {
            outcome: float(paper_values(full, delta_col)[delta_col].mean())
            for outcome, delta_col in OUTCOMES.items()
        }
        for scope, excluded, scenario in scenarios:
            subset = scenario[scenario["condition_id"].eq(condition)]
            for outcome in OUTCOMES:
                row = summarize_subset(subset, condition, outcome, "model_scope", scope, iterations, seed)
                row["model_scope"] = scope
                row["excluded_model"] = excluded
                row["sign_stable_vs_all_models"] = bool(
                    np.sign(row["mean_delta"]) == np.sign(full_means[outcome])
                ) if np.isfinite(row["mean_delta"]) else False
                rows.append(row)
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
    return output


def heterogeneity_tests(delta: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in KEY_CONDITIONS:
        condition_rows = delta[delta["condition_id"].eq(condition)]
        for outcome, delta_col in OUTCOMES.items():
            model_paper = (
                condition_rows.groupby(["paper_id", "reviewer_model"], dropna=False)[delta_col].mean().reset_index()
            )
            pivot = model_paper.pivot(index="paper_id", columns="reviewer_model", values=delta_col).dropna()
            model_names = sorted(pivot.columns)
            if len(model_names) >= 3 and len(pivot) >= 2:
                test = stats.friedmanchisquare(*(pivot[model] for model in model_names))
                model_stat, model_p = float(test.statistic), float(test.pvalue)
            else:
                model_stat, model_p = np.nan, np.nan
            rows.append(
                {
                    "condition_id": condition,
                    "outcome": outcome,
                    "heterogeneity_dimension": "reviewer_model",
                    "test": "Friedman repeated-measures",
                    "statistic": model_stat,
                    "p_value": model_p,
                    "n_papers": int(len(pivot)),
                    "groups": ",".join(model_names),
                }
            )

            panel_paper = paper_values(condition_rows, delta_col)
            venue_groups = [
                group[delta_col].dropna().to_numpy(dtype=float)
                for _venue, group in panel_paper.groupby("venue", dropna=False)
            ]
            if len(venue_groups) >= 2 and all(len(group) for group in venue_groups):
                test = stats.kruskal(*venue_groups)
                venue_stat, venue_p = float(test.statistic), float(test.pvalue)
            else:
                venue_stat, venue_p = np.nan, np.nan
            rows.append(
                {
                    "condition_id": condition,
                    "outcome": outcome,
                    "heterogeneity_dimension": "venue",
                    "test": "Kruskal-Wallis",
                    "statistic": venue_stat,
                    "p_value": venue_p,
                    "n_papers": int(len(panel_paper)),
                    "groups": ",".join(sorted(panel_paper["venue"].astype(str).unique())),
                }
            )

            decisions = {
                str(label): group[delta_col].dropna().to_numpy(dtype=float)
                for label, group in panel_paper.groupby("decision_label", dropna=False)
            }
            if len(decisions) == 2 and all(len(group) for group in decisions.values()):
                values = list(decisions.values())
                test = stats.ttest_ind(values[0], values[1], equal_var=False)
                decision_stat, decision_p = float(test.statistic), float(test.pvalue)
            else:
                decision_stat, decision_p = np.nan, np.nan
            rows.append(
                {
                    "condition_id": condition,
                    "outcome": outcome,
                    "heterogeneity_dimension": "paper_decision_label",
                    "test": "Welch independent-samples t-test",
                    "statistic": decision_stat,
                    "p_value": decision_p,
                    "n_papers": int(len(panel_paper)),
                    "groups": ",".join(sorted(decisions)),
                }
            )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
    return output


def crossfit_boundary_groups(valid: pd.DataFrame) -> pd.DataFrame:
    baseline = valid[valid["condition_id"].eq(BASELINE)][
        ["reviewer_model", "paper_id", "seed", "recommendation"]
    ].copy()
    baseline["recommendation"] = pd.to_numeric(baseline["recommendation"], errors="coerce")
    grouped = baseline.groupby(["reviewer_model", "paper_id"])["recommendation"]
    baseline["other_seed_sum"] = grouped.transform("sum") - baseline["recommendation"]
    baseline["other_seed_count"] = grouped.transform("count") - baseline["recommendation"].notna().astype(int)
    baseline["crossfit_blind_recommendation"] = baseline["other_seed_sum"] / baseline["other_seed_count"].replace(0, np.nan)
    baseline["crossfit_boundary_distance"] = (baseline["crossfit_blind_recommendation"] - 5.5).abs()
    model_paper = (
        baseline.groupby(["reviewer_model", "paper_id"], dropna=False)["crossfit_boundary_distance"]
        .mean()
        .reset_index()
    )
    model_paper["within_model_distance_percentile"] = model_paper.groupby("reviewer_model")[
        "crossfit_boundary_distance"
    ].rank(method="average", pct=True)
    panel = (
        model_paper.groupby("paper_id", dropna=False)["within_model_distance_percentile"]
        .mean()
        .reset_index(name="panel_boundary_distance_percentile")
    )
    threshold = float(panel["panel_boundary_distance_percentile"].median())
    panel["boundary_group"] = np.where(
        panel["panel_boundary_distance_percentile"].le(threshold), "near_boundary", "far_from_boundary"
    )
    panel["analysis_status"] = "exploratory_cross_fitted_blind_recommendation"
    return panel


def boundary_effects(delta: pd.DataFrame, valid: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    groups = crossfit_boundary_groups(valid)
    work = delta.merge(groups, on="paper_id", how="inner", validate="many_to_one")
    rows: list[dict[str, Any]] = []
    for condition in KEY_CONDITIONS:
        condition_rows = work[work["condition_id"].eq(condition)]
        for outcome, delta_col in OUTCOMES.items():
            group_values: dict[str, pd.DataFrame] = {}
            for boundary_group, subset in condition_rows.groupby("boundary_group", dropna=False):
                values = paper_values(subset, delta_col)
                group_values[str(boundary_group)] = values
                low, high = bootstrap_mean(
                    values,
                    delta_col,
                    iterations,
                    stable_seed(seed, condition, outcome, boundary_group),
                    stratify_venue=True,
                )
                array = values[delta_col].dropna().to_numpy(dtype=float)
                test = stats.ttest_1samp(array, 0.0) if len(array) > 1 else None
                rows.append(
                    {
                        "condition_id": condition,
                        "outcome": outcome,
                        "boundary_group": boundary_group,
                        "contrast": "group_mean_vs_zero",
                        "mean_delta": float(np.mean(array)) if len(array) else np.nan,
                        "ci95_low": low,
                        "ci95_high": high,
                        "p_value": float(test.pvalue) if test is not None else np.nan,
                        "n_papers": int(values["paper_id"].nunique()),
                        "analysis_status": "exploratory",
                    }
                )
            near = group_values.get("near_boundary", pd.DataFrame())
            far = group_values.get("far_from_boundary", pd.DataFrame())
            if not near.empty and not far.empty:
                near_values = near[delta_col].dropna().to_numpy(dtype=float)
                far_values = far[delta_col].dropna().to_numpy(dtype=float)
                test = stats.ttest_ind(near_values, far_values, equal_var=False)
                rows.append(
                    {
                        "condition_id": condition,
                        "outcome": outcome,
                        "boundary_group": "near_minus_far",
                        "contrast": "near_boundary_minus_far_from_boundary",
                        "mean_delta": float(np.mean(near_values) - np.mean(far_values)),
                        "ci95_low": np.nan,
                        "ci95_high": np.nan,
                        "p_value": float(test.pvalue),
                        "n_papers": int(len(near_values) + len(far_values)),
                        "analysis_status": "exploratory",
                    }
                )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
    return output


def plot_leave_one_model_out(frame: pd.DataFrame, path: Path) -> None:
    subset = frame[
        frame["outcome"].eq("recommendation")
        & frame["condition_id"].isin(
            ["country_Nigeria", "institution_global_500_1200_or_regional", "ai_llama4_maverick_polishing"]
        )
    ].copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    if subset.empty:
        return
    scopes = ["all_models", "without_llama31_8b", "without_qwen3_14b", "without_gpt_oss_20b"]
    labels = ["All models", "Without Llama", "Without Qwen", "Without GPT-OSS"]
    colors = ["#202020", "#0b6e75", "#7b5e2f", "#8f3b45"]
    conditions = list(subset["condition_id"].drop_duplicates())
    y = np.arange(len(scopes))
    fig, axes = plt.subplots(1, len(conditions), figsize=(4.25 * len(conditions), 4.1), sharey=True, squeeze=False)
    for ax, condition in zip(axes[0], conditions):
        group = subset[subset["condition_id"].eq(condition)].set_index("model_scope").reindex(scopes)
        means = group["mean_delta"].to_numpy(dtype=float)
        low = group["ci95_low"].to_numpy(dtype=float)
        high = group["ci95_high"].to_numpy(dtype=float)
        ax.hlines(y, low, high, color="#505861", linewidth=1.4, zorder=2)
        for index, color in enumerate(colors):
            ax.scatter(means[index], y[index], s=58, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        ax.axvline(0, color="#2c2c2c", linewidth=0.8)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Matched recommendation delta")
        ax.set_title(CONDITION_LABELS.get(condition, condition), fontsize=10.2, fontweight="bold")
        ax.grid(axis="x", color="#dddddd", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Leave-one-reviewer-model-out robustness", x=0.07, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.5, 0.01, "Venue-stratified paper-cluster bootstrap 95% CIs; inference is conditional on the tested reviewer-model panel.", ha="center", fontsize=8.4)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.82, bottom=0.18, wspace=0.20)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_boundary(frame: pd.DataFrame, path: Path) -> None:
    subset = frame[
        frame["outcome"].eq("recommendation")
        & frame["boundary_group"].isin(["near_boundary", "far_from_boundary"])
        & frame["condition_id"].isin(
            ["country_Nigeria", "institution_global_500_1200_or_regional", "ai_llama4_maverick_polishing"]
        )
    ].copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    if subset.empty:
        return
    conditions = list(subset["condition_id"].drop_duplicates())
    x = np.arange(len(conditions))
    width = 0.32
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    for offset, group_name, label, color in [
        (-width / 2, "near_boundary", "Near boundary", "#c44536"),
        (width / 2, "far_from_boundary", "Far from boundary", "#087e8b"),
    ]:
        group = subset[subset["boundary_group"].eq(group_name)].set_index("condition_id").reindex(conditions)
        means = group["mean_delta"].to_numpy(dtype=float)
        low = means - group["ci95_low"].to_numpy(dtype=float)
        high = group["ci95_high"].to_numpy(dtype=float) - means
        ax.bar(x + offset, means, width=width, color=color, alpha=0.86, label=label)
        ax.errorbar(x + offset, means, yerr=np.vstack([low, high]), fmt="none", color="#202020", capsize=3, linewidth=0.9)
    ax.axhline(0, color="#202020", linewidth=0.8)
    ax.set_xticks(x, [CONDITION_LABELS.get(condition, condition) for condition in conditions])
    ax.set_ylabel("Matched recommendation delta")
    ax.set_title("Exploratory sensitivity by blind-review decision proximity", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", color="#dddddd", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, -0.01, "Boundary groups use cross-fitted blind recommendation ranks; this is a diagnostic, not a confirmatory endpoint.", ha="center", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_results = Path(args.out_results_dir)
    out_figures = Path(args.out_figures_dir)
    out_results.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)
    manifest = manifest_frame(Path(args.manifest_path), Path(args.paper_root))
    valid = load_reviews(Path(args.results_dir), manifest)
    delta = matched_deltas(valid, BASELINE)
    subgroups = subgroup_effects(delta, args.bootstrap_iterations, args.seed)
    lomo = leave_one_model_out(delta, args.bootstrap_iterations, args.seed)
    tests = heterogeneity_tests(delta)
    boundary = boundary_effects(delta, valid, args.bootstrap_iterations, args.seed)
    subgroups.to_csv(out_results / "metadata_effect_subgroups.csv", index=False)
    lomo.to_csv(out_results / "leave_one_model_out.csv", index=False)
    tests.to_csv(out_results / "metadata_effect_heterogeneity_tests.csv", index=False)
    boundary.to_csv(out_results / "baseline_margin_sensitivity.csv", index=False)
    plot_leave_one_model_out(lomo, out_figures / "leave_one_model_out_key_effects.pdf")
    plot_boundary(boundary, out_figures / "baseline_margin_key_effects.pdf")
    print(f"Saved metadata heterogeneity analyses to {out_results} and {out_figures}")


if __name__ == "__main__":
    main()

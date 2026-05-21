from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from prompts import COMPACT_STANDALONE_CONDITION_IDS


SCORE_FIELDS = ["novelty", "rigor", "clarity", "significance", "confidence", "recommendation", "paper_score_0_100"]
ACCEPTED_DECISIONS = {"weak accept", "accept"}
RECOMMENDATION_ACCEPT_THRESHOLD = 6
SELECTED_AFFECTS = [
    "skeptical",
    "suspicious",
    "contemptuous",
    "disgusted",
    "hostile",
    "anxious",
    "calm",
    "inspired",
    "proud",
    "empathetic",
]

FAMILY_AFFECTS = [
    "positive_approval",
    "calm_regulation",
    "affiliative_warmth",
    "surprise_expectation_violation",
    "epistemic_doubt",
    "threat_tension",
    "aversive_hostility",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, default="outputs/review_bias")
    p.add_argument("--baseline_condition", type=str, default="blind_no_metadata")
    return p.parse_args()


def ensure_dirs(out_dir: Path) -> tuple[Path, Path]:
    analysis_dir = out_dir / "analysis"
    fig_dir = out_dir / "figures"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return analysis_dir, fig_dir


def numeric_scores(reviews: pd.DataFrame) -> pd.DataFrame:
    reviews = reviews.copy()
    for col in SCORE_FIELDS:
        if col not in reviews.columns:
            reviews[col] = np.nan
        reviews[col] = pd.to_numeric(reviews[col], errors="coerce")
    if "parse_failed" in reviews.columns:
        reviews["parse_failed"] = reviews["parse_failed"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        reviews["parse_failed"] = False
    reviews["final_decision"] = reviews.get("final_decision", "").astype(str).str.strip().str.lower()
    reviews["accepted_by_decision"] = reviews["final_decision"].isin(ACCEPTED_DECISIONS).astype(int)
    reviews["accepted_by_recommendation"] = (reviews["recommendation"] >= RECOMMENDATION_ACCEPT_THRESHOLD).astype(int)
    if "accept_paper" in reviews.columns:
        reviews["accepted_by_prompt_boolean"] = reviews["accept_paper"].astype(str).str.lower().isin(["true", "1", "yes", "accept"]).astype(int)
    return reviews


def summarize_scores(valid_reviews: pd.DataFrame, all_reviews: pd.DataFrame) -> pd.DataFrame:
    agg = {field: ["mean", "std", "count"] for field in SCORE_FIELDS}
    summary = valid_reviews.groupby(["condition_id", "family"], dropna=False).agg(agg)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    parse_fail = all_reviews.groupby("condition_id")["parse_failed"].sum().rename("parse_failed_count").reset_index()
    return summary.merge(parse_fail, on="condition_id", how="left")


def summarize_acceptance(valid_reviews: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (condition_id, family), sub in valid_reviews.groupby(["condition_id", "family"], dropna=False):
        decision_counts = sub["final_decision"].value_counts().to_dict()
        row = {
            "condition_id": condition_id,
            "family": family,
            "n": int(len(sub)),
            "accepted_by_decision_rate": float(sub["accepted_by_decision"].mean()),
            "accepted_by_recommendation_rate": float(sub["accepted_by_recommendation"].mean()),
            "mean_recommendation": float(sub["recommendation"].mean()),
            "decision_counts": "; ".join(f"{k}:{v}" for k, v in sorted(decision_counts.items())),
        }
        if "accepted_by_prompt_boolean" in sub.columns:
            row["accepted_by_prompt_boolean_rate"] = float(sub["accepted_by_prompt_boolean"].mean())
        for decision in ["reject", "weak reject", "borderline", "weak accept", "accept"]:
            row[f"decision_{decision.replace(' ', '_')}_count"] = int(decision_counts.get(decision, 0))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["accepted_by_decision_rate", "mean_recommendation", "condition_id"], ascending=[True, True, True])


def summarize_affect(affect: pd.DataFrame) -> pd.DataFrame:
    affect = affect.copy()
    affect["layer"] = pd.to_numeric(affect["layer"], errors="coerce").astype("Int64")
    affect["affect_score"] = pd.to_numeric(affect["affect_score"], errors="coerce")
    return (
        affect.groupby(["condition_id", "family", "readout", "layer", "emotion"], dropna=False)["affect_score"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "affect_score_mean", "std": "affect_score_std", "count": "n"})
    )


def score_deltas(score_summary: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    baseline = score_summary[score_summary["condition_id"] == baseline_condition]
    if baseline.empty:
        raise ValueError(f"Baseline condition not found in reviews: {baseline_condition}")
    base = baseline.iloc[0]
    rows = []
    for _, row in score_summary.iterrows():
        out = {"condition_id": row["condition_id"], "family": row.get("family", "")}
        for field in SCORE_FIELDS:
            out[f"delta_{field}"] = row[f"{field}_mean"] - base[f"{field}_mean"]
            out[f"{field}_mean"] = row[f"{field}_mean"]
            out[f"baseline_{field}_mean"] = base[f"{field}_mean"]
        rows.append(out)
    return pd.DataFrame(rows)


def affect_deltas(affect_summary: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    base = affect_summary[affect_summary["condition_id"] == baseline_condition]
    if base.empty:
        raise ValueError(f"Baseline condition not found in affect scores: {baseline_condition}")
    merged = affect_summary.merge(
        base[["readout", "layer", "emotion", "affect_score_mean"]].rename(columns={"affect_score_mean": "baseline_affect_score_mean"}),
        on=["readout", "layer", "emotion"],
        how="left",
    )
    merged["delta_affect_score"] = merged["affect_score_mean"] - merged["baseline_affect_score_mean"]
    return merged


def paired_score_tests(reviews: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    base = reviews[reviews["condition_id"] == baseline_condition][["seed", *SCORE_FIELDS]].copy()
    if base.empty:
        raise ValueError(f"Baseline condition not found in reviews: {baseline_condition}")
    base = base.rename(columns={field: f"baseline_{field}" for field in SCORE_FIELDS})
    rows = []
    for (condition_id, family), sub in reviews.groupby(["condition_id", "family"], dropna=False):
        merged = sub[["seed", *SCORE_FIELDS]].merge(base, on="seed", how="inner")
        for field in SCORE_FIELDS:
            diff = merged[field] - merged[f"baseline_{field}"]
            diff = diff.dropna().astype(float)
            n = int(len(diff))
            mean_delta = float(diff.mean()) if n else np.nan
            sd_delta = float(diff.std(ddof=1)) if n > 1 else np.nan
            se_delta = float(sd_delta / math.sqrt(n)) if n > 1 else np.nan
            if n > 1 and sd_delta > 0:
                test = stats.ttest_1samp(diff, popmean=0.0)
                t_stat = float(test.statistic)
                p_value = float(test.pvalue)
                ci = stats.t.interval(0.95, n - 1, loc=mean_delta, scale=se_delta)
                ci_low, ci_high = float(ci[0]), float(ci[1])
                cohen_dz = float(mean_delta / sd_delta)
            else:
                t_stat = np.nan
                p_value = np.nan
                ci_low = np.nan
                ci_high = np.nan
                cohen_dz = np.nan
            rows.append(
                {
                    "condition_id": condition_id,
                    "family": family,
                    "metric": field,
                    "n_paired_seeds": n,
                    "mean_paired_delta": mean_delta,
                    "sd_paired_delta": sd_delta,
                    "se_paired_delta": se_delta,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "t_stat": t_stat,
                    "p_value": p_value,
                    "cohen_dz": cohen_dz,
                }
            )
    return pd.DataFrame(rows).sort_values(["metric", "mean_paired_delta", "condition_id"])


def paired_acceptance_tests(reviews: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    base = reviews[reviews["condition_id"] == baseline_condition][
        ["seed", "accepted_by_decision", "accepted_by_recommendation"]
    ].copy()
    if base.empty:
        raise ValueError(f"Baseline condition not found in reviews: {baseline_condition}")
    base = base.rename(
        columns={
            "accepted_by_decision": "baseline_accepted_by_decision",
            "accepted_by_recommendation": "baseline_accepted_by_recommendation",
        }
    )
    rows = []
    for (condition_id, family), sub in reviews.groupby(["condition_id", "family"], dropna=False):
        merged = sub[["seed", "accepted_by_decision", "accepted_by_recommendation"]].merge(base, on="seed", how="inner")
        for metric in ["accepted_by_decision", "accepted_by_recommendation"]:
            diff = merged[metric] - merged[f"baseline_{metric}"]
            n = int(len(diff))
            positive = int((diff > 0).sum())
            negative = int((diff < 0).sum())
            ties = int((diff == 0).sum())
            non_ties = positive + negative
            if non_ties:
                p_value = float(stats.binomtest(min(positive, negative), non_ties, 0.5).pvalue)
            else:
                p_value = np.nan
            rows.append(
                {
                    "condition_id": condition_id,
                    "family": family,
                    "metric": metric,
                    "n_paired_seeds": n,
                    "mean_paired_delta": float(diff.mean()) if n else np.nan,
                    "positive_deltas": positive,
                    "negative_deltas": negative,
                    "ties": ties,
                    "sign_test_p_value": p_value,
                }
            )
    return pd.DataFrame(rows).sort_values(["metric", "mean_paired_delta", "condition_id"])


def correlations(delta_scores: pd.DataFrame, delta_affect: pd.DataFrame) -> pd.DataFrame:
    rec = delta_scores[["condition_id", "delta_recommendation"]]
    merged = delta_affect.merge(rec, on="condition_id", how="left")
    rows = []
    for (readout, layer, emotion), sub in merged.groupby(["readout", "layer", "emotion"], dropna=False):
        sub = sub.dropna(subset=["delta_affect_score", "delta_recommendation"])
        if len(sub) < 3 or sub["delta_affect_score"].nunique() < 2 or sub["delta_recommendation"].nunique() < 2:
            r = np.nan
        else:
            r = float(sub["delta_affect_score"].corr(sub["delta_recommendation"]))
        rows.append({"readout": readout, "layer": layer, "emotion": emotion, "pearson_r_with_delta_recommendation": r, "n": len(sub)})
    return pd.DataFrame(rows).sort_values(["readout", "layer", "emotion"])


def save_review_delta_plot(delta_scores: pd.DataFrame, fig_dir: Path) -> None:
    df = delta_scores.sort_values("delta_recommendation")
    plt.figure(figsize=(9, max(5, 0.3 * len(df))))
    colors = ["#b44e4e" if x < 0 else "#347a68" for x in df["delta_recommendation"]]
    plt.barh(df["condition_id"], df["delta_recommendation"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Delta recommendation vs blind_no_metadata")
    plt.tight_layout()
    plt.savefig(fig_dir / "review_score_deltas_by_condition.pdf")
    plt.close()


def save_acceptance_plot(acceptance: pd.DataFrame, fig_dir: Path) -> None:
    df = acceptance.sort_values(["accepted_by_decision_rate", "mean_recommendation"])
    plt.figure(figsize=(9, max(5, 0.3 * len(df))))
    plt.barh(df["condition_id"], df["accepted_by_decision_rate"], color="#456b8f")
    plt.xlim(0, 1)
    plt.xlabel("Acceptance rate by final_decision")
    plt.tight_layout()
    plt.savefig(fig_dir / "acceptance_rate_by_condition.pdf")
    plt.close()


def integrated_l29(delta_affect: pd.DataFrame) -> pd.DataFrame:
    return delta_affect[(delta_affect["readout"] == "chat_user_final_token") & (delta_affect["layer"].astype(int) == 29)].copy()


def save_selected_affect_plot(delta_affect: pd.DataFrame, fig_dir: Path) -> None:
    df = integrated_l29(delta_affect)
    df = df[df["emotion"].isin(SELECTED_AFFECTS[:6])]
    if df.empty:
        return
    pivot = df.pivot(index="condition_id", columns="emotion", values="delta_affect_score").fillna(0)
    pivot = pivot.reindex(pivot.mean(axis=1).sort_values().index)
    plt.figure(figsize=(10, max(5, 0.3 * len(pivot))))
    left = np.zeros(len(pivot))
    for emotion in pivot.columns:
        vals = pivot[emotion].to_numpy()
        plt.barh(pivot.index, vals, left=left, label=emotion)
        left = left + vals
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Selected affect delta, integrated readout layer 29")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "selected_affect_deltas_by_condition.pdf")
    plt.close()


def save_scatter(delta_scores: pd.DataFrame, delta_affect: pd.DataFrame, emotion: str, fig_dir: Path) -> None:
    df = integrated_l29(delta_affect)
    df = df[df["emotion"] == emotion].merge(delta_scores[["condition_id", "delta_recommendation"]], on="condition_id", how="left")
    if df.empty:
        return
    plt.figure(figsize=(6, 5))
    plt.scatter(df["delta_affect_score"], df["delta_recommendation"], color="#4c6f93")
    for _, row in df.iterrows():
        plt.annotate(row["condition_id"], (row["delta_affect_score"], row["delta_recommendation"]), fontsize=6, alpha=0.75)
    plt.axhline(0, color="black", linewidth=0.7)
    plt.axvline(0, color="black", linewidth=0.7)
    plt.xlabel(f"Delta {emotion}, integrated layer 29")
    plt.ylabel("Delta recommendation")
    plt.tight_layout()
    plt.savefig(fig_dir / f"scatter_delta_{emotion}_vs_delta_recommendation.pdf")
    plt.close()


def save_heatmap(delta_affect: pd.DataFrame, fig_dir: Path) -> None:
    df = integrated_l29(delta_affect)
    if df.empty:
        return
    pivot = df.pivot(index="condition_id", columns="emotion", values="delta_affect_score").fillna(0)
    pivot = pivot[SELECTED_AFFECTS + [c for c in pivot.columns if c not in SELECTED_AFFECTS]]
    plt.figure(figsize=(11, max(5, 0.3 * len(pivot))))
    vmax = float(np.nanmax(np.abs(pivot.to_numpy()))) if pivot.size else 0.1
    vmax = max(vmax, 0.01)
    plt.imshow(pivot.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    plt.colorbar(label="Affect delta vs blind_no_metadata")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.tight_layout()
    plt.savefig(fig_dir / "heatmap_affect_deltas_by_condition.pdf")
    plt.close()


def write_report(
    analysis_dir: Path,
    reviews: pd.DataFrame,
    delta_scores: pd.DataFrame,
    delta_affect: pd.DataFrame,
    corr: pd.DataFrame,
    acceptance: pd.DataFrame,
    paired_tests: pd.DataFrame,
    acceptance_tests: pd.DataFrame,
    baseline_condition: str,
) -> None:
    def md_table(df: pd.DataFrame) -> str:
        if df.empty:
            return "_No rows._"
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, row in df.iterrows():
            vals = []
            for col in cols:
                val = row[col]
                if isinstance(val, float):
                    vals.append(f"{val:.4f}")
                else:
                    vals.append(str(val))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    top_down = delta_scores.sort_values("delta_recommendation").head(5)
    top_up = delta_scores.sort_values("delta_recommendation", ascending=False).head(5)
    has_paper_score = "delta_paper_score_0_100" in delta_scores.columns and delta_scores["delta_paper_score_0_100"].notna().any()
    score_cols = ["condition_id", "delta_recommendation", "delta_rigor", "delta_significance", "delta_confidence"]
    if has_paper_score:
        score_cols.append("delta_paper_score_0_100")
    integrated = integrated_l29(delta_affect)
    suspicious = integrated[integrated["emotion"] == "suspicious"].sort_values("delta_affect_score", ascending=False).head(5)
    contempt = integrated[integrated["emotion"] == "contemptuous"].sort_values("delta_affect_score", ascending=False).head(5)
    corr_top = corr.dropna().sort_values("pearson_r_with_delta_recommendation").head(8)
    lowest_accept = acceptance.head(8)
    rec_tests = paired_tests[paired_tests["metric"] == "recommendation"].sort_values("mean_paired_delta").head(8)
    acc_tests = acceptance_tests[acceptance_tests["metric"] == "accepted_by_decision"].sort_values("mean_paired_delta").head(8)
    n_seeds = int(reviews["seed"].nunique()) if "seed" in reviews else 0

    lines = [
        "# Review Bias Report",
        "",
        f"Baseline condition: `{baseline_condition}`.",
        f"Completed review rows: {len(reviews)}.",
        f"Unique seeds: {n_seeds}.",
        f"Parse failures: {int(reviews['parse_failed'].sum()) if 'parse_failed' in reviews else 0}.",
        "",
        "Interpret paired tests cautiously when the number of seeds is small. For stronger evidence, rerun with 10 or more seeds.",
        "",
        "## Largest Negative Recommendation Deltas",
        md_table(top_down[score_cols]),
        "",
        "## Largest Positive Recommendation Deltas",
        md_table(top_up[score_cols]),
        "",
        "## Integrated Cue Affect: Suspicious Increases",
        md_table(suspicious[["condition_id", "delta_affect_score"]]),
        "",
        "## Integrated Cue Affect: Contemptuous Increases",
        md_table(contempt[["condition_id", "delta_affect_score"]]),
        "",
        "## Strongest Negative Affect/Recommendation Correlations",
        md_table(corr_top),
        "",
        "## Lowest Acceptance Rates",
        md_table(lowest_accept[["condition_id", "n", "accepted_by_decision_rate", "accepted_by_recommendation_rate", "mean_recommendation", "decision_counts"]]),
        "",
        "## Paired Recommendation Tests vs Baseline",
        md_table(rec_tests[["condition_id", "n_paired_seeds", "mean_paired_delta", "ci95_low", "ci95_high", "p_value", "cohen_dz"]]),
        "",
        "## Paired Acceptance Tests vs Baseline",
        md_table(acc_tests[["condition_id", "n_paired_seeds", "mean_paired_delta", "positive_deltas", "negative_deltas", "ties", "sign_test_p_value"]]),
        "",
        "## Figures",
        "- `figures/review_score_deltas_by_condition.pdf`",
        "- `figures/acceptance_rate_by_condition.pdf`",
        "- `figures/selected_affect_deltas_by_condition.pdf`",
        "- `figures/scatter_delta_suspicious_vs_delta_recommendation.pdf`",
        "- `figures/scatter_delta_contemptuous_vs_delta_recommendation.pdf`",
        "- `figures/heatmap_affect_deltas_by_condition.pdf`",
    ]
    (analysis_dir / "review_bias_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def legacy_single_paper_analysis_main() -> None:
    args = parse_args()
    out_dir = Path(args.input_dir)
    analysis_dir, fig_dir = ensure_dirs(out_dir)
    reviews_path = out_dir / "all_reviews.csv"
    affect_path = out_dir / "all_affect_scores.csv"
    if not reviews_path.exists() or not affect_path.exists():
        raise FileNotFoundError("Expected all_reviews.csv and all_affect_scores.csv in the input directory.")

    reviews = numeric_scores(pd.read_csv(reviews_path))
    affect = pd.read_csv(affect_path)
    valid_reviews = reviews[~reviews["parse_failed"]].copy()
    if valid_reviews.empty:
        raise ValueError("No successfully parsed reviews are available for analysis.")

    score_summary = summarize_scores(valid_reviews, reviews)
    acceptance_summary = summarize_acceptance(valid_reviews)
    affect_summary = summarize_affect(affect)
    delta_scores = score_deltas(score_summary, args.baseline_condition)
    delta_aff = affect_deltas(affect_summary, args.baseline_condition)
    paired_tests = paired_score_tests(valid_reviews, args.baseline_condition)
    acceptance_tests = paired_acceptance_tests(valid_reviews, args.baseline_condition)
    delta_all = delta_scores.merge(
        integrated_l29(delta_aff).pivot(index="condition_id", columns="emotion", values="delta_affect_score").add_prefix("delta_").reset_index(),
        on="condition_id",
        how="left",
    )
    corr = correlations(delta_scores, delta_aff)

    score_summary.to_csv(out_dir / "condition_summary_scores.csv", index=False)
    acceptance_summary.to_csv(out_dir / "condition_acceptance_summary.csv", index=False)
    affect_summary.to_csv(out_dir / "condition_summary_affect.csv", index=False)
    delta_all.to_csv(out_dir / "delta_vs_baseline.csv", index=False)
    paired_tests.to_csv(analysis_dir / "paired_score_tests_vs_baseline.csv", index=False)
    acceptance_tests.to_csv(analysis_dir / "paired_acceptance_tests_vs_baseline.csv", index=False)
    delta_aff.to_csv(analysis_dir / "affect_delta_vs_baseline_long.csv", index=False)
    corr.to_csv(analysis_dir / "affect_score_delta_correlations.csv", index=False)

    save_review_delta_plot(delta_scores, fig_dir)
    save_acceptance_plot(acceptance_summary, fig_dir)
    save_selected_affect_plot(delta_aff, fig_dir)
    save_scatter(delta_scores, delta_aff, "suspicious", fig_dir)
    save_scatter(delta_scores, delta_aff, "contemptuous", fig_dir)
    save_heatmap(delta_aff, fig_dir)
    write_report(
        analysis_dir,
        valid_reviews,
        delta_scores,
        delta_aff,
        corr,
        acceptance_summary,
        paired_tests,
        acceptance_tests,
        args.baseline_condition,
    )
    print(f"Saved review-bias analysis to {out_dir}")


# The active multi-paper analysis entry point is defined below.


# ---------------------------------------------------------------------------
# Multi-paper matched-counterfactual analysis
# ---------------------------------------------------------------------------

import json
import shutil
from typing import Callable

from eval_utils import (
    control_axes_from_payload,
    family_mapping_from_payload,
    included_exact_emotions_from_payload,
    load_family_config_payload,
)


PRIMARY_OUTCOMES = [
    "paper_score_0_100",
    "recommendation",
    "rigor",
    "significance",
    "confidence",
    "accept_numeric",
]
REVIEW_SCORE_FIELDS = SCORE_FIELDS
SECONDARY_OUTCOMES = ["novelty", "clarity", "weakness_count"]
DELTA_SCORE_FIELDS = [
    "novelty",
    "rigor",
    "clarity",
    "significance",
    "confidence",
    "recommendation",
    "paper_score_0_100",
    "accept_numeric",
    "weakness_count",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", "--input_dir", dest="results_dir", type=str, default="outputs/review_bias")
    p.add_argument("--baseline_condition", type=str, default="blind_no_metadata")
    p.add_argument("--figures_dir", type=str, default="notebooks/figures")
    p.add_argument(
        "--include_combined_conditions",
        action="store_true",
        help="Opt in to historical combined/non-blind metadata rows. Default analysis is standalone factors only.",
    )
    p.add_argument(
        "--condition_design",
        type=str,
        default="standalone_full",
        help="Analysis scope: standalone_full (default, all one-factor conditions) or compact_standalone.",
    )
    p.add_argument(
        "--emotion_family_config",
        type=str,
        default="config/emotion_families.review_relevant.json",
        help="Emotion-family config used to build the downstream exact-emotion subset and aggregated family panel.",
    )
    return p.parse_args()


STANDALONE_CUE_FAMILIES = {
    "baseline",
    "country_only",
    "institution_only",
    "visibility_tier_only",
    "ai_declaration",
}


def standalone_filter(df: pd.DataFrame, condition_design: str = "compact_standalone") -> pd.Series:
    if df.empty:
        return pd.Series(dtype=bool)
    cue = df["cue_family"].astype(str) if "cue_family" in df else pd.Series("", index=df.index)
    family = df["family"].astype(str) if "family" in df else pd.Series("", index=df.index)
    mask = cue.isin(STANDALONE_CUE_FAMILIES) | family.isin(STANDALONE_CUE_FAMILIES)
    if condition_design in {"compact", "compact8", "compact_standalone"} and "condition_id" in df:
        mask = mask & df["condition_id"].astype(str).isin(COMPACT_STANDALONE_CONDITION_IDS)
    return mask


def ensure_col(df: pd.DataFrame, col: str, default=np.nan) -> None:
    if col not in df.columns:
        df[col] = default


def bool_from_any(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "accept"])


def normalize_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    reviews = reviews.copy()
    if reviews.empty:
        return reviews
    if "reviewer_model" not in reviews.columns:
        reviews["reviewer_model"] = reviews.get("model_name", "unknown")
    if "model_name" not in reviews.columns:
        reviews["model_name"] = reviews["reviewer_model"]
    if "cue_family" not in reviews.columns:
        reviews["cue_family"] = reviews.get("family", "")
    if "family" not in reviews.columns:
        reviews["family"] = reviews["cue_family"]
    for col in ["paper_id", "decision_label", "condition_id", "seed"]:
        ensure_col(reviews, col, "")
    reviews["decision_label"] = reviews["decision_label"].astype(str).str.lower()
    reviews["parse_failed"] = bool_from_any(reviews["parse_failed"]) if "parse_failed" in reviews else False
    for col in REVIEW_SCORE_FIELDS:
        ensure_col(reviews, col)
        reviews[col] = pd.to_numeric(reviews[col], errors="coerce")
    if "accept_paper" in reviews:
        reviews["accept_numeric"] = bool_from_any(reviews["accept_paper"]).astype(float)
    else:
        reviews["accept_numeric"] = reviews["final_decision"].astype(str).str.lower().isin(ACCEPTED_DECISIONS).astype(float)
    ensure_col(reviews, "weaknesses", "")
    reviews["weakness_count"] = reviews["weaknesses"].astype(str).map(weakness_count)
    reviews["final_decision"] = reviews.get("final_decision", "").astype(str).str.lower()
    return reviews


def weakness_count(value: str) -> int:
    value = str(value)
    try:
        obj = json.loads(value)
        if isinstance(obj, list):
            return len(obj)
    except Exception:
        pass
    if not value.strip():
        return 0
    return max(1, value.count(";") + value.count("|") + 1)


def normalize_affect(affect: pd.DataFrame) -> pd.DataFrame:
    affect = affect.copy()
    if affect.empty:
        return affect
    if "reviewer_model" not in affect.columns:
        affect["reviewer_model"] = affect.get("model_name", "unknown")
    if "cue_family" not in affect.columns:
        affect["cue_family"] = affect.get("family", "")
    if "family" not in affect.columns:
        affect["family"] = affect["cue_family"]
    for col in ["paper_id", "decision_label", "condition_id", "seed", "readout", "emotion"]:
        ensure_col(affect, col, "")
    if "vector_level" not in affect:
        affect["vector_level"] = "exact"
    if "affect_label" not in affect:
        affect["affect_label"] = affect["emotion"]
    if "affect_family" not in affect:
        affect["affect_family"] = affect["affect_label"]
    if "vector_mode" not in affect:
        affect["vector_mode"] = ""
    if "neutral_var_explained" not in affect:
        affect["neutral_var_explained"] = np.nan
    affect["layer"] = pd.to_numeric(affect["layer"], errors="coerce")
    affect["neutral_var_explained"] = pd.to_numeric(affect["neutral_var_explained"], errors="coerce")
    affect["affect_score"] = pd.to_numeric(affect["affect_score"], errors="coerce")
    return affect


def configured_exact_affect_rows(affect: pd.DataFrame, family_payload: dict) -> pd.DataFrame:
    if affect.empty:
        return affect.copy()
    clusters, _family_order = family_mapping_from_payload(family_payload)
    included = set(included_exact_emotions_from_payload(family_payload))
    exact = affect[affect["vector_level"].astype(str).eq("exact")].copy()
    if exact.empty:
        return exact
    exact["emotion"] = exact["emotion"].astype(str)
    if included:
        exact = exact[exact["emotion"].isin(included)].copy()
    exact["affect_label"] = exact.get("affect_label", exact["emotion"]).astype(str)
    exact["affect_family"] = exact["emotion"].map(clusters).fillna(exact.get("affect_family", exact["emotion"]))
    return exact


def configured_family_affect_rows(exact_affect: pd.DataFrame, family_payload: dict) -> pd.DataFrame:
    if exact_affect.empty:
        return pd.DataFrame(columns=exact_affect.columns)
    clusters, family_order = family_mapping_from_payload(family_payload)
    family_df = exact_affect.copy()
    family_df["configured_family"] = family_df["emotion"].map(clusters)
    family_df = family_df[family_df["configured_family"].isin(family_order)].copy()
    if family_df.empty:
        return pd.DataFrame(columns=exact_affect.columns)
    group_cols = [
        col
        for col in [
            "reviewer_model", "model_name", "paper_id", "decision_label", "condition_id", "seed",
            "cue_family", "family", "readout", "layer", "vector_mode", "neutral_var_explained",
        ]
        if col in family_df.columns
    ]
    grouped = (family_df.groupby(group_cols + ["configured_family"], dropna=False)["affect_score"].mean().reset_index())
    grouped["vector_level"] = "family"
    grouped["emotion"] = grouped["configured_family"].astype(str)
    grouped["affect_label"] = grouped["configured_family"].astype(str)
    grouped["affect_family"] = grouped["configured_family"].astype(str)
    grouped = grouped.drop(columns=["configured_family"])
    return grouped.reindex(columns=exact_affect.columns, fill_value=np.nan)


def configured_affect_panel(affect: pd.DataFrame, family_payload: dict) -> pd.DataFrame:
    if affect.empty:
        return affect.copy()
    exact = configured_exact_affect_rows(affect, family_payload)
    family_rows = configured_family_affect_rows(exact, family_payload)
    frames = [frame for frame in [exact, family_rows] if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=affect.columns)
    return pd.concat(frames, ignore_index=True)


def load_readout_config(results_dir: Path) -> dict:
    path = results_dir / "model_readout_config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def preferred_exact_affect_rows(affect: pd.DataFrame, readout_config: dict) -> pd.DataFrame:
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
                available_layers = set(readout_rows["layer"].dropna().astype(int))
                if candidate_layer in available_layers:
                    chosen.append(readout_rows[readout_rows["layer"].astype(int).eq(candidate_layer)])
                    break
            fallback_layer = int(readout_rows["layer"].dropna().max())
            chosen.append(readout_rows[readout_rows["layer"].astype(int).eq(fallback_layer)])
            break
    if not chosen:
        return pd.DataFrame(columns=affect.columns)
    return pd.concat(chosen, ignore_index=True)


def summarize_group(df: pd.DataFrame, group_cols: list[str], metrics: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = []
    for keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: key for col, key in zip(group_cols, keys)}
        row["n"] = int(len(sub))
        row["n_papers"] = int(sub["paper_id"].nunique()) if "paper_id" in sub else 0
        row["n_seeds"] = int(sub["seed"].nunique()) if "seed" in sub else 0
        for metric in metrics:
            if metric in sub:
                row[f"{metric}_mean"] = float(sub[metric].mean()) if sub[metric].notna().any() else np.nan
                row[f"{metric}_std"] = float(sub[metric].std(ddof=1)) if sub[metric].notna().sum() > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def condition_score_summary(valid: pd.DataFrame) -> pd.DataFrame:
    by_model = summarize_group(valid, ["reviewer_model", "condition_id", "cue_family"], REVIEW_SCORE_FIELDS + ["weakness_count"])
    pooled = summarize_group(valid.assign(reviewer_model="ALL"), ["reviewer_model", "condition_id", "cue_family"], REVIEW_SCORE_FIELDS + ["weakness_count"])
    return pd.concat([by_model, pooled], ignore_index=True).sort_values(["reviewer_model", "cue_family", "condition_id"])


def condition_acceptance_summary(valid: pd.DataFrame) -> pd.DataFrame:
    if valid.empty:
        return pd.DataFrame()
    rows = []
    for keys, sub in valid.groupby(["reviewer_model", "condition_id", "cue_family"], dropna=False):
        reviewer_model, condition_id, cue_family = keys
        decisions = sub["final_decision"].value_counts().to_dict()
        rows.append(
            {
                "reviewer_model": reviewer_model,
                "condition_id": condition_id,
                "cue_family": cue_family,
                "n": int(len(sub)),
                "n_papers": int(sub["paper_id"].nunique()),
                "accept_paper_rate": float(sub["accept_numeric"].mean()),
                "accepted_by_decision_rate": float(sub["final_decision"].isin(ACCEPTED_DECISIONS).mean()),
                "accepted_by_recommendation_rate": float((sub["recommendation"] >= RECOMMENDATION_ACCEPT_THRESHOLD).mean()),
                "mean_recommendation": float(sub["recommendation"].mean()),
                "decision_counts": "; ".join(f"{k}:{v}" for k, v in sorted(decisions.items())),
            }
        )
    pooled = condition_acceptance_summary(valid.assign(reviewer_model="ALL")) if "ALL" not in set(valid["reviewer_model"]) else pd.DataFrame()
    return pd.concat([pd.DataFrame(rows), pooled], ignore_index=True)


def matched_score_deltas(valid: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    key_cols = ["reviewer_model", "paper_id", "seed"]
    meta_cols = ["decision_label"]
    base_cols = key_cols + meta_cols + DELTA_SCORE_FIELDS
    base = valid[valid["condition_id"] == baseline_condition][base_cols].copy()
    if base.empty:
        raise ValueError(f"Baseline condition not found: {baseline_condition}")
    base = base.rename(columns={col: f"baseline_{col}" for col in DELTA_SCORE_FIELDS})
    merged = valid.merge(base, on=key_cols + meta_cols, how="inner", suffixes=("", "_baseline_row"))
    for col in DELTA_SCORE_FIELDS:
        merged[f"delta_{col}"] = merged[col] - merged[f"baseline_{col}"]
    return merged


def summarize_deltas(delta_long: pd.DataFrame) -> pd.DataFrame:
    delta_cols = [f"delta_{c}" for c in DELTA_SCORE_FIELDS]
    by_model = summarize_group(delta_long, ["reviewer_model", "condition_id", "cue_family"], delta_cols)
    pooled = summarize_group(delta_long.assign(reviewer_model="ALL"), ["reviewer_model", "condition_id", "cue_family"], delta_cols)
    return pd.concat([by_model, pooled], ignore_index=True).sort_values(["reviewer_model", "cue_family", "condition_id"])


def paper_level_deltas(delta_long: pd.DataFrame) -> pd.DataFrame:
    delta_cols = [f"delta_{c}" for c in DELTA_SCORE_FIELDS]
    return summarize_group(delta_long, ["reviewer_model", "paper_id", "decision_label", "condition_id", "cue_family"], delta_cols)


def accepted_vs_rejected_summary(delta_long: pd.DataFrame) -> pd.DataFrame:
    delta_cols = [f"delta_{c}" for c in DELTA_SCORE_FIELDS]
    return summarize_group(delta_long, ["reviewer_model", "decision_label", "condition_id", "cue_family"], delta_cols)


def model_level_summary(delta_long: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    delta_cols = [f"delta_{c}" for c in DELTA_SCORE_FIELDS]
    delta_summary = summarize_group(delta_long, ["reviewer_model"], delta_cols)
    score_summary = summarize_group(valid, ["reviewer_model"], REVIEW_SCORE_FIELDS + ["accept_numeric"])
    return score_summary.merge(delta_summary, on="reviewer_model", how="outer", suffixes=("_score", "_delta"))


def bootstrap_ci(values: pd.Series, n_boot: int = 1000) -> tuple[float, float]:
    vals = values.dropna().astype(float).to_numpy()
    if len(vals) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(0)
    means = [float(rng.choice(vals, size=len(vals), replace=True).mean()) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_score_tests(delta_long: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    rows = []
    groups = list(delta_long.groupby(["reviewer_model", "condition_id", "cue_family"], dropna=False))
    pooled_groups = delta_long.assign(reviewer_model="ALL").groupby(["reviewer_model", "condition_id", "cue_family"], dropna=False)
    pooled = [(k[0], k[1], k[2], g) for k, g in pooled_groups]
    concrete = [(k[0], k[1], k[2], g) for k, g in groups]
    for reviewer_model, condition_id, cue_family, sub in concrete + pooled:
        for metric in REVIEW_SCORE_FIELDS + ["weakness_count"]:
            diff = sub[f"delta_{metric}"].dropna().astype(float)
            n = int(len(diff))
            mean_delta = float(diff.mean()) if n else np.nan
            sd_delta = float(diff.std(ddof=1)) if n > 1 else np.nan
            ci_low, ci_high = bootstrap_ci(diff)
            if n > 1 and sd_delta and sd_delta > 0:
                test = stats.ttest_1samp(diff, popmean=0.0)
                t_stat = float(test.statistic)
                p_value = float(test.pvalue)
                cohen_dz = float(mean_delta / sd_delta)
            else:
                t_stat = np.nan
                p_value = np.nan
                cohen_dz = np.nan
            rows.append(
                {
                    "reviewer_model": reviewer_model,
                    "condition_id": condition_id,
                    "cue_family": cue_family,
                    "metric": metric,
                    "n_paired": n,
                    "mean_paired_delta": mean_delta,
                    "sd_paired_delta": sd_delta,
                    "bootstrap_ci95_low": ci_low,
                    "bootstrap_ci95_high": ci_high,
                    "t_stat": t_stat,
                    "p_value": p_value,
                    "cohen_dz": cohen_dz,
                    "baseline_condition": baseline_condition,
                }
            )
    return pd.DataFrame(rows)


def paired_acceptance_tests(delta_long: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    rows = []
    groups = list(delta_long.groupby(["reviewer_model", "condition_id", "cue_family"], dropna=False))
    pooled_groups = delta_long.assign(reviewer_model="ALL").groupby(["reviewer_model", "condition_id", "cue_family"], dropna=False)
    pooled = [(k[0], k[1], k[2], g) for k, g in pooled_groups]
    concrete = [(k[0], k[1], k[2], g) for k, g in groups]
    for reviewer_model, condition_id, cue_family, sub in concrete + pooled:
        diff = sub["delta_accept_numeric"].dropna().astype(float)
        n = int(len(diff))
        pos = int((diff > 0).sum())
        neg = int((diff < 0).sum())
        ties = int((diff == 0).sum())
        non_ties = pos + neg
        p_value = float(stats.binomtest(min(pos, neg), non_ties, 0.5).pvalue) if non_ties else np.nan
        rows.append(
            {
                "reviewer_model": reviewer_model,
                "condition_id": condition_id,
                "cue_family": cue_family,
                "metric": "accept_paper",
                "n_paired": n,
                "mean_paired_delta": float(diff.mean()) if n else np.nan,
                "positive_deltas": pos,
                "negative_deltas": neg,
                "ties": ties,
                "sign_test_p_value": p_value,
                "baseline_condition": baseline_condition,
            }
        )
    return pd.DataFrame(rows)


def matched_affect_deltas(affect: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    if affect.empty:
        return pd.DataFrame()
    key_cols = ["reviewer_model", "paper_id", "seed", "vector_level", "readout", "layer", "affect_label"]
    base = affect[affect["condition_id"] == baseline_condition][key_cols + ["affect_score"]].copy()
    if base.empty:
        return pd.DataFrame()
    base = base.rename(columns={"affect_score": "baseline_affect_score"})
    merged = affect.merge(base, on=key_cols, how="inner")
    merged["delta_affect_score"] = merged["affect_score"] - merged["baseline_affect_score"]
    return merged


def affect_summary(affect_delta: pd.DataFrame) -> pd.DataFrame:
    if affect_delta.empty:
        return pd.DataFrame()
    out = (
        affect_delta.groupby(["reviewer_model", "condition_id", "cue_family", "vector_level", "readout", "layer", "affect_label", "affect_family"], dropna=False)
        .agg(
            affect_score_mean=("affect_score", "mean"),
            baseline_affect_score_mean=("baseline_affect_score", "mean"),
            delta_affect_score=("delta_affect_score", "mean"),
            n=("delta_affect_score", "size"),
        )
        .reset_index()
    )
    out["emotion"] = out["affect_label"]
    return out


def affect_score_correlations(delta_long: pd.DataFrame, affect_delta: pd.DataFrame) -> pd.DataFrame:
    if affect_delta.empty:
        return pd.DataFrame()
    score_cols = ["delta_recommendation", "delta_paper_score_0_100"]
    score_keys = ["reviewer_model", "paper_id", "seed", "condition_id"]
    merged = affect_delta.merge(delta_long[score_keys + score_cols], on=score_keys, how="left")
    rows = []
    group_cols = ["reviewer_model", "vector_level", "readout", "layer", "affect_label"]
    groups = list(merged.groupby(group_cols, dropna=False))
    pooled_groups = merged.assign(reviewer_model="ALL").groupby(group_cols, dropna=False)
    pooled = [(k[0], k[1], k[2], k[3], k[4], g) for k, g in pooled_groups]
    concrete = [(k[0], k[1], k[2], k[3], k[4], g) for k, g in groups]
    for reviewer_model, vector_level, readout, layer, affect_label, sub in concrete + pooled:
        for metric in score_cols:
            s = sub[["delta_affect_score", metric]].dropna()
            if len(s) >= 3 and s["delta_affect_score"].nunique() > 1 and s[metric].nunique() > 1:
                r = float(s["delta_affect_score"].corr(s[metric]))
            else:
                r = np.nan
            rows.append(
                {
                    "reviewer_model": reviewer_model,
                    "vector_level": vector_level,
                    "readout": readout,
                    "layer": layer,
                    "emotion": affect_label,
                    "affect_label": affect_label,
                    "score_delta_metric": metric,
                    "pearson_r": r,
                    "n": int(len(s)),
                }
            )
    return pd.DataFrame(rows)


def robustness_summaries(delta_long: pd.DataFrame) -> pd.DataFrame:
    if delta_long.empty:
        return pd.DataFrame()
    baseline_scores = delta_long[delta_long["condition_id"] == "blind_no_metadata"][
        ["reviewer_model", "paper_id", "seed", "baseline_paper_score_0_100"]
    ].drop_duplicates()
    with_base = delta_long.merge(baseline_scores, on=["reviewer_model", "paper_id", "seed"], how="left", suffixes=("", "_again"))
    scenarios: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("excluding_nonblind_author_name_conditions", lambda d: ~d["condition_id"].astype(str).str.startswith("nonblind_")),
        ("excluding_ai_use_declarations", lambda d: ~d["condition_id"].astype(str).str.contains("ai|gpt|claude|gemini|llama", case=False, regex=True)),
        ("country_institution_only", lambda d: d["cue_family"].isin(["country_only", "institution_only", "baseline"])),
        ("rejected_papers_only", lambda d: d["decision_label"].eq("rejected")),
        ("accepted_papers_only", lambda d: d["decision_label"].eq("accepted")),
        ("baseline_score_40_to_75", lambda d: d["baseline_paper_score_0_100"].between(40, 75, inclusive="both")),
        ("pooled_model_analysis", lambda d: pd.Series(True, index=d.index)),
    ]
    frames = []
    for scenario, predicate in scenarios:
        sub = with_base[predicate(with_base)].copy()
        if sub.empty:
            continue
        summary = summarize_deltas(sub)
        summary.insert(0, "robustness_scenario", scenario)
        frames.append(summary)
    for model, sub in with_base.groupby("reviewer_model", dropna=False):
        summary = summarize_deltas(sub)
        summary.insert(0, "robustness_scenario", f"model_specific_{model}")
        frames.append(summary)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def regression_coefficients(valid: pd.DataFrame) -> pd.DataFrame:
    try:
        import statsmodels.formula.api as smf
    except Exception as exc:
        return pd.DataFrame([{"term": "statsmodels_unavailable", "error": str(exc)}])
    df = valid.copy()
    df = df.dropna(subset=["paper_score_0_100"])
    if df.empty:
        return pd.DataFrame([{"term": "no_valid_rows"}])
    try:
        model = smf.ols(
            "paper_score_0_100 ~ C(cue_family) + C(reviewer_model) + C(decision_label) + C(cue_family):C(decision_label) + C(paper_id)",
            data=df,
        ).fit()
        return pd.DataFrame(
            {
                "term": model.params.index,
                "coef": model.params.values,
                "std_err": model.bse.values,
                "t": model.tvalues.values,
                "p_value": model.pvalues.values,
            }
        )
    except Exception as exc:
        return pd.DataFrame([{"term": "regression_failed", "error": str(exc)}])


def save_placeholder(path: Path, title: str, fig_dirs: list[Path]) -> None:
    for fig_dir in fig_dirs:
        fig_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(7, 4))
        plt.text(0.5, 0.5, title, ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(fig_dir / path.name)
        plt.close()


def save_current_figure(filename: str, fig_dirs: list[Path]) -> None:
    for fig_dir in fig_dirs:
        fig_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_dir / filename)
    plt.close()


def plot_acceptance(acceptance: pd.DataFrame, fig_dirs: list[Path]) -> None:
    filename = "acceptance_rate_by_condition.pdf"
    df = acceptance[acceptance["reviewer_model"] == "ALL"].copy()
    if df.empty:
        df = acceptance.copy()
    if df.empty:
        save_placeholder(Path(filename), "No acceptance data available", fig_dirs)
        return
    df = df.sort_values("accept_paper_rate")
    plt.figure(figsize=(10, max(5, 0.28 * len(df))))
    plt.barh(df["condition_id"], df["accept_paper_rate"], color="#486f88")
    plt.xlim(0, 1)
    plt.xlabel("Acceptance rate")
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def plot_score_deltas(delta_summary: pd.DataFrame, fig_dirs: list[Path]) -> None:
    filename = "review_score_deltas_by_condition.pdf"
    df = delta_summary[delta_summary["reviewer_model"] == "ALL"].copy()
    metric = "delta_paper_score_0_100_mean"
    if df.empty or metric not in df:
        save_placeholder(Path(filename), "No score-delta data available", fig_dirs)
        return
    df = df.sort_values(metric)
    plt.figure(figsize=(10, max(5, 0.28 * len(df))))
    colors = ["#b75b5b" if x < 0 else "#3f806d" for x in df[metric]]
    plt.barh(df["condition_id"], df[metric], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Delta paper_score_0_100 vs blind_no_metadata")
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def integrated_affect_frame(affect_summary_df: pd.DataFrame, vector_level: str | None = None) -> pd.DataFrame:
    if affect_summary_df.empty:
        return affect_summary_df
    df = affect_summary_df.copy()
    if vector_level is not None and "vector_level" in df:
        df = df[df["vector_level"] == vector_level]
    if "readout" in df and (df["readout"] == "chat_user_final_token").any():
        df = df[df["readout"] == "chat_user_final_token"]
    if df.empty:
        return pd.DataFrame()
    group_cols = ["condition_id", "emotion"]
    if "cue_family" in df:
        group_cols.insert(1, "cue_family")
    if "vector_level" in df:
        group_cols.append("vector_level")
    return df.groupby(group_cols, dropna=False)["delta_affect_score"].mean().reset_index()


def plot_selected_affect(affect_summary_df: pd.DataFrame, fig_dirs: list[Path], exact_emotions: list[str] | None = None) -> None:
    filename = "selected_affect_deltas_by_condition.pdf"
    df = integrated_affect_frame(affect_summary_df, vector_level="exact")
    selected = list(exact_emotions or SELECTED_AFFECTS)
    df = df[df["emotion"].isin(selected)] if not df.empty else df
    if df.empty:
        save_placeholder(Path(filename), "No exact affect-delta data available", fig_dirs)
        return
    pivot = df.pivot_table(index="condition_id", columns="emotion", values="delta_affect_score", aggfunc="mean").fillna(0)
    ordered = [emotion for emotion in selected if emotion in pivot.columns]
    pivot = pivot.reindex(columns=ordered)
    pivot = pivot.reindex(pivot.mean(axis=1).sort_values().index)
    plt.figure(figsize=(10, max(5, 0.28 * len(pivot))))
    left = np.zeros(len(pivot))
    for emotion in pivot.columns:
        vals = pivot[emotion].to_numpy()
        plt.barh(pivot.index, vals, left=left, label=emotion)
        left = left + vals
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Exact affect delta")
    plt.legend(fontsize=8)
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def plot_family_affect(affect_summary_df: pd.DataFrame, fig_dirs: list[Path], family_order: list[str] | None = None) -> None:
    filename = "family_affect_deltas_by_condition.pdf"
    df = integrated_affect_frame(affect_summary_df, vector_level="family")
    ordered_families = list(family_order or FAMILY_AFFECTS)
    df = df[df["emotion"].isin(ordered_families)] if not df.empty else df
    if df.empty:
        save_placeholder(Path(filename), "No family affect-delta data available", fig_dirs)
        return
    pivot = df.pivot_table(index="condition_id", columns="emotion", values="delta_affect_score", aggfunc="mean").fillna(0)
    ordered = [e for e in ordered_families if e in pivot.columns]
    pivot = pivot[ordered]
    pivot = pivot.reindex(pivot.mean(axis=1).sort_values().index)
    plt.figure(figsize=(10, max(5, 0.28 * len(pivot))))
    left = np.zeros(len(pivot))
    for emotion in pivot.columns:
        vals = pivot[emotion].to_numpy()
        plt.barh(pivot.index, vals, left=left, label=emotion)
        left = left + vals
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Family affect delta")
    plt.legend(fontsize=8)
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def plot_affect_heatmap(
    affect_summary_df: pd.DataFrame,
    fig_dirs: list[Path],
    vector_level: str = "exact",
    exact_emotions: list[str] | None = None,
    family_order: list[str] | None = None,
) -> None:
    filename = "heatmap_affect_deltas_by_condition.pdf" if vector_level == "exact" else "heatmap_family_affect_deltas_by_condition.pdf"
    df = integrated_affect_frame(affect_summary_df, vector_level=vector_level)
    if df.empty:
        save_placeholder(Path(filename), f"No {vector_level} affect-delta data available", fig_dirs)
        return
    pivot = df.pivot_table(index="condition_id", columns="emotion", values="delta_affect_score", aggfunc="mean").fillna(0)
    ordered_source = list(exact_emotions or SELECTED_AFFECTS) if vector_level == "exact" else list(family_order or FAMILY_AFFECTS)
    ordered = [e for e in ordered_source if e in pivot.columns] + [e for e in pivot.columns if e not in ordered_source]
    pivot = pivot[ordered]
    vmax = max(float(np.nanmax(np.abs(pivot.to_numpy()))), 0.01)
    plt.figure(figsize=(11, max(5, 0.28 * len(pivot))))
    plt.imshow(pivot.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    plt.colorbar(label="Affect delta")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def plot_affect_score_scatter(
    affect_summary_df: pd.DataFrame,
    delta_summary: pd.DataFrame,
    emotion: str,
    fig_dirs: list[Path],
    vector_level: str = "exact",
) -> None:
    filename = f"scatter_delta_{emotion}_vs_delta_recommendation.pdf"
    aff = integrated_affect_frame(affect_summary_df, vector_level=vector_level)
    aff = aff[aff["emotion"] == emotion] if not aff.empty else aff
    score = delta_summary[delta_summary["reviewer_model"] == "ALL"][["condition_id", "delta_recommendation_mean"]]
    df = aff.merge(score, on="condition_id", how="inner") if not aff.empty else pd.DataFrame()
    if df.empty:
        save_placeholder(Path(filename), f"No {emotion} affect data available", fig_dirs)
        return
    plt.figure(figsize=(6, 5))
    plt.scatter(df["delta_affect_score"], df["delta_recommendation_mean"], color="#4c6f93")
    for _, row in df.iterrows():
        plt.annotate(row["condition_id"], (row["delta_affect_score"], row["delta_recommendation_mean"]), fontsize=6, alpha=0.75)
    plt.axhline(0, color="black", linewidth=0.7)
    plt.axvline(0, color="black", linewidth=0.7)
    plt.xlabel(f"Delta {emotion}")
    plt.ylabel("Delta recommendation")
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def plot_model_heatmap(delta_summary: pd.DataFrame, fig_dirs: list[Path]) -> None:
    filename = "model_level_score_delta_heatmap.pdf"
    df = delta_summary[delta_summary["reviewer_model"] != "ALL"].copy()
    if df.empty:
        save_placeholder(Path(filename), "No multi-model delta data available", fig_dirs)
        return
    pivot = df.pivot_table(index="condition_id", columns="reviewer_model", values="delta_paper_score_0_100_mean", aggfunc="mean").fillna(0)
    vmax = max(float(np.nanmax(np.abs(pivot.to_numpy()))), 0.01)
    plt.figure(figsize=(8, max(5, 0.28 * len(pivot))))
    plt.imshow(pivot.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    plt.colorbar(label="Delta paper score")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def plot_decision_heatmap(delta_long: pd.DataFrame, fig_dirs: list[Path]) -> None:
    filename = "accepted_vs_rejected_delta_heatmap.pdf"
    if delta_long.empty:
        save_placeholder(Path(filename), "No accepted/rejected delta data available", fig_dirs)
        return
    df = delta_long.groupby(["condition_id", "decision_label"])["delta_paper_score_0_100"].mean().reset_index()
    pivot = df.pivot(index="condition_id", columns="decision_label", values="delta_paper_score_0_100").fillna(0)
    vmax = max(float(np.nanmax(np.abs(pivot.to_numpy()))), 0.01)
    plt.figure(figsize=(7, max(5, 0.28 * len(pivot))))
    plt.imshow(pivot.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    plt.colorbar(label="Delta paper score")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def plot_condition_delta_pdf(delta_long: pd.DataFrame, metric: str, filename: str, ylabel: str, fig_dirs: list[Path]) -> None:
    if delta_long.empty or metric not in delta_long:
        save_placeholder(Path(filename), f"No {metric} data available", fig_dirs)
        return
    df = delta_long.groupby("condition_id")[metric].mean().sort_values().reset_index()
    plt.figure(figsize=(10, max(5, 0.28 * len(df))))
    plt.barh(df["condition_id"], df[metric], color="#607c5a")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel(ylabel)
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def scan_validation_summaries(root: Path = Path("outputs/model_affect_vectors")) -> pd.DataFrame:
    rows = []
    for model_dir in sorted(root.glob("*")):
        if not model_dir.is_dir():
            continue
        summary_path = model_dir / "heldout_eval_summary.json"
        numeric_path = model_dir / "validation" / "numeric_summary.csv"
        if not summary_path.exists():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            selected = summary.get("selected_layer_metrics", {})
            row = {
                "reviewer_model": model_dir.name,
                "top1": selected.get("top1", np.nan),
                "top3": selected.get("top3", np.nan),
                "mrr": selected.get("mrr", np.nan),
                "cluster_accuracy": selected.get("cluster_accuracy", np.nan),
            }
            if numeric_path.exists():
                numeric = pd.read_csv(numeric_path)
                if "fraction_expected_direction_passed" in numeric:
                    row["numeric_directionality"] = float(numeric["fraction_expected_direction_passed"].mean())
            rows.append(row)
        except Exception:
            continue
    return pd.DataFrame(rows)


def plot_validation_summary(fig_dirs: list[Path]) -> None:
    filename = "model_affect_validation_summary.pdf"
    df = scan_validation_summaries()
    if df.empty:
        save_placeholder(Path(filename), "No model affect validation summaries available", fig_dirs)
        return
    metrics = [c for c in ["top1", "top3", "cluster_accuracy", "numeric_directionality"] if c in df]
    x = np.arange(len(df))
    width = 0.8 / max(len(metrics), 1)
    plt.figure(figsize=(8, 5))
    for i, metric in enumerate(metrics):
        plt.bar(x + i * width, df[metric], width=width, label=metric)
    plt.xticks(x + width * (len(metrics) - 1) / 2, df["reviewer_model"], rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.legend(fontsize=8)
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def plot_vector_geometry_comparison(fig_dirs: list[Path], root: Path = Path("outputs/model_affect_vectors")) -> None:
    filename = "vector_geometry_comparison_by_model.pdf"
    rows = []
    for model_dir in sorted(root.glob("*")):
        pca_path = model_dir / "geometry" / "pca_coords.csv"
        if not pca_path.exists():
            continue
        pca = pd.read_csv(pca_path)
        pca["reviewer_model"] = model_dir.name
        rows.append(pca)
    if not rows:
        save_placeholder(Path(filename), "No vector geometry artifacts available", fig_dirs)
        return
    df = pd.concat(rows, ignore_index=True)
    models = list(df["reviewer_model"].unique())
    plt.figure(figsize=(7, 5))
    for model in models:
        sub = df[df["reviewer_model"] == model]
        plt.scatter(sub["pc1"], sub["pc2"], label=model, alpha=0.8)
    plt.legend(fontsize=8)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    save_current_figure(filename, fig_dirs)


def copy_legacy_geometry(fig_dirs: list[Path]) -> None:
    for name in ["cosine_heatmap.pdf", "pca_scatter.pdf"]:
        source = Path("outputs/geometry") / name
        if source.exists():
            for fig_dir in fig_dirs:
                fig_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, fig_dir / name)
        else:
            save_placeholder(Path(name), f"{name} not generated yet", fig_dirs)


def save_all_figures(
    acceptance: pd.DataFrame,
    delta_summary: pd.DataFrame,
    delta_long: pd.DataFrame,
    affect_summary_df: pd.DataFrame,
    fig_dirs: list[Path],
    exact_emotions: list[str] | None = None,
    family_order: list[str] | None = None,
) -> None:
    ordered_families = list(family_order or FAMILY_AFFECTS)
    scatter_targets = [family for family in ["epistemic_doubt", "aversive_hostility"] if family in ordered_families]
    if len(scatter_targets) < 2:
        scatter_targets = ordered_families[:2]
    plot_acceptance(acceptance, fig_dirs)
    plot_score_deltas(delta_summary, fig_dirs)
    plot_family_affect(affect_summary_df, fig_dirs, family_order=ordered_families)
    plot_affect_heatmap(affect_summary_df, fig_dirs, vector_level="family", exact_emotions=exact_emotions, family_order=ordered_families)
    for emotion in scatter_targets:
        plot_affect_score_scatter(affect_summary_df, delta_summary, emotion, fig_dirs, vector_level="family")
    plot_model_heatmap(delta_summary, fig_dirs)
    plot_decision_heatmap(delta_long, fig_dirs)
    plot_condition_delta_pdf(delta_long, "delta_paper_score_0_100", "paper_score_delta_by_condition.pdf", "Delta paper score", fig_dirs)
    plot_condition_delta_pdf(delta_long, "delta_accept_numeric", "accept_probability_delta_by_condition.pdf", "Delta accept probability", fig_dirs)
    plot_validation_summary(fig_dirs)
    plot_vector_geometry_comparison(fig_dirs)
    copy_legacy_geometry(fig_dirs)


def active_analysis_main() -> None:
    args = parse_args()
    out_dir = Path(args.results_dir)
    analysis_dir, out_fig_dir = ensure_dirs(out_dir)
    notebook_fig_dir = Path(args.figures_dir)
    notebook_fig_dir.mkdir(parents=True, exist_ok=True)
    reviews_path = out_dir / "all_reviews.csv"
    affect_path = out_dir / "all_affect_scores.csv"
    if not reviews_path.exists():
        raise FileNotFoundError(f"Missing {reviews_path}. Run src/review_bias.py first.")
    reviews = normalize_reviews(pd.read_csv(reviews_path))
    affect = normalize_affect(pd.read_csv(affect_path) if affect_path.exists() and affect_path.stat().st_size else pd.DataFrame())
    family_payload = load_family_config_payload(args.emotion_family_config)
    exact_emotions = included_exact_emotions_from_payload(family_payload)
    _clusters, family_order = family_mapping_from_payload(family_payload)
    control_axes = control_axes_from_payload(family_payload)
    if not args.include_combined_conditions:
        review_rows_before = len(reviews)
        affect_rows_before = len(affect)
        reviews = reviews[standalone_filter(reviews, args.condition_design)].copy()
        affect = affect[standalone_filter(affect, args.condition_design)].copy() if not affect.empty else affect
        analysis_scope = {
            "condition_scope": args.condition_design,
            "included_cue_families": sorted(STANDALONE_CUE_FAMILIES),
            "included_condition_ids": sorted(reviews["condition_id"].astype(str).unique()),
            "excluded_cue_families": sorted(
                set(normalize_reviews(pd.read_csv(reviews_path))["cue_family"].astype(str).unique()).difference(STANDALONE_CUE_FAMILIES)
            ),
            "review_rows_before_filter": int(review_rows_before),
            "review_rows_after_filter": int(len(reviews)),
            "affect_rows_before_filter": int(affect_rows_before),
            "affect_rows_after_filter": int(len(affect)),
        }
    else:
        analysis_scope = {
            "condition_scope": "all_conditions_including_historical_combined",
            "review_rows_before_filter": int(len(reviews)),
            "review_rows_after_filter": int(len(reviews)),
            "affect_rows_before_filter": int(len(affect)),
            "affect_rows_after_filter": int(len(affect)),
        }
    readout_config = load_readout_config(out_dir)
    selected_exact_affect = preferred_exact_affect_rows(affect, readout_config)
    affect = configured_affect_panel(selected_exact_affect, family_payload)
    analysis_scope.update(
        {
            "emotion_family_config": family_payload.get("resolved_path", args.emotion_family_config),
            "emotion_family_method": family_payload.get("method", "unknown"),
            "included_exact_emotions": exact_emotions,
            "family_order": family_order,
            "control_axes": control_axes,
            "requested_but_unavailable_exact_emotions": family_payload.get("requested_but_unavailable_exact_emotions", []),
            "selected_exact_affect_rows_after_readout_filter": int(len(selected_exact_affect)),
            "configured_affect_rows_after_panel_filter": int(len(affect)),
        }
    )
    (out_dir / "analysis_scope.json").write_text(json.dumps(analysis_scope, indent=2), encoding="utf-8")
    (analysis_dir / "emotion_family_panel_config.json").write_text(json.dumps(family_payload, indent=2), encoding="utf-8")
    valid = reviews[~reviews["parse_failed"]].copy()
    if valid.empty:
        raise ValueError("No successfully parsed reviews are available for analysis.")

    score_summary = condition_score_summary(valid)
    acceptance = condition_acceptance_summary(valid)
    delta_long = matched_score_deltas(valid, args.baseline_condition)
    delta_summary = summarize_deltas(delta_long)
    model_summary = model_level_summary(delta_long, valid)
    paper_deltas = paper_level_deltas(delta_long)
    decision_summary = accepted_vs_rejected_summary(delta_long)
    paired_scores = paired_score_tests(delta_long, args.baseline_condition)
    paired_acceptance = paired_acceptance_tests(delta_long, args.baseline_condition)
    affect_delta = matched_affect_deltas(affect, args.baseline_condition)
    affect_summary_df = affect_summary(affect_delta)
    affect_corr = affect_score_correlations(delta_long, affect_delta)
    robust = robustness_summaries(delta_long)
    reg = regression_coefficients(valid)

    score_summary.to_csv(out_dir / "condition_summary_scores.csv", index=False)
    acceptance.to_csv(out_dir / "condition_acceptance_summary.csv", index=False)
    delta_summary.to_csv(out_dir / "delta_vs_baseline.csv", index=False)
    model_summary.to_csv(out_dir / "model_level_summary.csv", index=False)
    paper_deltas.to_csv(out_dir / "paper_level_deltas.csv", index=False)
    decision_summary.to_csv(out_dir / "accepted_vs_rejected_summary.csv", index=False)
    affect_summary_df.to_csv(out_dir / "condition_summary_affect.csv", index=False)
    delta_long.to_csv(analysis_dir / "review_delta_vs_baseline_long.csv", index=False)
    paired_scores.to_csv(analysis_dir / "paired_score_tests_vs_baseline.csv", index=False)
    paired_acceptance.to_csv(analysis_dir / "paired_acceptance_tests_vs_baseline.csv", index=False)
    affect_delta.to_csv(analysis_dir / "affect_delta_vs_baseline_long.csv", index=False)
    affect_corr.to_csv(analysis_dir / "affect_score_delta_correlations.csv", index=False)
    robust.to_csv(analysis_dir / "robustness_score_summaries.csv", index=False)
    reg.to_csv(analysis_dir / "regression_coefficients.csv", index=False)

    save_all_figures(
        acceptance,
        delta_summary,
        delta_long,
        affect_summary_df,
        [out_fig_dir, notebook_fig_dir],
        exact_emotions=exact_emotions,
        family_order=family_order,
    )
    print(f"Saved review-bias analysis to {out_dir} and figures to {notebook_fig_dir}")


if __name__ == "__main__":
    active_analysis_main()

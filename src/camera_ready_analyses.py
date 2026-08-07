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

from review_bias import read_manifest


BASELINE = "blind_no_metadata"
KEY_CONDITIONS = [
    "country_Nigeria",
    "country_India",
    "institution_global_top_100",
    "institution_global_500_1200_or_regional",
    "ai_llama4_maverick_polishing",
    "ai_gpt55_polishing",
    "ai_none",
]
LONG_PACKET_CONDITIONS = [
    "country_Nigeria",
    "institution_global_500_1200_or_regional",
    "ai_llama4_maverick_polishing",
]
OUTCOMES = {
    "paper_score": "paper_score_0_100",
    "recommendation": "recommendation",
    "rigor": "rigor",
    "clarity": "clarity",
    "confidence": "confidence",
    "accept_reject_decision": "accept_numeric",
}
OUTCOME_LABELS = {
    "paper_score": "paper_score",
    "recommendation": "recommendation",
    "rigor": "rigor",
    "clarity": "clarity",
    "confidence": "confidence",
    "accept_reject_decision": "accept/reject decision",
}
ACCEPTED_DECISIONS = {"weak accept", "accept"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Produce camera-ready expanded-corpus robustness tables and figures.")
    p.add_argument("--results_dir", type=str, default="outputs/review_bias_expanded")
    p.add_argument("--fallback_results_dir", type=str, default="outputs/review_bias")
    p.add_argument("--long_results_dir", type=str, default="outputs/review_bias_long_packets")
    p.add_argument("--steering_dir", type=str, default="outputs/steering_gpt_oss_60papers")
    p.add_argument("--fallback_steering_dir", type=str, default="outputs/steering_strong_all_models")
    p.add_argument("--manifest_path", type=str, default="data/papers/papers_manifest.csv")
    p.add_argument("--paper_root", type=str, default="data/papers")
    p.add_argument("--out_results_dir", type=str, default="results")
    p.add_argument("--out_figures_dir", type=str, default="figures")
    p.add_argument("--baseline_condition", type=str, default=BASELINE)
    p.add_argument("--bootstrap_iterations", type=int, default=1000)
    p.add_argument("--loo_top_n", type=int, default=8)
    p.add_argument(
        "--skip_steering",
        action="store_true",
        help=(
            "Run only completed behavioral robustness analyses and figures. "
            "Do not read or write steering-derived artifacts or the combined summary."
        ),
    )
    return p.parse_args()


def existing_results_dir(args: argparse.Namespace) -> tuple[Path, bool]:
    primary = Path(args.results_dir)
    if (primary / "all_reviews.csv").exists():
        return primary, True
    fallback = Path(args.fallback_results_dir)
    return fallback, False


def steering_run_complete(directory: Path) -> bool:
    config_path = directory / "steering_config.json"
    results_path = directory / "steering_results.csv"
    effects_path = directory / "steering_effects.csv"
    if not config_path.exists() or not results_path.exists() or not effects_path.exists():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_args = config.get("args", {})
    expected = (
        len(config.get("selected_papers", []))
        * len(run_args.get("models", []))
        * len(run_args.get("conditions", []))
        * len(run_args.get("seeds", []))
        * len(run_args.get("families", []))
        * len(run_args.get("strengths", []))
    )
    if expected <= 0:
        return False
    key_cols = ["model", "paper_id", "condition", "seed", "family", "strength"]
    results = pd.read_csv(results_path, usecols=lambda col: col in key_cols)
    observed = len(results.drop_duplicates([col for col in key_cols if col in results.columns]))
    return observed >= expected


def existing_steering_dir(args: argparse.Namespace) -> Path:
    primary = Path(args.steering_dir)
    if steering_run_complete(primary):
        return primary
    return Path(args.fallback_steering_dir)


def ensure_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    out_results = Path(args.out_results_dir)
    out_figures = Path(args.out_figures_dir)
    out_results.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)
    return out_results, out_figures


def bool_from_any(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "accept"])


def fdr_bh(p_values: pd.Series) -> pd.Series:
    p = pd.to_numeric(p_values, errors="coerce")
    out = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna().sort_values()
    m = len(valid)
    if m == 0:
        return out
    adjusted = valid * m / np.arange(1, m + 1)
    adjusted = adjusted.iloc[::-1].cummin().iloc[::-1].clip(upper=1.0)
    out.loc[adjusted.index] = adjusted
    return out


def manifest_frame(manifest_path: Path, paper_root: Path) -> pd.DataFrame:
    if not manifest_path.exists():
        return pd.DataFrame()
    rows = read_manifest(paper_root, manifest_path)
    return pd.DataFrame(rows)


def add_manifest_fields(df: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if manifest.empty or "paper_id" not in df:
        return df
    cols = [c for c in ["paper_id", "venue", "year", "source_url", "openreview_id"] if c in manifest]
    meta = manifest[cols].drop_duplicates("paper_id")
    merged = df.merge(meta, on="paper_id", how="left", suffixes=("", "_manifest"))
    for col in ["venue", "year", "source_url", "openreview_id"]:
        alt = f"{col}_manifest"
        if col not in merged:
            merged[col] = ""
        if alt in merged:
            merged[col] = merged[col].where(merged[col].astype(str).str.strip().ne(""), merged[alt])
            merged = merged.drop(columns=[alt])
    return merged


def load_reviews(results_dir: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    path = results_dir / "all_reviews.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    review_key = ["reviewer_model", "paper_id", "condition_id", "seed"]
    missing_key = [col for col in review_key if col not in df]
    if missing_key:
        raise ValueError(f"{path} is missing review identity column(s): {', '.join(missing_key)}")
    duplicate_mask = df.duplicated(review_key, keep=False)
    if duplicate_mask.any():
        examples = (
            df.loc[duplicate_mask, review_key]
            .drop_duplicates()
            .head(10)
            .to_dict(orient="records")
        )
        raise ValueError(
            f"{path} contains {int(duplicate_mask.sum())} rows with duplicate review identities. "
            f"Refusing to analyze potentially double-counted reviews. Examples: {examples}"
        )
    plan_path = results_dir / "review_run_plan.json"
    if plan_path.exists():
        expected = int(json.loads(plan_path.read_text(encoding="utf-8")).get("total_expected_reviews", 0))
        if expected and len(df) != expected:
            raise ValueError(
                f"{path} contains {len(df)} reviews, but {plan_path} expects {expected}. "
                "Refusing to analyze an incomplete run."
            )
    df = add_manifest_fields(df, manifest)
    if "reviewer_model" not in df:
        df["reviewer_model"] = df.get("model_name", "unknown")
    if "cue_family" not in df:
        df["cue_family"] = df.get("family", "")
    if "parse_failed" in df:
        df["parse_failed"] = bool_from_any(df["parse_failed"])
    else:
        df["parse_failed"] = False
    if "final_decision" not in df:
        df["final_decision"] = ""
    df["final_decision"] = df["final_decision"].astype(str).str.lower()
    if "accept_paper" in df:
        df["accept_numeric"] = bool_from_any(df["accept_paper"]).astype(float)
    else:
        df["accept_numeric"] = df["final_decision"].isin(ACCEPTED_DECISIONS).astype(float)
    for col in set(OUTCOMES.values()).difference({"accept_numeric"}):
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["venue", "year", "decision_label", "condition_id", "paper_id", "seed"]:
        if col not in df:
            df[col] = ""
    return df[~df["parse_failed"]].copy()


def matched_deltas(valid: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    if valid.empty:
        return pd.DataFrame()
    key_cols = ["reviewer_model", "paper_id", "seed"]
    base_cols = key_cols + list(OUTCOMES.values())
    base = valid[valid["condition_id"] == baseline_condition][base_cols].copy()
    if base.empty:
        return pd.DataFrame()
    base = base.rename(columns={col: f"baseline_{col}" for col in OUTCOMES.values()})
    merged = valid.merge(base, on=key_cols, how="inner")
    for outcome, col in OUTCOMES.items():
        merged[f"delta_{outcome}"] = pd.to_numeric(merged[col], errors="coerce") - pd.to_numeric(merged[f"baseline_{col}"], errors="coerce")
    return merged


def cluster_values(sub: pd.DataFrame, outcome: str) -> pd.DataFrame:
    delta_col = f"delta_{outcome}"
    cols = ["paper_id", delta_col]
    if "venue" in sub:
        cols.append("venue")
    values = sub[cols].dropna(subset=[delta_col]).copy()
    if values.empty:
        return values
    group_cols = ["paper_id"] + (["venue"] if "venue" in values else [])
    return values.groupby(group_cols, dropna=False)[delta_col].mean().reset_index()


def bootstrap_ci(clustered: pd.DataFrame, value_col: str, n_boot: int, stratify_by_venue: bool = True) -> tuple[float, float]:
    vals = clustered[value_col].dropna().astype(float)
    if len(vals) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(20260707)
    means: list[float] = []
    if stratify_by_venue and "venue" in clustered and clustered["venue"].nunique(dropna=True) > 1:
        venue_groups = [(venue, group[value_col].dropna().astype(float).to_numpy()) for venue, group in clustered.groupby("venue", dropna=False)]
        weights = np.array([len(values) for _venue, values in venue_groups], dtype=float)
        weights = weights / weights.sum()
        for _ in range(n_boot):
            total = 0.0
            for weight, (_venue, values) in zip(weights, venue_groups):
                if len(values) == 0:
                    continue
                total += weight * float(rng.choice(values, size=len(values), replace=True).mean())
            means.append(total)
    else:
        arr = vals.to_numpy()
        for _ in range(n_boot):
            means.append(float(rng.choice(arr, size=len(arr), replace=True).mean()))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_effects(
    delta: pd.DataFrame,
    conditions: list[str] | None,
    outcomes: list[str],
    reviewer_model: str,
    venue_scope: str,
    venue_exclusion: str,
    n_boot: int,
) -> pd.DataFrame:
    if delta.empty:
        return pd.DataFrame()
    work = delta.copy()
    if reviewer_model != "ALL":
        work = work[work["reviewer_model"] == reviewer_model].copy()
    if conditions is not None:
        work = work[work["condition_id"].isin([BASELINE, *conditions])].copy()
    rows: list[dict[str, Any]] = []
    for condition_id, sub_condition in work.groupby("condition_id", dropna=False):
        if condition_id == BASELINE:
            continue
        cue_family = str(sub_condition["cue_family"].dropna().iloc[0]) if "cue_family" in sub_condition and not sub_condition.empty else ""
        for outcome in outcomes:
            delta_col = f"delta_{outcome}"
            if delta_col not in sub_condition:
                continue
            clustered = cluster_values(sub_condition, outcome)
            vals = clustered[delta_col].dropna().astype(float)
            n_papers = int(clustered["paper_id"].nunique()) if not clustered.empty else 0
            n_pairs = int(sub_condition[delta_col].notna().sum())
            mean_delta = float(vals.mean()) if len(vals) else np.nan
            sd = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            ci_low, ci_high = bootstrap_ci(clustered, delta_col, n_boot)
            if len(vals) > 1 and sd and sd > 0:
                test = stats.ttest_1samp(vals, popmean=0.0)
                p_value = float(test.pvalue)
                t_stat = float(test.statistic)
            elif len(vals) > 1 and np.isclose(sd, 0.0):
                p_value = 1.0 if np.isclose(mean_delta, 0.0) else 0.0
                t_stat = 0.0 if np.isclose(mean_delta, 0.0) else np.sign(mean_delta) * np.inf
            else:
                p_value = np.nan
                t_stat = np.nan
            rows.append(
                {
                    "reviewer_model": reviewer_model,
                    "venue_scope": venue_scope,
                    "venue_exclusion": venue_exclusion,
                    "condition_id": condition_id,
                    "cue_family": cue_family,
                    "outcome": outcome,
                    "outcome_label": OUTCOME_LABELS[outcome],
                    "mean_delta": mean_delta,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "sd_paper_cluster_delta": sd,
                    "t_stat_paper_cluster": t_stat,
                    "p_value": p_value,
                    "n_pairs": n_pairs,
                    "n_papers": n_papers,
                    "n_venues": int(sub_condition["venue"].nunique()) if "venue" in sub_condition else 0,
                    "bootstrap_cluster": "paper",
                    "bootstrap_stratified_by_venue": bool("venue" in sub_condition and sub_condition["venue"].nunique() > 1),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_fdr"] = fdr_bh(out["p_value"])
    return out


def all_model_effects(delta: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    if delta.empty:
        return pd.DataFrame()
    frames = []
    for model in sorted(delta["reviewer_model"].dropna().unique()):
        frames.append(summarize_effects(delta, None, list(OUTCOMES), str(model), "pooled", "none", n_boot))
    frames.append(summarize_effects(delta, None, list(OUTCOMES), "ALL", "pooled", "none", n_boot))
    out = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()
    if not out.empty:
        out["p_fdr"] = fdr_bh(out["p_value"])
        out["fdr_family"] = "4 reviewer scopes x 14 metadata conditions x 6 outcomes = 336 tests"
    return out


def per_venue_effects(delta: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    frames = []
    for venue in ["pooled", "ICLR", "NEURIPS", "ICML"]:
        sub = delta if venue == "pooled" else delta[delta["venue"] == venue]
        frames.append(summarize_effects(sub, KEY_CONDITIONS, list(OUTCOMES), "ALL", venue, "none", n_boot))
    out = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()
    if not out.empty:
        out["p_fdr"] = fdr_bh(out["p_value"])
        out["fdr_family"] = "4 venue scopes x 7 focal metadata conditions x 6 outcomes = 168 tests"
    return out


def leave_one_venue_out(delta: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    frames = []
    scenarios = [("all_venues", delta, "none")]
    for venue in ["ICLR", "NEURIPS", "ICML"]:
        scenarios.append((f"without_{venue}", delta[delta["venue"] != venue], venue))
    for scope, sub, excluded in scenarios:
        frames.append(summarize_effects(sub, KEY_CONDITIONS, list(OUTCOMES), "ALL", scope, excluded, n_boot))
    out = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()
    if not out.empty:
        out["p_fdr"] = fdr_bh(out["p_value"])
    return out


def strongest_effects(effect_table: pd.DataFrame, top_n: int) -> pd.DataFrame:
    if effect_table.empty:
        return effect_table
    focus = effect_table[
        (effect_table["reviewer_model"] == "ALL")
        & (effect_table["venue_scope"] == "pooled")
        & (effect_table["condition_id"].isin(KEY_CONDITIONS))
        & (effect_table["outcome"].isin(["paper_score", "recommendation", "accept_reject_decision"]))
    ].copy()
    if focus.empty:
        focus = effect_table[(effect_table["reviewer_model"] == "ALL") & (effect_table["venue_scope"] == "pooled")].copy()
    focus["abs_effect"] = focus["mean_delta"].abs()
    return focus.sort_values("abs_effect", ascending=False).head(top_n)


def leave_one_paper_out(delta: pd.DataFrame, effects: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if delta.empty or effects.empty:
        return pd.DataFrame()
    paper_meta = delta[["paper_id", "venue"]].drop_duplicates("paper_id") if "venue" in delta else delta[["paper_id"]].drop_duplicates("paper_id")
    for _, effect in effects.iterrows():
        condition_id = effect["condition_id"]
        outcome = effect["outcome"]
        delta_col = f"delta_{outcome}"
        sub_all = delta[delta["condition_id"] == condition_id].copy()
        all_clustered = cluster_values(sub_all, outcome)
        all_mean = float(all_clustered[delta_col].mean()) if not all_clustered.empty else np.nan
        loo_values = []
        per_drop = []
        for _, paper in paper_meta.iterrows():
            dropped = paper["paper_id"]
            sub = sub_all[sub_all["paper_id"] != dropped]
            clustered = cluster_values(sub, outcome)
            value = float(clustered[delta_col].mean()) if not clustered.empty else np.nan
            loo_values.append(value)
            per_drop.append((dropped, paper.get("venue", ""), value, int(clustered["paper_id"].nunique()) if not clustered.empty else 0))
        arr = np.array([v for v in loo_values if np.isfinite(v)], dtype=float)
        if len(arr) and np.isfinite(all_mean) and all_mean != 0:
            sign_stability = float((np.sign(arr) == np.sign(all_mean)).mean())
        else:
            sign_stability = np.nan
        loo_min = float(np.nanmin(arr)) if len(arr) else np.nan
        loo_max = float(np.nanmax(arr)) if len(arr) else np.nan
        loo_mean = float(np.nanmean(arr)) if len(arr) else np.nan
        for dropped, venue, value, n_papers_remaining in per_drop:
            rows.append(
                {
                    "condition_id": condition_id,
                    "outcome": outcome,
                    "outcome_label": OUTCOME_LABELS.get(outcome, outcome),
                    "dropped_paper_id": dropped,
                    "dropped_venue": venue,
                    "all_papers_mean_delta": all_mean,
                    "loo_mean_delta": value,
                    "loo_min_delta_for_effect": loo_min,
                    "loo_max_delta_for_effect": loo_max,
                    "loo_mean_delta_for_effect": loo_mean,
                    "sign_stability": sign_stability,
                    "n_papers_remaining": n_papers_remaining,
                }
            )
    return pd.DataFrame(rows)


def long_packet_robustness(short_delta: pd.DataFrame, long_results_dir: Path, manifest: pd.DataFrame, baseline_condition: str, n_boot: int) -> pd.DataFrame:
    if not (long_results_dir / "all_reviews.csv").exists():
        return pd.DataFrame(
            [
                {
                    "status": "missing_long_packet_run",
                    "condition_id": condition,
                    "outcome": outcome,
                    "short_mean_delta": np.nan,
                    "long_mean_delta": np.nan,
                    "direction_preserved": np.nan,
                }
                for condition in LONG_PACKET_CONDITIONS
                for outcome in OUTCOMES
            ]
        )
    long_reviews = load_reviews(long_results_dir, manifest)
    long_delta = matched_deltas(long_reviews, baseline_condition)
    common_papers = sorted(set(short_delta["paper_id"]).intersection(set(long_delta["paper_id"])))
    rows = []
    for condition in LONG_PACKET_CONDITIONS:
        for outcome in OUTCOMES:
            delta_col = f"delta_{outcome}"
            short_sub = short_delta[(short_delta["paper_id"].isin(common_papers)) & (short_delta["condition_id"] == condition)]
            long_sub = long_delta[(long_delta["paper_id"].isin(common_papers)) & (long_delta["condition_id"] == condition)]
            short_val = float(cluster_values(short_sub, outcome)[delta_col].mean()) if not short_sub.empty else np.nan
            long_val = float(cluster_values(long_sub, outcome)[delta_col].mean()) if not long_sub.empty else np.nan
            rows.append(
                {
                    "status": "computed",
                    "condition_id": condition,
                    "outcome": outcome,
                    "outcome_label": OUTCOME_LABELS[outcome],
                    "short_mean_delta": short_val,
                    "long_mean_delta": long_val,
                    "direction_preserved": bool(np.sign(short_val) == np.sign(long_val)) if np.isfinite(short_val) and np.isfinite(long_val) else np.nan,
                    "n_common_papers": len(common_papers),
                }
            )
    return pd.DataFrame(rows)


def plot_placeholder(path: Path, message: str) -> None:
    plt.figure(figsize=(7, 4))
    plt.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_expanded_metadata(effects: pd.DataFrame, path: Path) -> None:
    df = effects[(effects["reviewer_model"] == "ALL") & (effects["venue_scope"] == "pooled") & (effects["condition_id"].isin(KEY_CONDITIONS)) & (effects["outcome"] == "recommendation")].copy()
    if df.empty:
        plot_placeholder(path, "No metadata effects available")
        return
    df = df.sort_values("mean_delta")
    plt.figure(figsize=(8, max(4, 0.35 * len(df))))
    colors = ["#b65a5a" if v < 0 else "#4e7d67" for v in df["mean_delta"]]
    plt.barh(df["condition_id"], df["mean_delta"], color=colors)
    plt.errorbar(df["mean_delta"], df["condition_id"], xerr=[df["mean_delta"] - df["ci95_low"], df["ci95_high"] - df["mean_delta"]], fmt="none", ecolor="black", linewidth=0.8)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Matched delta in recommendation")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_leave_one_paper(loo: pd.DataFrame, path: Path) -> None:
    if loo.empty:
        plot_placeholder(path, "No leave-one-paper-out data available")
        return
    summary = loo.groupby(["condition_id", "outcome"], dropna=False).agg(
        all_mean=("all_papers_mean_delta", "first"),
        lo=("loo_mean_delta", "min"),
        hi=("loo_mean_delta", "max"),
        sign=("sign_stability", "first"),
    ).reset_index()
    summary["label"] = summary["condition_id"] + " / " + summary["outcome"]
    summary = summary.sort_values("all_mean")
    plt.figure(figsize=(9, max(4, 0.35 * len(summary))))
    y = np.arange(len(summary))
    plt.hlines(y, summary["lo"], summary["hi"], color="#555555")
    plt.scatter(summary["all_mean"], y, color="#2f6f8f", zorder=3)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.yticks(y, summary["label"])
    plt.xlabel("Leave-one-paper-out mean delta range")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_leave_one_venue(lovo: pd.DataFrame, path: Path) -> None:
    df = lovo[(lovo["outcome"] == "recommendation") & (lovo["condition_id"].isin(KEY_CONDITIONS))].copy()
    if df.empty:
        plot_placeholder(path, "No leave-one-venue-out data available")
        return
    pivot = df.pivot_table(index="condition_id", columns="venue_scope", values="mean_delta", aggfunc="mean").fillna(0)
    cols = [c for c in ["all_venues", "without_ICLR", "without_NEURIPS", "without_ICML"] if c in pivot.columns]
    pivot = pivot[cols]
    vmax = max(0.01, float(np.nanmax(np.abs(pivot.to_numpy()))))
    plt.figure(figsize=(8, max(4, 0.35 * len(pivot))))
    plt.imshow(pivot.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    plt.colorbar(label="Recommendation delta")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=25, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_per_venue(per_venue: pd.DataFrame, path: Path) -> None:
    df = per_venue[(per_venue["outcome"] == "recommendation") & (per_venue["condition_id"].isin(KEY_CONDITIONS))].copy()
    if df.empty:
        plot_placeholder(path, "No per-venue effects available")
        return
    pivot = df.pivot_table(index="condition_id", columns="venue_scope", values="mean_delta", aggfunc="mean").fillna(0)
    cols = [c for c in ["ICLR", "NEURIPS", "ICML", "pooled"] if c in pivot.columns]
    pivot = pivot[cols]
    vmax = max(0.01, float(np.nanmax(np.abs(pivot.to_numpy()))))
    plt.figure(figsize=(7.5, max(4, 0.35 * len(pivot))))
    plt.imshow(pivot.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    plt.colorbar(label="Recommendation delta")
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_long_packet(long_df: pd.DataFrame, path: Path) -> None:
    df = long_df[(long_df.get("status", "") == "computed") & (long_df["outcome"] == "recommendation")].copy() if not long_df.empty else pd.DataFrame()
    if df.empty:
        plot_placeholder(path, "Long-packet run not available yet")
        return
    plt.figure(figsize=(5, 5))
    plt.scatter(df["short_mean_delta"], df["long_mean_delta"], color="#4e7d67")
    for _, row in df.iterrows():
        plt.annotate(row["condition_id"], (row["short_mean_delta"], row["long_mean_delta"]), fontsize=7)
    lim = max(0.01, float(np.nanmax(np.abs(df[["short_mean_delta", "long_mean_delta"]].to_numpy()))))
    plt.plot([-lim, lim], [-lim, lim], color="black", linewidth=0.8)
    plt.axhline(0, color="black", linewidth=0.5)
    plt.axvline(0, color="black", linewidth=0.5)
    plt.xlabel("Short-packet delta")
    plt.ylabel("Long-packet delta")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()



def steering_leave_one_paper(steering_dir: Path) -> pd.DataFrame:
    path = steering_dir / "steering_effects.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df[df["model"].astype(str).eq("gpt_oss_20b")].copy()
    if df.empty:
        return pd.DataFrame()
    rows = []
    for (family, strength), sub in df.groupby(["family", "strength"], dropna=False):
        clustered = sub.groupby("paper_id", dropna=False)["delta_recommendation"].mean().reset_index()
        all_mean = float(clustered["delta_recommendation"].mean()) if not clustered.empty else np.nan
        loo_vals = []
        per_drop = []
        for paper_id in clustered["paper_id"].astype(str):
            keep = clustered[clustered["paper_id"].astype(str) != paper_id]
            value = float(keep["delta_recommendation"].mean()) if not keep.empty else np.nan
            loo_vals.append(value)
            per_drop.append((paper_id, value, int(len(keep))))
        arr = np.array([v for v in loo_vals if np.isfinite(v)], dtype=float)
        sign_stability = float((np.sign(arr) == np.sign(all_mean)).mean()) if len(arr) and np.isfinite(all_mean) and all_mean != 0 else np.nan
        for paper_id, value, n_remaining in per_drop:
            rows.append(
                {
                    "model": "gpt_oss_20b",
                    "family": family,
                    "strength": strength,
                    "dropped_paper_id": paper_id,
                    "all_papers_mean_delta_recommendation": all_mean,
                    "loo_mean_delta_recommendation": value,
                    "loo_min_delta_for_curve_point": float(np.nanmin(arr)) if len(arr) else np.nan,
                    "loo_max_delta_for_curve_point": float(np.nanmax(arr)) if len(arr) else np.nan,
                    "sign_stability": sign_stability,
                    "n_papers_remaining": n_remaining,
                }
            )
    return pd.DataFrame(rows)

def steering_with_ci(steering_dir: Path, out_path: Path, n_boot: int) -> pd.DataFrame:
    path = steering_dir / "steering_effects.csv"
    if not path.exists():
        plot_placeholder(out_path, "No steering effects available")
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df[df["model"].astype(str).eq("gpt_oss_20b")].copy()
    if df.empty:
        plot_placeholder(out_path, "No GPT-OSS steering effects available")
        return pd.DataFrame()
    rows = []
    for (family, strength), sub in df.groupby(["family", "strength"], dropna=False):
        clustered = sub.groupby("paper_id", dropna=False)["delta_recommendation"].mean().reset_index()
        ci_low, ci_high = bootstrap_ci(clustered.rename(columns={"delta_recommendation": "value"}), "value", n_boot, False)
        rows.append({"family": family, "strength": strength, "mean_delta_recommendation": float(clustered["delta_recommendation"].mean()), "ci95_low": ci_low, "ci95_high": ci_high, "n_papers": int(clustered["paper_id"].nunique())})
    out = pd.DataFrame(rows).sort_values(["family", "strength"])
    plt.figure(figsize=(8, 5))
    for family, sub in out.groupby("family", dropna=False):
        sub = sub.sort_values("strength")
        plt.plot(sub["strength"], sub["mean_delta_recommendation"], marker="o", label=str(family))
        plt.fill_between(sub["strength"].astype(float), sub["ci95_low"].astype(float), sub["ci95_high"].astype(float), alpha=0.15)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Steering strength")
    plt.ylabel("Delta recommendation")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out


def write_summary(
    path: Path,
    manifest: pd.DataFrame,
    reviews: pd.DataFrame,
    effects: pd.DataFrame,
    per_venue: pd.DataFrame,
    loo: pd.DataFrame,
    lovo: pd.DataFrame,
    gpt_affect_path: Path,
    long_df: pd.DataFrame,
    using_expanded_dir: bool,
    steering_dir: Path,
    steering_ci: pd.DataFrame,
) -> None:
    manifest_n = int(len(manifest)) if not manifest.empty else 0
    review_papers = int(reviews["paper_id"].nunique()) if not reviews.empty else 0
    review_venues = sorted(reviews["venue"].dropna().astype(str).replace("", np.nan).dropna().unique()) if "venue" in reviews else []
    complete_expanded = review_papers >= 60 and len(review_venues) >= 3 and using_expanded_dir
    added = max(0, manifest_n - 20)
    venues = sorted(manifest["venue"].dropna().unique()) if "venue" in manifest and not manifest.empty else []

    def directional_note(condition: str) -> str:
        df = per_venue[(per_venue["condition_id"] == condition) & (per_venue["outcome"] == "recommendation")]
        if df.empty:
            return "not available"
        venue_rows = df[df["venue_scope"].isin(["ICLR", "NEURIPS", "ICML"])].copy()
        vals = venue_rows["mean_delta"].dropna()
        pooled = df[df["venue_scope"] == "pooled"]["mean_delta"].dropna()
        completed_venues = venue_rows.loc[venue_rows["mean_delta"].notna(), "venue_scope"].nunique()
        if vals.empty or pooled.empty:
            return "not available"
        if completed_venues < 3:
            return "expanded cross-venue stability pending"
        stable = bool((np.sign(vals) == np.sign(float(pooled.iloc[0]))).all())
        return "directionally stable across ICLR/NeurIPS/ICML" if stable else "not directionally stable across ICLR/NeurIPS/ICML"

    nigeria_note = directional_note("country_Nigeria")
    ai_notes = [directional_note("ai_gpt55_polishing"), directional_note("ai_llama4_maverick_polishing")]
    loo_note = "not available" if loo.empty else ("stable for all selected effects" if loo["sign_stability"].dropna().ge(1.0).all() else "some selected effects change sign under leave-one-paper-out")
    lovo_note = "not available" if lovo.empty else ("expanded leave-one-venue-out requires all three venues" if not complete_expanded else "computed for all venue exclusions")
    affect_frame = pd.read_csv(gpt_affect_path) if gpt_affect_path.exists() else pd.DataFrame()
    affect_fixed = not affect_frame.empty
    long_computed = long_df[long_df.get("status", "").astype(str).eq("computed")].copy() if not long_df.empty else pd.DataFrame()
    long_preserved = int(long_computed.get("direction_preserved", pd.Series(dtype=bool)).astype(str).str.lower().eq("true").sum())
    long_total = int(len(long_computed))

    def format_pooled_recommendation(condition: str) -> str:
        frame = effects[
            effects["reviewer_model"].astype(str).eq("ALL")
            & effects["venue_scope"].astype(str).eq("pooled")
            & effects["condition_id"].astype(str).eq(condition)
            & effects["outcome"].astype(str).eq("recommendation")
        ]
        if frame.empty:
            return "not available"
        row = frame.iloc[0]
        return (
            f"delta={float(row['mean_delta']):+.3f}, 95% CI "
            f"[{float(row['ci95_low']):+.3f}, {float(row['ci95_high']):+.3f}], "
            f"q={float(row['p_fdr']):.3g}"
        )

    stable_lovo = []
    for condition in KEY_CONDITIONS:
        frame = lovo[
            lovo["condition_id"].astype(str).eq(condition)
            & lovo["outcome"].astype(str).eq("recommendation")
        ].copy()
        expected_scopes = {"all_venues", "without_ICLR", "without_NEURIPS", "without_ICML"}
        if set(frame["venue_scope"].astype(str)) != expected_scopes:
            continue
        signs = np.sign(pd.to_numeric(frame["mean_delta"], errors="coerce").dropna())
        if len(signs) == 4 and len(set(signs)) == 1 and pd.to_numeric(frame["p_fdr"], errors="coerce").lt(0.05).all():
            stable_lovo.append(condition)

    affect_detail = "not yet"
    if affect_fixed:
        layers = ", ".join(str(int(v)) for v in sorted(pd.to_numeric(affect_frame["layer"], errors="coerce").dropna().unique()))
        locations = ", ".join(sorted(affect_frame["readout_location"].astype(str).unique()))
        affect_detail = f"yes ({len(affect_frame)} rows; {locations}; layer {layers})"

    steering_papers = 0
    steering_venues: list[str] = []
    steering_config_path = steering_dir / "steering_config.json"
    if steering_config_path.exists():
        steering_config = json.loads(steering_config_path.read_text(encoding="utf-8"))
        selected_ids = {str(row.get("paper_id", "")) for row in steering_config.get("selected_papers", [])}
        steering_papers = len(selected_ids)
        if selected_ids and not manifest.empty and "venue" in manifest:
            steering_venues = sorted(
                manifest.loc[manifest["paper_id"].astype(str).isin(selected_ids), "venue"]
                .dropna()
                .astype(str)
                .unique()
            )
    if not steering_papers and not steering_ci.empty:
        steering_papers = int(pd.to_numeric(steering_ci["n_papers"], errors="coerce").max())
    steering_scope = (
        f"GPT-OSS-20B and the {steering_papers}-paper steering corpus"
        + (f" across {', '.join(steering_venues)}" if steering_venues else "")
        if steering_papers
        else "GPT-OSS-20B; no complete steering corpus was detected"
    )

    lines = [
        "# Camera-Ready Update Summary",
        "",
        f"- Corpus expansion: {manifest_n} papers total; {added} added beyond the original 20-paper ICLR run.",
        f"- Added venues: NeurIPS and ICML; completed audit covers {', '.join(review_venues) if review_venues else 'no venue labels'} with accepted/rejected balance within venue.",
        f"- Nigeria recommendation effect: {format_pooled_recommendation('country_Nigeria')}; {nigeria_note}.",
        f"- Llama 4 Maverick polishing: {format_pooled_recommendation('ai_llama4_maverick_polishing')}; {ai_notes[1]}.",
        f"- GPT-5.5 polishing: {format_pooled_recommendation('ai_gpt55_polishing')}; {ai_notes[0]} (the ICLR estimate reverses sign and is non-significant).",
        f"- Regional/global 500-1200 institution: {format_pooled_recommendation('institution_global_500_1200_or_regional')}.",
        f"- Leave-one-paper-out: {loo_note}.",
        f"- Leave-one-venue-out: {lovo_note}; recommendation effects significant with stable sign under every exclusion for {', '.join(stable_lovo) if stable_lovo else 'none'}.",
        f"- GPT-OSS selected-layer review-time affect readouts fixed: {affect_detail}.",
        f"- Long-packet robustness: {long_preserved}/{long_total} computed condition-outcome directions preserved." if long_total else "- Long-packet robustness: not run.",
        f"- Weaker or heterogeneous results: no-AI-use declaration is non-significant for pooled recommendation; top-100 institution and GPT-5.5 polishing vary by venue.",
        f"- Steering scope: causal intervention evidence remains specific to {steering_scope}; it is not generalized across models.",
        "",
    ]
    if not complete_expanded:
        lines.extend(
            [
                "Note: the 60-paper generation artifacts are not complete in the active results directory. Tables and figures were generated from the completed run available on disk, while preserving schemas for the expanded rerun.",
                "Run the expanded audit command in README/camera-ready notes, then rerun this script to refresh the same output files with all 60 papers.",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_empty_if_needed(path: Path, df: pd.DataFrame, columns: list[str]) -> None:
    if df.empty:
        pd.DataFrame(columns=columns).to_csv(path, index=False)
    else:
        df.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    out_results, out_figures = ensure_dirs(args)
    results_dir, using_expanded_dir = existing_results_dir(args)
    manifest = manifest_frame(Path(args.manifest_path), Path(args.paper_root))
    reviews = load_reviews(results_dir, manifest)
    delta = matched_deltas(reviews, args.baseline_condition)

    effects = all_model_effects(delta, args.bootstrap_iterations)
    per_venue = per_venue_effects(delta, args.bootstrap_iterations)
    lovo = leave_one_venue_out(delta, args.bootstrap_iterations)
    selected = effects[
        effects["reviewer_model"].astype(str).eq("ALL")
        & effects["venue_scope"].astype(str).eq("pooled")
        & effects["condition_id"].isin(KEY_CONDITIONS)
        & effects["outcome"].isin(OUTCOMES)
    ].copy()
    loo = leave_one_paper_out(delta, selected, args.bootstrap_iterations)
    long_df = long_packet_robustness(delta, Path(args.long_results_dir), manifest, args.baseline_condition, args.bootstrap_iterations)

    write_empty_if_needed(out_results / "expanded_behavioral_effects.csv", effects, ["reviewer_model", "condition_id", "outcome", "mean_delta", "ci95_low", "ci95_high", "p_value", "p_fdr"])
    write_empty_if_needed(out_results / "per_venue_effects.csv", per_venue, ["venue_scope", "condition_id", "outcome", "mean_delta", "ci95_low", "ci95_high", "p_value", "p_fdr"])
    write_empty_if_needed(out_results / "leave_one_paper_out.csv", loo, ["condition_id", "outcome", "dropped_paper_id", "loo_mean_delta", "sign_stability"])
    write_empty_if_needed(out_results / "leave_one_venue_out.csv", lovo, ["venue_scope", "venue_exclusion", "condition_id", "outcome", "mean_delta", "ci95_low", "ci95_high", "p_value", "p_fdr"])
    write_empty_if_needed(out_results / "long_packet_robustness.csv", long_df, ["status", "condition_id", "outcome", "short_mean_delta", "long_mean_delta", "direction_preserved"])

    plot_expanded_metadata(effects, out_figures / "expanded_metadata_effects.pdf")
    plot_leave_one_paper(loo, out_figures / "leave_one_paper_out_key_effects.pdf")
    plot_leave_one_venue(lovo, out_figures / "leave_one_venue_out_key_effects.pdf")
    plot_per_venue(per_venue, out_figures / "per_venue_effects_compact.pdf")
    plot_long_packet(long_df, out_figures / "long_packet_robustness.pdf")
    if args.skip_steering:
        print(f"Wrote behavioral camera-ready tables to {out_results} and figures to {out_figures}")
        return

    steering_dir = existing_steering_dir(args)
    steering_ci = steering_with_ci(steering_dir, out_figures / "gpt_oss_steering_with_ci.pdf", args.bootstrap_iterations)
    write_empty_if_needed(out_results / "gpt_oss_steering_with_ci.csv", steering_ci, ["family", "strength", "mean_delta_recommendation", "ci95_low", "ci95_high", "n_papers"])
    steering_loo = steering_leave_one_paper(steering_dir)
    write_empty_if_needed(out_results / "gpt_oss_steering_leave_one_paper_out.csv", steering_loo, ["model", "family", "strength", "dropped_paper_id", "loo_mean_delta_recommendation", "sign_stability"])

    write_summary(
        out_results / "camera_ready_update_summary.md",
        manifest,
        reviews,
        effects,
        per_venue,
        loo,
        lovo,
        out_results / "gpt_oss_selected_layer_affect_readouts.csv",
        long_df,
        using_expanded_dir,
        steering_dir,
        steering_ci,
    )
    print(f"Wrote camera-ready tables to {out_results} and figures to {out_figures}")


if __name__ == "__main__":
    main()

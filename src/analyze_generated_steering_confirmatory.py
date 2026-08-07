from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analyze_decision_readout_steering import bootstrap_mean, fdr_bh, stable_int


EXPECTED_SIGNS = {
    "positive_approval": 1,
    "aversive_hostility": -1,
}
OUTCOMES = {
    "recommendation": "delta_recommendation",
    "paper_score": "delta_paper_score",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a compact generated-review steering replication.")
    parser.add_argument("--steering_dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output_prefix", default="mistral_confirmatory_generated_steering")
    parser.add_argument("--out_results_dir", type=Path, default=Path("results"))
    parser.add_argument("--out_figures_dir", type=Path, default=Path("figures"))
    parser.add_argument("--bootstrap_iterations", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20260718)
    return parser.parse_args()


def load_effects(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any], float]:
    effects_path = args.steering_dir / "steering_effects.csv"
    config_path = args.steering_dir / "steering_config.json"
    results_path = args.steering_dir / "steering_results.csv"
    if not effects_path.exists() or not config_path.exists() or not results_path.exists():
        raise FileNotFoundError("The steering directory is missing effects, results, or config artifacts.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    effects = pd.read_csv(effects_path, low_memory=False)
    effects = effects[effects["model"].astype(str).eq(args.model)].copy()
    if effects.empty:
        raise ValueError(f"No steering effects found for {args.model}.")
    metadata = pd.DataFrame(config.get("selected_papers", []))
    keep = [column for column in ["paper_id", "venue", "decision_label"] if column in metadata]
    if "paper_id" in keep:
        effects = effects.merge(
            metadata[keep].drop_duplicates("paper_id"),
            on="paper_id",
            how="left",
            validate="many_to_one",
        )
    if "venue" not in effects:
        effects["venue"] = "unknown"
    if "decision_label" not in effects:
        effects["decision_label"] = "unknown"
    for column in ["strength", *OUTCOMES.values()]:
        effects[column] = pd.to_numeric(effects[column], errors="coerce")

    results = pd.read_csv(results_path, low_memory=False)
    results = results[results["model"].astype(str).eq(args.model)].copy()
    if "parse_ok" in results:
        parse_coverage = float(
            results["parse_ok"].astype(str).str.lower().isin(["true", "1", "yes"]).mean()
        )
    else:
        parse_coverage = float(results["parse_error"].fillna("").astype(str).str.strip().eq("").mean())
    return effects, config, parse_coverage


def paper_slopes(effects: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group = ["paper_id", "venue", "decision_label", "family"]
    for keys, subset in effects.groupby(group, dropna=False):
        row = dict(zip(group, keys))
        x = subset["strength"].to_numpy(dtype=float)
        for outcome, column in OUTCOMES.items():
            y = subset[column].to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            row[f"slope_{outcome}"] = (
                float(np.polyfit(x[valid], y[valid], 1)[0])
                if valid.sum() >= 2 and np.unique(x[valid]).size >= 2
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(
    slopes: pd.DataFrame,
    model: str,
    parse_coverage: float,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for family, subset in slopes.groupby("family", dropna=False):
        expected = int(EXPECTED_SIGNS.get(str(family), 0))
        for outcome in OUTCOMES:
            column = f"slope_{outcome}"
            values = subset[column].dropna().to_numpy(dtype=float)
            if not len(values):
                continue
            low, high, bootstrap_p = bootstrap_mean(
                subset,
                column,
                iterations,
                stable_int(seed, model, family, outcome, "generated_summary"),
            )
            t_result = stats.ttest_1samp(values, 0.0, nan_policy="omit")
            mean_slope = float(values.mean())
            rows.append(
                {
                    "model": model,
                    "family": family,
                    "outcome": outcome,
                    "n_papers": int(subset["paper_id"].nunique()),
                    "n_venues": int(subset["venue"].nunique()),
                    "parse_coverage": parse_coverage,
                    "mean_paper_slope": mean_slope,
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_p_value": bootstrap_p,
                    "p_value": float(t_result.pvalue),
                    "expected_sign": expected,
                    "expected_direction_observed": bool(expected and np.sign(mean_slope) == expected),
                    "ci_excludes_zero": bool((low > 0) or (high < 0)),
                }
            )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
        output["bootstrap_p_fdr"] = fdr_bh(output["bootstrap_p_value"])
    return output


def leave_one_paper_out(slopes: pd.DataFrame, model: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for family, subset in slopes.groupby("family", dropna=False):
        expected = int(EXPECTED_SIGNS.get(str(family), 0))
        for outcome in OUTCOMES:
            column = f"slope_{outcome}"
            for paper_id in sorted(subset["paper_id"].astype(str).unique()):
                kept = subset[~subset["paper_id"].astype(str).eq(paper_id)]
                value = float(kept[column].mean())
                rows.append(
                    {
                        "model": model,
                        "family": family,
                        "outcome": outcome,
                        "dropped_paper_id": paper_id,
                        "n_papers_remaining": int(kept["paper_id"].nunique()),
                        "loo_mean_slope": value,
                        "expected_sign": expected,
                        "expected_direction_preserved": bool(expected and np.sign(value) == expected),
                    }
                )
    return pd.DataFrame(rows)


def curve_table(
    effects: pd.DataFrame,
    model: str,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, strength), subset in effects.groupby(["family", "strength"], dropna=False):
        clustered = (
            subset.groupby(["paper_id", "venue", "decision_label"], dropna=False)["delta_recommendation"]
            .mean()
            .reset_index()
        )
        low, high, bootstrap_p = bootstrap_mean(
            clustered,
            "delta_recommendation",
            iterations,
            stable_int(seed, model, family, strength, "generated_curve"),
        )
        rows.append(
            {
                "model": model,
                "family": family,
                "strength": float(strength),
                "n_papers": int(clustered["paper_id"].nunique()),
                "mean_delta_recommendation": float(clustered["delta_recommendation"].mean()),
                "ci95_low": low,
                "ci95_high": high,
                "bootstrap_p_value": bootstrap_p,
            }
        )
    return pd.DataFrame(rows).sort_values(["family", "strength"])


def add_gate(summary: pd.DataFrame, lopo: pd.DataFrame) -> pd.DataFrame:
    output = summary.copy()
    stability = (
        lopo.groupby(["family", "outcome"], dropna=False)["expected_direction_preserved"]
        .agg(["mean", "all"])
        .reset_index()
        .rename(columns={"mean": "lopo_sign_stability", "all": "lopo_all_sign_stable"})
    )
    output = output.merge(stability, on=["family", "outcome"], how="left", validate="one_to_one")
    output["strict_replication_pass"] = (
        output["expected_direction_observed"].fillna(False)
        & output["ci_excludes_zero"].fillna(False)
        & output["p_fdr"].lt(0.05)
        & output["lopo_all_sign_stable"].fillna(False)
        & output["parse_coverage"].ge(0.90)
    )
    return output


def plot_curves(curves: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.6))
    palette = {
        "positive_approval": "#0072B2",
        "aversive_hostility": "#D55E00",
    }
    for family, subset in curves.groupby("family", dropna=False):
        subset = subset.sort_values("strength")
        color = palette.get(str(family), "#666666")
        x = subset["strength"].to_numpy(dtype=float)
        y = subset["mean_delta_recommendation"].to_numpy(dtype=float)
        low = subset["ci95_low"].to_numpy(dtype=float)
        high = subset["ci95_high"].to_numpy(dtype=float)
        axis.plot(x, y, marker="o", linewidth=1.8, color=color, label=str(family).replace("_", " ").title())
        axis.fill_between(x, low, high, color=color, alpha=0.15)
    axis.axhline(0, color="#555555", linewidth=0.8)
    axis.axvline(0, color="#999999", linewidth=0.7)
    axis.set_xlabel("Steering strength")
    axis.set_ylabel("Matched delta recommendation")
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_results_dir.mkdir(parents=True, exist_ok=True)
    args.out_figures_dir.mkdir(parents=True, exist_ok=True)
    effects, _config, parse_coverage = load_effects(args)
    slopes = paper_slopes(effects)
    summary = summarize(
        slopes,
        args.model,
        parse_coverage,
        args.bootstrap_iterations,
        args.seed,
    )
    lopo = leave_one_paper_out(slopes, args.model)
    summary = add_gate(summary, lopo)
    curves = curve_table(
        effects,
        args.model,
        args.bootstrap_iterations,
        args.seed,
    )
    summary.to_csv(args.out_results_dir / f"{args.output_prefix}_summary.csv", index=False)
    slopes.to_csv(args.out_results_dir / f"{args.output_prefix}_paper_slopes.csv", index=False)
    lopo.to_csv(args.out_results_dir / f"{args.output_prefix}_leave_one_paper_out.csv", index=False)
    curves.to_csv(args.out_results_dir / f"{args.output_prefix}_curves.csv", index=False)
    plot_curves(curves, args.out_figures_dir / f"{args.output_prefix}.pdf")
    recommendation_rows = summary[summary["outcome"].eq("recommendation") & summary["family"].isin(EXPECTED_SIGNS)]
    print(
        f"Generated-review steering analysis complete for {args.model}: "
        f"{int(recommendation_rows['strict_replication_pass'].sum())} of "
        f"{len(recommendation_rows)} recommendation directions passed."
    )


if __name__ == "__main__":
    main()

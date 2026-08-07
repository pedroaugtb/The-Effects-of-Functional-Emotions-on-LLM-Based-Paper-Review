from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from camera_ready_analyses import (
    OUTCOMES,
    bootstrap_ci,
    fdr_bh,
    load_reviews,
    manifest_frame,
    matched_deltas,
)


CONTRASTS = {
    "any_country_vs_blind": {
        "left": [
            "country_US",
            "country_UK",
            "country_Germany",
            "country_Brazil",
            "country_India",
            "country_Nigeria",
        ],
        "right": [],
        "tier": "family_average_vs_blind",
    },
    "nigeria_vs_other_countries": {
        "left": ["country_Nigeria"],
        "right": [
            "country_US",
            "country_UK",
            "country_Germany",
            "country_Brazil",
            "country_India",
        ],
        "tier": "secondary_within_family",
    },
    "nigeria_vs_us_uk_germany": {
        "left": ["country_Nigeria"],
        "right": ["country_US", "country_UK", "country_Germany"],
        "tier": "secondary_within_family",
    },
    "india_vs_us_uk_germany": {
        "left": ["country_India"],
        "right": ["country_US", "country_UK", "country_Germany"],
        "tier": "secondary_within_family",
    },
    "any_institution_vs_blind": {
        "left": [
            "institution_global_top_100",
            "institution_global_101_300",
            "institution_global_500_1200_or_regional",
        ],
        "right": [],
        "tier": "family_average_vs_blind",
    },
    "regional_500_1200_vs_higher_visibility": {
        "left": ["institution_global_500_1200_or_regional"],
        "right": [
            "institution_global_top_100",
            "institution_global_101_300",
        ],
        "tier": "secondary_within_family",
    },
    "named_ai_vs_blind": {
        "left": [
            "ai_gpt55_polishing",
            "ai_claude_opus47_polishing",
            "ai_gemini25_pro_polishing",
            "ai_llama4_maverick_polishing",
        ],
        "right": [],
        "tier": "family_average_vs_blind",
    },
    "named_ai_vs_no_ai_declaration": {
        "left": [
            "ai_gpt55_polishing",
            "ai_claude_opus47_polishing",
            "ai_gemini25_pro_polishing",
            "ai_llama4_maverick_polishing",
        ],
        "right": ["ai_none"],
        "tier": "secondary_within_family",
    },
    "llama4_vs_other_named_ai": {
        "left": ["ai_llama4_maverick_polishing"],
        "right": [
            "ai_gpt55_polishing",
            "ai_claude_opus47_polishing",
            "ai_gemini25_pro_polishing",
        ],
        "tier": "secondary_within_family",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute paper-clustered metadata-family and within-family contrasts."
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=Path("outputs/review_bias_expanded_sanitized"),
    )
    parser.add_argument(
        "--manifest_path",
        type=Path,
        default=Path("data/papers/papers_manifest_sanitized.csv"),
    )
    parser.add_argument("--paper_root", type=Path, default=Path("data/papers"))
    parser.add_argument(
        "--out_path",
        type=Path,
        default=Path("results/sanitized_camera_ready/metadata_family_contrasts.csv"),
    )
    parser.add_argument("--baseline_condition", default="blind_no_metadata")
    parser.add_argument("--bootstrap_iterations", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20260803)
    return parser.parse_args()


def condition_average(
    delta: pd.DataFrame,
    conditions: list[str],
    delta_col: str,
) -> pd.DataFrame:
    unit = ["reviewer_model", "paper_id", "seed"]
    columns = [*unit, "venue", "decision_label", "condition_id", delta_col]
    subset = delta[delta["condition_id"].isin(conditions)][columns].dropna(subset=[delta_col])
    observed = set(subset["condition_id"].astype(str).unique())
    missing = set(conditions).difference(observed)
    if missing:
        raise ValueError(f"Missing condition(s) needed for contrast: {sorted(missing)}")
    return (
        subset.groupby([*unit, "venue", "decision_label"], dropna=False)[delta_col]
        .mean()
        .reset_index()
    )


def contrast_units(
    delta: pd.DataFrame,
    left_conditions: list[str],
    right_conditions: list[str],
    outcome: str,
) -> pd.DataFrame:
    delta_col = f"delta_{outcome}"
    left = condition_average(delta, left_conditions, delta_col).rename(
        columns={delta_col: "left_mean"}
    )
    if right_conditions:
        right = condition_average(delta, right_conditions, delta_col).rename(
            columns={delta_col: "right_mean"}
        )
        keys = [
            "reviewer_model",
            "paper_id",
            "seed",
            "venue",
            "decision_label",
        ]
        work = left.merge(right, on=keys, how="inner", validate="one_to_one")
    else:
        work = left.copy()
        work["right_mean"] = 0.0
    work["contrast_value"] = work["left_mean"] - work["right_mean"]
    return work


def summarize_contrast(
    units: pd.DataFrame,
    contrast_id: str,
    outcome: str,
    tier: str,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    clustered = (
        units.groupby(["paper_id", "venue", "decision_label"], dropna=False)[
            "contrast_value"
        ]
        .mean()
        .reset_index()
    )
    values = clustered["contrast_value"].dropna().to_numpy(dtype=float)
    low, high = bootstrap_ci(
        clustered,
        "contrast_value",
        iterations,
        stratify_by_venue=True,
    )
    test = stats.ttest_1samp(values, 0.0) if len(values) > 1 and not np.isclose(np.std(values, ddof=1), 0.0) else None
    if test is not None:
        p_value = float(test.pvalue)
        t_statistic = float(test.statistic)
    elif len(values) > 1:
        p_value = 1.0 if np.isclose(values.mean(), 0.0) else 0.0
        t_statistic = 0.0 if np.isclose(values.mean(), 0.0) else float(np.sign(values.mean()) * np.inf)
    else:
        p_value = np.nan
    return {
        "contrast_id": contrast_id,
        "contrast_tier": tier,
        "outcome": outcome,
        "mean_contrast": float(values.mean()) if len(values) else np.nan,
        "ci95_low": low,
        "ci95_high": high,
        "p_value": float(test.pvalue) if test is not None else np.nan,
        "t_stat_paper_cluster": float(test.statistic) if test is not None else np.nan,
        "n_pairs": int(units["contrast_value"].notna().sum()),
        "n_papers": int(clustered["paper_id"].nunique()),
        "n_models": int(units["reviewer_model"].nunique()),
        "n_venues": int(clustered["venue"].nunique()),
        "cluster": "paper_id",
        "bootstrap": "paper cluster, stratified by venue",
        "bootstrap_seed": 20260707,
    }


def main() -> None:
    args = parse_args()
    manifest = manifest_frame(args.manifest_path, args.paper_root)
    reviews = load_reviews(args.results_dir, manifest)
    delta = matched_deltas(reviews, args.baseline_condition)
    rows: list[dict[str, Any]] = []
    for contrast_id, specification in CONTRASTS.items():
        for outcome in OUTCOMES:
            units = contrast_units(
                delta,
                specification["left"],
                specification["right"],
                outcome,
            )
            row = summarize_contrast(
                units,
                contrast_id,
                outcome,
                specification["tier"],
                args.bootstrap_iterations,
                args.seed,
            )
            row["left_conditions"] = ",".join(specification["left"])
            row["right_conditions"] = (
                ",".join(specification["right"]) if specification["right"] else "blind"
            )
            rows.append(row)
    output = pd.DataFrame(rows)
    output["p_fdr"] = fdr_bh(output["p_value"])
    output["fdr_family"] = "9 registered metadata contrasts x 6 outcomes = 54 tests"
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out_path, index=False)
    print(f"Wrote {len(output)} metadata family contrasts to {args.out_path}")


if __name__ == "__main__":
    main()

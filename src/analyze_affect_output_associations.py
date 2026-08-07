from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from camera_ready_analyses import (
    BASELINE,
    fdr_bh,
    load_reviews,
    manifest_frame,
    matched_deltas,
)


SELECTED_LAYERS = {
    "llama31_8b": 29,
    "qwen3_14b": 39,
    "gpt_oss_20b": 16,
}
FAMILY_ORDER = [
    "positive_approval",
    "calm_regulation",
    "affiliative_warmth",
    "epistemic_doubt",
    "aversive_hostility",
]
OUTCOMES = {
    "paper_score": "delta_paper_score",
    "recommendation": "delta_recommendation",
    "rigor": "delta_rigor",
    "clarity": "delta_clarity",
    "confidence": "delta_confidence",
    "accept_reject_decision": "delta_accept_reject_decision",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze selected-layer final-user-token affect deltas and their review-output "
            "associations with paper-clustered inference."
        )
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
        "--out_results_dir",
        type=Path,
        default=Path("results/sanitized_camera_ready"),
    )
    parser.add_argument("--baseline_condition", default=BASELINE)
    parser.add_argument("--bootstrap_iterations", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20260803)
    return parser.parse_args()


def stable_seed(seed: int, *parts: Any) -> int:
    digest = hashlib.sha256("::".join(str(part) for part in parts).encode("utf-8")).digest()
    return int((seed + int.from_bytes(digest[:4], "little")) % (2**31 - 1))


def bool_from_any(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def load_selected_affect(results_dir: Path) -> pd.DataFrame:
    path = results_dir / "all_affect_scores.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    columns = [
        "reviewer_model",
        "paper_id",
        "venue",
        "decision_label",
        "condition_id",
        "seed",
        "vector_level",
        "readout",
        "layer",
        "affect_label",
        "affect_score",
    ]
    affect = pd.read_csv(path, usecols=lambda column: column in columns, low_memory=False)
    affect["layer"] = pd.to_numeric(affect["layer"], errors="coerce")
    affect["affect_score"] = pd.to_numeric(affect["affect_score"], errors="coerce")
    affect = affect[
        affect["vector_level"].astype(str).eq("family")
        & affect["readout"].astype(str).eq("chat_user_final_token")
        & affect["affect_label"].astype(str).isin(FAMILY_ORDER)
    ].copy()
    affect = affect[
        affect.apply(
            lambda row: int(row["layer"]) == SELECTED_LAYERS.get(str(row["reviewer_model"]), -1)
            if pd.notna(row["layer"])
            else False,
            axis=1,
        )
    ].copy()
    duplicate_key = [
        "reviewer_model",
        "paper_id",
        "condition_id",
        "seed",
        "affect_label",
    ]
    duplicated = affect.duplicated(duplicate_key, keep=False)
    if duplicated.any():
        raise ValueError(
            f"{path} has {int(duplicated.sum())} duplicate selected affect identities."
        )
    observed_layers = (
        affect.groupby("reviewer_model")["layer"].unique().map(lambda values: sorted(map(int, values)))
    )
    expected_layers = {model: [layer] for model, layer in SELECTED_LAYERS.items()}
    if observed_layers.to_dict() != expected_layers:
        raise ValueError(
            f"Selected-layer mismatch: observed={observed_layers.to_dict()}, expected={expected_layers}"
        )
    expected_rows = (
        affect["paper_id"].nunique()
        * affect["condition_id"].nunique()
        * affect["seed"].nunique()
        * len(SELECTED_LAYERS)
        * len(FAMILY_ORDER)
    )
    if len(affect) != expected_rows:
        raise ValueError(
            f"Selected affect table is incomplete: observed {len(affect)} rows, expected {expected_rows}."
        )
    return affect


def matched_affect_deltas(affect: pd.DataFrame, baseline_condition: str) -> pd.DataFrame:
    pair_keys = ["reviewer_model", "paper_id", "seed", "affect_label"]
    baseline = affect[affect["condition_id"].eq(baseline_condition)][
        pair_keys + ["affect_score"]
    ].rename(columns={"affect_score": "baseline_affect_score"})
    conditions = affect[~affect["condition_id"].eq(baseline_condition)].copy()
    merged = conditions.merge(
        baseline,
        on=pair_keys,
        how="inner",
        validate="many_to_one",
    )
    merged["delta_affect_score"] = merged["affect_score"] - merged["baseline_affect_score"]
    merged["delta_affect_x1e4"] = merged["delta_affect_score"] * 1e4
    return merged


def bootstrap_paper_mean(
    frame: pd.DataFrame,
    value_col: str,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    paper = (
        frame.groupby(["paper_id", "venue"], dropna=False)[value_col]
        .mean()
        .reset_index()
        .dropna(subset=[value_col])
    )
    if len(paper) < 2:
        value = float(paper[value_col].iloc[0]) if len(paper) else np.nan
        return value, value
    rng = np.random.default_rng(seed)
    venue_groups = [
        group[value_col].to_numpy(dtype=float)
        for _venue, group in paper.groupby("venue", dropna=False)
    ]
    weights = np.asarray([len(values) for values in venue_groups], dtype=float)
    weights /= weights.sum()
    estimates = np.empty(iterations, dtype=float)
    for index in range(iterations):
        estimates[index] = sum(
            weight * float(rng.choice(values, size=len(values), replace=True).mean())
            for weight, values in zip(weights, venue_groups)
        )
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def affect_effects(
    affect_delta: pd.DataFrame,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, subset in affect_delta.groupby(
        ["reviewer_model", "condition_id", "affect_label"],
        dropna=False,
    ):
        reviewer_model, condition_id, affect_label = keys
        low, high = bootstrap_paper_mean(
            subset,
            "delta_affect_x1e4",
            iterations,
            stable_seed(seed, reviewer_model, condition_id, affect_label, "affect_effect"),
        )
        paper = (
            subset.groupby("paper_id", dropna=False)["delta_affect_x1e4"]
            .mean()
            .dropna()
        )
        rows.append(
            {
                "reviewer_model": reviewer_model,
                "condition_id": condition_id,
                "affect_family": affect_label,
                "mean_delta_affect_x1e4": float(paper.mean()) if len(paper) else np.nan,
                "ci95_low": low,
                "ci95_high": high,
                "n_papers": int(paper.index.nunique()),
                "n_pairs": int(subset["delta_affect_x1e4"].notna().sum()),
                "readout": "chat_user_final_token",
                "layer": SELECTED_LAYERS[str(reviewer_model)],
                "inference": "paper-cluster bootstrap stratified by venue",
            }
        )
    return pd.DataFrame(rows)


def cluster_fit(frame: pd.DataFrame, outcome_col: str, pooled: bool) -> dict[str, Any]:
    columns = ["paper_id", "reviewer_model", "condition_id", "seed", "delta_affect_x1e4", outcome_col]
    work = frame[columns].dropna().copy()
    if len(work) < 3 or work["paper_id"].nunique() < 2:
        return {}
    design = pd.DataFrame(
        {
            "intercept": 1.0,
            "delta_affect_x1e4": work["delta_affect_x1e4"].astype(float),
        },
        index=work.index,
    )
    if pooled:
        dummies = pd.get_dummies(
            work["reviewer_model"].astype(str),
            prefix="model",
            drop_first=True,
            dtype=float,
        )
        design = pd.concat([design, dummies], axis=1)
    for column, prefix in [("condition_id", "condition"), ("seed", "seed")]:
        dummies = pd.get_dummies(
            work[column].astype(str),
            prefix=prefix,
            drop_first=True,
            dtype=float,
        )
        design = pd.concat([design, dummies], axis=1)
    x = design.to_numpy(dtype=float)
    y = work[outcome_col].to_numpy(dtype=float)
    bread = np.linalg.pinv(x.T @ x)
    beta = bread @ x.T @ y
    residual = y - x @ beta
    groups = work["paper_id"].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for group in unique_groups:
        mask = groups == group
        score = x[mask].T @ residual[mask]
        meat += np.outer(score, score)
    n_rows, n_parameters = x.shape
    n_groups = len(unique_groups)
    correction = (
        (n_groups / (n_groups - 1))
        * ((n_rows - 1) / (n_rows - n_parameters))
        if n_groups > 1 and n_rows > n_parameters
        else 1.0
    )
    covariance = correction * bread @ meat @ bread
    parameter_index = list(design.columns).index("delta_affect_x1e4")
    coefficient = float(beta[parameter_index])
    standard_error = float(np.sqrt(max(0.0, covariance[parameter_index, parameter_index])))
    degrees_of_freedom = max(1, n_groups - 1)
    t_statistic = coefficient / standard_error if standard_error > 0 else np.nan
    p_value = (
        float(2 * stats.t.sf(abs(t_statistic), df=degrees_of_freedom))
        if np.isfinite(t_statistic)
        else np.nan
    )
    critical = float(stats.t.ppf(0.975, df=degrees_of_freedom))
    ci_low = coefficient - critical * standard_error
    ci_high = coefficient + critical * standard_error
    pearson = float(
        work["delta_affect_x1e4"].corr(work[outcome_col].astype(float), method="pearson")
    )
    spearman = float(
        work["delta_affect_x1e4"].corr(work[outcome_col].astype(float), method="spearman")
    )
    return {
        "slope_per_1e4_affect_delta": coefficient,
        "cluster_robust_se": standard_error,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "p_value": p_value,
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "n_rows": int(len(work)),
        "n_papers": int(work["paper_id"].nunique()),
        "n_models": int(work["reviewer_model"].nunique()),
        "cluster": "paper_id",
        "model_fixed_effects": pooled,
        "condition_fixed_effects": True,
        "seed_fixed_effects": True,
    }


def association_table(
    affect_delta: pd.DataFrame,
    review_delta: pd.DataFrame,
) -> pd.DataFrame:
    review_columns = [
        "reviewer_model",
        "paper_id",
        "condition_id",
        "seed",
        *OUTCOMES.values(),
    ]
    merged = affect_delta.merge(
        review_delta[review_columns],
        on=["reviewer_model", "paper_id", "condition_id", "seed"],
        how="inner",
        validate="many_to_one",
    )
    rows: list[dict[str, Any]] = []
    scopes = [
        *((model, merged[merged["reviewer_model"].astype(str).eq(model)], False) for model in SELECTED_LAYERS),
        ("ALL", merged, True),
    ]
    for reviewer_model, scope, pooled in scopes:
        for affect_family, subset in scope.groupby("affect_label", dropna=False):
            for outcome, outcome_col in OUTCOMES.items():
                result = cluster_fit(subset, outcome_col, pooled)
                if not result:
                    continue
                rows.append(
                    {
                        "reviewer_model": reviewer_model,
                        "affect_family": affect_family,
                        "outcome": outcome,
                        "readout": "chat_user_final_token",
                        "layer": (
                            "29/39/16"
                            if reviewer_model == "ALL"
                            else SELECTED_LAYERS[str(reviewer_model)]
                        ),
                        **result,
                    }
                )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_fdr"] = fdr_bh(output["p_value"])
        output["fdr_family"] = (
            "all planned reviewer-scope x 5 affect-family x 6 outcome associations"
        )
    return output


def parse_coverage(results_dir: Path) -> pd.DataFrame:
    path = results_dir / "all_reviews.csv"
    raw = pd.read_csv(path, low_memory=False)
    if "parse_failed" in raw:
        raw["parse_ok"] = ~bool_from_any(raw["parse_failed"])
    else:
        raw["parse_ok"] = True
    rows: list[dict[str, Any]] = []
    for scope, subset in [
        ("all", raw),
        *((f"model:{model}", group) for model, group in raw.groupby("reviewer_model", dropna=False)),
        *((f"condition:{condition}", group) for condition, group in raw.groupby("condition_id", dropna=False)),
    ]:
        rows.append(
            {
                "scope": scope,
                "review_rows": int(len(subset)),
                "parsed_reviews": int(subset["parse_ok"].sum()),
                "parse_failures": int((~subset["parse_ok"]).sum()),
                "parse_coverage": float(subset["parse_ok"].mean()),
                "papers": int(subset["paper_id"].nunique()),
                "models": int(subset["reviewer_model"].nunique()),
                "conditions": int(subset["condition_id"].nunique()),
                "seeds": int(subset["seed"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.out_results_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_frame(args.manifest_path, args.paper_root)
    valid_reviews = load_reviews(args.results_dir, manifest)
    review_delta = matched_deltas(valid_reviews, args.baseline_condition)
    affect = load_selected_affect(args.results_dir)
    affect_delta = matched_affect_deltas(affect, args.baseline_condition)
    effects = affect_effects(
        affect_delta,
        args.bootstrap_iterations,
        args.seed,
    )
    associations = association_table(affect_delta, review_delta)
    coverage = parse_coverage(args.results_dir)
    affect_delta.to_csv(
        args.out_results_dir / "selected_layer_affect_deltas_long.csv",
        index=False,
    )
    effects.to_csv(
        args.out_results_dir / "selected_layer_affect_effects.csv",
        index=False,
    )
    associations.to_csv(
        args.out_results_dir / "affect_output_associations_paper_clustered.csv",
        index=False,
    )
    coverage.to_csv(args.out_results_dir / "parse_coverage.csv", index=False)
    print(
        f"Wrote selected-layer affect analyses to {args.out_results_dir}: "
        f"{len(effects)} cue-family effects and {len(associations)} clustered associations."
    )


if __name__ == "__main__":
    main()

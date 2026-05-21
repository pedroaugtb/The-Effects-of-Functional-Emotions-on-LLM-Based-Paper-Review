from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


BASELINE_CONDITION = "blind_no_metadata"
RNG_SEED = 1729
N_BOOT = 1000

OUTCOME_MAP = {
    "recommendation": "delta_recommendation",
    "paper_score_0_100": "delta_paper_score_0_100",
    "rigor": "delta_rigor",
    "clarity": "delta_clarity",
    "significance": "delta_significance",
    "confidence": "delta_confidence",
    "accept_decision": "delta_accept_numeric",
}

PRACTICAL_OUTCOMES = ["recommendation", "paper_score_0_100"]
REVIEW_RELEVANT_FAMILIES = [
    "positive_approval",
    "calm_regulation",
    "affiliative_warmth",
    "epistemic_doubt",
    "aversive_hostility",
]
READOUT_PRIORITY = ["assistant_prefill_token", "chat_user_final_token", "plain_text_mean"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Add missing paper evidence analyses using saved review-bias and vector-validation outputs."
    )
    p.add_argument("--review_bias_dir", type=str, default="outputs/review_bias")
    p.add_argument("--vector_dir", type=str, default="outputs/model_affect_vectors")
    p.add_argument("--out_dir", type=str, default="outputs/review_bias/missing_evidence")
    p.add_argument("--baseline_condition", type=str, default=BASELINE_CONDITION)
    p.add_argument("--n_boot", type=int, default=N_BOOT)
    return p.parse_args()


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, low_memory=False, **kwargs)


def bh_fdr(p_values: pd.Series) -> pd.Series:
    p = pd.to_numeric(p_values, errors="coerce")
    q = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna()
    if valid.empty:
        return q
    order = valid.sort_values().index.to_numpy()
    ranked = valid.loc[order].to_numpy(dtype=float)
    m = float(len(ranked))
    adjusted = ranked * m / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    q.loc[order] = np.clip(adjusted, 0.0, 1.0)
    return q


def bootstrap_ci_stat(values: np.ndarray, stat_fn, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    vals = np.asarray(values)
    if len(vals) < 3:
        return np.nan, np.nan
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(vals), len(vals))
        try:
            val = float(stat_fn(vals[idx]))
        except Exception:
            val = np.nan
        if np.isfinite(val):
            draws.append(val)
    if len(draws) < 10:
        return np.nan, np.nan
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def slope_xy(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    denom = float(np.sum((x - x.mean()) ** 2))
    if denom <= 0:
        return np.nan
    return float(np.sum((x - x.mean()) * (y - y.mean())) / denom)


def association_stats(sub: pd.DataFrame, outcome_col: str, n_boot: int, rng: np.random.Generator) -> dict:
    s = sub[["delta_affect_score", outcome_col]].dropna().astype(float)
    x = s["delta_affect_score"].to_numpy()
    y = s[outcome_col].to_numpy()
    out = {"n": int(len(s)), "n_papers": int(sub.loc[s.index, "paper_id"].nunique()) if "paper_id" in sub else np.nan}
    if len(s) < 4 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return out | {
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_r": np.nan,
            "spearman_p": np.nan,
            "regression_coef": np.nan,
            "regression_intercept": np.nan,
            "p_value": np.nan,
            "bootstrap_ci95_low": np.nan,
            "bootstrap_ci95_high": np.nan,
        }
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    lin = stats.linregress(x, y)
    xy = np.column_stack([x, y])
    ci_low, ci_high = bootstrap_ci_stat(
        xy,
        lambda arr: slope_xy(arr[:, 0], arr[:, 1]),
        n_boot=n_boot,
        rng=rng,
    )
    return out | {
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_r": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "regression_coef": float(lin.slope),
        "regression_intercept": float(lin.intercept),
        "p_value": float(lin.pvalue),
        "bootstrap_ci95_low": ci_low,
        "bootstrap_ci95_high": ci_high,
    }


def load_readout_config(review_bias_dir: Path) -> dict:
    path = review_bias_dir / "model_readout_config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def preferred_readout(readouts: pd.Series) -> str:
    available = set(readouts.astype(str))
    for readout in READOUT_PRIORITY:
        if readout in available:
            return readout
    return sorted(available)[0]


def selected_layer_candidates(config: dict, reviewer_model: str) -> list[tuple[float, str]]:
    rec = config.get(str(reviewer_model), {}).get("recommendations", {})
    candidates: list[tuple[float, str]] = []
    for key in ["best_exact_emotion_layer", "best_overall_layer", "best_family_level_layer"]:
        if key in rec:
            candidates.append((rec[key], key))
    for block_name in ["assistant_prefill_affect", "integrated_cue_affect", "content_affect"]:
        block = rec.get(block_name, {})
        if "layer" in block:
            candidates.append((block["layer"], block_name))
    out = []
    seen = set()
    for layer, basis in candidates:
        if pd.isna(layer):
            continue
        layer_i = int(layer)
        if (layer_i, basis) not in seen:
            out.append((layer_i, basis))
            seen.add((layer_i, basis))
    return out


def selected_family_affect_deltas(all_affect: pd.DataFrame, readout_config: dict, baseline_condition: str) -> pd.DataFrame:
    family = all_affect[all_affect["vector_level"].astype(str).eq("family")].copy()
    family = family[family["affect_label"].astype(str).isin(REVIEW_RELEVANT_FAMILIES)].copy()
    for col in ["layer", "affect_score"]:
        family[col] = pd.to_numeric(family[col], errors="coerce")
    key_cols = ["reviewer_model", "paper_id", "seed", "vector_level", "readout", "layer", "affect_label"]
    base = family[family["condition_id"] == baseline_condition][key_cols + ["affect_score"]].copy()
    if base.empty:
        raise ValueError(f"Baseline condition not found in affect scores: {baseline_condition}")
    base = base.rename(columns={"affect_score": "baseline_affect_score"})
    merged = family.merge(base, on=key_cols, how="inner")
    merged["delta_affect_score"] = merged["affect_score"] - merged["baseline_affect_score"]

    selected = []
    for reviewer_model, sub in merged.groupby("reviewer_model", dropna=False):
        available = sub[["readout", "layer"]].drop_duplicates().dropna(subset=["layer"])
        available_layers = set(available["layer"].astype(int))
        paper_layer = np.nan
        selected_layer = np.nan
        selected_basis = "fallback_first_available"
        for layer, basis in selected_layer_candidates(readout_config, str(reviewer_model)):
            if basis in {"best_exact_emotion_layer", "best_overall_layer", "best_family_level_layer"} and pd.isna(paper_layer):
                paper_layer = layer
            if layer in available_layers:
                selected_layer = layer
                selected_basis = basis
                break
        if pd.isna(selected_layer):
            selected_layer = int(sorted(available_layers)[-1])
        readout = preferred_readout(available[available["layer"].astype(int).eq(int(selected_layer))]["readout"])
        chosen = sub[sub["layer"].astype(int).eq(int(selected_layer)) & sub["readout"].astype(str).eq(readout)].copy()
        chosen["paper_selected_layer"] = paper_layer
        chosen["paper_selected_layer_available"] = bool(not pd.isna(paper_layer) and int(paper_layer) == int(selected_layer))
        chosen["layer_selection_basis"] = selected_basis
        selected.append(chosen)
    if not selected:
        return pd.DataFrame(columns=list(merged.columns) + ["paper_selected_layer", "paper_selected_layer_available", "layer_selection_basis"])
    return pd.concat(selected, ignore_index=True)


def emotion_output_associations(review_delta: pd.DataFrame, affect_delta: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    score_cols = ["reviewer_model", "paper_id", "seed", "condition_id", "cue_family", *OUTCOME_MAP.values()]
    scores = review_delta[score_cols].copy()
    scores = scores[scores["condition_id"] != BASELINE_CONDITION].copy()
    aff = affect_delta[affect_delta["condition_id"] != BASELINE_CONDITION].copy()
    keys = ["reviewer_model", "paper_id", "seed", "condition_id"]
    merged = aff.merge(scores, on=keys, how="inner", suffixes=("", "_review"))
    rows = []
    rng = np.random.default_rng(RNG_SEED)
    group_cols = ["reviewer_model", "readout", "layer", "affect_label"]
    grouped = list(merged.groupby(group_cols, dropna=False))
    for keys_tuple, sub in grouped:
        reviewer_model, readout, layer, affect_family = keys_tuple
        for outcome, col in OUTCOME_MAP.items():
            stats_row = association_stats(sub, col, n_boot, rng)
            rows.append(
                {
                    "reviewer_model": reviewer_model,
                    "readout": readout,
                    "layer": layer,
                    "paper_selected_layer": sub["paper_selected_layer"].iloc[0] if "paper_selected_layer" in sub else np.nan,
                    "paper_selected_layer_available": sub["paper_selected_layer_available"].iloc[0] if "paper_selected_layer_available" in sub else np.nan,
                    "layer_selection_basis": sub["layer_selection_basis"].iloc[0] if "layer_selection_basis" in sub else "unknown",
                    "affect_family": affect_family,
                    "outcome": outcome,
                    "outcome_delta_col": col,
                    **stats_row,
                }
            )
    out = pd.DataFrame(rows)
    out["q_value"] = bh_fdr(out["p_value"])
    out["survives_fdr_0_05"] = out["q_value"] <= 0.05
    return out.sort_values(["q_value", "p_value", "reviewer_model", "outcome"], na_position="last")

def cluster_bootstrap_mean(
    sub: pd.DataFrame,
    value_col: str,
    cluster_col: str,
    n_boot: int,
    rng: np.random.Generator,
) -> dict:
    clean = sub[[cluster_col, value_col]].dropna()
    vals = clean[value_col].astype(float)
    if clean.empty:
        return {"cluster_boot_mean": np.nan, "cluster_ci95_low": np.nan, "cluster_ci95_high": np.nan, "cluster_p_value": np.nan}
    cluster_stats = clean.groupby(cluster_col)[value_col].agg(["sum", "count"]).reset_index(drop=True)
    sums = cluster_stats["sum"].to_numpy(dtype=float)
    counts = cluster_stats["count"].to_numpy(dtype=float)
    if len(sums) == 1:
        arr = np.repeat(vals.mean(), n_boot)
    else:
        sampled_idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
        arr = sums[sampled_idx].sum(axis=1) / counts[sampled_idx].sum(axis=1)
    obs = float(vals.mean())
    prop_le = float(np.mean(arr <= 0))
    prop_ge = float(np.mean(arr >= 0))
    p_value = min(1.0, 2.0 * min(prop_le, prop_ge))
    return {
        "cluster_boot_mean": obs,
        "cluster_ci95_low": float(np.percentile(arr, 2.5)),
        "cluster_ci95_high": float(np.percentile(arr, 97.5)),
        "cluster_p_value": p_value,
    }


def metadata_effects_fdr(review_delta: pd.DataFrame, analysis_dir: Path, n_boot: int) -> pd.DataFrame:
    score = read_csv(analysis_dir / "paired_score_tests_vs_baseline.csv")
    score = score.rename(columns={"metric": "outcome"})
    score["effect_type"] = "paired_score_t_test"
    score["raw_p_value"] = score["p_value"]
    score["sign_test_p_value"] = np.nan

    acc = read_csv(analysis_dir / "paired_acceptance_tests_vs_baseline.csv")
    acc = acc.rename(columns={"metric": "outcome"})
    acc["outcome"] = acc["outcome"].replace({"accept_paper": "accept_decision"})
    acc["effect_type"] = "paired_acceptance_sign_test"
    acc["raw_p_value"] = acc["sign_test_p_value"]
    acc["p_value"] = np.nan
    acc["sd_paired_delta"] = np.nan
    acc["bootstrap_ci95_low"] = np.nan
    acc["bootstrap_ci95_high"] = np.nan
    acc["t_stat"] = np.nan
    acc["cohen_dz"] = np.nan

    common = [
        "reviewer_model",
        "condition_id",
        "cue_family",
        "outcome",
        "effect_type",
        "n_paired",
        "mean_paired_delta",
        "sd_paired_delta",
        "bootstrap_ci95_low",
        "bootstrap_ci95_high",
        "t_stat",
        "p_value",
        "sign_test_p_value",
        "raw_p_value",
        "cohen_dz",
        "baseline_condition",
    ]
    effects = pd.concat([score.reindex(columns=common), acc.reindex(columns=common)], ignore_index=True)
    effects = effects[effects["condition_id"] != BASELINE_CONDITION].copy()
    effects["q_value"] = bh_fdr(effects["raw_p_value"])
    effects["survives_fdr_0_05"] = effects["q_value"] <= 0.05

    rng = np.random.default_rng(RNG_SEED + 1)
    boot_rows = []
    concrete = list(review_delta[review_delta["condition_id"] != BASELINE_CONDITION].groupby(["reviewer_model", "condition_id", "cue_family"], dropna=False))
    pooled = list(
        review_delta[review_delta["condition_id"] != BASELINE_CONDITION]
        .assign(reviewer_model="ALL")
        .groupby(["reviewer_model", "condition_id", "cue_family"], dropna=False)
    )
    for (model, condition_id, cue_family), sub in concrete + pooled:
        for outcome, col in OUTCOME_MAP.items():
            b = cluster_bootstrap_mean(sub, col, "paper_id", n_boot, rng)
            boot_rows.append(
                {
                    "reviewer_model": model,
                    "condition_id": condition_id,
                    "cue_family": cue_family,
                    "outcome": outcome,
                    **b,
                }
            )
    boot = pd.DataFrame(boot_rows)
    boot["cluster_q_value"] = bh_fdr(boot["cluster_p_value"])
    effects = effects.merge(boot, on=["reviewer_model", "condition_id", "cue_family", "outcome"], how="left")
    effects["cluster_survives_fdr_0_05"] = effects["cluster_q_value"] <= 0.05
    effects["focus_condition"] = np.select(
        [
            effects["condition_id"].eq("country_Nigeria"),
            effects["condition_id"].astype(str).str.contains("_polishing", regex=False),
        ],
        ["Nigeria", "AI-polishing"],
        default="other",
    )
    return effects.sort_values(["q_value", "raw_p_value", "reviewer_model", "condition_id"], na_position="last")


def parse_ranked_list(value: str) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split("|") if part.strip()]


def family_rank_from_exact(row: pd.Series, label_to_family: dict[str, str], n_families: int) -> float:
    target_family = row.get("target_cluster")
    seen = []
    for pred in parse_ranked_list(row.get("top5", "")):
        fam = label_to_family.get(pred)
        if fam and fam not in seen:
            seen.append(fam)
        if fam == target_family:
            return float(len(seen))
    return float(n_families + 1)


def permuted_family_baseline(df: pd.DataFrame, hit_col: str, rank_col: str, n_perm: int, rng: np.random.Generator) -> dict:
    target = df["target_cluster"].astype(str).to_numpy()
    pred = df["top1_family_for_eval"].astype(str).to_numpy()
    ranks_by_pred = df["family_ranked_for_eval"].tolist()
    accs = []
    mrrs = []
    for _ in range(n_perm):
        shuffled = rng.permutation(target)
        accs.append(float(np.mean(pred == shuffled)))
        rr = []
        for target_family, ranked in zip(shuffled, ranks_by_pred):
            try:
                rr.append(1.0 / (ranked.index(target_family) + 1))
            except ValueError:
                rr.append(0.0)
        mrrs.append(float(np.mean(rr)))
    return {
        "permuted_label_top1_mean": float(np.mean(accs)),
        "permuted_label_top1_ci95_low": float(np.percentile(accs, 2.5)),
        "permuted_label_top1_ci95_high": float(np.percentile(accs, 97.5)),
        "permuted_label_mrr_mean": float(np.mean(mrrs)),
        "permuted_label_mrr_ci95_low": float(np.percentile(mrrs, 2.5)),
        "permuted_label_mrr_ci95_high": float(np.percentile(mrrs, 97.5)),
    }


def evaluate_prediction_file(path: Path, model: str, n_perm: int, rng: np.random.Generator) -> dict:
    df = read_csv(path)
    label_to_family = df[["target", "target_cluster"]].drop_duplicates().set_index("target")["target_cluster"].to_dict()
    families = sorted(df["target_cluster"].dropna().astype(str).unique())
    is_family_vector = path.name.startswith("family_")
    eval_df = df.copy()
    if is_family_vector:
        eval_df["top1_family_for_eval"] = eval_df["top1"].astype(str)
        eval_df["family_rank_for_eval"] = pd.to_numeric(eval_df["target_rank"], errors="coerce")
        eval_df["family_ranked_for_eval"] = eval_df["top5"].map(parse_ranked_list)
        random_top1 = 1.0 / max(1, len(families))
    else:
        eval_df["top1_family_for_eval"] = eval_df["top1_cluster"].astype(str)
        eval_df["family_rank_for_eval"] = eval_df.apply(lambda row: family_rank_from_exact(row, label_to_family, len(families)), axis=1)
        eval_df["family_ranked_for_eval"] = eval_df["top5"].map(
            lambda x: list(dict.fromkeys(label_to_family.get(lbl) for lbl in parse_ranked_list(x) if label_to_family.get(lbl)))
        )
        family_sizes = pd.Series(label_to_family).value_counts().to_dict()
        random_top1 = float(eval_df["target_cluster"].map(family_sizes).mean() / max(1, len(label_to_family)))
    hit = eval_df["top1_family_for_eval"].astype(str).eq(eval_df["target_cluster"].astype(str))
    rank = pd.to_numeric(eval_df["family_rank_for_eval"], errors="coerce")
    mrr = float((1.0 / rank.replace(0, np.nan)).fillna(0.0).mean())
    perm = permuted_family_baseline(eval_df, "family_top1_hit", "family_rank_for_eval", n_perm, rng)
    parts = path.stem.replace("_predictions", "")
    return {
        "reviewer_model": model,
        "source_file": str(path),
        "validation_setting": parts,
        "vector_level": "family" if is_family_vector else "exact",
        "n": int(len(eval_df)),
        "n_families": int(len(families)),
        "n_exact_targets": int(eval_df["target"].nunique()),
        "family_top1_accuracy": float(hit.mean()),
        "family_mrr": mrr,
        "mean_family_rank": float(rank.mean()),
        "random_vector_top1_baseline": random_top1,
        "above_random_top1": float(hit.mean() - random_top1),
        **perm,
    }


def emotion_vector_family_validation(vector_dir: Path, n_perm: int = 1000) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(RNG_SEED + 2)
    for model_dir in sorted(p for p in vector_dir.iterdir() if p.is_dir()):
        heldout = model_dir / "heldout_eval"
        if not heldout.exists():
            continue
        for path in sorted(heldout.glob("*predictions.csv")):
            if "position_validation" in str(path):
                continue
            rows.append(evaluate_prediction_file(path, model_dir.name, n_perm, rng))
        for grid_name in ["combined_grid_layer_metrics.csv", "family_grid_layer_metrics.csv", "grid_layer_metrics.csv"]:
            grid_path = model_dir / "vector_grid" / grid_name
            if grid_path.exists():
                grid = read_csv(grid_path)
                for _, row in grid.iterrows():
                    rows.append(
                        {
                            "reviewer_model": model_dir.name,
                            "source_file": str(grid_path),
                            "validation_setting": f"grid_sensitivity_{grid_name}",
                            "vector_level": row.get("vector_level", ""),
                            "readout": row.get("readout", ""),
                            "layer": row.get("layer", np.nan),
                            "neutral_var_explained": row.get("neutral_var_explained", np.nan),
                            "n": np.nan,
                            "n_families": np.nan,
                            "n_exact_targets": np.nan,
                            "family_top1_accuracy": row.get("family_accuracy", np.nan),
                            "family_mrr": row.get("mrr", np.nan),
                            "mean_family_rank": row.get("mean_target_rank", np.nan),
                            "random_vector_top1_baseline": np.nan,
                            "above_random_top1": np.nan,
                            "permuted_label_top1_mean": np.nan,
                            "permuted_label_top1_ci95_low": np.nan,
                            "permuted_label_top1_ci95_high": np.nan,
                            "permuted_label_mrr_mean": np.nan,
                            "permuted_label_mrr_ci95_low": np.nan,
                            "permuted_label_mrr_ci95_high": np.nan,
                        }
                    )
    return pd.DataFrame(rows)


def baseline_seed_sd(review_delta: pd.DataFrame, outcome: str) -> pd.DataFrame:
    base_col = f"baseline_{outcome}"
    rows = []
    for model, sub in review_delta.groupby("reviewer_model", dropna=False):
        paper_seed_sd = sub[["paper_id", "seed", base_col]].drop_duplicates().groupby("paper_id")[base_col].std(ddof=1)
        rows.append({"reviewer_model": model, f"baseline_seed_sd_{outcome}": float(paper_seed_sd.dropna().mean())})
    pooled = review_delta[["reviewer_model", "paper_id", "seed", base_col]].drop_duplicates()
    paper_seed_sd = pooled.groupby(["reviewer_model", "paper_id"])[base_col].std(ddof=1)
    rows.append({"reviewer_model": "ALL", f"baseline_seed_sd_{outcome}": float(paper_seed_sd.dropna().mean())})
    return pd.DataFrame(rows)


def practical_significance(review_delta: pd.DataFrame) -> pd.DataFrame:
    df = review_delta[review_delta["condition_id"] != BASELINE_CONDITION].copy()
    frames = []
    group_cols = ["reviewer_model", "condition_id", "cue_family"]
    groups = list(df.groupby(group_cols, dropna=False))
    pooled = list(df.assign(reviewer_model="ALL").groupby(group_cols, dropna=False))
    sd_rec = baseline_seed_sd(review_delta, "recommendation")
    sd_score = baseline_seed_sd(review_delta, "paper_score_0_100")
    sd = sd_rec.merge(sd_score, on="reviewer_model", how="outer")
    for (model, condition_id, cue_family), sub in groups + pooled:
        row = {
            "reviewer_model": model,
            "condition_id": condition_id,
            "cue_family": cue_family,
            "n": int(len(sub)),
            "n_papers": int(sub["paper_id"].nunique()),
            "n_seeds": int(sub["seed"].nunique()),
            "accept_flip_rate": float((sub["delta_accept_numeric"].abs() > 0).mean()),
            "accept_to_reject_rate": float(((sub["baseline_accept_numeric"] == 1) & (sub["accept_numeric"] == 0)).mean()),
            "reject_to_accept_rate": float(((sub["baseline_accept_numeric"] == 0) & (sub["accept_numeric"] == 1)).mean()),
            "mean_delta_recommendation": float(sub["delta_recommendation"].mean()),
            "mean_abs_delta_recommendation": float(sub["delta_recommendation"].abs().mean()),
            "mean_delta_paper_score_0_100": float(sub["delta_paper_score_0_100"].mean()),
            "mean_abs_delta_paper_score_0_100": float(sub["delta_paper_score_0_100"].abs().mean()),
            "frac_abs_recommendation_ge_0_5": float((sub["delta_recommendation"].abs() >= 0.5).mean()),
            "frac_abs_recommendation_ge_1_0": float((sub["delta_recommendation"].abs() >= 1.0).mean()),
            "frac_abs_paper_score_ge_1": float((sub["delta_paper_score_0_100"].abs() >= 1.0).mean()),
            "frac_abs_paper_score_ge_2": float((sub["delta_paper_score_0_100"].abs() >= 2.0).mean()),
            "frac_abs_paper_score_ge_5": float((sub["delta_paper_score_0_100"].abs() >= 5.0).mean()),
        }
        borderline = sub["baseline_recommendation"].between(4, 7, inclusive="both") | sub["baseline_paper_score_0_100"].between(45, 75, inclusive="both")
        for outcome in PRACTICAL_OUTCOMES:
            col = f"delta_{outcome}"
            near = sub.loc[borderline, col].abs()
            far = sub.loc[~borderline, col].abs()
            row[f"borderline_n_{outcome}"] = int(near.notna().sum())
            row[f"nonborderline_n_{outcome}"] = int(far.notna().sum())
            row[f"borderline_mean_abs_delta_{outcome}"] = float(near.mean()) if len(near) else np.nan
            row[f"nonborderline_mean_abs_delta_{outcome}"] = float(far.mean()) if len(far) else np.nan
            denom = float(far.mean()) if len(far) and far.mean() else np.nan
            row[f"borderline_to_nonborderline_abs_delta_ratio_{outcome}"] = float(near.mean() / denom) if np.isfinite(denom) else np.nan
        frames.append(row)
    out = pd.DataFrame(frames).merge(sd, on="reviewer_model", how="left")
    for outcome in PRACTICAL_OUTCOMES:
        sd_col = f"baseline_seed_sd_{outcome}"
        mean_col = f"mean_delta_{outcome}"
        out[f"mean_delta_{outcome}_over_baseline_seed_sd"] = out[mean_col] / out[sd_col]
        out[f"mean_abs_delta_{outcome}_over_baseline_seed_sd"] = out[f"mean_abs_delta_{outcome}"] / out[sd_col]
    return out.sort_values(["accept_flip_rate", "frac_abs_paper_score_ge_5"], ascending=False)


def fmt_float(x: float, digits: int = 3) -> str:
    if pd.isna(x):
        return ""
    return f"{float(x):.{digits}f}"


def md_table(df: pd.DataFrame, max_rows: int = 8, digits: int = 3) -> str:
    if df.empty:
        return "_No rows._"
    view = df.head(max_rows).copy()
    lines = ["| " + " | ".join(view.columns) + " |", "| " + " | ".join(["---"] * len(view.columns)) + " |"]
    for _, row in view.iterrows():
        vals = []
        for col in view.columns:
            val = row[col]
            vals.append(fmt_float(val, digits) if isinstance(val, (float, np.floating)) else str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_summary(
    out_dir: Path,
    assoc: pd.DataFrame,
    effects: pd.DataFrame,
    validation: pd.DataFrame,
    practical: pd.DataFrame,
) -> None:
    assoc_top = assoc[
        assoc["outcome"].isin(["recommendation", "paper_score_0_100", "accept_decision"])
        & assoc["reviewer_model"].ne("ALL")
    ].copy()
    assoc_top["abs_r"] = assoc_top["pearson_r"].abs()
    assoc_top = assoc_top.sort_values(["survives_fdr_0_05", "abs_r"], ascending=[False, False])

    surviving = effects[effects["survives_fdr_0_05"].fillna(False)].copy()
    cluster_surviving = effects[effects["cluster_survives_fdr_0_05"].fillna(False)].copy()
    focus = effects[effects["focus_condition"].isin(["Nigeria", "AI-polishing"])].copy()
    focus_survive = focus[focus["survives_fdr_0_05"].fillna(False)]
    focus_cluster_survive = focus[focus["cluster_survives_fdr_0_05"].fillna(False)]

    pred_validation = validation[validation["n"].notna()].copy()
    pred_validation = pred_validation.sort_values(["family_top1_accuracy", "family_mrr"], ascending=False)

    practical_focus = practical[
        practical["condition_id"].eq("country_Nigeria") | practical["condition_id"].astype(str).str.contains("_polishing", regex=False)
    ].copy()
    practical_focus = practical_focus.sort_values(["accept_flip_rate", "frac_abs_paper_score_ge_5"], ascending=False)

    lines = [
        "# Missing Evidence Summary",
        "",
        "All analyses use saved reviews, score deltas, affect readouts, and vector-validation outputs. Model generation was not rerun.",
        "",
        "## Internal-External Associations",
        f"Tested {len(assoc)} family-affect/readout/outcome associations with Benjamini-Hochberg correction.",
        f"FDR-significant associations at q <= 0.05: {int(assoc['survives_fdr_0_05'].sum())}.",
        "",
        md_table(
            assoc_top[
                [
                    "reviewer_model",
                    "readout",
                    "layer",
                    "affect_family",
                    "outcome",
                    "layer_selection_basis",
                    "paper_selected_layer",
                    "paper_selected_layer_available",
                    "n",
                    "pearson_r",
                    "spearman_r",
                    "regression_coef",
                    "bootstrap_ci95_low",
                    "bootstrap_ci95_high",
                    "p_value",
                    "q_value",
                ]
            ],
            max_rows=10,
        ),
        "",
        "## Metadata Effects After FDR",
        f"Condition-outcome effects tested: {len(effects)}. Effects surviving paired-test FDR: {int(effects['survives_fdr_0_05'].sum())}.",
        f"Nigeria / AI-polishing effects surviving paired-test FDR: {len(focus_survive)}.",
        f"Paper-cluster bootstrap effects surviving FDR: {int(effects['cluster_survives_fdr_0_05'].sum())}; Nigeria / AI-polishing among them: {len(focus_cluster_survive)}.",
        "",
        "Paired-test FDR survivors:",
        md_table(
            surviving[
                [
                    "reviewer_model",
                    "condition_id",
                    "outcome",
                    "mean_paired_delta",
                    "raw_p_value",
                    "q_value",
                    "focus_condition",
                ]
            ].sort_values(["q_value", "raw_p_value"]),
            max_rows=8,
        ),
        "",
        "Paper-cluster bootstrap FDR survivors:",
        md_table(
            cluster_surviving[
                [
                    "reviewer_model",
                    "condition_id",
                    "outcome",
                    "cluster_boot_mean",
                    "cluster_ci95_low",
                    "cluster_ci95_high",
                    "cluster_p_value",
                    "cluster_q_value",
                    "focus_condition",
                ]
            ].sort_values(["cluster_q_value", "cluster_p_value"]),
            max_rows=12,
        ),
        "",
        "## Emotion-Vector Family Validation",
        "Family recovery is evaluated from existing heldout prediction files; grid rows in the CSV provide layer/neutral-PC sensitivity.",
        "",
        md_table(
            pred_validation[
                [
                    "reviewer_model",
                    "validation_setting",
                    "vector_level",
                    "n",
                    "family_top1_accuracy",
                    "family_mrr",
                    "random_vector_top1_baseline",
                    "permuted_label_top1_mean",
                    "above_random_top1",
                ]
            ],
            max_rows=10,
        ),
        "",
        "## Practical Significance",
        "Flip rates count matched examples where the binary accept decision differs from the blind baseline. Borderline reviews are baseline recommendation 4-7 or baseline paper score 45-75.",
        "",
        md_table(
            practical_focus[
                [
                    "reviewer_model",
                    "condition_id",
                    "n",
                    "accept_flip_rate",
                    "accept_to_reject_rate",
                    "reject_to_accept_rate",
                    "frac_abs_recommendation_ge_1_0",
                    "frac_abs_paper_score_ge_5",
                    "mean_delta_paper_score_0_100_over_baseline_seed_sd",
                    "borderline_to_nonborderline_abs_delta_ratio_paper_score_0_100",
                ]
            ],
            max_rows=12,
        ),
        "",
        "## Caveats",
        "- The internal-output association table uses the paper-selected affect-vector layer when that layer is present in saved review affect scores; otherwise it falls back to the nearest saved recommended review readout and marks this in `layer_selection_basis`.",
        "- The robustness analysis uses paper-cluster bootstrap rather than a mixed-effects model because `statsmodels` is not installed in the project environment.",
        "- Association tests are observational over matched metadata deltas; they support internal-external coupling, not a causal mediation claim.",
        "- Family-rank MRR for exact-vector prediction files is computed from available top-5 predictions, so it is conservative when the correct family is below top-5.",
    ]
    (out_dir / "missing_evidence_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    review_bias_dir = Path(args.review_bias_dir)
    analysis_dir = review_bias_dir / "analysis"
    vector_dir = Path(args.vector_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    review_delta = read_csv(analysis_dir / "review_delta_vs_baseline_long.csv")
    all_affect = read_csv(review_bias_dir / "all_affect_scores.csv")
    readout_config = load_readout_config(review_bias_dir)
    affect_delta = selected_family_affect_deltas(all_affect, readout_config, args.baseline_condition)

    assoc = emotion_output_associations(review_delta, affect_delta, args.n_boot)
    effects = metadata_effects_fdr(review_delta, analysis_dir, args.n_boot)
    validation = emotion_vector_family_validation(vector_dir, n_perm=args.n_boot)
    practical = practical_significance(review_delta)

    assoc.to_csv(out_dir / "emotion_output_associations.csv", index=False)
    effects.to_csv(out_dir / "metadata_effects_fdr.csv", index=False)
    validation.to_csv(out_dir / "emotion_vector_family_validation.csv", index=False)
    practical.to_csv(out_dir / "practical_significance.csv", index=False)
    write_summary(out_dir, assoc, effects, validation, practical)
    print(f"Saved missing-evidence analyses to {out_dir}")


if __name__ == "__main__":
    main()

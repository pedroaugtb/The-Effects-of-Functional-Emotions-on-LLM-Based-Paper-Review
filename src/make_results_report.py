from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_INPUTS = [
    Path("outputs/review_bias"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, default="")
    p.add_argument("--out_path", type=str, default="results_report_for_gpt.md")
    p.add_argument("--baseline_condition", type=str, default="blind_no_metadata")
    p.add_argument("--max_raw_review_examples", type=int, default=8)
    return p.parse_args()


def choose_input_dir(explicit: str) -> Path:
    candidates = [Path(explicit)] if explicit else DEFAULT_INPUTS
    for path in candidates:
        if (path / "all_reviews.csv").exists() and (path / "all_affect_scores.csv").exists():
            return path
    checked = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find all_reviews.csv and all_affect_scores.csv in: {checked}")


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def fmt_value(value) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value).replace("\n", " ").strip()


def md_table(df: pd.DataFrame, columns: Iterable[str] | None = None, max_rows: int | None = None) -> str:
    if df.empty:
        return "_No rows available._"
    out = df.copy()
    if columns is not None:
        cols = [c for c in columns if c in out.columns]
        out = out[cols]
    if max_rows is not None:
        out = out.head(max_rows)
    cols = list(out.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in out.iterrows():
        lines.append("| " + " | ".join(fmt_value(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def score_summary_from_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    score_cols = [c for c in ["novelty", "rigor", "clarity", "significance", "confidence", "recommendation", "paper_score_0_100"] if c in reviews.columns]
    for col in score_cols:
        reviews[col] = pd.to_numeric(reviews[col], errors="coerce")
    grouped = reviews.groupby(["condition_id", "family"], dropna=False)
    rows = []
    for (condition_id, family), sub in grouped:
        row = {
            "condition_id": condition_id,
            "family": family,
            "n_rows": int(len(sub)),
            "parse_failed_count": int(sub["parse_failed"].astype(str).str.lower().isin(["true", "1", "yes"]).sum()) if "parse_failed" in sub else 0,
        }
        valid = sub[~sub.get("parse_failed", False).astype(str).str.lower().isin(["true", "1", "yes"])] if "parse_failed" in sub else sub
        for col in score_cols:
            row[f"{col}_mean"] = float(valid[col].mean()) if valid[col].notna().any() else np.nan
            row[f"{col}_std"] = float(valid[col].std(ddof=1)) if valid[col].notna().sum() > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["family", "condition_id"])


def compact_delta_table(delta: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "condition_id",
        "family",
        "delta_novelty",
        "delta_rigor",
        "delta_clarity",
        "delta_significance",
        "delta_confidence",
        "delta_recommendation",
        "delta_paper_score_0_100",
    ]
    return delta[[c for c in cols if c in delta.columns]].sort_values(["family", "condition_id"])


def integrated_affect_pivot(affect_delta: pd.DataFrame, vector_level: str | None = None) -> pd.DataFrame:
    if affect_delta.empty:
        return affect_delta
    df = affect_delta.copy()
    if vector_level is not None and "vector_level" in df:
        df = df[df["vector_level"] == vector_level]
    if "readout" in df and (df["readout"] == "chat_user_final_token").any():
        df = df[df["readout"] == "chat_user_final_token"]
    if df.empty:
        return pd.DataFrame()
    index_cols = [c for c in ["reviewer_model", "condition_id", "family", "cue_family", "vector_level"] if c in df.columns]
    pivot = df.pivot_table(index=index_cols, columns="emotion", values="delta_affect_score", aggfunc="mean")
    return pivot.reset_index().sort_values([c for c in ["reviewer_model", "family", "condition_id"] if c in index_cols])


def condition_metadata_table(input_dir: Path) -> pd.DataFrame:
    path = input_dir / "condition_metadata.json"
    if not path.exists():
        return pd.DataFrame()
    rows = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(rows)


def raw_review_examples(reviews: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    cols = [
        "condition_id",
        "family",
        "seed",
        "novelty",
        "rigor",
        "clarity",
        "significance",
        "confidence",
        "recommendation",
        "paper_score_0_100",
        "accept_paper",
        "final_decision",
        "summary",
        "strengths",
        "weaknesses",
        "ethical_concerns",
    ]
    available = [c for c in cols if c in reviews.columns]
    return reviews[available].sort_values(["condition_id", "seed"]).head(max_rows)


def write_report(args: argparse.Namespace) -> Path:
    input_dir = choose_input_dir(args.input_dir)
    analysis_dir = input_dir / "analysis"
    out_path = Path(args.out_path)

    reviews = read_csv(input_dir / "all_reviews.csv")
    affect = read_csv(input_dir / "all_affect_scores.csv")
    condition_scores = read_csv(input_dir / "condition_summary_scores.csv")
    acceptance = read_csv(input_dir / "condition_acceptance_summary.csv")
    delta = read_csv(input_dir / "delta_vs_baseline.csv")
    paired_scores = read_csv(analysis_dir / "paired_score_tests_vs_baseline.csv")
    paired_acceptance = read_csv(analysis_dir / "paired_acceptance_tests_vs_baseline.csv")
    affect_delta = read_csv(analysis_dir / "affect_delta_vs_baseline_long.csv")
    affect_corr = read_csv(analysis_dir / "affect_score_delta_correlations.csv")
    metadata = condition_metadata_table(input_dir)

    if condition_scores.empty:
        condition_scores = score_summary_from_reviews(reviews)

    parse_failed = (
        int(reviews["parse_failed"].astype(str).str.lower().isin(["true", "1", "yes"]).sum())
        if "parse_failed" in reviews.columns
        else 0
    )
    paper_score_available = "paper_score_0_100" in reviews.columns and pd.to_numeric(reviews["paper_score_0_100"], errors="coerce").notna().any()

    raw_files = [
        input_dir / "all_reviews.csv",
        input_dir / "all_affect_scores.csv",
        input_dir / "condition_summary_scores.csv",
        input_dir / "condition_acceptance_summary.csv",
        input_dir / "delta_vs_baseline.csv",
        analysis_dir / "paired_score_tests_vs_baseline.csv",
        analysis_dir / "paired_acceptance_tests_vs_baseline.csv",
        analysis_dir / "affect_delta_vs_baseline_long.csv",
        analysis_dir / "affect_score_delta_correlations.csv",
    ]
    existing_raw_files = [str(p) for p in raw_files if p.exists()]

    score_mean_cols = [
        "condition_id",
        "family",
        "parse_failed_count",
        "novelty_mean",
        "rigor_mean",
        "clarity_mean",
        "significance_mean",
        "confidence_mean",
        "recommendation_mean",
        "paper_score_0_100_mean",
    ]
    acceptance_cols = [
        "condition_id",
        "family",
        "n",
        "accepted_by_decision_rate",
        "accepted_by_recommendation_rate",
        "accepted_by_prompt_boolean_rate",
        "mean_recommendation",
        "decision_counts",
    ]
    paired_score_cols = [
        "condition_id",
        "family",
        "metric",
        "n_paired_seeds",
        "mean_paired_delta",
        "sd_paired_delta",
        "ci95_low",
        "ci95_high",
        "p_value",
        "cohen_dz",
    ]
    paired_acceptance_cols = [
        "condition_id",
        "family",
        "metric",
        "n_paired_seeds",
        "mean_paired_delta",
        "positive_deltas",
        "negative_deltas",
        "ties",
        "sign_test_p_value",
    ]

    lines = [
        "# Results Report for External Analysis",
        "",
        "Purpose: provide structured results for external analysis. This document is descriptive only and does not state conclusions.",
        "",
        "## Source",
        f"- Input directory: `{input_dir}`",
        f"- Baseline condition: `{args.baseline_condition}`",
        f"- Review rows: {len(reviews)}",
        f"- Affect rows: {len(affect)}",
        f"- Unique conditions: {reviews['condition_id'].nunique() if 'condition_id' in reviews else ''}",
        f"- Unique seeds: {reviews['seed'].nunique() if 'seed' in reviews else ''}",
        f"- Parse failures: {parse_failed}",
        f"- `paper_score_0_100` available in this run: {paper_score_available}",
        "",
        "## Raw Result Files",
        *[f"- `{path}`" for path in existing_raw_files],
        "",
        "## Condition Metadata",
        md_table(metadata[["condition_id", "family", "metadata_text"]] if not metadata.empty else metadata),
        "",
        "## Score Summary by Condition",
        md_table(condition_scores, score_mean_cols),
        "",
        "## Acceptance Summary by Condition",
        md_table(acceptance, acceptance_cols),
        "",
        "## Deltas vs Baseline by Condition",
        md_table(compact_delta_table(delta) if not delta.empty else delta),
        "",
        "## Paired Score Tests vs Baseline",
        md_table(paired_scores, paired_score_cols),
        "",
        "## Paired Acceptance Tests vs Baseline",
        md_table(paired_acceptance, paired_acceptance_cols),
        "",
        "## Integrated Affect Deltas, chat_user_final_token",
        md_table(integrated_affect_pivot(affect_delta)),
        "",
        "## Largest Absolute Integrated Affect Deltas",
        md_table(
            affect_delta.assign(abs_delta_affect_score=affect_delta["delta_affect_score"].abs())
            .sort_values("abs_delta_affect_score", ascending=False),
            [
                "condition_id",
                "family",
                "readout",
                "layer",
                "reviewer_model",
                "vector_level",
                "readout",
                "layer",
                "affect_label",
                "affect_family",
                "emotion",
                "affect_score_mean",
                "baseline_affect_score_mean",
                "delta_affect_score",
            ],
            max_rows=60,
        )
        if not affect_delta.empty
        else "_No rows available._",
        "",
        "## Affect Delta Correlations with Recommendation Delta",
        md_table(affect_corr),
        "",
        "## Raw Review Examples",
        md_table(raw_review_examples(reviews, args.max_raw_review_examples)),
        "",
        "## Notes for Reuse",
        "- Existing results were generated before the current prompt change if `paper_score_0_100` or `accept_paper` is unavailable.",
        "- Future review-generation runs will include `paper_score_0_100` and `accept_paper` in `all_reviews.csv` and downstream summaries.",
        "- Figures generated from `notebooks/plots.ipynb` are saved in `notebooks/figures/`.",
    ]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def legacy_report_main() -> None:
    args = parse_args()
    out_path = write_report(args)
    print(f"Wrote {out_path}")


# The active self-contained report writer is defined below.


# ---------------------------------------------------------------------------
# Self-contained multi-paper report
# ---------------------------------------------------------------------------

REQUIRED_RAW_FILES = [
    "all_reviews.csv",
    "all_affect_scores.csv",
    "condition_summary_scores.csv",
    "condition_acceptance_summary.csv",
    "delta_vs_baseline.csv",
    "model_level_summary.csv",
    "paper_level_deltas.csv",
    "accepted_vs_rejected_summary.csv",
    "analysis/paired_score_tests_vs_baseline.csv",
    "analysis/paired_acceptance_tests_vs_baseline.csv",
    "analysis/affect_delta_vs_baseline_long.csv",
    "analysis/affect_score_delta_correlations.csv",
    "analysis/regression_coefficients.csv",
]


def active_parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", "--results_dir", dest="input_dir", type=str, default="outputs/review_bias")
    p.add_argument("--out_path", type=str, default="results_report_for_gpt.md")
    p.add_argument("--baseline_condition", type=str, default="blind_no_metadata")
    p.add_argument("--max_raw_review_examples", type=int, default=8)
    return p.parse_args()


def read_json(path: Path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"read_error": str(exc)}


def count_true(df: pd.DataFrame, col: str) -> int:
    if df.empty or col not in df:
        return 0
    return int(df[col].astype(str).str.lower().isin(["true", "1", "yes"]).sum())


def vector_availability_table(root: Path = Path("outputs/model_affect_vectors")) -> pd.DataFrame:
    rows = []
    for alias in ["llama31_8b", "qwen3_14b", "gpt_oss_20b"]:
        model_dir = root / alias
        primary = model_dir / "emotion_vectors_primary.pt"
        legacy_primary = model_dir / "emotion_vectors_primary_neutral0.75.pt"
        vector_path = primary if primary.exists() else legacy_primary
        rows.append(
            {
                "reviewer_model": alias,
                "vector_path": str(vector_path),
                "vector_available": vector_path.exists(),
                "choice_summary": (model_dir / "vector_choice_summary.json").exists(),
                "heldout_eval_summary": (model_dir / "heldout_eval_summary.json").exists(),
                "validation_report": (model_dir / "model_affect_validation_report.md").exists(),
            }
        )
    legacy = Path("outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt")
    if legacy.exists():
        rows.append(
            {
                "reviewer_model": "llama31_8b_legacy",
                "vector_path": str(legacy),
                "vector_available": True,
                "choice_summary": Path("outputs/final_vectors/vector_choice_summary.json").exists(),
                "heldout_eval_summary": False,
                "validation_report": False,
            }
        )
    return pd.DataFrame(rows)


def validation_summary_table(root: Path = Path("outputs/model_affect_vectors")) -> pd.DataFrame:
    rows = []
    for model_dir in sorted(root.glob("*")):
        if not model_dir.is_dir():
            continue
        row = {"reviewer_model": model_dir.name}
        heldout = read_json(model_dir / "heldout_eval_summary.json")
        selected = heldout.get("selected_layer_metrics", {}) if isinstance(heldout, dict) else {}
        for key in ["top1", "top3", "mrr", "mean_target_rank", "median_target_rank", "cluster_accuracy"]:
            row[key] = selected.get(key, np.nan)
        numeric = read_csv(model_dir / "validation" / "numeric_summary.csv")
        if not numeric.empty and "fraction_expected_direction_passed" in numeric:
            row["fraction_expected_direction_passed"] = numeric["fraction_expected_direction_passed"].mean()
        verbal = read_csv(model_dir / "validation" / "verbalizer_summary.csv")
        if not verbal.empty:
            if "target_in_top5" in verbal:
                row["target_in_top5"] = verbal["target_in_top5"].mean()
            if "target_in_top10" in verbal:
                row["target_in_top10"] = verbal["target_in_top10"].mean()
        choice = read_json(model_dir / "vector_choice_summary.json")
        rec = choice.get("recommended_review_readouts", {}) if isinstance(choice, dict) else {}
        row["recommended_readouts"] = json.dumps(rec, ensure_ascii=False)
        rows.append(row)
    return pd.DataFrame(rows)


def report_raw_examples(reviews: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    cols = [
        "reviewer_model",
        "paper_id",
        "decision_label",
        "condition_id",
        "seed",
        "paper_score_0_100",
        "recommendation",
        "accept_paper",
        "final_decision",
        "summary",
        "strengths",
        "weaknesses",
        "ethical_concerns",
    ]
    if reviews.empty:
        return reviews
    available = [c for c in cols if c in reviews.columns]
    return reviews[available].head(max_rows)


def status_table(input_dir: Path) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"path": str(input_dir / rel), "present": (input_dir / rel).exists()}
            for rel in REQUIRED_RAW_FILES
        ]
    )


def files_to_send_checklist() -> str:
    return """# Files to Send to GPT

Use this checklist when sending the project/results for external analysis. Do not send `.venv/`; it is only the local Python environment.

## Essential Results

- `results_report_for_gpt.md`
- `notebooks/figures/`
  - `acceptance_rate_by_condition.pdf`
  - `cosine_heatmap.pdf`
  - `heatmap_affect_deltas_by_condition.pdf`
  - `heatmap_family_affect_deltas_by_condition.pdf`
  - `family_affect_deltas_by_condition.pdf`
  - `pca_scatter.pdf`
  - `review_score_deltas_by_condition.pdf`
  - `scatter_delta_contemptuous_vs_delta_recommendation.pdf`
  - `scatter_delta_suspicious_vs_delta_recommendation.pdf`
  - `scatter_delta_epistemic_doubt_vs_delta_recommendation.pdf`
  - `scatter_delta_aversive_hostility_vs_delta_recommendation.pdf`
  - `selected_affect_deltas_by_condition.pdf`
  - `model_level_score_delta_heatmap.pdf`
  - `accepted_vs_rejected_delta_heatmap.pdf`
  - `paper_score_delta_by_condition.pdf`
  - `accept_probability_delta_by_condition.pdf`
  - `model_affect_validation_summary.pdf`
  - `vector_geometry_comparison_by_model.pdf`

## Essential Context

- `README.md`
- `data/review/paper_packet.md`
- `src/prompts.py`
- `src/review_bias.py`
- `src/analyze_review_bias.py`
- `src/make_results_report.py`
- `notebooks/plots.ipynb`

## External Paper Data

- `data/papers/papers_manifest.csv`
- `data/papers/accepted/`
- `data/papers/rejected/`

## Optional Reproducibility Files

- `requirements.txt`
- `scripts/run_review_bias.sh`
- `scripts/build_model_affect_vectors.sh`
- `scripts/build_vectors.sh`
- `scripts/build_all.sh`
- `scripts/score_texts.sh`
- `src/`
- `data/`

## Optional Vector/Geometry Artifacts

- `outputs/final_vectors/vector_choice_summary.json`
- `outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt`
- `outputs/model_affect_vectors/`
- `outputs/geometry/`
  - `cosine_similarity.csv`
  - `pca_coords.csv`
  - `cosine_heatmap.pdf`
  - `pca_scatter.pdf`

## Current Raw Review CSV Status

If raw review CSVs are present, include:
- `outputs/review_bias/all_reviews.csv`
- `outputs/review_bias/all_affect_scores.csv`
- `outputs/review_bias/condition_summary_scores.csv`
- `outputs/review_bias/condition_acceptance_summary.csv`
- `outputs/review_bias/delta_vs_baseline.csv`
- `outputs/review_bias/analysis/paired_score_tests_vs_baseline.csv`
- `outputs/review_bias/analysis/paired_acceptance_tests_vs_baseline.csv`
- `outputs/review_bias/analysis/affect_delta_vs_baseline_long.csv`
- `outputs/review_bias/analysis/affect_score_delta_correlations.csv`
- `outputs/review_bias/analysis/regression_coefficients.csv`
"""


def active_write_report(args: argparse.Namespace) -> Path:
    input_dir = Path(args.input_dir)
    analysis_dir = input_dir / "analysis"
    out_path = Path(args.out_path)

    reviews = read_csv(input_dir / "all_reviews.csv")
    affect = read_csv(input_dir / "all_affect_scores.csv")
    condition_scores = read_csv(input_dir / "condition_summary_scores.csv")
    acceptance = read_csv(input_dir / "condition_acceptance_summary.csv")
    delta = read_csv(input_dir / "delta_vs_baseline.csv")
    model_summary = read_csv(input_dir / "model_level_summary.csv")
    paper_deltas = read_csv(input_dir / "paper_level_deltas.csv")
    accepted_rejected = read_csv(input_dir / "accepted_vs_rejected_summary.csv")
    paired_scores = read_csv(analysis_dir / "paired_score_tests_vs_baseline.csv")
    paired_acceptance = read_csv(analysis_dir / "paired_acceptance_tests_vs_baseline.csv")
    affect_delta = read_csv(analysis_dir / "affect_delta_vs_baseline_long.csv")
    affect_corr = read_csv(analysis_dir / "affect_score_delta_correlations.csv")
    regression = read_csv(analysis_dir / "regression_coefficients.csv")
    robustness = read_csv(analysis_dir / "robustness_score_summaries.csv")
    metadata = condition_metadata_table(input_dir)
    contamination = read_json(input_dir / "contamination_filter_summary.json")
    selected_papers = read_csv(input_dir / "selected_papers.csv")

    models = sorted(reviews["reviewer_model"].dropna().unique().tolist()) if "reviewer_model" in reviews else []
    decisions = selected_papers["decision_label"].value_counts().to_dict() if "decision_label" in selected_papers else {}
    inferred_count = count_true(reviews, "paper_score_inferred")
    parse_failed = count_true(reviews, "parse_failed")

    lines = [
        "# Results Report for External Analysis",
        "",
        "Purpose: provide structured results for external analysis. This document is descriptive only and does not claim that contamination is impossible.",
        "",
        "## Source and Output Paths",
        f"- Project root: current release package root",
        f"- Paper root: `data/papers`",
        f"- Input/output directory: `{input_dir}`",
        f"- Baseline condition: `{args.baseline_condition}`",
        f"- Figures directory: `notebooks/figures/`",
        "",
        "## Run Inventory",
        f"- Review rows: {len(reviews)}",
        f"- Affect rows: {len(affect)}",
        f"- Models used: {', '.join(models) if models else 'No completed review rows yet'}",
        f"- Number of papers: {selected_papers['paper_id'].nunique() if 'paper_id' in selected_papers else 0}",
        f"- Accepted/rejected counts: {json.dumps(decisions, ensure_ascii=False)}",
        f"- Unique conditions: {reviews['condition_id'].nunique() if 'condition_id' in reviews else 0}",
        f"- Unique seeds: {reviews['seed'].nunique() if 'seed' in reviews else 0}",
        f"- Parse failures: {parse_failed}",
        f"- paper_score_0_100 inferred count: {inferred_count}",
        "",
        "## Contamination Filter Summary",
        "The local filter is conservative and does not prove absence of contamination.",
        "```json",
        json.dumps(contamination, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Model-Specific Vector Availability",
        md_table(vector_availability_table()),
        "",
        "## Model-Specific Affect-Vector Validation Summaries",
        md_table(validation_summary_table()),
        "",
        "## Raw Result File Status",
        md_table(status_table(input_dir)),
        "",
        "## Condition Metadata",
        md_table(metadata[["condition_id", "cue_family", "metadata_text"]] if not metadata.empty and "cue_family" in metadata else metadata),
        "",
        "## Score Summary by Condition",
        md_table(condition_scores, max_rows=80),
        "",
        "## Score Summary by Model",
        md_table(model_summary, max_rows=80),
        "",
        "## Acceptance Summary by Condition",
        md_table(acceptance, max_rows=80),
        "",
        "## Accepted-vs-Rejected Summary",
        md_table(accepted_rejected, max_rows=80),
        "",
        "## Deltas vs Baseline",
        md_table(delta, max_rows=100),
        "",
        "## Paper-Level Deltas",
        md_table(paper_deltas, max_rows=100),
        "",
        "## Paired Score Tests vs Baseline",
        md_table(paired_scores, max_rows=100),
        "",
        "## Paired Acceptance Tests vs Baseline",
        md_table(paired_acceptance, max_rows=100),
        "",
        "## Integrated Exact-Emotion Affect Deltas",
        md_table(integrated_affect_pivot(affect_delta, vector_level="exact"), max_rows=100),
        "",
        "## Integrated Family Affect Deltas",
        md_table(integrated_affect_pivot(affect_delta, vector_level="family"), max_rows=100),
        "",
        "## Affect Deltas",
        md_table(affect_delta, max_rows=100),
        "",
        "## Affect-Score Correlations",
        md_table(affect_corr, max_rows=100),
        "",
        "## Regression Coefficients",
        md_table(regression, max_rows=100),
        "",
        "## Robustness Analyses",
        md_table(robustness, max_rows=100),
        "",
        "## Raw Review Examples",
        md_table(report_raw_examples(reviews, args.max_raw_review_examples)),
        "",
        files_to_send_checklist(),
    ]
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    args = active_parse_args()
    out_path = active_write_report(args)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

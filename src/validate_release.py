#!/usr/bin/env python3
"""Fail-closed integrity and cardinality checks for the public release."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODELS = {"llama31_8b", "qwen3_14b", "gpt_oss_20b"}
LAYERS = {"llama31_8b": 29, "qwen3_14b": 39, "gpt_oss_20b": 16}
CORE_TABLES = [
    "affect_output_associations_paper_clustered.csv",
    "baseline_margin_sensitivity.csv",
    "expanded_behavioral_effects.csv",
    "gpt_oss_generated_steering_confirmatory_curves.csv",
    "gpt_oss_generated_steering_confirmatory_leave_one_paper_out.csv",
    "gpt_oss_generated_steering_confirmatory_paper_slopes.csv",
    "gpt_oss_generated_steering_confirmatory_summary.csv",
    "gpt_oss_steering_leave_one_paper_out.csv",
    "gpt_oss_steering_with_ci.csv",
    "leave_one_model_out.csv",
    "leave_one_paper_out.csv",
    "leave_one_venue_out.csv",
    "metadata_effect_heterogeneity_tests.csv",
    "metadata_effect_subgroups.csv",
    "metadata_family_contrasts.csv",
    "parse_coverage.csv",
    "per_venue_effects.csv",
    "selected_layer_affect_effects.csv",
]
FIGURES = [
    "emotion_vector_pca_triptych.pdf",
    "metadata_grade_by_model.pdf",
    "family_emotion_delta_compact_order_by_model.pdf",
    "metadata_token_emotion_highlights_selected_three_side_by_side.pdf",
    "gpt_oss_steering_outcomes_with_ci.pdf",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify_checksums() -> None:
    checksum_path = ROOT / "CHECKSUMS.sha256"
    require(checksum_path.exists(), "CHECKSUMS.sha256 is missing")
    checked = 0
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        path = ROOT / relative
        require(path.is_file(), f"Missing checksummed file: {relative}")
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        require(observed == digest, f"Checksum mismatch: {relative}")
        checked += 1
    require(checked > 0, "No checksums were loaded")
    print(f"checksums: {checked} files OK")


def verify_packets() -> None:
    packets = sorted((ROOT / "data/papers/sanitized_packets").glob("*.md"))
    manifest = pd.read_csv(ROOT / "data/papers/papers_manifest_sanitized.csv")
    audit = pd.read_csv(ROOT / "data/papers/sanitization_audit.csv")
    require(len(packets) == len(manifest) == len(audit) == 60, "Expected 60 packets/manifest/audit rows")
    require(audit["strict_pass"].astype(str).str.lower().eq("true").all(), "A packet failed strict sanitization")
    require(int(audit["high_risk_hits"].sum()) == 0, "Sanitization audit contains high-risk hits")
    balance = manifest.groupby(["venue", "decision_label"]).size().to_dict()
    require(set(manifest["venue"]) == {"ICLR", "ICML", "NEURIPS"}, "Unexpected venue set")
    require(set(balance.values()) == {10}, f"Corpus is not 10/10 per venue: {balance}")
    print("packets: 60; sanitization strict-pass: 60; venue/decision cells: 10 each")


def verify_behavior() -> None:
    path = ROOT / "outputs/review_bias_expanded_sanitized/all_reviews.csv"
    frame = pd.read_csv(path, low_memory=False)
    keys = ["reviewer_model", "paper_id", "condition_id", "seed"]
    require(len(frame) == 8100, f"Expected 8,100 reviews, found {len(frame)}")
    require(not frame.duplicated(keys).any(), "Duplicate behavioral identity keys")
    require(set(frame["reviewer_model"]) == MODELS, "Unexpected behavioral model set")
    require(frame["paper_id"].nunique() == 60, "Behavioral paper count is not 60")
    require(frame["condition_id"].nunique() == 15, "Behavioral condition count is not 15")
    require(set(frame["seed"]) == {0, 1, 2}, "Behavioral seeds differ from 0,1,2")
    failed = frame["parse_failed"].astype(str).str.lower().isin({"true", "1", "yes"})
    require(int((~failed).sum()) == 7938 and int(failed.sum()) == 162, "Behavioral parse counts changed")
    require(set(frame.loc[failed, "reviewer_model"]) == {"gpt_oss_20b"}, "Parse failures are not GPT-OSS-only")
    print("behavior: 8,100 rows; 7,938 parsed; 162 GPT-OSS parse failures")


def verify_affect() -> None:
    path = ROOT / "outputs/review_bias_expanded_sanitized/all_affect_scores.csv"
    frame = pd.read_csv(path, low_memory=False)
    counts = frame.groupby("vector_level").size().to_dict()
    require(counts == {"exact": 81000, "family": 40500}, f"Unexpected affect counts: {counts}")
    require(frame["paper_id"].nunique() == 60, "Affect paper count is not 60")
    require(frame["condition_id"].nunique() == 15, "Affect condition count is not 15")
    require(set(frame["reviewer_model"]) == MODELS, "Unexpected affect model set")
    for model, layer in LAYERS.items():
        observed = set(frame.loc[frame["reviewer_model"].eq(model), "layer"].astype(int))
        require(observed == {layer}, f"{model} affect layers are {observed}, expected {layer}")
    keys = [
        "reviewer_model", "paper_id", "condition_id", "seed",
        "vector_level", "affect_label",
    ]
    require(not frame.duplicated(keys).any(), "Duplicate affect identity keys")
    print("affect: 81,000 exact rows + 40,500 five-family rows; locked layers OK")


def verify_steering() -> None:
    base = ROOT / "outputs/steering_gpt_oss_60papers_sanitized"
    results = pd.read_csv(base / "steering_results.csv")
    effects = pd.read_csv(base / "steering_effects.csv")
    keys = ["model", "paper_id", "condition", "seed", "family", "strength"]
    require(len(results) == len(effects) == 4200, "Expected 4,200 steering rows")
    require(not results.duplicated(keys).any(), "Duplicate steering result keys")
    require(not effects.duplicated(keys).any(), "Duplicate steering effect keys")
    parsed = results["parse_ok"].astype(str).str.lower().isin({"true", "1", "yes"})
    require(int(parsed.sum()) == 3882, f"Expected 3,882 parsed steering cells, found {int(parsed.sum())}")
    require(results["paper_id"].nunique() == 60, "Steering paper count is not 60")
    require(results["family"].nunique() == 5, "Steering family count is not 5")
    require(set(results["strength"].astype(float)) == {-2, -1, -0.5, 0, 0.5, 1, 2}, "Steering strengths changed")
    print("steering: 4,200 cells; 3,882 parsed; 60 papers x 5 families x 7 strengths x 2 seeds")


def verify_outputs() -> None:
    for model in MODELS:
        path = ROOT / f"outputs/model_affect_vectors/{model}/emotion_vectors_primary.pt"
        require(path.stat().st_size > 1_000_000, f"Missing/invalid vector bundle: {model}")
    for name in CORE_TABLES:
        require((ROOT / "results/sanitized_camera_ready" / name).is_file(), f"Missing result table: {name}")
    for name in FIGURES:
        path = ROOT / "figures" / name
        require(path.is_file() and path.stat().st_size > 0, f"Missing figure: {name}")
        if shutil.which("pdffonts"):
            proc = subprocess.run(["pdffonts", str(path)], check=True, capture_output=True, text=True)
            data_lines = [line for line in proc.stdout.splitlines()[2:] if line.strip()]
            require(not data_lines, f"Embedded fonts remain in {name}")
    print("vectors/results/figures: complete; figure font tables empty where pdffonts is available")


def compare_frames(reference: Path, candidate: Path) -> None:
    left = pd.read_csv(reference).sort_index(axis=1)
    right = pd.read_csv(candidate).sort_index(axis=1)
    require(list(left.columns) == list(right.columns), f"Column mismatch: {reference.name}")
    require(len(left) == len(right), f"Row-count mismatch: {reference.name}")
    sort_cols = list(left.columns)
    left = left.sort_values(sort_cols, na_position="first").reset_index(drop=True)
    right = right.sort_values(sort_cols, na_position="first").reset_index(drop=True)
    for column in left.columns:
        if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(right[column]):
            a = pd.to_numeric(left[column], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(right[column], errors="coerce").to_numpy(dtype=float)
            require(np.allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True), f"Numeric mismatch: {reference.name}:{column}")
        else:
            a = left[column].fillna("<NA>").astype(str)
            b = right[column].fillna("<NA>").astype(str)
            require(a.equals(b), f"Value mismatch: {reference.name}:{column}")


def compare_recomputed(directory: Path) -> None:
    reference = ROOT / "results/sanitized_camera_ready"
    compared = 0
    for name in CORE_TABLES:
        candidate = directory / name
        if not candidate.exists():
            continue
        compare_frames(reference / name, candidate)
        compared += 1
    require(compared >= 15, f"Only {compared} core tables were recomputed")
    print(f"recomputed tables: {compared} match released reference tables")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-recomputed", type=Path)
    parser.add_argument("--skip-checksums", action="store_true")
    args = parser.parse_args()
    if not args.skip_checksums:
        verify_checksums()
    verify_packets()
    verify_behavior()
    verify_affect()
    verify_steering()
    verify_outputs()
    if args.compare_recomputed:
        compare_recomputed(args.compare_recomputed)
    print("release validation: PASS")


if __name__ == "__main__":
    main()

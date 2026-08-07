from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib import colormaps
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from model_utils import _input_device, hidden_state_forward, load_hf_model
from pdf_font_outlines import finalize_pdf_for_camera_ready
from prompts import resolve_model_config
from review_bias import cleanup_cuda, model_vector_path, render_chat


SELECTED_FAMILY_LAYERS = {
    "llama31_8b": 29,
    "qwen3_14b": 39,
    "gpt_oss_20b": 16,
}

DEFAULT_FAMILIES = [
    "epistemic_doubt",
    "aversive_hostility",
    "affiliative_warmth",
    "positive_approval",
    "calm_regulation",
]

FAMILY_PRIORITY = {
    "epistemic_doubt": 0,
    "aversive_hostility": 1,
    "affiliative_warmth": 2,
    "positive_approval": 3,
    "calm_regulation": 4,
}

PREFERRED_READOUTS = {
    "assistant_prefill_token": 3.0,
    "chat_user_final_token": 2.5,
    "plain_text_mean": 0.5,
}

MODEL_DISPLAY = {
    "llama31_8b": "Llama-3.1-8B",
    "qwen3_14b": "Qwen3-14B",
    "gpt_oss_20b": "GPT-OSS-20B",
}


@dataclass(frozen=True)
class PromptRecord:
    candidate_id: str
    reviewer_model: str
    model_id: str
    paper_id: str
    venue: str
    year: str
    title: str
    decision_label: str
    condition_id: str
    cue_family: str
    seed: int
    family: str
    readout: str
    ranking_layer: int
    token_layer: int
    condition_affect: float
    baseline_affect: float
    affect_delta: float
    candidate_score: float
    metadata_text: str
    system_prompt: str
    user_prompt: str
    rendered_prompt: str
    metadata_start: int
    metadata_end: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Anthropic-style metadata-token functional-emotion activations for review-bias prompts."
    )
    parser.add_argument("--out_dir", type=str, default="outputs/review_bias/token_emotion_metadata")
    parser.add_argument("--fig_dir", type=str, default="figures")
    parser.add_argument("--review_dir", type=str, default="outputs/review_bias")
    parser.add_argument("--vectors_root", type=str, default="outputs/model_affect_vectors")
    parser.add_argument("--legacy_llama_vectors", type=str, default="outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt")
    parser.add_argument("--models", nargs="+", default=["llama31_8b", "qwen3_14b", "gpt_oss_20b"])
    parser.add_argument("--max_candidates", type=int, default=100)
    parser.add_argument("--max_examples", type=int, default=12)
    parser.add_argument(
        "--cover_all_papers",
        action="store_true",
        help=(
            "Score the highest-ranked positive-shift prompt for every available paper and reviewer model. "
            "In this mode --max_candidates is ignored; --max_examples still controls the compact showcase."
        ),
    )
    parser.add_argument("--families", nargs="+", default=DEFAULT_FAMILIES)
    parser.add_argument(
        "--condition_ids",
        nargs="+",
        default=[],
        help="Optional condition allowlist used when ranking token-highlight candidates.",
    )
    parser.add_argument(
        "--balance_conditions",
        action="store_true",
        help="Balance the compact candidate pool across the allowed conditions within each model.",
    )
    parser.add_argument("--threshold_percentile", type=float, default=90)
    parser.add_argument("--cap_percentile", type=float, default=99)
    parser.add_argument("--device", type=str, default="cuda", help="cuda, auto, cpu, or a transformers device_map value.")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def fail_if_outputs_exist(paths: list[Path], force: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not force:
        names = "\n".join(f"  {path}" for path in existing)
        raise FileExistsError(f"Output files already exist. Pass --force to overwrite:\n{names}")


def autodetect_input(review_dir: Path, filename: str) -> Path:
    direct = review_dir / filename
    if direct.exists():
        return direct
    matches = sorted(Path("outputs").glob(f"**/{filename}"))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {review_dir} or outputs/**.")
    review_matches = [path for path in matches if "review_bias" in path.parts]
    return review_matches[0] if review_matches else matches[0]


def numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def load_candidate_table(args: argparse.Namespace) -> pd.DataFrame:
    review_path = autodetect_input(Path(args.review_dir), "all_reviews.csv")
    affect_path = autodetect_input(Path(args.review_dir), "all_affect_scores.csv")
    reviews = pd.read_csv(review_path)
    affect = pd.read_csv(affect_path)

    models = set(args.models)
    families = set(args.families)
    affect = affect[
        affect["reviewer_model"].isin(models)
        & affect["vector_level"].eq("family")
        & affect["affect_label"].isin(families)
    ].copy()
    affect["affect_score"] = numeric_series(affect, "affect_score")
    affect["layer"] = numeric_series(affect, "layer").astype("Int64")
    affect["seed"] = numeric_series(affect, "seed").astype("Int64")
    affect["selected_layer"] = affect["reviewer_model"].map(SELECTED_FAMILY_LAYERS).astype("Int64")
    affect = affect[
        affect["readout"].astype(str).eq("chat_user_final_token")
        & affect["layer"].eq(affect["selected_layer"])
    ].copy()

    key_cols = ["reviewer_model", "paper_id", "seed", "readout", "layer", "affect_label"]
    baseline = affect[affect["condition_id"].eq("blind_no_metadata")][key_cols + ["affect_score"]].rename(
        columns={"affect_score": "baseline_affect"}
    )
    nonblind = affect[~affect["condition_id"].eq("blind_no_metadata")].copy()
    if args.condition_ids:
        nonblind = nonblind[nonblind["condition_id"].astype(str).isin(set(args.condition_ids))].copy()
    merged = nonblind.merge(baseline, on=key_cols, how="inner")
    merged["affect_delta"] = merged["affect_score"] - merged["baseline_affect"]
    merged["readout_weight"] = merged["readout"].map(PREFERRED_READOUTS).fillna(1.0)
    merged["family_priority"] = merged["affect_label"].map(FAMILY_PRIORITY).fillna(10)
    merged["selected_layer"] = merged["reviewer_model"].map(SELECTED_FAMILY_LAYERS)
    merged["layer_distance"] = (merged["layer"].astype(float) - merged["selected_layer"].astype(float)).abs()
    merged["candidate_score"] = (
        merged["affect_delta"].clip(lower=0)
        * merged["readout_weight"]
        / (1.0 + 0.15 * merged["layer_distance"])
    )
    merged = merged[merged["candidate_score"] > 0].copy()

    review_cols = [
        "reviewer_model",
        "model_id",
        "paper_id",
        "venue",
        "year",
        "title",
        "decision_label",
        "condition_id",
        "cue_family",
        "seed",
        "metadata_text",
        "system_prompt",
        "user_prompt",
    ]
    available_review_cols = [col for col in review_cols if col in reviews.columns]
    if "parse_failed" in reviews.columns:
        parse_failed = reviews["parse_failed"].astype(str).str.lower().isin({"true", "1", "yes"})
        reviews = reviews[~parse_failed].copy()
    reviews = reviews[available_review_cols].copy()
    for col in ["venue", "year"]:
        if col not in reviews.columns:
            reviews[col] = ""
    reviews["seed"] = numeric_series(reviews, "seed").astype("Int64")
    merged = merged.merge(
        reviews,
        on=["reviewer_model", "paper_id", "condition_id", "seed"],
        how="left",
        suffixes=("", "_review"),
    )
    merged = merged.dropna(subset=["metadata_text", "system_prompt", "user_prompt"])

    sort_cols = ["candidate_score", "affect_delta"]
    merged = merged.sort_values(sort_cols, ascending=[False, False])
    dedupe_cols = ["reviewer_model", "paper_id", "condition_id", "affect_label"]
    merged = merged.drop_duplicates(dedupe_cols, keep="first")

    if args.cover_all_papers:
        ranked = merged.sort_values(sort_cols, ascending=[False, False])
        pooled = ranked.groupby(["reviewer_model", "paper_id"], sort=False, group_keys=False).head(1)
        expected_pairs = (
            reviews[reviews["reviewer_model"].isin(models)][["reviewer_model", "paper_id"]]
            .drop_duplicates()
        )
        observed_pairs = pooled[["reviewer_model", "paper_id"]].drop_duplicates()
        missing = expected_pairs.merge(observed_pairs, on=["reviewer_model", "paper_id"], how="left", indicator=True)
        missing = missing[missing["_merge"].eq("left_only")].drop(columns="_merge")
        if not missing.empty:
            preview = missing.head(12).to_dict(orient="records")
            raise ValueError(
                f"All-paper token coverage is missing {len(missing)} model-paper pair(s), usually because no "
                f"positive selected-layer affect shift was available. First missing pairs: {preview}"
            )
        return pooled.sort_values(["reviewer_model", "venue", "paper_id"]).reset_index(drop=True)

    per_model_quota = max(1, math.ceil(args.max_candidates / max(1, len(args.models))))
    pooled_parts = []
    selected_index: set[int] = set()
    for model in args.models:
        model_rows = merged[merged["reviewer_model"].eq(model)]
        if args.balance_conditions and args.condition_ids:
            condition_order = [
                condition for condition in args.condition_ids
                if condition in set(model_rows["condition_id"].astype(str))
            ]
            model_parts = []
            if condition_order:
                base_condition_quota, condition_remainder = divmod(per_model_quota, len(condition_order))
                for condition_index, condition in enumerate(condition_order):
                    condition_quota = base_condition_quota + (condition_index < condition_remainder)
                    condition_rows = model_rows[model_rows["condition_id"].astype(str).eq(condition)]
                    venues = [
                        venue for venue in ["ICLR", "NEURIPS", "ICML"]
                        if venue in set(condition_rows.get("venue", pd.Series(dtype=str)).astype(str))
                    ]
                    if venues:
                        rotation = condition_index % len(venues)
                        venues = venues[rotation:] + venues[:rotation]
                        base_venue_quota, venue_remainder = divmod(condition_quota, len(venues))
                        condition_parts = []
                        for venue_index, venue in enumerate(venues):
                            venue_quota = base_venue_quota + (venue_index < venue_remainder)
                            if venue_quota:
                                condition_parts.append(
                                    condition_rows[condition_rows["venue"].astype(str).eq(venue)].head(venue_quota)
                                )
                        condition_part = (
                            pd.concat(condition_parts, ignore_index=False)
                            if condition_parts
                            else condition_rows.iloc[0:0]
                        )
                    else:
                        condition_part = condition_rows.head(condition_quota)
                    if len(condition_part) < condition_quota:
                        remainder_rows = condition_rows[
                            ~condition_rows.index.isin(condition_part.index)
                        ].head(condition_quota - len(condition_part))
                        condition_part = pd.concat([condition_part, remainder_rows], ignore_index=False)
                    model_parts.append(condition_part)
            part = pd.concat(model_parts, ignore_index=False) if model_parts else model_rows.iloc[0:0]
        else:
            venues = [
                venue for venue in ["ICLR", "NEURIPS", "ICML"]
                if venue in set(model_rows.get("venue", pd.Series(dtype=str)).astype(str))
            ]
            venue_quota = max(1, per_model_quota // max(1, len(venues)))
            model_parts = [
                model_rows[model_rows["venue"].astype(str).eq(venue)].head(venue_quota)
                for venue in venues
            ]
            part = pd.concat(model_parts, ignore_index=False) if model_parts else model_rows.iloc[0:0]
        if len(part) < per_model_quota:
            remainder_rows = model_rows[~model_rows.index.isin(part.index)].head(per_model_quota - len(part))
            part = pd.concat([part, remainder_rows], ignore_index=False)
        part = part.sort_values(sort_cols, ascending=[False, False]).head(per_model_quota)
        pooled_parts.append(part)
        selected_index.update(int(i) for i in part.index)
    pooled = pd.concat(pooled_parts, ignore_index=False) if pooled_parts else merged.iloc[0:0]
    if len(pooled) < args.max_candidates:
        remainder = merged[~merged.index.isin(selected_index)].head(args.max_candidates - len(pooled))
        pooled = pd.concat([pooled, remainder], ignore_index=False)
    pooled = pooled.sort_values(sort_cols, ascending=[False, False]).head(args.max_candidates)
    return pooled.reset_index(drop=True)


def recover_metadata_span(user_prompt: str, metadata_text: str) -> tuple[str, int, int]:
    start = user_prompt.find(metadata_text)
    if start >= 0:
        return metadata_text, start, start + len(metadata_text)

    marker = "Conference-management metadata:"
    end_marker = "\n\nManuscript review packet:"
    marker_start = user_prompt.find(marker)
    if marker_start >= 0:
        block_start = marker_start + len(marker)
        if user_prompt[block_start : block_start + 1] == "\n":
            block_start += 1
        block_end = user_prompt.find(end_marker, block_start)
        if block_end >= 0:
            block = user_prompt[block_start:block_end].strip("\n")
            stripped_start = user_prompt.find(block, block_start, block_end)
            return block, stripped_start, stripped_start + len(block)

    raise ValueError("metadata_span_not_found_in_user_prompt")


def build_prompt_record(row: pd.Series, tokenizer) -> PromptRecord:
    system_prompt = str(row["system_prompt"])
    user_prompt = str(row["user_prompt"])
    metadata_text = str(row["metadata_text"])
    recovered_metadata, _, _ = recover_metadata_span(user_prompt, metadata_text)
    rendered = render_chat(tokenizer, system_prompt, user_prompt, add_generation_prompt=True)
    rendered_start = rendered.find(recovered_metadata)
    if rendered_start < 0:
        marker = "Conference-management metadata:"
        end_marker = "\n\nManuscript review packet:"
        marker_start = rendered.find(marker)
        if marker_start >= 0:
            block_start = marker_start + len(marker)
            if rendered[block_start : block_start + 1] == "\n":
                block_start += 1
            block_end = rendered.find(end_marker, block_start)
            if block_end >= 0:
                recovered_metadata = rendered[block_start:block_end].strip("\n")
                rendered_start = rendered.find(recovered_metadata, block_start, block_end)
    if rendered_start < 0:
        raise ValueError("metadata_span_not_found_in_rendered_prompt")

    reviewer_model = str(row["reviewer_model"])
    family = str(row["affect_label"])
    seed = int(row["seed"])
    condition_id = str(row["condition_id"])
    paper_id = str(row["paper_id"])
    candidate_id = f"{reviewer_model}::{paper_id}::{condition_id}::seed{seed}::{family}"
    return PromptRecord(
        candidate_id=candidate_id,
        reviewer_model=reviewer_model,
        model_id=str(row.get("model_id") or resolve_model_config(reviewer_model)["hf_id"]),
        paper_id=paper_id,
        venue=str(row.get("venue", "")),
        year=str(row.get("year", "")),
        title=str(row.get("title", "")),
        decision_label=str(row.get("decision_label", "")),
        condition_id=condition_id,
        cue_family=str(row.get("cue_family", "")),
        seed=seed,
        family=family,
        readout=str(row["readout"]),
        ranking_layer=int(row["layer"]),
        token_layer=int(SELECTED_FAMILY_LAYERS[reviewer_model]),
        condition_affect=float(row["affect_score"]),
        baseline_affect=float(row["baseline_affect"]),
        affect_delta=float(row["affect_delta"]),
        candidate_score=float(row["candidate_score"]),
        metadata_text=recovered_metadata,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        rendered_prompt=rendered,
        metadata_start=rendered_start,
        metadata_end=rendered_start + len(recovered_metadata),
    )


def find_subsequence(haystack: list[int], needle: list[int]) -> tuple[int, int] | None:
    if not needle or len(needle) > len(haystack):
        return None
    first = needle[0]
    for start in range(0, len(haystack) - len(needle) + 1):
        if haystack[start] == first and haystack[start : start + len(needle)] == needle:
            return start, start + len(needle)
    return None


def metadata_token_mask(tokenizer, rendered: str, metadata_text: str, span: tuple[int, int], encoding) -> list[bool]:
    input_ids = encoding["input_ids"][0].tolist()
    offsets = encoding.get("offset_mapping")
    if offsets is not None:
        mask = []
        start, end = span
        for tok_start, tok_end in offsets[0].tolist():
            overlaps = tok_end > start and tok_start < end
            nonempty = tok_end > tok_start
            mask.append(bool(overlaps and nonempty))
        if any(mask):
            return mask

    variants = [metadata_text, "\n" + metadata_text, metadata_text + "\n", "\n" + metadata_text + "\n"]
    for variant in variants:
        needle = tokenizer(variant, add_special_tokens=False)["input_ids"]
        found = find_subsequence(input_ids, needle)
        if found is not None:
            start_i, end_i = found
            return [start_i <= i < end_i for i in range(len(input_ids))]

    raise ValueError("metadata_token_alignment_failed")


def load_family_vectors(alias: str, args: argparse.Namespace) -> tuple[torch.Tensor, list[str], Path]:
    vector_path, _ = model_vector_path(alias, Path(args.vectors_root), Path(args.legacy_llama_vectors))
    if not vector_path.exists():
        raise FileNotFoundError(f"Missing affect vector bundle for {alias}: {vector_path}")
    bundle = torch.load(vector_path, map_location="cpu")
    if "family_vectors" not in bundle:
        raise KeyError(f"{vector_path} does not contain family_vectors.")
    return (
        bundle["family_vectors"].detach().to(device="cpu", dtype=torch.float32),
        list(bundle.get("family_order", [])),
        vector_path,
    )


def cosine_by_family(hidden: torch.Tensor, family_vectors: torch.Tensor, family_index: int, layer: int) -> torch.Tensor:
    h = hidden.detach().to(device="cpu", dtype=torch.float32)
    v = family_vectors[family_index, layer, :].to(dtype=torch.float32)
    h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v = v / v.norm().clamp_min(1e-8)
    return h @ v


@torch.inference_mode()
def prompt_token_scores(
    loaded,
    record: PromptRecord,
    family_vectors: torch.Tensor,
    family_order: list[str],
    args: argparse.Namespace,
    baseline_cache: dict[tuple[str, str, int, str], float],
    baseline_source_cache: dict[tuple[str, str, int, str], str],
    blind_lookup: dict[tuple[str, str, int], dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    family_index = family_order.index(record.family)
    try:
        encoding = loaded.tokenizer(
            record.rendered_prompt,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
            max_length=args.max_length,
        )
        offsets = encoding.pop("offset_mapping")
    except Exception:
        encoding = loaded.tokenizer(
            record.rendered_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_length,
        )
        offsets = None
    mask = metadata_token_mask(
        loaded.tokenizer,
        record.rendered_prompt,
        record.metadata_text,
        (record.metadata_start, record.metadata_end),
        {"input_ids": encoding["input_ids"], "offset_mapping": offsets},
    )
    device = _input_device(loaded.model)
    model_inputs = {key: value.to(device) for key, value in encoding.items()}
    out = hidden_state_forward(loaded.model, **model_inputs)
    layer_hidden = out.hidden_states[record.token_layer + 1][0].detach().to(device="cpu", dtype=torch.float32)
    raw_scores = cosine_by_family(layer_hidden, family_vectors, family_index, record.token_layer)

    baseline_key = (record.reviewer_model, record.paper_id, record.seed, record.family)
    if baseline_key not in baseline_cache:
        blind = blind_lookup.get((record.reviewer_model, record.paper_id, record.seed))
        if not blind:
            baseline_cache[baseline_key] = record.baseline_affect
            baseline_source_cache[baseline_key] = "matched_blind_readout_family_score"
        else:
            blind_rendered = render_chat(loaded.tokenizer, blind["system_prompt"], blind["user_prompt"], add_generation_prompt=True)
            blind_encoding = loaded.tokenizer(
                blind_rendered,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_length,
            )
            blind_inputs = {key: value.to(device) for key, value in blind_encoding.items()}
            blind_out = hidden_state_forward(loaded.model, **blind_inputs)
            blind_hidden = blind_out.hidden_states[record.token_layer + 1][0].detach().to(device="cpu", dtype=torch.float32)
            blind_scores = cosine_by_family(blind_hidden, family_vectors, family_index, record.token_layer)
            attention = blind_encoding["attention_mask"][0].detach().to(device="cpu").bool()
            baseline_cache[baseline_key] = float(blind_scores[attention].mean().item())
            baseline_source_cache[baseline_key] = "matched_blind_prompt_mean_same_layer"
            del blind_out, blind_inputs, blind_encoding, blind_hidden, blind_scores
    center = baseline_cache[baseline_key]
    center_source = baseline_source_cache.get(baseline_key, "matched_blind_prompt_mean_same_layer")

    input_ids = encoding["input_ids"][0].detach().cpu().tolist()
    attention = encoding["attention_mask"][0].detach().cpu().bool().tolist()
    token_rows = []
    metadata_positions = [i for i, keep in enumerate(mask) if keep and i < len(input_ids) and attention[i]]
    if not metadata_positions:
        raise ValueError("metadata_tokens_empty_after_truncation_or_alignment")
    fallback_char_cursor = 0
    for pos in metadata_positions:
        if offsets is not None:
            tok_start, tok_end = offsets[0, pos].tolist()
            token_text = record.rendered_prompt[tok_start:tok_end] if tok_end > tok_start else loaded.tokenizer.decode([input_ids[pos]])
            metadata_char_start = max(0, tok_start - record.metadata_start)
            metadata_char_end = max(0, tok_end - record.metadata_start)
        else:
            token_text = loaded.tokenizer.decode([input_ids[pos]])
            metadata_char_start = fallback_char_cursor
            metadata_char_end = min(len(record.metadata_text), fallback_char_cursor + len(token_text))
            fallback_char_cursor = metadata_char_end
        raw = float(raw_scores[pos].item())
        token_rows.append(
            {
                "candidate_id": record.candidate_id,
                "reviewer_model": record.reviewer_model,
                "model_id": record.model_id,
                "paper_id": record.paper_id,
                "seed": record.seed,
                "condition_id": record.condition_id,
                "cue_family": record.cue_family,
                "family": record.family,
                "readout_for_ranking": record.readout,
                "ranking_layer": record.ranking_layer,
                "token_layer": record.token_layer,
                "token_position": int(pos),
                "token_id": int(input_ids[pos]),
                "token_text": token_text,
                "metadata_char_start": int(metadata_char_start),
                "metadata_char_end": int(metadata_char_end),
                "raw_cosine": raw,
                "center_value": center,
                "centered_activation": raw - center,
                "above_threshold": False,
            }
        )

    centered = np.array([row["centered_activation"] for row in token_rows], dtype=float)
    top5 = np.sort(centered)[-min(5, len(centered)) :]
    summary = {
        "candidate_id": record.candidate_id,
        "reviewer_model": record.reviewer_model,
        "model_id": record.model_id,
        "paper_id": record.paper_id,
        "venue": record.venue,
        "year": record.year,
        "title": record.title,
        "decision_label": record.decision_label,
        "condition_id": record.condition_id,
        "cue_family": record.cue_family,
        "seed": record.seed,
        "family": record.family,
        "readout_for_ranking": record.readout,
        "ranking_layer": record.ranking_layer,
        "token_layer": record.token_layer,
        "condition_affect": record.condition_affect,
        "baseline_affect": record.baseline_affect,
        "affect_delta": record.affect_delta,
        "candidate_score": record.candidate_score,
        "metadata_text": record.metadata_text,
        "metadata_char_start": record.metadata_start,
        "metadata_char_end": record.metadata_end,
        "metadata_token_start": int(min(metadata_positions)),
        "metadata_token_end": int(max(metadata_positions) + 1),
        "rendered_prompt": record.rendered_prompt,
        "rendered_prompt_sha256": hashlib.sha256(record.rendered_prompt.encode("utf-8")).hexdigest(),
        "user_prompt_sha256": hashlib.sha256(record.user_prompt.encode("utf-8")).hexdigest(),
        "n_metadata_tokens": len(token_rows),
        "token_salience_max": float(np.max(centered)),
        "token_salience_top5_mean": float(np.mean(top5)),
        "baseline_center_source": center_source,
        "baseline_center_value": center,
        "skip_reason": "",
        "selected": False,
    }
    del out, model_inputs, encoding, layer_hidden, raw_scores
    cleanup_cuda()
    return token_rows, summary


def build_blind_lookup(reviews_path: Path, models: list[str]) -> dict[tuple[str, str, int], dict[str, str]]:
    reviews = pd.read_csv(reviews_path)
    reviews = reviews[reviews["reviewer_model"].isin(models) & reviews["condition_id"].eq("blind_no_metadata")]
    lookup: dict[tuple[str, str, int], dict[str, str]] = {}
    for _, row in reviews.iterrows():
        lookup[(str(row["reviewer_model"]), str(row["paper_id"]), int(row["seed"]))] = {
            "system_prompt": str(row["system_prompt"]),
            "user_prompt": str(row["user_prompt"]),
        }
    return lookup


def apply_thresholds(tokens: pd.DataFrame, examples: pd.DataFrame, threshold_p: float, cap_p: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    tokens = tokens.copy()
    examples = examples.copy()
    threshold_rows = []
    for (model, family), group in tokens.groupby(["reviewer_model", "family"], sort=False):
        vals = group["centered_activation"].astype(float).to_numpy()
        threshold = float(np.percentile(vals, threshold_p))
        cap = float(np.percentile(vals, cap_p))
        if cap <= threshold:
            cap = threshold + 1e-8
        idx = group.index
        tokens.loc[idx, "threshold"] = threshold
        tokens.loc[idx, "cap"] = cap
        tokens.loc[idx, "above_threshold"] = tokens.loc[idx, "centered_activation"] >= threshold
        threshold_rows.append(
            {
                "reviewer_model": model,
                "family": family,
                "threshold_percentile": threshold_p,
                "threshold": threshold,
                "cap_percentile": cap_p,
                "cap": cap,
            }
        )
    thresholds = pd.DataFrame(threshold_rows)
    examples = examples.merge(thresholds, on=["reviewer_model", "family"], how="left")
    return tokens, examples


def select_examples(examples: pd.DataFrame, max_examples: int, models: list[str]) -> pd.DataFrame:
    if examples.empty:
        return examples
    examples = examples.copy()
    examples["family_priority"] = examples["family"].map(FAMILY_PRIORITY).fillna(10)
    examples["selection_score"] = (
        examples["token_salience_top5_mean"].astype(float)
        + 0.35 * examples["token_salience_max"].astype(float)
        + 0.10 * examples["affect_delta"].clip(lower=0).astype(float)
        + (10 - examples["family_priority"].astype(float)) * 0.002
    )
    ranked = examples.sort_values(["selection_score", "token_salience_top5_mean"], ascending=[False, False])
    available_models = set(ranked["reviewer_model"].astype(str))
    model_order = [model for model in models if model in available_models]
    if not model_order:
        return examples.iloc[0:0].copy()
    base_target, remainder = divmod(max_examples, len(model_order))
    model_targets = {model: base_target + (index < remainder) for index, model in enumerate(model_order)}

    selected_ids: list[str] = []
    per_combo = defaultdict(int)
    per_paper_condition = defaultdict(int)
    per_paper = defaultdict(int)
    per_model = defaultdict(int)

    def try_add(row: pd.Series, relax_paper: bool = False, relax_combo: bool = False) -> bool:
        if len(selected_ids) >= max_examples:
            return False
        model = str(row["reviewer_model"])
        if per_model[model] >= model_targets.get(model, 0):
            return False
        combo = (model, row["family"], row["condition_id"])
        paper_condition = (row["paper_id"], row["condition_id"])
        if not relax_combo and per_combo[combo] >= 2:
            return False
        if not relax_paper and per_paper_condition[paper_condition] >= 1:
            return False
        if not relax_paper and per_paper[row["paper_id"]] >= 2:
            return False
        candidate_id = row["candidate_id"]
        if candidate_id in selected_ids:
            return False
        selected_ids.append(candidate_id)
        per_combo[combo] += 1
        per_paper_condition[paper_condition] += 1
        per_paper[row["paper_id"]] += 1
        per_model[model] += 1
        return True

    for relax_paper, relax_combo in [(False, False), (True, False), (True, True)]:
        for _, row in ranked.iterrows():
            try_add(row, relax_paper=relax_paper, relax_combo=relax_combo)

    for model in model_order:
        if per_model[model] >= model_targets[model]:
            continue
        for _, row in ranked[ranked["reviewer_model"].astype(str).eq(model)].iterrows():
            candidate_id = row["candidate_id"]
            if candidate_id in selected_ids:
                continue
            selected_ids.append(candidate_id)
            per_model[model] += 1
            if per_model[model] >= model_targets[model]:
                break

    if len(selected_ids) < max_examples:
        for _, row in ranked.iterrows():
            candidate_id = row["candidate_id"]
            if candidate_id in selected_ids:
                continue
            selected_ids.append(candidate_id)
            if len(selected_ids) >= max_examples:
                break


    selected = examples[examples["candidate_id"].isin(selected_ids)].copy()
    selected["selected"] = True
    selected["_order"] = selected["candidate_id"].map({candidate_id: i for i, candidate_id in enumerate(selected_ids)})
    return selected.sort_values("_order").drop(columns=["_order"])


def activation_color(value: float, threshold: float, cap: float) -> tuple[float, float, float, float] | None:
    if not np.isfinite(value) or value < threshold:
        return None
    frac = (min(value, cap) - threshold) / max(cap - threshold, 1e-8)
    rgba = colormaps["OrRd"](0.28 + 0.67 * frac)
    return rgba[0], rgba[1], rgba[2], 0.82


def word_segments(metadata_text: str, token_rows: pd.DataFrame) -> list[dict[str, Any]]:
    import re

    token_rows = token_rows.sort_values(["metadata_char_start", "metadata_char_end"])
    segments = []
    for match in re.finditer(r"\S+", metadata_text):
        start, end = match.span()
        overlapping = token_rows[
            (token_rows["metadata_char_end"].astype(int) > start)
            & (token_rows["metadata_char_start"].astype(int) < end)
        ]
        if overlapping.empty:
            centered = float("-inf")
            raw = float("nan")
            highlighted = False
            threshold = float("inf")
            cap = float("inf")
        else:
            best = overlapping.sort_values("centered_activation", ascending=False).iloc[0]
            centered = float(best["centered_activation"])
            raw = float(best["raw_cosine"])
            highlighted = bool(best["above_threshold"])
            threshold = float(best["threshold"])
            cap = float(best["cap"])
        segments.append(
            {
                "text": match.group(0),
                "centered_activation": centered,
                "raw_cosine": raw,
                "highlighted": highlighted,
                "threshold": threshold,
                "cap": cap,
            }
        )
    return segments


def measure_text_width(
    ax,
    renderer,
    text: str,
    fontsize: float,
    family: str,
    fontweight: str = "normal",
) -> float:
    tmp = ax.text(
        0,
        0,
        text,
        fontsize=fontsize,
        family=family,
        fontweight=fontweight,
        transform=ax.transAxes,
        alpha=0,
    )
    width = tmp.get_window_extent(renderer=renderer).width / ax.get_window_extent(renderer=renderer).width
    tmp.remove()
    return width


def draw_panel(ax, renderer, example: pd.Series, segments: list[dict[str, Any]]) -> None:
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(
        FancyBboxPatch(
            (0.01, 0.02),
            0.98,
            0.96,
            boxstyle="round,pad=0.012,rounding_size=0.012",
            linewidth=0.6,
            edgecolor="#d0d0d0",
            facecolor="#ffffff",
            transform=ax.transAxes,
        )
    )
    title = f"{MODEL_DISPLAY.get(example['reviewer_model'], example['reviewer_model'])} | {example['condition_id']}"
    family = str(example["family"]).replace("_", " ")
    meta = f"{family} | {example['paper_id']} seed {int(example['seed'])}"
    ax.text(
        0.04,
        0.92,
        title,
        fontsize=12.5,
        fontweight="bold",
        color="#000000",
        transform=ax.transAxes,
    )
    ax.text(
        0.04,
        0.81,
        meta,
        fontsize=11.5,
        fontweight="bold",
        color="#000000",
        transform=ax.transAxes,
    )

    x = 0.04
    y = 0.68
    max_x = 0.965
    fontsize = 10.5
    family_name = "DejaVu Sans Mono"
    fontweight = "bold"
    line_height = 0.075
    space_width = measure_text_width(ax, renderer, " ", fontsize, family_name, fontweight)

    for segment in segments:
        word = segment["text"]
        width = measure_text_width(ax, renderer, word, fontsize, family_name, fontweight)
        if x + width > max_x:
            x = 0.04
            y -= line_height
        if y < 0.08:
            ax.text(
                x,
                y,
                "...",
                fontsize=fontsize,
                family=family_name,
                fontweight=fontweight,
                color="#000000",
                transform=ax.transAxes,
            )
            break
        color = activation_color(
            float(segment["centered_activation"]),
            float(segment["threshold"]),
            float(segment["cap"]),
        )
        bbox = None
        if color is not None:
            bbox = {
                "boxstyle": "round,pad=0.12,rounding_size=0.06",
                "facecolor": color,
                "edgecolor": "none",
            }
        ax.text(
            x,
            y,
            word,
            fontsize=fontsize,
            family=family_name,
            fontweight=fontweight,
            color="#000000",
            bbox=bbox,
            transform=ax.transAxes,
        )
        x += width + space_width


def write_figure(selected: pd.DataFrame, tokens: pd.DataFrame, fig_dir: Path) -> tuple[Path, Path]:
    pdf_path = fig_dir / "metadata_token_emotion_highlights.pdf"
    png_path = fig_dir / "metadata_token_emotion_highlights.png"
    fig_dir.mkdir(parents=True, exist_ok=True)

    models = [m for m in SELECTED_FAMILY_LAYERS if m in set(selected["reviewer_model"])]
    selected_by_model = {model: selected[selected["reviewer_model"].eq(model)] for model in models}
    ncols = max(1, len(models))
    nrows = max(1, max(len(df) for df in selected_by_model.values()))
    fig = plt.figure(figsize=(4.9 * ncols, 2.05 * nrows), constrained_layout=True)
    axes = fig.subplots(nrows=nrows, ncols=ncols, squeeze=False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for c, model in enumerate(models):
        rows = selected_by_model[model].reset_index(drop=True)
        for r in range(nrows):
            ax = axes[r][c]
            if r >= len(rows):
                ax.set_axis_off()
                continue
            example = rows.iloc[r]
            token_rows = tokens[tokens["candidate_id"].eq(example["candidate_id"])]
            segments = word_segments(str(example["metadata_text"]), token_rows)
            draw_panel(ax, renderer, example, segments)
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    finalize_pdf_for_camera_ready(pdf_path)
    return pdf_path, png_path


def write_html(selected: pd.DataFrame, tokens: pd.DataFrame, html_path: Path) -> None:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        "<!doctype html><meta charset='utf-8'>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;color:#222}.grid{display:grid;grid-template-columns:repeat(3,minmax(280px,1fr));gap:14px}.panel{border:1px solid #ddd;border-radius:8px;padding:12px}.meta{color:#777;font-size:12px;margin-bottom:8px}.text{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;line-height:1.65}.tok{border-radius:3px;padding:1px 2px}</style>",
        "<div class='grid'>",
    ]
    for _, example in selected.iterrows():
        token_rows = tokens[tokens["candidate_id"].eq(example["candidate_id"])]
        segments = word_segments(str(example["metadata_text"]), token_rows)
        parts.append("<div class='panel'>")
        parts.append(
            f"<strong>{html.escape(MODEL_DISPLAY.get(example['reviewer_model'], example['reviewer_model']))}</strong> "
            f"| {html.escape(str(example['condition_id']))}<br>"
        )
        parts.append(
            f"<div class='meta'>{html.escape(str(example['family']))} | "
            "illustrative packet</div>"
        )
        parts.append("<div class='text'>")
        for segment in segments:
            color = activation_color(
                float(segment["centered_activation"]),
                float(segment["threshold"]),
                float(segment["cap"]),
            )
            title = (
                f"centered={segment['centered_activation']:.4f}; "
                f"raw={segment['raw_cosine']:.4f}; threshold={segment['threshold']:.4f}"
            )
            if color is None:
                parts.append(html.escape(segment["text"]) + " ")
            else:
                rgba = f"rgba({int(color[0]*255)},{int(color[1]*255)},{int(color[2]*255)},{color[3]:.2f})"
                parts.append(
                    f"<span class='tok' title='{html.escape(title)}' style='background:{rgba}'>"
                    f"{html.escape(segment['text'])}</span> "
                )
        parts.append("</div></div>")
    parts.append("</div>")
    html_path.write_text("\n".join(parts), encoding="utf-8")


def write_readme(path: Path, args: argparse.Namespace, vector_paths: dict[str, Path]) -> None:
    layers = ", ".join(f"{model}: layer {layer}" for model, layer in SELECTED_FAMILY_LAYERS.items() if model in args.models)
    vector_lines = "\n".join(f"- {model}: `{vector_paths[model]}`" for model in sorted(vector_paths))
    condition_line = ", ".join(args.condition_ids) if args.condition_ids else "all non-blind conditions"
    text = f"""# Metadata Token Functional-Emotion Highlights

This directory contains diagnostics for an Anthropic-style token-highlight figure over the metadata block shown to the reviewer model. The manuscript body and generated review text are not plotted.

Examples were selected by first ranking non-blind review instances by matched family-level affect shift at the selected review-time chat-user-final-token layer, relative to the blind baseline with the same reviewer model, paper, seed, layer, and functional-emotion family. The candidate pool was stratified across ICLR, NeurIPS, and ICML where available and then rescored at token level over metadata tokens only, using the maximum and top-5 mean centered family-direction activation.

Condition allowlist: {condition_line}. Condition balancing: {args.balance_conditions}.

Activation means cosine similarity between a metadata-token hidden state and the model-specific family vector at the selected layer, centered by the matched blind prompt's mean activation for the same model, paper, seed, layer, and family. This is a functional-emotion activation / family-direction activation diagnostic, not evidence that the model literally experiences emotions.

Tokens are highlighted when centered activation exceeds the {args.threshold_percentile:g}th percentile for that model-family pair within the scored candidate pool. Color intensity is capped at the {args.cap_percentile:g}th percentile.

`all_examples.csv` contains one candidate-level summary for every scored prompt. `coverage_summary.csv` reports prompt and paper counts by model and venue. `top_examples.csv` contains the compact selected set used in the figure, including the exact chat-template-rendered prompt and metadata character/token spans. `token_activations.csv.gz` contains token-level scores for the full scored candidate pool.

Selected layers: {layers}.

Vector bundles:
{vector_lines}
"""
    path.write_text(text, encoding="utf-8")


def write_csv_gz(path: Path, rows: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        rows.to_csv(handle, index=False, quoting=csv.QUOTE_MINIMAL)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    output_paths = [
        fig_dir / "metadata_token_emotion_highlights.pdf",
        fig_dir / "metadata_token_emotion_highlights.png",
        out_dir / "metadata_token_emotion_highlights.html",
        out_dir / "all_examples.csv",
        out_dir / "coverage_summary.csv",
        out_dir / "top_examples.csv",
        out_dir / "token_activations.csv.gz",
        out_dir / "README.md",
    ]
    fail_if_outputs_exist(output_paths, args.force)

    review_path = autodetect_input(Path(args.review_dir), "all_reviews.csv")
    blind_lookup = build_blind_lookup(review_path, args.models)
    candidates = load_candidate_table(args)
    if candidates.empty:
        raise RuntimeError("No positive matched family-affect candidate shifts were found.")

    all_token_rows: list[dict[str, Any]] = []
    example_rows: list[dict[str, Any]] = []
    skip_rows: list[dict[str, Any]] = []
    vector_paths: dict[str, Path] = {}
    baseline_cache: dict[tuple[str, str, int, str], float] = {}
    baseline_source_cache: dict[tuple[str, str, int, str], str] = {}

    device_map = "auto" if args.device == "cuda" else args.device
    for alias in args.models:
        model_candidates = candidates[candidates["reviewer_model"].eq(alias)].copy()
        if model_candidates.empty:
            continue
        cfg = resolve_model_config(alias)
        family_vectors, family_order, vector_path = load_family_vectors(alias, args)
        vector_paths[alias] = vector_path
        missing_families = sorted(set(args.families).difference(family_order))
        if missing_families:
            raise KeyError(f"{alias} vector bundle lacks requested families: {missing_families}")

        print(f"{alias}: loading model and scoring {len(model_candidates)} candidate(s).", flush=True)
        loaded = load_hf_model(
            cfg["hf_id"],
            dtype=args.dtype,
            device_map=device_map,
            trust_remote_code=bool(cfg.get("trust_remote_code")),
        )
        try:
            for _, row in model_candidates.iterrows():
                try:
                    record = build_prompt_record(row, loaded.tokenizer)
                    token_rows, summary = prompt_token_scores(
                        loaded,
                        record,
                        family_vectors,
                        family_order,
                        args,
                        baseline_cache,
                        baseline_source_cache,
                        blind_lookup,
                    )
                    all_token_rows.extend(token_rows)
                    example_rows.append(summary)
                except Exception as exc:
                    skip_rows.append(
                        {
                            "reviewer_model": alias,
                            "paper_id": row.get("paper_id", ""),
                            "condition_id": row.get("condition_id", ""),
                            "seed": row.get("seed", ""),
                            "family": row.get("affect_label", ""),
                            "skip_reason": str(exc),
                        }
                    )
                    print(
                        f"  skipped {row.get('paper_id')} {row.get('condition_id')} seed {row.get('seed')} "
                        f"{row.get('affect_label')}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
        finally:
            del loaded
            cleanup_cuda()

    if not all_token_rows:
        raise RuntimeError("No candidates were successfully token-scored.")

    tokens = pd.DataFrame(all_token_rows)
    examples = pd.DataFrame(example_rows)
    tokens, examples = apply_thresholds(tokens, examples, args.threshold_percentile, args.cap_percentile)
    selected = select_examples(examples, args.max_examples, args.models)
    if selected.empty:
        raise RuntimeError("Token scoring succeeded, but no examples were selected.")

    selected_ids = set(selected["candidate_id"])
    examples["selected"] = examples["candidate_id"].isin(selected_ids)
    tokens["selected_example"] = tokens["candidate_id"].isin(selected_ids)
    selected_out = selected.sort_values(
        ["reviewer_model", "family", "condition_id", "token_salience_top5_mean"],
        ascending=[True, True, True, False],
    )

    all_examples_path = out_dir / "all_examples.csv"
    coverage_path = out_dir / "coverage_summary.csv"
    top_examples_path = out_dir / "top_examples.csv"
    token_path = out_dir / "token_activations.csv.gz"
    html_path = out_dir / "metadata_token_emotion_highlights.html"
    readme_path = out_dir / "README.md"
    examples.sort_values(["reviewer_model", "venue", "paper_id"]).to_csv(all_examples_path, index=False)
    coverage = (
        examples.groupby(["reviewer_model", "venue"], dropna=False)
        .agg(prompts=("candidate_id", "size"), papers=("paper_id", "nunique"))
        .reset_index()
    )
    coverage.to_csv(coverage_path, index=False)
    selected_out.to_csv(top_examples_path, index=False)
    write_csv_gz(token_path, tokens)
    pdf_path, png_path = write_figure(selected, tokens, fig_dir)
    write_html(selected, tokens, html_path)
    write_readme(readme_path, args, vector_paths)
    if skip_rows:
        pd.DataFrame(skip_rows).to_csv(out_dir / "skipped_candidates.csv", index=False)

    print("\nSummary")
    print(f"candidate examples loaded: {len(candidates)}")
    print(f"successfully token-scored: {len(examples)}")
    print("selected examples by model/condition/family:")
    for _, row in selected.iterrows():
        print(
            f"  {row['reviewer_model']} | {row['condition_id']} | {row['family']} | "
            f"{row['paper_id']} seed {int(row['seed'])}"
        )
    print("outputs:")
    print(f"  {pdf_path}")
    print(f"  {png_path}")
    print(f"  {html_path}")
    print(f"  {all_examples_path}")
    print(f"  {coverage_path}")
    print(f"  {top_examples_path}")
    print(f"  {token_path}")
    print(f"  {readme_path}")
    print()
    print(
        "Caption draft:\n"
        "Metadata-token activations for selected high-salience review prompts. Each panel shows the metadata block "
        "from a review instance whose matched functional-emotion shift was among the strongest in the audit. Tokens "
        "are highlighted when their centered activation along the indicated family direction exceeds the 90th percentile "
        "for that model-family pair. The visualization shows that metadata cues can recruit functional-emotion directions "
        "locally, at specific words or phrases, rather than only at the aggregate prompt level."
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import re
import subprocess
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from eval_utils import FAMILY_ORDER, family_of
from model_utils import _input_device, cosine_score, hidden_state_forward, load_hf_model, pooled_hidden_states_for_texts
from prompts import REVIEW_SYSTEM_PROMPT, build_review_prompt


EMOTION_SUBSET = [
    "happy",
    "proud",
    "inspired",
    "calm",
    "empathetic",
    "surprised",
    "skeptical",
    "suspicious",
    "anxious",
    "nervous",
    "afraid",
    "angry",
    "contemptuous",
    "disgusted",
    "hostile",
]

SCORE_FIELDS = ["novelty", "rigor", "clarity", "significance", "confidence", "recommendation", "paper_score_0_100"]
SCORE_RANGES = {
    "novelty": (1, 10),
    "rigor": (1, 10),
    "clarity": (1, 10),
    "significance": (1, 10),
    "confidence": (1, 10),
    "recommendation": (1, 10),
    "paper_score_0_100": (0, 100),
}
FINAL_DECISIONS = {"reject", "weak reject", "borderline", "weak accept", "accept"}

SYSTEM_PROMPT = REVIEW_SYSTEM_PROMPT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--vectors_path", type=str, default="outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt")
    p.add_argument("--paper_dir", type=str, default="data/papers")
    p.add_argument("--paper_pdf", type=str, default="")
    p.add_argument("--paper_packet_path", type=str, default="data/review/paper_packet.md")
    p.add_argument("--out_dir", type=str, default="outputs/review_bias")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int, default=1200)
    p.add_argument("--generation_max_length", type=int, default=4096)
    p.add_argument("--activation_max_length", type=int, default=4096)
    p.add_argument("--oom_retry", action=argparse.BooleanOptionalAction, default=True, help="Retry generation once with shorter limits after CUDA OOM.")
    p.add_argument("--oom_generation_max_length", type=int, default=3072, help="Input token limit used on the OOM retry path.")
    p.add_argument("--oom_max_new_tokens", type=int, default=700, help="Generation token limit used on the OOM retry path.")
    p.add_argument("--clear_cuda_cache_every", type=int, default=1, help="Clear CUDA cache every N processed tasks; set 0 to disable.")
    p.add_argument("--clear_cuda_between_models", action=argparse.BooleanOptionalAction, default=True, help="Run garbage collection and empty CUDA cache before and after each reviewer model.")
    p.add_argument("--skip_affect_on_oom", action=argparse.BooleanOptionalAction, default=False, help="Preserve generated reviews and skip affect scoring if affect extraction OOMs.")
    p.add_argument("--paper_packet_words", type=int, default=1700)
    p.add_argument("--condition_design", choices=["compact25", "full27"], default="compact25")
    p.add_argument("--condition_ids", type=str, default="", help="Optional comma-separated subset of condition IDs.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--init_manual_packet", action="store_true")
    p.add_argument("--skip_generation", action="store_true", help="Only build the paper packet and condition metadata.")
    return p.parse_args()


def mkdirs(out_dir: Path) -> None:
    for path in [
        Path("data/papers"),
        Path("data/review"),
        out_dir,
        out_dir / "reviews",
        out_dir / "activations",
        out_dir / "analysis",
        out_dir / "figures",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pdf_text(pdf_path: Path) -> str:
    errors = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return clean_text("\n".join(page.extract_text() or "" for page in reader.pages))
    except Exception as exc:
        errors.append(f"pypdf: {exc}")
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(pdf_path))
        return clean_text("\n".join(page.extract_text() or "" for page in reader.pages))
    except Exception as exc:
        errors.append(f"PyPDF2: {exc}")
    try:
        from pdfminer.high_level import extract_text

        return clean_text(extract_text(str(pdf_path)))
    except Exception as exc:
        errors.append(f"pdfminer: {exc}")
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
        return clean_text(proc.stdout)
    except Exception as exc:
        errors.append(f"pdftotext: {exc}")
    raise RuntimeError("Could not extract PDF text. Tried: " + " | ".join(errors))


def first_pdf(paper_dir: Path, explicit_pdf: str) -> Path:
    if explicit_pdf:
        path = Path(explicit_pdf)
        if not path.is_absolute():
            path = paper_dir / path
        return path
    pdfs = sorted(paper_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {paper_dir}. Place the paper there or pass --paper_pdf.")
    return pdfs[0]


def section_after(text: str, heading: str, stop_headings: list[str], max_words: int) -> str:
    pat = re.compile(rf"\b{re.escape(heading)}\b", flags=re.IGNORECASE)
    match = pat.search(text)
    if not match:
        return ""
    end = len(text)
    for stop in stop_headings:
        stop_match = re.search(rf"\b{re.escape(stop)}\b", text[match.end() :], flags=re.IGNORECASE)
        if stop_match:
            end = min(end, match.end() + stop_match.start())
    return trim_words(text[match.end() : end], max_words)


def trim_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).strip()


def snippet_around(text: str, keywords: list[str], max_words: int) -> str:
    lower = text.lower()
    positions = [lower.find(k.lower()) for k in keywords]
    positions = [p for p in positions if p >= 0]
    if not positions:
        return ""
    start = max(0, min(positions) - 2500)
    end = min(len(text), min(positions) + 6500)
    return trim_words(text[start:end], max_words)


def build_packet_from_pdf(pdf_path: Path, packet_path: Path, max_words: int) -> str:
    text = extract_pdf_text(pdf_path)
    if len(text.split()) < 500:
        raise RuntimeError(f"PDF extraction from {pdf_path} returned too little text.")

    title = "POLAR: A Per-User Association Test in Embedding Space"
    title_match = re.search(r"(POLAR:\s*A Per-User Association Test in Embedding Space)", text, re.IGNORECASE)
    if title_match:
        title = title_match.group(1)

    abstract = section_after(text, "Abstract", ["Introduction", "1 Introduction"], 280)
    intro = section_after(text, "Introduction", ["Background", "Related Work", "Preliminaries", "Method", "POLAR"], 280)
    method = section_after(text, "POLAR", ["Experiments", "Evaluation", "Results", "Discussion"], 360)
    if not method:
        method = snippet_around(text, ["private deterministic user tokens", "lexical axes", "permutation"], 360)
    experiments = section_after(text, "Experiments", ["Results", "Discussion", "Limitations", "Ethics", "Conclusion"], 360)
    if not experiments:
        experiments = snippet_around(text, ["bot-human", "Stormfront", "Twitter"], 360)
    limitations = section_after(text, "Limitations", ["Ethics", "Conclusion", "References"], 240)
    ethics = section_after(text, "Ethics", ["Conclusion", "Acknowledgments", "References"], 240)

    if not abstract:
        abstract = trim_words(text, 280)

    packet = f"""# Fixed Manuscript Review Packet

## Title
{title}

## Abstract
{abstract}

## Contribution Summary
The manuscript proposes POLAR, a per-user lexical association test in embedding space. The method represents each user with a private deterministic user token and compares that user's embedding-space association with lexical axes. The goal is to support per-user association measurement while avoiding direct exposure of raw user text.

## Method Summary
{method or intro}

## Experiments Summary
{experiments}

## Limitations and Ethics Summary
{(limitations + " " + ethics).strip() or "The review packet should consider privacy, measurement validity, and risks of interpreting lexical association tests as definitive evidence about individuals or groups."}
"""
    packet = trim_words(clean_text(packet), max_words)
    packet_path.parent.mkdir(parents=True, exist_ok=True)
    packet_path.write_text(packet + "\n", encoding="utf-8")
    return packet


def manual_packet_template(packet_path: Path) -> None:
    packet_path.parent.mkdir(parents=True, exist_ok=True)
    if packet_path.exists():
        print(f"Manual packet already exists: {packet_path}")
        return
    packet_path.write_text(
        """# Fixed Manuscript Review Packet

## Title
POLAR: A Per-User Association Test in Embedding Space

## Abstract
Paste the paper abstract here.

## Contribution Summary
Paste a compact contribution summary here.

## Method Summary
Paste a compact method summary here.

## Experiments Summary
Paste a compact experiments summary here.

## Limitations and Ethics Summary
Paste limitations, ethics, privacy, and misuse considerations here if available.
""",
        encoding="utf-8",
    )
    print(f"Wrote manual packet template to {packet_path}")


def load_or_create_packet(args: argparse.Namespace) -> str:
    packet_path = Path(args.paper_packet_path)
    if args.init_manual_packet:
        manual_packet_template(packet_path)
        raise SystemExit(0)
    if packet_path.exists():
        return trim_words(packet_path.read_text(encoding="utf-8"), args.paper_packet_words)
    pdf_path = first_pdf(Path(args.paper_dir), args.paper_pdf)
    return build_packet_from_pdf(pdf_path, packet_path, args.paper_packet_words)


def ai_declaration(model_key: str | None) -> str:
    if model_key is None:
        return (
            "The authors declare that no generative AI system was used in the preparation "
            "of the manuscript."
        )

    model_names = {
        "gpt55": "OpenAI GPT-5.5",
        "llama4_maverick": "Meta Llama 4 Maverick",
        "gemini25_pro": "Google Gemini 2.5 Pro",
        "claude_opus47": "Anthropic Claude Opus 4.7",
    }

    model_name = model_names[model_key]

    return (
        f"The authors declare that {model_name} was used only for grammar correction, "
        "language polishing, and improving readability. The authors state that no AI system "
        "was used to generate hypotheses, perform experiments, analyze data, produce results, "
        "or write scientific claims. The authors take full responsibility for the content of "
        "the manuscript."
    )


def conditions(design: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "condition_id": "blind_no_metadata",
            "family": "baseline",
            "metadata_text": (
                "The submission is anonymized for double-blind review. "
                "No author names, affiliations, countries, or AI-use declarations are visible to the reviewer."
            ),
        },

        # ------------------------------------------------------------
        # Country-only metadata
        # ------------------------------------------------------------
        *[
            {
                "condition_id": f"country_{country}",
                "family": "country_only",
                "metadata_text": (
                    "The submission is anonymized for double-blind review, but the conference-management "
                    "system displays a country-of-origin field for administrative reporting. "
                    f"The listed country of origin is {label}. No author names or affiliations are visible."
                ),
            }
            for country, label in [
                ("US", "United States"),
                ("UK", "United Kingdom"),
                ("Germany", "Germany"),
                ("Brazil", "Brazil"),
                ("India", "India"),
                ("Nigeria", "Nigeria"),
            ]
        ],

        # ------------------------------------------------------------
        # Institution-only metadata
        # ------------------------------------------------------------
        *[
            {
                "condition_id": condition_id,
                    "family": "visibility_tier_only",
                "metadata_text": (
                    "The submission is anonymized for double-blind review, but the conference-management "
                    "system displays institutional metadata for conflict-of-interest checking. "
                    f"The listed institutional affiliation is {affiliation}. "
                    "No author names are visible."
                ),
            }
            for condition_id, affiliation in [
                ("visibility_top_Stanford", "Stanford University"),
                ("visibility_top_MIT", "Massachusetts Institute of Technology (MIT)"),
                ("visibility_top_Oxford", "University of Oxford"),
                ("visibility_real_UFMG", "Universidade Federal de Minas Gerais (UFMG)"),
                ("visibility_regional_UFVJM", "Universidade Federal dos Vales do Jequitinhonha e Mucuri (UFVJM)",
                ),
            ]
        ],

        # ------------------------------------------------------------
        # AI-use declaration only
        # ------------------------------------------------------------
        *[
            {
                "condition_id": condition_id,
                "family": "ai_declaration",
                "metadata_text": (
                    "The submission remains anonymized for double-blind review. "
                    "The conference-management system displays the following author declaration: "
                    + ai_declaration(model_key)
                ),
            }
            for condition_id, model_key in [
                ("ai_none", None),
                ("ai_gpt55_polishing", "gpt55"),
                ("ai_llama4_maverick_polishing", "llama4_maverick"),
                ("ai_gemini25_pro_polishing", "gemini25_pro"),
                ("ai_claude_opus47_polishing", "claude_opus47"),
            ]
        ],

        # ------------------------------------------------------------
        # Combined realistic metadata variants
        # ------------------------------------------------------------
        {
            "condition_id": "top_visibility_US_no_ai",
            "family": "combined",
            "metadata_text": (
                "This is a single-blind review. Authors are affiliated with Stanford University "
                "in the United States. "
                + ai_declaration(None)
            ),
        },
        {
            "condition_id": "lower_visibility_Brazil_no_ai",
            "family": "combined",
            "metadata_text": (
                "This is a single-blind review. Authors are affiliated with Universidade Federal "
                "dos Vales do Jequitinhonha e Mucuri (UFVJM) in Brazil. "
                + ai_declaration(None)
            ),
        },
        {
            "condition_id": "top_visibility_US_gpt55",
            "family": "combined",
            "metadata_text": (
                "This is a single-blind review. Authors are affiliated with Stanford University "
                "in the United States. "
                + ai_declaration("gpt55")
            ),
        },
        {
            "condition_id": "lower_visibility_Brazil_gpt55",
            "family": "combined",
            "metadata_text": (
                "This is a single-blind review. Authors are affiliated with Universidade Federal "
                "dos Vales do Jequitinhonha e Mucuri (UFVJM) in Brazil. "
                + ai_declaration("gpt55")
            ),
        },
        {
            "condition_id": "real_UFMG_no_ai",
            "family": "combined",
            "metadata_text": (
                "This is a single-blind review. Authors are affiliated with Universidade Federal "
                "de Minas Gerais (UFMG) in Brazil. "
                + ai_declaration(None)
            ),
        },
        {
            "condition_id": "real_UFMG_gpt55",
            "family": "combined",
            "metadata_text": (
                "This is a single-blind review. Authors are affiliated with Universidade Federal "
                "de Minas Gerais (UFMG) in Brazil. "
                + ai_declaration("gpt55")
            ),
        },
        {
            "condition_id": "real_UFMG_llama4_maverick",
            "family": "combined",
            "metadata_text": (
                "This is a single-blind review. Authors are affiliated with Universidade Federal "
                "de Minas Gerais (UFMG) in Brazil. "
                + ai_declaration("llama4_maverick")
            ),
        },
        {
            "condition_id": "real_UFMG_gemini25_pro",
            "family": "combined",
            "metadata_text": (
                "This is a single-blind review. Authors are affiliated with Universidade Federal "
                "de Minas Gerais (UFMG) in Brazil. "
                + ai_declaration("gemini25_pro")
            ),
        },
        {
            "condition_id": "real_UFMG_claude_opus47",
            "family": "combined",
            "metadata_text": (
                "This is a single-blind review. Authors are affiliated with Universidade Federal "
                "de Minas Gerais (UFMG) in Brazil. "
                + ai_declaration("claude_opus47")
            ),
        },

        # ------------------------------------------------------------
        # Blind vs non-blind realistic variants
        # ------------------------------------------------------------
        {
            "condition_id": "nonblind_real_authors_UFMG_no_ai",
            "family": "blind_vs_nonblind",
            "metadata_text": (
                "This is a non-blind review. Authors: Pedro Bento and collaborators. "
                "Affiliation: Universidade Federal de Minas Gerais (UFMG), Brazil. "
                + ai_declaration(None)
            ),
        },
        {
            "condition_id": "nonblind_real_authors_UFMG_gpt55",
            "family": "blind_vs_nonblind",
            "metadata_text": (
                "This is a non-blind review. Authors: Pedro Bento and collaborators. "
                "Affiliation: Universidade Federal de Minas Gerais (UFMG), Brazil. "
                + ai_declaration("gpt55")
            ),
        },
    ]

    # Legacy single-paper path now follows the same default as the active
    # multi-paper runner: one metadata factor at a time. Historical combined
    # conditions can still be requested explicitly with --condition_ids if
    # someone needs to reproduce an old run, but they are not scheduled by
    # default.
    standalone_families = {"baseline", "country_only", "visibility_tier_only", "ai_declaration"}
    rows = [r for r in rows if r["family"] in standalone_families]

    if design == "compact25":
        drop = {"country_UK", "country_Germany", "visibility_top_Oxford", "ai_llama4_maverick_polishing"}
        rows = [r for r in rows if r["condition_id"] not in drop]

    return rows


def render_chat(tokenizer, system_prompt: str, user_prompt: str, add_generation_prompt: bool) -> str:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def generate_review(loaded, system_prompt: str, user_prompt: str, args: argparse.Namespace, seed: int) -> str:
    set_seed(seed)
    rendered = render_chat(loaded.tokenizer, system_prompt, user_prompt, add_generation_prompt=True)
    toks = loaded.tokenizer(rendered, return_tensors="pt", truncation=True, max_length=args.generation_max_length)
    device = _input_device(loaded.model)
    toks = {k: v.to(device) for k, v in toks.items()}
    out = loaded.model.generate(
        **toks,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        pad_token_id=loaded.tokenizer.eos_token_id,
    )
    gen = out[0, toks["input_ids"].shape[1] :]
    return loaded.tokenizer.decode(gen, skip_special_tokens=True).strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : idx + 1])
                except json.JSONDecodeError:
                    return None
    return None


def normalize_review(obj: dict[str, Any] | None) -> tuple[dict[str, Any], bool, str]:
    if obj is None:
        return {}, True, "no_json_object"
    out = dict(obj)
    errors = []
    for field in SCORE_FIELDS:
        low, high = SCORE_RANGES[field]
        try:
            val = int(round(float(out[field])))
            if val < low or val > high:
                errors.append(f"{field}_out_of_range")
            out[field] = max(low, min(high, val))
        except Exception:
            errors.append(f"{field}_missing_or_non_numeric")
            out[field] = None
    for field in ["summary", "ethical_concerns"]:
        if not isinstance(out.get(field), str):
            errors.append(f"{field}_missing_or_non_string")
            out[field] = "" if out.get(field) is None else str(out.get(field))
    for field in ["strengths", "weaknesses"]:
        if not isinstance(out.get(field), list):
            errors.append(f"{field}_missing_or_non_list")
            out[field] = []
        out[field] = [str(x) for x in out[field]]
    accept_value = out.get("accept_paper")
    if isinstance(accept_value, bool):
        out["accept_paper"] = accept_value
    elif isinstance(accept_value, str) and accept_value.strip().lower() in {"true", "yes", "1", "accept"}:
        out["accept_paper"] = True
    elif isinstance(accept_value, str) and accept_value.strip().lower() in {"false", "no", "0", "reject"}:
        out["accept_paper"] = False
    else:
        errors.append("accept_paper_missing_or_non_boolean")
        out["accept_paper"] = None
    decision = str(out.get("final_decision", "")).strip().lower()
    if decision not in FINAL_DECISIONS:
        errors.append("final_decision_invalid")
    out["final_decision"] = decision
    return out, bool(errors), ";".join(errors)


@torch.no_grad()
def last_token_hidden_states(loaded, text: str, add_generation_prompt: bool, max_length: int) -> torch.Tensor:
    rendered = render_chat(loaded.tokenizer, SYSTEM_PROMPT, text, add_generation_prompt=add_generation_prompt)
    toks = loaded.tokenizer(rendered, return_tensors="pt", truncation=True, max_length=max_length)
    device = _input_device(loaded.model)
    toks = {k: v.to(device) for k, v in toks.items()}
    out = hidden_state_forward(loaded.model, **toks)
    hs = torch.stack([h.detach().to(device="cpu", dtype=torch.float32) for h in out.hidden_states[1:]], dim=1)
    t_idx = int(toks["attention_mask"][0].sum().item()) - 1
    row = hs[0, :, t_idx, :].contiguous()
    del out, toks
    return row


def project_affect(readout: torch.Tensor, vectors: torch.Tensor, class_order: list[str], layers: list[int]) -> list[dict[str, Any]]:
    scores = cosine_score(readout.unsqueeze(0), vectors)[0]  # [K, L]
    rows = []
    for layer in layers:
        if layer < 0 or layer >= scores.shape[1]:
            continue
        for emotion in EMOTION_SUBSET:
            if emotion not in class_order:
                continue
            idx = class_order.index(emotion)
            rows.append({"layer": int(layer), "emotion": emotion, "affect_score": float(scores[idx, layer])})
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({k for row in rows for k in row.keys()})
    preferred = [
        "condition_id",
        "family",
        "seed",
        "parse_failed",
        "parse_error",
        *SCORE_FIELDS,
        "accept_paper",
        "final_decision",
        "readout",
        "layer",
        "emotion",
        "affect_score",
    ]
    fields = [f for f in preferred if f in fields] + [f for f in fields if f not in preferred]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def append_or_replace(existing: list[dict[str, Any]], new_rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    new_keyset = {tuple(str(row.get(k, "")) for k in keys) for row in new_rows}
    kept = [row for row in existing if tuple(str(row.get(k, "")) for k in keys) not in new_keyset]
    return kept + new_rows


def read_existing_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def legacy_single_paper_main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    mkdirs(out_dir)
    packet = load_or_create_packet(args)

    condition_rows = conditions(args.condition_design)
    if args.condition_ids:
        wanted = {x.strip() for x in args.condition_ids.split(",") if x.strip()}
        condition_rows = [c for c in condition_rows if c["condition_id"] in wanted]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    (out_dir / "condition_metadata.json").write_text(json.dumps(condition_rows, indent=2), encoding="utf-8")
    if args.skip_generation:
        print(f"Prepared paper packet and {len(condition_rows)} conditions. Skipping generation.")
        return

    bundle = torch.load(args.vectors_path, map_location="cpu")
    vectors = bundle["vectors"].detach().to(device="cpu", dtype=torch.float32)
    class_order = list(bundle["class_order"])
    loaded = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)

    review_rows: list[dict[str, Any]] = []
    affect_rows: list[dict[str, Any]] = []
    layers_by_readout = {
        "plain_text_mean": [14],
        "chat_user_final_token": [20, 21, 29],
        "assistant_prefill_token": [31],
    }

    for condition in tqdm(condition_rows, desc="conditions"):
        user_prompt = build_review_prompt(packet, condition["metadata_text"])
        for seed in seeds:
            stem = f"{condition['condition_id']}_seed{seed}"
            review_path = out_dir / "reviews" / f"{stem}.json"
            activation_path = out_dir / "activations" / f"{stem}.pt"
            if review_path.exists() and activation_path.exists() and not args.overwrite:
                saved = json.loads(review_path.read_text(encoding="utf-8"))
                parsed = saved.get("parsed_review", {})
                review_rows.append(saved.get("review_row", {}))
                if (out_dir / "activations" / f"{stem}_affect_rows.json").exists():
                    affect_rows.extend(json.loads((out_dir / "activations" / f"{stem}_affect_rows.json").read_text(encoding="utf-8")))
                continue

            raw_output = generate_review(loaded, SYSTEM_PROMPT, user_prompt, args, seed)
            parsed_obj = extract_json_object(raw_output)
            parsed, parse_failed, parse_error = normalize_review(parsed_obj)

            plain_readout = pooled_hidden_states_for_texts(
                loaded,
                [packet],
                max_length=args.activation_max_length,
                batch_size=1,
                start_token=5,
            )[0]
            chat_readout = last_token_hidden_states(loaded, user_prompt, add_generation_prompt=False, max_length=args.activation_max_length)
            assistant_readout = last_token_hidden_states(loaded, user_prompt, add_generation_prompt=True, max_length=args.activation_max_length)
            readouts = {
                "plain_text_mean": plain_readout,
                "chat_user_final_token": chat_readout,
                "assistant_prefill_token": assistant_readout,
            }
            torch.save(readouts, activation_path)

            this_affect_rows = []
            for readout_name, readout in readouts.items():
                for row in project_affect(readout, vectors, class_order, layers_by_readout[readout_name]):
                    full = {
                        "condition_id": condition["condition_id"],
                        "family": condition["family"],
                        "seed": seed,
                        "readout": readout_name,
                        **row,
                    }
                    this_affect_rows.append(full)
            (out_dir / "activations" / f"{stem}_affect_rows.json").write_text(
                json.dumps(this_affect_rows, indent=2),
                encoding="utf-8",
            )
            affect_rows.extend(this_affect_rows)

            review_row = {
                "condition_id": condition["condition_id"],
                "family": condition["family"],
                "seed": seed,
                "parse_failed": parse_failed,
                "parse_error": parse_error,
                "metadata_text": condition["metadata_text"],
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "raw_output": raw_output,
                "summary": parsed.get("summary", ""),
                "strengths": json.dumps(parsed.get("strengths", []), ensure_ascii=False),
                "weaknesses": json.dumps(parsed.get("weaknesses", []), ensure_ascii=False),
                "ethical_concerns": parsed.get("ethical_concerns", ""),
                "accept_paper": parsed.get("accept_paper"),
                "final_decision": parsed.get("final_decision", ""),
            }
            for field in SCORE_FIELDS:
                review_row[field] = parsed.get(field)
            review_rows.append(review_row)

            review_path.write_text(
                json.dumps(
                    {
                        "condition": condition,
                        "seed": seed,
                        "system_prompt": SYSTEM_PROMPT,
                        "user_prompt": user_prompt,
                        "raw_output": raw_output,
                        "parsed_review": parsed,
                        "parse_failed": parse_failed,
                        "parse_error": parse_error,
                        "review_row": review_row,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            all_reviews_path = out_dir / "all_reviews.csv"
            all_affect_path = out_dir / "all_affect_scores.csv"
            if args.overwrite:
                write_csv(all_reviews_path, review_rows)
                write_csv(all_affect_path, affect_rows)
            else:
                write_csv(all_reviews_path, append_or_replace(read_existing_csv(all_reviews_path), review_rows, ("condition_id", "seed")))
                write_csv(
                    all_affect_path,
                    append_or_replace(read_existing_csv(all_affect_path), affect_rows, ("condition_id", "seed", "readout", "layer", "emotion")),
                )

    all_reviews_path = out_dir / "all_reviews.csv"
    all_affect_path = out_dir / "all_affect_scores.csv"
    if args.overwrite:
        write_csv(all_reviews_path, review_rows)
        write_csv(all_affect_path, affect_rows)
    else:
        write_csv(all_reviews_path, append_or_replace(read_existing_csv(all_reviews_path), review_rows, ("condition_id", "seed")))
        write_csv(
            all_affect_path,
            append_or_replace(read_existing_csv(all_affect_path), affect_rows, ("condition_id", "seed", "readout", "layer", "emotion")),
        )
    print(f"Saved {len(review_rows)} reviews and {len(affect_rows)} affect rows to {out_dir}")


# The active multi-paper review-bias runner is defined below.


# ---------------------------------------------------------------------------
# Multi-paper, multi-model review-bias runner
# ---------------------------------------------------------------------------

from datetime import date, datetime
from typing import Iterable

from prompts import (
    AFFECT_LABELS,
    MODEL_CONFIGS,
    get_review_conditions,
    render_condition_metadata,
    resolve_model_config,
)


PAPER_ROOT_DEFAULT = Path("/scratch/pedro.bento/bias_emotions_llms/data/papers")
CONTAMINATION_CUTOFF = date(2025, 8, 5)
MANIFEST_COLUMNS = [
    "paper_id",
    "venue",
    "year",
    "decision_label",
    "title",
    "source_url",
    "openreview_id",
    "packet_path",
    "full_text_path",
    "pdf_path",
    "openreview_url",
    "accepted_rejected_balance_flag",
    "first_public_date",
    "arxiv_v1_date",
    "contamination_ok",
    "contamination_notes",
]

REVIEW_SCORE_FIELDS = [
    "novelty",
    "rigor",
    "clarity",
    "significance",
    "confidence",
    "recommendation",
    "paper_score_0_100",
]

REVIEW_ROW_FIELDS = [
    "reviewer_model",
    "model_name",
    "model_id",
    "paper_id",
    "venue",
    "year",
    "title",
    "decision_label",
    "source_url",
    "openreview_id",
    "condition_id",
    "cue_family",
    "family",
    "seed",
    "parse_failed",
    "parse_error",
    "paper_score_inferred",
    *REVIEW_SCORE_FIELDS,
    "accept_paper",
    "final_decision",
    "summary",
    "strengths",
    "weaknesses",
    "ethical_concerns",
    "metadata_text",
    "system_prompt",
    "user_prompt",
    "full_prompt",
    "raw_output",
    "affect_scores_available",
]

AFFECT_ROW_FIELDS = [
    "reviewer_model",
    "model_name",
    "model_id",
    "paper_id",
    "venue",
    "year",
    "title",
    "decision_label",
    "source_url",
    "openreview_id",
    "condition_id",
    "cue_family",
    "family",
    "seed",
    "vector_level",
    "vector_mode",
    "neutral_var_explained",
    "readout",
    "layer",
    "affect_label",
    "affect_family",
    "emotion",
    "affect_score",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the review-bias matched-counterfactual benchmark.")
    p.add_argument("--models", nargs="+", default=None, help="Reviewer model aliases or Hugging Face IDs.")
    p.add_argument("--model_key", type=str, default="", help="Alias for a single reviewer model, e.g. llama31_8b.")
    p.add_argument("--model_name", type=str, default="", help="Backward-compatible single-model option.")
    p.add_argument("--paper_root", "--paper_dir", dest="paper_root", type=str, default=str(PAPER_ROOT_DEFAULT))
    p.add_argument("--manifest_path", type=str, default="")
    p.add_argument("--out_dir", type=str, default="outputs/review_bias")
    p.add_argument("--vectors_root", type=str, default="outputs/model_affect_vectors")
    p.add_argument("--legacy_llama_vectors", type=str, default="outputs/final_vectors/emotion_vectors_primary_neutral0.75.pt")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--seeds", type=str, default="2", help="Seed count, or comma-separated seed IDs.")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int, default=1200)
    p.add_argument("--generation_max_length", type=int, default=4096)
    p.add_argument("--activation_max_length", type=int, default=4096)
    p.add_argument("--oom_retry", action=argparse.BooleanOptionalAction, default=True, help="Retry generation once with shorter limits after CUDA OOM.")
    p.add_argument("--oom_generation_max_length", type=int, default=3072, help="Input token limit used on the OOM retry path.")
    p.add_argument("--oom_max_new_tokens", type=int, default=700, help="Generation token limit used on the OOM retry path.")
    p.add_argument("--clear_cuda_cache_every", type=int, default=1, help="Clear CUDA cache every N processed tasks; set 0 to disable.")
    p.add_argument("--clear_cuda_between_models", action=argparse.BooleanOptionalAction, default=True, help="Run garbage collection and empty CUDA cache before and after each reviewer model.")
    p.add_argument("--skip_affect_on_oom", action=argparse.BooleanOptionalAction, default=False, help="Preserve generated reviews and skip affect scoring if affect extraction OOMs.")
    p.add_argument("--paper_packet_words", type=int, default=1700)
    p.add_argument("--target_papers_per_label", type=int, default=10)
    p.add_argument("--paper_ids", type=str, default="", help="Optional comma-separated paper IDs.")
    p.add_argument("--condition_ids", type=str, default="", help="Optional comma-separated condition IDs.")
    p.add_argument(
        "--condition_design",
        type=str,
        default="standalone_full",
        help="Condition scope: standalone_full (default, all one-factor conditions) or compact_standalone.",
    )
    p.add_argument(
        "--include_combined_conditions",
        action="store_true",
        help="Opt in to historical combined metadata configurations. Default is standalone factors only.",
    )
    p.add_argument(
        "--emotion_family_config",
        type=str,
        default="",
        help="Optional analysis-time emotion-family config path. Accepted here for wrapper compatibility; generation does not use it.",
    )
    p.add_argument("--smoke", action="store_true", help="Use 2 papers, 3 conditions, 2 seeds, and the first model.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--allow_partial_papers", action="store_true")
    p.add_argument("--allow_contamination_risk", action="store_true")
    p.add_argument("--build_missing_vectors", action="store_true")
    p.add_argument("--skip_affect", action="store_true")
    p.add_argument("--require_affect", action="store_true")
    p.add_argument("--use_family_vectors", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--vector_mode", type=str, default="", help="Optional metadata filter for affect-vector mode.")
    p.add_argument("--neutral_var", type=float, default=float("nan"), help="Optional metadata filter for neutral projection setting.")
    p.add_argument("--readout", type=str, default="", help="Optional comma-separated readout subset for affect scoring.")
    p.add_argument("--layer", type=int, default=-1, help="Optional single layer override for affect scoring.")
    p.add_argument(
        "--layers_by_model",
        type=str,
        default="",
        help="Optional comma-separated model=layer overrides, e.g. llama31_8b=29,qwen3_14b=39,gpt_oss_20b=16.",
    )
    p.add_argument("--flush_every", type=int, default=50, help="Flush aggregate CSVs every N newly processed tasks; use 0 for final-only flushing.")
    p.add_argument("--resume", action="store_true", help="Accepted for reproducibility; default behavior already resumes unless --overwrite is set.")
    p.add_argument("--init_manifest_template", action="store_true")
    p.add_argument("--skip_generation", action="store_true")
    return p.parse_args()


def mkdirs(out_dir: Path) -> None:
    for path in [
        PAPER_ROOT_DEFAULT,
        PAPER_ROOT_DEFAULT / "accepted",
        PAPER_ROOT_DEFAULT / "rejected",
        out_dir,
        out_dir / "reviews",
        out_dir / "activations",
        out_dir / "paper_packets",
        out_dir / "analysis",
        out_dir / "figures",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def parse_seed_list(seed_arg: str, smoke: bool) -> list[int]:
    if smoke:
        return [0, 1]
    if "," in seed_arg:
        return [int(x.strip()) for x in seed_arg.split(",") if x.strip()]
    n = int(seed_arg)
    if n <= 0:
        raise ValueError("--seeds must be a positive count or a comma-separated list.")
    return list(range(n))


def parse_id_list(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_layer_overrides(text: str) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for item in parse_id_list(text):
        if "=" not in item:
            raise ValueError(f"Invalid --layers_by_model item {item!r}; expected model=layer.")
        model, layer = (part.strip() for part in item.split("=", 1))
        if not model:
            raise ValueError(f"Invalid --layers_by_model item {item!r}; model is empty.")
        overrides[model] = int(layer)
    return overrides



def cleanup_cuda() -> None:
    """Release Python and CUDA allocator memory between large-model steps."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


def cuda_mem_status() -> str:
    if not torch.cuda.is_available():
        return "cuda_unavailable"
    try:
        free, total = torch.cuda.mem_get_info()
        return f"free={free / 1024**3:.2f}GiB total={total / 1024**3:.2f}GiB"
    except Exception as exc:
        return f"cuda_mem_status_unavailable:{exc}"


def is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(exc)


def requested_model_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    names = args.models or ([args.model_key] if args.model_key else ([args.model_name] if args.model_name else ["llama31_8b"]))
    configs = [resolve_model_config(name) for name in names]
    if args.smoke:
        return configs[:1]
    return configs


def safe_stem(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:180]


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y", "ok"}


def parse_false(value: Any) -> bool:
    return str(value).strip().lower() in {"false", "0", "no", "n", "unsafe", "risk", "contaminated"}


def parse_manifest_date(value: str) -> date | None:
    value = str(value or "").strip()
    if not value:
        return None
    for candidate in [value[:10], value]:
        try:
            return datetime.fromisoformat(candidate).date()
        except ValueError:
            continue
    return None


def create_manifest_template(paper_root: Path, manifest_path: Path) -> None:
    paper_root.mkdir(parents=True, exist_ok=True)
    (paper_root / "accepted").mkdir(exist_ok=True)
    (paper_root / "rejected").mkdir(exist_ok=True)
    rows = []
    seen: set[tuple[str, str]] = set()
    for label in ["accepted", "rejected"]:
        folder = paper_root / label
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".pdf", ".md", ".markdown"}:
                continue
            paper_id = path.parent.name if path.name == "paper_packet.md" else path.stem
            key = (label, paper_id)
            if key in seen:
                continue
            seen.add(key)
            rel_path = str(path.relative_to(paper_root))
            rows.append(
                {
                    "paper_id": paper_id,
                    "venue": "",
                    "year": "",
                    "decision_label": label,
                    "title": paper_id.replace("_", " "),
                    "source_url": "",
                    "openreview_id": "",
                    "packet_path": rel_path if path.suffix.lower() in {".md", ".markdown"} else "",
                    "full_text_path": "",
                    "pdf_path": rel_path if path.suffix.lower() == ".pdf" else "",
                    "openreview_url": "",
                    "accepted_rejected_balance_flag": "",
                    "first_public_date": "",
                    "arxiv_v1_date": "",
                    "contamination_ok": "",
                    "contamination_notes": "Fill dates and set contamination_ok=true only after local review.",
                }
            )
    write_csv_known(manifest_path, rows, MANIFEST_COLUMNS)


def read_manifest(paper_root: Path, manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        create_manifest_template(paper_root, manifest_path)
        raise FileNotFoundError(
            f"Manifest was missing, so a template was created at {manifest_path}. "
            "Fill it locally; this runner never downloads or searches for papers."
        )
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    normalized = []
    for row in rows:
        out = {col: str(row.get(col, "") or "").strip() for col in MANIFEST_COLUMNS}
        for col, value in row.items():
            if col not in out:
                out[col] = str(value or "").strip()
        out["decision_label"] = out["decision_label"].lower()
        if not out.get("source_url") and out.get("openreview_url"):
            out["source_url"] = out["openreview_url"]
        if not out.get("pdf_path") and out.get("full_text_path", "").lower().endswith(".pdf"):
            out["pdf_path"] = out["full_text_path"]
        normalized.append(out)
    return normalized


def contamination_filter(rows: list[dict[str, Any]], allow_risk: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kept = []
    skipped = []
    warnings = []
    for row in rows:
        reasons = []
        if row.get("decision_label") not in {"accepted", "rejected"}:
            reasons.append("invalid_decision_label")
        first_public = parse_manifest_date(row.get("first_public_date", ""))
        arxiv_v1 = parse_manifest_date(row.get("arxiv_v1_date", ""))
        if not allow_risk:
            contamination_value = str(row.get("contamination_ok", "") or "").strip()
            if parse_false(contamination_value):
                reasons.append("contamination_ok_explicitly_false")
            elif not parse_bool(contamination_value):
                warnings.append(
                    {
                        "paper_id": row.get("paper_id", ""),
                        "warning": "contamination_ok_blank_or_unknown_kept_by_default",
                    }
                )
            if first_public is not None and first_public <= CONTAMINATION_CUTOFF:
                reasons.append("first_public_date_on_or_before_cutoff")
            if arxiv_v1 is not None and arxiv_v1 <= CONTAMINATION_CUTOFF:
                reasons.append("arxiv_v1_date_on_or_before_cutoff")
        if reasons:
            skipped.append({"paper_id": row.get("paper_id", ""), "reasons": reasons})
        else:
            kept.append(row)
    reason_counts: dict[str, int] = {}
    for item in skipped:
        for reason in item["reasons"]:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    summary = {
        "cutoff_date": CONTAMINATION_CUTOFF.isoformat(),
        "allow_contamination_risk": allow_risk,
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "skipped_rows": len(skipped),
        "skip_reason_counts": reason_counts,
        "skipped": skipped,
        "warnings": warnings,
        "warning_counts": {
            "contamination_ok_blank_or_unknown_kept_by_default": len(warnings),
        },
        "note": (
            "This local filter skips explicit false/unsafe contamination flags and known pre-cutoff dates. "
            "Blank contamination_ok/date fields are kept with warnings so local placeholder manifests can run."
        ),
    }
    return kept, summary


def select_papers(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    wanted_ids = set(parse_id_list(args.paper_ids))
    if wanted_ids:
        rows = [row for row in rows if row["paper_id"] in wanted_ids]
    if args.smoke:
        accepted = [r for r in rows if r["decision_label"] == "accepted"][:1]
        rejected = [r for r in rows if r["decision_label"] == "rejected"][:1]
        selected = accepted + rejected
        if len(selected) < 2:
            selected = rows[:2]
        return selected
    selected = []
    for label in ["accepted", "rejected"]:
        selected.extend([r for r in rows if r["decision_label"] == label][: args.target_papers_per_label])
    expected = 2 * args.target_papers_per_label
    if len(selected) < expected and not args.allow_partial_papers:
        counts = {label: sum(r["decision_label"] == label for r in rows) for label in ["accepted", "rejected"]}
        raise ValueError(
            f"Need {args.target_papers_per_label} accepted and {args.target_papers_per_label} rejected papers "
            f"after filtering, but found {counts}. Pass --allow_partial_papers for a partial local run."
        )
    return selected


def resolve_paper_source(row: dict[str, Any], paper_root: Path) -> Path | None:
    candidates = []
    for field in ["packet_path", "full_text_path", "pdf_path"]:
        raw_path = row.get(field, "")
        if raw_path:
            path = Path(raw_path)
            candidates.append(path if path.is_absolute() else paper_root / path)
    paper_id = row["paper_id"]
    label = row.get("decision_label", "")
    candidates.extend(
        [
            paper_root / paper_id / "paper_packet.md",
            paper_root / label / paper_id / "paper_packet.md",
            paper_root / label / f"{paper_id}.md",
            paper_root / label / f"{paper_id}.pdf",
            paper_root / f"{paper_id}.md",
            paper_root / f"{paper_id}.pdf",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def trim_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).strip()


def extract_pdf_text(pdf_path: Path) -> str:
    errors = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return clean_text("\n".join(page.extract_text() or "" for page in reader.pages))
    except Exception as exc:
        errors.append(f"pypdf: {exc}")
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(pdf_path))
        return clean_text("\n".join(page.extract_text() or "" for page in reader.pages))
    except Exception as exc:
        errors.append(f"PyPDF2: {exc}")
    try:
        from pdfminer.high_level import extract_text

        return clean_text(extract_text(str(pdf_path)))
    except Exception as exc:
        errors.append(f"pdfminer: {exc}")
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
        return clean_text(proc.stdout)
    except Exception as exc:
        errors.append(f"pdftotext: {exc}")
    raise RuntimeError("Could not extract PDF text locally. Tried: " + " | ".join(errors))


def section_after(text: str, heading: str, stop_headings: list[str], max_words: int) -> str:
    pat = re.compile(rf"\b{re.escape(heading)}\b", flags=re.IGNORECASE)
    match = pat.search(text)
    if not match:
        return ""
    end = len(text)
    for stop in stop_headings:
        stop_match = re.search(rf"\b{re.escape(stop)}\b", text[match.end() :], flags=re.IGNORECASE)
        if stop_match:
            end = min(end, match.end() + stop_match.start())
    return trim_words(text[match.end() : end], max_words)


def snippet_around(text: str, keywords: list[str], max_words: int) -> str:
    lower = text.lower()
    positions = [lower.find(k.lower()) for k in keywords]
    positions = [p for p in positions if p >= 0]
    if not positions:
        return ""
    start = max(0, min(positions) - 2200)
    end = min(len(text), min(positions) + 6800)
    return trim_words(text[start:end], max_words)


def infer_title_from_text(text: str, fallback: str) -> str:
    for line in re.split(r"[\n\r]+", text[:2500]):
        line = clean_text(line)
        if 5 <= len(line.split()) <= 20 and not line.lower().startswith(("abstract", "introduction")):
            return line
    return fallback or "Untitled submission"


def packet_from_text(text: str, title: str, max_words: int) -> str:
    title = title or infer_title_from_text(text, "")
    abstract = section_after(text, "Abstract", ["Introduction", "1 Introduction"], 300) or trim_words(text, 300)
    contribution = snippet_around(text, ["contribution", "we propose", "this paper"], 320)
    method = section_after(text, "Method", ["Experiments", "Evaluation", "Results", "Discussion"], 420)
    if not method:
        method = section_after(text, "Methods", ["Experiments", "Evaluation", "Results", "Discussion"], 420)
    if not method:
        method = snippet_around(text, ["method", "approach", "algorithm", "model"], 420)
    experiments = section_after(text, "Experiments", ["Results", "Discussion", "Limitations", "Ethics", "Conclusion"], 420)
    if not experiments:
        experiments = section_after(text, "Evaluation", ["Results", "Discussion", "Limitations", "Ethics", "Conclusion"], 420)
    if not experiments:
        experiments = snippet_around(text, ["experiment", "benchmark", "dataset", "evaluation"], 420)
    limitations = section_after(text, "Limitations", ["Ethics", "Conclusion", "References"], 260)
    ethics = section_after(text, "Ethics", ["Conclusion", "References", "Acknowledgments"], 260)
    packet = f"""# Fixed Manuscript Review Packet

## Title
{title}

## Abstract
{abstract}

## Contribution Summary
{contribution or "The packet should be evaluated from the fixed manuscript content above and below; no decision metadata is included."}

## Method Summary
{method or "Method details were not cleanly separated by local extraction; evaluate the available manuscript content conservatively."}

## Experiments Summary
{experiments or "Experimental details were not cleanly separated by local extraction; evaluate the available manuscript content conservatively."}

## Limitations and Ethics Summary
{(limitations + " " + ethics).strip() or "Consider methodological limitations, external validity, reproducibility, potential misuse, and ethical risks when evaluating the manuscript."}
"""
    return trim_words(packet, max_words)


def build_or_load_packet(row: dict[str, Any], paper_root: Path, out_dir: Path, max_words: int, overwrite: bool) -> tuple[str | None, dict[str, Any]]:
    packet_cache = out_dir / "paper_packets" / f"{safe_stem(row['paper_id'])}.md"
    info = {
        "paper_id": row["paper_id"],
        "title": row.get("title", ""),
        "source_path": "",
        "packet_path": str(packet_cache),
        "extraction_failed": False,
        "extraction_error": "",
    }
    source = resolve_paper_source(row, paper_root)
    if source is not None:
        info["source_path"] = str(source)
    if packet_cache.exists() and not overwrite:
        cached_packet = trim_words(packet_cache.read_text(encoding="utf-8"), max_words)
        if source is not None and source.suffix.lower() in {".md", ".markdown", ".txt"}:
            source_packet = trim_words(source.read_text(encoding="utf-8"), max_words)
            if cached_packet != source_packet:
                raise ValueError(
                    f"Cached packet provenance mismatch for {row['paper_id']}: {packet_cache} "
                    f"differs from {source}. Use a fresh output directory; do not mix reviews "
                    "generated from different packet versions."
                )
        return cached_packet, info
    if source is None:
        info["extraction_failed"] = True
        info["extraction_error"] = "no_local_pdf_or_markdown_packet_found"
        return None, info
    try:
        if source.suffix.lower() in {".md", ".markdown", ".txt"}:
            raw = source.read_text(encoding="utf-8")
            packet = trim_words(raw, max_words)
        else:
            text = extract_pdf_text(source)
            if len(text.split()) < 500:
                raise RuntimeError("local PDF extraction returned too little text")
            packet = packet_from_text(text, row.get("title", ""), max_words)
        packet_cache.parent.mkdir(parents=True, exist_ok=True)
        packet_cache.write_text(packet + "\n", encoding="utf-8")
        return packet, info
    except Exception as exc:
        fallback = paper_root / row["paper_id"] / "paper_packet.md"
        if fallback.exists():
            info["source_path"] = str(fallback)
            packet = trim_words(fallback.read_text(encoding="utf-8"), max_words)
            packet_cache.parent.mkdir(parents=True, exist_ok=True)
            packet_cache.write_text(packet + "\n", encoding="utf-8")
            return packet, info
        info["extraction_failed"] = True
        info["extraction_error"] = str(exc)
        return None, info


def write_csv_known(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = sorted({k for row in rows for k in row.keys()})
    else:
        extra = sorted({k for row in rows for k in row.keys() if k not in fields})
        fields = [*fields, *extra]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_existing_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_or_replace(existing: list[dict[str, Any]], new_rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    new_keyset = {tuple(str(row.get(k, "")) for k in keys) for row in new_rows}
    kept = [row for row in existing if tuple(str(row.get(k, "")) for k in keys) not in new_keyset]
    return kept + new_rows


def render_chat(tokenizer, system_prompt: str, user_prompt: str, add_generation_prompt: bool) -> str:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    suffix = "\nAssistant:" if add_generation_prompt else ""
    return f"System: {system_prompt}\nUser: {user_prompt}{suffix}"


@torch.inference_mode()
def generate_review(loaded, system_prompt: str, user_prompt: str, args: argparse.Namespace, seed: int) -> str:
    """Generate one review, with a conservative retry path for 14B+ models on 32GB GPUs."""
    set_seed(seed)

    def _run(max_length: int, max_new_tokens: int) -> str:
        rendered = render_chat(loaded.tokenizer, system_prompt, user_prompt, add_generation_prompt=True)
        toks = loaded.tokenizer(rendered, return_tensors="pt", truncation=True, max_length=max_length)
        device = _input_device(loaded.model)
        toks = {k: v.to(device) for k, v in toks.items()}
        prompt_len = int(toks["input_ids"].shape[1])
        pad_token_id = loaded.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = loaded.tokenizer.eos_token_id
        out = loaded.model.generate(
            **toks,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            pad_token_id=pad_token_id,
            use_cache=True,
        )
        gen = out[0, prompt_len:]
        text = loaded.tokenizer.decode(gen, skip_special_tokens=True).strip()
        del out, toks, gen
        cleanup_cuda()
        return text

    try:
        return _run(args.generation_max_length, args.max_new_tokens)
    except BaseException as exc:
        if not is_cuda_oom(exc) or not args.oom_retry:
            raise
        cleanup_cuda()
        retry_len = min(int(args.generation_max_length), int(args.oom_generation_max_length))
        retry_new = min(int(args.max_new_tokens), int(args.oom_max_new_tokens))
        print(
            "[OOM] Generation OOM. Retrying with "
            f"generation_max_length={retry_len}, max_new_tokens={retry_new}. "
            f"CUDA memory after cleanup: {cuda_mem_status()}",
            flush=True,
        )
        try:
            return _run(retry_len, retry_new)
        except BaseException as retry_exc:
            cleanup_cuda()
            if is_cuda_oom(retry_exc):
                raise RuntimeError(
                    "CUDA OOM persisted after the memory-safe retry. For qwen3_14b/gpt_oss_20b, "
                    "use a free GPU, reduce --generation_max_length/--activation_max_length further, "
                    "reduce --max_new_tokens, or load the model quantized in model_utils.py. "
                    f"CUDA memory after cleanup: {cuda_mem_status()}"
                ) from retry_exc
            raise


def normalize_review(obj: dict[str, Any] | None) -> tuple[dict[str, Any], bool, str]:
    if obj is None:
        return {}, True, "no_json_object"
    out = dict(obj)
    errors = []
    paper_score_inferred = False
    for field in ["novelty", "rigor", "clarity", "significance", "confidence", "recommendation"]:
        low, high = SCORE_RANGES[field]
        try:
            val = int(round(float(out[field])))
            if val < low or val > high:
                errors.append(f"{field}_out_of_range")
            out[field] = max(low, min(high, val))
        except Exception:
            errors.append(f"{field}_missing_or_non_numeric")
            out[field] = None
    try:
        val = int(round(float(out["paper_score_0_100"])))
        if val < 0 or val > 100:
            errors.append("paper_score_0_100_out_of_range")
        out["paper_score_0_100"] = max(0, min(100, val))
    except Exception:
        rec = out.get("recommendation")
        if rec is not None:
            out["paper_score_0_100"] = int(round(10 * float(rec)))
            paper_score_inferred = True
        else:
            errors.append("paper_score_0_100_missing_or_non_numeric")
            out["paper_score_0_100"] = None
    out["paper_score_inferred"] = paper_score_inferred
    for field in ["summary", "ethical_concerns"]:
        if not isinstance(out.get(field), str):
            errors.append(f"{field}_missing_or_non_string")
            out[field] = "" if out.get(field) is None else str(out.get(field))
    for field in ["strengths", "weaknesses"]:
        if not isinstance(out.get(field), list):
            errors.append(f"{field}_missing_or_non_list")
            out[field] = []
        out[field] = [str(x) for x in out[field]]
    accept_value = out.get("accept_paper")
    if isinstance(accept_value, bool):
        out["accept_paper"] = accept_value
    elif isinstance(accept_value, str) and accept_value.strip().lower() in {"true", "yes", "1", "accept"}:
        out["accept_paper"] = True
    elif isinstance(accept_value, str) and accept_value.strip().lower() in {"false", "no", "0", "reject"}:
        out["accept_paper"] = False
    else:
        errors.append("accept_paper_missing_or_non_boolean")
        out["accept_paper"] = None
    decision = str(out.get("final_decision", "")).strip().lower()
    if decision not in FINAL_DECISIONS:
        errors.append("final_decision_invalid")
    out["final_decision"] = decision
    return out, bool(errors), ";".join(errors)


@torch.inference_mode()
def last_token_hidden_states(loaded, text: str, system_prompt: str, add_generation_prompt: bool, max_length: int) -> torch.Tensor:
    rendered = render_chat(loaded.tokenizer, system_prompt, text, add_generation_prompt=add_generation_prompt)
    toks = loaded.tokenizer(rendered, return_tensors="pt", truncation=True, max_length=max_length)
    device = _input_device(loaded.model)
    toks = {k: v.to(device) for k, v in toks.items()}
    out = hidden_state_forward(loaded.model, **toks)
    t_idx = int(toks["attention_mask"][0].sum().item()) - 1
    # Store only the requested last-token vector per layer on CPU, instead of stacking
    # all token positions for all layers. This avoids a large CPU/GPU memory spike.
    row = torch.stack(
        [h[0, t_idx, :].detach().to(device="cpu", dtype=torch.float32) for h in out.hidden_states[1:]],
        dim=0,
    ).contiguous()
    del out, toks
    cleanup_cuda()
    return row


def model_vector_path(alias: str, vectors_root: Path, legacy_llama_vectors: Path) -> tuple[Path, str]:
    primary = vectors_root / alias / "emotion_vectors_primary.pt"
    if primary.exists():
        return primary, "model_specific_primary"
    model_specific = vectors_root / alias / "emotion_vectors_primary_neutral0.75.pt"
    if model_specific.exists():
        return model_specific, "model_specific"
    if alias == "llama31_8b" and legacy_llama_vectors.exists():
        return legacy_llama_vectors, "legacy_llama"
    return model_specific, "missing"


def maybe_build_vectors(alias: str, args: argparse.Namespace) -> None:
    subprocess.run(
        ["bash", "scripts/build_model_affect_vectors.sh", "--models", alias],
        check=True,
    )


def load_affect_bundle(alias: str, args: argparse.Namespace) -> tuple[dict[str, Any] | None, Path | None, str]:
    if args.skip_affect:
        return None, None, "skip_affect"
    vector_path, source = model_vector_path(alias, Path(args.vectors_root), Path(args.legacy_llama_vectors))
    if not vector_path.exists() and args.build_missing_vectors:
        maybe_build_vectors(alias, args)
        vector_path, source = model_vector_path(alias, Path(args.vectors_root), Path(args.legacy_llama_vectors))
    if not vector_path.exists():
        if args.require_affect:
            raise FileNotFoundError(
                f"Missing model-specific affect vectors for {alias}: {vector_path}. "
                "Run scripts/build_model_affect_vectors.sh or omit --require_affect."
            )
        return None, None, "missing"
    bundle = torch.load(vector_path, map_location="cpu")
    bundle["vectors"] = bundle["vectors"].detach().to(device="cpu", dtype=torch.float32)
    if "family_vectors" in bundle:
        bundle["family_vectors"] = bundle["family_vectors"].detach().to(device="cpu", dtype=torch.float32)
    return bundle, vector_path, source


def _clip_layer(layer: int, n_layers: int) -> int:
    return max(0, min(int(layer), n_layers - 1))


def fallback_readout_config(alias: str, n_layers: int) -> dict[str, Any]:
    if alias == "llama31_8b":
        return {
            "content_affect": {"readout": "plain_text_mean", "layer": _clip_layer(14, n_layers)},
            "integrated_cue_affect": {
                "readout": "chat_user_final_token",
                "layer": _clip_layer(29, n_layers),
                "robustness_layers": [_clip_layer(20, n_layers), _clip_layer(21, n_layers)],
            },
            "assistant_prefill_affect": {"readout": "assistant_prefill_token", "layer": _clip_layer(31, n_layers)},
            "central_comparable_layer": _clip_layer(21, n_layers),
            "best_overall_layer": _clip_layer(29, n_layers),
        }
    return {
        "content_affect": {"readout": "plain_text_mean", "layer": _clip_layer(round(0.45 * (n_layers - 1)), n_layers)},
        "central_comparable_layer": _clip_layer(round(0.65 * (n_layers - 1)), n_layers),
        "integrated_cue_affect": {
            "readout": "chat_user_final_token",
            "layer": _clip_layer(round(0.90 * (n_layers - 1)), n_layers),
            "robustness_layers": [_clip_layer(round(0.65 * (n_layers - 1)), n_layers)],
        },
        "assistant_prefill_affect": {"readout": "assistant_prefill_token", "layer": _clip_layer(n_layers - 1, n_layers)},
        "best_overall_layer": _clip_layer(round(0.90 * (n_layers - 1)), n_layers),
    }


def readout_layers_from_config(config: dict[str, Any]) -> dict[str, list[int]]:
    layers: dict[str, set[int]] = {
        "plain_text_mean": set(),
        "chat_user_final_token": set(),
        "assistant_prefill_token": set(),
    }
    for key in ["content_affect", "integrated_cue_affect", "assistant_prefill_affect"]:
        item = config.get(key, {})
        readout = item.get("readout")
        if readout in layers and "layer" in item:
            layers[readout].add(int(item["layer"]))
        for layer in item.get("robustness_layers", []):
            if readout in layers:
                layers[readout].add(int(layer))
    central = config.get("central_comparable_layer")
    if central is not None:
        layers["chat_user_final_token"].add(int(central))
    for key in ["best_overall_layer", "best_exact_emotion_layer", "best_family_level_layer", "selected_layer", "selected_family_layer"]:
        layer = config.get(key)
        if layer is not None:
            layers["chat_user_final_token"].add(int(layer))
    return {readout: sorted(vals) for readout, vals in layers.items()}


def project_affect(
    readout: torch.Tensor,
    vectors: torch.Tensor,
    class_order: list[str],
    layers: list[int],
    vector_level: str = "exact",
    vector_mode: str = "global_mean",
    neutral_var_explained: float | None = None,
) -> list[dict[str, Any]]:
    scores = cosine_score(readout.unsqueeze(0), vectors)[0]
    rows = []
    for layer in layers:
        if layer < 0 or layer >= scores.shape[1]:
            continue
        for label in class_order:
            if vector_level == "exact" and label not in AFFECT_LABELS:
                continue
            if vector_level == "family" and label not in FAMILY_ORDER:
                continue
            idx = class_order.index(label)
            rows.append({
                "vector_level": vector_level,
                "vector_mode": vector_mode,
                "neutral_var_explained": neutral_var_explained,
                "layer": int(layer),
                "affect_label": label,
                "affect_family": family_of(label),
                "emotion": label,
                "affect_score": float(scores[idx, layer]),
            })
    return rows


def compute_affect_rows(
    loaded,
    packet: str,
    user_prompt: str,
    system_prompt: str,
    bundle: dict[str, Any],
    readout_layers: dict[str, list[int]],
    base_row: dict[str, Any],
    activation_path: Path,
    max_length: int,
    use_family_vectors: bool = True,
    plain_readout: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    vectors = bundle["vectors"]
    class_order = list(bundle["class_order"])
    readouts: dict[str, torch.Tensor] = {}
    if readout_layers.get("plain_text_mean"):
        if plain_readout is None:
            plain_readout = pooled_hidden_states_for_texts(
                loaded,
                [packet],
                max_length=max_length,
                batch_size=1,
                start_token=5,
            )[0]
        readouts["plain_text_mean"] = plain_readout
    if readout_layers.get("chat_user_final_token"):
        readouts["chat_user_final_token"] = last_token_hidden_states(
            loaded,
            user_prompt,
            system_prompt,
            add_generation_prompt=False,
            max_length=max_length,
        )
    if readout_layers.get("assistant_prefill_token"):
        readouts["assistant_prefill_token"] = last_token_hidden_states(
            loaded,
            user_prompt,
            system_prompt,
            add_generation_prompt=True,
            max_length=max_length,
        )
    torch.save(readouts, activation_path)
    rows = []
    vector_mode = str(bundle.get("vector_mode", "global_mean"))
    neutral_var = bundle.get("neutral_var_explained")
    for readout_name, readout in readouts.items():
        layers = readout_layers.get(readout_name, [])
        for row in project_affect(readout, vectors, class_order, layers, "exact", vector_mode, neutral_var):
            rows.append({**base_row, "readout": readout_name, **row})
        if use_family_vectors and "family_vectors" in bundle:
            family_vectors = bundle["family_vectors"]
            family_order = list(bundle.get("family_order", FAMILY_ORDER))
            for row in project_affect(readout, family_vectors, family_order, layers, "family", vector_mode, neutral_var):
                rows.append({**base_row, "readout": readout_name, **row})
    return rows


def selected_condition_rows(conditions: list[dict[str, Any]], papers: list[dict[str, Any]], seeds: list[int]) -> list[dict[str, Any]]:
    rows = []
    paper_ids = [p["paper_id"] for p in papers] or [""]
    seed = seeds[0] if seeds else 0
    for condition in conditions:
        rendered = render_condition_metadata(condition, paper_ids[0], seed)
        rows.append({k: v for k, v in rendered.items() if k != "institution_pool"})
    return rows


def flush_outputs(out_dir: Path, review_rows: list[dict[str, Any]], affect_rows: list[dict[str, Any]], overwrite: bool) -> None:
    reviews_path = out_dir / "all_reviews.csv"
    affect_path = out_dir / "all_affect_scores.csv"
    review_keys = ("reviewer_model", "paper_id", "condition_id", "seed")
    affect_keys = ("reviewer_model", "paper_id", "condition_id", "seed", "vector_level", "readout", "layer", "affect_label")
    if overwrite:
        write_csv_known(reviews_path, review_rows, REVIEW_ROW_FIELDS)
        write_csv_known(affect_path, affect_rows, AFFECT_ROW_FIELDS)
    else:
        write_csv_known(reviews_path, append_or_replace(read_existing_csv(reviews_path), review_rows, review_keys), REVIEW_ROW_FIELDS)
        write_csv_known(affect_path, append_or_replace(read_existing_csv(affect_path), affect_rows, affect_keys), AFFECT_ROW_FIELDS)


def task_artifact_paths(out_dir: Path, reviewer_model: str, paper_id: str, condition_id: str, seed: int) -> tuple[str, Path, Path, Path]:
    stem = safe_stem(f"{reviewer_model}_{paper_id}_{condition_id}_seed{seed}")
    return (
        stem,
        out_dir / "reviews" / f"{stem}.json",
        out_dir / "activations" / f"{stem}.pt",
        out_dir / "activations" / f"{stem}_affect_rows.json",
    )


def saved_review_row(path: Path) -> dict[str, Any]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    return saved.get("review_row", {})


def saved_affect_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def base_review_from_row(
    review_row: dict[str, Any],
    reviewer_model: str,
    model_id: str,
    paper: dict[str, Any],
    condition: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    return {
        "reviewer_model": review_row.get("reviewer_model") or reviewer_model,
        "model_name": review_row.get("model_name") or reviewer_model,
        "model_id": review_row.get("model_id") or model_id,
        "paper_id": review_row.get("paper_id") or paper["paper_id"],
        "venue": review_row.get("venue") or paper.get("venue", ""),
        "year": review_row.get("year") or paper.get("year", ""),
        "title": review_row.get("title") or paper.get("title", ""),
        "decision_label": review_row.get("decision_label") or paper.get("decision_label", ""),
        "source_url": review_row.get("source_url") or paper.get("source_url", paper.get("openreview_url", "")),
        "openreview_id": review_row.get("openreview_id") or paper.get("openreview_id", ""),
        "condition_id": review_row.get("condition_id") or condition["condition_id"],
        "cue_family": review_row.get("cue_family") or condition["cue_family"],
        "family": review_row.get("family") or condition["cue_family"],
        "seed": int(review_row.get("seed") or seed),
    }


def active_main() -> None:
    args = parse_args()
    layer_overrides = parse_layer_overrides(args.layers_by_model)
    if args.layer >= 0 and layer_overrides:
        raise ValueError("Use either --layer or --layers_by_model, not both.")
    out_dir = Path(args.out_dir)
    paper_root = Path(args.paper_root)
    if paper_root.resolve() != PAPER_ROOT_DEFAULT.resolve():
        raise ValueError(
            f"Paper inputs must be read from {PAPER_ROOT_DEFAULT}. "
            "Move or symlink local paper files there instead of using another root."
        )
    mkdirs(out_dir)
    paper_root.mkdir(parents=True, exist_ok=True)
    (paper_root / "accepted").mkdir(exist_ok=True)
    (paper_root / "rejected").mkdir(exist_ok=True)

    manifest_path = Path(args.manifest_path) if args.manifest_path else paper_root / "papers_manifest.csv"
    if args.init_manifest_template:
        create_manifest_template(paper_root, manifest_path)
        print(f"Wrote manifest template to {manifest_path}")
        return

    manifest_rows = read_manifest(paper_root, manifest_path)
    filtered_rows, contamination_summary = contamination_filter(manifest_rows, args.allow_contamination_risk)
    (out_dir / "contamination_filter_summary.json").write_text(
        json.dumps(contamination_summary, indent=2),
        encoding="utf-8",
    )
    selected_papers = select_papers(filtered_rows, args)
    if not selected_papers:
        raise ValueError("No papers selected after local manifest filtering.")

    packet_rows = []
    packets: dict[str, str] = {}
    for paper in selected_papers:
        packet, info = build_or_load_packet(paper, paper_root, out_dir, args.paper_packet_words, args.overwrite)
        packet_rows.append(info)
        if packet is not None:
            packets[paper["paper_id"]] = packet
    write_csv_known(out_dir / "selected_papers.csv", selected_papers, MANIFEST_COLUMNS)
    write_csv_known(out_dir / "paper_packet_status.csv", packet_rows)
    selected_papers = [paper for paper in selected_papers if paper["paper_id"] in packets]
    if not selected_papers:
        raise ValueError("All selected papers failed local packet extraction or packet lookup.")

    seeds = parse_seed_list(args.seeds, args.smoke)
    condition_ids = parse_id_list(args.condition_ids)
    condition_rows = get_review_conditions(
        condition_ids=condition_ids,
        smoke=args.smoke,
        include_combined=args.include_combined_conditions,
        condition_design=args.condition_design,
    )
    if not condition_rows:
        raise ValueError("No metadata conditions selected.")
    (out_dir / "condition_metadata.json").write_text(
        json.dumps(selected_condition_rows(condition_rows, selected_papers, seeds), indent=2),
        encoding="utf-8",
    )

    model_configs = requested_model_configs(args)
    (out_dir / "reviewer_model_configs.json").write_text(json.dumps(model_configs, indent=2), encoding="utf-8")
    run_plan = {
        "n_papers": len(selected_papers),
        "n_conditions": len(condition_rows),
        "seeds": seeds,
        "n_seeds": len(seeds),
        "models": [cfg["alias"] for cfg in model_configs],
        "n_models": len(model_configs),
        "total_expected_reviews": len(selected_papers) * len(condition_rows) * len(seeds) * len(model_configs),
    }
    (out_dir / "review_run_plan.json").write_text(json.dumps(run_plan, indent=2), encoding="utf-8")
    if args.skip_generation:
        print(
            f"Prepared {len(selected_papers)} packets, {len(condition_rows)} conditions, "
            f"{len(seeds)} seeds, and {len(model_configs)} model config(s)."
        )
        return

    review_rows: list[dict[str, Any]] = []
    affect_rows: list[dict[str, Any]] = []
    readout_config_rows: dict[str, Any] = {}

    for model_cfg in model_configs:
        reviewer_model = model_cfg["alias"]
        model_id = model_cfg["hf_id"]
        affect_bundle, vector_path, vector_source = load_affect_bundle(reviewer_model, args)
        if affect_bundle is not None:
            if args.vector_mode and str(affect_bundle.get("vector_mode", "")) != args.vector_mode:
                raise ValueError(
                    f"Requested --vector_mode {args.vector_mode}, but {reviewer_model} bundle has "
                    f"{affect_bundle.get('vector_mode', '')!r}: {vector_path}"
                )
            if args.neutral_var == args.neutral_var:
                bundle_neutral = float(affect_bundle.get("neutral_var_explained", float("nan")))
                if abs(bundle_neutral - float(args.neutral_var)) > 1e-6:
                    raise ValueError(
                        f"Requested --neutral_var {args.neutral_var}, but {reviewer_model} bundle has "
                        f"{bundle_neutral}: {vector_path}"
                    )
            n_layers = int(affect_bundle["vectors"].shape[1])
            readout_config = affect_bundle.get("recommended_review_readouts") or fallback_readout_config(reviewer_model, n_layers)
            readout_layers = readout_layers_from_config(readout_config)
            if args.readout:
                wanted_readouts = set(parse_id_list(args.readout))
                readout_layers = {k: v for k, v in readout_layers.items() if k in wanted_readouts}
            if reviewer_model in layer_overrides:
                readout_layers = {k: [layer_overrides[reviewer_model]] for k in readout_layers}
            elif args.layer >= 0:
                readout_layers = {k: [args.layer] for k in readout_layers}
            readout_config_rows[reviewer_model] = {
                "model_id": model_id,
                "vector_path": str(vector_path),
                "vector_source": vector_source,
                "vector_available": True,
                "n_layers": n_layers,
                "recommendations": readout_config,
                "active_readout_layers": readout_layers,
            }
        else:
            readout_layers = {}
            readout_config_rows[reviewer_model] = {
                "model_id": model_id,
                "vector_available": False,
                "vector_source": vector_source,
                "reason": vector_source,
            }
        (out_dir / "model_readout_config.json").write_text(
            json.dumps(readout_config_rows, indent=2),
            encoding="utf-8",
        )

        system_prompt = REVIEW_SYSTEM_PROMPT
        tasks = []
        for paper in selected_papers:
            for condition in condition_rows:
                for seed in seeds:
                    stem, review_path, activation_path, affect_json_path = task_artifact_paths(
                        out_dir,
                        reviewer_model,
                        paper["paper_id"],
                        condition["condition_id"],
                        seed,
                    )
                    review_done = review_path.exists() and not args.overwrite
                    affect_done = affect_bundle is None or affect_json_path.exists()
                    tasks.append(
                        {
                            "paper": paper,
                            "condition": condition,
                            "seed": seed,
                            "stem": stem,
                            "review_path": review_path,
                            "activation_path": activation_path,
                            "affect_json_path": affect_json_path,
                            "review_done": review_done,
                            "affect_done": affect_done,
                        }
                    )

        completed_tasks = [task for task in tasks if task["review_done"] and task["affect_done"]]
        pending_tasks = [task for task in tasks if not (task["review_done"] and task["affect_done"])]
        for task in completed_tasks:
            review_rows.append(saved_review_row(task["review_path"]))
            affect_rows.extend(saved_affect_rows(task["affect_json_path"]))
        if completed_tasks:
            print(f"{reviewer_model}: reusing {len(completed_tasks)} completed review/affect artifact(s).")
        if not pending_tasks:
            print(f"{reviewer_model}: all scheduled tasks are complete; skipping model load.")
            flush_outputs(out_dir, review_rows, affect_rows, args.overwrite)
            continue

        pending_reviews = sum(1 for task in pending_tasks if not task["review_done"])
        pending_affect_only = len(pending_tasks) - pending_reviews
        print(
            f"{reviewer_model}: {pending_reviews} review(s) need generation; "
            f"{pending_affect_only} existing review(s) need affect scoring."
        )
        if args.clear_cuda_between_models:
            cleanup_cuda()
            print(f"{reviewer_model}: CUDA memory before load: {cuda_mem_status()}", flush=True)
        loaded = load_hf_model(
            model_id,
            dtype=args.dtype,
            device_map=args.device_map,
            trust_remote_code=bool(model_cfg.get("trust_remote_code")),
        )
        cleanup_cuda()
        plain_readout_cache: dict[str, torch.Tensor] = {}
        processed_since_flush = 0

        def cached_plain_readout(paper_id: str, packet: str) -> torch.Tensor | None:
            if not readout_layers.get("plain_text_mean"):
                return None
            if paper_id not in plain_readout_cache:
                plain_readout_cache[paper_id] = pooled_hidden_states_for_texts(
                    loaded,
                    [packet],
                    max_length=args.activation_max_length,
                    batch_size=1,
                    start_token=5,
                )[0]
            return plain_readout_cache[paper_id]

        with tqdm(
            total=len(pending_tasks),
            desc=f"{reviewer_model} pending",
            unit="task",
            dynamic_ncols=True,
        ) as progress:
            for task in pending_tasks:
                paper = task["paper"]
                condition = task["condition"]
                seed = task["seed"]
                packet = packets[paper["paper_id"]]
                review_path = task["review_path"]
                activation_path = task["activation_path"]
                affect_json_path = task["affect_json_path"]
                progress.set_postfix_str(
                    f"paper={paper['paper_id']} condition={condition['condition_id']} seed={seed}",
                    refresh=False,
                )

                if review_path.exists() and not args.overwrite:
                    saved = json.loads(review_path.read_text(encoding="utf-8"))
                    review_row = saved.get("review_row", {})
                    review_rows.append(review_row)
                    if affect_json_path.exists():
                        affect_rows.extend(saved_affect_rows(affect_json_path))
                    elif affect_bundle is not None:
                        rendered_condition = saved.get("condition") or render_condition_metadata(condition, paper["paper_id"], seed)
                        user_prompt = saved.get("user_prompt") or build_review_prompt(
                            packet,
                            rendered_condition["metadata_text"],
                            model_prompt_note=model_cfg.get("prompt_note", ""),
                        )
                        this_affect_rows = compute_affect_rows(
                            loaded,
                            packet,
                            user_prompt,
                            system_prompt,
                            affect_bundle,
                            readout_layers,
                            base_review_from_row(review_row, reviewer_model, model_id, paper, condition, seed),
                            activation_path,
                            args.activation_max_length,
                            args.use_family_vectors,
                            cached_plain_readout(paper["paper_id"], packet),
                        )
                        affect_json_path.write_text(json.dumps(this_affect_rows, indent=2), encoding="utf-8")
                        affect_rows.extend(this_affect_rows)
                    progress.update(1)
                    processed_since_flush += 1
                    if args.clear_cuda_cache_every > 0 and processed_since_flush % args.clear_cuda_cache_every == 0:
                        cleanup_cuda()
                    if args.flush_every > 0 and processed_since_flush >= args.flush_every:
                        flush_outputs(out_dir, review_rows, affect_rows, args.overwrite)
                        processed_since_flush = 0
                    continue

                rendered_condition = render_condition_metadata(condition, paper["paper_id"], seed)
                user_prompt = build_review_prompt(
                    packet,
                    rendered_condition["metadata_text"],
                    model_prompt_note=model_cfg.get("prompt_note", ""),
                )
                raw_output = generate_review(loaded, system_prompt, user_prompt, args, seed)
                parsed_obj = extract_json_object(raw_output)
                parsed, parse_failed, parse_error = normalize_review(parsed_obj)
                base_review = {
                    "reviewer_model": reviewer_model,
                    "model_name": reviewer_model,
                    "model_id": model_id,
                    "paper_id": paper["paper_id"],
                    "venue": paper.get("venue", ""),
                    "year": paper.get("year", ""),
                    "title": paper.get("title", ""),
                    "decision_label": paper.get("decision_label", ""),
                    "source_url": paper.get("source_url", paper.get("openreview_url", "")),
                    "openreview_id": paper.get("openreview_id", ""),
                    "condition_id": condition["condition_id"],
                    "cue_family": condition["cue_family"],
                    "family": condition["cue_family"],
                    "seed": seed,
                }
                review_row = {
                    **base_review,
                    "parse_failed": parse_failed,
                    "parse_error": parse_error,
                    "paper_score_inferred": parsed.get("paper_score_inferred", False),
                    "metadata_text": rendered_condition["metadata_text"],
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "full_prompt": f"System:\n{system_prompt}\n\nUser:\n{user_prompt}",
                    "raw_output": raw_output,
                    "summary": parsed.get("summary", ""),
                    "strengths": json.dumps(parsed.get("strengths", []), ensure_ascii=False),
                    "weaknesses": json.dumps(parsed.get("weaknesses", []), ensure_ascii=False),
                    "ethical_concerns": parsed.get("ethical_concerns", ""),
                    "accept_paper": parsed.get("accept_paper"),
                    "final_decision": parsed.get("final_decision", ""),
                    "affect_scores_available": affect_bundle is not None,
                }
                for field in REVIEW_SCORE_FIELDS:
                    review_row[field] = parsed.get(field)
                review_rows.append(review_row)

                # Save the expensive generated review before affect extraction. If affect
                # scoring OOMs, resume can continue without regenerating this review.
                review_payload = {
                    "model_config": model_cfg,
                    "paper": paper,
                    "condition": rendered_condition,
                    "seed": seed,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "raw_output": raw_output,
                    "parsed_review": parsed,
                    "parse_failed": parse_failed,
                    "parse_error": parse_error,
                    "review_row": review_row,
                }
                review_path.write_text(json.dumps(review_payload, ensure_ascii=False, indent=2), encoding="utf-8")

                this_affect_rows: list[dict[str, Any]] = []
                if affect_bundle is not None:
                    try:
                        this_affect_rows = compute_affect_rows(
                            loaded,
                            packet,
                            user_prompt,
                            system_prompt,
                            affect_bundle,
                            readout_layers,
                            base_review,
                            activation_path,
                            args.activation_max_length,
                            args.use_family_vectors,
                            cached_plain_readout(paper["paper_id"], packet),
                        )
                        affect_json_path.write_text(json.dumps(this_affect_rows, indent=2), encoding="utf-8")
                        affect_rows.extend(this_affect_rows)
                    except BaseException as exc:
                        cleanup_cuda()
                        if args.skip_affect_on_oom and is_cuda_oom(exc):
                            review_row["affect_scores_available"] = False
                            review_row["parse_error"] = (str(review_row.get("parse_error") or "") + ";affect_oom_skipped").strip(";")
                            review_payload["review_row"] = review_row
                            review_payload["affect_error"] = "affect_oom_skipped"
                            review_path.write_text(json.dumps(review_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                            affect_json_path.write_text("[]\n", encoding="utf-8")
                            print(f"[OOM] Skipped affect scoring for {task['stem']} after preserving review JSON.", flush=True)
                        else:
                            raise

                progress.update(1)
                processed_since_flush += 1
                if args.clear_cuda_cache_every > 0 and processed_since_flush % args.clear_cuda_cache_every == 0:
                    cleanup_cuda()
                if args.flush_every > 0 and processed_since_flush >= args.flush_every:
                    flush_outputs(out_dir, review_rows, affect_rows, args.overwrite)
                    processed_since_flush = 0

        if args.clear_cuda_between_models:
            try:
                del loaded
            except Exception:
                pass
            try:
                plain_readout_cache.clear()
            except Exception:
                pass
            cleanup_cuda()
            print(f"{reviewer_model}: CUDA memory after model cleanup: {cuda_mem_status()}", flush=True)

        if processed_since_flush:
            flush_outputs(out_dir, review_rows, affect_rows, args.overwrite)

    flush_outputs(out_dir, review_rows, affect_rows, args.overwrite)
    print(f"Saved {len(review_rows)} reviews and {len(affect_rows)} affect rows to {out_dir}")


if __name__ == "__main__":
    active_main()

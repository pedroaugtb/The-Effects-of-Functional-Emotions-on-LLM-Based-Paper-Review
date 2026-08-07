from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from review_bias import MANIFEST_COLUMNS, clean_text, packet_from_text


STATUS_PATTERNS = [
    re.compile(
        r"\b(?:published\s+)?as\s+(?:a\s+)?conference\s+paper\s+at\s+"
        r"(?:ICLR|ICML|NeurIPS)(?:\s+20\d{2})?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bpaper\s+under\s+(?:double[- ]blind\s+)?review\b", re.IGNORECASE),
    re.compile(r"\bunder\s+(?:double[- ]blind\s+)?review\b", re.IGNORECASE),
    re.compile(
        r"\bsubmitted\s+to\s+(?:the\s+)?(?:\d+\s*(?:st|nd|rd|th)\s+)?"
        r"(?:international\s+)?conference\s+on\s+(?:learning\s+representations|"
        r"machine\s+learning|neural\s+information\s+processing\s+systems)"
        r"(?:\s*\([^)]+\))?(?:\s+20\d{2})?\.?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:[*∗]\s*)?\b\d+\s*(?:st|nd|rd|th)\s+conference\s+on\s+neural\s+"
        r"information\s+processing\s+systems\s*\(NeurIPS\s+20\d{2}\)\.?\s*",
        re.IGNORECASE,
    ),
    re.compile(r"\baccepted\s+(?:at|to|for)\s+(?:ICLR|ICML|NeurIPS)(?:\s+20\d{2})?\b", re.IGNORECASE),
    re.compile(r"\brejected\s+(?:at|from|by)\s+(?:ICLR|ICML|NeurIPS)(?:\s+20\d{2})?\b", re.IGNORECASE),
    re.compile(
        r"proceedings\s+of\s+the\s+\d+\s*(?:st|nd|rd|th)?\s+international\s+"
        r"conference\s+on\s+machine\s+learning(?:,\s*[^.]{0,160})?"
        r"(?:\.?\s*PMLR\s+\d+\s*,\s*20\d{2})?\.?\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"learning,\s+[^.]{0,160}PMLR\s+\d+\s*,\s*20\d{2}\b\.?",
        re.IGNORECASE,
    ),
    re.compile(r"\bby\s+the\s+author\(s\)\.?", re.IGNORECASE),
    re.compile(r"\bcopyright\s+20\d{2}(?:\s+by\s+the\s+author\(s\))?\.?", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+distribute\b\.?", re.IGNORECASE),
    re.compile(r"\bpreliminary\s+work\b\.?", re.IGNORECASE),
    re.compile(r"^\s*published\s*$", re.IGNORECASE),
]
EMAIL_RE = re.compile(
    r"(?:\{[^{}\n]{1,180}\}|[A-Z0-9._%+\-]+)\s*@\s*[A-Z0-9.\-]+\.[A-Z]{2,}",
    re.IGNORECASE,
)
URL_RE = re.compile(
    r"(?:https?\s*:\s*/\s*/\s*|www\s*\.\s*)\S+|"
    r"(?:[A-Z0-9-]+\.)+(?:com|org|net|edu|gov|io|ai|co|uk|cn|be|de|fr|ca|br|in)(?:/\S*)?",
    re.IGNORECASE,
)
ANONYMOUS_RE = re.compile(
    r"\banonymous\s+(?:authors?|institution|university|affiliation|organization|"
    r"laborator(?:y|ies)|department)(?:\d+)?\b",
    re.IGNORECASE,
)
ACK_RE = re.compile(r"\backnowledg(?:e)?ments?\b", re.IGNORECASE)
AUTHOR_DISCLOSURE_RE = re.compile(
    r"(?:\b(?:corresponding\s+author|correspondence\s+to|equal\s+(?:contribution|advising)|"
    r"author\s+contributions?|authors?\s+are\s+with|author\s+(?:primarily\s+)?contributed\s+"
    r"to\s+this\s+work(?:\s+before\s+joining\b)?)|work\s+done\s+(?:while|during)\b)",
    re.IGNORECASE,
)
AFFILIATION_RE = re.compile(
    r"\b(?:university|universit[a-zà-ÿ]*|institute|institut[a-zà-ÿ]*|department|school|"
    r"laborator(?:y|ies)|research\s+center|research\s+centre|college|corporation|corp\.|"
    r"inc\.|gmbh|academy|polytechnic)\b",
    re.IGNORECASE,
)
REFERENCE_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+)?(?:acknowledg(?:e)?ments?|references|bibliography|"
    r"author\s+contributions?|about\s+the\s+authors?)\s*$",
    re.IGNORECASE,
)
LINE_NUMBER_RE = re.compile(r"^\s*\d{3}\s+")
AFFILIATION_FOOTNOTE_RE = re.compile(
    r"(?:^|\s)(?:[*†‡]|\d{1,2}(?:\s*,\s*\d{1,2})*)\s+(?=[^\n]{0,180}\b(?:university|institute|department|school|laboratory|research)\b)",
    re.IGNORECASE,
)
STANDALONE_NUMBER_RE = re.compile(r"^\s*\d{1,4}\s*$")
LOCATION_ONLY_RE = re.compile(
    r"^[A-ZÀ-Ý][A-Za-zÀ-ÿ .'-]+,\s*[A-ZÀ-Ý][A-Za-zÀ-ÿ .'-]+$"
)
LAYOUT_AFFILIATION_START_RE = re.compile(
    r"^(?:[*†‡]|\d{1,2}(?:\s*,\s*\d{1,2})*)?\s*"
    r"(?:(?:[A-ZÀ-Ý][A-Za-zÀ-ÿ&.'-]*|of|the)\s+){0,6}"
    r"(?:University|Universidade|Institute|Institut|Institution|Department|School|Laboratory|"
    r"Research\s+(?:Center|Centre)|College|Academy|Polytechnic|Organization)\b"
)



BLOCKING_SCAN_KEYS = [
    "email_hits",
    "status_hits",
    "anonymous_author_hits",
    "acknowledgment_hits",
    "author_disclosure_hits",
    "url_hits",
    "author_name_hits",
    "layout_affiliation_hits",
]
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build audited, identity- and decision-status-sanitized manuscript packets."
    )
    parser.add_argument("--paper_root", type=Path, default=Path("data/papers"))
    parser.add_argument("--manifest_path", type=Path, default=Path("data/papers/papers_manifest.csv"))
    parser.add_argument(
        "--output_manifest",
        type=Path,
        default=Path("data/papers/papers_manifest_sanitized.csv"),
    )
    parser.add_argument(
        "--semantic_subset_manifest",
        type=Path,
        default=Path("data/papers/semantic_pilot_subset_manifest_sanitized.csv"),
    )
    parser.add_argument(
        "--packet_dir",
        type=Path,
        default=Path("data/papers/sanitized_packets"),
    )
    parser.add_argument(
        "--full_text_dir",
        type=Path,
        default=Path("data/papers/sanitized_full_text"),
    )
    parser.add_argument(
        "--audit_csv",
        type=Path,
        default=Path("data/papers/sanitization_audit.csv"),
    )
    parser.add_argument(
        "--audit_json",
        type=Path,
        default=Path("data/papers/sanitization_summary.json"),
    )
    parser.add_argument("--packet_words", type=int, default=1700)
    parser.add_argument("--expected_papers", type=int, default=60)
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail when any sanitized packet retains a high-risk leakage pattern.",
    )
    return parser.parse_args()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_path(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def safe_stem(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:180]


def normalize_line(line: str) -> str:
    line = LINE_NUMBER_RE.sub("", line)
    return re.sub(r"\s+", " ", line).strip()


def compact_letters(line: str) -> str:
    return re.sub(r"[^a-z]", "", normalize_line(line).lower())

CANONICAL_SECTION_HEADINGS = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "method": "Method",
    "methods": "Methods",
    "experiments": "Experiments",
    "evaluation": "Evaluation",
    "results": "Results",
    "discussion": "Discussion",
    "limitations": "Limitations",
    "ethics": "Ethics",
    "conclusion": "Conclusion",
}
SENSITIVE_TAIL_HEADINGS = {
    "acknowledgment",
    "acknowledgments",
    "references",
    "bibliography",
    "authorcontributions",
    "abouttheauthors",
}

def is_abstract_heading(line: str) -> bool:
    return compact_letters(line).startswith("abstract")


def is_introduction_heading(line: str) -> bool:
    compact = compact_letters(line)
    return compact.startswith("introduction") or compact.startswith("1introduction")


def is_status_line(line: str) -> bool:
    normalized = normalize_line(line)
    return bool(
        ANONYMOUS_RE.search(normalized)
        or any(pattern.search(normalized) for pattern in STATUS_PATTERNS)
        or re.fullmatch(r"(?:ICLR|ICML|NeurIPS)\s*20\d{2}", normalized, re.IGNORECASE)
    )


def looks_like_author_line(line: str, next_line: str = "") -> bool:
    raw = LINE_NUMBER_RE.sub("", line).strip()
    normalized = normalize_line(raw)
    if not normalized:
        return False
    if ANONYMOUS_RE.search(normalized) or EMAIL_RE.search(normalized):
        return True
    if AUTHOR_DISCLOSURE_RE.search(normalized):
        return True
    if AFFILIATION_RE.search(normalized) and len(normalized.split()) <= 24:
        return True
    if re.search(r"\b(?:and|&)\b", normalized) and normalized.count(",") >= 1:
        return True
    superscript_like = re.findall(r"\b[A-ZÀ-Ý][A-Za-zÀ-ÿ'’.\-]*\d+(?:,\s*\d+)*\b", normalized)
    if len(superscript_like) >= 2:
        return True
    columns = [part for part in re.split(r"\s{2,}", raw) if part.strip()]
    name_columns = [
        part
        for part in columns
        if 1 < len(normalize_line(part).split()) <= 5
        and sum(token[:1].isupper() for token in normalize_line(part).split()) >= 2
    ]
    if len(name_columns) >= 2:
        return True
    words = normalized.split()
    next_normalized = normalize_line(next_line)
    if (
        2 <= len(words) <= 6
        and sum(word[:1].isupper() for word in words) >= max(2, len(words) - 1)
        and (AFFILIATION_RE.search(next_normalized) or EMAIL_RE.search(next_normalized))
    ):
        return True
    return False


def pdf_metadata_title(pdf_path: Path) -> str:
    try:
        proc = subprocess.run(
            ["pdfinfo", str(pdf_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return ""
    for line in proc.stdout.splitlines():
        if line.lower().startswith("title:"):
            return normalize_line(line.split(":", 1)[1])
    return ""


def valid_title(title: str) -> bool:
    words = normalize_line(title).split()
    if not (3 <= len(words) <= 32):
        return False
    if is_status_line(title) or EMAIL_RE.search(title) or AFFILIATION_RE.search(title):
        return False
    if looks_like_author_line(title):
        return False
    generic = {"untitled", "anonymous submission", "paper", "manuscript"}
    return normalize_line(title).lower() not in generic


def title_from_layout(layout_text: str, fallback: str, pdf_path: Path) -> str:
    metadata_title = pdf_metadata_title(pdf_path)
    if valid_title(metadata_title):
        return metadata_title

    first_page = layout_text.split("\f", 1)[0]
    lines = first_page.splitlines()
    abstract_index = next((i for i, line in enumerate(lines) if is_abstract_heading(line)), len(lines))
    candidates = lines[:abstract_index]
    title_lines: list[str] = []
    started = False
    for index, line in enumerate(candidates):
        title_line = ANONYMOUS_RE.sub("", line)
        normalized = normalize_line(title_line)
        next_line = candidates[index + 1] if index + 1 < len(candidates) else ""
        if not normalized:
            if started and title_lines:
                break
            continue
        if STANDALONE_NUMBER_RE.fullmatch(normalized) or is_status_line(normalized):
            continue
        if looks_like_author_line(title_line, next_line):
            if started:
                break
            continue
        if not started:
            started = True
        title_lines.append(normalized)
        if len(" ".join(title_lines).split()) >= 32:
            break
    title = normalize_line(" ".join(title_lines)).strip(" -")
    if valid_title(title):
        return title
    fallback = normalize_line(fallback)
    if valid_title(fallback):
        return fallback
    return safe_stem(pdf_path.stem).replace("_", " ")


def extract_layout_text(pdf_path: Path) -> str:
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
        if len(proc.stdout.split()) >= 300:
            return proc.stdout
    except Exception:
        pass
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return "\f".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise RuntimeError(f"Could not extract layout-preserving text from {pdf_path}: {exc}") from exc

def extract_reading_text(pdf_path: Path) -> str:
    """Extract in reading order so two-column footers do not merge into body text."""
    try:
        proc = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
        if len(proc.stdout.split()) >= 300:
            return proc.stdout
    except Exception:
        pass
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return "\f".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise RuntimeError(f"Could not extract reading-order text from {pdf_path}: {exc}") from exc


def pdf_metadata_authors(pdf_path: Path) -> list[str]:
    try:
        proc = subprocess.run(
            ["pdfinfo", str(pdf_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return []
    value = ""
    for line in proc.stdout.splitlines():
        if line.lower().startswith("author:"):
            value = normalize_line(line.split(":", 1)[1])
            break
    if not value or ANONYMOUS_RE.search(value):
        return []
    return [part.strip() for part in re.split(r"\s*;\s*|\s*,\s*(?=[A-ZÀ-Ý])|\s+and\s+", value) if part.strip()]


def author_names_from_layout(layout_text: str, pdf_path: Path) -> list[str]:
    names = pdf_metadata_authors(pdf_path)
    first_page = layout_text.split("\f", 1)[0]
    lines = first_page.splitlines()
    abstract_index = next((i for i, line in enumerate(lines) if is_abstract_heading(line)), len(lines))
    for index, raw_line in enumerate(lines[:abstract_index]):
        next_line = lines[index + 1] if index + 1 < abstract_index else ""
        normalized = normalize_line(raw_line)
        if (
            not normalized
            or is_status_line(normalized)
            or EMAIL_RE.search(normalized)
            or AFFILIATION_RE.search(normalized)
            or not looks_like_author_line(raw_line, next_line)
        ):
            continue
        for part in re.split(r"\s{2,}", raw_line.strip()):
            part = re.sub(r"(?<=[A-Za-zÀ-ÿ])\s*\d+(?:\s*,\s*\d+)*[*∗†‡]?", "", part)
            words = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’.-]*", part)
            if 2 <= len(words) <= 6 and sum(word[:1].isupper() for word in words) >= 2:
                names.append(" ".join(words))
    return list(dict.fromkeys(name for name in names if 2 <= len(name.split()) <= 6))


def affiliation_fragments_from_layout(layout_text: str) -> list[str]:
    """Discover first-page author-affiliation columns without treating body mentions as leaks."""
    first_page = layout_text.split("\f", 1)[0]
    fragments: list[str] = []
    for raw_line in first_page.splitlines():
        for part in re.split(r"\s{2,}", raw_line.strip()):
            normalized = normalize_line(part)
            words = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ.'-]*", normalized)
            if len(words) < 2:
                continue
            capitalized = sum(word[:1].isupper() for word in words)
            address_like = bool(
                AFFILIATION_RE.search(normalized)
                and normalized.count(",") >= 2
                and len(words) <= 30
                and capitalized >= max(3, len(words) // 2)
                and words[-1][:1].isupper()
            )
            signature = (
                LAYOUT_AFFILIATION_START_RE.search(normalized)
                or AFFILIATION_FOOTNOTE_RE.search(normalized)
                or AUTHOR_DISCLOSURE_RE.search(normalized)
                or EMAIL_RE.search(normalized)
                or address_like
            )
            if signature:
                fragments.append(normalized)
    return list(dict.fromkeys(fragments))


def affiliation_fragment_key(fragment: str) -> str:
    normalized = normalize_line(fragment)
    words = re.findall(r"[A-Za-zÀ-ÿ0-9]+", normalized.lower())
    if normalized.rstrip().endswith("-") and words:
        words = words[:-1]
    return " ".join(words)


def matches_layout_affiliation_fragment(line: str, fragments: list[str]) -> bool:
    line_key = affiliation_fragment_key(line)
    if not line_key:
        return False
    for fragment in fragments:
        fragment_key = affiliation_fragment_key(fragment)
        fragment_words = len(fragment_key.split())
        if fragment_words >= 3 and fragment_key in line_key:
            return True
        if fragment_words == 2 and fragment_key == line_key:
            return True
    return False


def author_name_patterns(author_names: list[str]) -> list[re.Pattern[str]]:
    patterns: list[re.Pattern[str]] = []
    for name in author_names:
        words = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’.-]*", name)
        if len(words) >= 2:
            patterns.append(re.compile(r"\b" + r"\s+".join(map(re.escape, words)) + r"\b", re.IGNORECASE))
    return patterns


def redact_author_names(text: str, author_names: list[str]) -> tuple[str, int]:
    redacted = text
    hits = 0
    for pattern in author_name_patterns(author_names):
        redacted, count = pattern.subn("[redacted author]", redacted)
        hits += count
    return redacted, hits

def strip_status_phrases(line: str) -> tuple[str, int]:
    output = line
    hits = 0
    output, count = ANONYMOUS_RE.subn("", output)
    hits += count
    for pattern in STATUS_PATTERNS:
        output, count = pattern.subn("", output)
        hits += count
    return output, hits


def sanitize_layout_text(
    layout_text: str,
    author_names: list[str],
    affiliation_fragments: list[str] | None = None,
) -> tuple[str, dict[str, int]]:
    pages = layout_text.split("\f")
    counts: Counter[str] = Counter()
    affiliation_fragments = affiliation_fragments or []
    kept_lines: list[str] = []
    stopped_at_sensitive_section = False
    for page_index, page in enumerate(pages):
        lines = page.splitlines()
        content_index = next(
            (i for i, line in enumerate(lines) if is_abstract_heading(line) or is_introduction_heading(line)),
            0,
        )
        for line_index, raw_line in enumerate(lines):
            if page_index == 0 and line_index < content_index:
                if normalize_line(raw_line):
                    counts["identity_header_lines_removed"] += 1
                continue
            if page_index == 0 and matches_layout_affiliation_fragment(raw_line, affiliation_fragments):
                counts["layout_affiliation_lines_removed"] += 1
                continue
            line = LINE_NUMBER_RE.sub("", raw_line)
            normalized = normalize_line(line)
            if not normalized or STANDALONE_NUMBER_RE.fullmatch(normalized):
                kept_lines.append("")
                continue
            if REFERENCE_HEADING_RE.fullmatch(normalized) or compact_letters(normalized) in SENSITIVE_TAIL_HEADINGS:
                counts["sensitive_tail_sections_removed"] += 1
                stopped_at_sensitive_section = True
                break
            line, status_hits = strip_status_phrases(line)
            counts["status_phrases_removed"] += status_hits
            if page_index == 0 and (affiliation_match := AFFILIATION_FOOTNOTE_RE.search(line)):
                prefix = line[: affiliation_match.start()]
                if LOCATION_ONLY_RE.fullmatch(normalize_line(prefix)):
                    prefix = ""
                line = prefix
                counts["affiliation_footer_fragments_removed"] += 1
            if disclosure_match := AUTHOR_DISCLOSURE_RE.search(line):
                line = line[: disclosure_match.start()]
                counts["author_disclosure_fragments_removed"] += 1
            if not normalize_line(line):
                continue
            if EMAIL_RE.search(line):
                if page_index == 0 or len(normalize_line(line).split()) <= 30:
                    counts["email_lines_removed"] += 1
                    continue
                line, email_hits = EMAIL_RE.subn("", line)
                counts["email_addresses_removed"] += email_hits
            line, url_hits = URL_RE.subn("", line)
            counts["urls_removed"] += url_hits
            normalized = normalize_line(line)
            if not normalized:
                continue
            if AUTHOR_DISCLOSURE_RE.search(normalized):
                counts["author_disclosure_lines_removed"] += 1
                continue
            kept_lines.append(CANONICAL_SECTION_HEADINGS.get(compact_letters(line), line))
        if stopped_at_sensitive_section:
            break
    sanitized = clean_text("\n".join(kept_lines))
    sanitized, post_join_status_hits = strip_status_phrases(sanitized)
    counts["status_phrases_removed"] += post_join_status_hits
    sanitized, post_join_url_hits = URL_RE.subn("", sanitized)
    counts["urls_removed"] += post_join_url_hits
    tail_matches = [
        match
        for pattern in [ACK_RE]
        if (match := pattern.search(sanitized))
    ]
    if tail_matches:
        first_tail = min(tail_matches, key=lambda match: match.start())
        sanitized = sanitized[: first_tail.start()].strip()
        counts["sensitive_tail_sections_removed"] += 1
    sanitized, author_hits = redact_author_names(sanitized, author_names)
    counts["author_name_mentions_removed"] += author_hits
    return sanitized, dict(counts)


def scan_packet(
    packet: str,
    author_names: list[str],
    affiliation_fragments: list[str] | None = None,
) -> dict[str, int]:
    affiliation_fragments = affiliation_fragments or []
    normalized = clean_text(packet)
    return {
        "email_hits": len(EMAIL_RE.findall(normalized)),
        "status_hits": sum(len(pattern.findall(normalized)) for pattern in STATUS_PATTERNS),
        "anonymous_author_hits": len(ANONYMOUS_RE.findall(normalized)),
        "acknowledgment_hits": len(ACK_RE.findall(normalized)),
        "author_disclosure_hits": len(AUTHOR_DISCLOSURE_RE.findall(normalized)),
        "url_hits": len(URL_RE.findall(normalized)),
        "institution_reference_hits": len(AFFILIATION_RE.findall(normalized)),
        "author_name_hits": sum(len(pattern.findall(normalized)) for pattern in author_name_patterns(author_names)),
        "layout_affiliation_hits": int(matches_layout_affiliation_fragment(normalized, affiliation_fragments)),
    }


def read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def write_manifest(path: Path, rows: list[dict[str, Any]], original_fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys([*MANIFEST_COLUMNS, *original_fields, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_pdf(row: dict[str, str], paper_root: Path) -> Path:
    raw = str(row.get("pdf_path", "")).strip()
    if not raw:
        raise ValueError(f"Manifest row {row.get('paper_id', '')} has no pdf_path.")
    path = Path(raw)
    path = path if path.is_absolute() else paper_root / path
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def relative_to_root(path: Path, paper_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(paper_root.resolve()))
    except ValueError as exc:
        raise ValueError(f"Sanitized artifact must live under {paper_root}: {path}") from exc


def balanced_semantic_subset(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    subset: list[dict[str, Any]] = []
    for venue in ["ICLR", "NEURIPS", "ICML"]:
        for decision in ["accepted", "rejected"]:
            choices = [
                dict(row)
                for row in rows
                if str(row.get("venue", "")).upper() == venue
                and str(row.get("decision_label", "")).lower() == decision
            ][:2]
            if len(choices) != 2:
                raise ValueError(f"Expected two sanitized {venue} {decision} papers, found {len(choices)}.")
            subset.extend(choices)
    return subset


def main() -> None:
    args = parse_args()
    rows, original_fields = read_manifest(args.manifest_path)
    if len(rows) != args.expected_papers:
        raise ValueError(
            f"Expected {args.expected_papers} source manifest rows, found {len(rows)} in {args.manifest_path}."
        )
    args.packet_dir.mkdir(parents=True, exist_ok=True)
    args.full_text_dir.mkdir(parents=True, exist_ok=True)
    sanitized_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for row in rows:
        paper_id = str(row["paper_id"])
        pdf_path = resolve_pdf(row, args.paper_root)
        layout_text = extract_layout_text(pdf_path)
        reading_text = extract_reading_text(pdf_path)
        author_names = author_names_from_layout(layout_text, pdf_path)
        affiliation_fragments = affiliation_fragments_from_layout(layout_text)
        title = title_from_layout(layout_text, str(row.get("title", "")), pdf_path)
        sanitized_text, removal_counts = sanitize_layout_text(
            reading_text,
            author_names,
            affiliation_fragments,
        )
        if len(sanitized_text.split()) < 500:
            raise ValueError(f"Sanitized scientific text is unexpectedly short for {paper_id}.")
        packet = packet_from_text(sanitized_text, title, args.packet_words)
        packet_path = args.packet_dir / f"{safe_stem(paper_id)}.md"
        text_path = args.full_text_dir / f"{safe_stem(paper_id)}.txt"
        packet_path.write_text(packet + "\n", encoding="utf-8")
        text_path.write_text(sanitized_text + "\n", encoding="utf-8")

        scan = scan_packet(packet, author_names, affiliation_fragments)
        high_risk_hits = sum(
            scan[key] for key in BLOCKING_SCAN_KEYS
        )
        sanitized_row = dict(row)
        sanitized_row["title"] = title
        sanitized_row["packet_path"] = relative_to_root(packet_path, args.paper_root)
        sanitized_row["full_text_path"] = relative_to_root(text_path, args.paper_root)
        prior_note = str(row.get("contamination_notes", "")).strip()
        sanitized_row["contamination_notes"] = (
            prior_note + " Packet regenerated from locally sanitized scientific text; see sanitization audit."
        ).strip()
        sanitized_rows.append(sanitized_row)
        audit_rows.append(
            {
                "paper_id": paper_id,
                "venue": row.get("venue", ""),
                "decision_label": row.get("decision_label", ""),
                "title": title,
                "author_identity_candidates": len(author_names),
                "source_pdf": str(pdf_path),
                "source_pdf_sha256": sha256_path(pdf_path),
                "sanitized_text_path": str(text_path),
                "sanitized_packet_path": str(packet_path),
                "sanitized_packet_sha256": sha256_path(packet_path),
                "sanitized_text_words": len(sanitized_text.split()),
                "packet_words": len(packet.split()),
                **removal_counts,
                **scan,
                "high_risk_hits": high_risk_hits,
                "strict_pass": high_risk_hits == 0,
            }
        )

    write_manifest(args.output_manifest, sanitized_rows, original_fields)
    write_manifest(
        args.semantic_subset_manifest,
        balanced_semantic_subset(sanitized_rows),
        original_fields,
    )
    args.audit_csv.parent.mkdir(parents=True, exist_ok=True)
    audit_fields = list(dict.fromkeys(key for row in audit_rows for key in row))
    with args.audit_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=audit_fields)
        writer.writeheader()
        writer.writerows(audit_rows)
    failures = [row for row in audit_rows if not row["strict_pass"]]
    summary = {
        "source_manifest": str(args.manifest_path),
        "sanitized_manifest": str(args.output_manifest),
        "packet_schema": [
            "title",
            "abstract",
            "contribution summary",
            "method summary",
            "experiments summary",
            "limitations and ethics summary",
        ],
        "packet_word_cap": args.packet_words,
        "n_papers": len(audit_rows),
        "strict_passes": len(audit_rows) - len(failures),
        "strict_failures": len(failures),
        "failed_paper_ids": [row["paper_id"] for row in failures],
        "blocking_hit_totals": {
            key: int(sum(int(row.get(key, 0)) for row in audit_rows))
            for key in BLOCKING_SCAN_KEYS
        },
        "removed_totals": {
            key: int(sum(int(row.get(key, 0)) for row in audit_rows))
            for key in sorted({key for row in audit_rows for key in row if key.endswith("_removed")})
        },
        "audit_definition": {
            "blocking": [
                "email",
                "publication/submission/decision status",
                "anonymous-author header and discovered full author names",
                "numbered affiliation/correspondence and proceedings footers",
                "acknowledgment/author-disclosure language",
                "URLs",
            ],
            "reported_nonblocking": [
                "generic institution references in scientific content; these are not treated as author affiliations",
            ],
        },
    }
    args.audit_json.parent.mkdir(parents=True, exist_ok=True)
    args.audit_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(sanitized_rows)} sanitized packets and manifest to {args.output_manifest}; "
        f"strict audit passes={summary['strict_passes']}, failures={summary['strict_failures']}."
    )
    if args.strict and failures:
        raise SystemExit(
            "Sanitization audit failed for: " + ", ".join(str(row["paper_id"]) for row in failures)
        )


if __name__ == "__main__":
    main()

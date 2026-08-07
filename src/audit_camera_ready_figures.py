from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any


BLOCKING_PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "paper_identifier_or_title_slug": re.compile(r"\b\d{4,6}_[A-Za-z][A-Za-z0-9_]{4,}\b"),
    "absolute_workspace_path": re.compile(r"/(?:scratch|home)/[^\s]+"),
    "contamination_warning": re.compile(
        r"(?:packet sanitation is pending|does not repair packet-content leakage)",
        re.I,
    ),
    "submission_status": re.compile(
        r"\b(?:accepted for|rejected (?:from|by)|under review at|decision:\s*(?:accept|reject))\b",
        re.I,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit rendered camera-ready PDFs for visible identity/status leakage."
    )
    parser.add_argument(
        "--figure_dir",
        type=Path,
        default=Path("figures/camera_ready_pdf"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("figures/camera_ready_figure_manifest.json"),
    )
    parser.add_argument(
        "--out_path",
        type=Path,
        default=Path("figures/camera_ready_figure_audit.json"),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pdf_text(path: Path) -> str:
    completed = subprocess.run(
        ["pdftotext", str(path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_outputs = manifest.get("outputs_sha256", {})
    if not expected_outputs:
        raise ValueError("Figure manifest contains no rendered outputs.")

    records: list[dict[str, Any]] = []
    for recorded_path, recorded_hash in sorted(expected_outputs.items()):
        path = Path(recorded_path)
        if path.parent.resolve() != args.figure_dir.resolve():
            raise ValueError(f"Manifest output is outside the requested figure directory: {path}")
        if not path.exists():
            raise FileNotFoundError(path)
        actual_hash = sha256(path)
        text = pdf_text(path)
        hits = {
            label: sorted(set(match.group(0) for match in pattern.finditer(text)))
            for label, pattern in BLOCKING_PATTERNS.items()
        }
        hits = {label: values for label, values in hits.items() if values}
        records.append(
            {
                "path": path.as_posix(),
                "sha256": actual_hash,
                "manifest_hash_matches": actual_hash == recorded_hash,
                "blocking_hits": hits,
                "strict_pass": actual_hash == recorded_hash and not hits,
            }
        )

    failures = [record for record in records if not record["strict_pass"]]
    audit = {
        "n_figures": len(records),
        "strict_passes": len(records) - len(failures),
        "strict_failures": len(failures),
        "records": records,
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if failures:
        labels = ", ".join(record["path"] for record in failures)
        raise ValueError(f"Camera-ready figure leakage/integrity audit failed: {labels}")
    print(f"Figure audit passed: {len(records)}/{len(records)} rendered PDFs.")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


RUN_SPEC_KEYS = [
    "models",
    "conditions",
    "families",
    "strengths",
    "seeds",
    "max_papers",
    "manifest_path",
    "paper_packet_words",
    "steering_scope",
    "norm_mode",
    "temperature",
    "top_p",
    "max_new_tokens",
    "generation_max_length",
]


def assert_resume_compatible(
    out_dir: Path,
    results_path: Path,
    current_args: dict[str, Any],
    current_packet_info: list[dict[str, Any]],
) -> None:
    """Prevent a resumed steering CSV from mixing packets or run specifications."""
    if not results_path.exists():
        return
    config_path = out_dir / "steering_config.json"
    if not config_path.exists():
        raise ValueError(
            f"Cannot safely resume {results_path}: steering_config.json is missing. "
            "Use a fresh output directory."
        )
    prior = json.loads(config_path.read_text(encoding="utf-8"))
    prior_args = prior.get("args", {})
    mismatched_spec = {
        key: {"prior": prior_args.get(key), "current": current_args.get(key)}
        for key in RUN_SPEC_KEYS
        if prior_args.get(key) != current_args.get(key)
    }
    prior_hashes = {
        str(row.get("paper_id", "")): str(row.get("packet_sha256", ""))
        for row in prior.get("packet_info", [])
        if not row.get("extraction_failed")
    }
    current_hashes = {
        str(row.get("paper_id", "")): str(row.get("packet_sha256", ""))
        for row in current_packet_info
        if not row.get("extraction_failed")
    }
    if mismatched_spec or prior_hashes != current_hashes or not all(prior_hashes.values()):
        raise ValueError(
            "Refusing to resume steering with a changed/unaudited run specification or "
            "packet set. Use a fresh output directory. "
            f"spec_mismatches={mismatched_spec}, "
            f"prior_packet_hashes={len(prior_hashes)}, "
            f"current_packet_hashes={len(current_hashes)}"
        )

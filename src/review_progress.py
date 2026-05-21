from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show review-bias run progress from saved files.")
    parser.add_argument("--out_dir", type=str, default="outputs/review_bias")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    plan = load_json(out_dir / "review_run_plan.json")
    reviews_dir = out_dir / "reviews"
    activations_dir = out_dir / "activations"
    review_files = sorted(reviews_dir.glob("*.json")) if reviews_dir.exists() else []
    affect_files = sorted(activations_dir.glob("*_affect_rows.json")) if activations_dir.exists() else []
    models = plan.get("models") or []
    expected_total = int(plan.get("total_expected_reviews") or 0)

    print(f"Review-bias progress: {out_dir}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if plan:
        print(
            f"Plan: {plan.get('n_papers')} papers x {plan.get('n_conditions')} conditions x "
            f"{plan.get('n_seeds')} seeds x {plan.get('n_models')} models = {expected_total} reviews"
        )
    else:
        print("Plan: review_run_plan.json not found yet")

    completed = len(review_files)
    pct = (100.0 * completed / expected_total) if expected_total else 0.0
    print(f"Completed review JSONs: {completed}" + (f" / {expected_total} ({pct:.2f}%)" if expected_total else ""))
    print(f"Completed affect JSONs: {len(affect_files)}")

    if models:
        per_model_expected = expected_total // max(len(models), 1) if expected_total else 0
        print("\nPer model:")
        for model in models:
            n = sum(1 for path in review_files if path.name.startswith(f"{model}_"))
            p = (100.0 * n / per_model_expected) if per_model_expected else 0.0
            print(f"  {model:12s} {n:5d}" + (f" / {per_model_expected} ({p:6.2f}%)" if per_model_expected else ""))

    if review_files:
        latest = max(review_files, key=lambda path: path.stat().st_mtime)
        print(f"\nLatest review: {latest.name}")
        print(f"Latest mtime:  {datetime.fromtimestamp(latest.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()

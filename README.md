# Reproducibility Materials

This folder contains the reproducibility materials for the review-bias and affect-steering experiments.

## Contents

- `src/`: source code needed to regenerate prompts, run review-bias generation,
  run affect-vector extraction/validation, run steering, and analyze outputs.
- `scripts/`: shell entry points used for the main review-bias and vector runs.
- `config/`: emotion-family definitions used in analysis.
- `data/`: affect-vector train/validation data, neutral data, topic/emotion
  references, paper manifest, and paper review packets.
- `metadata/`: prompt/metadata settings, model configs, run plans, readout
  settings, and release plan.
- `results/review_bias/`: essential raw and summarized review-bias tables.
- `results/steering/`: essential raw and summarized steering outputs.

## Key Reproducibility Files

- Full rendered review prompts: `results/review_bias/all_reviews.csv`
  (`system_prompt`, `user_prompt`, and `full_prompt` columns).
- Metadata templates and rendered condition text: `metadata/condition_metadata.json`
  and `metadata/prompts_and_settings.md`.
- Seeds, model IDs, and run size: `metadata/review_run_plan.json`,
  `metadata/reviewer_model_configs.json`, and
  `results/steering/steering_config.json`.
- Decoding settings: `metadata/experiment_settings.json`.
- Paper inputs: `data/paper_packets/*.md` and `data/papers/papers_manifest.csv`.

## External and Regenerable Materials

- Original PDFs under `data/papers/accepted` and `data/papers/rejected`.
- Hidden-state caches, activation tensors, vector-grid caches, and figures.
- Notebooks and `__pycache__` files.
- Local environments such as `.venv`.

The release includes the code, prompts, settings, paper packets, and raw tabular outputs needed for audit and rerun.

## Basic Commands

Install dependencies in a fresh environment:

```bash
pip install -r requirements.txt
```

Run the review-bias benchmark from this folder after restoring/placing any
required external PDFs referenced by `data/papers/papers_manifest.csv`:

```bash
bash scripts/run_review_bias.sh --models llama31_8b qwen3_14b gpt_oss_20b --seeds 3
```

Analyze existing review-bias outputs:

```bash
python src/analyze_review_bias.py --input_dir results/review_bias
python src/make_results_report.py --input_dir results/review_bias --out_path results_report_for_gpt.md
```

Run steering from regenerated vectors and paper packets:

```bash
python src/run_steering_experiment.py --models llama31_8b qwen3_14b gpt_oss_20b --conditions blind_no_metadata --seeds 0 1 --out_dir results/steering
```

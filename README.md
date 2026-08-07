# The Effects of Functional Emotions on LLM-Based Paper Review

Minimal reproducibility release for the AIES/AAAI 2026 camera-ready paper by
Pedro Bento, Yan Aquino, Arthur Chagas, Arthur Buzelin, Lucas Dayrell,
Gisele Pappa, Virgilio Almeida, and Wagner Meira Jr.

This artifact contains the authoritative sanitized 60-paper experiment—not the
earlier 20-paper or pre-sanitization runs. It is intentionally limited to the
inputs, structured outputs, statistical tables, manuscript figures, and source
code needed to audit or reproduce the reported analyses.

## What is included

- `data/papers/sanitized_packets/`: 60 scientific-content-only packets, capped
  at 1,700 words.
- `data/papers/papers_manifest_sanitized.csv`,
  `sanitization_audit.csv`, and `sanitization_summary.json`: corpus balance,
  packet provenance, and the blocking leakage audit (60/60 strict passes).
- `outputs/review_bias_expanded_sanitized/`: all 8,100 structured behavioral
  outcomes and the 121,500 exact-emotion/five-family readouts used in the paper.
- `outputs/steering_gpt_oss_60papers_sanitized/`: all 4,200 GPT-OSS steering
  cells, matched effects, run configuration, and parse status.
- `outputs/model_affect_vectors/`: the three selected model-specific vector
  bundles and compact held-out validation/provenance summaries.
- `results/sanitized_camera_ready/`: paper-clustered estimates, confidence
  intervals, FDR results, leave-one-out analyses, heterogeneity tests, affect–
  output associations, and confirmatory steering tables.
- `figures/`: exactly the five final manuscript figure PDFs.
- `src/`, `scripts/`, and `notebooks/`: the minimal experiment, analysis,
  token-diagnostic, and figure-generation code.
- `CHECKSUMS.sha256`: SHA-256 integrity records for every released file.

The structured review table excludes generated summaries, free-text strengths
and weaknesses, full prompts, and raw model completions. Those fields are not
used by the camera-ready analyses. Hidden-state caches, model checkpoints,
source PDFs, extracted full texts, legacy runs, optional diagnostics, and
superseded manuscript notes are also excluded.

## Experimental design

The behavioral grid holds each packet fixed while crossing:

- 60 papers: 10 accepted and 10 rejected from each of ICLR, NeurIPS, and ICML;
- 15 conditions: blind baseline, six country cues, three institution tiers,
  four named-AI polishing declarations, and an explicit no-AI declaration;
- three reviewer models: Llama-3.1-8B-Instruct, Qwen3-14B, and GPT-OSS-20B;
- seeds 0, 1, and 2.

The locked affect readout is the final token of the user prompt at layers 29
(Llama), 39 (Qwen), and 16 (GPT-OSS). The main panel contains ten exact
directions grouped into five families. The GPT-OSS confirmatory steering grid
uses the blind condition, five families, seven strengths from -2 to 2, and two
seeds.

All main comparisons are within-paper, within-model, within-seed deltas against
the blind baseline. Confidence intervals use 4,000 paper-cluster bootstrap
draws stratified by venue. The release also includes the reported FDR families,
leave-one-paper/venue/model checks, model and venue heterogeneity, and
paper-clustered affect–output associations.

## Validate the release

Python 3.12 was used for the camera-ready run.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/validate_release.py
```

The validator checks file integrity, packet/audit counts, experimental grid
cardinality, identity-key uniqueness, parse coverage, locked affect layers,
steering coverage, vector bundles, and the five figure PDFs.

## Recompute the statistical tables

```bash
bash scripts/reproduce_statistics.sh
```

This writes fresh tables to `reproduced_results/` and diagnostics to
`reproduced_figures/`, leaving the released reference tables untouched. It then
compares the recomputed core tables with the released versions.

## Regenerate the five manuscript figures

```bash
MPLBACKEND=Agg .venv/bin/jupyter nbconvert \
  --to notebook --execute --inplace notebooks/plots.ipynb \
  --ExecutePreprocessor.kernel_name=python3 \
  --ExecutePreprocessor.timeout=1200

MPLBACKEND=Agg .venv/bin/jupyter nbconvert \
  --to notebook --execute --inplace \
  notebooks/metadata_token_emotion_highlights_top10_per_model.ipynb \
  --ExecutePreprocessor.kernel_name=python3 \
  --ExecutePreprocessor.timeout=1200

MPLBACKEND=Agg .venv/bin/jupyter nbconvert \
  --to notebook --execute --inplace notebooks/steering_results_analysis.ipynb \
  --ExecutePreprocessor.kernel_name=python3 \
  --ExecutePreprocessor.timeout=1200
```

Ghostscript is required for final PDF post-processing. The plotting code keeps
vector graphics, converts text to outlines, and converts colors to CMYK.
Consequently, `pdffonts figures/*.pdf` should show an empty font table.

## Rerun the model experiments

The selected vector bundles and sanitized packets are already included. The
behavioral and steering runs require access to the three Hugging Face models
and suitable GPU resources:

```bash
bash scripts/run_behavioral_experiment.sh
bash scripts/run_gpt_oss_steering_60papers.sh \
  --manifest_path data/papers/papers_manifest_sanitized.csv
```

To rebuild the vectors from the included affect datasets:

```bash
bash scripts/build_model_affect_vectors.sh \
  --models llama31_8b qwen3_14b gpt_oss_20b
```

The paper source PDFs are not redistributed. `src/sanitize_paper_packets.py` is
included to document and audit the sanitization procedure; rebuilding packets
from scratch requires the original local PDFs. The released packets and their
SHA-256 hashes are sufficient to reproduce the reported model runs exactly.

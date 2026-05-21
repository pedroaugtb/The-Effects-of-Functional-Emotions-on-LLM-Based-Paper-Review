# Code and Data Release Plan

## Release Now

- Publish this `release_materials/` folder as the paper reproducibility materials.
- Include all files currently present in the folder.
- Keep `results/review_bias/all_reviews.csv` because it contains the rendered
  full prompts and raw generations.
- Keep `results/review_bias/all_affect_scores.csv` because it contains the
  affect readout table used for downstream summaries.
- Keep `results/steering/steering_reviews.jsonl` because it contains raw
  steering generations.

## External and Regenerable Materials

- Original PDFs, unless each source license/venue policy allows redistribution.
- Hidden-state caches, `.pt` activation files, and vector-grid caches.
- Generated figures and notebooks.
- Local virtual environments, package caches, and `__pycache__` directories.

## Before Public Archival

1. Add a top-level license file chosen by the project owner.
2. Add any required citation or data-use notes for external paper packets.
3. If original PDFs are not redistributable, release the manifest and paper review packets, and document where users can obtain the source papers.
4. Record exact Hugging Face snapshot revisions for the three model IDs if the
   run environment has them available.
5. Optionally add checksums for the large CSV/JSONL result files.

## Suggested Archive Layout

```text
release_materials/
  README.md
  requirements.txt
  src/
  scripts/
  config/
  data/
  metadata/
  results/
```

This package contains the prompts, settings, paper inputs, source code, and raw tabular outputs used for the paper. Large regenerable tensors are documented but not included.

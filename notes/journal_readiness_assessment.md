# PINC journal readiness assessment (internal)

**Date:** 2026-06-26  
**Status:** Improved for computational-biology submission; not Nature-tier ready.

## Current state

The manuscript now includes six main figures (plus PR-sensitivity), complete references
[23�48], a two-dataset holdout evaluation (DGL PPI + yeast STRING subnetwork), and an
expanded five-module / five-seed biological case study. Downstream function-prediction
effects remain modest; preferential attachment remains stronger on recall/AP/AUC. PINC
is positioned as a conservative robustness-testing tool, not a discovery method.

This is **not** ready for Nature-level journals because:

- Only **two** curated PPI graphs have completed full holdout pipelines (not 3+ with
  diverse organisms/annotation regimes).
- Downstream biological impact is small and honestly reported as such.
- STRING evaluation uses topological fallback features (no multilabel labels).
- BioGRID, IntAct, and HuRI remain **not run** (missing local files).

## Blocking requirements for high-rank submission

1. Complete holdout runs on **at least 2�3 additional** curated PPI datasets with
   documented features/labels (e.g., human BioGRID physical, IntAct, HuRI) once local
   data are obtained.
2. ~~Fix incomplete references [23�48].~~ **Done** (2026-06-26).
3. ~~Expand biological validation to 5+ modules/pathways.~~ **Done** (five modules,
   five seeds on DGL PPI).
4. ~~Add manuscript figures generated from `results/final/` CSVs.~~ **Done**.

## Suggested target paths

### Ambitious path

- Multi-dataset validation (human + yeast + one more interactome with labels).
- Downstream tasks beyond micro-F1/AUROC (e.g., module detection stability, pathway
  enrichment consistency with external databases).
- Target journals: *Nature Computational Science*, *Bioinformatics*, *PLOS Computational
  Biology* (methods + honest negative results).

### Conservative path

- Emphasize methodology, no-leakage protocol, same-edge-budget evaluation, and
  practitioner guidance (�when to use PINC vs preferential attachment�).
- Target journals: *Molecular Informatics*, *IEEE/ACM TCBB*, *BMC Bioinformatics*
  (methods/software note framing).

## Artifacts checklist

| Artifact | Path | Status |
|----------|------|--------|
| Figures (PDF/SVG) | `manuscript/figures/` | Generated from CSVs |
| Cross-dataset summary | `results/final/cross_dataset_summary.csv` | DGL + STRING |
| Module case study | `results/final/module_case_study_*.csv` | 5 modules � 5 seeds |
| Dataset status | `results/final/pinc_dataset_status.csv` | 2 completed, 3 not run |
| Compiled PDF | `manuscript/pinc_manuscript_revised.pdf` | Rebuild after edits |

## Do not overclaim

- Inserted nodes are **candidate protein-like insertions** for robustness testing.
- Module hit-rates are **module-level coherence**, not pathway-confirmed discovery.
- Copying baselines achieve trivially small feature MMD by reusing observed features.

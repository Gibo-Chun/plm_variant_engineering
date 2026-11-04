**English** | [中文（简体）](README.zh-CN.md)

---

# Reviewer-response analyses (TEM-1 temperature study)

Code and aggregate results produced while answering the reviewers of
*"Temperature-resolved in vivo kinetic landscapes guide AI-driven tailoring of enzyme performance"* (Vita, manuscript Vita-2026-0306).

Every analysis below maps to a reviewer comment; the scripts regenerate the
committed aggregate tables from the paper's deterministic splits and (for the
retraining experiments) from the frozen embedding caches.

## Layout

```text
reviewer_response/
├── scripts/                    Analysis, figure and validation scripts
├── results/
│   ├── tables/                 Aggregate metrics (CSV, plus one membership parquet)
│   ├── figures/                Publication-quality figure PDFs (PNG regenerable)
│   ├── predictions/            Per-variant canonical-split predictions (18 parquet files)
│   └── position_holdout_gradient/
│       ├── summary.csv                 Full gradient summaries (10/15/20 %)
│       ├── primary_summary.csv         Held-position-only primary slices
│       ├── metrics.csv                 Per-task/seed/fraction/head metrics
│       ├── non_plm/                    Matched non-PLM heads (8 methods)
│       ├── design.json, split_feasibility.csv, held_positions.csv, validation.json
│       └── README.md
└── results/target_specific_validation.json    Independent validation report
```

## Analyses and where they come from

| Reviewer comment | Question | Scripts | Bundled outputs |
| --- | --- | --- | --- |
| 2-16 | Non-PLM baselines vs frozen-PLM heads | `r16_baselines.py`, `r16_figure.py` | `review2_16_baselines_*` (tables + 3 figure PDFs) |
| 2-16 (extra) | Substitution-novelty holdout (all-seen / mixed / all-unseen) | `r16b_novel_holdout.py`, `r16b_figure.py` | `review2_16_novel_holdout_*` |
| 2-17 | Distance to the closest training variant | `r17_generalization.py`, `r17_hamming_mae.py`, `r17_figure.py` | `review2_17_hamming_*` |
| 2-17 | Position-held-out retraining, fixed 8k budget (10/15/20 %) | `prepare_position_gradient.py`, `r17_position_gradient.py`, `r17_nonplm_gradient.py`, `replay_nonplm_heads.py`, `canonicalize_nonplm_zero_features.py`, `r17_position_gradient_figure.py`, `r17_nonplm_gradient_figure.py`, `validate_position_gradient.py`, `validate_nonplm_gradient.py` | `results/position_holdout_gradient/`, `review2_17_position_holdout_*`, `review2_17_nonplm_*` |
| 2-18 | Novelty of the 12 validated variants; position-excluded recovery | `r18_novelty.py` | `review2_18_*` tables (Supplementary Tables S18-1 … S18-6) |
| 3-1 | Position coverage vs prediction error | `r31_coverage.py`, `r31_figure.py` | `review3_1_*` |
| 3-2 | Availability of the constituent single mutants | `r32_missing_mutations.py` | `review3_2_*` |
| 3-3 | Nested training sizes (1k / 2k / 4k / 8k) | `r33_nested_sizes.py` | `review3_3_*` |
| extra | Test-set observed-vs-predicted (SaProt-650M vs ESMC-600M) | `r34_test_pred_obs.py` | `review2_17_test_pred_obs_*` |
| data availability | Per-figure source-data CSVs | `export_figure_source_data.py` | `results/source_data/` (regenerate) |
| manuscript drafts | Supplementary figure drafts S16-1…4, Sxx17-1/2, S3-1, S3-3 | `make_manuscript_supp_figs.py` | regenerate |
| embeddings | Response/universe embeddings for the validated variants | `extract_response_embeddings.py`, `extract_universe_embeddings.py`, `extract_universe_dplm2.py` | `results/embeddings/` (regenerate) |

`validate_target_figures.py` re-checks the bundled tables and figure files
(metric recomputation from saved predictions, PDF text, coverage intervals).
It skips the raw-assay and handover checks when those files are not present.

## Paths and data

All paths are resolved in `scripts/review_common.py` from environment variables
(loaded from the repo-level `.env`, see `.env.example`):

| Variable | Meaning | Default |
| --- | --- | --- |
| `PLM_CONDITIONED_ROOT` | Conditioned-training root: 8k/16k manifests, embedding caches, `results/` | `reviewer_response/data/conditioned_training` |
| `PLM_TEM1_RAW_DIR` | Raw temperature-resolved assay directory (assay CSV, WT FASTA/CIF) | `reviewer_response/data/raw_temperature_TEM1` |
| `PLM_TEM1_LONG_CSV` | Long-format assay table used for the full-universe holdout | `$PLM_CONDITIONED_ROOT/TEM1_temperature_kinetics_long.csv` |
| `PLM_TEM1_RAW_CSV` | Raw assay CSV filename inside `PLM_TEM1_RAW_DIR` | `KV_g_filtered_30_delete2p_forAI.csv` |
| `PLM_SAPROT_MODEL_DIR` | SaProt-650M checkpoint (embedding extraction only) | `models/SaProt_650M_AF2` |
| `PLM_FOLDSEEK_BIN` | Foldseek executable (embedding extraction only) | `foldseek` |
| `PLM_DPLM_STRUCTURES_DIR` | DPLM-2 structure inputs (embedding extraction only) | `data/dplm_structures` |

The large input artefacts are **not redistributed** here: the raw assay table,
the long-format assay table, the conditioned manifests, the frozen-embedding
caches (`*.npz`), the fitted heads (`*.joblib`) and the per-configuration
predictions of the retraining experiment. The aggregate results they produce
are committed under `results/`.

## Reproducing

```bash
conda env create -f environment.yml        # repository root
conda activate plm_variant_engineering
cp .env.example .env                        # point PLM_* variables at your data

cd reviewer_response/scripts
python r16_baselines.py                     # tables + summaries
python r16_figure.py                        # figure PDFs/PNGs
python validate_target_figures.py           # independent checks
```

Each script is standalone and writes into `reviewer_response/results/`.
The retraining experiment additionally needs the frozen embedding caches; run
`prepare_position_gradient.py` → `r17_position_gradient.py` → `r17_nonplm_gradient.py`
in that order (see `results/position_holdout_gradient/README.md`).

## Notes and caveats

- All learned heads are ridge regressions on **frozen** PLM embeddings; no PLM is
  fine-tuned in this work.
- The canonical 8k/16k split is deterministic and sequence-disjoint; the
  position-held-out experiment reserves those validation/test sequences and
  samples fresh 8,000-variant training sets (3,600 active + 4,400 inactive).
- Position-held-out results are presented for **10 %, 15 % and 20 %** only:
  a 5 % holdout leaves too few exclusive held-position evaluation variants
  (6–28 test-only variants), and a larger holdout would materially shrink the
  retrained pool. The 5 % slice is retained in `metrics.csv`.
- Constant reference predictors (position-locked ridges, training-label
  mean/median) are **not rankable** on strictly held positions; their Spearman
  correlation and R² are reported as `NA`, never as zero.

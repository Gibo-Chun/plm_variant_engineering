# Analyses

Analyses of the TEM-1 temperature-resolved kinetics models described in the paper.
Each analysis reads the frozen PLM embedding caches and the deterministic
8k/16k data split, trains or reuses ridge heads, and writes aggregate metrics,
per-variant predictions, and vector plots. The analyses treat the reviewers'
requests as part of the study's evaluation: none of the folders or files below
are keyed to review comments.

## Layout

```text
analyses/
├── scripts/                     Analysis, plotting and validation scripts
├── results/
│   ├── metrics/                 Aggregate metrics (CSV) and distance membership (parquet)
│   ├── predictions/             Per-variant predictions of the deterministic split (parquet)
│   ├── plots/                   Vector plots (PDF), one file per target and analysis
│   ├── position_holdout/        Fixed-8k position-held-out retraining summaries
│   │   └── non_plm/             Matched non-PLM heads for the same manifests
│   └── validation_report.json   Independent validation of the bundled results
```

## Analyses

| Analysis | What it measures | Scripts | Results |
| --- | --- | --- | --- |
| Baseline comparison | Non-PLM baselines vs frozen-PLM heads | `baselines.py`, `plot_baselines.py` | `metrics/baselines_*`, `plots/baselines_*.pdf` |
| Substitution-novelty holdout | Prediction on variants whose constituent substitutions are all seen, partially seen, or all unseen | `holdout_substitution_novelty.py`, `plot_holdout_substitution_novelty.py` | `metrics/holdout_substitution_novelty_*`, `plots/holdout_substitution_novelty_*.pdf` |
| Distance stratification | Performance as a function of Hamming distance to the nearest training variant | `distance_stratification.py`, `distance_stratification_error.py`, `plot_distance_stratification.py` | `metrics/distance_bins*`, `metrics/distance_membership.parquet`, `plots/distance_bins_*.pdf` |
| Position-held-out retraining | Fixed 8,000-sequence heads with 10/15/20 % of positions excluded; matched full-reference and position-excluded heads for PLMs and non-PLM models | `prepare_position_holdout.py`, `position_holdout_plm_heads.py`, `position_holdout_nonplm_heads.py`, `canonicalize_zero_feature_predictions.py`, `plot_position_holdout.py`, `plot_position_holdout_nonplm.py`, `validate_position_holdout.py`, `validate_position_holdout_nonplm.py` | `results/position_holdout/`, `plots/position_holdout_*.pdf`, `plots/position_holdout_nonplm_*.pdf` |
| Variant novelty audit | Training provenance of the experimentally validated variants; recovery after excluding their positions | `variant_novelty_audit.py` | `metrics/novelty_audit.csv`, `metrics/constituent_single_mutants.csv`, `metrics/position_excluded_recovery.csv`, `metrics/recovery_endpoint_summary.csv`, `metrics/rank_*_summary.csv` |
| Position coverage | Training-position coverage vs prediction error | `position_coverage.py`, `plot_position_coverage.py` | `metrics/position_coverage*`, `plots/position_coverage_*.pdf` |
| Constituent single mutants | Availability of exact single-mutant measurements for the designed substitutions | `constituent_single_mutants.py` | `metrics/constituent_single_mutants_check.csv`, `metrics/positions_180_182_186_training_context.csv` |
| Training-size scaling | Nested 1k/2k/4k/8k subsets and 8k vs 16k extensions | `training_size_scaling.py` | `metrics/training_size_scaling*`, `plots/training_size_scaling_*.pdf` |
| Observed vs predicted | Test-set agreement between measurements and SaProt-650M / ESMC-600M predictions | `test_observed_vs_predicted.py` | `metrics/test_observed_vs_predicted_*`, `plots/test_observed_vs_predicted_*.pdf` |
| Embeddings for the analyses | PLM embeddings for the full assay pool and the designed variants | `extract_full_assay_embeddings.py`, `extract_full_assay_dplm2.py`, `extract_design_variant_embeddings.py` | `results/embeddings/` (generated locally) |
| Validation | Independent recomputation of summary metrics and plot text | `validate_results.py` | `results/validation_report.json` |

## Paths and data

Paths are resolved in `scripts/common.py` from environment variables (loaded
from the repository `.env`, see `.env.example`):

| Variable | Meaning | Default |
| --- | --- | --- |
| `PLM_CONDITIONED_ROOT` | Conditioned-training root: 8k/16k manifests, embedding caches and result tables | `<repo>/output/conditioned_training` |
| `PLM_TEM1_RAW_DIR` | Raw temperature-resolved assay directory (assay CSV, WT FASTA/CIF) | `<repo>/data/tem1_temperature` |
| `PLM_TEM1_LONG_CSV` | Long-format assay table used by the full-assay holdout | `<repo>/data/tem1_temperature/TEM1_temperature_kinetics_long.csv` |
| `PLM_TEM1_RAW_CSV` | Raw assay filename inside `PLM_TEM1_RAW_DIR` | `KV_g_filtered_30_delete2p_forAI.csv.gz` |
| `PLM_SAPROT_MODEL_DIR` | SaProt-650M checkpoint (embedding extraction only) | `models/SaProt_650M_AF2` |
| `PLM_FOLDSEEK_BIN` | Foldseek executable (embedding extraction only) | `foldseek` |
| `PLM_DPLM_STRUCTURES_DIR` | DPLM-2 structure inputs (embedding extraction only) | `data/dplm_structures` |

The raw assay table and the exact per-temperature train/validation/test sets
are distributed under `data/tem1_temperature/`. The long-format assay table,
the conditioned manifests, the frozen embedding caches (`*.npz`), the fitted
heads (`*.joblib`) and the per-configuration predictions of the retraining
experiment are not distributed; they can be regenerated with the repository
pipeline. The aggregate results are committed under `results/`.

## Running

```bash
conda env create -f environment.yml        # repository root
conda activate plm_variant_engineering
cp .env.example .env                        # point the PLM_* variables at your data

cd analyses/scripts
python baselines.py                         # aggregate metrics
python plot_baselines.py                    # vector plots
python validate_results.py                  # independent validation
```

Every script is standalone and writes into `analyses/results/`. The retraining
experiment additionally needs the frozen embedding caches and runs as
`prepare_position_holdout.py` → `position_holdout_plm_heads.py` →
`position_holdout_nonplm_heads.py` (see `results/position_holdout/`).

## Notes

- All learned heads are ridge regressions on **frozen** PLM embeddings; no PLM is
  fine-tuned.
- The canonical 8k/16k split is deterministic and sequence-disjoint. The
  position-held-out experiment reserves those validation/test sequences and
  draws fresh 8,000-variant training sets (3,600 active + 4,400 inactive).
- Position-held-out results are presented for 10 %, 15 % and 20 % only. A 5 %
  holdout leaves too few exclusive held-position evaluation variants
  (6–28 test-only variants), and a larger holdout would materially shrink the
  retrained pool; the 5 % slice is retained in `metrics.csv`.
- Position-locked ridges and training-label mean/median heads are constant on
  strictly held positions. Their Spearman correlation and R² are reported as
  `NA`, never as zero, and MAE remains defined.

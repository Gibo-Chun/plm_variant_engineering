# Script index

Entry points are also available through `python run.py <command>`.

## Data preparation

| Script | Function |
| --- | --- |
| `scripts/prepare_temperature_assay.py` | Melt the raw temperature assay into `TEM1_temperature_kinetics_long.csv`. |
| `scripts/build_training_manifest.py` | Build the deterministic, model-independent 1k/2k/4k/8k train/validation/test manifest for all temperature and target tasks. |
| `scripts/prepare_top2_16k_extension.py` | Extend eligible tasks to a 16k training block without changing the holdout sets. |
| `scripts/export_temperature_splits.py` | Join the deterministic splits back onto the raw assay columns and write the per-temperature publication CSVs under `data/tem1_temperature/splits/`. |

## Embedding extraction

| Script | Function |
| --- | --- |
| `scripts/extract_conditioned_saprot_embeddings.py` | Extract the shared SaProt-650M cache for every manifest variant. |
| `scripts/analysis/extract_conditioned_dplm2_tem1.py` | Extract the shared DPLM-2-650M cache. |
| `scripts/tools/extract_conditioned_esmc600.py` | Extract the shared ESMC-600M cache. |
| `scripts/extract_top2_16k_embeddings.py` | Extract the incremental SaProt-650M / ESMC-600M embeddings required by the 16k extension. |

## Model fitting and evaluation

| Script | Function |
| --- | --- |
| `scripts/saprot_temperature_benchmark.py` | SaProt-650M embedding and ridge-regression utilities shared by the pipeline; also runs a single-temperature benchmark. |
| `scripts/analysis/dplm2_temperature_benchmark.py` | DPLM-2-650M benchmark on the same splits and heads. |
| `scripts/tools/esmc_temperature_benchmark.py` | ESMC-600M benchmark on the same splits and heads. |
| `scripts/fit_conditioned_embeddings.py` | Fit RidgeCV heads at every training size for one embedding cache. |
| `scripts/compile_conditioned_results.py` | Merge the three model result tables into complete and 8k summary tables. |
| `scripts/evaluate_top2_16k_gain.py` | Refit the top-2 models at 16k and select the training size on validation only. |
| `scripts/generate_all_task_validation_diagnostics.py` | Training-distribution and validation-prediction diagnostics for every task. |
| `scripts/generate_tem1_temperature_publication_metrics.py` | Publication metrics (Spearman, Pearson, R², RMSE, MAE) and figures for the validation and test splits. |

## Reproducibility fixture

| Script | Function |
| --- | --- |
| `scripts/evaluate_mini_tem1_temperature.py` | GPU-free evaluation of the committed mini fixture and ridge heads. |
| `tools/make_mini_tem1_temperature_data.py` | Regenerate the mini assay slice and manifest. |
| `tools/build_mini_tem1_temperature_weights.py` | Regenerate the mini PLM embedding caches. |
| `tools/build_full_tem1_temperature_heads.py` | Train and commit the full-data ridge heads evaluated on the mini fixture. |

## Analyses

The reviewer-requested analyses live in `analyses/`; see `analyses/README.md`
for the analysis-to-script map, the committed results and the validation
report.

# Mini TEM1 Temperature Fixture

This directory is the only tracked assay data in the repository. It is a small
slice of the original TEM1 temperature assay, intended to let GitHub users run
the local smoke tests and inspect the training/validation/test layout without
downloading the full wet-lab table.

Files:

- `TEM1_temperature_mini.csv`: original-style TEM1 temperature rows with
  `log10Km_median`, `log10Vmax_median`, `log10Cata`, and activity labels.
- `TEM1_temperature_kinetics_long_mini.csv`: the same rows melted into the long
  format used by the conditioned benchmark workflow.
- `TEM1_temperature_manifest_mini.csv`: a deterministic train/validation/test
  manifest for all 18 `TEM1_temp_*` tasks. Each task uses 4 training rows and a
  small held-out validation/test split; inactive variants are retained in every
  split.
- `TEM1_WT.fasta`, `tem1_wt_model.cif`: wild-type reference files needed by
  structure-aware tokenization.
- `embeddings_{saprot_650m,dplm2_650m,esmc_600m}.npz`: frozen PLM embeddings for
  the seven mini genotypes, generated from the real local checkpoints.
- `models/mini_tem1_temperature/{model}/{task}.joblib`: Ridge heads trained on
  the previous complete TEM1 temperature training manifests (8k for DPLM-2,
  selected 8k/16k for SaProt-650M and ESMC-600M), committed so users can
  reproduce validation/test predictions without loading the base PLMs or a GPU.
- `mini_tem1_temperature_predictions.csv`: per-split predictions.
- `mini_tem1_temperature_metrics.csv`, `mini_evaluation_summary.csv`: per-task
  and aggregated Spearman / Pearson / R2 / RMSE / MAE.

Run `pytest -q` to execute the smoke tests, including a RidgeCV fit on this
mini manifest with deterministic synthetic embeddings.

To evaluate the committed heads:

```bash
python scripts/evaluate_mini_tem1_temperature.py
```

The mini numbers are meant for workflow smoke tests, not publication-scale
model comparison. The repository does not vendor a structure-prediction model;
users submit the wild-type CIF/PDB, and DPLM-2 only tokenizes that submitted
structure.

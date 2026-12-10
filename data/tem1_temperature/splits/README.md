# TEM-1 temperature train/validation/test sets

This directory contains the exact data splits used in the paper for the
temperature-resolved TEM-1 kinetics tasks.

## Layout

```text
splits/
  20C/train.csv.gz
  20C/validation.csv.gz
  20C/test.csv.gz
  25C/…
  30C/…
  35C/…
  40C/…
  42C/…
```

Each temperature directory holds the three target tasks measured at that
temperature: `log10Km_median`, `log10Vmax_median` and `log10Cata`. The `task`
column identifies the target, so every file contains three tasks.

## Split design

Each of the 18 tasks (6 temperatures × 3 targets) has its own deterministic
split:

| Split | Rows per task | Rows per temperature file | Notes |
| --- | ---: | ---: | --- |
| train | 8,000 | 24,000 | 6,400 active + 1,600 inactive (20 % inactive) |
| validation | 4,861 | 14,583 | sequence-disjoint from train, stratified by activity |
| test | 4,861 | 14,583 | sequence-disjoint from train and validation |

The splits are target-specific. A variant can be in the training set for one
target and in the test set for another; this is intentional because each task
was modelled independently. Do not pool rows across targets without keeping
the `task` column.

Within a task, `train_rank` runs from 1 to 8,000 and defines the nested
training-size subsets used in the learning-curve analysis: training variants
with `train_rank <= 1000`, `<= 2000`, `<= 4000` or `<= 8000`. `train_rank` is
empty for validation and test rows.

## Columns

| Column | Meaning |
| --- | --- |
| `task` | `TEM1_temp_<temperature>_<target>` |
| `target` | `log10Km_median`, `log10Vmax_median` or `log10Cata` |
| `split` | `train`, `validation` or `test` |
| `train_rank` | 1–8,000 for training rows, empty otherwise |
| `variant_id` | `sha256("TEM1|" + amino-acid sequence)[:20]` |
| `genotype` | Substitutions as `X_<position>_Y`, comma-separated; positions follow the 286-residue wild type |
| `mutation_count` | Number of substitutions |
| `activity` | `active` or `inactive` |
| `label` | Experimental target value used for training/evaluation (log10 units) |
| `Temperature` | Assay temperature in °C |
| `group` | Assay group label from the raw table |
| `Sample` | Raw activity label (`Active` / `Inactive`) |
| `mutations` | Number of mutations recorded in the raw table |
| `log10Km_median`, `log10Vmax_median`, `log10Cata` | All three measured targets for the variant at this temperature |
| `Km_WT`, `Vmax_WT`, `log10Cata_WT` | Wild-type reference values at this temperature |
| `nVmax`, `nKm`, `nCata` | Normalised values recorded in the raw table |

`label` equals the raw column named by `target`. Inactive variants carry the
assay floor value for their temperature and target.

## Related files

- `../KV_g_filtered_30_delete2p_forAI.csv.gz`: raw assay table.
- `../unique_variants.csv.gz`: every split variant with its amino-acid and
  structure-aware SaProt sequences.
- `../TEM1_WT.fasta`, `../tem1_wt_model.cif`: wild-type sequence and structure.

## Regenerating

```bash
python scripts/build_training_manifest.py      # deterministic splits
python scripts/export_temperature_splits.py    # this directory
```

Both scripts read the raw assay path from `PLM_TEM1_RAW_DIR` (see
`.env.example`). The manifest is written to `PLM_CONDITIONED_ROOT`.

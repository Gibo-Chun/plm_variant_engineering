# Data

## Committed publication data

`data/tem1_temperature/` contains the data released with the paper:

```text
data/tem1_temperature/
  KV_g_filtered_30_delete2p_forAI.csv.gz   # raw assay: variants x temperatures x targets
  TEM1_WT.fasta                            # wild-type sequence
  tem1_wt_model.cif                        # wild-type structure for 3Di tokens
  unique_variants.csv.gz                   # variant IDs and PLM input sequences
  splits/
    20C/{train,validation,test}.csv.gz … 42C/{train,validation,test}.csv.gz
    README.md                              # split design and column descriptions
```

The split files contain the exact train/validation/test assignments for
all 18 tasks (6 temperatures × 3 kinetic targets), with the raw assay columns
joined back onto every row. See `data/tem1_temperature/splits/README.md` for
the column descriptions and the split design.

## Local pipeline data

Model weights are not committed. Set `PLM_TEM1_RAW_DIR` (default
`data/tem1_temperature`) to the directory holding the raw assay and wild-type
files. The long-format table consumed by the training pipeline is generated
with `python run.py prepare-assay` and written to `PLM_TEM1_LONG_CSV`
(default `data/tem1_temperature/TEM1_temperature_kinetics_long.csv`).

The deterministic manifest, embedding caches and fitted heads are written to
`PLM_CONDITIONED_ROOT` (default `output/conditioned_training`) and are not
committed. `data/mini_tem1_temperature/` contains a small tracked fixture used
by the tests and by `scripts/evaluate_mini_tem1_temperature.py`.

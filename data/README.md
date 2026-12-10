# Data

The raw assay table, wild-type reference structures and model weights are not
committed. Place the temperature-resolved TEM-1 inputs under the directory
selected by `PLM_TEM1_RAW_DIR` (default `data/tem1_temperature`):

```text
data/tem1_temperature/
  KV_g_filtered_30_delete2p_forAI.csv   # raw assay: variants x temperatures x targets
  TEM1_WT.fasta                         # wild-type sequence
  tem1_wt_model.cif                     # wild-type structure for 3Di tokens
```

The long-format table consumed by the training pipeline is generated with
`python run.py prepare-assay` and written to `PLM_TEM1_LONG_CSV`
(default `data/tem1_temperature/TEM1_temperature_kinetics_long.csv`).

The deterministic manifest, embedding caches and fitted heads are written to
`PLM_CONDITIONED_ROOT` (default `output/conditioned_training`) and are not
committed. `data/mini_tem1_temperature/` contains a small tracked fixture used
by the tests and by `scripts/evaluate_mini_tem1_temperature.py`.

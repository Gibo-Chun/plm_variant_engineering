# Data

This repository does not commit the raw assay tables or model weights.
The migrated scripts expect the following layout under `PLM_ROOT` (usually
`data/` inside this repository, or a separate directory via `.env`):

```text
test_data/
  EYFP_TMP/
    WT-EYFP.fasta
    wt-eyfp_model.cif
    YFP_fitness_Tm.tsv
  temperature_TEM1_v2/
    TEM1_WT.fasta
    tem1_wt_model.cif
    KV_g_filtered_30_delete2p_forAI.csv
  TEM1_metal_v2/
    TEM1_WT.fasta
    tem1_wt_model.cif
    KV_g_filtered_withinactive.csv
  conditioned_plm_benchmarks_v1/
    EYFP_pH_fitness_long.csv
    EYFP_temperature_fitness_long.csv
    TEM1_temperature_kinetics_long.csv
    TEM1_metal_kinetics_long.csv
```

The unified long tables can be regenerated from the wet-lab raw files with
`python run.py prepare-data` after setting `PLM_INTEGRATED_DATA_ROOT`.

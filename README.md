# PLM Variant Engineering

Frozen protein language model embeddings for temperature-resolved enzyme
kinetics: a reproducible pipeline for predicting TEM-1 β-lactamase variant
function across temperatures and kinetic targets.

## Overview

This repository trains and evaluates ridge regression heads on frozen
embeddings from three protein language models — SaProt-650M, DPLM-2-650M and
ESMC-600M — for the TEM-1 temperature-resolved kinetics assay. Each variant is
measured at six temperatures (20, 25, 30, 35, 40 and 42 °C) for three targets:
`log10Km`, `log10Vmax` and `log10Cata = log10(Vmax/Km)`.

All heads share one deterministic, model-independent train/validation/test
split: 8,000 training variants (20 % inactive) plus 4,861 validation and
4,861 test variants per task. Eligible tasks are extended to a
16k training block without touching the holdout sets. No language model is
fine-tuned; the pipeline measures how much signal the frozen representations
carry for temperature-dependent kinetics.

## Features

- One deterministic, model-independent split shared by every model and target.
- Frozen-embedding ridge heads for SaProt-650M, DPLM-2-650M and ESMC-600M.
- An optional 16k training extension for tasks with enough unused variants.
- Evaluation analyses with committed metrics, vector plots and per-variant
  predictions, independently re-validated from the saved outputs.
- A GPU-free mini fixture with real embeddings and trained heads for smoke
  tests.

## Contents

```text
scripts/                     Data preparation, embedding extraction, head fitting, evaluation
scripts/paths.py             Central path configuration (PLM_* environment variables)
scripts/analysis/            DPLM-2 embedding extraction and benchmark
scripts/tools/               ESMC-600M embedding extraction and benchmark
tools/                       Reproducibility fixture and full-data head builders
src/plm_variant_engineering/ Installable package with the shared path configuration
utils/                       Foldseek structure-to-3Di helpers
vendor/byprot/               DPLM-2/ByProt runtime source (Apache-2.0)
vendor/openfold/             Pure-Python OpenFold source required for DPLM-2 PDB tokenization
analyses/                    Evaluation analyses, aggregate results and validation
data/                        Released assay table, exact per-temperature splits and the mini fixture
models/                      Checkpoint layout and the committed mini ridge heads
tests/                       Smoke and fixture tests
```

## Installation

```bash
conda env create -f environment.yml
conda activate plm_variant_engineering
pip install -e . --no-deps
```

The environment provides Python 3.12, PyTorch 2.6, the Biohub `transformers`
build with the ESMC architecture, DPLM-2/ByProt and SaProt through the
`transformers.EsmModel` path. DPLM-2 and OpenFold runtime code is vendored under
`vendor/` and added to `sys.path` by `scripts/paths.py`.

## Data and checkpoints

The assay table, wild-type structures and the exact train/validation/test sets
are released under `data/tem1_temperature/`:

| File | Content |
| --- | --- |
| `KV_g_filtered_30_delete2p_forAI.csv.gz` | Raw assay table |
| `splits/{20,25,30,35,40,42}C/{train,validation,test}.csv.gz` | Train/validation/test rows for the three targets at each temperature |
| `unique_variants.csv.gz` | Variant IDs and amino-acid / SaProt sequences |
| `TEM1_WT.fasta`, `tem1_wt_model.cif` | Wild-type sequence and structure |

Every task has 8,000 training, 4,861 validation and 4,861 test variants. The
split is target-specific, so a variant may be in the training set for one
target and the test set for another; see
`data/tem1_temperature/splits/README.md` for the design and column
descriptions.

PLM checkpoints are not committed. The code defaults work with the released
data; copy the template only to override machine-specific locations:

```bash
cp .env.example .env
```

The main variables are `PLM_TEM1_RAW_DIR` (raw assay, WT FASTA and CIF),
`PLM_CONDITIONED_ROOT` (manifests, embedding caches, fitted heads) and
`PLM_SAPROT_MODEL_DIR` / `PLM_ESMC600_SNAPSHOT` (model checkpoints). See
`data/README.md`, `models/README.md` and `.env.example` for the full list.

`data/mini_tem1_temperature/` and `models/mini_tem1_temperature/` contain a
small tracked fixture with seven genotypes, real PLM embeddings and trained
ridge heads, so the repository can be tested without the base checkpoints:

```bash
python -m pytest tests -q
python scripts/evaluate_mini_tem1_temperature.py
```

## Quick start

```bash
# 1. Melt the raw assay into a long table
python run.py prepare-assay

# 2. Build the deterministic 1k/2k/4k/8k manifest
python run.py build-split

# 2b. Or use the released splits directly from data/tem1_temperature/splits/
#     (regenerate them with: python run.py export-splits)

# 3. Extract frozen embeddings (GPU and local checkpoints required)
python run.py extract-saprot
python run.py extract-dplm2
python run.py extract-esmc600

# 4. Fit RidgeCV heads at every training size
python scripts/fit_conditioned_embeddings.py \
  --model SaProt-650M \
  --embeddings output/conditioned_training/saprot_650m_embeddings.npz \
  --output output/conditioned_training/results/saprot_650m.csv

# 5. Merge results and generate validation diagnostics
python scripts/compile_conditioned_results.py
python run.py diagnostics

# 6. Optional 16k extension for eligible tasks
python scripts/prepare_top2_16k_extension.py
python scripts/extract_top2_16k_embeddings.py --model saprot
python scripts/evaluate_top2_16k_gain.py
```

`docs/scripts_index.md` lists every entry point.

## Analyses

`analyses/` contains the evaluation analyses accompanying the manuscript:
non-PLM baselines, substitution-novelty and distance-stratified holdouts, the
fixed-8k position-held-out retraining experiment with matched non-PLM heads,
the variant-novelty audit, position coverage, training-size scaling and the
test-set observed-versus-predicted comparison. Scripts are named by analysis
content, and aggregate metrics, vector plots, per-variant predictions and an
independent validation report are committed under `analyses/results/`. See
`analyses/README.md`.

## Reproducibility

- Heads are `StandardScaler + RidgeCV`; every model shares the same manifest.
- Training sizes are 1k, 2k, 4k and 8k, extended to 16k only where the fixed
  holdouts leave enough unused variants.
- Validation and test splits are sequence-disjoint and stratified by activity;
  the training block contains 20 % inactive variants.
- Reported metrics are Spearman ρ, Pearson r, predictive R², RMSE and MAE.
  Constant predictions on held positions are reported as `NA`, never as zero.

## Citation

If you use this code, please cite the TEM-1 temperature-kinetics manuscript
(citation to be added upon publication) and the underlying models:

- SaProt: https://github.com/westlake-repl/SaProt
- DPLM-2: https://github.com/bytedance/DPLM
- ESMC: https://github.com/Biohub/ESMC

## License

This repository is released under the Apache License 2.0. It integrates code
from SaProt (MIT), DPLM (Apache-2.0) and Biohub ESM (MIT); the license of each
vendored component is preserved under `vendor/`.

**English** | [中文（简体）](README.zh-CN.md)

---

# PLM Variant Engineering

A unified codebase for protein mutation library modeling: extract frozen embeddings with SaProt-650M, DPLM-2-650M and ESMC-600M/6B, train regression heads, evaluate with Spearman / Pearson / RMSE / MAE / R², and run single-point saturation scans, multi-point combinations, strict filtering, steering, and combined SAE interpretability analyses.

This repository consolidates the training and screening scripts previously scattered across `SaProt/`, `dplm/` and `esm/` into an uploadable package. All scripts resolve paths from `scripts/paths.py` and no longer depend on hard-coded machine-specific directories.

## Layout

```text
scripts/                        Training, evaluation, candidate screening, report scripts
scripts/paths.py                Shared path configuration for all scripts
scripts/analysis/               DPLM-2 embedding extraction and benchmark wrappers
scripts/tools/                  ESMC embedding extraction and benchmark wrappers
src/plm_variant_engineering/    Installable Python package with unified entry points
utils/                          Common utilities (SaProt foldseek, etc.)
vendor/byprot/                  DPLM-2/ByProt runtime source (Apache-2.0)
vendor/openfold/                Pure-Python openfold source required for DPLM-2 PDB tokenization
data/                           Data directory (raw large files are not committed)
models/                         PLM checkpoint directory (weights are not committed)
output/                         Output directory (generated files are not committed)
tools/                          Migration / repair scripts
tests/                          Smoke tests
reviewer_response/               Reviewer-response analyses, aggregate results and validation
```

## One Environment

The goal is to run all three model families with a single conda environment. The environment file is based on Python 3.12, PyTorch 2.6, Biohub transformers (including the ESMC architecture), DPLM-2/ByProt, and SaProt via the `transformers.EsmModel` path.

```bash
conda env create -f environment.yml
conda activate plm_variant_engineering
pip install -e . --no-deps
```

If you already have an environment such as `esmc`, you can also install `requirements.txt` into the same Python 3.12 environment. The DPLM-2 `byprot` and openfold pure-Python code lives under `vendor/`, and `scripts/paths.py` adds them to `sys.path` on import.

## Paths

Copy `.env.example` to `.env` and fill in machine-specific paths:

```bash
cp .env.example .env
```

Key variables:

- `PLM_ROOT`: raw data root, expected to contain `test_data/EYFP_TMP`, `test_data/TEM1_metal_v2`, etc.
- `PLM_DATA_ROOT`: this repository's data directory, defaults to `data/`.
- `PLM_OUTPUT_ROOT`: results directory, defaults to `output/`.
- `PLM_MODEL_ROOT`: local model directory, defaults to `models/`.
- `PLM_FOLDSEEK_BIN`: Foldseek executable.
- `PLM_HF_HUB_ROOT`: Hugging Face hub cache.
- `PLM_SAPROT_MODEL_DIR`: SaProt_650M_AF2 checkpoint directory.
- `PLM_DPLM_STRUCTURES_DIR`: wild-type PDB files used by DPLM-2.
- `PLM_INTEGRATED_DATA_ROOT`: raw wet-lab pH/metal data directory.

## Quick Start

```bash
# 1. Build a unified long-table from the raw experiment tables
python run.py prepare-data

# 2. Build a model-agnostic, activity/range-balanced train-val-test manifest
python run.py build-manifest

# 3. Extract embeddings for each model family (requires GPU and local checkpoints)
python run.py extract-saprot
python run.py extract-dplm2
python run.py extract-esmc600

# 4. Train RidgeCV heads and report metrics at each training size
python scripts/fit_conditioned_embeddings.py \
  --model SaProt-650M \
  --embeddings output/conditioned_training/saprot_650m_embeddings.npz \
  --output output/conditioned_training/results/saprot_650m.csv

# 5. Validation diagnostics: observed vs predicted plots and metrics
python run.py diagnostics
```

## Mini TEM1 Temperature Fixture

`data/mini_tem1_temperature/` contains a small, tracked TEM1 temperature fixture with only seven genotypes across 20–42 °C and all three kinetic targets. It includes train/validation/test manifests, real PLM embeddings for the mini variants, committed Ridge heads, and a GPU-free evaluator:

```bash
python -m pytest tests -q
python scripts/evaluate_mini_tem1_temperature.py
```

The vendored OpenFold code is limited to parsing user-submitted PDB/CIF files into DPLM-2 structure tokens. No AlphaFold/ESMFold structure-prediction stack or structure-prediction decoder is shipped with this repository.

Candidate screening and SAE analysis scripts remain under `scripts/`; see `docs/scripts_index.md` for the entry points. Most candidate scripts read `output/conditioned_training/candidates/` and `output/conditioned_training/top2_16k/`, so they can reuse previously generated results or be re-run after preparing a manifest and embeddings.

## Reviewer Response

`reviewer_response/` contains the analyses produced while answering the reviewers of the TEM-1 temperature manuscript: non-PLM baselines, substitution-novelty and distance-stratified holdouts, the fixed-8k position-held-out retraining experiment with matched non-PLM heads, the variant-novelty audit, coverage and training-size analyses, and the test-set observed-versus-predicted comparison. Aggregate tables, figure PDFs, per-variant predictions and the validation report are committed under `reviewer_response/results/`; raw assay tables, manifests and embedding caches are referenced through `PLM_*` variables. See `reviewer_response/README.md` for the comment-by-comment map and the data requirements.

## Data And Models

- Raw TSV/CSV/CIF/FASTA files are not committed to GitHub; place them according to the directory structure in `data/README.md`.
- TEM1 temperature Ridge heads trained on the full dataset and the mini embeddings are committed; full base PLM checkpoints are not, and can be re-downloaded per `models/README.md` to re-extract embeddings and retrain.
- All `.npz`, `.csv.gz`, `.joblib`, HTML and images under `output/` are excluded via `.gitignore`.

## Reproducibility

Heads are trained with fixed random seeds and a unified protocol:

- 20 % target fraction of inactive variants
- Training sizes 1k / 2k / 4k / 8k (extended to 16k for some tasks)
- Validation and test splits stratified by activity class; metal tasks additionally stratified by joint Km/Vmax quintiles
- Regression heads are `StandardScaler + RidgeCV`; metrics include Spearman, Pearson, RMSE, MAE and R²
- All three models share the same train/validation/test split from one manifest for a fair comparison

## Licenses

This repository integrates existing scripts from SaProt (MIT), DPLM (Apache-2.0) and Biohub ESM (MIT). The license of each vendored component is preserved in the corresponding `vendor/` directory.

#!/usr/bin/env python3
"""Train and commit full-data Ridge heads for TEM1 temperature tasks.

The heads are trained on the same complete manifests and PLM embedding caches
used by the earlier 8k/16k benchmark work. They are committed next to the mini
TEM1 fixture so GitHub users can evaluate them on the mini validation/test
variants without loading the base PLM checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paths import CONDITIONED_ROOT  # noqa: E402

MINI = ROOT / "data" / "mini_tem1_temperature"
MODEL_DIR = ROOT / "models" / "mini_tem1_temperature"
ORIGINAL_OUTPUT = CONDITIONED_ROOT

MANIFEST_16K = ORIGINAL_OUTPUT / "top2_16k" / "conditioned_training_manifest_16k.csv.gz"
MANIFEST_8K = ORIGINAL_OUTPUT / "conditioned_training_manifest.csv.gz"
TOP2_META = ORIGINAL_OUTPUT / "top2_16k" / "task_top2_models.csv"

CACHES = {
    "saprot_650m": ORIGINAL_OUTPUT / "top2_16k" / "saprot_embeddings.npz",
    "esmc_600m": ORIGINAL_OUTPUT / "top2_16k" / "esmc600_embeddings.npz",
    "dplm2_650m": ORIGINAL_OUTPUT / "dplm2_650m_tem1_embeddings.npz",
}
MODEL_SLUG_TO_NAME = {
    "saprot_650m": "SaProt-650M",
    "dplm2_650m": "DPLM-2-650M",
    "esmc_600m": "ESMC-600M",
}


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    n = int(len(y_true))
    unique_y = np.unique(y_true)
    unique_pred = np.unique(y_pred)
    return {
        "n": n,
        "spearman": (
            float(spearmanr(y_true, y_pred).statistic)
            if n >= 2 and unique_y.size > 1 and unique_pred.size > 1
            else np.nan
        ),
        "pearson": (
            float(pearsonr(y_true, y_pred).statistic)
            if n >= 2 and unique_y.size > 1 and unique_pred.size > 1
            else np.nan
        ),
        "r2": (
            float(r2_score(y_true, y_pred))
            if n >= 2 and unique_y.size > 1
            else np.nan
        ),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def selected_train_size(model_slug: str, task: str) -> int:
    if model_slug == "dplm2_650m":
        return 8000
    top2 = pd.read_csv(TOP2_META)
    row = top2[top2.task.eq(task) & top2.model.eq(MODEL_SLUG_TO_NAME[model_slug])]
    if not row.empty:
        return int(row.iloc[0].selected_train_size)
    return 8000


def load_manifest(model_slug: str) -> pd.DataFrame:
    path = MANIFEST_16K if model_slug != "dplm2_650m" else MANIFEST_8K
    manifest = pd.read_csv(path, compression="gzip", low_memory=False)
    manifest = manifest[
        manifest.protein.eq("TEM1")
        & manifest.condition_type.eq("temperature_C")
    ].copy()
    return manifest.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(CACHES))
    parser.add_argument("--cv", type=int, default=5)
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    mini_manifest = pd.read_csv(MINI / "TEM1_temperature_manifest_mini.csv")
    all_predictions = []
    all_metrics = []
    metadata = []

    for model_slug in args.models:
        manifest = load_manifest(model_slug)
        cache = np.load(CACHES[model_slug], allow_pickle=True)
        lookup = {
            variant_id: index
            for index, variant_id in enumerate(cache["genotypes"].tolist())
        }
        features = cache["embeddings"]
        model_dir = MODEL_DIR / model_slug
        model_dir.mkdir(parents=True, exist_ok=True)

        mini_cache = np.load(MINI / f"embeddings_{model_slug}.npz", allow_pickle=True)
        mini_lookup = {
            genotype: index
            for index, genotype in enumerate(mini_cache["genotypes"].tolist())
        }
        mini_features = mini_cache["embeddings"]
        labels = manifest.label.to_numpy(dtype=np.float32)

        for task, frame in manifest.groupby("task", sort=True):
            size = selected_train_size(model_slug, task)
            train = frame[frame.split.eq("train") & frame.train_rank.le(size)]
            valid = frame[frame.split.eq("validation")]
            test = frame[frame.split.eq("test")]
            train_idx = np.asarray([lookup[v] for v in train.variant_id])
            valid_idx = np.asarray([lookup[v] for v in valid.variant_id])
            test_idx = np.asarray([lookup[v] for v in test.variant_id])
            train_labels = labels[train.index.to_numpy()]

            model = make_pipeline(
                StandardScaler(),
                RidgeCV(
                    alphas=np.logspace(-3, 4, 15),
                    cv=args.cv,
                    scoring="neg_root_mean_squared_error",
                ),
            )
            model.fit(features[train_idx], train_labels)
            joblib.dump(model, model_dir / f"{task}.joblib")

            row = {
                "model": model_slug,
                "task": task,
                "train_size": size,
                "best_alpha": float(model[-1].alpha_),
                "n_train": int(len(train)),
            }
            for split, idx, index in (
                ("validation", valid_idx, valid.index.to_numpy()),
                ("test", test_idx, test.index.to_numpy()),
            ):
                pred = model.predict(features[idx])
                row.update(
                    {
                        f"{split}_{key}": value
                        for key, value in score(labels[index], pred).items()
                    }
                )
            metadata.append(row)
            print(f"{model_slug} {task} train={size}", flush=True)

            mini_frame = mini_manifest[mini_manifest.task.eq(task)]
            for split in ("validation", "test"):
                subset = mini_frame[mini_frame.split.eq(split)]
                x = mini_features[[mini_lookup[g] for g in subset.genotype]]
                pred = model.predict(x)
                y_mini = subset.label.to_numpy(dtype=np.float32)
                s = score(y_mini, pred)
                all_metrics.append(
                    {
                        "model": model_slug,
                        "task": task,
                        "split": split,
                        "source": "mini_fixture",
                        **s,
                    }
                )
                for genotype, label, prediction in zip(subset.genotype, y_mini, pred):
                    all_predictions.append(
                        {
                            "model": model_slug,
                            "task": task,
                            "split": split,
                            "genotype": genotype,
                            "label": float(label),
                            "prediction": float(prediction),
                        }
                    )

    pd.DataFrame(all_predictions).to_csv(
        MINI / "mini_tem1_temperature_predictions.csv", index=False
    )
    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(MINI / "mini_tem1_temperature_metrics.csv", index=False)
    summary = metrics.groupby(["model", "split"], as_index=False).agg(
        n=("n", "sum"),
        spearman=("spearman", "mean"),
        pearson=("pearson", "mean"),
        r2=("r2", "mean"),
        rmse=("rmse", "mean"),
        mae=("mae", "mean"),
    )
    summary.to_csv(MINI / "mini_evaluation_summary.csv", index=False)
    pd.DataFrame(metadata).to_csv(
        MODEL_DIR / "full_tem1_temperature_head_metadata.csv", index=False
    )
    (MODEL_DIR / "README.md").write_text(
        "# Mini TEM1 Temperature Heads\n\n"
        "These Ridge heads are trained on the complete original TEM1 "
        "temperature training manifests (8k for DPLM-2, selected 8k/16k for "
        "SaProt-650M and ESMC-600M). The mini fixture is used only for "
        "evaluation and reproducibility without downloading the base PLMs.\n",
        encoding="utf-8",
    )
    print("\nMini evaluation summary (full-data heads):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

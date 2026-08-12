#!/usr/bin/env python3
"""Evaluate committed mini TEM1 temperature heads without loading base PLMs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


REPO_ROOT = Path(__file__).resolve().parents[1]
MINI = REPO_ROOT / "data" / "mini_tem1_temperature"
MODEL_DIR = REPO_ROOT / "models" / "mini_tem1_temperature"
MODEL_SLUGS = ("saprot_650m", "dplm2_650m", "esmc_600m")


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    n = int(len(y_true))
    unique_y = np.unique(y_true)
    unique_pred = np.unique(y_pred)
    spearman = (
        float(spearmanr(y_true, y_pred).statistic)
        if n >= 2 and unique_y.size > 1 and unique_pred.size > 1
        else np.nan
    )
    pearson = (
        float(pearsonr(y_true, y_pred).statistic)
        if n >= 2 and unique_y.size > 1 and unique_pred.size > 1
        else np.nan
    )
    r2 = float(r2_score(y_true, y_pred)) if n >= 2 and unique_y.size > 1 else np.nan
    return {
        "n": n,
        "spearman": spearman,
        "pearson": pearson,
        "r2": r2,
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=MINI / "mini_evaluation_summary.csv")
    parser.add_argument("--split", choices=["validation", "test", "both"], default="both")
    args = parser.parse_args()

    manifest = pd.read_csv(MINI / "TEM1_temperature_manifest_mini.csv")
    labels = manifest.label.to_numpy(dtype=np.float32)
    rows = []
    for model_slug in MODEL_SLUGS:
        cache = np.load(MINI / f"embeddings_{model_slug}.npz", allow_pickle=True)
        lookup = {genotype: index for index, genotype in enumerate(cache["genotypes"].tolist())}
        features = cache["embeddings"]
        model_dir = MODEL_DIR / model_slug
        for task, frame in manifest.groupby("task", sort=True):
            head = joblib.load(model_dir / f"{task}.joblib")
            for split in ("validation", "test"):
                if args.split not in ("both", split):
                    continue
                subset = frame[frame.split.eq(split)]
                x = features[[lookup[g] for g in subset.genotype]]
                pred = head.predict(x)
                y = labels[subset.index.to_numpy()]
                rows.append(
                    {
                        "model": model_slug,
                        "task": task,
                        "split": split,
                        **score(y, pred),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(args.output, index=False)
    summary = result.groupby(["model", "split"], as_index=False).agg(
        n=("n", "sum"),
        spearman=("spearman", "mean"),
        pearson=("pearson", "mean"),
        r2=("r2", "mean"),
        rmse=("rmse", "mean"),
        mae=("mae", "mean"),
    )
    print(summary.to_string(index=False))
    print(f"Wrote {args.output} with {len(result)} rows")


if __name__ == "__main__":
    main()

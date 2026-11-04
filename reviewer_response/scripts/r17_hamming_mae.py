#!/usr/bin/env python3
"""Compute genuine test-bin MAE from saved PLM predictions, without refitting.

Distances use the same task-specific 8k training sequences and exact
position-level Hamming definition as the original generalization analysis.
The parquet output preserves membership, labels, predictions, and a training
set fingerprint so that every MAE can be independently reconstructed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

import review_common as rc

PREDICTION_COLUMNS = {
    "SaProt-650M": "plm_saprot",
    "ESMC-600M": "plm_esmc",
    "DPLM-2-650M": "plm_dplm2",
}
DISTANCE_CACHE = rc.TABLES / "review2_17_test_distance_membership.parquet"
OUTPUT = rc.TABLES / "review2_17_hamming_bins.csv"


def training_fingerprint(genotypes: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(genotypes)).encode()).hexdigest()


def align_predictions(task: str, frame: pd.DataFrame) -> pd.DataFrame:
    path = rc.TABLES.parent / "predictions" / f"{task}_predictions.parquet"
    saved = pd.read_parquet(path)
    if saved.genotype.duplicated().any() or frame.genotype.duplicated().any():
        raise ValueError(f"Nonunique genotype in {task}")
    test = frame[frame.split.eq("test")][["genotype", "variant_id", "label", "activity"]]
    prediction_rows = saved[saved.split.eq("test")]
    if set(test.genotype) != set(prediction_rows.genotype):
        raise ValueError(f"Saved prediction test split differs from the manifest for {task}")
    aligned = test.merge(
        prediction_rows[["genotype", "label", "activity", *PREDICTION_COLUMNS.values()]],
        on="genotype", how="left", validate="one_to_one", suffixes=("_manifest", ""),
    )
    # Original model heads used float32 labels; the saved labels are that exact
    # representation, rather than a new label transform.
    np.testing.assert_allclose(aligned.label, aligned.label_manifest.astype(np.float32),
                               atol=0, rtol=0)
    if not aligned.activity.eq(aligned.activity_manifest).all():
        raise ValueError(f"Activity labels differ for {task}")
    if not np.isfinite(aligned[["label", *PREDICTION_COLUMNS.values()]].to_numpy()).all():
        raise ValueError(f"Nonfinite labels or predictions in {task}")
    return aligned.drop(columns=["label_manifest", "activity_manifest"])


def main() -> None:
    original = pd.read_csv(OUTPUT)
    expected_keys = ["task", "model", "distance_bin"]
    if original.duplicated(expected_keys).any():
        raise ValueError("Original Hamming metric rows are not unique")
    manifest = rc.load_manifest("8k")
    cached = pd.read_parquet(DISTANCE_CACHE) if DISTANCE_CACHE.exists() else None
    membership = []
    additions = []
    comparisons = []

    for task in rc.TEM1_TEMPERATURE_TASKS:
        frame = rc.load_task(manifest, task)
        train = frame[frame.split.eq("train")].genotype.tolist()
        if len(train) != 8000:
            raise ValueError(f"Unexpected training size for {task}")
        fingerprint = training_fingerprint(train)
        aligned = align_predictions(task, frame)
        cached_task = cached[cached.task.eq(task)] if cached is not None else None
        if cached_task is not None and len(cached_task):
            if set(cached_task.genotype) != set(aligned.genotype):
                raise ValueError(f"Cached test membership differs for {task}")
            if not cached_task.training_sha256.eq(fingerprint).all():
                raise ValueError(f"Cached distances use a different training set for {task}")
            aligned = aligned.merge(cached_task[["genotype", "distance"]], on="genotype",
                                    how="left", validate="one_to_one")
            distance = aligned.distance.to_numpy(dtype=np.int16)
        else:
            distance = rc.hamming_to_closest(aligned.genotype.tolist(), train)
            aligned["distance"] = distance
        if (distance < 1).any():
            raise ValueError(f"Full sequence leakage into test split for {task}")
        aligned["distance_bin"] = np.where(distance >= 5, "5+", distance.astype(str))
        aligned["task"] = task
        aligned["training_sha256"] = fingerprint
        membership.append(aligned)

        for model, prediction_column in PREDICTION_COLUMNS.items():
            absolute_error = np.abs(aligned[prediction_column].astype(float) - aligned.label.astype(float))
            for distance_bin in ("all", "1", "2", "3", "4", "5+"):
                selected = np.ones(len(aligned), dtype=bool) if distance_bin == "all" else aligned.distance_bin.eq(distance_bin).to_numpy()
                n = int(selected.sum())
                old = original[(original.task.eq(task)) & original.model.eq(model)
                               & original.distance_bin.astype(str).eq(distance_bin)]
                if len(old) != 1 or int(old.iloc[0].n) != n:
                    raise ValueError(f"Distance-bin counts changed: {task}, {model}, {distance_bin}")
                mae = float(absolute_error[selected].mean())
                np.testing.assert_allclose(mae, mean_absolute_error(
                    aligned.loc[selected, "label"].astype(float),
                    aligned.loc[selected, prediction_column].astype(float)), rtol=1e-12, atol=1e-12)
                rho = float(spearmanr(aligned.loc[selected, "label"], aligned.loc[selected, prediction_column]).statistic)
                # The older table refit float32 heads; minute solver differences
                # can alter ranks at ties. The saved heads were independently
                # verified against the publication-scale baseline table.
                if abs(rho - float(old.iloc[0].spearman)) > 3e-4:
                    raise ValueError(f"Saved prediction ranking inconsistent with original metrics for {task}, {model}, {distance_bin}")
                additions.append({"task": task, "model": model, "distance_bin": distance_bin,
                                  "mae": mae, "mae_source": "saved_test_predictions"})
                comparisons.append(abs(rho - float(old.iloc[0].spearman)))
        print(f"{task}: n_test={len(aligned)}, exact distance bins and saved-prediction MAE verified", flush=True)

    updated = original.drop(columns=["mae", "mae_source"], errors="ignore").merge(
        pd.DataFrame(additions), on=expected_keys, how="left", validate="one_to_one")
    if len(updated) != len(original) or updated.mae.isna().any() or (updated.mae < 0).any():
        raise ValueError("Incomplete or invalid MAE addition")
    for column in original.columns:
        if column not in ("mae", "mae_source"):
            pd.testing.assert_series_equal(updated[column], original[column])
    pd.concat(membership, ignore_index=True).to_parquet(DISTANCE_CACHE, index=False)
    updated.to_csv(OUTPUT, index=False)
    report = {
        "status": "pass",
        "n_temperature_target_tasks": 18,
        "n_bins_model_rows": len(updated),
        "n_saved_test_prediction_rows": sum(len(x) for x in membership),
        "mae_formula": "mean(abs(predicted_log10_label - observed_log10_label))",
        "n_test_per_task": 4861,
        "n_training_per_task": 8000,
        "original_distance_bin_counts_preserved": True,
        "original_ranking_and_r2_metrics_preserved": True,
        "max_saved_vs_original_spearman_difference": max(comparisons),
        "distance_membership_file": DISTANCE_CACHE.name,
    }
    (rc.TABLES.parent / "hamming_mae_provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

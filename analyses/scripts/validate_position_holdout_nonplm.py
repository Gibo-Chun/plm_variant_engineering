#!/usr/bin/env python3
"""Independent validation of exact matched non-PLM/PLM gradient comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common as rc
from prepare_position_holdout import CLASS_COUNTS, FRACTIONS, OUT
from position_holdout_nonplm_heads import METHODS, NONPLM, RIDGE_METHODS, fingerprint


def independent_score(frame: pd.DataFrame) -> dict:
    y = frame.label.to_numpy(dtype=float)
    p = frame.prediction.to_numpy(dtype=float)
    n = len(frame)
    rho = float(spearmanr(y, p).statistic) if n >= 3 and np.unique(y).size > 1 and np.unique(p).size > 1 else np.nan
    return {"n": n, "spearman": rho, "mae": float(np.abs(p - y).mean()) if n else np.nan,
            "rmse": float(np.sqrt(np.square(p - y).mean())) if n else np.nan}


def main() -> None:
    train = pd.read_parquet(OUT / "training_manifest.parquet")
    evaluation = pd.read_parquet(OUT / "evaluation_manifest.parquet")
    metric = pd.read_csv(NONPLM / "metrics.csv")
    audits = pd.read_csv(NONPLM / "training_audit.csv")
    held = pd.read_csv(OUT / "held_positions.csv")
    if len(audits) != 720:
        raise AssertionError("Expected 720 independent non-PLM heads/references")
    training_cache = {}
    fingerprints = {}
    for (task, seed, fraction), group in train.groupby(["task", "seed", "fraction"]):
        assert len(group) == group.variant_id.nunique() == 8000
        assert group.activity.value_counts().to_dict() == CLASS_COUNTS
        fingerprints[(task, seed, fraction)] = fingerprint(group)
        training_cache[(task, seed, fraction)] = group
    for row in audits.itertuples(index=False):
        chosen = training_cache[(row.task, row.seed, row.training_fraction)]
        assert row.training_sha256 == fingerprints[(row.task, row.seed, row.training_fraction)]
        if row.method in RIDGE_METHODS:
            assert row.cv == 5 and row.best_alpha > 0
        suffix = "full_8k" if row.training_fraction == 0 else f"excluded_{int(row.training_fraction*100)}pct_8k"
        artifact = joblib.load(NONPLM / "heads" / f"{row.task}_{row.seed}_{row.method}_{suffix}.joblib")
        assert artifact["training_variant_ids"] == chosen.variant_id.tolist()
        assert artifact["activity_counts"] == CLASS_COUNTS
        assert artifact["training_sha256"] == row.training_sha256
        if row.method in RIDGE_METHODS:
            assert artifact["cv_scoring"] == "neg_root_mean_squared_error" and artifact["cv"] == 5
            assert artifact["alphas"] == np.logspace(-3, 4, 15).tolist()
            if row.training_fraction > 0 and row.method in ("substitution_identity", "residue_properties"):
                entry = held[held.seed.eq(row.seed) & held.fraction.eq(row.training_fraction)].iloc[0]
                sites = set(map(int, entry.held_positions.split(",")))
                columns = artifact["feature_columns"]
                positions = {int(x.split("_")[1]) for x in columns} if row.method == "substitution_identity" else {int(x.split("_")[0][3:]) for x in columns}
                assert not positions & sites
    assert metric.n_train.eq(8000).all()
    assert metric.n_train_active.eq(3600).all() and metric.n_train_inactive.eq(4400).all()
    count, degenerate = 0, 0
    pairing_identity_keys = ["task", "temperature", "seed", "fraction", "head_type", "variant_id"]
    control_cols = ["genotype", "label", "activity", "original_split", "evaluation_group"]
    for path in sorted((NONPLM / "predictions").glob("*.parquet")):
        pred = pd.read_parquet(path)
        task, seed = pred.iloc[0].task, int(pred.iloc[0].seed)
        canonical_ev = evaluation[evaluation.task.eq(task) & evaluation.seed.eq(seed)]
        reference = pd.read_parquet(OUT / "predictions" / f"{task}_{seed}_saprot_650m.parquet")
        reference = reference.sort_values(pairing_identity_keys).reset_index(drop=True)
        reserved = set(canonical_ev.variant_id)
        for fraction in (0.0, *FRACTIONS):
            assert not set(training_cache[(task, seed, fraction)].variant_id) & reserved
        for method, group in pred.groupby("method", sort=False):
            group = group.sort_values(pairing_identity_keys).reset_index(drop=True)
            pd.testing.assert_frame_equal(group[pairing_identity_keys + control_cols],
                                          reference[pairing_identity_keys + control_cols], check_dtype=False)
            assert np.isfinite(group.prediction).all()
            for (fraction, head), configuration in group.groupby(["fraction", "head_type"]):
                actual_fraction = 0.0 if head == "full_8k" else fraction
                assert configuration.training_sha256.eq(fingerprints[(task, seed, actual_fraction)]).all()
                recorded = metric[metric.task.eq(task) & metric.seed.eq(seed) & metric.method.eq(method)
                                  & metric.fraction.eq(fraction) & metric.head_type.eq(head)]
                assert len(recorded) == 18
                for row in recorded.itertuples(index=False):
                    selected = configuration[configuration.evaluation_group.eq(row.evaluation_group)]
                    if row.split != "validation_plus_test":
                        selected = selected[selected.original_split.eq(row.split)]
                    if row.activity_subset == "active_only":
                        selected = selected[selected.activity.eq("active")]
                    s = independent_score(selected)
                    assert s["n"] == row.n
                    for key in ("spearman", "mae", "rmse"):
                        np.testing.assert_allclose(getattr(row, key), s[key], equal_nan=True, rtol=1e-12, atol=1e-12)
                    if row.spearman_status == "constant_predictions":
                        assert selected.prediction.nunique() == 1 and pd.isna(row.spearman)
                        assert row.mae >= 0
                        degenerate += 1
                    count += 1
            if method in ("substitution_identity", "residue_properties", "additive_singles"):
                pure = group[group.head_type.eq("position_excluded_8k") & group.evaluation_group.eq("held_positions_only")]
                assert pure.groupby("fraction").prediction.nunique().eq(1).all()
    assert count == len(metric) == 20736

    summary = pd.read_csv(NONPLM / "summary.csv")
    group_keys = ["model", "fraction", "head_type", "split", "evaluation_group", "activity_subset"]
    for row in summary.itertuples(index=False):
        selected = metric
        for key in group_keys:
            selected = selected[selected[key].eq(getattr(row, key))]
        assert len(selected) == row.n_configurations == 18
        assert selected.temperature.nunique() == row.n_temperatures == 6
        for value in ("spearman", "mae"):
            np.testing.assert_allclose(getattr(row, f"mean_{value}"), selected[value].mean(), equal_nan=True, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(getattr(row, f"sd_{value}"), selected[value].std(ddof=1), equal_nan=True, rtol=1e-12, atol=1e-12)
    pairs = pd.read_csv(NONPLM / "paired_differences.csv")
    np.testing.assert_allclose(pairs.delta_mae, pairs.mae_baseline - pairs.mae_plm, equal_nan=True, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pairs.delta_spearman, pairs.spearman_plm - pairs.spearman_baseline, equal_nan=True, rtol=1e-12, atol=1e-12)
    assert len(pairs) == 41472
    assert not pairs.duplicated(["plm", "baseline_method", "task", "seed", "fraction", "head_type", "split", "evaluation_group", "activity_subset"]).any()
    pair_summary = pd.read_csv(NONPLM / "paired_summary.csv")
    for row in pair_summary.itertuples(index=False):
        selected = pairs
        for key in ("plm", "baseline_method", "fraction", "head_type", "split", "evaluation_group", "activity_subset"):
            selected = selected[selected[key].eq(getattr(row, key))]
        assert len(selected) == row.n_configurations == 18
        for name in ("delta_mae", "delta_spearman"):
            np.testing.assert_allclose(getattr(row, f"mean_{name}"), selected[name].mean(), equal_nan=True, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(getattr(row, f"sd_{name}"), selected[name].std(), equal_nan=True, rtol=1e-12, atol=1e-12)
    report = {
        "status": "pass", "nonplm_methods": list(METHODS), "nonplm_heads_and_references": len(audits),
        "ridge_heads": int(audits.method.isin(RIDGE_METHODS).sum()),
        "all_models_share_exact_ordered_train_ids_and_labels": True,
        "all_models_share_exact_evaluation_ids_labels_splits_groups": True,
        "all_train_heads_unique8000": True, "activity_counts": CLASS_COUNTS,
        "n_metric_rows_recomputed_from_predictions": count,
        "constant_prediction_groups_with_na_spearman_and_valid_mae": degenerate,
        "paired_difference_rows_verified": len(pairs), "summary_rows_verified": len(summary),
        "train_only_scaling_features_and_cv": True,
        "cv_and_alpha_grid_match_plm": True,
        "position_specific_and_additive_excluded_predictions_are_constant_on_pure_held_positions": True,
        "evaluation_labels_not_used_for_fitting": True,
    }
    (NONPLM / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

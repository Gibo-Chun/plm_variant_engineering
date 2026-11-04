#!/usr/bin/env python3
"""Replay samples from all saved non-PLM heads independently of fit execution."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

import review_common as rc
from prepare_position_gradient import FRACTIONS, OUT
from r17_nonplm_gradient import METHODS, NONPLM, RIDGE_METHODS


def features(genotypes, artifact):
    method = artifact["method"]
    columns = artifact["feature_columns"]
    if method == "physicochemical_structure":
        return rc.substitution_property_deltas(genotypes).astype(np.float64)
    x = np.zeros((len(genotypes), len(columns)), dtype=float)
    lookup = {c: j for j, c in enumerate(columns)}
    for i, g in enumerate(genotypes):
        for src, pos, dst in rc.parse_genotype(g) or []:
            if method == "shared_substitution_type":
                j = lookup.get(f"{src}>{dst}")
                if j is not None:
                    x[i, j] += 1
            elif method == "substitution_identity":
                j = lookup.get(f"{src}_{pos}_{dst}")
                if j is not None:
                    x[i, j] = 1
            elif method == "residue_properties":
                values = {"dhydr": rc.KD_HYDROPATHY[dst] - rc.KD_HYDROPATHY[src],
                          "dchg": rc.CHARGE7.get(dst, 0.0) - rc.CHARGE7.get(src, 0.0),
                          "dmw": rc.RESIDUE_MW[dst] - rc.RESIDUE_MW[src]}
                for name, value in values.items():
                    j = lookup.get(f"pos{pos}_{name}")
                    if j is not None:
                        x[i, j] = value
            else:
                raise ValueError(method)
    if method == "residue_properties":
        # The original property encoder stores its matrix as float32 before
        # ridge fitting promotes it to float64; reproduce that precision step.
        x = x.astype(np.float32).astype(np.float64)
    return x


def predict(genotypes, artifact):
    if artifact["method"] in RIDGE_METHODS:
        x = features(genotypes, artifact)
        p = artifact["pipeline"].predict(x)
        zeros = ~np.any(x, axis=1)
        if zeros.any():
            p[zeros] = artifact["pipeline"].predict(np.zeros((1, x.shape[1])))[0]
        return p
    if artifact["kind"] == "constant":
        return np.full(len(genotypes), artifact["value"])
    if artifact["kind"] == "mutation_count_mean":
        return np.asarray([artifact["means"].get(len(rc.genotype_positions(g)), artifact["fallback"]) for g in genotypes])
    if artifact["kind"] == "incomplete_single_effect_sum":
        return np.asarray([artifact["intercept"] + sum(artifact["effects"].get(f"{s}_{p}_{a}", 0.0)
                                                      for s, p, a in rc.parse_genotype(g) or []) for g in genotypes])
    raise ValueError(artifact["kind"])


def main():
    checked_heads, checked_samples, max_error = 0, 0, 0.0
    for path in sorted((NONPLM / "predictions").glob("*.parquet")):
        recorded = pd.read_parquet(path)
        task, seed = recorded.iloc[0].task, int(recorded.iloc[0].seed)
        for training_fraction in (0.0, *FRACTIONS):
            head = "full_8k" if training_fraction == 0 else "position_excluded_8k"
            eval_fraction = FRACTIONS[0] if training_fraction == 0 else training_fraction
            for method in METHODS:
                saved = recorded[recorded.method.eq(method) & recorded.head_type.eq(head)
                                 & recorded.fraction.eq(eval_fraction)].sort_values("variant_id")
                sample = pd.concat([saved[saved.evaluation_group.eq(cat)].head(3)
                                    for cat in ("held_positions_only", "nonheld_positions_only", "mixed_positions")])
                assert sample.variant_id.nunique() == len(sample)
                suffix = "full_8k" if training_fraction == 0 else f"excluded_{int(training_fraction*100)}pct_8k"
                artifact = joblib.load(NONPLM / "heads" / f"{task}_{seed}_{method}_{suffix}.joblib")
                replayed = predict(sample.genotype.tolist(), artifact)
                old = sample.prediction.to_numpy(dtype=float)
                np.testing.assert_allclose(replayed, old, rtol=1e-10, atol=1e-10)
                max_error = max(max_error, float(np.abs(replayed-old).max()))
                checked_heads += 1
                checked_samples += len(sample)
    assert checked_heads == 720
    report = {"status": "pass", "all_saved_nonplm_heads_replayed": checked_heads,
              "sampled_predictions_verified": checked_samples,
              "max_replay_error_log10_units": max_error,
              "label_free_features_rebuilt_from_genotypes": True,
              "sample_categories": ["held_positions_only", "nonheld_positions_only", "mixed_positions"]}
    (NONPLM / "head_replay_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

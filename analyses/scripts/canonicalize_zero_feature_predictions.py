#!/usr/bin/env python3
"""Canonicalize mathematically identical zero-feature inputs in saved controls.

Batch matrix products can differ by a few ulps for equal standardized inputs.
For pure held-position variants, position-specific features are identically
zero, so their prediction is evaluated once and broadcast; no labels are used.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from position_holdout_nonplm_heads import NONPLM, metrics_from_predictions, summarize


def main() -> None:
    changes = 0
    max_difference = 0.0
    for path in sorted((NONPLM / "predictions").glob("*.parquet")):
        data = pd.read_parquet(path)
        task, seed = data.iloc[0].task, int(data.iloc[0].seed)
        for fraction in sorted(data.fraction.unique()):
            for method in ("substitution_identity", "residue_properties"):
                mask = (data.fraction.eq(fraction) & data.method.eq(method)
                        & data.head_type.eq("position_excluded_8k") & data.evaluation_group.eq("held_positions_only"))
                artifact = joblib.load(NONPLM / "heads" / f"{task}_{seed}_{method}_excluded_{int(fraction*100)}pct_8k.joblib")
                pipeline = artifact["pipeline"]
                value = float(pipeline.predict(np.zeros((1, artifact["n_features"]), dtype=np.float64))[0])
                old = data.loc[mask, "prediction"].to_numpy(dtype=float)
                if len(old):
                    error = np.abs(old-value)
                    if error.max() > 1e-10:
                        raise ValueError("Unexpected non-rounding difference for zero features")
                    changes += int((old != value).sum())
                    max_difference = max(max_difference, float(error.max()))
                    data.loc[mask, "prediction"] = value
        data.to_parquet(path, index=False)
        pd.DataFrame(metrics_from_predictions(data)).to_csv(
            NONPLM / "per_configuration" / f"{task}_{seed}_nonplm.csv", index=False)
    summarize()
    print(f"Zero-feature canonicalization: {changes} rows, maximum difference {max_difference:.3g} log10 units")


if __name__ == "__main__":
    main()

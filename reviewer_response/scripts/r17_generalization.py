#!/usr/bin/env python3
"""Review 2-17: interpolation vs extrapolation diagnostics.

Part A: test-set performance of the frozen-PLM ridge heads as a function of
Hamming distance to the closest training variant (position-level).

Part B: position-held-out evaluation. Random subsets of amino-acid positions
are completely excluded from training (all training variants carrying a
substitution at those positions are removed). Eligible extension variants are
used when available, but the retrained set is reported at its actual size and
is not assumed to reach 8,000 rows. The model is then evaluated separately on
variants mutated exclusively at held-out positions and variants mutated
exclusively at non-held-out positions.

Only SaProt-650M and ESMC-600M are used in Part B because the DPLM-2 cache
does not cover the 16k extension variants needed for topping up.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_common as rc

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", module="sklearn")

ALPHAS = np.logspace(-3, 4, 15)


def ridge() -> make_pipeline:
    return make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=ALPHAS, cv=5, scoring="neg_root_mean_squared_error"),
    )


def fit_predict(X_tr, y_tr, X_all) -> np.ndarray:
    model = ridge()
    model.fit(X_tr, y_tr)
    return model.predict(X_all)


def bin_label(d: int) -> str:
    if d <= 4:
        return str(d)
    return "5+"


def part_a(manifest: pd.DataFrame, tasks: list[str], models: dict[str, str], rows: list[dict]) -> None:
    for task in tasks:
        frame = rc.load_task(manifest, task)
        y = frame.label.to_numpy(dtype=np.float32)
        te = frame.split.eq("test").to_numpy()
        tr_idx = frame.index[frame.split.eq("train")].to_numpy()

        dist = rc.hamming_to_closest(
            frame.loc[te, "genotype"].tolist(), frame.loc[tr_idx, "genotype"].tolist()
        )
        bins = np.full(len(frame), "", dtype=object)
        bins[te] = [bin_label(d) for d in dist]
        for slug, cache in models.items():
            X = rc.embeddings_for_variant_ids(cache, frame.variant_id.tolist())
            pred = fit_predict(X[tr_idx], y[tr_idx], X)
            overall = rc.metrics(y[te], pred[te])
            rows.append({
                "task": task, "model": rc.MODEL_DISPLAY[slug], "distance_bin": "all",
                "n": overall["n"], "spearman": overall["spearman"], "r2": overall["r2"],
                "mae": float(np.abs(y[te].astype(float) - pred[te]).mean()),
            })
            for b in ("1", "2", "3", "4", "5+"):
                mask = te & (bins == b)
                if mask.sum() < 30:
                    continue
                m = rc.metrics(y[mask], pred[mask])
                rows.append({
                    "task": task, "model": rc.MODEL_DISPLAY[slug], "distance_bin": b,
                    "n": m["n"], "spearman": m["spearman"], "r2": m["r2"],
                    "mae": float(np.abs(y[mask].astype(float) - pred[mask]).mean()),
                })
        counts = pd.Series(bins).value_counts().to_dict()
        print(f"[A] {task}: hamming bins {counts}", flush=True)


def top_up(train_frame: pd.DataFrame, extension: pd.DataFrame, held_positions: set[int], budget: int) -> pd.DataFrame:
    """Keep training variants untouched by held-out positions; refill the budget
    with eligible rank-8k..16k variants that are also untouched."""
    keep = train_frame[
        train_frame.genotype.map(lambda g: not (rc.genotype_positions(g) & held_positions))
    ]
    need = budget - len(keep)
    if need > 0:
        ext = extension[
            extension.genotype.map(lambda g: not (rc.genotype_positions(g) & held_positions))
        ]
        keep = pd.concat([keep, ext.head(need)], ignore_index=True)
    return keep


def part_b(manifest8: pd.DataFrame, manifest16: pd.DataFrame, tasks: list[str], models: dict[str, str], rows: list[dict], fractions, seeds) -> None:
    for task in tasks:
        frame8 = rc.load_task(manifest8, task)
        frame16 = rc.load_task(manifest16, task)
        hold = frame16[~frame16.variant_id.isin(set(frame8.variant_id)) & frame16.split.eq("train")]
        y = frame16.label.to_numpy(dtype=np.float32)

        # labels/rows align only within the same manifest; rebuild per frame
        val_mask8 = frame8.split.eq("validation").to_numpy()
        test_mask8 = frame8.split.eq("test").to_numpy()

        all_positions = sorted({p for g in frame8.genotype for p in rc.genotype_positions(g)})

        for fraction in fractions:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                held = set(rng.choice(all_positions, int(len(all_positions) * fraction), replace=False))
                nonheld = set(all_positions) - held
                eval_mask = np.array(
                    [
                        bool(pos) and pos <= held
                        for pos in (rc.genotype_positions(g) for g in frame8.genotype)
                    ]
                )
                pure_nonheld_mask = np.array(
                    [
                        bool(pos) and pos <= nonheld
                        for pos in (rc.genotype_positions(g) for g in frame8.genotype)
                    ]
                )
                eval_pool = val_mask8 | test_mask8
                n_eval = int((eval_mask & eval_pool).sum())
                n_nonheld = int((pure_nonheld_mask & eval_pool).sum())
                if n_eval < 50:
                    print(f"[B] {task} frac={fraction} seed={seed}: only {n_eval} exclusive variants, skipped", flush=True)
                    continue
                for slug, cache in models.items():
                    X = rc.embeddings_for_variant_ids(cache, frame16.variant_id.tolist())
                    # map frame8 rows into frame16 index space
                    pos_in_16 = {v: i for i, v in enumerate(frame16.variant_id)}
                    idx8 = np.array([pos_in_16[v] for v in frame8.variant_id])

                    tr8_16 = np.array([pos_in_16[v] for v in frame8[frame8.split.eq("train")].variant_id])
                    # reference model fitted on the standard 8k split
                    y8 = frame8.label.to_numpy(dtype=np.float32)
                    tr8 = frame8.split.eq("train").to_numpy()
                    pred_full = fit_predict(X[tr8_16], y8[tr8], X[idx8])

                    kept = top_up(
                        frame8[frame8.split.eq("train")],
                        hold,
                        held,
                        int(tr8.sum()),
                    )
                    tr_kept_16 = np.array([pos_in_16[v] for v in kept.variant_id])
                    y_kept = kept.label.to_numpy(dtype=np.float32)
                    pred_held = fit_predict(X[tr_kept_16], y_kept, X[idx8])

                    ev = eval_mask & eval_pool
                    seen = pure_nonheld_mask & eval_pool
                    for tag, pred, mask in (
                        ("exclusive_heldout_positions__full_model", pred_full, ev),
                        ("exclusive_heldout_positions__heldout_model", pred_held, ev),
                        ("exclusive_nonheldout_positions__full_model", pred_full, seen),
                        ("exclusive_nonheldout_positions__heldout_model", pred_held, seen),
                    ):
                        m = rc.metrics(y8[mask], pred[mask])
                        rows.append({
                            "task": task, "model": rc.MODEL_DISPLAY[slug], "fraction": fraction,
                            "seed": seed, "n_held_positions": len(held),
                            "n_eval_exclusive_heldout": n_eval,
                            "n_eval_exclusive_nonheldout": n_nonheld,
                            "n_training_retrained": int(len(kept)),
                            "training_budget_reached": bool(len(kept) >= int(tr8.sum())),
                            "evaluation": tag, "n": m["n"],
                            "spearman": m["spearman"], "r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"],
                        })
                print(
                    f"[B] {task} frac={fraction} seed={seed}: "
                    f"n_exclusive_heldout={n_eval}, n_exclusive_nonheldout={n_nonheld}, "
                    f"retrained_n={len(kept)}",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-a", nargs="*", default=rc.TEM1_TEMPERATURE_TASKS)
    parser.add_argument(
        "--tasks-b", nargs="*",
        default=[f"TEM1_temp_{t}_log10Vmax_median" for t in (20, 25, 30, 35, 40, 42)],
    )
    parser.add_argument("--fractions", nargs="*", type=float, default=[0.3, 0.4])
    parser.add_argument("--seeds", nargs="*", type=int, default=[101, 202, 303])
    parser.add_argument("--skip-a", action="store_true")
    parser.add_argument("--skip-b", action="store_true")
    args = parser.parse_args()

    models = {"saprot_650m": "saprot_16k", "esmc_600m": "esmc_16k"}
    manifest8 = rc.load_manifest("8k")
    rows: list[dict] = []
    if not args.skip_a:
        part_a(manifest8, args.tasks_a, {"saprot_650m": "saprot_8k", "esmc_600m": "esmc_8k", "dplm2_650m": "dplm2_8k"}, rows)
        pd.DataFrame(rows).to_csv(rc.TABLES / "review2_17_hamming_bins.csv", index=False)
    if not args.skip_b:
        manifest16 = rc.load_manifest("16k")
        part_b(manifest8, manifest16, args.tasks_b, models, rows, args.fractions, args.seeds)
    out = pd.DataFrame(rows)
    out.to_csv(rc.TABLES / "review2_17_generalization.csv", index=False)
    print(out.head(20).to_string(index=False))
    print(f"wrote {rc.TABLES / 'review2_17_generalization.csv'}")


if __name__ == "__main__":
    main()

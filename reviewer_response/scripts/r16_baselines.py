#!/usr/bin/env python3
"""Review 2-16 / 3-1: benchmark frozen-PLM ridge heads against non-PLM baselines.

All methods are fit on the paper's own training split and evaluated on the
same validation and test splits for every TEM1 temperature task:

  plm_saprot / plm_esmc / plm_dplm2  frozen-embedding ridge (paper models)
  onehot_identity   ridge on substitution-identity indicators (no PLM)
  onehot_identity_covered  same model, evaluated only on test variants whose
                    constituent substitutions were all observed in training
  additive_singles  additive sum of measured single-mutant effects (training
                    single mutants only); 'covered' variant evaluated likewise
  physicochemical   ridge on interpretable property-delta features (BLOSUM62,
                    hydropathy, charge, size, pLDDT, RSA, mutation classes)
  residue_wise      ridge on position x physicochemical-property features for
                    positions covered by >=2 distinct training substitutions
  hamming_count     training mean per mutation count (Hamming distance to WT)

Outputs long-format and summary CSVs under review_response/tables/.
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


def mutation_count_mean_predictor(train: pd.DataFrame, eval_frame: pd.DataFrame) -> np.ndarray:
    means = train.groupby("n_mut").label.mean()
    overall = train.label.mean()
    return eval_frame["n_mut"].map(means).fillna(overall).to_numpy(dtype=float)


def additive_single_mutant_predictor(
    train: pd.DataFrame, eval_frame: pd.DataFrame
) -> tuple[np.ndarray, set[str]]:
    """y_hat = base + sum of single-mutant effects measured on training single mutants.

    Returns predictions and the set of substitutions with measured effects."""
    train = train.copy()
    singles = train[train.n_mut.eq(1)]
    base = singles.label.mean()
    effects = singles.assign(sub=singles.genotype).groupby("genotype").label.mean() - base
    measured = set(effects.index)
    preds = []
    for g in eval_frame.genotype:
        subs = rc.genotype_substitutions(g)
        total = base + sum(
            effects.get("".join([s, "_", str(p), "_", a]), 0.0) for s, p, a in subs
        )
        preds.append(total)
    return np.asarray(preds), measured


def run_task(manifest: pd.DataFrame, task: str, rows: list[dict]) -> None:
    frame = rc.load_task(manifest, task)
    frame = frame.assign(n_mut=frame.genotype.map(lambda g: len(rc.genotype_positions(g))))
    train = frame[frame.split.eq("train")]
    y = frame.label.to_numpy(dtype=np.float32)
    tr = frame.split.eq("train").to_numpy()
    va = frame.split.eq("validation").to_numpy()
    te = frame.split.eq("test").to_numpy()

    train_subs = set().union(*(rc.genotype_substitutions(g) for g in train.genotype))
    covered = frame.genotype.map(
        lambda g: bool(rc.genotype_substitutions(g)) and rc.genotype_substitutions(g) <= train_subs
    )
    covered_va = (va & covered.to_numpy())
    covered_te = (te & covered.to_numpy())

    predictions: dict[str, np.ndarray] = {}

    # --- frozen-PLM ridge heads (paper models, identical split) ---
    for slug, cache in (
        ("plm_saprot", "saprot_8k"),
        ("plm_esmc", "esmc_8k"),
        ("plm_dplm2", "dplm2_8k"),
    ):
        X = rc.embeddings_for_variant_ids(cache, frame.variant_id.tolist())
        model = ridge()
        model.fit(X[tr], y[tr])
        predictions[slug] = model.predict(X)

    # --- substitution-identity ridge (no PLM) ---
    X, cols = rc.substitution_onehot(train.genotype.tolist(), frame.genotype.tolist())
    model = ridge()
    model.fit(X[tr], y[tr])
    predictions["onehot_identity"] = model.predict(X)

    # --- interpretable physicochemical ridge ---
    Xp = rc.substitution_property_deltas(frame.genotype.tolist())
    model = ridge()
    model.fit(Xp[tr], y[tr])
    predictions["physicochemical"] = model.predict(Xp)

    # --- residue-wise position x property ridge (review 3-1) ---
    Xr, _ = rc.residue_property_features(train.genotype.tolist(), frame.genotype.tolist())
    model = ridge()
    model.fit(Xr[tr], y[tr])
    predictions["residue_wise"] = model.predict(Xr)

    # --- non-fitted baselines ---
    predictions["hamming_count"] = mutation_count_mean_predictor(train, frame)
    add_pred, measured_subs = additive_single_mutant_predictor(train, frame)
    predictions["additive_singles"] = add_pred
    covered_meas = frame.genotype.map(
        lambda g: bool(rc.genotype_substitutions(g)) and rc.genotype_substitutions(g) <= measured_subs
    ).to_numpy()

    name = {
        "plm_saprot": "Frozen-PLM ridge (SaProt-650M)",
        "plm_esmc": "Frozen-PLM ridge (ESMC-600M)",
        "plm_dplm2": "Frozen-PLM ridge (DPLM-2-650M)",
        "onehot_identity": "Substitution-identity ridge (no PLM)",
        "physicochemical": "Physicochemical-property ridge (no PLM)",
        "residue_wise": "Residue-wise property ridge (no PLM)",
        "hamming_count": "Hamming-distance-to-WT mean",
        "additive_singles": "Additive measured single-mutant effects",
    }
    active = frame.activity.eq("active").to_numpy()
    for key, pred in predictions.items():
        for split_name, mask in (
            ("validation", va),
            ("test", te),
        ):
            m = rc.metrics(y[mask], pred[mask])
            rows.append({"task": task, "baseline": name[key], "baseline_key": key, "split": split_name, "subset": "all", **m})
            for act_name, act_mask in (("active_only", active), ("inactive_only", ~active)):
                sub = mask & act_mask
                if sub.sum() < 30:
                    continue
                m = rc.metrics(y[sub], pred[sub])
                rows.append({"task": task, "baseline": name[key], "baseline_key": key, "split": split_name, "subset": act_name, **m})
        # covered-subset evaluations
        if key == "onehot_identity":
            for split_name, mask in (("validation", covered_va), ("test", covered_te)):
                m = rc.metrics(y[mask], pred[mask])
                rows.append({"task": task, "baseline": name[key], "baseline_key": key, "split": split_name, "subset": "covered", **m})
        if key == "additive_singles":
            add_va = va & covered_meas
            add_te = te & covered_meas
            for split_name, mask in (("validation", add_va), ("test", add_te)):
                m = rc.metrics(y[mask], pred[mask])
                rows.append({"task": task, "baseline": name[key], "baseline_key": key, "split": split_name, "subset": "covered", **m})
    # persist per-variant predictions for reproducibility
    pred_dir = rc.TABLES.parent / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {key: pred for key, pred in predictions.items()} | {"genotype": frame.genotype, "label": y, "split": frame.split, "activity": frame.activity}
    ).to_parquet(pred_dir / f"{task}_predictions.parquet")
    print(f"{task}: done", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=rc.TEM1_TEMPERATURE_TASKS)
    parser.add_argument("--out", default=str(rc.TABLES / "review2_16_baselines_all_tasks.csv"))
    args = parser.parse_args()

    manifest = rc.load_manifest("8k")
    rows: list[dict] = []
    for task in args.tasks:
        run_task(manifest, task, rows)
    result = pd.DataFrame(rows)
    result.to_csv(args.out, index=False)

    summary = (
        result.groupby(["baseline", "split", "subset"], as_index=False)
        .agg(n_tasks=("n", "count"), mean_spearman=("spearman", "mean"), sd_spearman=("spearman", "std"), mean_r2=("r2", "mean"), sd_r2=("r2", "std"), mean_rmse=("rmse", "mean"), mean_mae=("mae", "mean"))
    )
    summary_path = Path(args.out).with_name("review2_16_baselines_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"wrote {args.out} and {summary_path}")


if __name__ == "__main__":
    main()

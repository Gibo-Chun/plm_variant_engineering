#!/usr/bin/env python3
"""Matched non-PLM full/excluded heads for the existing fixed-8k gradient.

No new splits are sampled. Every method reads precisely the same ordered
training/evaluation manifests used by the PLM heads, and learned heads use the
same scaler, five-fold RidgeCV alpha grid and training-RMSE criterion.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import review_common as rc
from prepare_position_gradient import CLASS_COUNTS, FRACTIONS, OUT, SEEDS, TEMPERATURES
from r17_position_gradient import ALPHAS, score

NONPLM = OUT / "non_plm"
METHODS = {
    "physicochemical_structure": "Physicochemical / structural ridge",
    "shared_substitution_type": "Shared substitution-type ridge",
    "substitution_identity": "Position-specific substitution ridge",
    "residue_properties": "Position × property ridge",
    "hamming_mean": "Hamming-count mean",
    "additive_singles": "Incomplete single-effect additive reference",
    "constant_mean": "Training-label mean",
    "constant_median": "Training-label median",
}
RIDGE_METHODS = set(list(METHODS)[:4])
SHARED_COLUMNS = [f"{s}>{a}" for s in rc.AA for a in rc.AA if s != a]
FEATURE_VERSION = "matched_nonplm_gradient_v1"


def fingerprint(frame: pd.DataFrame) -> str:
    lines = [f"{r.variant_id}|{r.label:.17g}|{r.activity}" for r in frame.itertuples()]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def shared_features(genotypes: list[str]) -> np.ndarray:
    lookup = {key: i for i, key in enumerate(SHARED_COLUMNS)}
    x = np.zeros((len(genotypes), len(SHARED_COLUMNS)), dtype=np.float64)
    for i, g in enumerate(genotypes):
        for src, _, dst in rc.parse_genotype(g) or []:
            if src != dst:
                x[i, lookup[f"{src}>{dst}"]] += 1
    return x


def prepare_features(root: Path) -> None:
    train = pd.read_parquet(OUT / "training_manifest.parquet")
    ev = pd.read_parquet(OUT / "evaluation_manifest.parquet")
    unique = (pd.concat([train[["variant_id", "genotype"]], ev[["variant_id", "genotype"]]])
              .drop_duplicates("variant_id").sort_values("variant_id"))
    if unique.variant_id.nunique() != unique.genotype.nunique():
        raise ValueError("Unexpected genotype/sequence mapping")
    genotypes = unique.genotype.tolist()
    cache = root / "feature_cache"
    cache.mkdir(exist_ok=True)
    ids_path = cache / "ids.npy"
    if ids_path.exists():
        if np.load(ids_path, allow_pickle=False).tolist() != unique.variant_id.tolist():
            raise ValueError("Non-PLM feature cache IDs mismatch")
        if all((cache / f"{key}.npy").exists() for key in ("physicochemical_structure", "shared_substitution_type")):
            return
    np.save(ids_path, unique.variant_id.to_numpy(dtype="U20"))
    properties = rc.substitution_property_deltas(genotypes).astype(np.float64)
    types = shared_features(genotypes)
    assert np.isfinite(properties).all() and np.isfinite(types).all()
    np.save(cache / "physicochemical_structure.npy", properties)
    np.save(cache / "shared_substitution_type.npy", types)
    print(f"Prepared label-free non-PLM features for {len(unique):,} variants", flush=True)


def ridge_predict(chosen: pd.DataFrame, evaluation: pd.DataFrame, method: str, cache, cache_index):
    train_g, eval_g = chosen.genotype.tolist(), evaluation.genotype.tolist()
    columns = None
    if method in ("physicochemical_structure", "shared_substitution_type"):
        matrix = cache[method]
        xtr = matrix[[cache_index[v] for v in chosen.variant_id]].astype(np.float64)
        xev = matrix[[cache_index[v] for v in evaluation.variant_id]].astype(np.float64)
        if method == "shared_substitution_type":
            columns = SHARED_COLUMNS
    elif method == "substitution_identity":
        x, columns = rc.substitution_onehot(train_g, train_g + eval_g)
        xtr, xev = x[:len(chosen)].astype(np.float64), x[len(chosen):].astype(np.float64)
    elif method == "residue_properties":
        x, columns = rc.residue_property_features(train_g, train_g + eval_g)
        xtr, xev = x[:len(chosen)].astype(np.float64), x[len(chosen):].astype(np.float64)
    else:
        raise ValueError(method)
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, cv=5, scoring="neg_root_mean_squared_error"))
    with threadpool_limits(limits=4):
        model.fit(xtr, chosen.label.to_numpy(dtype=np.float64))
        predictions = model.predict(xev)
        zero_rows = ~np.any(xev, axis=1)
        if zero_rows.any():
            # Equal zero-feature inputs must not acquire artificial ranking
            # from batch-matrix floating-point summation differences.
            predictions[zero_rows] = model.predict(np.zeros((1, xtr.shape[1]), dtype=np.float64))[0]
    artifact = {"kind": "ridge", "method": method, "feature_columns": columns,
                "pipeline": model, "n_features": xtr.shape[1], "best_alpha": float(model[-1].alpha_),
                "feature_version": FEATURE_VERSION}
    return predictions, artifact


def simple_predict(chosen: pd.DataFrame, evaluation: pd.DataFrame, method: str):
    y = chosen.label.to_numpy(dtype=float)
    eval_g = evaluation.genotype.tolist()
    if method in ("constant_mean", "constant_median"):
        base = float(np.mean(y) if method == "constant_mean" else np.median(y))
        prediction = np.full(len(evaluation), base, dtype=float)
        artifact = {"kind": "constant", "value": base}
    elif method == "hamming_mean":
        nmut = chosen.genotype.map(lambda g: len(rc.genotype_positions(g)))
        means = pd.Series(y).groupby(nmut.to_numpy()).mean().to_dict()
        base = float(y.mean())
        prediction = np.asarray([means.get(len(rc.genotype_positions(g)), base) for g in eval_g])
        artifact = {"kind": "mutation_count_mean", "means": means, "fallback": base}
    elif method == "additive_singles":
        singles = chosen[chosen.genotype.map(lambda g: len(rc.genotype_positions(g)) == 1)]
        if singles.empty:
            raise ValueError("No exact single mutants in training")
        base = float(singles.label.mean())
        effects = (singles.groupby("genotype").label.mean() - base).to_dict()
        prediction = np.asarray([base + sum(effects.get(f"{s}_{p}_{a}", 0.0)
                                           for s, p, a in rc.parse_genotype(g) or []) for g in eval_g])
        artifact = {"kind": "incomplete_single_effect_sum", "intercept": base,
                    "effects": effects, "missing_effect": 0.0,
                    "n_training_exact_singles": len(singles)}
    else:
        raise ValueError(method)
    artifact.update({"method": method, "feature_version": FEATURE_VERSION,
                     "best_alpha": np.nan, "n_features": 0})
    return prediction, artifact


def metrics_from_predictions(pred: pd.DataFrame) -> list[dict]:
    rows = []
    for (fraction, head_type, model, method), group in pred.groupby(["fraction", "head_type", "model", "method"]):
        meta = group.iloc[0]
        for split in ("validation_plus_test", "validation", "test"):
            sub = group if split == "validation_plus_test" else group[group.original_split.eq(split)]
            for category in ("held_positions_only", "nonheld_positions_only", "mixed_positions"):
                pool = sub[sub.evaluation_group.eq(category)]
                for activity in ("all", "active_only"):
                    selected = pool if activity == "all" else pool[pool.activity.eq("active")]
                    s = score(selected.label, selected.prediction)
                    if len(selected) < 3:
                        status = "too_few_samples"
                    elif selected.label.nunique() < 2:
                        status = "constant_labels"
                    elif selected.prediction.nunique() < 2:
                        status = "constant_predictions"
                    else:
                        status = "defined"
                    rows.append({"task": meta.task, "temperature": int(meta.temperature), "seed": int(meta.seed),
                                 "fraction": fraction, "model": model, "method": method, "head_type": head_type,
                                 "split": split, "evaluation_group": category, "activity_subset": activity,
                                 "n_train": 8000, "n_train_active": 3600, "n_train_inactive": 4400,
                                 "training_sha256": meta.training_sha256, "best_alpha": meta.best_alpha,
                                 "spearman_status": status, "n_unique_predictions": selected.prediction.nunique(), **s})
    return rows


def run_task_seed(temp: int, seed: int) -> str:
    root = NONPLM
    task = f"TEM1_temp_{temp}_log10Vmax_median"
    pred_path = root / "predictions" / f"{task}_{seed}_nonplm.parquet"
    metric_path = root / "per_configuration" / f"{task}_{seed}_nonplm.csv"
    if pred_path.exists() and metric_path.exists():
        return f"Cached {task} seed={seed}"
    started = time.time()
    train = pd.read_parquet(OUT / "training_manifest.parquet")
    train = train[train.task.eq(task) & train.seed.eq(seed)]
    ev = pd.read_parquet(OUT / "evaluation_manifest.parquet")
    ev = ev[ev.task.eq(task) & ev.seed.eq(seed)]
    eval_unique = ev.drop_duplicates("variant_id").copy()
    ids = np.load(root / "feature_cache" / "ids.npy", allow_pickle=False).tolist()
    index = {value: i for i, value in enumerate(ids)}
    cache = {method: np.load(root / "feature_cache" / f"{method}.npy", mmap_mode="r")
             for method in ("physicochemical_structure", "shared_substitution_type")}
    predictions, artifacts, audit = {}, {}, []
    held_table = pd.read_csv(OUT / "held_positions.csv")
    for fraction in (0.0, *FRACTIONS):
        chosen = train[train.fraction.eq(fraction)].copy()
        assert len(chosen) == chosen.variant_id.nunique() == 8000
        assert chosen.activity.value_counts().to_dict() == CLASS_COUNTS
        assert not set(chosen.variant_id) & set(eval_unique.variant_id)
        if fraction > 0:
            entry = held_table[held_table.seed.eq(seed) & held_table.fraction.eq(fraction)].iloc[0]
            held = set(map(int, entry.held_positions.split(",")))
            assert all(not rc.genotype_positions(g) & held for g in chosen.genotype)
        training_sha = fingerprint(chosen)
        for method in METHODS:
            if method in RIDGE_METHODS:
                prediction, artifact = ridge_predict(chosen, eval_unique, method, cache, index)
            else:
                prediction, artifact = simple_predict(chosen, eval_unique, method)
            if not np.isfinite(prediction).all():
                raise ValueError(f"Nonfinite non-PLM predictions: {method}")
            artifact.update({"training_sha256": training_sha, "n_train": 8000,
                             "training_variant_ids": chosen.variant_id.tolist(),
                             "activity_counts": CLASS_COUNTS, "task": task, "seed": seed,
                             "training_fraction": fraction, "alphas": ALPHAS.tolist() if method in RIDGE_METHODS else [],
                             "cv": 5 if method in RIDGE_METHODS else None,
                             "cv_scoring": "neg_root_mean_squared_error" if method in RIDGE_METHODS else None})
            suffix = "full_8k" if fraction == 0 else f"excluded_{int(fraction*100)}pct_8k"
            joblib.dump(artifact, root / "heads" / f"{task}_{seed}_{method}_{suffix}.joblib", compress=3)
            predictions[(method, fraction)] = dict(zip(eval_unique.variant_id, prediction))
            artifacts[(method, fraction)] = artifact
            audit.append({"task": task, "temperature": temp, "seed": seed, "training_fraction": fraction,
                          "method": method, "model": METHODS[method], "training_sha256": training_sha,
                          "n_train": 8000, "n_train_active": 3600, "n_train_inactive": 4400,
                          "n_features": artifact["n_features"], "best_alpha": artifact["best_alpha"],
                          "cv": 5 if method in RIDGE_METHODS else None,
                          "feature_version": FEATURE_VERSION})
    views = []
    for fraction in FRACTIONS:
        eval_subset = ev[ev.fraction.eq(fraction)]
        for head_type, training_fraction in (("full_8k", 0.0), ("position_excluded_8k", fraction)):
            for method, display in METHODS.items():
                view = eval_subset.copy()
                artifact = artifacts[(method, training_fraction)]
                view["prediction"] = view.variant_id.map(predictions[(method, training_fraction)])
                view["model"], view["method"], view["head_type"] = display, method, head_type
                view["training_sha256"] = artifact["training_sha256"]
                view["best_alpha"] = artifact["best_alpha"]
                view["n_train"], view["n_train_active"], view["n_train_inactive"] = 8000, 3600, 4400
                views.append(view)
    pred = pd.concat(views, ignore_index=True)
    pred.to_parquet(pred_path, index=False)
    pd.DataFrame(metrics_from_predictions(pred)).to_csv(metric_path, index=False)
    pd.DataFrame(audit).to_csv(root / "training_audit" / f"{task}_{seed}.csv", index=False)
    return f"Done {task} seed={seed}: 40 non-PLM heads/references, {time.time()-started:.1f}s"


def summarize() -> None:
    files = sorted((NONPLM / "per_configuration").glob("*.csv"))
    if len(files) != 18:
        raise ValueError(f"Expected 18 non-PLM task/seed files, found {len(files)}")
    metrics = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    metrics.to_csv(NONPLM / "metrics.csv", index=False)
    groups = ["model", "fraction", "head_type", "split", "evaluation_group", "activity_subset"]
    summary = (metrics.groupby(groups, as_index=False)
               .agg(n_configurations=("task", "count"), n_temperatures=("temperature", "nunique"),
                    n_seeds=("seed", "nunique"), n_valid_spearman=("spearman", "count"),
                    mean_spearman=("spearman", "mean"), sd_spearman=("spearman", "std"),
                    n_valid_r2=("r2", "count"), mean_r2=("r2", "mean"), sd_r2=("r2", "std"),
                    mean_mae=("mae", "mean"), sd_mae=("mae", "std"),
                    mean_eval_n=("n", "mean"), min_eval_n=("n", "min"), max_eval_n=("n", "max"),
                    n_constant_prediction_groups=("spearman_status", lambda x: int(x.eq("constant_predictions").sum())),
                    n_sparse_groups=("sparse_group", "sum"), min_train_n=("n_train", "min"), max_train_n=("n_train", "max")))
    assert summary.n_configurations.eq(18).all() and summary.min_train_n.eq(8000).all()
    summary.to_csv(NONPLM / "summary.csv", index=False)
    primary = summary[summary.split.eq("validation_plus_test") & summary.evaluation_group.eq("held_positions_only") & summary.activity_subset.eq("all")]
    primary.to_csv(NONPLM / "primary_summary.csv", index=False)
    audits = pd.concat([pd.read_csv(path) for path in (NONPLM / "training_audit").glob("*.csv")], ignore_index=True)
    assert len(audits) == 720
    audits.to_csv(NONPLM / "training_audit.csv", index=False)
    all_metrics = pd.concat([pd.read_csv(OUT / "metrics.csv"), metrics], ignore_index=True)
    all_metrics.to_csv(NONPLM / "comparison_metrics.csv", index=False)
    all_summary = pd.concat([pd.read_csv(OUT / "summary.csv"), summary], ignore_index=True)
    all_summary.to_csv(NONPLM / "comparison_summary.csv", index=False)

    plm_metrics = pd.read_csv(OUT / "metrics.csv")
    pair_keys = ["task", "temperature", "seed", "fraction", "head_type", "split", "evaluation_group", "activity_subset"]
    pairs = []
    for plm in ("SaProt-650M", "ESMC-600M"):
        left = plm_metrics[plm_metrics.model.eq(plm)]
        for method, display in METHODS.items():
            right = metrics[metrics.method.eq(method)]
            joined = left.merge(right, on=pair_keys, validate="one_to_one", suffixes=("_plm", "_baseline"))
            if len(joined) != len(left) or not joined.n_plm.eq(joined.n_baseline).all():
                raise ValueError("Pairing changes evaluation membership")
            view = joined[pair_keys].copy()
            view["plm"], view["baseline"], view["baseline_method"] = plm, display, method
            view["n"] = joined.n_plm
            view["delta_spearman"] = joined.spearman_plm - joined.spearman_baseline
            view["delta_r2"] = joined.r2_plm - joined.r2_baseline
            view["delta_mae"] = joined.mae_baseline - joined.mae_plm
            view["spearman_plm"], view["spearman_baseline"] = joined.spearman_plm, joined.spearman_baseline
            view["r2_plm"], view["r2_baseline"] = joined.r2_plm, joined.r2_baseline
            view["mae_plm"], view["mae_baseline"] = joined.mae_plm, joined.mae_baseline
            pairs.append(view)
    paired = pd.concat(pairs, ignore_index=True)
    paired.to_csv(NONPLM / "paired_differences.csv", index=False)
    pair_summary = (paired.groupby(["plm", "baseline", "baseline_method", "fraction", "head_type", "split", "evaluation_group", "activity_subset"], as_index=False)
                    .agg(n_configurations=("task", "count"), n_valid_delta_spearman=("delta_spearman", "count"),
                         mean_delta_spearman=("delta_spearman", "mean"), sd_delta_spearman=("delta_spearman", "std"),
                         n_spearman_wins=("delta_spearman", lambda x: int((x > 0).sum())),
                         n_valid_delta_r2=("delta_r2", "count"),
                         mean_delta_r2=("delta_r2", "mean"), sd_delta_r2=("delta_r2", "std"),
                         n_r2_wins=("delta_r2", lambda x: int((x > 0).sum())),
                         mean_delta_mae=("delta_mae", "mean"), sd_delta_mae=("delta_mae", "std"),
                         n_mae_wins=("delta_mae", lambda x: int((x > 0).sum()))))
    pair_summary.to_csv(NONPLM / "paired_summary.csv", index=False)
    print(primary[["model", "fraction", "head_type", "mean_spearman", "mean_r2", "mean_mae", "n_valid_spearman"]].round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    NONPLM.mkdir(exist_ok=True)
    for folder in ("heads", "predictions", "per_configuration", "training_audit", "feature_cache"):
        (NONPLM / folder).mkdir(exist_ok=True)
    definition = {"feature_version": FEATURE_VERSION, "methods": METHODS, "ridge_methods": sorted(RIDGE_METHODS),
                  "same_ordered_manifests_as_plm": True, "train_budget": 8000, "activity_counts": CLASS_COUNTS,
                  "fractions": list(FRACTIONS), "seeds": list(SEEDS), "alphas": ALPHAS.tolist(),
                  "cv": 5, "cv_scoring": "neg_root_mean_squared_error",
                  "additive_missing_effects": "zero; training-exact-single mean intercept",
                  "no_evaluation_labels_used_to_choose_features_or_parameters": True,
                  "shared_type_columns": SHARED_COLUMNS}
    (NONPLM / "design.json").write_text(json.dumps(definition, indent=2) + "\n")
    if not args.summary_only:
        prepare_features(NONPLM)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(run_task_seed, temp, seed) for temp in TEMPERATURES for seed in SEEDS]
            for future in as_completed(futures):
                print(future.result(), flush=True)
    summarize()


if __name__ == "__main__":
    main()

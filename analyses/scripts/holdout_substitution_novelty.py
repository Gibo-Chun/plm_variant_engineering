#!/usr/bin/env python3
"""Substitution-novelty holdout: evaluate the paper's ridge heads on a re-derived
holdout that covers the ENTIRE raw dataset instead of only the pre-split
validation/test pools.

For every TEM-1 temperature task:
  * universe     = all genotypes measured at that temperature for that target
                   in the long-format kinetics table (labels identical to the
                   ones used in training: inactive variants carry the
                   per-task activity-floor constant);
  * holdout      = universe minus the 8,000 training genotypes (this contains
                   the original validation and test sets plus ~26k variants
                   that were never drawn into any split);
  * groups       = all_seen / mixed / all_unseen according to whether the
                   variant's constituent substitutions were observed in the
                   training split;
  * models       = SaProt-650M and ESMC-600M ridge heads (refit on the same
                   8,000 training genotypes with the same pipeline as the
                   paper) plus the substitution-identity ridge baseline.

Tasks run in a multiprocessing pool; each task's computation is independent
and deterministic, so results are identical to the sequential version.
"""

from __future__ import annotations

import hashlib
import os
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path

# limit per-worker BLAS threads BEFORE numpy import (workers are spawned fresh)
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as rc

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", module="sklearn")

ALPHAS = np.logspace(-3, 4, 15)
LONG_CSV = rc.LONG_CSV
WT = rc.read_wt()

_G = {}  # per-worker globals


def ridge():
    return make_pipeline(
        StandardScaler(), RidgeCV(alphas=ALPHAS, cv=5, scoring="neg_root_mean_squared_error")
    )


def spearman_safe(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 30 or np.unique(y).size < 2 or np.unique(p).size < 2:
        return np.nan
    return float(spearmanr(y, p).statistic)


def r2_safe(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 30 or np.unique(y).size < 2 or np.unique(p).size < 2:
        return np.nan
    r = float(pearsonr(y, p).statistic)
    return float(r * r)


def mae_safe(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) == 0:
        return np.nan
    return float(np.abs(y - p).mean())


def vid_of(genotypes: list[str]) -> np.ndarray:
    return np.array([
        hashlib.sha256(("TEM1|" + rc.apply_mutations(WT, g)).encode()).hexdigest()[:20]
        for g in genotypes
    ])


class MergedEmbeddings:
    def __init__(self, cache_name: str, model_slug: str):
        cached_ids, cached_emb = rc.load_embeddings(cache_name)
        index = dict(zip(cached_ids, range(len(cached_ids))))
        embs = [cached_emb]
        extra = rc.ANALYSIS_ROOT / "results" / "embeddings" / f"embeddings_{model_slug}_universe_missing.npz"
        data = np.load(extra, allow_pickle=True)
        index.update({g: len(cached_ids) + i for i, g in enumerate(data["genotypes"].tolist())})
        embs.append(data["embeddings"])
        self.index = index
        self.emb = np.concatenate(embs, axis=0)

    def get(self, variant_ids) -> np.ndarray:
        return self.emb[[self.index[v] for v in variant_ids]]


def _init_worker():
    _G["emb"] = {
        "Frozen-PLM ridge (SaProt-650M)": MergedEmbeddings("saprot_16k", "saprot_650m"),
        "Frozen-PLM ridge (ESMC-600M)": MergedEmbeddings("esmc_16k", "esmc_600m"),
        "Frozen-PLM ridge (DPLM-2-650M)": MergedEmbeddings("dplm2_8k", "dplm2_650m"),
    }


def mutation_count_mean(train_frame: pd.DataFrame, eval_genotypes: list[str]) -> np.ndarray:
    counts = train_frame.genotype.map(lambda g: len(rc.genotype_positions(g)))
    means = pd.Series(train_frame.label.to_numpy()).groupby(counts.to_numpy()).mean()
    overall = float(train_frame.label.mean())
    n = [len(rc.genotype_positions(g)) for g in eval_genotypes]
    return np.array([means.get(x, overall) for x in n], dtype=np.float32)


def additive_single_mutant(train_frame: pd.DataFrame, eval_genotypes: list[str]) -> np.ndarray:
    singles = train_frame[train_frame.genotype.map(lambda g: len(rc.genotype_positions(g)) == 1)]
    base = float(singles.label.mean())
    effects = singles.groupby("genotype").label.mean() - base
    out = np.empty(len(eval_genotypes), dtype=np.float32)
    for i, g in enumerate(eval_genotypes):
        out[i] = base + sum(
            effects.get(f"{s}_{p}_{a}", 0.0) for s, p, a in (rc.parse_genotype(g) or [])
        )
    return out


def run_task(payload):
    task, train_frame, uni = payload
    emb = _G["emb"]

    train_genos = set(train_frame.genotype)
    train_subs = set().union(*(rc.genotype_substitutions(g) for g in train_frame.genotype))

    hold = uni[~uni.genotype.isin(train_genos)].reset_index(drop=True)
    subs = hold.genotype.map(rc.genotype_substitutions)
    n_unseen = subs.map(lambda s: len(s - train_subs))
    n_seen = subs.map(lambda s: len(s & train_subs))
    hold["group"] = np.where(n_seen == 0, "all_unseen", np.where(n_unseen == 0, "all_seen", "mixed"))
    y_h = hold.label.to_numpy(dtype=np.float32)
    act = hold.activity.eq("active").to_numpy()
    groups = hold.group.to_numpy()
    vids = vid_of(hold.genotype.tolist())

    # non-PLM feature sets (identical definitions to r16_baselines.py)
    columns = sorted({f"{s}_{p}_{a}" for g in train_frame.genotype for s, p, a in (rc.parse_genotype(g) or [])})
    col_index = {c: j for j, c in enumerate(columns)}

    def onehot(genotypes) -> np.ndarray:
        X = np.zeros((len(genotypes), len(columns)), dtype=np.float32)
        for i, g in enumerate(genotypes):
            for s, p, a in rc.parse_genotype(g) or []:
                j = col_index.get(f"{s}_{p}_{a}")
                if j is not None:
                    X[i, j] = 1.0
        return X

    y_tr = train_frame.label.to_numpy(dtype=np.float32)

    hold_genos = hold.genotype.tolist()
    train_genos = train_frame.genotype.tolist()

    X_id_tr, X_id_hold = onehot(train_genos), onehot(hold_genos)
    X_pc_tr = rc.substitution_property_deltas(train_genos)
    X_pc_hold = rc.substitution_property_deltas(hold_genos)
    X_rw_tr, _ = rc.residue_property_features(train_genos, train_genos)
    X_rw_hold, _ = rc.residue_property_features(train_genos, hold_genos)

    preds = {}
    for name, Xtr, Xho in (
        ("Substitution-identity ridge (no PLM)", X_id_tr, X_id_hold),
        ("Physicochemical-property ridge (no PLM)", X_pc_tr, X_pc_hold),
        ("Residue-wise property ridge (no PLM)", X_rw_tr, X_rw_hold),
    ):
        model = ridge()
        model.fit(Xtr, y_tr)
        preds[name] = model.predict(Xho)
    preds["Hamming-distance-to-WT mean"] = mutation_count_mean(train_frame, hold_genos)
    preds["Additive measured single-mutant effects"] = additive_single_mutant(train_frame, hold_genos)

    for model_name, merged in emb.items():
        model = ridge()
        model.fit(merged.get(train_frame.variant_id.tolist()), y_tr)
        preds[model_name] = model.predict(merged.get(vids))

    rows = []
    for model_name, p in preds.items():
        def add(tag, mask):
            rows.append({
                "task": task, "model": model_name, "subset": tag,
                "n": int(mask.sum()),
                "spearman": spearman_safe(y_h[mask], p[mask]),
                "spearman_active": spearman_safe(y_h[mask & act], p[mask & act]),
                "r2": r2_safe(y_h[mask], p[mask]),
                "r2_active": r2_safe(y_h[mask & act], p[mask & act]),
                "mae": mae_safe(y_h[mask], p[mask]),
                "mae_active": mae_safe(y_h[mask & act], p[mask & act]),
            })
        add("holdout_all", np.ones(len(hold), dtype=bool))
        add("holdout_active_only", act)
        for grp in ("all_seen", "mixed", "all_unseen"):
            add(f"group_{grp}", groups == grp)
    print(f"{task}: holdout n={len(hold):,} (all_seen {int((groups=='all_seen').sum()):,}, "
          f"mixed {int((groups=='mixed').sum()):,}, all_unseen {int((groups=='all_unseen').sum()):,})", flush=True)
    return rows


def main() -> None:
    manifest = rc.load_manifest("8k")
    long = pd.read_csv(LONG_CSV, low_memory=False)
    long["genotype"] = long.genotype.astype(str)

    payloads = []
    for task in rc.TEM1_TEMPERATURE_TASKS:
        temp = int(task.split("_")[2])
        target = task.split("_", 3)[3]
        frame = manifest[manifest.task.eq(task)].reset_index(drop=True)
        train_frame = frame[frame.split.eq("train")][["genotype", "variant_id", "label"]].reset_index(drop=True)
        uni = long[(long.condition_value == temp) & (long.target.eq(target))][
            ["genotype", "value", "Sample"]
        ].drop_duplicates("genotype").reset_index(drop=True)
        uni.columns = ["genotype", "label", "activity"]
        uni["activity"] = uni.activity.str.lower()
        payloads.append((task, train_frame, uni))

    ctx = get_context("spawn")
    with ctx.Pool(6, initializer=_init_worker) as pool:
        results = pool.map(run_task, payloads)
    rows = [r for chunk in results for r in chunk]

    out = pd.DataFrame(rows)
    out.to_csv(rc.METRICS / "holdout_substitution_novelty.csv", index=False)
    summary = out.groupby(["subset", "model"], as_index=False).agg(
        n_tasks=("task", "count"), mean_n=("n", "mean"),
        mean_spearman=("spearman", "mean"), sd_spearman=("spearman", "std"),
        mean_spearman_active=("spearman_active", "mean"), sd_spearman_active=("spearman_active", "std"),
        mean_r2=("r2", "mean"), sd_r2=("r2", "std"),
        mean_mae=("mae", "mean"), sd_mae=("mae", "std"),
    )
    summary.to_csv(rc.METRICS / "holdout_substitution_novelty_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

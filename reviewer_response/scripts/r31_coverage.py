#!/usr/bin/env python3
"""Review 3-1: relationship between per-position training coverage and
validation accuracy of the frozen-PLM ridge heads.

For every temperature task and PLM (SaProt-650M / ESMC-600M), fit the paper's
8,000-genotype head, then for every mutated amino-acid position compute

  * training coverage  : number of training variants carrying any
                         substitution at that position
  * training diversity : number of distinct substitutions observed at that
                         position in the training split
  * validation MAE     : mean absolute prediction error over validation
                         variants that carry a substitution at the position

and correlate coverage/diversity with accuracy across positions (Spearman).
Outputs a per-position table and a per-task correlation summary.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_common as rc

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", module="sklearn")

ALPHAS = np.logspace(-3, 4, 15)


def ridge():
    return make_pipeline(
        StandardScaler(), RidgeCV(alphas=ALPHAS, cv=5, scoring="neg_root_mean_squared_error")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=rc.TEM1_TEMPERATURE_TASKS)
    parser.add_argument("--models", nargs="*", default=["saprot_8k", "esmc_8k"])
    args = parser.parse_args()

    manifest = rc.load_manifest("8k")
    positions_rows: list[dict] = []
    corr_rows: list[dict] = []

    for task in args.tasks:
        frame = rc.load_task(manifest, task)
        train = frame[frame.split.eq("train")]
        valid = frame[frame.split.eq("validation")]
        y = frame.label.to_numpy(dtype=np.float32)
        va = frame.split.eq("validation").to_numpy()
        tr = frame.split.eq("train").to_numpy()

        cover: dict[int, int] = {}
        diversity: dict[int, set] = {}
        for g in train.genotype:
            for s, p, a in rc.parse_genotype(g) or []:
                cover[p] = cover.get(p, 0) + 1
                diversity.setdefault(p, set()).add((s, a))

        for cache in args.models:
            X = rc.embeddings_for_variant_ids(cache, frame.variant_id.tolist())
            model = ridge()
            model.fit(X[tr], y[tr])
            pred = model.predict(X)
            resid = np.abs(y - pred)
            active = frame.activity.eq("active").to_numpy()

            positions = sorted({p for g in valid.genotype for p in rc.genotype_positions(g)})
            task_cov, task_err, task_div, task_err_all, task_r2 = [], [], [], [], []
            for p in positions:
                pos_mask = frame.genotype.map(lambda g, p=p: p in rc.genotype_positions(g)).to_numpy()
                mask = va & pos_mask & active
                if mask.sum() < 10:
                    continue
                mae = float(resid[mask].mean())
                yp, pp = y[mask].astype(float), pred[mask].astype(float)
                r2_act = float(pearsonr(yp, pp).statistic ** 2) if np.unique(yp).size > 1 and np.unique(pp).size > 1 else np.nan
                mask_all = va & pos_mask
                yp_all, pp_all = y[mask_all].astype(float), pred[mask_all].astype(float)
                r2_all = float(pearsonr(yp_all, pp_all).statistic ** 2) if np.unique(yp_all).size > 1 and np.unique(pp_all).size > 1 else np.nan
                task_cov.append(cover.get(p, 0))
                task_div.append(len(diversity.get(p, ())))
                task_err.append(mae)
                task_err_all.append(float(resid[mask_all].mean()))
                task_r2.append(r2_act)
                positions_rows.append({
                    "task": task, "model": rc.MODEL_DISPLAY[cache.replace("_8k", "_650m" if cache.startswith("saprot") else "_600m")],
                    "position": p, "training_coverage": cover.get(p, 0),
                    "training_diversity": len(diversity.get(p, ())),
                    "n_validation_variants": int(mask.sum()),
                    "validation_mae_active_only": mae,
                    "validation_mae_all": task_err_all[-1],
                    "validation_r2_active_only": r2_act,
                    "validation_r2_all": r2_all,
                })
            c_cov = spearmanr(task_cov, task_err).statistic
            c_div = spearmanr(task_div, task_err).statistic
            c_r2 = spearmanr(task_cov, task_r2).statistic
            corr_rows.append({
                "task": task, "model": rc.MODEL_DISPLAY[cache.replace("_8k", "_650m" if cache.startswith("saprot") else "_600m")],
                "n_positions": len(task_cov),
                "spearman_coverage_vs_mae_active": float(c_cov),
                "spearman_diversity_vs_mae_active": float(c_div),
                "spearman_coverage_vs_mae_all": float(spearmanr(task_cov, task_err_all).statistic),
                "spearman_coverage_vs_r2_active": float(c_r2),
            })
            print(f"{task} {cache}: rho(coverage, MAE active)={c_cov:.3f} rho(diversity, MAE active)={c_div:.3f}", flush=True)

    pd.DataFrame(positions_rows).to_csv(rc.TABLES / "review3_1_position_coverage_accuracy.csv", index=False)
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(rc.TABLES / "review3_1_coverage_correlation_by_task.csv", index=False)
    print(corr.describe().to_string())


if __name__ == "__main__":
    main()

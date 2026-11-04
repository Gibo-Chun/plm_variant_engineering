#!/usr/bin/env python3
"""Test-set observed-versus-predicted agreement for the two design models.

Produces per-target scatter figures (x = experimental log10 value, y = predicted
value, one panel per temperature), per-task and per-target summary tables, and
four-column handover CSV files for downstream analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import review_common as rc
import review_plotting as rp
from review_plotting import plt

PREDICTION_DIR = rc.TABLES.parent / "predictions"
HANDOVER_DIR = rc.TABLES.parent / "handover_test_predictions"
MODELS = (("SaProt-650M", "plm_saprot"), ("ESMC-600M", "plm_esmc"))


def load_test_table() -> pd.DataFrame:
    frames = []
    for task in rc.TEM1_TEMPERATURE_TASKS:
        frame = pd.read_parquet(
            PREDICTION_DIR / f"{task}_predictions.parquet",
            columns=["genotype", "label", "split", "plm_saprot", "plm_esmc"],
        )
        frame = frame[frame.split.eq("test")].copy()
        frame["task"] = task
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    if table.task.nunique() != 18:
        raise ValueError(f"Expected 18 test tasks, found {table.task.nunique()}")
    return rp.annotate_tasks(table)


def metric_rows(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task, group in table.groupby("task", sort=False):
        meta = group.iloc[0]
        for model, column in MODELS:
            scores = rc.metrics(group.label, group[column])
            rows.append({"task": task, "temperature": int(meta.temperature), "target": meta.target,
                         "model": model, "n": scores["n"], "spearman": scores["spearman"],
                         "r2": scores["r2"], "rmse": scores["rmse"], "mae": scores["mae"]})
    return pd.DataFrame(rows)


def draw_target(table: pd.DataFrame, metrics: pd.DataFrame, target: str) -> None:
    sub = table[table.target.eq(target)]
    rp.require_six_temperatures(sub)
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.8), layout="constrained")
    lo = float(min(sub.label.min(), sub.plm_saprot.min(), sub.plm_esmc.min()))
    hi = float(max(sub.label.max(), sub.plm_saprot.max(), sub.plm_esmc.max()))
    pad = (hi - lo) * 0.03
    n_max = int(sub.groupby("task").size().max())
    for ax, temperature in zip(axes.flat, rp.TEMPERATURES):
        group = sub[sub.temperature.eq(temperature)]
        ax.plot([lo, hi], [lo, hi], color="#999999", linewidth=1.0, linestyle="--", zorder=1)
        lines = []
        for i, (model, column) in enumerate(MODELS):
            ax.scatter(group.label, group[column], s=6, alpha=0.35,
                       marker=rp.MODEL_MARKERS[model], color=rp.MODEL_COLORS[model],
                       linewidths=0, label=model, zorder=2 + i)
            row = metrics[metrics.task.eq(group.task.iloc[0]) & metrics.model.eq(model)].iloc[0]
            lines.append((f"{'SaProt' if i == 0 else 'ESMC'}  Spearman ρ={row.spearman:.3f}  "
                          f"MAE={row.mae:.3f}  R²={row.r2:.3f}", rp.MODEL_COLORS[model]))
        for i, (text, color) in enumerate(lines):
            ax.text(0.025, 0.965 - i * 0.055, text, transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.6, color=color, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.2})
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{temperature} °C", loc="left", fontweight="bold")
        ax.grid(color="#dddddd", linewidth=0.6)
    axes[0, 0].legend(frameon=False, loc="lower right", fontsize=8.5,
                      markerscale=2.2, handletextpad=0.3)
    fig.supxlabel("Experimental value (log10 units) · test set", fontsize=10)
    fig.supylabel("Predicted value (log10 units)", fontsize=10)
    fig.suptitle(f"{rp.TARGET_LABELS[target]} · observed versus predicted on the test set\n"
                 f"SaProt-650M vs ESMC-600M frozen-PLM ridge heads; n={n_max:,} variants per "
                 "temperature; dashed diagonal = perfect prediction",
                 fontsize=12.5, fontweight="bold")
    rp.save_figure(fig, "review2_17_test_pred_obs", target)


def write_handover(table: pd.DataFrame) -> int:
    HANDOVER_DIR.mkdir(exist_ok=True)
    combined = []
    for task in rc.TEM1_TEMPERATURE_TASKS:
        sub = table[table.task.eq(task)][["genotype", "label", "plm_saprot", "plm_esmc"]].copy()
        sub.columns = ["variant", "experimental_value", "saprot_prediction", "esmc_prediction"]
        sub = sub.round(6)
        sub.to_csv(HANDOVER_DIR / f"{task}_test_pred_obs.csv", index=False)
        combined.append(sub.assign(task=task))
    all_tasks = pd.concat(combined, ignore_index=True)[
        ["task", "variant", "experimental_value", "saprot_prediction", "esmc_prediction"]]
    all_tasks.to_csv(HANDOVER_DIR / "ALL_TASKS_test_pred_obs_saprot_esmc.csv", index=False)
    return len(all_tasks)


def main() -> None:
    rp.configure_style()
    table = load_test_table()
    metrics = metric_rows(table)
    metrics.to_csv(rc.TABLES / "review2_17_test_pred_obs_summary.csv", index=False)
    by_target = (metrics.groupby(["target", "model"], as_index=False)
                 .agg(n_temperature_tasks=("temperature", "nunique"), mean_n=("n", "mean"),
                      mean_spearman=("spearman", "mean"), sd_spearman=("spearman", "std"),
                      mean_mae=("mae", "mean"), sd_mae=("mae", "std"),
                      mean_r2=("r2", "mean"), sd_r2=("r2", "std")))
    if not by_target.n_temperature_tasks.eq(6).all():
        raise ValueError("Test prediction summaries must span six temperatures per target")
    by_target.to_csv(rc.TABLES / "review2_17_test_pred_obs_by_target.csv", index=False)
    written = write_handover(table)
    for target in rp.TARGETS:
        draw_target(table, metrics, target)
    print(f"Wrote {written:,} handover rows to {HANDOVER_DIR}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Nested 1k–8k learning curves summarized separately over six temperatures."""

from __future__ import annotations

import numpy as np
import pandas as pd

import review_common as rc
import review_plotting as rp
from review_plotting import plt

RESULTS_8K = rc.CONDITIONED / "results" / "all_conditioned_models_all_sizes.csv"
RESULTS_16K = rc.CONDITIONED / "top2_16k" / "top2_8k_16k_results.csv"
SIZES = (1000, 2000, 4000, 8000)
COLUMNS = (
    ("spearman", "Spearman ρ · higher is better", "Spearman ρ"),
    ("mae", "MAE (log10 units; lower is better)", "MAE (log10 units)"),
    ("r2", "R² · higher is better", "R²"),
)


def label_variances() -> dict[str, dict[str, float]]:
    """Evaluation-label population variance per task, used to derive R² from RMSE.

    R² = 1 − RMSE² / Var(y) holds exactly because RMSE² = SSE/n and
    Var(y) = SST/n use the same population normalisation as sklearn's r2_score.
    """
    variances: dict[str, dict[str, float]] = {}
    for path in sorted((rc.TABLES.parent / "predictions").glob("*_predictions.parquet")):
        task = path.name[: -len("_predictions.parquet")]
        frame = pd.read_parquet(path, columns=["label", "split"])
        variances[task] = {
            split: float(frame[frame.split.eq(split)].label.var(ddof=0))
            for split in ("validation", "test")
        }
    if len(variances) != 18:
        raise ValueError(f"Expected 18 prediction files, found {len(variances)}")
    return variances


def draw_target(summary: pd.DataFrame, target: str) -> None:
    data = summary[summary.target.eq(target) & summary.train_size.isin(SIZES)]
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.2), sharey="col", layout="constrained")
    letters = (("A", "B", "C"), ("D", "E", "F"))
    for col, (metric, ylabel, short) in enumerate(COLUMNS):
        limits = []
        for row, phase in enumerate(("validation", "test")):
            ax = axes[row, col]
            for j, model in enumerate(rp.MODEL_ORDER):
                group = data[data.model.eq(model)].set_index("train_size").reindex(SIZES)
                metric_key = f"{phase}_{metric}"
                if not group.n_temperature_tasks.eq(6).all() or group[f"mean_{metric_key}"].isna().any():
                    raise ValueError(f"Learning curve incomplete for {target}, {model}, {metric_key}")
                mean, sd = group[f"mean_{metric_key}"], group[f"sd_{metric_key}"]
                # Slight marker offsets separate otherwise coincident model SD bars.
                x = np.asarray(SIZES) + (j - 1) * 45
                ax.errorbar(x, mean, yerr=sd, marker=rp.MODEL_MARKERS[model],
                            color=rp.MODEL_COLORS[model], ms=5.5, capsize=3,
                            linewidth=1.5, label=model)
                limits.extend((mean - sd).tolist() + (mean + sd).tolist())
            ax.set_title(f"{letters[row][col]}  {phase.capitalize()} · {short}",
                         loc="left", fontweight="bold")
            ax.set_ylabel(f"{phase.capitalize()} {ylabel}")
            ax.set_xlim(0, 8250)
            ax.set_xticks(np.arange(1000, 8001, 1000), [f"{i}k" for i in range(1, 9)])
            if row == 1:
                ax.set_xlabel("Training genotypes")
            ax.grid(color="#dddddd", linewidth=0.6)
        low, high = float(min(limits)), float(max(limits))
        padding = max(0.03, (high - low) * 0.10)
        if metric == "mae":
            if low < 0:
                raise ValueError("MAE must be nonnegative")
            for row in range(2):
                axes[row, col].set_ylim(0.0, high + padding)
        else:
            for row in range(2):
                axes[row, col].set_ylim(max(-0.30, low - padding), min(1.0, high + padding))
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"{rp.TARGET_LABELS[target]} · nested training-size analysis\n"
                 "Mean ± SD across six temperatures; only 1k, 2k, 4k, 8k are evaluated. "
                 "R² is derived exactly from RMSE and evaluation-label variance",
                 fontsize=12.5, fontweight="bold")
    rp.save_figure(fig, "review3_3_learning_curve", target)


def main() -> None:
    rp.configure_style()
    variances = label_variances()
    nested = pd.read_csv(RESULTS_8K, low_memory=False)
    nested = nested[nested.task.isin(rc.TEM1_TEMPERATURE_TASKS)].copy()
    nested = nested[["model", "task", "train_size", "n_validation", "n_test",
                     "validation_spearman", "validation_rmse", "validation_mae",
                     "spearman", "rmse", "mae", "best_alpha"]].rename(
        columns={"spearman": "test_spearman", "rmse": "test_rmse", "mae": "test_mae"})
    nested["source"] = "nested_subsets_1k_2k_4k_8k"
    extension = pd.read_csv(RESULTS_16K, low_memory=False)
    extension = extension[extension.task.isin(rc.TEM1_TEMPERATURE_TASKS)]
    extension = extension[["model", "task", "train_size", "n_validation", "n_test",
                           "validation_spearman", "validation_rmse", "validation_mae",
                           "test_spearman", "test_rmse", "test_mae", "best_alpha"]].copy()
    extension["source"] = "refit_8k_vs_16k"
    merged = (pd.concat([nested, extension], ignore_index=True)
              .drop_duplicates(["model", "task", "train_size"], keep="last")
              .sort_values(["model", "task", "train_size"]))
    merged["validation_r2"] = 1.0 - merged.validation_rmse ** 2 / merged.task.map(
        lambda task: variances[task]["validation"])
    merged["test_r2"] = 1.0 - merged.test_rmse ** 2 / merged.task.map(
        lambda task: variances[task]["test"])
    merged.to_csv(rc.TABLES / "review3_3_nested_training_sizes.csv", index=False)
    annotated = rp.annotate_tasks(merged)
    summary = (annotated.groupby(["target", "model", "train_size"], as_index=False)
               .agg(n_temperature_tasks=("temperature", "nunique"),
                    mean_validation_spearman=("validation_spearman", "mean"),
                    sd_validation_spearman=("validation_spearman", "std"),
                    mean_test_spearman=("test_spearman", "mean"), sd_test_spearman=("test_spearman", "std"),
                    mean_validation_mae=("validation_mae", "mean"), sd_validation_mae=("validation_mae", "std"),
                    mean_test_mae=("test_mae", "mean"), sd_test_mae=("test_mae", "std"),
                    mean_validation_r2=("validation_r2", "mean"), sd_validation_r2=("validation_r2", "std"),
                    mean_test_r2=("test_r2", "mean"), sd_test_r2=("test_r2", "std"),
                    mean_validation_rmse=("validation_rmse", "mean"),
                    mean_test_rmse=("test_rmse", "mean")))
    if not summary[summary.train_size.isin(SIZES)].n_temperature_tasks.eq(6).all():
        raise ValueError("Each 1k–8k learning curve must contain six temperatures")
    summary.to_csv(rc.TABLES / "review3_3_nested_training_sizes_by_target_summary.csv", index=False)

    matched_rows = []
    for (target, model), group in annotated.groupby(["target", "model"]):
        tasks16 = group[group.train_size.eq(16000)].task.unique()
        if not len(tasks16):
            continue
        same = group[group.task.isin(tasks16)]
        row = {"target": target, "model": model, "n_matched_temperatures": len(tasks16)}
        for size in (8000, 16000):
            selected = same[same.train_size.eq(size)]
            row[f"validation_{size}"] = selected.validation_spearman.mean()
            row[f"test_{size}"] = selected.test_spearman.mean()
        matched_rows.append(row)
    pd.DataFrame(matched_rows).to_csv(rc.TABLES / "review3_3_matched_8k_vs_16k_by_target.csv", index=False)
    for target in rp.TARGETS:
        draw_target(summary, target)


if __name__ == "__main__":
    main()

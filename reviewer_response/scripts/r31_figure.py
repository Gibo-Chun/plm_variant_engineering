#!/usr/bin/env python3
"""Position coverage/error plots, one kinetic target per six-temperature file."""

from __future__ import annotations

import numpy as np
import pandas as pd

import review_common as rc
import review_plotting as rp
from review_plotting import plt

MODELS = rp.MODEL_ORDER[:2]
COVERAGE_EDGES = (0, 50, 80, 110, 140, np.inf)
COVERAGE_LABELS = ("<50", "50–79", "80–109", "110–139", "≥140")


def build_summary(positions: pd.DataFrame) -> pd.DataFrame:
    data = positions.copy().sort_values(["task", "model", "position"])
    coverage = data.training_coverage
    if (coverage < 0).any() or not np.equal(coverage, np.floor(coverage)).all():
        raise ValueError("Training coverage must contain nonnegative integer counts")
    data["coverage_interval"] = pd.cut(
        coverage, bins=COVERAGE_EDGES, labels=COVERAGE_LABELS, right=False,
    )
    if data.coverage_interval.isna().any():
        raise ValueError("A position falls outside the fixed coverage intervals")
    task_bins = (
        data.groupby(["task", "temperature", "model", "target", "coverage_interval"],
                     as_index=False, observed=True)
        .agg(mean_coverage=("training_coverage", "mean"),
             min_observed_coverage=("training_coverage", "min"),
             max_observed_coverage=("training_coverage", "max"),
             mean_mae=("validation_mae_active_only", "mean"),
             mean_r2=("validation_r2_active_only", "mean"),
             n_positions=("position", "count"))
    )
    expected_groups = data.groupby(["task", "model"]).ngroups * len(COVERAGE_LABELS)
    if len(task_bins) != expected_groups:
        raise ValueError("Each temperature/model must have five nonempty fixed intervals")
    task_bins.to_csv(rc.TABLES / "review3_1_coverage_interval_mae_by_temperature.csv", index=False)
    summary = (
        task_bins.groupby(["target", "model", "coverage_interval"], as_index=False, observed=True)
        .agg(mean_coverage=("mean_coverage", "mean"),
             mean_mae=("mean_mae", "mean"), sd_mae=("mean_mae", "std"),
             mean_r2=("mean_r2", "mean"), sd_r2=("mean_r2", "std"),
             n_temperature_tasks=("temperature", "nunique"),
             min_positions_per_bin=("n_positions", "min"),
             max_positions_per_bin=("n_positions", "max"),
             total_position_task_rows=("n_positions", "sum"),
             min_observed_coverage=("min_observed_coverage", "min"),
             max_observed_coverage=("max_observed_coverage", "max"))
    )
    if not summary.n_temperature_tasks.eq(6).all():
        raise ValueError("Fixed-interval summaries must have six temperatures per target")
    summary.to_csv(rc.TABLES / "review3_1_coverage_interval_mae_summary.csv", index=False)
    return summary


def draw_target(curves: pd.DataFrame, correlations: pd.DataFrame, target: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 9.2), layout="constrained")
    sub = curves[curves.target.eq(target)]
    for ax, column, ylabel, title in (
        (axes[0, 0], "mae", "Position-level active-validation MAE",
         "A  MAE by actual training-coverage count"),
        (axes[0, 1], "r2", "Position-level active-validation R²",
         "B  R² by actual training-coverage count"),
    ):
        limits = []
        for i, model in enumerate(MODELS):
            group = (sub[sub.model.eq(model)].set_index("coverage_interval")
                     .reindex(COVERAGE_LABELS))
            if group[f"mean_{column}"].isna().any():
                raise ValueError(f"Missing interval {column} for {target}, {model}")
            x = np.arange(len(COVERAGE_LABELS)) + (i - 0.5) * 0.06
            ax.errorbar(x, group[f"mean_{column}"], yerr=group[f"sd_{column}"],
                        color=rp.MODEL_COLORS[model], marker=rp.MODEL_MARKERS[model],
                        ms=5.5, capsize=3, linewidth=1.5, label=model)
            limits.extend((group[f"mean_{column}"] - group[f"sd_{column}"]).tolist())
            limits.extend((group[f"mean_{column}"] + group[f"sd_{column}"]).tolist())
        low, high = min(limits), max(limits)
        padding = max(0.03, (high - low) * 0.15)
        if column == "mae":
            if low < 0:
                raise ValueError("MAE must be nonnegative")
            ax.set_ylim(max(0.0, low - padding), high + padding)
        else:
            ax.axhline(0, color="#999999", linewidth=0.8, linestyle="--")
            ax.set_ylim(low - padding, min(1.0, high + padding))
        ax.set_xlim(-0.3, len(COVERAGE_LABELS) - 0.7)
        ax.set_xticks(np.arange(len(COVERAGE_LABELS)), COVERAGE_LABELS)
        ax.set_xlabel("Training variants covering a position (count interval)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
    axes[0, 0].legend(frameon=False, loc="best")

    corr = correlations[correlations.target.eq(target)]
    for ax, column, ylabel, title in (
        (axes[1, 0], "spearman_coverage_vs_mae_active", "Spearman ρ: coverage vs MAE",
         "C  Coverage–MAE association per temperature"),
        (axes[1, 1], "spearman_coverage_vs_r2_active", "Spearman ρ: coverage vs R²",
         "D  Coverage–R² association per temperature"),
    ):
        limits = []
        for model in MODELS:
            group = corr[corr.model.eq(model)].set_index("temperature").reindex(rp.TEMPERATURES)
            if group[column].isna().any():
                raise ValueError(f"Missing temperature correlation for {target}, {model}: {column}")
            ax.plot(np.arange(6), group[column],
                    marker=rp.MODEL_MARKERS[model], color=rp.MODEL_COLORS[model],
                    ms=5.5, linewidth=1.5, label=model)
            limits.extend(group[column].tolist())
        low, high = min(limits), max(limits)
        padding = max(0.04, (high - low) * 0.15)
        ax.axhline(0, color="#999999", linewidth=0.8, linestyle="--")
        ax.set_ylim(low - padding, high + padding)
        ax.set_xticks(np.arange(6), [str(t) for t in rp.TEMPERATURES])
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
    for ax in axes.flat:
        ax.grid(color="#dddddd", linewidth=0.6)
    fig.suptitle(f"{rp.TARGET_LABELS[target]} · position coverage and validation error\n"
                 "A/B: mean ± SD across six temperatures  ·  C/D: one correlation per temperature",
                 fontsize=12.5, fontweight="bold")
    rp.save_figure(fig, "review3_1_coverage_accuracy", target)


def main() -> None:
    rp.configure_style()
    positions = rp.annotate_tasks(pd.read_csv(rc.TABLES / "review3_1_position_coverage_accuracy.csv"))
    corr = rp.annotate_tasks(pd.read_csv(rc.TABLES / "review3_1_coverage_correlation_by_task.csv"))
    curves = build_summary(positions)
    summary = (corr.groupby(["target", "model"], as_index=False)
               .agg(n_temperature_tasks=("temperature", "nunique"),
                    mean_rho_coverage_active=("spearman_coverage_vs_mae_active", "mean"),
                    sd_rho_coverage_active=("spearman_coverage_vs_mae_active", "std"),
                    n_negative_temperatures=("spearman_coverage_vs_mae_active", lambda x: int((x < 0).sum())),
                    mean_rho_coverage_all=("spearman_coverage_vs_mae_all", "mean"),
                    sd_rho_coverage_all=("spearman_coverage_vs_mae_all", "std"),
                    mean_rho_coverage_r2_active=("spearman_coverage_vs_r2_active", "mean"),
                    sd_rho_coverage_r2_active=("spearman_coverage_vs_r2_active", "std"),
                    mean_rho_diversity_active=("spearman_diversity_vs_mae_active", "mean"),
                    sd_rho_diversity_active=("spearman_diversity_vs_mae_active", "std"),
                    min_n_positions=("n_positions", "min"), max_n_positions=("n_positions", "max")))
    if not summary.n_temperature_tasks.eq(6).all():
        raise ValueError("Coverage correlations must have six temperatures for each target/model")
    summary.to_csv(rc.TABLES / "review3_1_coverage_correlation_by_target_summary.csv", index=False)
    for target in rp.TARGETS:
        draw_target(curves, corr, target)


if __name__ == "__main__":
    main()

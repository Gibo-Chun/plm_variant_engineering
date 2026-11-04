#!/usr/bin/env python3
"""Compare baselines separately for each target over its six temperatures."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import review_common as rc
import review_plotting as rp
from review_plotting import plt


def draw_target(test: pd.DataFrame, target: str) -> None:
    subset = test[test.target.eq(target)]
    rp.require_six_temperatures(subset)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.8), sharey=True,
                             layout="constrained")
    y = np.arange(len(rp.METHOD_ORDER))

    for tag, offset, color, marker, label in (
        ("all", -0.15, "#385e7b", "o", "All test variants"),
        ("active_only", 0.15, "#dc8c32", "s", "Active variants only"),
    ):
        group = (
            subset[subset.subset.eq(tag)]
            .groupby("baseline_key").spearman.agg(["mean", "std", "count"])
            .reindex(rp.METHOD_ORDER)
        )
        if not group["count"].eq(6).all():
            raise ValueError(f"Incomplete baseline Spearman values for {target}, {tag}")
        axes[0].errorbar(group["mean"], y + offset, xerr=group["std"],
                         fmt=marker, color=color, ms=5.5, capsize=3,
                         elinewidth=1.2, label=label)
    axes[0].set_yticks(y, [rp.METHOD_SHORT[key] for key in rp.METHOD_ORDER])
    axes[0].set_ylim(len(y) - 0.5, -0.5)
    axes[0].set_xlim(-0.06, 1.03)
    axes[0].set_xlabel("Test Spearman ρ · higher is better")
    axes[0].set_title("A  Ranking accuracy (Spearman ρ)", loc="left", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=False)

    stats_mae = (subset[subset.subset.eq("all")].groupby("baseline_key")
                 .mae.agg(["mean", "std", "count"]).reindex(rp.METHOD_ORDER))
    if not stats_mae["count"].eq(6).all() or (stats_mae["mean"] < 0).any():
        raise ValueError(f"Incomplete or negative baseline MAE values for {target}")
    for i, key in enumerate(rp.METHOD_ORDER):
        row = stats_mae.loc[key]
        axes[1].errorbar(row["mean"], i, xerr=row["std"], fmt="o", ms=6,
                         capsize=3, elinewidth=1.2,
                         color=rp.METHOD_COLORS[key])
    high_mae = float((stats_mae["mean"] + stats_mae["std"]).max())
    axes[1].set_xlim(0, high_mae + max(0.04, high_mae * 0.10))
    axes[1].set_xlabel("Test MAE · log10 target units · lower is better")
    axes[1].set_title("B  Mean absolute error (MAE) · all variants", loc="left", fontweight="bold")

    stats_r2 = (subset[subset.subset.eq("all")].groupby("baseline_key")
                .r2.agg(["mean", "std", "count"]).reindex(rp.METHOD_ORDER))
    if not stats_r2["count"].eq(6).all():
        raise ValueError(f"Incomplete baseline R² values for {target}")
    for i, key in enumerate(rp.METHOD_ORDER):
        row = stats_r2.loc[key]
        axes[2].errorbar(row["mean"], i, xerr=row["std"], fmt="o", ms=6,
                         capsize=3, elinewidth=1.2,
                         color=rp.METHOD_COLORS[key])
    low_r2 = float((stats_r2["mean"] - stats_r2["std"]).min())
    high_r2 = float((stats_r2["mean"] + stats_r2["std"]).max())
    axes[2].axvline(0, color="#999999", linewidth=0.8, linestyle="--")
    axes[2].set_xlim(min(-0.08, low_r2 - 0.06), min(1.03, max(0.85, high_r2 + 0.06)))
    axes[2].set_xlabel("Test R² · higher is better")
    axes[2].set_title("C  Explained variance (R²) · all variants", loc="left", fontweight="bold")
    axes[2].legend(handles=[
        Line2D([], [], color=rp.MODEL_COLORS[model], marker="o", linestyle="", label=model)
        for model in rp.MODEL_ORDER
    ], loc="lower right", frameon=False)
    for ax in axes:
        ax.grid(axis="x", color="#dddddd", linewidth=0.6)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(f"{rp.TARGET_LABELS[target]} · non-PLM baselines and frozen PLM heads\n"
                 "Means and SD across six temperatures: 20, 25, 30, 35, 40, 42 °C",
                 fontsize=13, fontweight="bold")
    rp.save_figure(fig, "review2_16_baselines", target)


def main() -> None:
    rp.configure_style()
    data = rp.annotate_tasks(pd.read_csv(rc.TABLES / "review2_16_baselines_all_tasks.csv"))
    summary = (data.groupby(["target", "baseline", "baseline_key", "split", "subset"], as_index=False)
               .agg(n_temperature_tasks=("temperature", "nunique"),
                    n_finite_spearman=("spearman", "count"),
                    mean_spearman=("spearman", "mean"), sd_spearman=("spearman", "std"),
                    n_finite_r2=("r2", "count"), mean_r2=("r2", "mean"), sd_r2=("r2", "std"),
                    mean_rmse=("rmse", "mean"), sd_rmse=("rmse", "std"),
                    n_finite_mae=("mae", "count"), mean_mae=("mae", "mean"), sd_mae=("mae", "std"),
                    min_n=("n", "min"), max_n=("n", "max")))
    if not summary.n_temperature_tasks.eq(6).all():
        raise ValueError("Baseline summaries must contain six temperatures per target")
    summary.to_csv(rc.TABLES / "review2_16_baselines_by_target_summary.csv", index=False)
    for target in rp.TARGETS:
        draw_target(data[data.split.eq("test")], target)


if __name__ == "__main__":
    main()

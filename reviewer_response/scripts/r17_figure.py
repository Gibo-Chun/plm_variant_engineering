#!/usr/bin/env python3
"""Target-specific Hamming plots and the Vmax-only held-position test."""

from __future__ import annotations

import numpy as np
import pandas as pd

import review_common as rc
import review_plotting as rp
from review_plotting import plt

BINS = ("1", "2", "3", "4", "5+")


def hamming_plots(frame: pd.DataFrame) -> None:
    summary = (frame.groupby(["target", "model", "distance_bin"], as_index=False)
               .agg(n_temperature_tasks=("temperature", "nunique"),
                    n_finite_spearman=("spearman", "count"),
                    mean_spearman=("spearman", "mean"), sd_spearman=("spearman", "std"),
                    n_finite_r2=("r2", "count"), mean_r2=("r2", "mean"), sd_r2=("r2", "std"),
                    n_finite_mae=("mae", "count"), mean_mae=("mae", "mean"), sd_mae=("mae", "std"),
                    mean_n=("n", "mean"), min_n=("n", "min"), max_n=("n", "max")))
    if not summary.n_temperature_tasks.eq(6).all() or not summary.n_finite_mae.eq(6).all():
        raise ValueError("Hamming MAE summaries must have six temperatures per target/bin")
    summary.to_csv(rc.TABLES / "review2_17_hamming_by_target_summary.csv", index=False)
    for target in rp.TARGETS:
        sub = summary[summary.target.eq(target)]
        fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), layout="constrained")
        for ax, metric, title, ylabel in (
            (axes[0], "spearman", "A  Ranking accuracy (Spearman ρ)", "Test Spearman ρ · higher is better"),
            (axes[1], "mae", "B  Mean absolute error (MAE)", "Test MAE (log10 target units; lower is better)"),
            (axes[2], "r2", "C  Explained variance (R²)", "Test R² · higher is better"),
        ):
            limits = []
            for j, model in enumerate(rp.MODEL_ORDER):
                vals = (sub[sub.model.eq(model)].set_index("distance_bin").reindex(BINS))
                mean, std = vals[f"mean_{metric}"], vals[f"sd_{metric}"]
                x = np.arange(5) + (j - 1) * 0.035
                ax.errorbar(x, mean, yerr=std, color=rp.MODEL_COLORS[model],
                             marker=rp.MODEL_MARKERS[model], ms=5, linewidth=1.6,
                             capsize=3, label=model)
                limits.extend((mean - std).tolist() + (mean + std).tolist())
            finite = np.asarray(limits)[np.isfinite(limits)]
            if metric == "spearman":
                ax.set_ylim(min(0.0, finite.min() - 0.06), max(1.0, finite.max() + 0.04))
            elif metric == "mae":
                if (sub.mean_mae < 0).any() or not np.isfinite(sub.mean_mae).all():
                    raise ValueError(f"Invalid nonnegative MAE values for {target}")
                ax.set_ylim(0.0, finite.max() + max(0.05, finite.max() * 0.10))
            else:
                ax.axhline(0.0, color="#999999", linewidth=0.8, linestyle="--")
                ax.set_ylim(min(-0.10, finite.min() - 0.08), max(0.85, finite.max() + 0.06))
            counts = (sub[sub.model.eq(rp.MODEL_ORDER[0])].set_index("distance_bin")
                      .reindex(BINS).mean_n)
            ax.set_xticks(np.arange(5), [f"{'≥5' if b == '5+' else b}\nn≈{n:,.0f}"
                                         for b, n in zip(BINS, counts)])
            ax.set_xlabel("Hamming distance to the closest training variant")
            ax.set_ylabel(ylabel)
            ax.set_title(title, loc="left", fontweight="bold")
            ax.grid(color="#dddddd", alpha=0.8, linewidth=0.6)
        axes[0].legend(frameon=False, loc="lower left")
        fig.suptitle(f"{rp.TARGET_LABELS[target]} · distance to training variants\n"
                     "Mean ± SD across six temperatures; n is mean test-bin size per temperature",
                     fontsize=13, fontweight="bold")
        rp.save_figure(fig, "review2_17_hamming", target)


def position_holdout_plot(hold: pd.DataFrame) -> None:
    gradient_summary = rc.TABLES.parent / "position_holdout_gradient" / "summary.csv"
    if gradient_summary.exists():
        from r17_position_gradient_figure import draw
        gradient = pd.read_csv(gradient_summary)
        draw(gradient, "all")
        draw(gradient, "active_only")
        return


def main() -> None:
    rp.configure_style()
    hamming = rp.annotate_tasks(pd.read_csv(rc.TABLES / "review2_17_hamming_bins.csv"))
    if "mae" not in hamming:
        raise ValueError("Compute Hamming-bin MAE with r17_hamming_mae.py before rendering")
    hamming_plots(hamming)
    hold = rp.annotate_tasks(pd.read_csv(rc.TABLES / "review2_17_generalization.csv"))
    position_holdout_plot(hold)


if __name__ == "__main__":
    main()

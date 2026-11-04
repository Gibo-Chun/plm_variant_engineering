#!/usr/bin/env python3
"""Visualize fixed-8k Vmax position-held-out gradients (10%, 15%, 20%)."""

from __future__ import annotations

import numpy as np
import pandas as pd

import review_common as rc
import review_plotting as rp
from review_plotting import plt
from prepare_position_gradient import OUT

DISPLAY_FRACTIONS = (0.10, 0.15, 0.20)


def draw(summary: pd.DataFrame, activity_subset: str) -> None:
    chosen = summary[
        summary.split.eq("validation_plus_test")
        & summary.evaluation_group.eq("held_positions_only")
        & summary.activity_subset.eq(activity_subset)
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.6), layout="constrained")
    expected = np.asarray(DISPLAY_FRACTIONS) * 100
    for row, model in enumerate(rp.MODEL_ORDER[:2]):
        group = chosen[chosen.model.eq(model)]
        for col, metric, label, short_title in (
            (0, "spearman", "Spearman ρ · higher is better", "ranking (Spearman ρ)"),
            (1, "mae", "MAE (log10 Vmax units; lower is better)", "absolute error (MAE)"),
            (2, "r2", "R² · higher is better", "explained variance (R²)"),
        ):
            ax = axes[row, col]
            limits = []
            for head, linestyle, marker, color, legend in (
                ("full_8k", "--", "s", "#8e9aab", "Matched full-position head"),
                ("position_excluded_8k", "-", "o", rp.MODEL_COLORS[model], "Position-excluded head"),
            ):
                data = group[group.head_type.eq(head)].set_index("fraction").reindex(DISPLAY_FRACTIONS)
                if not data.n_configurations.eq(18).all() or not data.min_train_n.eq(8000).all():
                    raise ValueError("Expected fixed 8k and 18 temp/seed configurations")
                ax.errorbar(
                    expected, data[f"mean_{metric}"], yerr=data[f"sd_{metric}"],
                    color=color, linestyle=linestyle, marker=marker, markersize=6,
                    linewidth=1.7, capsize=3, label=legend,
                )
                limits.extend((data[f"mean_{metric}"] - data[f"sd_{metric}"]).tolist())
                limits.extend((data[f"mean_{metric}"] + data[f"sd_{metric}"]).tolist())
            counts = group[group.head_type.eq("position_excluded_8k")].set_index("fraction").reindex(DISPLAY_FRACTIONS)
            ticks = [f"{int(p)}%\nn={int(l)}–{int(h)}" for p, l, h in zip(expected, counts.min_eval_n, counts.max_eval_n)]
            ax.set_xticks(expected, ticks, fontsize=8.5)
            ax.set_xlim(8.5, 21.5)
            ax.set_xlabel("Held-out position fraction · evaluation group sizes below")
            ax.set_ylabel(label)
            finite = np.asarray(limits, dtype=float)
            finite = finite[np.isfinite(finite)]
            if metric in ("spearman", "r2"):
                ax.set_ylim(max(-0.20, min(0.0, float(finite.min() - 0.05))), min(1.03, max(0.75, float(finite.max() + 0.06))))
            else:
                ax.set_ylim(0, float(finite.max()) + max(0.05, float(finite.max()) * 0.12))
            ax.grid(axis="y", color="#dddddd", linewidth=0.6)
            ax.set_title(f"{model} · {short_title}", loc="left", fontweight="bold")
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8.5, loc="best")
    desc = "all reserved evaluation variants" if activity_subset == "all" else "active reserved evaluation variants only"
    fig.suptitle(
        "Vmax · nested position-held-out gradient (10%, 15%, 20%), fixed 8,000 unique training variants\n"
        f"{desc} · mean ± SD over six temperatures × three position draws\n"
        "Both heads: 3,600 active + 4,400 inactive · pure held-position evaluation only",
        fontsize=12.5, fontweight="bold",
    )
    stem = "review2_17_position_holdout" if activity_subset == "all" else "review2_17_position_holdout_active_only"
    rp.save_figure(fig, stem, "log10Vmax_median")


def main() -> None:
    rp.configure_style()
    summary = pd.read_csv(OUT / "summary.csv")
    draw(summary, "all")
    draw(summary, "active_only")


if __name__ == "__main__":
    main()

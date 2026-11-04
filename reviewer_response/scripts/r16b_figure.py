#!/usr/bin/env python3
"""Full-universe holdout figures: three metrics x four novelty groups per target."""

from __future__ import annotations

import numpy as np
import pandas as pd

import review_common as rc
import review_plotting as rp
from review_plotting import plt

COLUMNS = (
    ("holdout_all", "A  Full assay-universe holdout"),
    ("group_all_seen", "B  All substitutions seen"),
    ("group_mixed", "C  Mixed substitution novelty"),
    ("group_all_unseen", "D  All substitutions unseen"),
)
METRICS = (
    ("spearman", "Spearman ρ · higher is better"),
    ("mae", "MAE (log10 target units; lower is better)"),
    ("r2", "R² · higher is better"),
)
SERIES = (
    ("", -0.16, "o", "#385e7b", "All holdout variants"),
    ("_active", 0.16, "s", "#dc8c32", "Active variants only"),
)


def stats(frame: pd.DataFrame, subset: str, column: str) -> pd.DataFrame:
    return (frame[frame.subset.eq(subset)].groupby("model")[column]
            .agg(["mean", "std", "count"])
            .reindex([rp.METHOD_NAMES[key] for key in rp.METHOD_ORDER]))


def draw_target(frame: pd.DataFrame, target: str) -> None:
    data = frame[frame.target.eq(target)]
    rp.require_six_temperatures(data)
    fig, axes = plt.subplots(3, 4, figsize=(15.6, 11.2), sharey=True,
                             layout="constrained")
    y = np.arange(len(rp.METHOD_ORDER))
    for col, (subset, label) in enumerate(COLUMNS):
        sample = data[data.subset.eq(subset)].drop_duplicates("task").n
        title = f"{label}\nn={sample.min():,}–{sample.max():,}/temperature"
        for row, (metric, axis_label) in enumerate(METRICS):
            ax = axes[row, col]
            limits = []
            for suffix, offset, marker, color, series_label in SERIES:
                group = stats(data, subset, f"{metric}{suffix}")
                if metric == "mae" and (group["mean"].dropna() < 0).any():
                    raise ValueError("MAE must be nonnegative")
                for i, (mean, sd) in enumerate(zip(group["mean"], group["std"])):
                    if np.isfinite(mean):
                        ax.errorbar(
                            mean, i + offset, xerr=sd if np.isfinite(sd) else 0.0,
                            fmt=marker, ms=5.5, color=color, capsize=3, elinewidth=1.1,
                            label=series_label if (row == 0 and col == 0 and i == 0) else None,
                        )
                    else:
                        ax.text(0.03, i + offset, "NA", transform=ax.get_yaxis_transform(),
                                ha="left", va="center", color="#777777", fontsize=8)
                limits.extend((group["mean"] - group["std"]).tolist())
                limits.extend((group["mean"] + group["std"]).tolist())
            finite = np.asarray(limits, dtype=float)
            finite = finite[np.isfinite(finite)]
            if metric == "spearman":
                ax.set_xlim(-0.10, 1.04)
            elif metric == "mae":
                ax.set_xlim(0.0, float(finite.max()) + max(0.05, float(finite.max()) * 0.10))
            else:
                ax.set_xlim(min(-0.10, float(finite.min()) - 0.08),
                            min(1.04, max(0.85, float(finite.max()) + 0.06)))
            counts = stats(data, subset, metric)["count"].fillna(0).astype(int)
            if row == 0 and col == 0:
                ax.text(1.02, 1.045, "valid/6", transform=ax.transAxes,
                        color="#555555", ha="left", va="bottom", fontsize=7.5)
            for i, nvalid in enumerate(counts):
                ax.text(1.02, i, f"{nvalid}/6", transform=ax.get_yaxis_transform(),
                        ha="left", va="center", color="#555555", fontsize=7.5,
                        clip_on=False)
            if row == 0:
                ax.set_title(title, loc="left", fontweight="bold", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(axis_label, fontsize=9)
            ax.set_ylim(len(y) - 0.5, -0.5)
            ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    for ax in axes.flat:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for col in range(1, 4):
        for row in range(3):
            axes[row, col].tick_params(labelleft=False)
    for row in range(3):
        axes[row, 0].set_yticks(y, [rp.METHOD_SHORT[key] for key in rp.METHOD_ORDER], fontsize=8.5)
    axes[0, 0].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.supxlabel("Value · mean ± SD across valid temperatures (NA = constant prediction or too few variants)",
                  fontsize=9.5)
    fig.suptitle(f"{rp.TARGET_LABELS[target]} · generalization to unseen substitutions\n"
                 "Rows: Spearman ρ, MAE, R². Columns: full holdout and three novelty groups; "
                 "valid/6 counts the temperatures entering each mean",
                 fontweight="bold", fontsize=12.5)
    rp.save_figure(fig, "review2_16_novel_holdout", target)


def main() -> None:
    rp.configure_style()
    data = rp.annotate_tasks(pd.read_csv(rc.TABLES / "review2_16_novel_holdout.csv"))
    summary = (data.groupby(["target", "subset", "model"], as_index=False)
               .agg(n_temperature_tasks=("temperature", "nunique"),
                    n_finite_spearman=("spearman", "count"),
                    mean_spearman=("spearman", "mean"), sd_spearman=("spearman", "std"),
                    n_finite_active=("spearman_active", "count"),
                    mean_spearman_active=("spearman_active", "mean"),
                    sd_spearman_active=("spearman_active", "std"),
                    n_finite_r2=("r2", "count"), mean_r2=("r2", "mean"), sd_r2=("r2", "std"),
                    n_finite_r2_active=("r2_active", "count"),
                    mean_r2_active=("r2_active", "mean"), sd_r2_active=("r2_active", "std"),
                    n_finite_mae=("mae", "count"), mean_mae=("mae", "mean"), sd_mae=("mae", "std"),
                    n_finite_mae_active=("mae_active", "count"),
                    mean_mae_active=("mae_active", "mean"), sd_mae_active=("mae_active", "std"),
                    mean_n=("n", "mean"), min_n=("n", "min"), max_n=("n", "max")))
    if not summary.n_temperature_tasks.eq(6).all():
        raise ValueError("Novel-holdout summary must contain six temperatures per target")
    summary.to_csv(rc.TABLES / "review2_16_novel_holdout_by_target_summary.csv", index=False)
    for target in rp.TARGETS:
        draw_target(data, target)


if __name__ == "__main__":
    main()

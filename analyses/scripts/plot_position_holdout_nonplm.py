#!/usr/bin/env python3
"""Fair gradient comparison charts (10%, 15%, 20%): transferable and position-bound baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import common as rc
import plotting as rp
from plotting import plt
from position_holdout_nonplm_heads import METHODS, NONPLM

DISPLAY_FRACTIONS = (0.10, 0.15, 0.20)

NAMES = {
    "SaProt-650M": "SaProt-650M",
    "ESMC-600M": "ESMC-600M",
    METHODS["physicochemical_structure"]: "Physicochemical + structure",
    METHODS["shared_substitution_type"]: "Shared substitution type",
    METHODS["hamming_mean"]: "Hamming mean",
    METHODS["substitution_identity"]: "Position-specific identity",
    METHODS["residue_properties"]: "Position × property",
    METHODS["additive_singles"]: "Incomplete additive",
    METHODS["constant_mean"]: "Training-label mean",
    METHODS["constant_median"]: "Training-label median",
}
COLORS = {
    "SaProt-650M": rp.MODEL_COLORS["SaProt-650M"],
    "ESMC-600M": rp.MODEL_COLORS["ESMC-600M"],
    METHODS["physicochemical_structure"]: "#355f8d",
    METHODS["shared_substitution_type"]: "#9b5e9f",
    METHODS["hamming_mean"]: "#9b862f",
    METHODS["substitution_identity"]: "#355f8d",
    METHODS["residue_properties"]: "#9b5e9f",
    METHODS["additive_singles"]: "#9b862f",
    METHODS["constant_mean"]: "#777777",
    METHODS["constant_median"]: "#bbbbbb",
}
TRANSFER = [
    "SaProt-650M", "ESMC-600M", METHODS["physicochemical_structure"],
    METHODS["shared_substitution_type"], METHODS["hamming_mean"],
]
POSITION = [
    METHODS[key] for key in (
        "substitution_identity", "residue_properties", "additive_singles",
        "constant_mean", "constant_median",
    )
]


def select(summary: pd.DataFrame, activity: str) -> pd.DataFrame:
    return summary[
        summary.split.eq("validation_plus_test")
        & summary.activity_subset.eq(activity)
        & summary.evaluation_group.eq("held_positions_only")
    ].copy()


def draw_group(summary: pd.DataFrame, methods: list[str], group_title: str, stem: str, activity: str) -> None:
    data = select(summary, activity)
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.5))
    fig.subplots_adjust(top=0.79, bottom=0.12, hspace=0.46, wspace=0.28)
    xbase = np.asarray(DISPLAY_FRACTIONS) * 100
    for row, head in enumerate(("full_8k", "position_excluded_8k")):
        for col, metric, ytitle, short_name in (
            (0, "spearman", "Spearman ρ · higher is better", "ranking (Spearman ρ)"),
            (1, "mae", "MAE (log10 Vmax) · lower is better", "error (MAE)"),
            (2, "r2", "R² · higher is better", "explained variance (R²)"),
        ):
            ax = axes[row, col]
            any_defined = False
            upper = []
            for j, model in enumerate(methods):
                group = data[data.model.eq(model) & data.head_type.eq(head)].set_index("fraction").reindex(DISPLAY_FRACTIONS)
                if not group.n_configurations.eq(18).all() or not group.min_train_n.eq(8000).all():
                    raise ValueError("Nonmatched summary")
                means, errors = group[f"mean_{metric}"], group[f"sd_{metric}"]
                good = np.isfinite(means)
                if not good.any():
                    continue
                any_defined = True
                x = xbase + (j - (len(methods) - 1) / 2) * 0.14
                style = "--" if model in (METHODS["constant_mean"], METHODS["constant_median"]) else "-"
                marker = ["o", "s", "^", "D", "v"][j]
                ax.errorbar(
                    x, means, yerr=errors, color=COLORS[model], linestyle=style,
                    marker=marker, ms=4.8, capsize=2.5, linewidth=1.5,
                )
                upper.extend((means + errors).dropna().tolist())
            ax.set_xticks(xbase, [f"{int(x)}%" for x in xbase])
            ax.set_xlim(8.5, 21.5)
            ax.set_xlabel("Held-out position fraction")
            ax.set_ylabel(ytitle)
            if metric in ("spearman", "r2"):
                ax.set_ylim(-0.15 if methods == POSITION else -0.05, 1.0)
                ax.axhline(0, color="#bbbbbb", linewidth=0.7)
            else:
                ax.set_ylim(0, max(0.3, max(upper, default=0.3) * 1.12))
            ax.grid(axis="y", color="#dddddd", linewidth=0.6)
            ax.set_title(
                f"{'Full reference' if head == 'full_8k' else 'Position excluded'} · {short_name}",
                loc="left", fontweight="bold", fontsize=10.5,
            )
            if not any_defined:
                label_metric = "Spearman ρ" if metric == "spearman" else "R²"
                ax.text(
                    0.5, 0.5, f"{label_metric}: NA\nConstant predictions on held positions\nMAE remains defined (middle panel)",
                    transform=ax.transAxes, ha="center", va="center", color="#555555", fontsize=9.5,
                )
            elif methods == POSITION and metric in ("spearman", "r2"):
                label_metric = "Spearman" if metric == "spearman" else "R²"
                ax.text(
                    0.03, 0.95, f"Mean/median constants: {label_metric} NA", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8, color="#555555",
                )
    handles = [
        Line2D([], [], color=COLORS[model], marker=["o", "s", "^", "D", "v"][i], linewidth=1.5, label=NAMES[model])
        for i, model in enumerate(methods)
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.88), ncol=3, frameon=False, fontsize=9)
    activity_label = "all labels" if activity == "all" else "active labels only"
    fig.suptitle(
        f"Vmax · {group_title} (10%, 15%, 20%)\n"
        f"Identical 8,000 training sequences per matched head · {activity_label}\n"
        "Mean ± SD across six temperatures × three draws",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    sample = data[data.model.eq(methods[0]) & data.head_type.eq("position_excluded_8k")].set_index("fraction").reindex(DISPLAY_FRACTIONS)
    sample_text = ", ".join(
        f"{int(f * 100)}%: n={int(low)}–{int(high)}"
        for f, low, high in zip(DISPLAY_FRACTIONS, sample.min_eval_n, sample.max_eval_n)
    )
    fig.text(
        0.5, 0.025,
        "Training: 3,600 active + 4,400 inactive for every method. Pure held-position validation+test evaluation.\n"
        f"{sample_text} ({activity_label}). Constant predictions: Spearman and R² are NA, not zero.",
        ha="center", va="bottom", fontsize=8.5, color="#555555",
    )
    rp.save_plot(fig, stem, "log10Vmax_median")


def draw_pairs(pairs: pd.DataFrame, activity: str, stem: str) -> None:
    data = pairs[
        pairs.split.eq("validation_plus_test")
        & pairs.activity_subset.eq(activity)
        & pairs.evaluation_group.eq("held_positions_only")
        & pairs.head_type.eq("position_excluded_8k")
    ]
    targets = ("physicochemical_structure", "shared_substitution_type")
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.0))
    fig.subplots_adjust(top=0.81, bottom=0.10, hspace=0.40, wspace=0.28)
    for row, baseline in enumerate(targets):
        for col, metric, label, short_name in (
            (0, "delta_spearman", "Δρ = PLM − baseline", "Spearman ρ"),
            (1, "delta_mae", "ΔMAE = baseline − PLM (log10 units)", "MAE"),
            (2, "delta_r2", "ΔR² = PLM − baseline", "R²"),
        ):
            ax = axes[row, col]
            endpoints = []
            for j, plm in enumerate(rp.MODEL_ORDER[:2]):
                group = data[data.plm.eq(plm) & data.baseline_method.eq(baseline)].set_index("fraction").reindex(DISPLAY_FRACTIONS)
                mean, sd = group[f"mean_{metric}"], group[f"sd_{metric}"]
                ax.errorbar(
                    np.asarray(DISPLAY_FRACTIONS) * 100 + (j - 0.5) * 0.18, mean, yerr=sd,
                    marker=rp.MODEL_MARKERS[plm], color=rp.MODEL_COLORS[plm],
                    linewidth=1.6, ms=5, capsize=3, label=plm,
                )
                endpoints.extend((mean - sd).tolist() + (mean + sd).tolist())
            low, high = min(endpoints), max(endpoints)
            ax.set_ylim(min(-0.04, low - 0.04), max(0.08, high + 0.04))
            ax.axhline(0, color="#888888", linewidth=0.9, linestyle="--")
            ax.set_xticks(np.asarray(DISPLAY_FRACTIONS) * 100, [f"{int(f * 100)}%" for f in DISPLAY_FRACTIONS])
            ax.set_xlabel("Held-out position fraction")
            ax.set_ylabel(label)
            ax.set_xlim(8.5, 21.5)
            ax.grid(axis="y", color="#dddddd", linewidth=0.6)
            ax.set_title(f"Against {NAMES[METHODS[baseline]]} · {short_name}", loc="left", fontweight="bold", fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.88), ncol=2, frameon=False)
    scope = "all labels" if activity == "all" else "active labels only"
    fig.suptitle(
        f"Vmax · paired PLM advantages on exactly the same unseen-position variants (10%, 15%, 20%)\n"
        f"Position-excluded 8k heads · {scope} · positive differences favour PLM",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.015,
        "Differences are computed within each temperature/seed/fraction before summarizing mean ± SD; no significance stars.",
        ha="center", fontsize=8.5, color="#555555",
    )
    rp.save_plot(fig, stem, "log10Vmax_median")


def main() -> None:
    rp.configure_style()
    summary = pd.read_csv(NONPLM / "comparison_summary.csv")
    paired = pd.read_csv(NONPLM / "paired_summary.csv")
    draw_group(summary, TRANSFER, "transferable non-PLM features versus frozen PLMs", "position_holdout_nonplm_transferable", "all")
    draw_group(summary, TRANSFER, "transferable non-PLM features versus frozen PLMs", "position_holdout_nonplm_transferable_active_only", "active_only")
    draw_group(summary, POSITION, "position-specific and incomplete-effect controls", "position_holdout_nonplm_position_locked_controls", "all")
    draw_pairs(paired, "all", "position_holdout_nonplm_paired")
    draw_pairs(paired, "active_only", "position_holdout_nonplm_paired_active_only")


if __name__ == "__main__":
    main()

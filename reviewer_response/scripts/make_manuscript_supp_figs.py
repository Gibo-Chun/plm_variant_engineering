#!/usr/bin/env python3
"""Draft manuscript supplementary figures redrawn per Feishu review comments.

Outputs (review_response/manuscript_supp_figs/):
- sxx17_1_hamming_perT_{Km,Vmax}.png : distance-stratified performance, four
  metrics x six temperatures, five models.
- sxx17_2_position_perT_{full,excluded}_Vmax.png : position-held-out comparison,
  four metrics x six temperatures, x = 10/15/20% drops, mean +/- SD over seeds.
- s3_3_learning_perT.png : learning curves, Vmax top / Km bottom, validation left
  and test right, one subpanel per temperature.
- sxx3_identity_covered_{Km,Vmax}.png : prediction-versus-observation scatter on
  the identity-covered test subset (Sxx1 style).
- sxx4_identity_covered_metrics.png : per-temperature metric bars on the
  identity-covered subset (Sxx2 style).

All values are recomputed from saved per-variant predictions; no model is
retrained. R2 is sklearn's predictive R2; Pearson r is the product-moment
correlation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

import review_common as rc
import review_plotting as rp
from review_plotting import plt

OUT = rc.TABLES.parent / "manuscript_supp_figs"
PREDICTIONS = rc.TABLES.parent / "predictions"
GRADIENT = rc.TABLES.parent / "position_holdout_gradient"
TEMPS = rp.TEMPERATURES
METRICS = ("spearman", "pearson", "r2", "mae")
METRIC_LABELS = {
    "spearman": "Spearman ρ · higher is better",
    "pearson": "Pearson r · higher is better",
    "r2": "Predictive R² · higher is better",
    "mae": "MAE (log10 units) · lower is better",
}
BINS = ("1", "2", "3", "4", "5+")
TEAL, ORANGE, BLUE, PURPLE, OLIVE = "#16866f", "#d5681b", "#355f8d", "#9b5e9f", "#9b862f"
CATA = "log10Cata"


def save_draft(fig, stem: str) -> None:
    path = OUT / f"{stem}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Wrote {path.name} and {path.with_suffix('.pdf').name}")

def grid_5x6(figsize=(16.8, 11.0)):
    """4-metric x 6-temperature grid with a full-width legend strip on top."""
    fig = plt.figure(figsize=figsize, layout="constrained")
    gs = fig.add_gridspec(5, 6, height_ratios=(0.30, 1, 1, 1, 1))
    legend_ax = fig.add_subplot(gs[0, :])
    legend_ax.axis("off")
    data_axes = np.array([[fig.add_subplot(gs[r + 1, c]) for c in range(6)] for r in range(4)])
    return fig, legend_ax, data_axes


def metrics_of(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 3 or np.unique(y_true).size < 2 or np.unique(y_pred).size < 2:
        return {metric: np.nan for metric in METRICS}
    return {
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1]),
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def set_metric_ylim(ax, metric, values) -> None:
    finite = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if not finite.size:
        return
    low, high = float(finite.min()), float(finite.max())
    pad = max(0.04, (high - low) * 0.12)
    if metric == "mae":
        ax.set_ylim(0.0, high + pad)
    elif metric == "r2":
        ax.axhline(0.0, color="#bbbbbb", linewidth=0.7)
        ax.set_ylim(min(-0.12, low - pad), min(1.0, high + pad))
    else:
        ax.set_ylim(min(-0.05, low - pad), min(1.02, max(0.55, high + pad)))


# --------------------------------------------------------------------------- Sxx17-1
HAMMING_MODELS = (
    ("plm_saprot", "SaProt-650M", TEAL, "o"),
    ("plm_esmc", "ESMC-600M", ORANGE, "s"),
    ("onehot_identity", "Substitution-ridge", BLUE, "^"),
    ("physicochemical", "Aggregate-feature-ridge", PURPLE, "D"),
    ("hamming_count", "Hamming-mean", OLIVE, "v"),
)


def hamming_perT() -> None:
    membership = pd.read_parquet(
        rc.TABLES / "review2_17_test_distance_membership.parquet",
        columns=["task", "genotype", "distance_bin"],
    )
    existing = pd.read_csv(rc.TABLES / "review2_17_hamming_bins.csv")
    for target, slug in (("log10Km_median", "Km"), ("log10Vmax_median", "Vmax")):
        tasks = [f"TEM1_temp_{t}_{target}" for t in TEMPS]
        frames = {}
        for task in tasks:
            pred = pd.read_parquet(PREDICTIONS / f"{task}_predictions.parquet",
                                   columns=["genotype", "label", *[m for m, _, _, _ in HAMMING_MODELS]])
            merged = (membership[membership.task.eq(task)][["genotype", "distance_bin"]]
                      .merge(pred, on="genotype", how="left", validate="one_to_one"))
            if merged.isna().any().any():
                raise ValueError(f"Hamming join incomplete for {task}")
            frames[task] = merged
            for mkey, mname, _, _ in HAMMING_MODELS:
                if mkey not in ("plm_saprot", "plm_esmc"):
                    continue
                for b in BINS:
                    sub = merged[merged.distance_bin.eq(b)]
                    fresh = metrics_of(sub.label, sub[mkey])
                    row = existing[(existing.task.eq(task)) & (existing.model.eq(mname))
                                   & (existing.distance_bin.eq(b))].iloc[0]
                    np.testing.assert_allclose(row.spearman, fresh["spearman"], rtol=1e-9, atol=1e-12)
                    np.testing.assert_allclose(row.r2, fresh["r2"], rtol=1e-9, atol=1e-12)
                    np.testing.assert_allclose(row.mae, fresh["mae"], rtol=1e-9, atol=1e-12)
        fig, legend_ax, axes = grid_5x6()
        for col, task in enumerate(tasks):
            df = frames[task]
            counts = df.groupby("distance_bin").size().reindex(BINS)
            for row, metric in enumerate(METRICS):
                ax = axes[row, col]
                values = []
                for (mkey, mname, color, marker) in HAMMING_MODELS:
                    ys = [metrics_of(df[df.distance_bin.eq(b)].label,
                                     df[df.distance_bin.eq(b)][mkey])[metric] for b in BINS]
                    values.extend(ys)
                    ax.plot(np.arange(len(BINS)), ys, color=color, marker=marker,
                            ms=4.2, linewidth=1.35,
                            label=mname if (row == 0 and col == 0) else None)
                set_metric_ylim(ax, metric, values)
                ax.set_xticks(np.arange(len(BINS)), BINS, fontsize=7.5)
                ax.grid(color="#dddddd", linewidth=0.55)
                if row == 0:
                    ax.set_title(f"{task.split('_')[2]} °C", fontweight="bold", fontsize=10)
                if col == 0:
                    ax.set_ylabel(METRIC_LABELS[metric], fontsize=8.5)
                if row == 3:
                    ax.set_xlabel("Hamming distance", fontsize=8)
                ax.text(0.97, 0.03, f"n {int(counts.min())}–{int(counts.max())}",
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=6.3, color="#666666")
        legend_ax.legend(*axes[0, 0].get_legend_handles_labels(), loc="center",
                         ncol=5, frameon=False, fontsize=9.5)
        fig.suptitle(f"{rp.TARGET_LABELS[target]} · performance versus distance from the training set\n"
                     "Rows: Spearman ρ, Pearson r, predictive R², MAE. Columns: one assay temperature each. "
                     "Lines: PLM models and three non-PLM references.",
                     fontsize=12.5, fontweight="bold")
        save_draft(fig, f"sxx17_1_hamming_perT_{slug}")


# --------------------------------------------------------------------------- Sxx17-2
POSITION_MODELS = (
    ("saprot_650m", "SaProt-650M", TEAL, "o"),
    ("esmc_600m", "ESMC-600M", ORANGE, "s"),
    ("physicochemical_structure", "Aggregate-feature-ridge", BLUE, "^"),
    ("shared_substitution_type", "Shared-substitution-ridge", PURPLE, "D"),
    ("hamming_mean", "Hamming-mean", OLIVE, "v"),
)
DISPLAY_FRACTIONS = (0.10, 0.15, 0.20)


def position_perT() -> None:
    rows = []
    for temp in TEMPS:
        task = f"TEM1_temp_{temp}_log10Vmax_median"
        for seed in (101, 202, 303):
            plm = {}
            for key in ("saprot_650m", "esmc_600m"):
                frame = pd.read_parquet(GRADIENT / "predictions" / f"{task}_{seed}_{key}.parquet",
                                        columns=["fraction", "head_type", "evaluation_group", "label", "prediction"])
                frame = frame[frame.evaluation_group.eq("held_positions_only")]
                plm[key] = frame
            nonplm = pd.read_parquet(GRADIENT / "non_plm" / "predictions" / f"{task}_{seed}_nonplm.parquet",
                                     columns=["fraction", "head_type", "evaluation_group", "method", "label", "prediction"])
            nonplm = nonplm[nonplm.evaluation_group.eq("held_positions_only")]
            for key, name, _, _ in POSITION_MODELS:
                if key in plm:
                    frame = plm[key]
                else:
                    frame = nonplm[nonplm.method.eq(key)]
                for head in ("full_8k", "position_excluded_8k"):
                    for fraction in DISPLAY_FRACTIONS:
                        sub = frame[frame.head_type.eq(head) & frame.fraction.eq(fraction)]
                        scores = metrics_of(sub.label, sub.prediction)
                        rows.append({"task": task, "temperature": temp, "seed": seed,
                                     "model": name, "head_type": head, "fraction": fraction,
                                     "n": len(sub), **scores})
    table = pd.DataFrame(rows)
    check = table[(table.model.eq("SaProt-650M")) & (table.head_type.eq("position_excluded_8k"))
                  & (table.fraction.eq(0.10))]
    np.testing.assert_allclose(check.spearman.mean(), 0.494, atol=0.002)
    check_shared = table[(table.model.eq("Shared-substitution-ridge")) & (table.head_type.eq("full_8k"))
                         & (table.fraction.eq(0.10))]
    np.testing.assert_allclose(check_shared.spearman.mean(), 0.516, atol=0.003)
    agg = (table.groupby(["model", "head_type", "temperature", "fraction"], as_index=False)
           .agg({metric: ["mean", "std"] for metric in METRICS}))
    agg.columns = ["_".join(c).strip("_") for c in agg.columns]
    agg.to_csv(OUT / "sxx17_2_position_perT_metrics.csv", index=False)
    for head, slug in (("full_8k", "full"), ("position_excluded_8k", "excluded")):
        sub = agg[agg.head_type.eq(head)]
        fig, legend_ax, axes = grid_5x6()
        for col, temp in enumerate(TEMPS):
            group = sub[sub.temperature.eq(temp)]
            for row, metric in enumerate(METRICS):
                ax = axes[row, col]
                values = []
                for (_, name, color, marker) in POSITION_MODELS:
                    model = group[group.model.eq(name)].set_index("fraction").reindex(DISPLAY_FRACTIONS)
                    mean, sd = model[f"{metric}_mean"], model[f"{metric}_std"]
                    values.extend((mean - sd).tolist() + (mean + sd).tolist())
                    if metric == "r2":
                        # SD at 10% exceeds the capped axis range; show means only.
                        ax.plot(np.asarray(DISPLAY_FRACTIONS) * 100, mean,
                                color=color, marker=marker, ms=4.2, linewidth=1.35,
                                label=name if (row == 0 and col == 0) else None)
                    else:
                        ax.errorbar(np.asarray(DISPLAY_FRACTIONS) * 100, mean, yerr=sd,
                                    color=color, marker=marker, ms=4.2, linewidth=1.35, capsize=2.5,
                                    label=name if (row == 0 and col == 0) else None)
                if metric == "r2":
                    ax.axhline(0.0, color="#bbbbbb", linewidth=0.7)
                    ax.set_ylim(-2.0, 1.0)
                else:
                    set_metric_ylim(ax, metric, values)
                ax.set_xticks(np.asarray(DISPLAY_FRACTIONS) * 100, [f"{int(f*100)}%" for f in DISPLAY_FRACTIONS],
                              fontsize=7.5)
                ax.grid(color="#dddddd", linewidth=0.55)
                if row == 0:
                    ax.set_title(f"{temp} °C", fontweight="bold", fontsize=10)
                if col == 0:
                    ax.set_ylabel(METRIC_LABELS[metric], fontsize=8.5)
                if row == 3:
                    ax.set_xlabel("Held-out positions", fontsize=8)
        legend_ax.legend(*axes[0, 0].get_legend_handles_labels(), loc="center",
                         ncol=5, frameon=False, fontsize=9.5)
        view = "random-test-variant reference heads" if head == "full_8k" else "position-excluded heads"
        fig.suptitle(f"Vmax · position-held-out comparison ({view})\n"
                     "Rows: Spearman ρ, Pearson r, predictive R², MAE. Columns: one assay temperature each. "
                     "Pure held-position evaluation variants; mean ± SD across three prespecified seeds.\n"
                     "The R² row is capped at −2.0 and shows means only (SD at 10% exceeds the axis range); "
                     "lower/off-scale values are exact in the accompanying CSV.",
                     fontsize=12.0, fontweight="bold")
        save_draft(fig, f"sxx17_2_position_perT_{slug}_Vmax")


# --------------------------------------------------------------------------- S3-3
def learning_perT() -> None:
    data = rp.annotate_tasks(pd.read_csv(rc.TABLES / "review3_3_nested_training_sizes.csv"))
    sizes = (1000, 2000, 4000, 8000)
    fig, axes = plt.subplots(2, 13, figsize=(19.5, 8.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1, 0.18, 1, 1, 1, 1, 1, 1]})
    for row, (target, tlabel) in enumerate((("log10Vmax_median", "Vmax"), ("log10Km_median", "Km"))):
        sub = data[data.target.eq(target)]
        limits = []
        for col, (split, temp) in enumerate(
                [(s, t) for s in ("validation", "test") for t in TEMPS]):
            idx = col if col < 6 else col + 1
            ax = axes[row, idx]
            group = sub[sub.temperature.eq(temp)]
            for (_, name, color, marker) in (
                    ("sa", "SaProt-650M", TEAL, "o"),
                    ("es", "ESMC-600M", ORANGE, "s"),
                    ("dp", "DPLM-2-650M", rp.MODEL_COLORS["DPLM-2-650M"], "^")):
                vals = (group[group.model.eq(name)].set_index("train_size")
                        .reindex(sizes)[f"{split}_spearman"])
                if vals.isna().any():
                    raise ValueError(f"Missing learning-curve value for {target}, {name}, {temp}, {split}")
                ax.plot(sizes, vals, color=color, marker=marker, ms=4.2, linewidth=1.35,
                        label=name if (row == 0 and col == 0) else None)
                limits.extend(vals.tolist())
            ax.set_xlim(0, 8250)
            ax.set_xticks(np.arange(1000, 8001, 1000), [f"{i}k" for i in range(1, 9)], fontsize=6.5)
            ax.grid(color="#dddddd", linewidth=0.55)
            block = "Validation" if col < 6 else "Test"
            ax.set_title(f"{block} · {temp} °C", fontsize=8.2, fontweight="bold")
            if idx == 0:
                ax.set_ylabel(f"{tlabel} · Spearman ρ", fontsize=8.6)
            if row == 1:
                ax.set_xlabel("Training genotypes", fontsize=7.5)
        low, high = min(limits), max(limits)
        pad = max(0.03, (high - low) * 0.10)
        for col in range(13):
            if col == 6:
                continue
            axes[row, col].set_ylim(max(0.0, low - pad), min(1.0, high + pad))
    axes[0, 6].axis("off")
    axes[1, 6].axis("off")
    fig.supxlabel("Learning curves · one subpanel per assay temperature; left six columns validation, right six test",
                  fontsize=10)
    fig.suptitle("Effect of training-set size on Vmax (top) and Km (bottom) prediction · Spearman ρ",
                 fontsize=13, fontweight="bold")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    save_draft(fig, "s3_3_learning_perT")


# --------------------------------------------------------------------------- Sxx3 / Sxx4
COVER_MODELS = (
    ("plm_saprot", "SaProt-650M", TEAL, "o"),
    ("plm_dplm2", "DPLM-2-650M", rp.MODEL_COLORS["DPLM-2-650M"], "^"),
    ("plm_esmc", "ESMC-600M", ORANGE, "s"),
    ("onehot_identity", "Substitution-ridge", BLUE, "D"),
)


def identity_covered_tables() -> dict[str, pd.DataFrame]:
    tables = {}
    existing = pd.read_csv(rc.TABLES / "review2_16_baselines_all_tasks.csv")
    for target in ("log10Km_median", "log10Vmax_median"):
        for temp in TEMPS:
            task = f"TEM1_temp_{temp}_{target}"
            frame = pd.read_parquet(PREDICTIONS / f"{task}_predictions.parquet")
            train_subs = set().union(*(rc.genotype_substitutions(g)
                                       for g in frame[frame.split.eq("train")].genotype))
            mask = frame.genotype.map(lambda g: bool(rc.genotype_substitutions(g))
                                      and rc.genotype_substitutions(g) <= train_subs).to_numpy()
            covered = frame[frame.split.eq("test") & mask].copy()
            covered["task"] = task
            covered["temperature"] = temp
            covered["target"] = target
            tables[task] = covered
            for mkey, mname, _, _ in COVER_MODELS:
                fresh = metrics_of(covered.label, covered[mkey])
                row = existing[(existing.task.eq(task)) & (existing.baseline_key.eq(mkey))
                               & (existing.split.eq("test")) & (existing.subset.eq("covered"))]
                if len(row):
                    np.testing.assert_allclose(row.spearman.iloc[0], fresh["spearman"], rtol=1e-8, atol=1e-12)
    return tables


def sxx3_scatter(tables: dict[str, pd.DataFrame]) -> None:
    for target, slug in (("log10Km_median", "Km"), ("log10Vmax_median", "Vmax")):
        group = [tables[f"TEM1_temp_{t}_{target}"] for t in TEMPS]
        lo = min(float(f.label.min()) for f in group)
        hi = max(float(f.label.max()) for f in group)
        pad = (hi - lo) * 0.04
        fig, axes = plt.subplots(6, 4, figsize=(13.6, 19.0), sharex=True, sharey=True,
                                 layout="constrained")
        for row, (temp, frame) in enumerate(zip(TEMPS, group)):
            for col, (mkey, mname, color, marker) in enumerate(COVER_MODELS):
                ax = axes[row, col]
                ax.plot([lo, hi], [lo, hi], color="#999999", linewidth=0.9, linestyle="--", zorder=1)
                ax.scatter(frame.label, frame[mkey], s=4.5, alpha=0.35, marker=marker,
                           color=color, linewidths=0, zorder=2)
                scores = metrics_of(frame.label, frame[mkey])
                ax.text(0.025, 0.975,
                        f"Spearman ρ = {scores['spearman']:.2f}\nPearson r = {scores['pearson']:.2f}\n"
                        f"R² = {scores['r2']:.2f}\nMAE = {scores['mae']:.2f}",
                        transform=ax.transAxes, ha="left", va="top", fontsize=6.8, zorder=5,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.0})
                ax.set_xlim(lo - pad, hi + pad)
                ax.set_ylim(lo - pad, hi + pad)
                ax.grid(color="#dddddd", linewidth=0.5)
                if row == 0:
                    ax.set_title(mname, fontweight="bold", fontsize=10)
                if col == 0:
                    ax.set_ylabel(f"{temp} °C\nPredicted (log10)", fontsize=9)
                if row == 5:
                    ax.set_xlabel("Experimental (log10)", fontsize=8.5)
        fig.suptitle(f"{rp.TARGET_LABELS[target]} · identity-covered test subset "
                     f"(all constituent substitutions observed in training)\n"
                     "Rows: one assay temperature each. Columns: frozen-PLM heads and the "
                     f"substitution-identity ridge. n = {len(group[0]):,} test variants per temperature",
                     fontsize=12.5, fontweight="bold")
        save_draft(fig, f"sxx3_identity_covered_{slug}")


def sxx4_bars(tables: dict[str, pd.DataFrame]) -> None:
    rows = []
    for task, frame in tables.items():
        for mkey, mname, _, _ in COVER_MODELS:
            rows.append({"task": task, "model": mname, **metrics_of(frame.label, frame[mkey])})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "sxx4_identity_covered_metrics.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), layout="constrained")
    panels = (("spearman", "a  Spearman ρ · higher is better"),
              ("mae", "b  MAE (log10 units) · lower is better"),
              ("pearson", "c  Pearson r · higher is better"),
              ("r2", "d  Predictive R² · higher is better"))
    for ax, (metric, title) in zip(axes.flat, panels):
        for g, target in enumerate(("log10Vmax_median", "log10Km_median")):
            offset = g * 7.0
            for i, (mkey, mname, color, _) in enumerate(COVER_MODELS):
                xs, ys = [], []
                for j, temp in enumerate(TEMPS):
                    row = table[table.task.eq(f"TEM1_temp_{temp}_{target}") & table.model.eq(mname)].iloc[0]
                    xs.append(offset + j + (i - 1.5) * 0.21)
                    ys.append(row[metric])
                ax.bar(xs, ys, width=0.19, color=color, label=mname if metric == "spearman" and g == 0 else None)
        ax.set_xticks([0.5 + i for i in range(6)] + [7.5 + i for i in range(6)],
                      [str(t) for t in TEMPS] * 2, fontsize=8.5)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10.5)
        ax.grid(axis="y", color="#dddddd", linewidth=0.55)
        if metric == "r2":
            ax.axhline(0, color="#999999", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Temperature (°C)")
        if metric == "spearman":
            ax.legend(frameon=False, fontsize=8.5, ncol=2)
    axes[0, 0].text(3.0, 0.02, "Vmax", transform=axes[0, 0].get_xaxis_transform(),
                    ha="center", va="top", fontsize=9, color="#555555", fontweight="bold")
    axes[0, 0].text(10.0, 0.02, "Km", transform=axes[0, 0].get_xaxis_transform(),
                    ha="center", va="top", fontsize=9, color="#555555", fontweight="bold")
    fig.suptitle("Identity-covered test subset · PLM heads versus the substitution-identity ridge\n"
                 "Bars are the four metrics at each temperature; Vmax and Km evaluated independently",
                 fontsize=12.5, fontweight="bold")
    save_draft(fig, "sxx4_identity_covered_metrics")


# --------------------------------------------------------------------------- S3-1
S31_MODELS = (
    ("plm_saprot", "SaProt-650M", TEAL, "o"),
    ("plm_esmc", "ESMC-600M", ORANGE, "s"),
    ("plm_dplm2", "DPLM-2-650M", rp.MODEL_COLORS["DPLM-2-650M"], "^"),
)
S31_MEASURES = (
    ("cov_mean", "a  Mean number of training variants covering the mutated positions",
     "Mean training variants per position"),
    ("cov_min", "b  Minimum number of training variants covering the mutated positions",
     "Minimum training variants per position"),
    ("div_mean", "c  Mean number of distinct substitutions at the mutated positions",
     "Mean distinct substitutions per position"),
    ("div_min", "d  Minimum number of distinct substitutions at the mutated positions",
     "Minimum distinct substitutions per position"),
)


def coverage_error_perT() -> None:
    """S3-1: variant-level coverage versus absolute validation prediction error."""
    from scipy.stats import spearmanr as _spearmanr
    rho_log = []
    for target, slug in (("log10Vmax_median", "Vmax"), ("log10Km_median", "Km")):
        tables = {}
        for temp in TEMPS:
            task = f"TEM1_temp_{temp}_{target}"
            frame = pd.read_parquet(PREDICTIONS / f"{task}_predictions.parquet")
            train = frame[frame.split.eq("train")]
            coverage = train.genotype.map(rc.genotype_positions).explode().value_counts()
            diversity = (train.genotype.map(
                lambda g: {(p, a) for _, p, a in rc.parse_genotype(g) or []}).explode().value_counts())
            val = frame[frame.split.eq("validation")].copy()
            val = val[val.genotype.map(lambda g: bool(rc.genotype_positions(g)))]
            rows = []
            for row in val.itertuples(index=False):
                positions = sorted(rc.genotype_positions(row.genotype))
                cov = [float(coverage.get(p, 0.0)) for p in positions]
                div = [float(diversity.get((p, a), 0.0))
                       for _, p, a in rc.parse_genotype(row.genotype) or []]
                rows.append({"cov_mean": np.mean(cov), "cov_min": np.min(cov),
                             "div_mean": np.mean(div), "div_min": np.min(div),
                             "label": row.label, "plm_saprot": row.plm_saprot,
                             "plm_esmc": row.plm_esmc, "plm_dplm2": row.plm_dplm2})
            tables[temp] = pd.DataFrame(rows)
        fig, legend_ax, axes = grid_5x6()
        for col, temp in enumerate(TEMPS):
            df = tables[temp]
            for row, (measure, title, xlabel) in enumerate(S31_MEASURES):
                ax = axes[row, col]
                ymax = 0.0
                lines = []
                for (mkey, name, color, marker) in S31_MODELS:
                    err = (df[mkey] - df.label).abs()
                    rho, pval = _spearmanr(df[measure], err)
                    ax.scatter(df[measure], err, s=3.5, alpha=0.22, marker=marker,
                               color=color, linewidths=0, label=name if (row == 0 and col == 0) else None)
                    ptext = "P<1e-4" if pval < 1e-4 else f"P={pval:.0e}"
                    lines.append((f"{name.split('-')[0]}: ρ={rho:.2f}, {ptext}", color))
                    ymax = max(ymax, float(err.max()))
                    rho_log.append({"target": target, "measure": measure, "temperature": temp,
                                    "model": name, "rho": float(rho), "p": float(pval)})
                for i, (text, color) in enumerate(lines):
                    ax.text(0.03, 0.97 - i * 0.085, text, transform=ax.transAxes,
                            ha="left", va="top", fontsize=6.4, color=color, zorder=5,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.8})
                ax.set_ylim(0, ymax * 1.05)
                ax.grid(color="#dddddd", linewidth=0.5)
                if row == 0:
                    ax.set_title(f"{temp} °C", fontweight="bold", fontsize=10)
                if col == 0:
                    ax.set_ylabel(f"{title.split('  ')[0]}  |error| (log10)" + "\n" + xlabel, fontsize=7.6)
                if row == 3:
                    ax.set_xlabel(xlabel, fontsize=7.6)
        legend_ax.legend(*axes[0, 0].get_legend_handles_labels(), loc="center",
                         ncol=3, frameon=False, fontsize=9.5)
        fig.suptitle(f"{rp.TARGET_LABELS[target]} · training-position coverage versus absolute prediction error\n"
                     "Rows a–d: mean/min training-variant coverage and mean/min distinct substitutions at the mutated positions.\n"
                     "Columns: one assay temperature each; points are individual validation variants; "
                     "corner text: each model's Spearman ρ and P value.",
                     fontsize=11.5, fontweight="bold")
        save_draft(fig, f"s3_1_coverage_error_{slug}")
    summary = pd.DataFrame(rho_log)
    summary.to_csv(OUT / "s3_1_coverage_error_metrics.csv", index=False)
    for target in ("log10Vmax_median", "log10Km_median"):
        sub = summary[summary.target.eq(target)]
        for measure in ("cov_mean", "cov_min"):
            m = sub[sub.measure.eq(measure)]
            print(target, measure, f"rho {m.rho.min():.2f}..{m.rho.max():.2f}", 
                  f"P {m.p.min():.1e}..{m.p.max():.1e}")


def main() -> None:
    rp.configure_style()
    OUT.mkdir(exist_ok=True)
    hamming_perT()
    position_perT()
    learning_perT()
    tables = identity_covered_tables()
    sxx3_scatter(tables)
    sxx4_bars(tables)
    coverage_error_perT()
    print(f"Wrote manuscript supplementary drafts to {OUT}")


if __name__ == "__main__":
    main()

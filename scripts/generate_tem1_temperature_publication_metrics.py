"""Generate publication-grade TEM1 temperature regression metrics and figures.

The script refits the selected SaProt-650M and ESMC-600M ridge heads at their
validation-selected training sizes, predicts the fixed validation and test
sets, and reports rank, linear-association, explained-variance, and error
metrics for all variants and the active-only subset.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import (
    REPO_ROOT,
    SCRIPTS_ROOT,
    OUTPUT_ROOT,
    DATA_ROOT,
    MODEL_ROOT,
    HF_HUB_ROOT,
    FOLDSEEK_BIN,
    PLM_ROOT,
    INTEGRATED_DATA_ROOT,
    SAPROT_MODEL_DIR,
    ESMC600_SNAPSHOT,
    ESMC6B_SNAPSHOT,
    ESMC6B_SAE_SNAPSHOT,
    DPLM_STRUCTURES_DIR,
)
sys.path.insert(0, str(SCRIPTS_ROOT))


import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.linalg import LinAlgWarning
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
TOP2 = BASE / "top2_16k"
OUT = BASE / "manuscript_methods/figures/TEM1_temperature"
MODELS = ("SaProt-650M", "ESMC-600M")
MODEL_SHORT = {"SaProt-650M": "SaProt", "ESMC-600M": "ESMC"}
MODEL_CACHE = {
    "SaProt-650M": TOP2 / "saprot_embeddings.npz",
    "ESMC-600M": TOP2 / "esmc600_embeddings.npz",
}
TEMPERATURES = (20, 25, 30, 35, 40, 42)
TARGETS = ("log10Km_median", "log10Vmax_median", "log10Cata")
TARGET_LABEL = {
    "log10Km_median": r"$\log_{10} K_m$",
    "log10Vmax_median": r"$\log_{10} V_{max}$",
    "log10Cata": r"$\log_{10}(V_{max}/K_m)$",
}
COLORS = {"active": "#2678A8", "inactive": "#C84E55"}


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def load_cache(path):
    data = np.load(path, allow_pickle=True)
    return data["embeddings"], {
        value: index for index, value in enumerate(data["genotypes"].tolist())
    }


def task_parts(task):
    match = re.fullmatch(r"TEM1_temp_(\d+)_(log10Km_median|log10Vmax_median|log10Cata)", task)
    if match is None:
        raise ValueError(task)
    return int(match.group(1)), match.group(2)


def metric_values(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if len(actual) < 3 or np.std(actual) == 0 or np.std(prediction) == 0:
        spearman = pearson = np.nan
    else:
        spearman = float(spearmanr(actual, prediction).statistic)
        pearson = float(pearsonr(actual, prediction).statistic)
    slope, intercept = np.polyfit(actual, prediction, 1) if len(actual) >= 2 else (np.nan, np.nan)
    return {
        "n": int(len(actual)),
        "spearman": spearman,
        "pearson": pearson,
        "r2": float(r2_score(actual, prediction)),
        "rmse": float(mean_squared_error(actual, prediction) ** 0.5),
        "mae": float(mean_absolute_error(actual, prediction)),
        "mean_bias": float(np.mean(prediction - actual)),
        "calibration_slope": float(slope),
        "calibration_intercept": float(intercept),
    }


def fit_selected_heads():
    manifest = pd.read_csv(TOP2 / "conditioned_training_manifest_16k.csv.gz", low_memory=False)
    manifest = manifest[
        manifest.protein.eq("TEM1")
        & manifest.task.str.match(r"TEM1_temp_\d+_(log10Km_median|log10Vmax_median|log10Cata)$")
    ].copy()
    decisions = pd.read_csv(TOP2 / "top2_selected_training_size.csv")
    results = pd.read_csv(TOP2 / "top2_8k_16k_results.csv")
    selected = decisions.merge(
        results,
        left_on=["task", "model", "selected_train_size"],
        right_on=["task", "model", "train_size"],
        how="left",
        validate="one_to_one",
        suffixes=("_decision", ""),
    )
    selected = selected[selected.task.isin(manifest.task.unique()) & selected.model.isin(MODELS)]
    expected = len(TEMPERATURES) * len(TARGETS) * len(MODELS)
    if len(selected) != expected or selected.best_alpha.isna().any():
        raise RuntimeError(f"Expected {expected} selected TEM1 temperature heads, found {len(selected)}")

    predictions = []
    metrics = []
    warnings.filterwarnings("ignore", category=LinAlgWarning)
    for model_name in MODELS:
        features, lookup = load_cache(MODEL_CACHE[model_name])
        model_rows = selected[selected.model.eq(model_name)].sort_values("task")
        for result in model_rows.itertuples(index=False):
            frame = manifest[manifest.task.eq(result.task)]
            size = int(result.selected_train_size)
            train = frame[frame.split.eq("train") & frame.train_rank.le(size)]
            missing = set(frame.variant_id) - set(lookup)
            if missing:
                raise KeyError(f"{model_name}/{result.task}: cache missing {len(missing)} variants")
            train_x = features[[lookup[value] for value in train.variant_id]]
            head = make_pipeline(StandardScaler(), Ridge(alpha=float(result.best_alpha)))
            head.fit(train_x, train.label.to_numpy(np.float32))
            temperature, target = task_parts(result.task)
            for split in ("validation", "test"):
                block = frame[frame.split.eq(split)].copy()
                x = features[[lookup[value] for value in block.variant_id]]
                predicted = head.predict(x)
                output = block[
                    ["variant_id", "genotype", "mutation_count", "activity", "label"]
                ].copy()
                output["prediction"] = predicted
                output["residual"] = predicted - block.label.to_numpy()
                output["protein"] = "TEM1"
                output["task"] = result.task
                output["temperature_C"] = temperature
                output["target"] = target
                output["model"] = model_name
                output["train_size"] = size
                output["split"] = split
                predictions.append(output)
                for subset, mask in (
                    ("all", np.ones(len(output), dtype=bool)),
                    ("active", output.activity.astype(str).str.lower().eq("active").to_numpy()),
                ):
                    values = metric_values(output.loc[mask, "label"], output.loc[mask, "prediction"])
                    metrics.append(
                        {
                            "protein": "TEM1",
                            "task": result.task,
                            "temperature_C": temperature,
                            "target": target,
                            "model": model_name,
                            "train_size": size,
                            "split": split,
                            "subset": subset,
                            "best_alpha": float(result.best_alpha),
                            **values,
                        }
                    )
            print(f"{model_name} {result.task} train={size:,}", flush=True)
        del features, lookup
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(metrics)


def panel_limits(block):
    values = np.concatenate([block.label.to_numpy(float), block.prediction.to_numpy(float)])
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    span = max(high - low, 0.1)
    return low - 0.035 * span, high + 0.035 * span


def save_figure(fig, stem):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=400, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def render_scatter(predictions, metrics, target, split):
    target_predictions = predictions[
        predictions.target.eq(target) & predictions.split.eq(split)
    ]
    fig, axes = plt.subplots(2, len(TEMPERATURES), figsize=(17.7, 6.5), constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.855, bottom=0.13, wspace=0.16, hspace=0.24)
    for row, model_name in enumerate(MODELS):
        for column, temperature in enumerate(TEMPERATURES):
            axis = axes[row, column]
            block = target_predictions[
                target_predictions.model.eq(model_name)
                & target_predictions.temperature_C.eq(temperature)
            ]
            score_all = metrics[
                metrics.target.eq(target)
                & metrics.split.eq(split)
                & metrics.model.eq(model_name)
                & metrics.temperature_C.eq(temperature)
                & metrics.subset.eq("all")
            ].iloc[0]
            score_active = metrics[
                metrics.target.eq(target)
                & metrics.split.eq(split)
                & metrics.model.eq(model_name)
                & metrics.temperature_C.eq(temperature)
                & metrics.subset.eq("active")
            ].iloc[0]
            for activity in ("inactive", "active"):
                part = block[block.activity.astype(str).str.lower().eq(activity)]
                axis.scatter(
                    part.label,
                    part.prediction,
                    s=3.0,
                    alpha=0.12 if activity == "inactive" else 0.09,
                    color=COLORS[activity],
                    linewidths=0,
                    rasterized=True,
                )
            limits = panel_limits(block)
            axis.plot(limits, limits, color="#30373D", lw=0.9, ls="--", zorder=3)
            x_line = np.asarray(limits)
            axis.plot(
                x_line,
                score_all.calibration_intercept + score_all.calibration_slope * x_line,
                color="#5E3C99",
                lw=1.0,
                zorder=3,
            )
            axis.set_xlim(limits)
            axis.set_ylim(limits)
            axis.set_aspect("equal", adjustable="box")
            axis.grid(color="#D9DEE2", lw=0.45, alpha=0.65)
            axis.set_axisbelow(True)
            if row == 0:
                axis.set_title(f"{temperature} °C")
            if column == 0:
                axis.set_ylabel(f"{MODEL_SHORT[model_name]}\nPredicted value")
            else:
                axis.set_ylabel("")
            if row == 1:
                axis.set_xlabel("Experimental value")
            annotation = (
                f"All: ρ={score_all.spearman:.3f}, r={score_all.pearson:.3f}\n"
                f"R²={score_all.r2:.3f}, RMSE={score_all.rmse:.3f}\n"
                f"Active: ρ={score_active.spearman:.3f}, r={score_active.pearson:.3f}\n"
                f"R²={score_active.r2:.3f}; n={int(score_all.n):,}"
            )
            axis.text(
                0.035,
                0.965,
                annotation,
                transform=axis.transAxes,
                va="top",
                ha="left",
                fontsize=6.3,
                linespacing=1.15,
                bbox={"facecolor": "white", "edgecolor": "#B7C0C7", "alpha": 0.88, "pad": 2.5},
            )
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["active"], markersize=4, label="Active"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["inactive"], markersize=4, label="Inactive"),
        Line2D([0], [0], color="#30373D", lw=0.9, ls="--", label="Identity"),
        Line2D([0], [0], color="#5E3C99", lw=1.0, label="Linear fit"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=4, frameon=False)
    split_label = "Validation" if split == "validation" else "Held-out test"
    fig.suptitle(
        f"TEM1 {TARGET_LABEL[target]}: {split_label.lower()} predictions across temperatures",
        fontsize=12,
        y=0.975,
    )
    stem = f"TEM1_temperature_{target}_{split}_observed_vs_predicted"
    return save_figure(fig, stem)


def metric_matrix(metrics, split, target, metric):
    rows = []
    labels = []
    for model_name in MODELS:
        for subset in ("all", "active"):
            frame = metrics[
                metrics.split.eq(split)
                & metrics.target.eq(target)
                & metrics.model.eq(model_name)
                & metrics.subset.eq(subset)
            ].set_index("temperature_C")
            rows.append([frame.loc[temp, metric] for temp in TEMPERATURES])
            labels.append(f"{MODEL_SHORT[model_name]} {subset}")
    return np.asarray(rows, dtype=float), labels


def draw_heatmap(axis, matrix, row_labels, title, cmap, vmin, vmax, formatter=".2f"):
    image = axis.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    axis.set_xticks(range(len(TEMPERATURES)), [str(value) for value in TEMPERATURES])
    axis.set_yticks(range(len(row_labels)), row_labels)
    axis.set_xlabel("Temperature (°C)")
    axis.set_title(title)
    threshold = vmin + 0.55 * (vmax - vmin)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            color = "white" if value < threshold else "#1F2529"
            axis.text(column, row, format(value, formatter), ha="center", va="center", fontsize=6.8, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)
    return image


def render_association_heatmap(metrics, split):
    fig, axes = plt.subplots(len(TARGETS), 3, figsize=(13.8, 9.2), constrained_layout=True)
    metric_specs = (
        ("spearman", "Spearman ρ", "viridis", 0.0, 1.0),
        ("pearson", "Pearson r", "viridis", 0.0, 1.0),
        ("r2", "Out-of-sample R²", "RdYlBu", -0.25, 1.0),
    )
    for row, target in enumerate(TARGETS):
        for column, (metric, label, cmap, lower, upper) in enumerate(metric_specs):
            matrix, row_labels = metric_matrix(metrics, split, target, metric)
            lower = min(lower, float(np.nanmin(matrix)))
            image = draw_heatmap(
                axes[row, column],
                matrix,
                row_labels if column == 0 else ["" for _ in row_labels],
                f"{TARGET_LABEL[target]} · {label}",
                cmap,
                lower,
                upper,
                ".3f",
            )
            fig.colorbar(image, ax=axes[row, column], fraction=0.035, pad=0.02)
    split_label = "Validation" if split == "validation" else "Held-out test"
    fig.suptitle(f"TEM1 temperature models: {split_label.lower()} association and explained variance", fontsize=12)
    return save_figure(fig, f"TEM1_temperature_{split}_association_metrics_heatmap")


def render_error_heatmap(metrics, split):
    fig, axes = plt.subplots(len(TARGETS), 2, figsize=(10.2, 9.2), constrained_layout=True)
    for row, target in enumerate(TARGETS):
        for column, (metric, label) in enumerate((("rmse", "RMSE"), ("mae", "MAE"))):
            matrix, row_labels = metric_matrix(metrics, split, target, metric)
            upper = float(np.nanmax(matrix)) * 1.05
            image = draw_heatmap(
                axes[row, column],
                matrix,
                row_labels if column == 0 else ["" for _ in row_labels],
                f"{TARGET_LABEL[target]} · {label}",
                "magma_r",
                0.0,
                upper,
                ".3f",
            )
            fig.colorbar(image, ax=axes[row, column], fraction=0.035, pad=0.02)
    split_label = "Validation" if split == "validation" else "Held-out test"
    fig.suptitle(f"TEM1 temperature models: {split_label.lower()} absolute prediction error", fontsize=12)
    return save_figure(fig, f"TEM1_temperature_{split}_error_metrics_heatmap")


def write_figure_index(paths):
    rows = []
    for kind, split, target, png, pdf in paths:
        rows.append(
            {
                "figure_type": kind,
                "split": split,
                "target": target,
                "png": str(png),
                "pdf": str(pdf),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "TEM1_temperature_publication_figure_index.csv", index=False)


def main():
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    predictions, metrics = fit_selected_heads()
    predictions.to_csv(OUT / "TEM1_temperature_selected_top2_predictions.csv.gz", index=False, compression="gzip")
    metrics.to_csv(OUT / "TEM1_temperature_selected_top2_metrics.csv", index=False)

    figure_paths = []
    for split in ("validation", "test"):
        png, pdf = render_association_heatmap(metrics, split)
        figure_paths.append(("association_heatmap", split, "all_targets", png, pdf))
        png, pdf = render_error_heatmap(metrics, split)
        figure_paths.append(("error_heatmap", split, "all_targets", png, pdf))
        for target in TARGETS:
            png, pdf = render_scatter(predictions, metrics, target, split)
            figure_paths.append(("observed_vs_predicted", split, target, png, pdf))
    write_figure_index(figure_paths)

    summary = {
        "predictions": int(len(predictions)),
        "metric_rows": int(len(metrics)),
        "tasks": int(predictions.task.nunique()),
        "models": sorted(predictions.model.unique().tolist()),
        "figures_png": len(figure_paths),
        "figures_pdf": len(figure_paths),
    }
    (OUT / "TEM1_temperature_publication_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()

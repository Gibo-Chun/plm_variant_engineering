"""Create one train-distribution and 8k validation-prediction figure per task."""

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

import gc
import argparse
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import LinAlgWarning
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
OUT = BASE / "report/images/task_diagnostics"
MODELS = ("SaProt-650M", "DPLM-2-650M", "ESMC-600M")
CACHE_PATHS = {
    ("SaProt-650M", "EYFP"): BASE / "saprot_650m_embeddings.npz",
    ("SaProt-650M", "TEM1"): BASE / "saprot_650m_embeddings.npz",
    ("DPLM-2-650M", "EYFP"): BASE / "dplm2_650m_eyfp_embeddings.npz",
    ("DPLM-2-650M", "TEM1"): BASE / "dplm2_650m_tem1_embeddings.npz",
    ("ESMC-600M", "EYFP"): BASE / "esmc_600m_eyfp_embeddings.npz",
    ("ESMC-600M", "TEM1"): BASE / "esmc_600m_tem1_embeddings.npz",
}


def metric_values(actual, prediction):
    return {
        "spearman": float(spearmanr(actual, prediction).statistic),
        "rmse": float(mean_squared_error(actual, prediction) ** 0.5),
        "mae": float(mean_absolute_error(actual, prediction)),
    }


def load_cache(path):
    data = np.load(path, allow_pickle=True)
    return data["embeddings"], {value: index for index, value in enumerate(data["genotypes"].tolist())}


def generate_predictions(manifest, recorded):
    outputs, metric_rows = [], []
    warnings.filterwarnings("ignore", category=LinAlgWarning)
    for model_name in MODELS:
        for protein in ("EYFP", "TEM1"):
            tasks = manifest[manifest.protein.eq(protein)].task.unique()
            features, lookup = load_cache(CACHE_PATHS[(model_name, protein)])
            needed = set(manifest[manifest.task.isin(tasks)].variant_id)
            missing = needed - set(lookup)
            if missing:
                raise KeyError(f"{model_name}/{protein}: cache missing {len(missing)} variants")
            for task in sorted(tasks):
                frame = manifest[manifest.task.eq(task)]
                train = frame[frame.split.eq("train") & frame.train_rank.le(8000)]
                validation = frame[frame.split.eq("validation")]
                result = recorded[(recorded.model.eq(model_name)) & recorded.task.eq(task) & recorded.train_size.eq(8000)]
                if len(result) != 1:
                    raise ValueError(f"Missing unique 8k result for {model_name}/{task}")
                alpha = float(result.best_alpha.iloc[0])
                train_x = features[[lookup[value] for value in train.variant_id]]
                validation_x = features[[lookup[value] for value in validation.variant_id]]
                head = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                head.fit(train_x, train.label.to_numpy(np.float32))
                prediction = head.predict(validation_x)
                scores = metric_values(validation.label, prediction)
                active_mask = validation.activity.eq("active").to_numpy()
                active_scores = metric_values(validation.label.to_numpy()[active_mask], prediction[active_mask])
                recorded_scores = {
                    "spearman": float(result.validation_spearman.iloc[0]),
                    "rmse": float(result.validation_rmse.iloc[0]),
                    "mae": float(result.validation_mae.iloc[0]),
                }
                deltas = {name: abs(scores[name] - recorded_scores[name]) for name in scores}
                if max(deltas.values()) > 1e-3:
                    raise AssertionError(f"{model_name}/{task}: recomputed validation metrics differ: {deltas}")
                block = validation[["variant_id", "genotype", "activity", "label"]].copy()
                block["prediction"] = prediction; block["model"] = model_name
                block["protein"] = protein; block["task"] = task; block["train_size"] = 8000
                outputs.append(block)
                metric_rows.append({
                    "protein": protein, "task": task, "model": model_name, "train_size": 8000,
                    "n_validation": len(validation), "spearman": scores["spearman"], "rmse": scores["rmse"], "mae": scores["mae"],
                    "active_count": int(active_mask.sum()), "inactive_count": int((~active_mask).sum()),
                    "active_spearman": active_scores["spearman"], "active_rmse": active_scores["rmse"], "active_mae": active_scores["mae"],
                    "best_alpha": alpha, "recorded_spearman": recorded_scores["spearman"],
                    "recorded_rmse": recorded_scores["rmse"], "recorded_mae": recorded_scores["mae"],
                })
                print(f"{model_name} {task}: Spearman={scores['spearman']:.4f} RMSE={scores['rmse']:.4f} MAE={scores['mae']:.4f}", flush=True)
                del train_x, validation_x, head, prediction
            del features, lookup
            gc.collect()
    return pd.concat(outputs, ignore_index=True), pd.DataFrame(metric_rows)


def safe_name(task):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", task) + ".png"


def render_task(task, frame, predictions, metrics):
    train = frame[frame.split.eq("train") & frame.train_rank.le(8000)]
    fig = plt.figure(figsize=(13, 7.5))
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.8), hspace=.42, wspace=.28)
    distribution = fig.add_subplot(grid[0, :])
    active = train.loc[train.activity.eq("active"), "label"]
    inactive = train.loc[train.activity.eq("inactive"), "label"]
    if len(active):
        distribution.hist(active, bins=36, alpha=.72, color="#27857b", label=f"Active (n={len(active):,})")
    if len(inactive):
        distribution.hist(inactive, bins=36, alpha=.68, color="#c94c4c", label=f"Inactive (n={len(inactive):,})")
    distribution.axvline(train.label.median(), color="#263746", ls="--", lw=1, label="Train median")
    distribution.set_title("8k training-label distribution")
    distribution.set_xlabel("Experimental target value"); distribution.set_ylabel("Variant count")
    distribution.grid(alpha=.18); distribution.legend(fontsize=8)

    task_predictions = predictions[predictions.task.eq(task)]
    actual_values = task_predictions.label.to_numpy()
    predicted_values = task_predictions.prediction.to_numpy()
    predicted_low, predicted_high = np.nanquantile(predicted_values, [.002, .998])
    low = min(np.nanmin(actual_values), predicted_low)
    high = max(np.nanmax(actual_values), predicted_high)
    padding = max((high - low) * .05, .02)
    limits = (low - padding, high + padding)
    axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    for axis, model_name in zip(axes, MODELS):
        block = task_predictions[task_predictions.model.eq(model_name)]
        score = metrics[(metrics.task.eq(task)) & metrics.model.eq(model_name)].iloc[0]
        clipped = int(((block.prediction < limits[0]) | (block.prediction > limits[1])).sum())
        visible = block[block.prediction.between(*limits)]
        inactive_block = visible[visible.activity.eq("inactive")]
        active_block = visible[visible.activity.eq("active")]
        axis.scatter(inactive_block.label, inactive_block.prediction, s=3, alpha=.10, color="#c75b63",
                     linewidths=0, rasterized=True, label="Inactive")
        axis.scatter(active_block.label, active_block.prediction, s=3, alpha=.11, color="#39799b",
                     linewidths=0, rasterized=True, label="Active")
        axis.plot(limits, limits, color="#263746", ls="--", lw=1)
        inactive_values = block.loc[block.activity.eq("inactive"), "label"].dropna().unique()
        if 0 < len(inactive_values) <= 3:
            for value in inactive_values:
                axis.axvline(value, color="#c94c4c", ls=":", lw=1.3)
        axis.set_xlim(*limits); axis.set_ylim(*limits)
        axis.set_title(model_name, fontsize=10); axis.set_xlabel("Experimental value")
        axis.set_ylabel("Predicted value" if model_name == MODELS[0] else "")
        axis.grid(alpha=.17)
        axis.text(.04, .96, f"Validation n={len(block):,}\nSpearman(all)={score.spearman:.3f}\nSpearman(active)={score.active_spearman:.3f}\nRMSE={score.rmse:.3f}\nMAE={score.mae:.3f}\nPredictions clipped={clipped}",
                  transform=axis.transAxes, va="top", fontsize=8,
                  bbox={"facecolor": "white", "edgecolor": "#ccd4db", "alpha": .88, "pad": 4})
        if model_name == MODELS[-1]:
            axis.legend(loc="lower right", fontsize=7, markerscale=3, framealpha=.9)
    fig.suptitle(f"{task}: training distribution and 8k validation predictions", fontsize=14)
    output = OUT / safe_name(task)
    fig.savefig(output, dpi=160, bbox_inches="tight"); plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-only", action="store_true", help="Reuse saved predictions and metrics")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(BASE / "conditioned_training_manifest.csv.gz", low_memory=False)
    prediction_path = BASE / "results/all_tasks_8k_validation_predictions.csv.gz"
    metric_path = BASE / "results/all_tasks_8k_validation_diagnostics.csv"
    if args.render_only:
        predictions = pd.read_csv(prediction_path)
        metrics = pd.read_csv(metric_path)
    else:
        results = pd.read_csv(BASE / "results/all_conditioned_models_all_sizes.csv")
        predictions, metrics = generate_predictions(manifest, results)
        predictions.to_csv(prediction_path, index=False, compression="gzip")
        metrics.to_csv(metric_path, index=False)
    index_rows = []
    for task, frame in manifest.groupby("task", sort=True):
        output = render_task(task, frame, predictions, metrics)
        index_rows.append({"protein": frame.protein.iloc[0], "task": task, "image": output.name,
                           "train_rows": int(frame.split.eq("train").sum()), "validation_rows": int(frame.split.eq("validation").sum())})
    pd.DataFrame(index_rows).to_csv(BASE / "results/task_diagnostic_image_index.csv", index=False)
    print(f"Wrote {len(index_rows)} task figures to {OUT}")


if __name__ == "__main__":
    main()

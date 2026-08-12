"""Train shared SaProt regression heads on three or four GFP families."""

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
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(REPO_ROOT)
SOURCE = ROOT / "output/conditioned_training/remote_gfp_family_training"
OUT = ROOT / "output/conditioned_training/remote_gfp_multifamily_training"
FAMILIES = ("amacGFP", "avGFP", "cgreGFP", "ppluGFP2")
REGIMES = {
    "shared_3family_24k": ("amacGFP", "avGFP", "ppluGFP2"),
    "shared_4family_32k": FAMILIES,
}


def score(actual, prediction):
    return {
        "spearman": float(spearmanr(actual, prediction).statistic),
        "rmse": float(mean_squared_error(actual, prediction) ** .5),
        "mae": float(mean_absolute_error(actual, prediction)),
    }


def load_family(name):
    frame = pd.read_csv(SOURCE / f"{name}_fixed_split.csv.gz")
    cache = np.load(SOURCE / f"{name}_saprot_embeddings.npz", allow_pickle=True)
    if frame.genotype.tolist() != cache["genotypes"].tolist():
        raise ValueError(f"{name}: split and embedding order differ")
    return frame, cache["embeddings"]


def metrics_for(frame, prediction, prefix):
    overall = score(frame.label, prediction)
    active = frame.activity.eq("active").to_numpy()
    active_score = score(frame.label.to_numpy()[active], prediction[active])
    return {
        f"{prefix}_spearman": overall["spearman"], f"{prefix}_rmse": overall["rmse"], f"{prefix}_mae": overall["mae"],
        f"{prefix}_active_spearman": active_score["spearman"], f"{prefix}_active_rmse": active_score["rmse"],
        f"{prefix}_active_mae": active_score["mae"],
    }


def plot_comparison(results, family_specific):
    baseline = family_specific.set_index("protein")
    labels = ["Family-specific 8k", "Shared 3-family", "Shared 4-family"]
    colors = ["#6d8798", "#d18b47", "#27857b"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    x = np.arange(len(FAMILIES)); width = .24
    for axis, metric, title in zip(axes, ("test_spearman", "test_active_spearman"), ("Overall test Spearman", "Active-only test Spearman")):
        baseline_values = [baseline.loc[name, metric] for name in FAMILIES]
        three = results[results.regime.eq("shared_3family_24k")].set_index("test_protein")
        four = results[results.regime.eq("shared_4family_32k")].set_index("test_protein")
        values = [baseline_values, [three.loc[name, metric] for name in FAMILIES], [four.loc[name, metric] for name in FAMILIES]]
        for index, (series, label, color) in enumerate(zip(values, labels, colors)):
            bars = axis.bar(x + (index - 1) * width, series, width, label=label, color=color)
            if index == 1:
                bars[FAMILIES.index("cgreGFP")].set_hatch("///")
                bars[FAMILIES.index("cgreGFP")].set_edgecolor("#493729")
        axis.set_xticks(x, FAMILIES); axis.set_title(title); axis.grid(axis="y", alpha=.2); axis.set_ylim(0, 1)
    axes[0].set_ylabel("Spearman"); axes[0].legend(fontsize=8)
    fig.suptitle("SaProt shared-family versus family-specific fitness heads")
    fig.tight_layout(); fig.savefig(OUT / "multifamily_vs_family_specific.png", dpi=180, bbox_inches="tight"); plt.close(fig)


def plot_predictions(predictions, results):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=False, sharey=False)
    for row, regime in enumerate(REGIMES):
        for column, family in enumerate(FAMILIES):
            axis = axes[row, column]
            block = predictions[(predictions.regime.eq(regime)) & predictions.test_protein.eq(family) & predictions.split.eq("test")]
            report = results[(results.regime.eq(regime)) & results.test_protein.eq(family)].iloc[0]
            inactive = block[block.activity.eq("inactive")]; active = block[block.activity.eq("active")]
            axis.scatter(inactive.label, inactive.prediction, s=3, alpha=.10, color="#c75b63", linewidths=0)
            axis.scatter(active.label, active.prediction, s=3, alpha=.11, color="#39799b", linewidths=0)
            axis.set_title(family + (" (held out)" if regime == "shared_3family_24k" and family == "cgreGFP" else ""), fontsize=10)
            axis.set_xlabel("Experimental fitness"); axis.set_ylabel("Predicted fitness" if column == 0 else ""); axis.grid(alpha=.17)
            axis.text(.04, .96, f"Spearman(all)={report.test_spearman:.3f}\nSpearman(active)={report.test_active_spearman:.3f}\nRMSE={report.test_rmse:.3f}\nMAE={report.test_mae:.3f}",
                      transform=axis.transAxes, va="top", fontsize=7,
                      bbox={"facecolor": "white", "edgecolor": "#ccd4db", "alpha": .9, "pad": 3})
        axes[row, 0].annotate(regime.replace("shared_", "").replace("_", " "), xy=(-.27, .5), xycoords="axes fraction",
                              rotation=90, ha="center", va="center", fontsize=11, fontweight="bold")
    fig.suptitle("Shared SaProt fitness heads: test predictions")
    fig.tight_layout(); fig.savefig(OUT / "multifamily_test_predictions.png", dpi=175, bbox_inches="tight"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    family_data = {name: load_family(name) for name in FAMILIES}
    result_rows, prediction_rows = [], []
    for regime, training_families in REGIMES.items():
        train_features, train_labels = [], []
        for family in training_families:
            frame, features = family_data[family]
            indices = frame.index[frame.split.eq("train")].to_numpy()
            if len(indices) != 8000:
                raise AssertionError(f"{family}: expected 8k training variants")
            train_features.append(features[indices]); train_labels.append(frame.loc[indices, "label"].to_numpy(np.float32))
        train_x = np.concatenate(train_features); train_y = np.concatenate(train_labels)
        order = np.random.default_rng(20260716 + len(training_families)).permutation(len(train_y))
        train_x, train_y = train_x[order], train_y[order]
        head = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-3, 4, 15), cv=5, scoring="neg_root_mean_squared_error"),
        )
        head.fit(train_x, train_y)
        joblib.dump(head, OUT / f"{regime}_saprot_fitness_head.joblib")
        for test_family in FAMILIES:
            frame, features = family_data[test_family]
            row = {
                "regime": regime, "training_families": ",".join(training_families), "families_trained": len(training_families),
                "train_size_per_family": 8000, "total_train_size": len(train_y), "test_protein": test_family,
                "seen_in_training": test_family in training_families, "best_alpha": float(head[-1].alpha_),
            }
            for split in ("validation", "test"):
                subset = frame[frame.split.eq(split)]; indices = subset.index.to_numpy()
                prediction = head.predict(features[indices])
                row.update(metrics_for(subset, prediction, split))
                output = subset[["mutation", "activity", "label", "aa_sequence"]].copy()
                output["prediction"] = prediction; output["split"] = split; output["test_protein"] = test_family
                output["regime"] = regime; output["seen_in_training"] = test_family in training_families
                prediction_rows.append(output)
            result_rows.append(row)
            print(regime, test_family, row, flush=True)

    results = pd.DataFrame(result_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    results.to_csv(OUT / "remote_gfp_multifamily_training_summary.csv", index=False)
    predictions.to_csv(OUT / "all_multifamily_predictions.csv.gz", index=False, compression="gzip")

    family_specific = pd.read_csv(SOURCE / "remote_gfp_family_training_summary.csv")
    comparison = results.merge(
        family_specific[["protein", "test_spearman", "test_active_spearman", "test_rmse", "test_mae"]],
        left_on="test_protein", right_on="protein", suffixes=("", "_family_specific"),
    ).drop(columns="protein")
    comparison["delta_spearman_vs_family_specific"] = comparison.test_spearman - comparison.test_spearman_family_specific
    comparison["delta_active_spearman_vs_family_specific"] = comparison.test_active_spearman - comparison.test_active_spearman_family_specific
    comparison.to_csv(OUT / "multifamily_vs_family_specific.csv", index=False)
    plot_comparison(results, family_specific)
    plot_predictions(predictions, results)
    (OUT / "metadata.json").write_text(json.dumps({
        "embedding_model": "SaProt-650M", "head": "StandardScaler + RidgeCV", "train_size_per_family": 8000,
        "regimes": {name: list(families) for name, families in REGIMES.items()},
        "three_family_held_out_test": "cgreGFP", "fixed_test_size_per_family": 3459,
    }, indent=2) + "\n")
    print(results.to_string(index=False))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

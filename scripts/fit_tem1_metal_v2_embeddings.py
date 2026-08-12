"""Fit fair TEM1 metal v2 heads and retain predictions for detailed comparison."""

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

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training/metal_v2"


def score(y_true, y_pred):
    return {
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--target", required=True, choices=["log10Km_median", "log10Vmax_median"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(BASE / "manifest.csv.gz")
    manifest = manifest[manifest.target.eq(args.target)].copy()
    cache = np.load(args.embeddings, allow_pickle=True)
    lookup = {value: index for index, value in enumerate(cache["genotypes"].tolist())}
    features = cache["embeddings"]
    missing = set(manifest.variant_id) - set(lookup)
    if missing:
        raise KeyError(f"Embedding cache is missing {len(missing)} selected variants")

    results, predictions = [], []
    for task, frame in manifest.groupby("task", sort=True):
        validation = frame[frame.split.eq("validation")]
        test = frame[frame.split.eq("test")]
        validation_x = features[[lookup[value] for value in validation.variant_id]]
        test_x = features[[lookup[value] for value in test.variant_id]]
        for size in (1000, 2000, 4000, 8000):
            train = frame[frame.split.eq("train") & frame.train_rank.le(size)]
            train_x = features[[lookup[value] for value in train.variant_id]]
            model = make_pipeline(
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-3, 4, 15), cv=5, scoring="neg_root_mean_squared_error"),
            )
            model.fit(train_x, train.label.to_numpy(np.float32))
            validation_prediction = model.predict(validation_x)
            test_prediction = model.predict(test_x)
            validation_score = score(validation.label, validation_prediction)
            test_score = score(test.label, test_prediction)
            active = test.activity.eq("active").to_numpy()
            inactive = ~active
            active_score = score(test.label.to_numpy()[active], test_prediction[active])
            inactive_rmse = mean_squared_error(test.label.to_numpy()[inactive], test_prediction[inactive]) ** 0.5
            inactive_mae = mean_absolute_error(test.label.to_numpy()[inactive], test_prediction[inactive])
            row = {
                "dataset_version": "TEM1_metal_v2", "model": args.model, "task": task, "protein": "TEM1",
                "target": args.target, "train_size": size, "train_inactive_fraction": float(train.activity.eq("inactive").mean()),
                "n_validation": len(validation), "validation_inactive_fraction": float(validation.activity.eq("inactive").mean()),
                "n_test": len(test), "test_inactive_fraction": float(test.activity.eq("inactive").mean()),
                "spearman": test_score["spearman"], "rmse": test_score["rmse"], "mae": test_score["mae"],
                "active_spearman": active_score["spearman"], "active_rmse": active_score["rmse"], "active_mae": active_score["mae"],
                "inactive_rmse": float(inactive_rmse), "inactive_mae": float(inactive_mae),
                "validation_spearman": validation_score["spearman"], "validation_rmse": validation_score["rmse"],
                "validation_mae": validation_score["mae"], "best_alpha": float(model[-1].alpha_),
            }
            results.append(row)
            for split, subset, values in (("validation", validation, validation_prediction), ("test", test, test_prediction)):
                block = subset[["variant_id", "genotype", "ion", "activity", "label"]].copy()
                block["prediction"] = values; block["split"] = split; block["task"] = task
                block["target"] = args.target; block["model"] = args.model; block["train_size"] = size
                predictions.append(block)
            print(json.dumps(row), flush=True)

    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(output, index=False)
    result_frame.to_json(output.with_suffix(".json"), orient="records", indent=2)
    pd.concat(predictions, ignore_index=True).to_csv(output.with_name(output.stem + "_predictions.csv.gz"), index=False, compression="gzip")
    print(f"Wrote {len(result_frame)} results to {output}")


if __name__ == "__main__":
    main()

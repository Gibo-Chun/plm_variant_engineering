"""Fit all conditioned regression tasks from a model embedding cache."""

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
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(ROOT / "scripts"))
from saprot_temperature_benchmark import metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--protein", choices=["EYFP", "TEM1"])
    args = parser.parse_args()
    base = ROOT / "output/conditioned_training"
    manifest = pd.read_csv(base / "conditioned_training_manifest.csv.gz")
    if args.protein:
        manifest = manifest[manifest.protein.eq(args.protein)].copy()
    data = np.load(args.embeddings, allow_pickle=True)
    ids = data["genotypes"].tolist()
    id_to_row = {value: index for index, value in enumerate(ids)}
    features = data["embeddings"]
    rows = []
    for task, frame in manifest.groupby("task", sort=True):
        validation = frame[frame.split.eq("validation")]
        test = frame[frame.split.eq("test")]
        valid_x = features[[id_to_row[x] for x in validation.variant_id]]
        test_x = features[[id_to_row[x] for x in test.variant_id]]
        for size in (1000, 2000, 4000, 8000):
            train = frame[frame.split.eq("train") & frame.train_rank.le(size)]
            train_x = features[[id_to_row[x] for x in train.variant_id]]
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15), cv=5, scoring="neg_root_mean_squared_error"))
            model.fit(train_x, train.label.to_numpy(np.float32))
            valid_score = metrics(validation.label, model.predict(valid_x))
            test_score = metrics(test.label, model.predict(test_x))
            rows.append({"model": args.model, "task": task, "protein": frame.protein.iloc[0], "train_size": size, "n_validation": len(validation), "n_test": len(test), "spearman": test_score["spearman"], "rmse": test_score["rmse"], "mae": test_score["mae"], "validation_spearman": valid_score["spearman"], "validation_rmse": valid_score["rmse"], "validation_mae": valid_score["mae"], "best_alpha": float(model[-1].alpha_)})
            print(task, size, test_score, flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    output.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Wrote {len(rows)} results to {output}")


if __name__ == "__main__":
    main()

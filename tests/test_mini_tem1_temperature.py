from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.saprot_temperature_benchmark import metrics


REPO_ROOT = Path(__file__).resolve().parents[1]
MINI = REPO_ROOT / "data" / "mini_tem1_temperature"
MODEL_DIR = REPO_ROOT / "models" / "mini_tem1_temperature"


def test_mini_tem1_temperature_manifest_layout() -> None:
    manifest = pd.read_csv(MINI / "TEM1_temperature_manifest_mini.csv")
    assert manifest.protein.nunique() == 1
    assert manifest.protein.iloc[0] == "TEM1"
    assert manifest.task.nunique() == 18

    train_frames = []
    for _, frame in manifest.groupby("task", sort=True):
        train = frame[frame.split.eq("train")]
        validation = frame[frame.split.eq("validation")]
        test = frame[frame.split.eq("test")]
        assert len(train) == 4
        assert len(validation) >= 1
        assert len(test) >= 1
        assert train.activity.value_counts().to_dict() == {
            "active": 3,
            "inactive": 1,
        }
        train_frames.append(train)

    train = pd.concat(train_frames, ignore_index=True)
    inactive_fraction = float(train.activity.eq("inactive").mean())
    assert 0.15 <= inactive_fraction <= 0.35


def test_mini_tem1_temperature_ridge_fit() -> None:
    manifest = pd.read_csv(MINI / "TEM1_temperature_manifest_mini.csv")
    rng = np.random.default_rng(20260714)
    features = rng.normal(size=(len(manifest), 16)).astype(np.float32)
    labels = manifest.label.to_numpy(dtype=np.float32)
    scores = []

    for _, frame in manifest.groupby("task", sort=True):
        train_idx = frame.index[frame.split.eq("train")].to_numpy()
        valid_idx = frame.index[frame.split.eq("validation")].to_numpy()
        test_idx = frame.index[frame.split.eq("test")].to_numpy()
        y = labels
        model = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-3, 2, 10), cv=2),
        )
        model.fit(features[train_idx], y[train_idx])
        validation = metrics(y[valid_idx], model.predict(features[valid_idx]))
        test = metrics(y[test_idx], model.predict(features[test_idx]))
        assert set(validation) == {"n", "spearman", "rmse", "mae"}
        assert set(test) == {"n", "spearman", "rmse", "mae"}
        scores.append(test["spearman"])

    assert len(scores) == 18


def test_mini_tem1_temperature_committed_weights_predict() -> None:
    manifest = pd.read_csv(MINI / "TEM1_temperature_manifest_mini.csv")
    cache = np.load(MINI / "embeddings_saprot_650m.npz", allow_pickle=True)
    lookup = {
        genotype: index
        for index, genotype in enumerate(cache["genotypes"].tolist())
    }
    task = "TEM1_temp_35_log10Vmax_median"
    head = joblib.load(MODEL_DIR / "saprot_650m" / f"{task}.joblib")
    frame = manifest[manifest.task.eq(task)]
    test = frame[frame.split.eq("test")]
    features = cache["embeddings"][[lookup[g] for g in test.genotype]]
    prediction = head.predict(features)
    assert prediction.shape == (len(test),)
    assert np.isfinite(prediction).all()

    summary = pd.read_csv(MINI / "mini_evaluation_summary.csv")
    assert {"saprot_650m", "dplm2_650m", "esmc_600m"} <= set(summary.model)
    assert {"validation", "test"} <= set(summary.split)
    assert {"spearman", "pearson", "r2", "rmse", "mae"} <= set(summary.columns)

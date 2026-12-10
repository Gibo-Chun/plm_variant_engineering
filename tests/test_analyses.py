from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSES = REPO_ROOT / "analyses"
sys.path.insert(0, str(REPO_ROOT))


def test_validated_results_are_complete() -> None:
    report = json.loads((ANALYSES / "results" / "validation_report.json").read_text())
    assert report["status"] == "pass"
    assert report["checks"]["plot_files_verified"] >= 20
    plots = list((ANALYSES / "results" / "plots").glob("*.pdf"))
    assert len(plots) >= 20


def test_analysis_metrics_exist() -> None:
    metrics = ANALYSES / "results" / "metrics"
    expected = (
        "baselines_summary.csv",
        "holdout_substitution_novelty_summary.csv",
        "distance_bins.csv",
        "novelty_audit.csv",
        "position_coverage.csv",
        "training_size_scaling_summary.csv",
        "test_observed_vs_predicted_summary.csv",
    )
    for name in expected:
        assert (metrics / name).exists(), name
    assert (ANALYSES / "results" / "position_holdout" / "summary.csv").exists()


def test_metrics_are_undefined_for_constant_predictions() -> None:
    from analyses.scripts.common import metrics

    result = metrics([1.0, 2.0, 3.0], [0.5, 0.5, 0.5])
    assert np.isnan(result["spearman"])
    assert np.isnan(result["r2"])
    assert result["n"] == 3

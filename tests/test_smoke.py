from __future__ import annotations

import numpy as np


def test_paths_are_relative_to_repo() -> None:
    from scripts.paths import OUTPUT_ROOT, REPO_ROOT

    assert OUTPUT_ROOT.is_absolute()
    assert REPO_ROOT.name == "plm_variant_engineering"


def test_metrics_function() -> None:
    from scripts.saprot_temperature_benchmark import metrics

    y_true = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    y_pred = np.array([0.1, 0.9, 2.1, 3.2], dtype=np.float32)
    result = metrics(y_true, y_pred)
    assert result["n"] == 4
    assert result["spearman"] > 0.99
    assert result["rmse"] < 0.2
    assert result["mae"] < 0.2


def test_mutation_parsing() -> None:
    from scripts.build_conditioned_training_manifest import parse_mutations

    assert parse_mutations("A10T,G23V") == [("A", 10, "T"), ("G", 23, "V")]
    assert parse_mutations("wild-type") == []

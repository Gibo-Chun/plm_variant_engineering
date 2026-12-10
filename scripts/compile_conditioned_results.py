"""Merge the three-model head results into complete and 8k summary tables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import (
    SCRIPTS_ROOT,
    CONDITIONED_ROOT,
)
sys.path.insert(0, str(SCRIPTS_ROOT))

import pandas as pd


RESULTS = CONDITIONED_ROOT / "results"


def main():
    files = [
        RESULTS / "saprot_650m.csv",
        RESULTS / "dplm2_650m_tem1.csv",
        RESULTS / "esmc_600m_tem1.csv",
    ]
    frames = [pd.read_csv(path) for path in files]
    combined = pd.concat(frames, ignore_index=True).sort_values(
        ["task", "train_size", "model"]
    )
    combined.to_csv(RESULTS / "all_conditioned_models_all_sizes.csv", index=False)
    summary = combined[combined.train_size.eq(8000)].copy()
    summary.to_csv(RESULTS / "all_tasks_8k_comparison.csv", index=False)
    pivot = summary.pivot(
        index="task", columns="model", values=["spearman", "rmse", "mae"]
    )
    pivot.to_csv(RESULTS / "all_tasks_8k_pivot.csv")
    with (RESULTS / "all_tasks_8k_comparison.md").open("w") as handle:
        handle.write("# TEM-1 Temperature Benchmark: 8k Training Results\n\n")
        handle.write("| Task | Model | Valid n | Test n | Spearman | RMSE | MAE |\n")
        handle.write("|---|---|---:|---:|---:|---:|---:|\n")
        for row in summary.itertuples(index=False):
            handle.write(
                f"| {row.task} | {row.model} | {row.n_validation} | {row.n_test} | "
                f"{row.spearman:.4f} | {row.rmse:.4f} | {row.mae:.4f} |\n"
            )
    print({"all_rows": len(combined), "8k_rows": len(summary), "tasks": combined.task.nunique()})


if __name__ == "__main__":
    main()

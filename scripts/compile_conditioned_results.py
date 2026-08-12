"""Merge all conditioned benchmark outputs into complete and 8k summary tables."""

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

from pathlib import Path
import pandas as pd


BASE = Path("/home/admin1/github/PLM/SaProt/output/conditioned_training/results")


def main():
    files = [
        BASE / "saprot_650m.csv",
        BASE / "dplm2_650m_eyfp.csv", BASE / "esmc_600m_tem1.csv",
        BASE / "esmc_600m_eyfp.csv", BASE / "dplm2_650m_tem1.csv",
    ]
    frames = [pd.read_csv(path) for path in files]
    combined = pd.concat(frames, ignore_index=True).sort_values(["protein", "task", "train_size", "model"])
    combined.to_csv(BASE / "all_conditioned_models_all_sizes.csv", index=False)
    summary = combined[combined.train_size.eq(8000)].copy()
    summary.to_csv(BASE / "all_tasks_8k_comparison.csv", index=False)
    pivot = summary.pivot(index=["protein", "task"], columns="model", values=["spearman", "rmse", "mae"])
    pivot.to_csv(BASE / "all_tasks_8k_pivot.csv")
    with (BASE / "all_tasks_8k_comparison.md").open("w") as handle:
        handle.write("# Conditioned PLM Benchmark: 8k Training Results\n\n")
        handle.write("| Protein | Task | Model | Valid n | Test n | Spearman | RMSE | MAE |\n")
        handle.write("|---|---|---|---:|---:|---:|---:|---:|\n")
        for row in summary.itertuples(index=False):
            handle.write(f"| {row.protein} | {row.task} | {row.model} | {row.n_validation} | {row.n_test} | {row.spearman:.4f} | {row.rmse:.4f} | {row.mae:.4f} |\n")
    print({"all_rows": len(combined), "8k_rows": len(summary), "tasks": combined.task.nunique()})


if __name__ == "__main__":
    main()

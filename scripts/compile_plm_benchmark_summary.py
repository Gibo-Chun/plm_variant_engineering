"""Compile the fair SaProt, DPLM-2, and ESMC benchmark result tables."""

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

import csv
import json
from pathlib import Path


ROOT = Path(PLM_ROOT)
OUTPUT = Path(REPO_ROOT) / "output" / "plm_benchmark_summary"

TASKS = [
    ("EYFP", "fitness", "EYFP fitness", "eyfp_fitness"),
    ("EYFP", "adj_melting_temperature", "EYFP 45C adj_melting_temperature", "eyfp_adj_melting_temperature"),
    ("TEM1", "log10Km_median", "TEM1 35C log10Km_median", "tem1_log10Km_median"),
    ("TEM1", "log10Vmax_median", "TEM1 35C log10Vmax_median", "tem1_log10Vmax_median"),
    ("TEM1", "log10Cata", "TEM1 35C log10Cata", "tem1_log10Cata"),
]

MODELS = [
    ("SaProt-650M", "650M", "sequence+Foldseek 3Di", Path(REPO_ROOT) / "output" / "saprot_temperature_benchmark", "", "learning_curve"),
    ("DPLM-2-650M", "673M", "sequence+DPLM structure tokens", ROOT / "dplm" / "results" / "temperature_benchmark", "dplm2_", "learning_curve"),
    ("ESMC-600M", "600M", "sequence only", ROOT / "esm" / "results" / "temperature_benchmark", "esmc_600m_", "learning_curve"),
    ("ESMC-6B", "6B", "sequence only", ROOT / "esm" / "results" / "temperature_benchmark", "esmc_6b_", "fixed_16k"),
]


def split_fields(split):
    counts = split["activity_counts"]
    return {
        "n_train": split["train"], "n_validation": split["validation"], "n_test": split["test"],
        "train_active": counts["train"].get("active", 0), "train_inactive": counts["train"].get("inactive", 0),
        "validation_active": counts["validation"].get("active", 0), "validation_inactive": counts["validation"].get("inactive", 0),
        "test_active": counts["test"].get("active", 0), "test_inactive": counts["test"].get("inactive", 0),
    }


def main():
    rows = []
    for model, parameter_count, modality, directory, prefix, format_type in MODELS:
        for protein, target, task, stem in TASKS:
            if format_type == "learning_curve":
                data = json.loads((directory / f"{prefix}{stem}_learning_curve.json").read_text())["train_sizes"]
                reports = data.items()
            else:
                report = json.loads((directory / f"{prefix}{stem}_16k.json").read_text())
                reports = [("16000", report)]
            for train_size, report in reports:
                row = {
                    "model": model, "parameters": parameter_count, "input_modality": modality,
                    "protein": protein, "target": target, "task": task, "train_size": int(train_size),
                    **split_fields(report["split"]),
                    "spearman": report["test"]["spearman"], "rmse": report["test"]["rmse"], "mae": report["test"]["mae"],
                    "validation_spearman": report["validation"]["spearman"], "validation_rmse": report["validation"]["rmse"], "validation_mae": report["validation"]["mae"],
                    "best_ridge_alpha": report["best_alpha"],
                }
                rows.append(row)
    rows.sort(key=lambda r: (r["protein"], r["target"], r["train_size"], r["model"]))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (OUTPUT / "all_models_all_tasks_all_train_sizes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (OUTPUT / "all_models_all_tasks_all_train_sizes.md").open("w") as handle:
        handle.write("# Fair PLM Benchmark Results\n\n")
        handle.write("All rows use the fixed 80/20 active/inactive policy and shared seed/splits. ESMC-6B was evaluated only at 16,000 training variants.\n\n")
        handle.write("| Model | Params | Input | Protein | Target | Train | Valid | Test | Train A/I | Test A/I | Spearman | RMSE | MAE |\n")
        handle.write("|---|---:|---|---|---|---:|---:|---:|---|---|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['model']} | {row['parameters']} | {row['input_modality']} | {row['protein']} | {row['target']} | {row['train_size']} | {row['n_validation']} | {row['n_test']} | {row['train_active']}/{row['train_inactive']} | {row['test_active']}/{row['test_inactive']} | {row['spearman']:.4f} | {row['rmse']:.4f} | {row['mae']:.4f} |\n"
            )
    print(f"Wrote {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()

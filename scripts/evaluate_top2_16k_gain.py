"""Evaluate fixed top2 models at 8k/16k and choose size on validation only."""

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
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
OUT = BASE / "top2_16k"

sys.path.insert(0, str(ROOT / "scripts"))
from saprot_temperature_benchmark import metrics


CACHE_PATHS = {
    "SaProt-650M": OUT / "saprot_embeddings.npz",
    "DPLM-2-650M": OUT / "dplm2_embeddings.npz",
    "ESMC-600M": OUT / "esmc600_embeddings.npz",
}


def relevant_task(task):
    if task in {"EYFP_temp_45_fitness", "EYFP_45C_adj_melting_temperature"}:
        return True
    if task.startswith("TEM1_temp_"):
        return task.endswith(("log10Km_median", "log10Vmax_median"))
    if task.startswith("TEM1_metal_"):
        return task.endswith(("log10Km_median", "log10Vmax_median"))
    return False


def existing_8k_row(task, model):
    if task == "EYFP_45C_adj_melting_temperature":
        source = pd.read_csv(ROOT / "output/plm_benchmark_summary/all_models_all_tasks_all_train_sizes.csv")
        row = source[
            source.target.eq("adj_melting_temperature")
            & source.model.eq(model)
            & source.train_size.eq(8000)
        ].iloc[0]
        return {
            "task": task,
            "model": model,
            "protein": "EYFP",
            "train_size": 8000,
            "validation_spearman": row.validation_spearman,
            "validation_rmse": row.validation_rmse,
            "validation_mae": row.validation_mae,
            "test_spearman": row.spearman,
            "test_rmse": row.rmse,
            "test_mae": row.mae,
            "best_alpha": row.best_ridge_alpha,
            "evaluation_source": "standalone_fixed_8k_benchmark",
        }
    source = pd.read_csv(BASE / "results/all_conditioned_models_all_sizes.csv")
    row = source[source.task.eq(task) & source.model.eq(model) & source.train_size.eq(8000)].iloc[0]
    return {
        "task": task,
        "model": model,
        "protein": row.protein,
        "train_size": 8000,
        "validation_spearman": row.validation_spearman,
        "validation_rmse": row.validation_rmse,
        "validation_mae": row.validation_mae,
        "test_spearman": row.spearman,
        "test_rmse": row.rmse,
        "test_mae": row.mae,
        "best_alpha": row.best_alpha,
        "evaluation_source": "existing_fixed_8k_benchmark",
    }


def main():
    manifest = pd.read_csv(OUT / "conditioned_training_manifest_16k.csv.gz", low_memory=False)
    top2 = pd.read_csv(OUT / "task_top2_models.csv")
    top2 = top2[top2.task.map(relevant_task)].copy()
    caches = {}
    rows = []
    prediction_rows = []
    for record in top2.itertuples(index=False):
        if not bool(record.can_expand_to_16k):
            rows.append(existing_8k_row(record.task, record.model))
            continue
        if record.model not in caches:
            cache = np.load(CACHE_PATHS[record.model], allow_pickle=True)
            caches[record.model] = (
                cache["embeddings"],
                {value: index for index, value in enumerate(cache["genotypes"].tolist())},
            )
        features, lookup = caches[record.model]
        frame = manifest[manifest.task.eq(record.task)]
        validation = frame[frame.split.eq("validation")]
        test = frame[frame.split.eq("test")]
        valid_x = features[[lookup[value] for value in validation.variant_id]]
        test_x = features[[lookup[value] for value in test.variant_id]]
        label_std = float(frame[frame.split.eq("train")].label.std())
        baseline = existing_8k_row(record.task, record.model)
        sizes = (8000, 16000) if record.task == "EYFP_45C_adj_melting_temperature" else (16000,)
        if record.task != "EYFP_45C_adj_melting_temperature":
            rows.append(baseline)
        for size in sizes:
            train = frame[frame.split.eq("train") & frame.train_rank.le(size)]
            train_x = features[[lookup[value] for value in train.variant_id]]
            model = make_pipeline(
                StandardScaler(),
                Ridge(alpha=float(baseline["best_alpha"])),
            )
            model.fit(train_x, train.label.to_numpy(np.float32))
            valid_prediction = model.predict(valid_x)
            test_prediction = model.predict(test_x)
            valid_score = metrics(validation.label, valid_prediction)
            test_score = metrics(test.label, test_prediction)
            rows.append({
                "task": record.task,
                "model": record.model,
                "protein": record.protein,
                "train_size": size,
                "n_train": len(train),
                "n_validation": len(validation),
                "n_test": len(test),
                "validation_spearman": valid_score["spearman"],
                "validation_rmse": valid_score["rmse"],
                "validation_mae": valid_score["mae"],
                "test_spearman": test_score["spearman"],
                "test_rmse": test_score["rmse"],
                "test_mae": test_score["mae"],
                "label_std": label_std,
                "best_alpha": float(model[-1].alpha),
                "evaluation_source": "fixed_8k_alpha_refit_on_extended_manifest",
            })
            block = validation[["variant_id", "genotype", "mutation_count", "activity", "label"]].copy()
            block["prediction"] = valid_prediction
            block["task"] = record.task
            block["model"] = record.model
            block["train_size"] = size
            prediction_rows.append(block)
            print(record.task, record.model, size, valid_score, test_score, flush=True)

    results = pd.DataFrame(rows)
    decisions = []
    for (task, model), frame in results.groupby(["task", "model"], sort=True):
        eight = frame[frame.train_size.eq(8000)].iloc[0]
        sixteen = frame[frame.train_size.eq(16000)]
        if len(sixteen):
            sixteen = sixteen.iloc[0]
            use_16k = (
                sixteen.validation_spearman > eight.validation_spearman
                and sixteen.validation_rmse <= eight.validation_rmse * 1.02
            )
            chosen = sixteen if use_16k else eight
            decisions.append({
                "task": task,
                "model": model,
                "selected_train_size": int(chosen.train_size),
                "validation_spearman_gain_16k": sixteen.validation_spearman - eight.validation_spearman,
                "validation_rmse_change_16k": sixteen.validation_rmse - eight.validation_rmse,
                "validation_mae_change_16k": sixteen.validation_mae - eight.validation_mae,
                "test_spearman_gain_16k": sixteen.test_spearman - eight.test_spearman,
                "selection_rule": "16k only if validation Spearman improves and validation RMSE <= 1.02x 8k RMSE",
            })
        else:
            decisions.append({
                "task": task,
                "model": model,
                "selected_train_size": 8000,
                "validation_spearman_gain_16k": np.nan,
                "validation_rmse_change_16k": np.nan,
                "validation_mae_change_16k": np.nan,
                "test_spearman_gain_16k": np.nan,
                "selection_rule": "16k infeasible under fixed holdouts and 20% inactive policy",
            })
    decisions = pd.DataFrame(decisions)
    results.to_csv(OUT / "top2_8k_16k_results.csv", index=False)
    decisions.to_csv(OUT / "top2_selected_training_size.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        OUT / "top2_8k_16k_validation_predictions.csv.gz", index=False, compression="gzip"
    )
    summary = {
        "task_model_pairs": len(decisions),
        "pairs_with_16k_evaluation": int(decisions.validation_spearman_gain_16k.notna().sum()),
        "pairs_selecting_16k": int(decisions.selected_train_size.eq(16000).sum()),
        "mean_validation_spearman_gain_where_evaluated": float(decisions.validation_spearman_gain_16k.mean()),
        "median_validation_spearman_gain_where_evaluated": float(decisions.validation_spearman_gain_16k.median()),
    }
    (OUT / "top2_16k_gain_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    print(decisions.to_string(index=False))


if __name__ == "__main__":
    main()

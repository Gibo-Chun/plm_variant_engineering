"""Export fixed-8k TEM1 temperature data and three-model validation results."""
from __future__ import annotations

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

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
MANIFEST = BASE / "conditioned_training_manifest.csv.gz"
PREDICTIONS = BASE / "results/all_tasks_8k_validation_predictions.csv.gz"
RESULTS = BASE / "results/all_conditioned_models_all_sizes.csv"
OUT = BASE / "handoff/TEM1_temperature_8k_three_model_plotting_20260730"

TEMPERATURES = [20, 25, 30, 35, 40, 42]
TARGETS = {
    "log10Vmax_median": "log10Vmax",
    "log10Km_median": "log10Km",
    "log10Cata": "log10Cata",
}
TARGET_ORDER = ["log10Vmax", "log10Km", "log10Cata"]
MODELS = ["SaProt-650M", "DPLM-2-650M", "ESMC-600M"]
MODEL_SLUGS = {
    "SaProt-650M": "saprot_650m",
    "DPLM-2-650M": "dplm2_650m",
    "ESMC-600M": "esmc_600m",
}


def add_task_fields(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    extracted = frame.task.str.extract(r"^TEM1_temp_(20|25|30|35|40|42)_(log10Vmax_median|log10Km_median|log10Cata)$")
    if extracted.isna().any().any():
        bad = frame.loc[extracted.isna().any(axis=1), "task"].drop_duplicates().tolist()
        raise ValueError(f"Unrecognized TEM1 temperature tasks: {bad}")
    frame["temperature_C"] = extracted[0].astype(int)
    frame["source_target"] = extracted[1]
    frame["target"] = frame.source_target.map(TARGETS)
    return frame


def metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[valid], y_pred[valid]
    if len(y_true) < 2:
        return {key: np.nan for key in ("spearman", "pearson", "r2", "rmse", "mae")}
    spearman = pd.Series(y_true).corr(pd.Series(y_pred), method="spearman")
    pearson = pd.Series(y_true).corr(pd.Series(y_pred), method="pearson")
    residual = y_true - y_pred
    sst = np.square(y_true - y_true.mean()).sum()
    return {
        "spearman": float(spearman),
        "pearson": float(pearson),
        "r2": float(1.0 - np.square(residual).sum() / sst) if sst > 0 else np.nan,
        "rmse": float(np.sqrt(np.square(residual).mean())),
        "mae": float(np.abs(residual).mean()),
    }


def summarize_split(frame: pd.DataFrame, value_column: str, split: str) -> pd.DataFrame:
    rows = []
    for task, block in frame.groupby("task", sort=False):
        values = pd.to_numeric(block[value_column], errors="coerce")
        rows.append({
            "task": task,
            "temperature_C": int(block.temperature_C.iloc[0]),
            "target": block.target.iloc[0],
            "source_target": block.source_target.iloc[0],
            "split": split,
            "rows": len(block),
            "unique_variants": block.variant_id.nunique(),
            "active_rows": int(block.activity.astype(str).eq("active").sum()),
            "inactive_rows": int(block.activity.astype(str).eq("inactive").sum()),
            "inactive_fraction": float(block.activity.astype(str).eq("inactive").mean()),
            "value_min": values.min(),
            "value_q05": values.quantile(0.05),
            "value_median": values.median(),
            "value_q95": values.quantile(0.95),
            "value_max": values.max(),
        })
    return pd.DataFrame(rows).sort_values(["temperature_C", "target"])


def write_csv(frame: pd.DataFrame, filename: str, description: str, source: str, index_rows: list[dict[str, object]]) -> None:
    path = OUT / filename
    frame.to_csv(path, index=False)
    index_rows.append({
        "filename": filename,
        "absolute_path": str(path),
        "rows": len(frame),
        "columns": len(frame.columns),
        "description_zh": description,
        "source": source,
    })


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    file_index: list[dict[str, object]] = []

    manifest_columns = [
        "protein", "condition_type", "condition_value", "genotype", "mutation_count",
        "target", "label", "activity", "variant_id", "aa_sequence", "split",
        "train_rank", "task", "group", "mutations", "BC_n", "Sample",
    ]
    manifest = pd.read_csv(MANIFEST, usecols=manifest_columns, low_memory=False)
    manifest = manifest[
        manifest.protein.eq("TEM1")
        & manifest.task.astype(str).str.startswith("TEM1_temp_")
    ].copy()
    manifest = add_task_fields(manifest)
    manifest = manifest[
        manifest.temperature_C.isin(TEMPERATURES)
        & manifest.source_target.isin(TARGETS)
    ].copy()
    genotype_text = manifest.genotype.astype(str).str.strip()
    inferred_mutation_count = np.where(
        genotype_text.str.lower().isin(["wt", "wild-type", "wild_type", "wildtype"]),
        0,
        genotype_text.str.count(",") + 1,
    )
    manifest["mutation_count"] = (
        pd.to_numeric(manifest.mutation_count, errors="coerce")
        .fillna(pd.Series(inferred_mutation_count, index=manifest.index))
        .astype(int)
    )

    training = manifest[
        manifest.split.eq("train")
        & pd.to_numeric(manifest.train_rank, errors="coerce").le(8000)
    ].copy()
    training_counts = training.groupby("task").size()
    if len(training_counts) != 18 or not training_counts.eq(8000).all():
        raise RuntimeError(f"Expected exactly 8,000 training rows for 18 tasks, observed {training_counts.to_dict()}")
    training = training.rename(columns={"label": "experimental_value"})
    training["train_rank"] = pd.to_numeric(training.train_rank, errors="raise").astype(int)
    training["training_size"] = 8000
    training["value_role"] = "experimental_training_target"
    training = training.sort_values(["temperature_C", "target", "train_rank"])
    training_columns = [
        "task", "temperature_C", "target", "source_target", "training_size",
        "train_rank", "variant_id", "genotype", "mutation_count", "activity",
        "experimental_value", "value_role", "Sample", "group", "BC_n", "aa_sequence",
    ]
    training = training[training_columns]
    write_csv(
        training,
        "TEM1_temperature_training_8k_all_tasks_long.csv",
        "18 个温度×目标任务的固定 8k 训练集长表；experimental_value 为实验训练标签，不是模型拟合值。",
        str(MANIFEST),
        file_index,
    )
    for (temperature, target), block in training.groupby(["temperature_C", "target"], sort=False):
        write_csv(
            block,
            f"TEM1_temperature_training_8k_{temperature}C_{target}.csv",
            f"TEM1 {temperature}C {target} 固定训练集，严格 8,000 行。",
            str(MANIFEST),
            file_index,
        )

    validation_meta = manifest[manifest.split.eq("validation")].copy()
    validation_meta = validation_meta.rename(columns={"label": "manifest_experimental_value"})
    validation_meta = validation_meta[[
        "task", "variant_id", "mutation_count", "aa_sequence", "Sample", "group", "BC_n",
        "manifest_experimental_value",
    ]].drop_duplicates(["task", "variant_id"])

    predictions = pd.read_csv(PREDICTIONS, low_memory=False)
    predictions = predictions[
        predictions.protein.eq("TEM1")
        & predictions.task.astype(str).str.startswith("TEM1_temp_")
        & predictions.train_size.eq(8000)
        & predictions.model.isin(MODELS)
    ].copy()
    predictions = add_task_fields(predictions)
    prediction_counts = predictions.groupby(["model", "task"]).size()
    if len(prediction_counts) != 54 or not prediction_counts.eq(4861).all():
        raise RuntimeError("Expected 4,861 validation predictions for every one of 54 model-task pairs")
    consistency = predictions.groupby(["task", "variant_id"]).agg(
        label_values=("label", "nunique"), genotype_values=("genotype", "nunique"),
        activity_values=("activity", "nunique"), model_count=("model", "nunique"),
    )
    if not (
        consistency.label_values.eq(1).all()
        and consistency.genotype_values.eq(1).all()
        and consistency.activity_values.eq(1).all()
        and consistency.model_count.eq(3).all()
    ):
        raise RuntimeError("Validation labels/genotypes/splits are not identical across the three models")

    base = predictions[[
        "task", "temperature_C", "target", "source_target", "variant_id", "genotype", "activity", "label",
    ]].drop_duplicates(["task", "variant_id"]).rename(columns={"label": "experimental_value"})
    prediction_wide = predictions.pivot(
        index=["task", "variant_id"], columns="model", values="prediction"
    ).reset_index().rename(columns={model: f"predicted_{MODEL_SLUGS[model]}" for model in MODELS})
    validation = base.merge(prediction_wide, on=["task", "variant_id"], validate="one_to_one")
    validation = validation.merge(validation_meta, on=["task", "variant_id"], how="left", validate="one_to_one")
    label_delta = np.abs(validation.experimental_value - validation.manifest_experimental_value)
    if label_delta.max() > 1e-10 or validation.manifest_experimental_value.isna().any():
        raise RuntimeError("Validation labels do not match the fixed-split manifest")
    validation["training_size"] = 8000
    validation["split"] = "validation"
    validation = validation.sort_values(["temperature_C", "target", "variant_id"])
    validation_columns = [
        "task", "temperature_C", "target", "source_target", "training_size", "split",
        "variant_id", "genotype", "mutation_count", "activity", "experimental_value",
        "predicted_saprot_650m", "predicted_dplm2_650m", "predicted_esmc_600m",
        "Sample", "group", "BC_n", "aa_sequence",
    ]
    validation = validation[validation_columns]
    write_csv(
        validation,
        "TEM1_temperature_validation_predictions_three_models_all_tasks.csv",
        "固定验证集逐样本实验值及 SaProt-650M、DPLM-2-650M、ESMC-600M 的 8k 模型预测。",
        str(PREDICTIONS),
        file_index,
    )
    for (temperature, target), block in validation.groupby(["temperature_C", "target"], sort=False):
        write_csv(
            block,
            f"TEM1_temperature_validation_predictions_{temperature}C_{target}.csv",
            f"TEM1 {temperature}C {target} 固定验证集及三模型预测，4,861 行。",
            str(PREDICTIONS),
            file_index,
        )

    metric_rows = []
    for (model, task), block in predictions.groupby(["model", "task"], sort=False):
        overall = metric_values(block.label.to_numpy(), block.prediction.to_numpy())
        active = block[block.activity.astype(str).eq("active")]
        active_values = metric_values(active.label.to_numpy(), active.prediction.to_numpy())
        metric_rows.append({
            "model": model,
            "model_slug": MODEL_SLUGS[model],
            "task": task,
            "temperature_C": int(block.temperature_C.iloc[0]),
            "target": block.target.iloc[0],
            "source_target": block.source_target.iloc[0],
            "training_size": 8000,
            "n_validation": len(block),
            "inactive_fraction": float(block.activity.astype(str).eq("inactive").mean()),
            "spearman_correlation": overall["spearman"],
            "pearson_correlation": overall["pearson"],
            "coefficient_of_determination_r2": overall["r2"],
            "rmse": overall["rmse"],
            "mae": overall["mae"],
            "active_n": len(active),
            "active_spearman_correlation": active_values["spearman"],
            "active_pearson_correlation": active_values["pearson"],
            "active_coefficient_of_determination_r2": active_values["r2"],
            "active_rmse": active_values["rmse"],
            "active_mae": active_values["mae"],
        })
    metrics = pd.DataFrame(metric_rows)
    previous = pd.read_csv(RESULTS)
    previous = previous[
        previous.protein.eq("TEM1")
        & previous.task.astype(str).str.startswith("TEM1_temp_")
        & previous.train_size.eq(8000)
        & previous.model.isin(MODELS)
    ][["model", "task", "best_alpha", "validation_spearman", "validation_rmse", "validation_mae"]]
    metrics = metrics.merge(previous, on=["model", "task"], how="left", validate="one_to_one")
    metrics["spearman_recalculation_delta"] = metrics.spearman_correlation - metrics.validation_spearman
    metrics["rmse_recalculation_delta"] = metrics.rmse - metrics.validation_rmse
    metrics["mae_recalculation_delta"] = metrics.mae - metrics.validation_mae
    # Exported DPLM predictions are rounded, producing at most ~4e-5 drift
    # from metrics computed before CSV serialization.
    if metrics[["spearman_recalculation_delta", "rmse_recalculation_delta", "mae_recalculation_delta"]].abs().max().max() > 5e-5:
        raise RuntimeError("Recomputed validation metrics disagree with the recorded 8k results")
    metrics["target_order"] = metrics.target.map({value: index for index, value in enumerate(TARGET_ORDER)})
    metrics["model_order"] = metrics.model.map({value: index for index, value in enumerate(MODELS)})
    metrics = metrics.sort_values(["temperature_C", "target_order", "model_order"]).drop(columns=["target_order", "model_order"])
    write_csv(
        metrics,
        "TEM1_temperature_8k_validation_metrics_long.csv",
        "三模型×六温度×三目标的验证指标长表；包含总体及 active-only 指标。",
        f"{PREDICTIONS}; {RESULTS}",
        file_index,
    )
    metric_names = [
        "spearman_correlation", "pearson_correlation", "coefficient_of_determination_r2",
        "rmse", "mae", "active_spearman_correlation", "active_pearson_correlation",
        "active_coefficient_of_determination_r2", "active_rmse", "active_mae",
    ]
    wide_parts = []
    for model in MODELS:
        block = metrics[metrics.model.eq(model)][["temperature_C", "target", *metric_names]].copy()
        block = block.rename(columns={name: f"{MODEL_SLUGS[model]}_{name}" for name in metric_names})
        wide_parts.append(block)
    metrics_wide = wide_parts[0]
    for block in wide_parts[1:]:
        metrics_wide = metrics_wide.merge(block, on=["temperature_C", "target"], validate="one_to_one")
    metrics_wide["target_order"] = metrics_wide.target.map({value: index for index, value in enumerate(TARGET_ORDER)})
    metrics_wide = metrics_wide.sort_values(["temperature_C", "target_order"]).drop(columns="target_order")
    write_csv(
        metrics_wide,
        "TEM1_temperature_8k_validation_metrics_wide.csv",
        "绘图友好的宽表：每行一个温度×目标，三模型 Spearman、Pearson、R2、RMSE、MAE 并列。",
        f"{PREDICTIONS}; {RESULTS}",
        file_index,
    )

    training_summary = summarize_split(training, "experimental_value", "train_8k")
    validation_summary = summarize_split(validation, "experimental_value", "validation")
    split_summary = pd.concat([training_summary, validation_summary], ignore_index=True)
    write_csv(
        split_summary,
        "TEM1_temperature_split_distribution_summary.csv",
        "每个任务训练/验证样本量、失活比例及实验值分布摘要。",
        str(MANIFEST),
        file_index,
    )
    audit = metrics.groupby(["task", "temperature_C", "target"]).agg(
        models=("model", "nunique"),
        validation_rows_per_model=("n_validation", "min"),
        inactive_fraction=("inactive_fraction", "first"),
        max_abs_spearman_recalculation_delta=("spearman_recalculation_delta", lambda values: float(np.abs(values).max())),
        max_abs_rmse_recalculation_delta=("rmse_recalculation_delta", lambda values: float(np.abs(values).max())),
        max_abs_mae_recalculation_delta=("mae_recalculation_delta", lambda values: float(np.abs(values).max())),
    ).reset_index()
    audit["training_rows"] = 8000
    audit["same_validation_variants_across_models"] = True
    audit["same_validation_labels_across_models"] = True
    write_csv(
        audit,
        "TEM1_temperature_handoff_integrity_audit.csv",
        "18 个任务的训练/验证规模、三模型公平拆分和指标复算一致性审计。",
        f"{MANIFEST}; {PREDICTIONS}; {RESULTS}",
        file_index,
    )

    index_path = OUT / "FILE_INDEX.csv"
    file_index.append({
        "filename": index_path.name,
        "absolute_path": str(index_path),
        "rows": len(file_index) + 1,
        "columns": 6,
        "description_zh": "交接目录内全部 CSV 的绝对路径、行列数、用途和来源索引。",
        "source": "generated by export_tem1_temperature_plotting_handoff.py",
    })
    file_index_frame = pd.DataFrame(file_index)
    file_index_frame.to_csv(index_path, index=False)
    readme = f"""# TEM1 温度 8k 三模型绘图数据交接

绝对路径：`{OUT}`

## 数据范围

- 温度：20、25、30、35、40、42 C。
- 目标：`log10Vmax`、`log10Km`、`log10Cata`。
- 模型：SaProt-650M、DPLM-2-650M、ESMC-600M。
- 每个温度×目标训练集严格 8,000 条；固定验证集每个任务 4,861 条。
- 三模型使用完全相同的训练选择、验证变体和实验标签。

## 关键文件

- `TEM1_temperature_8k_validation_metrics_wide.csv`：主绘图指标宽表。
- `TEM1_temperature_8k_validation_metrics_long.csv`：三模型指标长表。
- `TEM1_temperature_training_8k_all_tasks_long.csv`：18 个 8k 训练任务合并长表。
- `TEM1_temperature_validation_predictions_three_models_all_tasks.csv`：验证实验值和三模型逐样本预测。
- `TEM1_temperature_split_distribution_summary.csv`：训练/验证分布与失活比例。
- `TEM1_temperature_handoff_integrity_audit.csv`：公平拆分与指标复算审计。
- `FILE_INDEX.csv`：所有 CSV 的绝对路径、行列数和说明。

## 字段解释

- 训练表的 `experimental_value` 是用于训练的实验标签，不是模型对训练集的拟合预测。
- 验证表的 `experimental_value` 是实验值；`predicted_saprot_650m`、`predicted_dplm2_650m`、`predicted_esmc_600m` 是相应模型预测。
- `coefficient_of_determination_r2 = 1 - SSE/SST`，可能为负值；负值表示预测误差大于直接使用验证集均值。
- 总体指标包含固定约 20% 的失活样本；`active_*` 指标仅使用活性验证样本，便于判断相关性是否被失活簇放大。
- `log10Km` 越低代表 Km 越小，但指标表评价的是数值预测准确性，不改变相关方向。

## 来源

- 固定拆分：`{MANIFEST}`
- 逐样本验证预测：`{PREDICTIONS}`
- 原始 8k 结果：`{RESULTS}`
"""
    (OUT / "README_zh.md").write_text(readme, encoding="utf-8")
    print({
        "output": str(OUT),
        "csv_files": len(file_index_frame),
        "training_rows": len(training),
        "validation_rows": len(validation),
        "metric_rows": len(metrics),
        "tasks": training.task.nunique(),
    })


if __name__ == "__main__":
    main()

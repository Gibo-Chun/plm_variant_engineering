"""Export one explicit, WT-referenced candidate CSV per design objective."""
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


import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mutation_validation import assert_standard_substitution_rows, filter_standard_substitution_rows


ROOT = Path(REPO_ROOT)
PLM = ROOT.parent
BASE = ROOT / "output/conditioned_training"
CANDIDATES = BASE / "candidates"
STEERING = BASE / "steering"
TOP2 = BASE / "top2_16k"
AUDIT = BASE / "report/by_type/data"
OUT = CANDIDATES / "by_task"


OBJECTIVES = {
    "EYFP_all_pH_high": {
        "filename": "EYFP_all_pH_high_candidates.csv",
        "description": "EYFP 在 pH 4.5、5、6、7、8、9、9.5 下均具有高 fitness",
        "tasks": [f"EYFP_pH_{value}_fitness" for value in ("4.5", "5", "6", "7", "8", "9", "9.5")],
        "source": "ph",
    },
    "EYFP_strong_acid_high": {
        "filename": "EYFP_strong_acid_high_candidates.csv",
        "description": "EYFP 在 pH 4.5、5、6 酸性条件下具有高 fitness",
        "tasks": [f"EYFP_pH_{value}_fitness" for value in ("4.5", "5", "6")],
        "source": "ph",
    },
    "EYFP_45C_high_fitness_high_Tm": {
        "filename": "EYFP_45C_high_fitness_high_Tm_candidates.csv",
        "description": "EYFP 在 45°C 下同时具有高 fitness 和高熔解温度",
        "tasks": ["EYFP_temp_45_fitness", "EYFP_45C_adj_melting_temperature"],
        "source": "steering",
    },
    "TEM1_all_temperature_high_Vmax": {
        "filename": "TEM1_all_temperature_high_Vmax_candidates.csv",
        "description": "TEM1 在 20、25、30、35、40、42°C 下均具有高 Vmax",
        "tasks": [f"TEM1_temp_{temperature}_log10Vmax_median" for temperature in (20, 25, 30, 35, 40, 42)],
        "source": "steering",
    },
}
for temperature in (20, 25, 30, 35, 40, 42):
    OBJECTIVES[f"TEM1_{temperature}C_high_Vmax_low_Km"] = {
        "filename": f"TEM1_{temperature}C_high_Vmax_low_Km_candidates.csv",
        "description": f"TEM1 在 {temperature}°C 下具有高 Vmax 和低 Km",
        "tasks": [
            f"TEM1_temp_{temperature}_log10Vmax_median",
            f"TEM1_temp_{temperature}_log10Km_median",
        ],
        "source": "steering",
    }
for ion in ("Fe", "Ni"):
    OBJECTIVES[f"TEM1_{ion}_activation"] = {
        "filename": f"TEM1_{ion}_activation_candidates.csv",
        "description": f"TEM1 {ion} 离子激活：加离子 Vmax 提高且 Noion Vmax 降低",
        "tasks": [
            f"TEM1_metal_{ion}_log10Vmax_median",
            "TEM1_metal_Noion_log10Vmax_median",
            f"TEM1_metal_{ion}_log10Km_median",
        ],
        "source": "steering",
    }
    OBJECTIVES[f"TEM1_{ion}_inhibition"] = {
        "filename": f"TEM1_{ion}_inhibition_candidates.csv",
        "description": f"TEM1 {ion} 离子抑制：Noion Vmax 较高且加离子后 Vmax 降低",
        "tasks": [
            f"TEM1_metal_{ion}_log10Vmax_median",
            "TEM1_metal_Noion_log10Vmax_median",
            f"TEM1_metal_{ion}_log10Km_median",
        ],
        "source": "steering",
    }


MODEL_SLUG = {
    "SaProt-650M": "saprot_650m",
    "DPLM-2-650M": "dplm2_650m",
    "ESMC-600M": "esmc_600m",
}


COMMON_MEANINGS = {
    "protein": "蛋白名称。",
    "objective": "候选设计目标的稳定标识。",
    "objective_description_zh": "候选设计目标的中文说明。",
    "variant_id": "由蛋白名称和完整氨基酸序列生成的唯一 ID。",
    "variant": "相对野生型的突变列表，例如 N50S,Q88R。",
    "mutation_count": "该变体包含的氨基酸替换数量。",
    "aa_sequence": "候选变体的完整氨基酸序列。",
    "selection_tier": "原候选筛选层级；strict 为严格层，directional 为方向性层，exploratory_extended_domain 为扩展域探索层。",
    "strict_pass": "是否通过原目标的严格幅度与适用域条件。",
    "recommendation_status": "结合目标条件与突变数可靠性后的推荐等级。",
    "mutation_reliability_status": "根据对应组成任务的逐突变数验证 Spearman 给出的可靠性状态。",
    "minimum_component_task_spearman": "该候选突变数在所有目标组成任务及其 top2 模型中的最低验证 Spearman。",
    "novel_single_substitution_count": "组合中没有对应实验单点记录的替换数量。",
    "generation_method": "候选生成或筛选方法。",
    "prediction_source": "本 CSV 预测值所用模型、训练规模和数据版本说明。",
    "source_score": "原筛选流程用于排序的最低标准化裕量或跨模型最低裕量；不同来源之间不宜直接比较绝对值。",
    "concentration": "金属离子任务浓度；TEM1_metal_v2 按用户确认解释为 1 mM。",
}


def model_slug(model):
    return MODEL_SLUG[model]


def task_prefix(task):
    match = re.fullmatch(r"EYFP_pH_(.+)_fitness", task)
    if match:
        return f"pH_{match.group(1).replace('.', '_')}_fitness"
    match = re.fullmatch(r"EYFP_temp_(\d+)_fitness", task)
    if match:
        return f"{match.group(1)}C_fitness"
    if task == "EYFP_45C_adj_melting_temperature":
        return "45C_adj_melting_temperature"
    match = re.fullmatch(r"TEM1_temp_(\d+)_(log10Vmax_median|log10Km_median|log10Cata)", task)
    if match:
        target = {"log10Vmax_median": "log10Vmax", "log10Km_median": "log10Km", "log10Cata": "log10Cata"}[match.group(2)]
        return f"{match.group(1)}C_{target}"
    match = re.fullmatch(r"TEM1_metal_(Fe|Ni|Noion)_(log10Vmax_median|log10Km_median)", task)
    if match:
        target = "log10Vmax" if "Vmax" in match.group(2) else "log10Km"
        return f"{match.group(1)}_{target}"
    raise ValueError(f"Unsupported task: {task}")


def target_meaning(task):
    prefix = task_prefix(task)
    if "fitness" in prefix:
        return "归一化 fitness"
    if "melting_temperature" in prefix:
        return "调整后的熔解温度（°C）"
    if "log10Vmax" in prefix:
        return "log10Vmax_median"
    if "log10Km" in prefix:
        return "log10Km_median；Km 越低越好"
    return "log10Cata"


def load_candidate_frames():
    ph = pd.read_csv(AUDIT / "EYFP_pH_candidate_mutation_audit.csv", low_memory=False)
    eyfp_temperature = pd.read_csv(AUDIT / "EYFP_temperature_top2_candidate_mutation_audit.csv", low_memory=False)
    tem1_temperature = pd.read_csv(AUDIT / "TEM1_temperature_top2_candidate_mutation_audit.csv", low_memory=False)
    tem1_metal = pd.read_csv(AUDIT / "TEM1_metal_top2_candidate_mutation_audit.csv", low_memory=False)
    steering = pd.concat([eyfp_temperature, tem1_temperature, tem1_metal], ignore_index=True, sort=False)
    return ph, steering


def selected_result_lookup():
    decisions = pd.read_csv(TOP2 / "top2_selected_training_size.csv")
    results = pd.read_csv(TOP2 / "top2_8k_16k_results.csv")
    selected = decisions.merge(
        results,
        left_on=["task", "model", "selected_train_size"],
        right_on=["task", "model", "train_size"],
        how="left",
        validate="one_to_one",
    )
    return decisions, selected.set_index(["task", "model"])


def npz_lookup(paths, required_ids=None):
    values = {}
    for path in paths:
        cache = np.load(path, allow_pickle=True)
        for variant_id, embedding in zip(cache["genotypes"].tolist(), cache["embeddings"]):
            if required_ids is None or variant_id in required_ids:
                values.setdefault(variant_id, embedding)
    return values


def refit_ph_top2_predictions(ph, decisions, selected_results):
    candidate_ids = set(ph.variant_id)
    unique = pd.read_csv(CANDIDATES / "multimodel_high_activity_unique_variants.csv.gz")
    wt_id = unique.loc[unique.protein.eq("EYFP") & unique.is_wt, "variant_id"].iloc[0]
    required_ids = candidate_ids | {wt_id}
    candidate_features = {
        "SaProt-650M": npz_lookup(
            [CANDIDATES / "multimodel_candidates_saprot_embeddings.npz"], required_ids
        ),
        "DPLM-2-650M": npz_lookup(
            [
                CANDIDATES / "multimodel_candidates_dplm2_eyfp_embeddings.npz",
                CANDIDATES / "multimodel_candidates_dplm2_eyfp_incremental_embeddings.npz",
            ],
            required_ids,
        ),
    }
    for model, lookup in candidate_features.items():
        missing = required_ids - set(lookup)
        if missing:
            raise RuntimeError(f"{model} pH candidate cache is missing {len(missing)} variants")

    manifest = pd.read_csv(TOP2 / "conditioned_training_manifest_16k.csv.gz", low_memory=False)
    training_cache_paths = {
        "SaProt-650M": TOP2 / "saprot_embeddings.npz",
        "DPLM-2-650M": TOP2 / "dplm2_embeddings.npz",
    }
    training_caches = {}
    ordered_ids = sorted(candidate_ids)
    rows = []
    tasks = sorted({task for spec in OBJECTIVES.values() if spec["source"] == "ph" for task in spec["tasks"]})
    top2 = decisions[decisions.task.isin(tasks)]
    for record in top2.itertuples(index=False):
        if record.model not in candidate_features:
            raise RuntimeError(f"Unexpected pH top2 model: {record.model}")
        if record.model not in training_caches:
            cache = np.load(training_cache_paths[record.model], allow_pickle=True)
            training_caches[record.model] = (
                cache["embeddings"],
                {value: index for index, value in enumerate(cache["genotypes"].tolist())},
            )
        features, lookup = training_caches[record.model]
        frame = manifest[manifest.task.eq(record.task)]
        size = int(record.selected_train_size)
        train = frame[frame.split.eq("train") & frame.train_rank.le(size)]
        missing = set(train.variant_id) - set(lookup)
        if missing:
            raise RuntimeError(f"{record.task}/{record.model} training cache missing {len(missing)} variants")
        train_x = features[[lookup[value] for value in train.variant_id]]
        result = selected_results.loc[(record.task, record.model)]
        head = make_pipeline(StandardScaler(), Ridge(alpha=float(result.best_alpha)))
        head.fit(train_x, train.label.to_numpy(np.float32))
        candidate_lookup = candidate_features[record.model]
        ids_with_wt = ordered_ids + [wt_id]
        x = np.stack([candidate_lookup[value] for value in ids_with_wt])
        prediction = head.predict(x)
        wt_prediction = float(prediction[-1])
        for variant_id, value in zip(ordered_ids, prediction[:-1]):
            rows.append({
                "variant_id": variant_id,
                "protein": "EYFP",
                "task": record.task,
                "model": record.model,
                "train_size": size,
                "prediction": float(value),
                "wt_prediction": wt_prediction,
                "margin_vs_wt": float(value - wt_prediction),
                "validation_rmse": float(result.validation_rmse),
                "generation_stage": "current_top2_16k_ph_reprediction",
            })
    output = pd.DataFrame(rows)
    output.to_csv(OUT / "EYFP_pH_current_top2_candidate_predictions.csv.gz", index=False, compression="gzip")
    return output


def experimental_baselines():
    result = {}
    for value in ("4.5", "5", "6", "7", "8", "9", "9.5"):
        result[f"EYFP_pH_{value}_fitness"] = (1.0, 0.0)
    result["EYFP_temp_45_fitness"] = (0.0, -2.0)
    eyfp = pd.read_csv(PLM / "test_data/conditioned_plm_benchmarks_v1/EYFP_temperature_fitness_long.csv")
    result["EYFP_45C_adj_melting_temperature"] = (
        float(eyfp.loc[eyfp.genotype.eq("wild-type"), "adj_melting_temperature"].median()),
        np.nan,
    )
    temperature = pd.read_csv(PLM / "test_data/temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv")
    for temperature_value, frame in temperature.groupby("Temperature"):
        inactive = frame[frame.Sample.eq("Inactive")]
        result[f"TEM1_temp_{int(temperature_value)}_log10Vmax_median"] = (
            float(frame.Vmax_WT.median()), float(inactive.log10Vmax_median.median())
        )
        result[f"TEM1_temp_{int(temperature_value)}_log10Km_median"] = (
            float(frame.Km_WT.median()), float(inactive.log10Km_median.median())
        )
        result[f"TEM1_temp_{int(temperature_value)}_log10Cata"] = (
            float(frame.log10Cata_WT.median()), float(inactive.log10Cata.median())
        )
    metal = pd.read_csv(PLM / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv")
    for ion, frame in metal.groupby("Ion"):
        inactive = frame[frame.Sample.eq("Inactive")]
        result[f"TEM1_metal_{ion}_log10Vmax_median"] = (
            float(frame.Vmax_WT.median()), float(inactive.log10Vmax_median.median())
        )
        result[f"TEM1_metal_{ion}_log10Km_median"] = (
            float(frame.Km_WT.median()), float(inactive.log10Km_median.median())
        )
    return result


def standard_candidate_frame(frame, objective, description, prediction_source):
    block = frame[frame.objective.eq(objective)].copy()
    block, audit = filter_standard_substitution_rows(block, "variant", objective)
    if not audit.empty:
        audit_path = OUT / "filtered_invalid_or_stop_candidate_rows.csv"
        prior = pd.read_csv(audit_path) if audit_path.exists() else pd.DataFrame()
        pd.concat([prior, audit], ignore_index=True).drop_duplicates().to_csv(audit_path, index=False)
    if block.empty:
        raise RuntimeError(f"No candidates for {objective}")
    result = pd.DataFrame(index=block.index)
    for column in ("protein", "objective", "variant_id", "variant", "mutation_count", "aa_sequence"):
        result[column] = block[column]
    result["objective_description_zh"] = description
    if "selection_tier" in block:
        result["selection_tier"] = block.selection_tier
        result["strict_pass"] = block.strict_pass
        result["recommendation_status"] = block.get("recommendation_status", block.selection_tier)
        result["source_score"] = block.minimum_standardized_margin
    else:
        result["selection_tier"] = "legacy_three_model_consensus_pool"
        result["strict_pass"] = block.passes_three_model_consensus
        result["recommendation_status"] = np.where(
            block.mutation_reliability_status.str.startswith("within_"),
            "current_top2_repredicted_within_mutation_reliability",
            "not_recommended_by_mutation_reliability",
        )
        result["source_score"] = block.minimum_crossmodel_vmax_or_activity_margin
    result["mutation_reliability_status"] = block.mutation_reliability_status
    result["minimum_component_task_spearman"] = block.minimum_component_task_spearman
    result["novel_single_substitution_count"] = block.get("novel_single_substitution_count", np.nan)
    result["generation_method"] = block.get("generation_method", block.get("evidence", "unknown"))
    result["prediction_source"] = prediction_source
    result["concentration"] = "1 mM" if objective.startswith(("TEM1_Fe_", "TEM1_Ni_")) else ""
    return result.reset_index(drop=True)


def add_task_predictions(output, prediction_rows, task, models, baselines, meanings):
    prefix = task_prefix(task)
    label_meaning = target_meaning(task)
    task_predictions = prediction_rows[prediction_rows.task.eq(task)].copy()
    expected_ids = set(output.variant_id)
    if set(task_predictions.variant_id) != expected_ids:
        missing = expected_ids - set(task_predictions.variant_id)
        raise RuntimeError(f"{task}: prediction rows missing {len(missing)} objective candidates")
    prediction_columns = []
    wt_columns = []
    margin_columns = []
    for model in models:
        slug = model_slug(model)
        block = task_predictions[task_predictions.model.eq(model)].set_index("variant_id")
        if set(block.index) != expected_ids or block.index.duplicated().any():
            raise RuntimeError(f"{task}/{model}: expected one prediction per candidate")
        pred_column = f"predicted_{prefix}_{slug}"
        wt_column = f"predicted_WT_{prefix}_{slug}"
        margin_column = f"margin_{prefix}_vs_WT_{slug}"
        train_column = f"train_size_{prefix}_{slug}"
        rmse_column = f"validation_RMSE_{prefix}_{slug}"
        keyed = output.variant_id.map(block.prediction)
        output[pred_column] = keyed
        output[wt_column] = output.variant_id.map(block.wt_prediction)
        output[margin_column] = output.variant_id.map(block.margin_vs_wt)
        output[train_column] = output.variant_id.map(block.train_size).astype(int)
        output[rmse_column] = output.variant_id.map(block.validation_rmse)
        prediction_columns.append(pred_column)
        wt_columns.append(wt_column)
        margin_columns.append(margin_column)
        meanings[pred_column] = f"{model} 对该变体 {label_meaning} 的预测值。"
        meanings[wt_column] = f"同一 {model} 回归头对野生型 {label_meaning} 的预测值；必须与变体预测使用同一模型头比较。"
        meanings[margin_column] = f"{model} 的变体预测减去模型预测 WT；对 Vmax/fitness/Tm 正值更好，对 Km 负值更好。"
        meanings[train_column] = f"生成该 {model} 预测值时回归头使用的训练样本数。"
        meanings[rmse_column] = f"该 {model} 回归头在固定验证集上的 RMSE，用于衡量预测误差尺度。"
    for name, columns, text in (
        ("predicted", prediction_columns, f"两个 top2 模型对变体 {label_meaning} 预测"),
        ("predicted_WT", wt_columns, f"两个 top2 模型对 WT {label_meaning} 预测"),
        ("margin", margin_columns, "变体预测相对同模型 WT 的裕量"),
    ):
        for statistic in ("min", "mean", "max"):
            column = f"{name}_{prefix}_top2_{statistic}"
            values = output[columns]
            output[column] = getattr(values, statistic)(axis=1)
            meanings[column] = f"{text}的 top2 {statistic} 汇总。"
    wt_value, inactive_value = baselines[task]
    wt_experimental = f"experimental_WT_{prefix}"
    inactive_experimental = f"experimental_inactive_{prefix}"
    output[wt_experimental] = wt_value
    output[inactive_experimental] = inactive_value
    meanings[wt_experimental] = f"实验数据中的野生型 {label_meaning} 基线，不是模型预测值。"
    meanings[inactive_experimental] = f"实验失活变体的 {label_meaning} 中位基线；空值表示该任务没有可用失活基线。"
    return output


def add_readable_summary(output, objective, tasks, meanings):
    summary = ["protein", "objective", "variant", "mutation_count"]
    if objective.startswith("TEM1_") and objective.endswith(("_activation", "_inhibition")):
        ion = objective.split("_")[1]
        output["predicted_ion_vmax_min"] = output[f"predicted_{ion}_log10Vmax_top2_min"]
        output["predicted_ion_vmax_max"] = output[f"predicted_{ion}_log10Vmax_top2_max"]
        output["predicted_noion_vmax_min"] = output["predicted_Noion_log10Vmax_top2_min"]
        output["predicted_noion_vmax_max"] = output["predicted_Noion_log10Vmax_top2_max"]
        output["experimental_ion_wt_vmax"] = output[f"experimental_WT_{ion}_log10Vmax"]
        output["experimental_noion_wt_vmax"] = output["experimental_WT_Noion_log10Vmax"]
        output["minimum_standardized_margin"] = output.source_score
        summary += [
            "predicted_ion_vmax_min", "predicted_ion_vmax_max", "predicted_noion_vmax_min",
            "predicted_noion_vmax_max", "experimental_ion_wt_vmax", "experimental_noion_wt_vmax",
            "minimum_standardized_margin", "minimum_component_task_spearman", "recommendation_status",
            "selection_tier",
        ]
    elif match := re.fullmatch(r"TEM1_(\d+)C_high_Vmax_low_Km", objective):
        temperature = match.group(1)
        output["predicted_vmax_min"] = output[f"predicted_{temperature}C_log10Vmax_top2_min"]
        output["predicted_vmax_max"] = output[f"predicted_{temperature}C_log10Vmax_top2_max"]
        output["predicted_km_min"] = output[f"predicted_{temperature}C_log10Km_top2_min"]
        output["predicted_km_max"] = output[f"predicted_{temperature}C_log10Km_top2_max"]
        output["vmax_margin_min"] = output[f"margin_{temperature}C_log10Vmax_top2_min"]
        output["low_km_margin_min"] = -output[f"margin_{temperature}C_log10Km_top2_max"]
        output["experimental_wt_vmax"] = output[f"experimental_WT_{temperature}C_log10Vmax"]
        output["experimental_wt_km"] = output[f"experimental_WT_{temperature}C_log10Km"]
        output["minimum_standardized_margin"] = output.source_score
        summary += [
            "predicted_vmax_min", "predicted_vmax_max", "predicted_km_min", "predicted_km_max",
            "vmax_margin_min", "low_km_margin_min", "experimental_wt_vmax", "experimental_wt_km",
            "minimum_standardized_margin", "minimum_component_task_spearman", "recommendation_status",
            "selection_tier",
        ]
    elif objective == "TEM1_all_temperature_high_Vmax":
        prefixes = [task_prefix(task) for task in tasks]
        output["predicted_vmax_min"] = output[[f"predicted_{prefix}_top2_min" for prefix in prefixes]].min(axis=1)
        output["minimum_vmax_margin"] = output[[f"margin_{prefix}_top2_min" for prefix in prefixes]].min(axis=1)
        output["minimum_standardized_margin"] = output.source_score
        summary += [
            "predicted_vmax_min", "minimum_vmax_margin", "minimum_standardized_margin",
            "minimum_component_task_spearman", "recommendation_status", "selection_tier",
        ]
    elif objective == "EYFP_45C_high_fitness_high_Tm":
        output["predicted_fitness_min"] = output["predicted_45C_fitness_top2_min"]
        output["fitness_margin_min"] = output["margin_45C_fitness_top2_min"]
        output["predicted_tm_min"] = output["predicted_45C_adj_melting_temperature_top2_min"]
        output["tm_margin_min"] = output["margin_45C_adj_melting_temperature_top2_min"]
        output["experimental_wt_fitness"] = output["experimental_WT_45C_fitness"]
        output["experimental_wt_tm"] = output["experimental_WT_45C_adj_melting_temperature"]
        output["minimum_standardized_margin"] = output.source_score
        summary += [
            "predicted_fitness_min", "fitness_margin_min", "predicted_tm_min", "tm_margin_min",
            "experimental_wt_fitness", "experimental_wt_tm", "minimum_standardized_margin",
            "minimum_component_task_spearman", "recommendation_status", "selection_tier",
        ]
    else:
        prefixes = [task_prefix(task) for task in tasks]
        output["predicted_fitness_min"] = output[[f"predicted_{prefix}_top2_min" for prefix in prefixes]].min(axis=1)
        output["minimum_fitness_margin"] = output[[f"margin_{prefix}_top2_min" for prefix in prefixes]].min(axis=1)
        output["experimental_wt_fitness"] = 1.0
        summary += [
            "predicted_fitness_min", "minimum_fitness_margin", "experimental_wt_fitness",
            "minimum_component_task_spearman", "recommendation_status", "selection_tier",
        ]
    for column in summary:
        meanings.setdefault(column, "用于快速浏览和排序的任务级摘要列。")
    return output, summary


def write_markdown(index_rows, file_columns):
    lines = [
        "# 候选任务 CSV 数据字典",
        "",
        "每个 CSV 对应一个设计目标，每行对应一个候选变体。`predicted_WT_*` 是同一模型回归头对野生型的预测值；`experimental_WT_*` 是实验基线，两者不能混用。所有 Vmax 和 Km 列均保持训练标签的 log10 尺度。Km 越低越好，Vmax、fitness、Tm 越高越好。",
        "",
        "## 文件索引",
        "",
        "| objective | full CSV | readable summary CSV | rows | description |",
        "|---|---|---|---:|---|",
    ]
    for row in index_rows:
        lines.append(f"| `{row['objective']}` | [`{row['filename']}`]({row['filename']}) | [`{row['summary_filename']}`]({row['summary_filename']}) | {row['rows']} | {row['description']} |")
    for row in index_rows:
        filename = row["filename"]
        lines.extend([
            "",
            f"## `{filename}`",
            "",
            f"目标：{row['description']}  ",
            f"行数：{row['rows']}  ",
            f"组成模型任务：{', '.join(f'`{task}`' for task in row['tasks'])}",
            "",
            "| column | pandas dtype | non-null rows | meaning |",
            "|---|---|---:|---|",
        ])
        for column, dtype, non_null, meaning in file_columns[filename]:
            safe = meaning.replace("|", "\\|")
            lines.append(f"| `{column}` | `{dtype}` | {non_null} | {safe} |")
    (OUT / "README_columns_zh.md").write_text("\n".join(lines) + "\n")


def main():
    warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    filter_audit = OUT / "filtered_invalid_or_stop_candidate_rows.csv"
    if filter_audit.exists():
        filter_audit.unlink()
    ph, steering = load_candidate_frames()
    decisions, selected_results = selected_result_lookup()
    steering_predictions = pd.read_csv(STEERING / "top2_steered_candidate_predictions_final.csv.gz")
    ph_predictions = refit_ph_top2_predictions(ph, decisions, selected_results)
    baselines = experimental_baselines()
    top2_models = pd.read_csv(TOP2 / "task_top2_models.csv").sort_values(["task", "model_rank_8k"])
    models_by_task = top2_models.groupby("task").model.apply(list).to_dict()

    index_rows = []
    file_columns = {}
    for objective, spec in OBJECTIVES.items():
        if spec["source"] == "ph":
            source_frame = ph
            prediction_rows = ph_predictions
            source_note = "当前任务 top2 模型按所选 16k 训练规模重新拟合并预测"
        else:
            source_frame = steering
            prediction_rows = steering_predictions
            source_note = "当前 top2 steering 候选所用 8k/16k 回归头原始预测"
        output = standard_candidate_frame(source_frame, objective, spec["description"], source_note)
        meanings = dict(COMMON_MEANINGS)
        for task in spec["tasks"]:
            output = add_task_predictions(
                output,
                prediction_rows[prediction_rows.variant_id.isin(set(output.variant_id))],
                task,
                models_by_task[task],
                baselines,
                meanings,
            )
        output, readable_summary = add_readable_summary(output, objective, spec["tasks"], meanings)
        preferred = list(dict.fromkeys([
            *readable_summary, "objective_description_zh", "variant_id",
            "selection_tier", "strict_pass", "recommendation_status", "mutation_reliability_status",
            "minimum_component_task_spearman", "novel_single_substitution_count", "generation_method",
            "prediction_source", "source_score", "concentration", "aa_sequence",
        ]))
        output = output[preferred + [column for column in output if column not in preferred]]
        output = output.drop_duplicates("variant_id")
        assert_standard_substitution_rows(output, "variant", objective)
        if objective.startswith(("TEM1_Fe_", "TEM1_Ni_")):
            recommendation_rank = {
                "strict_core": 0,
                "directional_core": 1,
                "strict_but_reliability_boundary": 2,
                "exploratory_or_unsupported": 3,
            }
            output["_recommendation_rank"] = output.recommendation_status.map(recommendation_rank).fillna(9)
            output = output.sort_values(
                ["_recommendation_rank", "source_score"], ascending=[True, False]
            ).drop(columns="_recommendation_rank")
        else:
            output = output.sort_values(["strict_pass", "source_score"], ascending=[False, False])
        path = OUT / spec["filename"]
        output.to_csv(path, index=False)
        summary_filename = spec["filename"].replace(".csv", "_summary.csv")
        summary_columns = list(dict.fromkeys(readable_summary + [
            "variant_id", "mutation_reliability_status", "prediction_source", "concentration", "aa_sequence"
        ]))
        output[summary_columns].to_csv(OUT / summary_filename, index=False)
        index_rows.append({
            "objective": objective,
            "filename": spec["filename"],
            "rows": len(output),
            "description": spec["description"],
            "tasks": spec["tasks"],
            "summary_filename": summary_filename,
        })
        file_columns[spec["filename"]] = [
            (column, str(output[column].dtype), int(output[column].notna().sum()), meanings.get(column, "原候选筛选流程保留的辅助列。"))
            for column in output.columns
        ]
        prediction_columns = [column for column in output if column.startswith("predicted_")]
        if output[prediction_columns].isna().any().any():
            raise RuntimeError(f"{objective}: missing required model or WT predictions")

    index = pd.DataFrame(index_rows)
    index[["objective", "filename", "summary_filename", "rows", "description"]].to_csv(
        OUT / "candidate_task_file_index.csv", index=False
    )
    write_markdown(index_rows, file_columns)
    print({
        "objective_csv_files": len(index_rows),
        "candidate_rows": int(index.rows.sum()),
        "pH_predictions_refit": len(ph_predictions),
        "output": str(OUT),
    })


if __name__ == "__main__":
    main()

"""Generate strict high-activity candidates for every individual assay condition."""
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


import gc
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mutation_validation import filter_standard_substitution_rows


ROOT = Path(REPO_ROOT)
PLM = ROOT.parent
BASE = ROOT / "output/conditioned_training"
CANDIDATES = BASE / "candidates"
STEERING = BASE / "steering"
TOP2 = BASE / "top2_16k"
REPORT_DATA = BASE / "report/by_type/data"
OUT = CANDIDATES / "by_task/single_condition"
MAX_PER_COUNT = 100
MAX_PER_TASK = 500
MIN_MODEL_MARGIN = 0.05
MIN_SPEARMAN = 0.50


MODEL_SLUG = {
    "SaProt-650M": "saprot_650m",
    "DPLM-2-650M": "dplm2_650m",
    "ESMC-600M": "esmc_600m",
}


TASKS = {}
for value in ("4.5", "5", "6", "7", "8", "9", "9.5"):
    task = f"EYFP_pH_{value}_fitness"
    TASKS[task] = {
        "protein": "EYFP",
        "filename": f"EYFP_pH_{value.replace('.', '_')}_single_condition_high_fitness.csv",
        "description": f"EYFP 在单一 pH {value} 条件下具有高 fitness",
        "max_mutations": 4,
    }
for temperature in (15, 20, 25, 30, 35, 40, 42, 45):
    task = f"EYFP_temp_{temperature}_fitness"
    TASKS[task] = {
        "protein": "EYFP",
        "filename": f"EYFP_{temperature}C_single_condition_high_fitness.csv",
        "description": f"EYFP 在单一 {temperature}°C 条件下具有高 fitness",
        "max_mutations": 4,
    }
for temperature in (20, 25, 30, 35, 40, 42):
    for target, label in (("log10Vmax_median", "high_Vmax"), ("log10Cata", "high_Cata")):
        task = f"TEM1_temp_{temperature}_{target}"
        TASKS[task] = {
            "protein": "TEM1",
            "filename": f"TEM1_{temperature}C_single_condition_{label}.csv",
            "description": f"TEM1 在单一 {temperature}°C 条件下具有高 {target}",
            "max_mutations": 6,
        }
for ion in ("Fe", "Ni", "Noion"):
    task = f"TEM1_metal_{ion}_log10Vmax_median"
    TASKS[task] = {
        "protein": "TEM1",
        "filename": f"TEM1_{ion}_single_condition_high_Vmax.csv",
        "description": f"TEM1 在单一 {ion} 条件下具有高 log10Vmax_median",
        "max_mutations": 5,
        "concentration": "1 mM" if ion != "Noion" else "No added metal",
    }


CANDIDATE_CACHE_PATHS = {
    "SaProt-650M": [
        CANDIDATES / "multimodel_candidates_saprot_embeddings.npz",
        STEERING / "single_scan_saprot_embeddings.npz",
        STEERING / "multipoint_saprot_embeddings.npz",
        STEERING / "metal_round2_saprot_embeddings.npz",
        STEERING / "ni_round3_saprot_embeddings.npz",
        STEERING / "calibrated_saprot_embeddings.npz",
        STEERING / "single_condition_midtemp_saprot_embeddings.npz",
    ],
    "DPLM-2-650M": [
        CANDIDATES / "multimodel_candidates_dplm2_eyfp_embeddings.npz",
        CANDIDATES / "multimodel_candidates_dplm2_eyfp_incremental_embeddings.npz",
        STEERING / "single_scan_dplm2_eyfp_embeddings.npz",
        STEERING / "multipoint_dplm2_eyfp_embeddings.npz",
        STEERING / "calibrated_dplm2_eyfp_embeddings.npz",
        STEERING / "single_condition_midtemp_dplm2_eyfp_embeddings.npz",
    ],
    "ESMC-600M": [
        CANDIDATES / "multimodel_candidates_esmc600_embeddings.npz",
        CANDIDATES / "multimodel_candidates_esmc600_incremental_embeddings.npz",
        STEERING / "single_scan_esmc600_tem1_embeddings.npz",
        STEERING / "multipoint_esmc600_tem1_embeddings.npz",
        STEERING / "metal_round2_esmc600_tem1_embeddings.npz",
        STEERING / "ni_round3_esmc600_tem1_embeddings.npz",
        STEERING / "calibrated_esmc600_tem1_embeddings.npz",
    ],
}


TRAINING_CACHE_PATHS = {
    "SaProt-650M": TOP2 / "saprot_embeddings.npz",
    "DPLM-2-650M": TOP2 / "dplm2_embeddings.npz",
    "ESMC-600M": TOP2 / "esmc600_embeddings.npz",
}


def canonical(value):
    text = re.sub(r"([A-Z])_(\d+)_([A-Z])", r"\1\2\3", str(value))
    if text.lower() in {"wt", "wild-type", "negative", "nan"}:
        return text
    return ",".join(sorted(text.split(","), key=lambda item: int(re.search(r"\d+", item).group())))


def mutation_count(value):
    text = str(value)
    return 0 if text.lower() in {"wt", "wild-type", "negative", "nan"} else text.count(",") + 1


def task_prefix(task):
    match = re.fullmatch(r"EYFP_pH_(.+)_fitness", task)
    if match:
        return f"pH_{match.group(1).replace('.', '_')}_fitness"
    match = re.fullmatch(r"EYFP_temp_(\d+)_fitness", task)
    if match:
        return f"{match.group(1)}C_fitness"
    match = re.fullmatch(r"TEM1_temp_(\d+)_(log10Vmax_median|log10Cata)", task)
    if match:
        target = "log10Vmax" if "Vmax" in match.group(2) else "log10Cata"
        return f"{match.group(1)}C_{target}"
    match = re.fullmatch(r"TEM1_metal_(Fe|Ni|Noion)_log10Vmax_median", task)
    if match:
        return f"{match.group(1)}_log10Vmax"
    raise ValueError(task)


def build_pool():
    sources = []
    paths = [
        (CANDIDATES / "multimodel_crossvalidated_high_activity_candidates.csv", "legacy_high_activity_pool"),
        (STEERING / "top2_steered_candidates_final_enriched.csv", "top2_steering_pool"),
        (STEERING / "single_scan_variants.csv.gz", "saturation_single_scan"),
        (STEERING / "single_condition_midtemp_variants.csv.gz", "targeted_25_30_35C_round"),
    ]
    for path, label in paths:
        frame = pd.read_csv(path, low_memory=False)
        columns = [column for column in ("variant_id", "protein", "variant", "mutation_count", "aa_sequence") if column in frame]
        frame = frame[columns].copy()
        frame["pool_source"] = label
        sources.append(frame)
    combined = pd.concat(sources, ignore_index=True, sort=False)
    combined["mutation_count"] = combined.mutation_count.fillna(combined.variant.map(mutation_count)).astype(int)
    metadata = combined.sort_values("pool_source").drop_duplicates("variant_id")
    source_labels = combined.groupby("variant_id").pool_source.apply(lambda values: ";".join(sorted(set(values))))
    metadata["pool_source"] = metadata.variant_id.map(source_labels)
    metadata, audit = filter_standard_substitution_rows(
        metadata, "variant", "generate_single_condition_candidates.build_pool"
    )
    metadata["variant"] = metadata.variant.map(canonical)
    OUT.mkdir(parents=True, exist_ok=True)
    audit.to_csv(OUT / "filtered_invalid_or_stop_pool_variants.csv", index=False)
    return metadata.reset_index(drop=True)


def reference_ids():
    unique = pd.read_csv(CANDIDATES / "multimodel_high_activity_unique_variants.csv.gz")
    return unique[unique.is_wt].set_index("protein").variant_id.to_dict()


def candidate_matrix(model, pool, wt_id):
    required = set(pool.variant_id) | {wt_id}
    vectors = {}
    for path in CANDIDATE_CACHE_PATHS[model]:
        if not path.exists():
            continue
        cache = np.load(path, allow_pickle=True)
        ids = cache["genotypes"].tolist()
        positions = [index for index, value in enumerate(ids) if value in required and value not in vectors]
        if positions:
            embeddings = cache["embeddings"]
            for index in positions:
                vectors[ids[index]] = embeddings[index]
        del cache
        if len(vectors) == len(required):
            break
    missing = required - set(vectors)
    if missing:
        raise RuntimeError(f"{model}: candidate embedding cache missing {len(missing)} variants")
    ordered = pool.variant_id.tolist() + [wt_id]
    return np.stack([vectors[value] for value in ordered]).astype(np.float32, copy=False)


def predict_all(pool, selected_results, models_by_task, wt_ids):
    manifest = pd.read_csv(TOP2 / "conditioned_training_manifest_16k.csv.gz", low_memory=False)
    predictions = {}
    tasks_by_model = {}
    for task, models in models_by_task.items():
        if task not in TASKS:
            continue
        for model in models:
            tasks_by_model.setdefault(model, []).append(task)
    for model, tasks in tasks_by_model.items():
        protein = "EYFP" if model == "DPLM-2-650M" else "TEM1" if model == "ESMC-600M" else None
        model_pool = pool if protein is None else pool[pool.protein.eq(protein)].reset_index(drop=True)
        training_cache = np.load(TRAINING_CACHE_PATHS[model], allow_pickle=True)
        training_features = training_cache["embeddings"]
        training_lookup = {value: index for index, value in enumerate(training_cache["genotypes"].tolist())}
        proteins = sorted({TASKS[task]["protein"] for task in tasks})
        for task_protein in proteins:
            task_pool = model_pool[model_pool.protein.eq(task_protein)].reset_index(drop=True)
            x = candidate_matrix(model, task_pool, wt_ids[task_protein])
            for task in sorted(task for task in tasks if TASKS[task]["protein"] == task_protein):
                result = selected_results.loc[(task, model)]
                size = int(result.selected_train_size)
                frame = manifest[manifest.task.eq(task)]
                train = frame[frame.split.eq("train") & frame.train_rank.le(size)]
                missing = set(train.variant_id) - set(training_lookup)
                if missing:
                    raise RuntimeError(f"{task}/{model}: training cache missing {len(missing)} variants")
                train_x = training_features[[training_lookup[value] for value in train.variant_id]]
                head = make_pipeline(StandardScaler(), Ridge(alpha=float(result.best_alpha)))
                head.fit(train_x, train.label.to_numpy(np.float32))
                values = head.predict(x)
                predictions[(task, model)] = {
                    "variant_ids": task_pool.variant_id.to_numpy(),
                    "prediction": values[:-1].astype(np.float32),
                    "wt_prediction": float(values[-1]),
                    "train_size": size,
                    "validation_rmse": float(result.validation_rmse),
                }
                print(task, model, size, len(task_pool), flush=True)
            del x
        del training_features, training_lookup, training_cache
        gc.collect()
    return predictions


def save_midtemperature_pool_predictions(predictions):
    rows = []
    for task in ("EYFP_temp_25_fitness", "EYFP_temp_30_fitness", "EYFP_temp_35_fitness"):
        for model in ("SaProt-650M", "DPLM-2-650M"):
            record = predictions[(task, model)]
            block = pd.DataFrame({
                "variant_id": record["variant_ids"],
                "task": task,
                "model": model,
                "prediction": record["prediction"],
                "wt_prediction": record["wt_prediction"],
                "margin_vs_wt": record["prediction"] - record["wt_prediction"],
                "train_size": record["train_size"],
                "validation_rmse": record["validation_rmse"],
            })
            rows.append(block)
    pd.concat(rows, ignore_index=True).to_csv(
        OUT / "EYFP_25_30_35C_candidate_pool_predictions.csv.gz", index=False, compression="gzip"
    )


def experimental_data():
    data = PLM / "test_data/conditioned_plm_benchmarks_v1"
    observed = set()
    bad = {task: set() for task in TASKS}
    baselines = {}

    ph = pd.read_csv(data / "EYFP_pH_fitness_long.csv")
    ph["variant"] = ph.genotype.map(canonical)
    observed.update(ph.variant[~ph.genotype.astype(str).isin({"WT", "wild-type", "negative"})])
    singles = ph[ph.mutation_count.eq(1)]
    for value, frame in singles.groupby("condition_value"):
        task = f"EYFP_pH_{value:g}_fitness"
        if task in bad:
            bad[task] = set(frame.loc[frame.value.le(1.0), "variant"])
            baselines[task] = (1.0, 0.0)

    eyfp_temp = pd.read_csv(data / "EYFP_temperature_fitness_long.csv")
    eyfp_temp["variant"] = eyfp_temp.genotype.map(canonical)
    eyfp_temp["mutation_count"] = eyfp_temp.genotype.map(mutation_count)
    observed.update(eyfp_temp.variant[eyfp_temp.mutation_count.gt(0)])
    for value, frame in eyfp_temp[eyfp_temp.mutation_count.eq(1)].groupby("condition_value"):
        task = f"EYFP_temp_{int(value)}_fitness"
        bad[task] = set(frame.loc[frame.value.le(0.0), "variant"])
        baselines[task] = (0.0, -2.0)

    tem1_temp = pd.read_csv(data / "TEM1_temperature_kinetics_long.csv")
    tem1_temp["variant"] = tem1_temp.genotype.map(canonical)
    tem1_temp["mutation_count"] = tem1_temp.genotype.map(mutation_count)
    observed.update(tem1_temp.variant[tem1_temp.mutation_count.gt(0)])
    raw_temp = pd.read_csv(PLM / "test_data/temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv")
    wt_vmax = raw_temp.groupby("Temperature").Vmax_WT.median()
    wt_cata = raw_temp.groupby("Temperature").log10Cata_WT.median()
    inactive_vmax = raw_temp[raw_temp.Sample.eq("Inactive")].groupby("Temperature").log10Vmax_median.median()
    inactive_cata = raw_temp[raw_temp.Sample.eq("Inactive")].groupby("Temperature").log10Cata.median()
    for (value, target), frame in tem1_temp[tem1_temp.mutation_count.eq(1)].groupby(["condition_value", "target"]):
        if target not in {"log10Vmax_median", "log10Cata"}:
            continue
        task = f"TEM1_temp_{int(value)}_{target}"
        wt = float(wt_vmax[value] if target == "log10Vmax_median" else wt_cata[value])
        inactive = float(inactive_vmax[value] if target == "log10Vmax_median" else inactive_cata[value])
        bad[task] = set(frame.loc[frame.Sample.eq("Inactive") | frame.value.le(wt), "variant"])
        baselines[task] = (wt, inactive)

    metal = pd.read_csv(data / "TEM1_metal_kinetics_long.csv")
    metal["variant"] = metal.genotype.map(canonical)
    observed.update(metal.variant[metal.mutation_count.gt(0)])
    metal_vmax = metal[metal.target.eq("log10Vmax_median")]
    for ion, frame in metal_vmax.groupby("condition_value"):
        task = f"TEM1_metal_{ion}_log10Vmax_median"
        wt = float(frame.Vmax_WT.median())
        inactive = float(frame.loc[frame.Sample.eq("Inactive"), "value"].median())
        singles = frame[frame.mutation_count.eq(1)]
        bad[task] = set(singles.loc[singles.Sample.eq("Inactive") | singles.value.le(wt), "variant"])
        baselines[task] = (wt, inactive)
    return observed, bad, baselines


def label_bounds():
    manifest = pd.read_csv(TOP2 / "conditioned_training_manifest_16k.csv.gz", usecols=["task", "label"])
    result = {}
    for task, frame in manifest[manifest.task.isin(TASKS)].groupby("task"):
        lower = float(frame.label.quantile(0.001))
        upper = float(frame.label.quantile(0.999))
        span = upper - lower
        result[task] = (lower - 0.10 * span, upper + 0.10 * span)
    return result


def select_task(task, pool, models, predictions, observed, bad, baselines, rho_lookup, bounds):
    spec = TASKS[task]
    frame = pool[pool.protein.eq(spec["protein"])].copy().reset_index(drop=True)
    frame = frame[~frame.variant.isin(observed)].copy()
    frame["known_bad_component_count"] = frame.variant.map(
        lambda value: sum(part in bad[task] for part in str(value).split(","))
    )
    frame["mutation_count_spearman"] = frame.mutation_count.map(
        lambda count: rho_lookup.get((task, int(count)), np.nan)
    )
    prediction_columns = []
    margin_columns = []
    standardized_columns = []
    anchored_columns = []
    experimental_wt, experimental_inactive = baselines[task]
    for model in models:
        record = predictions[(task, model)]
        lookup = pd.Series(record["prediction"], index=record["variant_ids"])
        slug = MODEL_SLUG[model]
        predicted = f"predicted_{task_prefix(task)}_{slug}"
        predicted_wt = f"predicted_WT_{task_prefix(task)}_{slug}"
        margin = f"margin_{task_prefix(task)}_vs_WT_{slug}"
        frame[predicted] = frame.variant_id.map(lookup)
        frame[predicted_wt] = record["wt_prediction"]
        frame[margin] = frame[predicted] - record["wt_prediction"]
        frame[f"train_size_{slug}"] = record["train_size"]
        frame[f"validation_RMSE_{slug}"] = record["validation_rmse"]
        standardized = f"standardized_margin_{slug}"
        frame[standardized] = frame[margin] / max(record["validation_rmse"], 1e-8)
        anchored = f"WT_anchored_{task_prefix(task)}_{slug}"
        frame[anchored] = experimental_wt + frame[margin]
        prediction_columns.append(predicted)
        margin_columns.append(margin)
        standardized_columns.append(standardized)
        anchored_columns.append(anchored)
    frame["predicted_top2_min"] = frame[prediction_columns].min(axis=1)
    frame["predicted_top2_mean"] = frame[prediction_columns].mean(axis=1)
    frame["predicted_top2_max"] = frame[prediction_columns].max(axis=1)
    frame["predicted_WT_top2_min"] = min(predictions[(task, model)]["wt_prediction"] for model in models)
    frame["predicted_WT_top2_mean"] = np.mean([predictions[(task, model)]["wt_prediction"] for model in models])
    frame["predicted_WT_top2_max"] = max(predictions[(task, model)]["wt_prediction"] for model in models)
    frame["minimum_model_margin"] = frame[margin_columns].min(axis=1)
    frame["minimum_standardized_margin"] = frame[standardized_columns].min(axis=1)
    frame["WT_anchored_top2_min"] = frame[anchored_columns].min(axis=1)
    frame["WT_anchored_top2_mean"] = frame[anchored_columns].mean(axis=1)
    frame["WT_anchored_top2_max"] = frame[anchored_columns].max(axis=1)
    frame["experimental_WT"] = experimental_wt
    frame["experimental_inactive"] = experimental_inactive
    frame["margin_vs_experimental_WT"] = frame.WT_anchored_top2_min - experimental_wt
    lower, upper = bounds[task]
    frame["prediction_plausibility_pass"] = frame[anchored_columns].ge(lower).all(axis=1) & frame[anchored_columns].le(upper).all(axis=1)
    frame["selection_tier"] = "strict_single_condition"
    frame["condition"] = task_prefix(task)
    frame["concentration"] = spec.get("concentration", "")
    masks = {
        "model_margin_pass": frame.minimum_model_margin.ge(MIN_MODEL_MARGIN),
        "experimental_WT_pass": frame.margin_vs_experimental_WT.gt(0),
        "plausibility_pass": frame.prediction_plausibility_pass,
        "mutation_reliability_pass": frame.mutation_count_spearman.ge(MIN_SPEARMAN) & frame.mutation_count.le(spec["max_mutations"]),
        "known_bad_component_pass": frame.known_bad_component_count.eq(0),
    }
    combined_mask = np.logical_and.reduce(list(masks.values()))
    eligible = frame[combined_mask].copy()
    eligible = eligible.sort_values(
        ["minimum_standardized_margin", "margin_vs_experimental_WT", "mutation_count"],
        ascending=[False, False, True],
    )
    selected = eligible.groupby("mutation_count", group_keys=False).head(MAX_PER_COUNT)
    selected = selected.sort_values(
        ["minimum_standardized_margin", "margin_vs_experimental_WT"], ascending=False
    ).head(MAX_PER_TASK)
    selected["task"] = task
    selected["task_description_zh"] = spec["description"]
    selected["candidate_pool_size"] = len(frame)
    selected["strict_qualifying_pool_size"] = len(eligible)
    selected["selection_rule"] = (
        "both top2 margins >= 0.05; conservative prediction > experimental WT; "
        "prediction in 10% padded experimental domain; task/count Spearman >= 0.50; "
        "no known inactive/decreasing component"
    )
    if "log10Vmax" in task:
        value_prefix = "vmax"
    elif "log10Cata" in task:
        value_prefix = "cata"
    else:
        value_prefix = "fitness"
    selected[f"predicted_{value_prefix}_min"] = selected.WT_anchored_top2_min
    selected[f"predicted_{value_prefix}_mean"] = selected.WT_anchored_top2_mean
    selected[f"predicted_{value_prefix}_max"] = selected.WT_anchored_top2_max
    selected["margin_vs_wt_min"] = selected.minimum_model_margin
    selected["minimum_component_task_spearman"] = selected.mutation_count_spearman
    preferred = [
        "task", "variant", "mutation_count", f"predicted_{value_prefix}_min",
        f"predicted_{value_prefix}_mean", f"predicted_{value_prefix}_max", "experimental_WT",
        "margin_vs_wt_min", "minimum_standardized_margin", "minimum_component_task_spearman",
        "selection_tier", "protein", "task_description_zh", "variant_id", "aa_sequence",
        "pool_source", "selection_tier", "condition", "concentration", "mutation_count_spearman",
        "known_bad_component_count", "prediction_plausibility_pass", "minimum_model_margin",
        "minimum_standardized_margin", "predicted_top2_min", "predicted_top2_mean", "predicted_top2_max",
        "predicted_WT_top2_min", "predicted_WT_top2_mean", "predicted_WT_top2_max",
        "WT_anchored_top2_min", "WT_anchored_top2_mean", "WT_anchored_top2_max",
        "experimental_WT", "experimental_inactive", "margin_vs_experimental_WT",
        "candidate_pool_size", "strict_qualifying_pool_size", "selection_rule",
    ]
    preferred = list(dict.fromkeys(preferred))
    funnel = {name: int(mask.sum()) for name, mask in masks.items()}
    funnel["combined_strict_hits"] = len(eligible)
    return selected[preferred + [column for column in selected if column not in preferred]], len(frame), len(eligible), funnel


def column_meaning(column):
    fixed = {
        "protein": "蛋白名称。", "task": "单条件模型任务标识。", "task_description_zh": "单条件目标中文说明。",
        "variant_id": "候选完整序列的唯一 ID。", "variant": "相对 WT 的突变列表。", "mutation_count": "氨基酸替换数量。",
        "aa_sequence": "候选完整氨基酸序列。", "pool_source": "候选最初来自的搜索池。", "selection_tier": "固定为 strict_single_condition。",
        "condition": "便于阅读的单条件名称。", "concentration": "金属任务浓度；v2 按用户确认解释为 1 mM。",
        "mutation_count_spearman": "该具体任务在此突变阶数上两个 top2 模型中的最低验证 Spearman。",
        "known_bad_component_count": "组合中在该条件下已有实验失活或不高于 WT 的单点数量；导出值应为 0。",
        "prediction_plausibility_pass": "两个 top2 预测是否均位于实验标签 0.1%–99.9% 区间外扩 10% 的适用域内。",
        "minimum_model_margin": "两个 top2 模型中最小的变体预测减模型预测 WT 裕量。",
        "minimum_standardized_margin": "各模型 WT 裕量除以对应验证 RMSE 后的最小值。",
        "predicted_top2_min": "两个 top2 模型对变体的最小预测。", "predicted_top2_mean": "两个 top2 模型对变体的平均预测。",
        "predicted_top2_max": "两个 top2 模型对变体的最大预测。", "predicted_WT_top2_min": "两个模型预测 WT 的最小值。",
        "predicted_WT_top2_mean": "两个模型预测 WT 的平均值。", "predicted_WT_top2_max": "两个模型预测 WT 的最大值。",
        "WT_anchored_top2_min": "以实验 WT 为锚点校准后的两个模型最小预测。",
        "WT_anchored_top2_mean": "以实验 WT 为锚点校准后的两个模型平均预测。",
        "WT_anchored_top2_max": "以实验 WT 为锚点校准后的两个模型最大预测。",
        "experimental_WT": "实验 WT 基线。", "experimental_inactive": "实验失活变体中位基线。",
        "margin_vs_experimental_WT": "保守 top2 变体预测减实验 WT。", "candidate_pool_size": "该蛋白进入本任务复核的候选池大小。",
        "strict_qualifying_pool_size": "应用全部严格条件后、每阶数与总数截断前的合格数量。", "selection_rule": "严格筛选规则。",
    }
    if column in fixed:
        return fixed[column]
    if column.startswith("predicted_WT_"):
        return "对应模型回归头对 WT 的预测值。"
    if column.startswith("WT_anchored_"):
        return "实验 WT 加上该模型的变体相对模型 WT 裕量，用于消除模型绝对截距偏移。"
    if column.startswith("predicted_"):
        return "对应模型回归头对候选变体的预测值。"
    if column.startswith("margin_"):
        return "对应模型的变体预测减模型预测 WT。"
    if column.startswith("standardized_margin_"):
        return "对应模型 WT 裕量除以该模型验证 RMSE。"
    if column.startswith("train_size_"):
        return "对应模型回归头的训练样本数。"
    if column.startswith("validation_RMSE_"):
        return "对应模型回归头在固定验证集上的 RMSE。"
    return "辅助字段。"


def write_readme(index_rows, frames):
    lines = [
        "# 单条件高活性候选 CSV 数据字典", "",
        "每个 CSV 只优化一个实验条件。Vmax/Cata/fitness 均按越高越好筛选。所有 Vmax 保持 log10Vmax_median 标签尺度。",
        "", "## 文件索引", "", "| task | full CSV | readable summary CSV | exported | strict qualifying pool | description |", "|---|---|---|---:|---:|---|",
    ]
    for row in index_rows:
        lines.append(f"| `{row['task']}` | [`{row['filename']}`]({row['filename']}) | [`{row['summary_filename']}`]({row['summary_filename']}) | {row['exported']} | {row['strict_hits']} | {row['description']} |")
    for row in index_rows:
        frame = frames[row["filename"]]
        lines.extend(["", f"## `{row['filename']}`", "", f"任务：`{row['task']}`  ", f"说明：{row['description']}", "", "| column | dtype | non-null | meaning |", "|---|---|---:|---|"])
        for column in frame.columns:
            lines.append(f"| `{column}` | `{frame[column].dtype}` | {int(frame[column].notna().sum())} | {column_meaning(column)} |")
    (OUT / "README_columns_zh.md").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pool = build_pool()
    wt_ids = reference_ids()
    decisions = pd.read_csv(TOP2 / "top2_selected_training_size.csv")
    results = pd.read_csv(TOP2 / "top2_8k_16k_results.csv")
    selected_results = decisions.merge(
        results, left_on=["task", "model", "selected_train_size"], right_on=["task", "model", "train_size"],
        how="left", validate="one_to_one"
    ).set_index(["task", "model"])
    top2 = pd.read_csv(TOP2 / "task_top2_models.csv").sort_values(["task", "model_rank_8k"])
    models_by_task = top2.groupby("task").model.apply(list).to_dict()
    predictions = predict_all(pool, selected_results, models_by_task, wt_ids)
    save_midtemperature_pool_predictions(predictions)
    observed, bad, baselines = experimental_data()
    reliability = pd.read_csv(REPORT_DATA / "top2_mutation_count_spearman_by_task.csv")
    rho_lookup = reliability.groupby(["task", "mutation_count"]).spearman.min().to_dict()
    bounds = label_bounds()

    index_rows = []
    frames = {}
    for task, spec in TASKS.items():
        selected, pool_size, strict_hits, funnel = select_task(
            task, pool, models_by_task[task], predictions, observed, bad, baselines, rho_lookup, bounds
        )
        selected.to_csv(OUT / spec["filename"], index=False)
        summary_filename = spec["filename"].replace(".csv", "_summary.csv")
        summary_columns = [column for column in selected.columns if column in {
            "task", "variant", "mutation_count", "predicted_fitness_min", "predicted_fitness_mean",
            "predicted_fitness_max", "predicted_vmax_min", "predicted_vmax_mean", "predicted_vmax_max",
            "predicted_cata_min", "predicted_cata_mean", "predicted_cata_max", "experimental_WT",
            "margin_vs_wt_min", "minimum_standardized_margin", "minimum_component_task_spearman",
            "selection_tier", "concentration", "variant_id", "aa_sequence",
        }]
        selected[summary_columns].to_csv(OUT / summary_filename, index=False)
        frames[spec["filename"]] = selected
        index_rows.append({
            "task": task, "filename": spec["filename"], "protein": spec["protein"],
            "candidate_pool": pool_size, "strict_hits": strict_hits, "exported": len(selected),
            "description": spec["description"], "summary_filename": summary_filename,
            **funnel,
        })
    index = pd.DataFrame(index_rows)
    index.to_csv(OUT / "single_condition_candidate_file_index.csv", index=False)
    write_readme(index_rows, frames)
    print(index.groupby("protein")[["strict_hits", "exported"]].sum().to_string())
    print({"tasks": len(index), "tasks_with_candidates": int(index.exported.gt(0).sum()), "exported": int(index.exported.sum()), "output": str(OUT)})


if __name__ == "__main__":
    main()

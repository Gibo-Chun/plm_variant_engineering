"""Export compact, task-specific candidate CSVs for human review."""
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
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
SOURCE = BASE / "candidates/by_task"
OUT = BASE / "candidates/readable_by_task"

MODEL_ORDER = ["saprot_650m", "dplm2_650m", "esmc_600m"]
MODEL_LABELS = {
    "saprot_650m": "SaProt-650M",
    "dplm2_650m": "DPLM-2-650M",
    "esmc_600m": "ESMC-600M",
}


def source_groups():
    return {
        "EYFP_temperature": [
            SOURCE / "EYFP_45C_high_fitness_high_Tm_candidates.csv",
            SOURCE / "EYFP_42C_high_fitness_high_Tm_candidates.csv",
            *sorted((SOURCE / "single_condition").glob("EYFP_*C_single_condition_high_fitness.csv")),
        ],
        "EYFP_pH": [
            SOURCE / "EYFP_strong_acid_high_candidates.csv",
            SOURCE / "EYFP_all_pH_high_candidates.csv",
            *sorted((SOURCE / "single_condition").glob("EYFP_pH_*_single_condition_high_fitness.csv")),
        ],
        "TEM1_temperature": [
            SOURCE / "TEM1_all_temperature_high_Vmax_candidates.csv",
            *sorted(SOURCE.glob("TEM1_*C_high_Vmax_low_Km_candidates.csv")),
            *sorted((SOURCE / "single_condition").glob("TEM1_*C_single_condition_high_Vmax.csv")),
            *sorted((SOURCE / "single_condition").glob("TEM1_*C_single_condition_high_Cata.csv")),
        ],
    }


def prediction_pairs(frame):
    pattern = re.compile(r"^predicted_(?!WT_)(.+)_(saprot_650m|dplm2_650m|esmc_600m)$")
    pairs = {}
    for column in frame.columns:
        match = pattern.fullmatch(column)
        if not match:
            continue
        target, model = match.groups()
        pairs.setdefault(target, {})[model] = column
    return {
        target: {model: columns[model] for model in MODEL_ORDER if model in columns}
        for target, columns in pairs.items()
        if len(columns) == 2
    }


def base_columns(frame):
    output = frame[["variant", "mutation_count", "aa_sequence"]].copy()
    output = output.rename(columns={
        "variant": "mutation",
        "aa_sequence": "mutant_full_sequence",
    })
    return output


def relative_percentile(values, higher_is_better=True):
    values = pd.Series(values, dtype=float)
    valid = values.notna()
    output = pd.Series(0.5, index=values.index, dtype=float)
    if valid.sum() <= 1 or values[valid].nunique() <= 1:
        return output
    ranks = values[valid].rank(method="average", ascending=higher_is_better)
    output.loc[valid] = (ranks - 1) / (valid.sum() - 1)
    return output.clip(0, 1)


def add_wetlab_priority_score(frame):
    output = frame.copy()
    prediction_pattern = re.compile(
        r"^(?:minimum_)?predicted_(.+)_(saprot_650m|dplm2_650m|esmc_600m)$"
    )
    prediction_groups = {}
    for column in output.columns:
        match = prediction_pattern.fullmatch(column)
        if match:
            prediction_groups.setdefault(match.group(1), []).append(column)
    phenotype_scores = []
    for target, columns in prediction_groups.items():
        if len(columns) != 2:
            continue
        if "log10Km" in target:
            conservative = output[columns].max(axis=1)
            phenotype_scores.append(relative_percentile(conservative, higher_is_better=False))
        else:
            conservative = output[columns].min(axis=1)
            phenotype_scores.append(relative_percentile(conservative, higher_is_better=True))
    if not phenotype_scores:
        raise RuntimeError("No two-model phenotype pair available for wet-lab priority scoring")
    phenotype_score = pd.concat(phenotype_scores, axis=1).mean(axis=1)

    difference_columns = [
        column for column in output.columns
        if column.startswith("abs_model_difference_")
        or column.startswith("maximum_abs_model_difference_")
        or column.startswith("mean_abs_model_difference_")
    ]
    agreement_scores = [
        relative_percentile(output[column], higher_is_better=False)
        for column in difference_columns
    ]
    agreement_score = (
        pd.concat(agreement_scores, axis=1).mean(axis=1)
        if agreement_scores else pd.Series(0.5, index=output.index)
    )
    minimum_count = output.mutation_count.min()
    maximum_count = output.mutation_count.max()
    if maximum_count == minimum_count:
        simplicity_score = pd.Series(1.0, index=output.index)
    else:
        simplicity_score = 1 - (
            output.mutation_count - minimum_count
        ) / (maximum_count - minimum_count)
    output["wetlab_priority_score"] = (
        100 * (0.70 * phenotype_score + 0.20 * agreement_score + 0.10 * simplicity_score)
    ).round(2)
    return output.sort_values(
        ["wetlab_priority_score", "mutation_count"], ascending=[False, True]
    ).reset_index(drop=True)


def condition_label(target):
    value = re.sub(r"_(fitness|log10Vmax|log10Km|log10Cata)$", "", target)
    return value.replace("pH_", "pH ").replace("_", ".") if value.startswith("pH_") else value


def collapse_multi_condition(frame, pairs, metric_label):
    output = base_columns(frame)
    models = [model for model in MODEL_ORDER if all(model in columns for columns in pairs.values())]
    if len(models) != 2:
        raise RuntimeError(f"Expected two shared models, found {models}")
    targets = list(pairs)
    for model in models:
        values = frame[[pairs[target][model] for target in targets]].to_numpy(float)
        minimum_index = np.nanargmin(values, axis=1)
        output[f"minimum_predicted_{metric_label}_{model}"] = np.nanmin(values, axis=1)
        output[f"limiting_condition_{model}"] = [condition_label(targets[index]) for index in minimum_index]
    left = frame[[pairs[target][models[0]] for target in targets]].to_numpy(float)
    right = frame[[pairs[target][models[1]] for target in targets]].to_numpy(float)
    difference = np.abs(left - right)
    output[f"maximum_abs_model_difference_{metric_label}"] = np.nanmax(difference, axis=1)
    output[f"mean_abs_model_difference_{metric_label}"] = np.nanmean(difference, axis=1)
    return output, models


def add_per_condition_predictions(compact, frame, pairs, models):
    """Expose each assay condition without changing the established priority score."""
    base = ["mutation", "mutation_count", "mutant_full_sequence"]
    output = compact[base].copy()
    for target, columns in pairs.items():
        for model in models:
            lookup = frame.set_index("variant")[columns[model]]
            output[columns[model]] = compact.mutation.map(lookup)
        output[f"abs_model_difference_{target}"] = np.abs(
            output[columns[models[0]]] - output[columns[models[1]]]
        )
    aggregate = [column for column in compact if column not in base + ["wetlab_priority_score"]]
    for column in aggregate:
        output[column] = compact[column].to_numpy()
    output["wetlab_priority_score"] = compact.wetlab_priority_score.to_numpy()
    return output


def keep_task_predictions(frame, pairs):
    output = base_columns(frame)
    models_seen = set()
    for target, columns in pairs.items():
        ordered = [model for model in MODEL_ORDER if model in columns]
        if len(ordered) != 2:
            raise RuntimeError(f"{target} does not have exactly two model predictions")
        models_seen.update(ordered)
        for model in ordered:
            output[columns[model]] = frame[columns[model]]
        output[f"abs_model_difference_{target}"] = np.abs(
            frame[columns[ordered[0]]] - frame[columns[ordered[1]]]
        )
    return output, [model for model in MODEL_ORDER if model in models_seen]


def compact_frame(path):
    frame = pd.read_csv(path, low_memory=False)
    pairs = prediction_pairs(frame)
    if not pairs:
        raise RuntimeError(f"No two-model prediction pairs in {path}")
    if path.name in {"EYFP_strong_acid_high_candidates.csv", "EYFP_all_pH_high_candidates.csv"}:
        compact, models = collapse_multi_condition(frame, pairs, "fitness")
        return add_wetlab_priority_score(compact), models
    if path.name == "TEM1_all_temperature_high_Vmax_candidates.csv":
        compact, models = collapse_multi_condition(frame, pairs, "log10Vmax")
        compact = add_wetlab_priority_score(compact)
        return add_per_condition_predictions(compact, frame, pairs, models), models
    compact, models = keep_task_predictions(frame, pairs)
    return add_wetlab_priority_score(compact), models


def readable_name(path):
    return path.stem.replace("_candidates", "").replace("_single_condition", "") + "_readable.csv"


def task_name(path):
    return path.stem.replace("_candidates", "").replace("_single_condition", "")


def write_readme(group_summaries):
    lines = [
        "# 精简候选 CSV", "",
        "这些文件直接交付湿试验，只保留构建与验证所需信息。模型训练、筛选和审计字段保留在 `candidates/by_task/`，不进入湿试验表。", "",
        "信号肽过滤、未过滤对照及全条件预测四版本已统一整理到 [`../wetlab_task_packages/README_zh.md`](../wetlab_task_packages/README_zh.md)。", "",
        "## 通用字段", "", "| column | meaning |", "|---|---|",
        "| `mutation` | 相对 WT 的点突变列表。 |",
        "| `mutation_count` | 点突变数量。 |",
        "| `mutant_full_sequence` | 可直接用于构建的完整突变氨基酸序列。 |",
        "| `predicted_*_<model>` | 选中的该任务 top2 PLM 的原始回归预测。 |",
        "| `abs_model_difference_*` | 两个模型预测的绝对差，越小表示模型间重复性/一致性越好。 |",
        "| `minimum_predicted_*_<model>` | 多条件目标中该模型跨目标条件的最小预测。 |",
        "| `limiting_condition_<model>` | 产生该模型最小预测的条件。 |",
        "| `maximum_abs_model_difference_*` | 多条件目标中最差条件的模型绝对差。 |",
        "| `mean_abs_model_difference_*` | 多条件目标中模型绝对差的平均值。 |", "",
        "| `predicted_<temperature>C_log10Vmax_<model>` | 全温 TEM1 任务中，该模型在指定温度下的 log10Vmax_median 预测。 |",
        "| `abs_model_difference_<temperature>C_log10Vmax` | 全温 TEM1 任务中，该温度下两个模型预测的绝对差。 |", "",
        "| `wetlab_priority_score` | 0-100 的任务内湿试验优先级，越高越值得优先验证；CSV 已按此列降序排列。 |", "",
        "## 湿试验优先级公式", "",
        "`wetlab_priority_score = 70% 目标表型强度 + 20% 两模型一致性 + 10% 突变数简洁性`。", "",
        "- 高 fitness、Tm、Vmax、Cata 按越高越好；低 Km 按越低越好。",
        "- 双目标任务对各目标等权；多 pH 或全温任务使用各模型跨条件的最小预测。",
        "- 一致性使用模型绝对差的反向任务内百分位，差异越小得分越高。",
        "- 该分数是同一任务候选之间的相对排序，不应跨不同实验任务直接比较绝对分值。", "",
        "## 模型", "",
        "- EYFP 温度和 pH：SaProt-650M + DPLM-2-650M。",
        "- TEM1 温度：SaProt-650M + ESMC-600M。", "",
        "## EYFP 编号约定", "",
        "EYFP 的 `mutation` 沿用实验表编号，不计完整 FASTA N 端的 `KIEELE` 六个残基。因此 EYFP 在 `mutant_full_sequence` 中的实际序列坐标为突变编号 + 6。例如 `S3A` 对应完整序列第 9 位。TEM1 不存在该偏移。", "",
        "## 明确排除", "",
        "湿试验 CSV 不包含 `variant_id`、适用域判断、筛选状态、训练规模、验证 RMSE、内部 margin、候选池来源或其他模型管线字段。", "",
        "## 文件索引", "",
    ]
    for group, summary in group_summaries.items():
        lines += [f"### {group}", "", "| task | rows | columns | file |", "|---|---:|---:|---|"]
        for row in summary.itertuples(index=False):
            lines.append(f"| `{row.task}` | {row.rows} | {row.columns} | [`{row.filename}`]({group}/{row.filename}) |")
        lines.append("")
    (OUT / "README_zh.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {}
    total_files = 0
    for group, paths in source_groups().items():
        directory = OUT / group
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for path in paths:
            compact, models = compact_frame(path)
            filename = readable_name(path)
            compact.to_csv(directory / filename, index=False)
            rows.append({
                "task": task_name(path), "rows": len(compact), "columns": len(compact.columns),
                "models": " + ".join(MODEL_LABELS[model] for model in models),
                "top_wetlab_priority_score": compact.wetlab_priority_score.max(),
                "filename": filename, "source_file": str(path),
            })
            total_files += 1
        summary = pd.DataFrame(rows).sort_values("task")
        summary.to_csv(directory / "readable_candidate_file_index.csv", index=False)
        summaries[group] = summary
    write_readme(summaries)
    print({
        "compact_csv_files": total_files,
        "EYFP_temperature": len(summaries["EYFP_temperature"]),
        "EYFP_pH": len(summaries["EYFP_pH"]),
        "TEM1_temperature": len(summaries["TEM1_temperature"]),
        "output": str(OUT),
    })


if __name__ == "__main__":
    main()

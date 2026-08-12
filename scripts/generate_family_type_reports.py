"""Generate Chinese per-protein/per-assay reports with mutation-count audits."""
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


import json
import math
import re
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
REPORT = BASE / "report"
OUT = REPORT / "by_type"
IMAGES = OUT / "images"
DATA = OUT / "data"
CANDIDATES = BASE / "candidates"
SINGLE = CANDIDATES / "by_task/single_condition"
READABLE = CANDIDATES / "readable_by_task"
PACKAGES = CANDIDATES / "wetlab_task_packages"
STEERING = BASE / "steering"
TOP2 = BASE / "top2_16k"
SAE = BASE / "sae_analysis/metal_priority"
THRESHOLD = 0.50
TABLE_EXPORT_DIR = DATA / "table_exports"
TABLE_EXPORT_CONTEXT = "report"
TABLE_EXPORT_COUNTER = 0


def set_table_export_context(value):
    global TABLE_EXPORT_CONTEXT, TABLE_EXPORT_COUNTER
    TABLE_EXPORT_CONTEXT = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "report"
    TABLE_EXPORT_COUNTER = 0


def table_download_html(frame, columns):
    global TABLE_EXPORT_COUNTER
    TABLE_EXPORT_COUNTER += 1
    TABLE_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = "_".join(columns[:3]) if columns else "all_columns"
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:72]
    filename = f"{TABLE_EXPORT_CONTEXT}_{TABLE_EXPORT_COUNTER:03d}_{stem}.csv"
    path = TABLE_EXPORT_DIR / filename
    frame.to_csv(path, index=False)
    href = f"data/table_exports/{filename}"
    return (
        f'<p class="table-download">完整表：<a href="{href}" download>下载 {escape(filename)}</a> '
        f'（{len(frame):,} 行）<br><code>{escape(str(path))}</code></p>'
    )


def mutation_count(value):
    text = str(value)
    if text.lower() in {"wt", "wild-type", "negative", "nan"}:
        return 0
    return text.count(",") + 1


def table_html(frame, columns=None, limit=30):
    if columns is not None:
        columns = [column for column in columns if column in frame]
        frame = frame[columns]
    full = frame.copy()
    display = full.head(limit).copy()
    for column in display.select_dtypes(include=["float"]).columns:
        display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
    return display.to_html(index=False, classes="data", border=0, escape=True) + table_download_html(full, list(full.columns))


def readable_candidate_section(group, title, description):
    directory = READABLE / group
    index = pd.read_csv(directory / "readable_candidate_file_index.csv")
    links = "".join(
        f'<li><a href="../../candidates/readable_by_task/{group}/{escape(row.filename)}" download>'
        f'{escape(row.task)}</a>（{int(row.rows):,} 条，{int(row.columns)} 列；{escape(row.models)}）</li>'
        for row in index.itertuples(index=False)
    )
    numbering_note = (
        "<div class=\"warn\"><b>EYFP 编号：</b>突变名沿用实验编号，不计完整序列 N 端的 KIEELE 六个残基；"
        "完整序列坐标 = 突变编号 + 6。TEM1 不存在该偏移。</div>"
        if group.startswith("EYFP") else ""
    )
    return f"""
<h2>{escape(title)}</h2>
<div class="note">{escape(description)}</div>
<div class="note"><b>湿试验优先级：</b><code>wetlab_priority_score</code> 越高越优先。任务内评分由目标表型强度 70%、两模型一致性 20% 和较少突变位点 10% 构成；Km 按越低越好，其余表型按越高越好。每个 CSV 已按该分数降序排列，分数只用于同一任务内部比较。</div>
{numbering_note}
{table_html(index, ["task", "rows", "columns", "models", "top_wetlab_priority_score", "filename"], 40)}
<ul>{links}</ul>
<p><a href="../../candidates/readable_by_task/README_zh.md">查看湿试验字段说明</a>。原始宽表继续保留在 <code>candidates/by_task/</code>，仅供模型审计。</p>
"""


def task_package_section(group):
    index = pd.read_csv(PACKAGES / "task_package_index.csv")
    view = index[index.group.eq(group)].copy().sort_values("task")
    if view.empty:
        return ""
    links = []
    for row in view.itertuples(index=False):
        base = f"../../candidates/wetlab_task_packages/{group}/{row.task}"
        links.append(
            f"<tr><td>{escape(row.task)}</td>"
            f"<td>{int(row.unfiltered_rows)}</td><td>{int(row.signal_filtered_rows)}</td>"
            f"<td>{int(row.signal_filtered_shortfall_to_500)}</td>"
            f'<td><a href="{base}/unfiltered_compact.csv" download>未过滤简约</a></td>'
            f'<td><a href="{base}/signal_peptide_filtered_compact.csv" download>过滤简约</a></td>'
            f'<td><a href="{base}/unfiltered_all_conditions.csv" download>未过滤全条件</a></td>'
            f'<td><a href="{base}/signal_peptide_filtered_all_conditions.csv" download>过滤全条件</a></td></tr>'
        )
    rule = (
        "EYFP 按结构完整序列连续 N 端 mean pLDDT <70 得到 1–10 位；扣除固定 KIEELE 六位编号偏移后，排除候选突变编号 1–4。"
        if group.startswith("EYFP")
        else "TEM1 排除 1–24 位突变；24 位为 H，且结构连续 N 端 mean pLDDT <70 的区间同样为 1–24。"
    )
    return f"""
<h2>信号肽过滤与全条件预测版本</h2>
<div class="note">{escape(rule)}每个任务最多输出 500 条；严格候选不足时保留全部并显示真实缺口，不用低置信候选补数。全条件表把目标条件放在最前，其他温度或 pH 按数值顺序排列。</div>
<table class="data"><thead><tr><th>任务</th><th>未过滤</th><th>过滤后</th><th>距500缺口</th><th colspan="4">下载</th></tr></thead><tbody>{''.join(links)}</tbody></table>
<p><a href="../../candidates/wetlab_task_packages/README_zh.md">查看全部任务、信号肽规则与列说明</a>；<a href="../../candidates/wetlab_task_packages.zip" download>下载全部任务 ZIP</a>；<a href="../../candidates/wetlab_task_packages/task_package_index.csv" download>下载机器可读索引</a>；<a href="../../candidates/wetlab_task_packages/signal_peptide_exclusion_audit.csv" download>下载被排除突变审计</a></p>
"""


def task_family(task):
    if task.startswith("EYFP_pH"):
        return "EYFP_pH"
    if task.startswith("EYFP_temp"):
        return "EYFP_temperature_fitness"
    if task == "EYFP_45C_adj_melting_temperature":
        return "EYFP_Tm"
    if task.startswith("TEM1_temp") and "Vmax" in task:
        return "TEM1_temperature_Vmax"
    if task.startswith("TEM1_temp") and "Km" in task:
        return "TEM1_temperature_Km"
    if task.startswith("TEM1_temp") and "Cata" in task:
        return "TEM1_temperature_Cata"
    if task.startswith("TEM1_metal") and "Vmax" in task:
        return "TEM1_metal_Vmax"
    if task.startswith("TEM1_metal") and "Km" in task:
        return "TEM1_metal_Km"
    return "other"


def selected_metrics():
    decisions = pd.read_csv(TOP2 / "top2_selected_training_size.csv")
    results = pd.read_csv(TOP2 / "top2_8k_16k_results.csv")
    selected = decisions.merge(
        results,
        left_on=["task", "model", "selected_train_size"],
        right_on=["task", "model", "train_size"],
        how="left",
        validate="one_to_one",
    )
    selected["family"] = selected.task.map(task_family)
    return decisions, selected


def top2_mutation_reliability(decisions):
    extended = pd.read_csv(TOP2 / "top2_8k_16k_validation_predictions.csv.gz")
    chosen_size = decisions.set_index(["task", "model"]).selected_train_size.to_dict()
    keep = [
        int(row.train_size) == int(chosen_size.get((row.task, row.model), -1))
        for row in extended.itertuples(index=False)
    ]
    extended = extended.loc[keep].copy()
    extended["source"] = "selected_8k_or_16k_top2_refit"

    fallback = pd.read_csv(BASE / "results/all_tasks_8k_validation_predictions.csv.gz")
    top2_pairs = set(zip(decisions.task, decisions.model))
    fallback = fallback[
        [(task, model) in top2_pairs for task, model in zip(fallback.task, fallback.model)]
    ].copy()
    covered = set(zip(extended.task, extended.model))
    fallback = fallback[
        [(task, model) not in covered for task, model in zip(fallback.task, fallback.model)]
    ].copy()
    fallback["source"] = "fixed_8k_top2_fallback"
    predictions = pd.concat([extended, fallback], ignore_index=True, sort=False)
    predictions["mutation_count"] = predictions.genotype.map(mutation_count)
    predictions["family"] = predictions.task.map(task_family)

    rows = []
    for keys, frame in predictions[predictions.family.ne("other")].groupby(
        ["family", "task", "model", "mutation_count", "source"], sort=True
    ):
        if len(frame) < 50 or frame.label.nunique() < 3:
            continue
        rows.append({
            "family": keys[0],
            "task": keys[1],
            "model": keys[2],
            "mutation_count": int(keys[3]),
            "source": keys[4],
            "n": len(frame),
            "spearman": float(spearmanr(frame.label, frame.prediction).statistic),
        })
    by_task = pd.DataFrame(rows)
    summary = by_task.groupby(["family", "model", "mutation_count"]).agg(
        tasks=("task", "nunique"),
        n=("n", "sum"),
        mean_spearman=("spearman", "mean"),
        median_spearman=("spearman", "median"),
        minimum_spearman=("spearman", "min"),
    ).reset_index()
    count_status = summary.groupby(["family", "mutation_count"]).agg(
        models=("model", "nunique"),
        minimum_model_median_spearman=("median_spearman", "min"),
        mean_model_median_spearman=("median_spearman", "mean"),
    ).reset_index()
    count_status["passes_rho_0.50"] = count_status.minimum_model_median_spearman.ge(THRESHOLD)
    by_task.to_csv(DATA / "top2_mutation_count_spearman_by_task.csv", index=False)
    summary.to_csv(DATA / "top2_mutation_count_spearman_summary.csv", index=False)
    count_status.to_csv(DATA / "top2_mutation_count_reliability_status.csv", index=False)
    return by_task, summary, count_status


def audit_metal_v2_lineage():
    top_manifest = pd.read_csv(TOP2 / "conditioned_training_manifest_16k.csv.gz", low_memory=False)
    top_manifest = top_manifest[top_manifest.task.str.startswith("TEM1_metal")].copy()
    v2_manifest = pd.read_csv(BASE / "metal_v2/manifest.csv.gz", low_memory=False)
    keys = ["task", "variant_id", "label", "split", "train_rank", "activity", "genotype"]
    left = top_manifest[keys].sort_values(["task", "variant_id"]).reset_index(drop=True)
    right = v2_manifest[keys].sort_values(["task", "variant_id"]).reset_index(drop=True)
    manifest_checks = {}
    for column in keys:
        if column == "label":
            matched = np.allclose(left[column].to_numpy(float), right[column].to_numpy(float), equal_nan=True)
        else:
            matched = left[column].fillna("__NA__").astype(str).equals(
                right[column].fillna("__NA__").astype(str)
            )
        manifest_checks[column] = bool(matched)

    result_frames = []
    for path in sorted((BASE / "metal_v2/results").glob("*.csv")):
        if not path.name.endswith("_predictions.csv"):
            result_frames.append(pd.read_csv(path))
    v2_results = pd.concat(result_frames, ignore_index=True)
    v2_results = v2_results[v2_results.train_size.eq(8000)].copy()
    top_results = pd.read_csv(TOP2 / "top2_8k_16k_results.csv")
    top_results = top_results[top_results.task.str.startswith("TEM1_metal")].copy()
    comparison = top_results.merge(
        v2_results,
        on=["task", "model", "train_size"],
        suffixes=("_top", "_v2"),
        validate="one_to_one",
    )
    metric_pairs = {
        "test_spearman": ("test_spearman", "spearman"),
        "test_rmse": ("test_rmse", "rmse"),
        "test_mae": ("test_mae", "mae"),
        "validation_spearman": ("validation_spearman_top", "validation_spearman_v2"),
        "validation_rmse": ("validation_rmse_top", "validation_rmse_v2"),
        "validation_mae": ("validation_mae_top", "validation_mae_v2"),
        "best_alpha": ("best_alpha_top", "best_alpha_v2"),
    }
    metric_checks = {
        name: bool(np.allclose(comparison[left_name], comparison[right_name], equal_nan=True))
        for name, (left_name, right_name) in metric_pairs.items()
    }

    candidate_predictions = pd.read_csv(STEERING / "top2_steered_candidate_predictions_final.csv.gz")
    candidate_predictions = candidate_predictions[candidate_predictions.task.str.startswith("TEM1_metal")]
    signatures = candidate_predictions[["task", "model", "train_size", "validation_rmse"]].drop_duplicates()
    signature_check = signatures.merge(
        top_results[["task", "model", "train_size", "validation_rmse"]],
        on=["task", "model", "train_size"],
        suffixes=("_candidate", "_v2"),
        validate="one_to_one",
    )
    signatures_match = bool(np.allclose(
        signature_check.validation_rmse_candidate,
        signature_check.validation_rmse_v2,
        equal_nan=True,
    ))
    audit = {
        "candidate_training_source": "/home/admin1/github/PLM/test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv",
        "assay_concentration_interpretation": "1 mM, confirmed by the user; concentration is not encoded as a source column",
        "metal_v2_manifest_rows": int(len(v2_manifest)),
        "top2_manifest_metal_rows": int(len(top_manifest)),
        "manifest_columns_exact_match": manifest_checks,
        "manifest_all_checked_columns_match": bool(all(manifest_checks.values())),
        "top2_result_metrics_exactly_match_metal_v2": metric_checks,
        "all_result_metrics_match": bool(all(metric_checks.values())),
        "candidate_head_validation_rmse_signatures_match_v2": signatures_match,
        "legacy_independent_assay_path": "/home/admin1/program/structure_SAE/integrated_wetlab_sae/data/TEM1/v1",
        "legacy_independent_assay_used_for_top2_steering": False,
        "legacy_note": "The 100 uM/1 mM activity workbooks are retained only as a legacy independent-assay appendix.",
    }
    if not (
        audit["manifest_all_checked_columns_match"]
        and audit["all_result_metrics_match"]
        and audit["candidate_head_validation_rmse_signatures_match_v2"]
    ):
        raise RuntimeError(f"TEM1 metal v2 lineage audit failed: {audit}")
    (DATA / "TEM1_metal_v2_lineage_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n"
    )
    comparison.to_csv(DATA / "TEM1_metal_v2_top2_metric_lineage.csv", index=False)
    return audit


def audit_candidates(by_task):
    steering = pd.read_csv(STEERING / "top2_steered_candidates_final_enriched.csv", low_memory=False)
    task_count_min = by_task.groupby(["task", "mutation_count"]).spearman.min().to_dict()

    def component_minimum(tasks, count):
        values = [task_count_min.get((task, int(count)), np.nan) for task in tasks]
        return float(np.nanmin(values)) if values and not all(pd.isna(value) for value in values) else np.nan

    eyfp_temperature = steering[steering.objective.eq("EYFP_45C_high_fitness_high_Tm")].copy()
    eyfp_tasks = ["EYFP_temp_45_fitness", "EYFP_45C_adj_melting_temperature"]
    eyfp_temperature["minimum_component_task_spearman"] = [
        component_minimum(eyfp_tasks, count) for count in eyfp_temperature.mutation_count
    ]
    eyfp_temperature["mutation_reliability_status"] = np.where(
        eyfp_temperature.minimum_component_task_spearman.ge(THRESHOLD),
        "recommended_all_component_tasks_rho_ge_0.50",
        "unsupported_component_task_rho_below_0.50",
    )

    tem1_temperature = steering[
        steering.objective.str.contains(r"TEM1_(?:all_temperature|\d+C_high_Vmax)", regex=True)
    ].copy()
    def temperature_tasks(objective):
        match = re.fullmatch(r"TEM1_(\d+)C_high_Vmax_low_Km", objective)
        if match:
            temperature = match.group(1)
            return [
                f"TEM1_temp_{temperature}_log10Vmax_median",
                f"TEM1_temp_{temperature}_log10Km_median",
            ]
        return [f"TEM1_temp_{temperature}_log10Vmax_median" for temperature in (20, 25, 30, 35, 40, 42)]

    tem1_temperature["minimum_component_task_spearman"] = [
        component_minimum(temperature_tasks(objective), count)
        for objective, count in zip(tem1_temperature.objective, tem1_temperature.mutation_count)
    ]
    tem1_temperature["mutation_reliability_status"] = np.where(
        tem1_temperature.minimum_component_task_spearman.ge(THRESHOLD),
        "recommended_all_component_tasks_rho_ge_0.50",
        "not_recommended_component_task_rho_below_0.50",
    )

    tem1_metal = steering[steering.objective.str.contains(r"TEM1_(?:Fe|Ni)_(?:activation|inhibition)", regex=True)].copy()
    def metal_tasks(objective):
        ion = objective.split("_")[1]
        return [f"TEM1_metal_{ion}_log10Vmax_median", "TEM1_metal_Noion_log10Vmax_median"]

    tem1_metal["minimum_component_task_spearman"] = [
        component_minimum(metal_tasks(objective), count)
        for objective, count in zip(tem1_metal.objective, tem1_metal.mutation_count)
    ]
    tem1_metal["mutation_reliability_status"] = np.select(
        [
            tem1_metal.minimum_component_task_spearman.ge(THRESHOLD) & tem1_metal.mutation_count.le(5),
            tem1_metal.minimum_component_task_spearman.ge(THRESHOLD) & tem1_metal.mutation_count.eq(6),
        ],
        ["recommended_core_1_to_5", "boundary_at_6_mutations"],
        default="unsupported_component_task_rho_below_0.50",
    )
    tem1_metal["recommendation_status"] = np.select(
        [
            tem1_metal.strict_pass & tem1_metal.mutation_reliability_status.eq("recommended_core_1_to_5"),
            tem1_metal.strict_pass & tem1_metal.mutation_reliability_status.eq("boundary_at_6_mutations"),
            tem1_metal.selection_tier.eq("directional") & tem1_metal.mutation_reliability_status.eq("recommended_core_1_to_5"),
        ],
        ["strict_core", "strict_but_reliability_boundary", "directional_core"],
        default="exploratory_or_unsupported",
    )

    legacy = pd.read_csv(CANDIDATES / "TEM1_metal_unvalidated_model_proposals.csv")
    legacy["mutation_reliability_status"] = np.select(
        [legacy.mutation_count.le(5), legacy.mutation_count.eq(6)],
        ["within_core_limit_but_legacy_model", "boundary_at_6_mutations_legacy_model"],
        default="excluded_above_v2_reliability_limit",
    )
    legacy["data_source_status"] = "legacy_independent_assay_not_v2"

    ph = pd.read_csv(CANDIDATES / "multimodel_crossvalidated_high_activity_candidates.csv")
    ph = ph[ph.family.eq("EYFP_pH")].copy()
    ph_tasks = sorted(by_task.loc[by_task.family.eq("EYFP_pH"), "task"].unique())
    ph["minimum_component_task_spearman"] = [component_minimum(ph_tasks, count) for count in ph.mutation_count]
    ph["mutation_reliability_status"] = np.where(
        ph.minimum_component_task_spearman.ge(THRESHOLD),
        "within_all_component_tasks_rho_limit",
        "excluded_component_task_rho_below_0.50",
    )
    ph["generation_status"] = "legacy_three_model_pool_not_new_top2_steering"

    outputs = {
        "EYFP_pH_candidate_mutation_audit.csv": ph,
        "EYFP_temperature_top2_candidate_mutation_audit.csv": eyfp_temperature,
        "TEM1_temperature_top2_candidate_mutation_audit.csv": tem1_temperature,
        "TEM1_metal_top2_candidate_mutation_audit.csv": tem1_metal,
        "TEM1_metal_legacy_model_proposal_mutation_audit.csv": legacy,
    }
    for name, frame in outputs.items():
        frame.to_csv(DATA / name, index=False)
    return ph, eyfp_temperature, tem1_temperature, tem1_metal, legacy


def save_performance_plot(metrics, families, path, title):
    frame = metrics[metrics.family.isin(families)].copy()
    view = frame.groupby("task").agg(test_spearman=("test_spearman", "mean")).sort_values("test_spearman")
    height = max(4.2, 0.33 * len(view) + 1.8)
    fig, ax = plt.subplots(figsize=(11, height))
    colors = ["#27857b" if value >= 0.6 else "#d49a35" if value >= 0.4 else "#c85b56" for value in view.test_spearman]
    ax.barh([name.replace("EYFP_", "").replace("TEM1_", "") for name in view.index], view.test_spearman, color=colors)
    ax.axvline(0.5, color="#555555", linestyle="--", linewidth=1)
    ax.set_xlim(min(0, float(view.test_spearman.min()) - 0.05), 1.0)
    ax.set_xlabel("Mean top2 test Spearman")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_reliability_plot(summary, families, path, title):
    families = [family for family in families if family in set(summary.family)]
    fig, axes = plt.subplots(1, len(families), figsize=(6.0 * len(families), 4.8), squeeze=False)
    for ax, family in zip(axes[0], families):
        frame = summary[summary.family.eq(family)]
        for model, block in frame.groupby("model"):
            block = block.sort_values("mutation_count")
            ax.plot(block.mutation_count, block.median_spearman, marker="o", linewidth=1.8, label=model)
        ax.axhline(THRESHOLD, color="#c85b56", linestyle="--", linewidth=1)
        lower = min(-0.2, float(frame.median_spearman.min()) - 0.05)
        ax.set_ylim(lower, 1)
        ax.set_xlabel("Mutation count")
        ax.set_ylabel("Median validation Spearman")
        ax.set_title(family.replace("_", " "))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_candidate_count_plot(frame, status_column, path, title):
    counts = frame.groupby(["mutation_count", status_column]).size().unstack(fill_value=0).sort_index()
    colors = ["#27857b", "#d49a35", "#c85b56", "#6f7c8a", "#7a5a91"]
    ax = counts.plot(kind="bar", stacked=False, figsize=(10, 5.2), color=colors[: len(counts.columns)])
    positive = counts.to_numpy()[counts.to_numpy() > 0]
    if len(positive) and positive.max() / positive.min() >= 50:
        ax.set_yscale("log")
        ax.set_ylabel("Candidate records (log scale)")
    for container in ax.containers:
        labels = [f"{int(bar.get_height())}" if bar.get_height() > 0 else "" for bar in container]
        ax.bar_label(container, labels=labels, padding=2, fontsize=8)
    ax.set_xlabel("Mutation count")
    if ax.get_yscale() != "log":
        ax.set_ylabel("Candidate records")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="y", alpha=0.2)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=180)
    plt.close(ax.figure)


def save_single_condition_counts(frame, path, title):
    view = frame.sort_values("exported")
    labels = [task.replace("EYFP_", "").replace("TEM1_", "") for task in view.task]
    fig, ax = plt.subplots(figsize=(11, max(4.2, 0.34 * len(view) + 1.8)))
    ax.barh(labels, view.strict_hits, color="#c8d7d4", label="Strict qualifying pool")
    ax.barh(labels, view.exported, color="#27857b", label="Exported")
    for index, value in enumerate(view.exported):
        ax.text(value, index, f" {int(value)}", va="center", fontsize=8)
    ax.set_xlabel("Candidate count")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def single_condition_top(frame):
    rows = []
    for record in frame.itertuples(index=False):
        data = pd.read_csv(SINGLE / record.filename).head(2)
        if data.empty:
            continue
        data = data[[
            "task", "variant", "mutation_count", "WT_anchored_top2_min",
            "experimental_WT", "minimum_model_margin", "mutation_count_spearman",
        ]].copy()
        rows.append(data)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def diagnostic_gallery(task_index, task_prefixes):
    mask = pd.Series(False, index=task_index.index)
    for prefix in task_prefixes:
        if prefix.endswith("$"):
            mask |= task_index.task.eq(prefix[:-1])
        else:
            mask |= task_index.task.str.startswith(prefix)
    rows = []
    for record in task_index[mask].sort_values("task").itertuples(index=False):
        rows.append(
            f'<details><summary>{escape(record.task)}</summary>'
            f'<img src="../images/task_diagnostics/{escape(record.image)}" alt="{escape(record.task)} diagnostics"></details>'
        )
    return "".join(rows)


def page(title, subtitle, body):
    nav = (
        '<nav><a href="EYFP_pH_report_zh.html">EYFP pH</a>'
        '<a href="EYFP_temperature_report_zh.html">EYFP 温度</a>'
        '<a href="TEM1_temperature_report_zh.html">TEM1 温度</a>'
        '<a href="TEM1_metal_report_zh.html">TEM1 金属离子</a>'
        '<a href="../conditioned_plm_report_zh.html">完整总报告</a></nav>'
    )
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{escape(title)}</title>
<style>body{{font-family:Arial,"Microsoft YaHei",sans-serif;margin:0;background:#edf1f4;color:#1d2939}}main{{max-width:1200px;margin:auto;background:white;padding:32px 44px}}nav{{display:flex;gap:16px;flex-wrap:wrap;padding-bottom:18px;border-bottom:1px solid #d7dee5}}a{{color:#1769aa}}h1,h2,h3{{color:#17324d}}h2{{border-bottom:2px solid #27857b;padding-bottom:6px;margin-top:34px}}.note,.warn,.critical{{padding:12px 15px;margin:14px 0}}.note{{background:#edf7f5;border-left:4px solid #27857b}}.warn{{background:#fff4e5;border-left:4px solid #d49a35}}.critical{{background:#fdecec;border-left:4px solid #c85b56}}table.data{{border-collapse:collapse;width:100%;font-size:12px;display:block;overflow-x:auto}}table.data th,table.data td{{padding:6px 8px;border-bottom:1px solid #ddd;text-align:left;white-space:nowrap}}table.data th{{background:#eef2f6}}.table-download{{font-size:12px;color:#59636e;margin:5px 0 18px}}.table-download code{{white-space:normal;word-break:break-all;background:#eef2f6;padding:2px 4px}}img{{width:100%;margin:10px 0 22px}}details{{border:1px solid #d7dee5;margin:9px 0;padding:0 13px}}summary{{cursor:pointer;font-weight:600;padding:11px 0}}</style></head>
<body><main>{nav}<h1>{escape(title)}</h1><p>{escape(subtitle)}</p>{body}</main></body></html>"""


def write_reports(metrics, reliability, task_index, ph, eyfp_temp, tem1_temp, tem1_metal, legacy, lineage, single_index):
    single_ph = single_index[single_index.task.str.startswith("EYFP_pH_")].copy()
    single_eyfp_temp = single_index[single_index.task.str.startswith("EYFP_temp_")].copy()
    single_tem1_temp = single_index[single_index.task.str.startswith("TEM1_temp_")].copy()
    single_metal = single_index[single_index.task.str.startswith("TEM1_metal_")].copy()
    save_performance_plot(metrics, ["EYFP_pH"], IMAGES / "eyfp_ph_top2_performance.png", "EYFP pH top2 performance")
    save_reliability_plot(reliability, ["EYFP_pH"], IMAGES / "eyfp_ph_mutation_reliability.png", "EYFP pH mutation-count reliability")
    save_candidate_count_plot(ph, "mutation_reliability_status", IMAGES / "eyfp_ph_candidate_counts.png", "EYFP pH candidate mutation audit")
    save_single_condition_counts(single_ph, IMAGES / "eyfp_ph_single_condition_counts.png", "EYFP pH single-condition candidates")

    save_performance_plot(metrics, ["EYFP_temperature_fitness", "EYFP_Tm"], IMAGES / "eyfp_temperature_top2_performance.png", "EYFP temperature top2 performance")
    save_reliability_plot(reliability, ["EYFP_temperature_fitness", "EYFP_Tm"], IMAGES / "eyfp_temperature_mutation_reliability.png", "EYFP temperature mutation-count reliability")
    save_candidate_count_plot(eyfp_temp, "mutation_reliability_status", IMAGES / "eyfp_temperature_candidate_counts.png", "EYFP temperature candidate mutation audit")
    save_single_condition_counts(single_eyfp_temp, IMAGES / "eyfp_temperature_single_condition_counts.png", "EYFP temperature single-condition candidates")

    tem1_temp_families = ["TEM1_temperature_Vmax", "TEM1_temperature_Km", "TEM1_temperature_Cata"]
    save_performance_plot(metrics, tem1_temp_families, IMAGES / "tem1_temperature_top2_performance.png", "TEM1 temperature top2 performance")
    save_reliability_plot(reliability, tem1_temp_families, IMAGES / "tem1_temperature_mutation_reliability.png", "TEM1 temperature mutation-count reliability")
    save_candidate_count_plot(tem1_temp, "mutation_reliability_status", IMAGES / "tem1_temperature_candidate_counts.png", "TEM1 temperature candidate mutation audit")
    save_single_condition_counts(single_tem1_temp, IMAGES / "tem1_temperature_single_condition_counts.png", "TEM1 temperature single-condition candidates")

    save_performance_plot(metrics, ["TEM1_metal_Vmax", "TEM1_metal_Km"], IMAGES / "tem1_metal_top2_performance.png", "TEM1 metal v2 top2 performance")
    save_reliability_plot(reliability, ["TEM1_metal_Vmax", "TEM1_metal_Km"], IMAGES / "tem1_metal_mutation_reliability.png", "TEM1 metal v2 mutation-count reliability")
    save_candidate_count_plot(tem1_metal, "recommendation_status", IMAGES / "tem1_metal_candidate_counts.png", "TEM1 metal v2 candidate reliability tiers")
    save_single_condition_counts(single_metal, IMAGES / "tem1_metal_single_condition_counts.png", "TEM1 metal v2 single-condition candidates")

    ph_metrics = metrics[metrics.family.eq("EYFP_pH")].sort_values(["task", "model"])
    ph_recommended = ph[ph.mutation_reliability_status.eq("within_all_component_tasks_rho_limit")].sort_values(
        "minimum_crossmodel_vmax_or_activity_margin", ascending=False
    )
    set_table_export_context("EYFP_pH_report")
    ph_body = f"""
<div class="note"><b>突变数结论：</b>按当前任务 top2 模型重新计算，家族中位数在 4 点仍约为 0.56，但 pH 4.5 等具体任务的四点相关性已经低于 0.50。多 pH 目标必须让所有组成任务通过，因此只把 1–3 点候选保留在可靠推荐层，4 点及以上排除。</div>
<h2>模型评分</h2>{table_html(ph_metrics, ["task","model","selected_train_size","test_spearman","test_rmse","test_mae"], 40)}
<img src="images/eyfp_ph_top2_performance.png" alt="EYFP pH top2 performance">
<h2>突变数可靠性</h2><img src="images/eyfp_ph_mutation_reliability.png" alt="EYFP pH mutation reliability">
<img src="images/eyfp_ph_candidate_counts.png" alt="EYFP pH candidate counts">
<h2>候选说明</h2><div class="warn">当前 pH 候选来自此前三模型共识池，并非本轮新 top2 steering。这里仅完成突变数复核，不把它们重新表述为 top2 新生成结果。</div>
{table_html(ph_recommended, ["objective","variant","mutation_count","minimum_crossmodel_vmax_or_activity_margin","minimum_component_task_spearman","mutation_reliability_status"], 30)}
<p><a href="data/EYFP_pH_candidate_mutation_audit.csv">下载候选突变数审计</a></p>
<h2>逐 pH 单条件高 fitness</h2><p>pH 4.5、5、6、7、8、9、9.5 已分别独立筛选；每个候选均由当前 top2 模型复核，并提供原始预测、模型 WT、WT 锚定预测和实验 WT。</p>
<img src="images/eyfp_ph_single_condition_counts.png" alt="EYFP pH single condition counts">
{table_html(single_ph,["task","strict_hits","exported","filename"],20)}
{table_html(single_condition_top(single_ph),["task","variant","mutation_count","WT_anchored_top2_min","experimental_WT","minimum_model_margin","mutation_count_spearman"],20)}
<p><a href="../../candidates/by_task/single_condition/README_columns_zh.md">模型审计宽表与完整字段说明</a></p>
{readable_candidate_section("EYFP_pH", "交付湿试验的 EYFP pH 精简 CSV", "每个 pH 或多 pH 目标单独一个 CSV，只包含突变、突变数、完整突变序列、SaProt/DPLM2 预测及模型绝对差。")}
{task_package_section("EYFP_pH")}
<h2>任务诊断图</h2>{diagnostic_gallery(task_index,["EYFP_pH_"])}
"""
    (OUT / "EYFP_pH_report_zh.html").write_text(page("EYFP pH 模型与候选报告", "覆盖不同 pH fitness、top2 评分、突变数可靠性和候选审计。", ph_body))

    eyfp_metrics = metrics[metrics.family.isin(["EYFP_temperature_fitness", "EYFP_Tm"])].sort_values(["task", "model"])
    eyfp_42_detailed = pd.read_csv(
        CANDIDATES / "by_task/EYFP_42C_high_fitness_high_Tm_candidates.csv", low_memory=False
    )
    eyfp_42_readable = pd.read_csv(
        READABLE / "EYFP_temperature/EYFP_42C_high_fitness_high_Tm_readable.csv"
    )
    eyfp_45_readable = pd.read_csv(
        READABLE / "EYFP_temperature/EYFP_45C_high_fitness_high_Tm_readable.csv"
    )
    eyfp_42_counts = (
        eyfp_42_detailed.groupby("mutation_count").size().rename("strict_candidates").reset_index()
    )
    set_table_export_context("EYFP_temperature_report")
    eyfp_body = f"""
<div class="note"><b>突变数结论：</b>新增 318 条 EYFP 42°C 高 fitness + 高 Tm 严格候选，包含 10 条单点、191 条双点、89 条三点和 28 条四点；原 45°C 联合任务保留 1,390 条 2–4 点候选。两个任务均限制到最多 4 点以降低上位性风险。</div>
<h2>模型评分</h2>{table_html(eyfp_metrics, ["task","model","selected_train_size","test_spearman","test_rmse","test_mae"], 40)}
<img src="images/eyfp_temperature_top2_performance.png" alt="EYFP temperature top2 performance">
<h2>突变数可靠性</h2><img src="images/eyfp_temperature_mutation_reliability.png" alt="EYFP temperature mutation reliability">
<img src="images/eyfp_temperature_candidate_counts.png" alt="EYFP temperature candidate counts">
<h2>42°C 高 fitness + 高 Tm 严格候选</h2>
<p>本任务使用 42°C fitness 的 8k SaProt-650M/DPLM-2-650M 回归头，并复用 Tm 的 16k SaProt-650M/DPLM-2-650M 回归头。硬门槛为两个模型的 fitness 相对各自 WT 均至少 +0.05、Tm 均至少 +1°C、预测在实验标签外扩 10% 范围内、逐突变数最低 Spearman ≥0.50，并排除实验已测组合和包含已知 42°C 低/失活或不增稳单点的组合。</p>
{table_html(eyfp_42_counts, ["mutation_count","strict_candidates"], 10)}
{table_html(eyfp_42_readable, ["mutation","mutation_count","predicted_42C_fitness_saprot_650m","predicted_42C_fitness_dplm2_650m","abs_model_difference_42C_fitness","predicted_45C_adj_melting_temperature_saprot_650m","predicted_45C_adj_melting_temperature_dplm2_650m","abs_model_difference_45C_adj_melting_temperature","wetlab_priority_score"], 30)}
<p><a href="../../candidates/readable_by_task/EYFP_temperature/EYFP_42C_high_fitness_high_Tm_readable.csv" download>下载 42°C 湿试验精简 CSV（318 条）</a>；<a href="../../candidates/by_task/EYFP_42C_high_fitness_high_Tm_candidates.csv" download>下载模型审计宽表</a></p>
<h2>45°C 高 fitness + 高 Tm 严格候选</h2>
{table_html(eyfp_45_readable, ["mutation","mutation_count","predicted_45C_fitness_saprot_650m","predicted_45C_fitness_dplm2_650m","abs_model_difference_45C_fitness","predicted_45C_adj_melting_temperature_saprot_650m","predicted_45C_adj_melting_temperature_dplm2_650m","abs_model_difference_45C_adj_melting_temperature","wetlab_priority_score"], 30)}
<p><a href="../../candidates/readable_by_task/EYFP_temperature/EYFP_45C_high_fitness_high_Tm_readable.csv" download>下载 45°C 湿试验精简 CSV（1,390 条）</a>；<a href="../../candidates/by_task/EYFP_45C_high_fitness_high_Tm_candidates.csv" download>下载模型审计宽表</a></p>
<h2>逐温度单条件高 fitness</h2><p>15、20、25、30、35、40、42、45°C 均已有独立候选。25/30/35°C 使用定向新组合并重新提取完整序列的 SaProt/DPLM2 嵌入；WT 锚定只校正模型截距，不改变相对 WT 的双模型 +0.05 门槛。</p>
<img src="images/eyfp_temperature_single_condition_counts.png" alt="EYFP temperature single condition counts">
{table_html(single_eyfp_temp,["task","strict_hits","exported","filename"],20)}
{table_html(single_condition_top(single_eyfp_temp),["task","variant","mutation_count","WT_anchored_top2_min","experimental_WT","minimum_model_margin","mutation_count_spearman"],20)}
<p><a href="../../candidates/by_task/single_condition/README_columns_zh.md">模型审计宽表与完整字段说明</a></p>
{readable_candidate_section("EYFP_temperature", "交付湿试验的 EYFP 温度精简 CSV", "高 Tm + 42°C 或 45°C 高荧光分别独立成表，只保留突变、突变数、完整序列、两个 PLM 的 Tm/fitness 预测、两项模型差和湿试验优先级；各单温度任务也分别独立导出。")}
{task_package_section("EYFP_temperature")}
<h2>任务诊断图</h2>{diagnostic_gallery(task_index,["EYFP_temp_","EYFP_45C_adj_melting_temperature$"])}
"""
    (OUT / "EYFP_temperature_report_zh.html").write_text(page("EYFP 温度、fitness 与 Tm 报告", "覆盖各温度 fitness、42/45°C 高 fitness + 高 Tm 联合目标与突变数复核。", eyfp_body))

    temp_metrics = metrics[metrics.family.isin(tem1_temp_families)].sort_values(["task", "model"])
    temp_recommended = tem1_temp[tem1_temp.mutation_reliability_status.str.startswith("recommended")].sort_values(
        ["selection_tier", "minimum_standardized_margin"], ascending=[True, False]
    )
    temp_status = tem1_temp.groupby(["objective", "mutation_count", "mutation_reliability_status"]).size().rename("candidates").reset_index()
    set_table_export_context("TEM1_temperature_report")
    tem1_temp_body = f"""
<div class="note"><b>突变数结论：</b>TEM1 温度 Vmax 在 1–6 点范围内保持可用，7 点在部分温度开始跌破 0.50；当前 steering 未超过 6 点。Km 必须逐温度判断：20/25/30°C 的双突变相关性低于 0.50，而 35/40/42°C 的双突变仍通过。候选现按其具体温度的 Vmax 与 Km 两个组成任务同时复核，不再用统一突变数上限替代任务检查。</div>
<h2>模型评分</h2>{table_html(temp_metrics, ["task","model","selected_train_size","test_spearman","test_rmse","test_mae"], 80)}
<img src="images/tem1_temperature_top2_performance.png" alt="TEM1 temperature top2 performance">
<h2>突变数可靠性</h2><img src="images/tem1_temperature_mutation_reliability.png" alt="TEM1 temperature mutation reliability">
<img src="images/tem1_temperature_candidate_counts.png" alt="TEM1 temperature candidate counts">
{table_html(temp_status, ["objective","mutation_count","mutation_reliability_status","candidates"], 80)}
<h2>复核后推荐候选</h2>{table_html(temp_recommended, ["objective","variant","mutation_count","selection_tier","predicted_vmax_min","vmax_margin_min","predicted_km_max","low_km_margin_min","minimum_component_task_spearman","mutation_reliability_status"], 40)}
<p><a href="data/TEM1_temperature_top2_candidate_mutation_audit.csv">下载候选突变数审计</a></p>
<h2>逐温度单条件高 Vmax / 高 Cata</h2><p>20、25、30、35、40、42°C 的 Vmax 与 Cata 均分别建立单条件目标，共 12 个任务。</p>
<img src="images/tem1_temperature_single_condition_counts.png" alt="TEM1 temperature single condition counts">
{table_html(single_tem1_temp,["task","strict_hits","exported","filename"],30)}
{table_html(single_condition_top(single_tem1_temp),["task","variant","mutation_count","WT_anchored_top2_min","experimental_WT","minimum_model_margin","mutation_count_spearman"],30)}
<p><a href="../../candidates/by_task/single_condition/README_columns_zh.md">模型审计宽表与完整字段说明</a></p>
{readable_candidate_section("TEM1_temperature", "交付湿试验的 TEM1 温度精简 CSV", "每个温度的高 Vmax、Vmax+低 Km、Cata 及全温目标均单独导出。全温高 Vmax 表额外逐一列出 20、25、30、35、40、42°C 的 SaProt/ESMC-600M 预测和模型差异，便于逐温度检查。")}
{task_package_section("TEM1_temperature")}
<h2>任务诊断图</h2>{diagnostic_gallery(task_index,["TEM1_temp_"])}
"""
    (OUT / "TEM1_temperature_report_zh.html").write_text(page("TEM1 温度动力学与候选报告", "覆盖各温度 Km、Vmax、Cata 和多点候选可靠性。", tem1_temp_body))

    metal_metrics = metrics[metrics.family.isin(["TEM1_metal_Vmax", "TEM1_metal_Km"])].sort_values(["task", "model"])
    metal_status = tem1_metal.groupby(["objective", "mutation_count", "recommendation_status"]).size().rename("candidates").reset_index()
    metal_core = tem1_metal[tem1_metal.recommendation_status.eq("strict_core")].sort_values("minimum_standardized_margin", ascending=False)
    metal_directional = tem1_metal[tem1_metal.recommendation_status.eq("directional_core")].sort_values("minimum_standardized_margin", ascending=False)
    legacy_status = legacy.groupby(["mutation_count", "mutation_reliability_status"]).size().rename("legacy_proposals").reset_index()
    set_table_export_context("TEM1_metal_report")
    sae_section = ""
    if (SAE / "experimental_high_vmax_sae_classifier_metrics.csv").exists():
        sae_classifier = pd.read_csv(SAE / "experimental_high_vmax_sae_classifier_metrics.csv").iloc[0]
        sae_groups = pd.read_csv(SAE / "metal_sae_group_separability_metrics.csv")
        sae_candidates = pd.read_csv(SAE / "metal_candidate_sae_interpretability_scores.csv")
        sae_tiers = sae_candidates.groupby(["analysis_group", "interpretability_tier"]).size().rename("candidates").reset_index()
        sae_section = f"""
<h2>ESMC-6B SAE 可解释性复核</h2>
<p>实验 high-Vmax 对 inactive/WT-like 的五折 SAE AUROC 为 <b>{sae_classifier.sae_auroc:.3f}</b>，高于仅用突变数的 <b>{sae_classifier.mutation_count_auroc:.3f}</b>；balanced accuracy 为 {sae_classifier.sae_balanced_accuracy:.3f}。该信号可作为 top2 条件模型之后的二级 tie-breaker，不能单独证明活性或离子机制。</p>
{table_html(sae_groups, ["analysis_group_label","n_target","sae_auroc","mutation_count_auroc","auroc_gain_vs_count","supported_candidates","median_enriched_feature_mutation_distance","fraction_enriched_feature_within_2_residues"], 20)}
{table_html(sae_tiers, ["analysis_group","interpretability_tier","candidates"], 30)}
<p><a href="../../sae_analysis/metal_priority/TEM1_metal_ESMC6B_SAE_interpretability_report_zh.html">打开序列级 SAE 图文报告</a>；<a href="../../sae_analysis/metal_priority/residue_site_analysis/TEM1_metal_SAE_residue_mechanism_report_zh.html">打开 Ni 激活/抑制/高 Vmax 残基机制报告</a>；<a href="../../sae_analysis/metal_priority/annotated_candidates/README_zh.md">下载按目标拆分的 SAE 注释候选</a>。</p>
"""
    priority_section = ""
    priority_path = CANDIDATES / "TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_priority.csv"
    if priority_path.exists():
        priority = pd.read_csv(priority_path)
        priority_top = priority[priority.combined_priority_rank_within_task.le(10)].sort_values(
            ["analysis_group", "combined_priority_rank_within_task"]
        )
        priority_section = f"""
<h2>工程价值 × 可解释性：实验验证综合优先级</h2>
<p>工程价值分反映保守 Vmax 或离子差异、实验 WT 裕量、最弱模型可靠性和突变数简洁性；可解释性分整合序列级 SAE、残基级 SAE、留出突变和结构证据，并对氨基酸身份 feature、信号肽和反向证据降权。综合分采用工程价值 60% + 可解释性 40%，再对 4/5 点候选分别扣除 3.5/7 分实验复杂度惩罚。下表列出每个目标前 10。</p>
{table_html(priority_top, ["objective_zh","variant","mutation_count","engineering_effect_raw","conservative_margin_vs_experimental_WT","engineering_value_score","engineering_value_rank_within_task","interpretability_priority_score","interpretability_rank_within_task","experimental_complexity_penalty","combined_priority_score","combined_priority_rank_within_task","heldout_supported_sites","mechanistic_feature_sites","identity_feature_sites","signal_or_secretion_sites","experimental_priority_tier"], 70)}
<p><a href="../../candidates/TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_priority.csv">下载全部 275 条综合排名</a>；<a href="../../candidates/TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_top20_per_task.csv">下载每任务前 20</a>；<a href="../../candidates/TEM1_metal_experimental_priority/README_zh.md">查看评分公式与字段说明</a>。</p>
"""
    metal_body = f"""
<div class="critical"><b>数据血缘自查结论：</b>当前 top2 steering 的金属训练 manifest 与 <code>TEM1_metal_v2/manifest.csv.gz</code> 在 task、variant_id、label、split、train_rank、activity 和 genotype 上逐行完全一致；12 个 top2 结果行与 v2 训练结果的 Spearman、RMSE、MAE 和 alpha 完全一致；最终候选预测头的验证 RMSE 签名也完全一致。因此当前候选确实由 v2 数据训练的模型生成。按你的更正，本页把该单一浓度解释为 1 mM。</div>
<div class="warn"><b>旧数据隔离：</b><code>integrated_wetlab_sae/data/TEM1/v1</code> 下的 Fe/Ni 100 μM 与 1 mM 活性表只保留为旧版独立实验附录，没有参与当前 v2 top2 steering。此前的 6–10 点旧模型提案不再作为 v2 推荐候选。</div>
<div class="critical"><b>突变数重新分级：</b>金属 Vmax 的两个 top2 模型在 6 点时中位 Spearman 约 0.58–0.61，只是刚超过 0.50；7 点立即下降到约 0.15–0.19。因此 1–5 点为推荐核心，6 点全部降为“可靠性边界”，7 点及以上排除。原来的 478 条幅度严格候选中，只有 Fe 激活的 2 条五点候选仍属于严格核心；其余严格命中均为六点边界候选。</div>
<div class="note"><b>突变类型过滤：</b>当前训练与候选只接受标准氨基酸点替换；提前终止、stop-loss、插入缺失、移码和非标准氨基酸已排除。<a href="../../candidates/filtered_invalid_or_stop_variants.csv">下载过滤审计</a>；<a href="../../sae_analysis/metal_priority/TEM1_metal_ESMC6B_SAE_interpretability_report_zh.html">打开序列级 ESMC-6B SAE 报告</a>；<a href="../../sae_analysis/metal_priority/residue_site_analysis/TEM1_metal_SAE_residue_mechanism_report_zh.html">打开残基级机制报告</a>。</div>
<h2>v2 模型评分</h2>{table_html(metal_metrics, ["task","model","selected_train_size","test_spearman","test_rmse","test_mae","active_spearman"], 30)}
<img src="images/tem1_metal_top2_performance.png" alt="TEM1 metal v2 top2 performance">
<h2>突变数可靠性</h2><img src="images/tem1_metal_mutation_reliability.png" alt="TEM1 metal mutation reliability">
<img src="images/tem1_metal_candidate_counts.png" alt="TEM1 metal candidate counts">
{table_html(metal_status, ["objective","mutation_count","recommendation_status","candidates"], 80)}
<h2>严格核心候选</h2>{table_html(metal_core, ["objective","variant","mutation_count","predicted_ion_vmax_min","predicted_noion_vmax_max","ion_gain_vs_wt_min","noion_drop_from_wt_min","experimental_ion_wt_vmax","experimental_noion_wt_vmax","minimum_component_task_spearman","recommendation_status"], 30)}
<h2>方向性核心候选</h2><p>以下候选突变数在 1–5 点范围内，但尚未达到严格激活/抑制幅度，只能作为补充实验层。</p>
{table_html(metal_directional, ["objective","variant","mutation_count","predicted_ion_vmax_min","predicted_noion_vmax_max","minimum_standardized_margin","minimum_component_task_spearman","recommendation_status"], 30)}
<h2>旧版多点提案审计</h2>{table_html(legacy_status, ["mutation_count","mutation_reliability_status","legacy_proposals"], 30)}
<p><a href="data/TEM1_metal_v2_lineage_audit.json">下载 v2 数据血缘审计</a>；<a href="data/TEM1_metal_top2_candidate_mutation_audit.csv">下载 v2 top2 候选突变数审计</a>；<a href="data/TEM1_metal_legacy_model_proposal_mutation_audit.csv">下载旧模型提案排除审计</a></p>
<h2>Fe / Ni / Noion 单条件高 Vmax</h2><p>三个条件均已独立筛选，不要求与 Noion 或另一离子形成响应差异；Fe、Ni 使用 v2 的单一 1 mM 条件。</p>
<img src="images/tem1_metal_single_condition_counts.png" alt="TEM1 metal single condition counts">
{table_html(single_metal,["task","strict_hits","exported","filename"],10)}
{table_html(single_condition_top(single_metal),["task","variant","mutation_count","WT_anchored_top2_min","experimental_WT","minimum_model_margin","mutation_count_spearman"],10)}
<p><a href="../../candidates/by_task/single_condition/README_columns_zh.md">下载 Fe/Ni/Noion 单条件 CSV 与字段说明</a></p>
{sae_section}
{priority_section}
{task_package_section("TEM1_metal")}
<h2>任务诊断图</h2>{diagnostic_gallery(task_index,["TEM1_metal_"])}
"""
    (OUT / "TEM1_metal_report_zh.html").write_text(page("TEM1 金属离子 v2 模型与候选报告", "仅以 TEM1_metal_v2 单浓度（按用户确认解释为 1 mM）作为当前模型与候选主线。", metal_body))


def write_index():
    body = """
<div class="note">报告已按蛋白与实验类型拆分。TEM1 金属报告包含 v2 数据血缘自查和多点突变可靠性降级结论。</div>
<ul>
<li><a href="EYFP_pH_report_zh.html">EYFP pH 模型与候选报告</a></li>
<li><a href="EYFP_temperature_report_zh.html">EYFP 温度、fitness 与 Tm 报告</a></li>
<li><a href="TEM1_temperature_report_zh.html">TEM1 温度动力学与候选报告</a></li>
<li><a href="TEM1_metal_report_zh.html">TEM1 金属离子 v2 模型与候选报告</a></li>
</ul>
"""
    (OUT / "index_zh.html").write_text(page("分蛋白与实验类型报告索引", "四份独立中文报告及其审计数据。", body))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    decisions, metrics = selected_metrics()
    by_task, reliability, _ = top2_mutation_reliability(decisions)
    lineage = audit_metal_v2_lineage()
    audited = audit_candidates(by_task)
    task_index = pd.read_csv(BASE / "results/task_diagnostic_image_index.csv")
    single_index = pd.read_csv(SINGLE / "single_condition_candidate_file_index.csv")
    write_reports(metrics, reliability, task_index, *audited, lineage, single_index)
    write_index()
    print({
        "reports": 5,
        "metal_v2_lineage_pass": True,
        "eyfp_temperature_candidates": len(audited[1]),
        "tem1_temperature_candidates": len(audited[2]),
        "tem1_metal_candidates": len(audited[3]),
        "tem1_metal_strict_core": int(audited[3].recommendation_status.eq("strict_core").sum()),
        "tem1_metal_six_mutation_boundary": int(audited[3].recommendation_status.eq("strict_but_reliability_boundary").sum()),
    })


if __name__ == "__main__":
    main()

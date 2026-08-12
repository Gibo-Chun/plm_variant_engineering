"""Quantify and report ESMC-6B SAE patterns in TEM1 metal candidates."""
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


import html
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.special import expit
from scipy.stats import ttest_ind
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training/sae_analysis/metal_priority"
FIGURES = BASE / "figures"
ANNOTATED = BASE / "annotated_candidates"
FEATURES = BASE / "esmc6b_sae_layer60_features.npz"
LAYER = 60
RANDOM_STATE = 20260718
TABLE_EXPORT_DIR = BASE / "table_exports"
TABLE_EXPORT_CONTEXT = "TEM1_metal_ESMC6B_SAE"
TABLE_EXPORT_COUNTER = 0

CANDIDATE_GROUPS = [
    "Fe_activation", "Fe_inhibition", "Ni_activation", "Ni_inhibition",
    "Fe_single_high_Vmax", "Ni_single_high_Vmax", "Noion_single_high_Vmax",
]
CONTROL_GROUPS = ["experimental_inactive", "experimental_WT_like"]
GROUP_LABELS = {
    "Fe_activation": "Fe activation",
    "Fe_inhibition": "Fe inhibition",
    "Ni_activation": "Ni activation",
    "Ni_inhibition": "Ni inhibition",
    "Fe_single_high_Vmax": "Fe high Vmax",
    "Ni_single_high_Vmax": "Ni high Vmax",
    "Noion_single_high_Vmax": "No-ion high Vmax",
    "experimental_high_Vmax": "Experimental high Vmax",
    "experimental_WT_like": "Experimental WT-like",
    "experimental_inactive": "Experimental inactive",
    "WT": "WT",
}
COLORS = {
    "Fe_activation": "#c13b32", "Fe_inhibition": "#e58b35",
    "Ni_activation": "#2b7a78", "Ni_inhibition": "#4f6d9f",
    "Fe_single_high_Vmax": "#8b4f9f", "Ni_single_high_Vmax": "#477a3c",
    "Noion_single_high_Vmax": "#9b6b43", "experimental_high_Vmax": "#111111",
    "experimental_WT_like": "#8c8c8c", "experimental_inactive": "#c8c8c8", "WT": "#f0c419",
}
ANNOTATED_FILENAMES = {
    "Fe_activation": "TEM1_Fe_activation_SAE_annotated_candidates.csv",
    "Fe_inhibition": "TEM1_Fe_inhibition_SAE_annotated_candidates.csv",
    "Ni_activation": "TEM1_Ni_activation_SAE_annotated_candidates.csv",
    "Ni_inhibition": "TEM1_Ni_inhibition_SAE_annotated_candidates.csv",
    "Fe_single_high_Vmax": "TEM1_Fe_single_high_Vmax_SAE_annotated_candidates.csv",
    "Ni_single_high_Vmax": "TEM1_Ni_single_high_Vmax_SAE_annotated_candidates.csv",
    "Noion_single_high_Vmax": "TEM1_Noion_single_high_Vmax_SAE_annotated_candidates.csv",
}


def bh_fdr(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    result = np.ones_like(pvalues)
    finite = np.isfinite(pvalues)
    values = pvalues[finite]
    if not len(values):
        return result
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0, 1)
    result[finite] = restored
    return result


def set_table_export_context(value):
    global TABLE_EXPORT_CONTEXT, TABLE_EXPORT_COUNTER
    TABLE_EXPORT_CONTEXT = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "report"
    TABLE_EXPORT_COUNTER = 0


def table_download_html(frame, columns):
    global TABLE_EXPORT_COUNTER
    TABLE_EXPORT_COUNTER += 1
    TABLE_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", "_".join(columns[:3])).strip("_")[:72] or "table"
    filename = f"{TABLE_EXPORT_CONTEXT}_{TABLE_EXPORT_COUNTER:03d}_{stem}.csv"
    path = TABLE_EXPORT_DIR / filename
    frame.to_csv(path, index=False)
    return (
        f'<p class="table-download">完整表：<a href="table_exports/{filename}" download>下载 {html.escape(filename)}</a> '
        f'（{len(frame):,} 行）<br><code>{html.escape(str(path))}</code></p>'
    )


def group_ids(membership, group):
    return set(membership.loc[membership.analysis_group.eq(group), "variant_id"].astype(str))


def unambiguous_experimental_ids(membership):
    positive = group_ids(membership, "experimental_high_Vmax")
    negative = set().union(*(group_ids(membership, group) for group in CONTROL_GROUPS))
    ambiguous = positive & negative
    return positive - ambiguous, negative - ambiguous, ambiguous


def cross_validated_binary_scores(x, y, mutation_count):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    sae_probability = np.zeros(len(y), dtype=float)
    count_probability = np.zeros(len(y), dtype=float)
    for train, test in splitter.split(x, y):
        sae_model = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(
                C=0.08, class_weight="balanced", solver="liblinear",
                max_iter=3000, random_state=RANDOM_STATE,
            ),
        )
        count_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0, class_weight="balanced", solver="liblinear",
                max_iter=1000, random_state=RANDOM_STATE,
            ),
        )
        sae_model.fit(x[train], y[train])
        count_model.fit(mutation_count[train, None], y[train])
        sae_probability[test] = sae_model.predict_proba(x[test])[:, 1]
        count_probability[test] = count_model.predict_proba(mutation_count[test, None])[:, 1]
    return {
        "sae_auroc": roc_auc_score(y, sae_probability),
        "sae_balanced_accuracy": balanced_accuracy_score(y, sae_probability >= 0.5),
        "mutation_count_auroc": roc_auc_score(y, count_probability),
        "mutation_count_balanced_accuracy": balanced_accuracy_score(y, count_probability >= 0.5),
        "sae_probability": sae_probability,
        "mutation_count_probability": count_probability,
    }


def feature_enrichment(x, target_indices, control_indices, group, experimental_effect):
    target = x[target_indices]
    control = x[control_indices]
    target_mean = target.mean(axis=0)
    control_mean = control.mean(axis=0)
    target_var = target.var(axis=0, ddof=1)
    control_var = control.var(axis=0, ddof=1)
    pooled_sd = np.sqrt(
        ((len(target) - 1) * target_var + (len(control) - 1) * control_var)
        / max(len(target) + len(control) - 2, 1)
    )
    effect = np.divide(
        target_mean - control_mean, pooled_sd,
        out=np.zeros_like(target_mean), where=pooled_sd > 1e-8,
    )
    statistic = ttest_ind(target, control, axis=0, equal_var=False, nan_policy="omit")
    pvalue = np.nan_to_num(statistic.pvalue, nan=1.0)
    qvalue = bh_fdr(pvalue)
    target_prevalence = (target > 0).mean(axis=0)
    control_prevalence = (control > 0).mean(axis=0)
    rank_score = np.maximum(effect, 0) * np.sqrt(target_prevalence) * -np.log10(np.maximum(qvalue, 1e-300))
    frame = pd.DataFrame({
        "analysis_group": group,
        "feature_id": np.arange(x.shape[1]),
        "target_mean_log1p_activation": target_mean,
        "control_mean_log1p_activation": control_mean,
        "target_prevalence": target_prevalence,
        "control_prevalence": control_prevalence,
        "effect_size": effect,
        "p_value_welch": pvalue,
        "fdr_q_value": qvalue,
        "enrichment_rank_score": rank_score,
        "experimental_high_effect_size": experimental_effect,
    })
    frame["direction_concordant_with_experimental_high"] = (
        (frame.effect_size > 0) & (frame.experimental_high_effect_size > 0)
    )
    eligible = frame.target_prevalence.ge(0.10) & frame.effect_size.gt(0)
    return frame[eligible].sort_values(
        ["enrichment_rank_score", "effect_size"], ascending=False
    ).head(150)


def mutation_positions(variant):
    return [int(value) for value in re.findall(r"\d+", str(variant))]


def save_pca_figures(pca_frame):
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(11.2, 7.2))
    order = ["experimental_inactive", "experimental_WT_like", "experimental_high_Vmax"] + CANDIDATE_GROUPS
    for group in order:
        block = pca_frame[pca_frame.analysis_group.eq(group)]
        if block.empty:
            continue
        ax.scatter(
            block.PC1, block.PC2, s=18 if group.startswith("experimental") else 24,
            alpha=0.34 if group.startswith("experimental") else 0.58,
            color=COLORS[group], edgecolors="none", label=GROUP_LABELS[group],
        )
    wt = pca_frame[pca_frame.analysis_group.eq("WT")]
    ax.scatter(wt.PC1, wt.PC2, s=130, marker="*", color=COLORS["WT"], edgecolors="#333333", linewidths=0.6, label="WT")
    ax.set(title="TEM1 metal candidate SAE landscape", xlabel="PC1", ylabel="PC2")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "metal_sae_pca_all_groups.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.7), sharex=True, sharey=True)
    for ax, ion, groups in zip(
        axes,
        ("Fe", "Ni"),
        (("Fe_activation", "Fe_inhibition", "Fe_single_high_Vmax"),
         ("Ni_activation", "Ni_inhibition", "Ni_single_high_Vmax")),
    ):
        background = pca_frame[pca_frame.analysis_group.isin(CONTROL_GROUPS)]
        ax.scatter(background.PC1, background.PC2, s=14, alpha=0.22, color="#9d9d9d", edgecolors="none", label="Experimental controls")
        for group in groups:
            block = pca_frame[pca_frame.analysis_group.eq(group)]
            ax.scatter(block.PC1, block.PC2, s=26, alpha=0.62, color=COLORS[group], edgecolors="none", label=GROUP_LABELS[group])
        ax.set(title=f"{ion} objectives", xlabel="PC1", ylabel="PC2")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "metal_sae_pca_fe_ni_objectives.png", dpi=220)
    plt.close(fig)


def save_classifier_figure(y, probability, count_probability):
    fpr, tpr, _ = roc_curve(y, probability)
    fpr_count, tpr_count, _ = roc_curve(y, count_probability)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    axes[0].plot(fpr, tpr, color="#2b7a78", lw=2, label=f"SAE AUROC={roc_auc_score(y, probability):.3f}")
    axes[0].plot(fpr_count, tpr_count, color="#a66a3f", lw=1.7, label=f"Mutation count AUROC={roc_auc_score(y, count_probability):.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#888888", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Experimental high-Vmax classification")
    axes[0].legend(frameon=False, fontsize=9)
    plot = pd.DataFrame({
        "CV probability": probability,
        "Experimental class": np.where(y == 1, "High Vmax", "Inactive / WT-like"),
    })
    sns.boxplot(data=plot, x="Experimental class", y="CV probability", ax=axes[1], color="#e7e7e7", width=0.52, fliersize=0)
    sns.stripplot(data=plot, x="Experimental class", y="CV probability", ax=axes[1], hue="Experimental class", palette=["#8c8c8c", "#111111"], size=3, alpha=0.42, jitter=0.22, legend=False)
    axes[1].set(title="Out-of-fold SAE probabilities", xlabel="", ylabel="High-Vmax probability")
    fig.tight_layout()
    fig.savefig(FIGURES / "experimental_high_vmax_sae_classifier.png", dpi=220)
    plt.close(fig)


def save_heatmap(x, membership, id_to_index, enrichment):
    selected = (
        enrichment.groupby("analysis_group", group_keys=False)
        .head(4)
        .feature_id.drop_duplicates().astype(int).tolist()
    )
    rows = CANDIDATE_GROUPS + ["experimental_high_Vmax", "experimental_WT_like", "experimental_inactive"]
    matrix = []
    for group in rows:
        indices = [id_to_index[value] for value in group_ids(membership, group) if value in id_to_index]
        matrix.append(x[indices][:, selected].mean(axis=0) if indices else np.zeros(len(selected)))
    values = np.asarray(matrix)
    control_indices = [rows.index(value) for value in CONTROL_GROUPS]
    center = values[control_indices].mean(axis=0)
    scale = values[control_indices].std(axis=0)
    z = np.divide(values - center, scale, out=np.zeros_like(values), where=scale > 1e-8)
    fig, ax = plt.subplots(figsize=(max(10, len(selected) * 0.42), 6.3))
    sns.heatmap(
        np.clip(z, -3, 3), cmap="vlag", center=0, ax=ax,
        xticklabels=[f"F{value}" for value in selected],
        yticklabels=[GROUP_LABELS[value] for value in rows],
        cbar_kws={"label": "Mean activation z-score vs controls"},
    )
    ax.set(title="Top enriched SAE features by objective", xlabel="SAE feature", ylabel="")
    fig.tight_layout()
    fig.savefig(FIGURES / "metal_sae_enriched_feature_heatmap.png", dpi=220)
    plt.close(fig)


def save_candidate_score_figure(candidates):
    plot = candidates.copy()
    plot["Objective"] = plot.analysis_group.map(GROUP_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), sharex=True)
    order = [GROUP_LABELS[value] for value in CANDIDATE_GROUPS]
    sns.boxplot(data=plot, x="Objective", y="raw_descriptive_sae_score", order=order, ax=axes[0], color="#e7e7e7", fliersize=0)
    sns.stripplot(
        data=plot, x="Objective", y="raw_descriptive_sae_score", order=order, ax=axes[0],
        hue="analysis_group", palette=COLORS, size=2.5, alpha=0.34, jitter=0.24, legend=False,
    )
    sns.boxplot(data=plot, x="Objective", y="sae_interpretability_score", order=order, ax=axes[1], color="#e7e7e7", fliersize=0)
    sns.stripplot(
        data=plot, x="Objective", y="sae_interpretability_score", order=order, ax=axes[1],
        hue="analysis_group", palette=COLORS, size=2.5, alpha=0.34, jitter=0.24, legend=False,
    )
    axes[0].set(title="Raw descriptive score", xlabel="", ylabel="Score")
    axes[1].set(title="Reliability-calibrated score", xlabel="", ylabel="Score")
    for ax in axes:
        ax.tick_params(axis="x", rotation=24)
    fig.tight_layout()
    fig.savefig(FIGURES / "metal_candidate_sae_interpretability_scores.png", dpi=220)
    plt.close(fig)


def dataframe_html(frame, columns, formats=None, max_rows=None):
    columns = [column for column in columns if column in frame]
    full = frame[columns].copy()
    block = full.head(max_rows).copy() if max_rows else full.copy()
    return (
        block.to_html(index=False, escape=True, border=0, classes="data", formatters=formats or {})
        + table_download_html(full, columns)
    )


def write_annotated_candidate_files(candidates):
    ANNOTATED.mkdir(parents=True, exist_ok=True)
    preferred = [
        "analysis_group", "analysis_group_label", "variant", "mutation_count",
        "sae_interpretability_score", "interpretability_tier", "sae_secondary_tiebreaker_eligible",
        "experimental_high_vmax_probability", "group_enrichment_score",
        "minimum_enriched_feature_to_mutation_distance", "top_explanatory_features",
        "top_feature_descriptions", "minimum_component_task_spearman", "recommendation_status",
        "predicted_ion_vmax_min", "predicted_noion_vmax_max", "predicted_vmax_min",
        "experimental_WT", "margin_vs_wt_min", "variant_id", "aa_sequence",
    ]
    index_rows = []
    for group, filename in ANNOTATED_FILENAMES.items():
        block = candidates[candidates.analysis_group.eq(group)].copy()
        columns = [column for column in preferred if column in block]
        columns += [column for column in block if column not in columns]
        block = block[columns].sort_values("sae_interpretability_score", ascending=False)
        block.to_csv(ANNOTATED / filename, index=False)
        index_rows.append({
            "analysis_group": group, "filename": filename, "rows": len(block),
            "supported": int(block.interpretability_tier.eq("supported").sum()),
            "limited": int(block.interpretability_tier.eq("limited_group_specific_signal").sum()),
        })
    pd.DataFrame(index_rows).to_csv(ANNOTATED / "SAE_annotated_candidate_file_index.csv", index=False)
    lines = [
        "# TEM1 金属候选 SAE 注释 CSV",
        "",
        "每个文件对应一个候选目标。SAE 只作为 top2 条件回归模型后的二级 tie-breaker，不能单独证明活性或 Fe/Ni 机制。",
        "",
        "| group | file | rows | supported | limited |",
        "|---|---|---:|---:|---:|",
    ]
    for row in index_rows:
        lines.append(
            f"| `{row['analysis_group']}` | [`{row['filename']}`]({row['filename']}) | {row['rows']} | {row['supported']} | {row['limited']} |"
        )
    lines += [
        "",
        "## 关键列",
        "",
        "| column | meaning |",
        "|---|---|",
        "| `sae_interpretability_score` | 按实验 high-Vmax 五折校验可靠性收缩后的 SAE 二级解释性分数。 |",
        "| `interpretability_tier` | `supported` 可用于同等回归候选间 tie-break；`limited_group_specific_signal` 仅为组特征；其余不用于晋级。 |",
        "| `sae_secondary_tiebreaker_eligible` | 是否允许把 SAE 作为二级排序依据；不等于实验推荐或机制证据。 |",
        "| `experimental_high_vmax_probability` | 用实验 high-Vmax / inactive+WT-like 全量拟合头给出的描述性概率；必须结合交叉验证 AUROC 解读。 |",
        "| `minimum_enriched_feature_to_mutation_distance` | top 组富集 feature 的激活残基与最近突变位点的最小序列距离。 |",
        "| `top_explanatory_features` | `feature@position:residue(activation)`；位置按 TEM1 序列编号。 |",
        "| `top_feature_descriptions` | ESM Atlas agent-generated 英文 feature 描述，只作为生物学假设。 |",
        "| `sae_candidate_promotion_eligible` | 恒为 False；SAE 不得覆盖 Vmax 模型、突变数可靠性与实验筛选。 |",
    ]
    (ANNOTATED / "README_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(group_metrics, enrichment, candidates, classifier_metrics, ambiguous_count):
    set_table_export_context("TEM1_metal_ESMC6B_SAE")
    phenotype_validated = (
        classifier_metrics["sae_auroc"] >= 0.65
        and classifier_metrics["sae_auroc"] - classifier_metrics["mutation_count_auroc"] >= 0.03
    )
    if phenotype_validated:
        conclusion_class = "note"
        conclusion_text = (
            "SAE 对实验 high-Vmax 具有中等且超过 mutation-count baseline 的增量信号。"
            "它可作为条件回归模型候选之间的二级 tie-breaker，但不能单独升级候选，"
            "也不能仅凭序列表征证明 Fe/Ni 激活或抑制机制。"
        )
        score_text = (
            "实验表型校验通过预设的中等信号门槛；仅标为 supported 的候选可作为同等回归预测候选之间的二级排序证据，"
            "不得覆盖 Vmax 条件模型、突变数可靠性和实验可行性筛选。"
        )
    else:
        conclusion_class = "critical"
        conclusion_text = (
            "SAE 未超过 mutation-count baseline，或 AUROC 仍接近随机水平。当前 SAE 结果不能用于把候选升级为更高实验优先级，"
            "也不能证明 Fe/Ni 响应机制。报告保留 PCA 和 feature 富集作为探索性线索，并按交叉验证可靠性收缩候选分数。"
        )
        score_text = "实验表型校验不足，当前结果一律不得作为候选晋级条件。"
    top_candidates = candidates.sort_values(
        ["analysis_group", "sae_interpretability_score"], ascending=[True, False]
    ).groupby("analysis_group", group_keys=False).head(10)
    top_features = enrichment.groupby("analysis_group", group_keys=False).head(8)
    supported_summary = "；".join(
        f"{row.analysis_group_label} {int(row.supported_candidates)}"
        for row in group_metrics.itertuples(index=False)
    )
    metrics_table = dataframe_html(
        group_metrics,
        ["analysis_group_label", "n_target", "sae_auroc", "mutation_count_auroc", "auroc_gain_vs_count", "sae_balanced_accuracy", "pca_silhouette", "mean_experimental_high_probability", "supported_candidates", "median_enriched_feature_mutation_distance", "fraction_enriched_feature_within_2_residues"],
        formats={column: (lambda value: f"{value:.3f}") for column in ["sae_auroc", "mutation_count_auroc", "auroc_gain_vs_count", "sae_balanced_accuracy", "pca_silhouette", "mean_experimental_high_probability", "median_enriched_feature_mutation_distance", "fraction_enriched_feature_within_2_residues"]},
    )
    candidate_table = dataframe_html(
        top_candidates,
        ["analysis_group_label", "variant", "mutation_count", "raw_descriptive_sae_score", "sae_interpretability_score", "interpretability_tier", "top_explanatory_features"],
        formats={column: (lambda value: f"{value:.3f}") for column in ["raw_descriptive_sae_score", "sae_interpretability_score"]},
    )
    feature_table = dataframe_html(
        top_features,
        ["analysis_group_label", "feature_id", "feature_description", "effect_size", "target_prevalence", "control_prevalence", "fdr_q_value", "experimental_high_effect_size", "direction_concordant_with_experimental_high"],
        formats={
            "effect_size": lambda value: f"{value:.2f}", "target_prevalence": lambda value: f"{value:.2f}",
            "control_prevalence": lambda value: f"{value:.2f}", "fdr_q_value": lambda value: f"{value:.2e}",
            "experimental_high_effect_size": lambda value: f"{value:.2f}",
        },
    )
    html_text = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TEM1 金属候选 ESMC-6B SAE 可解释性分析</title>
<style>
body{{font-family:Arial,"Microsoft YaHei",sans-serif;margin:0;color:#202020;background:#fff;line-height:1.62}}
main{{max-width:1240px;margin:auto;padding:28px 34px 60px}} h1{{font-size:30px;margin:0 0 8px}} h2{{margin-top:34px;border-bottom:2px solid #222;padding-bottom:6px}}
.meta{{color:#666}} .note,.critical{{padding:10px 14px;background:#f7f7f7}} .note{{border-left:4px solid #b24b3f}} .critical{{border-left:4px solid #c83232;background:#fff0f0}} img{{max-width:100%;height:auto;margin:10px 0 20px}}
table.data{{border-collapse:collapse;width:100%;font-size:12px;display:block;overflow-x:auto}} table.data th,table.data td{{border-bottom:1px solid #ddd;padding:7px 8px;text-align:left;white-space:nowrap}} table.data th{{background:#f1f1f1;position:sticky;top:0}} .table-download{{font-size:12px;color:#626b74;margin:5px 0 18px}} .table-download code{{white-space:normal;word-break:break-all}}
code{{background:#f2f2f2;padding:1px 4px}} a{{color:#185f8d}}
</style></head><body><main>
<h1>TEM1 金属候选 ESMC-6B SAE 可解释性分析</h1>
<p class="meta">ESMC-6B layer {LAYER}，SAE k=64 / 16,384 features；513 条唯一序列。图片标签使用英文。</p>
<p class="note"><strong>解释边界：</strong>SAE 只接收蛋白序列，不接收 Fe、Ni 或无离子条件。因此它可以判断候选是否呈现实验高活性序列的表征，以及候选组是否具有稳定的序列特征，但不能仅凭 SAE 证明“离子激活/抑制机制”。离子方向仍以条件回归模型和实验验证为准。</p>
<p class="note"><strong>残基级机制分析：</strong>已进一步比较每个突变位点与 WT 同位点 ±2 aa 的 SAE 激活，并结合留出载体验证、实验 Vmax、WT 结构距离和候选目标分数，重点分析 Ni 激活、Ni 抑制与 Ni 单条件高 Vmax。<a href="residue_site_analysis/TEM1_metal_SAE_residue_mechanism_report_zh.html">打开中文残基级机制报告</a>。</p>
<h2>实验表型校验</h2>
<p>实验 high-Vmax 与 inactive/WT-like 的五折交叉验证：SAE AUROC <strong>{classifier_metrics['sae_auroc']:.3f}</strong>，balanced accuracy <strong>{classifier_metrics['sae_balanced_accuracy']:.3f}</strong>；仅使用突变数的 AUROC 为 <strong>{classifier_metrics['mutation_count_auroc']:.3f}</strong>。分析排除了 {ambiguous_count} 条同时落入正负实验组的歧义序列。</p>
<p class="{conclusion_class}"><strong>结论：</strong>{conclusion_text}</p>
<img src="figures/experimental_high_vmax_sae_classifier.png" alt="Experimental high Vmax classifier">
<h2>二维表征分布</h2>
<img src="figures/metal_sae_pca_all_groups.png" alt="All group PCA">
<img src="figures/metal_sae_pca_fe_ni_objectives.png" alt="Fe and Ni objective PCA">
<h2>组间可分性与突变数基线</h2>
<p>候选组 AUROC 是“该候选组与实验 inactive/WT-like 对照是否可分”的描述性指标，不是下游活性预测精度。只有当 SAE 明显超过 mutation-count baseline 时，才说明差异不太可能仅由突变位点数量造成。</p>
{metrics_table}
<p><code>median_enriched_feature_mutation_distance</code> 越小，说明组特征更可能直接感知被修改的局部序列；距离较大只能提示远程或全局表征变化，不能直接解释结构机制。</p>
<p><strong>二级 supported 数量：</strong>{supported_summary}。Fe activation 与 Ni inhibition 当前为 0，因此 SAE 不支持把这两类候选进一步升级；Fe inhibition 和 Fe single-condition high-Vmax 的支持数量最多。Fe activation / Fe inhibition 的富集 feature 距突变位点很近，主要反映局部序列与信号肽区域变化，不能据此推断金属结合机制。</p>
<p><a href="metal_sae_group_separability_metrics.csv">下载组间指标 CSV</a></p>
<h2>富集特征</h2>
<img src="figures/metal_sae_enriched_feature_heatmap.png" alt="Enriched feature heatmap">
{feature_table}
<p><a href="metal_sae_enriched_features.csv.gz">下载完整富集特征</a>；feature 富集使用 Welch 检验与 BH-FDR。英文 description 来自 ESM Atlas agent-generated annotation，只能作为生物学假设。</p>
<h2>候选解释性排序</h2>
<img src="figures/metal_candidate_sae_interpretability_scores.png" alt="Candidate interpretability scores">
<p><code>raw_descriptive_sae_score</code> 汇总全量拟合概率、实验质心和组富集，仅用于查看序列表征；<code>sae_interpretability_score</code> 再按五折 AUROC 相对突变数基线的增益收缩。{score_text}</p>
{candidate_table}
<p><a href="metal_candidate_sae_interpretability_scores.csv">下载全部候选解释性排序</a>；<a href="annotated_candidates/README_zh.md">按目标拆分的 SAE 注释候选 CSV 与字段说明</a>；<a href="esmc6b_sae_layer60_top_feature_positions.csv.gz">下载 feature 残基位置</a>。</p>
<p><a href="../../candidates/TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_priority.csv">下载工程价值 × 可解释性综合实验排名</a>；<a href="../../candidates/TEM1_metal_experimental_priority/README_zh.md">查看评分方法与字段说明</a>。</p>
<h2>数据与审计</h2>
<p><a href="metal_sae_analysis_membership.csv">分析分组</a>；<a href="metal_sae_analysis_sequences.csv">唯一序列</a>；<a href="filtered_non_substitution_or_stop_variants.csv">终止、stop-loss 与非标准突变过滤记录</a>。所有进入 SAE 的候选均为 20 种标准氨基酸之间的定长点替换。</p>
</main></body></html>"""
    (BASE / "TEM1_metal_ESMC6B_SAE_interpretability_report_zh.html").write_text(html_text)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    cache = np.load(FEATURES, allow_pickle=True)
    variant_ids = cache["variant_ids"].astype(str)
    raw = cache["features"].astype(np.float32)
    x = np.log1p(np.maximum(raw, 0))
    metadata = pd.read_csv(BASE / "metal_sae_analysis_sequences.csv")
    membership = pd.read_csv(BASE / "metal_sae_analysis_membership.csv")
    positions = pd.read_csv(BASE / "esmc6b_sae_layer60_top_feature_positions.csv.gz")
    description_path = BASE / "sae_feature_descriptions.csv"
    if description_path.exists():
        description_frame = pd.read_csv(description_path).drop_duplicates("feature_id")
        description_frame["concise_description"] = np.where(
            description_frame.label.fillna("").eq(description_frame.summary.fillna("")),
            description_frame.summary.fillna(""),
            description_frame.label.fillna("") + ": " + description_frame.summary.fillna(""),
        )
        description_map = description_frame.set_index("feature_id").concise_description.to_dict()
    else:
        description_frame = pd.DataFrame(columns=["feature_id", "description"])
        description_map = {}
    id_to_index = {value: index for index, value in enumerate(variant_ids)}
    if set(metadata.variant_id.astype(str)) != set(variant_ids):
        raise RuntimeError("SAE feature IDs do not match the current analysis sequence manifest")
    metadata["feature_index"] = metadata.variant_id.astype(str).map(id_to_index)
    metadata = metadata.sort_values("feature_index").reset_index(drop=True)
    mutation_count = metadata.mutation_count.to_numpy(float)

    prevalence = (x > 0).mean(axis=0)
    active_features = prevalence >= (2 / len(x))
    x_model = x[:, active_features]

    positive_ids, negative_ids, ambiguous_ids = unambiguous_experimental_ids(membership)
    positive_indices = np.array([id_to_index[value] for value in sorted(positive_ids)])
    negative_indices = np.array([id_to_index[value] for value in sorted(negative_ids)])
    experimental_indices = np.concatenate([positive_indices, negative_indices])
    experimental_y = np.concatenate([np.ones(len(positive_indices)), np.zeros(len(negative_indices))]).astype(int)
    experimental_scores = cross_validated_binary_scores(
        x_model[experimental_indices], experimental_y, mutation_count[experimental_indices]
    )
    experimental_reliability = float(np.clip(
        (experimental_scores["sae_auroc"] - max(0.5, experimental_scores["mutation_count_auroc"])) / 0.15,
        0, 1,
    ))
    full_classifier = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(C=0.08, class_weight="balanced", solver="liblinear", max_iter=3000, random_state=RANDOM_STATE),
    ).fit(x_model[experimental_indices], experimental_y)
    high_probability = full_classifier.predict_proba(x_model)[:, 1]

    normalized = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    positive_centroid = normalized[positive_indices].mean(axis=0)
    negative_centroid = normalized[negative_indices].mean(axis=0)
    centroid_margin = normalized @ (positive_centroid - negative_centroid)
    centroid_percentile = pd.Series(centroid_margin).rank(pct=True).to_numpy()

    pca_features = prevalence >= 0.02
    scaled = StandardScaler().fit_transform(x[:, pca_features])
    pca = PCA(n_components=10, svd_solver="randomized", random_state=RANDOM_STATE)
    pca_values = pca.fit_transform(scaled)
    pca_frame = metadata[["variant_id", "analysis_group", "variant", "mutation_count"]].copy()
    pca_frame["PC1"] = pca_values[:, 0]
    pca_frame["PC2"] = pca_values[:, 1]
    pca_frame.to_csv(BASE / "metal_sae_pca_coordinates.csv", index=False)
    save_pca_figures(pca_frame)
    save_classifier_figure(
        experimental_y, experimental_scores["sae_probability"], experimental_scores["mutation_count_probability"]
    )

    control_indices = np.array(sorted({id_to_index[value] for value in negative_ids}))
    experimental_enrichment = feature_enrichment(
        x, positive_indices, control_indices, "experimental_high_Vmax", np.zeros(x.shape[1])
    )
    experimental_effect = np.zeros(x.shape[1], dtype=float)
    experimental_effect[experimental_enrichment.feature_id.astype(int)] = experimental_enrichment.effect_size
    enrichments = [experimental_enrichment]
    group_metrics = []
    candidate_rows = []
    positions.variant_id = positions.variant_id.astype(str)
    position_lookup = {key: value for key, value in positions.groupby("variant_id")}

    for group in CANDIDATE_GROUPS:
        target_ids = group_ids(membership, group) - set(negative_ids)
        target_indices = np.array([id_to_index[value] for value in sorted(target_ids)])
        enrichment = feature_enrichment(
            x, target_indices, control_indices, group, experimental_effect
        )
        enrichments.append(enrichment)
        labels = np.concatenate([np.ones(len(target_indices)), np.zeros(len(control_indices))]).astype(int)
        indices = np.concatenate([target_indices, control_indices])
        scores = cross_validated_binary_scores(x_model[indices], labels, mutation_count[indices])
        group_reliability = float(np.clip(
            (scores["sae_auroc"] - scores["mutation_count_auroc"]) / 0.15,
            0, 1,
        )) if scores["sae_auroc"] >= 0.60 else 0.0
        silhouette = silhouette_score(pca_values[indices, :10], labels) if len(np.unique(labels)) == 2 else np.nan
        group_metrics.append({
            "analysis_group": group, "analysis_group_label": GROUP_LABELS[group],
            "n_target": len(target_indices), "n_controls": len(control_indices),
            "sae_auroc": scores["sae_auroc"],
            "sae_balanced_accuracy": scores["sae_balanced_accuracy"],
            "mutation_count_auroc": scores["mutation_count_auroc"],
            "mutation_count_balanced_accuracy": scores["mutation_count_balanced_accuracy"],
            "auroc_gain_vs_count": scores["sae_auroc"] - scores["mutation_count_auroc"],
            "incremental_sae_reliability": group_reliability,
            "pca_silhouette": silhouette,
            "mean_experimental_high_probability": float(high_probability[target_indices].mean()),
            "interpretation_type": "descriptive_candidate_group_vs_experimental_controls",
        })
        top_enriched = enrichment.head(40)
        feature_ids = top_enriched.feature_id.astype(int).to_numpy()
        weights = top_enriched.effect_size.to_numpy() * np.sqrt(top_enriched.target_prevalence.to_numpy())
        control_mean = x[control_indices][:, feature_ids].mean(axis=0)
        control_sd = x[control_indices][:, feature_ids].std(axis=0)
        for variant_id in sorted(target_ids):
            index = id_to_index[variant_id]
            z = np.divide(
                x[index, feature_ids] - control_mean, control_sd,
                out=np.zeros(len(feature_ids)), where=control_sd > 1e-8,
            )
            raw_group_score = float(np.average(np.clip(z, -5, 8), weights=np.maximum(weights, 1e-8)))
            group_score = float(expit(raw_group_score / 2.5))
            membership_row = membership[
                membership.variant_id.astype(str).eq(variant_id) & membership.analysis_group.eq(group)
            ].iloc[0]
            enriched_explanatory, sequence_top = [], []
            feature_descriptions = []
            enriched_distances, sequence_distances = [], []
            if variant_id in position_lookup:
                all_positions = position_lookup[variant_id].sort_values("activation", ascending=False)
                block = all_positions[all_positions.feature_id.isin(set(enrichment.feature_id))].head(6)
                mutations = mutation_positions(membership_row.variant)
                for record in block.itertuples(index=False):
                    enriched_explanatory.append(f"F{int(record.feature_id)}@{int(record.residue_position)}:{record.residue}({record.activation:.2f})")
                    description = description_map.get(int(record.feature_id), "")
                    if description:
                        feature_descriptions.append(f"F{int(record.feature_id)}: {description}")
                    if mutations:
                        enriched_distances.append(min(abs(int(record.residue_position) - value) for value in mutations))
                for record in all_positions.head(5).itertuples(index=False):
                    sequence_top.append(f"F{int(record.feature_id)}@{int(record.residue_position)}:{record.residue}({record.activation:.2f})")
                    if mutations:
                        sequence_distances.append(min(abs(int(record.residue_position) - value) for value in mutations))
            raw_score = 0.55 * high_probability[index] + 0.25 * centroid_percentile[index] + 0.20 * group_score
            phenotype_raw = 0.70 * high_probability[index] + 0.30 * centroid_percentile[index]
            calibrated_phenotype = 0.5 + (phenotype_raw - 0.5) * experimental_reliability
            calibrated_group = 0.5 + (group_score - 0.5) * group_reliability
            final_score = 0.70 * calibrated_phenotype + 0.30 * calibrated_group
            if experimental_reliability >= 0.33 and final_score >= 0.65:
                tier = "supported"
            elif group_reliability >= 0.33 and final_score >= 0.52:
                tier = "limited_group_specific_signal"
            else:
                tier = "insufficient_for_candidate_promotion"
            candidate_rows.append({
                **membership_row.to_dict(),
                "analysis_group_label": GROUP_LABELS[group],
                "experimental_high_vmax_probability": high_probability[index],
                "experimental_high_centroid_margin": centroid_margin[index],
                "experimental_high_centroid_percentile": centroid_percentile[index],
                "group_enrichment_score": group_score,
                "experimental_classifier_reliability": experimental_reliability,
                "group_incremental_sae_reliability": group_reliability,
                "raw_descriptive_sae_score": raw_score,
                "sae_interpretability_score": final_score,
                "interpretability_tier": tier,
                "top_group_enriched_features": ";".join(enriched_explanatory),
                "top_sequence_sae_features": ";".join(sequence_top),
                "top_explanatory_features": ";".join(enriched_explanatory) if enriched_explanatory else ";".join(sequence_top),
                "top_feature_descriptions": " | ".join(feature_descriptions),
                "minimum_enriched_feature_to_mutation_distance": min(enriched_distances) if enriched_distances else np.nan,
                "minimum_sequence_feature_to_mutation_distance": min(sequence_distances) if sequence_distances else np.nan,
                "sae_candidate_promotion_eligible": False,
                "sae_secondary_tiebreaker_eligible": tier == "supported",
                "sae_evidence_scope": "secondary sequence-level evidence; not a standalone activity or ion-mechanism claim",
            })

    enrichment = pd.concat(enrichments, ignore_index=True)
    enrichment["analysis_group_label"] = enrichment.analysis_group.map(GROUP_LABELS)
    enrichment["feature_description"] = enrichment.feature_id.map(description_map).fillna("")
    enrichment.to_csv(BASE / "metal_sae_enriched_features.csv.gz", index=False, compression="gzip")
    candidates = pd.DataFrame(candidate_rows).sort_values(
        ["analysis_group", "sae_interpretability_score"], ascending=[True, False]
    )
    distance_summary = candidates.groupby("analysis_group").agg(
        supported_candidates=("interpretability_tier", lambda values: int((values == "supported").sum())),
        median_enriched_feature_mutation_distance=("minimum_enriched_feature_to_mutation_distance", "median"),
        fraction_enriched_feature_within_2_residues=("minimum_enriched_feature_to_mutation_distance", lambda values: float(values.le(2).mean())),
    ).reset_index()
    group_metrics = pd.DataFrame(group_metrics).merge(distance_summary, on="analysis_group", how="left")
    group_metrics.to_csv(BASE / "metal_sae_group_separability_metrics.csv", index=False)
    candidates.to_csv(BASE / "metal_candidate_sae_interpretability_scores.csv", index=False)
    write_annotated_candidate_files(candidates)
    save_heatmap(x, membership, id_to_index, enrichment)
    save_candidate_score_figure(candidates)

    classifier_metrics = {
        key: value for key, value in experimental_scores.items() if not key.endswith("probability")
    }
    classifier_metrics["incremental_sae_reliability"] = experimental_reliability
    pd.DataFrame([{
        **classifier_metrics,
        "n_experimental_high": len(positive_indices),
        "n_experimental_controls": len(negative_indices),
        "n_ambiguous_excluded": len(ambiguous_ids),
        "layer": LAYER,
    }]).to_csv(BASE / "experimental_high_vmax_sae_classifier_metrics.csv", index=False)
    write_report(group_metrics, enrichment, candidates, classifier_metrics, len(ambiguous_ids))
    print({
        "sequences": len(metadata), "active_features": int(active_features.sum()),
        "experimental_sae_auroc": round(classifier_metrics["sae_auroc"], 4),
        "experimental_count_auroc": round(classifier_metrics["mutation_count_auroc"], 4),
        "candidate_rows": len(candidates), "output": str(BASE),
    })


if __name__ == "__main__":
    main()

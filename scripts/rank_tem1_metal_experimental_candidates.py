"""Rank TEM1 metal candidates by engineering value and SAE interpretability."""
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
CANDIDATES = BASE / "candidates"
SAE = BASE / "sae_analysis/metal_priority"
RESIDUE = SAE / "residue_site_analysis"
OUT = CANDIDATES / "TEM1_metal_experimental_priority"

SOURCE_FILES = {
    "Fe_activation": CANDIDATES / "by_task/TEM1_Fe_activation_candidates.csv",
    "Fe_inhibition": CANDIDATES / "by_task/TEM1_Fe_inhibition_candidates.csv",
    "Ni_activation": CANDIDATES / "by_task/TEM1_Ni_activation_candidates.csv",
    "Ni_inhibition": CANDIDATES / "by_task/TEM1_Ni_inhibition_candidates.csv",
    "Fe_single_high_Vmax": CANDIDATES / "by_task/single_condition/TEM1_Fe_single_condition_high_Vmax.csv",
    "Ni_single_high_Vmax": CANDIDATES / "by_task/single_condition/TEM1_Ni_single_condition_high_Vmax.csv",
    "Noion_single_high_Vmax": CANDIDATES / "by_task/single_condition/TEM1_Noion_single_condition_high_Vmax.csv",
}

GROUP_LABELS_ZH = {
    "Fe_activation": "Fe 激活",
    "Fe_inhibition": "Fe 抑制",
    "Ni_activation": "Ni 激活",
    "Ni_inhibition": "Ni 抑制",
    "Fe_single_high_Vmax": "Fe 单条件高 Vmax",
    "Ni_single_high_Vmax": "Ni 单条件高 Vmax",
    "Noion_single_high_Vmax": "Noion 单条件高 Vmax",
}


def group_percentile(frame, column, ascending=True):
    values = frame.groupby("analysis_group")[column].rank(method="average", pct=True, ascending=ascending)
    return values.fillna(0.5).clip(0, 1)


def load_source_candidates():
    columns = [
        "variant_id", "variant", "mutation_count", "aa_sequence", "predicted_ion_vmax_min",
        "predicted_ion_vmax_max", "predicted_noion_vmax_min", "predicted_noion_vmax_max",
        "experimental_ion_wt_vmax", "experimental_noion_wt_vmax", "predicted_vmax_min",
        "predicted_vmax_mean", "predicted_vmax_max", "experimental_WT", "margin_vs_wt_min",
        "minimum_standardized_margin", "minimum_component_task_spearman", "recommendation_status",
        "selection_tier", "concentration", "prediction_source", "mutation_reliability_status",
    ]
    rows = []
    for group, path in SOURCE_FILES.items():
        frame = pd.read_csv(path)
        keep = [column for column in columns if column in frame]
        frame = frame[keep].drop_duplicates("variant_id").copy()
        frame["analysis_group"] = group
        rows.append(frame)
    return pd.concat(rows, ignore_index=True, sort=False)


def residue_evidence_summary():
    links = pd.read_csv(RESIDUE / "variant_mutation_residue_feature_links.csv.gz")
    best = links.sort_values(
        ["mechanism_relevance_score", "site_feature_evidence_score", "local_delta_activation"],
        ascending=False,
    ).groupby(["analysis_group", "variant_id", "mutation"], sort=False).head(1).copy()
    best["is_mechanistic_feature"] = best.feature_interpretation_class.isin(
        ["active_site_or_omega_loop", "structural_context"]
    )
    best["is_identity_feature"] = best.feature_interpretation_class.eq("direct_residue_identity")
    best["is_signal_feature"] = best.feature_interpretation_class.eq("expression_or_secretion")
    best["has_opposing_evidence"] = (
        best.experimental_activity_state_opposing
        | best.experimental_active_vmax_opposing
        | best.objective_score_opposing
    )

    def explanations(frame):
        ordered = frame.sort_values("mechanism_relevance_score", ascending=False).head(5)
        return " | ".join(
            f"{row.mutation}->F{int(row.feature_id)}:{row.feature_interpretation_class},"
            f"delta={row.local_delta_activation:.2f},evidence={row.evidence_level}"
            for row in ordered.itertuples(index=False)
        )

    summary = best.groupby(["analysis_group", "variant_id"]).agg(
        residue_sites=("mutation", "nunique"),
        heldout_supported_sites=("heldout_association_supported", "sum"),
        activity_state_supported_sites=("experimental_activity_state_supported", "sum"),
        active_vmax_supported_sites=("experimental_active_vmax_supported", "sum"),
        objective_supported_sites=("objective_score_supported", "sum"),
        mechanistic_feature_sites=("is_mechanistic_feature", "sum"),
        identity_feature_sites=("is_identity_feature", "sum"),
        signal_or_secretion_sites=("is_signal_feature", "sum"),
        opposing_evidence_sites=("has_opposing_evidence", "sum"),
        closest_catalytic_distance_A=("minimum_catalytic_CA_distance_A", "min"),
        maximum_site_mechanism_score=("mechanism_relevance_score", "max"),
        mean_site_mechanism_score=("mechanism_relevance_score", "mean"),
    ).reset_index()
    text = best.groupby(["analysis_group", "variant_id"]).apply(explanations, include_groups=False).rename(
        "top_residue_mechanism_explanations"
    ).reset_index()
    return summary.merge(text, on=["analysis_group", "variant_id"], how="left")


def engineering_metrics(frame):
    output = frame.copy()
    response = output.analysis_group.str.endswith(("activation", "inhibition"))
    activation = output.analysis_group.str.endswith("activation")
    inhibition = output.analysis_group.str.endswith("inhibition")
    high_vmax = output.analysis_group.str.endswith("single_high_Vmax")

    output["engineering_effect_raw"] = np.nan
    output["conservative_margin_vs_experimental_WT"] = np.nan
    output["engineering_definition_zh"] = ""

    output.loc[activation, "engineering_effect_raw"] = (
        output.loc[activation, "predicted_ion_vmax_min"]
        - output.loc[activation, "predicted_noion_vmax_max"]
    )
    output.loc[activation, "conservative_margin_vs_experimental_WT"] = np.minimum(
        output.loc[activation, "predicted_ion_vmax_min"] - output.loc[activation, "experimental_ion_wt_vmax"],
        output.loc[activation, "experimental_noion_wt_vmax"] - output.loc[activation, "predicted_noion_vmax_max"],
    )
    output.loc[activation, "engineering_definition_zh"] = (
        "保守响应差=离子Vmax下界-Noion Vmax上界；WT裕量取离子增益与Noion下降的较小值"
    )

    output.loc[inhibition, "engineering_effect_raw"] = (
        output.loc[inhibition, "predicted_noion_vmax_min"]
        - output.loc[inhibition, "predicted_ion_vmax_max"]
    )
    output.loc[inhibition, "conservative_margin_vs_experimental_WT"] = np.minimum(
        output.loc[inhibition, "predicted_noion_vmax_min"] - output.loc[inhibition, "experimental_noion_wt_vmax"],
        output.loc[inhibition, "experimental_ion_wt_vmax"] - output.loc[inhibition, "predicted_ion_vmax_max"],
    )
    output.loc[inhibition, "engineering_definition_zh"] = (
        "保守抑制差=Noion Vmax下界-离子Vmax上界；WT裕量取Noion增益与离子下降的较小值"
    )

    output.loc[high_vmax, "engineering_effect_raw"] = output.loc[high_vmax, "margin_vs_wt_min"]
    output.loc[high_vmax, "conservative_margin_vs_experimental_WT"] = output.loc[high_vmax, "margin_vs_wt_min"]
    output.loc[high_vmax, "engineering_definition_zh"] = "保守高活性差=top2预测Vmax下界-实验WT"

    output["engineering_effect_percentile"] = group_percentile(output, "engineering_effect_raw")
    output["engineering_wt_margin_percentile"] = group_percentile(
        output, "conservative_margin_vs_experimental_WT"
    )
    output["standardized_margin_percentile"] = group_percentile(output, "minimum_standardized_margin")
    output["model_reliability_percentile"] = group_percentile(output, "minimum_component_task_spearman")
    output["mutation_simplicity_score"] = np.clip((6 - output.mutation_count.astype(float)) / 5, 0, 1)

    output["engineering_value_score"] = 100 * (
        0.40 * output.engineering_effect_percentile
        + 0.25 * output.engineering_wt_margin_percentile
        + 0.15 * output.standardized_margin_percentile
        + 0.10 * output.model_reliability_percentile
        + 0.10 * output.mutation_simplicity_score
    )
    return output


def interpretability_metrics(frame):
    output = frame.copy()
    denominator = output.residue_sites.clip(lower=1).astype(float)
    output["heldout_site_fraction"] = output.heldout_supported_sites / denominator
    output["activity_state_site_fraction"] = output.activity_state_supported_sites / denominator
    output["active_vmax_site_fraction"] = output.active_vmax_supported_sites / denominator
    output["objective_site_fraction"] = output.objective_supported_sites / denominator
    output["mechanistic_feature_fraction"] = output.mechanistic_feature_sites / denominator
    output["identity_feature_fraction"] = output.identity_feature_sites / denominator
    output["signal_or_secretion_fraction"] = output.signal_or_secretion_sites / denominator
    output["opposing_evidence_fraction"] = output.opposing_evidence_sites / denominator
    output["site_score_percentile"] = group_percentile(output, "site_level_interpretability_score")
    output["sequence_sae_score_percentile"] = group_percentile(output, "sae_interpretability_score")
    tier_value = output.site_evidence_tier.map({
        "active_vmax_convergent_site_evidence": 1.00,
        "active_vmax_single_source_site_evidence": 0.90,
        "activity_state_convergent_site_evidence": 0.80,
        "single_source_site_evidence": 0.58,
        "model_objective_site_evidence": 0.42,
        "local_representation_change_only": 0.20,
    }).fillna(0.20)
    output["interpretability_evidence_tier_score"] = tier_value
    raw = (
        0.25 * output.site_score_percentile
        + 0.15 * output.sequence_sae_score_percentile
        + 0.20 * output.heldout_site_fraction.clip(0, 1)
        + 0.10 * output.activity_state_site_fraction.clip(0, 1)
        + 0.15 * output.mechanistic_feature_fraction.clip(0, 1)
        + 0.10 * output.interpretability_evidence_tier_score
        + 0.05 * output.objective_site_fraction.clip(0, 1)
        - 0.08 * output.opposing_evidence_fraction.clip(0, 1)
        - 0.05 * output.identity_feature_fraction.clip(0, 1)
        - 0.03 * output.signal_or_secretion_fraction.clip(0, 1)
    )
    output["interpretability_priority_score"] = 100 * raw.clip(0, 1)
    return output


def assign_ranks(frame):
    output = frame.copy()
    output["experimental_complexity_penalty"] = np.clip(
        output.mutation_count.astype(float) - 3, 0, None
    ) * 3.5
    output["combined_priority_score_before_complexity_penalty"] = (
        0.60 * output.engineering_value_score + 0.40 * output.interpretability_priority_score
    )
    output["combined_priority_score"] = (
        output.combined_priority_score_before_complexity_penalty
        - output.experimental_complexity_penalty
    ).clip(0, 100)
    for score, name in (
        ("engineering_value_score", "engineering_value_rank_within_task"),
        ("interpretability_priority_score", "interpretability_rank_within_task"),
        ("combined_priority_score", "combined_priority_rank_within_task"),
    ):
        output[name] = output.groupby("analysis_group")[score].rank(method="min", ascending=False).astype(int)
    output["combined_priority_rank_overall"] = output.combined_priority_score.rank(
        method="min", ascending=False
    ).astype(int)
    task_size = output.groupby("analysis_group").variant_id.transform("size")
    output["combined_priority_percentile_within_task"] = 1 - (
        output.combined_priority_rank_within_task - 1
    ) / task_size.clip(lower=1)
    output["experimental_priority_tier"] = np.select(
        [
            output.combined_priority_percentile_within_task.ge(0.80)
            & output.engineering_value_score.ge(55)
            & output.mutation_count.le(5),
            output.combined_priority_percentile_within_task.ge(0.50),
        ],
        ["Tier_A_first_batch", "Tier_B_second_batch"],
        default="Tier_C_follow_up",
    )
    output["priority_rationale_zh"] = (
        "工程=" + output.engineering_value_score.round(1).astype(str)
        + "；解释=" + output.interpretability_priority_score.round(1).astype(str)
        + "；保守表型差=" + output.engineering_effect_raw.round(3).astype(str)
        + "；WT裕量=" + output.conservative_margin_vs_experimental_WT.round(3).astype(str)
        + "；留出位点=" + output.heldout_supported_sites.astype(int).astype(str)
        + "/" + output.residue_sites.astype(int).astype(str)
    )
    return output


def write_readme(frame):
    lines = [
        "# TEM1 金属实验验证优先级", "",
        "排序覆盖 Fe/Ni 激活、Fe/Ni 抑制以及 Fe/Ni/Noion 单条件高 Vmax。候选来自 TEM1_metal_v2 单一 1 mM 条件的 top2 回归结果，并与 ESMC-6B SAE 序列级和残基级证据合并。", "",
        "## 核心原则", "",
        "- 工程价值优先级衡量 Vmax 高低或离子响应/抑制差异，并加入实验 WT 裕量、最弱模型 Spearman 和突变数简洁性。",
        "- 可解释性优先级衡量残基级 SAE、留出突变、实验活性状态和结构相关 feature；氨基酸身份 feature、信号肽和反向证据会降权。",
        "- 综合优先级先计算 `0.60 * engineering_value_score + 0.40 * interpretability_priority_score`，再扣除透明的实验复杂度惩罚。",
        "- 实验复杂度惩罚：1-3 点不扣分，4 点扣 3.5 分，5 点扣 7 分；工程价值原始分不受影响。",
        "- 所有 rank 均为 1 最优。不同任务的原始 Vmax 差值不可直接比较，因此主要使用任务内 percentile。", "",
        "## 文件", "",
        "| file | meaning |", "|---|---|",
        "| `TEM1_metal_experimental_validation_priority.csv` | 全部候选及完整评分、证据和任务内排名。 |",
        "| `TEM1_metal_experimental_validation_top20_per_task.csv` | 每个任务综合排名前 20。 |",
        "| `by_objective/*.csv` | 七个任务各自的完整排名。 |", "",
        "## 关键列", "", "| column | meaning |", "|---|---|",
        "| `engineering_effect_raw` | 激活/抑制的保守离子差，或单条件高 Vmax 相对实验 WT 的保守增益。 |",
        "| `conservative_margin_vs_experimental_WT` | 多条件方向中最弱的实验 WT 裕量。 |",
        "| `engineering_value_score` | 0-100，越高越有工程价值。 |",
        "| `interpretability_priority_score` | 0-100，越高表示局部机制证据更集中；不等于机制已被实验验证。 |",
        "| `combined_priority_score` | 工程价值 60% + 可解释性 40%。 |",
        "| `experimental_complexity_penalty` | 对 4/5 点候选施加的首轮实验复杂度惩罚。 |",
        "| `engineering_value_rank_within_task` | 同一任务内工程价值排名。 |",
        "| `interpretability_rank_within_task` | 同一任务内可解释性排名。 |",
        "| `combined_priority_rank_within_task` | 同一任务内综合排名，建议作为默认实验排序。 |",
        "| `experimental_priority_tier` | Tier A 首批、Tier B 第二批、Tier C 后续。 |",
        "| `identity_feature_fraction` | 代表 feature 主要编码突变后氨基酸身份的位点比例，已在解释分中降权。 |",
        "| `signal_or_secretion_fraction` | 信号肽/分泌机制位点比例，需配合成熟蛋白量测定。 |",
        "| `top_residue_mechanism_explanations` | 每条候选最重要的突变-feature-证据摘要。 |", "",
        f"总候选记录：{len(frame)}；唯一序列：{frame.variant_id.nunique()}。", "",
    ]
    (OUT / "README_zh.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "by_objective").mkdir(parents=True, exist_ok=True)
    candidate = pd.read_csv(RESIDUE / "candidate_site_level_interpretability.csv")
    source = load_source_candidates()
    evidence = residue_evidence_summary()
    shared = [
        "analysis_group", "variant_id", "variant", "mutation_count", "aa_sequence",
        "minimum_standardized_margin", "minimum_component_task_spearman", "recommendation_status",
        "predicted_ion_vmax_min", "predicted_noion_vmax_max", "predicted_vmax_min", "experimental_WT",
        "margin_vs_wt_min", "site_level_interpretability_score", "site_evidence_tier",
        "sae_interpretability_score", "interpretability_tier", "top_site_level_explanations",
        "top_explanatory_features", "top_feature_descriptions",
    ]
    base = candidate[[column for column in shared if column in candidate]].copy()
    source_extra = source.drop(columns=[
        column for column in ["variant", "mutation_count", "aa_sequence"] if column in source
    ])
    duplicate = [
        column for column in source_extra.columns
        if column in base.columns and column not in {"analysis_group", "variant_id"}
    ]
    source_extra = source_extra.drop(columns=duplicate)
    merged = base.merge(source_extra, on=["analysis_group", "variant_id"], how="left", validate="many_to_one")
    merged = merged.merge(evidence, on=["analysis_group", "variant_id"], how="left", validate="many_to_one")
    required = ["residue_sites", "heldout_supported_sites", "mechanistic_feature_sites"]
    if merged[required].isna().any().any():
        raise RuntimeError("Missing residue interpretability evidence for ranked candidates")
    merged["objective_zh"] = merged.analysis_group.map(GROUP_LABELS_ZH)
    ranked = assign_ranks(interpretability_metrics(engineering_metrics(merged)))
    ranked = ranked.sort_values(
        ["analysis_group", "combined_priority_rank_within_task", "engineering_value_rank_within_task"]
    )

    preferred = [
        "objective_zh", "analysis_group", "variant", "mutation_count", "experimental_priority_tier",
        "engineering_value_score", "engineering_value_rank_within_task",
        "interpretability_priority_score", "interpretability_rank_within_task",
        "combined_priority_score_before_complexity_penalty", "experimental_complexity_penalty",
        "combined_priority_score", "combined_priority_rank_within_task", "combined_priority_rank_overall",
        "engineering_effect_raw", "conservative_margin_vs_experimental_WT", "engineering_definition_zh",
        "predicted_ion_vmax_min", "predicted_ion_vmax_max", "predicted_noion_vmax_min",
        "predicted_noion_vmax_max", "experimental_ion_wt_vmax", "experimental_noion_wt_vmax",
        "predicted_vmax_min", "predicted_vmax_mean", "predicted_vmax_max", "experimental_WT",
        "margin_vs_wt_min", "minimum_standardized_margin", "minimum_component_task_spearman",
        "site_level_interpretability_score", "sae_interpretability_score", "site_evidence_tier",
        "residue_sites", "heldout_supported_sites", "activity_state_supported_sites",
        "active_vmax_supported_sites", "objective_supported_sites", "mechanistic_feature_sites",
        "identity_feature_sites", "signal_or_secretion_sites", "opposing_evidence_sites",
        "closest_catalytic_distance_A", "maximum_site_mechanism_score", "mean_site_mechanism_score",
        "heldout_site_fraction", "activity_state_site_fraction", "mechanistic_feature_fraction",
        "identity_feature_fraction", "signal_or_secretion_fraction", "opposing_evidence_fraction",
        "priority_rationale_zh", "top_residue_mechanism_explanations", "top_site_level_explanations",
        "top_explanatory_features", "top_feature_descriptions", "recommendation_status", "selection_tier",
        "concentration", "prediction_source", "variant_id", "aa_sequence",
    ]
    columns = [column for column in preferred if column in ranked]
    columns += [column for column in ranked if column not in columns]
    ranked = ranked[columns]
    ranked.to_csv(OUT / "TEM1_metal_experimental_validation_priority.csv", index=False)
    top20 = ranked[ranked.combined_priority_rank_within_task.le(20)].copy()
    top20.to_csv(OUT / "TEM1_metal_experimental_validation_top20_per_task.csv", index=False)
    for group, frame in ranked.groupby("analysis_group", sort=True):
        frame.to_csv(OUT / "by_objective" / f"TEM1_{group}_experimental_priority.csv", index=False)
    write_readme(ranked)
    print({
        "ranked_rows": len(ranked), "unique_sequences": ranked.variant_id.nunique(),
        "tier_A": int(ranked.experimental_priority_tier.eq("Tier_A_first_batch").sum()),
        "top20_rows": len(top20), "output": str(OUT),
    })


if __name__ == "__main__":
    main()

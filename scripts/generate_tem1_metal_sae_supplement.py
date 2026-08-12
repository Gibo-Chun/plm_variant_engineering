"""Generate model-accuracy and dual-purpose variant supplements for TEM1 metal SAE report."""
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
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


ROOT = Path(REPO_ROOT)
METAL_V2 = ROOT / "output/conditioned_training/metal_v2"
RESULTS = METAL_V2 / "results"
CANDIDATES = ROOT / "output/conditioned_training/candidates/by_task"
SINGLE = CANDIDATES / "single_condition"
SAE = ROOT / "output/conditioned_training/combined_sae_interpretability_v2"
TABLES = SAE / "tables"
FIGURES = SAE / "figures"
SUPPLEMENT = SAE / "supplement"
MODEL_FILES = {
    "SaProt-650M": "saprot_650m_vmax",
    "DPLM-2-650M": "dplm2_650m_vmax",
    "ESMC-600M": "esmc_600m_vmax",
}
TASK_TITLES = {
    "TEM1_Fe_activation": "Fe 响应/激活",
    "TEM1_Fe_inhibition": "Fe 抑制",
    "TEM1_Ni_activation": "Ni 响应/激活",
    "TEM1_Ni_inhibition": "Ni 抑制",
    "TEM1_Fe_single_high_Vmax": "Fe 条件高 Vmax",
    "TEM1_Ni_single_high_Vmax": "Ni 条件高 Vmax",
    "TEM1_Noion_single_high_Vmax": "Noion 条件高 Vmax",
}
OBJECTIVE_SPECS = [
    ("TEM1_Fe_activation", CANDIDATES / "TEM1_Fe_activation_candidates.csv", "Fe", "response"),
    ("TEM1_Fe_inhibition", CANDIDATES / "TEM1_Fe_inhibition_candidates.csv", "Fe", "inhibition"),
    ("TEM1_Ni_activation", CANDIDATES / "TEM1_Ni_activation_candidates.csv", "Ni", "response"),
    ("TEM1_Ni_inhibition", CANDIDATES / "TEM1_Ni_inhibition_candidates.csv", "Ni", "inhibition"),
    ("TEM1_Fe_single_high_Vmax", SINGLE / "TEM1_Fe_single_condition_high_Vmax.csv", "Fe", "single"),
    ("TEM1_Ni_single_high_Vmax", SINGLE / "TEM1_Ni_single_condition_high_Vmax.csv", "Ni", "single"),
    ("TEM1_Noion_single_high_Vmax", SINGLE / "TEM1_Noion_single_condition_high_Vmax.csv", "Noion", "single"),
]


def load_predictions() -> pd.DataFrame:
    frames = []
    for model, stem in MODEL_FILES.items():
        path = RESULTS / f"{stem}_predictions.csv.gz"
        frame = pd.read_csv(path, compression="gzip")
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    combined["ion"] = combined.task.str.replace("TEM1_metal_", "", regex=False).str.replace("_log10Vmax_median", "", regex=False)
    return combined


def classification_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    thresholds = predictions.loc[predictions.activity.eq("inactive"), ["task", "label"]].groupby("task").label.max().to_dict()
    rows = []
    for (task, model, train_size, split), block in predictions.groupby(["task", "model", "train_size", "split"]):
        threshold = thresholds[task]
        if not math.isfinite(threshold):
            continue
        y_true = block.activity.eq("active").astype(int).to_numpy()
        y_pred = (block.prediction.to_numpy() >= threshold).astype(int)
        if y_true.sum() == 0 or (1 - y_true).sum() == 0:
            continue
        rows.append({
            "task": task, "ion": block.ion.iloc[0], "model": model, "train_size": train_size,
            "split": split, "n": len(block), "classification_accuracy": accuracy_score(y_true, y_pred),
            "classification_precision": precision_score(y_true, y_pred, zero_division=0),
            "classification_recall": recall_score(y_true, y_pred, zero_division=0),
            "classification_f1": f1_score(y_true, y_pred, zero_division=0),
            "active_classification_accuracy": float((y_pred[y_true == 1] == 1).mean()) if y_true.sum() else np.nan,
            "inactive_classification_accuracy": float((y_pred[y_true == 0] == 0).mean()) if (y_true == 0).sum() else np.nan,
        })
    return pd.DataFrame(rows)


def model_accuracy_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics = pd.concat(
        [pd.read_csv(RESULTS / f"{stem}_vmax.csv") for stem in ("saprot_650m", "dplm2_650m", "esmc_600m")],
        ignore_index=True,
    )
    metrics["ion"] = metrics.task.str.replace("TEM1_metal_", "", regex=False).str.replace("_log10Vmax_median", "", regex=False)
    classification = classification_metrics(predictions)
    full = metrics.merge(
        classification[classification.split.eq("test")].drop(columns=["split", "n", "ion"]),
        on=["task", "model", "train_size"], how="left",
    )
    validation_classification = classification[classification.split.eq("validation")].drop(columns=["split", "n", "ion"]).rename(
        columns={
            "classification_accuracy": "validation_classification_accuracy",
            "classification_precision": "validation_classification_precision",
            "classification_recall": "validation_classification_recall",
            "classification_f1": "validation_classification_f1",
        }
    )
    full = full.merge(validation_classification, on=["task", "model", "train_size"], how="left")
    full = full.sort_values(["ion", "model", "train_size"]).reset_index(drop=True)
    eight_k = full[full.train_size.eq(8000)].copy()
    aggregate = full.groupby(["ion", "model"], as_index=False).agg(
        mean_test_spearman=("spearman", "mean"),
        mean_test_rmse=("rmse", "mean"),
        mean_test_mae=("mae", "mean"),
        mean_active_test_spearman=("active_spearman", "mean"),
        mean_validation_spearman=("validation_spearman", "mean"),
        mean_classification_accuracy=("classification_accuracy", "mean"),
        mean_classification_f1=("classification_f1", "mean"),
    )
    return full, eight_k, aggregate, classification


def parameter_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"parameter": "train_size", "meaning": "训练集中用于拟合回归头的变体数量，通常为 1000/2000/4000/8000", "role": "衡量数据量收益；数值越大表示模型见过更多表型组合"},
        {"parameter": "inactive_fraction", "meaning": "训练、验证或测试集中失活变体占比，本项目固定为约 20%", "role": "避免失活变体压倒活性变体，使回归和分类评价更公平"},
        {"parameter": "n_validation / n_test", "meaning": "验证集和测试集独立变体数量", "role": "验证集用于选超参数，测试集用于最终报告，二者互不重叠"},
        {"parameter": "spearman", "meaning": "测试集预测值与实验值的 Spearman 秩相关", "role": "衡量排序正确性，适合高/低活性和响应型筛选"},
        {"parameter": "rmse", "meaning": "测试集均方根误差，单位为 log10 Vmax", "role": "衡量数值精度，受失活大误差影响较大"},
        {"parameter": "mae", "meaning": "测试集平均绝对误差", "role": "衡量典型预测偏差，比 RMSE 更稳健"},
        {"parameter": "active_spearman/rmse/mae", "meaning": "只计算活性变体子集的指标", "role": "评估对高活性候选的排序和定量能力，避免失活变体主导结果"},
        {"parameter": "inactive_rmse/mae", "meaning": "只计算失活变体子集的误差", "role": "识别模型是否把失活变体错误抬高或压低"},
        {"parameter": "validation_spearman/rmse/mae", "meaning": "验证集指标", "role": "用于选择 Ridge alpha 和训练规模，不应与测试集结论混淆"},
        {"parameter": "best_alpha", "meaning": "Ridge 正则化强度", "role": "alpha 越大越强调平滑；值反映特征空间对目标的线性可预测性"},
        {"parameter": "classification_accuracy", "meaning": "以失活阈值划分活性/失活的测试集分类准确率", "role": "补充排序指标，直接衡量是否能避开失活变体"},
        {"parameter": "classification_precision/recall/f1", "meaning": "活性类别的精确率、召回率和 F1", "role": "高精确率代表预测为高活性的候选更可靠；高召回率代表漏掉较少"},
    ])


def read_candidate_frame(task_id: str, path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["task_id"] = task_id
    return frame


def candidate_lookup() -> tuple[pd.DataFrame, dict[str, dict[str, pd.Series]]]:
    frames = [read_candidate_frame(task_id, path) for task_id, path, _, _ in OBJECTIVE_SPECS]
    all_candidates = pd.concat(frames, ignore_index=True, sort=False)
    lookup: dict[str, dict[str, pd.Series]] = {}
    for task_id, path, _, _ in OBJECTIVE_SPECS:
        frame = pd.read_csv(path)
        frame = frame.drop_duplicates("variant")
        lookup[task_id] = {str(variant): row for variant, row in frame.set_index("variant").iterrows()}
    return all_candidates, lookup


def engineering_variants(all_candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task_id, _, ion, mode in OBJECTIVE_SPECS:
        frame = all_candidates[all_candidates.task_id.eq(task_id)].copy()
        frame = frame[frame.variant.notna()].copy()
        if "mutation_count" in frame:
            frame = frame[pd.to_numeric(frame.mutation_count, errors="coerce").between(1, 5)].copy()
        frame["minimum_standardized_margin"] = pd.to_numeric(frame.get("minimum_standardized_margin"), errors="coerce")
        frame["minimum_component_task_spearman"] = pd.to_numeric(frame.get("minimum_component_task_spearman"), errors="coerce")
        if mode in ("response", "inhibition") and "recommendation_status" in frame:
            frame = frame[frame.recommendation_status.astype(str).str.contains("core", case=False, na=False)].copy()
        if mode == "single" and "selection_tier" in frame:
            frame = frame[frame.selection_tier.astype(str).str.contains("strict", case=False, na=False)].copy()
        if mode == "response":
            frame = frame[
                pd.to_numeric(frame.get("predicted_ion_vmax_min"), errors="coerce").gt(pd.to_numeric(frame.get("experimental_ion_wt_vmax"), errors="coerce"))
                & pd.to_numeric(frame.get("predicted_noion_vmax_max"), errors="coerce").lt(pd.to_numeric(frame.get("experimental_noion_wt_vmax"), errors="coerce"))
            ]
        elif mode == "inhibition":
            frame = frame[
                pd.to_numeric(frame.get("predicted_ion_vmax_max"), errors="coerce").lt(pd.to_numeric(frame.get("experimental_ion_wt_vmax"), errors="coerce"))
                & pd.to_numeric(frame.get("predicted_noion_vmax_min"), errors="coerce").gt(pd.to_numeric(frame.get("experimental_noion_wt_vmax"), errors="coerce"))
            ]
        frame = frame.sort_values(["minimum_standardized_margin", "minimum_component_task_spearman"], ascending=False)
        selected = frame.head(4).to_dict("records")
        for row in selected:
            variant = row["variant"]
            if mode == "single":
                pred_ion = row.get("predicted_vmax_min", np.nan)
                pred_ion_max = row.get("predicted_vmax_max", np.nan)
                pred_noion_min = pred_noion_max = np.nan
                exp_ion_wt = row.get("experimental_WT", np.nan)
                exp_noion_wt = np.nan
                top2_min = row.get("predicted_top2_min", np.nan)
                top2_mean = row.get("predicted_top2_mean", np.nan)
                top2_max = row.get("predicted_top2_max", np.nan)
            else:
                pred_ion = row.get("predicted_ion_vmax_min", np.nan)
                pred_ion_max = row.get("predicted_ion_vmax_max", np.nan)
                pred_noion_min = row.get("predicted_noion_vmax_min", np.nan)
                pred_noion_max = row.get("predicted_noion_vmax_max", np.nan)
                exp_ion_wt = row.get("experimental_ion_wt_vmax", np.nan)
                exp_noion_wt = row.get("experimental_noion_wt_vmax", np.nan)
                top2_min = row.get(f"predicted_{ion}_log10Vmax_top2_min", np.nan)
                top2_mean = row.get(f"predicted_{ion}_log10Vmax_top2_mean", np.nan)
                top2_max = row.get(f"predicted_{ion}_log10Vmax_top2_max", np.nan)
            rows.append({
                "objective_zh": TASK_TITLES[task_id], "task_id": task_id, "variant": variant,
                "mutation_count": row.get("mutation_count", np.nan), "selection_tier": row.get("selection_tier", ""),
                "recommendation_status": row.get("recommendation_status", ""),
                "minimum_standardized_margin": row.get("minimum_standardized_margin", np.nan),
                "minimum_component_task_spearman": row.get("minimum_component_task_spearman", np.nan),
                "predicted_ion_vmax_min": pred_ion, "predicted_ion_vmax_max": pred_ion_max,
                "predicted_noion_vmax_min": pred_noion_min, "predicted_noion_vmax_max": pred_noion_max,
                "predicted_top2_min": top2_min, "predicted_top2_mean": top2_mean, "predicted_top2_max": top2_max,
                "predicted_saprot_vmax": row.get(f"predicted_{ion}_log10Vmax_saprot_650m", np.nan),
                "predicted_saprot_wt_vmax": row.get(f"predicted_WT_{ion}_log10Vmax_saprot_650m", np.nan),
                "margin_saprot_vmax": row.get(f"margin_{ion}_log10Vmax_vs_WT_saprot_650m", np.nan),
                "predicted_esmc_vmax": row.get(f"predicted_{ion}_log10Vmax_esmc_600m", np.nan),
                "predicted_esmc_wt_vmax": row.get(f"predicted_WT_{ion}_log10Vmax_esmc_600m", np.nan),
                "margin_esmc_vmax": row.get(f"margin_{ion}_log10Vmax_vs_WT_esmc_600m", np.nan),
                "experimental_ion_wt_vmax": exp_ion_wt, "experimental_noion_wt_vmax": exp_noion_wt,
                "aa_sequence": row.get("aa_sequence", ""), "variant_id": row.get("variant_id", ""),
            })
    return pd.DataFrame(rows)


def interpretability_variants(
    priorities: pd.DataFrame,
    recommendations: pd.DataFrame,
    lookup: dict[str, dict[str, pd.Series]],
) -> pd.DataFrame:
    frame = priorities[priorities.family_type.eq("TEM1_metal")].copy()
    frame = frame[frame.mutation_count.le(3)].copy()
    rec = recommendations[recommendations.family_type.eq("TEM1_metal")][["task_id", "full_variant", "recommendation_evidence_tier", "key_mutation_for_ablation", "matched_single_ablation_variant", "hypothesis_reduced_construct"]].drop_duplicates("full_variant")
    frame = frame.merge(rec.rename(columns={"full_variant": "variant"}), on=["task_id", "variant"], how="left")
    rows = []
    for task_id, block in frame.groupby("task_id", sort=False):
        preferred = block[block.mutation_count.le(2) & block.interpretability_priority.ge(0.4) & block.mean_mutation_importance.ge(0.45) & block.positive_mutations.ge(1)]
        if preferred.empty:
            preferred = block[block.interpretability_priority.ge(0.35) & block.mean_mutation_importance.ge(0.4)]
        if preferred.empty:
            preferred = block
        selected = preferred.sort_values(["mutation_count", "interpretability_priority"], ascending=[True, False]).head(2)
        for row in selected.itertuples(index=False):
            ion = task_id.split("_", 2)[1] if task_id.startswith("TEM1_Fe") or task_id.startswith("TEM1_Ni") or task_id.startswith("TEM1_Noion") else ""
            if task_id.startswith("TEM1_Fe"):
                ion = "Fe"
            elif task_id.startswith("TEM1_Ni"):
                ion = "Ni"
            elif task_id.startswith("TEM1_Noion"):
                ion = "Noion"
            candidate = lookup.get(task_id, {}).get(str(row.variant))
            candidate = {} if candidate is None else candidate
            if ion == "Noion":
                predicted_saprot = candidate.get("predicted_Noion_log10Vmax_saprot_650m", np.nan)
                predicted_esmc = candidate.get("predicted_Noion_log10Vmax_esmc_600m", np.nan)
                wt_saprot = candidate.get("predicted_WT_Noion_log10Vmax_saprot_650m", np.nan)
                wt_esmc = candidate.get("predicted_WT_Noion_log10Vmax_esmc_600m", np.nan)
            else:
                predicted_saprot = candidate.get(f"predicted_{ion}_log10Vmax_saprot_650m", np.nan)
                predicted_esmc = candidate.get(f"predicted_{ion}_log10Vmax_esmc_600m", np.nan)
                wt_saprot = candidate.get(f"predicted_WT_{ion}_log10Vmax_saprot_650m", np.nan)
                wt_esmc = candidate.get(f"predicted_WT_{ion}_log10Vmax_esmc_600m", np.nan)
            rows.append({
                "objective_zh": TASK_TITLES[task_id], "task_id": task_id, "variant": row.variant,
                "mutation_count": row.mutation_count, "interpretability_priority": row.interpretability_priority,
                "engineering_value_priority": row.engineering_value_priority,
                "combined_experimental_priority": row.combined_experimental_priority,
                "mean_mutation_importance": row.mean_mutation_importance,
                "maximum_mutation_importance": row.maximum_mutation_importance,
                "positive_mutations": row.positive_mutations, "dispensable_mutations": row.dispensable_mutations,
                "combined_candidate_vs_WT_signature": row.combined_candidate_vs_WT_signature,
                "official_interpretability_fraction": row.official_interpretability_fraction,
                "predicted_primary_min": row.predicted_primary_min,
                "predicted_secondary_value": row.predicted_secondary_value,
                "predicted_noion_max": row.predicted_noion_max, "experimental_WT": row.experimental_WT,
                "recommendation_evidence_tier": row.recommendation_evidence_tier,
                "key_mutation_for_ablation": row.key_mutation_for_ablation,
                "matched_single_ablation_variant": row.matched_single_ablation_variant,
                "hypothesis_reduced_construct": row.hypothesis_reduced_construct,
                "predicted_saprot_vmax": predicted_saprot, "predicted_saprot_wt_vmax": wt_saprot,
                "predicted_esmc_vmax": predicted_esmc, "predicted_esmc_wt_vmax": wt_esmc,
                "aa_sequence": row.aa_sequence, "variant_id": row.variant_id,
                "candidate_source_path": row.candidate_source_path,
            })
    return pd.DataFrame(rows)


def candidate_funnel_table(
    priorities: pd.DataFrame,
    recommendations: pd.DataFrame,
    engineering: pd.DataFrame,
    interpretability: pd.DataFrame,
) -> pd.DataFrame:
    experimental_priority = pd.read_csv(
        ROOT / "output/conditioned_training/candidates/TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_priority.csv"
    )
    top20 = pd.read_csv(
        ROOT / "output/conditioned_training/candidates/TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_top20_per_task.csv"
    )
    rows = []
    for task_id, path, _, _ in OBJECTIVE_SPECS:
        frame = pd.read_csv(path)
        raw = len(frame)
        if "recommendation_status" in frame:
            directional = int(frame.recommendation_status.astype(str).eq("directional_core").sum())
            strict = int(frame.recommendation_status.astype(str).eq("strict_core").sum())
        else:
            directional = 0
            strict = int(frame.selection_tier.astype(str).eq("strict_single_condition").sum())
        analysis_group = task_id.removeprefix("TEM1_")
        previous_priority = int(experimental_priority.analysis_group.eq(analysis_group).sum())
        previous_top20 = int(top20.analysis_group.eq(analysis_group).sum())
        sae_reps = int(priorities[priorities.task_id.eq(task_id)].variant_id.nunique())
        current_recommendations = int(recommendations[recommendations.task_id.eq(task_id)].full_variant.nunique())
        current_supported = int(
            recommendations[
                recommendations.task_id.eq(task_id)
                & recommendations.recommendation_evidence_tier.eq("mechanistically_supported")
            ].full_variant.nunique()
        )
        current_engineering = int(engineering[engineering.task_id.eq(task_id)].variant_id.nunique())
        current_interpretability = int(interpretability[interpretability.task_id.eq(task_id)].variant_id.nunique())
        rows.append({
            "task_id": task_id, "objective_zh": TASK_TITLES[task_id],
            "raw_candidate_rows": raw, "directional_core_rows": directional, "strict_core_rows": strict,
            "previous_experimental_priority_rows": previous_priority, "previous_top20_rows": previous_top20,
            "sae_analyzed_representatives": sae_reps, "current_wetlab_recommendations": current_recommendations,
            "current_mechanistically_supported": current_supported,
            "current_engineering_supplement": current_engineering,
            "current_interpretability_supplement": current_interpretability,
        })
    return pd.DataFrame(rows)


def make_figures(full: pd.DataFrame, eight_k: pd.DataFrame, engineering: pd.DataFrame, interpretability: pd.DataFrame, priorities: pd.DataFrame) -> None:
    sns.set_theme(style="ticks", context="paper")
    pivot_spearman = eight_k.pivot_table(index="ion", columns="model", values="spearman")
    pivot_rmse = eight_k.pivot_table(index="ion", columns="model", values="rmse")
    pivot_mae = eight_k.pivot_table(index="ion", columns="model", values="mae")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1, 1, 1]})
    sns.heatmap(pivot_spearman, annot=True, fmt=".3f", cmap="viridis", vmin=0.6, vmax=0.9, ax=axes[0], cbar_kws={"label": "Spearman"})
    axes[0].set_title("8k test Spearman")
    sns.heatmap(pivot_rmse, annot=True, fmt=".3f", cmap="rocket_r", ax=axes[1], cbar_kws={"label": "RMSE"})
    axes[1].set_title("8k test RMSE (log10)")
    sns.heatmap(pivot_mae, annot=True, fmt=".3f", cmap="rocket_r", ax=axes[2], cbar_kws={"label": "MAE"})
    axes[2].set_title("8k test MAE (log10)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("TEM1 metal Vmax model accuracy across Fe / Ni / Noion")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"TEM1_metal_model_accuracy.{suffix}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metal_priorities = priorities[priorities.family_type.eq("TEM1_metal")].copy()
    engineering_ids = set(engineering.variant_id.astype(str))
    interpretation_ids = set(interpretability.variant_id.astype(str))
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.scatter(metal_priorities.engineering_value_priority, metal_priorities.interpretability_priority, s=12, alpha=0.30, color="#888888", edgecolors="none", label="All SAE-scored TEM1 metal candidates")
    engineering_points = metal_priorities[metal_priorities.variant_id.astype(str).isin(engineering_ids)]
    interpretation_points = metal_priorities[metal_priorities.variant_id.astype(str).isin(interpretation_ids)]
    ax.scatter(engineering_points.engineering_value_priority, engineering_points.interpretability_priority, s=42, alpha=0.85, color="#0072B2", edgecolors="none", label="Engineering variants")
    ax.scatter(interpretation_points.engineering_value_priority, interpretation_points.interpretability_priority, s=42, alpha=0.85, color="#009E73", edgecolors="none", label="Interpretability variants")
    ax.set(xlabel="Engineering value priority (task-normalized)", ylabel="Interpretability priority", title="Engineering vs interpretability variant selection")
    ax.legend(frameon=False, fontsize=8)
    sns.despine(ax=ax)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"TEM1_metal_engineering_vs_interpretability.{suffix}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    predictions = load_predictions()
    full, eight_k, aggregate, classification = model_accuracy_tables(predictions)
    parameters = parameter_table()
    all_candidates, lookup = candidate_lookup()
    engineering = engineering_variants(all_candidates)
    priorities = pd.read_csv(TABLES / "variant_engineering_interpretability_priorities.csv")
    recommendations = pd.read_csv(TABLES / "wetlab_validation_recommendations.csv")
    interpretability = interpretability_variants(priorities, recommendations, lookup)
    funnel = candidate_funnel_table(priorities, recommendations, engineering, interpretability)
    make_figures(full, eight_k, engineering, interpretability, priorities)

    full.to_csv(SUPPLEMENT / "TEM1_metal_model_accuracy_full.csv", index=False)
    eight_k.to_csv(SUPPLEMENT / "TEM1_metal_model_accuracy_8k.csv", index=False)
    aggregate.to_csv(SUPPLEMENT / "TEM1_metal_model_accuracy_1k_to_8k_summary.csv", index=False)
    classification.to_csv(SUPPLEMENT / "TEM1_metal_classification_accuracy_full.csv", index=False)
    parameters.to_csv(SUPPLEMENT / "TEM1_metal_parameter_meanings.csv", index=False)
    engineering.to_csv(SUPPLEMENT / "TEM1_metal_engineering_variants.csv", index=False)
    interpretability.to_csv(SUPPLEMENT / "TEM1_metal_interpretability_variants.csv", index=False)
    funnel.to_csv(SUPPLEMENT / "TEM1_metal_candidate_funnel.csv", index=False)
    (SUPPLEMENT / "TEM1_metal_supplement_manifest.json").write_text(
        json.dumps({
            "model_accuracy": {
                "source": "output/conditioned_training/metal_v2/results/*_vmax*.csv",
                "training_sizes": [1000, 2000, 4000, 8000],
                "inactive_fraction": 0.20,
                "metrics": ["spearman", "rmse", "mae", "active_spearman", "active_rmse", "active_mae", "classification_accuracy", "precision", "recall", "f1"],
            },
            "engineering_variants": {
                "source": "output/conditioned_training/candidates/by_task/*.csv and single_condition/*.csv",
                "selection": "top standardized margin per objective after feature-direction and strict tier filtering",
                "checks": ["SaProt-650M prediction", "ESMC-600M prediction", "top2 min/mean/max"],
            },
            "interpretability_variants": {
                "source": "combined_sae_interpretability_v2/tables/variant_engineering_interpretability_priorities.csv",
                "selection": "mutation count <= 3, interpretability priority, positive ablation evidence, SAE feature retention",
            },
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({
        "accuracy_rows": len(full), "eight_k_rows": len(eight_k), "classification_rows": len(classification),
        "engineering_variants": len(engineering), "interpretability_variants": len(interpretability),
        "funnel_rows": len(funnel),
        "output": str(SUPPLEMENT),
    })


if __name__ == "__main__":
    main()

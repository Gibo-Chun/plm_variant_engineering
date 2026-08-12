"""Analyze task signatures, mutation ablations, mechanisms, and priorities."""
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
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(REPO_ROOT)
OUT = ROOT / "output/conditioned_training/combined_sae_interpretability_v2"
TABLES = OUT / "tables"
BY_FAMILY = TABLES / "by_family"
BY_TASK = TABLES / "by_task"
SUPPLEMENT = OUT / "supplement"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"
METADATA_PATH = Path(
    str(HF_HUB_ROOT / "datasets--biohub--ESMC-SAE-Features/snapshots" / "c96112e96449231055d73ae6cd0f1dc61912f44b/uniref90_feature_table.parquet")
)
BRANCHES = ("official", "residual")
OFFSETS = {"EYFP": 6, "TEM1": 0}
MUTATION_RE = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])")
FAMILY_TITLES = {
    "TEM1_metal": "TEM1 金属离子任务 combined SAE 可解释性分析",
    "TEM1_temperature": "TEM1 温度任务 combined SAE 可解释性分析",
    "EYFP_temperature": "EYFP 温度任务 combined SAE 可解释性分析",
    "EYFP_pH": "EYFP pH 任务 combined SAE 可解释性分析",
}
COLORS = {
    "model_selected_candidate": "#0072B2", "experimental_high": "#009E73",
    "experimental_near_WT": "#E69F00", "experimental_inactive_or_low": "#D55E00",
    "WT": "#222222", "leave_one_mutation_out_reversion": "#999999",
}


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def minmax(values: pd.Series, neutral: float = 0.5) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    valid = values.dropna()
    if valid.empty or valid.max() == valid.min():
        return pd.Series(neutral, index=values.index)
    return ((values - valid.min()) / (valid.max() - valid.min())).fillna(neutral)


def spearman_vector(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xr = rankdata(x, axis=0)
    yr = rankdata(y)
    xc = xr - xr.mean(axis=0, keepdims=True)
    yc = yr - yr.mean()
    denominator = np.sqrt(np.square(xc).sum(axis=0) * np.square(yc).sum())
    correlation = np.divide((xc * yc[:, None]).sum(axis=0), denominator, out=np.zeros(x.shape[1]), where=denominator > 0)
    return np.nan_to_num(correlation)


def truncate(text: object, limit: int = 240) -> str:
    value = "" if pd.isna(text) else str(text).strip()
    return value if len(value) <= limit else value[: limit - 3] + "..."


def region_annotation(protein: str, mutation: str) -> str:
    match = MUTATION_RE.fullmatch(mutation)
    position = int(match.group(2)) if match else -1
    if protein == "TEM1":
        if 1 <= position <= 23:
            return "N-terminal signal peptide / export determinant"
        if min(abs(position - site) for site in (70, 73, 130, 166, 170, 234)) <= 3:
            return "canonical catalytic or substrate-recognition neighborhood"
        if 164 <= position <= 179:
            return "omega loop and active-site dynamics region"
        if 230 <= position <= 240:
            return "substrate-recognition wall"
        return "TEM1 folded scaffold outside canonical catalytic motifs"
    if 65 <= position <= 67:
        return "chromophore-forming triad"
    if any(start <= position <= stop for start, stop in ((145, 150), (200, 205), (220, 223))):
        return "chromophore proton-transfer or packing neighborhood"
    if position <= 10 or position >= 225:
        return "barrel terminal region"
    return "EYFP beta-barrel scaffold"


def mechanism_action(category: object, region: str) -> str:
    category_text = str(category).lower()
    if "catal" in category_text or "ligand" in category_text or "metal" in category_text:
        return "改变底物/金属配位邻域的电荷、几何或催化构象占比"
    if "struct" in category_text or "secondary" in category_text or "fold" in category_text:
        return "改变局部二级结构、核心堆积或构象稳定性"
    if "membrane" in category_text or "signal" in category_text or "local" in category_text or "export" in region.lower():
        return "改变信号肽识别、分泌效率或成熟蛋白产量，而未必直接改变本征催化"
    if "disorder" in category_text or "flex" in category_text:
        return "改变局部柔性、环区开闭或构象交换"
    if "family" in category_text or "domain" in category_text:
        return "改变家族特异构象或结构域内相互作用网络"
    return "改变模型识别到的局部序列-结构状态；具体物理机制仍待验证"


def annotation_compatibility(region: str, category: object, summary: object, above_threshold: bool) -> str:
    if not above_threshold:
        return "below_threshold_not_interpreted"
    text = f"{category} {summary}".lower()
    incompatible_terms = (
        "gpcr", "histidine kinase", "two-component", "nuclease", "collagen", "eukaryotic",
        "transcription factor", "abc transporter", "7tm receptor", "ribonucleoprotein",
    )
    if any(term in text for term in incompatible_terms):
        return "cross_family_label_not_interpreted"
    if "membrane-spanning" in text or "transmembrane hel" in text:
        return "compatible_signal_context" if "signal peptide" in region.lower() else "cross_family_label_not_interpreted"
    if str(category).lower() in {"structural motif", "secondary structure", "compositional bias", "protein family", "protein domain"}:
        return "compatible_generic_annotation"
    return "compatible_but_nonspecific_annotation"


class FeatureData:
    def __init__(self) -> None:
        self.sequences = pd.read_csv(OUT / "analysis_sequences.csv").reset_index(drop=True)
        self.membership = pd.read_csv(OUT / "analysis_membership.csv")
        self.links = pd.read_csv(OUT / "candidate_leave_one_out_links.csv")
        self.tasks = pd.read_csv(OUT / "task_manifest.csv")
        cache = np.load(OUT / "combined_sae_features.npz", allow_pickle=False)
        self.features = {
            "official": cache["official_pooled"].astype(np.float32),
            "residual": cache["residual_pooled"].astype(np.float32),
        }
        self.reconstruction = cache["reconstruction_metrics"].astype(np.float32)
        self.id_to_index = {str(value): index for index, value in enumerate(cache["variant_ids"].astype(str))}
        self.official_metadata = pd.read_parquet(METADATA_PATH).sort_values("feature_id").reset_index(drop=True)
        if len(self.official_metadata) != 16384 or not np.array_equal(self.official_metadata.feature_id.to_numpy(), np.arange(16384)):
            raise ValueError("Authoritative official SAE metadata must contain feature IDs 0..16383")
        self.metadata_by_id = self.official_metadata.set_index("feature_id")
        self.local = self._build_local_lookup(cache)

    @staticmethod
    def _build_local_lookup(cache) -> dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]:
        sequence = cache["local_sequence_index"].astype(np.int32)
        position = cache["local_residue_position"].astype(np.int32)
        branch = cache["local_branch"].astype(np.int8)
        feature = cache["local_feature_id"].astype(np.int32)
        activation = cache["local_activation"].astype(np.float32)
        order = np.lexsort((feature, branch, position, sequence))
        sequence, position, branch, feature, activation = [values[order] for values in (sequence, position, branch, feature, activation)]
        boundaries = np.flatnonzero(
            np.r_[True, (sequence[1:] != sequence[:-1]) | (position[1:] != position[:-1]) | (branch[1:] != branch[:-1]), True]
        )
        lookup = {}
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            lookup[(int(sequence[start]), int(position[start]), int(branch[start]))] = (feature[start:stop], activation[start:stop])
        return lookup


def task_signatures(data: FeatureData):
    signatures: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    association_rows = []
    quality_rows = []
    for task in data.tasks.itertuples(index=False):
        subset = data.membership[
            data.membership.task_id.eq(task.task_id)
            & data.membership.analysis_class.isin(["experimental_high", "experimental_near_WT", "experimental_inactive_or_low"])
        ].drop_duplicates("variant_id")
        indices = np.asarray([data.id_to_index[str(value)] for value in subset.variant_id], dtype=int)
        y = pd.to_numeric(subset.experimental_score, errors="coerce").to_numpy(float)
        high_mask = subset.analysis_class.eq("experimental_high").to_numpy()
        baseline_mask = ~high_mask
        signatures[task.task_id] = {}
        branch_apparent_scores = []
        for branch in BRANCHES:
            x = data.features[branch][indices]
            prevalence = (x > 0).sum(axis=0)
            correlation = spearman_vector(x, y)
            effect = x[high_mask].mean(axis=0) - x[baseline_mask].mean(axis=0)
            std = x.std(axis=0)
            positive_std = std[std > 0]
            floor = max(float(np.median(positive_std)) * 0.1 if len(positive_std) else 1e-4, 1e-4)
            standardized_effect = effect / np.maximum(std, floor)
            association_score = np.abs(correlation) * np.sqrt(prevalence / max(len(x), 1))
            association_score[prevalence < 2] = 0
            selected = np.argsort(association_score)[-128:]
            selected = selected[association_score[selected] > 0]
            weights = correlation[selected] / np.maximum(std[selected], floor)
            normalization = max(float(np.abs(weights).sum()), 1e-8)
            signatures[task.task_id][branch] = {
                "feature_ids": selected.astype(np.int32), "weights": weights.astype(np.float32),
                "normalization": np.asarray([normalization], dtype=np.float32), "std": std[selected].astype(np.float32),
            }
            apparent = (x[:, selected] @ weights) / normalization if len(selected) else np.zeros(len(x))
            branch_apparent_scores.append(apparent)
            top = selected[np.argsort(association_score[selected])[-24:][::-1]] if len(selected) else []
            for rank, feature_id in enumerate(top, 1):
                row = {
                    "task_id": task.task_id, "family_type": task.family_type, "branch": branch,
                    "feature_id": int(feature_id), "association_rank": rank,
                    "spearman_with_experimental_score": correlation[feature_id],
                    "high_minus_baseline_activation": effect[feature_id],
                    "standardized_high_minus_baseline": standardized_effect[feature_id],
                    "control_prevalence": int(prevalence[feature_id]), "control_n": len(x),
                    "association_score": association_score[feature_id],
                }
                if branch == "official":
                    metadata = data.metadata_by_id.loc[int(feature_id)]
                    row.update({
                        "category": metadata.category, "description": metadata.description,
                        "summary": metadata.summary, "activation_pattern": metadata.activation_pattern,
                        "threshold": metadata.threshold, "uniref90_frequency": metadata.uniref90_frequency,
                    })
                else:
                    row.update({
                        "category": "Uninterpreted residual feature", "description": "",
                        "summary": "Residual branch has no curated biological label.",
                        "activation_pattern": "", "threshold": np.nan, "uniref90_frequency": np.nan,
                    })
                association_rows.append(row)
        combined_score = np.mean(np.stack(branch_apparent_scores), axis=0)
        apparent_spearman = float(spearman_vector(combined_score[:, None], y)[0])
        apparent_auc = float(roc_auc_score(high_mask.astype(int), combined_score)) if high_mask.any() and baseline_mask.any() else np.nan
        quality_rows.append({
            "task_id": task.task_id, "family_type": task.family_type, "experimental_controls": len(subset),
            "experimental_high_n": int(high_mask.sum()), "baseline_n": int(baseline_mask.sum()),
            "apparent_signature_spearman": apparent_spearman, "apparent_high_vs_baseline_AUROC": apparent_auc,
            "validation_status": "descriptive_in_sample_not_predictive_validation",
        })
    return signatures, pd.DataFrame(association_rows), pd.DataFrame(quality_rows)


def signature_delta(vector_a: np.ndarray, vector_b: np.ndarray, signature: dict[str, np.ndarray]) -> float:
    ids = signature["feature_ids"]
    if not len(ids):
        return 0.0
    return float(((vector_a[ids] - vector_b[ids]) * signature["weights"]).sum() / signature["normalization"][0])


def local_vectors(data: FeatureData, sequence_index: int, positions: range, branch_code: int) -> dict[int, float]:
    values: defaultdict[int, float] = defaultdict(float)
    count = 0
    for position in positions:
        item = data.local.get((sequence_index, position, branch_code))
        if item is None:
            continue
        count += 1
        ids, activations = item
        for feature_id, activation in zip(ids, activations):
            values[int(feature_id)] += float(activation)
    if count:
        for feature_id in list(values):
            values[feature_id] /= count
    return dict(values)


def local_difference(a: dict[int, float], b: dict[int, float]) -> dict[int, float]:
    return {feature_id: a.get(feature_id, 0.0) - b.get(feature_id, 0.0) for feature_id in set(a) | set(b)}


def recurrence_lookup(tasks: pd.DataFrame) -> dict[str, dict[str, tuple[int, float, float]]]:
    output = {}
    for task in tasks.itertuples(index=False):
        frame = pd.read_csv(task.candidate_path)
        frame = frame[frame.variant.notna()].copy()
        score_column = next((column for column in ("minimum_standardized_margin", "margin_vs_wt_min", "source_score", "predicted_vmax_min") if column in frame), None)
        scores = pd.to_numeric(frame[score_column], errors="coerce") if score_column else pd.Series(np.nan, index=frame.index)
        mapping = {}
        mutations = sorted({item.replace("_", "") for value in frame.variant.astype(str) for item in value.split(",") if MUTATION_RE.fullmatch(item.replace("_", ""))})
        for mutation in mutations:
            carriers = frame.variant.astype(str).map(lambda value: mutation in {item.replace("_", "") for item in value.split(",")})
            mapping[mutation] = (int(carriers.sum()), float(carriers.mean()), float(scores[carriers].mean()))
        output[task.task_id] = mapping
    return output


def mutation_analysis(data: FeatureData, signatures, associations: pd.DataFrame) -> pd.DataFrame:
    recurrence = recurrence_lookup(data.tasks)
    rows = []
    for link in data.links.itertuples(index=False):
        candidate_index = data.id_to_index[str(link.candidate_variant_id)]
        reverted_index = data.id_to_index[str(link.reverted_variant_id)]
        match = MUTATION_RE.fullmatch(str(link.removed_mutation))
        canonical_position = int(match.group(2))
        sequence_position = canonical_position + OFFSETS[str(link.protein)]
        branch_contribution = {}
        local_alignment = {}
        local_l1 = {}
        local_differences = {}
        for branch_code, branch in enumerate(BRANCHES):
            branch_contribution[branch] = signature_delta(
                data.features[branch][candidate_index], data.features[branch][reverted_index], signatures[link.task_id][branch]
            )
            candidate_local = local_vectors(data, candidate_index, range(sequence_position - 2, sequence_position + 3), branch_code)
            reverted_local = local_vectors(data, reverted_index, range(sequence_position - 2, sequence_position + 3), branch_code)
            difference = local_difference(candidate_local, reverted_local)
            local_differences[branch] = difference
            local_l1[branch] = float(sum(abs(value) for value in difference.values()) / 5.0)
            signature = signatures[link.task_id][branch]
            weight_lookup = dict(zip(signature["feature_ids"].tolist(), signature["weights"].tolist()))
            local_alignment[branch] = float(sum(value * weight_lookup.get(feature_id, 0.0) for feature_id, value in difference.items()) / max(float(signature["normalization"][0]), 1e-8))
        official_diff = local_differences["official"]
        signature = signatures[link.task_id]["official"]
        official_weight = dict(zip(signature["feature_ids"].tolist(), signature["weights"].tolist()))
        candidate_exact = local_vectors(data, candidate_index, range(sequence_position, sequence_position + 1), 0)
        reverted_exact = local_vectors(data, reverted_index, range(sequence_position, sequence_position + 1), 0)
        exact_diff = local_difference(candidate_exact, reverted_exact)
        above_threshold_ids = []
        for feature_id in exact_diff:
            threshold = safe_float(data.metadata_by_id.loc[feature_id, "threshold"], np.inf)
            if max(candidate_exact.get(feature_id, 0.0), reverted_exact.get(feature_id, 0.0)) >= threshold:
                above_threshold_ids.append(feature_id)
        ranked_official = sorted(
            above_threshold_ids,
            key=lambda feature_id: abs(exact_diff[feature_id] * official_weight.get(feature_id, 0.0)),
            reverse=True,
        )
        if not ranked_official:
            ranked_official = sorted(above_threshold_ids, key=lambda feature_id: abs(exact_diff[feature_id]), reverse=True)
        official_feature = int(ranked_official[0]) if ranked_official else -1
        if official_feature >= 0:
            metadata = data.metadata_by_id.loc[official_feature]
            official_category = metadata.category
            official_summary = metadata.summary
            official_threshold = safe_float(metadata.threshold, np.nan)
            official_activation = candidate_exact.get(official_feature, 0.0)
            reverted_activation = reverted_exact.get(official_feature, 0.0)
        else:
            official_category, official_summary, official_threshold = "No threshold-passing official feature", "", np.nan
            official_activation, reverted_activation = 0.0, 0.0
        residual_diff = local_differences["residual"]
        residual_feature = max(residual_diff, key=lambda feature_id: abs(residual_diff[feature_id])) if residual_diff else -1
        recurrence_count, recurrence_fraction, carrier_score = recurrence.get(link.task_id, {}).get(str(link.removed_mutation), (0, 0.0, np.nan))
        total_contribution = float(np.mean([branch_contribution["official"], branch_contribution["residual"]]))
        denominator = abs(branch_contribution["official"]) + abs(branch_contribution["residual"])
        official_fraction = abs(branch_contribution["official"]) / denominator if denominator else 0.0
        region = region_annotation(str(link.protein), str(link.removed_mutation))
        above_threshold = bool(
            official_feature >= 0 and np.isfinite(official_threshold)
            and max(official_activation, reverted_activation) >= official_threshold
        )
        compatibility = annotation_compatibility(region, official_category, official_summary, above_threshold)
        rows.append({
            "task_id": link.task_id, "family_type": link.family_type, "protein": link.protein,
            "candidate_variant_id": link.candidate_variant_id, "candidate_variant": link.candidate_variant,
            "reverted_variant_id": link.reverted_variant_id, "reverted_variant": link.reverted_variant,
            "mutation": link.removed_mutation, "canonical_position": canonical_position,
            "sequence_position": sequence_position, "candidate_mutation_count": link.candidate_mutation_count,
            "official_sequence_signature_contribution": branch_contribution["official"],
            "residual_sequence_signature_contribution": branch_contribution["residual"],
            "combined_sequence_signature_contribution": total_contribution,
            "official_local_signature_alignment": local_alignment["official"],
            "residual_local_signature_alignment": local_alignment["residual"],
            "official_local_activation_L1": local_l1["official"], "residual_local_activation_L1": local_l1["residual"],
            "official_contribution_fraction": official_fraction,
            "top_official_feature_id": official_feature, "top_official_feature_category": official_category,
            "top_official_feature_summary": official_summary, "top_official_feature_candidate_activation": official_activation,
            "top_official_feature_reverted_activation": reverted_activation,
            "top_official_feature_threshold": official_threshold,
            "official_feature_above_threshold": above_threshold,
            "official_annotation_compatibility": compatibility,
            "top_residual_feature_id": int(residual_feature),
            "top_residual_feature_delta": residual_diff.get(residual_feature, 0.0),
            "full_candidate_recurrence_count": recurrence_count, "full_candidate_recurrence_fraction": recurrence_fraction,
            "full_candidate_carrier_mean_engineering_score": carrier_score,
            "structural_region": region,
        })
    result = pd.DataFrame(rows)
    ranked_groups = []
    for task_id, block in result.groupby("task_id", sort=False):
        block = block.copy()
        block["positive_contribution_rank"] = block.combined_sequence_signature_contribution.rank(pct=True)
        block["local_positive_rank"] = block[["official_local_signature_alignment", "residual_local_signature_alignment"]].mean(axis=1).rank(pct=True)
        compatible = block.official_annotation_compatibility.str.startswith("compatible").astype(float)
        block["mutation_importance_score"] = (
            0.45 * block.positive_contribution_rank
            + 0.20 * minmax(block.full_candidate_recurrence_fraction)
            + 0.15 * block.official_contribution_fraction
            + 0.10 * block.local_positive_rank
            + 0.10 * compatible
        )
        block["mutation_role"] = np.select(
            [
                block.combined_sequence_signature_contribution.le(0),
                block.mutation_importance_score.ge(0.65),
                block.mutation_importance_score.ge(0.45),
            ],
            ["dispensable_or_antagonistic", "key_supporting", "context_supporting"],
            default="weak_or_uncertain",
        )
        ranked_groups.append(block)
    return pd.concat(ranked_groups, ignore_index=True)


def variant_priorities(data: FeatureData, mutations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = data.membership[data.membership.analysis_class.eq("model_selected_candidate")].drop_duplicates(["task_id", "variant_id"]).copy()
    mutation_summary = mutations.groupby(["task_id", "candidate_variant_id"]).agg(
        mean_mutation_importance=("mutation_importance_score", "mean"),
        maximum_mutation_importance=("mutation_importance_score", "max"),
        official_interpretability_fraction=("official_contribution_fraction", "mean"),
        positive_mutations=("combined_sequence_signature_contribution", lambda values: int((values > 0).sum())),
        dispensable_mutations=("mutation_role", lambda values: int(values.eq("dispensable_or_antagonistic").sum())),
    ).reset_index().rename(columns={"candidate_variant_id": "variant_id"})
    candidates = candidates.merge(mutation_summary, on=["task_id", "variant_id"], how="left")
    score_rows = []
    for row in candidates.itertuples(index=False):
        index = data.id_to_index[str(row.variant_id)]
        wt_id = data.sequences[(data.sequences.protein.eq(row.protein)) & data.sequences.variant.eq("WT")].variant_id.iloc[0]
        wt_index = data.id_to_index[str(wt_id)]
        branch_scores = {
            branch: signature_delta(data.features[branch][index], data.features[branch][wt_index], signatures_global[row.task_id][branch])
            for branch in BRANCHES
        }
        score_rows.append({"task_id": row.task_id, "variant_id": row.variant_id, "official_candidate_vs_WT_signature": branch_scores["official"], "residual_candidate_vs_WT_signature": branch_scores["residual"], "combined_candidate_vs_WT_signature": np.mean(list(branch_scores.values()))})
    candidates = candidates.merge(pd.DataFrame(score_rows), on=["task_id", "variant_id"], how="left")
    ranked = []
    for task_id, block in candidates.groupby("task_id", sort=False):
        block = block.copy()
        block["engineering_value_priority"] = minmax(block.engineering_score)
        block["signature_priority"] = minmax(block.combined_candidate_vs_WT_signature)
        block["simplicity_priority"] = 1 - (block.mutation_count - 1).clip(0, 4) / 4
        block["interpretability_priority"] = (
            0.45 * block.mean_mutation_importance.fillna(0)
            + 0.25 * block.official_interpretability_fraction.fillna(0)
            + 0.20 * block.signature_priority
            + 0.10 * (1 - block.dispensable_mutations.fillna(block.mutation_count) / block.mutation_count.clip(lower=1))
        )
        block["combined_experimental_priority"] = (
            0.55 * block.engineering_value_priority + 0.30 * block.interpretability_priority + 0.15 * block.simplicity_priority
        )
        block = block.sort_values("combined_experimental_priority", ascending=False)
        clusters: list[set[str]] = []
        cluster_ids, representative = [], []
        for variant in block.variant:
            mutation_set = set(str(variant).split(","))
            assignment = None
            for cluster_id, existing in enumerate(clusters, 1):
                union = mutation_set | existing
                if union and len(mutation_set & existing) / len(union) >= 0.6:
                    assignment = cluster_id
                    break
            if assignment is None:
                clusters.append(mutation_set)
                assignment = len(clusters)
                representative.append(True)
            else:
                representative.append(False)
            cluster_ids.append(assignment)
        block["redundancy_cluster"] = cluster_ids
        block["cluster_representative"] = representative
        block["combined_priority_rank"] = block.combined_experimental_priority.rank(ascending=False, method="first").astype(int)
        ranked.append(block)
    priorities = pd.concat(ranked, ignore_index=True)

    recommendations = []
    for task_id, block in priorities.groupby("task_id", sort=False):
        supported = block[
            block.positive_mutations.ge(1)
            & block.combined_candidate_vs_WT_signature.gt(0)
            & block.mean_mutation_importance.ge(0.45)
        ]
        selected = supported[supported.cluster_representative].head(5)
        if len(selected) < 3:
            selected = pd.concat([
                selected, supported[~supported.variant_id.isin(selected.variant_id)]
            ]).drop_duplicates("variant_id").head(5)
        if len(selected) < 3:
            fallback = block[~block.variant_id.isin(selected.variant_id)].head(3 - len(selected))
            selected = pd.concat([selected, fallback])
        task_mutations = mutations[mutations.task_id.eq(task_id)]
        for row in selected.itertuples(index=False):
            linked = task_mutations[task_mutations.candidate_variant_id.eq(row.variant_id)].sort_values("mutation_importance_score", ascending=False)
            kept_mask = linked.mutation_role.isin(["key_supporting", "context_supporting"]) & linked.combined_sequence_signature_contribution.gt(0)
            kept = linked[kept_mask].mutation.tolist()
            filtered = linked[~kept_mask].mutation.tolist()
            key = linked.iloc[0].mutation if len(linked) else ""
            ablation = linked.iloc[0].reverted_variant if len(linked) else ""
            supported_tier = bool(
                safe_float(row.positive_mutations) >= 1
                and safe_float(row.combined_candidate_vs_WT_signature) > 0
                and safe_float(row.mean_mutation_importance) >= 0.45
            )
            recommendations.append({
                "task_id": task_id, "family_type": row.family_type, "protein": row.protein,
                "full_variant": row.variant, "mutation_count": row.mutation_count,
                "engineering_value_priority": row.engineering_value_priority,
                "interpretability_priority": row.interpretability_priority,
                "combined_experimental_priority": row.combined_experimental_priority,
                "combined_priority_rank": row.combined_priority_rank,
                "predicted_primary_min": row.predicted_primary_min,
                "predicted_secondary_value": row.predicted_secondary_value,
                "predicted_noion_max": row.predicted_noion_max,
                "experimental_WT": row.experimental_WT, "minimum_component_task_spearman": row.minimum_component_task_spearman,
                "key_mutation_for_ablation": key, "matched_single_ablation_variant": ablation,
                "hypothesis_reduced_construct": ",".join(kept) if kept else "none_supported",
                "filtered_less_important_mutations": ",".join(filtered),
                "recommendation_evidence_tier": "mechanistically_supported" if supported_tier else "engineering_only_exploratory",
                "reduced_construct_status": "hypothesis_only_requires_PLM_rescoring_and_wetlab_validation",
                "redundancy_cluster": row.redundancy_cluster,
                "candidate_source_path": row.candidate_source_path,
            })
    return priorities, pd.DataFrame(recommendations)


def mechanism_hypotheses(mutations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task_id, block in mutations.groupby("task_id", sort=False):
        collapsed = block.sort_values("mutation_importance_score", ascending=False).drop_duplicates("mutation").head(8)
        for rank, row in enumerate(collapsed.itertuples(index=False), 1):
            action = mechanism_action(row.top_official_feature_category, row.structural_region)
            compatible = str(row.official_annotation_compatibility).startswith("compatible")
            if row.top_official_feature_id >= 0:
                official_evidence = (
                    f"official feature {row.top_official_feature_id} ({row.top_official_feature_category}); "
                    f"candidate activation={row.top_official_feature_candidate_activation:.3f}, "
                    f"threshold={row.top_official_feature_threshold:.3f}; compatibility={row.official_annotation_compatibility}"
                )
            else:
                official_evidence = "no threshold-passing official feature mapped at the mutation site"
            if compatible:
                semantic_statement = f"结合阈值通过且背景兼容的 {official_evidence}，推测该突变可能通过{action}。"
            else:
                semantic_statement = (
                    f"虽然检测到 {official_evidence}，但该标签低于阈值或与本蛋白背景不兼容，因此不据此赋予具体生物学机制；"
                    "当前仅保留结构位置和 residual 数值关联。"
                )
            hypothesis = (
                f"{row.mutation} 位于 {row.structural_region}。逐一回复该突变后，combined 任务签名贡献为 "
                f"{row.combined_sequence_signature_contribution:.3f}；官方分支占绝对贡献的 "
                f"{100 * row.official_contribution_fraction:.1f}%。{semantic_statement}"
                "该解释是模型关联假设，不等同于因果或金属直接配位证据。"
            )
            rows.append({
                "task_id": task_id, "family_type": row.family_type, "mechanism_rank": rank,
                "mutation": row.mutation, "mutation_role": row.mutation_role,
                "structural_region": row.structural_region, "official_feature_id": row.top_official_feature_id,
                "official_feature_category": row.top_official_feature_category,
                "official_annotation_compatibility": row.official_annotation_compatibility,
                "official_feature_summary": truncate(row.top_official_feature_summary, 500),
                "residual_feature_id": row.top_residual_feature_id,
                "residual_evidence_statement": "Unlabeled residual association; no biological name assigned.",
                "mechanistic_hypothesis_zh": hypothesis,
                "preferred_validation": f"比较完整候选、{row.reverted_variant}（去除 {row.mutation}）与 WT；同步测定目标条件和匹配对照条件。",
            })
    return pd.DataFrame(rows)


def save_figure(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figures(data: FeatureData, associations: pd.DataFrame, mutations: pd.DataFrame, priorities: pd.DataFrame) -> dict[str, list[Path]]:
    sns.set_theme(style="ticks", context="paper")
    outputs: dict[str, list[Path]] = defaultdict(list)
    for family_type, title in FAMILY_TITLES.items():
        membership = data.membership[data.membership.family_type.eq(family_type)].copy()
        class_priority = {"model_selected_candidate": 0, "experimental_high": 1, "experimental_near_WT": 2, "experimental_inactive_or_low": 3, "WT": 4, "leave_one_mutation_out_reversion": 5}
        membership["priority"] = membership.analysis_class.map(class_priority)
        display = membership.sort_values("priority").drop_duplicates("variant_id")
        indices = np.asarray([data.id_to_index[str(value)] for value in display.variant_id], dtype=int)
        official = data.features["official"][indices]
        residual = data.features["residual"][indices]
        off_ids = np.argsort(official.var(axis=0))[-256:]
        res_ids = np.argsort(residual.var(axis=0))[-256:]
        x = np.concatenate([official[:, off_ids], residual[:, res_ids]], axis=1)
        coordinates = PCA(n_components=2, random_state=17).fit_transform(StandardScaler().fit_transform(x))
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        for label in ("model_selected_candidate", "experimental_high", "experimental_near_WT", "experimental_inactive_or_low", "WT"):
            mask = display.analysis_class.eq(label).to_numpy()
            if mask.any():
                ax.scatter(coordinates[mask, 0], coordinates[mask, 1], s=13 if label != "WT" else 38, alpha=0.48 if label != "WT" else 0.95, c=COLORS[label], edgecolors="none", label=label.replace("experimental_", ""))
        ax.set(xlabel="Combined SAE PC1", ylabel="Combined SAE PC2", title=f"{family_type}: candidate and experimental cohorts")
        ax.legend(frameon=False, fontsize=7, ncol=2)
        sns.despine(ax=ax)
        stem = FIGURES / f"{family_type}_combined_sae_pca"
        save_figure(fig, stem)
        outputs[family_type].append(stem.with_suffix(".png"))

        family_mutations = mutations[mutations.family_type.eq(family_type)].sort_values("mutation_importance_score", ascending=False).drop_duplicates(["task_id", "mutation"]).head(28)
        fig, ax = plt.subplots(figsize=(8.0, max(4.2, 0.18 * len(family_mutations))))
        plot = family_mutations.sort_values("mutation_importance_score")
        labels = [f"{row.task_id} | {row.mutation}" for row in plot.itertuples(index=False)]
        ax.barh(labels, plot.mutation_importance_score, color="#0072B2", alpha=0.78)
        ax.axvline(0.65, color="#D55E00", linewidth=1, linestyle="--", label="key-support threshold")
        ax.set(xlabel="Mutation importance score", ylabel="", title=f"{family_type}: strongest mutation evidence")
        ax.tick_params(axis="y", labelsize=6)
        ax.legend(frameon=False, fontsize=7)
        sns.despine(ax=ax)
        stem = FIGURES / f"{family_type}_mutation_importance"
        save_figure(fig, stem)
        outputs[family_type].append(stem.with_suffix(".png"))

        top = priorities[priorities.family_type.eq(family_type)].sort_values("combined_experimental_priority", ascending=False).drop_duplicates("task_id").head(16)
        task_mut = mutations.merge(top[["task_id", "variant_id"]], left_on=["task_id", "candidate_variant_id"], right_on=["task_id", "variant_id"])
        decomposition = task_mut.groupby("task_id").agg(
            official=("official_sequence_signature_contribution", lambda values: np.abs(values).mean()),
            residual=("residual_sequence_signature_contribution", lambda values: np.abs(values).mean()),
        ).reset_index()
        denominator = decomposition.official + decomposition.residual
        decomposition["official"] /= denominator.replace(0, 1)
        decomposition["residual"] /= denominator.replace(0, 1)
        fig, ax = plt.subplots(figsize=(8.0, max(3.8, 0.28 * len(decomposition))))
        y = np.arange(len(decomposition))
        ax.barh(y, decomposition.official, color="#009E73", label="Official labeled branch")
        ax.barh(y, decomposition.residual, left=decomposition.official, color="#CC79A7", label="Residual unlabeled branch")
        ax.set(yticks=y, yticklabels=decomposition.task_id, xlabel="Absolute contribution fraction", title=f"{family_type}: branch decomposition")
        ax.tick_params(axis="y", labelsize=6)
        ax.legend(frameon=False, fontsize=7)
        sns.despine(ax=ax)
        stem = FIGURES / f"{family_type}_branch_decomposition"
        save_figure(fig, stem)
        outputs[family_type].append(stem.with_suffix(".png"))

        official_assoc = associations[(associations.family_type.eq(family_type)) & associations.branch.eq("official")]
        top_features = official_assoc.groupby("feature_id").association_score.max().nlargest(14).index
        heat = official_assoc[official_assoc.feature_id.isin(top_features)].pivot_table(index="feature_id", columns="task_id", values="spearman_with_experimental_score", aggfunc="first", fill_value=0)
        family_task_order = data.tasks[data.tasks.family_type.eq(family_type)].task_id.tolist()
        heat = heat.reindex(columns=family_task_order, fill_value=0)
        if not heat.empty:
            labels = [f"F{feature_id}: {truncate(data.metadata_by_id.loc[feature_id, 'category'], 28)}" for feature_id in heat.index]
            fig, ax = plt.subplots(figsize=(max(8.0, 0.42 * len(heat.columns)), 5.2))
            sns.heatmap(heat, cmap="vlag", center=0, vmin=-1, vmax=1, yticklabels=labels, cbar_kws={"label": "Spearman association"}, ax=ax)
            ax.set(xlabel="Task", ylabel="Official SAE feature", title=f"{family_type}: experimental task-feature associations")
            ax.tick_params(axis="x", rotation=55, labelsize=6)
            ax.tick_params(axis="y", rotation=0, labelsize=7)
            stem = FIGURES / f"{family_type}_official_feature_heatmap"
            save_figure(fig, stem)
            outputs[family_type].append(stem.with_suffix(".png"))
    return outputs


def html_table(
    frame: pd.DataFrame,
    columns: list[str],
    rows: int = 8,
    full_text_columns: set[str] | None = None,
) -> str:
    full_text_columns = full_text_columns or set()
    subset = frame.loc[:, [column for column in columns if column in frame]].head(rows).copy()
    for column in subset:
        if pd.api.types.is_float_dtype(subset[column]):
            subset[column] = subset[column].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
        elif column in full_text_columns:
            subset[column] = subset[column].map(lambda value: "" if pd.isna(value) else str(value))
        else:
            subset[column] = subset[column].map(lambda value: truncate(value, 180))
    classes = ["data-table", "full-text-table"] if full_text_columns else ["data-table"]
    return subset.to_html(index=False, escape=True, classes=classes, border=0)


def relative_link(from_path: Path, target: Path, label: str) -> str:
    relative = Path("../") / target.relative_to(OUT) if from_path.parent == REPORTS else target.relative_to(OUT)
    return f'<a href="{html.escape(str(relative))}" download>{html.escape(label)}</a>'


def load_supplement_csv(name: str) -> pd.DataFrame:
    path = SUPPLEMENT / name
    if not path.exists():
        raise FileNotFoundError(f"Missing TEM1 metal supplement table: {path}")
    return pd.read_csv(path)


def tem1_metal_supplement_html(report_path: Path) -> str:
    eight_k = load_supplement_csv("TEM1_metal_model_accuracy_8k.csv")
    aggregate = load_supplement_csv("TEM1_metal_model_accuracy_1k_to_8k_summary.csv")
    parameters = load_supplement_csv("TEM1_metal_parameter_meanings.csv")
    engineering = load_supplement_csv("TEM1_metal_engineering_variants.csv")
    interpretability = load_supplement_csv("TEM1_metal_interpretability_variants.csv")
    funnel = load_supplement_csv("TEM1_metal_candidate_funnel.csv")
    try:
        round3 = load_supplement_csv("TEM1_metal_full_specific_sae_round3_recommended_top20.csv")
        round3_all = load_supplement_csv("TEM1_metal_full_specific_sae_round3_candidates.csv")
        round3_features = load_supplement_csv("TEM1_metal_full_specific_sae_round3_feature_evidence.csv")
        round3_full_pool = True
    except FileNotFoundError:
        round3 = load_supplement_csv("TEM1_metal_specific_sae_round3_recommended.csv")
        round3_all = load_supplement_csv("TEM1_metal_specific_sae_round3_candidates.csv")
        round3_features = load_supplement_csv("TEM1_metal_specific_sae_round3_feature_evidence.csv")
        round3_full_pool = False
    engineering_response = load_supplement_csv("TEM1_metal_engineering_variants_response_inhibition_top100.csv")
    minimal_variants = load_supplement_csv("TEM1_metal_reduction_minimal_variants.csv")
    key_mutations = load_supplement_csv("TEM1_metal_reduction_key_mutations.csv")
    special_features = load_supplement_csv("TEM1_metal_special_sae_features_round3.csv")
    reduction_all = load_supplement_csv("TEM1_metal_reduction_interpretability_v3.csv")
    semantic_stats = load_supplement_csv("TEM1_metal_semantic_sae_engineering_stats.csv")
    task_selected = load_supplement_csv("TEM1_metal_task_engineering_and_sae_distinct_variants.csv")
    position_evidence = load_supplement_csv("TEM1_metal_task_sae_mutation_position_evidence.csv")
    all_ion_high_vmax = load_supplement_csv("TEM1_metal_all_ion_high_vmax_variants.csv")
    all_ion_multipoint = load_supplement_csv("TEM1_metal_all_ion_high_vmax_multipoint.csv")
    all_ion_multipoint_top100 = load_supplement_csv("TEM1_metal_all_ion_high_vmax_multipoint_top100.csv")
    response_classes = load_supplement_csv("TEM1_metal_response_inhibition_classified_v4.csv")
    response_class_counts = load_supplement_csv("TEM1_metal_response_inhibition_class_counts_v4.csv")
    rescue_combined = load_supplement_csv("TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict.csv")
    rescue_top100 = load_supplement_csv("TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict_top100.csv")
    rescue_mutation_le5 = load_supplement_csv("TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict_mutation_le5.csv")
    rescue_broad = load_supplement_csv("TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_broad.csv")
    links = "".join(
        f"<li>{relative_link(report_path, SUPPLEMENT / name, name)}</li>"
        for name in (
            "TEM1_metal_model_accuracy_full.csv",
            "TEM1_metal_model_accuracy_8k.csv",
            "TEM1_metal_model_accuracy_1k_to_8k_summary.csv",
            "TEM1_metal_classification_accuracy_full.csv",
            "TEM1_metal_parameter_meanings.csv",
            "TEM1_metal_engineering_variants.csv",
            "TEM1_metal_interpretability_variants.csv",
            "TEM1_metal_candidate_funnel.csv",
            "TEM1_metal_specific_sae_round3_candidates.csv",
            "TEM1_metal_specific_sae_round3_recommended.csv",
            "TEM1_metal_specific_sae_round3_feature_evidence.csv",
            "TEM1_metal_specific_sae_round3_manifest.json",
            "TEM1_metal_full_specific_sae_round3_candidates.csv",
            "TEM1_metal_full_specific_sae_round3_recommended_top100.csv",
            "TEM1_metal_full_specific_sae_round3_recommended_top20.csv",
            "TEM1_metal_full_specific_sae_round3_feature_evidence.csv",
            "TEM1_metal_full_specific_sae_round3_manifest.json",
            "TEM1_metal_engineering_variants_response_inhibition_top100.csv",
            "TEM1_metal_reduction_interpretability_v3.csv",
            "TEM1_metal_reduction_minimal_variants.csv",
            "TEM1_metal_reduction_key_mutations.csv",
            "TEM1_metal_special_sae_features_round3.csv",
            "TEM1_metal_reduction_interpretability_v3_manifest.json",
            "TEM1_metal_semantic_sae_engineering_stats.csv",
            "TEM1_metal_task_engineering_and_sae_distinct_variants.csv",
            "TEM1_metal_task_sae_mutation_position_evidence.csv",
            "TEM1_metal_all_ion_high_vmax_variants.csv",
            "TEM1_metal_task_recommendations_v3_manifest.json",
            "TEM1_metal_all_ion_high_vmax_multipoint.csv",
            "TEM1_metal_all_ion_high_vmax_multipoint_top100.csv",
            "TEM1_metal_response_inhibition_classified_v4.csv",
            "TEM1_metal_response_inhibition_class_counts_v4.csv",
            "TEM1_metal_all_ion_classification_v4_manifest.json",
            "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4.csv",
            "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_top100.csv",
            "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_mutation_le5.csv",
            "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict.csv",
            "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict_top100.csv",
            "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict_mutation_le5.csv",
            "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_broad.csv",
            "TEM1_metal_noion_inactive_rescue_combined_manifest.json",
            "TEM1_metal_supplement_manifest.json",
        )
    )
    accuracy_columns = [
        "ion", "model", "train_size", "n_validation", "n_test", "test_inactive_fraction",
        "spearman", "rmse", "mae", "active_spearman", "active_rmse", "active_mae",
        "classification_accuracy", "classification_precision", "classification_recall", "classification_f1",
        "validation_spearman", "validation_rmse", "validation_mae",
    ]
    aggregate_columns = [
        "ion", "model", "mean_test_spearman", "mean_test_rmse", "mean_test_mae",
        "mean_active_test_spearman", "mean_validation_spearman", "mean_classification_accuracy", "mean_classification_f1",
    ]
    engineering_columns = [
        "objective_zh", "variant", "mutation_count", "minimum_standardized_margin",
        "minimum_component_task_spearman", "predicted_ion_vmax_min", "predicted_noion_vmax_max",
        "predicted_saprot_vmax", "predicted_saprot_wt_vmax", "margin_saprot_vmax",
        "predicted_esmc_vmax", "predicted_esmc_wt_vmax", "margin_esmc_vmax",
        "experimental_ion_wt_vmax", "experimental_noion_wt_vmax",
    ]
    interpretability_columns = [
        "objective_zh", "variant", "mutation_count", "interpretability_priority",
        "engineering_value_priority", "combined_experimental_priority", "mean_mutation_importance",
        "positive_mutations", "dispensable_mutations", "combined_candidate_vs_WT_signature",
        "official_interpretability_fraction", "predicted_primary_min", "predicted_secondary_value",
        "predicted_noion_max", "experimental_WT", "recommendation_evidence_tier",
        "key_mutation_for_ablation", "matched_single_ablation_variant", "hypothesis_reduced_construct",
        "predicted_saprot_vmax", "predicted_saprot_wt_vmax", "predicted_esmc_vmax", "predicted_esmc_wt_vmax",
    ]
    funnel_columns = [
        "task_id", "objective_zh", "raw_candidate_rows", "directional_core_rows", "strict_core_rows",
        "previous_experimental_priority_rows", "previous_top20_rows", "sae_analyzed_representatives",
        "current_wetlab_recommendations", "current_mechanistically_supported",
        "current_engineering_supplement", "current_interpretability_supplement",
    ]
    round3_columns = [
        "round3_rank_overall", "round3_rank_within_task", "objective_zh", "variant", "mutation_count",
        "engineering_value_priority", "specific_feature_count", "max_activation_ratio", "specific_feature_score",
        "round3_priority", "predicted_primary_min", "predicted_secondary_value", "experimental_WT",
        "top_feature_ids", "top_feature_categories",
    ]
    round3_feature_columns = [
        "variant", "feature_id", "feature_category", "candidate_activation", "wt_activation", "threshold",
        "activation_ratio", "standardized_delta", "local_candidate_activation", "local_wt_activation", "local_delta",
    ]
    engineering_response_columns = [
        "round3_rank_overall", "objective_zh", "variant", "mutation_count",
        "engineering_value_priority", "specific_feature_count", "max_activation_ratio",
        "round3_priority", "top_feature_ids", "top_feature_categories",
    ]
    minimal_columns = [
        "objective_zh", "parent_variant", "minimal_variant", "minimal_mutation_count",
        "removed_mutations", "retained_specific_feature_count", "retention_ratio",
        "max_activation_ratio", "top_feature_ids", "top_feature_categories",
    ]
    key_mutation_columns = [
        "objective_zh", "parent_variant", "mutation", "affected_reduction_count",
        "mean_retention_ratio", "min_retention_ratio", "mean_specific_feature_drop",
        "key_mutation", "key_strength",
    ]
    special_feature_columns = [
        "feature_id", "feature_category", "semantic_type", "variant_hits", "evidence_rows",
        "max_activation_ratio", "mean_activation_ratio", "max_standardized_delta", "feature_summary",
    ]
    semantic_stats_columns = [
        "semantic_type", "feature_count", "variant_count",
        "variant_engineering_mean", "variant_engineering_min", "variant_engineering_max",
        "variant_engineering_median", "variant_round3_mean", "variant_round3_max", "max_activation_ratio",
    ]
    task_selected_columns = [
        "objective_zh", "selection_type", "variant", "mutation_count",
        "engineering_value_priority", "specific_feature_count", "max_activation_ratio",
        "round3_priority", "top_feature_ids", "top_feature_categories",
    ]
    position_columns = [
        "objective_zh", "selection_type", "variant", "mutation", "mutation_position",
        "activation_position", "position_relation", "feature_id", "semantic_type",
        "candidate_activation", "wt_activation", "threshold", "hypothesis_zh",
    ]
    all_ion_columns = [
        "variant", "mutation_count", "Fe_predicted_vmax_min", "Ni_predicted_vmax_min",
        "Noion_predicted_vmax_min", "Fe_experimental_WT", "Ni_experimental_WT", "Noion_experimental_WT",
        "conservative_min_standardized_margin", "specific_feature_count", "top_feature_ids",
    ]
    all_ion_multipoint_columns = [
        "mutation", "mutation_count", "conservative_min_margin",
        "Fe_pred_min", "Ni_pred_min", "Noion_pred_min",
    ]
    response_class_count_columns = ["ion", "classification", "variant_count"]
    response_class_columns = [
        "variant", "mutation_count", "ion", "classification",
        "noion_state", "ion_state", "noion_pred_mean", "ion_pred_mean",
        "noion_wt_pred_mean", "ion_wt_pred_mean",
    ]
    rescue_columns = [
        "rescue_rank_overall", "target_ion", "variant", "mutation_count",
        "Noion_pred_mean", "Noion_wt_mean", "Fe_pred_mean", "Fe_wt_mean",
        "Ni_pred_mean", "Ni_wt_mean", "conservative_ion_margin_min", "source_stage",
    ]
    return f"""
    <h2>模型预测准确度与参数含义</h2>
    <p>以下指标来自 TEM1 metal v2 固定数据版本：训练/验证/测试均固定为 80% 活性、20% 失活，且验证集和测试集按 Km/Vmax 联合分位数分层后互不重叠。DPLM-2-650M、SaProt-650M、ESMC-600M 使用相同的训练集、验证集、测试集和回归头流程。连续预测质量报告 Spearman、RMSE、MAE 及仅活性变体子集指标；分类指标使用每条件失活阈值把预测值转换为活性/失活后计算。</p>
    <h3>8k 测试集模型表现</h3>
    {html_table(eight_k, accuracy_columns, 100)}
    <h3>1k 到 8k 平均模型表现</h3>
    {html_table(aggregate, aggregate_columns, 100)}
    <h3>参数含义</h3>
    {html_table(parameters, ['parameter','meaning','role'], 100)}
    <p>完整明细：{links}</p>
    <h2>当前变体挑选逻辑</h2>
    <ol>
      <li>候选池来自全突变扫描、已有实验单点组合、top-2 PLM steering 和重排，先剔除停止密码子、非标准替换、信号肽边界外错误及已知失活或降低活性的单点。</li>
      <li>工程筛选要求每个组件任务预测方向满足目标（Fe/Ni 响应、Fe/Ni 抑制或单条件高 Vmax），保留保守标准化 margin 和组件 Spearman 较高、模型可靠性达标的变体。</li>
      <li>SAE 解释只使用实验高值、近 WT、失活/低值对照构建任务签名；候选不参与签名训练，避免循环解释。</li>
      <li>位点重要性使用逐一回复：完整候选减去单突变回复体后，比较 official 与 residual 任务签名变化，并检查突变位点 ±2 个残基的局部激活变化。</li>
      <li>可解释性变体优先保留低突变数、高平均突变重要性、至少一个正向回复贡献且官方特征比例较高的候选；允许表型强度略弱，以换取更少混淆因素和更易验证。</li>
      <li>工程变体优先保留特征明显的候选，允许突变数较多，但必须有 SaProt 和 ESMC 预测同时满足目标方向或保守 margin 支持。</li>
    </ol>
    <h2>变体数量漏斗</h2>
    <p>“当前推荐少”不是原始候选少，而是由多级筛选造成。原始候选文件保留数千个候选；严格/方向核心候选仍超过五千；上一轮实验优先级只有 275 个；top20 为 140 个；combined SAE 由于昂贵的逐位点推理，每个任务只取代表性候选做逐一回复，共 42 个；最后湿试验推荐只保留每个任务 3-5 个，其中 TEM1 金属共 22 个。新增的工程变体 28 个和可解释性变体 8 个是为了湿试验可操作而刻意压缩的小集合，不是对原始候选池的穷举推荐。</p>
    {html_table(funnel, funnel_columns, 100)}
    <h2>工程变体与可解释性变体</h2>
    <p><strong>工程变体：</strong>共 {len(engineering)} 个，侧重高成功率和明显表型。SaProt/ESMC 列为候选表中的逐模型预测；top2 保守范围由两模型预测共同约束。DPLM 未用于该候选文件的逐候选打分，但其在相同训练数据的整体准确度见上方模型表。</p>
    {html_table(engineering, engineering_columns, 100)}
    <p><strong>可解释性变体：</strong>共 {len(interpretability)} 个，优先 1-3 个突变，保留 SAE 可解释特征并允许表型强度弱于工程变体。`combined_candidate_vs_WT_signature` 可能较小甚至轻微为负，表示完整候选没有强于 WT 的整体 SAE 任务签名，但仍保留至少一个正向逐一回复突变；这类候选用于因果机制验证而非直接工程放大。表中 `predicted_saprot_vmax` 和 `predicted_esmc_vmax` 是对应离子条件下的逐模型检查值，`predicted_primary_min` 是候选表保留的保守 top2 读数。</p>
    {html_table(interpretability, interpretability_columns, 100)}
    <h2>新一轮 metal/NA 特异 SAE 候选</h2>
    <p>本轮筛选对官方 SAE 特征增加了三层限制：特征注释必须明确提到金属/离子/辅因子/核苷酸/DNA/RNA 结合；候选变体中特征激活必须超过该特征的官方阈值，而 WT 激活低于阈值；突变位点局部窗口中也必须观察到正向激活变化。信号肽、膜、无序区、低复杂度、二级结构和明显跨家族标签被排除。综合优先级为 <code>0.65×工程价值 + 0.25×特异 SAE 得分 + 0.10×低突变数得分</code>，因此工程价值仍是主导项。{"本轮已从代表候选扩展到完整 TEM1 metal 候选池，共 5,470 条唯一序列参与 ESMC-6B combined SAE 推理；" if round3_full_pool else ""}下表为总分前 20；全部 {len(round3_all)} 个有特异特征证据的候选保留在完整 CSV 中。</p>
    {html_table(round3, round3_columns, 100)}
    <h3>具体激活特征</h3>
    <p>下表中的激活值为该任务 official 分支的序列级或局部窗口平均激活；`activation_ratio` 是变体相对 WT 的激活倍数，`standardized_delta` 以特征自身阈值为单位衡量 WT 到变体的变化幅度。</p>
    {html_table(round3_features, round3_feature_columns, 50)}
    <p>完整候选与特征明细：{"<a href=\"../supplement/TEM1_metal_full_specific_sae_round3_candidates.csv\" download>全部候选</a> | <a href=\"../supplement/TEM1_metal_full_specific_sae_round3_recommended_top100.csv\" download>top100 推荐</a> | <a href=\"../supplement/TEM1_metal_full_specific_sae_round3_recommended_top20.csv\" download>top20 推荐</a> | <a href=\"../supplement/TEM1_metal_full_specific_sae_round3_feature_evidence.csv\" download>逐特征激活</a>" if round3_full_pool else "<a href=\"../supplement/TEM1_metal_specific_sae_round3_candidates.csv\" download>全部候选</a> | <a href=\"../supplement/TEM1_metal_specific_sae_round3_recommended.csv\" download>top20 推荐</a> | <a href=\"../supplement/TEM1_metal_specific_sae_round3_feature_evidence.csv\" download>逐特征激活</a>"}</p>
    <h2>Fe/Ni 响应与抑制工程变体</h2>
    <p>从完整候选池中筛选出 1,763 个 Fe/Ni 响应与抑制特异 SAE 候选，并保留 round3 总分前 100 作为本轮工程变体。下表列出前 20，完整 100 个在 CSV 中。</p>
    {html_table(engineering_response.head(20), engineering_response_columns, 20)}
    <h2>工程变体的系统性缩减与可解释性变体</h2>
    <p>对上述 100 个工程变体生成所有非空真子集，共得到 {len(reduction_all)} 条缩减变体，其中 {len(minimal_variants)} 个父变体找到了保留特异 SAE 特征的最小可验证构建。关键突变判断使用缩减变体相对父变体的特异特征保留率：若删除该突变后平均保留率低于 50% 或平均特异特征数下降至少 1 个，则标记为关键突变。下表为最小可验证变体，完整缩减逐条记录见 CSV。</p>
    {html_table(minimal_variants, minimal_columns, 100)}
    <h3>关键突变分析</h3>
    {html_table(key_mutations, key_mutation_columns, 100)}
    <h2>特殊意义 SAE 特征分析</h2>
    <p>排除信号肽、膜、无序区、低复杂度、二级结构和明显跨家族标签后，完整候选与缩减候选命中 40 个特异官方 SAE 特征。按注释语义分为 DNA/RNA、核苷酸/ATP/GTP、金属/辅因子、磷酸/核苷酸糖四类。下表列出按命中候选数排序的特征；完整描述见 CSV。</p>
    {html_table(special_features, special_feature_columns, 50)}
    <p>完整缩减数据：<a href="../supplement/TEM1_metal_reduction_interpretability_v3.csv" download>全部 {len(reduction_all)} 条缩减变体</a> | <a href="../supplement/TEM1_metal_reduction_minimal_variants.csv" download>最小可验证变体</a> | <a href="../supplement/TEM1_metal_reduction_key_mutations.csv" download>关键突变</a> | <a href="../supplement/TEM1_metal_special_sae_features_round3.csv" download>特殊 SAE 特征</a></p>
    <h2>膜蛋白特异 SAE 特征与工程价值统计</h2>
    <p>本轮不再排除 Membrane-associated 类别；只要注释明确包含金属/离子/辅因子/核苷酸/DNA/RNA/磷酸等特异语义即保留。下表统计每个语义类型下命中特征数、覆盖变体数，以及这些变体的工程价值和 round3 总分的均值、范围和中位数。</p>
    {html_table(semantic_stats, semantic_stats_columns, 100)}
    <h2>每任务工程变体与 SAE 独特变体</h2>
    <p>每个任务至少提供两个候选：`high_engineering` 为工程价值最高的变体，`sae_distinct` 为 WT 激活为 0、变体激活强烈且特异 SAE 特征可信的变体。完整突变位点激活证据见下一节。</p>
    {html_table(task_selected, task_selected_columns, 100)}
    <h3>突变位点激活特征与猜想</h3>
    <p>该表列出每个所选变体中，哪些突变位点或其 ±2 残基窗口激活了哪些特异 SAE 特征，并给出机制猜想。`position_relation=mutation_site` 表示特征峰值直接落在突变残基，`within_2_residues` 表示落在邻近残基。</p>
    {html_table(position_evidence, position_columns, 50)}
    <h2>Noion / Fe / Ni 全离子高 Vmax 变体</h2>
    <p>以下变体在无金属、Fe、Ni 三个条件下同时满足预测 Vmax 高于对应 WT，且保守 margin 为正，属于纯工程价值候选。共有 {len(all_ion_high_vmax)} 个。</p>
    {html_table(all_ion_high_vmax, all_ion_columns, 100)}
    <p>下载：<a href="../supplement/TEM1_metal_all_ion_high_vmax_variants.csv" download>全离子高 Vmax 变体</a> | <a href="../supplement/TEM1_metal_task_engineering_and_sae_distinct_variants.csv" download>每任务工程/SAE 独特变体</a> | <a href="../supplement/TEM1_metal_task_sae_mutation_position_evidence.csv" download>突变位点 SAE 激活证据</a> | <a href="../supplement/TEM1_metal_semantic_sae_engineering_stats.csv" download>膜蛋白特异 SAE 工程统计</a></p>
    <h2>Noion / Fe / Ni 全离子高 Vmax 多点变体</h2>
    <p>使用综合预测文件对 2-6 点突变进行系统检查，并过滤所有信号肽和 N 端操作排除区突变。共 {len(all_ion_multipoint)} 个变体在 Fe、Ni、Noion 三种条件下同时被 SaProt 和 ESMC 预测高于 WT；下表为保守 margin 前 100，完整 637 个见 CSV。</p>
    {html_table(all_ion_multipoint_top100, all_ion_multipoint_columns, 100)}
    <h2>Fe/Ni 响应与抑制分类</h2>
    <p>对所有非信号肽变体按无金属状态和离子状态分为：`noion_WT_to_ion_high`、`noion_low_or_inactive_to_ion_high`、`noion_high_to_ion_low_or_inactive`、`noion_WT_to_ion_low_or_inactive`、`noion_high_to_ion_WT` 等类别。共 {len(response_classes)} 条分类记录，类别数量如下。</p>
    {html_table(response_class_counts, response_class_count_columns, 100)}
    <p>分类明细示例（完整 {len(response_classes)} 条见 CSV）：</p>
    {html_table(response_classes, response_class_columns, 50)}
    <p>下载：<a href="../supplement/TEM1_metal_all_ion_high_vmax_multipoint.csv" download>全离子高 Vmax 多点变体全量</a> | <a href="../supplement/TEM1_metal_all_ion_high_vmax_multipoint_top100.csv" download>全离子高 Vmax 多点变体 top100</a> | <a href="../supplement/TEM1_metal_response_inhibition_classified_v4.csv" download>响应/抑制分类全量</a> | <a href="../supplement/TEM1_metal_response_inhibition_class_counts_v4.csv" download>响应/抑制类别统计</a></p>
    <h2>Noion 接近失活、Fe/Ni 接近 WT 的 rescue 变体</h2>
    <p>为扩大此前缺失的类别，新生成并评分了 10,000 个 2-6 点组合候选。过滤信号肽和 N 端操作排除区后，严格集共 {len(rescue_combined)} 个变体满足 Noion 预测接近失活阈值且 Fe/Ni 预测接近 WT，同时两个模型的保守 margin 都未低于容差；其中 {len(rescue_mutation_le5)} 个为 5 点及以下。目标离子分布为 Fe {int(rescue_combined.target_ion.str.contains('Fe').sum())} 个、Ni {int(rescue_combined.target_ion.str.contains('Ni').sum())} 个。更宽口径的候选另有 {len(rescue_broad)} 个，未要求两模型 margin 都通过，适合作为扩大搜索池而非直接推荐。下表为严格集 top100。</p>
    {html_table(rescue_top100, rescue_columns, 100)}
    <p>下载：<a href="../supplement/TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict.csv" download>严格 rescue 全量 {len(rescue_combined)} 个</a> | <a href="../supplement/TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict_top100.csv" download>严格 rescue top100</a> | <a href="../supplement/TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict_mutation_le5.csv" download>严格 rescue ≤5 点 {len(rescue_mutation_le5)} 个</a> | <a href="../supplement/TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_broad.csv" download>宽口径 rescue {len(rescue_broad)} 个</a></p>
    """


def build_report(family_type: str, data: FeatureData, associations: pd.DataFrame, quality: pd.DataFrame, mutations: pd.DataFrame, priorities: pd.DataFrame, recommendations: pd.DataFrame, mechanisms: pd.DataFrame, figures: dict[str, list[Path]]) -> Path:
    report_path = REPORTS / f"{family_type}_combined_SAE_interpretability_zh.html"
    family_tasks = data.tasks[data.tasks.family_type.eq(family_type)]
    family_assoc = associations[associations.family_type.eq(family_type)]
    family_mut = mutations[mutations.family_type.eq(family_type)]
    family_priority = priorities[priorities.family_type.eq(family_type)]
    family_rec = recommendations[recommendations.family_type.eq(family_type)]
    family_mechanisms = mechanisms[mechanisms.family_type.eq(family_type)]
    figure_html = "".join(
        f'<figure><img src="../figures/{path.name}" alt="{path.stem}"><figcaption>{html.escape(path.stem.replace("_", " "))}</figcaption></figure>'
        for path in figures[family_type]
    )
    figure_meaning = {
        "TEM1_metal": [
            ("TEM1_metal_combined_sae_pca", "combined SAE 32,768 维激活经高方差特征选择后 PCA 到二维。蓝点为主候选，绿点为实验高值，橙点为近 WT，红点为失活/低值，黑点为 WT。看图重点是候选是否靠近高值区、是否与失活/低值区分开。"),
            ("TEM1_metal_mutation_importance", "每个任务最强突变的可解释性得分。0.65 虚线是 key_supporting 阈值；条形越长，说明回复贡献、共享频率、官方 SAE 占比和局部对齐越强。"),
            ("TEM1_metal_branch_decomposition", "每个任务中 official 可标注分支与 residual 无标签分支对逐一回复贡献的绝对占比。绿色越高，机制可解释性越好；紫色越高，说明只能作为未解释数值证据。"),
            ("TEM1_metal_official_feature_heatmap", "官方 SAE 特征与实验表型的 Spearman 关联热图。红色表示高值/响应类变体激活更高，蓝色表示相反；该图用于找任务相关特征，不直接代表因果关系。"),
            ("TEM1_metal_model_accuracy", "SaProt、DPLM、ESMC 在 8k 训练规模、Fe/Ni/Noion 三个条件下的测试 Spearman、RMSE、MAE。颜色深浅用于横向比较模型和离子条件。"),
            ("TEM1_metal_engineering_vs_interpretability", "所有 TEM1 metal 候选的工程价值与可解释性得分散点。蓝点是被选为工程变体的候选，绿点是被选为可解释性变体的候选；该图展示两类策略覆盖的得分区域。"),
            ("TEM1_metal_specific_sae_round3", "新一轮候选在 metal/DNA/RNA 特异 SAE 特征上的标准化激活热图。行是候选，列是特征，颜色越亮表示相对 WT 的激活变化越强。"),
            ("TEM1_metal_full_specific_sae_round3", "完整 5,470 条 TEM1 metal 候选池筛选后的 top24 在 metal/DNA/RNA 特异 SAE 特征上的标准化激活热图。"),
            ("TEM1_metal_reduction_specific_sae", "缩减变体在特异 SAE 特征上的标准化激活热图，纵轴为最小可验证或高保留率缩减变体，用于判断哪些突变可去掉而仍保留金属/DNA/RNA 相关特征。"),
        ],
        "TEM1_temperature": [
            ("TEM1_temperature_combined_sae_pca", "同 TEM1 metal PCA 的说明，但范围是 TEM1 各温度任务。"),
            ("TEM1_temperature_mutation_importance", "TEM1 温度任务最强突变证据，条形越长表示可解释性越高。"),
            ("TEM1_temperature_branch_decomposition", "TEM1 温度任务中官方与 residual 分支的贡献分解。"),
            ("TEM1_temperature_official_feature_heatmap", "TEM1 温度任务中官方 SAE 特征与实验表型的关联热图。"),
        ],
        "EYFP_temperature": [
            ("EYFP_temperature_combined_sae_pca", "EYFP 各温度任务候选、实验高值、近 WT 和失活/低值对照的 combined SAE PCA。"),
            ("EYFP_temperature_mutation_importance", "EYFP 温度任务最强突变证据，条形越长表示可解释性越高。"),
            ("EYFP_temperature_branch_decomposition", "EYFP 温度任务中官方与 residual 分支的贡献分解。"),
            ("EYFP_temperature_official_feature_heatmap", "EYFP 温度任务中官方 SAE 特征与 fitness/Tm 实验表型的关联热图。"),
        ],
        "EYFP_pH": [
            ("EYFP_pH_combined_sae_pca", "EYFP 各 pH 任务候选、实验高值、近 WT 和失活/低值对照的 combined SAE PCA。"),
            ("EYFP_pH_mutation_importance", "EYFP pH 任务最强突变证据，条形越长表示可解释性越高。"),
            ("EYFP_pH_branch_decomposition", "EYFP pH 任务中官方与 residual 分支的贡献分解。"),
            ("EYFP_pH_official_feature_heatmap", "EYFP pH 任务中官方 SAE 特征与 fitness 实验表型的关联热图。"),
        ],
    }[family_type]
    if family_type == "TEM1_metal":
        for stem in ("TEM1_metal_model_accuracy", "TEM1_metal_engineering_vs_interpretability"):
            figure_html += (
                f'<figure><img src="../figures/{stem}.png" alt="{stem}">'
                f'<figcaption>{stem.replace("_", " ")}</figcaption></figure>'
            )
        if (FIGURES / "TEM1_metal_specific_sae_round3.png").exists():
            figure_html += (
                '<figure><img src="../figures/TEM1_metal_specific_sae_round3.png" '
                'alt="TEM1_metal_specific_sae_round3"><figcaption>'
                'TEM1 metal specific sae round3</figcaption></figure>'
            )
        if (FIGURES / "TEM1_metal_full_specific_sae_round3.png").exists():
            figure_html += (
                '<figure><img src="../figures/TEM1_metal_full_specific_sae_round3.png" '
                'alt="TEM1_metal_full_specific_sae_round3"><figcaption>'
                'TEM1 metal full specific sae round3</figcaption></figure>'
            )
        if (FIGURES / "TEM1_metal_reduction_specific_sae.png").exists():
            figure_html += (
                '<figure><img src="../figures/TEM1_metal_reduction_specific_sae.png" '
                'alt="TEM1_metal_reduction_specific_sae"><figcaption>'
                'TEM1 metal reduction specific sae</figcaption></figure>'
            )
    figure_explanations = "<h2>每幅图含义</h2><ul>" + "".join(
        f"<li><strong>{html.escape(stem)}</strong>：{html.escape(meaning)}</li>"
        for stem, meaning in figure_meaning
    ) + "</ul>"
    supplement_html = tem1_metal_supplement_html(report_path) if family_type == "TEM1_metal" else ""
    sections = []
    task_description = data.tasks.set_index("task_id").description_zh.to_dict()
    for task_id in family_tasks.task_id:
        task_priority = family_priority[family_priority.task_id.eq(task_id)].sort_values("combined_experimental_priority", ascending=False)
        task_mut = family_mut[family_mut.task_id.eq(task_id)].sort_values("mutation_importance_score", ascending=False).drop_duplicates("mutation")
        task_mech = family_mechanisms[family_mechanisms.task_id.eq(task_id)]
        task_assoc = family_assoc[family_assoc.task_id.eq(task_id)].sort_values("association_score", ascending=False)
        sections.append(f"""
        <section id="{html.escape(task_id)}">
          <h2>{html.escape(task_description[task_id])}</h2>
          <p class="meta"><a href="../tables/by_task/{html.escape(task_id)}_wetlab_recommendations.csv" download>下载本任务验证候选</a> | <a href="../tables/by_task/{html.escape(task_id)}_mutation_importance.csv" download>下载本任务突变贡献</a> | <a href="../tables/by_task/{html.escape(task_id)}_mechanisms.csv" download>下载本任务机制假设</a></p>
          <h3>候选优先级</h3>
          {html_table(task_priority, ['variant','mutation_count','engineering_value_priority','interpretability_priority','combined_experimental_priority','predicted_primary_min','predicted_secondary_value','predicted_noion_max','experimental_WT'], 6)}
          <h3>关键突变与逐一回复证据</h3>
          {html_table(task_mut, ['mutation','mutation_role','combined_sequence_signature_contribution','mutation_importance_score','official_contribution_fraction','top_official_feature_id','top_official_feature_category','official_annotation_compatibility','top_residual_feature_id','structural_region'], 8)}
          <h3>机制假设与验证</h3>
          {html_table(task_mech, ['mutation','mechanistic_hypothesis_zh','preferred_validation'], 100, {'mechanistic_hypothesis_zh','preferred_validation'})}
          <h3>实验表型相关 SAE 特征</h3>
          {html_table(task_assoc, ['branch','feature_id','spearman_with_experimental_score','standardized_high_minus_baseline','category','summary'], 8)}
        </section>
        """)
    csv_links = "<ul>" + "".join([
        f"<li>{relative_link(report_path, TABLES / name, name)}</li>" for name in (
            "task_feature_associations.csv", "mutation_importance_and_dispensability.csv",
            "variant_engineering_interpretability_priorities.csv", "wetlab_validation_recommendations.csv",
            "mechanism_hypotheses.csv", "task_signature_quality.csv",
        )
    ]) + "</ul>"
    css = """
    body{font-family:Arial,'Noto Sans CJK SC',sans-serif;color:#202124;background:#fff;margin:0;line-height:1.65}
    main{max-width:1320px;margin:auto;padding:28px 34px 70px}h1{font-size:28px;margin:0 0 8px}h2{font-size:20px;border-left:5px solid #0072B2;padding-left:10px;margin-top:42px}h3{font-size:15px;margin-top:24px;color:#333}
    .meta{color:#5f6368;font-size:13px}.notice{border:1px solid #E69F00;padding:12px 15px;background:#fffaf0;margin:18px 0}.score-definition{border-left:4px solid #009E73;padding:8px 14px;margin:14px 0;background:#f7fbf9}.data-table{border-collapse:collapse;width:100%;font-size:11px;display:block;overflow-x:auto}.data-table th{background:#f1f3f4;text-align:left}.data-table th,.data-table td{border-bottom:1px solid #dadce0;padding:6px 8px;vertical-align:top;max-width:420px}.full-text-table{display:table;table-layout:fixed}.full-text-table th:first-child,.full-text-table td:first-child{width:10%}.full-text-table th:nth-child(2),.full-text-table td:nth-child(2){width:62%;max-width:none;white-space:normal;overflow-wrap:anywhere}.full-text-table th:nth-child(3),.full-text-table td:nth-child(3){width:28%;max-width:none;white-space:normal;overflow-wrap:anywhere}figure{margin:24px 0}img{max-width:100%;height:auto;border:1px solid #dadce0}figcaption{font-size:11px;color:#5f6368}a{color:#00639A}code{font-size:12px}section{border-top:1px solid #dadce0;padding-top:4px}ul{columns:2}
    @media(max-width:760px){main{padding:18px 14px}ul{columns:1}.data-table{font-size:10px}}
    """
    content = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(FAMILY_TITLES[family_type])}</title><style>{css}</style></head><body><main>
    <h1>{html.escape(FAMILY_TITLES[family_type])}</h1>
    <p class="meta">ESMC-6B layer 60 | official TopK-64 (16,384) + homolog-enhanced residual TopK-64 (16,384) | generated from authoritative UniRef90 feature metadata</p>
    <div class="notice"><strong>证据边界：</strong>本报告把 SAE 激活视为计算关联证据。官方特征名称来自完整 parquet 元数据，但其标签是跨蛋白归纳，不能证明该特征在本蛋白中具有相同因果作用；residual 特征没有人工标签，仅按 ID、方向、幅度和复现性报告。任务签名由实验高值、近 WT 和失活/低值对照构建，表内 AUROC 与相关性是描述性同样本指标，不是新的预测性能验证。</div>
    <h2>分析范围与方法</h2>
    <p>该类别覆盖 {len(family_tasks)} 个目标。完整候选表用于工程分值与共享突变复现率统计；combined SAE 推理覆盖每个目标的高工程值/低阶代表、实验高值、近 WT、失活或低值对照、WT，以及候选的所有逐一回复体。位点贡献由“完整候选减去单突变回复体”的任务签名差计算，并同时检查突变位点 +/-2 residues 的局部激活变化。</p>
    <h3>分值定义</h3>
    <div class="score-definition">
      <p><strong>工程得分 E：</strong>每个任务从候选原始表中按优先顺序采用第一个有效字段：<code>minimum_standardized_margin</code>、<code>margin_vs_wt_min</code>、<code>minimum_fitness_margin</code>、<code>fitness_margin_min</code>、<code>source_score</code>、<code>predicted_vmax_min</code>、<code>predicted_fitness_min</code> 或 <code>predicted_cata_min</code>。随后在同一任务内进行 min-max 归一化：<code>E=(raw-min)/(max-min)</code>。因此 E 只适合在同一任务内比较。</p>
      <p><strong>单突变重要性 M：</strong><code>M=0.45×回复贡献任务内百分位 + 0.20×共享突变频率归一值 + 0.15×官方 SAE 绝对贡献占比 + 0.10×局部任务签名对齐百分位 + 0.10×阈值通过且背景兼容的官方特征指示值</code>。</p>
      <p><strong>候选可解释性得分 I：</strong><code>I=0.45×候选内平均 M + 0.25×平均官方分支贡献占比 + 0.20×候选相对 WT 的任务签名优先级 + 0.10×(1-可剔除突变数/总突变数)</code>。</p>
      <p><strong>综合实验优先级：</strong><code>0.55×E + 0.30×I + 0.15×低突变数得分</code>；其中低突变数得分对 1 到 5 个突变从 1 线性降到 0。</p>
    </div>
    {supplement_html}
    {html_table(quality[quality.family_type.eq(family_type)], ['task_id','experimental_controls','experimental_high_n','baseline_n','apparent_signature_spearman','apparent_high_vs_baseline_AUROC','validation_status'], 100)}
    <h2>总体图形</h2>{figure_html}{figure_explanations}
    <h2>综合实验建议</h2>
    <p>工程优先级来自既有 top-2 PLM 预测；解释优先级综合逐一回复贡献、官方分支比例、局部激活和共享突变复现率；综合优先级按 55% 工程价值、30% 可解释性、15% 低突变数计算。缩减构建仅用于因果验证，必须重新做 PLM 评分并经湿试验确认。</p>
    {html_table(family_rec.sort_values(['task_id','combined_experimental_priority'],ascending=[True,False]), ['task_id','full_variant','mutation_count','engineering_value_priority','interpretability_priority','combined_experimental_priority','recommendation_evidence_tier','key_mutation_for_ablation','matched_single_ablation_variant','hypothesis_reduced_construct','filtered_less_important_mutations'], 50)}
    <h2>完整表格下载与路径</h2><p>根目录：<code>{html.escape(str(OUT))}</code></p>{csv_links}
    {''.join(sections)}
    </main></body></html>"""
    report_path.write_text(content, encoding="utf-8")
    return report_path


def build_index(reports: list[Path], data: FeatureData, quality: pd.DataFrame, recommendations: pd.DataFrame) -> Path:
    path = OUT / "combined_SAE_interpretability_index_zh.html"
    links = "".join(f'<li><a href="reports/{report.name}">{html.escape(FAMILY_TITLES[report.name.split("_combined")[0]])}</a></li>' for report in reports)
    counts = data.membership.groupby(["family_type", "analysis_class"]).variant_id.nunique().unstack(fill_value=0).reset_index()
    content = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Combined SAE 可解释性报告索引</title><style>body{{font-family:Arial,'Noto Sans CJK SC',sans-serif;max-width:1100px;margin:30px auto;padding:0 22px;color:#202124;line-height:1.65}}h1{{font-size:28px}}a{{color:#00639A}}table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{border-bottom:1px solid #ddd;padding:7px;text-align:left}}th{{background:#f1f3f4}}.notice{{border:1px solid #E69F00;padding:12px;background:#fffaf0}}code{{font-size:12px}}</style></head><body>
    <h1>ESMC-6B combined SAE 蛋白变体可解释性分析</h1>
    <p>覆盖 EYFP 温度、EYFP pH、TEM1 温度和 TEM1 金属离子任务；combined SAE 为官方 16,384 特征与 homolog-enhanced residual 16,384 特征的并联表示。</p>
    <div class="notice">SAE 结果用于提出和排序可检验机制，不替代因果验证。尤其是 residual 特征没有人工语义，报告没有为其虚构机制名称。</div>
    <h2>分报告</h2><ul>{links}</ul>
    <h2>分析队列</h2>{counts.to_html(index=False,escape=True,border=0)}
    <h2>核心输出</h2><ul><li><a href="tables/wetlab_validation_recommendations.csv" download>湿试验建议</a></li><li><a href="tables/mutation_importance_and_dispensability.csv" download>突变重要性与可剔除性</a></li><li><a href="tables/task_feature_associations.csv" download>任务-特征关联</a></li><li><a href="tables/mechanism_hypotheses.csv" download>机制假设</a></li><li><a href="supplement/TEM1_metal_model_accuracy_8k.csv" download>TEM1 金属模型准确度</a></li><li><a href="supplement/TEM1_metal_candidate_funnel.csv" download>TEM1 候选数量漏斗</a></li><li><a href="supplement/TEM1_metal_engineering_variants_response_inhibition_top100.csv" download>TEM1 Fe/Ni 响应抑制工程变体 top100</a></li><li><a href="supplement/TEM1_metal_all_ion_high_vmax_multipoint.csv" download>Noion/Fe/Ni 全离子高 Vmax 多点变体</a></li><li><a href="supplement/TEM1_metal_response_inhibition_classified_v4.csv" download>Fe/Ni 响应抑制分类全量</a></li><li><a href="supplement/TEM1_metal_noion_inactive_to_ion_WT_rescue_v4.csv" download>Noion 接近失活/Fe-Ni rescue 变体</a></li><li><a href="supplement/TEM1_metal_reduction_minimal_variants.csv" download>TEM1 最小可验证缩减变体</a></li><li><a href="supplement/TEM1_metal_reduction_key_mutations.csv" download>TEM1 关键突变</a></li><li><a href="supplement/TEM1_metal_special_sae_features_round3.csv" download>TEM1 特殊意义 SAE 特征</a></li><li><a href="supplement/TEM1_metal_task_engineering_and_sae_distinct_variants.csv" download>每任务工程/SAE 独特变体</a></li><li><a href="supplement/TEM1_metal_task_sae_mutation_position_evidence.csv" download>突变位点 SAE 激活证据</a></li><li><a href="supplement/TEM1_metal_full_specific_sae_round3_recommended_top100.csv" download>TEM1 全候选特异 SAE top100</a></li><li><a href="supplement/TEM1_metal_full_specific_sae_round3_recommended_top20.csv" download>TEM1 全候选特异 SAE top20</a></li><li><a href="supplement/TEM1_metal_full_specific_sae_round3_feature_evidence.csv" download>TEM1 全候选特异 SAE 激活特征</a></li></ul>
    <p>完整路径：<code>{html.escape(str(OUT))}</code></p>
    </body></html>"""
    path.write_text(content, encoding="utf-8")
    return path


def write_readme() -> None:
    text = f"""# Combined SAE 可解释性结果字段说明

根目录：`{OUT}`

## 方法边界

- `official` 分支的 16,384 个特征使用 `{METADATA_PATH}` 的完整注释与阈值。
- 官方标签只有同时通过特征阈值且与当前蛋白背景兼容时才进入机制语义；跨家族标签保留数值但不作机制命名。
- `residual` 分支的 16,384 个特征没有人工标签，只报告 ID、方向、幅度和复现性。
- `combined_sequence_signature_contribution` 是完整候选与去除一个突变的回复体之差；正值表示该突变支持实验高值任务签名，负值表示可能冗余、拮抗或强烈依赖背景。
- 所有机制均为待湿试验验证的计算假设，不代表直接配位、催化或稳定性因果证据。

## 核心 CSV

- `task_feature_associations.csv`：实验表型与 SAE 特征的逐任务关联，包含分支、特征 ID、Spearman、标准化组间差异和官方注释。
- `mutation_importance_and_dispensability.csv`：每个候选突变的逐一回复贡献、局部 +/-2 residues 激活变化、官方/residual 分解、共享频率和重要性分类。
- `variant_engineering_interpretability_priorities.csv`：完整候选的工程、解释和综合优先级以及冗余簇。
- `wetlab_validation_recommendations.csv`：每个任务建议的完整候选、关键突变回复体和假设性缩减构建。
  `predicted_primary_min` 对应任务主活性读数（fitness、Vmax 或 Cata），`predicted_secondary_value` 对应联合任务的 Tm、Km 或 Noion 对照值；具体语义由 `task_id` 判定。
- `mechanism_hypotheses.csv`：按任务与突变列出的机制猜测、SAE 证据和配对验证设计。
- `task_signature_quality.csv`：实验对照构建的任务签名描述性指标；不是独立验证集性能。

## TEM1 金属离子补充文件

- `supplement/TEM1_metal_model_accuracy_full.csv`：SaProt-650M、DPLM-2-650M、ESMC-600M 在 TEM1 metal v2 的 Fe/Ni/Noion 条件下，1k/2k/4k/8k 训练规模的 Spearman、RMSE、MAE、活性子集指标和活性/失活分类指标。
- `supplement/TEM1_metal_model_accuracy_8k.csv`：8k 训练规模汇总，用于报告页表格。
- `supplement/TEM1_metal_model_accuracy_1k_to_8k_summary.csv`：各模型在各离子条件下 1k 到 8k 的平均指标。
- `supplement/TEM1_metal_classification_accuracy_full.csv`：每个模型、训练规模、验证/测试 split 的活性/失活分类准确率、精确率、召回率和 F1。
- `supplement/TEM1_metal_parameter_meanings.csv`：模型指标和训练参数的含义。
- `supplement/TEM1_metal_engineering_variants.csv`：工程变体，优先明显表型和保守 margin，包含 SaProt/ESMC 逐模型预测和 top2 保守范围。
- `supplement/TEM1_metal_interpretability_variants.csv`：可解释性变体，优先 1-3 个突变、正向后一回复证据和官方 SAE 特征保留，包含 SaProt/ESMC 检查值。
- `supplement/TEM1_metal_candidate_funnel.csv`：从原始候选、方向核心、上一轮实验优先级、SAE 代表到当前工程/解释推荐的逐任务数量漏斗。
- `supplement/TEM1_metal_specific_sae_round3_candidates.csv`：新一轮 metal/DNA/RNA 特异 SAE 候选的完整候选，包含工程价值、特异特征数、WT/变体激活比值和综合优先级。
- `supplement/TEM1_metal_specific_sae_round3_recommended.csv`：总分前 20 的推荐子集。
- `supplement/TEM1_metal_specific_sae_round3_feature_evidence.csv`：每个推荐候选命中的具体 SAE 特征、候选/WT 激活、阈值、激活倍数和局部激活变化。
- `supplement/TEM1_metal_full_specific_sae_round3_candidates.csv`：对完整 5,470 条 TEM1 metal 唯一候选序列执行 combined SAE 推理后的全部特异特征候选。
- `supplement/TEM1_metal_full_specific_sae_round3_recommended_top100.csv`：完整候选池下 round3 总分前 100。
- `supplement/TEM1_metal_full_specific_sae_round3_recommended_top20.csv`：完整候选池下 round3 总分前 20。
- `supplement/TEM1_metal_full_specific_sae_round3_feature_evidence.csv`：完整候选池命中的具体 SAE 特征和激活明细。
- `supplement/TEM1_metal_engineering_variants_response_inhibition_top100.csv`：Fe/Ni 响应与抑制工程变体 top100。
- `supplement/TEM1_metal_reduction_interpretability_v3.csv`：对 top100 工程变体系统性生成的非空真子集缩减变体及特异 SAE 特征保留情况。
- `supplement/TEM1_metal_reduction_minimal_variants.csv`：每个父变体的最小可验证缩减变体。
- `supplement/TEM1_metal_reduction_key_mutations.csv`：删除后显著降低特异 SAE 特征保留率的关键突变。
- `supplement/TEM1_metal_special_sae_features_round3.csv`：完整候选和缩减候选命中的特殊意义 SAE 特征，按 DNA/RNA、核苷酸/ATP/GTP、金属/辅因子、磷酸/核苷酸糖分类。
- `supplement/TEM1_metal_semantic_sae_engineering_stats.csv`：每个 SAE 语义类型的特征数、覆盖变体数和工程价值统计；包含膜蛋白相关特异特征。
- `supplement/TEM1_metal_task_engineering_and_sae_distinct_variants.csv`：每个 TEM1 metal 任务的工程价值最高变体和 WT 低激活/变体强激活的 SAE 独特变体。
- `supplement/TEM1_metal_task_sae_mutation_position_evidence.csv`：上述变体中，突变位点或 ±2 残基窗口激活了哪些特异 SAE 特征，以及机制猜想。
- `supplement/TEM1_metal_all_ion_high_vmax_variants.csv`：Noion、Fe、Ni 三条件下同时预测高 Vmax 的纯工程价值变体。
- `supplement/TEM1_metal_all_ion_high_vmax_multipoint.csv`：过滤信号肽/N 端操作排除区后的 2-6 点全离子高 Vmax 变体全量，共 637 个。
- `supplement/TEM1_metal_all_ion_high_vmax_multipoint_top100.csv`：上述候选按保守 margin 排序的前 100。
- `supplement/TEM1_metal_response_inhibition_classified_v4.csv`：Fe/Ni 响应与抑制变体按 Noion/离子状态分类的全量记录。
- `supplement/TEM1_metal_response_inhibition_class_counts_v4.csv`：各响应/抑制类别计数。
- `supplement/TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict.csv`：严格 rescue 候选，要求两个模型保守 margin 均通过，共 126 个。
- `supplement/TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict_top100.csv`：严格 rescue top100。
- `supplement/TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_strict_mutation_le5.csv`：严格 rescue 中 5 点及以下子集，共 9 个。
- `supplement/TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_broad.csv`：更宽口径 rescue 候选，未要求两模型 margin 均通过，共 803 个。
"""
    (OUT / "README_zh.md").write_text(text, encoding="utf-8")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    BY_FAMILY.mkdir(parents=True, exist_ok=True)
    BY_TASK.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    data = FeatureData()
    global signatures_global
    signatures_global, associations, quality = task_signatures(data)
    mutations = mutation_analysis(data, signatures_global, associations)
    priorities, recommendations = variant_priorities(data, mutations)
    mechanisms = mechanism_hypotheses(mutations)

    associations.to_csv(TABLES / "task_feature_associations.csv", index=False)
    quality.to_csv(TABLES / "task_signature_quality.csv", index=False)
    mutations.to_csv(TABLES / "mutation_importance_and_dispensability.csv", index=False)
    priorities.to_csv(TABLES / "variant_engineering_interpretability_priorities.csv", index=False)
    recommendations.to_csv(TABLES / "wetlab_validation_recommendations.csv", index=False)
    mechanisms.to_csv(TABLES / "mechanism_hypotheses.csv", index=False)
    data.official_metadata.to_csv(TABLES / "official_feature_metadata_authoritative.csv", index=False)
    data.tasks.to_csv(TABLES / "analyzed_task_manifest.csv", index=False)
    sequence_qc = data.sequences[["variant_id", "protein", "variant", "mutation_count"]].copy()
    sequence_qc[["raw_hidden_RMS", "official_reconstruction_RMSE", "combined_reconstruction_RMSE", "official_reconstruction_RMS", "residual_reconstruction_RMS"]] = data.reconstruction
    sequence_qc["combined_improves_over_official"] = sequence_qc.combined_reconstruction_RMSE.lt(sequence_qc.official_reconstruction_RMSE)
    sequence_qc.to_csv(TABLES / "combined_sae_sequence_reconstruction_qc.csv", index=False)
    family_membership = data.membership[["family_type", "variant_id"]].drop_duplicates()
    family_qc = family_membership.merge(sequence_qc, on="variant_id").groupby("family_type").agg(
        unique_sequences=("variant_id", "nunique"),
        mean_official_reconstruction_RMSE=("official_reconstruction_RMSE", "mean"),
        mean_combined_reconstruction_RMSE=("combined_reconstruction_RMSE", "mean"),
        combined_improves_fraction=("combined_improves_over_official", "mean"),
    ).reset_index()
    family_qc.to_csv(TABLES / "combined_sae_reconstruction_qc_by_family.csv", index=False)
    for family_type in FAMILY_TITLES:
        associations[associations.family_type.eq(family_type)].to_csv(BY_FAMILY / f"{family_type}_feature_associations.csv", index=False)
        mutations[mutations.family_type.eq(family_type)].to_csv(BY_FAMILY / f"{family_type}_mutation_importance.csv", index=False)
        recommendations[recommendations.family_type.eq(family_type)].to_csv(BY_FAMILY / f"{family_type}_wetlab_recommendations.csv", index=False)
        mechanisms[mechanisms.family_type.eq(family_type)].to_csv(BY_FAMILY / f"{family_type}_mechanisms.csv", index=False)
    for task_id in data.tasks.task_id:
        associations[associations.task_id.eq(task_id)].to_csv(BY_TASK / f"{task_id}_feature_associations.csv", index=False)
        mutations[mutations.task_id.eq(task_id)].to_csv(BY_TASK / f"{task_id}_mutation_importance.csv", index=False)
        recommendations[recommendations.task_id.eq(task_id)].to_csv(BY_TASK / f"{task_id}_wetlab_recommendations.csv", index=False)
        mechanisms[mechanisms.task_id.eq(task_id)].to_csv(BY_TASK / f"{task_id}_mechanisms.csv", index=False)

    figure_paths = make_figures(data, associations, mutations, priorities)
    reports = [build_report(family, data, associations, quality, mutations, priorities, recommendations, mechanisms, figure_paths) for family in FAMILY_TITLES]
    index = build_index(reports, data, quality, recommendations)
    write_readme()
    print({
        "tasks": len(data.tasks), "task_feature_associations": len(associations),
        "mutation_ablation_rows": len(mutations), "ranked_candidates": len(priorities),
        "wetlab_recommendations": len(recommendations), "reports": [str(path) for path in reports],
        "index": str(index),
    })


if __name__ == "__main__":
    main()

"""Generate per-task engineering/SAE-distinct variants and all-ion high Vmax lists."""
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
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(ROOT))

from scripts.generate_tem1_metal_full_specific_sae_candidates_v3 import FullFeatureData


PLM = ROOT.parent
FULL_OUT = ROOT / "output/conditioned_training/combined_sae_interpretability_full_tem1_metal_v2"
SUPPLEMENT = ROOT / "output/conditioned_training/combined_sae_interpretability_v2/supplement"
BY_TASK = ROOT / "output/conditioned_training/candidates/by_task"
SINGLE = BY_TASK / "single_condition"
METADATA_PATH = Path(
    str(HF_HUB_ROOT / "datasets--biohub--ESMC-SAE-Features/snapshots" / "c96112e96449231055d73ae6cd0f1dc61912f44b/uniref90_feature_table.parquet")
)
MUTATION_RE = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])")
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
    ("TEM1_Fe_activation", BY_TASK / "TEM1_Fe_activation_candidates.csv", "Fe", "response"),
    ("TEM1_Fe_inhibition", BY_TASK / "TEM1_Fe_inhibition_candidates.csv", "Fe", "inhibition"),
    ("TEM1_Ni_activation", BY_TASK / "TEM1_Ni_activation_candidates.csv", "Ni", "response"),
    ("TEM1_Ni_inhibition", BY_TASK / "TEM1_Ni_inhibition_candidates.csv", "Ni", "inhibition"),
    ("TEM1_Fe_single_high_Vmax", SINGLE / "TEM1_Fe_single_condition_high_Vmax.csv", "Fe", "single"),
    ("TEM1_Ni_single_high_Vmax", SINGLE / "TEM1_Ni_single_condition_high_Vmax.csv", "Ni", "single"),
    ("TEM1_Noion_single_high_Vmax", SINGLE / "TEM1_Noion_single_condition_high_Vmax.csv", "Noion", "single"),
]


def structural_region(position: int) -> str:
    if 1 <= position <= 23:
        return "N-terminal signal/export region"
    if min(abs(position - site) for site in (70, 73, 130, 166, 170, 234)) <= 3:
        return "active-site or substrate-recognition neighborhood"
    if 164 <= position <= 179:
        return "omega-loop/active-site dynamics region"
    if 230 <= position <= 240:
        return "substrate-recognition wall"
    return "folded scaffold"


def hypothesis_for(semantic_type: str, region: str) -> str:
    mechanism = {
        "metal_ion_or_cofactor": "可能通过新形成的酸性、组氨酸或半胱氨酸配位环境增强金属/辅因子结合，或改变金属响应态",
        "dna_rna": "可能通过碱性/芳香表面形成核酸结合样界面，改变底物或复合物识别",
        "nucleotide_atp_gtp": "可能形成或增强核苷酸/ATP/GTP 结合口袋，影响构象开关或能量耦合",
        "phosphate_or_nucleotide_sugar": "可能改变磷酸/核苷酸糖结合口袋的电荷或空间结构",
        "specific_other": "可能形成膜转运、相互作用或特殊功能界面",
    }.get(semantic_type, "可能改变局部序列-结构状态")
    return f"{mechanism}；突变位于 {region}，需要回复突变和金属滴定实验验证。"


def load_semantic_features() -> pd.DataFrame:
    return pd.read_csv(SUPPLEMENT / "TEM1_metal_special_sae_features_round3.csv")


def semantic_statistics(candidates: pd.DataFrame, special: pd.DataFrame, feature_evidence: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for semantic_type, block in special.groupby("semantic_type", sort=False):
        features = set(block.feature_id.astype(int))
        evidence = feature_evidence[feature_evidence.feature_id.isin(features)].copy()
        variants = evidence.variant_id.unique()
        candidate_block = candidates[candidates.variant_id.astype(str).isin(variants)]
        rows.append({
            "semantic_type": semantic_type,
            "feature_count": len(features),
            "variant_count": len(variants),
            "variant_engineering_mean": candidate_block.engineering_value_priority.mean(),
            "variant_engineering_min": candidate_block.engineering_value_priority.min(),
            "variant_engineering_max": candidate_block.engineering_value_priority.max(),
            "variant_engineering_median": candidate_block.engineering_value_priority.median(),
            "variant_round3_mean": candidate_block.round3_priority.mean(),
            "variant_round3_max": candidate_block.round3_priority.max(),
            "max_activation_ratio": evidence.activation_ratio.max(),
        })
    return pd.DataFrame(rows)


def select_task_variants(candidates: pd.DataFrame, feature_evidence: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task_id, block in candidates[candidates.specific_feature_count.gt(0)].groupby("task_id", sort=False):
        high_engineering = block.sort_values("engineering_value_priority", ascending=False).head(1).iloc[0]
        sae_evidence = feature_evidence[feature_evidence.wt_activation.eq(0)].copy()
        distinct = block[block.variant_id.astype(str).isin(sae_evidence.variant_id.astype(str))].sort_values(
            "max_activation_ratio", ascending=False
        ).head(1)
        if distinct.empty:
            distinct = block[~block.variant_id.astype(str).eq(str(high_engineering.variant_id))].sort_values(
                "max_activation_ratio", ascending=False
            ).head(1)
        sae_variant = distinct.iloc[0] if not distinct.empty else high_engineering
        for row, selection_type in ((high_engineering, "high_engineering"), (sae_variant, "sae_distinct")):
            if selection_type == "sae_distinct" and str(sae_variant.variant_id) == str(high_engineering.variant_id):
                continue
            rows.append({
                "task_id": task_id, "objective_zh": TASK_TITLES.get(task_id, task_id),
                "selection_type": selection_type, "variant_id": row.variant_id, "variant": row.variant,
                "mutation_count": row.mutation_count, "aa_sequence": row.aa_sequence,
                "engineering_value_priority": row.engineering_value_priority,
                "specific_feature_count": row.specific_feature_count,
                "max_activation_ratio": row.max_activation_ratio,
                "round3_priority": row.round3_priority,
                "top_feature_ids": row.top_feature_ids,
                "top_feature_categories": row.top_feature_categories,
                "candidate_source_path": row.candidate_source_path,
            })
    return pd.DataFrame(rows)


def position_activation_rows(selected: pd.DataFrame, data: FullFeatureData, special: pd.DataFrame) -> pd.DataFrame:
    special_ids = set(special.feature_id.astype(int))
    semantic_map = special.set_index("feature_id").semantic_type.to_dict()
    thresholds = data.official_metadata.threshold.to_numpy(dtype=np.float32)
    rows = []
    wt_index = data.id_to_index[str(data.sequences[data.sequences.variant.eq("WT")].variant_id.iloc[0])]
    for row in selected.itertuples(index=False):
        candidate_index = data.id_to_index[str(row.variant_id)]
        for mutation in str(row.variant).split(","):
            match = MUTATION_RE.fullmatch(mutation)
            if match is None:
                continue
            position = int(match.group(2))
            seen = set()
            for query_position in range(max(1, position - 2), position + 3):
                cand_item = data.local.get((candidate_index, query_position, 0))
                wt_item = data.local.get((wt_index, query_position, 0))
                if cand_item is None:
                    continue
                cand_ids, cand_values = cand_item
                wt_values = dict(zip(wt_item[0].tolist(), wt_item[1].tolist())) if wt_item is not None else {}
                for feature_id, activation in zip(cand_ids.tolist(), cand_values.tolist()):
                    feature_id = int(feature_id)
                    if feature_id not in special_ids or feature_id in seen:
                        continue
                    threshold = thresholds[feature_id]
                    wt_activation = wt_values.get(feature_id, 0.0)
                    if activation >= threshold and activation > wt_activation:
                        rows.append({
                            "task_id": row.task_id, "objective_zh": row.objective_zh,
                            "selection_type": row.selection_type, "variant_id": row.variant_id,
                            "variant": row.variant, "mutation": mutation, "mutation_position": position,
                            "activation_position": query_position,
                            "position_relation": "mutation_site" if query_position == position else "within_2_residues",
                            "feature_id": feature_id,
                            "feature_category": data.official_metadata.loc[feature_id, "category"],
                            "semantic_type": semantic_map.get(feature_id, "specific_other"),
                            "candidate_activation": activation,
                            "wt_activation": wt_activation,
                            "threshold": threshold,
                            "structural_region": structural_region(position),
                            "hypothesis_zh": hypothesis_for(
                                semantic_map.get(feature_id, "specific_other"), structural_region(position)
                            ),
                        })
                        seen.add(feature_id)
    return pd.DataFrame(rows)


def all_ion_high_vmax() -> pd.DataFrame:
    frames = {}
    for task_id, path, ion, _ in OBJECTIVE_SPECS:
        if task_id in ("TEM1_Fe_activation", "TEM1_Fe_inhibition", "TEM1_Ni_activation", "TEM1_Ni_inhibition"):
            continue
        frame = pd.read_csv(path)
        frames[ion] = frame
    merged = frames["Fe"][["variant_id", "variant", "mutation_count", "aa_sequence"]].merge(
        frames["Ni"][["variant_id", "variant", "mutation_count"]], on=["variant_id", "variant"], suffixes=("_fe", "_ni")
    ).merge(
        frames["Noion"][["variant_id", "variant", "mutation_count"]], on=["variant_id", "variant"], suffixes=("_ni", "_no")
    )
    for ion, frame in frames.items():
        columns = {
            "predicted_vmax_min": f"{ion}_predicted_vmax_min",
            "predicted_vmax_mean": f"{ion}_predicted_vmax_mean",
            "predicted_vmax_max": f"{ion}_predicted_vmax_max",
            "experimental_WT": f"{ion}_experimental_WT",
            "margin_vs_wt_min": f"{ion}_margin_vs_wt_min",
            "minimum_standardized_margin": f"{ion}_minimum_standardized_margin",
            "predicted_saprot_vmax": f"{ion}_predicted_saprot_vmax",
            "predicted_WT_saprot_vmax": f"{ion}_predicted_WT_saprot_vmax",
            "predicted_esmc_vmax": f"{ion}_predicted_esmc_vmax",
            "predicted_WT_esmc_vmax": f"{ion}_predicted_WT_esmc_vmax",
        }
        rename = {}
        for source, target in columns.items():
            if source in frame:
                rename[source] = target
        selected = frame[list(rename)].rename(columns=rename)
        selected["variant_id"] = frame.variant_id
        merged = merged.merge(selected, on="variant_id", how="left")
    merged["mutation_count"] = pd.to_numeric(merged.mutation_count, errors="coerce")
    merged = merged[merged.mutation_count.between(1, 5)].copy()
    for ion in ("Fe", "Ni", "Noion"):
        merged = merged[
            pd.to_numeric(merged[f"{ion}_predicted_vmax_min"], errors="coerce").gt(pd.to_numeric(merged[f"{ion}_experimental_WT"], errors="coerce"))
            & pd.to_numeric(merged[f"{ion}_margin_vs_wt_min"], errors="coerce").gt(0)
        ]
    margin_columns = [f"{ion}_minimum_standardized_margin" for ion in ("Fe", "Ni", "Noion")]
    if all(column in merged for column in margin_columns):
        merged["conservative_min_standardized_margin"] = merged[margin_columns].min(axis=1)
        merged = merged.sort_values("conservative_min_standardized_margin", ascending=False)
    full_round3 = pd.read_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_candidates.csv").drop_duplicates("variant_id")
    merged = merged.merge(
        full_round3[["variant_id", "specific_feature_count", "max_activation_ratio", "round3_priority", "top_feature_ids", "top_feature_categories"]],
        on="variant_id", how="left",
    )
    merged = merged.drop_duplicates("variant_id").reset_index(drop=True)
    return merged


def main() -> None:
    candidates = pd.read_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_candidates.csv")
    feature_evidence = pd.read_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_feature_evidence.csv")
    special = load_semantic_features()
    stats = semantic_statistics(candidates, special, feature_evidence)
    selected = select_task_variants(candidates, feature_evidence)
    data = FullFeatureData(FULL_OUT)
    position_rows = position_activation_rows(selected, data, special)
    all_ion = all_ion_high_vmax()

    stats.to_csv(SUPPLEMENT / "TEM1_metal_semantic_sae_engineering_stats.csv", index=False)
    selected.to_csv(SUPPLEMENT / "TEM1_metal_task_engineering_and_sae_distinct_variants.csv", index=False)
    position_rows.to_csv(SUPPLEMENT / "TEM1_metal_task_sae_mutation_position_evidence.csv", index=False)
    all_ion.to_csv(SUPPLEMENT / "TEM1_metal_all_ion_high_vmax_variants.csv", index=False)
    (SUPPLEMENT / "TEM1_metal_task_recommendations_v3_manifest.json").write_text(
        json.dumps({
            "semantic_statistics_rows": len(stats),
            "selected_variants": len(selected),
            "position_activation_rows": len(position_rows),
            "all_ion_high_vmax_variants": len(all_ion),
            "membrane_features_included": True,
            "semantic_types": stats.semantic_type.tolist(),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({
        "semantic_statistics_rows": len(stats),
        "selected_variants": len(selected),
        "position_activation_rows": len(position_rows),
        "all_ion_high_vmax_variants": len(all_ion),
        "output": str(SUPPLEMENT),
    })


if __name__ == "__main__":
    main()

"""Generate reduction-based interpretability variants for Fe/Ni response/inhibition."""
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
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(ROOT))

from scripts.generate_tem1_metal_full_specific_sae_candidates_v3 import (
    FullFeatureData,
    local_vector,
    mutation_positions,
)
from scripts.generate_tem1_metal_specific_sae_candidates_v3 import informative_feature_mask


FULL_OUT = ROOT / "output/conditioned_training/combined_sae_interpretability_full_tem1_metal_v2"
REDUCTION_OUT = ROOT / "output/conditioned_training/combined_sae_interpretability_reduction_v2"
SUPPLEMENT = ROOT / "output/conditioned_training/combined_sae_interpretability_v2/supplement"
FIGURES = ROOT / "output/conditioned_training/combined_sae_interpretability_v2/figures"
METADATA_PATH = Path(
    str(HF_HUB_ROOT / "datasets--biohub--ESMC-SAE-Features/snapshots" / "c96112e96449231055d73ae6cd0f1dc61912f44b/uniref90_feature_table.parquet")
)
TASK_TITLES = {
    "TEM1_Fe_activation": "Fe 响应/激活",
    "TEM1_Fe_inhibition": "Fe 抑制",
    "TEM1_Ni_activation": "Ni 响应/激活",
    "TEM1_Ni_inhibition": "Ni 抑制",
}
METAL_TERMS = (
    "metal", "metal-binding", "ion", "zinc", "zn2", "magnesium", "mg2", "calcium", "ca2",
    "iron", "fe2", "fe-s", "nickel", "ni2", "manganese", "mn2", "copper", "cobalt", "heme", "cofactor",
)
NUCLEIC_TERMS = ("dna", "rna", "nucleic")
NUCLEOTIDE_TERMS = ("nucleotide", "atp", "gtp", "amp", "adenylate", "adenosine")
PHOSPHATE_TERMS = ("phosphate", "diphosphate", "pyrophosphate", "nucleotide-sugar", "phospho")


def semantic_type(text: str) -> str:
    lower = text.lower()
    if any(term in lower for term in NUCLEIC_TERMS):
        return "dna_rna"
    if any(term in lower for term in NUCLEOTIDE_TERMS):
        return "nucleotide_atp_gtp"
    if any(term in lower for term in PHOSPHATE_TERMS):
        return "phosphate_or_nucleotide_sugar"
    if any(term in lower for term in METAL_TERMS):
        return "metal_ion_or_cofactor"
    return "specific_other"


def store_for(variant_id: str, reduction_data: FullFeatureData, full_data: FullFeatureData) -> FullFeatureData:
    return reduction_data if variant_id in reduction_data.id_to_index else full_data


def compute_evidence(
    data: FullFeatureData,
    variant_id: str,
    positions: list[int],
    informative_ids: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    variant_index = data.id_to_index[str(variant_id)]
    wt_index = data.id_to_index[str(
        data.sequences[data.sequences.variant.eq("WT")].variant_id.iloc[0]
    )]
    cand_vec = data.features["official"][variant_index]
    wt_vec = data.features["official"][wt_index]
    cand_local = local_vector(data, variant_index, positions, 0)
    wt_local = local_vector(data, wt_index, positions, 0)
    rows = []
    for feature_id in informative_ids:
        threshold = thresholds[feature_id]
        candidate_activation = float(cand_vec[feature_id])
        wt_activation = float(wt_vec[feature_id])
        if candidate_activation < threshold or wt_activation >= threshold:
            continue
        local_candidate = cand_local.get(int(feature_id), 0.0)
        local_wt = wt_local.get(int(feature_id), 0.0)
        local_delta = local_candidate - local_wt
        if local_candidate <= 0 or local_delta <= 0:
            continue
        rows.append({
            "feature_id": int(feature_id), "candidate_activation": candidate_activation,
            "wt_activation": wt_activation, "threshold": threshold,
            "activation_ratio": candidate_activation / max(wt_activation, threshold * 0.1, 1e-6),
            "standardized_delta": (candidate_activation - wt_activation) / max(threshold, 1e-6),
            "local_candidate_activation": local_candidate,
            "local_wt_activation": local_wt, "local_delta": local_delta,
        })
    return pd.DataFrame(rows)


def summarize_evidence(frame: pd.DataFrame) -> dict[str, object]:
    if frame.empty:
        return {
            "specific_feature_count": 0, "max_activation_ratio": 0.0,
            "max_standardized_delta": 0.0, "max_local_delta": 0.0,
            "top_feature_ids": "", "top_feature_categories": "",
        }
    frame = frame.sort_values("activation_ratio", ascending=False)
    return {
        "specific_feature_count": len(frame),
        "max_activation_ratio": float(frame.activation_ratio.iloc[0]),
        "max_standardized_delta": float(frame.standardized_delta.iloc[0]),
        "max_local_delta": float(frame.local_delta.max()),
        "top_feature_ids": ";".join(frame.feature_id.astype(int).head(8).astype(str).tolist()),
        "top_feature_categories": ";".join(frame.feature_category.head(8).astype(str).tolist()),
    }


def make_reduction_figure(reductions: pd.DataFrame, features: pd.DataFrame) -> None:
    if reductions.empty or features.empty:
        return
    top = reductions.sort_values("retention_ratio", ascending=False).drop_duplicates("parent_variant_id").head(24)
    selected = features[features.variant_id.isin(top.variant_id.astype(str))].copy()
    if selected.empty:
        return
    best = selected.sort_values("standardized_delta", ascending=False).drop_duplicates(["variant_id", "feature_id"])
    pivot = best.pivot_table(index="variant_id", columns="feature_id", values="standardized_delta", aggfunc="max")
    pivot = pivot.loc[:, pivot.var().sort_values(ascending=False).head(12).index]
    label_map = reductions.set_index("variant_id").variant.to_dict()
    labels = [str(label_map.get(vid, vid))[:32] for vid in pivot.index.tolist()]
    fig, ax = plt.subplots(figsize=(9.5, max(5.0, 0.24 * len(pivot))))
    sns.heatmap(pivot, cmap="magma", ax=ax, yticklabels=labels, xticklabels=True, cbar_kws={"label": "Standardized delta vs WT"})
    ax.set(xlabel="Official specific SAE feature ID", ylabel="Reduced variant", title="Reduction-based specific SAE retention")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"TEM1_metal_reduction_specific_sae.{suffix}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    full_data = FullFeatureData(FULL_OUT)
    reduction_data = FullFeatureData(REDUCTION_OUT)
    metadata = full_data.official_metadata
    informative_ids = np.flatnonzero(informative_feature_mask(metadata)).astype(np.int32)
    thresholds = metadata.threshold.to_numpy(dtype=np.float32)
    categories = metadata.category.to_numpy(dtype=object)
    summaries = metadata.summary.astype(str).str.replace("\n", " ", regex=False).to_numpy(dtype=object)

    candidates = pd.read_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_candidates.csv")
    parents = candidates[candidates.task_id.isin(TASK_TITLES)].sort_values(
        "round3_priority", ascending=False
    ).head(100).copy()
    reductions = reduction_data.membership[reduction_data.membership.analysis_class.eq("interpretability_reduction")].copy()
    parent_evidence = {}
    all_feature_rows = []
    reduction_rows = []
    for row in parents.itertuples(index=False):
        positions = mutation_positions(str(row.variant), 0)
        evidence = compute_evidence(full_data, str(row.variant_id), positions, informative_ids, thresholds)
        parent_evidence[str(row.variant_id)] = evidence

    for row in reductions.itertuples(index=False):
        data = store_for(str(row.variant_id), reduction_data, full_data)
        positions = mutation_positions(str(row.variant), 0)
        evidence = compute_evidence(data, str(row.variant_id), positions, informative_ids, thresholds)
        if not evidence.empty:
            evidence["task_id"] = row.task_id
            evidence["objective_zh"] = row.objective_zh
            evidence["parent_variant_id"] = row.parent_variant_id
            evidence["parent_variant"] = row.parent_variant
            evidence["variant_id"] = row.variant_id
            evidence["variant"] = row.variant
            evidence["feature_category"] = categories[evidence.feature_id.to_numpy(dtype=int)]
            evidence["feature_summary"] = summaries[evidence.feature_id.to_numpy(dtype=int)]
            all_feature_rows.append(evidence)
        parent_ev = parent_evidence.get(str(row.parent_variant_id), pd.DataFrame())
        parent_count = len(parent_ev) if not parent_ev.empty else 0
        parent_max = float(parent_ev.activation_ratio.max()) if not parent_ev.empty else 0.0
        summary = summarize_evidence(evidence)
        retention = (float(summary["max_activation_ratio"]) / parent_max) if parent_max > 0 else 0.0
        reduction_rows.append({
            "task_id": row.task_id, "objective_zh": row.objective_zh,
            "parent_variant_id": row.parent_variant_id, "parent_variant": row.parent_variant,
            "parent_mutation_count": row.parent_mutation_count,
            "variant_id": row.variant_id, "variant": row.variant, "mutation_count": row.mutation_count,
            "kept_mutations": row.kept_mutations, "removed_mutations": row.removed_mutations,
            "specific_feature_count": summary["specific_feature_count"],
            "max_activation_ratio": summary["max_activation_ratio"],
            "max_standardized_delta": summary["max_standardized_delta"],
            "max_local_delta": summary["max_local_delta"],
            "top_feature_ids": summary["top_feature_ids"],
            "top_feature_categories": summary["top_feature_categories"],
            "parent_specific_feature_count": parent_count,
            "parent_max_activation_ratio": parent_max,
            "retention_ratio": retention,
            "retains_specific_feature": summary["specific_feature_count"] > 0,
            "aa_sequence": row.aa_sequence,
        })
    reduction_frame = pd.DataFrame(reduction_rows)
    feature_frame = pd.concat(all_feature_rows, ignore_index=True) if all_feature_rows else pd.DataFrame()
    full_feature_evidence = pd.read_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_feature_evidence.csv")
    combined_feature_frame = pd.concat(
        [full_feature_evidence, feature_frame],
        ignore_index=True,
        sort=False,
    ) if not feature_frame.empty else full_feature_evidence

    key_mutation_rows = []
    for parent_id, block in reduction_frame.groupby("parent_variant_id", sort=False):
        parent = parents[parents.variant_id.astype(str).eq(parent_id)].iloc[0]
        parent_mutations = str(parent.variant).split(",")
        parent_ev = parent_evidence[parent_id]
        parent_max = float(parent_ev.activation_ratio.max()) if not parent_ev.empty else 0.0
        parent_count = len(parent_ev)
        for mutation in parent_mutations:
            affected = block[block.removed_mutations.str.split(",").map(lambda values: mutation in values)]
            if affected.empty:
                continue
            mean_retention = float(affected.retention_ratio.mean())
            min_retention = float(affected.retention_ratio.min())
            mean_feature_drop = parent_count - float(affected.specific_feature_count.mean())
            key_mutation_rows.append({
                "parent_variant_id": parent_id, "parent_variant": str(parent.variant),
                "task_id": parent.task_id, "objective_zh": parent.objective_zh,
                "mutation": mutation, "affected_reduction_count": len(affected),
                "mean_retention_ratio": mean_retention, "min_retention_ratio": min_retention,
                "mean_specific_feature_drop": mean_feature_drop,
                "key_mutation": bool(mean_retention <= 0.5 or mean_feature_drop >= 1.0),
                "key_strength": float(1.0 - mean_retention),
            })
    key_frame = pd.DataFrame(key_mutation_rows).sort_values(
        ["objective_zh", "key_strength"], ascending=[True, False]
    ).reset_index(drop=True)

    minimal_rows = []
    for parent_id, block in reduction_frame.groupby("parent_variant_id", sort=False):
        retained = block[block.retains_specific_feature]
        if retained.empty:
            retained = block
        minimal = retained.sort_values(["mutation_count", "retention_ratio"], ascending=[True, False]).head(1).iloc[0]
        parent = parents[parents.variant_id.astype(str).eq(parent_id)].iloc[0]
        minimal_rows.append({
            "parent_variant_id": parent_id, "parent_variant": str(parent.variant),
            "task_id": parent.task_id, "objective_zh": parent.objective_zh,
            "minimal_variant_id": minimal.variant_id, "minimal_variant": minimal.variant,
            "minimal_mutation_count": minimal.mutation_count,
            "removed_mutations": minimal.removed_mutations,
            "retained_specific_feature_count": minimal.specific_feature_count,
            "retention_ratio": minimal.retention_ratio,
            "max_activation_ratio": minimal.max_activation_ratio,
            "top_feature_ids": minimal.top_feature_ids,
            "top_feature_categories": minimal.top_feature_categories,
            "aa_sequence": minimal.aa_sequence,
        })
    minimal_frame = pd.DataFrame(minimal_rows)

    special_features = []
    if not combined_feature_frame.empty:
        for feature_id, block in combined_feature_frame.groupby("feature_id"):
            text = summaries[int(feature_id)]
            special_features.append({
                "feature_id": int(feature_id), "feature_category": categories[int(feature_id)],
                "semantic_type": semantic_type(text), "feature_summary": text,
                "variant_hits": block.variant_id.nunique(),
                "evidence_rows": len(block),
                "max_activation_ratio": float(block.activation_ratio.max()),
                "mean_activation_ratio": float(block.activation_ratio.mean()),
                "max_standardized_delta": float(block.standardized_delta.max()),
            })
    special_frame = pd.DataFrame(special_features).sort_values(
        ["semantic_type", "variant_hits"], ascending=[True, False]
    ).reset_index(drop=True)

    make_reduction_figure(reduction_frame, feature_frame)
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    reduction_frame.to_csv(SUPPLEMENT / "TEM1_metal_reduction_interpretability_v3.csv", index=False)
    key_frame.to_csv(SUPPLEMENT / "TEM1_metal_reduction_key_mutations.csv", index=False)
    minimal_frame.to_csv(SUPPLEMENT / "TEM1_metal_reduction_minimal_variants.csv", index=False)
    special_frame.to_csv(SUPPLEMENT / "TEM1_metal_special_sae_features_round3.csv", index=False)
    parents.head(100).to_csv(SUPPLEMENT / "TEM1_metal_engineering_variants_response_inhibition_top100.csv", index=False)
    (SUPPLEMENT / "TEM1_metal_reduction_interpretability_v3_manifest.json").write_text(
        json.dumps({
            "engineering_parents": len(parents),
            "reduction_rows": len(reduction_frame),
            "minimal_variants": len(minimal_frame),
            "key_mutation_rows": len(key_frame),
            "special_sae_features": len(special_frame),
            "criteria": "specific metal/DNA/RNA SAE features, WT-low and variant-high, local positive activation",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({
        "engineering_parents": len(parents),
        "reduction_rows": len(reduction_frame),
        "minimal_variants": len(minimal_frame),
        "key_mutation_rows": len(key_frame),
        "special_sae_features": len(special_frame),
        "output": str(SUPPLEMENT),
    })


if __name__ == "__main__":
    main()

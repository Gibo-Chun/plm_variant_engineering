"""Generate round-3 TEM1 metal candidates prioritizing specific SAE features.

Specific features are official SAE features whose annotations mention metal,
ion, cofactor, nucleotide, DNA, or RNA binding, while excluding signal-peptide,
membrane, disorder, low-complexity, secondary-structure, and cross-family labels.
The round-3 score keeps engineering value as the dominant term, then rewards
features that are absent or weak in WT and strongly activated in the variant.
"""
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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(ROOT))

from scripts.analyze_combined_sae_interpretability import FeatureData, FIGURES, SUPPLEMENT, TABLES


OUT = ROOT / "output/conditioned_training/combined_sae_interpretability_v2"
OFFSETS = {"EYFP": 6, "TEM1": 0}
MUTATION_RE = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])")
ALLOWED_CATEGORIES = {
    "Ligand-binding site", "Domain", "Catalytic function", "Interaction site", "Other", "Membrane-associated",
}
SPECIFIC_KEYWORDS = (
    "metal", "metal-binding", "ion", "zinc", "zn2", "magnesium", "mg2", "calcium", "ca2",
    "iron", "fe2", "fe-s", "nickel", "ni2", "manganese", "mn2", "copper", "cobalt", "heme",
    "cofactor", "nucleotide", "atp", "gtp", "dna", "rna", "nucleic", "phosphate",
    "diphosphate", "pyrophosphate",
)
EXCLUDED_TERMS = (
    "signal peptide", "signal-anchor", "secret",
    "disorder", "low-complexity", "low complexity", "collagen", "gpcr",
    "transcription factor", "coiled-coil", "eukaryotic", "viral", "phosphorylation",
    "repeat tract", "secondary structure", "compositional bias", "helix-capping",
)
TASK_TITLES = {
    "TEM1_Fe_activation": "Fe 响应/激活",
    "TEM1_Fe_inhibition": "Fe 抑制",
    "TEM1_Ni_activation": "Ni 响应/激活",
    "TEM1_Ni_inhibition": "Ni 抑制",
    "TEM1_Fe_single_high_Vmax": "Fe 条件高 Vmax",
    "TEM1_Ni_single_high_Vmax": "Ni 条件高 Vmax",
    "TEM1_Noion_single_high_Vmax": "Noion 条件高 Vmax",
}


def informative_feature_mask(metadata: pd.DataFrame) -> np.ndarray:
    text = (
        metadata.description.astype(str).str.lower()
        + " "
        + metadata.summary.astype(str).str.lower()
    )
    category_ok = metadata.category.isin(ALLOWED_CATEGORIES).to_numpy()
    keyword_ok = text.apply(lambda value: any(keyword in value for keyword in SPECIFIC_KEYWORDS)).to_numpy()
    excluded_ok = text.apply(lambda value: not any(term in value for term in EXCLUDED_TERMS)).to_numpy()
    return category_ok & keyword_ok & excluded_ok


def mutation_positions(variant: str, offset: int) -> list[int]:
    positions = []
    for mutation in variant.split(","):
        match = MUTATION_RE.fullmatch(mutation)
        if match is None:
            continue
        canonical = int(match.group(2)) + offset
        positions.extend(range(canonical - 2, canonical + 3))
    return sorted(set(position for position in positions if position >= 1))


def local_vector(data: FeatureData, sequence_index: int, positions: list[int], branch_code: int = 0) -> dict[int, float]:
    values: dict[int, float] = {}
    count = 0
    for position in positions:
        item = data.local.get((sequence_index, position, branch_code))
        if item is None:
            continue
        count += 1
        ids, activations = item
        for feature_id, activation in zip(ids, activations):
            values[int(feature_id)] = values.get(int(feature_id), 0.0) + float(activation)
    if count:
        return {feature_id: value / count for feature_id, value in values.items()}
    return values


def minmax(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    if valid.empty or valid.max() == valid.min():
        return pd.Series(0.5, index=series.index)
    return ((series - valid.min()) / (valid.max() - valid.min())).fillna(0.0)


def build_evidence(
    data: FeatureData,
    candidate_ids: list[str],
    informative_ids: np.ndarray,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    priorities = pd.read_csv(TABLES / "variant_engineering_interpretability_priorities.csv")
    candidates = priorities[
        priorities.family_type.eq("TEM1_metal")
        & priorities.variant_id.astype(str).isin(candidate_ids)
    ].copy()
    wt_indices = {
        protein: data.id_to_index[str(
            data.sequences[(data.sequences.protein.eq(protein)) & data.sequences.variant.eq("WT")].variant_id.iloc[0]
        )]
        for protein in ("TEM1",)
    }
    feature_rows = []
    variant_scores = []
    for row in candidates.itertuples(index=False):
        candidate_index = data.id_to_index[str(row.variant_id)]
        wt_index = wt_indices[row.protein]
        cand_vec = data.features["official"][candidate_index]
        wt_vec = data.features["official"][wt_index]
        positions = mutation_positions(str(row.variant), OFFSETS[str(row.protein)])
        cand_local = local_vector(data, candidate_index, positions, 0)
        wt_local = local_vector(data, wt_index, positions, 0)
        evidence = []
        for feature_id in informative_ids:
            threshold = float(metadata.loc[int(feature_id), "threshold"])
            candidate_activation = float(cand_vec[int(feature_id)])
            wt_activation = float(wt_vec[int(feature_id)])
            if candidate_activation < threshold or wt_activation >= threshold:
                continue
            local_candidate = cand_local.get(int(feature_id), 0.0)
            local_wt = wt_local.get(int(feature_id), 0.0)
            local_delta = local_candidate - local_wt
            if local_candidate <= 0 or local_delta <= 0:
                continue
            ratio = candidate_activation / max(wt_activation, threshold * 0.1, 1e-6)
            standardized_delta = (candidate_activation - wt_activation) / max(threshold, 1e-6)
            evidence.append({
                "feature_id": int(feature_id), "candidate_activation": candidate_activation,
                "wt_activation": wt_activation, "threshold": threshold, "activation_ratio": ratio,
                "standardized_delta": standardized_delta, "local_candidate_activation": local_candidate,
                "local_wt_activation": local_wt, "local_delta": local_delta,
            })
        if not evidence:
            continue
        evidence_frame = pd.DataFrame(evidence).sort_values("activation_ratio", ascending=False)
        feature_ids = evidence_frame.feature_id.astype(int).tolist()
        categories = metadata.loc[feature_ids, "category"].tolist()
        summaries = metadata.loc[feature_ids, "summary"].astype(str).str.replace("\n", " ", regex=False).tolist()
        top = evidence_frame.iloc[0]
        variant_scores.append({
            "task_id": row.task_id, "objective_zh": TASK_TITLES.get(row.task_id, row.task_id),
            "variant_id": row.variant_id, "variant": row.variant, "mutation_count": row.mutation_count,
            "aa_sequence": row.aa_sequence, "candidate_source_path": row.candidate_source_path,
            "engineering_value_priority": row.engineering_value_priority,
            "interpretability_priority": row.interpretability_priority,
            "predicted_primary_min": row.predicted_primary_min,
            "predicted_secondary_value": row.predicted_secondary_value,
            "experimental_WT": row.experimental_WT,
            "specific_feature_count": len(evidence),
            "max_activation_ratio": float(top.activation_ratio),
            "max_standardized_delta": float(top.standardized_delta),
            "max_local_delta": float(evidence_frame.local_delta.max()),
            "top_feature_ids": ";".join(map(str, feature_ids[:8])),
            "top_feature_categories": ";".join(categories[:8]),
            "top_feature_summaries": "; ".join(summaries[:2]),
            "top_feature_candidate_activation": ";".join(f"{value:.3f}" for value in evidence_frame.candidate_activation.head(8).tolist()),
            "top_feature_wt_activation": ";".join(f"{value:.3f}" for value in evidence_frame.wt_activation.head(8).tolist()),
            "top_feature_threshold": ";".join(f"{value:.3f}" for value in evidence_frame.threshold.head(8).tolist()),
            "top_feature_activation_ratio": ";".join(f"{value:.2f}" for value in evidence_frame.activation_ratio.head(8).tolist()),
            "top_feature_local_delta": ";".join(f"{value:.3f}" for value in evidence_frame.local_delta.head(8).tolist()),
        })
        for feature_row in evidence_frame.head(20).to_dict("records"):
            feature_rows.append({
                "task_id": row.task_id, "objective_zh": TASK_TITLES.get(row.task_id, row.task_id),
                "variant_id": row.variant_id, "variant": row.variant, "mutation_count": row.mutation_count,
                **feature_row,
                "feature_category": metadata.loc[int(feature_row["feature_id"]), "category"],
                "feature_description": metadata.loc[int(feature_row["feature_id"]), "description"],
                "feature_summary": metadata.loc[int(feature_row["feature_id"]), "summary"],
            })
    variant_frame = pd.DataFrame(variant_scores)
    if variant_frame.empty:
        return variant_frame, pd.DataFrame(feature_rows)
    variant_frame["specific_feature_score"] = minmax(np.log1p(variant_frame.specific_feature_count)) + minmax(variant_frame.max_activation_ratio)
    variant_frame["specific_feature_score"] = variant_frame.specific_feature_score / 2
    variant_frame["simplicity_score"] = 1 - (variant_frame.mutation_count - 1).clip(0, 4) / 4
    variant_frame["round3_priority"] = (
        0.65 * variant_frame.engineering_value_priority
        + 0.25 * variant_frame.specific_feature_score
        + 0.10 * variant_frame.simplicity_score
    )
    variant_frame["round3_rank_within_task"] = variant_frame.groupby("task_id").round3_priority.rank(
        ascending=False, method="first"
    ).astype(int)
    variant_frame["round3_rank_overall"] = variant_frame.round3_priority.rank(
        ascending=False, method="first"
    ).astype(int)
    return variant_frame.sort_values("round3_priority", ascending=False), pd.DataFrame(feature_rows)


def make_figure(variant_frame: pd.DataFrame, feature_frame: pd.DataFrame, metadata: pd.DataFrame) -> None:
    if variant_frame.empty:
        return
    top = variant_frame.head(24)
    top_ids = set(top.feature_id if "feature_id" in top else top.variant_id)
    selected_features = feature_frame[
        feature_frame.variant_id.isin(top.variant_id.astype(str))
    ].copy()
    if selected_features.empty:
        return
    best = selected_features.sort_values("standardized_delta", ascending=False).drop_duplicates(["variant_id", "feature_id"])
    pivot = best.pivot_table(index="variant_id", columns="feature_id", values="standardized_delta", aggfunc="max")
    if pivot.empty:
        return
    pivot = pivot.loc[:, pivot.var().sort_values(ascending=False).head(12).index]
    label_map = variant_frame.set_index("variant_id").variant.to_dict()
    labels = [str(label_map.get(variant_id, variant_id))[:28] for variant_id in pivot.index.tolist()]
    fig, ax = plt.subplots(figsize=(9.5, max(5.0, 0.24 * len(pivot))))
    sns.heatmap(pivot, cmap="magma", ax=ax, yticklabels=labels, xticklabels=True, cbar_kws={"label": "Standardized delta vs WT"})
    ax.set(xlabel="Official specific SAE feature ID", ylabel="Variant", title="Round-3 metal/nucleic-acid-specific SAE activation")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"TEM1_metal_specific_sae_round3.{suffix}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    data = FeatureData()
    informative = informative_feature_mask(data.official_metadata)
    informative_ids = np.flatnonzero(informative).astype(np.int32)
    priorities = pd.read_csv(TABLES / "variant_engineering_interpretability_priorities.csv")
    candidate_ids = priorities[
        priorities.family_type.eq("TEM1_metal") & priorities.analysis_class.eq("model_selected_candidate")
    ].variant_id.astype(str).tolist()
    variant_frame, feature_frame = build_evidence(data, candidate_ids, informative_ids, data.official_metadata)
    make_figure(variant_frame, feature_frame, data.official_metadata)
    variant_frame.to_csv(SUPPLEMENT / "TEM1_metal_specific_sae_round3_candidates.csv", index=False)
    variant_frame.head(20).to_csv(SUPPLEMENT / "TEM1_metal_specific_sae_round3_recommended.csv", index=False)
    feature_frame.to_csv(SUPPLEMENT / "TEM1_metal_specific_sae_round3_feature_evidence.csv", index=False)
    (SUPPLEMENT / "TEM1_metal_specific_sae_round3_manifest.json").write_text(
        json.dumps({
            "criteria": {
                "specific_features": list(SPECIFIC_KEYWORDS),
                "allowed_categories": sorted(ALLOWED_CATEGORIES),
                "excluded_terms": list(EXCLUDED_TERMS),
                "wt_condition": "WT activation below feature-specific threshold",
                "variant_condition": "variant activation above feature-specific threshold and positive local activation",
                "priority": "0.65 engineering + 0.25 specific SAE + 0.10 low mutation count",
            },
            "candidate_scope": f"combined SAE representative candidates, n={len(candidate_ids)}",
            "scored_candidates": len(variant_frame),
            "feature_evidence_rows": len(feature_frame),
            "informative_official_feature_count": int(informative.sum()),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({
        "informative_official_features": int(informative.sum()),
        "candidate_scope": len(candidate_ids),
        "scored_candidates": len(variant_frame),
        "feature_evidence_rows": len(feature_frame),
        "output": str(SUPPLEMENT),
    })


if __name__ == "__main__":
    main()

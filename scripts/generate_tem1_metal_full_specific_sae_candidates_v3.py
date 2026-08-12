"""Score the full TEM1 metal candidate pool with specific combined-SAE features."""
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


import hashlib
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

from scripts.generate_tem1_metal_specific_sae_candidates_v3 import (
    ALLOWED_CATEGORIES,
    EXCLUDED_TERMS,
    SPECIFIC_KEYWORDS,
    informative_feature_mask,
    mutation_positions,
)


PLM = ROOT.parent
OUT = ROOT / "output/conditioned_training/combined_sae_interpretability_full_tem1_metal_v2"
SUPPLEMENT = ROOT / "output/conditioned_training/combined_sae_interpretability_v2/supplement"
FIGURES = ROOT / "output/conditioned_training/combined_sae_interpretability_v2/figures"
METADATA_PATH = Path(
    str(HF_HUB_ROOT / "datasets--biohub--ESMC-SAE-Features/snapshots" / "c96112e96449231055d73ae6cd0f1dc61912f44b/uniref90_feature_table.parquet")
)
BY_TASK = ROOT / "output/conditioned_training/candidates/by_task"
SINGLE = BY_TASK / "single_condition"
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
    ("TEM1_Fe_activation", BY_TASK / "TEM1_Fe_activation_candidates.csv", "Fe"),
    ("TEM1_Fe_inhibition", BY_TASK / "TEM1_Fe_inhibition_candidates.csv", "Fe"),
    ("TEM1_Ni_activation", BY_TASK / "TEM1_Ni_activation_candidates.csv", "Ni"),
    ("TEM1_Ni_inhibition", BY_TASK / "TEM1_Ni_inhibition_candidates.csv", "Ni"),
    ("TEM1_Fe_single_high_Vmax", SINGLE / "TEM1_Fe_single_condition_high_Vmax.csv", "Fe"),
    ("TEM1_Ni_single_high_Vmax", SINGLE / "TEM1_Ni_single_condition_high_Vmax.csv", "Ni"),
    ("TEM1_Noion_single_high_Vmax", SINGLE / "TEM1_Noion_single_condition_high_Vmax.csv", "Noion"),
]
MUTATION_RE = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])")
OFFSET = 0


class FullFeatureData:
    def __init__(self, output_dir: Path = OUT) -> None:
        self.sequences = pd.read_csv(output_dir / "analysis_sequences.csv")
        self.membership = pd.read_csv(output_dir / "analysis_membership.csv")
        self.links = pd.read_csv(output_dir / "candidate_leave_one_out_links.csv")
        self.tasks = pd.DataFrame()
        cache = np.load(output_dir / "combined_sae_features.npz", allow_pickle=False)
        self.features = {
            "official": cache["official_pooled"].astype(np.float32),
            "residual": cache["residual_pooled"].astype(np.float32),
        }
        self.reconstruction = cache["reconstruction_metrics"].astype(np.float32)
        self.id_to_index = {str(value): index for index, value in enumerate(cache["variant_ids"].astype(str))}
        self.official_metadata = pd.read_parquet(METADATA_PATH).sort_values("feature_id").reset_index(drop=True)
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


def local_vector(data: FullFeatureData, sequence_index: int, positions: list[int], branch_code: int = 0) -> dict[int, float]:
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


def engineering_priority(frame: pd.DataFrame, task_id: str) -> pd.Series:
    for column in ("minimum_standardized_margin", "margin_vs_wt_min", "predicted_vmax_min"):
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.notna().any():
                return minmax(values)
    return pd.Series(np.arange(len(frame), 0, -1) / max(len(frame), 1), index=frame.index)


def load_candidate_metadata() -> pd.DataFrame:
    frames = []
    for task_id, path, ion in OBJECTIVE_SPECS:
        frame = pd.read_csv(path)
        frame["task_id"] = task_id
        frame["objective_zh"] = TASK_TITLES[task_id]
        frame["ion"] = ion
        frame["candidate_source_path"] = str(path)
        frame["engineering_value_priority"] = engineering_priority(frame, task_id)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_evidence(
    data: FullFeatureData,
    candidates: pd.DataFrame,
    informative_ids: np.ndarray,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    wt_index = data.id_to_index[str(
        data.sequences[data.sequences.variant.eq("WT")].variant_id.iloc[0]
    )]
    thresholds = metadata.threshold.to_numpy(dtype=np.float32)
    categories = metadata.category.to_numpy(dtype=object)
    summaries = metadata.summary.astype(str).str.replace("\n", " ", regex=False).to_numpy(dtype=object)
    feature_rows = []
    variant_rows = []
    for row in candidates.itertuples(index=False):
        candidate_index = data.id_to_index[str(row.variant_id)]
        cand_vec = data.features["official"][candidate_index]
        wt_vec = data.features["official"][wt_index]
        positions = mutation_positions(str(row.variant), OFFSET)
        cand_local = local_vector(data, candidate_index, positions, 0)
        wt_local = local_vector(data, wt_index, positions, 0)
        evidence = []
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
            evidence.append({
                "feature_id": int(feature_id), "candidate_activation": candidate_activation,
                "wt_activation": wt_activation, "threshold": threshold,
                "activation_ratio": candidate_activation / max(wt_activation, threshold * 0.1, 1e-6),
                "standardized_delta": (candidate_activation - wt_activation) / max(threshold, 1e-6),
                "local_candidate_activation": local_candidate,
                "local_wt_activation": local_wt, "local_delta": local_delta,
            })
        if not evidence:
            continue
        evidence_frame = pd.DataFrame(evidence).sort_values("activation_ratio", ascending=False)
        feature_ids = evidence_frame.feature_id.astype(int).tolist()
        top = evidence_frame.iloc[0]
        variant_rows.append({
            "task_id": row.task_id, "objective_zh": row.objective_zh,
            "variant_id": row.variant_id, "variant": row.variant, "mutation_count": row.mutation_count,
            "aa_sequence": row.aa_sequence, "candidate_source_path": row.candidate_source_path,
            "engineering_value_priority": row.engineering_value_priority,
            "predicted_primary_min": getattr(row, "predicted_vmax_min", np.nan),
            "predicted_secondary_value": getattr(row, "predicted_noion_vmax_max", np.nan),
            "experimental_WT": getattr(row, "experimental_WT", np.nan),
            "specific_feature_count": len(evidence),
            "max_activation_ratio": float(top.activation_ratio),
            "max_standardized_delta": float(top.standardized_delta),
            "max_local_delta": float(evidence_frame.local_delta.max()),
            "top_feature_ids": ";".join(map(str, feature_ids[:8])),
            "top_feature_categories": ";".join(categories[feature_ids[:8]].tolist()),
            "top_feature_summaries": "; ".join(summaries[feature_ids[:2]].tolist()),
            "top_feature_candidate_activation": ";".join(f"{value:.3f}" for value in evidence_frame.candidate_activation.head(8).tolist()),
            "top_feature_wt_activation": ";".join(f"{value:.3f}" for value in evidence_frame.wt_activation.head(8).tolist()),
            "top_feature_threshold": ";".join(f"{value:.3f}" for value in evidence_frame.threshold.head(8).tolist()),
            "top_feature_activation_ratio": ";".join(f"{value:.2f}" for value in evidence_frame.activation_ratio.head(8).tolist()),
            "top_feature_local_delta": ";".join(f"{value:.3f}" for value in evidence_frame.local_delta.head(8).tolist()),
        })
        for feature_row in evidence_frame.head(20).to_dict("records"):
            feature_rows.append({
                "task_id": row.task_id, "objective_zh": row.objective_zh,
                "variant_id": row.variant_id, "variant": row.variant, "mutation_count": row.mutation_count,
                **feature_row,
                "feature_category": categories[int(feature_row["feature_id"])],
                "feature_description": metadata.loc[int(feature_row["feature_id"]), "description"],
                "feature_summary": summaries[int(feature_row["feature_id"])],
            })
    variant_frame = pd.DataFrame(variant_rows)
    if variant_frame.empty:
        return variant_frame, pd.DataFrame(feature_rows)
    variant_frame["specific_feature_score"] = (
        minmax(np.log1p(variant_frame.specific_feature_count)) + minmax(variant_frame.max_activation_ratio)
    ) / 2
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


def make_figure(variant_frame: pd.DataFrame, feature_frame: pd.DataFrame) -> None:
    if variant_frame.empty or feature_frame.empty:
        return
    top = variant_frame.head(24)
    selected = feature_frame[feature_frame.variant_id.isin(top.variant_id.astype(str))].copy()
    if selected.empty:
        return
    best = selected.sort_values("standardized_delta", ascending=False).drop_duplicates(["variant_id", "feature_id"])
    pivot = best.pivot_table(index="variant_id", columns="feature_id", values="standardized_delta", aggfunc="max")
    pivot = pivot.loc[:, pivot.var().sort_values(ascending=False).head(12).index]
    label_map = variant_frame.set_index("variant_id").variant.to_dict()
    labels = [str(label_map.get(variant_id, variant_id))[:28] for variant_id in pivot.index.tolist()]
    fig, ax = plt.subplots(figsize=(9.5, max(5.0, 0.24 * len(pivot))))
    sns.heatmap(pivot, cmap="magma", ax=ax, yticklabels=labels, xticklabels=True, cbar_kws={"label": "Standardized delta vs WT"})
    ax.set(xlabel="Official specific SAE feature ID", ylabel="Variant", title="Full-pool round-3 metal/nucleic-acid-specific SAE activation")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"TEM1_metal_full_specific_sae_round3.{suffix}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    data = FullFeatureData()
    metadata = data.official_metadata
    informative = informative_feature_mask(metadata)
    informative_ids = np.flatnonzero(informative).astype(np.int32)
    candidates = load_candidate_metadata()
    candidates["variant_id"] = candidates.variant_id.astype(str)
    candidates["aa_sequence"] = candidates.aa_sequence.astype(str)
    candidates["candidate_source_path"] = candidates.get("candidate_source_path", "").astype(str)
    candidates = candidates[pd.to_numeric(candidates.mutation_count, errors="coerce").between(1, 5)].copy()
    candidates = candidates[candidates.variant_id.isin(data.id_to_index)].copy()
    variant_frame, feature_frame = build_evidence(data, candidates, informative_ids, metadata)
    make_figure(variant_frame, feature_frame)
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    variant_frame.to_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_candidates.csv", index=False)
    variant_frame.head(100).to_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_recommended_top100.csv", index=False)
    variant_frame.head(20).to_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_recommended_top20.csv", index=False)
    feature_frame.to_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_feature_evidence.csv", index=False)
    (SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_manifest.json").write_text(
        json.dumps({
            "full_pool_unique_sequences": int(data.sequences.variant.ne("WT").sum()),
            "candidate_task_rows": len(candidates),
            "informative_official_features": int(informative.sum()),
            "scored_candidates": len(variant_frame),
            "feature_evidence_rows": len(feature_frame),
            "criteria": {
                "specific_features": list(SPECIFIC_KEYWORDS),
                "allowed_categories": sorted(ALLOWED_CATEGORIES),
                "excluded_terms": list(EXCLUDED_TERMS),
                "wt_condition": "WT below feature threshold",
                "variant_condition": "variant above feature threshold and positive local delta",
                "priority": "0.65 engineering + 0.25 specific SAE + 0.10 simplicity",
            },
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({
        "full_pool_unique_sequences": int(data.sequences.variant.ne("WT").sum()),
        "scored_candidates": len(variant_frame),
        "feature_evidence_rows": len(feature_frame),
        "top20": len(variant_frame.head(20)),
        "top100": len(variant_frame.head(100)),
    })


if __name__ == "__main__":
    main()

"""Generate comprehensive multipoint all-ion high Vmax and response/inhibition classes."""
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
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
SUPPLEMENT = ROOT / "output/conditioned_training/combined_sae_interpretability_v2/supplement"
CONSOLIDATED = ROOT / "output/conditioned_training/handoff/variant_catalog_20260729/consolidated/all_tasks_unfiltered_selected_with_predictions.csv.gz"
INACTIVE = {
    "Fe": 0.757695,
    "Ni": 0.515714,
    "Noion": 0.124377,
}
MODELS = ("saprot_650m", "esmc_600m")
IONS = ("Fe", "Ni", "Noion")


def load_data() -> pd.DataFrame:
    frame = pd.read_csv(CONSOLIDATED, compression="gzip", low_memory=False)
    frame = frame[
        frame["handoff_biological_signal_peptide_mutation_count"].fillna(0).eq(0)
        & frame["handoff_operational_nterm_mutation_count"].fillna(0).eq(0)
    ].copy()
    frame["mutation_count"] = pd.to_numeric(frame.mutation_count, errors="coerce")
    for ion in IONS:
        frame[f"{ion}_pred_mean"] = frame[[f"predicted_{ion}_log10Vmax_{model}" for model in MODELS]].astype(float).mean(axis=1)
        frame[f"{ion}_pred_min"] = frame[[f"predicted_{ion}_log10Vmax_{model}" for model in MODELS]].astype(float).min(axis=1)
        frame[f"{ion}_pred_max"] = frame[[f"predicted_{ion}_log10Vmax_{model}" for model in MODELS]].astype(float).max(axis=1)
        frame[f"{ion}_WT_pred_mean"] = frame[[f"predicted_WT_{ion}_log10Vmax_{model}" for model in MODELS]].astype(float).mean(axis=1)
        frame[f"{ion}_WT_pred_min"] = frame[[f"predicted_WT_{ion}_log10Vmax_{model}" for model in MODELS]].astype(float).min(axis=1)
    return frame


def all_ion_multipoint(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = frame[frame.mutation_count.between(2, 6)].copy()
    ok = pd.Series(True, index=data.index)
    for ion in IONS:
        for model in MODELS:
            ok &= pd.to_numeric(data[f"predicted_{ion}_log10Vmax_{model}"], errors="coerce").gt(
                pd.to_numeric(data[f"predicted_WT_{ion}_log10Vmax_{model}"], errors="coerce")
            )
    data = data[ok].copy()
    margins = []
    for ion in IONS:
        for model in MODELS:
            margins.append(
                pd.to_numeric(data[f"predicted_{ion}_log10Vmax_{model}"], errors="coerce")
                - pd.to_numeric(data[f"predicted_WT_{ion}_log10Vmax_{model}"], errors="coerce")
            )
    data["conservative_min_margin"] = pd.concat(margins, axis=1).min(axis=1)
    columns = [
        "handoff_variant_id", "mutation", "mutation_count", "handoff_candidate_full_sequence",
        "conservative_min_margin",
    ] + [f"{ion}_pred_min" for ion in IONS] + [f"{ion}_pred_mean" for ion in IONS] + [f"{ion}_pred_max" for ion in IONS]
    result = data[columns].sort_values("conservative_min_margin", ascending=False).reset_index(drop=True)
    return result, result.head(100)


def state_label(value: float, wt: float, inactive: float) -> str:
    if abs(value - inactive) <= 0.20:
        return "near_inactive"
    if abs(value - wt) <= 0.20:
        return "near_WT"
    if value > wt + 0.10:
        return "high"
    if value < wt - 0.10:
        return "low"
    return "intermediate"


def classify_response(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in frame.itertuples(index=False):
        noion_wt = row.Noion_WT_pred_mean
        for ion in ("Fe", "Ni"):
            ion_pred = getattr(row, f"{ion}_pred_mean")
            ion_wt = getattr(row, f"{ion}_WT_pred_mean")
            noion_state = state_label(row.Noion_pred_mean, noion_wt, INACTIVE["Noion"])
            ion_state = state_label(ion_pred, ion_wt, INACTIVE[ion])
            if noion_state == "near_WT" and ion_state == "high":
                cls = f"{ion}_response_noion_WT_to_ion_high"
            elif noion_state == "near_inactive" and ion_state == "near_WT":
                cls = f"{ion}_response_noion_inactive_to_ion_WT"
            elif noion_state == "near_inactive" and ion_state == "high":
                cls = f"{ion}_response_noion_inactive_to_ion_high"
            elif noion_state in ("near_inactive", "low") and ion_state == "high":
                cls = f"{ion}_response_noion_low_or_inactive_to_ion_high"
            elif noion_state == "high" and ion_state in ("near_inactive", "low"):
                cls = f"{ion}_inhibition_noion_high_to_ion_low_or_inactive"
            elif noion_state == "near_WT" and ion_state in ("near_inactive", "low"):
                cls = f"{ion}_inhibition_noion_WT_to_ion_low_or_inactive"
            elif noion_state == "high" and ion_state == "near_WT":
                cls = f"{ion}_inhibition_noion_high_to_ion_WT"
            else:
                continue
            rows.append({
                "handoff_variant_id": row.handoff_variant_id, "variant": row.mutation,
                "mutation_count": row.mutation_count, "sequence": row.handoff_candidate_full_sequence,
                "ion": ion, "classification": cls,
                "noion_pred_mean": row.Noion_pred_mean, "noion_wt_pred_mean": noion_wt,
                "noion_inactive_threshold": INACTIVE["Noion"], "noion_state": noion_state,
                "ion_pred_mean": ion_pred, "ion_wt_pred_mean": ion_wt,
                "ion_inactive_threshold": INACTIVE[ion], "ion_state": ion_state,
            })
    return pd.DataFrame(rows)


def main() -> None:
    frame = load_data()
    multipoint, multipoint_top100 = all_ion_multipoint(frame)
    classified = classify_response(frame)
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    multipoint.to_csv(SUPPLEMENT / "TEM1_metal_all_ion_high_vmax_multipoint.csv", index=False)
    multipoint_top100.to_csv(SUPPLEMENT / "TEM1_metal_all_ion_high_vmax_multipoint_top100.csv", index=False)
    classified.to_csv(SUPPLEMENT / "TEM1_metal_response_inhibition_classified_v4.csv", index=False)
    possible = []
    for ion in ("Fe", "Ni"):
        for label in (
            f"{ion}_response_noion_WT_to_ion_high",
            f"{ion}_response_noion_inactive_to_ion_WT",
            f"{ion}_response_noion_inactive_to_ion_high",
            f"{ion}_response_noion_low_or_inactive_to_ion_high",
            f"{ion}_inhibition_noion_high_to_ion_low_or_inactive",
            f"{ion}_inhibition_noion_WT_to_ion_low_or_inactive",
            f"{ion}_inhibition_noion_high_to_ion_WT",
        ):
            possible.append({"ion": ion, "classification": label})
    counts = classified.groupby(["ion", "classification"]).size().reset_index(name="variant_count")
    counts = pd.DataFrame(possible).merge(counts, on=["ion", "classification"], how="left").fillna({"variant_count": 0})
    counts["variant_count"] = counts.variant_count.astype(int)
    counts.to_csv(SUPPLEMENT / "TEM1_metal_response_inhibition_class_counts_v4.csv", index=False)
    (SUPPLEMENT / "TEM1_metal_all_ion_classification_v4_manifest.json").write_text(
        json.dumps({
            "signal_peptide_filter": "handoff biological signal peptide and operational N-term mutation counts equal 0",
            "all_ion_multipoint_count": len(multipoint),
            "all_ion_multipoint_mutation_count_range": [2, 6],
            "classification_rows": len(classified),
            "classification_counts": counts.to_dict("records"),
            "inactive_thresholds": INACTIVE,
            "classification_thresholds": {
                "near_WT_tolerance": 0.20,
                "high_above_WT": 0.10,
                "low_below_WT": 0.10,
                "near_inactive_tolerance": 0.20,
            },
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({
        "all_ion_multipoint_count": len(multipoint),
        "multipoint_by_count": multipoint.mutation_count.value_counts().sort_index().to_dict(),
        "classification_rows": len(classified),
        "classification_counts": counts.to_dict("records"),
    })


if __name__ == "__main__":
    main()

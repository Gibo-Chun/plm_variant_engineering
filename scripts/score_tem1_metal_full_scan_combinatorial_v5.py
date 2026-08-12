"""Score full-scan combinatorial TEM1 metal candidates with SaProt/ESMC heads."""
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
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(ROOT / "scripts"))
from generate_top2_steering_candidates import HeadBank, model_cache


OUT = ROOT / "output/conditioned_training/steering"
SUPPLEMENT = ROOT / "output/conditioned_training/combined_sae_interpretability_v2/supplement"
STAGE = os.environ.get("FULL_SCAN_STAGE", "tem1_metal_full_scan_combinatorial_v5")
TASKS = [
    "TEM1_metal_Noion_log10Vmax_median",
    "TEM1_metal_Fe_log10Vmax_median",
    "TEM1_metal_Ni_log10Vmax_median",
]
INACTIVE = {"Noion": 0.124377, "Fe": 0.757695, "Ni": 0.515714}


def predict_stage(bank: HeadBank, unique: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task in TASKS:
        for model in bank.decisions[bank.decisions.task.eq(task)].model.tolist():
            fitted = bank.fit(task, model)
            cache = np.load(model_cache(model, "TEM1", STAGE, candidate=True), allow_pickle=True)
            features = cache["embeddings"]
            lookup = {value: index for index, value in enumerate(cache["genotypes"].tolist())}
            available = unique[unique.variant_id.isin(lookup)].copy()
            x = features[[lookup[value] for value in available.variant_id]]
            predictions = fitted["head"].predict(x)
            wt_mask = available.is_wt.to_numpy()
            wt_prediction = float(predictions[wt_mask][0])
            block = available.loc[~available.is_wt, ["variant_id"]].copy()
            block["task"] = task
            block["model"] = model
            block["prediction"] = predictions[~wt_mask]
            block["wt_prediction"] = wt_prediction
            block["margin_vs_wt"] = block.prediction - wt_prediction
            rows.append(block)
    return pd.concat(rows, ignore_index=True)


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


def main() -> None:
    bank = HeadBank()
    unique = pd.read_csv(OUT / f"{STAGE}_unique_variants.csv.gz", compression="gzip")
    variants = pd.read_csv(OUT / f"{STAGE}_variants.csv.gz", compression="gzip")
    pred = predict_stage(bank, unique)
    pred["ion"] = pred.task.str.replace("TEM1_metal_", "", regex=False).str.replace("_log10Vmax_median", "", regex=False)
    pivoted = pred.groupby(["variant_id", "ion"]).agg(
        pred_mean=("prediction", "mean"),
        pred_min=("prediction", "min"),
        pred_max=("prediction", "max"),
        wt_mean=("wt_prediction", "mean"),
        margin_mean=("margin_vs_wt", "mean"),
        margin_min=("margin_vs_wt", "min"),
    ).reset_index().pivot_table(index="variant_id", columns="ion", values=["pred_mean", "pred_min", "pred_max", "wt_mean", "margin_mean", "margin_min"])
    pivoted.columns = [f"{col[1]}_{col[0]}" for col in pivoted.columns]
    scored = variants.merge(pivoted.reset_index(), on="variant_id", how="inner")
    scored["mutation_count"] = pd.to_numeric(scored.mutation_count, errors="coerce")
    scored = scored[scored.mutation_count.between(2, 6)].copy()

    all_ion_ok = pd.Series(True, index=scored.index)
    for ion in ("Fe", "Ni", "Noion"):
        all_ion_ok &= scored[f"{ion}_margin_min"].gt(0)
    all_ion = scored[all_ion_ok].copy()
    all_ion["conservative_min_margin"] = all_ion[[f"{ion}_margin_min" for ion in ("Fe", "Ni", "Noion")]].min(axis=1)
    all_ion = all_ion.sort_values("conservative_min_margin", ascending=False).reset_index(drop=True)

    rows = []
    for row in scored.itertuples(index=False):
        noion_state = state_label(row.Noion_pred_mean, row.Noion_wt_mean, INACTIVE["Noion"])
        for ion in ("Fe", "Ni"):
            ion_state = state_label(getattr(row, f"{ion}_pred_mean"), getattr(row, f"{ion}_wt_mean"), INACTIVE[ion])
            if noion_state == "near_WT" and ion_state == "high":
                cls = f"{ion}_response_noion_WT_to_ion_high"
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
                "variant_id": row.variant_id, "variant": row.variant, "mutation_count": row.mutation_count,
                "ion": ion, "classification": cls,
                "noion_pred_mean": row.Noion_pred_mean, "noion_wt_mean": row.Noion_wt_mean,
                "noion_state": noion_state,
                "ion_pred_mean": getattr(row, f"{ion}_pred_mean"),
                "ion_wt_mean": getattr(row, f"{ion}_wt_mean"),
                "ion_state": ion_state,
                "ion_margin_min": getattr(row, f"{ion}_margin_min"),
            })
    response_inhibition = pd.DataFrame(rows)

    rescue_mask = (
        scored.Noion_pred_mean.le(INACTIVE["Noion"] + 0.50)
        & (
            (scored.Fe_pred_mean.sub(scored.Fe_wt_mean).abs().le(0.50) & scored.Fe_margin_min.ge(-0.50))
            | (scored.Ni_pred_mean.sub(scored.Ni_wt_mean).abs().le(0.50) & scored.Ni_margin_min.ge(-0.50))
        )
    )
    rescue = scored[rescue_mask].copy()
    rescue["target_ion"] = rescue.apply(
        lambda row: "+".join([
            ion for ion, col in (("Fe", "Fe_margin_min"), ("Ni", "Ni_margin_min"))
            if abs(getattr(row, f"{ion}_pred_mean") - getattr(row, f"{ion}_wt_mean")) <= 0.50 and getattr(row, col) >= -0.50
        ]),
        axis=1,
    )

    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    all_ion.to_csv(SUPPLEMENT / f"{STAGE}_all_ion_high_vmax.csv", index=False)
    all_ion.head(100).to_csv(SUPPLEMENT / f"{STAGE}_all_ion_high_vmax_top100.csv", index=False)
    response_inhibition.to_csv(SUPPLEMENT / f"{STAGE}_response_inhibition.csv", index=False)
    rescue.to_csv(SUPPLEMENT / f"{STAGE}_noion_inactive_rescue.csv", index=False)
    rescue.head(100).to_csv(SUPPLEMENT / f"{STAGE}_noion_inactive_rescue_top100.csv", index=False)
    pred.to_csv(SUPPLEMENT / f"{STAGE}_predictions.csv.gz", index=False, compression="gzip")
    (SUPPLEMENT / f"{STAGE}_manifest.json").write_text(
        json.dumps({
            "scored_candidates": len(scored),
            "all_ion_high_vmax": len(all_ion),
            "all_ion_by_count": all_ion.mutation_count.value_counts().sort_index().to_dict(),
            "response_inhibition_rows": len(response_inhibition),
            "noion_inactive_rescue": len(rescue),
            "rescue_by_count": rescue.mutation_count.value_counts().sort_index().to_dict(),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({
        "scored_candidates": len(scored),
        "all_ion_high_vmax": len(all_ion),
        "all_ion_by_count": all_ion.mutation_count.value_counts().sort_index().to_dict(),
        "response_inhibition_rows": len(response_inhibition),
        "noion_inactive_rescue": len(rescue),
    })


if __name__ == "__main__":
    main()

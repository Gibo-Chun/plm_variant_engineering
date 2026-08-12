"""Score and filter the Noion-inactive / Fe-Ni-rescue candidate stage."""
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
STAGE = os.environ.get("RESCUE_STAGE", "metal_noion_inactive_rescue")
INACTIVE = {"Noion": 0.124377, "Fe": 0.757695, "Ni": 0.515714}


def main() -> None:
    bank = HeadBank()
    variants = pd.read_csv(OUT / f"{STAGE}_variants.csv.gz", compression="gzip")
    unique = pd.read_csv(OUT / f"{STAGE}_unique_variants.csv.gz", compression="gzip")
    prediction_rows = []
    tasks = [
        "TEM1_metal_Noion_log10Vmax_median",
        "TEM1_metal_Fe_log10Vmax_median",
        "TEM1_metal_Ni_log10Vmax_median",
    ]
    for task in tasks:
        for model in bank.decisions[bank.decisions.task.eq(task)].model.tolist():
            fitted = bank.fit(task, model)
            cache = np.load(model_cache(model, "TEM1", STAGE, candidate=True), allow_pickle=True)
            features = cache["embeddings"]
            lookup = {value: index for index, value in enumerate(cache["genotypes"].tolist())}
            available = unique[unique.variant_id.isin(lookup)].copy()
            x = features[[lookup[value] for value in available.variant_id]]
            predictions = fitted["head"].predict(x)
            wt_mask = available.is_wt.to_numpy()
            if wt_mask.sum() != 1:
                raise RuntimeError(f"Expected one WT for {task}/{model}")
            wt_prediction = float(predictions[wt_mask][0])
            block = available.loc[~available.is_wt, ["variant_id"]].copy()
            block["task"] = task
            block["model"] = model
            block["prediction"] = predictions[~wt_mask]
            block["wt_prediction"] = wt_prediction
            block["margin_vs_wt"] = block.prediction - wt_prediction
            prediction_rows.append(block)
    pred = pd.concat(prediction_rows, ignore_index=True)
    pred["ion"] = pred.task.str.replace("TEM1_metal_", "", regex=False).str.replace("_log10Vmax_median", "", regex=False)
    pivoted = pred.groupby(["variant_id", "ion"]).agg(
        pred_mean=("prediction", "mean"),
        pred_min=("prediction", "min"),
        pred_max=("prediction", "max"),
        wt_mean=("wt_prediction", "mean"),
        wt_min=("wt_prediction", "min"),
        margin_mean=("margin_vs_wt", "mean"),
        margin_min=("margin_vs_wt", "min"),
    ).reset_index().pivot_table(index="variant_id", columns="ion", values=["pred_mean", "pred_min", "pred_max", "wt_mean", "margin_mean", "margin_min"])
    pivoted.columns = [f"{col[1]}_{col[0]}" for col in pivoted.columns]
    scored = variants.merge(pivoted.reset_index(), on="variant_id", how="inner")
    scored["mutation_count"] = pd.to_numeric(scored.mutation_count, errors="coerce")
    scored = scored[scored.mutation_count.between(2, 6)].copy()

    noion_inactive_tol = float(os.environ.get("NOION_TOLERANCE", "0.35"))
    ion_wt_tol = float(os.environ.get("ION_WT_TOLERANCE", "0.30"))
    require_min_margin = os.environ.get("REQUIRE_MIN_MARGIN", "1") != "0"
    noion_mask = scored.Noion_pred_mean.le(INACTIVE["Noion"] + noion_inactive_tol)
    fe_near_wt = (
        scored.Fe_pred_mean.sub(scored.Fe_wt_mean).abs().le(ion_wt_tol)
        & ((not require_min_margin) | scored.Fe_margin_min.ge(-ion_wt_tol))
        & scored.Fe_pred_mean.ge(INACTIVE["Fe"] + 0.30)
    )
    ni_near_wt = (
        scored.Ni_pred_mean.sub(scored.Ni_wt_mean).abs().le(ion_wt_tol)
        & ((not require_min_margin) | scored.Ni_margin_min.ge(-ion_wt_tol))
        & scored.Ni_pred_mean.ge(INACTIVE["Ni"] + 0.30)
    )
    rows = []
    for row in scored[noion_mask & (fe_near_wt | ni_near_wt)].itertuples(index=True):
        categories = []
        if fe_near_wt.loc[row.Index]:
            categories.append("Fe")
        if ni_near_wt.loc[row.Index]:
            categories.append("Ni")
        rows.append({
            "variant_id": row.variant_id, "variant": row.variant, "mutation_count": row.mutation_count,
            "sequence": row.aa_sequence,
            "target_ion": "+".join(categories),
            "Noion_pred_mean": row.Noion_pred_mean, "Noion_wt_mean": row.Noion_wt_mean,
            "Noion_inactive_threshold": INACTIVE["Noion"],
            "Fe_pred_mean": row.Fe_pred_mean, "Fe_wt_mean": row.Fe_wt_mean,
            "Fe_margin_mean": row.Fe_margin_mean, "Fe_margin_min": row.Fe_margin_min,
            "Ni_pred_mean": row.Ni_pred_mean, "Ni_wt_mean": row.Ni_wt_mean,
            "Ni_margin_mean": row.Ni_margin_mean, "Ni_margin_min": row.Ni_margin_min,
            "conservative_ion_margin_min": min(
                row.Fe_margin_min if "Fe" in categories else 1e9,
                row.Ni_margin_min if "Ni" in categories else 1e9,
            ),
            "objective": "TEM1_metal_Noion_inactive_to_ion_WT_rescue",
            "generation_method": "combinatorial_noion_inactive_ion_rescue_steering",
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["rescue_rank"] = result.conservative_ion_margin_min.rank(ascending=False, method="first").astype(int)
        result = result.sort_values("rescue_rank")
    SUPPLEMENT.mkdir(parents=True, exist_ok=True)
    suffix = "_fe" if STAGE.endswith("_fe") else "_ni"
    result.to_csv(SUPPLEMENT / f"TEM1_metal_noion_inactive_to_ion_WT_rescue_v4{suffix}.csv", index=False)
    result.head(100).to_csv(SUPPLEMENT / f"TEM1_metal_noion_inactive_to_ion_WT_rescue_v4{suffix}_top100.csv", index=False)
    (SUPPLEMENT / "TEM1_metal_noion_inactive_rescue_manifest.json").write_text(
        json.dumps({
            "generated_candidates": len(scored),
            "passing_candidates": len(result),
            "noion_inactive_tolerance": noion_inactive_tol,
            "ion_wt_tolerance": ion_wt_tol,
            "targets": ["Fe", "Ni"],
            "mutation_count_range": [2, 6],
            "by_count": result.mutation_count.value_counts().sort_index().to_dict(),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({
        "generated_candidates": len(scored),
        "passing_candidates": len(result),
        "by_count": result.mutation_count.value_counts().sort_index().to_dict() if not result.empty else {},
        "targets": result.target_ion.value_counts().to_dict() if not result.empty else {},
    })


if __name__ == "__main__":
    main()

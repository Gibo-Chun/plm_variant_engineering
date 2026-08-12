"""Enrich final steered candidates with task-level top2 predictions and baselines."""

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

import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
OUT = BASE / "steering"


def prediction_summary(predictions):
    return predictions.groupby(["variant_id", "task"]).agg(
        predicted_min=("prediction", "min"),
        predicted_max=("prediction", "max"),
        predicted_mean=("prediction", "mean"),
        predicted_wt_min=("wt_prediction", "min"),
        predicted_wt_max=("wt_prediction", "max"),
        margin_min=("margin_vs_wt", "min"),
        margin_max=("margin_vs_wt", "max"),
    ).to_dict("index")


def values(lookup, variant_id, task):
    return lookup[(variant_id, task)]


def main():
    selected = pd.read_csv(OUT / "top2_steered_candidates_final.csv")
    selected_ids = set(selected.variant_id)
    prediction_frames = []
    for stage in ("multipoint", "metal_round2", "ni_round3", "calibrated"):
        path = OUT / f"{stage}_top2_predictions.csv.gz"
        frame = pd.read_csv(path)
        frame = frame[frame.variant_id.isin(selected_ids)].copy()
        frame["generation_stage"] = stage
        prediction_frames.append(frame)
    predictions = pd.concat(prediction_frames, ignore_index=True).drop_duplicates(
        ["variant_id", "task", "model"], keep="last"
    )
    predictions.to_csv(
        OUT / "top2_steered_candidate_predictions_final.csv.gz", index=False, compression="gzip"
    )
    lookup = prediction_summary(predictions)

    temperature_source = pd.read_csv(
        "/home/admin1/github/PLM/test_data/temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv"
    )
    temp_wt = temperature_source.groupby("Temperature")[["Vmax_WT", "Km_WT"]].median()
    temp_inactive = temperature_source[temperature_source.Sample.eq("Inactive")].groupby("Temperature")[
        ["log10Vmax_median", "log10Km_median"]
    ].median()
    metal_source = pd.read_csv(
        "/home/admin1/github/PLM/test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv"
    )
    metal_wt = metal_source.groupby("Ion")[["Vmax_WT", "Km_WT"]].median()
    metal_inactive = metal_source[metal_source.Sample.eq("Inactive")].groupby("Ion")[
        ["log10Vmax_median", "log10Km_median"]
    ].median()
    eyfp_source = pd.read_csv(
        "/home/admin1/github/PLM/test_data/conditioned_plm_benchmarks_v1/EYFP_temperature_fitness_long.csv"
    )
    eyfp_wt_tm = float(eyfp_source.loc[eyfp_source.genotype.eq("wild-type"), "adj_melting_temperature"].median())

    extra_rows = []
    for record in selected.itertuples(index=False):
        objective = record.objective
        row = {
            "experimental_wt_fitness": np.nan,
            "experimental_inactive_fitness": np.nan,
            "experimental_wt_tm": np.nan,
            "predicted_fitness_min": np.nan,
            "fitness_margin_min": np.nan,
            "predicted_tm_min": np.nan,
            "tm_margin_min": np.nan,
            "temperature_C": np.nan,
            "experimental_wt_vmax": np.nan,
            "experimental_inactive_vmax": np.nan,
            "experimental_wt_km": np.nan,
            "experimental_inactive_km": np.nan,
            "predicted_vmax_min": np.nan,
            "vmax_margin_min": np.nan,
            "predicted_km_max": np.nan,
            "low_km_margin_min": np.nan,
            "ion": "",
            "experimental_ion_wt_vmax": np.nan,
            "experimental_ion_inactive_vmax": np.nan,
            "experimental_noion_wt_vmax": np.nan,
            "experimental_noion_inactive_vmax": np.nan,
            "predicted_ion_vmax_min": np.nan,
            "predicted_ion_vmax_max": np.nan,
            "ion_gain_vs_wt_min": np.nan,
            "ion_drop_from_wt_min": np.nan,
            "predicted_noion_vmax_min": np.nan,
            "predicted_noion_vmax_max": np.nan,
            "noion_gain_vs_wt_min": np.nan,
            "noion_drop_from_wt_min": np.nan,
        }
        if objective == "EYFP_45C_high_fitness_high_Tm":
            fitness = values(lookup, record.variant_id, "EYFP_temp_45_fitness")
            tm = values(lookup, record.variant_id, "EYFP_45C_adj_melting_temperature")
            row.update({
                "experimental_wt_fitness": 0.0,
                "experimental_inactive_fitness": -2.0,
                "experimental_wt_tm": eyfp_wt_tm,
                "predicted_fitness_min": fitness["predicted_min"],
                "fitness_margin_min": fitness["margin_min"],
                "predicted_tm_min": tm["predicted_min"],
                "tm_margin_min": tm["margin_min"],
            })
        elif match := re.fullmatch(r"TEM1_(\d+)C_high_Vmax_low_Km", objective):
            temperature = int(match.group(1))
            vmax = values(lookup, record.variant_id, f"TEM1_temp_{temperature}_log10Vmax_median")
            km = values(lookup, record.variant_id, f"TEM1_temp_{temperature}_log10Km_median")
            row.update({
                "temperature_C": temperature,
                "experimental_wt_vmax": temp_wt.loc[temperature, "Vmax_WT"],
                "experimental_inactive_vmax": temp_inactive.loc[temperature, "log10Vmax_median"],
                "experimental_wt_km": temp_wt.loc[temperature, "Km_WT"],
                "experimental_inactive_km": temp_inactive.loc[temperature, "log10Km_median"],
                "predicted_vmax_min": vmax["predicted_min"],
                "vmax_margin_min": vmax["margin_min"],
                "predicted_km_max": km["predicted_max"],
                "low_km_margin_min": -km["margin_max"],
            })
        elif objective == "TEM1_all_temperature_high_Vmax":
            margins = []
            predictions_min = []
            for temperature in (20, 25, 30, 35, 40, 42):
                value = values(lookup, record.variant_id, f"TEM1_temp_{temperature}_log10Vmax_median")
                margins.append(value["margin_min"]); predictions_min.append(value["predicted_min"])
            row.update({"predicted_vmax_min": min(predictions_min), "vmax_margin_min": min(margins)})
        elif objective.startswith(("TEM1_Fe_", "TEM1_Ni_")):
            ion = objective.split("_")[1]
            ion_value = values(lookup, record.variant_id, f"TEM1_metal_{ion}_log10Vmax_median")
            noion_value = values(lookup, record.variant_id, "TEM1_metal_Noion_log10Vmax_median")
            row.update({
                "ion": ion,
                "experimental_ion_wt_vmax": metal_wt.loc[ion, "Vmax_WT"],
                "experimental_ion_inactive_vmax": metal_inactive.loc[ion, "log10Vmax_median"],
                "experimental_noion_wt_vmax": metal_wt.loc["Noion", "Vmax_WT"],
                "experimental_noion_inactive_vmax": metal_inactive.loc["Noion", "log10Vmax_median"],
                "predicted_ion_vmax_min": ion_value["predicted_min"],
                "predicted_ion_vmax_max": ion_value["predicted_max"],
                "ion_gain_vs_wt_min": ion_value["margin_min"],
                "ion_drop_from_wt_min": -ion_value["margin_max"],
                "predicted_noion_vmax_min": noion_value["predicted_min"],
                "predicted_noion_vmax_max": noion_value["predicted_max"],
                "noion_gain_vs_wt_min": noion_value["margin_min"],
                "noion_drop_from_wt_min": -noion_value["margin_max"],
            })
        extra_rows.append(row)
    enriched = pd.concat([selected.reset_index(drop=True), pd.DataFrame(extra_rows)], axis=1)
    enriched.to_csv(OUT / "top2_steered_candidates_final_enriched.csv", index=False)
    print({
        "candidate_rows": len(enriched),
        "unique_candidates": enriched.variant_id.nunique(),
        "prediction_rows": len(predictions),
        "strict_rows": int(enriched.strict_pass.sum()),
        "directional_only_rows": int((enriched.selection_tier == "directional").sum()),
    })


if __name__ == "__main__":
    main()

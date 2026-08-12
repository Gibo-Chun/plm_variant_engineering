"""Normalize pH, metal-ion, and existing temperature assays into long tables."""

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
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(PLM_ROOT)
TEST = ROOT / "test_data"
PH_SOURCE = Path("/home/admin1/program/structure_SAE/integrated_wetlab_sae/data/EYFP_pH")
METAL_SOURCE = TEST / "TEM1_metal_v2"


def copy_reference(source_dir, destination, fasta, cif):
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_dir / fasta, destination / fasta)
    shutil.copy2(source_dir / cif, destination / cif)


def prepare_ph(destination):
    rows = []
    for path in sorted(PH_SOURCE.glob("pH7_*_fitness.csv")):
        ph = float(re.search(r"pH7_(\d+(?:\.\d+)?)_fitness", path.stem).group(1))
        frame = pd.read_csv(path)
        for record in frame.itertuples(index=False):
            genotype = getattr(record, "Mutant")
            if not isinstance(genotype, str) or genotype.lower() in {"wt", "wild-type", "negative"}:
                continue
            rows.append({
                "protein": "EYFP", "condition_type": "pH", "condition_value": ph,
                "genotype": genotype, "mutation_count": int(getattr(record, "Mutation_number")),
                "target": "fitness", "value": float(getattr(record, "Fitness")),
                "median_signal": float(getattr(record, "Median")),
                "source_file": path.name,
            })
    result = pd.DataFrame(rows)
    result.to_csv(destination / "EYFP_pH_fitness_long.csv", index=False)
    return result


def prepare_metals(destination):
    source = METAL_SOURCE / "KV_g_filtered_withinactive.csv"
    frame = pd.read_csv(source)
    result = frame.melt(
        id_vars=["Ion", "genotype", "mutations", "group", "BC_n", "Sample", "Km_WT", "Vmax_WT", "nVmax", "nKm"],
        value_vars=["log10Km_median", "log10Vmax_median"], var_name="target", value_name="value",
    )
    result["protein"] = "TEM1"; result["condition_type"] = "metal_ion"
    result["condition_value"] = result.pop("Ion")
    result["mutation_count"] = result.pop("mutations")
    result["source_file"] = source.name
    result.to_csv(destination / "TEM1_metal_kinetics_long.csv", index=False)
    shutil.copy2(source, destination / source.name)
    return result


def prepare_existing_temperatures(destination):
    eyfp = pd.read_csv(TEST / "EYFP_TMP/YFP_fitness_Tm.tsv", sep="\t")
    eyfp_long = eyfp.rename(columns={"temperature": "condition_value", "fitness": "value"})
    eyfp_long["protein"] = "EYFP"
    eyfp_long["condition_type"] = "temperature_C"
    eyfp_long["target"] = "fitness"
    eyfp_long["genotype"] = eyfp_long["genotype"]
    eyfp_long[["protein", "condition_type", "condition_value", "genotype", "target", "value", "adj_melting_temperature"]].to_csv(destination / "EYFP_temperature_fitness_long.csv", index=False)

    tem = pd.read_csv(TEST / "temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv")
    melted = tem.melt(id_vars=["genotype", "Temperature", "Sample", "group"], value_vars=["log10Km_median", "log10Vmax_median", "log10Cata"], var_name="target", value_name="value")
    melted = melted.dropna(subset=["value"])
    melted = melted.rename(columns={"Temperature": "condition_value"})
    melted["protein"] = "TEM1"
    melted["condition_type"] = "temperature_C"
    melted.to_csv(destination / "TEM1_temperature_kinetics_long.csv", index=False)


def main():
    ph_dir = TEST / "EYFP_pH_v1"
    metal_dir = TEST / "TEM1_metal_v1"
    unified_dir = TEST / "conditioned_plm_benchmarks_v1"
    copy_reference(TEST / "EYFP_TMP", ph_dir, "WT-EYFP.fasta", "wt-eyfp_model.cif")
    copy_reference(METAL_SOURCE, metal_dir, "TEM1_WT.fasta", "tem1_wt_model.cif")
    unified_dir.mkdir(parents=True, exist_ok=True)
    ph = prepare_ph(ph_dir)
    metal = prepare_metals(metal_dir)
    prepare_existing_temperatures(unified_dir)
    shutil.copy2(ph_dir / "EYFP_pH_fitness_long.csv", unified_dir / "EYFP_pH_fitness_long.csv")
    shutil.copy2(metal_dir / "TEM1_metal_kinetics_long.csv", unified_dir / "TEM1_metal_kinetics_long.csv")
    print(f"EYFP pH rows: {len(ph):,}; TEM1 metal rows: {len(metal):,}")


if __name__ == "__main__":
    main()

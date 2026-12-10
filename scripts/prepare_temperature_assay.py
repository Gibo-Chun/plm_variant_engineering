"""Normalize the temperature-resolved TEM-1 kinetics assay into a long table.

The raw assay CSV holds one row per variant and temperature with wide columns
for the kinetic targets. The training pipeline expects one row per variant,
temperature and target, which this script writes to ``TEM1_LONG_CSV``
(``TEM1_temperature_kinetics_long.csv`` by default). The wild-type reference
files are copied alongside the long table when they are present.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import (
    TEM1_RAW_CSV,
    TEM1_TEMPERATURE_DIR,
    TEM1_LONG_CSV,
)

import shutil

import pandas as pd

TARGETS = ("log10Km_median", "log10Vmax_median", "log10Cata")
REFERENCE_FILES = ("TEM1_WT.fasta", "tem1_wt_model.cif")


def copy_reference(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in REFERENCE_FILES:
        source = TEM1_TEMPERATURE_DIR / name
        target = destination / name
        if source.exists() and source.resolve() != target.resolve():
            shutil.copy2(source, target)


def melt_temperature_assay(destination: Path) -> pd.DataFrame:
    frame = pd.read_csv(TEM1_RAW_CSV)
    melted = frame.melt(
        id_vars=["genotype", "Temperature", "Sample", "group"],
        value_vars=[target for target in TARGETS if target in frame.columns],
        var_name="target",
        value_name="value",
    )
    melted = melted.dropna(subset=["value"])
    melted = melted.rename(columns={"Temperature": "condition_value"})
    melted["protein"] = "TEM1"
    melted["condition_type"] = "temperature_C"
    destination.mkdir(parents=True, exist_ok=True)
    melted.to_csv(destination / TEM1_LONG_CSV.name, index=False)
    return melted


def main() -> None:
    long_table = melt_temperature_assay(TEM1_LONG_CSV.parent)
    copy_reference(TEM1_TEMPERATURE_DIR)
    print(
        f"TEM1 temperature rows: {len(long_table):,} "
        f"({long_table['genotype'].nunique():,} variants, "
        f"{sorted(long_table['condition_value'].unique())} C)"
    )


if __name__ == "__main__":
    main()

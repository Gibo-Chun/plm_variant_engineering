#!/usr/bin/env python3
"""Export the per-temperature train/validation/test sets for publication.

Each temperature has three tasks (``log10Km_median``, ``log10Vmax_median`` and
``log10Cata``), and every task has its own deterministic split of 8,000 training
variants, 4,861 validation variants and 4,861 test variants. This script joins
the manifest splits back onto the raw assay columns and writes one compressed
CSV per temperature under ``data/tem1_temperature/splits/``. The unique variant
table with its structure-aware SaProt sequences is written alongside.

The manifest is produced by ``scripts/build_training_manifest.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import CONDITIONED_ROOT, REPO_ROOT, TEM1_RAW_CSV

import argparse
import gzip
import shutil

import numpy as np
import pandas as pd

DEFAULT_OUTPUT = REPO_ROOT / "data" / "tem1_temperature"
TARGETS = ("log10Km_median", "log10Vmax_median", "log10Cata")
SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}
RAW_COLUMNS = (
    "Sample",
    "mutations",
    "log10Km_median",
    "log10Vmax_median",
    "log10Cata",
    "Km_WT",
    "Vmax_WT",
    "nVmax",
    "nKm",
    "log10Cata_WT",
    "nCata",
)
EXPORT_COLUMNS = (
    "task",
    "target",
    "split",
    "train_rank",
    "variant_id",
    "genotype",
    "mutation_count",
    "activity",
    "label",
    "Temperature",
    "group",
    *RAW_COLUMNS,
)


def load_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path, low_memory=False)
    manifest = manifest[
        manifest.protein.eq("TEM1")
        & manifest.condition_type.eq("temperature_C")
        & manifest.target.isin(TARGETS)
    ].copy()
    return manifest


def merge_raw(manifest: pd.DataFrame, raw_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(raw_path, low_memory=False)
    raw = raw.rename(columns={"Temperature": "condition_value"})
    keep = ["genotype", "condition_value", "group", *RAW_COLUMNS]
    manifest = manifest.drop(
        columns=[c for c in (*RAW_COLUMNS, "group") if c in manifest.columns]
    )
    frame = manifest.merge(
        raw[keep],
        on=["genotype", "condition_value"],
        how="left",
        validate="many_to_one",
    )
    frame["Temperature"] = frame.condition_value.astype(int)
    text = frame.genotype.astype(str).str.strip()
    inferred = np.where(
        text.str.lower().isin(["wt", "wild-type", "wild_type", "wildtype"]),
        0,
        text.str.count(",") + 1,
    )
    frame["mutation_count"] = (
        pd.to_numeric(frame.get("mutation_count"), errors="coerce")
        .fillna(pd.Series(inferred, index=frame.index))
        .astype(int)
    )
    expected_label = frame.apply(lambda row: row[row.target], axis=1)
    delta = (pd.to_numeric(frame.label, errors="coerce") - expected_label).abs()
    if delta.max() > 1e-10:
        raise ValueError("Manifest labels do not match the raw target columns")
    return frame


def write_temperature(frame: pd.DataFrame, temperature: int, destination: Path) -> None:
    directory = destination / f"{temperature}C"
    directory.mkdir(parents=True, exist_ok=True)
    block = frame[frame.Temperature.eq(temperature)].copy()
    block["_split_order"] = block.split.map(SPLIT_ORDER)
    expected = {"train": 8000, "validation": 4861, "test": 4861}
    for split, size in expected.items():
        subset = block[block.split.eq(split)].copy()
        subset = subset.sort_values(["task", "train_rank", "variant_id"], na_position="last")
        subset = subset[list(EXPORT_COLUMNS)]
        path = directory / f"{split}.csv.gz"
        subset.to_csv(path, index=False, compression="gzip")
        counts = subset.groupby("task").size().to_dict()
        if set(counts.values()) != {size} or len(counts) != len(TARGETS):
            raise ValueError(f"{temperature}C {split}: unexpected task counts {counts}")
        print(f"{temperature}C {split}: {len(subset):,} rows -> {path.relative_to(destination)}")


def write_unique_variants(manifest: pd.DataFrame, destination: Path) -> None:
    columns = ["variant_id", "genotype", "mutation_count", "aa_sequence", "saprot_sequence"]
    unique = manifest[columns].drop_duplicates("variant_id").sort_values("variant_id")
    path = destination / "unique_variants.csv.gz"
    unique.to_csv(path, index=False, compression="gzip")
    print(f"unique variants: {len(unique):,} -> {path.name}")


def copy_raw_assay(raw_path: Path, destination: Path) -> None:
    name = raw_path.name if raw_path.suffix == ".gz" else f"{raw_path.name}.gz"
    path = destination / name
    with raw_path.open("rb") as source, gzip.open(path, "wb", compresslevel=6) as target:
        shutil.copyfileobj(source, target)
    print(f"raw assay -> {path.name}")


def copy_reference(raw_path: Path, destination: Path) -> None:
    for name in ("TEM1_WT.fasta", "tem1_wt_model.cif"):
        source = raw_path.parent / name
        if source.exists():
            shutil.copy2(source, destination / name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=CONDITIONED_ROOT / "conditioned_training_manifest.csv.gz",
    )
    parser.add_argument("--raw", type=Path, default=TEM1_RAW_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    splits_dir = args.output / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.manifest)
    frame = merge_raw(manifest, args.raw)
    if frame[list(RAW_COLUMNS)].isna().any().any():
        missing = frame[list(RAW_COLUMNS)].isna().sum().to_dict()
        raise ValueError(f"Raw columns did not join for every manifest row: {missing}")

    for temperature in sorted(frame.Temperature.unique()):
        write_temperature(frame, int(temperature), splits_dir)
    write_unique_variants(manifest, args.output)
    copy_raw_assay(args.raw, args.output)
    copy_reference(args.raw, args.output)
    print(f"Wrote publication data under {args.output}")


if __name__ == "__main__":
    main()

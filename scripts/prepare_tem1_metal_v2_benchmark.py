"""Prepare fixed, range-stratified TEM1 metal v2 splits for fair PLM tests."""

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
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(PLM_ROOT)
SAPROT = Path(REPO_ROOT)
SOURCE = ROOT / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv"
REFERENCE = ROOT / "test_data/TEM1_metal_v2"
OUT = OUTPUT_ROOT / "conditioned_training/metal_v2"
TARGETS = ("log10Km_median", "log10Vmax_median")
TRAIN_SIZE = 8000
TRAIN_ACTIVE = 6400
TRAIN_INACTIVE = 1600
MAX_HOLDOUT = 4860

sys.path.insert(0, str(SAPROT))
sys.path.insert(0, str(SCRIPTS_ROOT))
from build_conditioned_training_manifest import encode_variants, infer_offset, parse_mutations
from saprot_temperature_benchmark import read_fasta
from utils.foldseek_util import get_struc_seq


def seed_for(value):
    return int(hashlib.sha256(value.encode()).hexdigest()[:8], 16)


def target_strata(frame):
    bins = []
    for target in TARGETS:
        ranked = frame[target].rank(method="first")
        bins.append(pd.qcut(ranked, 5, labels=False).astype(str))
    return bins[0] + "_" + bins[1]


def stratified_take(indices, strata, size, seed):
    indices = np.asarray(indices)
    if size == len(indices):
        return indices
    selected, _ = train_test_split(
        indices,
        train_size=size,
        random_state=seed,
        shuffle=True,
        stratify=strata.loc[indices],
    )
    return np.asarray(selected)


def nested_order(indices, strata, cumulative_sizes, seed):
    remaining = np.asarray(indices)
    ordered = []
    previous = 0
    for block_number, endpoint in enumerate(cumulative_sizes):
        block_size = endpoint - previous
        if block_size == len(remaining):
            block = remaining
        else:
            block = stratified_take(remaining, strata, block_size, seed + block_number)
        ordered.extend(block.tolist())
        remaining = np.setdiff1d(remaining, block, assume_unique=False)
        previous = endpoint
    return np.asarray(ordered)


def split_condition(frame, ion):
    rng = np.random.default_rng(seed_for(ion))
    active = frame[frame.Sample.eq("Active")].copy()
    inactive = frame[frame.Sample.eq("Inactive")].copy()
    active["stratum"] = target_strata(active)

    # Leave at least one active row per joint quantile stratum outside the
    # selected benchmark so sklearn can perform the stratified draw.
    active_reserve = active.stratum.nunique()
    max_from_active = int((len(active) - TRAIN_ACTIVE - active_reserve) / 1.6)
    max_from_inactive = int((len(inactive) - TRAIN_INACTIVE) / 0.4)
    holdout_size = min(MAX_HOLDOUT, max_from_active, max_from_inactive)
    holdout_size = (holdout_size // 5) * 5
    if holdout_size < 1000:
        raise ValueError(f"{ion}: insufficient active variants for representative holdouts")
    holdout_active = int(holdout_size * 0.8)
    holdout_inactive = holdout_size - holdout_active

    active_train = stratified_take(active.index, active.stratum, TRAIN_ACTIVE, seed_for(ion + "_active_train"))
    active_remaining = active.index.difference(active_train).to_numpy()
    active_hold = stratified_take(active_remaining, active.stratum, 2 * holdout_active, seed_for(ion + "_active_hold"))
    active_valid, active_test = train_test_split(
        active_hold,
        test_size=holdout_active,
        random_state=seed_for(ion + "_active_valid_test"),
        stratify=active.loc[active_hold, "stratum"],
    )

    inactive_all = inactive.index.to_numpy(); rng.shuffle(inactive_all)
    inactive_train = inactive_all[:TRAIN_INACTIVE]
    inactive_valid = inactive_all[TRAIN_INACTIVE:TRAIN_INACTIVE + holdout_inactive]
    inactive_test = inactive_all[TRAIN_INACTIVE + holdout_inactive:TRAIN_INACTIVE + 2 * holdout_inactive]

    active_order = nested_order(active_train, active.stratum, (800, 1600, 3200, 6400), seed_for(ion + "_active_nested"))
    inactive_order = np.asarray(inactive_train); rng.shuffle(inactive_order)
    train_order = []
    active_start = inactive_start = 0
    for endpoint in (1000, 2000, 4000, 8000):
        active_end = int(endpoint * 0.8); inactive_end = endpoint - active_end
        block = np.concatenate([active_order[active_start:active_end], inactive_order[inactive_start:inactive_end]])
        rng.shuffle(block); train_order.extend(block.tolist())
        active_start, inactive_start = active_end, inactive_end

    valid_order = np.concatenate([active_valid, inactive_valid]); rng.shuffle(valid_order)
    test_order = np.concatenate([active_test, inactive_test]); rng.shuffle(test_order)
    selected = frame.loc[train_order + valid_order.tolist() + test_order.tolist()].copy()
    selected["split"] = (["train"] * TRAIN_SIZE + ["validation"] * holdout_size + ["test"] * holdout_size)
    selected["train_rank"] = list(range(1, TRAIN_SIZE + 1)) + [np.nan] * (2 * holdout_size)
    selected["activity"] = selected.Sample.str.lower()
    selected["ion"] = ion
    return selected, holdout_size


def range_summary(manifest):
    rows = []
    for (task, split), frame in manifest.groupby(["task", "split"]):
        values = frame.label
        rows.append({
            "task": task, "split": split, "rows": len(frame),
            "inactive_count": int(frame.activity.eq("inactive").sum()),
            "inactive_fraction": float(frame.activity.eq("inactive").mean()),
            "minimum": float(values.min()), "q01": float(values.quantile(.01)),
            "q10": float(values.quantile(.10)), "median": float(values.median()),
            "q90": float(values.quantile(.90)), "q99": float(values.quantile(.99)),
            "maximum": float(values.max()), "unique_values": int(values.nunique()),
        })
    return pd.DataFrame(rows)


def main():
    raw = pd.read_csv(SOURCE)
    raw = raw[~raw.genotype.eq("WT")].copy()
    if raw[list(TARGETS) + ["genotype", "Sample", "Ion"]].isna().any().any():
        raise ValueError("Required v2 fields contain missing values")
    if raw.groupby(["Ion", "genotype"]).size().max() != 1:
        raise ValueError("Duplicate genotype within an ion condition")

    wt = read_fasta(REFERENCE / "TEM1_WT.fasta")
    offset = infer_offset(raw.genotype, wt)

    def is_encodable(genotype):
        mutations = parse_mutations(genotype)
        return mutations is not None and all(
            0 <= position + offset - 1 < len(wt) and wt[position + offset - 1] == source
            for source, position, _ in mutations
        )

    valid = raw.genotype.map(is_encodable)
    dropped_unencodable = int((~valid).sum())
    raw = raw[valid].copy()

    selected_conditions = []
    holdouts = {}
    for ion, frame in raw.groupby("Ion", sort=True):
        selected, holdout = split_condition(frame, ion)
        selected_conditions.append(selected); holdouts[ion] = holdout
    selected = pd.concat(selected_conditions)

    structure = get_struc_seq(
        str(FOLDSEEK_BIN),
        str(REFERENCE / "tem1_wt_model.cif"), ["A"], plddt_mask=True,
    )["A"][2]
    encoded = encode_variants(selected, "TEM1", wt, structure)
    if len(encoded) != len(selected):
        raise ValueError(f"Only {len(encoded):,}/{len(selected):,} selected variants encoded")

    tasks = []
    for target in TARGETS:
        task = encoded.copy()
        task["label"] = task[target]
        task["target"] = target
        task["task"] = "TEM1_metal_" + task.ion + "_" + target
        task["protein"] = "TEM1"
        tasks.append(task)
    manifest = pd.concat(tasks, ignore_index=True)
    unique = manifest[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id")
    summary = range_summary(manifest)

    for (task, split), frame in manifest.groupby(["task", "split"]):
        expected = 0.20
        if abs(frame.activity.eq("inactive").mean() - expected) > 1e-12:
            raise AssertionError(f"{task}/{split}: inactive fraction is not 20%")
        if frame.variant_id.duplicated().any():
            raise AssertionError(f"{task}/{split}: duplicate sequences")
    for task, frame in manifest.groupby("task"):
        sets = {name: set(block.variant_id) for name, block in frame.groupby("split")}
        if sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"]:
            raise AssertionError(f"{task}: split leakage")

    OUT.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUT / "manifest.csv.gz", index=False, compression="gzip")
    unique.to_csv(OUT / "unique_variants.csv.gz", index=False, compression="gzip")
    summary.to_csv(OUT / "split_range_summary.csv", index=False)
    metadata = {
        "source": str(SOURCE), "tasks": manifest.task.nunique(), "manifest_rows": len(manifest),
        "unique_variants": len(unique), "training_sizes": [1000, 2000, 4000, 8000],
        "inactive_fraction_all_splits": 0.20, "holdout_size_per_split": holdouts,
        "position_offset": offset, "dropped_unencodable_rows": dropped_unencodable,
        "stratification": "activity plus joint 5x5 quantile bins of Km and Vmax; fixed by ion and shared by both targets",
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

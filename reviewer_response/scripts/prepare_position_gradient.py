#!/usr/bin/env python3
"""Prepare nested 5/10/15/20% held-position splits with exactly 8k rows.

Canonical validation/test sequences remain excluded from every training pool.
Both full and position-excluded heads use the same feasible activity counts,
3,600 active and 4,400 inactive, across all temperatures, fractions and seeds.
Position subsets are nested within a seed. No phenotype values are consulted
when drawing positions or ordering candidate variants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import review_common as rc

FRACTIONS = (0.05, 0.10, 0.15, 0.20)
SEEDS = (101, 202, 303)
TEMPERATURES = (20, 25, 30, 35, 40, 42)
CLASS_COUNTS = {"active": 3600, "inactive": 4400}
BUDGET = sum(CLASS_COUNTS.values())
OUT = rc.TABLES.parent / "position_holdout_gradient"


def row_order(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    order = np.random.default_rng(seed).permutation(len(frame))
    return frame.iloc[order].reset_index(drop=True)


def choose_balanced(frame: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    for activity, n in CLASS_COUNTS.items():
        group = frame[frame.activity.eq(activity)]
        if len(group) < n:
            raise ValueError(f"Insufficient {activity}: {len(group)} < {n}")
        pieces.append(group.head(n))
    chosen = pd.concat(pieces, ignore_index=True)
    if len(chosen) != 8000 or chosen.variant_id.nunique() != 8000:
        raise ValueError("Training budget or sequence uniqueness failed")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = rc.load_manifest("8k")
    raw = pd.read_csv(rc.RAW_CSV)
    wt = rc.read_wt()
    genotypes = raw.genotype.unique()
    positions = {g: rc.genotype_positions(g) for g in genotypes}
    sequences = {g: rc.apply_mutations(wt, g) for g in genotypes}
    if any(sequence is None for sequence in sequences.values()):
        raise ValueError("Raw pool contains invalid substitutions")
    identifiers = {g: hashlib.sha256(f"TEM1|{sequence}".encode()).hexdigest()[:20]
                   for g, sequence in sequences.items()}
    all_positions = sorted({p for g in manifest.genotype for p in positions[g]})
    if len(all_positions) != 263:
        raise ValueError(f"Unexpected position universe: {len(all_positions)}")
    held_maps = {
        (seed, fraction): set(np.random.default_rng(seed).permutation(all_positions)[:int(len(all_positions) * fraction)])
        for seed in SEEDS for fraction in FRACTIONS
    }
    held_rows, feasible_rows, split_rows, eval_rows = [], [], [], []
    for seed in SEEDS:
        previous = set()
        for fraction in FRACTIONS:
            held = held_maps[(seed, fraction)]
            assert previous <= held
            previous = held
            held_rows.append({"seed": seed, "fraction": fraction, "n_held_positions": len(held),
                              "actual_position_fraction": len(held)/263,
                              "held_positions": ",".join(map(str, sorted(held)))})

    for temp in TEMPERATURES:
        task = f"TEM1_temp_{temp}_log10Vmax_median"
        frame = rc.load_task(manifest, task)
        evaluation = frame[frame.split.isin(["validation", "test"])].copy()
        reserved_ids = set(evaluation.variant_id)
        pool = raw[raw.Temperature.eq(temp) & raw.log10Vmax_median.notna()].copy()
        pool["variant_id"] = pool.genotype.map(identifiers)
        pool["activity"] = pool.Sample.str.lower()
        pool["label"] = pool.log10Vmax_median
        pool = pool.drop_duplicates("variant_id")
        pool = pool[~pool.variant_id.isin(reserved_ids)].reset_index(drop=True)
        if not pool.activity.isin(CLASS_COUNTS).all():
            raise ValueError("Unexpected activity class")
        original_ids = set(frame.variant_id)
        lookup = pool.set_index("variant_id")
        original_train = frame[frame.split.eq("train")]
        for record in original_train.itertuples():
            np.testing.assert_allclose(lookup.at[record.variant_id,"label"], record.label, atol=1e-9)
        for seed in SEEDS:
            ordered = row_order(pool.sort_values("variant_id").reset_index(drop=True), temp * 10000 + seed)
            full = choose_balanced(ordered)
            if set(full.variant_id) & reserved_ids:
                raise ValueError("Reference training leaks into validation/test")
            for record in full.itertuples():
                split_rows.append({"task": task, "temperature": temp, "seed": seed,
                                   "fraction": 0.0, "head_type": "full_8k", "genotype": record.genotype,
                                   "variant_id": record.variant_id, "activity": record.activity, "label": record.label})
            for fraction in FRACTIONS:
                held = held_maps[(seed, fraction)]
                eligible = ordered[ordered.genotype.map(lambda g: not bool(positions[g] & held))]
                excluded = choose_balanced(eligible)
                available = eligible.activity.value_counts()
                counts = excluded.activity.value_counts()
                assert counts.to_dict() == CLASS_COUNTS
                assert not set(excluded.variant_id) & reserved_ids
                assert all(not positions[g] & held for g in excluded.genotype)
                feasible_rows.append({
                    "task": task, "temperature": temp, "seed": seed, "fraction": fraction,
                    "n_held_positions": len(held), "actual_position_fraction": len(held)/263,
                    "available_active": int(available.get("active",0)),
                    "available_inactive": int(available.get("inactive",0)),
                    "can_retain_original_80_20": bool(available.get("active",0)>=6400 and available.get("inactive",0)>=1600),
                    "n_train": len(excluded), "n_train_active": int(counts['active']),
                    "n_train_inactive": int(counts['inactive']), "training_budget_reached": True,
                    "n_train_from_outside_original_pool": int((~excluded.variant_id.isin(original_ids)).sum()),
                    "n_full_excluded_common_sequences": len(set(full.variant_id)&set(excluded.variant_id)),
                })
                for record in excluded.itertuples():
                    split_rows.append({"task": task, "temperature": temp, "seed": seed,
                                       "fraction": fraction, "head_type": "position_excluded_8k",
                                       "genotype": record.genotype, "variant_id": record.variant_id,
                                       "activity": record.activity, "label": record.label})
                categories = {"held_positions_only": [], "nonheld_positions_only": [], "mixed_positions": []}
                for record in evaluation.itertuples():
                    pos = positions[record.genotype]
                    category = ("held_positions_only" if pos and pos <= held else
                                "nonheld_positions_only" if pos and not pos & held else "mixed_positions")
                    categories[category].append(record.genotype)
                    eval_rows.append({"task": task, "temperature": temp, "seed": seed,
                                      "fraction": fraction, "genotype": record.genotype,
                                      "variant_id": record.variant_id, "activity": record.activity,
                                      "label": record.label, "original_split": record.split,
                                      "evaluation_group": category})
                feasible_rows[-1].update({f"n_eval_{category}":len(group) for category, group in categories.items()})
                feasible_rows[-1]["n_test_held_only"] = int(evaluation[evaluation.split.eq('test')].genotype.isin(categories['held_positions_only']).sum())
                feasible_rows[-1]["n_validation_held_only"] = int(evaluation[evaluation.split.eq('validation')].genotype.isin(categories['held_positions_only']).sum())
                print(f"Prepared {task} seed={seed} fraction={fraction:.0%}: train=8000, exclusive held={len(categories['held_positions_only'])}",flush=True)
    pd.DataFrame(held_rows).to_csv(args.output_dir/'held_positions.csv',index=False)
    pd.DataFrame(feasible_rows).to_csv(args.output_dir/'split_feasibility.csv',index=False)
    pd.DataFrame(split_rows).to_parquet(args.output_dir/'training_manifest.parquet',index=False)
    pd.DataFrame(eval_rows).to_parquet(args.output_dir/'evaluation_manifest.parquet',index=False)
    report={"position_universe":263,"fractions":list(FRACTIONS),"seeds":list(SEEDS),
            "train_budget":8000,"activity_counts":CLASS_COUNTS,"canonical_validation_test_reserved":True,
            "nested_positions_per_seed":True,"n_task_seed_fraction_configurations":len(feasible_rows),
            "n_unique_training_heads":len(TEMPERATURES)*len(SEEDS)*(1+len(FRACTIONS)),
            "primary_evaluation":"canonical validation+test, exclusive held positions",
            "note":"5% pure-held groups are small; no configurations filtered by kinetic outcomes"}
    (args.output_dir/'design.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()

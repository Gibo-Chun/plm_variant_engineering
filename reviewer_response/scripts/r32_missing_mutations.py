#!/usr/bin/env python3
"""Review 3-2: evidence that M180S, A182M and T186D are absent from the
modelling data, and what is known about their positions.

Checks, for each of M_180_S / A_182_M / T_186_D:
  1. absence from the complete filtered assay table (all 6 temperatures,
     active and inactive rows): as a single-mutant genotype, and inside any
     multi-mutant genotype;
  2. absence from every split (train/validation/test) of every TEM1
     temperature task manifest;
  3. for context: what other substitutions ARE observed at positions 180,
     182 and 186 in the training split, with their training-variant counts
     and mean observed log10Vmax at 42 C (position coverage but not the
     specific mutations).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_common as rc

TARGET_SINGLES = ["M_180_S", "A_182_M", "T_186_D"]
POSITIONS = [180, 182, 186]


def main() -> None:
    raw = pd.read_csv(rc.RAW_CSV, usecols=["genotype", "Temperature", "Sample", "log10Vmax_median"])
    raw["genotype"] = raw.genotype.astype(str)
    n_rows, n_variants = len(raw), raw.genotype.nunique()
    print(f"filtered assay table: {n_rows:,} rows, {n_variants:,} unique genotypes, "
          f"temperatures {sorted(raw.Temperature.unique())}")

    summary_rows = []
    for single in TARGET_SINGLES:
        as_exact = raw.genotype.eq(single)
        items = raw.genotype.map(lambda g, s=single: s in g.split(","))
        summary_rows.append({
            "single_mutant": single,
            "rows_as_exact_genotype": int(as_exact.sum()),
            "rows_within_any_genotype": int(items.sum()),
            "genotypes_containing_it": int(raw.loc[items, "genotype"].nunique()),
            "present_anywhere_in_table": bool(items.any()),
        })
        print(f"{single}: exact-genotype rows={int(as_exact.sum())}, "
              f"rows inside any genotype={int(items.sum())}")

    manifest = rc.load_manifest("8k")
    manifest_hits = 0
    for task in rc.TEM1_TEMPERATURE_TASKS:
        frame = rc.load_task(manifest, task)
        hits = frame.genotype.map(
            lambda g: any(s in str(g).split(",") for s in TARGET_SINGLES)
        )
        manifest_hits += int(hits.sum())
        if hits.any():
            print(f"  {task}: {int(hits.sum())} manifest rows contain target singles")
    print(f"manifest rows containing any target single (all 18 tasks, all splits): {manifest_hits}")

    # context: substitutions actually observed at positions 180/182/186 in training
    context_rows = []
    frame8 = rc.load_task(manifest, "TEM1_temp_42_log10Vmax_median")
    train = frame8[frame8.split.eq("train")]
    label = dict(zip(frame8.genotype, frame8.label))
    for p in POSITIONS:
        counts: dict[str, dict] = {}
        for g in train.genotype:
            for s, pos, a in rc.parse_genotype(g) or []:
                if pos != p:
                    continue
                d = counts.setdefault(f"{s}_{p}_{a}", {"n": 0, "labels": []})
                d["n"] += 1
                d["labels"].append(label.get(g, float("nan")))
        for sub, d in sorted(counts.items()):
            context_rows.append({
                "position": p, "substitution": sub, "n_training_variants": d["n"],
                "mean_training_label_log10Vmax_42C": float(pd.Series(d["labels"]).mean()),
            })
    context = pd.DataFrame(context_rows).sort_values(["position", "n_training_variants"], ascending=[True, False])
    context.to_csv(rc.TABLES / "review3_2_positions_180_182_186_training_context.csv", index=False)
    print("\ntraining substitutions at positions 180/182/186 (42 C task):")
    print(context.to_string(index=False))

    pd.DataFrame(summary_rows).to_csv(rc.TABLES / "review3_2_missing_singles_check.csv", index=False)
    print(f"\nwrote {rc.TABLES / 'review3_2_missing_singles_check.csv'}")


if __name__ == "__main__":
    main()

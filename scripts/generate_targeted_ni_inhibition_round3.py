"""Expand the limiting strict Ni-inhibition region without exceeding six mutations."""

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

import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
OUT = BASE / "steering"
OBJECTIVE = "TEM1_Ni_inhibition"
PER_ROUND = 20000

sys.path.insert(0, str(ROOT / "scripts"))
from crossvalidate_multimodel_high_activity_candidates import canonical, encode_proposals, observed_variants, reference
from generate_targeted_metal_steering_round2 import strict_progress
from generate_top2_steering_candidates import HeadBank, final_screen, score_objective, task_components


def prepare():
    first = pd.read_csv(OUT / "multipoint_top2_scored_all.csv.gz")
    second = pd.read_csv(OUT / "metal_round2_top2_scored.csv.gz")
    current = pd.concat([first[first.objective.eq(OBJECTIVE)], second[second.objective.eq(OBJECTIVE)]], ignore_index=True, sort=False)
    current["strict_progress"] = strict_progress(current, OBJECTIVE)
    seeds = current.sort_values("strict_progress", ascending=False).head(3500)
    mutation_rows = []
    for row in seeds.itertuples(index=False):
        for mutation in row.variant.split(","):
            mutation_rows.append({"mutation": mutation, "progress": row.strict_progress})
    utility = pd.DataFrame(mutation_rows).groupby("mutation").agg(
        uses=("progress", "size"), mean_progress=("progress", "mean"), maximum_progress=("progress", "max")
    )
    utility["priority"] = .55 * utility.mean_progress + .44 * utility.maximum_progress + .01 * np.log1p(utility.uses)
    pool_frame = utility.sort_values("priority", ascending=False).head(120)
    pool = pool_frame.index.tolist()
    priority = pool_frame.priority.to_dict()
    shifted = np.asarray([max(priority[value] - pool_frame.priority.min() + .02, .02) for value in pool])
    shifted /= shifted.sum()
    scan = pd.read_csv(OUT / "single_scan_variants.csv.gz")
    observed_single = scan[scan.protein.eq("TEM1")].set_index("variant").previously_observed.to_dict()
    excluded = observed_variants() | set(current.variant)
    rng = np.random.default_rng(20260721)
    candidates = set()
    for _ in range(1200000):
        candidates.add(tuple(rng.choice(pool, 6, replace=False, p=shifted)))
    ranked = {}
    for combo in candidates:
        positions = [int(re.search(r"\d+", value).group()) for value in combo]
        if len(set(positions)) != 6:
            continue
        variant = canonical(",".join(combo))
        if variant in excluded or all(bool(observed_single.get(value, False)) for value in combo):
            continue
        score = sum(priority[value] for value in combo) / np.sqrt(6)
        novel_count = sum(not bool(observed_single.get(value, False)) for value in combo)
        previous = ranked.get(variant)
        if previous is None or score > previous[0]:
            ranked[variant] = (score, novel_count)
    ranked = sorted(
        ((variant, values[0], values[1]) for variant, values in ranked.items()),
        key=lambda value: value[1], reverse=True,
    )
    raw = pd.DataFrame([{
        "protein": "TEM1",
        "objective": OBJECTIVE,
        "variant": variant,
        "mutation_count": 6,
        "additive_steering_score": score,
        "novel_single_substitution_count": novel_count,
        "max_reliable_mutation_count": 6,
        "generation_method": "round3_Ni_inhibition_strict_boundary_beam_steering",
    } for variant, score, novel_count in ranked[:PER_ROUND]])
    raw.to_csv(OUT / "ni_round3_raw_proposals.csv.gz", index=False, compression="gzip")
    encoded = encode_proposals(raw, "TEM1")
    encoded.to_csv(OUT / "ni_round3_variants.csv.gz", index=False, compression="gzip")
    unique = encoded[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id")
    unique["is_wt"] = False
    wt, tokens, _ = reference("TEM1")
    wt_row = pd.DataFrame([{
        "variant_id": hashlib.sha256(("TEM1|" + wt).encode()).hexdigest()[:20],
        "protein": "TEM1",
        "aa_sequence": wt,
        "saprot_sequence": " ".join(tokens),
        "is_wt": True,
    }])
    pd.concat([unique, wt_row], ignore_index=True).to_csv(
        OUT / "ni_round3_unique_variants.csv.gz", index=False, compression="gzip"
    )
    print({"proposals": len(raw), "unique": encoded.variant_id.nunique(), "pool": len(pool)})


def score():
    bank = HeadBank()
    predictions = bank.predict_stage("ni_round3")
    proposals = pd.read_csv(OUT / "ni_round3_variants.csv.gz")
    pred_index = predictions.set_index(["variant_id", "task", "model"])
    scored, _ = score_objective(proposals, pred_index, OBJECTIVE, task_components()[OBJECTIVE])
    scored = final_screen(scored, pred_index, task_components()[OBJECTIVE])
    scored["strict_progress"] = strict_progress(scored, OBJECTIVE)
    scored.to_csv(OUT / "ni_round3_top2_scored.csv.gz", index=False, compression="gzip")

    first = pd.read_csv(OUT / "multipoint_top2_scored_all.csv.gz")
    second = pd.read_csv(OUT / "metal_round2_top2_scored.csv.gz")
    combined = pd.concat([first, second, scored], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(["objective", "variant_id"], keep="last")
    selected_rows = []
    counts = []
    for (objective, count), frame in combined.groupby(["objective", "mutation_count"], sort=True):
        strict = frame[frame.strict_pass].sort_values(
            ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
        )
        if len(strict):
            selected = strict.head(500); tier = "strict"
        else:
            selected = frame[frame.directional_pass].sort_values(
                ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
            ).head(500); tier = "directional"
        selected_rows.append(selected)
        counts.append({
            "protein": frame.protein.iloc[0], "objective": objective, "mutation_count": count,
            "raw_proposals": len(frame), "directional_hits": int(frame.directional_pass.sum()),
            "strict_hits": int(frame.strict_pass.sum()), "exported": len(selected), "exported_tier": tier,
        })
    selected = pd.concat(selected_rows, ignore_index=True)
    selected.to_csv(OUT / "top2_steered_candidates_final.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "top2_steered_candidate_counts_final.csv", index=False)
    print({
        "round3_directional": int(scored.directional_pass.sum()),
        "round3_strict": int(scored.strict_pass.sum()),
        "combined_Ni_inhibition_6_strict": int(combined[(combined.objective.eq(OBJECTIVE)) & combined.mutation_count.eq(6)].strict_pass.sum()),
        "final_exported": len(selected),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "score"])
    args = parser.parse_args()
    prepare() if args.command == "prepare" else score()


if __name__ == "__main__":
    main()

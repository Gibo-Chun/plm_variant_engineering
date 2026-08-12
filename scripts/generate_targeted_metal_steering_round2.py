"""Target the limiting strict Fe/Ni activation and inhibition margins at six mutations."""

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
PER_OBJECTIVE = 5000

sys.path.insert(0, str(ROOT / "scripts"))
from crossvalidate_multimodel_high_activity_candidates import canonical, encode_proposals, observed_variants, reference
from generate_top2_steering_candidates import (
    HeadBank,
    final_screen,
    metal_endpoints,
    score_objective,
    task_components,
)


OBJECTIVES = (
    "TEM1_Fe_activation",
    "TEM1_Fe_inhibition",
    "TEM1_Ni_activation",
    "TEM1_Ni_inhibition",
)


def margin_columns(frame, task):
    prefix = "margin_" + re.sub(r"[^A-Za-z0-9]+", "_", task).strip("_")
    return [column for column in frame if column.startswith(prefix)]


def strict_progress(frame, objective):
    spec = task_components()[objective]
    ion = spec["ion"]
    endpoints = metal_endpoints()
    ion_task = f"TEM1_metal_{ion}_log10Vmax_median"
    noion_task = "TEM1_metal_Noion_log10Vmax_median"
    ion_margin = frame[margin_columns(frame, ion_task)].min(axis=1)
    noion_margin = frame[margin_columns(frame, noion_task)].min(axis=1)
    if spec["kind"] == "metal_activation":
        target = .5 * (endpoints["Noion"]["wt_vmax"] - endpoints["Noion"]["inactive_vmax"])
        return np.minimum(ion_margin / .05, noion_margin / target)
    target = .5 * (endpoints[ion]["wt_vmax"] - endpoints[ion]["inactive_vmax"])
    return np.minimum(noion_margin / .05, ion_margin / target)


def prepare():
    scored = pd.read_csv(OUT / "multipoint_top2_scored_all.csv.gz")
    singles = pd.read_csv(OUT / "steering_single_scores.csv.gz")
    existing = set(pd.read_csv(OUT / "multipoint_variants.csv.gz", usecols=["variant"]).variant)
    excluded = existing | observed_variants()
    rng = np.random.default_rng(20260720)
    output_rows = []
    for objective in OBJECTIVES:
        current = scored[scored.objective.eq(objective)].copy()
        current["strict_progress"] = strict_progress(current, objective)
        seeds = current[current.mutation_count.isin([5, 6])].sort_values("strict_progress", ascending=False).head(1200)
        mutation_rows = []
        for row in seeds.itertuples(index=False):
            for mutation in row.variant.split(","):
                mutation_rows.append({"mutation": mutation, "progress": row.strict_progress})
        utility = pd.DataFrame(mutation_rows).groupby("mutation").agg(
            uses=("progress", "size"), mean_progress=("progress", "mean"), maximum_progress=("progress", "max")
        )
        single = singles[singles.objective.eq(objective)].set_index("variant")
        single["single_progress"] = strict_progress(single, objective)
        utility = utility.join(single[["single_progress", "previously_observed", "known_experimental_block"]], how="outer")
        utility = utility[~utility.known_experimental_block.fillna(False)].fillna({
            "uses": 0,
            "mean_progress": -2,
            "maximum_progress": -2,
            "single_progress": -2,
            "previously_observed": False,
        })
        utility["priority"] = (
            .45 * utility.mean_progress + .35 * utility.maximum_progress + .20 * utility.single_progress
            + .01 * np.log1p(utility.uses)
        )
        pool_frame = utility.sort_values("priority", ascending=False).head(100)
        pool = pool_frame.index.tolist()
        priority = pool_frame.priority.to_dict()
        observed_single = pool_frame.previously_observed.to_dict()
        shifted = np.asarray([max(priority[value] - pool_frame.priority.min() + .02, .02) for value in pool])
        shifted /= shifted.sum()
        candidates = set()
        for _ in range(300000):
            candidates.add(tuple(rng.choice(pool, 6, replace=False, p=shifted)))
        ranked = []
        for combo in candidates:
            positions = [int(re.search(r"\d+", value).group()) for value in combo]
            if len(set(positions)) != 6:
                continue
            variant = canonical(",".join(combo))
            if variant in excluded or all(bool(observed_single[value]) for value in combo):
                continue
            score = sum(priority[value] for value in combo) / np.sqrt(6)
            ranked.append((variant, score, sum(not bool(observed_single[value]) for value in combo)))
        ranked.sort(key=lambda value: value[1], reverse=True)
        for variant, score, novel_count in ranked[:PER_OBJECTIVE]:
            output_rows.append({
                "protein": "TEM1",
                "objective": objective,
                "variant": variant,
                "mutation_count": 6,
                "additive_steering_score": score,
                "novel_single_substitution_count": novel_count,
                "max_reliable_mutation_count": 6,
                "generation_method": "round2_strict_boundary_beam_steering",
            })
    raw = pd.DataFrame(output_rows)
    raw.to_csv(OUT / "metal_round2_raw_proposals.csv.gz", index=False, compression="gzip")
    encoded = encode_proposals(raw, "TEM1")
    encoded.to_csv(OUT / "metal_round2_variants.csv.gz", index=False, compression="gzip")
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
    unique = pd.concat([unique, wt_row], ignore_index=True)
    unique.to_csv(OUT / "metal_round2_unique_variants.csv.gz", index=False, compression="gzip")
    print({"proposals": len(raw), "unique": encoded.variant_id.nunique()})
    print(raw.groupby("objective").size().to_string())


def score():
    bank = HeadBank()
    predictions = bank.predict_stage("metal_round2")
    proposals = pd.read_csv(OUT / "metal_round2_variants.csv.gz")
    pred_index = predictions.set_index(["variant_id", "task", "model"])
    rows = []
    counts = []
    for objective, frame in proposals.groupby("objective", sort=True):
        spec = task_components()[objective]
        scored, _ = score_objective(frame, pred_index, objective, spec)
        scored = final_screen(scored, pred_index, spec)
        scored["strict_progress"] = strict_progress(scored, objective)
        rows.append(scored)
        counts.append({
            "objective": objective,
            "raw_proposals": len(scored),
            "directional_hits": int(scored.directional_pass.sum()),
            "strict_hits": int(scored.strict_pass.sum()),
        })
    round2 = pd.concat(rows, ignore_index=True)
    round2.to_csv(OUT / "metal_round2_top2_scored.csv.gz", index=False, compression="gzip")
    pd.DataFrame(counts).to_csv(OUT / "metal_round2_top2_counts.csv", index=False)

    first = pd.read_csv(OUT / "multipoint_top2_scored_all.csv.gz")
    combined = pd.concat([first, round2], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(["objective", "variant_id"], keep="last")
    selected_rows = []
    final_counts = []
    for (objective, count), frame in combined.groupby(["objective", "mutation_count"], sort=True):
        strict = frame[frame.strict_pass].sort_values(
            ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
        )
        if len(strict):
            selected = strict.head(500)
            tier = "strict"
        else:
            selected = frame[frame.directional_pass].sort_values(
                ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
            ).head(500)
            tier = "directional"
        selected_rows.append(selected)
        final_counts.append({
            "protein": frame.protein.iloc[0],
            "objective": objective,
            "mutation_count": count,
            "raw_proposals": len(frame),
            "directional_hits": int(frame.directional_pass.sum()),
            "strict_hits": int(frame.strict_pass.sum()),
            "exported": len(selected),
            "exported_tier": tier,
        })
    selected = pd.concat(selected_rows, ignore_index=True)
    selected.to_csv(OUT / "top2_steered_candidates_final.csv", index=False)
    final_counts = pd.DataFrame(final_counts)
    final_counts.to_csv(OUT / "top2_steered_candidate_counts_final.csv", index=False)
    print(pd.DataFrame(counts).to_string(index=False))
    print({"final_exported": len(selected), "unique": selected.variant_id.nunique()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "score"])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        score()


if __name__ == "__main__":
    main()

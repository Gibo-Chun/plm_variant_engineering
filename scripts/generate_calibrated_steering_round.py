"""Generate high-scoring combinations whose additive estimates stay in-domain."""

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
PER_COUNT = 1000

sys.path.insert(0, str(ROOT / "scripts"))
from crossvalidate_multimodel_high_activity_candidates import canonical, encode_proposals, observed_variants, reference
from generate_top2_steering_candidates import (
    HeadBank,
    experimental_single_sets,
    final_screen,
    label_bounds,
    metal_endpoints,
    score_objective,
    task_components,
)


OBJECTIVES = (
    "EYFP_45C_high_fitness_high_Tm",
    "TEM1_all_temperature_high_Vmax",
    "TEM1_20C_high_Vmax_low_Km",
    "TEM1_25C_high_Vmax_low_Km",
    "TEM1_30C_high_Vmax_low_Km",
    "TEM1_35C_high_Vmax_low_Km",
    "TEM1_40C_high_Vmax_low_Km",
    "TEM1_42C_high_Vmax_low_Km",
    "TEM1_Ni_activation",
)


def strict_component_thresholds(objective, spec):
    result = {}
    for task, _ in spec["components"]:
        if objective == "EYFP_45C_high_fitness_high_Tm":
            result[task] = 1.0 if "melting" in task else .05
        elif spec["kind"] == "temperature_vmax_km":
            result[task] = .02
        elif spec["kind"] == "metal_activation":
            if "Noion" in task:
                endpoints = metal_endpoints()["Noion"]
                result[task] = .5 * (endpoints["wt_vmax"] - endpoints["inactive_vmax"])
            else:
                result[task] = .05
        else:
            result[task] = 0.0
    return result


def column_metadata(scored, predictions, spec):
    metadata = []
    for task, direction in spec["components"]:
        models = predictions[predictions.task.eq(task)].model.unique()
        for model in models:
            slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{task}_{model}").strip("_")
            column = f"margin_{slug}"
            wt = float(predictions[(predictions.task.eq(task)) & predictions.model.eq(model)].wt_prediction.iloc[0])
            lower, upper = label_bounds()[task]
            metadata.append({
                "task": task,
                "model": model,
                "column": column,
                "direction": direction,
                "wt_prediction": wt,
                "lower": lower,
                "upper": upper,
                "validation_rmse": float(
                    predictions[predictions.task.eq(task) & predictions.model.eq(model)].validation_rmse.iloc[0]
                ),
            })
    return metadata


def prepare():
    bank = HeadBank()
    predictions = pd.read_csv(OUT / "single_scan_top2_predictions.csv.gz")
    pred_index = predictions.set_index(["variant_id", "task", "model"])
    scan = pd.read_csv(OUT / "single_scan_variants.csv.gz")
    experimental = experimental_single_sets()
    excluded = observed_variants()
    for name in ("multipoint_variants.csv.gz", "metal_round2_variants.csv.gz", "ni_round3_variants.csv.gz"):
        path = OUT / name
        if path.exists():
            excluded.update(pd.read_csv(path, usecols=["variant"]).variant)
    rng = np.random.default_rng(20260722)
    output_rows = []

    for objective in OBJECTIVES:
        spec = task_components()[objective]
        variants = scan[scan.protein.eq(spec["protein"])].copy()
        scored, _ = score_objective(variants, pred_index, objective, spec)
        observed, allowed = experimental[objective]
        scored["known_experimental_block"] = scored.variant.isin(observed - allowed)
        if objective == "TEM1_all_temperature_high_Vmax":
            component_columns = [column for column in scored if column.startswith("margin_TEM1_temp_")]
            rmse_by_column = np.asarray([item["validation_rmse"] for item in column_metadata(scored, predictions, spec)])
            standardized_singles = scored[component_columns].to_numpy(float) / rmse_by_column
            complementary = (
                scored.prediction_plausibility_pass
                & (standardized_singles.mean(axis=1) > 0)
                & (standardized_singles.min(axis=1) > -.50)
            )
            scored["minimum_standardized_margin"] = standardized_singles.min(axis=1)
            scored["mean_standardized_margin"] = standardized_singles.mean(axis=1)
            eligible = scored[complementary & ~scored.known_experimental_block].copy()
            eligible = eligible.sort_values("mean_standardized_margin", ascending=False)
        else:
            eligible = scored[scored.top2_directional_pass & ~scored.known_experimental_block].copy()
            eligible = eligible.sort_values("minimum_standardized_margin", ascending=False)
        if len(eligible) < 10:
            print(f"{objective}: only {len(eligible)} eligible singles")
            continue
        top = eligible.head(min(50, len(eligible)))
        remainder = eligible.iloc[len(top):]
        if len(remainder):
            positions = np.linspace(0, len(remainder) - 1, min(130, len(remainder))).astype(int)
            pool_frame = pd.concat([top, remainder.iloc[positions]]).drop_duplicates("variant")
        else:
            pool_frame = top
        pool = pool_frame.variant.tolist()
        row_by_mutation = pool_frame.set_index("variant")
        metadata = column_metadata(scored, predictions, spec)
        thresholds = strict_component_thresholds(objective, spec)
        margin_matrix = row_by_mutation[[item["column"] for item in metadata]].to_numpy(float)
        mutation_positions = np.asarray([int(re.search(r"\d+", value).group()) for value in pool])
        previously_observed = row_by_mutation.previously_observed.to_numpy(bool)
        wt_values = np.asarray([item["wt_prediction"] for item in metadata])
        directions = np.asarray([item["direction"] for item in metadata])
        lower_bounds = np.asarray([item["lower"] for item in metadata])
        upper_bounds = np.asarray([item["upper"] for item in metadata])
        threshold_values = np.asarray([thresholds[item["task"]] for item in metadata])
        rmse_values = np.asarray([max(item["validation_rmse"], 1e-6) for item in metadata])
        for count in range(2, spec["max_count"] + 1):
            sample_count = 80000
            random_keys = rng.random((sample_count, len(pool)))
            candidate_indices = np.argpartition(random_keys, count - 1, axis=1)[:, :count]
            candidate_indices.sort(axis=1)
            candidate_indices = np.unique(candidate_indices, axis=0)
            candidate_positions = mutation_positions[candidate_indices]
            valid = np.ones(len(candidate_indices), dtype=bool)
            for left in range(count):
                for right in range(left + 1, count):
                    valid &= candidate_positions[:, left] != candidate_positions[:, right]
            valid &= (~previously_observed[candidate_indices]).any(axis=1)
            candidate_indices = candidate_indices[valid]
            signed_sums = margin_matrix[candidate_indices].sum(axis=1)
            raw_predictions = wt_values + directions * signed_sums
            valid = (
                (raw_predictions >= lower_bounds).all(axis=1)
                & (raw_predictions <= upper_bounds).all(axis=1)
                & (signed_sums >= threshold_values).all(axis=1)
            )
            candidate_indices = candidate_indices[valid]
            signed_sums = signed_sums[valid]
            standardized = signed_sums / rmse_values
            scores = standardized.min(axis=1)
            mean_scores = standardized.mean(axis=1)
            order = np.lexsort((-mean_scores, -scores))
            ordered = []
            used = set()
            for index in order:
                combo = [pool[value] for value in candidate_indices[index]]
                variant = canonical(",".join(combo))
                if variant in excluded or variant in used:
                    continue
                used.add(variant)
                novel_count = int((~previously_observed[candidate_indices[index]]).sum())
                ordered.append((variant, float(scores[index]), float(mean_scores[index]), novel_count))
                if len(ordered) >= PER_COUNT:
                    break
            for variant, score, mean_score, novel_count in ordered[:PER_COUNT]:
                output_rows.append({
                    "protein": spec["protein"],
                    "objective": objective,
                    "variant": variant,
                    "mutation_count": count,
                    "additive_steering_score": score,
                    "additive_mean_steering_score": mean_score,
                    "novel_single_substitution_count": novel_count,
                    "max_reliable_mutation_count": spec["max_count"],
                    "generation_method": "calibrated_in_domain_top2_steering",
                })
            print(objective, count, "eligible", int(valid.sum()), "selected", len(ordered), flush=True)

    raw = pd.DataFrame(output_rows)
    raw.to_csv(OUT / "calibrated_raw_proposals.csv.gz", index=False, compression="gzip")
    encoded = pd.concat(
        [encode_proposals(frame, protein) for protein, frame in raw.groupby("protein", sort=True)],
        ignore_index=True,
    )
    encoded.to_csv(OUT / "calibrated_variants.csv.gz", index=False, compression="gzip")
    unique = encoded[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id")
    objectives_by_id = encoded.groupby("variant_id").objective.apply(set)
    unique["need_dplm2_tem1"] = unique.variant_id.map(
        lambda value: "TEM1_Ni_activation" in objectives_by_id[value]
    )
    unique["is_wt"] = False
    wt_rows = []
    for protein in ("EYFP", "TEM1"):
        if not encoded.protein.eq(protein).any():
            continue
        wt, tokens, _ = reference(protein)
        wt_rows.append({
            "variant_id": hashlib.sha256((protein + "|" + wt).encode()).hexdigest()[:20],
            "protein": protein,
            "aa_sequence": wt,
            "saprot_sequence": " ".join(tokens),
            "need_dplm2_tem1": protein == "TEM1",
            "is_wt": True,
        })
    pd.concat([unique, pd.DataFrame(wt_rows)], ignore_index=True).to_csv(
        OUT / "calibrated_unique_variants.csv.gz", index=False, compression="gzip"
    )
    print({"proposals": len(raw), "unique": encoded.variant_id.nunique()})


def score():
    bank = HeadBank()
    predictions = bank.predict_stage("calibrated")
    proposals = pd.read_csv(OUT / "calibrated_variants.csv.gz")
    pred_index = predictions.set_index(["variant_id", "task", "model"])
    rows = []
    for objective, frame in proposals.groupby("objective", sort=True):
        spec = task_components()[objective]
        scored, _ = score_objective(frame, pred_index, objective, spec)
        scored = final_screen(scored, pred_index, spec)
        rows.append(scored)
    calibrated = pd.concat(rows, ignore_index=True)
    calibrated.to_csv(OUT / "calibrated_top2_scored.csv.gz", index=False, compression="gzip")

    frames = [
        pd.read_csv(OUT / "multipoint_top2_scored_all.csv.gz"),
        pd.read_csv(OUT / "metal_round2_top2_scored.csv.gz"),
        pd.read_csv(OUT / "ni_round3_top2_scored.csv.gz"),
        calibrated,
    ]
    combined = pd.concat(frames, ignore_index=True, sort=False).drop_duplicates(
        ["objective", "variant_id"], keep="last"
    )
    selected_rows = []
    counts = []
    for (objective, count), frame in combined.groupby(["objective", "mutation_count"], sort=True):
        strict = frame[frame.strict_pass].sort_values(
            ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
        )
        if len(strict):
            selected = strict.head(500); tier = "strict"
        elif frame.directional_pass.any():
            selected = frame[frame.directional_pass].sort_values(
                ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
            ).head(500); tier = "directional"
        else:
            selected = frame[frame.extended_directional_pass].sort_values(
                ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
            ).head(500); tier = "exploratory_extended_domain"
        selected_rows.append(selected)
        counts.append({
            "protein": frame.protein.iloc[0], "objective": objective, "mutation_count": count,
            "raw_proposals": len(frame), "directional_hits": int(frame.directional_pass.sum()),
            "extended_directional_hits": int(frame.extended_directional_pass.sum()),
            "strict_hits": int(frame.strict_pass.sum()), "exported": len(selected), "exported_tier": tier,
        })
    selected = pd.concat(selected_rows, ignore_index=True)
    selected.to_csv(OUT / "top2_steered_candidates_final.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "top2_steered_candidate_counts_final.csv", index=False)
    print({
        "calibrated_rows": len(calibrated), "calibrated_strict": int(calibrated.strict_pass.sum()),
        "final_exported": len(selected), "unique": selected.variant_id.nunique(),
    })
    print(pd.DataFrame(counts).groupby("objective").strict_hits.sum().to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "score"])
    args = parser.parse_args()
    prepare() if args.command == "prepare" else score()


if __name__ == "__main__":
    main()

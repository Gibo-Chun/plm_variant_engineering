"""Build targeted EYFP 25/30/35C combinations from non-decreasing single substitutions."""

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
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
OUT = BASE / "steering"
SINGLE_OUT = BASE / "candidates/by_task/single_condition"
TASKS = ("EYFP_temp_25_fitness", "EYFP_temp_30_fitness", "EYFP_temp_35_fitness")
PER_TASK_COUNT = 600

sys.path.insert(0, str(ROOT / "scripts"))
from crossvalidate_multimodel_high_activity_candidates import encode_proposals, observed_variants, reference
from generate_single_condition_candidates import canonical, experimental_data


def position(mutation):
    return int(re.search(r"\d+", mutation).group())


def main():
    scan = pd.read_csv(OUT / "single_scan_variants.csv.gz")
    scan = scan[scan.protein.eq("EYFP")].copy()
    predictions = pd.read_csv(SINGLE_OUT / "EYFP_25_30_35C_candidate_pool_predictions.csv.gz")
    _, bad, _ = experimental_data()
    existing = set(pd.read_csv(BASE / "candidates/multimodel_crossvalidated_high_activity_candidates.csv", usecols=["variant"]).variant.map(canonical))
    existing.update(pd.read_csv(OUT / "top2_steered_candidates_final_enriched.csv", usecols=["variant"]).variant.map(canonical))
    existing.update(observed_variants())
    rng = np.random.default_rng(20260724)
    rows = []

    for task in TASKS:
        pred = predictions[predictions.task.eq(task)].copy()
        wide = pred.pivot(index="variant_id", columns="model", values=["margin_vs_wt", "validation_rmse"])
        frame = scan.merge(wide["margin_vs_wt"], left_on="variant_id", right_index=True, how="inner")
        models = ["SaProt-650M", "DPLM-2-650M"]
        rmse = pred.groupby("model").validation_rmse.first()
        frame["known_bad"] = frame.variant.isin(bad[task])
        frame["minimum_standardized_margin"] = np.minimum(
            frame[models[0]] / rmse[models[0]], frame[models[1]] / rmse[models[1]]
        )
        frame["mean_standardized_margin"] = (
            frame[models[0]] / rmse[models[0]] + frame[models[1]] / rmse[models[1]]
        ) / 2
        eligible = frame[~frame.known_bad].copy()
        complementary = eligible[
            eligible.minimum_standardized_margin.gt(-0.75)
            & eligible.mean_standardized_margin.gt(-0.05)
        ].copy()
        if len(complementary) < 80:
            complementary = eligible.sort_values(
                ["mean_standardized_margin", "minimum_standardized_margin"], ascending=False
            ).head(160)
        else:
            complementary = complementary.sort_values(
                ["mean_standardized_margin", "minimum_standardized_margin"], ascending=False
            ).head(160)
        mutations = complementary.variant.tolist()
        weights = np.exp(
            np.clip(complementary.mean_standardized_margin.to_numpy() - complementary.mean_standardized_margin.max(), -20, 0)
        )
        weights /= weights.sum()
        margin_lookup = complementary.set_index("variant")[models].to_dict("index")
        proposals = {}
        for count in (2, 3, 4):
            draws = rng.choice(len(mutations), size=(80000, count), replace=True, p=weights)
            for indices in draws:
                chosen = [mutations[index] for index in indices]
                if len(set(chosen)) != count or len({position(value) for value in chosen}) != count:
                    continue
                variant = canonical(",".join(chosen))
                if variant in existing or variant in proposals:
                    continue
                margins = [sum(margin_lookup[value][model] for value in chosen) for model in models]
                standardized = [margins[index] / rmse[model] for index, model in enumerate(models)]
                score = min(standardized)
                mean_score = float(np.mean(standardized))
                if min(margins) <= 0.02 or mean_score <= 0:
                    continue
                proposals[variant] = {
                    "protein": "EYFP",
                    "objective": task,
                    "variant": variant,
                    "mutation_count": count,
                    "additive_minimum_standardized_margin": score,
                    "additive_mean_standardized_margin": mean_score,
                    "generation_method": "task_specific_nonbad_single_additive_steering",
                }
            ranked = sorted(
                (value for value in proposals.values() if value["mutation_count"] == count),
                key=lambda value: (value["additive_minimum_standardized_margin"], value["additive_mean_standardized_margin"]),
                reverse=True,
            )[:PER_TASK_COUNT]
            rows.extend(ranked)
        print(task, "single_pool", len(complementary), "proposals", sum(row["objective"] == task for row in rows), flush=True)

    raw = pd.DataFrame(rows).drop_duplicates(["objective", "variant"])
    raw.to_csv(OUT / "single_condition_midtemp_raw_proposals.csv.gz", index=False, compression="gzip")
    encoded = encode_proposals(raw, "EYFP")
    encoded.to_csv(OUT / "single_condition_midtemp_variants.csv.gz", index=False, compression="gzip")
    unique = encoded[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id")
    unique["is_wt"] = False
    wt, tokens, _ = reference("EYFP")
    wt_id = hashlib.sha256(("EYFP|" + wt).encode()).hexdigest()[:20]
    unique = pd.concat([unique, pd.DataFrame([{
        "variant_id": wt_id, "protein": "EYFP", "aa_sequence": wt,
        "saprot_sequence": " ".join(tokens), "is_wt": True,
    }])], ignore_index=True)
    unique.to_csv(OUT / "single_condition_midtemp_unique_variants.csv.gz", index=False, compression="gzip")
    print({"raw_rows": len(raw), "encoded_rows": len(encoded), "unique_sequences": len(unique) - 1})


if __name__ == "__main__":
    main()

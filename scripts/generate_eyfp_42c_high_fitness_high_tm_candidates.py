"""Generate strict EYFP candidates for high 42 C fitness and high Tm."""
from __future__ import annotations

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
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(REPO_ROOT)
PLM = ROOT.parent
BASE = ROOT / "output/conditioned_training"
TOP2 = BASE / "top2_16k"
OUT = BASE / "candidates/by_task/EYFP_42C_high_fitness_high_Tm_candidates.csv"
DATA = PLM / "test_data/conditioned_plm_benchmarks_v1/EYFP_temperature_fitness_long.csv"
RELIABILITY = BASE / "report/by_type/data/top2_mutation_count_spearman_by_task.csv"

FITNESS_TASK = "EYFP_temp_42_fitness"
TM_TASK = "EYFP_45C_adj_melting_temperature"
MODELS = ("SaProt-650M", "DPLM-2-650M")
MODEL_SLUGS = {"SaProt-650M": "saprot_650m", "DPLM-2-650M": "dplm2_650m"}
TASK_PREFIXES = {
    FITNESS_TASK: "42C_fitness",
    TM_TASK: "45C_adj_melting_temperature",
}

sys.path.insert(0, str(ROOT / "scripts"))
from generate_single_condition_candidates import (  # noqa: E402
    TRAINING_CACHE_PATHS,
    build_pool,
    candidate_matrix,
    canonical,
    mutation_count,
    reference_ids,
)


def selected_results():
    decisions = pd.read_csv(TOP2 / "top2_selected_training_size.csv")
    results = pd.read_csv(TOP2 / "top2_8k_16k_results.csv")
    selected = decisions.merge(
        results,
        left_on=["task", "model", "selected_train_size"],
        right_on=["task", "model", "train_size"],
        how="left",
        validate="one_to_one",
    )
    selected = selected[selected.task.isin((FITNESS_TASK, TM_TASK)) & selected.model.isin(MODELS)]
    if set(zip(selected.task, selected.model)) != {
        (task, model) for task in (FITNESS_TASK, TM_TASK) for model in MODELS
    }:
        raise RuntimeError("The four required EYFP top2 regression heads are unavailable")
    return selected.set_index(["task", "model"])


def fit_and_predict(pool, results):
    manifest = pd.read_csv(TOP2 / "conditioned_training_manifest_16k.csv.gz", low_memory=False)
    wt_id = reference_ids()["EYFP"]
    output = pool.copy().reset_index(drop=True)
    metadata = {}
    for model in MODELS:
        cache = np.load(TRAINING_CACHE_PATHS[model], allow_pickle=True)
        features = cache["embeddings"]
        lookup = {value: index for index, value in enumerate(cache["genotypes"].tolist())}
        candidate_x = candidate_matrix(model, output, wt_id)
        for task in (FITNESS_TASK, TM_TASK):
            result = results.loc[(task, model)]
            size = int(result.selected_train_size)
            train = manifest[
                manifest.task.eq(task) & manifest.split.eq("train") & manifest.train_rank.le(size)
            ]
            missing = set(train.variant_id) - set(lookup)
            if missing:
                raise RuntimeError(f"{task}/{model}: missing {len(missing)} training embeddings")
            train_x = features[[lookup[value] for value in train.variant_id]]
            head = make_pipeline(StandardScaler(), Ridge(alpha=float(result.best_alpha)))
            head.fit(train_x, train.label.to_numpy(np.float32))
            prediction = head.predict(candidate_x)
            prefix = TASK_PREFIXES[task]
            slug = MODEL_SLUGS[model]
            output[f"predicted_{prefix}_{slug}"] = prediction[:-1]
            output[f"predicted_WT_{prefix}_{slug}"] = float(prediction[-1])
            output[f"margin_{prefix}_vs_WT_{slug}"] = prediction[:-1] - float(prediction[-1])
            output[f"train_size_{prefix}_{slug}"] = size
            output[f"validation_RMSE_{prefix}_{slug}"] = float(result.validation_rmse)
            metadata[(task, model)] = {
                "wt": float(prediction[-1]),
                "rmse": float(result.validation_rmse),
            }
        del candidate_x, features, lookup, cache
    return output, metadata


def experimental_filters():
    source = pd.read_csv(DATA)
    source["mutation_count"] = source.genotype.map(mutation_count)
    source["variant"] = source.genotype.map(canonical)
    wt_tm = float(source.loc[source.genotype.eq("wild-type"), "adj_melting_temperature"].median())
    observed = set(source.loc[source.mutation_count.gt(0), "variant"])
    singles = source[
        source.condition_value.eq(42) & source.mutation_count.eq(1)
    ].drop_duplicates("variant")
    bad = set(singles.loc[singles.value.le(0) | singles.adj_melting_temperature.le(wt_tm), "variant"])
    observed_singles = set(singles.variant)
    return observed, observed_singles, bad, wt_tm


def label_bounds():
    manifest = pd.read_csv(TOP2 / "conditioned_training_manifest_16k.csv.gz", usecols=["task", "label"])
    result = {}
    for task in (FITNESS_TASK, TM_TASK):
        labels = manifest.loc[manifest.task.eq(task), "label"]
        lower, upper = float(labels.quantile(0.001)), float(labels.quantile(0.999))
        padding = 0.10 * (upper - lower)
        result[task] = (lower - padding, upper + padding)
    return result


def minimum_reliability_by_count():
    frame = pd.read_csv(RELIABILITY)
    frame = frame[frame.task.isin((FITNESS_TASK, TM_TASK))]
    return frame.groupby("mutation_count").spearman.min().to_dict()


def add_top2_summaries(frame):
    output = frame.copy()
    for task, prefix in TASK_PREFIXES.items():
        predicted = [f"predicted_{prefix}_{MODEL_SLUGS[model]}" for model in MODELS]
        predicted_wt = [f"predicted_WT_{prefix}_{MODEL_SLUGS[model]}" for model in MODELS]
        margins = [f"margin_{prefix}_vs_WT_{MODEL_SLUGS[model]}" for model in MODELS]
        for name, columns in (("predicted", predicted), ("predicted_WT", predicted_wt), ("margin", margins)):
            for statistic in ("min", "mean", "max"):
                output[f"{name}_{prefix}_top2_{statistic}"] = getattr(output[columns], statistic)(axis=1)
    return output


def validate_sequences(frame):
    fasta = PLM / "test_data/EYFP_pH_v1/WT-EYFP.fasta"
    wt = "".join(line.strip() for line in fasta.read_text().splitlines() if not line.startswith(">"))
    for row in frame.itertuples(index=False):
        expected = list(wt)
        for item in row.variant.split(","):
            match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", item)
            if not match:
                raise ValueError(f"Malformed mutation: {item}")
            old, position, new = match.group(1), int(match.group(2)), match.group(3)
            index = position + 5
            if wt[index] != old:
                raise ValueError(f"{row.variant}: {item} does not match EYFP WT")
            expected[index] = new
        if "".join(expected) != row.aa_sequence:
            raise ValueError(f"{row.variant}: full sequence does not match mutation notation")


def main():
    pool = build_pool()
    pool = pool[pool.protein.eq("EYFP") & pool.mutation_count.between(1, 4)].reset_index(drop=True)
    scored, head_metadata = fit_and_predict(pool, selected_results())
    observed, observed_singles, bad_singles, wt_tm = experimental_filters()
    bounds = label_bounds()
    rho = minimum_reliability_by_count()

    scored["known_bad_component_count"] = scored.variant.map(
        lambda value: sum(part in bad_singles for part in value.split(","))
    )
    scored["novel_single_substitution_count"] = scored.variant.map(
        lambda value: sum(part not in observed_singles for part in value.split(","))
    )
    scored["minimum_component_task_spearman"] = scored.mutation_count.map(rho)

    fitness_margins = [f"margin_42C_fitness_vs_WT_{MODEL_SLUGS[model]}" for model in MODELS]
    tm_margins = [f"margin_45C_adj_melting_temperature_vs_WT_{MODEL_SLUGS[model]}" for model in MODELS]
    standardized = []
    plausibility = []
    for task, prefix in TASK_PREFIXES.items():
        lower, upper = bounds[task]
        for model in MODELS:
            slug = MODEL_SLUGS[model]
            predicted = scored[f"predicted_{prefix}_{slug}"]
            margin = scored[f"margin_{prefix}_vs_WT_{slug}"]
            standardized.append(margin / head_metadata[(task, model)]["rmse"])
            plausibility.extend((predicted.ge(lower), predicted.le(upper)))
    scored["minimum_standardized_margin"] = pd.concat(standardized, axis=1).min(axis=1)
    scored["prediction_plausibility_pass"] = pd.concat(plausibility, axis=1).all(axis=1)
    scored["fitness_margin_min"] = scored[fitness_margins].min(axis=1)
    scored["tm_margin_min"] = scored[tm_margins].min(axis=1)

    masks = {
        "novel_variant_pass": ~scored.variant.isin(observed),
        "known_bad_component_pass": scored.known_bad_component_count.eq(0),
        "fitness_margin_pass": scored.fitness_margin_min.ge(0.05),
        "tm_margin_pass": scored.tm_margin_min.ge(1.0),
        "prediction_plausibility_pass": scored.prediction_plausibility_pass,
        "mutation_reliability_pass": scored.minimum_component_task_spearman.ge(0.50),
    }
    strict = np.logical_and.reduce(list(masks.values()))
    selected = add_top2_summaries(scored.loc[strict].copy())
    selected["protein"] = "EYFP"
    selected["objective"] = "EYFP_42C_high_fitness_high_Tm"
    selected["objective_description_zh"] = "EYFP 在 42°C 下同时具有高 fitness 和高熔解温度"
    selected["predicted_fitness_min"] = selected["predicted_42C_fitness_top2_min"]
    selected["predicted_tm_min"] = selected["predicted_45C_adj_melting_temperature_top2_min"]
    selected["experimental_wt_fitness"] = 0.0
    selected["experimental_wt_tm"] = wt_tm
    selected["strict_pass"] = True
    selected["selection_tier"] = "strict"
    selected["recommendation_status"] = "strict_top2_42C_fitness_and_Tm"
    selected["mutation_reliability_status"] = "recommended_all_component_tasks_rho_ge_0.50"
    selected["generation_method"] = "full_existing_EYFP_pool_top2_joint_rescreen"
    selected["prediction_source"] = "42C fitness 8k and Tm 16k frozen top2 Ridge heads"
    selected["source_score"] = selected.minimum_standardized_margin
    selected["concentration"] = ""
    selected = selected.sort_values(
        ["minimum_standardized_margin", "fitness_margin_min", "tm_margin_min", "mutation_count"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    validate_sequences(selected)
    preferred = [
        "protein", "objective", "variant", "mutation_count", "predicted_fitness_min",
        "fitness_margin_min", "predicted_tm_min", "tm_margin_min", "experimental_wt_fitness",
        "experimental_wt_tm", "minimum_standardized_margin", "minimum_component_task_spearman",
        "recommendation_status", "selection_tier", "objective_description_zh", "variant_id",
        "strict_pass", "mutation_reliability_status", "novel_single_substitution_count",
        "generation_method", "prediction_source", "source_score", "concentration", "aa_sequence",
    ]
    preferred += [column for column in selected if column.startswith(("predicted_", "margin_", "train_size_", "validation_RMSE_")) and column not in preferred]
    preferred = list(dict.fromkeys(preferred))
    selected[preferred + [column for column in selected if column not in preferred]].to_csv(OUT, index=False)

    funnel = {name: int(mask.sum()) for name, mask in masks.items()}
    print({
        "candidate_pool": len(scored),
        "strict_candidates": len(selected),
        "mutation_counts": selected.mutation_count.value_counts().sort_index().to_dict(),
        "output": str(OUT),
        **funnel,
    })


if __name__ == "__main__":
    main()

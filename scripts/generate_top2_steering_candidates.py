"""Top2 surrogate steering for novel single- and multi-condition variants."""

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
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PLM = Path(PLM_ROOT)
ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
TOP = BASE / "top2_16k"
OUT = BASE / "steering"
DATA = PLM / "test_data/conditioned_plm_benchmarks_v1"
MAX_PROPOSALS_PER_COUNT = 1000
MODELS = ("SaProt-650M", "DPLM-2-650M", "ESMC-600M")
_LABEL_QUANTILES = None

sys.path.insert(0, str(ROOT / "scripts"))
from crossvalidate_multimodel_high_activity_candidates import (
    canonical,
    encode_proposals,
    observed_variants,
    reference,
)


def task_components():
    result = {
        "EYFP_45C_high_fitness_high_Tm": {
            "protein": "EYFP",
            "components": [("EYFP_temp_45_fitness", 1), ("EYFP_45C_adj_melting_temperature", 1)],
            "max_count": 4,
            "kind": "eyfp_joint",
        },
        "TEM1_all_temperature_high_Vmax": {
            "protein": "TEM1",
            "components": [(f"TEM1_temp_{temperature}_log10Vmax_median", 1) for temperature in (20, 25, 30, 35, 40, 42)],
            "max_count": 6,
            "kind": "all_temperature_vmax",
        },
    }
    for temperature in (20, 25, 30, 35, 40, 42):
        result[f"TEM1_{temperature}C_high_Vmax_low_Km"] = {
            "protein": "TEM1",
            "components": [
                (f"TEM1_temp_{temperature}_log10Vmax_median", 1),
                (f"TEM1_temp_{temperature}_log10Km_median", -1),
            ],
            "max_count": 6,
            "kind": "temperature_vmax_km",
        }
    for ion in ("Fe", "Ni"):
        result[f"TEM1_{ion}_activation"] = {
            "protein": "TEM1",
            "components": [
                (f"TEM1_metal_{ion}_log10Vmax_median", 1),
                ("TEM1_metal_Noion_log10Vmax_median", -1),
            ],
            "safety_task": f"TEM1_metal_{ion}_log10Km_median",
            "ion": ion,
            "max_count": 6,
            "kind": "metal_activation",
        }
        result[f"TEM1_{ion}_inhibition"] = {
            "protein": "TEM1",
            "components": [
                ("TEM1_metal_Noion_log10Vmax_median", 1),
                (f"TEM1_metal_{ion}_log10Vmax_median", -1),
            ],
            "safety_task": f"TEM1_metal_{ion}_log10Km_median",
            "ion": ion,
            "max_count": 6,
            "kind": "metal_inhibition",
        }
    return result


def model_cache(model, protein, stage, candidate=False):
    if candidate:
        if model == "SaProt-650M":
            return OUT / f"{stage}_saprot_embeddings.npz"
        if model == "DPLM-2-650M":
            return OUT / f"{stage}_dplm2_{protein.lower()}_embeddings.npz"
        if model == "ESMC-600M" and protein == "TEM1":
            return OUT / f"{stage}_esmc600_tem1_embeddings.npz"
        raise KeyError((model, protein, stage))
    if model == "SaProt-650M":
        return TOP / "saprot_embeddings.npz"
    if model == "DPLM-2-650M" and protein == "EYFP":
        return TOP / "dplm2_embeddings.npz"
    if model == "DPLM-2-650M" and protein == "TEM1":
        return BASE / "dplm2_650m_tem1_embeddings.npz"
    if model == "ESMC-600M" and protein == "TEM1":
        return TOP / "esmc600_embeddings.npz"
    raise KeyError((model, protein))


class HeadBank:
    def __init__(self):
        self.manifest = pd.read_csv(TOP / "conditioned_training_manifest_16k.csv.gz", low_memory=False)
        decisions = pd.read_csv(TOP / "top2_selected_training_size.csv")
        needed = {task for spec in task_components().values() for task, _ in spec["components"]}
        needed |= {spec["safety_task"] for spec in task_components().values() if "safety_task" in spec}
        self.decisions = decisions[decisions.task.isin(needed)].copy()
        self.results = pd.read_csv(TOP / "top2_8k_16k_results.csv")
        self.training_caches = {}
        self.heads = {}

    def top2(self, task):
        return self.decisions[self.decisions.task.eq(task)].model.tolist()

    def fit(self, task, model_name):
        key = (task, model_name)
        if key in self.heads:
            return self.heads[key]
        decision = self.decisions[
            self.decisions.task.eq(task) & self.decisions.model.eq(model_name)
        ].iloc[0]
        size = int(decision.selected_train_size)
        result = self.results[
            self.results.task.eq(task)
            & self.results.model.eq(model_name)
            & self.results.train_size.eq(size)
        ].iloc[0]
        frame = self.manifest[self.manifest.task.eq(task)]
        protein = frame.protein.iloc[0]
        cache_key = (model_name, protein)
        if cache_key not in self.training_caches:
            cache = np.load(model_cache(model_name, protein, "", candidate=False), allow_pickle=True)
            self.training_caches[cache_key] = (
                cache["embeddings"],
                {value: index for index, value in enumerate(cache["genotypes"].tolist())},
            )
        features, lookup = self.training_caches[cache_key]
        train = frame[frame.split.eq("train") & frame.train_rank.le(size)]
        train_x = features[[lookup[value] for value in train.variant_id]]
        head = make_pipeline(StandardScaler(), Ridge(alpha=float(result.best_alpha)))
        head.fit(train_x, train.label.to_numpy(np.float32))
        self.heads[key] = {
            "head": head,
            "protein": protein,
            "train_size": size,
            "validation_rmse": float(result.validation_rmse),
            "best_alpha": float(result.best_alpha),
        }
        return self.heads[key]

    def predict_stage(self, stage):
        variants = pd.read_csv(OUT / f"{stage}_unique_variants.csv.gz")
        candidate_caches = {}
        rows = []
        for decision in self.decisions.itertuples(index=False):
            fitted = self.fit(decision.task, decision.model)
            protein = fitted["protein"]
            if not variants.protein.eq(protein).any():
                continue
            cache_key = (decision.model, protein)
            if cache_key not in candidate_caches:
                cache = np.load(model_cache(decision.model, protein, stage, candidate=True), allow_pickle=True)
                candidate_caches[cache_key] = (
                    cache["embeddings"],
                    {value: index for index, value in enumerate(cache["genotypes"].tolist())},
                )
            features, lookup = candidate_caches[cache_key]
            block = variants[variants.protein.eq(protein)].copy()
            available = block.variant_id.isin(lookup)
            block = block[available].copy()
            x = features[[lookup[value] for value in block.variant_id]]
            predictions = fitted["head"].predict(x)
            wt_mask = block.is_wt.to_numpy()
            if wt_mask.sum() != 1:
                raise RuntimeError(f"Expected one {protein} WT in {stage}/{decision.model}")
            wt_prediction = float(predictions[wt_mask][0])
            block = block.loc[~block.is_wt, ["variant_id", "protein"]].copy()
            block["task"] = decision.task
            block["model"] = decision.model
            block["train_size"] = fitted["train_size"]
            block["prediction"] = predictions[~wt_mask]
            block["wt_prediction"] = wt_prediction
            block["margin_vs_wt"] = block.prediction - wt_prediction
            block["validation_rmse"] = fitted["validation_rmse"]
            rows.append(block)
        result = pd.concat(rows, ignore_index=True)
        result.to_csv(OUT / f"{stage}_top2_predictions.csv.gz", index=False, compression="gzip")
        return result


def mutation_count(value):
    return str(value).count(",") + 1


def label_bounds(padding_fraction=.10):
    global _LABEL_QUANTILES
    if _LABEL_QUANTILES is None:
        manifest = pd.read_csv(
            TOP / "conditioned_training_manifest_16k.csv.gz", usecols=["task", "label"]
        )
        result = {}
        for task, frame in manifest.groupby("task"):
            lower = float(frame.label.quantile(.001))
            upper = float(frame.label.quantile(.999))
            result[task] = (lower, upper)
        _LABEL_QUANTILES = result
    return {
        task: (lower - padding_fraction * (upper - lower), upper + padding_fraction * (upper - lower))
        for task, (lower, upper) in _LABEL_QUANTILES.items()
    }


def canonical_source(value):
    return canonical(re.sub(r"([A-Z])_(\d+)_([A-Z])", r"\1\2\3", str(value)))


def experimental_single_sets():
    specs = task_components()
    result = {}
    eyfp = pd.read_csv(DATA / "EYFP_temperature_fitness_long.csv")
    eyfp["mutation_count"] = eyfp.genotype.map(lambda value: 0 if str(value) in {"wild-type", "negative"} else mutation_count(value))
    singles = eyfp[(eyfp.condition_value.eq(45)) & eyfp.mutation_count.eq(1)].drop_duplicates("genotype")
    singles["variant"] = singles.genotype.map(canonical_source)
    wt_tm = float(eyfp.loc[eyfp.genotype.eq("wild-type"), "adj_melting_temperature"].median())
    allowed = set(singles.loc[(singles.value.gt(0)) & singles.adj_melting_temperature.gt(wt_tm), "variant"])
    result["EYFP_45C_high_fitness_high_Tm"] = (set(singles.variant), allowed)

    temperature = pd.read_csv(DATA / "TEM1_temperature_kinetics_long.csv")
    temperature["variant"] = temperature.genotype.map(canonical_source)
    temperature["mutation_count"] = temperature.variant.map(mutation_count)
    temperature = temperature[temperature.mutation_count.eq(1)]
    source = pd.read_csv(PLM / "test_data/temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv")
    wt_vmax = source.groupby("Temperature").Vmax_WT.median()
    wt_km = source.groupby("Temperature").Km_WT.median()
    vmax = temperature[temperature.target.eq("log10Vmax_median")].pivot_table(index="variant", columns="condition_value", values="value")
    km = temperature[temperature.target.eq("log10Km_median")].pivot_table(index="variant", columns="condition_value", values="value")
    active = temperature.groupby(["variant", "condition_value"]).Sample.apply(lambda values: values.eq("Active").all()).unstack()
    all_observed = set(temperature.variant)
    all_allowed = set(vmax.index[vmax.gt(wt_vmax, axis=1).all(axis=1) & active.reindex(vmax.index).all(axis=1)])
    result["TEM1_all_temperature_high_Vmax"] = (all_observed, all_allowed)
    for condition in (20, 25, 30, 35, 40, 42):
        observed = set(vmax.index[vmax[condition].notna()]) | set(km.index[km[condition].notna()])
        allowed_mask = (
            vmax[condition].gt(wt_vmax[condition])
            & km[condition].lt(wt_km[condition])
            & active[condition].reindex(vmax.index).fillna(False)
        )
        result[f"TEM1_{condition}C_high_Vmax_low_Km"] = (observed, set(vmax.index[allowed_mask]))

    metal = pd.read_csv(PLM / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv")
    metal = metal[metal.mutations.eq(1)].copy()
    metal["variant"] = metal.genotype.map(canonical_source)
    vmax_metal = metal.pivot_table(index="variant", columns="Ion", values="log10Vmax_median")
    sample = metal.pivot_table(index="variant", columns="Ion", values="Sample", aggfunc="first")
    wt = metal.groupby("Ion").Vmax_WT.median()
    for ion in ("Fe", "Ni"):
        observed = set(metal.loc[metal.Ion.isin([ion, "Noion"]), "variant"])
        complete = vmax_metal[[ion, "Noion"]].notna().all(axis=1)
        activation = complete & vmax_metal[ion].gt(wt[ion]) & vmax_metal.Noion.lt(wt.Noion) & sample[ion].eq("Active")
        inhibition = complete & vmax_metal.Noion.gt(wt.Noion) & vmax_metal[ion].lt(wt[ion]) & sample.Noion.eq("Active")
        result[f"TEM1_{ion}_activation"] = (observed, set(vmax_metal.index[activation]))
        result[f"TEM1_{ion}_inhibition"] = (observed, set(vmax_metal.index[inhibition]))
    if set(result) != set(specs):
        raise RuntimeError(f"Experimental filter mismatch: {set(specs) - set(result)}")
    return result


def score_objective(variants, prediction_index, objective, spec):
    scored = variants.copy()
    normalized = []
    raw_signed = []
    component_columns = []
    plausibility = []
    extended_plausibility = []
    for task, direction in spec["components"]:
        for model in prediction_index.xs(task, level="task").index.get_level_values("model").unique():
            index = pd.MultiIndex.from_arrays(
                [scored.variant_id, np.repeat(task, len(scored)), np.repeat(model, len(scored))],
                names=["variant_id", "task", "model"],
            )
            block = prediction_index.loc[index]
            signed = direction * block.margin_vs_wt.to_numpy()
            lower, upper = label_bounds()[task]
            plausibility.append(block.prediction.to_numpy() >= lower)
            plausibility.append(block.prediction.to_numpy() <= upper)
            extended_lower, extended_upper = label_bounds(.50)[task]
            extended_plausibility.append(block.prediction.to_numpy() >= extended_lower)
            extended_plausibility.append(block.prediction.to_numpy() <= extended_upper)
            slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{task}_{model}").strip("_")
            scored[f"margin_{slug}"] = signed
            raw_signed.append(signed)
            normalized.append(signed / np.maximum(block.validation_rmse.to_numpy(), 1e-6))
            component_columns.append(f"margin_{slug}")
    scored["minimum_signed_margin"] = np.min(np.column_stack(raw_signed), axis=1)
    scored["minimum_standardized_margin"] = np.min(np.column_stack(normalized), axis=1)
    scored["mean_standardized_margin"] = np.mean(np.column_stack(normalized), axis=1)
    scored["prediction_plausibility_pass"] = np.column_stack(plausibility).all(axis=1)
    scored["prediction_extended_domain_pass"] = np.column_stack(extended_plausibility).all(axis=1)
    scored["top2_directional_unbounded"] = scored.minimum_signed_margin.gt(0)
    scored["top2_directional_pass"] = scored.top2_directional_unbounded & scored.prediction_plausibility_pass
    scored["top2_extended_directional_pass"] = scored.top2_directional_unbounded & scored.prediction_extended_domain_pass
    scored["objective"] = objective
    return scored, component_columns


def excluded_existing_variants():
    excluded = observed_variants()
    for path in (
        BASE / "candidates/multimodel_high_activity_encoded_proposals.csv.gz",
        BASE / "candidates/multimodel_high_activity_round2_encoded_proposals.csv.gz",
        BASE / "candidates/SaProt_screened_novel_strict_proposals.csv",
    ):
        if path.exists():
            frame = pd.read_csv(path, usecols=lambda column: column in {"variant", "source_category"})
            if "variant" in frame:
                excluded.update(frame.variant.map(canonical))
    return excluded


def generate_combinations(single_scores):
    specs = task_components()
    excluded = excluded_existing_variants()
    rng = np.random.default_rng(20260719)
    rows = []
    for objective, frame in single_scores.groupby("objective", sort=True):
        eligible = frame[frame.top2_directional_pass & ~frame.known_experimental_block].copy()
        eligible = eligible.sort_values(
            ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
        )
        pool = eligible.head(60)
        if len(pool) < 2:
            print(f"{objective}: only {len(pool)} eligible steering singles")
            continue
        mutations = pool.variant.tolist()
        utility = pool.set_index("variant").minimum_standardized_margin.to_dict()
        observed_single = pool.set_index("variant").previously_observed.to_dict()
        minimum_utility = min(utility.values())
        weights = np.asarray([max(utility[value] - minimum_utility + .02, .02) for value in mutations])
        weights /= weights.sum()
        for count in range(2, specs[objective]["max_count"] + 1):
            if count <= 3:
                candidates = combinations(mutations, count)
            else:
                sampled = set()
                for _ in range(80000):
                    sampled.add(tuple(rng.choice(mutations, count, replace=False, p=weights)))
                candidates = sampled
            ranked = []
            for combo in candidates:
                positions = [int(re.search(r"\d+", value).group()) for value in combo]
                if len(set(positions)) != count:
                    continue
                variant = canonical(",".join(combo))
                if variant in excluded:
                    continue
                novel_single_count = sum(not bool(observed_single[value]) for value in combo)
                if novel_single_count < 1:
                    continue
                score = sum(utility[value] for value in combo) / np.sqrt(count)
                ranked.append((variant, score, novel_single_count))
            ranked.sort(key=lambda value: value[1], reverse=True)
            used = set()
            for variant, score, novel_count in ranked:
                if variant in used:
                    continue
                used.add(variant)
                rows.append({
                    "protein": specs[objective]["protein"],
                    "objective": objective,
                    "variant": variant,
                    "mutation_count": count,
                    "additive_steering_score": score,
                    "novel_single_substitution_count": novel_count,
                    "max_reliable_mutation_count": specs[objective]["max_count"],
                    "generation_method": "top2_RMSE_normalized_maxmin_latent_steering",
                })
                if len(used) >= MAX_PROPOSALS_PER_COUNT:
                    break
    return pd.DataFrame(rows)


def prepare_multipoint():
    bank = HeadBank()
    predictions = bank.predict_stage("single_scan")
    scan = pd.read_csv(OUT / "single_scan_variants.csv.gz")
    pred_index = predictions.set_index(["variant_id", "task", "model"])
    experimental = experimental_single_sets()
    scored_rows = []
    for objective, spec in task_components().items():
        variants = scan[scan.protein.eq(spec["protein"])].copy()
        scored, _ = score_objective(variants, pred_index, objective, spec)
        observed, allowed = experimental[objective]
        scored["known_experimental_block"] = scored.variant.isin(observed - allowed)
        scored["experimentally_allowed_single"] = scored.variant.isin(allowed)
        scored_rows.append(scored)
    single_scores = pd.concat(scored_rows, ignore_index=True)
    single_scores.to_csv(OUT / "steering_single_scores.csv.gz", index=False, compression="gzip")
    raw = generate_combinations(single_scores)
    raw.to_csv(OUT / "multipoint_raw_proposals.csv.gz", index=False, compression="gzip")
    encoded = pd.concat(
        [encode_proposals(frame, protein) for protein, frame in raw.groupby("protein", sort=True)],
        ignore_index=True,
    )
    encoded.to_csv(OUT / "multipoint_variants.csv.gz", index=False, compression="gzip")
    unique = encoded[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id")
    objectives_by_id = encoded.groupby("variant_id").objective.apply(set)
    unique["need_dplm2_tem1"] = unique.variant_id.map(
        lambda value: any(name.startswith("TEM1_Fe_") or name.startswith("TEM1_Ni_") for name in objectives_by_id[value])
    )
    unique["is_wt"] = False
    wt_rows = []
    for protein in ("EYFP", "TEM1"):
        wt, tokens, _ = reference(protein)
        wt_rows.append({
            "variant_id": hashlib.sha256((protein + "|" + wt).encode()).hexdigest()[:20],
            "protein": protein,
            "aa_sequence": wt,
            "saprot_sequence": " ".join(tokens),
            "need_dplm2_tem1": protein == "TEM1",
            "is_wt": True,
        })
    unique = pd.concat([unique, pd.DataFrame(wt_rows)], ignore_index=True)
    unique.to_csv(OUT / "multipoint_unique_variants.csv.gz", index=False, compression="gzip")
    counts = raw.groupby(["protein", "objective", "mutation_count"]).size().rename("proposals").reset_index()
    counts.to_csv(OUT / "multipoint_raw_proposal_counts.csv", index=False)
    print({"single_score_rows": len(single_scores), "proposal_rows": len(raw), "unique_multipoint": encoded.variant_id.nunique()})
    print(counts.to_string(index=False))


def metal_endpoints():
    source = pd.read_csv(PLM / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv")
    result = {}
    for ion, frame in source.groupby("Ion"):
        result[ion] = {
            "wt_vmax": float(frame.Vmax_WT.iloc[0]),
            "inactive_vmax": float(frame.loc[frame.Sample.eq("Inactive"), "log10Vmax_median"].median()),
            "wt_km": float(frame.Km_WT.iloc[0]),
            "inactive_km": float(frame.loc[frame.Sample.eq("Inactive"), "log10Km_median"].median()),
        }
    return result


def final_screen(scored, pred_index, spec):
    scored = scored.copy()
    scored["km_safety_pass"] = True
    scored["km_minimum_safety_margin"] = np.nan
    if "safety_task" in spec:
        safety = []
        safety_plausibility = []
        task = spec["safety_task"]
        endpoints = metal_endpoints()[spec["ion"]]
        distance = endpoints["inactive_km"] - endpoints["wt_km"]
        for model in pred_index.xs(task, level="task").index.get_level_values("model").unique():
            index = pd.MultiIndex.from_arrays(
                [scored.variant_id, np.repeat(task, len(scored)), np.repeat(model, len(scored))],
                names=["variant_id", "task", "model"],
            )
            block = pred_index.loc[index]
            limit = block.wt_prediction.to_numpy() + .8 * distance
            safety.append(limit - block.prediction.to_numpy())
            lower, upper = label_bounds()[task]
            safety_plausibility.append(block.prediction.to_numpy() >= lower)
            safety_plausibility.append(block.prediction.to_numpy() <= upper)
        scored["km_minimum_safety_margin"] = np.min(np.column_stack(safety), axis=1)
        scored["km_safety_pass"] = (
            scored.km_minimum_safety_margin.gt(0)
            & np.column_stack(safety_plausibility).all(axis=1)
        )

    directional = scored.top2_directional_pass & scored.km_safety_pass
    extended_directional = scored.top2_extended_directional_pass & scored.km_safety_pass
    strict = directional.copy()
    if spec["kind"] == "eyfp_joint":
        fitness_columns = [column for column in scored if column.startswith("margin_EYFP_temp_45_fitness")]
        tm_columns = [column for column in scored if column.startswith("margin_EYFP_45C_adj_melting_temperature")]
        strict &= scored[fitness_columns].min(axis=1).ge(.05) & scored[tm_columns].min(axis=1).ge(1.0)
    elif spec["kind"] == "temperature_vmax_km":
        strict &= scored[[column for column in scored if column.startswith("margin_")]].min(axis=1).ge(.02)
    elif spec["kind"].startswith("metal_"):
        endpoints = metal_endpoints()
        ion = spec["ion"]
        ion_task = f"TEM1_metal_{ion}_log10Vmax_median"
        noion_task = "TEM1_metal_Noion_log10Vmax_median"
        ion_predictions = []
        noion_predictions = []
        ion_wt = []
        noion_wt = []
        for task, collection, wt_collection in (
            (ion_task, ion_predictions, ion_wt),
            (noion_task, noion_predictions, noion_wt),
        ):
            for model in pred_index.xs(task, level="task").index.get_level_values("model").unique():
                index = pd.MultiIndex.from_arrays(
                    [scored.variant_id, np.repeat(task, len(scored)), np.repeat(model, len(scored))],
                    names=["variant_id", "task", "model"],
                )
                block = pred_index.loc[index]
                collection.append(block.prediction.to_numpy())
                wt_collection.append(block.wt_prediction.to_numpy())
        ion_prediction = np.column_stack(ion_predictions)
        noion_prediction = np.column_stack(noion_predictions)
        ion_wt_prediction = np.column_stack(ion_wt)
        noion_wt_prediction = np.column_stack(noion_wt)
        if spec["kind"] == "metal_activation":
            noion_drop = .5 * (endpoints["Noion"]["wt_vmax"] - endpoints["Noion"]["inactive_vmax"])
            strict &= (ion_prediction - ion_wt_prediction).min(axis=1) >= .05
            strict &= (noion_wt_prediction - noion_prediction).min(axis=1) >= noion_drop
        else:
            ion_drop = .5 * (endpoints[ion]["wt_vmax"] - endpoints[ion]["inactive_vmax"])
            strict &= (noion_prediction - noion_wt_prediction).min(axis=1) >= .05
            strict &= (ion_wt_prediction - ion_prediction).min(axis=1) >= ion_drop
    scored["directional_pass"] = directional
    scored["extended_directional_pass"] = extended_directional
    scored["strict_pass"] = strict
    scored["selection_tier"] = np.where(
        strict,
        "strict",
        np.where(directional, "directional", np.where(extended_directional, "exploratory_extended_domain", "rejected")),
    )
    return scored


def score_final():
    bank = HeadBank()
    predictions = bank.predict_stage("multipoint")
    proposals = pd.read_csv(OUT / "multipoint_variants.csv.gz")
    pred_index = predictions.set_index(["variant_id", "task", "model"])
    scored_rows = []
    selected_rows = []
    counts = []
    for (objective, mutation_number), frame in proposals.groupby(["objective", "mutation_count"], sort=True):
        spec = task_components()[objective]
        scored, _ = score_objective(frame, pred_index, objective, spec)
        scored = final_screen(scored, pred_index, spec)
        scored_rows.append(scored)
        strict = scored[scored.strict_pass].sort_values(
            ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
        )
        if len(strict):
            selected = strict.head(500)
        else:
            selected = scored[scored.directional_pass].sort_values(
                ["minimum_standardized_margin", "mean_standardized_margin"], ascending=False
            ).head(500)
        selected_rows.append(selected)
        counts.append({
            "protein": frame.protein.iloc[0],
            "objective": objective,
            "mutation_count": mutation_number,
            "raw_proposals": len(frame),
            "directional_hits": int(scored.directional_pass.sum()),
            "strict_hits": int(scored.strict_pass.sum()),
            "exported": len(selected),
            "exported_tier": "strict" if len(strict) else "directional",
        })
    all_scored = pd.concat(scored_rows, ignore_index=True)
    selected = pd.concat(selected_rows, ignore_index=True)
    count_frame = pd.DataFrame(counts)
    all_scored.to_csv(OUT / "multipoint_top2_scored_all.csv.gz", index=False, compression="gzip")
    selected.to_csv(OUT / "top2_steered_candidates.csv", index=False)
    count_frame.to_csv(OUT / "top2_steered_candidate_counts.csv", index=False)
    print({"scored": len(all_scored), "exported": len(selected), "unique_exported": selected.variant_id.nunique()})
    print(count_frame.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare-multipoint", "score-final"])
    args = parser.parse_args()
    if args.command == "prepare-multipoint":
        prepare_multipoint()
    else:
        score_final()


if __name__ == "__main__":
    main()

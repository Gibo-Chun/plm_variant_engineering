"""Build high-activity single-mutant allowlists and bounded multipoint proposals."""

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
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from mutation_validation import filter_standard_substitution_rows, is_standard_substitution_variant
from scipy.stats import spearmanr


PLM = Path(PLM_ROOT)
ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
OUT = BASE / "candidates"
DATA = PLM / "test_data/conditioned_plm_benchmarks_v1"
MODELS = ("SaProt-650M", "DPLM-2-650M", "ESMC-600M")
THRESHOLD = 0.50
PER_COUNT = 500


def canonical(value):
    parts = re.sub(r"([A-Z])_(\d+)_([A-Z])", r"\1\2\3", str(value)).split(",")
    return ",".join(sorted(parts, key=lambda item: int(re.search(r"\d+", item).group())))


def mutation_count(value):
    value = str(value)
    return 0 if value.lower() in {"wt", "wild-type", "negative"} else value.count(",") + 1


def reliability_limits():
    predictions = pd.read_csv(BASE / "results/all_tasks_8k_validation_predictions.csv.gz")
    predictions["mutation_count"] = predictions.genotype.map(mutation_count)
    predictions["family"] = np.select([
        predictions.task.str.startswith("EYFP_pH"),
        predictions.task.str.startswith("EYFP_temp"),
        predictions.task.str.startswith("TEM1_temp") & predictions.task.str.contains("Vmax"),
        predictions.task.str.startswith("TEM1_temp") & predictions.task.str.contains("Cata"),
        predictions.task.str.startswith("TEM1_metal") & predictions.task.str.contains("Vmax"),
    ], ["EYFP_pH", "EYFP_temperature", "TEM1_temperature_Vmax", "TEM1_temperature_Cata", "TEM1_metal_Vmax"], default="other")
    rows = []
    for (family, task, model, count), frame in predictions[predictions.family.ne("other")].groupby(["family", "task", "model", "mutation_count"]):
        if len(frame) >= 50 and frame.label.nunique() >= 3:
            rows.append({"family": family, "task": task, "model": model, "mutation_count": count, "n": len(frame),
                         "spearman": spearmanr(frame.label, frame.prediction).statistic})
    by_task = pd.DataFrame(rows)
    summary = by_task.groupby(["family", "model", "mutation_count"]).agg(
        tasks=("task", "nunique"), n=("n", "sum"), mean_spearman=("spearman", "mean"),
        median_spearman=("spearman", "median"), minimum_spearman=("spearman", "min"),
    ).reset_index()
    limits = []
    for family, frame in summary.groupby("family"):
        maximum = 1; first_failed = np.nan
        for count in sorted(value for value in frame.mutation_count.unique() if value >= 2):
            block = frame[frame.mutation_count.eq(count)]
            if set(block.model) != set(MODELS) or block.median_spearman.min() < THRESHOLD:
                first_failed = count; break
            maximum = count
        limits.append({"family": family, "spearman_threshold": THRESHOLD, "max_reliable_mutation_count": maximum,
                       "first_failed_mutation_count": first_failed,
                       "rule": "stop before first count where any model median Spearman < 0.50"})
    by_task.to_csv(OUT / "mutation_count_validation_spearman_by_task.csv", index=False)
    summary.to_csv(OUT / "mutation_count_validation_spearman_summary.csv", index=False)
    limits = pd.DataFrame(limits)
    limits.to_csv(OUT / "mutation_count_reliability_limits.csv", index=False)
    return dict(zip(limits.family, limits.max_reliable_mutation_count.astype(int)))


def add_objective(rows, blacklist_rows, protein, objective, family, table, relevant_columns, thresholds, active_mask=None):
    if active_mask is None:
        active_mask = pd.Series(True, index=table.index)
    margins = pd.DataFrame({column: table[column] - thresholds[column] for column in relevant_columns})
    eligible = active_mask & margins.gt(0).all(axis=1)
    for variant in table.index[eligible]:
        rows.append({"protein": protein, "objective": objective, "family": family, "mutation": canonical(variant),
                     "minimum_single_margin": float(margins.loc[variant].min()), "mean_single_margin": float(margins.loc[variant].mean()),
                     "relevant_conditions": ",".join(map(str, relevant_columns)), "evidence": "experimentally_observed_single_mutant"})
    rejected = table.index[~eligible]
    for variant in rejected:
        reason = "inactive" if not bool(active_mask.loc[variant]) else "not_above_WT_in_every_relevant_condition"
        blacklist_rows.append({"protein": protein, "objective": objective, "mutation": canonical(variant), "exclusion_reason": reason})


def single_mutant_catalogs():
    allow, blocked = [], []
    filter_audits = []
    ph = pd.read_csv(DATA / "EYFP_pH_fitness_long.csv")
    ph, audit = filter_standard_substitution_rows(ph, "genotype", "EYFP_pH_fitness_long.csv")
    filter_audits.append(audit)
    ph = ph[ph.mutation_count.eq(1)].pivot_table(index="genotype", columns="condition_value", values="value", aggfunc="median")
    add_objective(allow, blocked, "EYFP", "EYFP_all_pH_high", "EYFP_pH", ph, [4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 9.5],
                  {value: 1.0 for value in ph.columns})
    acid_thresholds = {4.5: 1.10, 5.0: 1.10, 6.0: 1.0}
    add_objective(allow, blocked, "EYFP", "EYFP_strong_acid_high", "EYFP_pH", ph, [4.5, 5.0, 6.0], acid_thresholds)

    temperature = pd.read_csv(DATA / "TEM1_temperature_kinetics_long.csv")
    temperature, audit = filter_standard_substitution_rows(
        temperature, "genotype", "TEM1_temperature_kinetics_long.csv"
    )
    filter_audits.append(audit)
    temperature["mutation_count"] = temperature.genotype.str.count(",").add(1)
    temperature = temperature[temperature.mutation_count.eq(1)]
    source = pd.read_csv(PLM / "test_data/temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv")
    wt = {"log10Vmax_median": source.groupby("Temperature").Vmax_WT.median(),
          "log10Cata": source.groupby("Temperature").log10Cata_WT.median()}
    groups = {"low": [20, 25], "mid": [30, 35, 40], "high": [40, 42], "all": [20, 25, 30, 35, 40, 42]}
    family = {"log10Vmax_median": "TEM1_temperature_Vmax", "log10Cata": "TEM1_temperature_Cata"}
    label = {"log10Vmax_median": "Vmax", "log10Cata": "activity"}
    for target in ("log10Vmax_median", "log10Cata"):
        pivot = temperature[temperature.target.eq(target)].pivot_table(index="genotype", columns="condition_value", values="value")
        sample = temperature.drop_duplicates("genotype").set_index("genotype").Sample.eq("Active").reindex(pivot.index).fillna(False)
        for band, conditions in groups.items():
            add_objective(allow, blocked, "TEM1", f"TEM1_{band}_temperature_high_{label[target]}", family[target], pivot,
                          conditions, {value: wt[target][value] for value in conditions}, sample)

    metal = pd.read_csv(PLM / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv")
    metal = metal[(metal.genotype.ne("WT")) & metal.mutations.eq(1)].copy()
    metal, audit = filter_standard_substitution_rows(
        metal, "genotype", "TEM1_metal_v2/KV_g_filtered_withinactive.csv"
    )
    filter_audits.append(audit)
    for ion in ("Fe", "Ni"):
        block = metal[metal.Ion.eq(ion)].set_index("genotype")
        inactive_km = float(metal[(metal.Ion.eq(ion)) & metal.Sample.eq("Inactive")].log10Km_median.median())
        active = block.Sample.eq("Active") & block.log10Km_median.lt(inactive_km)
        add_objective(allow, blocked, "TEM1", f"TEM1_metal_{ion}_high_Vmax", "TEM1_metal_Vmax", block,
                      ["log10Vmax_median"], {"log10Vmax_median": float(block.Vmax_WT.iloc[0])}, active)
    allow = pd.DataFrame(allow).drop_duplicates(["objective", "mutation"])
    blocked = pd.DataFrame(blocked).drop_duplicates(["objective", "mutation"])
    allow.to_csv(OUT / "high_activity_single_mutation_allowlist.csv", index=False)
    blocked.to_csv(OUT / "inactive_or_decreasing_single_mutation_blacklist.csv", index=False)
    pd.concat(filter_audits, ignore_index=True).to_csv(
        OUT / "filtered_invalid_or_stop_single_mutations.csv", index=False
    )
    return allow, blocked


def observed_variants():
    result = set()
    for path in (DATA / "EYFP_pH_fitness_long.csv", DATA / "EYFP_temperature_fitness_long.csv",
                 DATA / "TEM1_temperature_kinetics_long.csv", DATA / "TEM1_metal_kinetics_long.csv"):
        frame = pd.read_csv(path, usecols=["genotype"])
        for value in frame.genotype.dropna():
            if is_standard_substitution_variant(value):
                result.add(canonical(value))
    return result


def sample_combinations(pool, count, rng, maximum=50000):
    if len(pool) < count:
        return []
    if count <= 3 and len(pool) <= 65:
        return combinations(pool, count)
    rows = set()
    attempts = min(maximum, max(PER_COUNT * 30, 8000))
    weights = np.arange(len(pool), 0, -1, dtype=float); weights /= weights.sum()
    for _ in range(attempts):
        choice = tuple(sorted(rng.choice(pool, size=count, replace=False, p=weights), key=lambda item: int(re.search(r"\d+", item).group())))
        rows.add(choice)
    return rows


def generate_combinations(allowlist, limits):
    observed = observed_variants(); rng = np.random.default_rng(20260717); rows = []
    for objective, frame in allowlist.groupby("objective"):
        family = frame.family.iloc[0]; max_count = limits[family]
        utility = frame.set_index("mutation").minimum_single_margin.to_dict()
        pool = frame.sort_values(["minimum_single_margin", "mean_single_margin"], ascending=False).mutation.tolist()[:65]
        for count in range(2, max_count + 1):
            proposals = []
            for combo in sample_combinations(pool, count, rng):
                positions = [int(re.search(r"\d+", mutation).group()) for mutation in combo]
                if len(set(positions)) != count:
                    continue
                variant = canonical(",".join(combo))
                if variant in observed:
                    continue
                effects = [utility[mutation] for mutation in combo]
                score = sum(effects) / np.sqrt(count)
                proposals.append((variant, score, min(effects)))
            proposals.sort(key=lambda value: (value[1], value[2]), reverse=True)
            used = set()
            for variant, score, weakest in proposals:
                if variant in used:
                    continue
                used.add(variant)
                rows.append({"protein": frame.protein.iloc[0], "objective": objective, "family": family, "variant": variant,
                             "mutation_count": count, "single_effect_score": score, "weakest_single_margin": weakest,
                             "max_reliable_mutation_count": max_count, "evidence": "recombined_only_from_high_activity_single_mutants"})
                if len(used) >= PER_COUNT:
                    break
    proposals = pd.DataFrame(rows)
    proposals.to_csv(OUT / "multimodel_high_activity_raw_proposals.csv.gz", index=False, compression="gzip")
    return proposals


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    limits = reliability_limits()
    allowlist, blacklist = single_mutant_catalogs()
    proposals = generate_combinations(allowlist, limits)
    summary = proposals.groupby(["protein", "objective", "mutation_count"]).size().rename("proposals").reset_index()
    summary.to_csv(OUT / "multimodel_high_activity_raw_proposal_counts.csv", index=False)
    print("Reliability limits:", json.dumps(limits, indent=2))
    print({"allowlist": len(allowlist), "blacklist": len(blacklist), "raw_proposals": len(proposals)})
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

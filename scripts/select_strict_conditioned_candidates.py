"""Build strict, WT-referenced candidates and transparent metal design proposals."""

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

from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from mutation_validation import filter_standard_substitution_rows


PLM = Path(PLM_ROOT)
DATA = PLM / "test_data/conditioned_plm_benchmarks_v1"
PH_RAW = Path("/home/admin1/program/structure_SAE/integrated_wetlab_sae/data/EYFP_pH")
METAL_RAW = Path("/home/admin1/program/structure_SAE/integrated_wetlab_sae/data/TEM1/v1")
METAL_KINETICS_RAW = PLM / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv"
TEM_RAW = PLM / "test_data/temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv"
OUT = OUTPUT_ROOT / "conditioned_training/candidates"
WT_TM = 76.66645931746
WT_ACTIVITY = 1.0
INACTIVE_ACTIVITY = 0.05
MAX_CANDIDATES = 500
FILTER_AUDITS = []


def filter_variants(frame, column, source):
    filtered, audit = filter_standard_substitution_rows(frame, column, source)
    if not audit.empty:
        FILTER_AUDITS.append(audit)
    return filtered


def canonical(value):
    mutations = re.sub(r"([A-Z])_(\d+)_([A-Z])", r"\1\2\3", str(value)).split(",")
    return ",".join(sorted(mutations, key=lambda item: int(re.search(r"\d+", item).group())))


def standard_score(series):
    return (series - series.mean()) / max(series.std(), 1e-8)


def take(frame, score, category, rule, evidence="experimentally_observed", n=MAX_CANDIDATES):
    result = frame.copy()
    result["score"] = score
    result["category"] = category
    result["selection_rule"] = rule
    result["evidence"] = evidence
    result["qualifies_strict"] = True
    return result.sort_values("score", ascending=False).head(n)


def build_baselines():
    rows = []
    for path in sorted(PH_RAW.glob("pH7_*_fitness.csv")):
        ph = float(re.search(r"pH7_(\d+(?:\.\d+)?)_fitness", path.stem).group(1))
        columns = list(pd.read_csv(path, nrows=0).columns)
        wt_index = next(index for index, name in enumerate(columns) if name.strip() == "WT")
        neg_index = next(index for index, name in enumerate(columns) if name.strip() == "Neg")
        rows.extend([
            {"protein": "EYFP", "assay": "pH", "condition": ph, "target": "fitness", "wt_value": 1.0, "inactive_value": 0.0,
             "baseline_status": "defined_by_normalization", "note": "Fitness=(Median-Neg)/(WT-Neg)"},
            {"protein": "EYFP", "assay": "pH", "condition": ph, "target": "median_signal", "wt_value": float(columns[wt_index + 1]),
             "inactive_value": float(columns[neg_index + 1]), "baseline_status": "measured_control_in_header", "note": path.name},
        ])
    for temperature in (15, 20, 25, 30, 35, 40, 42, 45):
        rows.append({"protein": "EYFP", "assay": "temperature_C", "condition": temperature, "target": "fitness", "wt_value": 0.0,
                     "inactive_value": -2.0, "baseline_status": "measured_control", "note": "wild-type and negative rows"})
    rows.append({"protein": "EYFP", "assay": "temperature_C", "condition": "all", "target": "adj_melting_temperature",
                 "wt_value": WT_TM, "inactive_value": np.nan, "baseline_status": "measured_wild_type", "note": "negative control is NA"})

    temperature = pd.read_csv(TEM_RAW)
    wt_columns = {"log10Km_median": "Km_WT", "log10Vmax_median": "Vmax_WT", "log10Cata": "log10Cata_WT"}
    for condition in sorted(temperature.Temperature.unique()):
        block = temperature[temperature.Temperature.eq(condition)]
        inactive = block.Sample.eq("Inactive")
        for target, wt_column in wt_columns.items():
            rows.append({"protein": "TEM1", "assay": "temperature_C", "condition": condition, "target": target,
                         "wt_value": float(block[wt_column].dropna().median()), "inactive_value": float(block.loc[inactive, target].median()),
                         "baseline_status": "measured_wild_type_and_inactive_median", "note": "inactive value is class median"})
    for path in sorted(METAL_RAW.glob("*.xlsx")):
        condition = path.stem.replace("Fe3+", "Fe").replace("Ni2+", "Ni")
        raw = pd.read_excel(path)
        wt_row = raw[raw.genotype.eq("WT")].iloc[0]
        rows.append({"protein": "TEM1", "assay": "metal_activity", "condition": condition, "target": "normalized_activity",
                     "wt_value": float(wt_row.ion_activity), "inactive_value": INACTIVE_ACTIVITY, "baseline_status": "measured_normalized_WT_and_defined_inactive_threshold",
                     "note": f"WT no-ion={wt_row.no_ion_activity:.6f}; WT ion={wt_row.ion_activity:.6f}; inactive threshold <=0.05"})
    metal_kinetics = pd.read_csv(METAL_KINETICS_RAW)
    for condition, block in metal_kinetics.groupby("Ion"):
        wt_row = block[block.genotype.eq("WT")].iloc[0]
        inactive = block.Sample.eq("Inactive")
        for target, wt_column in (("log10Km_median", "Km_WT"), ("log10Vmax_median", "Vmax_WT")):
            rows.append({"protein": "TEM1", "assay": "metal_kinetics_v2", "condition": condition, "target": target,
                         "wt_value": float(wt_row[wt_column]), "inactive_value": float(block.loc[inactive, target].median()),
                         "baseline_status": "measured_WT_and_inactive_median", "note": "Lower Km is better; higher Vmax is better"})
    return pd.DataFrame(rows)


def eyfp_candidates():
    ph = pd.read_csv(DATA / "EYFP_pH_fitness_long.csv")
    ph = filter_variants(ph, "genotype", "EYFP_pH_fitness_long.csv")
    ph["variant"] = ph.genotype.map(canonical)
    ph_values = ph.pivot_table(index="variant", columns="condition_value", values="value", aggfunc="median")
    ph_table = pd.DataFrame(index=ph_values.index)
    ph_table["min_pH_fitness"] = ph_values.min(axis=1)
    ph_table["mean_pH_fitness"] = ph_values.mean(axis=1)
    ph_table["min_acid_fitness"] = ph_values[[4.5, 5.0]].min(axis=1)
    ph_table["mean_neutral_basic_fitness"] = ph_values[[7.0, 8.0, 9.0, 9.5]].mean(axis=1)
    ph_table["max_neutral_basic_fitness"] = ph_values[[7.0, 8.0, 9.0, 9.5]].max(axis=1)
    for condition in ph_values:
        ph_table[f"fitness_pH_{condition:g}"] = ph_values[condition]

    temperature = pd.read_csv(DATA / "EYFP_temperature_fitness_long.csv")
    temperature = temperature[~temperature.genotype.isin(["wild-type", "negative"])].copy()
    temperature = filter_variants(
        temperature, "genotype", "EYFP_temperature_fitness_long.csv"
    )
    temperature["variant"] = temperature.genotype.map(canonical)
    fitness = temperature.pivot_table(index="variant", columns="condition_value", values="value", aggfunc="median")
    thermal = pd.DataFrame({"fitness_45C": fitness[45], "adj_tm": temperature.groupby("variant").adj_melting_temperature.median()})
    thermal["wt_fitness"] = 0.0; thermal["inactive_fitness"] = -2.0
    thermal["wt_adj_tm"] = WT_TM; thermal["inactive_adj_tm"] = np.nan

    outputs, counts = [], []
    mask = ph_values.gt(1.0).all(axis=1)
    selected = take(ph_table[mask], ph_table.loc[mask, "min_pH_fitness"], "EYFP_pH_all_above_WT",
                    "fitness at every measured pH > WT fitness (1.0)")
    selected["wt_primary"] = 1.0; selected["inactive_primary"] = 0.0
    outputs.append(selected); counts.append(("EYFP_pH_all_above_WT", int(mask.sum()), len(selected)))

    mask = ph_values.gt(1.05).all(axis=1)
    selected = take(ph_table[mask], ph_table.loc[mask, "min_pH_fitness"] - 1.05, "EYFP_all_pH_stringent_tolerance",
                    "fitness at every measured pH > 1.05 (at least 5% above WT)")
    selected["wt_primary"] = 1.0; selected["inactive_primary"] = 0.0
    outputs.append(selected); counts.append(("EYFP_all_pH_stringent_tolerance", int(mask.sum()), len(selected)))

    mask = (ph_table.min_acid_fitness > 1.10) & (ph_values[6.0] > 1.0)
    score = standard_score(ph_table.loc[mask, "min_acid_fitness"] - 1.10) + standard_score(ph_values.loc[mask, 6.0] - 1.0)
    selected = take(ph_table[mask], score, "EYFP_strong_acid_tolerance",
                    "pH 4.5 and 5 fitness > 1.10; adjacent pH 6 fitness > WT")
    selected["wt_primary"] = 1.0; selected["inactive_primary"] = 0.0
    outputs.append(selected); counts.append(("EYFP_strong_acid_tolerance", int(mask.sum()), len(selected)))

    mask = (ph_table.min_acid_fitness > 1.0) & (ph_table.max_neutral_basic_fitness < 0.20)
    score = ph_table.loc[mask, "min_acid_fitness"] - ph_table.loc[mask, "max_neutral_basic_fitness"]
    selected = take(ph_table[mask], score, "EYFP_acid_response_strict",
                    "pH 4.5/5 fitness > WT; every pH 7/8/9/9.5 fitness < 0.20")
    selected["wt_primary"] = 1.0; selected["inactive_primary"] = 0.0
    outputs.append(selected); counts.append(("EYFP_acid_response_strict", int(mask.sum()), len(selected)))

    mask = (ph_table.min_acid_fitness > 1.0) & (ph_table.mean_neutral_basic_fitness < 0.80)
    score = ph_table.loc[mask, "min_acid_fitness"] - ph_table.loc[mask, "mean_neutral_basic_fitness"]
    selected = take(ph_table[mask], score, "EYFP_acid_response_expanded",
                    "pH 4.5/5 fitness > WT; mean pH 7/8/9/9.5 fitness < 0.80")
    selected["wt_primary"] = 1.0; selected["inactive_primary"] = 0.0
    selected["qualifies_strict"] = False
    selected["evidence"] = "experimentally_observed_expanded_response"
    outputs.append(selected); counts.append(("EYFP_acid_response_expanded", int(mask.sum()), len(selected)))

    mask = (thermal.fitness_45C > 0.0) & (thermal.adj_tm > WT_TM)
    score = standard_score(thermal.loc[mask, "fitness_45C"] - 0.0) + standard_score(thermal.loc[mask, "adj_tm"] - WT_TM)
    selected = take(thermal[mask], score, "EYFP_45C_fitness_and_Tm_above_WT", "fitness_45C > 0 and adj_tm > 76.666459")
    selected["wt_primary"] = 0.0; selected["inactive_primary"] = -2.0
    selected["wt_secondary"] = WT_TM; selected["inactive_secondary"] = np.nan
    outputs.append(selected); counts.append(("EYFP_45C_fitness_and_Tm_above_WT", int(mask.sum()), len(selected)))

    joint = ph_table.join(thermal, how="inner")
    mask = (joint.mean_pH_fitness > 1.0) & (joint.fitness_45C > 0.0) & (joint.adj_tm > WT_TM)
    score = (standard_score(joint.loc[mask, "mean_pH_fitness"] - 1.0) + standard_score(joint.loc[mask, "fitness_45C"])
             + standard_score(joint.loc[mask, "adj_tm"] - WT_TM))
    selected = take(joint[mask], score, "EYFP_joint_fluorescence_and_thermostability",
                    "mean pH fitness > 1, fitness_45C > 0, and adj_tm > 76.666459")
    selected["wt_primary"] = 1.0; selected["inactive_primary"] = 0.0
    selected["wt_secondary"] = WT_TM; selected["inactive_secondary"] = np.nan
    outputs.append(selected); counts.append(("EYFP_joint_fluorescence_and_thermostability", int(mask.sum()), len(selected)))
    return pd.concat(outputs).reset_index(), counts


def temperature_baseline_maps():
    baselines = build_baselines()
    subset = baselines[(baselines.protein.eq("TEM1")) & (baselines.assay.eq("temperature_C"))]
    wt = {(row.target, int(row.condition)): row.wt_value for row in subset.itertuples()}
    inactive = {(row.target, int(row.condition)): row.inactive_value for row in subset.itertuples()}
    return wt, inactive


def tem1_temperature_candidates():
    data = pd.read_csv(DATA / "TEM1_temperature_kinetics_long.csv")
    data = filter_variants(data, "genotype", "TEM1_temperature_kinetics_long.csv")
    data["variant"] = data.genotype.map(canonical)
    pivots = {target: data[data.target.eq(target)].pivot_table(index="variant", columns="condition_value", values="value", aggfunc="median")
              for target in ("log10Km_median", "log10Vmax_median", "log10Cata")}
    wt, inactive = temperature_baseline_maps()
    outputs, counts = [], []

    def all_better(target, category, lower_is_better=False):
        pivot = pivots[target][[20, 35, 42]].dropna()
        margins = pd.DataFrame({condition: (wt[(target, condition)] - pivot[condition] if lower_is_better else pivot[condition] - wt[(target, condition)])
                                for condition in (20, 35, 42)})
        mask = margins.gt(0).all(axis=1)
        frame = pivot.loc[mask].rename(columns={condition: f"value_{condition}C" for condition in pivot.columns})
        for condition in (20, 35, 42):
            frame[f"wt_{condition}C"] = wt[(target, condition)]
            frame[f"inactive_{condition}C"] = inactive[(target, condition)]
        selected = take(frame, margins.loc[mask].min(axis=1), category,
                        f"{target} at 20/35/42C each {'<' if lower_is_better else '>'} its condition-specific WT")
        outputs.append(selected); counts.append((category, int(mask.sum()), len(selected)))

    all_better("log10Cata", "TEM1_high_catalytic_activity_all_temperatures")
    all_better("log10Vmax_median", "TEM1_high_Vmax_all_temperatures")
    all_better("log10Km_median", "TEM1_low_Km_all_temperatures", lower_is_better=True)

    cata = pivots["log10Cata"][[20, 35, 42]].dropna()
    for condition, others, label in ((20, (35, 42), "low"), (35, (20, 42), "mid"), (42, (20, 35), "high")):
        mask = ((cata[condition] > wt[("log10Cata", condition)])
                & (cata[others[0]] < wt[("log10Cata", others[0])])
                & (cata[others[1]] < wt[("log10Cata", others[1])]))
        frame = cata.loc[mask].rename(columns={value: f"value_{value}C" for value in cata.columns})
        for value in (20, 35, 42):
            frame[f"wt_{value}C"] = wt[("log10Cata", value)]
            frame[f"inactive_{value}C"] = inactive[("log10Cata", value)]
        score = ((cata.loc[mask, condition] - wt[("log10Cata", condition)])
                 - sum(cata.loc[mask, value] - wt[("log10Cata", value)] for value in others) / 2)
        category = f"TEM1_{label}_temperature_specific_activity"
        selected = take(frame, score, category,
                        f"log10Cata at {condition}C > WT; log10Cata at both other temperatures < WT")
        outputs.append(selected); counts.append((category, int(mask.sum()), len(selected)))

    for target, label, lower_is_better in (("log10Vmax_median", "Vmax", False), ("log10Km_median", "Km", True)):
        pivot = pivots[target]
        for condition in (20, 35, 42):
            mask = pivot[condition] < wt[(target, condition)] if lower_is_better else pivot[condition] > wt[(target, condition)]
            frame = pd.DataFrame({"candidate_value": pivot.loc[mask, condition]})
            frame["wt_primary"] = wt[(target, condition)]; frame["inactive_primary"] = inactive[(target, condition)]
            category = f"TEM1_{'low' if lower_is_better else 'high'}_{label}_{condition}C"
            score = frame.wt_primary - frame.candidate_value if lower_is_better else frame.candidate_value - frame.wt_primary
            selected = take(frame, score, category,
                            f"{target} at {condition}C {'<' if lower_is_better else '>'} WT ({wt[(target, condition)]:.6f})")
            outputs.append(selected); counts.append((category, int(mask.sum()), len(selected)))

    adjacent_groups = (("low", (20, 25)), ("mid", (30, 35, 40)), ("high", (40, 42)))
    for label, conditions in adjacent_groups:
        for target, objective, lower_is_better in (("log10Cata", "activity", False), ("log10Km_median", "low_Km", True)):
            pivot = pivots[target].dropna(subset=list(conditions))
            margins = pd.DataFrame({condition: (wt[(target, condition)] - pivot[condition] if lower_is_better else pivot[condition] - wt[(target, condition)])
                                    for condition in conditions})
            mask = margins.gt(0).all(axis=1)
            frame = pd.DataFrame(index=pivot.index[mask])
            for condition in conditions:
                frame[f"value_{condition}C"] = pivot.loc[mask, condition]
                frame[f"wt_{condition}C"] = wt[(target, condition)]
            category = f"TEM1_{label}_temperature_adjacent_confirmed_{objective}"
            selected = take(frame, margins.loc[mask].min(axis=1), category,
                            f"all adjacent temperatures {conditions} satisfy {'Km < WT' if lower_is_better else 'activity > WT'}")
            outputs.append(selected); counts.append((category, int(mask.sum()), len(selected)))
    return pd.concat(outputs).reset_index(), counts


def tem1_metal_kinetics_candidates():
    data = pd.read_csv(METAL_KINETICS_RAW)
    data = data[~data.genotype.eq("WT")].copy()
    data = filter_variants(data, "genotype", "TEM1_metal_v2/KV_g_filtered_withinactive.csv")
    data["variant"] = data.genotype.map(canonical)
    outputs, counts = [], []
    for ion, block in data.groupby("Ion"):
        active = block.Sample.eq("Active")
        wt_km = float(block.Km_WT.iloc[0]); wt_vmax = float(block.Vmax_WT.iloc[0])
        block = block.set_index("variant")
        active.index = block.index
        rules = [
            (f"TEM1_metal_kinetics_{ion}_low_Km", active & (block.log10Km_median < wt_km), wt_km - block.log10Km_median,
             f"Active and log10Km_median < WT ({wt_km:.6f})"),
            (f"TEM1_metal_kinetics_{ion}_high_Vmax", active & (block.log10Vmax_median > wt_vmax), block.log10Vmax_median - wt_vmax,
             f"Active and log10Vmax_median > WT ({wt_vmax:.6f})"),
        ]
        joint_mask = active & (block.log10Km_median < wt_km) & (block.log10Vmax_median > wt_vmax)
        joint_score = pd.Series(np.nan, index=block.index)
        joint_score.loc[joint_mask] = (standard_score(wt_km - block.loc[joint_mask, "log10Km_median"])
                                       + standard_score(block.loc[joint_mask, "log10Vmax_median"] - wt_vmax))
        rules.append((f"TEM1_metal_kinetics_{ion}_low_Km_high_Vmax", joint_mask, joint_score,
                      "Active, Km below WT, and Vmax above WT in the same ion condition"))
        for category, mask, score, rule in rules:
            selected = take(block.loc[mask], score.loc[mask] if hasattr(score, "loc") else score, category, rule)
            selected["wt_Km"] = wt_km; selected["wt_Vmax"] = wt_vmax
            outputs.append(selected); counts.append((category, int(mask.sum()), len(selected)))
    return pd.concat(outputs).reset_index(), counts


def metal_condition(path):
    return path.stem.replace("Fe3+", "Fe").replace("Ni2+", "Ni")


def metal_observed_candidates():
    outputs, counts = [], []
    for path in sorted(METAL_RAW.glob("*.xlsx")):
        condition = metal_condition(path)
        data = pd.read_excel(path).dropna(subset=["genotype", "no_ion_activity", "ion_activity"]).copy()
        wt_row = data[data.genotype.eq("WT")].iloc[0]
        data = data[~data.genotype.eq("WT")].copy()
        data = filter_variants(data, "genotype", f"TEM1/v1/{path.name}:observed")
        data["variant"] = data.genotype.map(canonical)
        data["delta_activity"] = data.ion_activity - data.no_ion_activity
        data["condition"] = condition
        data["wt_no_ion_activity"] = float(wt_row.no_ion_activity)
        data["wt_ion_activity"] = float(wt_row.ion_activity)
        data["inactive_threshold"] = INACTIVE_ACTIVITY
        rules = [
            ("strict_response", (data.no_ion_activity <= INACTIVE_ACTIVITY) & (data.ion_activity >= 1.05),
             "no-ion <= 0.05 and ion >= 1.05", data.delta_activity),
            ("strict_inhibition", (data.no_ion_activity >= 1.05) & (data.ion_activity <= INACTIVE_ACTIVITY),
             "no-ion >= 1.05 and ion <= 0.05", -data.delta_activity),
            ("WT_exceeding_enhancement", (data.ion_activity >= 1.05) & (data.delta_activity >= 0.10),
             "ion >= 1.05 and ion-minus-no-ion >= 0.10; not necessarily low without ion", data.delta_activity),
            ("low_baseline_strong_response", (data.no_ion_activity <= 0.50) & (data.delta_activity >= 0.25),
             "no-ion <= 0.50 and ion-minus-no-ion >= 0.25; may remain below WT", data.delta_activity),
            ("strong_inhibition_near_inactive", (data.no_ion_activity >= 0.80) & (data.ion_activity <= 0.20),
             "no-ion >= 0.80 and ion <= 0.20; relaxed from strict WT/inactive limits", -data.delta_activity),
        ]
        for label, mask, rule, score in rules:
            category = f"TEM1_{condition}_{label}"
            counts.append((category, int(mask.sum()), min(int(mask.sum()), MAX_CANDIDATES)))
            if not mask.any():
                continue
            selected = take(data.loc[mask], score.loc[mask], category, rule,
                            "experimentally_observed_strict" if label.startswith("strict") else "experimentally_observed_relaxed")
            selected["qualifies_strict"] = label.startswith("strict")
            outputs.append(selected)

        response_distance = np.maximum(data.no_ion_activity - INACTIVE_ACTIVITY, 0) + np.maximum(1.05 - data.ion_activity, 0)
        inhibition_distance = np.maximum(1.05 - data.no_ion_activity, 0) + np.maximum(data.ion_activity - INACTIVE_ACTIVITY, 0)
        for label, distance, rule in (
            ("nearest_to_strict_response", response_distance, "ranked distance to no-ion<=0.05 and ion>=1.05"),
            ("nearest_to_strict_inhibition", inhibition_distance, "ranked distance to no-ion>=1.05 and ion<=0.05"),
        ):
            category = f"TEM1_{condition}_{label}"
            selected = take(data, -distance, category, rule, "experimentally_observed_near_threshold")
            selected["qualifies_strict"] = False
            outputs.append(selected); counts.append((category, 0, len(selected)))
    return pd.concat(outputs, ignore_index=True), counts


def generate_mutation_proposals(names, coef_noion, coef_ion, intercept_noion, intercept_ion, observed, objective, rng):
    position = np.array([int(re.search(r"\d+", name).group()) for name in names])
    if objective == "response":
        utility = (coef_ion - coef_noion) + 0.5 * coef_ion - 0.25 * coef_noion
    else:
        utility = (coef_noion - coef_ion) + 0.5 * coef_noion - 0.25 * coef_ion
    pool = np.argsort(utility)[-140:]
    proposals = {}
    for count in range(2, 11):
        choices = rng.choice(pool, size=(35000, count), replace=True)
        for indices in choices:
            if len(set(position[indices])) != count:
                continue
            mutations = tuple(sorted(names[indices], key=lambda item: int(re.search(r"\d+", item).group())))
            variant = ",".join(mutations)
            if variant in observed or variant in proposals:
                continue
            predicted_noion = float(intercept_noion + coef_noion[indices].sum())
            predicted_ion = float(intercept_ion + coef_ion[indices].sum())
            if objective == "response":
                distance = max(predicted_noion - INACTIVE_ACTIVITY, 0) + max(1.05 - predicted_ion, 0)
                differential = predicted_ion - predicted_noion
                qualifies = predicted_noion <= INACTIVE_ACTIVITY and predicted_ion >= 1.05
            else:
                distance = max(1.05 - predicted_noion, 0) + max(predicted_ion - INACTIVE_ACTIVITY, 0)
                differential = predicted_noion - predicted_ion
                qualifies = predicted_noion >= 1.05 and predicted_ion <= INACTIVE_ACTIVITY
            score = differential - 4 * distance
            proposals[variant] = (score, predicted_noion, predicted_ion, qualifies, count, distance)
    rows = [{"variant": variant, "score": values[0], "predicted_no_ion_activity": values[1], "predicted_ion_activity": values[2],
             "qualifies_strict": values[3], "mutation_count": values[4], "distance_to_strict_region": values[5]}
            for variant, values in proposals.items()]
    return pd.DataFrame(rows).sort_values(["qualifies_strict", "score"], ascending=False).head(MAX_CANDIDATES)


def metal_model_proposals():
    proposals, metrics, counts = [], [], []
    for file_index, path in enumerate(sorted(METAL_RAW.glob("*.xlsx"))):
        condition = metal_condition(path)
        data = pd.read_excel(path).dropna(subset=["genotype", "no_ion_activity", "ion_activity"]).copy()
        wt_row = data[data.genotype.eq("WT")].iloc[0]
        data = data[~data.genotype.eq("WT")].copy()
        data = filter_variants(data, "genotype", f"TEM1/v1/{path.name}:model_training")
        text = data.genotype.str.replace(",", " ", regex=False)
        train, test = train_test_split(np.arange(len(data)), test_size=0.20, random_state=42)
        vectorizer = CountVectorizer(token_pattern=r"[^ ]+", binary=True, lowercase=False, min_df=5)
        x_train = vectorizer.fit_transform(text.iloc[train]); x_test = vectorizer.transform(text.iloc[test])
        for target in ("no_ion_activity", "ion_activity"):
            model = Ridge(alpha=10.0, solver="lsqr").fit(x_train, data[target].to_numpy()[train])
            prediction = model.predict(x_test); truth = data[target].to_numpy()[test]
            metrics.append({"condition": condition, "target": target, "n_train": len(train), "n_test": len(test),
                            "spearman": spearmanr(truth, prediction).statistic,
                            "rmse": mean_squared_error(truth, prediction) ** 0.5, "mae": mean_absolute_error(truth, prediction),
                            "model": "binary_mutation_Ridge_alpha10"})
        x_all = vectorizer.fit_transform(text)
        models = [Ridge(alpha=10.0, solver="lsqr").fit(x_all, data[target]) for target in ("no_ion_activity", "ion_activity")]
        names = np.array(vectorizer.get_feature_names_out())
        observed = set(data.genotype.map(canonical))
        for objective in ("response", "inhibition"):
            generated = generate_mutation_proposals(names, models[0].coef_, models[1].coef_, models[0].intercept_, models[1].intercept_,
                                                    observed, objective, np.random.default_rng(20260715 + file_index * 10 + (objective == "inhibition")))
            generated["condition"] = condition; generated["objective"] = objective
            generated["category"] = f"TEM1_{condition}_predicted_{objective}"
            generated["selection_rule"] = ("predicted no-ion<=0.05 and ion>=1.05" if objective == "response"
                                           else "predicted no-ion>=1.05 and ion<=0.05")
            generated["evidence"] = "additive_mutation_model_unvalidated"
            generated["wt_no_ion_activity"] = float(wt_row.no_ion_activity)
            generated["wt_ion_activity"] = float(wt_row.ion_activity)
            generated["inactive_threshold"] = INACTIVE_ACTIVITY
            proposals.append(generated)
            counts.append((generated.category.iloc[0], int(generated.qualifies_strict.sum()), len(generated)))
    return pd.concat(proposals, ignore_index=True), pd.DataFrame(metrics), counts


def main():
    FILTER_AUDITS.clear()
    OUT.mkdir(parents=True, exist_ok=True)
    baselines = build_baselines()
    eyfp, eyfp_counts = eyfp_candidates()
    tem1_temperature, temperature_counts = tem1_temperature_candidates()
    metal_kinetics, metal_kinetics_counts = tem1_metal_kinetics_candidates()
    metal_observed, metal_counts = metal_observed_candidates()
    metal_proposals, metal_metrics, proposal_counts = metal_model_proposals()
    counts = pd.DataFrame(eyfp_counts + temperature_counts + metal_kinetics_counts + metal_counts + proposal_counts,
                          columns=["category", "qualifying_count", "exported_count"])
    counts["strict_threshold_note"] = np.select(
        [counts.category.str.contains("predicted"), counts.category.str.contains("nearest_to_strict")],
        ["count is predicted strict hits; proposals are unvalidated",
         "zero strict hits; exported rows are the closest observed variants"],
        default="count is observed rows satisfying the category rule",
    )
    baselines.to_csv(OUT / "strict_baselines.csv", index=False)
    eyfp.to_csv(OUT / "EYFP_strict_observed_candidates.csv", index=False)
    tem1_temperature.to_csv(OUT / "TEM1_temperature_strict_observed_candidates.csv", index=False)
    metal_kinetics.to_csv(OUT / "TEM1_metal_kinetics_v2_strict_observed_candidates.csv", index=False)
    metal_observed.to_csv(OUT / "TEM1_metal_observed_candidates.csv", index=False)
    metal_proposals.to_csv(OUT / "TEM1_metal_unvalidated_model_proposals.csv", index=False)
    metal_metrics.to_csv(OUT / "TEM1_metal_proposal_model_metrics.csv", index=False)
    counts.to_csv(OUT / "strict_candidate_counts.csv", index=False)
    audit = pd.concat(FILTER_AUDITS, ignore_index=True) if FILTER_AUDITS else pd.DataFrame(
        columns=["source", "raw_variant", "filter_reason", "occurrence_rows"]
    )
    audit.to_csv(OUT / "filtered_invalid_or_stop_variants.csv", index=False)
    print(counts.to_string(index=False))
    print({"filtered_invalid_rows": int(audit.occurrence_rows.sum()), "filtered_unique_variants": len(audit)})


if __name__ == "__main__":
    main()

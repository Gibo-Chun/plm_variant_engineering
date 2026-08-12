"""Select experimentally grounded single- and multi-objective variant candidates."""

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
from itertools import combinations
import numpy as np
import pandas as pd

ROOT = Path(PLM_ROOT)
DATA = ROOT / "test_data/conditioned_plm_benchmarks_v1"
OUT = OUTPUT_ROOT / "conditioned_training/candidates"


def canonical(value):
    return ",".join(re.sub(r"([A-Z])_(\d+)_([A-Z])", r"\1\2\3", item) for item in str(value).split(","))


def zscore(series):
    return (series - series.mean()) / max(series.std(), 1e-8)


def top(frame, score, category, n=20):
    result = frame.assign(score=score, category=category).sort_values("score", ascending=False).head(n)
    return result


def eyfp_candidates():
    ph = pd.read_csv(DATA / "EYFP_pH_fitness_long.csv")
    ph["variant"] = ph.genotype.map(canonical)
    ph_pivot = ph.pivot_table(index="variant", columns="condition_value", values="value", aggfunc="median")
    ph_pivot["mean_pH_fitness"] = ph_pivot.mean(axis=1)
    ph_pivot["min_pH_fitness"] = ph_pivot[[4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 9.5]].min(axis=1)
    temp = pd.read_csv(DATA / "EYFP_temperature_fitness_long.csv")
    temp["variant"] = temp.genotype.map(canonical)
    fitness = temp.pivot_table(index="variant", columns="condition_value", values="value", aggfunc="median")
    tm = temp.groupby("variant").adj_melting_temperature.median().rename("adj_tm")
    table = ph_pivot.join(fitness[[42, 45]].rename(columns={42: "fitness_42C", 45: "fitness_45C"}), how="outer").join(tm)
    rows = [
        top(table.dropna(subset=["adj_tm", "fitness_45C"]), zscore(table.dropna(subset=["adj_tm", "fitness_45C"]).adj_tm) + zscore(table.dropna(subset=["adj_tm", "fitness_45C"]).fitness_45C), "high_thermostability"),
        top(table.dropna(subset=["mean_pH_fitness"]), table.dropna(subset=["mean_pH_fitness"]).mean_pH_fitness, "high_fluorescence_across_pH"),
    ]
    joint = table.dropna(subset=["adj_tm", "fitness_45C", "mean_pH_fitness"])
    rows.append(top(joint, zscore(joint.adj_tm) + zscore(joint.fitness_45C) + zscore(joint.mean_pH_fitness), "thermostability_and_fluorescence"))
    return pd.concat(rows).reset_index().rename(columns={"index": "variant"})


def tem1_candidates():
    temp = pd.read_csv(DATA / "TEM1_temperature_kinetics_long.csv")
    temp["variant"] = temp.genotype.map(canonical)
    cata = temp[temp.target.eq("log10Cata")].pivot_table(index="variant", columns="condition_value", values="value", aggfunc="median")
    vmax = temp[temp.target.eq("log10Vmax_median")].pivot_table(index="variant", columns="condition_value", values="value", aggfunc="median")
    km = temp[temp.target.eq("log10Km_median")].pivot_table(index="variant", columns="condition_value", values="value", aggfunc="median")
    core = cata[[20, 35, 42]].dropna()
    ranks = core.rank(pct=True)
    rows = [top(core, ranks.min(axis=1), "high_activity_all_temperatures")]
    for condition, others, name in ((20, [35, 42], "low_temperature_specific"), (35, [20, 42], "mid_temperature_specific"), (42, [20, 35], "high_temperature_specific")):
        rows.append(top(core, ranks[condition] - ranks[others].mean(axis=1), name))
    rows.extend([
        top(vmax[[20, 35, 42]].dropna(), vmax[[20, 35, 42]].dropna().rank(pct=True).mean(axis=1), "high_Vmax"),
        top(km[[20, 35, 42]].dropna(), -km[[20, 35, 42]].dropna().rank(pct=True).mean(axis=1), "low_Km"),
    ])
    metal = pd.read_csv(DATA / "TEM1_metal_kinetics_long.csv")
    metal["variant"] = metal.genotype.map(canonical)
    mp = metal.pivot_table(index="variant", columns=["target", "condition_value"], values="value", aggfunc="median")
    for ion in ("Fe", "Ni"):
        valid = mp.dropna(subset=[("log10Vmax_median", ion), ("log10Vmax_median", "Noion")])
        delta = valid[("log10Vmax_median", ion)] - valid[("log10Vmax_median", "Noion")]
        flat = pd.DataFrame(index=valid.index)
        flat[f"log10Vmax_{ion}"] = valid[("log10Vmax_median", ion)]
        flat["log10Vmax_Noion"] = valid[("log10Vmax_median", "Noion")]
        flat["delta_log10Vmax"] = delta
        rows.append(top(flat, delta, f"{ion}_responsive"))
        rows.append(top(flat, -delta, f"{ion}_inhibited"))
    return pd.concat(rows).reset_index().rename(columns={"index": "variant"})


def novel_recombinations(candidates, observed, per_category=30):
    outputs = []
    for category, group in candidates.groupby("category"):
        utility = {}
        for row in group.itertuples(index=False):
            for mutation in row.variant.split(","):
                utility.setdefault(mutation, []).append(float(row.score))
        utility = {mutation: float(np.mean(values)) for mutation, values in utility.items()}
        pool = sorted(utility, key=utility.get, reverse=True)[:30]
        proposals = []
        for count in (2, 3):
            for combo in combinations(pool, count):
                positions = [int(re.search(r"\d+", mutation).group()) for mutation in combo]
                if len(set(positions)) != count:
                    continue
                variant = ",".join(sorted(combo, key=lambda mutation: int(re.search(r"\d+", mutation).group())))
                if variant in observed:
                    continue
                score = sum(utility[mutation] for mutation in combo) / np.sqrt(count)
                proposals.append((variant, score, count))
        proposals.sort(key=lambda item: item[1], reverse=True)
        used = set()
        for variant, score, count in proposals:
            if variant in used:
                continue
            used.add(variant)
            outputs.append({"variant": variant, "category": category, "heuristic_score": score, "mutation_count": count, "evidence": "in_silico_recombination_unvalidated"})
            if len(used) >= per_category:
                break
    return pd.DataFrame(outputs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    eyfp = eyfp_candidates(); tem1 = tem1_candidates()
    eyfp.to_csv(OUT / "EYFP_candidates.csv", index=False)
    tem1.to_csv(OUT / "TEM1_candidates.csv", index=False)
    ph = pd.read_csv(DATA / "EYFP_pH_fitness_long.csv"); et = pd.read_csv(DATA / "EYFP_temperature_fitness_long.csv")
    eyfp_observed = set(ph.genotype.map(canonical)) | set(et.genotype.map(canonical))
    tt = pd.read_csv(DATA / "TEM1_temperature_kinetics_long.csv"); tm = pd.read_csv(DATA / "TEM1_metal_kinetics_long.csv")
    tem1_observed = set(tt.genotype.map(canonical)) | set(tm.genotype.map(canonical))
    eyfp_novel = novel_recombinations(eyfp, eyfp_observed)
    tem1_novel = novel_recombinations(tem1, tem1_observed)
    eyfp_novel.to_csv(OUT / "EYFP_novel_recombination_proposals.csv", index=False)
    tem1_novel.to_csv(OUT / "TEM1_novel_recombination_proposals.csv", index=False)
    print({"EYFP_observed": len(eyfp), "TEM1_observed": len(tem1), "EYFP_novel": len(eyfp_novel), "TEM1_novel": len(tem1_novel)})


if __name__ == "__main__":
    main()

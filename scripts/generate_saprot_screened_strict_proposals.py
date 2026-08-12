"""Generate novel local recombinations and screen them with 8k SaProt heads."""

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
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mutation_validation import filter_standard_substitution_rows


PLM = Path(PLM_ROOT)
ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
OUT = BASE / "candidates"
DATA = PLM / "test_data/conditioned_plm_benchmarks_v1"
MAX_RAW_PER_CATEGORY = 2500
MAX_EXPORT_PER_CATEGORY = 500

sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from saprot_temperature_benchmark import extract_embeddings, read_fasta
from utils.foldseek_util import get_struc_seq


def mutation_position(mutation):
    return int(re.search(r"\d+", mutation).group())


def canonical(value):
    mutations = re.sub(r"([A-Z])_(\d+)_([A-Z])", r"\1\2\3", str(value)).split(",")
    return ",".join(sorted(mutations, key=mutation_position))


def build_raw_proposals(candidates, observed, categories):
    rows = []
    for category in categories:
        group = candidates[candidates.category.eq(category)].sort_values("score", ascending=False).head(500)
        utility = {}
        for record in group.itertuples(index=False):
            for mutation in record.variant.split(","):
                utility.setdefault(mutation, []).append(float(record.score))
        utility = {mutation: float(np.mean(values)) for mutation, values in utility.items()}
        pool = sorted(utility, key=utility.get, reverse=True)[:50]
        proposals = []
        for count in (2, 3):
            for combo in combinations(pool, count):
                if len({mutation_position(mutation) for mutation in combo}) != count:
                    continue
                variant = ",".join(sorted(combo, key=mutation_position))
                if variant in observed:
                    continue
                score = sum(utility[mutation] for mutation in combo) / np.sqrt(count)
                proposals.append((variant, score, count))
        proposals.sort(key=lambda item: item[1], reverse=True)
        for variant, score, count in proposals[:MAX_RAW_PER_CATEGORY]:
            rows.append({"variant": variant, "source_category": category, "recombination_score": score, "mutation_count": count})
    return pd.DataFrame(rows)


def reference(protein):
    if protein == "EYFP":
        folder, fasta, cif, offset = PLM / "test_data/EYFP_pH_v1", "WT-EYFP.fasta", "wt-eyfp_model.cif", 6
    else:
        folder, fasta, cif, offset = PLM / "test_data/TEM1_metal_v1", "TEM1_WT.fasta", "tem1_wt_model.cif", 0
    wt = read_fasta(folder / fasta)
    structure = get_struc_seq(str(FOLDSEEK_BIN), str(folder / cif), ["A"], plddt_mask=True)["A"][2]
    tokens = [structure[index:index + 2] for index in range(0, len(structure), 2)]
    return wt, tokens, offset


def encode_proposals(frame, protein):
    wt, structure_tokens, offset = reference(protein)
    rows = []
    for record in frame.itertuples(index=False):
        aa = list(wt); tokens = structure_tokens.copy(); valid = True
        for mutation in record.variant.split(","):
            match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", mutation)
            source, position, destination = match.group(1), int(match.group(2)), match.group(3)
            index = position + offset - 1
            if not 0 <= index < len(wt) or wt[index] != source:
                valid = False; break
            aa[index] = destination; tokens[index] = destination + tokens[index][1]
        if not valid:
            continue
        sequence = "".join(aa)
        rows.append({**record._asdict(), "protein": protein, "aa_sequence": sequence,
                     "saprot_sequence": " ".join(tokens),
                     "variant_id": hashlib.sha256((protein + "|" + sequence).encode()).hexdigest()[:20]})
    result = pd.DataFrame(rows)
    if len(result) != len(frame):
        print(f"{protein}: dropped {len(frame) - len(result)} invalid recombinations")
    return result


def fit_heads_and_predict(proposals, tasks):
    manifest = pd.read_csv(BASE / "conditioned_training_manifest.csv.gz", low_memory=False)
    results = pd.read_csv(BASE / "results/all_conditioned_models_all_sizes.csv")
    cache = np.load(BASE / "saprot_650m_embeddings.npz", allow_pickle=True)
    lookup = {value: index for index, value in enumerate(cache["genotypes"].tolist())}
    features = cache["embeddings"]
    proposal_cache = np.load(OUT / "saprot_strict_proposal_embeddings.npz", allow_pickle=True)
    proposal_lookup = {value: index for index, value in enumerate(proposal_cache["genotypes"].tolist())}
    proposal_features = proposal_cache["embeddings"]
    wt_cache = np.load(OUT / "saprot_WT_reference_embeddings.npz", allow_pickle=True)
    wt_lookup = {value: index for index, value in enumerate(wt_cache["genotypes"].tolist())}
    wt_features = wt_cache["embeddings"]
    output = proposals.copy()
    wt_ids = {}
    for protein, fasta_path in (("EYFP", PLM / "test_data/EYFP_pH_v1/WT-EYFP.fasta"),
                                ("TEM1", PLM / "test_data/TEM1_metal_v1/TEM1_WT.fasta")):
        wt_sequence = read_fasta(fasta_path)
        wt_ids[protein] = hashlib.sha256((protein + "|" + wt_sequence).encode()).hexdigest()[:20]
    for task in tasks:
        frame = manifest[manifest.task.eq(task)]
        train = frame[frame.split.eq("train") & frame.train_rank.le(8000)]
        alpha = float(results[(results.model.eq("SaProt-650M")) & results.task.eq(task) & results.train_size.eq(8000)].best_alpha.iloc[0])
        train_x = features[[lookup[value] for value in train.variant_id]]
        head = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(train_x, train.label.to_numpy(np.float32))
        relevant = output.protein.eq(frame.protein.iloc[0])
        proposal_x = proposal_features[[proposal_lookup[value] for value in output.loc[relevant, "variant_id"]]]
        output.loc[relevant, f"pred_{task}"] = head.predict(proposal_x)
        wt_id = wt_ids[frame.protein.iloc[0]]
        output.loc[relevant, f"pred_WT_{task}"] = float(head.predict(wt_features[[wt_lookup[wt_id]]])[0])
        print(f"Predicted {task} for {relevant.sum():,} proposals", flush=True)
    return output


def positive_margin(values):
    return np.minimum.reduce(values)


def screen(proposals):
    outputs, counts = [], []
    for category, frame in proposals.groupby("source_category"):
        frame = frame.copy()
        if category == "EYFP_strong_acid_tolerance":
            margins = [frame["pred_EYFP_pH_4.5_fitness"] - frame["pred_WT_EYFP_pH_4.5_fitness"] - .10,
                       frame["pred_EYFP_pH_5_fitness"] - frame["pred_WT_EYFP_pH_5_fitness"] - .10,
                       frame["pred_EYFP_pH_6_fitness"] - frame["pred_WT_EYFP_pH_6_fitness"]]
        elif category == "EYFP_all_pH_stringent_tolerance":
            margins = [frame[f"pred_EYFP_pH_{condition}_fitness"] - frame[f"pred_WT_EYFP_pH_{condition}_fitness"] - .05
                       for condition in ("4.5", "5", "6", "7", "8", "9", "9.5")]
        elif category == "EYFP_acid_response_expanded":
            acid = np.minimum(frame["pred_EYFP_pH_4.5_fitness"] - frame["pred_WT_EYFP_pH_4.5_fitness"],
                              frame["pred_EYFP_pH_5_fitness"] - frame["pred_WT_EYFP_pH_5_fitness"])
            neutral_delta = pd.concat([frame[f"pred_EYFP_pH_{condition}_fitness"] - frame[f"pred_WT_EYFP_pH_{condition}_fitness"]
                                       for condition in ("7", "8", "9", "9.5")], axis=1).mean(axis=1)
            margins = [acid, -0.20 - neutral_delta]
        elif category == "TEM1_low_Km_all_temperatures":
            margins = [frame[f"pred_WT_TEM1_temp_{temp}_log10Km_median"] - frame[f"pred_TEM1_temp_{temp}_log10Km_median"]
                       for temp in (20, 35, 42)]
        elif category == "TEM1_high_Vmax_all_temperatures":
            margins = [frame[f"pred_TEM1_temp_{temp}_log10Vmax_median"] - frame[f"pred_WT_TEM1_temp_{temp}_log10Vmax_median"]
                       for temp in (20, 35, 42)]
        elif "adjacent_confirmed_activity" in category:
            label = category.split("_temperature_")[0].replace("TEM1_", "")
            temperatures = {"low": (20, 25), "mid": (30, 35, 40), "high": (40, 42)}[label]
            margins = [frame[f"pred_TEM1_temp_{temp}_log10Cata"] - frame[f"pred_WT_TEM1_temp_{temp}_log10Cata"]
                       for temp in temperatures]
        elif "metal_kinetics" in category and "low_Km_high_Vmax" in category:
            ion = category.split("metal_kinetics_")[1].split("_")[0]
            margins = [frame[f"pred_WT_TEM1_metal_{ion}_log10Km_median"] - frame[f"pred_TEM1_metal_{ion}_log10Km_median"],
                       frame[f"pred_TEM1_metal_{ion}_log10Vmax_median"] - frame[f"pred_WT_TEM1_metal_{ion}_log10Vmax_median"]]
        else:
            continue
        frame["minimum_predicted_margin"] = positive_margin([np.asarray(value) for value in margins])
        frame["predicted_strict_hit"] = frame.minimum_predicted_margin > 0
        frame["evidence"] = "SaProt-650M_8k_surrogate_unvalidated"
        frame["selection_rule"] = "all candidate-minus-model-predicted-WT objective margins > 0; adjacent conditions included"
        selected = frame.sort_values(["predicted_strict_hit", "minimum_predicted_margin", "recombination_score"], ascending=False).head(MAX_EXPORT_PER_CATEGORY)
        outputs.append(selected); counts.append({"category": category, "raw_proposals": len(frame),
                                                 "predicted_strict_hits": int(frame.predicted_strict_hit.sum()), "exported": len(selected)})
    return pd.concat(outputs, ignore_index=True), pd.DataFrame(counts)


def main():
    eyfp = pd.read_csv(OUT / "EYFP_strict_observed_candidates.csv")
    tem1_temp = pd.read_csv(OUT / "TEM1_temperature_strict_observed_candidates.csv")
    tem1_metal = pd.read_csv(OUT / "TEM1_metal_kinetics_v2_strict_observed_candidates.csv")
    eyfp_categories = ["EYFP_strong_acid_tolerance", "EYFP_all_pH_stringent_tolerance", "EYFP_acid_response_expanded"]
    tem1_categories = ["TEM1_low_Km_all_temperatures", "TEM1_high_Vmax_all_temperatures",
                       "TEM1_low_temperature_adjacent_confirmed_activity", "TEM1_mid_temperature_adjacent_confirmed_activity",
                       "TEM1_high_temperature_adjacent_confirmed_activity"]
    metal_categories = [f"TEM1_metal_kinetics_{ion}_low_Km_high_Vmax" for ion in ("Fe", "Ni", "Noion")]
    ph = pd.read_csv(DATA / "EYFP_pH_fitness_long.csv"); et = pd.read_csv(DATA / "EYFP_temperature_fitness_long.csv")
    tt = pd.read_csv(DATA / "TEM1_temperature_kinetics_long.csv"); tm = pd.read_csv(DATA / "TEM1_metal_kinetics_long.csv")
    ph, _ = filter_standard_substitution_rows(ph, "genotype", "EYFP_pH_fitness_long.csv")
    et = et[~et.genotype.isin(["wild-type", "negative"])].copy()
    et, _ = filter_standard_substitution_rows(et, "genotype", "EYFP_temperature_fitness_long.csv")
    tt, _ = filter_standard_substitution_rows(tt, "genotype", "TEM1_temperature_kinetics_long.csv")
    tm = tm[~tm.genotype.eq("WT")].copy()
    tm, _ = filter_standard_substitution_rows(tm, "genotype", "TEM1_metal_kinetics_long.csv")
    eyfp_observed = set(ph.genotype.map(canonical)) | set(et[~et.genotype.isin(["wild-type", "negative"])].genotype.map(canonical))
    tem1_observed = set(tt.genotype.map(canonical)) | set(tm[~tm.genotype.eq("WT")].genotype.map(canonical))
    raw_eyfp = build_raw_proposals(eyfp, eyfp_observed, eyfp_categories)
    raw_tem1 = build_raw_proposals(pd.concat([tem1_temp, tem1_metal], ignore_index=True, sort=False), tem1_observed,
                                   tem1_categories + metal_categories)
    encoded = pd.concat([encode_proposals(raw_eyfp, "EYFP"), encode_proposals(raw_tem1, "TEM1")], ignore_index=True)
    encoded = encoded.drop_duplicates(["protein", "variant_id", "source_category"])
    unique = encoded.drop_duplicates(["protein", "variant_id"])
    embedding_frame = unique.rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"})
    extract_embeddings(embedding_frame, ROOT / "weights/PLMs/SaProt_650M_AF2", OUT / "saprot_strict_proposal_embeddings.npz", batch_size=32)
    wt_rows = []
    for protein in ("EYFP", "TEM1"):
        wt, tokens, _ = reference(protein)
        variant_id = hashlib.sha256((protein + "|" + wt).encode()).hexdigest()[:20]
        wt_rows.append({"genotype": variant_id, "sequence": " ".join(tokens)})
    extract_embeddings(pd.DataFrame(wt_rows), ROOT / "weights/PLMs/SaProt_650M_AF2", OUT / "saprot_WT_reference_embeddings.npz", batch_size=2)
    pH_tasks = [f"EYFP_pH_{condition}_fitness" for condition in ("4.5", "5", "6", "7", "8", "9", "9.5")]
    temp_tasks = ([f"TEM1_temp_{temp}_{target}" for temp in (20, 25, 30, 35, 40, 42)
                   for target in ("log10Km_median", "log10Vmax_median", "log10Cata")])
    metal_tasks = [f"TEM1_metal_{ion}_{target}" for ion in ("Fe", "Ni", "Noion") for target in ("log10Km_median", "log10Vmax_median")]
    predicted = fit_heads_and_predict(encoded, pH_tasks + temp_tasks + metal_tasks)
    screened, counts = screen(predicted)
    screened.to_csv(OUT / "SaProt_screened_novel_strict_proposals.csv", index=False)
    counts.to_csv(OUT / "SaProt_screened_novel_strict_proposal_counts.csv", index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()

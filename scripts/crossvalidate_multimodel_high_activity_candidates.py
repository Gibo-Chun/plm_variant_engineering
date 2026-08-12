"""Encode and cross-validate multipoint candidates with three frozen PLMs.

The workflow is intentionally split into prepare/extract/predict stages because
SaProt, DPLM2, and ESMC use different conda environments. All regression heads
reuse the fixed 8k manifest splits and the previously selected Ridge alpha.
"""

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
OUT = BASE / "candidates"
MODEL_NAMES = {
    "saprot": "SaProt-650M",
    "dplm2": "DPLM-2-650M",
    "esmc600": "ESMC-600M",
}
MODEL_SLUGS = {value: key for key, value in MODEL_NAMES.items()}
ROUND2_PER_COUNT = 2000


def reference(protein):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    from saprot_temperature_benchmark import read_fasta
    from utils.foldseek_util import get_struc_seq

    if protein == "EYFP":
        folder, fasta, cif, offset = PLM / "test_data/EYFP_pH_v1", "WT-EYFP.fasta", "wt-eyfp_model.cif", 6
    else:
        folder, fasta, cif, offset = PLM / "test_data/TEM1_metal_v1", "TEM1_WT.fasta", "tem1_wt_model.cif", 0
    wt = read_fasta(folder / fasta)
    structure = get_struc_seq(
        str(FOLDSEEK_BIN),
        str(folder / cif),
        ["A"],
        plddt_mask=True,
    )["A"][2]
    tokens = [structure[index:index + 2] for index in range(0, len(structure), 2)]
    if len(tokens) != len(wt):
        raise ValueError(f"{protein}: structure length {len(tokens)} != WT length {len(wt)}")
    return wt, tokens, offset


def encode_proposals(frame, protein):
    wt, structure_tokens, offset = reference(protein)
    rows = []
    for record in frame.itertuples(index=False):
        aa = list(wt)
        tokens = structure_tokens.copy()
        for mutation in record.variant.split(","):
            match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", mutation)
            if not match:
                raise ValueError(f"Malformed mutation: {mutation}")
            source, position, destination = match.group(1), int(match.group(2)), match.group(3)
            index = position + offset - 1
            if not 0 <= index < len(wt) or wt[index] != source:
                raise ValueError(
                    f"{protein} {record.variant}: {mutation} does not match WT at zero-based index {index}"
                )
            aa[index] = destination
            tokens[index] = destination + tokens[index][1]
        sequence = "".join(aa)
        rows.append({
            **record._asdict(),
            "aa_sequence": sequence,
            "saprot_sequence": " ".join(tokens),
            "variant_id": hashlib.sha256((protein + "|" + sequence).encode()).hexdigest()[:20],
        })
    return pd.DataFrame(rows)


def prepare():
    raw = pd.read_csv(OUT / "multimodel_high_activity_raw_proposals.csv.gz")
    encoded = pd.concat(
        [encode_proposals(frame, protein) for protein, frame in raw.groupby("protein", sort=True)],
        ignore_index=True,
    )
    if len(encoded) != len(raw):
        raise RuntimeError(f"Encoded {len(encoded):,} of {len(raw):,} proposals")
    encoded.to_csv(OUT / "multimodel_high_activity_encoded_proposals.csv.gz", index=False, compression="gzip")

    unique = encoded[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates()
    if unique.variant_id.duplicated().any():
        raise RuntimeError("A variant_id maps to multiple protein sequences")
    wt_rows = []
    for protein in ("EYFP", "TEM1"):
        wt, tokens, _ = reference(protein)
        wt_rows.append({
            "variant_id": hashlib.sha256((protein + "|" + wt).encode()).hexdigest()[:20],
            "protein": protein,
            "aa_sequence": wt,
            "saprot_sequence": " ".join(tokens),
            "is_wt": True,
        })
    unique["is_wt"] = False
    unique = pd.concat([unique, pd.DataFrame(wt_rows)], ignore_index=True)
    unique.to_csv(OUT / "multimodel_high_activity_unique_variants.csv.gz", index=False, compression="gzip")
    print(f"Encoded {len(encoded):,} proposal rows into {len(unique) - 2:,} unique candidates plus two WT references")


def canonical(value):
    return ",".join(sorted(str(value).split(","), key=lambda item: int(re.search(r"\d+", item).group())))


def observed_variants():
    data = PLM / "test_data/conditioned_plm_benchmarks_v1"
    observed = set()
    for name in (
        "EYFP_pH_fitness_long.csv",
        "EYFP_temperature_fitness_long.csv",
        "TEM1_temperature_kinetics_long.csv",
        "TEM1_metal_kinetics_long.csv",
    ):
        frame = pd.read_csv(data / name, usecols=["genotype"])
        for value in frame.genotype.dropna():
            if str(value) not in {"WT", "wild-type", "negative"} and re.search(r"\d+", str(value)):
                normalized = re.sub(r"([A-Z])_(\d+)_([A-Z])", r"\1\2\3", str(value))
                observed.add(canonical(normalized))
    return observed


def prepare_round2():
    scored = pd.read_csv(OUT / "multimodel_crossvalidated_scored_proposals.csv.gz")
    allowlist = pd.read_csv(OUT / "high_activity_single_mutation_allowlist.csv")
    round1 = pd.read_csv(OUT / "multimodel_high_activity_encoded_proposals.csv.gz")
    rng = np.random.default_rng(20260718)
    output_rows = []
    observed = observed_variants()
    existing_by_objective = {
        objective: set(frame.variant.map(canonical))
        for objective, frame in round1.groupby("objective")
    }
    for objective, objective_allowlist in allowlist.groupby("objective", sort=True):
        objective_scored = scored[scored.objective.eq(objective)].copy()
        if objective_scored.empty:
            continue
        mutation_rows = []
        for row in objective_scored.itertuples(index=False):
            for mutation in row.variant.split(","):
                mutation_rows.append({
                    "mutation": mutation,
                    "outcome": row.minimum_crossmodel_vmax_or_activity_margin,
                    "hit": row.passes_three_model_consensus,
                })
        mutation_scores = pd.DataFrame(mutation_rows).groupby("mutation").agg(
            uses=("outcome", "size"),
            mean_outcome=("outcome", "mean"),
            maximum_outcome=("outcome", "max"),
            consensus_rate=("hit", "mean"),
        )
        experimental = objective_allowlist.set_index("mutation").minimum_single_margin
        mutation_scores = mutation_scores.join(experimental.rename("experimental_margin"), how="outer").fillna(0)
        exp_scale = max(float(mutation_scores.experimental_margin.std()), 1e-6)
        mutation_scores["priority"] = (
            mutation_scores.mean_outcome
            + 0.35 * mutation_scores.maximum_outcome
            + 0.75 * mutation_scores.consensus_rate
            + 0.15 * mutation_scores.experimental_margin / exp_scale
            + 0.02 * np.log1p(mutation_scores.uses)
        )
        mutation_scores = mutation_scores.sort_values("priority", ascending=False)
        pool = mutation_scores.head(50).index.tolist()
        priority = mutation_scores.priority.to_dict()
        weights = np.asarray([max(priority[value] - mutation_scores.priority.min() + 0.05, 0.05) for value in pool])
        weights /= weights.sum()
        maximum = int(objective_scored.max_reliable_mutation_count.iloc[0])
        existing = existing_by_objective[objective] | observed

        for count in range(2, maximum + 1):
            candidates = set()
            if count <= 3:
                candidates.update(combinations(pool, count))
            else:
                for _ in range(100000):
                    choice = rng.choice(pool, size=count, replace=False, p=weights)
                    candidates.add(tuple(choice))

            if count > 2:
                seeds = objective_scored[objective_scored.mutation_count.eq(count - 1)].sort_values(
                    ["passes_three_model_consensus", "minimum_crossmodel_vmax_or_activity_margin"],
                    ascending=False,
                ).head(400)
                for seed in seeds.variant:
                    base = seed.split(",")
                    for mutation in pool:
                        candidates.add(tuple(base + [mutation]))

            ranked = []
            for combo in candidates:
                variant = canonical(",".join(set(combo)))
                mutations = variant.split(",")
                if len(mutations) != count:
                    continue
                positions = [int(re.search(r"\d+", mutation).group()) for mutation in mutations]
                if len(set(positions)) != count or variant in existing:
                    continue
                score = sum(priority.get(mutation, 0.0) for mutation in mutations) / np.sqrt(count)
                ranked.append((variant, score))
            ranked.sort(key=lambda item: item[1], reverse=True)
            for variant, score in ranked[:ROUND2_PER_COUNT]:
                output_rows.append({
                    "protein": objective_allowlist.protein.iloc[0],
                    "objective": objective,
                    "family": objective_allowlist.family.iloc[0],
                    "variant": variant,
                    "mutation_count": count,
                    "single_effect_score": score,
                    "weakest_single_margin": min(experimental.get(mutation, 0.0) for mutation in variant.split(",")),
                    "max_reliable_mutation_count": maximum,
                    "evidence": "round2_three_model_guided_recombination_of_experimental_high_activity_singles",
                    "generation_round": 2,
                })
            existing.update(variant for variant, _ in ranked[:ROUND2_PER_COUNT])

    raw_round2 = pd.DataFrame(output_rows).drop_duplicates(["objective", "variant"])
    raw_round2.to_csv(OUT / "multimodel_high_activity_round2_raw_proposals.csv.gz", index=False, compression="gzip")
    encoded_round2 = pd.concat(
        [encode_proposals(frame, protein) for protein, frame in raw_round2.groupby("protein", sort=True)],
        ignore_index=True,
    )
    encoded_round2.to_csv(OUT / "multimodel_high_activity_round2_encoded_proposals.csv.gz", index=False, compression="gzip")

    old_unique = pd.read_csv(OUT / "multimodel_high_activity_unique_variants.csv.gz")
    wt_rows = old_unique[old_unique.is_wt].copy()
    round1_unique = round1[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates()
    round1_unique["is_wt"] = False
    new_unique = encoded_round2[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates()
    new_unique["is_wt"] = False
    combined = pd.concat([round1_unique, new_unique, wt_rows], ignore_index=True).drop_duplicates("variant_id", keep="first")
    combined.to_csv(OUT / "multimodel_high_activity_unique_variants.csv.gz", index=False, compression="gzip")
    counts = raw_round2.groupby(["protein", "objective", "mutation_count"]).size().rename("round2_proposals").reset_index()
    counts.to_csv(OUT / "multimodel_high_activity_round2_raw_proposal_counts.csv", index=False)
    print(f"Round 2: {len(raw_round2):,} proposal rows, {encoded_round2.variant_id.nunique():,} unique sequences")
    print(counts.to_string(index=False))


def cache_complete(path, expected_ids):
    if not path.exists():
        return False
    cache = np.load(path, allow_pickle=True)
    return cache["genotypes"].tolist() == expected_ids


def save_combined_cache(parts, path, expected_ids):
    all_embeddings = np.concatenate([part["embeddings"] for part in parts])
    all_ids = np.concatenate([part["genotypes"] for part in parts])
    lookup = {value: index for index, value in enumerate(all_ids.tolist())}
    embeddings = all_embeddings[[lookup[value] for value in expected_ids]]
    ids = np.asarray(expected_ids)
    np.savez_compressed(path, embeddings=embeddings.astype(np.float32), genotypes=ids)
    print(f"Wrote {path}: {embeddings.shape}")


def merge_incremental_cache(old_path, new_path, expected_ids):
    if not old_path.exists():
        new = np.load(new_path, allow_pickle=True)
        lookup = {value: index for index, value in enumerate(new["genotypes"].tolist())}
        result = new["embeddings"][[lookup[value] for value in expected_ids]]
        np.savez_compressed(old_path, embeddings=result.astype(np.float32), genotypes=np.asarray(expected_ids))
        print(f"Initialized {old_path}: {result.shape}")
        return
    old = np.load(old_path, allow_pickle=True)
    new = np.load(new_path, allow_pickle=True)
    old_embeddings = old["embeddings"]
    old_ids = old["genotypes"].tolist()
    new_embeddings = new["embeddings"]
    new_ids = new["genotypes"].tolist()
    all_embeddings = np.concatenate([old_embeddings, new_embeddings])
    lookup = {value: index for index, value in enumerate(old_ids + new_ids)}
    result = all_embeddings[[lookup[value] for value in expected_ids]]
    np.savez_compressed(old_path, embeddings=result.astype(np.float32), genotypes=np.asarray(expected_ids))
    print(f"Merged {len(new_ids):,} new embeddings into {old_path}: {result.shape}")


def extract(model_key, batch_size):
    variants = pd.read_csv(OUT / "multimodel_high_activity_unique_variants.csv.gz")
    output = OUT / f"multimodel_candidates_{model_key}_embeddings.npz"
    expected_ids = variants.variant_id.tolist()
    if cache_complete(output, expected_ids):
        print(f"Complete candidate cache already exists: {output}")
        return
    old_ids = set()
    if output.exists():
        old_ids = set(np.load(output, allow_pickle=True)["genotypes"].tolist())
    missing = variants[~variants.variant_id.isin(old_ids)].copy()
    frame = missing.rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"})
    incremental = OUT / f"multimodel_candidates_{model_key}_incremental_embeddings.npz"
    if not len(frame):
        old = np.load(output, allow_pickle=True)
        old_embeddings = old["embeddings"]
        lookup = {value: index for index, value in enumerate(old["genotypes"].tolist())}
        reordered = old_embeddings[[lookup[value] for value in expected_ids]]
        np.savez_compressed(output, embeddings=reordered.astype(np.float32), genotypes=np.asarray(expected_ids))
        print(f"Reordered/trimmed existing cache: {output} -> {reordered.shape}")
        return
    print(f"{model_key}: reuse {len(variants) - len(missing):,}; extract {len(missing):,}", flush=True)

    if model_key == "saprot":
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "scripts"))
        from saprot_temperature_benchmark import extract_embeddings
        extract_embeddings(frame, ROOT / "weights/PLMs/SaProt_650M_AF2", incremental, batch_size=batch_size)
        merge_incremental_cache(output, incremental, expected_ids)
        return

    if model_key == "esmc600":
        sys.path.insert(0, str(PLM / "esm"))
        from tools.esmc_temperature_benchmark import extract_embeddings
        extract_embeddings(frame, "600m", incremental, batch_size=batch_size)
        merge_incremental_cache(output, incremental, expected_ids)
        return

    sys.path.insert(0, str(PLM / "dplm"))
    sys.path.insert(0, str(PLM / "dplm/src"))
    from analysis.dplm2_temperature_benchmark import (
        DPLM2,
        extract_embeddings,
        get_struct_tokenizer,
        structure_token_string,
    )
    model = DPLM2.from_pretrained("airkingbd/dplm2_650m").eval().cuda().half()
    tokenizer = get_struct_tokenizer().eval().cuda()
    part_paths = []
    structures = {
        "EYFP": PLM / "dplm/results/temperature_benchmark/structures/eyfp_chain_a.pdb",
        "TEM1": PLM / "dplm/results/temperature_benchmark/structures/tem1_chain_a.pdb",
    }
    for protein in ("EYFP", "TEM1"):
        part = frame[frame.protein.eq(protein)]
        path = OUT / f"multimodel_candidates_dplm2_{protein.lower()}_incremental_embeddings.npz"
        tokens = structure_token_string(structures[protein], tokenizer)
        extract_embeddings(part, model, tokens, path, batch_size=batch_size)
        part_paths.append(path)
    parts = [np.load(path, allow_pickle=True) for path in part_paths]
    save_combined_cache(parts, incremental, missing.variant_id.tolist())
    merge_incremental_cache(output, incremental, expected_ids)


def relevant_tasks():
    tasks = [f"EYFP_pH_{condition}_fitness" for condition in ("4.5", "5", "6", "7", "8", "9", "9.5")]
    tasks += [
        f"TEM1_temp_{temperature}_{target}"
        for temperature in (20, 25, 30, 35, 40, 42)
        for target in ("log10Vmax_median", "log10Cata")
    ]
    tasks += [
        f"TEM1_metal_{ion}_{target}"
        for ion in ("Fe", "Ni")
        for target in ("log10Km_median", "log10Vmax_median")
    ]
    return tasks


def training_cache(model_key, protein):
    paths = {
        "saprot": BASE / "saprot_650m_embeddings.npz",
        "dplm2": BASE / f"dplm2_650m_{protein.lower()}_embeddings.npz",
        "esmc600": BASE / f"esmc_600m_{protein.lower()}_embeddings.npz",
    }
    return np.load(paths[model_key], allow_pickle=True)


def predict():
    manifest = pd.read_csv(BASE / "conditioned_training_manifest.csv.gz", low_memory=False)
    results = pd.read_csv(BASE / "results/all_conditioned_models_all_sizes.csv")
    variants = pd.read_csv(OUT / "multimodel_high_activity_unique_variants.csv.gz")
    output_rows = []
    for model_key, model_name in MODEL_NAMES.items():
        candidate_cache = np.load(OUT / f"multimodel_candidates_{model_key}_embeddings.npz", allow_pickle=True)
        candidate_lookup = {value: index for index, value in enumerate(candidate_cache["genotypes"].tolist())}
        candidate_features = candidate_cache["embeddings"]
        for protein in ("EYFP", "TEM1"):
            training = training_cache(model_key, protein)
            train_lookup = {value: index for index, value in enumerate(training["genotypes"].tolist())}
            train_features = training["embeddings"]
            candidate_frame = variants[variants.protein.eq(protein)]
            candidate_x = candidate_features[[candidate_lookup[value] for value in candidate_frame.variant_id]]
            wt_index = np.flatnonzero(candidate_frame.is_wt.to_numpy())
            if len(wt_index) != 1:
                raise RuntimeError(f"Expected one {protein} WT, found {len(wt_index)}")
            for task in relevant_tasks():
                frame = manifest[manifest.task.eq(task)]
                if frame.empty or frame.protein.iloc[0] != protein:
                    continue
                train = frame[frame.split.eq("train") & frame.train_rank.le(8000)]
                alpha_rows = results[
                    results.model.eq(model_name) & results.task.eq(task) & results.train_size.eq(8000)
                ]
                if len(alpha_rows) != 1:
                    raise RuntimeError(f"Expected one alpha for {model_name} {task}, found {len(alpha_rows)}")
                alpha = float(alpha_rows.best_alpha.iloc[0])
                train_x = train_features[[train_lookup[value] for value in train.variant_id]]
                head = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                head.fit(train_x, train.label.to_numpy(np.float32))
                predictions = head.predict(candidate_x)
                wt_prediction = float(predictions[wt_index[0]])
                block = candidate_frame.loc[~candidate_frame.is_wt, ["variant_id", "protein"]].copy()
                block["model"] = model_name
                block["task"] = task
                block["prediction"] = predictions[~candidate_frame.is_wt.to_numpy()]
                block["wt_prediction"] = wt_prediction
                block["margin_vs_wt"] = block.prediction - wt_prediction
                block["best_alpha"] = alpha
                output_rows.append(block)
                print(f"Predicted {model_name} {task}: {len(block):,} candidates", flush=True)
            del training, train_features, train_lookup
        del candidate_cache, candidate_features, candidate_lookup
    predictions = pd.concat(output_rows, ignore_index=True)
    predictions.to_csv(
        OUT / "multimodel_candidate_predictions.csv.gz", index=False, compression="gzip"
    )
    print(f"Wrote {len(predictions):,} candidate-task-model predictions")
    screen(predictions, variants)


def objective_tasks(objective):
    if objective == "EYFP_all_pH_high":
        return [f"EYFP_pH_{condition}_fitness" for condition in ("4.5", "5", "6", "7", "8", "9", "9.5")]
    if objective == "EYFP_strong_acid_high":
        return [f"EYFP_pH_{condition}_fitness" for condition in ("4.5", "5", "6")]
    if objective.startswith("TEM1_metal_"):
        ion = objective.split("_")[2]
        return [f"TEM1_metal_{ion}_log10Vmax_median"]
    match = re.fullmatch(r"TEM1_(low|mid|high|all)_temperature_high_(Vmax|activity)", objective)
    if not match:
        raise ValueError(f"Unknown objective: {objective}")
    conditions = {
        "low": (20, 25),
        "mid": (30, 35, 40),
        "high": (40, 42),
        "all": (20, 25, 30, 35, 40, 42),
    }[match.group(1)]
    target = "log10Vmax_median" if match.group(2) == "Vmax" else "log10Cata"
    return [f"TEM1_temp_{condition}_{target}" for condition in conditions]


def screen(predictions, variants):
    proposal_paths = [OUT / "multimodel_high_activity_encoded_proposals.csv.gz"]
    round2_path = OUT / "multimodel_high_activity_round2_encoded_proposals.csv.gz"
    if round2_path.exists():
        proposal_paths.append(round2_path)
    proposals = pd.concat([pd.read_csv(path) for path in proposal_paths], ignore_index=True, sort=False)
    proposals = proposals.drop_duplicates(["objective", "variant_id"], keep="first")
    pred = predictions.set_index(["variant_id", "model", "task"])
    metal = pd.read_csv(PLM / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv")
    metal_limits = {}
    for ion in ("Fe", "Ni"):
        block = metal[metal.Ion.eq(ion)]
        wt_km = float(block.Km_WT.iloc[0])
        inactive_km = float(block.loc[block.Sample.eq("Inactive"), "log10Km_median"].median())
        metal_limits[ion] = {"wt_km": wt_km, "inactive_km": inactive_km}

    selected_rows = []
    count_rows = []
    scored_rows = []
    for (objective, count), frame in proposals.groupby(["objective", "mutation_count"], sort=True):
        tasks = objective_tasks(objective)
        scored = frame.copy()
        model_pass_columns = []
        for model_name in MODEL_NAMES.values():
            margins = []
            for task in tasks:
                index = pd.MultiIndex.from_arrays(
                    [scored.variant_id, np.repeat(model_name, len(scored)), np.repeat(task, len(scored))],
                    names=["variant_id", "model", "task"],
                )
                values = pred.loc[index]
                margins.append(values.margin_vs_wt.to_numpy())
            minimum = np.min(np.column_stack(margins), axis=1)
            mean = np.mean(np.column_stack(margins), axis=1)
            slug = MODEL_SLUGS[model_name]
            scored[f"minimum_margin_{slug}"] = minimum
            scored[f"mean_margin_{slug}"] = mean
            model_pass = minimum > 0

            if objective.startswith("TEM1_metal_"):
                ion = objective.split("_")[2]
                km_task = f"TEM1_metal_{ion}_log10Km_median"
                km_index = pd.MultiIndex.from_arrays(
                    [scored.variant_id, np.repeat(model_name, len(scored)), np.repeat(km_task, len(scored))],
                    names=["variant_id", "model", "task"],
                )
                km_values = pred.loc[km_index]
                distance = metal_limits[ion]["inactive_km"] - metal_limits[ion]["wt_km"]
                safety_limit = km_values.wt_prediction.to_numpy() + 0.8 * distance
                safety_margin = safety_limit - km_values.prediction.to_numpy()
                scored[f"km_safety_margin_{slug}"] = safety_margin
                scored[f"predicted_km_{slug}"] = km_values.prediction.to_numpy()
                scored[f"km_safety_limit_{slug}"] = safety_limit
                model_pass &= safety_margin > 0
            scored[f"passes_{slug}"] = model_pass
            model_pass_columns.append(f"passes_{slug}")

        margin_columns = [f"minimum_margin_{key}" for key in MODEL_NAMES]
        scored["minimum_crossmodel_vmax_or_activity_margin"] = scored[margin_columns].min(axis=1)
        scored["mean_crossmodel_vmax_or_activity_margin"] = scored[margin_columns].mean(axis=1)
        scored["models_passing"] = scored[model_pass_columns].sum(axis=1)
        scored["passes_three_model_consensus"] = scored.models_passing.eq(3)
        scored["selection_rule"] = (
            "all three PLMs predict above their own WT in every target condition; "
            "metal objectives rank Vmax only and use Km solely as an 80%-toward-inactive safety ceiling"
        )
        scored["evidence"] = "three_PLM_8k_surrogate_consensus_unvalidated"
        scored_rows.append(scored)
        hits = scored[scored.passes_three_model_consensus].sort_values(
            ["minimum_crossmodel_vmax_or_activity_margin", "single_effect_score"], ascending=False
        )
        selected_rows.append(hits.head(500))
        count_rows.append({
            "protein": frame.protein.iloc[0],
            "objective": objective,
            "mutation_count": count,
            "raw_proposals": len(frame),
            "three_model_consensus_hits": len(hits),
            "consensus_fraction": len(hits) / len(frame),
            "exported": min(500, len(hits)),
            "max_reliable_mutation_count": int(frame.max_reliable_mutation_count.iloc[0]),
        })
    selected = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    counts = pd.DataFrame(count_rows)
    all_scored = pd.concat(scored_rows, ignore_index=True)
    all_scored.to_csv(OUT / "multimodel_crossvalidated_scored_proposals.csv.gz", index=False, compression="gzip")
    selected.to_csv(OUT / "multimodel_crossvalidated_high_activity_candidates.csv", index=False)
    counts.to_csv(OUT / "multimodel_crossvalidated_candidate_counts.csv", index=False)
    print(f"Three-model consensus: {len(selected):,} exported candidates")
    print(counts.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    subparsers.add_parser("prepare-round2")
    extract_parser = subparsers.add_parser("extract")
    extract_parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    extract_parser.add_argument("--batch-size", type=int, default=32)
    subparsers.add_parser("predict")
    subparsers.add_parser("screen")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "prepare-round2":
        prepare_round2()
    elif args.command == "extract":
        extract(args.model, args.batch_size)
    elif args.command == "predict":
        predict()
    else:
        variants = pd.read_csv(OUT / "multimodel_high_activity_unique_variants.csv.gz")
        predictions = pd.read_csv(OUT / "multimodel_candidate_predictions.csv.gz")
        screen(predictions, variants)


if __name__ == "__main__":
    main()

"""Link TEM1 mutations to residue-level SAE changes and metal phenotypes."""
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


import hashlib
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio.PDB import MMCIFParser
from scipy.stats import mannwhitneyu, rankdata, spearmanr


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training/sae_analysis/metal_priority"
OUT = BASE / "residue_site_analysis"
FIGURES = OUT / "figures"
ANNOTATED = OUT / "annotated_candidates"
CHUNKS = BASE / "residue_feature_chunks"
CIF = ROOT.parent / "test_data/TEM1_metal_v2/tem1_wt_model.cif"
FEATURE_DIM = 16384
LOCAL_WINDOW = 2
TOP_LOCAL_FEATURES = 8
RANDOM_STATE = 20260718
TABLE_EXPORT_DIR = OUT / "table_exports"
TABLE_EXPORT_CONTEXT = "TEM1_metal_SAE_residue"
TABLE_EXPORT_COUNTER = 0

CANDIDATE_GROUPS = [
    "Fe_activation", "Fe_inhibition", "Ni_activation", "Ni_inhibition",
    "Fe_single_high_Vmax", "Ni_single_high_Vmax", "Noion_single_high_Vmax",
]
GROUP_LABELS = {
    "Fe_activation": "Fe activation", "Fe_inhibition": "Fe inhibition",
    "Ni_activation": "Ni activation", "Ni_inhibition": "Ni inhibition",
    "Fe_single_high_Vmax": "Fe high Vmax", "Ni_single_high_Vmax": "Ni high Vmax",
    "Noion_single_high_Vmax": "No-ion high Vmax",
}
GROUP_COLORS = {
    "Fe_activation": "#c13b32", "Fe_inhibition": "#e58b35",
    "Ni_activation": "#2b7a78", "Ni_inhibition": "#4f6d9f",
    "Fe_single_high_Vmax": "#8b4f9f", "Ni_single_high_Vmax": "#477a3c",
    "Noion_single_high_Vmax": "#9b6b43",
}
NI_MECHANISM_FOCUS = {
    "Ni_activation": ["I171C", "D231E", "A222Y", "A211K", "A211Q", "R238H", "F6G", "A9R", "P12W"],
    "Ni_inhibition": ["E169T", "T69V", "N173M", "K109F", "Q37D", "V8S", "I11A", "F13A"],
    "Ni_single_high_Vmax": ["I171C", "M67Q", "S122D", "F58Y", "A222Y", "Q37K", "T138K", "K53E", "T138E"],
}
NI_CHAPTER_TITLES = {
    "Ni_activation": "Ni 激活/响应候选",
    "Ni_inhibition": "Ni 抑制候选",
    "Ni_single_high_Vmax": "Ni 单条件高 Vmax 候选",
}
REGION_LABELS_ZH = {
    "signal_peptide": "信号肽",
    "mature_N_terminal_scaffold": "成熟蛋白 N 端骨架",
    "SXXK_catalytic_motif": "SXXK 催化基序",
    "active_site_wall": "活性位点壁",
    "SDN_catalytic_loop": "SDN 催化环",
    "central_scaffold": "中央骨架",
    "omega_loop": "omega loop",
    "C_terminal_scaffold": "C 端骨架",
    "KSG_catalytic_motif": "KSG 催化基序",
    "C_terminal_domain": "C 端结构域",
}
INTERPRETATION_LABELS_ZH = {
    "direct_residue_identity": "氨基酸身份特征",
    "expression_or_secretion": "表达/分泌相关",
    "active_site_or_omega_loop": "催化近邻/omega loop",
    "structural_context": "结构环境相关",
    "unresolved_feature": "未解析特征",
}
AA_CHARGE = {"D": -1, "E": -1, "K": 1, "R": 1, "H": 0.3}
METAL_LIGANDS = set("HCDE")
HYDROPHOBIC = set("AVILMFWY")
CATALYTIC_POSITIONS = [68, 71, 128, 164, 168, 232]


def bh_fdr(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    output = np.ones_like(pvalues)
    finite = np.isfinite(pvalues)
    values = pvalues[finite]
    if not len(values):
        return output
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0, 1)
    output[finite] = restored
    return output


def set_table_export_context(value):
    global TABLE_EXPORT_CONTEXT, TABLE_EXPORT_COUNTER
    TABLE_EXPORT_CONTEXT = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "report"
    TABLE_EXPORT_COUNTER = 0


def table_download_html(frame, columns):
    global TABLE_EXPORT_COUNTER
    TABLE_EXPORT_COUNTER += 1
    TABLE_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", "_".join(columns[:3])).strip("_")[:72] or "table"
    filename = f"{TABLE_EXPORT_CONTEXT}_{TABLE_EXPORT_COUNTER:03d}_{stem}.csv"
    path = TABLE_EXPORT_DIR / filename
    frame.to_csv(path, index=False)
    return (
        f'<p class="table-download">完整表：<a href="table_exports/{filename}" download>下载 {filename}</a> '
        f'（{len(frame):,} 行）<br><code>{path}</code></p>'
    )


def parse_mutations(variant):
    rows = []
    for value in str(variant).split(","):
        match = re.fullmatch(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])", value)
        if not match:
            raise ValueError(f"Malformed substitution: {value}")
        rows.append((value, match.group(1), int(match.group(2)), match.group(3)))
    return rows


def sequence_region(position):
    if position <= 23:
        return "signal_peptide"
    if position < 68:
        return "mature_N_terminal_scaffold"
    if position <= 71:
        return "SXXK_catalytic_motif"
    if position < 128:
        return "active_site_wall"
    if position <= 130:
        return "SDN_catalytic_loop"
    if position < 162:
        return "central_scaffold"
    if position <= 179:
        return "omega_loop"
    if position < 232:
        return "C_terminal_scaffold"
    if position <= 234:
        return "KSG_catalytic_motif"
    return "C_terminal_domain"


def structural_context(sequence):
    structure = MMCIFParser(QUIET=True).get_structure("TEM1", str(CIF))
    chain = next(structure.get_chains())
    coords, plddt = {}, {}
    for residue in chain:
        if residue.id[0] != " " or "CA" not in residue:
            continue
        position = int(residue.id[1])
        coords[position] = residue["CA"].coord.astype(float)
        plddt[position] = float(residue["CA"].bfactor)
    positions = sorted(coords)
    coordinate_matrix = np.stack([coords[value] for value in positions])
    active_coords = np.stack([coords[value] for value in CATALYTIC_POSITIONS if value in coords])
    rows = []
    for position in range(1, len(sequence) + 1):
        coordinate = coords.get(position)
        if coordinate is None:
            rows.append({"mutation_position": position, "wt_residue": sequence[position - 1], "structure_available": False})
            continue
        distances = np.linalg.norm(coordinate_matrix - coordinate, axis=1)
        neighbor_count = int(((distances <= 10.0) & (distances > 0)).sum())
        catalytic_distance = float(np.linalg.norm(active_coords - coordinate, axis=1).min())
        exposure = "surface_like" if neighbor_count <= 14 else ("intermediate" if neighbor_count <= 22 else "buried_like")
        rows.append({
            "mutation_position": position, "wt_residue": sequence[position - 1], "structure_available": True,
            "sequence_region": sequence_region(position), "ca_neighbor_count_10A": neighbor_count,
            "exposure_proxy": exposure, "minimum_catalytic_CA_distance_A": catalytic_distance,
            "alphafold_plddt": plddt.get(position, np.nan),
        })
    return pd.DataFrame(rows)


def load_residue_arrays():
    index = pd.read_csv(BASE / "residue_feature_chunk_index.csv").sort_values("start_sequence_index")
    arrays = {key: [] for key in ("sequence_index", "residue_position", "feature_id", "activation")}
    for filename in index.filename:
        cache = np.load(CHUNKS / filename)
        for key in arrays:
            arrays[key].append(cache[key])
    arrays = {key: np.concatenate(values) for key, values in arrays.items()}
    order = arrays["sequence_index"]
    if not np.all(order[1:] >= order[:-1]):
        raise RuntimeError("Residue feature chunks are not sequence ordered")
    return arrays


def sequence_offsets(sequence_index, n_sequences):
    counts = np.bincount(sequence_index.astype(int), minlength=n_sequences)
    return np.concatenate([[0], np.cumsum(counts)])


def dense_sequence(arrays, offsets, sequence_index, sequence_length):
    start, stop = offsets[sequence_index], offsets[sequence_index + 1]
    positions = arrays["residue_position"][start:stop].astype(int)
    features = arrays["feature_id"][start:stop].astype(int)
    values = arrays["activation"][start:stop].astype(np.float32)
    matrix = np.zeros((sequence_length + 1, FEATURE_DIM), dtype=np.float32)
    matrix[positions, features] = values
    return matrix


def concise_descriptions():
    frame = pd.read_csv(BASE / "sae_feature_descriptions.csv").drop_duplicates("feature_id")
    frame["concise_description"] = np.where(
        frame.label.fillna("").eq(frame.summary.fillna("")),
        frame.summary.fillna(""),
        frame.label.fillna("") + ": " + frame.summary.fillna(""),
    )
    descriptions = frame.set_index("feature_id").concise_description.fillna("").to_dict()
    labels = frame.set_index("feature_id").label.fillna("").to_dict()
    return descriptions, labels


def tem1_local_feature_annotations(feature_ids, arrays, metadata):
    selected = np.isin(arrays["feature_id"], np.asarray(sorted(feature_ids), dtype=np.uint16))
    sequence_indices = arrays["sequence_index"][selected].astype(int)
    positions = arrays["residue_position"][selected].astype(int)
    features = arrays["feature_id"][selected].astype(int)
    activations = arrays["activation"][selected].astype(np.float32)
    sequence_values = metadata.aa_sequence.astype(str).tolist()
    rows = []
    for feature in sorted(feature_ids):
        mask = features == feature
        feature_sequences = sequence_indices[mask]
        feature_positions = positions[mask]
        feature_activations = activations[mask]
        if not len(feature_activations):
            continue
        residues = [sequence_values[index][position - 1] for index, position in zip(feature_sequences, feature_positions)]
        regions = [sequence_region(position) for position in feature_positions]
        residue_frame = pd.DataFrame({"residue": residues, "activation": feature_activations})
        region_frame = pd.DataFrame({"region": regions, "activation": feature_activations})
        residue_stats = residue_frame.groupby("residue").agg(count=("activation", "size"), mean_activation=("activation", "mean"))
        residue_stats["priority"] = residue_stats["count"] * residue_stats["mean_activation"]
        region_stats = region_frame.groupby("region").agg(count=("activation", "size"), mean_activation=("activation", "mean"))
        region_stats["priority"] = region_stats["count"] * region_stats["mean_activation"]
        top_residue = residue_stats.priority.idxmax()
        top_region = region_stats.priority.idxmax()
        rows.append({
            "feature_id": feature, "activation_rows": len(feature_activations),
            "active_sequences": len(np.unique(feature_sequences)),
            "top_residue": top_residue, "top_residue_fraction": float(np.mean(np.asarray(residues) == top_residue)),
            "top_sequence_region": top_region, "top_region_fraction": float(np.mean(np.asarray(regions) == top_region)),
            "mean_activation": float(feature_activations.mean()), "maximum_activation": float(feature_activations.max()),
            "local_label": f"TEM1-local {top_residue}-focused / {top_region}",
            "local_description": (
                f"Within the TEM1 analysis set, this feature most often activates on residue {top_residue} "
                f"and in the {top_region} region; this is a dataset-local pattern, not an Atlas biological annotation."
            ),
        })
    return pd.DataFrame(rows)


def local_feature_links(metadata, arrays, offsets, wt_matrix, id_to_index, descriptions, labels):
    membership = pd.read_csv(BASE / "metal_sae_analysis_membership.csv")
    candidates = membership[membership.analysis_group.isin(CANDIDATE_GROUPS)].copy()
    unique = candidates.drop_duplicates("variant_id")
    rows = []
    for record in unique.itertuples(index=False):
        sequence_index = id_to_index[str(record.variant_id)]
        matrix = dense_sequence(arrays, offsets, sequence_index, len(record.aa_sequence))
        for mutation, source, position, destination in parse_mutations(record.variant):
            lo, hi = max(1, position - LOCAL_WINDOW), min(len(record.aa_sequence), position + LOCAL_WINDOW)
            variant_max = matrix[lo:hi + 1].max(axis=0)
            wt_max = wt_matrix[lo:hi + 1].max(axis=0)
            delta = variant_max - wt_max
            positive = np.flatnonzero(delta > 0.25)
            if not len(positive):
                continue
            top = positive[np.argsort(delta[positive])[-TOP_LOCAL_FEATURES:][::-1]]
            for feature_id in top:
                local_values = matrix[lo:hi + 1, feature_id]
                peak_offset = int(np.argmax(local_values))
                peak_position = lo + peak_offset
                rows.append({
                    "variant_id": str(record.variant_id), "variant": record.variant,
                    "mutation": mutation, "source_residue": source, "destination_residue": destination,
                    "mutation_position": position, "feature_id": int(feature_id),
                    "feature_label": labels.get(int(feature_id), ""),
                    "feature_description": descriptions.get(int(feature_id), ""),
                    "feature_peak_position": peak_position,
                    "feature_to_mutation_distance": abs(peak_position - position),
                    "variant_local_max_activation": float(variant_max[feature_id]),
                    "wt_local_max_activation": float(wt_max[feature_id]),
                    "local_delta_activation": float(delta[feature_id]),
                    "variant_exact_site_activation": float(matrix[position, feature_id]),
                    "wt_exact_site_activation": float(wt_matrix[position, feature_id]),
                    "exact_site_delta_activation": float(matrix[position, feature_id] - wt_matrix[position, feature_id]),
                    "new_local_activation_vs_WT": bool(wt_max[feature_id] <= 0 and variant_max[feature_id] > 0),
                })
    base_links = pd.DataFrame(rows)
    group_columns = [
        "variant_id", "analysis_group", "mutation_count", "minimum_standardized_margin", "minimum_component_task_spearman",
        "recommendation_status", "predicted_ion_vmax_min", "predicted_noion_vmax_max",
        "predicted_vmax_min", "experimental_WT", "margin_vs_wt_min",
    ]
    links = base_links.merge(candidates[group_columns], on="variant_id", how="inner")
    return base_links, links, candidates


def discover_mutation_feature_pairs(base_links, candidates):
    mutation_sets = {
        str(row.variant_id): {value[0] for value in parse_mutations(row.variant)}
        for row in candidates.drop_duplicates("variant_id").itertuples(index=False)
    }
    pair_rows = []
    for mutation, frame in base_links.groupby("mutation"):
        carriers = sorted({str(value) for value in frame.variant_id})
        if len(carriers) >= 6:
            discovery = set(carriers[::2])
            validation = set(carriers[1::2])
            mode = "held_out_carriers"
            minimum_discovery = 2
        else:
            discovery = validation = set(carriers)
            mode = "descriptive_all_carriers"
            minimum_discovery = 1
        discovered = frame[frame.variant_id.isin(discovery)].groupby("feature_id").agg(
            discovery_carriers=("variant_id", "nunique"),
            discovery_mean_delta=("local_delta_activation", "mean"),
        ).reset_index()
        discovered = discovered[discovered.discovery_carriers.ge(minimum_discovery)].sort_values(
            ["discovery_carriers", "discovery_mean_delta"], ascending=False
        ).head(12)
        position = parse_mutations(mutation)[0][2]
        for row in discovered.itertuples(index=False):
            pair_rows.append({
                "mutation": mutation, "mutation_position": position, "feature_id": int(row.feature_id),
                "total_carriers": len(carriers), "discovery_carriers": len(discovery),
                "validation_carriers": len(validation), "validation_mode": mode,
                "discovery_feature_carriers": int(row.discovery_carriers),
                "discovery_mean_delta": float(row.discovery_mean_delta),
                "validation_variant_ids": ";".join(sorted(validation)),
            })
    return pd.DataFrame(pair_rows), mutation_sets


def query_local_deltas(pairs, candidate_unique, metadata, arrays, offsets, wt_matrix, id_to_index):
    queries = pairs[["mutation_position", "feature_id"]].drop_duplicates().reset_index(drop=True)
    query_lookup = {(int(row.mutation_position), int(row.feature_id)): index for index, row in queries.iterrows()}
    values = np.zeros((len(candidate_unique), len(queries)), dtype=np.float32)
    wt_values = np.zeros(len(queries), dtype=np.float32)
    for query_index, row in queries.iterrows():
        position, feature = int(row.mutation_position), int(row.feature_id)
        lo, hi = max(1, position - LOCAL_WINDOW), min(len(wt_matrix) - 1, position + LOCAL_WINDOW)
        wt_values[query_index] = wt_matrix[lo:hi + 1, feature].max()
    for candidate_index, record in enumerate(candidate_unique.itertuples(index=False)):
        matrix = dense_sequence(arrays, offsets, id_to_index[str(record.variant_id)], len(record.aa_sequence))
        for query_index, row in queries.iterrows():
            position, feature = int(row.mutation_position), int(row.feature_id)
            lo, hi = max(1, position - LOCAL_WINDOW), min(len(record.aa_sequence), position + LOCAL_WINDOW)
            values[candidate_index, query_index] = matrix[lo:hi + 1, feature].max() - wt_values[query_index]
    return queries, query_lookup, values, wt_values


def mutation_feature_associations(pairs, candidate_unique, candidate_membership, mutation_sets, query_lookup, query_values, wt_values, descriptions, labels):
    id_to_row = {str(value): index for index, value in enumerate(candidate_unique.variant_id)}
    count_lookup = candidate_unique.set_index(candidate_unique.variant_id.astype(str)).mutation_count.to_dict()
    group_lookup = candidate_membership.groupby(candidate_membership.variant_id.astype(str)).analysis_group.apply(set).to_dict()
    rows = []
    for pair in pairs.itertuples(index=False):
        mutation, position, feature = pair.mutation, int(pair.mutation_position), int(pair.feature_id)
        all_carriers = {variant_id for variant_id, mutations in mutation_sets.items() if mutation in mutations}
        validation = set(str(pair.validation_variant_ids).split(";"))
        relevant_groups = set().union(*(group_lookup[value] for value in all_carriers))
        carrier_counts = [count_lookup[value] for value in all_carriers]
        median_count = float(np.median(carrier_counts))
        controls = [
            value for value in candidate_unique.variant_id.astype(str)
            if value not in all_carriers
            and group_lookup[value] & relevant_groups
            and all(parse_mutations(item)[0][2] != position for item in mutation_sets[value])
            and abs(count_lookup[value] - median_count) <= 1
        ]
        if len(controls) < 10:
            controls = [
                value for value in candidate_unique.variant_id.astype(str)
                if value not in all_carriers and group_lookup[value] & relevant_groups
                and all(parse_mutations(item)[0][2] != position for item in mutation_sets[value])
            ]
        query_index = query_lookup[(position, feature)]
        carrier_values = query_values[[id_to_row[value] for value in validation], query_index]
        control_values = query_values[[id_to_row[value] for value in controls], query_index]
        if len(carrier_values) and len(control_values):
            test = mannwhitneyu(carrier_values, control_values, alternative="two-sided")
            rank_biserial = 2 * float(test.statistic) / (len(carrier_values) * len(control_values)) - 1
            pvalue = float(test.pvalue)
        else:
            rank_biserial, pvalue = np.nan, 1.0
        rows.append({
            **pair._asdict(), "feature_label": labels.get(feature, ""),
            "feature_description": descriptions.get(feature, ""),
            "matched_control_variants": len(controls),
            "validation_mean_delta": float(np.mean(carrier_values)) if len(carrier_values) else np.nan,
            "validation_median_delta": float(np.median(carrier_values)) if len(carrier_values) else np.nan,
            "control_mean_delta": float(np.mean(control_values)) if len(control_values) else np.nan,
            "control_median_delta": float(np.median(control_values)) if len(control_values) else np.nan,
            "validation_positive_fraction": float(np.mean(carrier_values > 0.25)) if len(carrier_values) else np.nan,
            "wt_local_activation": float(wt_values[query_index]),
            "rank_biserial_effect": rank_biserial, "mannwhitney_p_value": pvalue,
        })
    output = pd.DataFrame(rows)
    output["association_fdr_q_value"] = 1.0
    for mode, indices in output.groupby("validation_mode").groups.items():
        output.loc[indices, "association_fdr_q_value"] = bh_fdr(output.loc[indices, "mannwhitney_p_value"])
    output["heldout_association_supported"] = (
        output.validation_mode.eq("held_out_carriers")
        & output.association_fdr_q_value.le(0.10)
        & output.rank_biserial_effect.ge(0.30)
        & output.validation_mean_delta.gt(0.25)
    )
    return output.sort_values(["heldout_association_supported", "rank_biserial_effect", "validation_mean_delta"], ascending=False)


def safe_spearman(x, y):
    if len(x) < 4 or np.nanstd(x) < 1e-8 or np.nanstd(y) < 1e-8:
        return np.nan, 1.0
    result = spearmanr(x, y, nan_policy="omit")
    return float(result.statistic), float(result.pvalue)


def partial_spearman(x, y, covariates):
    x_rank, y_rank = rankdata(x), rankdata(y)
    design = np.column_stack([np.ones(len(x)), covariates])
    x_resid = x_rank - design @ np.linalg.lstsq(design, x_rank, rcond=None)[0]
    y_resid = y_rank - design @ np.linalg.lstsq(design, y_rank, rcond=None)[0]
    return safe_spearman(x_resid, y_resid)


def phenotype_correlations(feature_ids, metadata, membership, pooled, pooled_lookup, descriptions, labels):
    experimental = membership[membership.analysis_group.str.startswith("experimental_")].dropna(subset=["log10Vmax_median"]).copy()
    experimental["feature_index"] = experimental.variant_id.astype(str).map(pooled_lookup)
    experimental = experimental.dropna(subset=["feature_index"])
    indices = experimental.feature_index.astype(int).to_numpy()
    y = experimental.log10Vmax_median.to_numpy(float)
    ion_cov = pd.get_dummies(experimental.Ion.fillna("unknown"), dtype=float).to_numpy()
    covariates = np.column_stack([experimental.mutation_count.to_numpy(float), ion_cov])
    active = experimental.Sample.eq("Active").to_numpy()
    rows = []
    for feature in sorted(feature_ids):
        x = pooled[indices, feature]
        rho, pvalue = safe_spearman(x, y)
        partial_rho, partial_p = partial_spearman(x, y, covariates)
        active_rho, active_p = safe_spearman(x[active], y[active])
        rows.append({
            "feature_id": feature, "feature_label": labels.get(feature, ""),
            "feature_description": descriptions.get(feature, ""),
            "experimental_rows": len(x), "experimental_active_rows": int(active.sum()),
            "vmax_spearman": rho, "vmax_spearman_p_value": pvalue,
            "vmax_partial_spearman_adjusted_mutation_count_ion": partial_rho,
            "vmax_partial_p_value": partial_p,
            "active_only_vmax_spearman": active_rho, "active_only_p_value": active_p,
        })
    output = pd.DataFrame(rows)
    for p_column, q_column in (
        ("vmax_spearman_p_value", "vmax_spearman_fdr_q_value"),
        ("vmax_partial_p_value", "vmax_partial_fdr_q_value"),
        ("active_only_p_value", "active_only_fdr_q_value"),
    ):
        output[q_column] = bh_fdr(output[p_column])
    output["experimental_activity_state_supported"] = (
        (output.vmax_partial_spearman_adjusted_mutation_count_ion.ge(0.20) & output.vmax_partial_fdr_q_value.le(0.10))
    )
    output["experimental_active_vmax_supported"] = (
        output.active_only_vmax_spearman.ge(0.20) & output.active_only_fdr_q_value.le(0.10)
    )
    output["experimental_activity_state_opposing"] = (
        (output.vmax_partial_spearman_adjusted_mutation_count_ion.le(-0.20) & output.vmax_partial_fdr_q_value.le(0.10))
    )
    output["experimental_active_vmax_opposing"] = (
        output.active_only_vmax_spearman.le(-0.20) & output.active_only_fdr_q_value.le(0.10)
    )
    # Backward-compatible aliases used by the description fetcher and older tables.
    output["experimental_high_vmax_supported"] = output.experimental_activity_state_supported | output.experimental_active_vmax_supported
    output["experimental_high_vmax_opposing"] = output.experimental_activity_state_opposing | output.experimental_active_vmax_opposing
    return output.sort_values("vmax_partial_spearman_adjusted_mutation_count_ion", ascending=False), experimental


def objective_correlations(feature_ids, candidates, pooled, pooled_lookup, descriptions, labels):
    rows = []
    for group, frame in candidates.groupby("analysis_group"):
        frame = frame.dropna(subset=["minimum_standardized_margin"]).drop_duplicates("variant_id")
        indices = frame.variant_id.astype(str).map(pooled_lookup).astype(int).to_numpy()
        y = frame.minimum_standardized_margin.to_numpy(float)
        for feature in sorted(feature_ids):
            rho, pvalue = safe_spearman(pooled[indices, feature], y)
            rows.append({
                "analysis_group": group, "feature_id": feature,
                "feature_label": labels.get(feature, ""), "feature_description": descriptions.get(feature, ""),
                "candidate_rows": len(frame), "objective_score_spearman": rho,
                "objective_score_p_value": pvalue,
            })
    output = pd.DataFrame(rows)
    output["objective_score_fdr_q_value"] = 1.0
    for group, indices in output.groupby("analysis_group").groups.items():
        output.loc[indices, "objective_score_fdr_q_value"] = bh_fdr(output.loc[indices, "objective_score_p_value"])
    output["objective_score_supported"] = (
        output.objective_score_spearman.ge(0.30) & output.objective_score_fdr_q_value.le(0.10)
    )
    output["objective_score_opposing"] = (
        output.objective_score_spearman.le(-0.30) & output.objective_score_fdr_q_value.le(0.10)
    )
    return output.sort_values(["analysis_group", "objective_score_spearman"], ascending=[True, False])


def mutation_change_type(source, destination):
    charge_delta = AA_CHARGE.get(destination, 0) - AA_CHARGE.get(source, 0)
    if destination in METAL_LIGANDS and source not in METAL_LIGANDS:
        return "introduces_potential_metal_ligand"
    if source in METAL_LIGANDS and destination not in METAL_LIGANDS:
        return "removes_potential_metal_ligand"
    if abs(charge_delta) >= 0.8:
        return "charge_change"
    if (source in HYDROPHOBIC) != (destination in HYDROPHOBIC):
        return "hydrophobicity_change"
    return "conservative_or_polarity_change"


def mechanism_hypothesis(row):
    region = row.sequence_region
    change = mutation_change_type(row.source_residue, row.destination_residue)
    if region == "signal_peptide":
        core = "位于信号肽，优先解释为分泌、切割或周质表达量变化，而不是直接金属结合。"
    elif row.minimum_catalytic_CA_distance_A <= 8:
        core = "距离催化残基 8 Å 内，可能改变活性位点几何、底物通道或局部静电。"
    elif region == "omega_loop":
        core = "位于 omega loop，可能影响 Glu164/Asn168 邻域构象、水网络和催化周转。"
    elif change == "introduces_potential_metal_ligand" and row.exposure_proxy == "surface_like":
        core = "在表面样位点引入潜在金属配位侧链，可能改变局部 Ni/Fe 结合或静电富集；需金属滴定验证。"
    elif change == "charge_change" and row.exposure_proxy == "surface_like":
        core = "表面电荷改变，可能影响金属离子局部富集、蛋白稳定性或底物进入。"
    elif row.exposure_proxy == "buried_like" and change == "hydrophobicity_change":
        core = "埋藏样位点疏水性改变，更可能通过核心堆积和稳定性间接影响 Vmax。"
    else:
        core = "更符合远程构象、稳定性或表达效应，当前没有直接金属配位证据。"
    label = str(row.feature_label) if pd.notna(row.feature_label) else ""
    local_identity = re.match(r"TEM1-local ([ACDEFGHIKLMNPQRSTVWY])-focused", label)
    if (
        "residue identity" in label.lower()
        or "identity detector" in label.lower()
        or (local_identity and local_identity.group(1) == row.destination_residue)
    ):
        core += " 该 SAE feature 主要编码新氨基酸身份，本身不提供额外功能机制。"
    elif "signal" in label.lower() or "secret" in label.lower():
        core += " SAE feature 同样指向信号肽/分泌相关表征。"
    elif "active" in label.lower() or "catal" in label.lower():
        core += " SAE feature 注释涉及活性位点邻域，但仍仅作为机制假设。"
    return core


def integrate_links(links, associations, phenotype, objective, structure):
    association_columns = [
        "mutation", "feature_id", "validation_mode", "validation_mean_delta", "control_mean_delta",
        "rank_biserial_effect", "association_fdr_q_value", "heldout_association_supported",
    ]
    phenotype_columns = [
        "feature_id", "vmax_partial_spearman_adjusted_mutation_count_ion", "vmax_partial_fdr_q_value",
        "active_only_vmax_spearman", "active_only_fdr_q_value",
        "experimental_activity_state_supported", "experimental_active_vmax_supported",
        "experimental_activity_state_opposing", "experimental_active_vmax_opposing",
    ]
    objective_columns = [
        "analysis_group", "feature_id", "objective_score_spearman", "objective_score_fdr_q_value",
        "objective_score_supported", "objective_score_opposing",
    ]
    output = links.merge(associations[association_columns], on=["mutation", "feature_id"], how="left")
    output = output.merge(phenotype[phenotype_columns], on="feature_id", how="left")
    output = output.merge(objective[objective_columns], on=["analysis_group", "feature_id"], how="left")
    output = output.merge(structure, on="mutation_position", how="left")
    for column in [
        "heldout_association_supported", "experimental_activity_state_supported",
        "experimental_active_vmax_supported", "experimental_activity_state_opposing",
        "experimental_active_vmax_opposing", "objective_score_supported", "objective_score_opposing",
    ]:
        output[column] = output[column].map(lambda value: bool(value) if pd.notna(value) else False)
    local_identity_residue = output.feature_label.fillna("").str.extract(
        r"TEM1-local ([ACDEFGHIKLMNPQRSTVWY])-focused", expand=False
    )
    local_identity_match = local_identity_residue.eq(output.destination_residue)
    output["feature_interpretation_class"] = np.select(
        [
            output.feature_label.fillna("").str.contains("residue identity|identity detector", case=False, regex=True) | local_identity_match,
            output.sequence_region.eq("signal_peptide") | output.feature_label.fillna("").str.contains("signal peptide|secretory", case=False, regex=True),
            output.minimum_catalytic_CA_distance_A.le(8) | output.sequence_region.isin(["omega_loop", "SXXK_catalytic_motif", "SDN_catalytic_loop", "KSG_catalytic_motif"]),
            output.feature_label.fillna("").str.contains("active|catal|loop|helix|strand|structural", case=False, regex=True),
        ],
        ["direct_residue_identity", "expression_or_secretion", "active_site_or_omega_loop", "structural_context"],
        default="unresolved_feature",
    )
    mechanism_weight = output.feature_interpretation_class.map({
        "direct_residue_identity": 0.30,
        "expression_or_secretion": 0.70,
        "active_site_or_omega_loop": 1.00,
        "structural_context": 0.90,
        "unresolved_feature": 0.65,
    }).to_numpy(float)
    local = np.clip(output.local_delta_activation / 8.0, 0, 1) * 0.15
    output["site_feature_evidence_score"] = (
        local
        + output.heldout_association_supported.astype(float) * 0.25
        + output.experimental_activity_state_supported.astype(float) * 0.15
        + output.experimental_active_vmax_supported.astype(float) * 0.25
        + output.objective_score_supported.astype(float) * 0.20
        - (output.experimental_activity_state_opposing | output.experimental_active_vmax_opposing | output.objective_score_opposing).astype(float) * 0.20
    ).clip(0, 1)
    output["mechanism_relevance_score"] = output.site_feature_evidence_score * mechanism_weight
    output.loc[output.minimum_catalytic_CA_distance_A.le(8), "mechanism_relevance_score"] = (
        output.loc[output.minimum_catalytic_CA_distance_A.le(8), "mechanism_relevance_score"] + 0.10
    ).clip(upper=1)
    output["evidence_level"] = np.select(
        [
            output.experimental_active_vmax_supported & output.heldout_association_supported,
            output.experimental_active_vmax_supported,
            output.experimental_activity_state_supported & output.heldout_association_supported,
            output.experimental_activity_state_supported,
            output.heldout_association_supported & output.objective_score_supported,
            output.heldout_association_supported,
            output.objective_score_supported,
            output.experimental_activity_state_opposing | output.experimental_active_vmax_opposing | output.objective_score_opposing,
        ],
        [
            "active_vmax_and_mutation_supported", "active_vmax_correlated",
            "activity_state_and_mutation_supported", "activity_state_correlated",
            "mutation_and_objective_supported", "heldout_mutation_supported",
            "model_objective_correlated", "potentially_opposing_activity",
        ],
        default="local_SAE_change_only",
    )
    output["mutation_change_type"] = [mutation_change_type(a, b) for a, b in zip(output.source_residue, output.destination_residue)]
    output["mechanism_hypothesis_zh"] = output.apply(mechanism_hypothesis, axis=1)
    return output.sort_values(["analysis_group", "variant_id", "mutation", "site_feature_evidence_score", "local_delta_activation"], ascending=[True, True, True, False, False])


def candidate_site_summary(integrated, candidates):
    previous = pd.read_csv(BASE / "metal_candidate_sae_interpretability_scores.csv")
    rows = []
    for record in candidates.itertuples(index=False):
        block = integrated[
            integrated.variant_id.astype(str).eq(str(record.variant_id))
            & integrated.analysis_group.eq(record.analysis_group)
        ]
        best = block.sort_values(["mechanism_relevance_score", "site_feature_evidence_score"], ascending=False).groupby("mutation", sort=False).head(1)
        explanations = []
        for link in best.sort_values("mechanism_relevance_score", ascending=False).head(6).itertuples(index=False):
            explanations.append(
                f"{link.mutation}->F{int(link.feature_id)}@{int(link.feature_peak_position)} "
                f"delta={link.local_delta_activation:.2f} [{link.evidence_level}/{link.feature_interpretation_class}]: {link.feature_label}"
            )
        score = float(best.mechanism_relevance_score.mean()) if len(best) else 0.0
        activity_state_links = int(best.experimental_activity_state_supported.sum()) if len(best) else 0
        active_vmax_links = int(best.experimental_active_vmax_supported.sum()) if len(best) else 0
        heldout_links = int(best.heldout_association_supported.sum()) if len(best) else 0
        objective_links = int(best.objective_score_supported.sum()) if len(best) else 0
        opposing_links = int((best.experimental_activity_state_opposing | best.experimental_active_vmax_opposing | best.objective_score_opposing).sum()) if len(best) else 0
        if active_vmax_links and (heldout_links or objective_links):
            tier = "active_vmax_convergent_site_evidence"
        elif active_vmax_links:
            tier = "active_vmax_single_source_site_evidence"
        elif activity_state_links and (heldout_links or objective_links):
            tier = "activity_state_convergent_site_evidence"
        elif activity_state_links or heldout_links:
            tier = "single_source_site_evidence"
        elif objective_links:
            tier = "model_objective_site_evidence"
        else:
            tier = "local_representation_change_only"
        rows.append({
            **record._asdict(), "site_level_interpretability_score": score,
            "site_evidence_tier": tier,
            "experimental_activity_state_correlated_sites": activity_state_links,
            "experimental_active_vmax_correlated_sites": active_vmax_links,
            "heldout_mutation_supported_sites": heldout_links, "objective_correlated_mutation_sites": objective_links,
            "opposing_activity_sites": opposing_links, "top_site_level_explanations": " | ".join(explanations),
        })
    summary = pd.DataFrame(rows)
    prior_columns = [
        "variant_id", "analysis_group", "sae_interpretability_score", "interpretability_tier",
        "sae_secondary_tiebreaker_eligible", "top_explanatory_features", "top_feature_descriptions",
    ]
    summary = summary.merge(previous[prior_columns], on=["variant_id", "analysis_group"], how="left")
    return summary.sort_values(["analysis_group", "site_level_interpretability_score", "sae_interpretability_score"], ascending=[True, False, False])


def mechanism_confidence_zh(row):
    structural = (
        row.minimum_catalytic_CA_distance_A <= 8
        or row.sequence_region in {"omega_loop", "SXXK_catalytic_motif", "SDN_catalytic_loop", "KSG_catalytic_motif"}
    )
    if row.feature_interpretation_class == "direct_residue_identity":
        if row.heldout_association_supported and structural:
            return "中低：结构近邻；feature 主要为氨基酸身份"
        return "低：feature 主要为氨基酸身份"
    if row.experimental_active_vmax_supported and row.heldout_association_supported:
        return "较高：active-only Vmax + 留出突变"
    if row.heldout_association_supported and structural:
        return "中等：结构近邻 + 留出突变"
    if row.experimental_activity_state_supported and structural:
        return "中低：结构近邻 + 活性状态"
    if row.heldout_association_supported:
        return "中低：留出突变关联"
    if row.experimental_activity_state_supported:
        return "中低：全范围活性状态相关"
    return "低：局部 SAE/结构假设"


def mechanism_axis_zh(row):
    if row.sequence_region == "signal_peptide":
        return "表达、Sec 分泌或信号肽切割"
    if row.sequence_region == "omega_loop":
        return "omega loop 构象与催化水网络"
    if row.minimum_catalytic_CA_distance_A <= 8:
        return "活性位点几何、底物通道或局部静电"
    if row.mutation_change_type == "introduces_potential_metal_ligand" and row.exposure_proxy == "surface_like":
        return "表面金属配位/静电富集假设"
    if row.mutation_change_type == "charge_change":
        return "表面电荷或远程静电调控"
    if row.exposure_proxy == "buried_like":
        return "核心堆积与稳定性"
    return "远程构象、稳定性或表达"


def group_mutation_summary(integrated, structure):
    best = integrated.sort_values(["mechanism_relevance_score", "site_feature_evidence_score"], ascending=False).groupby(
        ["analysis_group", "variant_id", "mutation"], sort=False
    ).head(1)
    rows = []
    for (group, mutation), frame in best.groupby(["analysis_group", "mutation"]):
        feature = frame.groupby(["feature_id", "feature_label"]).agg(
            carriers=("variant_id", "nunique"), mean_score=("mechanism_relevance_score", "mean")
        ).reset_index().sort_values(["carriers", "mean_score"], ascending=False).iloc[0]
        position = int(frame.mutation_position.iloc[0])
        context = structure[structure.mutation_position.eq(position)].iloc[0]
        source, destination = mutation[0], mutation[-1]
        representative = frame[frame.feature_id.eq(feature.feature_id)].sort_values("site_feature_evidence_score", ascending=False).iloc[0]
        confidence = mechanism_confidence_zh(representative)
        axis = mechanism_axis_zh(representative)
        rows.append({
            "analysis_group": group, "mutation": mutation, "mutation_position": position,
            "candidate_carriers": frame.variant_id.nunique(), "source_residue": source, "destination_residue": destination,
            "sequence_region": context.sequence_region, "exposure_proxy": context.exposure_proxy,
            "minimum_catalytic_CA_distance_A": context.minimum_catalytic_CA_distance_A,
            "top_feature_id": int(feature.feature_id), "top_feature_label": feature.feature_label,
            "feature_interpretation_class": representative.feature_interpretation_class,
            "representative_variant_id": representative.variant_id,
            "representative_variant": representative.variant,
            "representative_variant_local_activation": representative.variant_local_max_activation,
            "representative_wt_local_activation": representative.wt_local_max_activation,
            "mean_site_evidence_score": frame.site_feature_evidence_score.mean(),
            "mean_mechanism_relevance_score": frame.mechanism_relevance_score.mean(),
            "activity_state_supported_fraction": frame.experimental_activity_state_supported.mean(),
            "active_vmax_supported_fraction": frame.experimental_active_vmax_supported.mean(),
            "heldout_mutation_supported_fraction": frame.heldout_association_supported.mean(),
            "objective_supported_fraction": frame.objective_score_supported.mean(),
            "representative_local_delta": representative.local_delta_activation,
            "heldout_validation_mean_delta": representative.validation_mean_delta,
            "matched_control_mean_delta": representative.control_mean_delta,
            "heldout_rank_biserial_effect": representative.rank_biserial_effect,
            "heldout_association_fdr_q_value": representative.association_fdr_q_value,
            "vmax_activity_state_partial_spearman": representative.vmax_partial_spearman_adjusted_mutation_count_ion,
            "vmax_activity_state_fdr_q_value": representative.vmax_partial_fdr_q_value,
            "active_only_vmax_spearman": representative.active_only_vmax_spearman,
            "active_only_vmax_fdr_q_value": representative.active_only_fdr_q_value,
            "objective_score_spearman": representative.objective_score_spearman,
            "objective_score_fdr_q_value": representative.objective_score_fdr_q_value,
            "evidence_level": representative.evidence_level,
            "mechanism_confidence_zh": confidence,
            "mechanism_axis_zh": axis,
            "mechanism_hypothesis_zh": representative.mechanism_hypothesis_zh,
        })
    return pd.DataFrame(rows).sort_values(
        ["analysis_group", "mean_mechanism_relevance_score", "candidate_carriers"], ascending=[True, False, False]
    ).assign(
        mechanism_priority_score=lambda frame: (
            frame.mean_mechanism_relevance_score
            + frame.minimum_catalytic_CA_distance_A.le(8).astype(float) * 0.20
            + frame.sequence_region.eq("omega_loop").astype(float) * 0.15
            - frame.sequence_region.eq("signal_peptide").astype(float) * 0.15
        ).clip(0, 1)
    ).sort_values(["analysis_group", "mechanism_priority_score", "candidate_carriers"], ascending=[True, False, False])


def save_figures(integrated, associations, phenotype, experimental, candidate_summary, group_summary, pooled, pooled_lookup):
    sns.set_theme(style="whitegrid", context="notebook")
    supported = associations[
        associations.validation_mode.eq("held_out_carriers") & associations.rank_biserial_effect.gt(0)
    ].copy()
    supported["plot_score"] = supported.rank_biserial_effect * np.sqrt(supported.validation_carriers)
    plot = supported.nlargest(45, "plot_score")
    top_mutations = plot.groupby("mutation").plot_score.max().nlargest(22).index
    top_features = plot.groupby("feature_id").plot_score.max().nlargest(22).index
    plot = plot[plot.mutation.isin(top_mutations) & plot.feature_id.isin(top_features)]
    fig, ax = plt.subplots(figsize=(12.8, 8.2))
    x_order = sorted(plot.feature_id.unique())
    y_order = plot.groupby("mutation").plot_score.max().sort_values().index.tolist()
    x_map, y_map = {value: index for index, value in enumerate(x_order)}, {value: index for index, value in enumerate(y_order)}
    scatter = ax.scatter(
        plot.feature_id.map(x_map), plot.mutation.map(y_map),
        s=25 + 110 * np.clip(plot.validation_mean_delta / 8, 0, 1),
        c=plot.rank_biserial_effect, cmap="vlag", vmin=-1, vmax=1, alpha=0.72, edgecolors="none",
    )
    ax.set_xticks(range(len(x_order)), [f"F{value}" for value in x_order], rotation=70, ha="right")
    ax.set_yticks(range(len(y_order)), y_order)
    ax.set(title="Held-out mutation to SAE-feature associations", xlabel="SAE feature", ylabel="Mutation")
    fig.colorbar(scatter, ax=ax, label="Rank-biserial effect vs matched controls")
    fig.tight_layout()
    fig.savefig(FIGURES / "mutation_feature_association_map.png", dpi=220)
    plt.close(fig)

    best = integrated.sort_values(["mechanism_relevance_score", "site_feature_evidence_score"], ascending=False).groupby(
        ["analysis_group", "variant_id", "mutation"], sort=False
    ).head(1)
    position_plot = best.groupby(["analysis_group", "mutation_position"]).agg(
        candidates=("variant_id", "nunique"), mean_score=("mechanism_relevance_score", "mean")
    ).reset_index()
    fig, ax = plt.subplots(figsize=(13.2, 5.8))
    y_order = CANDIDATE_GROUPS
    y_map = {value: index for index, value in enumerate(y_order)}
    ax.axvspan(1, 23, color="#d8dde3", alpha=0.45, label="Signal peptide")
    for start, stop, label in ((68, 71, "SXXK"), (128, 130, "SDN"), (162, 179, "Omega loop"), (232, 234, "KSG")):
        ax.axvspan(start, stop, color="#f0c36b", alpha=0.20)
    scatter = ax.scatter(
        position_plot.mutation_position, position_plot.analysis_group.map(y_map),
        s=16 + position_plot.candidates * 9, c=position_plot.mean_score,
        cmap="viridis", vmin=0, vmax=1, alpha=0.68, edgecolors="none",
    )
    ax.set_yticks(range(len(y_order)), [GROUP_LABELS[value] for value in y_order])
    ax.set(xlim=(0, 287), xlabel="TEM1 residue position", ylabel="", title="Mutation-site SAE evidence across objectives")
    fig.colorbar(scatter, ax=ax, label="Mean site evidence score")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "mutation_site_evidence_position_map.png", dpi=220)
    plt.close(fig)

    top_features = phenotype[phenotype.vmax_partial_spearman_adjusted_mutation_count_ion.notna()].nlargest(
        4, "vmax_partial_spearman_adjusted_mutation_count_ion"
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2))
    for ax, feature in zip(axes.flat, top_features.itertuples(index=False)):
        indices = experimental.variant_id.astype(str).map(pooled_lookup).astype(int).to_numpy()
        plot_frame = experimental.copy()
        plot_frame["activation"] = pooled[indices, int(feature.feature_id)]
        sns.scatterplot(
            data=plot_frame, x="activation", y="log10Vmax_median", hue="Ion",
            style="Sample", s=22, alpha=0.48, edgecolor=None, ax=ax,
        )
        if plot_frame.activation.nunique() > 1:
            coefficient = np.polyfit(plot_frame.activation, plot_frame.log10Vmax_median, 1)
            line_x = np.linspace(plot_frame.activation.min(), plot_frame.activation.max(), 100)
            ax.plot(line_x, np.polyval(coefficient, line_x), color="#222222", linewidth=1.2)
        ax.set_title(f"F{int(feature.feature_id)} {feature.feature_label}\npartial rho={feature.vmax_partial_spearman_adjusted_mutation_count_ion:.2f}")
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "top_feature_experimental_vmax_correlations.png", dpi=220)
    plt.close(fig)

    examples = candidate_summary[candidate_summary.analysis_group.isin([
        "Ni_activation", "Ni_inhibition", "Ni_single_high_Vmax"
    ])].groupby("analysis_group", group_keys=False).head(2)
    fig, axes = plt.subplots(len(examples), 1, figsize=(13.0, max(6.5, len(examples) * 1.45)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, candidate in zip(axes, examples.itertuples(index=False)):
        block = integrated[
            integrated.variant_id.astype(str).eq(str(candidate.variant_id))
            & integrated.analysis_group.eq(candidate.analysis_group)
        ].sort_values(["mechanism_relevance_score", "site_feature_evidence_score"], ascending=False).groupby("mutation", sort=False).head(1)
        ax.hlines(0, 1, 286, color="#777777", linewidth=1)
        for link in block.itertuples(index=False):
            ax.vlines(link.mutation_position, 0, link.mechanism_relevance_score, color=GROUP_COLORS[candidate.analysis_group], alpha=0.65)
            ax.scatter(link.mutation_position, link.mechanism_relevance_score, s=35 + 50 * min(link.local_delta_activation / 8, 1), color=GROUP_COLORS[candidate.analysis_group], alpha=0.78)
            ax.text(link.mutation_position, link.mechanism_relevance_score + 0.025, f"{link.mutation}/F{int(link.feature_id)}", fontsize=7, rotation=28, ha="left")
        ax.set_ylim(-0.03, 1.08)
        ax.set_ylabel("Evidence", fontsize=8)
        ax.set_title(f"{GROUP_LABELS[candidate.analysis_group]}: {candidate.variant}", fontsize=10, loc="left")
    axes[-1].set_xlabel("TEM1 residue position")
    fig.tight_layout()
    fig.savefig(FIGURES / "ni_candidate_residue_feature_examples.png", dpi=220)
    plt.close(fig)

    output_names = {
        "Ni_activation": "ni_activation_site_feature_mechanism.png",
        "Ni_inhibition": "ni_inhibition_site_feature_mechanism.png",
        "Ni_single_high_Vmax": "ni_high_vmax_site_feature_mechanism.png",
    }
    for group, mutations in NI_MECHANISM_FOCUS.items():
        block = group_summary[
            group_summary.analysis_group.eq(group) & group_summary.mutation.isin(mutations)
        ].copy()
        order = {mutation: index for index, mutation in enumerate(mutations)}
        block["focus_order"] = block.mutation.map(order)
        block = block.sort_values("focus_order")
        if block.empty:
            continue

        fig, (site_ax, feature_ax) = plt.subplots(
            2, 1, figsize=(13.2, 8.4), gridspec_kw={"height_ratios": [1.05, 1.35]}
        )
        site_ax.axvspan(1, 23, color="#d9dee4", alpha=0.42)
        for start, stop in ((68, 71), (128, 130), (162, 179), (232, 234)):
            site_ax.axvspan(start, stop, color="#e8b95f", alpha=0.18)
        previous_position = None
        close_rank = 0
        for row in block.sort_values("mutation_position").itertuples(index=False):
            interpretation = row.feature_interpretation_class
            color = {
                "expression_or_secretion": "#9099a3",
                "active_site_or_omega_loop": "#b4433d",
                "structural_context": "#397f79",
                "direct_residue_identity": "#ae7d36",
                "unresolved_feature": "#68788a",
            }.get(interpretation, "#68788a")
            site_ax.vlines(
                row.mutation_position, 0, row.mechanism_priority_score,
                color=color, linewidth=1.4, alpha=0.62,
            )
            site_ax.scatter(
                row.mutation_position, row.mechanism_priority_score,
                s=26 + 8 * np.sqrt(row.candidate_carriers), color=color,
                alpha=0.78, edgecolors="white", linewidths=0.45, zorder=3,
            )
            if previous_position is not None and row.mutation_position - previous_position <= 18:
                close_rank += 1
            else:
                close_rank = 0
            x_offset = (-9 if close_rank % 2 else 9) if close_rank else 0
            y_offset = 8 + 11 * close_rank
            site_ax.annotate(
                row.mutation, (row.mutation_position, row.mechanism_priority_score),
                xytext=(x_offset, y_offset), textcoords="offset points",
                ha="right" if x_offset < 0 else ("left" if x_offset > 0 else "center"),
                fontsize=8, color="#222222",
            )
            previous_position = row.mutation_position
        site_ax.set(
            xlim=(0, 287), ylim=(-0.02, 1.08), xlabel="TEM1 residue position",
            ylabel="Mechanism priority", title=f"{GROUP_LABELS[group]}: residue context and evidence",
        )
        site_ax.text(12, 1.01, "Signal peptide", ha="center", va="top", fontsize=8, color="#66717c")
        site_ax.text(170.5, 1.01, "Omega loop", ha="center", va="top", fontsize=8, color="#8a641f")

        plot = block.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(plot))
        feature_ax.hlines(
            y, plot.representative_wt_local_activation, plot.representative_variant_local_activation,
            color="#aeb6be", linewidth=1.7, alpha=0.76,
        )
        feature_ax.scatter(
            plot.representative_wt_local_activation, y, s=26, color="#6f7780",
            alpha=0.72, edgecolors="none", label="WT local activation",
        )
        feature_ax.scatter(
            plot.representative_variant_local_activation, y, s=34, color=GROUP_COLORS[group],
            alpha=0.78, edgecolors="none", label="Variant local activation",
        )
        for index, row in plot.iterrows():
            x = max(row.representative_wt_local_activation, row.representative_variant_local_activation)
            feature_ax.annotate(
                f"F{int(row.top_feature_id)}  delta={row.representative_local_delta:.2f}",
                (x, index), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5,
            )
        feature_ax.set_yticks(y, plot.mutation)
        feature_ax.set(
            xlabel="SAE activation in mutation-centered +/-2 aa window", ylabel="Mutation",
            title="Representative feature activation relative to WT",
        )
        activation_max = float(plot[[
            "representative_wt_local_activation", "representative_variant_local_activation"
        ]].to_numpy().max())
        activation_min = float(plot[[
            "representative_wt_local_activation", "representative_variant_local_activation"
        ]].to_numpy().min())
        feature_ax.set_xlim(min(-0.35, activation_min - 0.35), activation_max + max(1.6, activation_max * 0.20))
        feature_ax.legend(
            frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, -0.13), ncol=2,
        )
        fig.tight_layout()
        fig.savefig(FIGURES / output_names[group], dpi=220)
        plt.close(fig)


def table_html(frame, columns, limit=30):
    columns = [column for column in columns if column in frame]
    full = frame[columns].copy()
    block = full.head(limit).copy()
    for column in block.select_dtypes(include=["float"]).columns:
        block[column] = block[column].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    return block.to_html(index=False, classes="data", border=0, escape=True) + table_download_html(full, columns)


def report_table_html(frame, columns, limit=30):
    source_columns = [column for column, _ in columns if column in frame]
    labels = {column: label for column, label in columns if column in frame}
    full = frame[source_columns].copy()
    block = full.head(limit).copy().rename(columns=labels)
    for column in block.select_dtypes(include=["float"]).columns:
        block[column] = block[column].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    for column in block.select_dtypes(include=["bool"]).columns:
        block[column] = block[column].map({True: "是", False: "否"})
    return block.to_html(index=False, classes="data", border=0, escape=True) + table_download_html(full, source_columns)


def ni_focus_frame(group_summary, group):
    order = {mutation: index for index, mutation in enumerate(NI_MECHANISM_FOCUS[group])}
    block = group_summary[
        group_summary.analysis_group.eq(group) & group_summary.mutation.isin(order)
    ].copy()
    block["focus_order"] = block.mutation.map(order)
    block = block.sort_values("focus_order")
    block["sequence_region_zh"] = block.sequence_region.map(REGION_LABELS_ZH).fillna(block.sequence_region)
    block["feature_interpretation_zh"] = block.feature_interpretation_class.map(
        INTERPRETATION_LABELS_ZH
    ).fillna(block.feature_interpretation_class)
    block["feature_display"] = "F" + block.top_feature_id.astype(str) + ": " + block.top_feature_label.fillna("")
    block["heldout_supported"] = block.heldout_mutation_supported_fraction.gt(0)
    block["activity_state_supported"] = block.activity_state_supported_fraction.gt(0)
    block["active_vmax_supported"] = block.active_vmax_supported_fraction.gt(0)
    block["objective_supported"] = block.objective_supported_fraction.gt(0)
    return block


def ni_candidate_report_frame(candidate_summary, group):
    block = candidate_summary[candidate_summary.analysis_group.eq(group)].copy()
    block = block.sort_values(
        ["site_level_interpretability_score", "minimum_standardized_margin"], ascending=False
    ).head(10)
    if group in {"Ni_activation", "Ni_inhibition"}:
        block["experimental_ion_wt_vmax"] = 3.874412
        block["experimental_noion_wt_vmax"] = 3.814090
        block["ion_margin_vs_experimental_wt"] = block.predicted_ion_vmax_min - block.experimental_ion_wt_vmax
        block["noion_margin_vs_experimental_wt"] = block.predicted_noion_vmax_max - block.experimental_noion_wt_vmax
    return block


def write_outputs(integrated, associations, phenotype, objective, candidate_summary, group_summary):
    OUT.mkdir(parents=True, exist_ok=True)
    ANNOTATED.mkdir(parents=True, exist_ok=True)
    integrated.to_csv(OUT / "variant_mutation_residue_feature_links.csv.gz", index=False, compression="gzip")
    associations.to_csv(OUT / "mutation_feature_associations.csv", index=False)
    phenotype.to_csv(OUT / "sae_feature_experimental_vmax_correlations.csv", index=False)
    objective.to_csv(OUT / "sae_feature_objective_score_correlations.csv", index=False)
    candidate_summary.to_csv(OUT / "candidate_site_level_interpretability.csv", index=False)
    group_summary.to_csv(OUT / "group_mutation_mechanism_summary.csv", index=False)
    index_rows = []
    for group in CANDIDATE_GROUPS:
        block = candidate_summary[candidate_summary.analysis_group.eq(group)].copy()
        filename = f"TEM1_{group}_residue_SAE_annotated_candidates.csv"
        preferred = [
            "analysis_group", "variant", "mutation_count", "site_level_interpretability_score", "site_evidence_tier",
            "experimental_activity_state_correlated_sites", "experimental_active_vmax_correlated_sites",
            "heldout_mutation_supported_sites", "objective_correlated_mutation_sites",
            "opposing_activity_sites", "sae_interpretability_score", "interpretability_tier",
            "top_site_level_explanations", "minimum_standardized_margin", "minimum_component_task_spearman",
            "recommendation_status", "predicted_ion_vmax_min", "predicted_noion_vmax_max", "predicted_vmax_min",
            "margin_vs_wt_min", "variant_id", "aa_sequence",
        ]
        columns = [column for column in preferred if column in block] + [column for column in block if column not in preferred]
        block[columns].to_csv(ANNOTATED / filename, index=False)
        index_rows.append({
            "analysis_group": group, "filename": filename, "rows": len(block),
            "active_vmax_convergent": int(block.site_evidence_tier.eq("active_vmax_convergent_site_evidence").sum()),
            "activity_state_convergent": int(block.site_evidence_tier.eq("activity_state_convergent_site_evidence").sum()),
            "single_source_site_evidence": int(block.site_evidence_tier.eq("single_source_site_evidence").sum()),
        })
    pd.DataFrame(index_rows).to_csv(ANNOTATED / "residue_SAE_candidate_file_index.csv", index=False)
    readme = [
        "# TEM1 残基级 SAE 注释候选", "",
        "这些 CSV 将每个候选的突变位点与 WT 同位点 SAE 差分、重复突变的留出载体验证、实验 Vmax 相关和目标分数相关结合。所有机制解释均为待实验验证的假设。",
        "", "| group | file | rows | active-Vmax convergent | activity-state convergent | single-source |", "|---|---|---:|---:|---:|---:|",
    ]
    for row in index_rows:
        readme.append(f"| `{row['analysis_group']}` | [`{row['filename']}`]({row['filename']}) | {row['rows']} | {row['active_vmax_convergent']} | {row['activity_state_convergent']} | {row['single_source_site_evidence']} |")
    readme += [
        "", "## 关键列", "", "| column | meaning |", "|---|---|",
        "| `site_level_interpretability_score` | 各突变最佳局部 feature 证据的平均分，综合局部差分、留出突变关联、实验 Vmax 与目标分数相关。 |",
        "| `site_evidence_tier` | 区分 active-only Vmax、全范围活性状态、留出突变和模型目标支持；active-Vmax 层级证据最强。 |",
        "| `top_site_level_explanations` | `mutation -> feature@position, delta, evidence type, feature label`。 |",
        "| `opposing_activity_sites` | 激活的 feature 与实验高 Vmax 或目标分数负相关的突变位点数量。 |",
    ]
    (ANNOTATED / "README_zh.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    output_readme = [
        "# TEM1 金属候选残基级 SAE 输出", "",
        "当前分析使用 TEM1_metal_v2 单一 1 mM 金属条件、ESMC-6B layer 60 和 k=64/codebook 16384 SAE。SAE 只接收序列，不接收金属条件；机制结论均为待实验验证的假设。", "",
        "## 文件", "", "| file | meaning |", "|---|---|",
        "| `TEM1_metal_SAE_residue_mechanism_report_zh.html` | Ni 激活、Ni 抑制和 Ni 高 Vmax 的中文图文机制报告。 |",
        "| `variant_mutation_residue_feature_links.csv.gz` | 每个候选、每个突变与局部 SAE feature 的 WT/变体激活差及全部证据。 |",
        "| `mutation_feature_associations.csv` | 重复突变的发现/留出载体与匹配对照统计。 |",
        "| `sae_feature_experimental_vmax_correlations.csv` | feature 与实验 Vmax 的全范围及 active-only 相关。 |",
        "| `sae_feature_objective_score_correlations.csv` | feature 与候选模型目标分数的相关，属于模型内部证据。 |",
        "| `candidate_site_level_interpretability.csv` | 逐候选位点级解释分、证据层级和预测表型。 |",
        "| `group_mutation_mechanism_summary.csv` | 逐任务逐突变的结构、代表 feature、WT/变体激活、相关统计与机制置信度。 |",
        "| `TEM1_residue_structural_context.csv` | WT AlphaFold 结构中的区域、暴露代理、pLDDT 与催化残基距离。 |", "",
        "## 关键判读列", "", "| column | meaning |", "|---|---|",
        "| `representative_wt_local_activation` / `representative_variant_local_activation` | WT 与变体在突变位点 +/-2 aa 内的代表 feature 最大激活。 |",
        "| `representative_local_delta` | 变体激活减 WT 激活；大差值不等于功能机制。 |",
        "| `heldout_rank_biserial_effect` / `heldout_association_fdr_q_value` | 重复突变在未用于发现的载体中，相对匹配对照的留出效应与 FDR。 |",
        "| `vmax_activity_state_partial_spearman` | 校正突变数和离子类别后的全范围 Vmax 相关，可能主要区分失活与活性状态。 |",
        "| `active_only_vmax_spearman` | 仅在 Active 样本内部的连续 Vmax 相关；本轮没有 feature 通过 FDR。 |",
        "| `feature_interpretation_class` | 氨基酸身份、表达/分泌、催化近邻、结构环境或未解析 feature。 |",
        "| `mechanism_confidence_zh` | 结合结构、留出突变和实验相关后的保守置信度；身份 feature 被降权。 |",
        "| `mechanism_hypothesis_zh` | 可被单点、金属滴定、表达归一化和动力学实验判伪的机制假设。 |", "",
        "## 候选拆分文件", "",
        "逐目标候选 CSV 及字段说明见 [`annotated_candidates/README_zh.md`](annotated_candidates/README_zh.md)。", "",
    ]
    (OUT / "README_zh.md").write_text("\n".join(output_readme), encoding="utf-8")


def write_report(integrated, associations, phenotype, candidate_summary, group_summary):
    set_table_export_context("TEM1_metal_SAE_residue")
    heldout = associations[associations.heldout_association_supported]
    activity_state_features = phenotype[phenotype.experimental_activity_state_supported]
    active_vmax_features = phenotype[phenotype.experimental_active_vmax_supported]
    tier_counts = candidate_summary.groupby(["analysis_group", "site_evidence_tier"]).size().rename("candidates").reset_index()
    plot_names = {
        "Ni_activation": "ni_activation_site_feature_mechanism.png",
        "Ni_inhibition": "ni_inhibition_site_feature_mechanism.png",
        "Ni_single_high_Vmax": "ni_high_vmax_site_feature_mechanism.png",
    }
    chapter_notes = {
        "Ni_activation": (
            "本报告沿用当前候选文件定义：Ni 激活表示 1 mM Ni 条件下 Vmax 高于 WT，同时 Noion 活性被压低。"
            "I171C 是最清晰的结构锚点：位于 omega loop，距催化残基约 8.65 A，并有重复载体留出支持；"
            "D231E 离催化残基约 3.81 A，但目前主要是局部 SAE 与结构支持；A222Y 重复出现较多，更符合远程稳定性或构象效应。"
            "F6G、A9R、P12W 位于信号肽，只能优先解释为分泌或周质表达改变。"
        ),
        "Ni_inhibition": (
            "本报告沿用当前候选文件定义：Ni 抑制表示 Noion Vmax 较高，而加入 1 mM Ni 后 Vmax 明显下降。"
            "E169T、T69V 和 N173M 构成最值得实验拆分的核心：E169T/N173M 位于 omega loop，T69V 位于 SXXK 催化基序；"
            "三者均有重复载体留出关联，但 E169T 的主 feature 主要识别突变后 T 身份，不能作为额外机制证据；"
            "T69V/N173M 仍保留非身份局部 feature。Q37D 的表面酸性侧链提供潜在静电或弱配位假设，但没有直接 Ni 结合证据。"
        ),
        "Ni_single_high_Vmax": (
            "该任务只要求 1 mM Ni 条件下 Vmax 超过实验 WT，不要求 Noion 形成差异。"
            "I171C、M67Q、S122D 分别落在 omega loop、SXXK 近邻和活性位点壁附近；F58Y/A222Y 更像远程稳定性或构象调节。"
            "不过 active-only Vmax 显著 feature 数为 0，因此这些位点不能被表述为已经解释了活性变体内部的连续高 Vmax。"
        ),
    }
    chapter_html = []
    mechanism_columns = [
        ("mutation", "突变"), ("candidate_carriers", "候选载体数"),
        ("sequence_region_zh", "结构区域"), ("exposure_proxy", "暴露代理"),
        ("minimum_catalytic_CA_distance_A", "距催化残基 Cα / A"),
        ("feature_display", "代表 SAE feature"), ("feature_interpretation_zh", "feature 类型"),
        ("representative_wt_local_activation", "WT 局部激活"),
        ("representative_variant_local_activation", "变体局部激活"),
        ("representative_local_delta", "激活差"), ("heldout_supported", "留出支持"),
        ("mechanism_axis_zh", "可能作用轴"), ("mechanism_confidence_zh", "机制置信度"),
        ("mechanism_hypothesis_zh", "机制假设"),
    ]
    evidence_columns = [
        ("mutation", "突变"), ("heldout_validation_mean_delta", "留出载体平均差"),
        ("matched_control_mean_delta", "匹配对照平均差"),
        ("heldout_rank_biserial_effect", "留出效应"),
        ("heldout_association_fdr_q_value", "留出 FDR q"),
        ("vmax_activity_state_partial_spearman", "全范围 Vmax partial rho"),
        ("vmax_activity_state_fdr_q_value", "全范围 FDR q"),
        ("active_only_vmax_spearman", "active-only Vmax rho"),
        ("active_only_vmax_fdr_q_value", "active-only FDR q"),
        ("objective_score_spearman", "候选目标 rho"),
        ("objective_score_fdr_q_value", "目标 FDR q"),
        ("activity_state_supported", "活性状态支持"),
        ("active_vmax_supported", "active-only 支持"),
        ("objective_supported", "目标分数支持"),
    ]
    for group in NI_MECHANISM_FOCUS:
        mechanisms = ni_focus_frame(group_summary, group)
        candidates = ni_candidate_report_frame(candidate_summary, group)
        if group in {"Ni_activation", "Ni_inhibition"}:
            candidate_columns = [
                ("variant", "候选变体"), ("mutation_count", "突变数"),
                ("predicted_ion_vmax_min", "预测 Ni Vmax 下界"),
                ("experimental_ion_wt_vmax", "Ni 实验 WT"),
                ("ion_margin_vs_experimental_wt", "Ni 相对 WT"),
                ("predicted_noion_vmax_max", "预测 Noion Vmax 上界"),
                ("experimental_noion_wt_vmax", "Noion 实验 WT"),
                ("noion_margin_vs_experimental_wt", "Noion 相对 WT"),
                ("minimum_standardized_margin", "最小标准化边际"),
                ("minimum_component_task_spearman", "最弱组件 Spearman"),
                ("site_level_interpretability_score", "位点解释分"),
                ("site_evidence_tier", "证据层级"),
            ]
        else:
            candidate_columns = [
                ("variant", "候选变体"), ("mutation_count", "突变数"),
                ("predicted_vmax_min", "预测 Ni Vmax 下界"),
                ("experimental_WT", "Ni 实验 WT"), ("margin_vs_wt_min", "相对 WT"),
                ("minimum_standardized_margin", "最小标准化边际"),
                ("minimum_component_task_spearman", "最弱组件 Spearman"),
                ("site_level_interpretability_score", "位点解释分"),
                ("site_evidence_tier", "证据层级"),
            ]
        chapter_html.append(f"""
<section id="{group}"><h2>{NI_CHAPTER_TITLES[group]}</h2>
<div class="insight">{chapter_notes[group]}</div>
<img src="figures/{plot_names[group]}" alt="{GROUP_LABELS[group]} residue and SAE feature mechanism">
<h3>重点氨基酸与代表 feature</h3>
{report_table_html(mechanisms, mechanism_columns, 20)}
<details><summary>展开统计证据表</summary>
{report_table_html(mechanisms, evidence_columns, 20)}
</details>
<h3>优先候选及其预测表型</h3>
{report_table_html(candidates, candidate_columns, 10)}
</section>""")

    validation_priorities = pd.DataFrame([
        ["Ni 激活", "I171C", "omega loop；身份 feature 已降权，保留非身份留出信号", "先做单点；随后与 D231E 或 A222Y 组成双点", "区分催化环效应与远程稳定性效应"],
        ["Ni 激活", "D231E", "KSG 近邻，距催化残基约 3.81 A", "单点 Ni 梯度动力学", "检验活性位点几何/静电假设"],
        ["Ni 抑制", "E169T", "omega loop；F2319 主要为 T 身份 feature", "单点与 N173M 双点并行", "检验 Ni 是否放大 omega loop 扰动"],
        ["Ni 抑制", "T69V", "SXXK 催化基序 / F8412", "优先单点，严格测 Noion 与 Ni", "直接评估催化位点几何改变"],
        ["Ni 抑制", "Q37D", "表面酸性位点", "0-3 mM Ni 滴定并测热稳定性", "检验弱配位/静电与非特异失稳"],
        ["Ni 高 Vmax", "M67Q / S122D", "SXXK 近邻 / 活性位点壁", "分别做单点，不先组合", "验证是否真能提高 active-only 连续 Vmax"],
        ["表达对照", "F6G / A9R / P12W", "信号肽", "同步测成熟周质蛋白量", "排除表达量变化被误当催化机制"],
    ], columns=["任务", "优先突变", "结构/feature 依据", "建议实验", "判别目标"])
    priority_html = ""
    priority_path = ROOT / "output/conditioned_training/candidates/TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_priority.csv"
    if priority_path.exists():
        priority = pd.read_csv(priority_path)
        priority = priority[
            priority.analysis_group.isin(["Ni_activation", "Ni_inhibition", "Ni_single_high_Vmax"])
            & priority.combined_priority_rank_within_task.le(10)
        ].sort_values(["analysis_group", "combined_priority_rank_within_task"])
        priority_html = f"""
<h2>Ni 候选综合实验优先级</h2>
<p>该排名将工程价值 60% 与可解释性 40% 合并，并对 4/5 点候选施加实验复杂度惩罚。工程价值原始分保持不变，因此可以分别按工程价值、可解释性或综合排名筛选。</p>
{table_html(priority, ["objective_zh","variant","mutation_count","engineering_effect_raw","conservative_margin_vs_experimental_WT","engineering_value_score","engineering_value_rank_within_task","interpretability_priority_score","interpretability_rank_within_task","experimental_complexity_penalty","combined_priority_score","combined_priority_rank_within_task","heldout_supported_sites","mechanistic_feature_sites","identity_feature_sites","signal_or_secretion_sites","experimental_priority_tier"], 30)}
<p><a href="../../../candidates/TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_priority.csv">下载全部 Fe/Ni/Noion 综合排名</a>；<a href="../../../candidates/TEM1_metal_experimental_priority/README_zh.md">查看评分公式和字段说明</a>。</p>
"""
    report = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TEM1 金属候选残基级 SAE 机制解释</title><style>
body{{font-family:Arial,"Microsoft YaHei",sans-serif;margin:0;color:#20242a;background:#f7f8fa;line-height:1.65}}main{{max-width:1320px;margin:auto;padding:28px 38px 64px;background:white}}
nav{{display:flex;gap:16px;flex-wrap:wrap;padding-bottom:14px;border-bottom:1px solid #d9dde2}}h1{{font-size:30px;margin-bottom:6px}}h2{{margin-top:42px;border-bottom:2px solid #2b6f6d;padding-bottom:7px}}h3{{margin-top:25px}}.subtitle{{color:#5d6670;margin-top:0}}.note,.warn,.insight{{padding:12px 16px;margin:15px 0;border-radius:4px}}.note{{background:#eef7f5;border-left:4px solid #2b7a78}}.warn{{background:#fff3e4;border-left:4px solid #d8892f}}.insight{{background:#f2f5f7;border-left:4px solid #64798a}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin:18px 0}}.stat{{border:1px solid #dfe3e7;border-radius:6px;padding:12px 14px;background:#fbfcfd}}.stat b{{display:block;font-size:23px;color:#245f5d}}.toc{{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}}.toc a{{border:1px solid #cfd7dd;border-radius:5px;padding:5px 10px;text-decoration:none;background:#fafbfc}}
img{{max-width:100%;height:auto;margin:12px 0 24px}}table.data{{border-collapse:collapse;width:100%;display:block;overflow-x:auto;font-size:12px;margin:10px 0 18px}}table.data th,table.data td{{border-bottom:1px solid #dde1e4;padding:7px 8px;text-align:left;vertical-align:top}}table.data th{{background:#edf1f3;white-space:nowrap;position:sticky;top:0}}table.data tr:nth-child(even){{background:#fafbfc}}.table-download{{font-size:12px;color:#626b74;margin:5px 0 18px}}.table-download code{{white-space:normal;word-break:break-all}}details{{margin:10px 0 20px}}summary{{cursor:pointer;color:#245f5d;font-weight:600}}code{{background:#f1f1f1;padding:1px 4px}}a{{color:#1769aa}}.small{{font-size:12px;color:#66717c}}
</style></head><body><main>
<nav><a href="../TEM1_metal_ESMC6B_SAE_interpretability_report_zh.html">序列级 SAE 报告</a><a href="../../../report/by_type/TEM1_metal_report_zh.html">TEM1 金属主报告</a><a href="../../../report/conditioned_plm_report_zh.html">完整总报告</a></nav>
<h1>TEM1 金属候选残基级 ESMC-6B SAE 机制解释</h1>
<p class="subtitle">Ni 激活、Ni 抑制与 Ni 单条件高 Vmax 的氨基酸位点、SAE feature、结构环境和实验优先级</p>
<p>ESMC-6B layer 60、SAE k=64/codebook 16384；513 条序列、9,389,952 条残基-feature 激活。每个突变均与 WT 同位点 ±{LOCAL_WINDOW} aa 窗口比较。</p>
<div class="warn"><b>机制边界：</b>SAE 激活表示模型表征变化，不等于物理金属结合。候选目标分数来自已有 top2 回归模型，存在选择偏差；只有实验 Vmax 相关属于实验标签证据。留出载体验证减少了同样本发现/验证偏差，但多点突变仍存在上位性混杂。</div>
<div class="stats"><div class="stat"><b>{len(heldout)}</b>留出支持的突变-feature 关联</div><div class="stat"><b>{len(activity_state_features)}</b>全范围活性状态相关 feature</div><div class="stat"><b>{len(active_vmax_features)}</b>active-only Vmax 显著正相关 feature</div><div class="stat"><b>1 mM</b>当前 TEM1_metal_v2 Ni/Fe 浓度</div></div>
<div class="toc"><a href="#Ni_activation">Ni 激活</a><a href="#Ni_inhibition">Ni 抑制</a><a href="#Ni_single_high_Vmax">Ni 高 Vmax</a><a href="#synthesis">机制综合</a><a href="#validation">实验验证</a></div>
<h2>数据血缘与分析方法</h2>
<p>当前候选及回归头来自 <code>/home/admin1/github/PLM/test_data/TEM1_metal_v2/</code>，单一金属浓度按已确认信息解释为 <b>1 mM</b>。旧版 100 uM/1 mM 混合数据未用于这批 v2 候选。<a href="../../../report/by_type/data/TEM1_metal_v2_lineage_audit.json">查看逐行血缘审计</a>。</p>
<p>重复突变先用一半载体发现局部 feature，再用另一半载体与同目标、相近突变数且该位点未突变的候选比较。结构距离来自 WT AlphaFold 模型；ESMC-6B 是序列模型，本身没有接收 Ni 浓度或结合构象，因此“Ni 特异性”仍来自条件回归任务，而不是 SAE 单独证明。</p>
<p>若 <code>TEM1-local X-focused</code> 的 X 与突变后氨基酸相同，则该 feature 被归为“氨基酸身份特征”并显著降权。它可以确认模型感知到替换，但不能作为催化、配位或高 Vmax 机制。</p>
<div class="note"><b>关键判定：</b>全范围相关主要区分 inactive、WT-like 和 high 状态。当前 active-only Vmax 显著正相关 feature 为 <b>{len(active_vmax_features)}</b>，所以报告最高只给“中等”机制置信度；所有高 Vmax 解释都必须经单点动力学验证。</div>
{report_table_html(tier_counts,[("analysis_group","任务"),("site_evidence_tier","证据层级"),("candidates","候选数")],40)}
<img src="figures/mutation_feature_association_map.png" alt="Mutation feature association map">
<img src="figures/mutation_site_evidence_position_map.png" alt="Mutation site position map">
{''.join(chapter_html)}
<section id="synthesis"><h2>跨任务机制综合</h2>
<p><b>第一类：催化环/活性位点几何。</b> I171C、E169T、N173M 集中在 omega loop，T69V、M67Q、D231E 靠近 SXXK/KSG 催化区域。这些位点最适合解释为水网络、底物定位或催化构象改变，而不是直接形成新的强 Ni 配位位点。</p>
<p><b>第二类：表面电荷与潜在弱配位。</b> Q37D、K109F、A211K/Q、R238H 等可能改变局部静电、Ni 富集或远程构象，但 SAE 证据尚不能区分特异 Ni 作用与一般稳定性变化。</p>
<p><b>第三类：表达与分泌。</b> F6G、A9R、P12W、V8S、I11A、F13A 位于信号肽。它们可能改变 Sec 导出、信号肽切割或周质成熟蛋白量；若不测表达量，Vmax 变化不能归因于单位酶分子的催化机制。</p>
<p><b>第四类：远程稳定性/上位性。</b> A222Y、F58Y 等重复出现并有留出 SAE 关联，但距催化中心较远。它们更适合作为稳定性背景突变，与催化近邻单点分阶段组合。</p>
<img src="figures/ni_candidate_residue_feature_examples.png" alt="Ni candidate residue feature examples">
</section>
<h2>实验 Vmax 相关 feature</h2>
<p>partial Spearman 对突变数和 Ion 类别进行了秩残差校正；active-only 相关避免结果完全由失活端点驱动。</p>
{report_table_html(phenotype,[("feature_id","feature"),("feature_label","描述"),("vmax_partial_spearman_adjusted_mutation_count_ion","全范围 partial rho"),("vmax_partial_fdr_q_value","全范围 FDR q"),("active_only_vmax_spearman","active-only rho"),("active_only_fdr_q_value","active-only FDR q"),("experimental_activity_state_supported","活性状态支持"),("experimental_active_vmax_supported","active-only 支持")],25)}
<img src="figures/top_feature_experimental_vmax_correlations.png" alt="Experimental Vmax feature correlations">
{priority_html}
<section id="validation"><h2>实验验证优先级</h2>
{table_html(validation_priorities, list(validation_priorities.columns), len(validation_priorities))}
<p>建议先完成所有重点单点，再组合两个已经分别验证为正向的位点。Ni 梯度至少覆盖 0、0.1、0.3、1 和 3 mM，并同时测 Vmax、Km、可溶/周质成熟蛋白量与热稳定性。只有当单点方向复现后，才进入三点及以上组合，避免多点上位性把 SAE 解释变成载体相关假象。</p>
<div class="warn"><b>判伪条件：</b>若单点在 Ni/Noion 下没有复现方向，或效应在按成熟蛋白量归一化后消失，则相应“催化/金属响应”假设应被否定并重新归类为表达量或多点上位性效应。</div>
</section>
<h2>下载结果</h2>
<p><a href="README_zh.md">全部输出与字段说明</a>；<a href="variant_mutation_residue_feature_links.csv.gz">逐候选逐突变 feature 链接</a>；<a href="mutation_feature_associations.csv">重复突变留出关联</a>；<a href="sae_feature_experimental_vmax_correlations.csv">实验 Vmax 相关</a>；<a href="group_mutation_mechanism_summary.csv">逐目标突变机制摘要</a>；<a href="annotated_candidates/README_zh.md">按目标拆分候选与字段说明</a>。</p>
<p class="small">所有图中的标签使用英语以避免渲染乱码；HTML 正文和机制解释使用中文。SAE feature 的 TEM1-local 描述是当前数据集内的统计注释，不是 ESM Atlas 官方生物学注释。</p>
</main></body></html>"""
    (OUT / "TEM1_metal_SAE_residue_mechanism_report_zh.html").write_text(report, encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(BASE / "metal_sae_analysis_sequences.csv")
    membership = pd.read_csv(BASE / "metal_sae_analysis_membership.csv")
    arrays = load_residue_arrays()
    offsets = sequence_offsets(arrays["sequence_index"], len(metadata))
    id_to_index = {str(value): index for index, value in enumerate(metadata.variant_id)}
    wt_row = metadata[metadata.analysis_group.eq("WT")].iloc[0]
    wt_matrix = dense_sequence(arrays, offsets, id_to_index[str(wt_row.variant_id)], len(wt_row.aa_sequence))
    descriptions, labels = concise_descriptions()
    structure = structural_context(wt_row.aa_sequence)
    structure.to_csv(OUT / "TEM1_residue_structural_context.csv", index=False)

    base_links, links, candidates = local_feature_links(
        metadata, arrays, offsets, wt_matrix, id_to_index, descriptions, labels
    )
    local_annotations = tem1_local_feature_annotations(set(base_links.feature_id.astype(int)), arrays, metadata)
    local_annotations.to_csv(OUT / "TEM1_local_SAE_feature_annotations.csv", index=False)
    for row in local_annotations.itertuples(index=False):
        if not str(labels.get(int(row.feature_id), "")).strip():
            labels[int(row.feature_id)] = row.local_label
        if not str(descriptions.get(int(row.feature_id), "")).strip():
            descriptions[int(row.feature_id)] = row.local_description
    for frame in (base_links, links):
        frame["feature_label"] = frame.feature_id.map(labels).fillna("")
        frame["feature_description"] = frame.feature_id.map(descriptions).fillna("")
    candidate_unique = candidates.drop_duplicates("variant_id").reset_index(drop=True)
    pairs, mutation_sets = discover_mutation_feature_pairs(base_links, candidate_unique)
    queries, query_lookup, query_values, wt_values = query_local_deltas(
        pairs, candidate_unique, metadata, arrays, offsets, wt_matrix, id_to_index
    )
    associations = mutation_feature_associations(
        pairs, candidate_unique, candidates, mutation_sets, query_lookup, query_values, wt_values,
        descriptions, labels,
    )

    pooled_cache = np.load(BASE / "esmc6b_sae_layer60_features.npz", allow_pickle=True)
    pooled_ids = pooled_cache["variant_ids"].astype(str)
    pooled = np.log1p(np.maximum(pooled_cache["features"].astype(np.float32), 0))
    pooled_lookup = {value: index for index, value in enumerate(pooled_ids)}
    feature_ids = set(base_links.feature_id.astype(int))
    phenotype, experimental = phenotype_correlations(
        feature_ids, metadata, membership, pooled, pooled_lookup, descriptions, labels
    )
    objective = objective_correlations(feature_ids, candidates, pooled, pooled_lookup, descriptions, labels)
    integrated = integrate_links(links, associations, phenotype, objective, structure)
    candidate_summary = candidate_site_summary(integrated, candidates)
    group_summary = group_mutation_summary(integrated, structure)
    write_outputs(integrated, associations, phenotype, objective, candidate_summary, group_summary)
    save_figures(integrated, associations, phenotype, experimental, candidate_summary, group_summary, pooled, pooled_lookup)
    write_report(integrated, associations, phenotype, candidate_summary, group_summary)
    print({
        "local_link_rows": len(integrated), "unique_mutations": integrated.mutation.nunique(),
        "heldout_supported_associations": int(associations.heldout_association_supported.sum()),
        "experimental_activity_state_features": int(phenotype.experimental_activity_state_supported.sum()),
        "experimental_active_vmax_features": int(phenotype.experimental_active_vmax_supported.sum()),
        "active_vmax_convergent_candidates": int(candidate_summary.site_evidence_tier.eq("active_vmax_convergent_site_evidence").sum()),
        "activity_state_convergent_candidates": int(candidate_summary.site_evidence_tier.eq("activity_state_convergent_site_evidence").sum()),
        "output": str(OUT),
    })


if __name__ == "__main__":
    main()

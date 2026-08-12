"""Export a standalone EYFP/TEM1 variant handoff catalog."""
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
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
PLM = ROOT.parent
BASE = ROOT / "output/conditioned_training"
CANDIDATES = BASE / "candidates"
SOURCE_PACKAGE = CANDIDATES / "wetlab_task_packages"
OUT_ROOT = BASE / "handoff"
OUT = OUT_ROOT / "variant_catalog_20260729"
ZIP_PATH = OUT_ROOT / "variant_catalog_20260729.zip"

AA = set("ACDEFGHIKLMNPQRSTVWY")
MODEL_SLUG = {
    "SaProt-650M": "saprot_650m",
    "DPLM-2-650M": "dplm2_650m",
    "ESMC-600M": "esmc_600m",
}


def read_fasta(path: Path) -> str:
    return "".join(
        line.strip() for line in path.read_text().splitlines() if not line.startswith(">")
    )


WT = {
    "EYFP": read_fasta(PLM / "test_data/EYFP_TMP/WT-EYFP.fasta"),
    "TEM1": read_fasta(PLM / "test_data/TEM1_metal_v2/TEM1_WT.fasta"),
}


def canonical_mutation(value) -> str:
    text = str(value).strip()
    if text.lower() in {"", "nan", "wt", "wild-type", "wild_type"}:
        return "wild-type"
    parts = []
    for raw in text.split(","):
        match = re.fullmatch(r"([A-Z])_?(\d+)_?([A-Z])", raw.strip())
        if not match:
            return text
        parts.append((int(match.group(2)), f"{match.group(1)}{match.group(2)}{match.group(3)}"))
    return ",".join(item for _, item in sorted(parts))


def mutation_parts(value: str):
    if value == "wild-type":
        return []
    output = []
    for raw in str(value).split(","):
        match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", raw)
        if not match:
            return None
        output.append((match.group(1), int(match.group(2)), match.group(3)))
    return output


def reconstruct(protein: str, mutation: str):
    parts = mutation_parts(mutation)
    if parts is None:
        return "", "unparseable_mutation"
    sequence = list(WT[protein])
    offset = 6 if protein == "EYFP" else 0
    for source, position, destination in parts:
        index = position + offset - 1
        if not (0 <= index < len(sequence)):
            return "", "position_out_of_range"
        if sequence[index] != source:
            return "", f"source_residue_mismatch_{source}{position}_{sequence[index]}"
        sequence[index] = destination
    return "".join(sequence), "reconstructed_and_validated"


def valid_sequence(value, protein: str) -> bool:
    text = str(value)
    return len(text) == len(WT[protein]) and set(text) <= AA


def first_existing_sequence(row, protein: str):
    for column in (
        "aa_sequence",
        "mutant_full_sequence",
        "handoff_candidate_full_sequence",
    ):
        if column in row.index and pd.notna(row[column]) and valid_sequence(row[column], protein):
            return str(row[column])
    return ""


def full_position(protein: str, candidate_position: int) -> int:
    return candidate_position + 6 if protein == "EYFP" else candidate_position


def sequence_annotation(protein: str, mutation: str, existing_sequence: str):
    rebuilt, status = reconstruct(protein, mutation)
    if existing_sequence:
        if rebuilt and rebuilt != existing_sequence:
            sequence = existing_sequence
            status = "existing_sequence_disagrees_with_reconstruction"
        else:
            sequence = existing_sequence
            status = "existing_sequence_validated" if rebuilt else "existing_sequence_only"
    else:
        sequence = rebuilt

    parts = mutation_parts(mutation) or []
    full_positions = [full_position(protein, position) for _, position, _ in parts]
    if protein == "TEM1":
        biological_signal_end = 23
        operational_end = 24
        signal_hits = [raw for raw, pos in zip(mutation.split(","), full_positions) if pos <= 23]
        operational_hits = [raw for raw, pos in zip(mutation.split(","), full_positions) if pos <= 24]
        signal_sequence = sequence[:23] if sequence else ""
        mature_sequence = sequence[23:] if sequence else ""
        operational_prefix = sequence[:24] if sequence else ""
        after_operational_prefix = sequence[24:] if sequence else ""
        signal_status = "TEM1_Sec_signal_peptide_residues_1_23_mature_chain_starts_H24"
    else:
        biological_signal_end = 0
        operational_end = 10
        signal_hits = []
        operational_hits = [
            raw for raw, pos in zip(mutation.split(","), full_positions) if pos <= 10
        ]
        signal_sequence = ""
        mature_sequence = sequence
        operational_prefix = sequence[:10] if sequence else ""
        after_operational_prefix = sequence[10:] if sequence else ""
        signal_status = "no_confirmed_signal_peptide; operational_AF3_low_confidence_prefix_1_10"

    return {
        "handoff_candidate_full_sequence": sequence,
        "handoff_candidate_signal_peptide_sequence": signal_sequence,
        "handoff_candidate_mature_sequence": mature_sequence,
        "handoff_candidate_operational_nterm_prefix_sequence": operational_prefix,
        "handoff_candidate_after_operational_nterm_prefix_sequence": after_operational_prefix,
        "handoff_biological_signal_peptide_mutations": ";".join(signal_hits),
        "handoff_operational_nterm_mutations": ";".join(operational_hits),
        "handoff_biological_signal_peptide_mutation_count": len(signal_hits),
        "handoff_operational_nterm_mutation_count": len(operational_hits),
        "handoff_biological_signal_peptide_end_full_position": biological_signal_end,
        "handoff_operational_nterm_exclusion_end_full_position": operational_end,
        "handoff_operational_nterm_filter_pass": len(operational_hits) == 0,
        "handoff_signal_annotation": signal_status,
        "handoff_sequence_validation_status": status,
    }


def augment_sequences(frame: pd.DataFrame, protein=None) -> pd.DataFrame:
    output = frame.copy()
    if protein is not None:
        output["handoff_protein"] = protein
    elif "handoff_protein" not in output:
        if "protein" not in output:
            raise ValueError("Protein is unavailable")
        output["handoff_protein"] = output["protein"]

    mutation_column = next(
        (name for name in ("handoff_mutation", "variant", "mutation", "genotype") if name in output),
        None,
    )
    if mutation_column is None:
        raise ValueError("Mutation column is unavailable")
    output["handoff_mutation"] = output[mutation_column].map(canonical_mutation)

    annotations = []
    for _, row in output.iterrows():
        row_protein = str(row["handoff_protein"])
        existing = first_existing_sequence(row, row_protein)
        annotations.append(sequence_annotation(row_protein, row["handoff_mutation"], existing))
    annotations = pd.DataFrame(annotations, index=output.index)
    for column in annotations:
        output[column] = annotations[column]

    output["handoff_wild_type_full_sequence"] = output.handoff_protein.map(WT)
    output["handoff_wild_type_signal_peptide_sequence"] = output.handoff_protein.map(
        {"EYFP": "", "TEM1": WT["TEM1"][:23]}
    )
    output["handoff_wild_type_mature_sequence"] = output.handoff_protein.map(
        {"EYFP": WT["EYFP"], "TEM1": WT["TEM1"][23:]}
    )
    output["handoff_variant_id"] = [
        hashlib.sha256(f"{protein_name}|{sequence}".encode()).hexdigest()[:20]
        if sequence else ""
        for protein_name, sequence in zip(
            output.handoff_protein, output.handoff_candidate_full_sequence
        )
    ]
    return output


def task_prefix(task: str) -> str:
    match = re.fullmatch(r"EYFP_pH_(.+)_fitness", task)
    if match:
        return f"pH_{match.group(1).replace('.', '_')}_fitness"
    match = re.fullmatch(r"EYFP_temp_(\d+)_fitness", task)
    if match:
        return f"{match.group(1)}C_fitness"
    if task == "EYFP_45C_adj_melting_temperature":
        return "45C_adj_melting_temperature"
    match = re.fullmatch(r"TEM1_temp_(\d+)_(log10Vmax_median|log10Km_median|log10Cata)", task)
    if match:
        label = {
            "log10Vmax_median": "log10Vmax",
            "log10Km_median": "log10Km",
            "log10Cata": "log10Cata",
        }[match.group(2)]
        return f"{match.group(1)}C_{label}"
    match = re.fullmatch(r"TEM1_metal_(Fe|Ni|Noion)_(log10Vmax_median|log10Km_median)", task)
    if match:
        label = "log10Vmax" if "Vmax" in match.group(2) else "log10Km"
        return f"{match.group(1)}_{label}"
    return re.sub(r"[^A-Za-z0-9]+", "_", task).strip("_")


def experimental_wt_values():
    result = {}
    for value in ("4.5", "5", "6", "7", "8", "9", "9.5"):
        result[f"EYFP_pH_{value}_fitness"] = 1.0

    eyfp = pd.read_csv(PLM / "test_data/EYFP_TMP/YFP_fitness_Tm.tsv", sep="\t")
    wt_eyfp = eyfp[eyfp.genotype.eq("wild-type")]
    for temperature, frame in wt_eyfp.groupby("temperature"):
        result[f"EYFP_temp_{int(temperature)}_fitness"] = float(frame.fitness.median())
    result["EYFP_45C_adj_melting_temperature"] = float(
        wt_eyfp.adj_melting_temperature.dropna().median()
    )

    tem = pd.read_csv(
        PLM / "test_data/temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv"
    )
    wt_columns = {
        "log10Km_median": "Km_WT",
        "log10Vmax_median": "Vmax_WT",
        "log10Cata": "log10Cata_WT",
    }
    for temperature, frame in tem.groupby("Temperature"):
        for target, wt_column in wt_columns.items():
            result[f"TEM1_temp_{int(temperature)}_{target}"] = float(frame[wt_column].median())

    metal = pd.read_csv(PLM / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv")
    for ion, frame in metal.groupby("Ion"):
        result[f"TEM1_metal_{ion}_log10Km_median"] = float(frame.Km_WT.median())
        result[f"TEM1_metal_{ion}_log10Vmax_median"] = float(frame.Vmax_WT.median())
    return result


EXPERIMENTAL_WT = experimental_wt_values()


def add_wt_prediction_columns(frame, task_order: str, head_metadata: pd.DataFrame):
    output = frame.copy()
    metadata = head_metadata.set_index(["task", "model"])
    for task in str(task_order).split(";"):
        if not task:
            continue
        prefix = task_prefix(task)
        output[f"experimental_WT_{prefix}"] = EXPERIMENTAL_WT.get(task, np.nan)
        if task not in set(head_metadata.task):
            continue
        for model in head_metadata.loc[head_metadata.task.eq(task), "model"]:
            slug = MODEL_SLUG[model]
            output[f"predicted_WT_{prefix}_{slug}"] = float(metadata.loc[(task, model), "predicted_WT"])
            output[f"validation_RMSE_{prefix}_{slug}"] = float(metadata.loc[(task, model), "validation_rmse"])
            output[f"train_size_{prefix}_{slug}"] = int(metadata.loc[(task, model), "train_size"])
    return output


def write_fasta(frame: pd.DataFrame, path: Path, sequence_column: str):
    lines = []
    for row in frame.itertuples(index=False):
        sequence = getattr(row, sequence_column)
        if not sequence:
            continue
        tasks = str(getattr(row, "handoff_tasks", "")).replace(" ", "_")
        mutation = str(getattr(row, "handoff_mutation", "")).replace(",", "+")
        header = f">{row.handoff_protein}|{row.handoff_variant_id}|{mutation}|tasks={tasks}"
        lines.append(header)
        lines.extend(sequence[index:index + 80] for index in range(0, len(sequence), 80))
    path.write_text("\n".join(lines) + "\n")


def copy_task_package_and_consolidate(index, head_metadata):
    destination = OUT / "task_candidates"
    shutil.copytree(SOURCE_PACKAGE, destination)
    unfiltered, filtered, ranked_sources, source_index = [], [], [], []
    exact_sources = OUT / "ranked_source_tables"
    exact_sources.mkdir(parents=True)

    for record in index.itertuples(index=False):
        common = {
            "handoff_group": record.group,
            "handoff_task": record.task,
            "handoff_task_rank": None,
            "handoff_original_source": record.original_source,
        }
        for view, relative in (
            ("unfiltered", record.unfiltered_all_conditions_file),
            ("operational_nterm_filtered", record.signal_peptide_filtered_all_conditions_file),
        ):
            path = SOURCE_PACKAGE / relative
            frame = pd.read_csv(path, low_memory=False)
            frame = augment_sequences(frame, record.protein)
            for key, value in common.items():
                frame[key] = value
            frame["handoff_task_rank"] = np.arange(1, len(frame) + 1)
            frame["handoff_selection_view"] = view
            frame = add_wt_prediction_columns(frame, record.all_condition_task_order, head_metadata)
            (unfiltered if view == "unfiltered" else filtered).append(frame)

        source_path = Path(record.original_source)
        source = pd.read_csv(source_path, low_memory=False)
        source = augment_sequences(source, record.protein)
        source["handoff_group"] = record.group
        source["handoff_task"] = record.task
        source["handoff_task_rank"] = np.arange(1, len(source) + 1)
        source["handoff_original_source"] = str(source_path)
        source["handoff_selection_view"] = "all_rows_in_original_ranked_source"
        ranked_sources.append(source)
        copied = exact_sources / record.group / f"{record.task}.csv"
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, copied)
        source_index.append({
            "group": record.group,
            "task": record.task,
            "rows": len(source),
            "original_source": str(source_path),
            "copied_source": str(copied.relative_to(OUT)),
        })

    consolidated = OUT / "consolidated"
    consolidated.mkdir()
    unfiltered = pd.concat(unfiltered, ignore_index=True, sort=False)
    filtered = pd.concat(filtered, ignore_index=True, sort=False)
    ranked_sources = pd.concat(ranked_sources, ignore_index=True, sort=False)
    unfiltered.to_csv(consolidated / "all_tasks_unfiltered_selected_with_predictions.csv.gz", index=False)
    filtered.to_csv(consolidated / "all_tasks_operational_nterm_filtered_selected_with_predictions.csv.gz", index=False)
    ranked_sources.to_csv(consolidated / "all_rows_from_ranked_task_sources.csv.gz", index=False)
    pd.DataFrame(source_index).to_csv(OUT / "provenance/ranked_source_file_index.csv", index=False)
    return unfiltered, filtered, ranked_sources


def legacy_candidates():
    paths = [
        CANDIDATES / "EYFP_candidates.csv",
        CANDIDATES / "TEM1_candidates.csv",
        CANDIDATES / "EYFP_strict_observed_candidates.csv",
        CANDIDATES / "TEM1_temperature_strict_observed_candidates.csv",
        CANDIDATES / "TEM1_metal_kinetics_v2_strict_observed_candidates.csv",
        CANDIDATES / "SaProt_screened_novel_strict_proposals.csv",
        CANDIDATES / "multimodel_crossvalidated_high_activity_candidates.csv",
        BASE / "steering/top2_steered_candidates_final_enriched.csv",
    ]
    frames, index_rows = [], []
    destination = OUT / "legacy_and_auxiliary_candidates"
    destination.mkdir()
    for path in paths:
        if not path.exists():
            continue
        frame = pd.read_csv(path, low_memory=False)
        if "protein" in frame:
            blocks = [(protein, block.copy()) for protein, block in frame.groupby("protein")]
        else:
            protein = "EYFP" if "EYFP" in path.name else "TEM1"
            blocks = [(protein, frame.copy())]
        for protein, block in blocks:
            block = augment_sequences(block, protein)
            block["handoff_legacy_source"] = str(path)
            block["handoff_legacy_source_rank"] = np.arange(1, len(block) + 1)
            frames.append(block)
        shutil.copy2(path, destination / path.name)
        index_rows.append({"source": str(path), "copied_file": path.name, "rows": len(frame)})
    result = pd.concat(frames, ignore_index=True, sort=False)
    result.to_csv(OUT / "consolidated/all_legacy_and_auxiliary_candidates.csv.gz", index=False)
    pd.DataFrame(index_rows).to_csv(destination / "source_index.csv", index=False)
    return result


def unique_catalog(ranked_sources, legacy, selected):
    columns = [
        "handoff_protein", "handoff_variant_id", "handoff_mutation",
        "handoff_candidate_full_sequence", "handoff_candidate_signal_peptide_sequence",
        "handoff_candidate_mature_sequence", "handoff_candidate_operational_nterm_prefix_sequence",
        "handoff_candidate_after_operational_nterm_prefix_sequence",
        "handoff_biological_signal_peptide_mutations", "handoff_operational_nterm_mutations",
        "handoff_operational_nterm_filter_pass", "handoff_signal_annotation",
        "handoff_sequence_validation_status", "handoff_wild_type_full_sequence",
        "handoff_wild_type_signal_peptide_sequence", "handoff_wild_type_mature_sequence",
    ]
    blocks = []
    for source_name, frame in (
        ("ranked_task_source", ranked_sources),
        ("legacy_or_auxiliary", legacy),
        ("task_package_selected", selected),
    ):
        task = frame["handoff_task"] if "handoff_task" in frame else pd.Series("", index=frame.index)
        group = frame["handoff_group"] if "handoff_group" in frame else pd.Series("", index=frame.index)
        category_column = next(
            (name for name in ("objective", "category", "source_category", "analysis_group") if name in frame),
            None,
        )
        category = frame[category_column].astype(str) if category_column else pd.Series("", index=frame.index)
        block = frame[columns].copy()
        block["source_type"] = source_name
        block["task"] = task.astype(str)
        block["group"] = group.astype(str)
        block["category"] = category
        blocks.append(block)
    combined = pd.concat(blocks, ignore_index=True).dropna(subset=["handoff_candidate_full_sequence"])
    combined = combined[combined.handoff_candidate_full_sequence.ne("")]

    rows = []
    for (_, _), frame in combined.groupby(["handoff_protein", "handoff_variant_id"], sort=True):
        first = frame.iloc[0]
        row = {column: first[column] for column in columns}
        row["handoff_tasks"] = ";".join(sorted(set(frame.task) - {"", "nan"}))
        row["handoff_groups"] = ";".join(sorted(set(frame.group) - {"", "nan"}))
        row["handoff_categories"] = ";".join(sorted(set(frame.category) - {"", "nan"}))
        row["handoff_source_types"] = ";".join(sorted(set(frame.source_type)))
        row["handoff_task_count"] = len(set(frame.task) - {"", "nan"})
        row["handoff_source_record_count"] = len(frame)
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "consolidated/unique_feature_variant_catalog.csv.gz", index=False)
    write_fasta(result, OUT / "sequences/feature_variants_full_length.fasta", "handoff_candidate_full_sequence")
    write_fasta(result, OUT / "sequences/feature_variants_mature_chain.fasta", "handoff_candidate_mature_sequence")
    return result


def experimental_neutral_controls(selected_ids):
    manifest = pd.read_csv(
        BASE / "top2_16k/conditioned_training_manifest_16k.csv.gz", low_memory=False
    )
    patterns = (
        r"EYFP_pH_.+_fitness",
        r"EYFP_temp_\d+_fitness",
        r"EYFP_45C_adj_melting_temperature",
        r"TEM1_temp_\d+_(?:log10Km_median|log10Vmax_median|log10Cata)",
        r"TEM1_metal_(?:Fe|Ni|Noion)_(?:log10Km_median|log10Vmax_median)",
    )
    manifest = manifest[
        manifest.task.map(lambda value: any(re.fullmatch(pattern, value) for pattern in patterns))
    ].copy()
    rows = []
    for task, frame in manifest.groupby("task", sort=True):
        wt = EXPERIMENTAL_WT.get(task)
        if wt is None:
            continue
        frame = frame.drop_duplicates("variant_id").copy()
        frame = frame[~frame.variant_id.isin(selected_ids)]
        if "activity" in frame:
            active = frame.activity.astype(str).str.lower().eq("active")
            if active.any():
                frame = frame[active]
        frame = frame[~frame.genotype.astype(str).str.lower().isin({"wt", "wild-type", "negative"})]
        scale = float(frame.label.std())
        frame["experimental_WT"] = wt
        frame["absolute_deviation_from_experimental_WT"] = (frame.label - wt).abs()
        frame["standardized_absolute_deviation_from_WT"] = (
            frame.absolute_deviation_from_experimental_WT / max(scale, 1e-8)
        )
        frame = frame.sort_values(
            ["standardized_absolute_deviation_from_WT", "mutation_count", "variant_id"]
        ).head(500)
        frame["near_WT_rank_within_task"] = np.arange(1, len(frame) + 1)
        frame["control_definition"] = (
            "active experimentally measured non-candidate variants ranked by absolute distance to task-specific experimental WT"
        )
        rows.append(frame)
    controls = pd.concat(rows, ignore_index=True, sort=False)
    controls = augment_sequences(controls.rename(columns={"protein": "handoff_protein"}))
    controls.to_csv(OUT / "neutral_controls/experimentally_measured_near_WT_controls_by_task.csv.gz", index=False)

    unique = controls.sort_values("standardized_absolute_deviation_from_WT").drop_duplicates(
        ["handoff_protein", "handoff_variant_id"]
    ).copy()
    task_membership = controls.groupby(["handoff_protein", "handoff_variant_id"]).task.apply(
        lambda values: ";".join(sorted(set(values)))
    )
    unique["handoff_tasks"] = [
        task_membership.loc[(protein, variant_id)]
        for protein, variant_id in zip(unique.handoff_protein, unique.handoff_variant_id)
    ]
    unique.to_csv(OUT / "neutral_controls/unique_experimentally_measured_near_WT_controls.csv.gz", index=False)
    write_fasta(unique, OUT / "neutral_controls/near_WT_controls_full_length.fasta", "handoff_candidate_full_sequence")
    write_fasta(unique, OUT / "neutral_controls/near_WT_controls_mature_chain.fasta", "handoff_candidate_mature_sequence")
    return controls, unique


def copy_unfiltered_search_space():
    files = [
        BASE / "steering/single_scan_variants.csv.gz",
        BASE / "steering/single_scan_top2_predictions.csv.gz",
        BASE / "steering/multipoint_raw_proposals.csv.gz",
        BASE / "steering/multipoint_top2_scored_all.csv.gz",
        BASE / "steering/calibrated_raw_proposals.csv.gz",
        BASE / "steering/calibrated_top2_scored.csv.gz",
        BASE / "steering/metal_round2_top2_scored.csv.gz",
        BASE / "steering/ni_round3_top2_scored.csv.gz",
        CANDIDATES / "multimodel_crossvalidated_scored_proposals.csv.gz",
    ]
    destination = OUT / "unfiltered_search_space"
    destination.mkdir()
    rows = []
    for path in files:
        if not path.exists():
            continue
        target = destination / path.name
        shutil.copy2(path, target)
        frame = pd.read_csv(path, low_memory=False)
        rows.append({
            "file": target.name,
            "rows": len(frame),
            "columns": len(frame.columns),
            "source": str(path),
            "meaning": {
                "single_scan_variants.csv.gz": "exhaustive single substitutions with sequences",
                "single_scan_top2_predictions.csv.gz": "long-form top2 predictions for the saturation scan",
                "multipoint_raw_proposals.csv.gz": "pre-rescoring multipoint proposals",
                "multipoint_top2_scored_all.csv.gz": "all main multipoint scores, including non-selected rows",
                "calibrated_raw_proposals.csv.gz": "calibrated-round raw proposals",
                "calibrated_top2_scored.csv.gz": "all calibrated-round scores",
                "metal_round2_top2_scored.csv.gz": "all metal round-2 scores",
                "ni_round3_top2_scored.csv.gz": "all targeted Ni round-3 scores",
                "multimodel_crossvalidated_scored_proposals.csv.gz": "legacy multimodel scored proposal space",
            }.get(target.name, "unfiltered search-space table"),
        })
    pd.DataFrame(rows).to_csv(destination / "source_file_index.csv", index=False)
    return rows


def training_group(task: str) -> str:
    if task.startswith("EYFP_pH_"):
        return "EYFP_pH"
    if task.startswith("EYFP_temp_") or task == "EYFP_45C_adj_melting_temperature":
        return "EYFP_temperature"
    if task.startswith("TEM1_metal_"):
        return "TEM1_metal"
    if task.startswith("TEM1_temp_"):
        return "TEM1_temperature"
    return "other"


def export_training_datasets(task_index: pd.DataFrame, head_metadata: pd.DataFrame):
    source_manifest = BASE / "top2_16k/conditioned_training_manifest_16k.csv.gz"
    destination = OUT / "training_datasets"
    by_task = destination / "by_task"
    metadata_dir = destination / "model_selection_metadata"
    by_task.mkdir(parents=True)
    metadata_dir.mkdir()

    manifest = pd.read_csv(source_manifest, low_memory=False)
    if manifest.task.nunique() != 40:
        raise RuntimeError(
            f"Expected 40 component training tasks, found {manifest.task.nunique()}"
        )

    canonical_lookup = {
        genotype: canonical_mutation(genotype)
        for genotype in manifest.genotype.drop_duplicates()
    }
    manifest["_canonical_mutation"] = manifest.genotype.map(canonical_lookup)
    sequence_reference = manifest[
        ["protein", "variant_id", "genotype", "aa_sequence"]
    ].drop_duplicates(["protein", "variant_id"])
    inconsistent = manifest.groupby(["protein", "variant_id"]).agg(
        sequence_count=("aa_sequence", "nunique"),
        genotype_count=("_canonical_mutation", "nunique"),
    )
    if inconsistent[["sequence_count", "genotype_count"]].gt(1).any(axis=None):
        raise RuntimeError("A training variant ID maps to inconsistent sequence/genotype values")
    sequence_reference = augment_sequences(sequence_reference)
    annotation_columns = [
        "protein",
        "variant_id",
        "handoff_mutation",
        "handoff_candidate_full_sequence",
        "handoff_candidate_signal_peptide_sequence",
        "handoff_candidate_mature_sequence",
        "handoff_candidate_operational_nterm_prefix_sequence",
        "handoff_candidate_after_operational_nterm_prefix_sequence",
        "handoff_biological_signal_peptide_mutations",
        "handoff_operational_nterm_mutations",
        "handoff_biological_signal_peptide_mutation_count",
        "handoff_operational_nterm_mutation_count",
        "handoff_biological_signal_peptide_end_full_position",
        "handoff_operational_nterm_exclusion_end_full_position",
        "handoff_operational_nterm_filter_pass",
        "handoff_signal_annotation",
        "handoff_sequence_validation_status",
        "handoff_variant_id",
    ]
    annotations = sequence_reference[annotation_columns]

    selected_models = head_metadata.groupby("task").model.apply(
        lambda values: ";".join(values)
    ).to_dict()
    selected_sizes = head_metadata.groupby("task").train_size.max().astype(int).to_dict()
    manifest_train_sizes = (
        manifest.loc[manifest.split.eq("train")].groupby("task").size().astype(int).to_dict()
    )

    unified = pd.DataFrame({
        "handoff_task": manifest.task,
        "handoff_training_group": manifest.task.map(training_group),
        "handoff_protein": manifest.protein,
        "handoff_condition_type": manifest.condition_type,
        "handoff_condition_value": manifest.condition_value,
        "handoff_target": manifest.target,
        "handoff_label": manifest.label,
        "handoff_activity": manifest.activity,
        "handoff_split": manifest.split,
        "handoff_train_rank": manifest.train_rank.astype("Int64"),
        "handoff_is_training_row": manifest.split.eq("train"),
        "handoff_used_by_final_candidate_scoring": manifest.task.isin(selected_models),
        "handoff_selected_candidate_models": manifest.task.map(selected_models).fillna(""),
        "handoff_selected_train_size": manifest.task.map(
            {**manifest_train_sizes, **selected_sizes}
        ).astype("Int64"),
        "handoff_source_file": manifest.source_file,
        "handoff_original_variant_id": manifest.variant_id,
        "handoff_original_genotype": manifest.genotype,
        "handoff_position_offset": manifest.position_offset.astype("Int64"),
        "handoff_original_group": manifest.group,
        "handoff_original_ion": manifest.Ion.fillna(manifest.ion),
        "handoff_original_sample": manifest.Sample,
    })
    for model, slug in MODEL_SLUG.items():
        tasks = set(head_metadata.loc[head_metadata.model.eq(model), "task"])
        unified[f"handoff_used_for_training_{slug}"] = (
            unified.handoff_is_training_row & unified.handoff_task.isin(tasks)
        )

    unified = unified.merge(
        annotations,
        left_on=["handoff_protein", "handoff_original_variant_id"],
        right_on=["protein", "variant_id"],
        how="left",
        validate="many_to_one",
    ).drop(columns=["protein", "variant_id"])
    parsed_counts = unified.handoff_mutation.map(mutation_parts).map(
        lambda parts: len(parts) if parts is not None else pd.NA
    )
    unified.insert(
        unified.columns.get_loc("handoff_candidate_full_sequence"),
        "handoff_mutation_count",
        pd.array(parsed_counts, dtype="Int64"),
    )
    if unified.handoff_candidate_full_sequence.isna().any():
        raise RuntimeError("Training rows are missing sequence annotations")

    core_path = destination / "all_fixed_splits_unified.csv.gz"
    training_path = destination / "all_training_sets_unified.csv.gz"
    unified.to_csv(core_path, index=False)
    training_rows = unified.loc[unified.handoff_is_training_row].copy()
    training_rows.to_csv(training_path, index=False)

    objective_mapping = []
    for record in task_index.itertuples(index=False):
        for order, component_task in enumerate(
            str(record.all_condition_task_order).split(";"), start=1
        ):
            component_group = training_group(component_task)
            objective_mapping.append({
                "candidate_group": record.group,
                "candidate_objective": record.task,
                "protein": record.protein,
                "component_order": order,
                "component_training_task": component_task,
                "selected_candidate_models": selected_models.get(component_task, ""),
                "selected_train_size": selected_sizes.get(
                    component_task, manifest_train_sizes.get(component_task)
                ),
                "training_set_file": (
                    f"by_task/{component_group}/{component_task}_training_set.csv.gz"
                ),
            })
    objective_mapping = pd.DataFrame(objective_mapping)
    objective_mapping.to_csv(
        destination / "candidate_objective_to_component_training_tasks.csv", index=False
    )

    index_rows = []
    objective_counts = objective_mapping.groupby("component_training_task").candidate_objective.nunique()
    for task, frame in unified.groupby("handoff_task", sort=True):
        group = training_group(task)
        task_training = frame.loc[frame.handoff_is_training_row]
        task_dir = by_task / group
        task_dir.mkdir(exist_ok=True)
        relative = f"by_task/{group}/{task}_training_set.csv.gz"
        task_training.to_csv(destination / relative, index=False)
        split_counts = frame.handoff_split.value_counts()
        activity = task_training.handoff_activity.astype(str).str.lower()
        index_rows.append({
            "training_group": group,
            "task": task,
            "protein": task_training.handoff_protein.iloc[0],
            "condition_type": task_training.handoff_condition_type.iloc[0],
            "condition_value": task_training.handoff_condition_value.iloc[0],
            "target": task_training.handoff_target.iloc[0],
            "selected_candidate_models": selected_models.get(task, ""),
            "used_by_final_candidate_scoring": task in selected_models,
            "candidate_objective_count": int(objective_counts.get(task, 0)),
            "training_rows": int(split_counts.get("train", 0)),
            "validation_rows": int(split_counts.get("validation", 0)),
            "test_rows": int(split_counts.get("test", 0)),
            "training_active_rows": int(activity.eq("active").sum()),
            "training_inactive_rows": int(activity.eq("inactive").sum()),
            "training_inactive_fraction": float(activity.eq("inactive").mean()),
            "training_unique_variants": int(task_training.handoff_variant_id.nunique()),
            "training_label_min": float(task_training.handoff_label.min()),
            "training_label_median": float(task_training.handoff_label.median()),
            "training_label_max": float(task_training.handoff_label.max()),
            "training_label_mean": float(task_training.handoff_label.mean()),
            "training_label_std": float(task_training.handoff_label.std()),
            "training_set_file": relative,
            "all_splits_file": "all_fixed_splits_unified.csv.gz",
            "source_manifest": str(source_manifest),
        })
    training_index = pd.DataFrame(index_rows)
    training_index.to_csv(destination / "training_task_index.csv", index=False)
    at_inactive_target = np.isclose(training_index.training_inactive_fraction, 0.20)
    below_inactive_target = training_index.loc[
        ~at_inactive_target, ["task", "training_inactive_fraction"]
    ]

    shutil.copy2(source_manifest, destination / "source_manifest_original.csv.gz")
    metadata_sources = [
        BASE / "top2_16k/task_top2_models.csv",
        BASE / "top2_16k/top2_selected_training_size.csv",
        BASE / "top2_16k/task_16k_feasibility.csv",
        BASE / "top2_16k/top2_8k_16k_results.csv",
        BASE / "top2_16k/top2_16k_gain_summary.json",
        BASE / "metal_v2/metadata.json",
        BASE / "metal_v2/promotion_decision.csv",
    ]
    for path in metadata_sources:
        if path.exists():
            shutil.copy2(path, metadata_dir / path.name)
    head_metadata.to_csv(metadata_dir / "selected_prediction_head_metadata.csv", index=False)

    inactive_exceptions = "\n".join(
        f"- `{row.task}`：`{row.training_inactive_fraction:.4%}`"
        for row in below_inactive_target.itertuples(index=False)
    )

    readme = f"""# 统一训练数据

该目录整理最终候选预测所依据的固定训练清单。共有 `{manifest.task.nunique()}` 个条件特异性回归任务、`{len(manifest):,}` 条固定拆分记录，其中实际训练行 `{len(training_rows):,}` 条。

## 文件

| 文件 | 含义 |
|---|---|
| `training_task_index.csv` | 每个训练任务的蛋白、条件、目标、train/validation/test数量、失活比例、标签范围和逐任务文件路径。 |
| `all_training_sets_unified.csv.gz` | 40个任务真正参与最终规模训练的`split=train`记录，使用统一列结构。 |
| `all_fixed_splits_unified.csv.gz` | 同一固定清单的train、validation和test全集，便于完全复现实验拆分。 |
| `by_task/**/_training_set.csv.gz` | 逐任务的统一训练集，共40个文件。 |
| `candidate_objective_to_component_training_tasks.csv` | 45个候选筛选目标到条件特异性训练任务的多对多映射。 |
| `source_manifest_original.csv.gz` | 未改列的原始固定训练清单，包含原始SaProt结构序列字段。 |
| `model_selection_metadata/` | top-2模型、8k/16k规模选择、验证指标和TEM1 metal v2来源元数据。 |

## 任务数说明

- 45个`candidate_objective`是候选筛选目标，其中包含跨条件联合目标，因此不等于训练回归头数量。
- 统一训练清单有40个条件特异性回归任务。37个具有最终候选评分所选top-2预测头。
- 另外3个任务为`TEM1_metal_Fe/Ni/Noion_log10Km_median`：它们使用TEM1 metal v2训练清单完成过训练，但后续金属候选策略按要求只使用Vmax，所以没有进入最终候选评分头。数据仍完整保留。

## 使用约定

- `handoff_split=train`才是模型拟合行；validation和test没有参与回归权重拟合。
- `handoff_activity`保留active/inactive分层；逐任务失活比例见`training_task_index.csv`。
- 40个任务中有`{int(at_inactive_target.sum())}`个训练集达到20%失活比例。以下任务受原始可用失活样本数量限制，保留模型实际使用的较低比例：
{inactive_exceptions}
- `handoff_mutation_count`由标准化突变标记重新计算，修复原清单中该列大量缺失的问题。
- TEM1序列同时提供286 aa前体、1-23位信号肽和263 aa成熟链；EYFP没有确认的生物学信号肽。
- `source_manifest_original.csv.gz`用于审计原始列；后续跨任务分析优先读取统一表。
"""
    (destination / "README_zh.md").write_text(readme)

    sequence_lengths = unified.handoff_candidate_full_sequence.str.len()
    full_lengths = (
        unified.handoff_protein.eq("EYFP") & sequence_lengths.eq(245)
    ) | (
        unified.handoff_protein.eq("TEM1") & sequence_lengths.eq(286)
    )
    mature_sequence_lengths = unified.handoff_candidate_mature_sequence.str.len()
    mature_lengths = (
        unified.handoff_protein.eq("EYFP") & mature_sequence_lengths.eq(245)
    ) | (
        unified.handoff_protein.eq("TEM1") & mature_sequence_lengths.eq(263)
    )
    return {
        "training_component_tasks": int(manifest.task.nunique()),
        "training_tasks_used_by_final_candidate_scoring": int(
            training_index.used_by_final_candidate_scoring.sum()
        ),
        "training_tasks_not_used_by_final_candidate_scoring": sorted(
            training_index.loc[
                ~training_index.used_by_final_candidate_scoring, "task"
            ].tolist()
        ),
        "training_manifest_rows": len(unified),
        "training_rows": len(training_rows),
        "validation_rows": int(unified.handoff_split.eq("validation").sum()),
        "test_rows": int(unified.handoff_split.eq("test").sum()),
        "training_inactive_fraction": float(
            training_rows.handoff_activity.astype(str).str.lower().eq("inactive").mean()
        ),
        "training_tasks_at_20pct_inactive": int(at_inactive_target.sum()),
        "training_tasks_below_20pct_inactive": {
            row.task: float(row.training_inactive_fraction)
            for row in below_inactive_target.itertuples(index=False)
        },
        "candidate_objective_training_mapping_rows": len(objective_mapping),
        "training_sequence_annotations_complete": bool(
            unified.handoff_candidate_full_sequence.notna().all()
        ),
        "training_full_sequence_lengths_valid": bool(full_lengths.all()),
        "training_mature_sequence_lengths_valid": bool(mature_lengths.all()),
        "training_mutation_counts_complete": bool(
            unified.handoff_mutation_count.notna().all()
        ),
        "per_task_training_files": len(training_index),
    }


def write_reference_files(head_metadata):
    references = OUT / "references"
    references.mkdir()
    rows = []
    for protein, sequence in WT.items():
        if protein == "TEM1":
            signal, mature = sequence[:23], sequence[23:]
            operational_prefix = sequence[:24]
            note = "Sec signal peptide residues 1-23; mature chain starts at H24; prior operational mutation filter excluded 1-24"
        else:
            signal, mature = "", sequence
            operational_prefix = sequence[:10]
            note = "No confirmed signal peptide; prior operational AF3 low-confidence filter used full-sequence residues 1-10"
        rows.append({
            "protein": protein,
            "wild_type_full_length": sequence,
            "full_length_aa": len(sequence),
            "biological_signal_peptide_sequence": signal,
            "biological_signal_peptide_aa": len(signal),
            "wild_type_mature_sequence": mature,
            "mature_sequence_aa": len(mature),
            "operational_nterm_prefix_sequence": operational_prefix,
            "operational_nterm_prefix_aa": len(operational_prefix),
            "boundary_note": note,
        })
    pd.DataFrame(rows).to_csv(references / "wild_type_sequences_and_boundaries.csv", index=False)
    fasta = []
    for row in rows:
        fasta.extend([f">{row['protein']}|wild_type_full_length", row["wild_type_full_length"]])
        fasta.extend([f">{row['protein']}|wild_type_mature_chain", row["wild_type_mature_sequence"]])
        if row["biological_signal_peptide_sequence"]:
            fasta.extend([f">{row['protein']}|wild_type_signal_peptide", row["biological_signal_peptide_sequence"]])
    (references / "wild_type_full_signal_and_mature.fasta").write_text("\n".join(fasta) + "\n")

    experimental = pd.DataFrame(
        [{"task": task, "experimental_WT": value, "task_prefix": task_prefix(task)}
         for task, value in sorted(EXPERIMENTAL_WT.items())]
    )
    experimental.to_csv(references / "experimental_wild_type_values_by_task.csv", index=False)
    metadata = head_metadata.merge(experimental, on="task", how="left")
    metadata.to_csv(references / "model_predicted_wild_type_values_by_task.csv", index=False)


def write_docs(counts):
    readme = f"""# EYFP/TEM1变体完整交接包

生成日期：2026-07-29  
根目录：`{OUT}`

本交接包用于在后续分析中比较具有目标特征的变体、近WT对照和野生型。它不重新训练模型，而是整理此前生成的候选、预测、序列及来源。

## 覆盖范围

- 任务共 `{counts['tasks']}` 个：EYFP全部pH任务、EYFP全部温度fitness及Tm联合任务、TEM1全部温度Vmax/Km/Cata任务、TEM1 Fe/Ni/Noion高Vmax与Fe/Ni响应和抑制任务。
- 原始排序来源记录 `{counts['ranked_source_rows']:,}` 行；当前任务包未做N端过滤记录 `{counts['unfiltered_selected_rows']:,}` 行；操作性N端过滤记录 `{counts['filtered_selected_rows']:,}` 行。
- 去重后的特征候选完整序列 `{counts['unique_feature_variants']:,}` 条。
- 实验近WT对照 `{counts['neutral_rows']:,}` 个任务-变体记录、`{counts['unique_neutral_variants']:,}` 条去重序列。
- 未严格筛选搜索空间包含全单点、主多点、校准轮和金属定向轮，共 `{counts['raw_files']}` 个表。
- 统一训练数据包含 `{counts['training_component_tasks']}` 个条件特异性回归任务、`{counts['training_rows']:,}` 条训练记录，并附固定validation/test拆分。

## 目录

| 路径 | 内容 |
|---|---|
| `references/` | EYFP和TEM1野生型全长、信号肽、成熟链、实验WT值和模型预测WT值。 |
| `task_candidates/` | 45个任务原有四版本文件：未过滤/操作性N端过滤，简表/全部条件预测。 |
| `ranked_source_tables/` | 45个任务的完整原始排序来源，不限于任务包中最多500条的展示版本。 |
| `consolidated/` | 跨任务统一候选表、全来源表和去重特征序列目录。 |
| `sequences/` | 去重特征候选的全长及成熟链FASTA。 |
| `neutral_controls/` | 从实验数据中选择的任务特异性近WT活性对照及FASTA。 |
| `training_datasets/` | 40个条件特异性任务的统一训练集、固定拆分、45个候选目标映射和训练来源元数据。 |
| `unfiltered_search_space/` | 未经最终严格筛选的全单点和多点搜索空间。 |
| `legacy_and_auxiliary_candidates/` | 早期温度特异、离子响应及其他辅助候选表。 |
| `provenance/` | 来源文件、任务和文件校验信息。 |

## 信号肽与N端规则

### TEM1

- 生物学信号肽：前体序列1-23位，`MSIQHFRVALIPFFAAFCLPVFA`。
- 成熟链：从H24开始；`handoff_candidate_mature_sequence`删除前23位。
- 此前候选包的操作性过滤：排除1-24位任一突变。该规则比生物学信号肽多包含成熟链首位H24，交接表分别记录二者，不能混用。

### EYFP

- EYFP没有在本项目中确认的分泌信号肽，因此信号肽字段为空，成熟链字段等于全长序列。
- 此前操作性过滤来自AF3连续低置信N端1-10位。实验突变编号省略固定前缀`KIEELE`，所以对应候选编号1-4。该规则不应解释为EYFP具有生物学信号肽。

## “未过滤”的两种含义

1. `task_candidates/**/unfiltered_*`：仅表示没有排除N端突变，仍然是已经通过该任务严格条件的候选。
2. `unfiltered_search_space/`：未经过最终严格候选筛选的完整或较完整搜索空间，包含directional、extended-domain或rejected记录时必须依据原列判断。

## 训练数据

- `training_datasets/all_training_sets_unified.csv.gz`包含模型拟合实际使用的`split=train`记录；`all_fixed_splits_unified.csv.gz`同时包含固定validation和test记录。
- `training_datasets/by_task/`提供40个逐任务训练集，路径和标签分布见`training_task_index.csv`。
- 45个候选筛选目标可能依赖多个条件回归头；对应关系见`candidate_objective_to_component_training_tasks.csv`，不能把联合筛选目标误解为单一训练任务。
- 40个训练任务中的37个进入最终候选评分。3个TEM1 metal `log10Km_median`任务完成过训练，但按后续只使用Vmax筛选金属候选的要求，没有进入最终候选评分；其训练数据仍保留。
- 总训练集失活比例为`{counts['training_inactive_fraction']:.4f}`；每个任务及固定拆分的行数和训练失活比例见训练任务索引。
- 其中`{counts['training_tasks_at_20pct_inactive']}`个任务达到20%失活比例；3个EYFP低温任务因可用失活样本不足而低于20%，具体值在训练说明和任务索引中明确列出。

## 近WT对照

`neutral_controls/experimentally_measured_near_WT_controls_by_task.csv.gz`从各任务实验数据中排除特征候选和失活记录，然后按与任务特异性实验WT的绝对距离排序，每个任务最多保留500条。它们是“近WT对照池”，不是已经由湿实验确认对所有条件均中性的变体。后续比较应按蛋白、任务和突变数匹配，并可使用`standardized_absolute_deviation_from_WT`进一步收紧阈值。

## 关键注意事项

- 所有预测均为模型结果，不代表实验验证。
- TEM1的`log10Cata = log10Vmax - log10Km`，在没有活性酶浓度换算时不应称为`log10(kcat)`。
- 同一序列可属于多个任务；跨任务分析优先使用`handoff_variant_id`和`consolidated/unique_feature_variant_catalog.csv.gz`。
- 任务特异性预测保存在`all_tasks_unfiltered_selected_with_predictions.csv.gz`；野生型预测位于同一表的`predicted_WT_*`列，并另存于`references/model_predicted_wild_type_values_by_task.csv`。
- 对SAE或PCA分析，建议使用成熟链FASTA进行TEM1主体机制比较，同时单独分析信号肽/N端候选，避免分泌效应与催化效应混杂。

列说明见[`COLUMN_DICTIONARY_zh.md`](COLUMN_DICTIONARY_zh.md)，下一轮对话提示模板见[`NEXT_CONVERSATION_PROMPT_zh.md`](NEXT_CONVERSATION_PROMPT_zh.md)。
"""
    (OUT / "README_zh.md").write_text(readme)

    dictionary = """# 核心列说明

| 列或前缀 | 含义 |
|---|---|
| `handoff_protein` | `EYFP`或`TEM1`。 |
| `handoff_task` | 产生或筛选该记录的任务。 |
| `handoff_task_rank` | 在对应来源文件中的1起始顺序。 |
| `handoff_mutation` | 相对WT的标准化替换列表。EYFP沿用实验编号；TEM1使用前体全长编号。 |
| `handoff_variant_id` | `SHA256(protein|full_sequence)`前20位，用于跨表连接。 |
| `handoff_candidate_full_sequence` | 包含TEM1信号肽的完整候选序列。 |
| `handoff_candidate_signal_peptide_sequence` | TEM1候选1-23位；EYFP为空。 |
| `handoff_candidate_mature_sequence` | TEM1删除1-23位后的成熟链；EYFP等于完整序列。 |
| `handoff_candidate_operational_nterm_prefix_sequence` | 此前操作性过滤区：TEM1 1-24，EYFP全长1-10。 |
| `handoff_candidate_after_operational_nterm_prefix_sequence` | 删除上述操作性N端区后的序列，不等同于TEM1生物学成熟链。 |
| `handoff_biological_signal_peptide_mutations` | 位于TEM1 1-23信号肽内的替换；EYFP为空。 |
| `handoff_operational_nterm_mutations` | 命中此前操作性N端过滤区的替换。 |
| `handoff_operational_nterm_filter_pass` | 是否不含上述操作性N端突变。 |
| `handoff_sequence_validation_status` | 变体标记与完整序列的重建核对状态。 |
| `predicted_*_<model>` | 对候选的任务/条件特异性模型预测。 |
| `predicted_WT_*_<model>` | 同一回归头对WT的预测。 |
| `experimental_WT_*` | 对应任务的实验WT基线。 |
| `abs_model_difference_*` | 两个top-2模型预测的绝对差。 |
| `minimum_component_task_spearman` | 组成任务中最低的验证Spearman。 |
| `minimum_standardized_margin` | 以验证RMSE标准化后的最弱目标裕量。 |
| `recommendation_status` / `selection_tier` | 原候选筛选等级；扩展域或无界候选不能等同严格候选。 |
| `standardized_absolute_deviation_from_WT` | 近WT对照的实验值偏差除以该任务标签标准差。 |
| `handoff_training_group` | 训练任务所属的EYFP pH/EYFP温度/TEM1金属/TEM1温度组。 |
| `handoff_condition_type` / `handoff_condition_value` | 训练记录的条件类型与数值。 |
| `handoff_target` / `handoff_label` | 回归目标名称与实验标签值。 |
| `handoff_split` | 固定拆分：`train`、`validation`或`test`。 |
| `handoff_is_training_row` | 是否真正参与模型权重拟合。 |
| `handoff_selected_candidate_models` | 最终候选评分为该任务选择的top-2模型；空值不等于没有进行过历史训练。 |
| `handoff_used_by_final_candidate_scoring` | 该条件回归任务是否进入最终候选评分流程。 |
| `handoff_used_for_training_<model>` | 该行是否用于相应入选模型的最终规模训练。 |

候选结果表保留原始列。训练统一表使用稳定核心列，完整原始训练列另存于`training_datasets/source_manifest_original.csv.gz`。不同任务的预测列不完全相同，空值通常表示该预测不属于当前任务组，而非计算失败。
"""
    (OUT / "COLUMN_DICTIONARY_zh.md").write_text(dictionary)

    prompt = f"""# 下一轮对话建议提示词

请使用以下交接目录开展EYFP/TEM1特征候选与近WT中性对照的比较：

`{OUT}`

优先读取：

1. `README_zh.md`
2. `consolidated/unique_feature_variant_catalog.csv.gz`
3. `consolidated/all_tasks_unfiltered_selected_with_predictions.csv.gz`
4. `neutral_controls/experimentally_measured_near_WT_controls_by_task.csv.gz`
5. `references/model_predicted_wild_type_values_by_task.csv`
6. `training_datasets/training_task_index.csv`
7. `training_datasets/all_training_sets_unified.csv.gz`

分析时请：

- 按蛋白、任务和突变数匹配特征变体与近WT对照；不要把所有条件混为一组。
- TEM1分别比较全长和去除1-23位信号肽的成熟链表征，并单独报告包含1-23位或操作性1-24位N端突变的候选。
- EYFP没有确认的信号肽，不要把操作性低置信N端过滤解释为生物学信号肽。
- 使用候选的两个top-2模型预测、WT预测、实验WT、模型差异和验证Spearman共同评价。
- 需要追溯训练样本时，先通过`candidate_objective_to_component_training_tasks.csv`把候选目标映射到条件回归任务，再读取对应逐任务训练集。
- SAE/PCA/聚类结果需要使用按任务和突变数匹配的近WT对照，并报告效应量、置换检验和多重检验校正。
- 不要把模型分离、SAE特征或PCA聚类直接表述为已证实的作用机制。
"""
    (OUT / "NEXT_CONVERSATION_PROMPT_zh.md").write_text(prompt)


def file_manifest():
    rows = []
    for path in sorted(OUT.rglob("*")):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        rows.append({
            "relative_path": str(path.relative_to(OUT)),
            "bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        })
    pd.DataFrame(rows).to_csv(OUT / "provenance/file_manifest.csv", index=False)
    return rows


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for folder in ("provenance", "sequences", "neutral_controls"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)

    task_index = pd.read_csv(SOURCE_PACKAGE / "task_package_index.csv")
    head_metadata = pd.read_csv(SOURCE_PACKAGE / "all_condition_prediction_head_metadata.csv")
    write_reference_files(head_metadata)
    unfiltered, filtered, ranked_sources = copy_task_package_and_consolidate(
        task_index, head_metadata
    )
    legacy = legacy_candidates()
    unique = unique_catalog(ranked_sources, legacy, unfiltered)
    controls, unique_controls = experimental_neutral_controls(set(unique.handoff_variant_id))
    raw_files = copy_unfiltered_search_space()
    training_stats = export_training_datasets(task_index, head_metadata)

    shutil.copy2(SOURCE_PACKAGE / "task_package_index.csv", OUT / "provenance/task_package_index.csv")
    shutil.copy2(SOURCE_PACKAGE / "signal_peptide_boundaries.csv", OUT / "provenance/previous_operational_nterm_boundaries.csv")
    shutil.copy2(SOURCE_PACKAGE / "signal_peptide_exclusion_audit.csv", OUT / "provenance/previous_nterm_exclusion_audit.csv")

    counts = {
        "tasks": len(task_index),
        "task_counts_by_group": task_index.groupby("group").size().to_dict(),
        "ranked_source_rows": len(ranked_sources),
        "unfiltered_selected_rows": len(unfiltered),
        "filtered_selected_rows": len(filtered),
        "unique_feature_variants": len(unique),
        "neutral_rows": len(controls),
        "unique_neutral_variants": len(unique_controls),
        "raw_files": len(raw_files),
        "feature_sequence_validation_status": unique.handoff_sequence_validation_status.value_counts().to_dict(),
        "feature_variants_with_biological_signal_mutations": int(
            unique.handoff_biological_signal_peptide_mutations.ne("").sum()
        ),
        "feature_variants_failing_operational_nterm_filter": int(
            (~unique.handoff_operational_nterm_filter_pass).sum()
        ),
    }
    feature_ids = set(unique.handoff_variant_id)
    neutral_ids = set(unique_controls.handoff_variant_id)
    full_lengths = {"EYFP": 245, "TEM1": 286}
    mature_lengths = {"EYFP": 245, "TEM1": 263}
    feature_full_valid = all(
        len(sequence) == full_lengths[protein] and set(sequence) <= AA
        for protein, sequence in zip(
            unique.handoff_protein, unique.handoff_candidate_full_sequence
        )
    )
    feature_mature_valid = all(
        len(sequence) == mature_lengths[protein] and set(sequence) <= AA
        for protein, sequence in zip(
            unique.handoff_protein, unique.handoff_candidate_mature_sequence
        )
    )
    neutral_full_valid = all(
        len(sequence) == full_lengths[protein] and set(sequence) <= AA
        for protein, sequence in zip(
            unique_controls.handoff_protein,
            unique_controls.handoff_candidate_full_sequence,
        )
    )
    neutral_mature_valid = all(
        len(sequence) == mature_lengths[protein] and set(sequence) <= AA
        for protein, sequence in zip(
            unique_controls.handoff_protein,
            unique_controls.handoff_candidate_mature_sequence,
        )
    )
    candidate_prediction_columns = [
        column
        for column in unfiltered
        if column.startswith("predicted_") and not column.startswith("predicted_WT_")
    ]
    wt_prediction_columns = [
        column for column in unfiltered if column.startswith("predicted_WT_")
    ]
    counts.update({
        "feature_variants_by_protein": unique.groupby("handoff_protein").size().to_dict(),
        "neutral_variants_by_protein": unique_controls.groupby("handoff_protein").size().to_dict(),
        "feature_neutral_variant_id_overlap": len(feature_ids & neutral_ids),
        "feature_full_sequences_valid": feature_full_valid,
        "feature_mature_sequences_valid": feature_mature_valid,
        "neutral_full_sequences_valid": neutral_full_valid,
        "neutral_mature_sequences_valid": neutral_mature_valid,
        "candidate_prediction_columns": len(candidate_prediction_columns),
        "wild_type_prediction_columns": len(wt_prediction_columns),
    })
    counts.update(training_stats)
    integrity_checks = (
        counts["tasks"] == 45,
        counts["feature_neutral_variant_id_overlap"] == 0,
        feature_full_valid,
        feature_mature_valid,
        neutral_full_valid,
        neutral_mature_valid,
        len(candidate_prediction_columns) > 0,
        len(wt_prediction_columns) > 0,
        counts["training_component_tasks"] == 40,
        counts["training_tasks_used_by_final_candidate_scoring"] == 37,
        counts["per_task_training_files"] == 40,
        counts["training_sequence_annotations_complete"],
        counts["training_full_sequence_lengths_valid"],
        counts["training_mature_sequence_lengths_valid"],
        counts["training_mutation_counts_complete"],
        counts["training_tasks_at_20pct_inactive"] == 37,
        len(counts["training_tasks_below_20pct_inactive"]) == 3,
    )
    counts["integrity_status"] = "PASS" if all(integrity_checks) else "FAIL"
    if counts["integrity_status"] != "PASS":
        raise RuntimeError(f"Handoff integrity validation failed: {counts}")
    write_docs(counts)
    (OUT / "provenance/integrity_report.json").write_text(
        json.dumps(counts, ensure_ascii=False, indent=2) + "\n"
    )
    manifest_rows = file_manifest()
    counts["files_before_manifest"] = len(manifest_rows)
    shutil.make_archive(str(ZIP_PATH.with_suffix("")), "zip", OUT.parent, OUT.name)
    print(json.dumps({**counts, "output": str(OUT), "zip": str(ZIP_PATH)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

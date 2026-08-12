"""Prepare a mutation-count-matched TEM1 metal candidate/control set for ESMC-6B SAE."""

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
PLM = ROOT.parent
BASE = ROOT / "output/conditioned_training"
BY_TASK = BASE / "candidates/by_task"
SINGLE = BY_TASK / "single_condition"
OUT = BASE / "sae_analysis/metal_priority"

sys.path.insert(0, str(ROOT / "scripts"))
from crossvalidate_multimodel_high_activity_candidates import encode_proposals, reference
from mutation_validation import filter_standard_substitution_rows


def canonical(value):
    text = re.sub(r"([A-Z])_(\d+)_([A-Z])", r"\1\2\3", str(value))
    if text == "WT":
        return text
    return ",".join(sorted(text.split(","), key=lambda item: int(re.search(r"\d+", item).group())))


def valid_substitution_variant(value):
    parts = str(value).split(",")
    return bool(parts) and all(
        re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]_?\d+_?[ACDEFGHIKLMNPQRSTVWY]", part) is not None
        for part in parts
    )


def candidate_rows():
    specs = [
        (BY_TASK / "TEM1_Fe_activation_candidates_summary.csv", "Fe_activation", 35),
        (BY_TASK / "TEM1_Fe_inhibition_candidates_summary.csv", "Fe_inhibition", 35),
        (BY_TASK / "TEM1_Ni_activation_candidates_summary.csv", "Ni_activation", 35),
        (BY_TASK / "TEM1_Ni_inhibition_candidates_summary.csv", "Ni_inhibition", 35),
        (SINGLE / "TEM1_Fe_single_condition_high_Vmax_summary.csv", "Fe_single_high_Vmax", 45),
        (SINGLE / "TEM1_Ni_single_condition_high_Vmax_summary.csv", "Ni_single_high_Vmax", 45),
        (SINGLE / "TEM1_Noion_single_condition_high_Vmax_summary.csv", "Noion_single_high_Vmax", 45),
    ]
    rows = []
    for path, group, count in specs:
        frame = pd.read_csv(path)
        frame, audit = filter_standard_substitution_rows(frame, "variant", path.name)
        if not audit.empty:
            audit.to_csv(OUT / f"filtered_{path.stem}_variants.csv", index=False)
        frame = frame.head(count).copy()
        frame["analysis_group"] = group
        frame["analysis_class"] = "model_selected_high_or_response"
        frame["evidence_source"] = path.name
        keep = [column for column in (
            "variant_id", "variant", "mutation_count", "aa_sequence", "analysis_group", "analysis_class",
            "evidence_source", "minimum_standardized_margin", "minimum_component_task_spearman",
            "recommendation_status", "predicted_ion_vmax_min", "predicted_noion_vmax_max",
            "predicted_vmax_min", "experimental_WT", "margin_vs_wt_min",
        ) if column in frame]
        rows.append(frame[keep])
    return pd.concat(rows, ignore_index=True, sort=False)


def sample_by_mutation_count(frame, n, seed):
    rng = np.random.default_rng(seed)
    output = []
    counts = frame.mutation_count.value_counts(normalize=True)
    for count in sorted(frame.mutation_count.unique()):
        block = frame[frame.mutation_count.eq(count)]
        take = min(len(block), max(1, int(round(n * counts[count]))))
        output.append(block.loc[rng.choice(block.index, take, replace=False)])
    result = pd.concat(output).drop_duplicates("variant").head(n)
    if len(result) < n:
        remaining = frame[~frame.variant.isin(result.variant)]
        add = min(n - len(result), len(remaining))
        if add:
            result = pd.concat([result, remaining.loc[rng.choice(remaining.index, add, replace=False)]])
    return result.head(n)


def control_rows():
    raw = pd.read_csv(PLM / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv")
    raw = raw[raw.genotype.ne("WT") & raw.mutations.between(1, 5)].copy()
    valid = raw.genotype.map(valid_substitution_variant)
    filtered = raw.loc[~valid, ["genotype", "mutations", "Sample"]].drop_duplicates()
    filtered.to_csv(OUT / "filtered_non_substitution_or_stop_variants.csv", index=False)
    raw = raw[valid].copy()
    raw["mutation_count"] = raw.mutations
    raw["variant"] = raw.genotype.map(canonical)
    inactive = raw[raw.Sample.eq("Inactive")].drop_duplicates("variant")
    wt_like = raw[
        raw.Sample.eq("Active") & (raw.log10Vmax_median - raw.Vmax_WT).abs().le(0.05)
    ].drop_duplicates("variant")
    observed_high = raw[
        raw.Sample.eq("Active") & raw.log10Vmax_median.gt(raw.Vmax_WT + 0.15)
    ].drop_duplicates("variant")
    selected = []
    for frame, group, n, seed in (
        (inactive, "experimental_inactive", 80, 401),
        (wt_like, "experimental_WT_like", 80, 402),
        (observed_high, "experimental_high_Vmax", 80, 403),
    ):
        block = sample_by_mutation_count(frame, n, seed).copy()
        block["analysis_group"] = group
        block["analysis_class"] = "experimental_control_or_positive"
        block["evidence_source"] = "TEM1_metal_v2/KV_g_filtered_withinactive.csv"
        selected.append(block[[
            "variant", "mutation_count", "analysis_group", "analysis_class", "evidence_source",
            "Ion", "Sample", "log10Vmax_median", "Vmax_WT", "log10Km_median", "Km_WT",
        ]])
    controls = pd.concat(selected, ignore_index=True)
    encoded = encode_proposals(controls, "TEM1")
    return encoded


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = candidate_rows()
    controls = control_rows()
    wt, _, _ = reference("TEM1")
    wt_id = hashlib.sha256(("TEM1|" + wt).encode()).hexdigest()[:20]
    wt_row = pd.DataFrame([{
        "variant_id": wt_id, "variant": "WT", "mutation_count": 0, "aa_sequence": wt,
        "analysis_group": "WT", "analysis_class": "experimental_control_or_positive",
        "evidence_source": "TEM1 reference",
    }])
    membership = pd.concat([candidates, controls, wt_row], ignore_index=True, sort=False)
    membership["variant"] = membership.variant.map(canonical)
    membership = membership.drop_duplicates(["variant_id", "analysis_group"])
    group_priority = {
        "Fe_activation": 0, "Fe_inhibition": 1, "Ni_activation": 2, "Ni_inhibition": 3,
        "Fe_single_high_Vmax": 4, "Ni_single_high_Vmax": 5, "Noion_single_high_Vmax": 6,
        "experimental_high_Vmax": 7, "experimental_WT_like": 8, "experimental_inactive": 9, "WT": 10,
    }
    membership["group_priority"] = membership.analysis_group.map(group_priority)
    unique = membership.sort_values("group_priority").drop_duplicates("variant_id").copy()
    groups = membership.groupby("variant_id").analysis_group.apply(lambda values: ";".join(sorted(set(values))))
    unique["all_analysis_groups"] = unique.variant_id.map(groups)
    unique = unique.drop(columns="group_priority")
    membership.drop(columns="group_priority").to_csv(OUT / "metal_sae_analysis_membership.csv", index=False)
    unique.to_csv(OUT / "metal_sae_analysis_sequences.csv", index=False)
    summary = membership.groupby(["analysis_group", "analysis_class"]).agg(
        membership_rows=("variant_id", "size"), unique_sequences=("variant_id", "nunique"),
        median_mutation_count=("mutation_count", "median"),
    ).reset_index()
    summary.to_csv(OUT / "metal_sae_analysis_group_summary.csv", index=False)
    print(summary.to_string(index=False))
    print({"membership_rows": len(membership), "unique_sequences": len(unique), "output": str(OUT)})


if __name__ == "__main__":
    main()

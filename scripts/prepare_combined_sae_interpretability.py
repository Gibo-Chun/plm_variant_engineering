"""Prepare task-specific candidate, experimental-control, and reversion cohorts.

The expensive ESMC-6B combined-SAE pass is deliberately restricted to a
representative, auditable panel.  Full candidate tables are retained as source
provenance and are used later for mutation recurrence and engineering ranking.
"""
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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
PLM = ROOT.parent
BASE = ROOT / "output/conditioned_training"
BY_TASK = BASE / "candidates/by_task"
SINGLE = BY_TASK / "single_condition"
OUT = BASE / "combined_sae_interpretability_v2"

CANDIDATES_PER_TASK = 6
CONTROLS_PER_CLASS = 5
AA = "ACDEFGHIKLMNPQRSTVWY"
MUTATION_RE = re.compile(rf"([{AA}])_?(\d+)_?([{AA}])")


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    family_type: str
    protein: str
    candidate_path: Path
    condition: str
    target: str
    mode: str
    description_zh: str


def read_fasta(path: Path) -> str:
    return "".join(line.strip() for line in path.read_text().splitlines() if not line.startswith(">"))


WT = {
    "EYFP": read_fasta(PLM / "test_data/EYFP_pH_v1/WT-EYFP.fasta"),
    "TEM1": read_fasta(PLM / "test_data/TEM1_metal_v1/TEM1_WT.fasta"),
}
OFFSETS = {"EYFP": 6, "TEM1": 0}


def canonical_genotype(value: object) -> str:
    text = str(value).strip()
    if text.lower() in {"wt", "wild-type", "wild_type", "wildtype"}:
        return "WT"
    mutations = []
    for part in text.split(","):
        match = MUTATION_RE.fullmatch(part.strip())
        if match is None:
            return "INVALID"
        mutations.append(f"{match.group(1)}{int(match.group(2))}{match.group(3)}")
    return ",".join(sorted(mutations, key=lambda item: int(re.search(r"\d+", item).group())))


def mutation_count(variant: str) -> int:
    return 0 if variant == "WT" else len(variant.split(","))


def apply_variant(protein: str, variant: str) -> str:
    sequence = list(WT[protein])
    if variant == "WT":
        return "".join(sequence)
    for mutation in variant.split(","):
        match = MUTATION_RE.fullmatch(mutation)
        if match is None:
            raise ValueError(f"Malformed substitution {mutation!r}")
        source, position, destination = match.group(1), int(match.group(2)), match.group(3)
        index = position + OFFSETS[protein] - 1
        if index < 0 or index >= len(sequence) or sequence[index] != source:
            observed = "outside" if not 0 <= index < len(sequence) else sequence[index]
            raise ValueError(f"{protein} {mutation}: expected {source}, observed {observed} at sequence index {index}")
        sequence[index] = destination
    return "".join(sequence)


def variant_id(protein: str, sequence: str) -> str:
    return hashlib.sha256(f"{protein}|{sequence}".encode()).hexdigest()[:20]


def task_specs() -> list[TaskSpec]:
    specs: list[TaskSpec] = []
    for temperature in (15, 20, 25, 30, 35, 40, 42, 45):
        specs.append(TaskSpec(
            f"EYFP_{temperature}C_high_fitness", "EYFP_temperature", "EYFP",
            SINGLE / f"EYFP_{temperature}C_single_condition_high_fitness_summary.csv",
            str(temperature), "fitness", "single_high",
            f"EYFP {temperature} C 高荧光 fitness",
        ))
    for temperature in (42, 45):
        summary_path = BY_TASK / f"EYFP_{temperature}C_high_fitness_high_Tm_candidates_summary.csv"
        candidate_path = BY_TASK / f"EYFP_{temperature}C_high_fitness_high_Tm_candidates.csv"
        path = summary_path if summary_path.exists() else candidate_path
        if path.exists():
            specs.append(TaskSpec(
                f"EYFP_{temperature}C_high_fitness_high_Tm", "EYFP_temperature", "EYFP", path,
                str(temperature), "fitness+Tm", "fitness_tm", f"EYFP {temperature} C 高 fitness 与高 Tm",
            ))
    for condition, slug in (("4.5", "4_5"), ("5", "5"), ("6", "6"), ("7", "7"), ("8", "8"), ("9", "9"), ("9.5", "9_5")):
        specs.append(TaskSpec(
            f"EYFP_pH_{condition}_high_fitness", "EYFP_pH", "EYFP",
            SINGLE / f"EYFP_pH_{slug}_single_condition_high_fitness_summary.csv",
            condition, "fitness", "single_high", f"EYFP pH {condition} 高 fitness",
        ))
    specs.extend([
        TaskSpec("EYFP_strong_acid_high", "EYFP_pH", "EYFP", BY_TASK / "EYFP_strong_acid_high_candidates_summary.csv", "4.5;5;6", "fitness", "minimum_across", "EYFP 强酸条件联合高 fitness"),
        TaskSpec("EYFP_all_pH_high", "EYFP_pH", "EYFP", BY_TASK / "EYFP_all_pH_high_candidates_summary.csv", "4.5;5;6;7;8;9;9.5", "fitness", "minimum_across", "EYFP 全 pH 条件联合高 fitness"),
    ])
    for temperature in (20, 25, 30, 35, 40, 42):
        for target, label in (("log10Vmax_median", "Vmax"), ("log10Cata", "Cata")):
            specs.append(TaskSpec(
                f"TEM1_{temperature}C_high_{label}", "TEM1_temperature", "TEM1",
                SINGLE / f"TEM1_{temperature}C_single_condition_high_{label}_summary.csv",
                str(temperature), target, "single_high", f"TEM1 {temperature} C 高 {label}",
            ))
        specs.append(TaskSpec(
            f"TEM1_{temperature}C_high_Vmax_low_Km", "TEM1_temperature", "TEM1",
            BY_TASK / f"TEM1_{temperature}C_high_Vmax_low_Km_candidates_summary.csv",
            str(temperature), "log10Vmax_median-log10Km_median", "vmax_minus_km",
            f"TEM1 {temperature} C 高 Vmax、低 Km",
        ))
    specs.append(TaskSpec(
        "TEM1_all_temperature_high_Vmax", "TEM1_temperature", "TEM1",
        BY_TASK / "TEM1_all_temperature_high_Vmax_candidates_summary.csv",
        "20;25;30;35;40;42", "log10Vmax_median", "minimum_across", "TEM1 全温度联合高 Vmax",
    ))
    for ion in ("Fe", "Ni", "Noion"):
        specs.append(TaskSpec(
            f"TEM1_{ion}_single_high_Vmax", "TEM1_metal", "TEM1",
            SINGLE / f"TEM1_{ion}_single_condition_high_Vmax_summary.csv",
            ion, "log10Vmax_median", "single_high", f"TEM1 {ion} 条件高 Vmax",
        ))
    for ion in ("Fe", "Ni"):
        for direction, zh in (("activation", "响应/激活"), ("inhibition", "抑制")):
            specs.append(TaskSpec(
                f"TEM1_{ion}_{direction}", "TEM1_metal", "TEM1",
                BY_TASK / f"TEM1_{ion}_{direction}_candidates_summary.csv",
                ion, "log10Vmax_median", direction, f"TEM1 {ion} 离子{zh}",
            ))
    missing = [str(spec.candidate_path) for spec in specs if not spec.candidate_path.exists()]
    if missing:
        raise FileNotFoundError("Missing candidate summaries:\n" + "\n".join(missing))
    return specs


def zscore(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    std = values.std(ddof=0)
    return (values - values.mean()) / (std if np.isfinite(std) and std > 0 else 1.0)


def load_experimental_tables() -> dict[str, pd.DataFrame]:
    paths = {
        "EYFP_pH": PLM / "test_data/conditioned_plm_benchmarks_v1/EYFP_pH_fitness_long.csv",
        "EYFP_temperature": PLM / "test_data/conditioned_plm_benchmarks_v1/EYFP_temperature_fitness_long.csv",
        "TEM1_temperature": PLM / "test_data/conditioned_plm_benchmarks_v1/TEM1_temperature_kinetics_long.csv",
        "TEM1_metal": PLM / "test_data/TEM1_metal_v2/KV_g_filtered_withinactive.csv",
    }
    tables = {key: pd.read_csv(path) for key, path in paths.items()}
    for key, frame in tables.items():
        column = "genotype"
        frame["variant"] = frame[column].map(canonical_genotype)
        tables[key] = frame[frame.variant.ne("INVALID")].copy()
    return tables


def experimental_scores(spec: TaskSpec, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    data = tables[spec.family_type].copy()
    if spec.family_type == "EYFP_pH":
        data["condition"] = pd.to_numeric(data.condition_value, errors="coerce").map(lambda value: f"{value:g}")
        selected = data[data.condition.isin(spec.condition.split(";"))]
        if spec.mode == "single_high":
            score = selected.groupby("variant", as_index=False).value.mean().rename(columns={"value": "experimental_score"})
        else:
            score = selected.groupby("variant", as_index=False).value.min().rename(columns={"value": "experimental_score"})
        score["inactive"] = score.experimental_score.le(0)
        score["primary_value"] = score.experimental_score
        return score
    if spec.family_type == "EYFP_temperature":
        data["condition"] = pd.to_numeric(data.condition_value, errors="coerce").map(lambda value: f"{value:g}")
        selected = data[data.condition.eq(spec.condition)].copy()
        if spec.mode == "fitness_tm":
            selected["experimental_score"] = zscore(selected.value) + zscore(selected.adj_melting_temperature)
            selected["primary_value"] = selected.value
        else:
            selected["experimental_score"] = selected.value
            selected["primary_value"] = selected.value
        selected["inactive"] = selected.value.lt(-1.95)
        return selected.groupby("variant", as_index=False).agg(
            experimental_score=("experimental_score", "mean"), primary_value=("primary_value", "mean"),
            inactive=("inactive", "max"),
        )
    if spec.family_type == "TEM1_temperature":
        data["condition"] = pd.to_numeric(data.condition_value, errors="coerce").map(lambda value: f"{value:g}")
        if spec.mode == "minimum_across":
            subset = data[data.target.eq("log10Vmax_median") & data.condition.isin(spec.condition.split(";"))].copy()
            subset["z"] = subset.groupby("condition").value.transform(zscore)
            score = subset.groupby("variant", as_index=False).agg(experimental_score=("z", "min"), primary_value=("value", "mean"))
        elif spec.mode == "vmax_minus_km":
            subset = data[data.condition.eq(spec.condition) & data.target.isin(["log10Vmax_median", "log10Km_median"])]
            pivot = subset.pivot_table(index="variant", columns="target", values="value", aggfunc="mean").reset_index()
            pivot["experimental_score"] = zscore(pivot.log10Vmax_median) - zscore(pivot.log10Km_median)
            pivot["primary_value"] = pivot.log10Vmax_median
            score = pivot
        else:
            subset = data[data.condition.eq(spec.condition) & data.target.eq(spec.target)]
            score = subset.groupby("variant", as_index=False).value.mean().rename(columns={"value": "experimental_score"})
            score["primary_value"] = score.experimental_score
        inactive = data.groupby("variant").Sample.apply(lambda values: values.astype(str).eq("Inactive").any())
        score["inactive"] = score.variant.map(inactive).fillna(False)
        return score[["variant", "experimental_score", "primary_value", "inactive"]]

    data["condition"] = data.Ion.astype(str)
    vmax = data.pivot_table(index="variant", columns="condition", values="log10Vmax_median", aggfunc="mean")
    if spec.mode == "single_high":
        score = vmax[[spec.condition]].rename(columns={spec.condition: "experimental_score"}).reset_index()
        score["primary_value"] = score.experimental_score
    else:
        paired = vmax[[spec.condition, "Noion"]].dropna().copy()
        ion_z = zscore(paired[spec.condition])
        noion_z = zscore(paired.Noion)
        paired["experimental_score"] = ion_z - noion_z if spec.mode == "activation" else noion_z - ion_z
        paired["primary_value"] = paired[spec.condition]
        score = paired.reset_index()
    inactive_map = data.groupby("variant").Sample.apply(lambda values: values.astype(str).eq("Inactive").any())
    score["inactive"] = score.variant.map(inactive_map).fillna(False)
    return score[["variant", "experimental_score", "primary_value", "inactive"]]


def valid_scored_variants(frame: pd.DataFrame, protein: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["mutation_count"] = frame.variant.map(mutation_count)
    frame = frame[frame.mutation_count.between(1, 5) & frame.experimental_score.notna()]
    # Genotype parsing has already rejected non-substitutions and stop codons.
    # Exact reference-residue validation is performed on the small selected set.
    return frame.copy()


def select_controls(spec: TaskSpec, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    scored = valid_scored_variants(experimental_scores(spec, tables), spec.protein)
    active = scored[~scored.inactive]
    inactive = scored[scored.inactive]
    wt_score_rows = experimental_scores(spec, tables)
    wt_values = wt_score_rows.loc[wt_score_rows.variant.eq("WT"), "experimental_score"]
    wt_score = float(wt_values.iloc[0]) if len(wt_values) else 0.0
    high = active.nlargest(CONTROLS_PER_CLASS, "experimental_score").copy()
    near = active.assign(distance=(active.experimental_score - wt_score).abs()).nsmallest(CONTROLS_PER_CLASS, "distance").copy()
    remaining = scored[~scored.variant.isin(pd.concat([high, near]).variant)]
    low_source = inactive[~inactive.variant.isin(pd.concat([high, near]).variant)]
    low = low_source.nsmallest(CONTROLS_PER_CLASS, "experimental_score").copy()
    if len(low) < CONTROLS_PER_CLASS:
        supplement = remaining[~remaining.variant.isin(low.variant)].nsmallest(CONTROLS_PER_CLASS - len(low), "experimental_score")
        low = pd.concat([low, supplement])
    output = []
    for block, label in ((high, "experimental_high"), (near, "experimental_near_WT"), (low, "experimental_inactive_or_low")):
        block = block.copy()
        block["analysis_class"] = label
        output.append(block)
    controls = pd.concat(output, ignore_index=True).drop_duplicates("variant")
    controls["wt_task_score"] = wt_score
    return controls


def engineering_score(frame: pd.DataFrame) -> pd.Series:
    for column in (
        "minimum_standardized_margin", "margin_vs_wt_min", "minimum_fitness_margin",
        "fitness_margin_min", "source_score", "predicted_vmax_min", "predicted_fitness_min",
        "predicted_cata_min",
    ):
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.notna().any():
                return values
    return pd.Series(np.arange(len(frame), 0, -1), index=frame.index, dtype=float)


def representative_candidates(spec: TaskSpec) -> pd.DataFrame:
    frame = pd.read_csv(spec.candidate_path)
    if "variant" not in frame or "aa_sequence" not in frame:
        raise ValueError(f"Candidate table lacks variant/aa_sequence: {spec.candidate_path}")
    frame["variant"] = frame.variant.map(canonical_genotype)
    frame = frame[frame.variant.ne("INVALID")].copy()
    frame["mutation_count"] = frame.variant.map(mutation_count)
    frame = frame[frame.mutation_count.between(1, 5)].copy()
    frame["source_rank"] = np.arange(1, len(frame) + 1)
    frame["engineering_score"] = engineering_score(frame)
    pool = frame.head(100)
    chosen = []
    for count in range(1, 6):
        block = pool[pool.mutation_count.eq(count)]
        if not block.empty:
            chosen.append(block.iloc[[0]])
    result = pd.concat(chosen, ignore_index=False) if chosen else pool.iloc[0:0]
    fill = pool[~pool.index.isin(result.index)].head(max(0, CANDIDATES_PER_TASK - len(result)))
    result = pd.concat([result, fill]).sort_values("source_rank").head(CANDIDATES_PER_TASK).copy()
    result["candidate_source_path"] = str(spec.candidate_path)
    return result


def compact_candidate_fields(row: pd.Series) -> dict[str, object]:
    primary = next((row.get(column) for column in (
        "predicted_vmax_min", "predicted_ion_vmax_min", "predicted_fitness_min", "predicted_cata_min",
    ) if pd.notna(row.get(column, np.nan))), np.nan)
    secondary = next((row.get(column) for column in (
        "predicted_tm_min", "predicted_km_max", "predicted_noion_vmax_max",
    ) if pd.notna(row.get(column, np.nan))), np.nan)
    fields = {
        "engineering_score": row.get("engineering_score", np.nan),
        "candidate_source_rank": row.get("source_rank", np.nan),
        "minimum_component_task_spearman": row.get("minimum_component_task_spearman", np.nan),
        "predicted_primary_min": primary,
        "predicted_secondary_value": secondary,
        "predicted_noion_max": row.get("predicted_noion_vmax_max", np.nan),
        "experimental_WT": row.get("experimental_WT", row.get("experimental_ion_wt_vmax", row.get("experimental_wt_fitness", np.nan))),
        "candidate_source_path": row.get("candidate_source_path", ""),
    }
    return fields


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = task_specs()
    tables = load_experimental_tables()
    memberships: list[dict[str, object]] = []
    reversion_links: list[dict[str, object]] = []
    task_rows = []
    filtered_rows = []

    for spec in specs:
        candidates = representative_candidates(spec)
        controls = select_controls(spec, tables)
        task_rows.append({
            **spec.__dict__, "candidate_source_rows": sum(1 for _ in spec.candidate_path.open()) - 1,
            "sae_candidate_representatives": len(candidates), "experimental_controls": len(controls),
        })
        for _, row in candidates.iterrows():
            variant = row.variant
            try:
                sequence = apply_variant(spec.protein, variant)
            except ValueError as error:
                filtered_rows.append({"task_id": spec.task_id, "variant": variant, "reason": str(error)})
                continue
            if str(row.aa_sequence) != sequence:
                raise ValueError(f"Candidate sequence mismatch for {spec.task_id} {variant}")
            vid = variant_id(spec.protein, sequence)
            memberships.append({
                "task_id": spec.task_id, "family_type": spec.family_type, "protein": spec.protein,
                "variant_id": vid, "variant": variant, "mutation_count": mutation_count(variant),
                "aa_sequence": sequence, "analysis_class": "model_selected_candidate",
                "experimental_score": np.nan, "primary_value": np.nan, **compact_candidate_fields(row),
            })
            parts = variant.split(",")
            for removed in parts:
                reverted_variant = canonical_genotype(",".join(item for item in parts if item != removed)) if len(parts) > 1 else "WT"
                reverted_sequence = apply_variant(spec.protein, reverted_variant)
                reverted_id = variant_id(spec.protein, reverted_sequence)
                reversion_links.append({
                    "task_id": spec.task_id, "family_type": spec.family_type, "protein": spec.protein,
                    "candidate_variant_id": vid, "candidate_variant": variant,
                    "reverted_variant_id": reverted_id, "reverted_variant": reverted_variant,
                    "removed_mutation": removed, "candidate_mutation_count": len(parts),
                })
                memberships.append({
                    "task_id": spec.task_id, "family_type": spec.family_type, "protein": spec.protein,
                    "variant_id": reverted_id, "variant": reverted_variant, "mutation_count": len(parts) - 1,
                    "aa_sequence": reverted_sequence, "analysis_class": "leave_one_mutation_out_reversion",
                    "experimental_score": np.nan, "primary_value": np.nan,
                    "engineering_score": np.nan, "candidate_source_rank": np.nan,
                    "minimum_component_task_spearman": np.nan, "predicted_primary_min": np.nan,
                    "predicted_secondary_value": np.nan,
                    "predicted_noion_max": np.nan, "experimental_WT": np.nan,
                    "candidate_source_path": str(spec.candidate_path),
                })
        for _, row in controls.iterrows():
            sequence = apply_variant(spec.protein, row.variant)
            memberships.append({
                "task_id": spec.task_id, "family_type": spec.family_type, "protein": spec.protein,
                "variant_id": variant_id(spec.protein, sequence), "variant": row.variant,
                "mutation_count": mutation_count(row.variant), "aa_sequence": sequence,
                "analysis_class": row.analysis_class, "experimental_score": row.experimental_score,
                "primary_value": row.primary_value, "engineering_score": np.nan,
                "candidate_source_rank": np.nan, "minimum_component_task_spearman": np.nan,
                "predicted_primary_min": np.nan, "predicted_noion_max": np.nan,
                "predicted_secondary_value": np.nan,
                "experimental_WT": np.nan, "candidate_source_path": "experimental_dataset",
            })
        wt_sequence = WT[spec.protein]
        memberships.append({
            "task_id": spec.task_id, "family_type": spec.family_type, "protein": spec.protein,
            "variant_id": variant_id(spec.protein, wt_sequence), "variant": "WT", "mutation_count": 0,
            "aa_sequence": wt_sequence, "analysis_class": "WT", "experimental_score": np.nan,
            "primary_value": np.nan, "engineering_score": np.nan, "candidate_source_rank": np.nan,
            "minimum_component_task_spearman": np.nan, "predicted_primary_min": np.nan,
            "predicted_secondary_value": np.nan,
            "predicted_noion_max": np.nan, "experimental_WT": np.nan,
            "candidate_source_path": "reference_fasta",
        })

    membership = pd.DataFrame(memberships).drop_duplicates(["task_id", "variant_id", "analysis_class"])
    sequences = membership.sort_values(["family_type", "protein", "variant_id"]).drop_duplicates("variant_id")
    links = pd.DataFrame(reversion_links).drop_duplicates()
    pd.DataFrame(task_rows).to_csv(OUT / "task_manifest.csv", index=False)
    membership.to_csv(OUT / "analysis_membership.csv", index=False)
    sequences.to_csv(OUT / "analysis_sequences.csv", index=False)
    links.to_csv(OUT / "candidate_leave_one_out_links.csv", index=False)
    pd.DataFrame(filtered_rows, columns=["task_id", "variant", "reason"]).to_csv(OUT / "filtered_invalid_candidates.csv", index=False)
    summary = membership.groupby(["family_type", "task_id", "analysis_class"]).variant_id.nunique().rename("unique_sequences").reset_index()
    summary.to_csv(OUT / "analysis_cohort_summary.csv", index=False)
    print({
        "tasks": len(specs), "membership_rows": len(membership), "unique_sequences": len(sequences),
        "reversion_links": len(links), "output": str(OUT),
    })


if __name__ == "__main__":
    main()

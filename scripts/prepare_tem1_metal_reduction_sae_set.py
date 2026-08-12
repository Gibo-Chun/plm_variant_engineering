"""Prepare all proper mutation subsets of top engineering Fe/Ni response candidates."""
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
from itertools import combinations
from pathlib import Path

import pandas as pd


ROOT = Path(REPO_ROOT)
PLM = ROOT.parent
SUPPLEMENT = ROOT / "output/conditioned_training/combined_sae_interpretability_v2/supplement"
OUT = ROOT / "output/conditioned_training/combined_sae_interpretability_reduction_v2"
WT_PATH = PLM / "test_data/TEM1_metal_v1/TEM1_WT.fasta"
MUTATION_RE = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])")
TASK_TITLES = {
    "TEM1_Fe_activation": "Fe 响应/激活",
    "TEM1_Fe_inhibition": "Fe 抑制",
    "TEM1_Ni_activation": "Ni 响应/激活",
    "TEM1_Ni_inhibition": "Ni 抑制",
}


def read_wt() -> str:
    return "".join(line.strip() for line in WT_PATH.read_text().splitlines() if not line.startswith(">"))


def apply_mutations(wt: str, mutations: list[str]) -> str:
    sequence = list(wt)
    for mutation in mutations:
        match = MUTATION_RE.fullmatch(mutation)
        if match is None:
            raise ValueError(f"Malformed mutation {mutation}")
        source, position, destination = match.group(1), int(match.group(2)), match.group(3)
        index = position - 1
        if index < 0 or index >= len(sequence) or sequence[index] != source:
            raise ValueError(f"Reference mismatch for {mutation}")
        sequence[index] = destination
    return "".join(sequence)


def variant_id(sequence: str) -> str:
    return hashlib.sha256(f"TEM1|{sequence}".encode()).hexdigest()[:20]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(SUPPLEMENT / "TEM1_metal_full_specific_sae_round3_candidates.csv")
    candidates = candidates[candidates.task_id.isin(TASK_TITLES)].sort_values(
        "round3_priority", ascending=False
    ).head(100).copy()
    wt = read_wt()
    membership_rows = []
    links_rows = []
    unique_sequences: dict[str, str] = {}
    for row in candidates.itertuples(index=False):
        mutations = sorted(
            [part for part in str(row.variant).split(",") if MUTATION_RE.fullmatch(part)],
            key=lambda item: int(MUTATION_RE.fullmatch(item).group(2)),
        )
        if len(mutations) < 2:
            continue
        for size in range(1, len(mutations)):
            for kept in combinations(mutations, size):
                kept_list = sorted(kept, key=lambda item: int(MUTATION_RE.fullmatch(item).group(2)))
                removed = [item for item in mutations if item not in kept_list]
                sequence = apply_mutations(wt, kept_list)
                vid = variant_id(sequence)
                unique_sequences[vid] = sequence
                membership_rows.append({
                    "task_id": row.task_id, "objective_zh": TASK_TITLES[row.task_id],
                    "protein": "TEM1", "variant_id": vid,
                    "variant": ",".join(kept_list), "mutation_count": len(kept_list),
                    "aa_sequence": sequence, "analysis_class": "interpretability_reduction",
                    "parent_variant_id": row.variant_id, "parent_variant": row.variant,
                    "parent_mutation_count": row.mutation_count,
                    "kept_mutations": ",".join(kept_list), "removed_mutations": ",".join(removed),
                    "candidate_source_path": str(row.candidate_source_path),
                })
                for mutation in kept_list:
                    links_rows.append({
                        "task_id": row.task_id, "protein": "TEM1",
                        "candidate_variant_id": vid, "candidate_variant": ",".join(kept_list),
                        "reverted_variant_id": vid, "reverted_variant": ",".join(kept_list),
                        "removed_mutation": mutation, "candidate_mutation_count": len(kept_list),
                    })
    wt_id = variant_id(wt)
    unique_sequences[wt_id] = wt
    membership_rows.append({
        "task_id": "WT_reference", "objective_zh": "WT", "protein": "TEM1", "variant_id": wt_id,
        "variant": "WT", "mutation_count": 0, "aa_sequence": wt, "analysis_class": "WT",
        "parent_variant_id": "", "parent_variant": "", "parent_mutation_count": 0,
        "kept_mutations": "", "removed_mutations": "", "candidate_source_path": "reference_fasta",
    })
    membership = pd.DataFrame(membership_rows).drop_duplicates(["task_id", "variant_id", "analysis_class"])
    sequences = pd.DataFrame([
        {"variant_id": vid, "protein": "TEM1", "variant": "WT" if vid == wt_id else membership.loc[
            (membership.variant_id.eq(vid) & membership.analysis_class.eq("interpretability_reduction")), "variant"
        ].iloc[0], "mutation_count": 0 if vid == wt_id else int(
            membership.loc[(membership.variant_id.eq(vid) & membership.analysis_class.eq("interpretability_reduction")), "mutation_count"].iloc[0]
        ), "aa_sequence": seq}
        for vid, seq in unique_sequences.items()
    ])
    links = pd.DataFrame(links_rows).drop_duplicates()
    membership.to_csv(OUT / "analysis_membership.csv", index=False)
    sequences.to_csv(OUT / "analysis_sequences.csv", index=False)
    links.to_csv(OUT / "candidate_leave_one_out_links.csv", index=False)
    print({
        "parent_candidates": len(candidates),
        "reduction_membership_rows": int(membership.analysis_class.eq("interpretability_reduction").sum()),
        "unique_reduction_sequences": int(sequences.variant.ne("WT").sum()),
        "links_rows": len(links),
        "output": str(OUT),
    })


if __name__ == "__main__":
    main()

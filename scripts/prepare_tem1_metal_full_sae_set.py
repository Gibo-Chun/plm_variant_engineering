"""Prepare the complete TEM1 metal candidate pool for combined SAE extraction."""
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


import re
from pathlib import Path

import pandas as pd


ROOT = Path(REPO_ROOT)
PLM = ROOT.parent
OUT = ROOT / "output/conditioned_training/combined_sae_interpretability_full_tem1_metal_v2"
BY_TASK = ROOT / "output/conditioned_training/candidates/by_task"
SINGLE = BY_TASK / "single_condition"
MUTATION_RE = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])")
TASK_TITLES = {
    "TEM1_Fe_activation": "Fe 响应/激活",
    "TEM1_Fe_inhibition": "Fe 抑制",
    "TEM1_Ni_activation": "Ni 响应/激活",
    "TEM1_Ni_inhibition": "Ni 抑制",
    "TEM1_Fe_single_high_Vmax": "Fe 条件高 Vmax",
    "TEM1_Ni_single_high_Vmax": "Ni 条件高 Vmax",
    "TEM1_Noion_single_high_Vmax": "Noion 条件高 Vmax",
}
OBJECTIVE_SPECS = [
    ("TEM1_Fe_activation", BY_TASK / "TEM1_Fe_activation_candidates.csv"),
    ("TEM1_Fe_inhibition", BY_TASK / "TEM1_Fe_inhibition_candidates.csv"),
    ("TEM1_Ni_activation", BY_TASK / "TEM1_Ni_activation_candidates.csv"),
    ("TEM1_Ni_inhibition", BY_TASK / "TEM1_Ni_inhibition_candidates.csv"),
    ("TEM1_Fe_single_high_Vmax", SINGLE / "TEM1_Fe_single_condition_high_Vmax.csv"),
    ("TEM1_Ni_single_high_Vmax", SINGLE / "TEM1_Ni_single_condition_high_Vmax.csv"),
    ("TEM1_Noion_single_high_Vmax", SINGLE / "TEM1_Noion_single_condition_high_Vmax.csv"),
]


def read_wt() -> tuple[str, str]:
    fasta = PLM / "test_data/TEM1_metal_v1/TEM1_WT.fasta"
    sequence = "".join(line.strip() for line in fasta.read_text().splitlines() if not line.startswith(">"))
    return "TEM1", sequence


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    membership_rows = []
    links_rows = []
    for task_id, path in OBJECTIVE_SPECS:
        frame = pd.read_csv(path)
        if frame.empty or "variant_id" not in frame or "aa_sequence" not in frame:
            raise ValueError(f"Missing required columns in {path}")
        frame = frame.dropna(subset=["variant_id", "aa_sequence"]).copy()
        frame["task_id"] = task_id
        frame["objective_zh"] = TASK_TITLES[task_id]
        frame["protein"] = "TEM1"
        frame["analysis_class"] = "model_selected_candidate"
        frame["candidate_source_path"] = str(path)
        for row in frame.itertuples(index=False):
            membership_rows.append({
                "task_id": task_id, "objective_zh": TASK_TITLES[task_id], "protein": "TEM1",
                "variant_id": row.variant_id, "variant": row.variant, "mutation_count": row.mutation_count,
                "aa_sequence": row.aa_sequence, "analysis_class": "model_selected_candidate",
                "candidate_source_path": str(path),
            })
            mutations = [part for part in str(row.variant).split(",") if MUTATION_RE.fullmatch(part)]
            for mutation in mutations:
                links_rows.append({
                    "task_id": task_id, "protein": "TEM1",
                    "candidate_variant_id": row.variant_id, "candidate_variant": row.variant,
                    "reverted_variant_id": row.variant_id, "reverted_variant": row.variant,
                    "removed_mutation": mutation, "candidate_mutation_count": row.mutation_count,
                })
    protein, wt = read_wt()
    wt_id = __import__("hashlib").sha256(f"{protein}|{wt}".encode()).hexdigest()[:20]
    membership_rows.append({
        "task_id": "WT_reference", "objective_zh": "WT", "protein": protein,
        "variant_id": wt_id, "variant": "WT", "mutation_count": 0, "aa_sequence": wt,
        "analysis_class": "WT", "candidate_source_path": "reference_fasta",
    })
    membership = pd.DataFrame(membership_rows).drop_duplicates(["task_id", "variant_id"])
    sequences = membership[membership.analysis_class.eq("model_selected_candidate")].drop_duplicates("variant_id")[
        ["variant_id", "protein", "variant", "mutation_count", "aa_sequence"]
    ].copy()
    wt_row = pd.DataFrame([{
        "variant_id": wt_id, "protein": protein, "variant": "WT", "mutation_count": 0, "aa_sequence": wt,
    }])
    sequences = pd.concat([sequences, wt_row], ignore_index=True).drop_duplicates("variant_id")
    links = pd.DataFrame(links_rows).drop_duplicates()
    membership.to_csv(OUT / "analysis_membership.csv", index=False)
    sequences.to_csv(OUT / "analysis_sequences.csv", index=False)
    links.to_csv(OUT / "candidate_leave_one_out_links.csv", index=False)
    print({
        "membership_rows": len(membership),
        "candidate_task_rows": int(membership.analysis_class.eq("model_selected_candidate").sum()),
        "unique_candidate_sequences": int(sequences.variant.ne("WT").sum()),
        "links_rows": len(links),
        "output": str(OUT),
    })


if __name__ == "__main__":
    main()

"""Combine Fe and Ni rescue stages and export balanced recommendation files."""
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


import json
import os
from pathlib import Path

import pandas as pd


ROOT = Path(REPO_ROOT)
SUPPLEMENT = ROOT / "output/conditioned_training/combined_sae_interpretability_v2/supplement"


def main() -> None:
    fe = pd.read_csv(SUPPLEMENT / "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_fe.csv")
    ni = pd.read_csv(SUPPLEMENT / "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4_ni.csv")
    fe["source_stage"] = "fe_specific"
    ni["source_stage"] = "ni_specific"
    combined = pd.concat([fe, ni], ignore_index=True, sort=False).drop_duplicates("variant_id", keep="last")
    combined = combined.sort_values(
        ["target_ion", "conservative_ion_margin_min"], ascending=[True, False]
    ).reset_index(drop=True)
    combined["rescue_rank_overall"] = combined.index + 1
    output_stem = os.environ.get("OUTPUT_STEM", "TEM1_metal_noion_inactive_to_ion_WT_rescue_v4")
    combined.to_csv(SUPPLEMENT / f"{output_stem}.csv", index=False)
    combined.head(100).to_csv(SUPPLEMENT / f"{output_stem}_top100.csv", index=False)
    mutation_le5 = combined[combined.mutation_count.le(5)].copy()
    mutation_le5.to_csv(SUPPLEMENT / f"{output_stem}_mutation_le5.csv", index=False)
    (SUPPLEMENT / f"{output_stem}_manifest.json").write_text(
        json.dumps({
            "combined_candidates": len(combined),
            "mutation_count_distribution": combined.mutation_count.value_counts().sort_index().to_dict(),
            "target_ion_distribution": combined.target_ion.value_counts().to_dict(),
            "mutation_le5_candidates": len(mutation_le5),
            "filter": "signal peptide and operational N-term excluded; Noion near inactive; Fe/Ni near WT",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({
        "combined_candidates": len(combined),
        "mutation_count_distribution": combined.mutation_count.value_counts().sort_index().to_dict(),
        "target_ion_distribution": combined.target_ion.value_counts().to_dict(),
        "mutation_le5_candidates": len(mutation_le5),
    })


if __name__ == "__main__":
    main()

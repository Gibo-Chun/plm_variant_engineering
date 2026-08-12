"""Prepare all single substitutions used to learn task-specific steering pools."""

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
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
OUT = BASE / "steering"
AA = "ACDEFGHIKLMNPQRSTVWY"

sys.path.insert(0, str(ROOT / "scripts"))
from crossvalidate_multimodel_high_activity_candidates import encode_proposals, observed_variants, reference


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    observed = observed_variants()
    rows = []
    for protein in ("EYFP", "TEM1"):
        wt, _, offset = reference(protein)
        first_library_index = offset
        for index in range(first_library_index, len(wt)):
            position = index - offset + 1
            source = wt[index]
            for destination in AA:
                if destination == source:
                    continue
                variant = f"{source}{position}{destination}"
                rows.append({
                    "protein": protein,
                    "objective": "full_single_substitution_scan",
                    "variant": variant,
                    "mutation_count": 1,
                    "previously_observed": variant in observed,
                    "generation_method": "exhaustive_single_substitution_scan",
                })
    raw = pd.DataFrame(rows)
    encoded = pd.concat(
        [encode_proposals(frame, protein) for protein, frame in raw.groupby("protein", sort=True)],
        ignore_index=True,
    )
    encoded.to_csv(OUT / "single_scan_variants.csv.gz", index=False, compression="gzip")
    unique = encoded[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id")
    unique["is_wt"] = False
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
    unique = pd.concat([unique, pd.DataFrame(wt_rows)], ignore_index=True)
    unique.to_csv(OUT / "single_scan_unique_variants.csv.gz", index=False, compression="gzip")
    print({
        "single_substitutions": len(encoded),
        "EYFP": int(encoded.protein.eq("EYFP").sum()),
        "TEM1": int(encoded.protein.eq("TEM1").sum()),
        "previously_observed": int(encoded.previously_observed.sum()),
    })


if __name__ == "__main__":
    main()

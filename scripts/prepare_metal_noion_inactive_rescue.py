"""Generate a broad Noion-inactive / Fe-Ni-rescue search space."""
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
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(ROOT / "scripts"))
from crossvalidate_multimodel_high_activity_candidates import canonical, encode_proposals, observed_variants, reference


OUT = ROOT / "output/conditioned_training/steering"
STAGE = os.environ.get("RESCUE_STAGE", "metal_noion_inactive_rescue")
RESCUE_ION = os.environ.get("RESCUE_ION", "Ni")
MUTATION_RE = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])")
RNG = np.random.default_rng(20260803)


def main() -> None:
    variants = pd.read_csv(OUT / "single_scan_variants.csv.gz", compression="gzip")
    predictions = pd.read_csv(OUT / "single_scan_top2_predictions.csv.gz", compression="gzip")
    tem1 = variants[variants.protein.eq("TEM1") & variants.variant.str.fullmatch(r"[A-Z]\d+[A-Z]")].copy()
    tem1 = tem1[tem1.variant.map(lambda value: int(MUTATION_RE.fullmatch(value).group(2)) > 23)].copy()
    pred = predictions[
        predictions.protein.eq("TEM1")
        & predictions.task.isin([
            "TEM1_metal_Noion_log10Vmax_median",
            "TEM1_metal_Fe_log10Vmax_median",
            "TEM1_metal_Ni_log10Vmax_median",
        ])
    ].copy()
    pivot = pred.pivot_table(index="variant_id", columns="task", values="margin_vs_wt", aggfunc="mean")
    pivot.columns = [column.replace("TEM1_metal_", "").replace("_log10Vmax_median", "") for column in pivot.columns]
    merged = tem1.merge(pivot.reset_index(), on="variant_id")
    merged["noion_utility"] = -merged.Noion
    if RESCUE_ION == "Fe":
        merged["ion_rescue"] = merged.Fe - merged.Noion
        merged["utility"] = 0.35 * merged.noion_utility + 0.65 * merged.ion_rescue
    else:
        merged["ion_rescue"] = ((merged.Fe + merged.Ni) / 2) - merged.Noion
        merged["utility"] = 0.45 * merged.noion_utility + 0.55 * merged.ion_rescue
    merged = merged[merged.utility.gt(0)].sort_values("utility", ascending=False)
    pool = merged.head(260).variant.tolist()
    priority = merged.head(260).utility.to_numpy()
    shifted = priority - priority.min() + 0.05
    shifted = shifted / shifted.sum()
    observed = observed_variants()
    raw_rows = []
    seen = set()
    sizes = (2, 3, 4, 5, 6)
    size_probs = np.array([0.35, 0.30, 0.20, 0.10, 0.05])
    for _ in range(400000):
        size = int(RNG.choice(sizes, p=size_probs))
        combo = tuple(sorted(RNG.choice(pool, size=size, replace=False, p=shifted)))
        positions = [int(MUTATION_RE.fullmatch(value).group(2)) for value in combo]
        if len(set(positions)) != size:
            continue
        variant = canonical(",".join(combo))
        if variant in seen or variant in observed:
            continue
        seen.add(variant)
        score = sum(priority[pool.index(value)] for value in combo) / np.sqrt(size)
        raw_rows.append({
            "protein": "TEM1",
            "objective": "TEM1_metal_Noion_inactive_rescue",
            "variant": variant,
            "mutation_count": size,
            "additive_steering_score": score,
            "novel_single_substitution_count": size,
            "max_reliable_mutation_count": size,
            "generation_method": f"noion_inactive_{RESCUE_ION.lower()}_rescue_combinatorial_steering",
        })
    raw = pd.DataFrame(raw_rows).sort_values("additive_steering_score", ascending=False).head(6000)
    raw.to_csv(OUT / f"{STAGE}_raw_proposals.csv.gz", index=False, compression="gzip")
    encoded = encode_proposals(raw, "TEM1")
    encoded.to_csv(OUT / f"{STAGE}_variants.csv.gz", index=False, compression="gzip")
    unique = encoded[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id").head(5000)
    wt, tokens, _ = reference("TEM1")
    wt_row = pd.DataFrame([{
        "variant_id": hashlib.sha256(("TEM1|" + wt).encode()).hexdigest()[:20],
        "protein": "TEM1",
        "aa_sequence": wt,
        "saprot_sequence": " ".join(tokens),
        "is_wt": True,
    }])
    unique["is_wt"] = False
    pd.concat([unique, wt_row], ignore_index=True).to_csv(
        OUT / f"{STAGE}_unique_variants.csv.gz", index=False, compression="gzip"
    )
    print({
        "raw_combos_generated": len(raw_rows),
        "raw_exported": len(raw),
        "unique_exported": len(unique),
        "pool_size": len(pool),
        "mutation_count_distribution": unique.mutation_count.value_counts().sort_index().to_dict() if "mutation_count" in unique else {},
    })


if __name__ == "__main__":
    main()

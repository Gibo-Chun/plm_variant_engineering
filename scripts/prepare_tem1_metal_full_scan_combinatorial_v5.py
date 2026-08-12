"""Prepare broad 2-6 point combinations from the non-signal TEM1 single scan."""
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
STAGE = os.environ.get("FULL_SCAN_STAGE", "tem1_metal_full_scan_combinatorial_v5")
POOL_MODE = os.environ.get("FULL_SCAN_POOL", "mixed")
MUT_RE = re.compile(r"([A-Z])(\d+)([A-Z])")
RNG = np.random.default_rng(20260804)


def main() -> None:
    variants = pd.read_csv(OUT / "single_scan_variants.csv.gz", compression="gzip")
    predictions = pd.read_csv(OUT / "single_scan_top2_predictions.csv.gz", compression="gzip")
    tem1 = variants[
        variants.protein.eq("TEM1")
        & variants.variant.str.fullmatch(r"[A-Z]\d+[A-Z]")
        & variants.variant.map(lambda value: int(MUT_RE.fullmatch(value).group(2)) > 23)
    ].copy()
    pred = predictions[
        predictions.protein.eq("TEM1")
        & predictions.task.isin([
            "TEM1_metal_Noion_log10Vmax_median",
            "TEM1_metal_Fe_log10Vmax_median",
            "TEM1_metal_Ni_log10Vmax_median",
        ])
    ].copy()
    pivot = pred.pivot_table(index="variant_id", columns="task", values="margin_vs_wt", aggfunc="mean")
    pivot.columns = ["Noion", "Fe", "Ni"]
    singles = tem1.merge(pivot.reset_index(), on="variant_id")
    singles["all_ion_utility"] = singles[["Fe", "Ni", "Noion"]].min(axis=1)
    singles["fe_response"] = singles.Fe - singles.Noion
    singles["ni_response"] = singles.Ni - singles.Noion
    singles["fe_inhibition"] = singles.Noion - singles.Fe
    singles["ni_inhibition"] = singles.Noion - singles.Ni
    singles["rescue"] = ((singles.Fe + singles.Ni) / 2) - singles.Noion

    if POOL_MODE == "all_ion":
        selected = set(
            singles[singles.all_ion_utility.gt(0)].sort_values("all_ion_utility", ascending=False).head(300).variant.tolist()
        )
        priority_column = "all_ion_utility"
    elif POOL_MODE == "response":
        selected = set(
            pd.concat([
                singles.sort_values("fe_response", ascending=False).head(200),
                singles.sort_values("ni_response", ascending=False).head(200),
            ]).variant.tolist()
        )
        priority_column = "fe_response"
    elif POOL_MODE == "inhibition":
        selected = set(
            pd.concat([
                singles.sort_values("fe_inhibition", ascending=False).head(200),
                singles.sort_values("ni_inhibition", ascending=False).head(200),
            ]).variant.tolist()
        )
        priority_column = "fe_inhibition"
    else:
        selected = set()
        for col in ("all_ion_utility", "fe_response", "ni_response", "fe_inhibition", "ni_inhibition", "rescue"):
            selected.update(singles.sort_values(col, ascending=False).head(150).variant.tolist())
        priority_column = "rescue"
    pool = sorted(selected)
    utility = singles.set_index("variant").loc[pool, ["all_ion_utility", "fe_response", "ni_response", "fe_inhibition", "ni_inhibition", "rescue"]]
    if POOL_MODE == "mixed":
        priority = (
            0.30 * utility.all_ion_utility.clip(lower=0)
            + 0.15 * utility.fe_response.clip(lower=0)
            + 0.15 * utility.ni_response.clip(lower=0)
            + 0.15 * utility.fe_inhibition.clip(lower=0)
            + 0.15 * utility.ni_inhibition.clip(lower=0)
            + 0.10 * utility.rescue.clip(lower=0)
        )
    else:
        priority = utility[priority_column].clip(lower=0)
    shifted = priority.to_numpy() - priority.min() + 0.05
    shifted = shifted / shifted.sum()
    observed = observed_variants()
    raw_rows = []
    seen = set()
    sizes = (2, 3, 4, 5, 6)
    size_probs = np.array([0.30, 0.28, 0.20, 0.14, 0.08])
    for _ in range(600000):
        size = int(RNG.choice(sizes, p=size_probs))
        combo = tuple(sorted(RNG.choice(pool, size=size, replace=False, p=shifted)))
        positions = [int(MUT_RE.fullmatch(value).group(2)) for value in combo]
        if len(set(positions)) != size:
            continue
        variant = canonical(",".join(combo))
        if variant in seen or variant in observed:
            continue
        seen.add(variant)
        score = priority.loc[list(combo)].sum() / np.sqrt(size)
        raw_rows.append({
            "protein": "TEM1",
            "objective": STAGE,
            "variant": variant,
            "mutation_count": size,
            "additive_steering_score": score,
            "novel_single_substitution_count": size,
            "max_reliable_mutation_count": size,
            "generation_method": f"full_scan_nonsignal_{POOL_MODE}_combinatorial_v5",
        })
    raw = pd.DataFrame(raw_rows).sort_values("additive_steering_score", ascending=False).head(10000)
    raw.to_csv(OUT / f"{STAGE}_raw_proposals.csv.gz", index=False, compression="gzip")
    encoded = encode_proposals(raw, "TEM1")
    encoded.to_csv(OUT / f"{STAGE}_variants.csv.gz", index=False, compression="gzip")
    unique = encoded[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id").head(10000)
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
        "single_scan_rows": len(singles),
        "pool_size": len(pool),
        "raw_combos_generated": len(raw_rows),
        "raw_exported": len(raw),
        "unique_exported": len(unique),
    })


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a small tracked TEM1 temperature fixture for local smoke tests.

The generated files under ``data/mini_tem1_temperature`` are intentionally
small. They contain a representative slice of the original TEM1 temperature
assay plus a precomputed train/validation/test manifest, so the repository can
be uploaded to GitHub without large assay tables or PLM embeddings.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "mini_tem1_temperature"
SOURCE = Path(
    "/home/admin1/github/PLM/test_data/temperature_TEM1_v2/"
    "KV_g_filtered_30_delete2p_forAI.csv"
)

ACTIVE_GENOTYPES = [
    "S_57_G",
    "A_123_G",
    "S_57_G,A_148_D",
    "A_123_G,L_188_M,S_281_T",
    "N_50_D",
]
INACTIVE_GENOTYPES = [
    "Y_95_S,L_111_H,D_155_G,R_220_H,A_245_G",
    "A_123_D,A_133_T,T_178_A,I_244_V",
]


def variant_id(genotype: str) -> str:
    return hashlib.sha256(genotype.encode("utf-8")).hexdigest()[:20]


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(SOURCE, low_memory=False)
    selected = source[
        source.genotype.isin(ACTIVE_GENOTYPES + INACTIVE_GENOTYPES)
    ].copy()
    selected = selected.sort_values(["genotype", "Temperature"]).reset_index(drop=True)
    selected.to_csv(OUT / "TEM1_temperature_mini.csv", index=False)

    long_rows = []
    for row in selected.itertuples(index=False):
        for target in ("log10Km_median", "log10Vmax_median", "log10Cata"):
            value = getattr(row, target)
            if pd.isna(value):
                continue
            long_rows.append(
                {
                    "protein": "TEM1",
                    "condition_type": "temperature_C",
                    "condition_value": int(row.Temperature),
                    "genotype": row.genotype,
                    "target": target,
                    "value": float(value),
                    "Sample": row.Sample,
                    "group": row.group,
                }
            )
    long_frame = pd.DataFrame(long_rows)
    long_frame.to_csv(OUT / "TEM1_temperature_kinetics_long_mini.csv", index=False)

    manifest_rows = []
    for condition_value, group in long_frame.groupby("condition_value", sort=True):
        for target, frame in group.groupby("target", sort=True):
            frame = frame.reset_index(drop=True)
            if len(frame) < 4:
                continue
            active = frame[frame.Sample.eq("Active")].index.tolist()
            inactive = frame[frame.Sample.ne("Active")].index.tolist()
            train_idx = list(active[:3]) + (inactive[:1] if inactive else [])
            remaining = [i for i in frame.index if i not in train_idx]
            validation_idx = (
                [i for i in remaining if i in inactive][:1]
                or remaining[:1]
            )
            test_idx = [i for i in remaining if i not in validation_idx]
            assignments = (
                [(i, "train", rank + 1) for rank, i in enumerate(train_idx)]
                + [(i, "validation", None) for i in validation_idx]
                + [(i, "test", None) for i in test_idx]
            )
            for index, split, train_rank in assignments:
                row = frame.loc[index]
                manifest_rows.append(
                    {
                        "protein": "TEM1",
                        "condition_type": "temperature_C",
                        "condition_value": int(condition_value),
                        "genotype": row.genotype,
                        "mutation_count": int(
                            row.genotype.count(",") + 1
                            if row.genotype
                            else 0
                        ),
                        "target": target,
                        "label": float(row.value),
                        "activity": (
                            "active" if row.Sample == "Active" else "inactive"
                        ),
                        "variant_id": variant_id(row.genotype),
                        "task": (
                            f"TEM1_temp_{int(condition_value)}_{target}"
                        ),
                        "split": split,
                        "train_rank": train_rank,
                    }
                )
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(OUT / "TEM1_temperature_manifest_mini.csv", index=False)

    shutil.copy2(
        ROOT / "test_data" / "temperature_TEM1_v2" / "TEM1_WT.fasta"
        if (ROOT / "test_data" / "temperature_TEM1_v2" / "TEM1_WT.fasta").exists()
        else Path("/home/admin1/github/PLM/test_data/temperature_TEM1_v2/TEM1_WT.fasta"),
        OUT / "TEM1_WT.fasta",
    )
    shutil.copy2(
        ROOT / "test_data" / "temperature_TEM1_v2" / "tem1_wt_model.cif"
        if (ROOT / "test_data" / "temperature_TEM1_v2" / "tem1_wt_model.cif").exists()
        else Path("/home/admin1/github/PLM/test_data/temperature_TEM1_v2/tem1_wt_model.cif"),
        OUT / "tem1_wt_model.cif",
    )

    print(f"Wrote mini fixture: {OUT}")
    print(f"source_rows={len(selected)} long_rows={len(long_frame)} manifest_rows={len(manifest)}")


if __name__ == "__main__":
    build()

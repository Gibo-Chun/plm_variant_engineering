"""Extract the incremental PLM embeddings required by the 16k extension."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import (
    REPO_ROOT,
    SCRIPTS_ROOT,
    CONDITIONED_ROOT,
    SAPROT_MODEL_DIR,
)
sys.path.insert(0, str(SCRIPTS_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from saprot_temperature_benchmark import extract_embeddings as extract_saprot
from tools.esmc_temperature_benchmark import extract_embeddings as extract_esmc


OUT = CONDITIONED_ROOT / "top2_16k"


def cache_complete(path, ids):
    if not path.exists():
        return False
    cache = np.load(path, allow_pickle=True)
    return cache["genotypes"].tolist() == ids


def merge(old_path, missing_path, variants, output_path):
    old = np.load(old_path, allow_pickle=True)
    missing = np.load(missing_path, allow_pickle=True)
    all_features = np.concatenate([old["embeddings"], missing["embeddings"]])
    all_ids = old["genotypes"].tolist() + missing["genotypes"].tolist()
    lookup = {value: index for index, value in enumerate(all_ids)}
    features = all_features[[lookup[value] for value in variants.variant_id]]
    np.savez_compressed(
        output_path,
        embeddings=features.astype(np.float32),
        genotypes=variants.variant_id.to_numpy(),
    )
    print(f"Wrote {output_path}: {features.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["saprot", "esmc600"], required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    variants = pd.read_csv(OUT / "unique_variants_16k.csv.gz")
    variants = variants[variants.protein.eq("TEM1")].copy()
    if args.model == "esmc600":
        old_path = CONDITIONED_ROOT / "esmc_600m_tem1_embeddings.npz"
    else:
        old_path = CONDITIONED_ROOT / "saprot_650m_embeddings.npz"
    output = OUT / f"{args.model}_embeddings.npz"
    ids = variants.variant_id.tolist()
    if cache_complete(output, ids):
        print(f"Complete cache already exists: {output}")
        return
    old = np.load(old_path, allow_pickle=True)
    old_ids = set(old["genotypes"].tolist())
    missing = variants[~variants.variant_id.isin(old_ids)].copy()
    missing_frame = missing.rename(
        columns={"variant_id": "genotype", "saprot_sequence": "sequence"}
    )
    missing_path = OUT / f"{args.model}_missing_embeddings.npz"
    print(
        f"{args.model}: reuse {len(variants) - len(missing):,}; extract {len(missing):,}",
        flush=True,
    )

    if len(missing) and not cache_complete(missing_path, missing.variant_id.tolist()):
        if args.model == "saprot":
            extract_saprot(missing_frame, SAPROT_MODEL_DIR, missing_path, args.batch_size)
        else:
            extract_esmc(missing_frame, missing_path, args.batch_size)
    if not len(missing):
        np.savez_compressed(
            missing_path,
            embeddings=np.empty((0, old["embeddings"].shape[1]), dtype=np.float32),
            genotypes=np.asarray([], dtype=str),
        )
    merge(old_path, missing_path, variants, output)


if __name__ == "__main__":
    main()

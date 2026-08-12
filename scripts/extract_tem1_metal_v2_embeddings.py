"""Reuse old caches and extract only missing TEM1 metal v2 PLM embeddings."""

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

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(PLM_ROOT)
SAPROT = Path(REPO_ROOT)
BASE = OUTPUT_ROOT / "conditioned_training"
V2 = BASE / "metal_v2"


def merge_cache(variants, old_path, missing_path, output_path):
    old = np.load(old_path, allow_pickle=True)
    old_ids = old["genotypes"].tolist()
    old_features = old["embeddings"]
    old_lookup = {value: index for index, value in enumerate(old_ids)}
    if missing_path.exists():
        missing = np.load(missing_path, allow_pickle=True)
        missing_ids = missing["genotypes"].tolist()
        missing_features = missing["embeddings"]
        missing_lookup = {value: index for index, value in enumerate(missing_ids)}
    else:
        missing_features = np.empty((0, old_features.shape[1]), dtype=np.float32)
        missing_lookup = {}
    rows = []
    for variant_id in variants.variant_id:
        if variant_id in old_lookup:
            rows.append(old_features[old_lookup[variant_id]])
        elif variant_id in missing_lookup:
            rows.append(missing_features[missing_lookup[variant_id]])
        else:
            raise KeyError(f"Missing embedding after extraction: {variant_id}")
    result = np.asarray(rows, dtype=np.float32)
    np.savez_compressed(output_path, embeddings=result, genotypes=variants.variant_id.to_numpy())
    return result


def cache_complete(path, ids):
    if not path.exists():
        return False
    data = np.load(path, allow_pickle=True)
    return data["genotypes"].tolist() == ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["saprot", "dplm2", "esmc600"])
    args = parser.parse_args()
    variants = pd.read_csv(V2 / "unique_variants.csv.gz")
    ids = variants.variant_id.tolist()
    names = {
        "saprot": (BASE / "saprot_650m_embeddings.npz", V2 / "saprot_650m_embeddings.npz"),
        "dplm2": (BASE / "dplm2_650m_tem1_embeddings.npz", V2 / "dplm2_650m_embeddings.npz"),
        "esmc600": (BASE / "esmc_600m_tem1_embeddings.npz", V2 / "esmc_600m_embeddings.npz"),
    }
    old_path, output_path = names[args.model]
    if cache_complete(output_path, ids):
        print(f"Complete v2 cache already exists: {output_path}")
        return
    old = np.load(old_path, allow_pickle=True)
    old_ids = set(old["genotypes"].tolist())
    missing = variants[~variants.variant_id.isin(old_ids)].copy()
    print(f"{args.model}: reuse {len(variants) - len(missing):,}; extract {len(missing):,}", flush=True)
    missing_frame = missing.rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"})
    missing_path = V2 / f"{args.model}_missing_embeddings.npz"

    if len(missing) and not cache_complete(missing_path, missing_frame.genotype.tolist()):
        if args.model == "saprot":
            sys.path.insert(0, str(SAPROT)); sys.path.insert(0, str(SCRIPTS_ROOT))
            from saprot_temperature_benchmark import extract_embeddings
            extract_embeddings(missing_frame, SAPROT_MODEL_DIR, missing_path, batch_size=32)
        elif args.model == "dplm2":
            sys.path.insert(0, str(Path(REPO_ROOT) / "vendor" / "byprot" / "src"))
            from analysis.dplm2_temperature_benchmark import DPLM2, extract_embeddings, get_struct_tokenizer, structure_token_string
            model = DPLM2.from_pretrained("airkingbd/dplm2_650m").eval().cuda().half()
            tokenizer = get_struct_tokenizer().eval().cuda()
            structure = structure_token_string(ROOT / "dplm/results/temperature_benchmark/structures/tem1_chain_a.pdb", tokenizer)
            extract_embeddings(missing_frame, model, structure, missing_path, batch_size=16)
        else:
            sys.path.insert(0, str(SCRIPTS_ROOT))
            from tools.esmc_temperature_benchmark import extract_embeddings
            extract_embeddings(missing_frame, "600m", missing_path, batch_size=32)
    result = merge_cache(variants, old_path, missing_path, output_path)
    print(f"Wrote {args.model} v2 embeddings: {result.shape} -> {output_path}")


if __name__ == "__main__":
    main()

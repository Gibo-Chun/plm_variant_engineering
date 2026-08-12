"""Extract only the incremental PLM embeddings required by 16k top2 tasks."""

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


PLM = Path(PLM_ROOT)
ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
OUT = BASE / "top2_16k"


def cache_complete(path, ids):
    if not path.exists():
        return False
    cache = np.load(path, allow_pickle=True)
    return cache["genotypes"].tolist() == ids


def merge(old_path, missing_path, variants, output_path):
    old = np.load(old_path, allow_pickle=True)
    missing = np.load(missing_path, allow_pickle=True)
    old_features = old["embeddings"]
    missing_features = missing["embeddings"]
    all_features = np.concatenate([old_features, missing_features])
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
    parser.add_argument("--model", choices=["saprot", "dplm2", "esmc600"], required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    variants = pd.read_csv(OUT / "unique_variants_16k.csv.gz")
    if args.model == "dplm2":
        variants = variants[variants.protein.eq("EYFP")].copy()
        old_path = BASE / "dplm2_650m_eyfp_embeddings.npz"
    elif args.model == "esmc600":
        variants = variants[variants.protein.eq("TEM1")].copy()
        old_path = BASE / "esmc_600m_tem1_embeddings.npz"
    else:
        old_path = BASE / "saprot_650m_embeddings.npz"
    output = OUT / f"{args.model}_embeddings.npz"
    ids = variants.variant_id.tolist()
    if cache_complete(output, ids):
        print(f"Complete cache already exists: {output}")
        return
    old = np.load(old_path, allow_pickle=True)
    old_ids = set(old["genotypes"].tolist())
    missing = variants[~variants.variant_id.isin(old_ids)].copy()
    missing_frame = missing.rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"})
    missing_path = OUT / f"{args.model}_missing_embeddings.npz"
    print(f"{args.model}: reuse {len(variants) - len(missing):,}; extract {len(missing):,}", flush=True)

    if len(missing) and not cache_complete(missing_path, missing.variant_id.tolist()):
        if args.model == "saprot":
            sys.path.insert(0, str(ROOT))
            sys.path.insert(0, str(ROOT / "scripts"))
            from saprot_temperature_benchmark import extract_embeddings
            extract_embeddings(missing_frame, ROOT / "weights/PLMs/SaProt_650M_AF2", missing_path, args.batch_size)
        elif args.model == "dplm2":
            sys.path.insert(0, str(PLM / "dplm"))
            sys.path.insert(0, str(PLM / "dplm/src"))
            from analysis.dplm2_temperature_benchmark import (
                DPLM2,
                extract_embeddings,
                get_struct_tokenizer,
                structure_token_string,
            )
            model = DPLM2.from_pretrained("airkingbd/dplm2_650m").eval().cuda().half()
            tokenizer = get_struct_tokenizer().eval().cuda()
            structure = structure_token_string(
                PLM / "dplm/results/temperature_benchmark/structures/eyfp_chain_a.pdb", tokenizer
            )
            extract_embeddings(missing_frame, model, structure, missing_path, args.batch_size)
        else:
            sys.path.insert(0, str(PLM / "esm"))
            from tools.esmc_temperature_benchmark import extract_embeddings
            extract_embeddings(missing_frame, "600m", missing_path, args.batch_size)
    if not len(missing):
        np.savez_compressed(
            missing_path,
            embeddings=np.empty((0, old["embeddings"].shape[1]), dtype=np.float32),
            genotypes=np.asarray([], dtype=str),
        )
    merge(old_path, missing_path, variants, output)


if __name__ == "__main__":
    main()

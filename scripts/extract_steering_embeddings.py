"""Extract incremental embeddings for saturation-scan or multipoint steering variants."""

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
OUT = BASE / "steering"


def cache_lookup(paths):
    lookup = {}
    feature_blocks = []
    offset = 0
    dimension = None
    for path in paths:
        if not path.exists():
            continue
        cache = np.load(path, allow_pickle=True)
        features = cache["embeddings"]
        dimension = features.shape[1]
        feature_blocks.append(features)
        for index, value in enumerate(cache["genotypes"].tolist()):
            lookup.setdefault(value, offset + index)
        offset += len(features)
    return np.concatenate(feature_blocks), lookup, dimension


def complete(path, ids):
    if not path.exists():
        return False
    cache = np.load(path, allow_pickle=True)
    return cache["genotypes"].tolist() == ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=[
        "single_scan", "multipoint", "metal_round2", "ni_round3", "calibrated",
        "single_condition_midtemp", "metal_noion_inactive_rescue", "metal_noion_inactive_rescue_fe",
        "missing_noion_prediction",
        "tem1_metal_full_scan_combinatorial_v5",
        "tem1_metal_full_scan_all_ion_v5", "tem1_metal_full_scan_response_v5",
        "tem1_metal_full_scan_inhibition_v5",
    ], required=True)
    parser.add_argument("--model", choices=["saprot", "dplm2_eyfp", "dplm2_tem1", "esmc600_tem1"], required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    variants = pd.read_csv(OUT / f"{args.stage}_unique_variants.csv.gz")
    protein = "EYFP" if args.model.endswith("eyfp") else "TEM1" if args.model.endswith("tem1") else None
    if protein:
        variants = variants[variants.protein.eq(protein)].copy()
    if args.stage in {"multipoint", "calibrated"} and args.model == "dplm2_tem1" and "need_dplm2_tem1" in variants:
        variants = variants[variants.need_dplm2_tem1 | variants.is_wt].copy()
    output = OUT / f"{args.stage}_{args.model}_embeddings.npz"
    ids = variants.variant_id.tolist()
    if complete(output, ids):
        print(f"Complete cache already exists: {output}")
        return

    candidate_cache = BASE / "candidates" / f"multimodel_candidates_{'esmc600' if args.model.startswith('esmc') else 'dplm2' if args.model.startswith('dplm2') else 'saprot'}_embeddings.npz"
    old_paths = {
        "saprot": [BASE / "top2_16k/saprot_embeddings.npz", candidate_cache],
        "dplm2_eyfp": [BASE / "top2_16k/dplm2_embeddings.npz", candidate_cache],
        "dplm2_tem1": [BASE / "dplm2_650m_tem1_embeddings.npz", candidate_cache],
        "esmc600_tem1": [BASE / "top2_16k/esmc600_embeddings.npz", candidate_cache],
    }[args.model]
    old_features, old_lookup, dimension = cache_lookup(old_paths)
    missing = variants[~variants.variant_id.isin(old_lookup)].copy()
    frame = missing.rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"})
    missing_path = OUT / f"{args.stage}_{args.model}_missing_embeddings.npz"
    print(f"{args.model}: reuse {len(variants) - len(missing):,}; extract {len(missing):,}", flush=True)

    if len(missing) and not complete(missing_path, missing.variant_id.tolist()):
        if args.model == "saprot":
            sys.path.insert(0, str(ROOT))
            sys.path.insert(0, str(ROOT / "scripts"))
            from saprot_temperature_benchmark import extract_embeddings
            extract_embeddings(frame, ROOT / "weights/PLMs/SaProt_650M_AF2", missing_path, args.batch_size)
        elif args.model.startswith("dplm2"):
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
            structure_file = "eyfp_chain_a.pdb" if args.model.endswith("eyfp") else "tem1_chain_a.pdb"
            structure = structure_token_string(
                PLM / f"dplm/results/temperature_benchmark/structures/{structure_file}", tokenizer
            )
            extract_embeddings(frame, model, structure, missing_path, args.batch_size)
        else:
            sys.path.insert(0, str(PLM / "esm"))
            from tools.esmc_temperature_benchmark import extract_embeddings
            extract_embeddings(frame, "600m", missing_path, args.batch_size)

    if len(missing):
        new = np.load(missing_path, allow_pickle=True)
        all_features = np.concatenate([old_features, new["embeddings"]])
        lookup = dict(old_lookup)
        start = len(old_features)
        lookup.update({value: start + index for index, value in enumerate(new["genotypes"].tolist())})
    else:
        all_features = old_features
        lookup = old_lookup
    result = all_features[[lookup[value] for value in ids]]
    if result.shape != (len(ids), dimension):
        raise RuntimeError(f"Unexpected embedding shape: {result.shape}, dimension={dimension}")
    np.savez_compressed(output, embeddings=result.astype(np.float32), genotypes=np.asarray(ids))
    print(f"Wrote {output}: {result.shape}")


if __name__ == "__main__":
    main()

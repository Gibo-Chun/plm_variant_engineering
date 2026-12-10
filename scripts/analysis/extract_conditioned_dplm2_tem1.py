"""Extract DPLM-2 embeddings for the TEM-1 temperature manifest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import (
    REPO_ROOT,
    SCRIPTS_ROOT,
    CONDITIONED_ROOT,
    DPLM_STRUCTURES_DIR,
)
sys.path.insert(0, str(SCRIPTS_ROOT))

import pandas as pd

from analysis.dplm2_temperature_benchmark import (
    DPLM2,
    extract_embeddings,
    get_struct_tokenizer,
    structure_token_string,
)


def main():
    variants = pd.read_csv(CONDITIONED_ROOT / "unique_variants.csv.gz")
    variants = variants[variants.protein.eq("TEM1")].rename(
        columns={"variant_id": "genotype", "saprot_sequence": "sequence"}
    )
    model = DPLM2.from_pretrained("airkingbd/dplm2_650m").eval().cuda().half()
    tokenizer = get_struct_tokenizer().eval().cuda()
    struct = structure_token_string(
        DPLM_STRUCTURES_DIR / "tem1_chain_a.pdb", tokenizer
    )
    result = extract_embeddings(
        variants, model, struct, CONDITIONED_ROOT / "dplm2_650m_tem1_embeddings.npz", 16
    )
    print(f"DPLM-2 TEM1 embeddings: {result.shape}")


if __name__ == "__main__":
    main()

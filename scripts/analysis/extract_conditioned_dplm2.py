"""Extract DPLM-2 embeddings for the conditioned EYFP manifest."""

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

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(PLM_ROOT)
sys.path.insert(0, str(ROOT / "dplm"))
sys.path.insert(0, str(ROOT / "dplm/src"))

from analysis.dplm2_temperature_benchmark import DPLM2, extract_embeddings, get_struct_tokenizer, structure_token_string


def main():
    base = OUTPUT_ROOT / "conditioned_training"
    variants = pd.read_csv(base / "unique_variants.csv.gz")
    variants = variants[variants.protein.eq("EYFP")].rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"})
    model = DPLM2.from_pretrained("airkingbd/dplm2_650m").eval().cuda().half()
    tokenizer = get_struct_tokenizer().eval().cuda()
    struct = structure_token_string(ROOT / "dplm/results/temperature_benchmark/structures/eyfp_chain_a.pdb", tokenizer)
    result = extract_embeddings(variants, model, struct, base / "dplm2_650m_eyfp_embeddings.npz", 16)
    print(f"DPLM-2 embeddings: {result.shape}")


if __name__ == "__main__":
    main()

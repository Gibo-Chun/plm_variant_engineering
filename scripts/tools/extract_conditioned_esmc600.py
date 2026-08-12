"""Extract ESMC-600M embeddings for the conditioned TEM1 manifest."""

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
sys.path.insert(0, str(SCRIPTS_ROOT))
from tools.esmc_temperature_benchmark import extract_embeddings


def main():
    base = OUTPUT_ROOT / "conditioned_training"
    variants = pd.read_csv(base / "unique_variants.csv.gz")
    variants = variants[variants.protein.eq("TEM1")].rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"})
    result = extract_embeddings(variants, "600m", base / "esmc_600m_tem1_embeddings.npz", 32)
    print(f"ESMC-600M embeddings: {result.shape}")


if __name__ == "__main__":
    main()

"""Extract ESMC-600M embeddings for the TEM-1 temperature manifest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import (
    SCRIPTS_ROOT,
    CONDITIONED_ROOT,
)
sys.path.insert(0, str(SCRIPTS_ROOT))

import pandas as pd

from tools.esmc_temperature_benchmark import extract_embeddings


def main():
    variants = pd.read_csv(CONDITIONED_ROOT / "unique_variants.csv.gz")
    variants = variants[variants.protein.eq("TEM1")].rename(
        columns={"variant_id": "genotype", "saprot_sequence": "sequence"}
    )
    result = extract_embeddings(
        variants, CONDITIONED_ROOT / "esmc_600m_tem1_embeddings.npz", 32
    )
    print(f"ESMC-600M embeddings: {result.shape}")


if __name__ == "__main__":
    main()

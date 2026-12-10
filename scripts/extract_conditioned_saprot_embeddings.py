"""Extract one shared SaProt-650M embedding cache for all temperature tasks."""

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

import pandas as pd

from saprot_temperature_benchmark import extract_embeddings


def main():
    variants = pd.read_csv(CONDITIONED_ROOT / "unique_variants.csv.gz")
    frame = variants.rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"})
    embeddings = extract_embeddings(
        frame,
        SAPROT_MODEL_DIR,
        CONDITIONED_ROOT / "saprot_650m_embeddings.npz",
        batch_size=32,
    )
    print(f"SaProt embeddings: {embeddings.shape}")


if __name__ == "__main__":
    main()

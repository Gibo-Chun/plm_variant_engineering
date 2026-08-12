"""Extract one shared SaProt embedding cache for all conditioned tasks."""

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

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from saprot_temperature_benchmark import extract_embeddings


def main():
    output = ROOT / "output/conditioned_training"
    variants = pd.read_csv(output / "unique_variants.csv.gz")
    frame = variants.rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"})
    embeddings = extract_embeddings(
        frame,
        ROOT / "weights/PLMs/SaProt_650M_AF2",
        output / "saprot_650m_embeddings.npz",
        batch_size=32,
    )
    print(f"SaProt embeddings: {embeddings.shape}")


if __name__ == "__main__":
    main()

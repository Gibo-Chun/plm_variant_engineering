#!/usr/bin/env python3
"""Build tiny TEM1 temperature mini PLM embedding caches.

This script is intended for the repository owner: it needs the local SaProt,
DPLM-2, and ESMC-600M checkpoints plus a GPU. It produces the seven-genotype
embedding caches that are committed with the mini fixture. The committed Ridge
heads are trained from the complete original training manifests by
``tools/build_full_tem1_temperature_heads.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from paths import (  # noqa: E402
    DPLM_STRUCTURES_DIR,
    ESMC600_SNAPSHOT,
    FOLDSEEK_BIN,
    SAPROT_MODEL_DIR,
)

from analysis.dplm2_temperature_benchmark import (  # noqa: E402
    DPLM2,
    extract_embeddings as extract_dplm2_embeddings,
    get_struct_tokenizer,
    structure_token_string,
)
from saprot_temperature_benchmark import (  # noqa: E402
    apply_mutations,
    extract_embeddings as extract_saprot_embeddings,
    get_struc_seq,
    infer_position_offset,
    parse_variant,
    read_fasta,
)
from tools.esmc_temperature_benchmark import (  # noqa: E402
    extract_embeddings as extract_esmc_embeddings,
)


MINI = ROOT / "data" / "mini_tem1_temperature"
MODEL_OUT = ROOT / "models" / "mini_tem1_temperature"
EMBEDDINGS = {
    "saprot_650m": MINI / "embeddings_saprot_650m.npz",
    "dplm2_650m": MINI / "embeddings_dplm2_650m.npz",
    "esmc_600m": MINI / "embeddings_esmc_600m.npz",
}


def build_variant_frame() -> pd.DataFrame:
    wildtype = read_fasta(MINI / "TEM1_WT.fasta")
    structure = get_struc_seq(
        str(FOLDSEEK_BIN),
        str(MINI / "tem1_wt_model.cif"),
        ["A"],
        plddt_mask=True,
    )["A"]
    if structure[0] != wildtype:
        raise ValueError("Mini TEM1 FASTA and CIF chain A do not match")
    source = pd.read_csv(MINI / "TEM1_temperature_mini.csv", low_memory=False)
    offset, matches = infer_position_offset(source, "tem1", wildtype)
    print(f"Mini TEM1 position offset: {offset:+d} ({matches} source matches)")
    rows = []
    for genotype in source.genotype.unique():
        mutations = parse_variant(genotype, "tem1")
        if mutations is not None:
            mutations = [
                (source_aa, position + offset, target_aa)
                for source_aa, position, target_aa in mutations
            ]
        sequence = apply_mutations(wildtype, structure[2], mutations)
        if sequence is None:
            raise ValueError(f"Cannot map mini genotype: {genotype}")
        rows.append(
            {
                "genotype": genotype,
                "sequence": sequence,
                "aa_sequence": "".join(token[0] for token in sequence.split()),
                "mutation_count": len(mutations),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    frame = build_variant_frame()

    print("Extracting SaProt-650M mini embeddings", flush=True)
    saprot = extract_saprot_embeddings(
        frame, SAPROT_MODEL_DIR, EMBEDDINGS["saprot_650m"], batch_size=8
    )

    print("Extracting DPLM-2-650M mini embeddings", flush=True)
    dplm_model = DPLM2.from_pretrained("airkingbd/dplm2_650m").eval().cuda().half()
    struct_tokenizer = get_struct_tokenizer().eval().cuda()
    structure = structure_token_string(
        DPLM_STRUCTURES_DIR / "tem1_chain_a.pdb", struct_tokenizer
    )
    dplm = extract_dplm2_embeddings(
        frame, dplm_model, structure, EMBEDDINGS["dplm2_650m"], batch_size=8
    )
    del dplm_model, struct_tokenizer
    torch.cuda.empty_cache()

    print("Extracting ESMC-600M mini embeddings", flush=True)
    esmc = extract_esmc_embeddings(
        frame, "600m", EMBEDDINGS["esmc_600m"], batch_size=8
    )
    print(f"Wrote mini PLM embedding caches under {MINI}")


if __name__ == "__main__":
    main()

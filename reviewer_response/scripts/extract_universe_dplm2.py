#!/usr/bin/env python3
"""Extract DPLM-2-650M embeddings for universe genotypes missing from the
original dplm2_650m_tem1_embeddings.npz cache, replicating the original
extraction pipeline exactly (same WT struct-token string, same pooling).

Includes a validation step: a handful of variant_ids that ARE in the cache
are re-extracted and compared numerically against the cached values.
"""

from __future__ import annotations

import os

import hashlib
import os as _os
_os.environ.setdefault("HF_HUB_OFFLINE", "1")
_os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REVIEW_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = REVIEW_ROOT.parent
SCRIPTS_DIR = CODE_ROOT / "scripts"
DATA_DIR = Path(os.environ.get("PLM_TEM1_RAW_DIR", REVIEW_ROOT / "data" / "raw_temperature_TEM1"))
OUT_DIR = REVIEW_ROOT / "results" / "embeddings"
LONG_CSV = Path(os.environ.get("PLM_TEM1_LONG_CSV", Path(os.environ.get("PLM_CONDITIONED_ROOT", REVIEW_ROOT / "data" / "conditioned_training")) / "TEM1_temperature_kinetics_long.csv"))
DPLM_STRUCT_PDB = Path(os.environ.get("PLM_DPLM_STRUCTURES_DIR", CODE_ROOT / "data" / "dplm_structures")) / "tem1_chain_a.pdb"

# Prime the scripts package so the code-root paths.py shim resolves cleanly,
# then make both the scripts dir and repo root importable.
sys.path.insert(0, str(CODE_ROOT))
import scripts.paths  # noqa: F401  (breaks the shim <-> scripts/__init__ cycle)
sys.path.insert(0, str(SCRIPTS_DIR))


def variant_id(seq: str) -> str:
    return hashlib.sha256(("TEM1|" + seq).encode()).hexdigest()[:20]


def load_dplm2_module():
    path = SCRIPTS_DIR / "analysis" / "dplm2_temperature_benchmark.py"
    spec = importlib.util.spec_from_file_location("dplm2_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_frames():
    sys.path.insert(0, str(CODE_ROOT))
    import review_common as rc

    wt = rc.read_wt()
    long = pd.read_csv(LONG_CSV, low_memory=False)
    genos = sorted(long.genotype.astype(str).unique())
    from utils.foldseek_util import get_struc_seq

    structure = get_struc_seq(os.environ.get("PLM_FOLDSEEK_BIN", "foldseek"), str(DATA_DIR / "tem1_wt_model.cif"), ["A"], plddt_mask=True)["A"]
    structure_sequence, _, combined_sequence = structure
    if structure_sequence != wt:
        raise ValueError("CIF chain A does not match FASTA")
    tokens = [combined_sequence[i : i + 2] for i in range(0, len(combined_sequence), 2)]
    rows = []
    for g in genos:
        muts = rc.parse_genotype(g)
        if muts is None:
            continue
        tok = list(tokens)
        ok = True
        for src, pos, dst in muts:
            if not 1 <= pos <= len(wt) or wt[pos - 1] != src:
                ok = False
                break
            tok[pos - 1] = dst + tok[pos - 1][1]
        if not ok:
            continue
        aa = "".join(t[0] for t in tok)
        rows.append({"genotype_str": g, "variant_id": variant_id(aa), "saprot_sequence": " ".join(tok)})
    return pd.DataFrame(rows), rc


def main() -> None:
    frame, rc = build_frames()
    out = OUT_DIR / "embeddings_dplm2_650m_universe_missing.npz"

    cached_ids, cached_emb = rc.load_embeddings("dplm2_8k")
    cached_index = {g: i for i, g in enumerate(cached_ids)}
    have = frame.variant_id.isin(cached_index)
    print(f"universe genotypes: {len(frame):,}; in cache: {int(have.sum()):,}; missing: {int((~have).sum()):,}", flush=True)

    module = load_dplm2_module()
    import torch

    torch.set_grad_enabled(False)
    model = module.DPLM2.from_pretrained("airkingbd/dplm2_650m").eval().cuda().half()
    struct_tokenizer = module.get_struct_tokenizer().eval().cuda()
    structure = module.structure_token_string(str(DPLM_STRUCT_PDB), struct_tokenizer)

    # ---- validation: re-extract 16 cached variant_ids and compare ----
    probe = frame[have].head(16).copy()
    probe_emb = module.extract_embeddings(
        probe.rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"}), model, structure,
        OUT_DIR / "_dplm2_probe.npz", batch_size=16,
    )
    cached_probe = cached_emb[[cached_index[v] for v in probe.variant_id]]
    diff = np.abs(probe_emb - cached_probe).max()
    rel = diff / max(1e-6, float(np.abs(cached_probe).max()))
    print(f"validation vs cache: max abs diff {diff:.5f} (relative {rel:.2e})")
    if rel > 0.02:
        raise SystemExit("DPLM-2 re-extraction does not match the cached pipeline; aborting")
    (OUT_DIR / "_dplm2_probe.npz").unlink()

    missing = frame[~have].copy()
    print(f"extracting {len(missing):,} missing DPLM-2 embeddings")
    module.extract_embeddings(
        missing.rename(columns={"variant_id": "genotype", "saprot_sequence": "sequence"}), model, structure,
        out, batch_size=16,
    )
    data = np.load(out, allow_pickle=True)
    print(f"wrote {out} ({len(data['genotypes']):,} entries)")


if __name__ == "__main__":
    main()

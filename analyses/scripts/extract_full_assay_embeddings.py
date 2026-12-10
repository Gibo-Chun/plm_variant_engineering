#!/usr/bin/env python3
"""Extract SaProt-650M / ESMC-600M embeddings for universe genotypes missing
from the original caches.

The full TEM-1 temperature universe contains 75,734 unique genotypes (the
long-format kinetics table).  70,605 of them are already covered by the
original variant_id-keyed caches; this script extracts the remaining 5,129 so
that every variant in the raw data can be scored by the paper's ridge heads.
Output is keyed by variant_id = sha256("TEM1|" + aa_sequence)[:20].
"""

from __future__ import annotations

import os

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as rc
from extract_design_variant_embeddings import _esmc600_snapshot  # noqa: E402

SAPROT_MODEL_DIR = Path(os.environ.get("PLM_SAPROT_MODEL_DIR", CODE_ROOT / "models" / "SaProt_650M_AF2"))
FOLDSEEK_BIN = os.environ.get("PLM_FOLDSEEK_BIN", "foldseek")
LONG_CSV = rc.LONG_CSV
OUT_DIR = rc.ANALYSIS_ROOT / "results" / "embeddings"


def variant_id(seq: str) -> str:
    return hashlib.sha256(("TEM1|" + seq).encode()).hexdigest()[:20]


def main() -> None:
    from utils.foldseek_util import get_struc_seq

    wt = rc.read_wt()
    structure = get_struc_seq(FOLDSEEK_BIN, str(rc.WT_CIF), ["A"], plddt_mask=True)["A"]
    structure_sequence, _, combined_sequence = structure
    if structure_sequence != wt:
        raise ValueError("CIF chain A does not match FASTA")

    long = pd.read_csv(LONG_CSV, low_memory=False)
    genos = sorted(long.genotype.astype(str).unique())
    seqs, vids, tokens_all = [], [], []
    tokens = [combined_sequence[i : i + 2] for i in range(0, len(combined_sequence), 2)]
    for g in genos:
        muts = rc.parse_genotype(g)
        if muts is None:
            continue
        aa = list(wt)
        tok = list(tokens)
        ok = True
        for src, pos, dst in muts:
            if not 1 <= pos <= len(wt) or wt[pos - 1] != src:
                ok = False
                break
            aa[pos - 1] = dst
            tok[pos - 1] = dst + tok[pos - 1][1]
        if not ok:
            continue
        seqs.append("".join(aa))
        vids.append(variant_id("".join(aa)))
        tokens_all.append(" ".join(tok))
    lookup = dict(zip(vids, genos))

    # determine which are missing per model
    _, _ = rc.load_embeddings("saprot_16k")  # warm cache
    for model, cache_name in (("saprot_650m", "saprot_16k"), ("esmc_600m", "esmc_16k")):
        cached_ids, _ = rc.load_embeddings(cache_name)
        cached = set(cached_ids)
        missing_vids = [v for v in vids if v not in cached]
        out = OUT_DIR / f"embeddings_{model}_universe_missing.npz"
        if out.exists():
            data = np.load(out, allow_pickle=True)
            done = set(data["genotypes"].tolist())
            missing_vids = [v for v in missing_vids if v not in done]
            if not missing_vids:
                print(f"{model}: nothing to add")
                continue
        print(f"{model}: extracting {len(missing_vids):,} missing sequences")
        import torch
        from transformers import AutoModel, AutoTokenizer, EsmModel, EsmTokenizer

        torch.set_grad_enabled(False)
        if model == "saprot_650m":
            tokenizer = EsmTokenizer.from_pretrained(str(SAPROT_MODEL_DIR))
            net = EsmModel.from_pretrained(str(SAPROT_MODEL_DIR)).eval().cuda().half()
            token_lookup = dict(zip(vids, tokens_all))
            batch_seqs = [token_lookup[v] for v in missing_vids]
            dtype = torch.float16
        else:
            snapshot = _esmc600_snapshot()
            tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
            net = AutoModel.from_pretrained(
                str(snapshot), local_files_only=True, dtype=torch.bfloat16
            ).eval().cuda()
            seq_lookup = dict(zip(vids, seqs))
            batch_seqs = [seq_lookup[v] for v in missing_vids]
            dtype = torch.bfloat16

        chunks = []
        bs = 48
        for start in range(0, len(batch_seqs), bs):
            batch = tokenizer(batch_seqs[start : start + bs], return_tensors="pt", padding=True)
            batch = {k: v.cuda() for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=dtype):
                hidden = net(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].bool()
            lengths = mask.sum(dim=1)
            mask[:, 0] = False
            mask[torch.arange(mask.size(0), device=mask.device), lengths - 1] = False
            pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
            chunks.append(pooled.cpu().numpy().astype(np.float32))
            if ((start // bs) % 20 == 0 and start == 0) or start + bs >= len(batch_seqs):
                print(f"  {model}: {min(start+bs, len(batch_seqs)):,}/{len(batch_seqs):,}", flush=True)
        emb = np.concatenate(chunks)
        if out.exists():
            old = np.load(out, allow_pickle=True)
            emb = np.concatenate([old["embeddings"], emb])
            vids_out = old["genotypes"].tolist() + missing_vids
        else:
            vids_out = missing_vids
        np.savez_compressed(out, embeddings=emb, genotypes=np.array(vids_out))
        print(f"{model}: wrote {out} ({len(vids_out):,} entries)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extract SaProt-650M and ESMC-600M embeddings for reviewer-response sequences.

Sequences extracted (all on the TEM-1 wild-type background, genotype strings
in the standard X_123_Y comma format):

  * wild type
  * the 12 experimentally validated variants (paper Fig. 7)
  * every single substitution at the 16 unique positions used by the
    validated variants (304 unique single substitutions)
  * every double mutant at position pairs that co-occur within a validated
    variant (11,191 sequences across 31 position pairs)

Outputs one npz per model under review_response/embeddings/ keyed by genotype
("wild-type" for the wild type), so downstream scripts can join them with the
cached dataset embeddings.
"""

from __future__ import annotations

import os

import argparse
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
from utils.foldseek_util import get_struc_seq  # noqa: E402

import review_common as rc  # noqa: E402

SAPROT_MODEL_DIR = Path(os.environ.get("PLM_SAPROT_MODEL_DIR", CODE_ROOT / "models" / "SaProt_650M_AF2"))
FOLDSEEK_BIN = Path(os.environ.get("PLM_FOLDSEEK_BIN", "foldseek"))


def _esmc600_snapshot() -> Path:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    repo = hub / "models--Biohub--ESMC-600M" / "snapshots"
    for snapshot in sorted(p for p in repo.glob("*") if p.is_dir()):
        if (snapshot / "model.safetensors").exists() or (snapshot / "pytorch_model.bin").exists():
            return snapshot
    raise FileNotFoundError(f"ESMC-600M snapshot with weights not found under {repo}")

VALIDATED_42C = [
    "S_122_D,L_199_A,T_261_L",
    "F_58_Y,L_199_S,Q_274_T",
    "I_45_V,L_199_E,T_261_L",
    "V_29_K,A_148_F,L_199_V",
    "M_180_S,T_193_M",
    "V_29_A,F_58_Y,T_261_L",
]
VALIDATED_ROBUST = [
    "M_180_S,A_182_M,T_186_D",
    "A_84_F,R_118_Q,Q_274_A",
    "M_180_S,R_238_K,Q_274_A",
    "A_84_F,A_148_E,M_180_S",
    "R_118_Q,T_138_E,M_180_S",
    "A_84_F,M_180_S,T_186_D",
]
VALIDATED = VALIDATED_42C + VALIDATED_ROBUST
OUT_DIR = rc.REVIEW_ROOT / "review_response" / "embeddings"


def genotype_pairs(genotype: str) -> list[tuple[int, int]]:
    positions = sorted(rc.genotype_positions(genotype))
    return [
        (positions[i], positions[j])
        for i in range(len(positions))
        for j in range(i + 1, len(positions))
    ]


def build_sequences():
    wt = rc.read_wt()
    structure = get_struc_seq(str(FOLDSEEK_BIN), str(rc.WT_CIF), ["A"], plddt_mask=True)["A"]
    structure_sequence, _, combined_sequence = structure
    if structure_sequence != wt:
        raise ValueError("CIF chain A sequence does not match the FASTA")

    genotypes = ["wild-type"] + VALIDATED
    for g in VALIDATED:
        for p1, p2 in genotype_pairs(g):
            for aa1 in rc.AA:
                if aa1 == wt[p1 - 1]:
                    continue
                for aa2 in rc.AA:
                    if aa2 == wt[p2 - 1]:
                        continue
                    genotypes.append(f"{wt[p1-1]}_{p1}_{aa1},{wt[p2-1]}_{p2}_{aa2}")
    for p in sorted({p for g in VALIDATED for p in rc.genotype_positions(g)}):
        for aa in rc.AA:
            if aa == wt[p - 1]:
                continue
            genotypes.append(f"{wt[p-1]}_{p}_{aa}")
    # deduplicate, keep order
    seen = set()
    unique = []
    for g in genotypes:
        if g not in seen:
            seen.add(g)
            unique.append(g)
    return wt, combined_sequence, unique


def extract(model: str, genotypes: list[str], aa_seqs: list[str], saprot_token_seqs: list[str]) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer, EsmModel, EsmTokenizer

    torch.set_grad_enabled(False)
    if model == "saprot_650m":
        tokenizer = EsmTokenizer.from_pretrained(str(SAPROT_MODEL_DIR))
        net = EsmModel.from_pretrained(str(SAPROT_MODEL_DIR)).eval().cuda().half()
        sequences = saprot_token_seqs
        dtype = torch.float16
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            str(_esmc600_snapshot()), local_files_only=True
        )
        net = AutoModel.from_pretrained(
            str(_esmc600_snapshot()), local_files_only=True, dtype=torch.bfloat16
        ).eval().cuda()
        sequences = aa_seqs
        dtype = torch.bfloat16

    batch_size = 48
    chunks = []
    for start in range(0, len(sequences), batch_size):
        batch = tokenizer(
            sequences[start : start + batch_size], return_tensors="pt", padding=True
        )
        batch = {k: v.cuda() for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=dtype):
            hidden = net(**batch).last_hidden_state.float()
        mask = batch["attention_mask"].bool()
        lengths = mask.sum(dim=1)
        mask[:, 0] = False
        mask[torch.arange(mask.size(0), device=mask.device), lengths - 1] = False
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        chunks.append(pooled.cpu().numpy().astype(np.float32))
        done = min(start + batch_size, len(sequences))
        if (done // batch_size) % 20 == 0 or done == len(sequences):
            print(f"{model}: {done:,}/{len(sequences):,}", flush=True)
    return np.concatenate(chunks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=["saprot_650m", "esmc_600m"])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wt, combined, genotypes = build_sequences()
    print(f"{len(genotypes):,} unique genotypes to embed", flush=True)

    aa_seqs = [wt if g == "wild-type" else rc.apply_mutations(wt, g) for g in genotypes]
    saprot_token_seqs = []
    tokens = [combined[i : i + 2] for i in range(0, len(combined), 2)]
    for g in genotypes:
        toks = list(tokens)
        if g != "wild-type":
            for src, pos, dst in rc.parse_genotype(g):
                if wt[pos - 1] != src:
                    raise ValueError(f"{g} mismatches WT at {pos}")
                toks[pos - 1] = dst + toks[pos - 1][1]
        saprot_token_seqs.append(" ".join(toks))

    for model in args.models:
        cache = OUT_DIR / f"embeddings_{model}.npz"
        if cache.exists():
            data = np.load(cache, allow_pickle=True)
            if data["genotypes"].tolist() == genotypes:
                print(f"{model}: cache current, skipping")
                continue
        emb = extract(model, genotypes, aa_seqs, saprot_token_seqs)
        np.savez_compressed(cache, embeddings=emb, genotypes=np.array(genotypes))
        print(f"{model}: wrote {cache}", flush=True)


if __name__ == "__main__":
    main()

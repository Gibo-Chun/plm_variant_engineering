"""Shared utilities for the TEM1 temperature reviewer-response analyses.

Loads the conditioned-training manifests (the paper's exact deterministic
splits), the frozen-PLM embedding caches, and provides genotype parsing,
amino-acid property features, structural annotations (RSA / pLDDT) and
regression metrics shared by every response script.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------- paths
def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from a repo-level .env without overriding the shell."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


# Root of this reviewer-response package (``<repo>/reviewer_response``).
REVIEW_ROOT = Path(os.environ.get("REVIEW_ROOT", Path(__file__).resolve().parents[1]))
CODE_ROOT = REVIEW_ROOT  # legacy alias kept for scripts that expect a "code root"
_load_dotenv(REVIEW_ROOT.parent / ".env")

# Conditioned-training artefacts: the deterministic 8k/16k manifests and the
# frozen-PLM embedding caches used by every response analysis.
CONDITIONED = Path(
    os.environ.get("PLM_CONDITIONED_ROOT", REVIEW_ROOT / "data" / "conditioned_training")
)
MANIFEST_8K = CONDITIONED / "conditioned_training_manifest.csv.gz"
MANIFEST_16K = CONDITIONED / "top2_16k" / "conditioned_training_manifest_16k.csv.gz"

EMB_8K_SAPROT = CONDITIONED / "saprot_650m_embeddings.npz"
EMB_8K_ESMC = CONDITIONED / "esmc_600m_tem1_embeddings.npz"
EMB_8K_DPLM2 = CONDITIONED / "dplm2_650m_tem1_embeddings.npz"
EMB_16K_SAPROT = CONDITIONED / "top2_16k" / "saprot_embeddings.npz"
EMB_16K_ESMC = CONDITIONED / "top2_16k" / "esmc600_embeddings.npz"

# Raw temperature-resolved assay table and the TEM-1 wild-type sequence/structure.
DATA_DIR = Path(
    os.environ.get("PLM_TEM1_RAW_DIR", REVIEW_ROOT / "data" / "raw_temperature_TEM1")
)
LONG_CSV = Path(
    os.environ.get("PLM_TEM1_LONG_CSV", CONDITIONED / "TEM1_temperature_kinetics_long.csv")
)
RAW_CSV = DATA_DIR / os.environ.get("PLM_TEM1_RAW_CSV", "KV_g_filtered_30_delete2p_forAI.csv")
WT_FASTA = DATA_DIR / "TEM1_WT.fasta"
WT_CIF = DATA_DIR / "tem1_wt_model.cif"

# Committed aggregate results (tables and figure PDFs).
TABLES = REVIEW_ROOT / "results" / "tables"
FIGURES = REVIEW_ROOT / "results" / "figures"

TEM1_TEMPERATURE_TASKS = [
    f"TEM1_temp_{t}_{k}"
    for t in (20, 25, 30, 35, 40, 42)
    for k in ("log10Km_median", "log10Vmax_median", "log10Cata")
]
MODEL_DISPLAY = {
    "saprot_650m": "SaProt-650M",
    "esmc_600m": "ESMC-600M",
    "dplm2_650m": "DPLM-2-650M",
}

_MUT_RE = re.compile(r"^([A-Z])_(\d+)_([A-Z])$")
AA = "ACDEFGHIKLMNPQRSTVWY"
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def read_wt() -> str:
    return "".join(
        line.strip()
        for line in WT_FASTA.read_text().splitlines()
        if not line.startswith(">")
    )


def parse_genotype(genotype) -> list[tuple[str, int, str]] | None:
    """Parse ``X_123_Y,X_124_Z`` into [(wt, pos, mut), ...]; None for non-substitution rows."""
    if not isinstance(genotype, str) or genotype.strip() in ("", "wild-type", "nan"):
        return []
    out = []
    for item in genotype.split(","):
        match = _MUT_RE.fullmatch(item.strip())
        if match is None or match.group(1) not in AA or match.group(3) not in AA:
            return None
        out.append((match.group(1), int(match.group(2)), match.group(3)))
    return out


def genotype_positions(genotype) -> set[int]:
    muts = parse_genotype(genotype)
    if muts is None:
        return set()
    return {p for _, p, _ in muts}


def genotype_substitutions(genotype) -> set[tuple[str, int, str]]:
    muts = parse_genotype(genotype)
    if muts is None:
        return set()
    return set(muts)


def apply_mutations(wt: str, genotype: str, offset: int = 0) -> str | None:
    muts = parse_genotype(genotype)
    if muts is None:
        return None
    seq = list(wt)
    for src, pos, dst in muts:
        idx = pos + offset - 1
        if not 0 <= idx < len(wt) or wt[idx] != src:
            return None
        seq[idx] = dst
    return "".join(seq)


# ---------------------------------------------------------------- properties
KD_HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
RESIDUE_MW = {  # residue mass inside a peptide (Da)
    "A": 71.08, "R": 156.19, "N": 114.10, "D": 115.09, "C": 103.14, "Q": 128.13,
    "E": 129.12, "G": 57.05, "H": 137.14, "I": 113.16, "L": 113.16, "K": 128.17,
    "M": 131.19, "F": 147.18, "P": 97.12, "S": 87.08, "T": 101.11, "W": 186.21,
    "Y": 163.18, "V": 99.13,
}
CHARGE7 = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}
MAX_ASA = {  # Sander & Rost maximum observed residue ASA (A^2)
    "A": 106, "R": 248, "N": 143, "D": 126, "C": 135, "Q": 144, "E": 153,
    "G": 84, "H": 184, "I": 169, "L": 164, "K": 205, "M": 188, "F": 197,
    "P": 136, "S": 130, "T": 142, "W": 227, "Y": 222, "V": 157,
}


@lru_cache(maxsize=1)
def blosum62() -> dict[tuple[str, str], int]:
    from Bio.Align import substitution_matrices

    mat = substitution_matrices.load("BLOSUM62")
    return {(a, b): int(mat[a, b]) for a in AA for b in AA}


@lru_cache(maxsize=1)
def structure_annotations() -> pd.DataFrame:
    """Per-position pLDDT (AlphaFold B-factor column) and RSA (Shrake-Rupley SASA
    normalised by the Sander & Rost maximum residue ASA)."""
    cache = TABLES / "tem1_structure_annotations.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return pd.read_csv(cache)
    from Bio.PDB import MMCIFParser
    from Bio.PDB.SASA import ShrakeRupley

    structure = MMCIFParser(QUIET=True).get_structure("tem1", str(WT_CIF))
    chain = next(structure.get_chains())
    residues = [r for r in chain if r.id[0] == " "]
    ShrakeRupley().compute(structure, level="A")
    wt = read_wt()
    rows = []
    for i, res in enumerate(residues, start=1):
        one = THREE_TO_ONE.get(res.resname, "X")
        asa = float(sum(a.sasa for a in res))
        plddt = float(np.mean([a.bfactor for a in res]))
        rows.append(
            {
                "position": i,
                "wt_aa": one,
                "fasta_aa": wt[i - 1] if i - 1 < len(wt) else "",
                "plddt": plddt,
                "asa": asa,
                "rsa": min(1.0, asa / MAX_ASA.get(one, 120)),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(cache, index=False)
    return frame


# ---------------------------------------------------------------- data loading
def load_manifest(which: str = "8k", tem1_temperature: bool = True) -> pd.DataFrame:
    path = MANIFEST_8K if which == "8k" else MANIFEST_16K
    frame = pd.read_csv(path, low_memory=False)
    if tem1_temperature:
        frame = frame[
            frame.protein.eq("TEM1") & frame.condition_type.eq("temperature_C")
        ].reset_index(drop=True)
    return frame


def load_task(manifest: pd.DataFrame, task: str) -> pd.DataFrame:
    return manifest[manifest.task.eq(task)].reset_index(drop=True)


@lru_cache(maxsize=None)
def load_embeddings(which: str) -> tuple[list[str], np.ndarray]:
    paths = {
        "saprot_8k": EMB_8K_SAPROT,
        "esmc_8k": EMB_8K_ESMC,
        "dplm2_8k": EMB_8K_DPLM2,
        "saprot_16k": EMB_16K_SAPROT,
        "esmc_16k": EMB_16K_ESMC,
    }
    data = np.load(paths[which], allow_pickle=True)
    return data["genotypes"].tolist(), data["embeddings"]


def embeddings_for_variant_ids(which: str, variant_ids: list[str]) -> np.ndarray:
    genotypes, features = load_embeddings(which)
    index = {g: i for i, g in enumerate(genotypes)}
    missing = [v for v in variant_ids if v not in index]
    if missing:
        raise KeyError(
            f"{which}: {len(missing)} variant_ids missing from cache, e.g. {missing[:3]}"
        )
    return features[[index[v] for v in variant_ids]]


# ---------------------------------------------------------------- metrics
def metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    if n < 2 or np.unique(y_true).size < 2 or np.unique(y_pred).size < 2:
        return {"n": n, "spearman": np.nan, "r2": np.nan, "rmse": np.nan, "mae": np.nan}
    return {
        "n": n,
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


# ---------------------------------------------------------------- feature builders
def substitution_property_deltas(genotypes: list[str]) -> np.ndarray:
    """Per-variant aggregate property deltas (no position identity), 15 columns:
    n_muts, mean_blosum, min_blosum, mean_dhydropathy, max_abs_dhydropathy,
    mean_dcharge, mean_dmw, mean_plddt, min_plddt, mean_rsa, min_rsa,
    n_to_gly_pro, n_to_charged, n_from_charged, n_to_hydrophobic.
    """
    ann = structure_annotations().set_index("position")
    bl = blosum62()
    rows = np.zeros((len(genotypes), 15), dtype=np.float32)
    for i, g in enumerate(genotypes):
        muts = parse_genotype(g) or []
        if not muts:
            continue
        blosum, dhydro, dcharge, dmw, plddt, rsa = [], [], [], [], [], []
        n_gly_pro = n_to_ch = n_from_ch = n_hydro = 0
        for src, pos, dst in muts:
            blosum.append(bl.get((src, dst), -4))
            dhydro.append(KD_HYDROPATHY[dst] - KD_HYDROPATHY[src])
            dcharge.append(CHARGE7.get(dst, 0.0) - CHARGE7.get(src, 0.0))
            dmw.append(RESIDUE_MW[dst] - RESIDUE_MW[src])
            if pos in ann.index:
                plddt.append(float(ann.at[pos, "plddt"]))
                rsa.append(float(ann.at[pos, "rsa"]))
            if dst in "GP":
                n_gly_pro += 1
            if CHARGE7.get(dst, 0.0) != 0.0:
                n_to_ch += 1
            if CHARGE7.get(src, 0.0) != 0.0:
                n_from_ch += 1
            if KD_HYDROPATHY[dst] >= 1.8:
                n_hydro += 1
        rows[i] = [
            len(muts), np.mean(blosum), np.min(blosum), np.mean(dhydro),
            np.max(np.abs(dhydro)), np.mean(dcharge), np.mean(dmw),
            np.mean(plddt) if plddt else 0.0, np.min(plddt) if plddt else 0.0,
            np.mean(rsa) if rsa else 0.0, np.min(rsa) if rsa else 0.0,
            n_gly_pro, n_to_ch, n_from_ch, n_hydro,
        ]
    return rows


def substitution_onehot(train_genotypes: list[str], all_genotypes: list[str]):
    """Binary substitution-identity features (no PLM information).

    Columns are 'S_P_A' strings observed in training.  Variants carrying
    unseen substitutions simply have zeros there.
    """
    columns = sorted(
        {f"{s}_{p}_{a}" for g in train_genotypes for s, p, a in (parse_genotype(g) or [])}
    )
    col_index = {c: j for j, c in enumerate(columns)}
    X = np.zeros((len(all_genotypes), len(columns)), dtype=np.float32)
    for i, g in enumerate(all_genotypes):
        for s, p, a in parse_genotype(g) or []:
            j = col_index.get(f"{s}_{p}_{a}")
            if j is not None:
                X[i, j] = 1.0
    return X, columns


def residue_property_features(
    train_genotypes: list[str], all_genotypes: list[str], min_diversity: int = 2
):
    """Residue-wise physicochemical baseline (Review 3-1).

    For every training position with >= min_diversity distinct substitutions,
    features are one-hot(position) x property deltas (dhydropathy, dcharge,
    dmw) of the amino acid found there.
    """
    diversity: dict[int, set[tuple[str, str]]] = {}
    for g in train_genotypes:
        for s, p, a in parse_genotype(g) or []:
            diversity.setdefault(p, set()).add((s, a))
    columns = sorted(p for p, subs in diversity.items() if len(subs) >= min_diversity)
    col_index = {p: j for j, p in enumerate(columns)}
    X = np.zeros((len(all_genotypes), len(columns) * 3), dtype=np.float32)
    for i, g in enumerate(all_genotypes):
        for s, p, a in parse_genotype(g) or []:
            j = col_index.get(p)
            if j is None:
                continue
            X[i, j * 3 + 0] = KD_HYDROPATHY[a] - KD_HYDROPATHY[s]
            X[i, j * 3 + 1] = CHARGE7.get(a, 0.0) - CHARGE7.get(s, 0.0)
            X[i, j * 3 + 2] = RESIDUE_MW[a] - RESIDUE_MW[s]
    return X, [f"pos{p}_{k}" for p in columns for k in ("dhydr", "dchg", "dmw")]


# ---------------------------------------------------------------- hamming
def hamming_to_closest(eval_genotypes: list[str], train_genotypes: list[str]) -> np.ndarray:
    """Position-level Hamming distance to the closest training variant.

    Two full-length sequences differ at a position when the amino acids there
    differ (unmutated counts as WT).  Returns integer distances, one per eval
    genotype.  Memory-safe: accumulates a (n_eval, n_train) distance matrix
    one position at a time.
    """
    all_positions = sorted(
        {p for g in eval_genotypes + train_genotypes for p in genotype_positions(g)}
    )
    pos_index = {p: j for j, p in enumerate(all_positions)}

    def encode(genotypes: list[str]) -> np.ndarray:
        codes = np.zeros((len(genotypes), len(all_positions)), dtype=np.int16)
        for i, g in enumerate(genotypes):
            for src, p, dst in parse_genotype(g) or []:
                codes[i, pos_index[p]] = AA.index(dst) + 1
        return codes

    E = encode(eval_genotypes)
    T = encode(train_genotypes)
    n_eval, n_train = len(eval_genotypes), len(train_genotypes)
    dist = np.zeros((n_eval, n_train), dtype=np.int16)
    for j in range(len(all_positions)):
        dist += E[:, j][:, None] != T[:, j][None, :]
    return dist.min(axis=1)

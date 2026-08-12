"""Validation helpers for fixed-length protein substitution candidates."""
from __future__ import annotations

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


import re

import pandas as pd


STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"
SUBSTITUTION_RE = re.compile(
    rf"([{STANDARD_AAS}])_?(\d+)_?([{STANDARD_AAS}])"
)


def is_standard_substitution_variant(value) -> bool:
    """Return whether every component is a standard amino-acid substitution."""
    text = str(value).strip()
    parts = text.split(",")
    return bool(text) and all(SUBSTITUTION_RE.fullmatch(part.strip()) for part in parts)


def invalid_mutation_reason(value) -> str:
    text = str(value).strip()
    if "*" in text:
        return "stop_codon_or_stop_loss"
    if re.search(r"(?:del|ins|dup|fs)|[-+]", text, flags=re.IGNORECASE):
        return "indel_or_frameshift"
    return "non_standard_or_malformed_substitution"


def filter_standard_substitution_rows(frame, column, source):
    """Filter invalid candidates and return a compact per-variant audit table."""
    valid = frame[column].map(is_standard_substitution_variant)
    removed = frame.loc[~valid, [column]].copy()
    if removed.empty:
        audit = pd.DataFrame(columns=["source", "raw_variant", "filter_reason", "occurrence_rows"])
    else:
        removed["filter_reason"] = removed[column].map(invalid_mutation_reason)
        audit = (
            removed.groupby([column, "filter_reason"], dropna=False)
            .size()
            .rename("occurrence_rows")
            .reset_index()
            .rename(columns={column: "raw_variant"})
        )
        audit.insert(0, "source", source)
    return frame.loc[valid].copy(), audit


def assert_standard_substitution_rows(frame, column, context):
    invalid = frame.loc[~frame[column].map(is_standard_substitution_variant), column]
    if not invalid.empty:
        examples = ", ".join(map(str, invalid.drop_duplicates().head(5)))
        raise ValueError(f"{context}: found {len(invalid)} invalid mutation rows ({examples})")

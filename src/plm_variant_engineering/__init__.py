"""Unified protein PLM variant engineering package."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for _path in (REPO_ROOT, SCRIPTS_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts.paths import (  # noqa: E402
    CONDITIONED_ROOT,
    DATA_ROOT,
    DPLM_STRUCTURES_DIR,
    DPLM2_MODEL_NAME,
    ESMC600_SNAPSHOT,
    FOLDSEEK_BIN,
    HF_HUB_ROOT,
    MODEL_ROOT,
    OUTPUT_ROOT,
    REPO_ROOT,
    SAPROT_MODEL_DIR,
    SCRIPTS_ROOT,
    STRUCT_TOKENIZER_NAME,
    TEM1_LONG_CSV,
    TEM1_RAW_CSV,
    TEM1_TEMPERATURE_DIR,
)

__all__ = [
    "CONDITIONED_ROOT",
    "DATA_ROOT",
    "DPLM_STRUCTURES_DIR",
    "DPLM2_MODEL_NAME",
    "ESMC600_SNAPSHOT",
    "FOLDSEEK_BIN",
    "HF_HUB_ROOT",
    "MODEL_ROOT",
    "OUTPUT_ROOT",
    "REPO_ROOT",
    "SAPROT_MODEL_DIR",
    "SCRIPTS_ROOT",
    "STRUCT_TOKENIZER_NAME",
    "TEM1_LONG_CSV",
    "TEM1_RAW_CSV",
    "TEM1_TEMPERATURE_DIR",
]

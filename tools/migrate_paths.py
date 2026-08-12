#!/usr/bin/env python3
"""Rewrite the copied workflow scripts to use the portable paths module.

This is a one-time migration helper. It should be safe to re-run, because every
script is checked for an existing ``from paths import`` header before a new
header is inserted.
"""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

HEADER = """\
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

"""


def insert_header(text: str) -> str:
    if "from paths import" in text:
        return text
    match = re.match(r"(\s*(?:#!.*\n)?)(\"\"\"[\s\S]*?\"\"\"\n)", text)
    if match:
        return match.group(1) + match.group(2) + HEADER + text[match.end() :]
    return HEADER + text


def migrate(text: str) -> str:
    literal_replacements = [
        (
            'Path("/home/admin1/.cache/huggingface/hub/models--Biohub--ESMC-6B-sae-k64-codebook16384/snapshots/126b492f8a617c9c868a7cf1b86effdc8027d14e")',
            "Path(ESMC6B_SAE_SNAPSHOT)",
        ),
        (
            'Path("/home/admin1/.cache/huggingface/hub/models--Biohub--ESMC-6B/snapshots/89c554c46a44d825fbfbe3ce2a6bdc539770bdaa")',
            "Path(ESMC6B_SNAPSHOT)",
        ),
        (
            'Path("/home/admin1/.cache/huggingface/hub/models--Biohub--ESMC-600M/snapshots/465f75840fee10acc8c0db104ae244d8abb9288e")',
            "Path(ESMC600_SNAPSHOT)",
        ),
        (
            'Path("/home/admin1/github/PLM/SaProt/weights/PLMs/SaProt_650M_AF2")',
            "Path(SAPROT_MODEL_DIR)",
        ),
        ('Path("/home/admin1/github/PLM/SaProt")', "Path(REPO_ROOT)"),
        ('"/home/admin1/github/PLM/SaProt"', "str(REPO_ROOT)"),
        ('Path("/home/admin1/github/PLM")', "Path(PLM_ROOT)"),
        ('"/home/admin1/github/PLM"', "str(PLM_ROOT)"),
        (
            'Path("/home/admin1/program/structure_SAE/integrated_wetlab_sae/data")',
            "Path(INTEGRATED_DATA_ROOT)",
        ),
        (
            '"/home/admin1/program/structure_SAE/integrated_wetlab_sae/data"',
            "str(INTEGRATED_DATA_ROOT)",
        ),
        (
            'Path("/home/admin1/software/foldseek/foldseek/bin/foldseek")',
            "Path(FOLDSEEK_BIN)",
        ),
        (
            '"/home/admin1/software/foldseek/foldseek/bin/foldseek"',
            "str(FOLDSEEK_BIN)",
        ),
        (
            'Path("/home/admin1/.cache/huggingface/hub/")',
            "Path(HF_HUB_ROOT)",
        ),
        (
            'Path("/home/admin1/.cache/huggingface/hub")',
            "Path(HF_HUB_ROOT)",
        ),
        (
            '"/home/admin1/.cache/huggingface/hub/"',
            "str(HF_HUB_ROOT)",
        ),
        (
            '"/home/admin1/.cache/huggingface/hub"',
            "str(HF_HUB_ROOT)",
        ),
    ]
    for old, new in literal_replacements:
        text = text.replace(old, new)

    text = re.sub(r"\b(\w+) / \"SaProt/output", "OUTPUT_ROOT", text)
    text = re.sub(r"\b(\w+) / \"SaProt/weights", "MODEL_ROOT", text)
    text = re.sub(r"\b(\w+) / \"SaProt/scripts", "SCRIPTS_ROOT", text)
    text = re.sub(r"\b(\w+) / \"SaProt\"", "Path(REPO_ROOT)", text)
    text = re.sub(r"\bPLM / \"SaProt\"", "Path(REPO_ROOT)", text)
    text = re.sub(r"\bSAPROT / \"output", "OUTPUT_ROOT", text)
    text = re.sub(r"\bSAPROT / \"weights", "MODEL_ROOT", text)
    text = re.sub(r"\bSAPROT / \"scripts", "SCRIPTS_ROOT", text)

    text = text.replace(
        "DPLM_ROOT = Path(__file__).resolve().parents[1]",
        'DPLM_ROOT = Path(REPO_ROOT) / "vendor" / "byprot"',
    )
    text = text.replace(
        "ESM_ROOT = Path(__file__).resolve().parents[1]",
        "ESM_ROOT = Path(REPO_ROOT)",
    )
    text = text.replace(
        'sys.path.insert(0, str(ROOT / "dplm")); sys.path.insert(0, str(ROOT / "dplm/src"))',
        'sys.path.insert(0, str(Path(REPO_ROOT) / "vendor" / "byprot" / "src"))',
    )
    text = text.replace(
        'sys.path.insert(0, str(ROOT / "dplm"))\n    sys.path.insert(0, str(ROOT / "dplm/src"))',
        'sys.path.insert(0, str(Path(REPO_ROOT) / "vendor" / "byprot" / "src"))',
    )
    text = text.replace(
        'sys.path.insert(0, str(ROOT / "esm"))',
        "sys.path.insert(0, str(SCRIPTS_ROOT))",
    )
    text = text.replace(
        'sys.path.insert(0, str(ROOT / "dplm")); sys.path.insert(0, str(ROOT / "dplm/src"))',
        'sys.path.insert(0, str(Path(REPO_ROOT) / "vendor" / "byprot" / "src"))',
    )
    return insert_header(text)


def main() -> None:
    changed = 0
    for path in SCRIPTS.rglob("*.py"):
        if path.name == "paths.py":
            continue
        original = path.read_text(encoding="utf-8")
        updated = migrate(original)
        if updated != original:
            path.write_text(updated, encoding="utf-8")
            changed += 1
    print(f"Migrated {changed} scripts under {SCRIPTS}")


if __name__ == "__main__":
    main()

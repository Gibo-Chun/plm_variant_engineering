#!/usr/bin/env python3
"""Repair the automated path migration for future-import and quote edge cases."""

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

OLD_HEADER_RE = re.compile(
    r"import sys\nfrom pathlib import Path\n\n"
    r"sys\.path\.insert\(0, str\(Path\(__file__\)\.resolve\(\)\.parents\[1\]\)\)\n"
    r"from paths import \(.*?\)\n\n\n",
    re.S,
)


def remove_old_header(text: str) -> str:
    return OLD_HEADER_RE.sub("", text, count=1)


def insert_header_after_future_imports(text: str) -> str:
    if "from paths import" in text:
        return text
    prefix = ""
    if text.startswith("#!"):
        first, _, rest = text.partition("\n")
        prefix += first + "\n"
        text = rest
    match = re.match(r'"""[\s\S]*?"""\n', text)
    if match:
        prefix += match.group(0)
        text = text[match.end() :]
    future = re.match(r"((?:from __future__ import .*\n)+)", text)
    if future:
        prefix += future.group(1)
        text = text[future.end() :]
    if not prefix.endswith("\n\n"):
        prefix += "\n"
    return prefix + HEADER + text


def fix_broken_quotes(text: str) -> str:
    text = re.sub(
        r'OUTPUT_ROOT/(conditioned_training(?:/[\w./-]+)?)"',
        lambda m: f'OUTPUT_ROOT / "{m.group(1)}"',
        text,
    )
    text = text.replace('MODEL_ROOT/PLMs/SaProt_650M_AF2"', "SAPROT_MODEL_DIR")
    text = re.sub(
        r'str\(HF_HUB_ROOT\)\n    "datasets--biohub--ESMC-SAE-Features/snapshots/"\n    "([^"]+)"',
        lambda m: f'str(HF_HUB_ROOT / "datasets--biohub--ESMC-SAE-Features/snapshots" / "{m.group(1)}")',
        text,
    )
    text = text.replace('str(SCRIPTS_ROOT"))', "str(SCRIPTS_ROOT))")
    text = text.replace('str(SCRIPTS_ROOT"', "str(SCRIPTS_ROOT)")
    text = text.replace('str(SAPROT)); sys.path.insert(0, str(SCRIPTS_ROOT))', 'str(SAPROT)); sys.path.insert(0, str(SCRIPTS_ROOT))')
    return text


def main() -> None:
    changed = 0
    for path in SCRIPTS.rglob("*.py"):
        if path.name == "paths.py":
            continue
        text = path.read_text(encoding="utf-8")
        updated = fix_broken_quotes(remove_old_header(text))
        updated = insert_header_after_future_imports(updated)
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changed += 1
    print(f"Repaired {changed} scripts")


if __name__ == "__main__":
    main()

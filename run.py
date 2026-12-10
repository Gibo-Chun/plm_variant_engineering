#!/usr/bin/env python3
"""Thin command launcher for the main workflow scripts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


COMMANDS = {
    "prepare-assay": "scripts/prepare_temperature_assay.py",
    "build-split": "scripts/build_training_manifest.py",
    "export-splits": "scripts/export_temperature_splits.py",
    "build-heads": "tools/build_full_tem1_temperature_heads.py",
    "extract-saprot": "scripts/extract_conditioned_saprot_embeddings.py",
    "extract-dplm2": "scripts/analysis/extract_conditioned_dplm2_tem1.py",
    "extract-esmc600": "scripts/tools/extract_conditioned_esmc600.py",
    "fit": "scripts/fit_conditioned_embeddings.py",
    "diagnostics": "scripts/generate_all_task_validation_diagnostics.py",
    "publication-metrics": "scripts/generate_tem1_temperature_publication_metrics.py",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script = REPO_ROOT / COMMANDS[args.command]
    if not script.exists():
        print(f"Missing script: {script}", file=sys.stderr)
        return 2
    return subprocess.run([sys.executable, str(script), *args.args], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

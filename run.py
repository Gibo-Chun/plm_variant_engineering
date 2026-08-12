#!/usr/bin/env python3
"""Thin command launcher for the main workflow scripts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
SCRIPTS = REPO_ROOT / "scripts"


COMMANDS = {
    "prepare-data": "prepare_conditioned_benchmarks.py",
    "build-manifest": "build_conditioned_training_manifest.py",
    "extract-saprot": "extract_conditioned_saprot_embeddings.py",
    "extract-dplm2": "analysis/extract_conditioned_dplm2.py",
    "extract-esmc600": "tools/extract_conditioned_esmc600.py",
    "fit": "fit_conditioned_embeddings.py",
    "diagnostics": "generate_all_task_validation_diagnostics.py",
    "export-candidates": "export_readable_condition_candidate_csvs.py",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script = SCRIPTS / COMMANDS[args.command]
    if not script.exists():
        print(f"Missing script: {script}", file=sys.stderr)
        return 2
    return subprocess.run([sys.executable, str(script), *args.args], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

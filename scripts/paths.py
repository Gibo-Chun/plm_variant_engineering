"""Central path configuration for the PLM variant engineering workflow.

Model weights, raw assay files and generated outputs are kept outside git.
Copy ``.env.example`` to ``.env`` and adjust the values when running on a new
machine. All workflow scripts import this module so that the old hard-coded
``/home/admin1`` paths are not required after migration.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        os.environ.setdefault(key, value)


REPO_ROOT = Path(__file__).resolve().parents[1]
_load_dotenv(REPO_ROOT / ".env")

DPLM_BYPROT_ROOT = REPO_ROOT / "vendor" / "byprot" / "src"
OPENFOLD_ROOT = REPO_ROOT / "vendor" / "openfold" / "src"
FAIR_ESM_ROOT = REPO_ROOT / "vendor" / "fair_esm"
if str(FAIR_ESM_ROOT) not in sys.path:
    sys.path.insert(0, str(FAIR_ESM_ROOT))
if str(DPLM_BYPROT_ROOT) not in sys.path:
    sys.path.insert(0, str(DPLM_BYPROT_ROOT))
if str(OPENFOLD_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENFOLD_ROOT))

SCRIPTS_ROOT = REPO_ROOT / "scripts"
OUTPUT_ROOT = Path(os.environ.get("PLM_OUTPUT_ROOT", REPO_ROOT / "output"))
DATA_ROOT = Path(os.environ.get("PLM_DATA_ROOT", REPO_ROOT / "data"))
MODEL_ROOT = Path(os.environ.get("PLM_MODEL_ROOT", REPO_ROOT / "models"))
HF_HUB_ROOT = Path(
    os.environ.get("PLM_HF_HUB_ROOT", Path.home() / ".cache" / "huggingface" / "hub")
)
FOLDSEEK_BIN = Path(os.environ.get("PLM_FOLDSEEK_BIN", "foldseek"))

# Legacy variable used by migrated scripts for raw data that was previously
# hosted in /home/admin1/github/PLM.
PLM_ROOT = Path(os.environ.get("PLM_ROOT", DATA_ROOT))
INTEGRATED_DATA_ROOT = Path(
    os.environ.get(
        "PLM_INTEGRATED_DATA_ROOT",
        DATA_ROOT / "raw" / "integrated_wetlab_sae",
    )
)
DPLM_STRUCTURES_DIR = Path(
    os.environ.get(
        "PLM_DPLM_STRUCTURES_DIR",
        PLM_ROOT / "dplm/results/temperature_benchmark/structures",
    )
)

SAPROT_MODEL_DIR = Path(
    os.environ.get("PLM_SAPROT_MODEL_DIR", MODEL_ROOT / "SaProt_650M_AF2")
)
DPLM2_MODEL_NAME = os.environ.get("PLM_DPLM2_MODEL_NAME", "airkingbd/dplm2_650m")
STRUCT_TOKENIZER_NAME = os.environ.get(
    "PLM_STRUCT_TOKENIZER_NAME", "airkingbd/struct_tokenizer"
)


def _latest_snapshot(repo_id: str, fallback: Path) -> Path:
    repo_dir = HF_HUB_ROOT / f"models--{repo_id.replace('/', '--')}"
    snapshots = sorted((repo_dir / "snapshots").glob("*")) if repo_dir.exists() else []
    return snapshots[-1] if snapshots else fallback


ESMC600_SNAPSHOT = Path(
    os.environ.get(
        "PLM_ESMC600_SNAPSHOT",
        str(_latest_snapshot("Biohub/ESMC-600M", HF_HUB_ROOT / "models--Biohub--ESMC-600M")),
    )
)
ESMC6B_SNAPSHOT = Path(
    os.environ.get(
        "PLM_ESMC6B_SNAPSHOT",
        str(_latest_snapshot("Biohub/ESMC-6B", HF_HUB_ROOT / "models--Biohub--ESMC-6B")),
    )
)
ESMC6B_SAE_SNAPSHOT = Path(
    os.environ.get(
        "PLM_ESMC6B_SAE_SNAPSHOT",
        str(
            _latest_snapshot(
                "Biohub/ESMC-6B-sae-k64-codebook16384",
                HF_HUB_ROOT / "models--Biohub--ESMC-6B-sae-k64-codebook16384",
            )
        ),
    )
)

"""Compatibility shim for migrated scripts imported as ``scripts.*``.

The canonical path configuration lives in ``scripts/paths.py``. Keeping this
small re-export at the repository root lets the legacy-style ``from paths
import ...`` statements in root-level scripts resolve both when they are run
directly and when they are imported through the ``scripts`` package.
"""

from scripts.paths import *  # noqa: F401,F403

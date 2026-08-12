#!/usr/bin/env python3
"""Download the 16,384 interpreted ESM Atlas SAE features as CSV.

The Atlas feature catalog describes layer 60 of
``biohub/ESMC-6B-sae-k64-codebook16384``. The output columns are:

* ``feature_index``: zero-based SAE feature/dimension index (0-16383)
* ``label``: short, human-readable biological interpretation
* ``description``: longer, agent-generated interpretation of the feature

The current alpha API is public and does not require an API key.
"""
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


import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ATLAS_FEATURES_URL = "https://biohub.ai/esm/protein/api/v1alpha1/features"
DEFAULT_OUTPUT = Path("ESMC-6B-sae-layer60-k64-codebook16384_features.csv")
EXPECTED_FEATURE_COUNT = 16_384
CSV_COLUMNS = ("feature_index", "label", "description")


class CatalogValidationError(ValueError):
    """Raised when the API response is not a complete feature catalog."""


def fetch_catalog(url: str, timeout: float, retries: int) -> Any:
    """Fetch and decode the Atlas feature catalog, retrying transient failures."""
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "esm-atlas-sae-feature-downloader/1.0",
        },
    )
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                charset = response.headers.get_content_charset() or "utf-8"
                return json.loads(response.read().decode(charset))
        except HTTPError as error:
            last_error = error
            if error.code < 500 and error.code != 429:
                break
        except (URLError, TimeoutError, json.JSONDecodeError) as error:
            last_error = error

        if attempt < retries:
            time.sleep(min(2**attempt, 8))

    raise RuntimeError(
        f"Failed to download the Atlas feature catalog after {retries + 1} "
        f"attempt(s): {last_error}"
    ) from last_error


def validate_catalog(payload: Any, expected_count: int) -> list[dict[str, Any]]:
    """Validate the response schema and return rows sorted by feature index."""
    if not isinstance(payload, dict) or set(payload) != {"data"}:
        raise CatalogValidationError(
            "Expected a top-level JSON object containing only the 'data' field"
        )

    rows = payload["data"]
    if not isinstance(rows, list):
        raise CatalogValidationError("Expected 'data' to be a JSON array")
    if len(rows) != expected_count:
        raise CatalogValidationError(
            f"Expected {expected_count} features, received {len(rows)}"
        )

    indexes: list[int] = []
    validated_rows: list[dict[str, Any]] = []
    for position, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != set(CSV_COLUMNS):
            raise CatalogValidationError(
                f"Feature at response position {position} must contain exactly "
                f"these fields: {', '.join(CSV_COLUMNS)}"
            )

        feature_index = row["feature_index"]
        if isinstance(feature_index, bool) or not isinstance(feature_index, int):
            raise CatalogValidationError(
                f"Feature at response position {position} has a non-integer index"
            )
        for field in ("label", "description"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise CatalogValidationError(
                    f"Feature {feature_index} has an empty or non-string '{field}'"
                )

        indexes.append(feature_index)
        validated_rows.append(row)

    expected_indexes = list(range(expected_count))
    if sorted(indexes) != expected_indexes:
        index_counts = Counter(indexes)
        missing = sorted(set(expected_indexes) - set(indexes))
        duplicates = sorted(index for index, count in index_counts.items() if count > 1)
        details = []
        if missing:
            details.append(f"missing indexes: {missing[:10]}")
        if duplicates:
            details.append(f"duplicate indexes: {duplicates[:10]}")
        invalid = sorted(set(indexes) - set(expected_indexes))
        if invalid:
            details.append(f"out-of-range indexes: {invalid[:10]}")
        raise CatalogValidationError(
            "Invalid feature indexes (" + "; ".join(details) + ")"
        )

    return sorted(validated_rows, key=lambda row: row["feature_index"])


def write_csv(rows: list[dict[str, Any]], output: Path) -> str:
    """Atomically write the catalog and return its SHA-256 checksum."""
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{output.name}.",
            suffix=".tmp",
            dir=output.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            writer = csv.DictWriter(
                temp_file, fieldnames=CSV_COLUMNS, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, output)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise

    return hashlib.sha256(output.read_bytes()).hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"CSV destination (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--url", default=ATLAS_FEATURES_URL, help="Atlas feature catalog URL"
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=EXPECTED_FEATURE_COUNT,
        help="Required number of contiguous, zero-based features",
    )
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="HTTP timeout in seconds"
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=4,
        help="Number of retries after the initial request",
    )
    args = parser.parse_args(argv)
    if args.expected_count <= 0:
        parser.error("--expected-count must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.retries < 0:
        parser.error("--retries cannot be negative")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload = fetch_catalog(args.url, args.timeout, args.retries)
        rows = validate_catalog(payload, args.expected_count)
        checksum = write_csv(rows, args.output)
    except (CatalogValidationError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"Wrote {len(rows)} SAE features to {args.output.resolve()}")
    print(f"Columns: {', '.join(CSV_COLUMNS)}")
    print(f"SHA-256: {checksum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

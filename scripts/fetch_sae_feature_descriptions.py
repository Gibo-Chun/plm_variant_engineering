"""Fetch ESM Atlas descriptions for the metal analysis' top SAE features."""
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
import time
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training/sae_analysis/metal_priority"
OUT = BASE / "sae_feature_descriptions.csv"
API = "https://biohub.ai/esm/protein/api/v1alpha1/features/{feature_id}"


def requested_features():
    enrichment = pd.read_csv(BASE / "metal_sae_enriched_features.csv.gz")
    feature_ids = set(
        enrichment.groupby("analysis_group", group_keys=False).head(12).feature_id.astype(int)
    )
    candidates_path = BASE / "metal_candidate_sae_interpretability_scores.csv"
    if candidates_path.exists():
        candidates = pd.read_csv(candidates_path)
        supported = candidates[candidates.interpretability_tier.eq("supported")]
        for value in supported.top_explanatory_features.dropna():
            feature_ids.update(map(int, re.findall(r"F(\d+)@", value)))
    residue = BASE / "residue_site_analysis"
    group_summary = residue / "group_mutation_mechanism_summary.csv"
    if group_summary.exists():
        frame = pd.read_csv(group_summary)
        feature_ids.update(
            frame.groupby("analysis_group", group_keys=False).head(25).top_feature_id.dropna().astype(int)
        )
    associations = residue / "mutation_feature_associations.csv"
    if associations.exists():
        frame = pd.read_csv(associations)
        supported = frame[frame.heldout_association_supported].sort_values(
            ["rank_biserial_effect", "validation_mean_delta"], ascending=False
        ).head(250)
        feature_ids.update(supported.feature_id.astype(int))
    phenotype = residue / "sae_feature_experimental_vmax_correlations.csv"
    if phenotype.exists():
        frame = pd.read_csv(phenotype)
        selected = frame[
            frame.experimental_high_vmax_supported
            | frame.experimental_high_vmax_opposing
        ]
        feature_ids.update(selected.feature_id.astype(int))
    return sorted(feature_ids)


def fetch(session, feature_id):
    last_error = None
    for attempt in range(3):
        try:
            response = session.get(API.format(feature_id=feature_id), timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            last_error = error
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Feature {feature_id}: {last_error}")


def main():
    requested = requested_features()
    if OUT.exists():
        existing = pd.read_csv(OUT)
        rows = existing.to_dict("records")
        completed = set(existing.feature_id.astype(int))
    else:
        rows, completed = [], set()
    session = requests.Session()
    session.headers["User-Agent"] = "SaProt-local-SAE-analysis/1.0"
    for number, feature_id in enumerate(requested, start=1):
        if feature_id in completed:
            continue
        try:
            info = fetch(session, feature_id)
            fetch_error = ""
        except RuntimeError as error:
            info = {}
            fetch_error = str(error)
        top = info.get("top_100_uniref_ids") or []
        top_record = top[0] if top else {}
        rows.append({
            "feature_id": feature_id,
            "label": info.get("label", ""),
            "summary": info.get("summary", ""),
            "description": info.get("description", ""),
            "activation_pattern": info.get("activation_pattern", ""),
            "category": info.get("category", ""),
            "exemplar_protein_families": info.get("exemplar_protein_families", ""),
            "uniref90_frequency": info.get("uniref90_frequency"),
            "uniref90_max_activation": info.get("uniref90_max_activation"),
            "top_uniref_id": top_record.get("uniref_id", ""),
            "top_uniref_activation": top_record.get("activation"),
            "source_url": API.format(feature_id=feature_id),
            "fetch_error": fetch_error,
        })
        pd.DataFrame(rows).drop_duplicates("feature_id").sort_values("feature_id").to_csv(OUT, index=False)
        if number % 10 == 0:
            print(f"Fetched {number}/{len(requested)} requested features", flush=True)
    output = pd.DataFrame(rows).drop_duplicates("feature_id").sort_values("feature_id")
    output.to_csv(OUT, index=False)
    print({"requested": len(requested), "descriptions": len(output), "output": str(OUT)})


if __name__ == "__main__":
    main()

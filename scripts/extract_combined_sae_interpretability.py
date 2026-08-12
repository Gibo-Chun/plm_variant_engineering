"""Extract sequence and selected-residue activations from the ESMC-6B mixed SAE."""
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


import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(REPO_ROOT)
ESM = ROOT.parent / "esm"
PROJECT = ESM / "ie/combined_sae_homolog_best"
OUT = Path(os.environ.get(
    "ESMC_SAE_INTERP_OUT",
    str(ROOT / "output/conditioned_training/combined_sae_interpretability_v2"),
))
CHUNKS = OUT / "combined_sae_chunks"
MODEL = Path(ESMC6B_SNAPSHOT)
OFFICIAL = Path("/home/admin1/.cache/huggingface/hub/models--Biohub--ESMC-6B-sae-k64-codebook16384")
CHECKPOINT = PROJECT / "checkpoints/residual_sae/fixed_total32768_k_sweep_k064_d16384_tem1_homologs/best.pt"
LAYER = 60
DEVICE = os.environ.get("ESMC_COMBINED_SAE_DEVICE", "cuda:0")
BATCH_SIZE = int(os.environ.get("ESMC_COMBINED_SAE_BATCH_SIZE", "4"))
CHUNK_SIZE = int(os.environ.get("ESMC_COMBINED_SAE_CHUNK_SIZE", "16"))
WINDOW = int(os.environ.get("ESMC_COMBINED_SAE_LOCAL_WINDOW", "2"))
OFFSETS = {"EYFP": 6, "TEM1": 0}
MUTATION_RE = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])")


def load_models():
    sys.path.insert(0, str(ESM))
    sys.path.insert(0, str(PROJECT))
    from transformers import AutoModel, AutoTokenizer
    from src.esmc_sae.model.mixed_sae import MixedSAE
    from src.esmc_sae.official_loader import load_official_sae_layer

    esmc = AutoModel.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": DEVICE}, low_cpu_mem_usage=True,
        offload_state_dict=True, local_files_only=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = payload["config"]
    if int(config["layer"]) != LAYER:
        raise ValueError(f"Checkpoint layer {config['layer']} does not match requested layer {LAYER}")
    official_layer = load_official_sae_layer(LAYER, cache_root=OFFICIAL, source="admin1-local-cache")
    mixed = MixedSAE.from_official_layer(
        official_layer, residual_dict_size=int(config["residual_dict_size"]),
        residual_k=int(config["residual_k"]),
    )
    residual_state = payload.get("residual_branch_state_dict")
    if not isinstance(residual_state, dict) or not residual_state:
        raise ValueError(f"Combined checkpoint lacks residual branch weights: {CHECKPOINT}")
    mixed.residual_branch.load_state_dict(residual_state)
    mixed.to(DEVICE).eval()
    return esmc, tokenizer, mixed, official_layer, payload


def interest_positions(sequences: pd.DataFrame) -> dict[str, list[int]]:
    links = pd.read_csv(OUT / "candidate_leave_one_out_links.csv")
    by_id: dict[str, set[int]] = {str(value): set() for value in sequences.variant_id}
    protein_by_id = sequences.set_index("variant_id").protein.astype(str).to_dict()
    lengths = sequences.set_index("variant_id").aa_sequence.astype(str).str.len().to_dict()
    for row in links.itertuples(index=False):
        match = MUTATION_RE.fullmatch(str(row.removed_mutation))
        if match is None:
            continue
        canonical_position = int(match.group(2))
        sequence_position = canonical_position + OFFSETS[str(row.protein)]
        for vid in (str(row.candidate_variant_id), str(row.reverted_variant_id)):
            for position in range(sequence_position - WINDOW, sequence_position + WINDOW + 1):
                if 1 <= position <= int(lengths[vid]):
                    by_id[vid].add(position)
    # WT is the natural local baseline for every task and therefore receives
    # all investigated sites for the corresponding protein.
    all_by_protein: dict[str, set[int]] = {"EYFP": set(), "TEM1": set()}
    for vid, positions in by_id.items():
        all_by_protein[protein_by_id[vid]].update(positions)
    for row in sequences[sequences.variant.eq("WT")].itertuples(index=False):
        by_id[str(row.variant_id)].update(all_by_protein[str(row.protein)])
    return {key: sorted(value) for key, value in by_id.items()}


def chunk_path(start: int, stop: int) -> Path:
    return CHUNKS / f"combined_sae_{start:04d}_{stop - 1:04d}.npz"


def chunk_is_valid(path: Path, sequences: pd.DataFrame, start: int, stop: int) -> bool:
    if not path.exists():
        return False
    cache = np.load(path, allow_pickle=True)
    return (
        cache["variant_ids"].astype(str).tolist() == sequences.variant_id.iloc[start:stop].astype(str).tolist()
        and cache["official_pooled"].shape == (stop - start, 16384)
        and cache["residual_pooled"].shape == (stop - start, 16384)
    )


def extract_hidden(esmc, tokenizer, batch: pd.DataFrame) -> torch.Tensor:
    # Batches never mix proteins, so all sequences have equal length and the
    # transformer can use its unmasked fused path.
    inputs = tokenizer(batch.aa_sequence.astype(str).tolist(), padding=True, return_tensors="pt")
    input_ids = inputs["input_ids"].to(DEVICE)
    lengths = batch.aa_sequence.astype(str).str.len().to_numpy()
    expected_tokens = lengths + 2
    observed_tokens = inputs["attention_mask"].sum(dim=1).cpu().numpy()
    if not np.array_equal(expected_tokens, observed_tokens):
        raise RuntimeError(f"Tokenizer length mismatch: expected {expected_tokens}, observed {observed_tokens}")
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        embedded = esmc.embed(input_ids)
        _, _, collected, _ = esmc.transformer(
            embedded, sequence_id=None, layers_to_collect=[LAYER], output_attentions=False,
        )
    if len(collected) != 1:
        raise RuntimeError(f"Expected one collected layer, observed {len(collected)}")
    return collected[0]


def extract_chunk(esmc, tokenizer, mixed, sequences: pd.DataFrame, positions: dict[str, list[int]], start: int, stop: int):
    official_pooled, residual_pooled = [], []
    reconstruction_metrics = []
    local_sequence, local_position, local_branch, local_feature, local_activation = [], [], [], [], []
    cursor = start
    while cursor < stop:
        protein = sequences.iloc[cursor].protein
        batch_stop = min(cursor + BATCH_SIZE, stop)
        while batch_stop > cursor + 1 and not sequences.iloc[cursor:batch_stop].protein.eq(protein).all():
            batch_stop -= 1
        batch = sequences.iloc[cursor:batch_stop]
        hidden = extract_hidden(esmc, tokenizer, batch).float()
        with torch.inference_mode():
            output = mixed(hidden)
        for local_index, row in enumerate(batch.itertuples(index=False)):
            length = len(str(row.aa_sequence))
            aa_slice = slice(1, length + 1)
            official_features = output.official_features[local_index, aa_slice]
            residual_features = output.residual_features[local_index, aa_slice]
            official_pooled.append(official_features.mean(dim=0).to(torch.float16).cpu().numpy())
            residual_pooled.append(residual_features.mean(dim=0).to(torch.float16).cpu().numpy())
            raw = hidden[local_index, aa_slice]
            official_recon = output.official_reconstruction[local_index, aa_slice]
            total_recon = output.total_reconstruction[local_index, aa_slice]
            raw_energy = raw.float().pow(2).mean().sqrt().item()
            reconstruction_metrics.append([
                raw_energy,
                (raw.float() - official_recon.float()).pow(2).mean().sqrt().item(),
                (raw.float() - total_recon.float()).pow(2).mean().sqrt().item(),
                official_recon.float().pow(2).mean().sqrt().item(),
                output.residual_reconstruction[local_index, aa_slice].float().pow(2).mean().sqrt().item(),
            ])
            requested = positions.get(str(row.variant_id), [])
            if requested:
                token_indices = torch.tensor(requested, device=hidden.device, dtype=torch.long)
                for branch_code, branch in ((0, output.official), (1, output.residual)):
                    indices = branch.top_indices[local_index].index_select(0, token_indices)
                    values = branch.top_activations[local_index].index_select(0, token_indices)
                    n_rows = indices.numel()
                    local_sequence.append(np.full(n_rows, cursor + local_index, dtype=np.uint16))
                    local_position.append(np.repeat(np.asarray(requested, dtype=np.uint16), indices.shape[-1]))
                    local_branch.append(np.full(n_rows, branch_code, dtype=np.uint8))
                    local_feature.append(indices.reshape(-1).to(torch.int32).cpu().numpy().astype(np.uint16))
                    local_activation.append(values.reshape(-1).to(torch.float16).cpu().numpy())
        del hidden, output
        torch.cuda.empty_cache()
        cursor = batch_stop
    empty_u16 = np.asarray([], dtype=np.uint16)
    return {
        "variant_ids": sequences.variant_id.iloc[start:stop].astype(str).to_numpy(dtype="U20"),
        "official_pooled": np.stack(official_pooled).astype(np.float16),
        "residual_pooled": np.stack(residual_pooled).astype(np.float16),
        "reconstruction_metrics": np.asarray(reconstruction_metrics, dtype=np.float32),
        "local_sequence_index": np.concatenate(local_sequence) if local_sequence else empty_u16,
        "local_residue_position": np.concatenate(local_position) if local_position else empty_u16,
        "local_branch": np.concatenate(local_branch) if local_branch else np.asarray([], dtype=np.uint8),
        "local_feature_id": np.concatenate(local_feature) if local_feature else empty_u16,
        "local_activation": np.concatenate(local_activation) if local_activation else np.asarray([], dtype=np.float16),
    }


def combine_chunks(sequences: pd.DataFrame) -> None:
    official, residual, metrics = [], [], []
    local = {key: [] for key in ("local_sequence_index", "local_residue_position", "local_branch", "local_feature_id", "local_activation")}
    index_rows = []
    for start in range(0, len(sequences), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(sequences))
        path = chunk_path(start, stop)
        if not chunk_is_valid(path, sequences, start, stop):
            raise RuntimeError(f"Missing or invalid extraction chunk {path}")
        cache = np.load(path, allow_pickle=True)
        official.append(cache["official_pooled"])
        residual.append(cache["residual_pooled"])
        metrics.append(cache["reconstruction_metrics"])
        for key in local:
            local[key].append(cache[key])
        index_rows.append({"filename": path.name, "start": start, "stop": stop - 1, "sequences": stop - start, "local_activation_rows": len(cache["local_activation"])})
    arrays = {
        "variant_ids": sequences.variant_id.astype(str).to_numpy(dtype="U20"),
        "official_pooled": np.concatenate(official), "residual_pooled": np.concatenate(residual),
        "reconstruction_metrics": np.concatenate(metrics),
        **{key: np.concatenate(value) for key, value in local.items()},
    }
    np.savez_compressed(OUT / "combined_sae_features.npz", **arrays)
    pd.DataFrame(index_rows).to_csv(OUT / "combined_sae_chunk_index.csv", index=False)


def main() -> None:
    CHUNKS.mkdir(parents=True, exist_ok=True)
    sequences = pd.read_csv(OUT / "analysis_sequences.csv").reset_index(drop=True)
    positions = interest_positions(sequences)
    missing = []
    for start in range(0, len(sequences), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(sequences))
        path = chunk_path(start, stop)
        if not chunk_is_valid(path, sequences, start, stop):
            missing.append((start, stop, path))
    if missing:
        esmc, tokenizer, mixed, official_layer, checkpoint = load_models()
        for chunk_number, (start, stop, path) in enumerate(missing, 1):
            arrays = extract_chunk(esmc, tokenizer, mixed, sequences, positions, start, stop)
            np.savez_compressed(path, **arrays)
            print(f"[{chunk_number}/{len(missing)}] extracted sequences {start}-{stop - 1}", flush=True)
        manifest = {
            "schema": "combined-sae-interpretability-extraction/v2", "model": str(MODEL),
            "official_sae": str(OFFICIAL), "combined_checkpoint": str(CHECKPOINT), "layer": LAYER,
            "official_features": int(official_layer.config.codebook_dim),
            "residual_features": int(mixed.residual_branch.dict_size),
            "official_topk": int(official_layer.config.k), "residual_topk": int(mixed.residual_branch.k),
            "device": DEVICE, "batch_size": BATCH_SIZE, "local_window": WINDOW,
            "checkpoint_config": checkpoint.get("config", {}),
        }
        (OUT / "combined_sae_extraction_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    combine_chunks(sequences)
    cache = np.load(OUT / "combined_sae_features.npz", allow_pickle=False)
    print({
        "sequences": len(sequences), "official_pooled_shape": cache["official_pooled"].shape,
        "residual_pooled_shape": cache["residual_pooled"].shape,
        "local_activation_rows": len(cache["local_activation"]),
        "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9 if DEVICE.startswith("cuda") else 0,
    })


if __name__ == "__main__":
    main()

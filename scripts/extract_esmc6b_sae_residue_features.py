"""Extract residue-level layer-60 ESMC-6B SAE activations in restartable chunks."""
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


import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(REPO_ROOT)
ESM = ROOT.parent / "esm"
BASE = ROOT / "output/conditioned_training/sae_analysis/metal_priority"
CHUNKS = BASE / "residue_feature_chunks"
MODEL = Path(ESMC6B_SNAPSHOT)
SAE = Path(ESMC6B_SAE_SNAPSHOT)
LAYER = 60
K = 64
DEVICE = os.environ.get("ESMC_SAE_DEVICE", "cuda:0")
BATCH_SIZE = int(os.environ.get("ESMC_SAE_BATCH_SIZE", "4" if DEVICE.startswith("cuda") else "1"))
CHUNK_SIZE = 16


def chunk_path(start, stop):
    return CHUNKS / f"residue_features_{start:04d}_{stop - 1:04d}.npz"


def valid_chunk(path, start, stop, metadata):
    if not path.exists():
        return False
    cache = np.load(path, allow_pickle=True)
    indices = cache["sequence_index"].astype(int)
    if not len(indices) or indices.min() != start or indices.max() != stop - 1:
        return False
    expected_ids = metadata.variant_id.iloc[start:stop].astype(str).tolist()
    return cache["variant_ids"].astype(str).tolist() == expected_ids


def load_models():
    sys.path.insert(0, str(ESM))
    import esm  # noqa: F401
    from transformers import AutoModel, AutoTokenizer

    if not DEVICE.startswith("cuda"):
        from transformers.models.esmc import modeling_esmc

        modeling_esmc._xformers_available = False
        modeling_esmc._flash_attn_available = False
    model = AutoModel.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        device_map={"": DEVICE},
        low_cpu_mem_usage=True,
        offload_state_dict=True,
        local_files_only=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    sae = AutoModel.from_pretrained(SAE, device=model.device, local_files_only=True)
    sae.initialize_layers([LAYER])
    model.add_sae_models([sae.layers[str(LAYER)]])
    return model, tokenizer


def extract_chunk(model, tokenizer, metadata, start, stop):
    sequence_indices, positions, feature_ids, activations = [], [], [], []
    for batch_start in range(start, stop, BATCH_SIZE):
        batch_stop = min(batch_start + BATCH_SIZE, stop)
        batch = metadata.iloc[batch_start:batch_stop]
        inputs = tokenizer(batch.aa_sequence.tolist(), padding=True, return_tensors="pt")
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
        token_lengths = [int(value) for value in inputs["attention_mask"].sum(dim=1).tolist()]
        with torch.inference_mode():
            output = model(**inputs)
        sparse = output["sae_outputs"][f"layer{LAYER}"].coalesce()
        if sparse.dim() != 2:
            raise RuntimeError(f"Expected flattened token SAE output, got {sparse.shape}")
        row_index, all_features = sparse.indices()
        all_values = sparse.values().float()
        token_offset = 0
        for local_index, record in enumerate(batch.itertuples(index=False)):
            token_length = token_lengths[local_index]
            selected = row_index.ge(token_offset) & row_index.lt(token_offset + token_length)
            token_index = row_index[selected] - token_offset
            local_features = all_features[selected]
            local_values = all_values[selected]
            keep = token_index.gt(0) & token_index.le(len(record.aa_sequence))
            token_index = token_index[keep]
            local_features = local_features[keep]
            local_values = local_values[keep]
            counts = torch.bincount(token_index, minlength=len(record.aa_sequence) + 1)[1:]
            if len(counts) != len(record.aa_sequence) or not torch.all(counts.eq(K)):
                raise RuntimeError(
                    f"{record.variant_id}: expected {K} features at each of {len(record.aa_sequence)} residues; "
                    f"observed range {int(counts.min())}-{int(counts.max())}"
                )
            n = len(local_values)
            sequence_indices.append(np.full(n, batch_start + local_index, dtype=np.uint16))
            positions.append(token_index.cpu().numpy().astype(np.uint16))
            feature_ids.append(local_features.cpu().numpy().astype(np.uint16))
            activations.append(local_values.cpu().numpy().astype(np.float16))
            token_offset += token_length
        if token_offset != sparse.size(0):
            raise RuntimeError(f"Token offsets {token_offset} != SAE rows {sparse.size(0)}")
        del output, sparse, inputs
    return {
        "sequence_index": np.concatenate(sequence_indices),
        "residue_position": np.concatenate(positions),
        "feature_id": np.concatenate(feature_ids),
        "activation": np.concatenate(activations),
        "variant_ids": metadata.variant_id.iloc[start:stop].astype(str).to_numpy(),
    }


def main():
    CHUNKS.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(BASE / "metal_sae_analysis_sequences.csv")
    missing = []
    for start in range(0, len(metadata), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(metadata))
        path = chunk_path(start, stop)
        if not valid_chunk(path, start, stop, metadata):
            missing.append((start, stop, path))
    if missing:
        model, tokenizer = load_models()
        for start, stop, path in missing:
            arrays = extract_chunk(model, tokenizer, metadata, start, stop)
            np.savez_compressed(path, **arrays)
            print(f"Extracted residue features {start}-{stop - 1} / {len(metadata) - 1}", flush=True)

    summaries = []
    total_entries = 0
    sequence_entries = np.zeros(len(metadata), dtype=np.int64)
    for start in range(0, len(metadata), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(metadata))
        path = chunk_path(start, stop)
        if not valid_chunk(path, start, stop, metadata):
            raise RuntimeError(f"Invalid final residue feature chunk: {path}")
        cache = np.load(path, allow_pickle=True)
        indices = cache["sequence_index"].astype(int)
        counts = np.bincount(indices, minlength=len(metadata))
        sequence_entries += counts
        total_entries += len(indices)
        summaries.append({
            "filename": path.name, "start_sequence_index": start, "stop_sequence_index": stop - 1,
            "sequences": stop - start, "activation_rows": len(indices),
        })
    expected = metadata.aa_sequence.str.len().to_numpy() * K
    if not np.array_equal(sequence_entries, expected):
        bad = np.flatnonzero(sequence_entries != expected)[:5]
        raise RuntimeError(f"Residue feature coverage mismatch at sequence indices {bad.tolist()}")
    pd.DataFrame(summaries).to_csv(BASE / "residue_feature_chunk_index.csv", index=False)
    pd.DataFrame({
        "sequence_index": np.arange(len(metadata)), "variant_id": metadata.variant_id,
        "sequence_length": metadata.aa_sequence.str.len(), "activation_rows": sequence_entries,
    }).to_csv(BASE / "residue_feature_sequence_coverage.csv", index=False)
    print({
        "sequences": len(metadata), "activation_rows": int(total_entries), "features_per_residue": K,
        "chunks": len(summaries), "device": DEVICE,
        "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9 if DEVICE.startswith("cuda") else 0.0,
    })


if __name__ == "__main__":
    main()

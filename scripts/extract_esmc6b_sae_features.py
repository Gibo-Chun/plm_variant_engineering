"""Extract max-pooled layer-60 ESMC-6B SAE features and top residue locations."""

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
MODEL = Path(ESMC6B_SNAPSHOT)
SAE = Path(ESMC6B_SAE_SNAPSHOT)
LAYER = 60
TOP_FEATURES_PER_SEQUENCE = 64
DEVICE = os.environ.get("ESMC_SAE_DEVICE", "cuda:0")
BATCH_SIZE = int(os.environ.get("ESMC_SAE_BATCH_SIZE", "4" if DEVICE.startswith("cuda") else "1"))
PARTIAL_FEATURES = BASE / "esmc6b_sae_layer60_features.partial.npz"
PARTIAL_POSITIONS = BASE / "esmc6b_sae_layer60_top_feature_positions.partial.csv.gz"


def main():
    sys.path.insert(0, str(ESM))
    import esm  # noqa: F401
    from transformers import AutoModel, AutoTokenizer
    if not DEVICE.startswith("cuda"):
        from transformers.models.esmc import modeling_esmc

        modeling_esmc._xformers_available = False
        modeling_esmc._flash_attn_available = False

    metadata = pd.read_csv(BASE / "metal_sae_analysis_sequences.csv")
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

    pooled_rows, top_rows, completed_ids = [], [], []
    if PARTIAL_FEATURES.exists():
        partial = np.load(PARTIAL_FEATURES, allow_pickle=True)
        completed_ids = partial["variant_ids"].astype(str).tolist()
        pooled_rows = list(partial["features"])
        expected = metadata.variant_id.iloc[:len(completed_ids)].astype(str).tolist()
        if completed_ids != expected:
            raise RuntimeError("Partial SAE checkpoint does not match the current sequence manifest")
        if PARTIAL_POSITIONS.exists():
            top_rows = pd.read_csv(PARTIAL_POSITIONS).to_dict("records")
        print(f"Resuming after {len(completed_ids)}/{len(metadata)} sequences", flush=True)

    start_index = len(completed_ids)
    for batch_start in range(start_index, len(metadata), BATCH_SIZE):
        batch = metadata.iloc[batch_start:batch_start + BATCH_SIZE]
        inputs = tokenizer(batch.aa_sequence.tolist(), padding=True, return_tensors="pt")
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
        token_lengths = inputs["attention_mask"].sum(dim=1).tolist()
        with torch.inference_mode():
            output = model(**inputs)
        sparse = output["sae_outputs"][f"layer{LAYER}"].coalesce()
        if sparse.dim() != 2:
            raise RuntimeError(f"Expected flattened (tokens, features) SAE output, got {sparse.shape}")
        indices = sparse.indices()
        values = sparse.values().float()
        all_token_index = indices[0]
        all_feature_index = indices[-1]
        token_offset = 0
        for local_index, record in enumerate(batch.itertuples(index=False)):
            token_length = int(token_lengths[local_index])
            in_sequence = all_token_index.ge(token_offset) & all_token_index.lt(token_offset + token_length)
            token_index = all_token_index[in_sequence] - token_offset
            feature_index = all_feature_index[in_sequence]
            local_values = values[in_sequence]
            sequence_length = len(record.aa_sequence)
            keep = token_index.gt(0) & token_index.le(sequence_length)
            token_index = token_index[keep]
            feature_index = feature_index[keep]
            local_values = local_values[keep]
            pooled = torch.zeros(16384, device=values.device, dtype=torch.float32)
            pooled.scatter_reduce_(0, feature_index, local_values, reduce="amax", include_self=True)
            if not torch.any(pooled > 0):
                raise RuntimeError(f"No positive SAE features extracted for {record.variant_id}")
            pooled_rows.append(pooled.cpu().numpy().astype(np.float16))
            completed_ids.append(record.variant_id)

            top_values, top_features = torch.topk(pooled, k=TOP_FEATURES_PER_SEQUENCE)
            for feature, activation in zip(top_features.tolist(), top_values.tolist()):
                feature_mask = feature_index.eq(feature)
                if not feature_mask.any():
                    continue
                feature_values = local_values[feature_mask]
                feature_tokens = token_index[feature_mask]
                best = int(torch.argmax(feature_values))
                residue_position = int(feature_tokens[best].item())
                top_rows.append({
                    "variant_id": record.variant_id, "feature_id": feature,
                    "activation": activation, "residue_position": residue_position,
                    "residue": record.aa_sequence[residue_position - 1],
                })
            token_offset += token_length
        if token_offset != sparse.size(0):
            raise RuntimeError(
                f"Batch token offsets sum to {token_offset}, but SAE output has {sparse.size(0)} rows"
            )
        number = batch_start + len(batch)
        if number % 10 == 0 or number == len(metadata):
            np.savez_compressed(
                PARTIAL_FEATURES,
                variant_ids=np.asarray(completed_ids), features=np.stack(pooled_rows),
            )
            pd.DataFrame(top_rows).to_csv(
                PARTIAL_POSITIONS,
                index=False, compression="gzip",
            )
            print(f"Extracted {number}/{len(metadata)}", flush=True)
        del output, sparse, pooled, inputs

    final_features = np.stack(pooled_rows)
    if np.any((final_features > 0).sum(axis=1) == 0):
        raise RuntimeError("Refusing to save final SAE cache containing all-zero sequence rows")
    np.savez_compressed(
        BASE / "esmc6b_sae_layer60_features.npz",
        variant_ids=np.asarray(completed_ids), features=final_features,
    )
    pd.DataFrame(top_rows).to_csv(
        BASE / "esmc6b_sae_layer60_top_feature_positions.csv.gz", index=False, compression="gzip"
    )
    print({
        "sequences": len(completed_ids), "features": 16384, "layer": LAYER,
        "device": DEVICE,
        "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9 if DEVICE.startswith("cuda") else 0.0,
    })


if __name__ == "__main__":
    main()

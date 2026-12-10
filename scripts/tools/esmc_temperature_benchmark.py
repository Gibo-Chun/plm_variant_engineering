"""ESMC-600M comparison for the TEM-1 temperature benchmark.

All data construction, activity sampling, train/validation/test splits, ridge
heads, and metrics are imported from the SaProt benchmark. ESMC is sequence
only, so it receives exactly the mutated amino-acid sequences used by SaProt
after its structure-aware tokenization step has validated the variant mapping.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import (
    REPO_ROOT,
    SCRIPTS_ROOT,
    OUTPUT_ROOT,
    FOLDSEEK_BIN,
    TEM1_RAW_CSV,
    TEM1_TEMPERATURE_DIR,
    ESMC600_SNAPSHOT,
)
sys.path.insert(0, str(SCRIPTS_ROOT))

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


SAPROT_ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(SAPROT_ROOT))
SNAPSHOT = Path(ESMC600_SNAPSHOT)


def load_saprot_benchmark_module():
    path = SAPROT_ROOT / "scripts" / "saprot_temperature_benchmark.py"
    spec = importlib.util.spec_from_file_location("saprot_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCHMARK = load_saprot_benchmark_module()


def aa_sequence_from_saprot_tokens(sequence):
    return "".join(token[0] for token in sequence.split())


def extract_embeddings(frame, cache_path, batch_size):
    cache_path = Path(cache_path)
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        if data["genotypes"].tolist() == frame["genotype"].tolist():
            print(f"Using cached ESMC-600M embeddings: {cache_path}")
            return data["embeddings"]

    if not SNAPSHOT.exists():
        raise FileNotFoundError(f"Local ESMC-600M snapshot not found: {SNAPSHOT}")
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    model = AutoModel.from_pretrained(
        SNAPSHOT, local_files_only=True, dtype=torch.bfloat16
    ).eval().cuda()
    sequences = [aa_sequence_from_saprot_tokens(sequence) for sequence in frame["sequence"]]
    embeddings = []
    torch.set_grad_enabled(False)
    for start in range(0, len(sequences), batch_size):
        inputs = tokenizer(
            sequences[start : start + batch_size], padding=True, return_tensors="pt"
        )
        inputs = {key: value.cuda() for key, value in inputs.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = model(**inputs).last_hidden_state.float()
        mask = inputs["attention_mask"].bool()
        lengths = mask.sum(dim=1)
        mask[:, 0] = False
        mask[torch.arange(mask.size(0), device=mask.device), lengths - 1] = False
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        embeddings.append(pooled.cpu().numpy().astype(np.float32))
        if (start // batch_size + 1) % 100 == 0 or start + batch_size >= len(sequences):
            print(f"ESMC-600M: {min(start + batch_size, len(sequences)):,}/{len(sequences):,}", flush=True)
    result = np.concatenate(embeddings)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=result, genotypes=frame["genotype"].to_numpy())
    del model
    torch.cuda.empty_cache()
    return result


def run_learning_curves(args, frame, features, targets):
    output_dir = Path(args.output_dir)
    for target in targets:
        reports = {}
        for size in args.train_sizes:
            report, predictions = BENCHMARK.fit_and_evaluate(
                features, frame, target, args.seed, args.inactive_fraction, train_size=size
            )
            reports[str(size)] = report
            if size == max(args.train_sizes):
                predictions.to_csv(
                    output_dir / f"esmc_600m_tem1_{target}_{size}_test_predictions.csv", index=False
                )
            print(f"ESMC-600M TEM1 {target} train_size={size}: {json.dumps(report['test'])}")
        (output_dir / f"esmc_600m_tem1_{target}_learning_curve.json").write_text(
            json.dumps({"model": "Biohub/ESMC-600M", "target": target, "train_sizes": reports}, indent=2) + "\n"
        )


def prepare_frame(args, fasta, cif):
    wildtype = BENCHMARK.read_fasta(fasta)
    structure = BENCHMARK.get_struc_seq(args.foldseek, cif, ["A"], plddt_mask=True)["A"]
    if structure[0] != wildtype:
        raise ValueError("TEM1: CIF chain A sequence does not match FASTA")
    return BENCHMARK.load_dataset(args, wildtype, structure[2])


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--foldseek", default=str(FOLDSEEK_BIN))
    parser.add_argument("--assay-table", default=str(TEM1_RAW_CSV))
    parser.add_argument("--fasta", default=str(TEM1_TEMPERATURE_DIR / "TEM1_WT.fasta"))
    parser.add_argument("--cif", default=str(TEM1_TEMPERATURE_DIR / "tem1_wt_model.cif"))
    parser.add_argument("--temperature", type=float, default=35.0)
    parser.add_argument("--output-dir", default=str(OUTPUT_ROOT / "esmc_temperature_benchmark"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--inactive-fraction", type=float, default=0.20)
    parser.add_argument("--train-sizes", type=int, nargs="+", default=[1000, 2000, 4000, 8000, 16000])
    return parser.parse_args()


if __name__ == "__main__":
    arguments = get_args()
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tem1 = prepare_frame(arguments, arguments.fasta, arguments.cif)
    tem1_features = extract_embeddings(
        tem1, output_dir / "esmc_600m_tem1_embeddings.npz", arguments.batch_size
    )
    run_learning_curves(
        arguments, tem1, tem1_features,
        ["log10Km_median", "log10Vmax_median", "log10Cata"],
    )

"""Fair local ESMC 600M/6B comparison for the SaProt mutation benchmarks.

All data construction, activity sampling, train/validation/test splits, ridge
heads, and metrics are imported from the SaProt benchmark. ESMC is sequence
only, so it receives exactly the mutated amino-acid sequences used by SaProt
after its structure-aware tokenization step has validated the variant mapping.
"""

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
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


ESM_ROOT = Path(REPO_ROOT)
SAPROT_ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(SAPROT_ROOT))

SNAPSHOTS = {
    "600m": Path(ESMC600_SNAPSHOT),
    "6b": Path(ESMC6B_SNAPSHOT),
}


def load_saprot_benchmark_module():
    path = SAPROT_ROOT / "scripts" / "saprot_temperature_benchmark.py"
    spec = importlib.util.spec_from_file_location("saprot_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCHMARK = load_saprot_benchmark_module()


def aa_sequence_from_saprot_tokens(sequence):
    return "".join(token[0] for token in sequence.split())


def extract_embeddings(frame, model_size, cache_path, batch_size):
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        if data["genotypes"].tolist() == frame["genotype"].tolist():
            print(f"Using cached ESMC-{model_size} embeddings: {cache_path}")
            return data["embeddings"]

    snapshot = SNAPSHOTS[model_size]
    if not snapshot.exists():
        raise FileNotFoundError(f"Local ESMC-{model_size} snapshot not found: {snapshot}")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16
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
            print(f"ESMC-{model_size}: {min(start + batch_size, len(sequences)):,}/{len(sequences):,}", flush=True)
    result = np.concatenate(embeddings)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=result, genotypes=frame["genotype"].to_numpy())
    del model
    torch.cuda.empty_cache()
    return result


def run_learning_curves(args, model_size, protein, frame, features, targets):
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
                    output_dir / f"esmc_{model_size}_{protein}_{target}_{size}_test_predictions.csv", index=False
                )
            print(f"ESMC-{model_size} {protein} {target} train_size={size}: {json.dumps(report['test'])}")
        (output_dir / f"esmc_{model_size}_{protein}_{target}_learning_curve.json").write_text(
            json.dumps({"model": f"Biohub/ESMC-{model_size.upper()}", "target": target, "train_sizes": reports}, indent=2) + "\n"
        )


def fixed_16k_subset(frame, args):
    pool, validation, test = BENCHMARK.activity_split_indices(
        frame, args.seed, args.inactive_fraction
    )
    train = BENCHMARK.subsample_training_indices(
        frame, pool, 16000, args.inactive_fraction, args.seed
    )
    indices = np.concatenate([train, validation, test])
    return frame.loc[indices].reset_index(drop=True), len(train), len(validation), len(test)


def evaluate_fixed_16k(args, protein, frame, features, targets):
    train_end, valid_end = 16000, 16000 + (len(frame) - 16000) // 2
    train_idx = np.arange(train_end)
    valid_idx = np.arange(train_end, valid_end)
    test_idx = np.arange(valid_end, len(frame))
    for target in targets:
        y = frame[target].to_numpy(dtype=np.float32)
        model = BENCHMARK.make_pipeline(
            BENCHMARK.StandardScaler(),
            BENCHMARK.RidgeCV(alphas=np.logspace(-3, 4, 15), cv=5, scoring="neg_root_mean_squared_error"),
        )
        model.fit(features[train_idx], y[train_idx])
        predictions = model.predict(features)
        report = {
            "model": "Biohub/ESMC-6B",
            "target": target,
            "split": {"seed": args.seed, "train": len(train_idx), "validation": len(valid_idx), "test": len(test_idx), "activity_counts": {name: frame.iloc[idx]["activity"].value_counts().sort_index().to_dict() for name, idx in (("train", train_idx), ("validation", valid_idx), ("test", test_idx))}},
            "best_alpha": float(model[-1].alpha_),
            "validation": BENCHMARK.metrics(y[valid_idx], predictions[valid_idx]),
            "test": BENCHMARK.metrics(y[test_idx], predictions[test_idx]),
        }
        Path(args.output_dir, f"esmc_6b_{protein}_{target}_16k.json").write_text(json.dumps(report, indent=2) + "\n")


def prepare_frame(args, protein, fasta, cif):
    wildtype = BENCHMARK.read_fasta(fasta)
    structure = BENCHMARK.get_struc_seq(args.foldseek, cif, ["A"], plddt_mask=True)["A"]
    if structure[0] != wildtype:
        raise ValueError(f"{protein}: CIF chain A sequence does not match FASTA")
    return BENCHMARK.load_dataset(args, protein, wildtype, structure[2])


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=["600m", "6b"], default=["600m", "6b"])
    parser.add_argument("--foldseek", default=str(FOLDSEEK_BIN))
    parser.add_argument("--eyfp-table", default="/home/admin1/github/PLM/test_data/EYFP_TMP/YFP_fitness_Tm.tsv")
    parser.add_argument("--eyfp-fasta", default="/home/admin1/github/PLM/test_data/EYFP_TMP/WT-EYFP.fasta")
    parser.add_argument("--eyfp-cif", default="/home/admin1/github/PLM/test_data/EYFP_TMP/wt-eyfp_model.cif")
    parser.add_argument("--tem1-table", default="/home/admin1/github/PLM/test_data/temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv")
    parser.add_argument("--tem1-fasta", default="/home/admin1/github/PLM/test_data/temperature_TEM1_v2/TEM1_WT.fasta")
    parser.add_argument("--tem1-cif", default="/home/admin1/github/PLM/test_data/temperature_TEM1_v2/tem1_wt_model.cif")
    parser.add_argument("--output-dir", default="results/temperature_benchmark")
    parser.add_argument("--batch-size-600m", type=int, default=32)
    parser.add_argument("--batch-size-6b", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--inactive-fraction", type=float, default=0.20)
    parser.add_argument("--train-sizes", type=int, nargs="+", default=[1000, 2000, 4000, 8000, 16000])
    parser.add_argument("--six-b-16k-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = get_args()
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eyfp = prepare_frame(arguments, "eyfp", arguments.eyfp_fasta, arguments.eyfp_cif)
    tem1 = prepare_frame(arguments, "tem1", arguments.tem1_fasta, arguments.tem1_cif)
    for size in arguments.models:
        batch_size = arguments.batch_size_600m if size == "600m" else arguments.batch_size_6b
        if size == "6b" and arguments.six_b_16k_only:
            eyfp_subset, _, _, _ = fixed_16k_subset(eyfp, arguments)
            tem1_subset, _, _, _ = fixed_16k_subset(tem1, arguments)
            eyfp_features = extract_embeddings(eyfp_subset, size, output_dir / "esmc_6b_eyfp_16k_subset_embeddings.npz", batch_size)
            tem1_features = extract_embeddings(tem1_subset, size, output_dir / "esmc_6b_tem1_16k_subset_embeddings.npz", batch_size)
            evaluate_fixed_16k(arguments, "eyfp", eyfp_subset, eyfp_features, ["fitness", "adj_melting_temperature"])
            evaluate_fixed_16k(arguments, "tem1", tem1_subset, tem1_features, ["log10Km_median", "log10Vmax_median", "log10Cata"])
            continue
        eyfp_features = extract_embeddings(
            eyfp, size, output_dir / f"esmc_{size}_eyfp_embeddings.npz", batch_size
        )
        run_learning_curves(arguments, size, "eyfp", eyfp, eyfp_features, ["fitness", "adj_melting_temperature"])
        tem1_features = extract_embeddings(
            tem1, size, output_dir / f"esmc_{size}_tem1_embeddings.npz", batch_size
        )
        run_learning_curves(
            arguments, size, "tem1", tem1, tem1_features,
            ["log10Km_median", "log10Vmax_median", "log10Cata"],
        )

"""Shared SaProt-650M utilities for TEM-1 temperature-resolved kinetics.

The module converts the wild-type structure to SaProt AA+3Di tokens, applies
each genotype to the wild-type sequence, extracts frozen SaProt-650M
embeddings, and fits ridge regressors for one temperature of the assay. The
embedding extraction and metric helpers are reused by the pipeline scripts.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import (
    SCRIPTS_ROOT,
    FOLDSEEK_BIN,
    SAPROT_MODEL_DIR,
    TEM1_RAW_CSV,
    TEM1_TEMPERATURE_DIR,
)
sys.path.insert(0, str(SCRIPTS_ROOT))

import argparse
import json
import re

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import EsmModel, EsmTokenizer

from utils.foldseek_util import get_struc_seq


AA = set("ACDEFGHIKLMNPQRSTVWY")
TEM1_MUTATION = re.compile(r"^([A-Z])_(\d+)_([A-Z])$")


def read_fasta(path):
    return "".join(
        line.strip() for line in Path(path).read_text().splitlines() if not line.startswith(">")
    )


def parse_variant(genotype):
    if genotype == "wild-type":
        return []
    mutations = []
    for item in genotype.split(","):
        match = TEM1_MUTATION.fullmatch(item)
        if match is None:
            return None
        source, position, target = match.groups()
        if source not in AA or target not in AA:
            return None
        mutations.append((source, int(position), target))
    return mutations


def apply_mutations(wildtype, combined_sequence, mutations):
    tokens = [combined_sequence[i : i + 2] for i in range(0, len(combined_sequence), 2)]
    if len(tokens) != len(wildtype):
        raise ValueError("Wild-type and structure-aware sequence lengths differ")
    for source, position, target in mutations:
        if position < 1 or position > len(wildtype) or wildtype[position - 1] != source:
            return None
        tokens[position - 1] = target + tokens[position - 1][1]
    return " ".join(tokens)


def infer_position_offset(frame, wildtype):
    """Infer a constant library-to-FASTA residue-number offset from source AAs."""
    best_offset, best_matches = 0, -1
    for offset in range(-30, 31):
        matches = 0
        for genotype in frame["genotype"]:
            mutations = parse_variant(genotype)
            if mutations is None:
                continue
            for source, position, _ in mutations:
                index = position + offset - 1
                matches += 0 <= index < len(wildtype) and wildtype[index] == source
        if matches > best_matches:
            best_offset, best_matches = offset, matches
    return best_offset, best_matches


def load_dataset(args, wildtype, combined_sequence):
    frame = pd.read_csv(args.assay_table)
    frame = frame[frame["Temperature"] == args.temperature].copy()

    position_offset, source_matches = infer_position_offset(frame, wildtype)
    print(
        f"TEM1: inferred library-to-FASTA position offset {position_offset:+d} "
        f"({source_matches:,} source-AA matches)"
    )

    rows = []
    skipped = 0
    for record in frame.itertuples(index=False):
        genotype = record.genotype
        mutations = parse_variant(genotype)
        if mutations is not None:
            mutations = [
                (source, position + position_offset, target)
                for source, position, target in mutations
            ]
        sequence = None if mutations is None else apply_mutations(wildtype, combined_sequence, mutations)
        if sequence is None:
            skipped += 1
            continue
        row = {
            "genotype": genotype,
            "sequence": sequence,
            "mutation_count": len(mutations),
            "activity": "active" if record.Sample == "Active" else "inactive",
        }
        for target in ("log10Km_median", "log10Vmax_median", "log10Cata"):
            value = getattr(record, target)
            if pd.notna(value):
                row[target] = float(value)
        rows.append(row)
    result = pd.DataFrame(rows)
    print(f"TEM1: retained {len(result):,} variants; skipped {skipped:,} invalid/non-substitution rows")
    return result


def extract_embeddings(frame, model_path, cache_path, batch_size):
    cache_path = Path(cache_path)
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        cached_genotypes = data["genotypes"].tolist()
        if cached_genotypes == frame["genotype"].tolist():
            print(f"Using cached embeddings: {cache_path}")
            return data["embeddings"]
        print("Embedding cache does not match this dataset; regenerating.")

    tokenizer = EsmTokenizer.from_pretrained(model_path)
    model = EsmModel.from_pretrained(model_path).eval().cuda().half()
    embeddings = []
    torch.set_grad_enabled(False)
    sequences = frame["sequence"].tolist()
    for start in range(0, len(sequences), batch_size):
        batch = tokenizer(sequences[start : start + batch_size], return_tensors="pt", padding=True)
        batch = {key: value.cuda() for key, value in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            hidden = model(**batch).last_hidden_state.float()
        mask = batch["attention_mask"].bool()
        lengths = mask.sum(dim=1)
        # Exclude the BOS and EOS tokens from mean pooling.
        mask[:, 0] = False
        mask[torch.arange(mask.size(0), device=mask.device), lengths - 1] = False
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        embeddings.append(pooled.cpu().numpy().astype(np.float32))
        if (start // batch_size + 1) % 100 == 0 or start + batch_size >= len(sequences):
            print(f"Embedded {min(start + batch_size, len(sequences)):,}/{len(sequences):,}", flush=True)
    embeddings = np.concatenate(embeddings)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=embeddings, genotypes=frame["genotype"].to_numpy())
    return embeddings


def metrics(y_true, prediction):
    return {
        "n": int(len(y_true)),
        "spearman": float(spearmanr(y_true, prediction).statistic),
        "rmse": float(root_mean_squared_error(y_true, prediction)),
        "mae": float(mean_absolute_error(y_true, prediction)),
    }


def activity_split_indices(frame, seed, inactive_fraction):
    """Create an 80/20-style activity pool, then stratify its three splits."""
    if not 0 < inactive_fraction < 0.5:
        raise ValueError("inactive_fraction must be between 0 and 0.5")
    rng = np.random.default_rng(seed)
    active = frame.index[frame["activity"].eq("active")].to_numpy()
    inactive = frame.index[frame["activity"].eq("inactive")].to_numpy()
    if not len(active) or not len(inactive):
        raise ValueError("Both active and inactive variants are required")
    max_inactive_from_active = int(np.floor(len(active) * inactive_fraction / (1 - inactive_fraction)))
    inactive_count = min(len(inactive), max_inactive_from_active)
    active_count = int(round(inactive_count * (1 - inactive_fraction) / inactive_fraction))
    active_count = min(active_count, len(active))
    chosen = np.concatenate(
        [
            rng.choice(active, active_count, replace=False),
            rng.choice(inactive, inactive_count, replace=False),
        ]
    )
    labels = frame.loc[chosen, "activity"].to_numpy()
    train_index, heldout_index = train_test_split(
        chosen, test_size=0.30, random_state=seed, stratify=labels
    )
    valid_index, test_index = train_test_split(
        heldout_index,
        test_size=0.50,
        random_state=seed,
        stratify=frame.loc[heldout_index, "activity"].to_numpy(),
    )
    return train_index, valid_index, test_index


def subsample_training_indices(frame, train_index, size, inactive_fraction, seed):
    if size > len(train_index):
        raise ValueError(f"Requested train size {size} exceeds available pool {len(train_index)}")
    inactive_count = int(round(size * inactive_fraction))
    active_count = size - inactive_count
    rng = np.random.default_rng(seed + size)
    active = train_index[frame.loc[train_index, "activity"].to_numpy() == "active"]
    inactive = train_index[frame.loc[train_index, "activity"].to_numpy() == "inactive"]
    if active_count > len(active) or inactive_count > len(inactive):
        raise ValueError("Requested train-size class composition is not available")
    return np.concatenate(
        [
            rng.choice(active, active_count, replace=False),
            rng.choice(inactive, inactive_count, replace=False),
        ]
    )


def fit_and_evaluate(features, frame, target, seed, inactive_fraction, train_size=None):
    train_index, valid_index, test_index = activity_split_indices(frame, seed, inactive_fraction)
    full_train_size = len(train_index)
    if train_size is not None:
        train_index = subsample_training_indices(
            frame, train_index, train_size, inactive_fraction, seed
        )
    y = frame[target].to_numpy(dtype=np.float32)
    model = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 4, 15), cv=5, scoring="neg_root_mean_squared_error"),
    )
    model.fit(features[train_index], y[train_index])
    predictions = model.predict(features)
    report = {
        "target": target,
        "split": {
            "seed": seed,
            "train": int(len(train_index)),
            "available_train_pool": int(full_train_size),
            "validation": int(len(valid_index)),
            "test": int(len(test_index)),
            "inactive_fraction_target": inactive_fraction,
            "activity_counts": {
                split: frame.loc[index, "activity"].value_counts().sort_index().to_dict()
                for split, index in (
                    ("train", train_index),
                    ("validation", valid_index),
                    ("test", test_index),
                )
            },
        },
        "best_alpha": float(model[-1].alpha_),
        "validation": metrics(y[valid_index], predictions[valid_index]),
        "test": metrics(y[test_index], predictions[test_index]),
        "test_by_mutation_count": {},
        "test_by_activity": {},
    }
    for count in sorted(frame.iloc[test_index]["mutation_count"].unique()):
        group = test_index[frame.iloc[test_index]["mutation_count"].to_numpy() == count]
        if len(group) >= 20:
            report["test_by_mutation_count"][str(int(count))] = metrics(y[group], predictions[group])
    for activity in ("active", "inactive"):
        group = test_index[frame.loc[test_index, "activity"].to_numpy() == activity]
        report["test_by_activity"][activity] = metrics(y[group], predictions[group])
    return report, pd.DataFrame(
        {
            "genotype": frame.loc[test_index, "genotype"],
            "target": y[test_index],
            "prediction": predictions[test_index],
            "mutation_count": frame.loc[test_index, "mutation_count"],
            "activity": frame.loc[test_index, "activity"],
        }
    )


def run_protein(args, fasta, cif, targets):
    wildtype = read_fasta(fasta)
    structure_data = get_struc_seq(args.foldseek, cif, ["A"], plddt_mask=True)
    structure_sequence, _, combined_sequence = structure_data["A"]
    if structure_sequence != wildtype:
        raise ValueError("CIF chain A sequence does not match its FASTA")
    frame = load_dataset(args, wildtype, combined_sequence)
    cache = Path(args.output_dir) / "tem1_saprot650m_embeddings.npz"
    features = extract_embeddings(frame, args.model_path, cache, args.batch_size)
    for target in targets:
        usable = frame[target].notna().to_numpy()
        report, predictions = fit_and_evaluate(
            features[usable],
            frame.loc[usable].reset_index(drop=True),
            target,
            args.seed,
            args.inactive_fraction,
        )
        prefix = Path(args.output_dir) / f"tem1_{target}"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        predictions.to_csv(prefix.parent / f"{prefix.name}_test_predictions.csv", index=False)
        print(json.dumps(report, indent=2))
    return frame, features


def run_learning_curves(args, frame, features, targets):
    """Fit every target at fixed training sizes on one common 80/20 split."""
    output_dir = Path(args.output_dir)
    for target in targets:
        reports = {}
        for size in args.fitness_train_sizes:
            report, predictions = fit_and_evaluate(
                features, frame, target, args.seed, args.inactive_fraction, train_size=size
            )
            reports[str(size)] = report
            if size == max(args.fitness_train_sizes):
                predictions.to_csv(
                    output_dir / f"tem1_{target}_{size}_test_predictions.csv", index=False
                )
            print(f"TEM1 {target} train_size={size}: {json.dumps(report['test'])}")
        output = output_dir / f"tem1_{target}_learning_curve.json"
        output.write_text(json.dumps({"target": target, "train_sizes": reports}, indent=2) + "\n")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=str(SAPROT_MODEL_DIR))
    parser.add_argument("--foldseek", default=str(FOLDSEEK_BIN))
    parser.add_argument("--assay-table", default=str(TEM1_RAW_CSV))
    parser.add_argument("--fasta", default=str(TEM1_TEMPERATURE_DIR / "TEM1_WT.fasta"))
    parser.add_argument("--cif", default=str(TEM1_TEMPERATURE_DIR / "tem1_wt_model.cif"))
    parser.add_argument("--temperature", type=float, default=35.0)
    parser.add_argument("--output-dir", default="output/saprot_temperature_benchmark")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--inactive-fraction", type=float, default=0.20)
    parser.add_argument("--fitness-train-sizes", type=int, nargs="+", default=[1000, 2000, 4000, 8000, 16000])
    return parser.parse_args()


if __name__ == "__main__":
    arguments = get_args()
    targets = ["log10Km_median", "log10Vmax_median", "log10Cata"]
    tem1_frame, tem1_features = run_protein(arguments, arguments.fasta, arguments.cif, targets)
    run_learning_curves(arguments, tem1_frame, tem1_features, targets)

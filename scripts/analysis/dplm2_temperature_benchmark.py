"""Fair DPLM-2 650M comparison for the SaProt temperature benchmarks.

This script imports the SaProt benchmark's data construction and evaluation
functions. Consequently, mutation mapping, 80/20 activity sampling, random
seed, train sizes, RidgeCV head, and metrics are identical; only the frozen
pretrained embedding model changes to DPLM-2 650M.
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


DPLM_ROOT = Path(REPO_ROOT) / "vendor" / "byprot"
SAPROT_ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(DPLM_ROOT / "src"))
sys.path.insert(0, str(SAPROT_ROOT))

from byprot.models.dplm2 import MultimodalDiffusionProteinLanguageModel as DPLM2
from byprot.models.utils import get_struct_tokenizer
from byprot.utils import recursive_to
from byprot.datamodules.pdb_dataset.pdb_datamodule import collate_fn
from byprot.utils.protein.tokenize_pdb import load_from_pdb


def load_saprot_benchmark_module():
    path = SAPROT_ROOT / "scripts" / "saprot_temperature_benchmark.py"
    spec = importlib.util.spec_from_file_location("saprot_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCHMARK = load_saprot_benchmark_module()


def structure_token_string(pdb_path, struct_tokenizer):
    features = load_from_pdb(pdb_path, process_chain=struct_tokenizer.process_chain)
    batch = collate_fn([features])
    batch = recursive_to(batch, next(struct_tokenizer.parameters()).device)
    struct_ids = struct_tokenizer.tokenize(
        batch["all_atom_positions"], batch["res_mask"], batch["seq_length"]
    )
    return struct_tokenizer.struct_ids_to_seq(struct_ids.cpu().tolist()[0])


def aa_sequence_from_saprot_tokens(sequence):
    return "".join(token[0] for token in sequence.split())


def extract_embeddings(frame, model, struct_tokens, cache_path, batch_size):
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        if data["genotypes"].tolist() == frame["genotype"].tolist():
            print(f"Using cached DPLM-2 embeddings: {cache_path}")
            return data["embeddings"]

    tokenizer = model.tokenizer
    device = next(model.parameters()).device
    aa_sequences = [aa_sequence_from_saprot_tokens(seq) for seq in frame["sequence"]]
    struct_text = tokenizer.struct_cls_token + "".join(struct_tokens.split(",")) + tokenizer.struct_eos_token
    struct_inputs = tokenizer(struct_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    embeddings = []
    torch.set_grad_enabled(False)
    for start in range(0, len(aa_sequences), batch_size):
        aa_texts = [
            tokenizer.aa_cls_token + sequence + tokenizer.aa_eos_token
            for sequence in aa_sequences[start : start + batch_size]
        ]
        aa_inputs = tokenizer(
            aa_texts, add_special_tokens=False, padding=True, return_tensors="pt"
        )["input_ids"].to(device)
        structs = struct_inputs.expand(aa_inputs.size(0), -1).to(device)
        input_ids = torch.cat([structs, aa_inputs], dim=1)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            hidden = model(input_ids=input_ids)["last_hidden_state"].float()
        struct_length = structs.size(1)
        aa_length = aa_inputs.size(1) - 2
        pooled = hidden[:, struct_length + 1 : struct_length + 1 + aa_length].mean(dim=1)
        embeddings.append(pooled.cpu().numpy().astype(np.float32))
        if (start // batch_size + 1) % 100 == 0 or start + batch_size >= len(aa_sequences):
            print(f"Embedded {min(start + batch_size, len(aa_sequences)):,}/{len(aa_sequences):,}", flush=True)
    result = np.concatenate(embeddings)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=result, genotypes=frame["genotype"].to_numpy())
    return result


def run_learning_curves(args, protein, frame, features, targets):
    output_dir = Path(args.output_dir)
    for target in targets:
        reports = {}
        for size in args.train_sizes:
            report, predictions = BENCHMARK.fit_and_evaluate(
                features, frame, target, args.seed, args.inactive_fraction, train_size=size
            )
            reports[str(size)] = report
            if size == max(args.train_sizes):
                predictions.to_csv(output_dir / f"dplm2_{protein}_{target}_{size}_test_predictions.csv", index=False)
            print(f"DPLM-2 {protein} {target} train_size={size}: {json.dumps(report['test'])}")
        (output_dir / f"dplm2_{protein}_{target}_learning_curve.json").write_text(
            json.dumps({"model": "airkingbd/dplm2_650m", "target": target, "train_sizes": reports}, indent=2) + "\n"
        )


def prepare_frame(args, protein, fasta, cif):
    wildtype = BENCHMARK.read_fasta(fasta)
    structure = BENCHMARK.get_struc_seq(args.foldseek, cif, ["A"], plddt_mask=True)["A"]
    if structure[0] != wildtype:
        raise ValueError(f"{protein}: CIF chain A sequence does not match FASTA")
    return BENCHMARK.load_dataset(args, protein, wildtype, structure[2])


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="airkingbd/dplm2_650m")
    parser.add_argument("--foldseek", default=str(FOLDSEEK_BIN))
    parser.add_argument("--eyfp-table", default="/home/admin1/github/PLM/test_data/EYFP_TMP/YFP_fitness_Tm.tsv")
    parser.add_argument("--eyfp-fasta", default="/home/admin1/github/PLM/test_data/EYFP_TMP/WT-EYFP.fasta")
    parser.add_argument("--eyfp-cif", default="/home/admin1/github/PLM/test_data/EYFP_TMP/wt-eyfp_model.cif")
    parser.add_argument("--eyfp-pdb", default="results/temperature_benchmark/structures/eyfp_chain_a.pdb")
    parser.add_argument("--tem1-table", default="/home/admin1/github/PLM/test_data/temperature_TEM1_v2/KV_g_filtered_30_delete2p_forAI.csv")
    parser.add_argument("--tem1-fasta", default="/home/admin1/github/PLM/test_data/temperature_TEM1_v2/TEM1_WT.fasta")
    parser.add_argument("--tem1-cif", default="/home/admin1/github/PLM/test_data/temperature_TEM1_v2/tem1_wt_model.cif")
    parser.add_argument("--tem1-pdb", default="results/temperature_benchmark/structures/tem1_chain_a.pdb")
    parser.add_argument("--output-dir", default="results/temperature_benchmark")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--inactive-fraction", type=float, default=0.20)
    parser.add_argument("--train-sizes", type=int, nargs="+", default=[1000, 2000, 4000, 8000, 16000])
    return parser.parse_args()


if __name__ == "__main__":
    arguments = get_args()
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = DPLM2.from_pretrained(arguments.model_name).eval().cuda().half()
    struct_tokenizer = get_struct_tokenizer().eval().cuda()
    eyfp = prepare_frame(arguments, "eyfp", arguments.eyfp_fasta, arguments.eyfp_cif)
    eyfp_tokens = structure_token_string(arguments.eyfp_pdb, struct_tokenizer)
    eyfp_features = extract_embeddings(
        eyfp, model, eyfp_tokens, output_dir / "dplm2_eyfp_650m_embeddings.npz", arguments.batch_size
    )
    run_learning_curves(arguments, "eyfp", eyfp, eyfp_features, ["fitness", "adj_melting_temperature"])
    tem1 = prepare_frame(arguments, "tem1", arguments.tem1_fasta, arguments.tem1_cif)
    tem1_tokens = structure_token_string(arguments.tem1_pdb, struct_tokenizer)
    tem1_features = extract_embeddings(
        tem1, model, tem1_tokens, output_dir / "dplm2_tem1_650m_embeddings.npz", arguments.batch_size
    )
    run_learning_curves(
        arguments, "tem1", tem1, tem1_features,
        ["log10Km_median", "log10Vmax_median", "log10Cata"],
    )

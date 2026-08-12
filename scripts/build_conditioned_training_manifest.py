"""Build deterministic, model-independent splits for all conditioned assays."""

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

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(PLM_ROOT)
sys.path.insert(0, str(Path(REPO_ROOT)))

from saprot_temperature_benchmark import read_fasta
from utils.foldseek_util import get_struc_seq

DATA = ROOT / "test_data/conditioned_plm_benchmarks_v1"
OUT = OUTPUT_ROOT / "conditioned_training"
SIZES = [1000, 2000, 4000, 8000]
SPLIT_SIZES = {"EYFP": (3459, 3459), "TEM1": (4861, 4861)}
AA = set("ACDEFGHIKLMNPQRSTVWY")


def seed_for(task):
    return int(hashlib.sha256(task.encode()).hexdigest()[:8], 16)


def parse_mutations(genotype):
    if genotype == "wild-type":
        return []
    result = []
    for item in genotype.split(","):
        match = re.fullmatch(r"([A-Z])_?(\d+)_?([A-Z])", item)
        if not match or match.group(1) not in AA or match.group(3) not in AA:
            return None
        result.append((match.group(1), int(match.group(2)), match.group(3)))
    return result


def infer_offset(genotypes, wt):
    parsed = [parse_mutations(value) for value in genotypes]
    best = (0, -1)
    for offset in range(-30, 31):
        score = sum(0 <= pos + offset - 1 < len(wt) and wt[pos + offset - 1] == src for muts in parsed if muts for src, pos, _ in muts)
        if score > best[1]:
            best = (offset, score)
    return best[0]


def encode_variants(frame, protein, wt, structure):
    offset = infer_offset(frame.genotype, wt)
    structure_tokens = [structure[i : i + 2] for i in range(0, len(structure), 2)]
    rows = []
    for record in frame.itertuples(index=False):
        muts = parse_mutations(record.genotype)
        if muts is None:
            continue
        aa = list(wt)
        tokens = structure_tokens.copy()
        valid = True
        for src, pos, dst in muts:
            idx = pos + offset - 1
            if not 0 <= idx < len(wt) or wt[idx] != src:
                valid = False
                break
            aa[idx] = dst
            tokens[idx] = dst + tokens[idx][1]
        if valid:
            variant_id = hashlib.sha256((protein + "|" + "".join(aa)).encode()).hexdigest()[:20]
            rows.append({**record._asdict(), "variant_id": variant_id, "aa_sequence": "".join(aa), "saprot_sequence": " ".join(tokens), "position_offset": offset})
    return pd.DataFrame(rows)


def balanced_take(frame, task, protein, has_activity):
    rng = np.random.default_rng(seed_for(task))
    n_valid, n_test = SPLIT_SIZES[protein]
    if has_activity:
        active = frame.index[frame.activity.eq("active")].to_numpy()
        inactive = frame.index[frame.activity.eq("inactive")].to_numpy()
        remaining_count = len(frame) - 8000
        n_valid = n_test = min(n_valid, n_test, remaining_count // 2)
        required = 8000 + n_valid + n_test
        inactive_n = min(required - int(required * 0.8), len(inactive))
        active_n = required - inactive_n
        if len(active) < active_n or len(inactive) < inactive_n:
            raise ValueError(f"{task}: insufficient active/inactive rows")
        active, inactive = rng.choice(active, active_n, False), rng.choice(inactive, inactive_n, False)
        rng.shuffle(active); rng.shuffle(inactive)
        train = []
        a0 = i0 = 0
        for endpoint in SIZES:
            inn = round(endpoint * inactive_n / required)
            an = endpoint - inn
            block = np.concatenate([active[a0:an], inactive[i0:inn]])
            rng.shuffle(block); train.extend(block.tolist()); a0, i0 = an, inn
        remaining = np.concatenate([active[a0:], inactive[i0:]])
        rng.shuffle(remaining)
    else:
        remaining_count = len(frame) - 8000
        if remaining_count < 400:
            raise ValueError(f"{task}: insufficient rows for 8k train plus holdout")
        n_valid = n_test = min(n_valid, n_test, remaining_count // 2)
        required = 8000 + n_valid + n_test
        chosen = rng.choice(frame.index.to_numpy(), required, False)
        train, remaining = chosen[:8000].tolist(), chosen[8000:]
    validation, test = remaining[:n_valid], remaining[n_valid:n_valid + n_test]
    selected = frame.loc[list(train) + list(validation) + list(test)].copy()
    selected["split"] = ["train"] * 8000 + ["validation"] * n_valid + ["test"] * n_test
    selected["train_rank"] = list(range(1, 8001)) + [np.nan] * (n_valid + n_test)
    return selected


def task_frames():
    ph = pd.read_csv(DATA / "EYFP_pH_fitness_long.csv").rename(columns={"value": "label"})
    ph["activity"] = np.where(ph.label <= 0, "inactive", "active")
    for cond, frame in ph.groupby("condition_value"):
        yield f"EYFP_pH_{cond:g}_fitness", "EYFP", frame, True
    et = pd.read_csv(DATA / "EYFP_temperature_fitness_long.csv").rename(columns={"value": "label"})
    et = et[et.adj_melting_temperature.notna()].copy()
    et["activity"] = np.where(et.label < -1.95, "inactive", "active")
    for cond, frame in et.groupby("condition_value"):
        yield f"EYFP_temp_{cond:g}_fitness", "EYFP", frame, True
    tt = pd.read_csv(DATA / "TEM1_temperature_kinetics_long.csv").rename(columns={"value": "label", "Sample": "activity"})
    tt.activity = tt.activity.str.lower()
    for (cond, target), frame in tt.groupby(["condition_value", "target"]):
        yield f"TEM1_temp_{cond:g}_{target}", "TEM1", frame, True
    tm = pd.read_csv(DATA / "TEM1_metal_kinetics_long.csv").rename(columns={"value": "label"})
    for (cond, target), frame in tm.groupby(["condition_value", "target"]):
        yield f"TEM1_metal_{cond}_{target}", "TEM1", frame, False


def main():
    refs = {}
    for protein, folder, fasta, cif in (("EYFP", "EYFP_pH_v1", "WT-EYFP.fasta", "wt-eyfp_model.cif"), ("TEM1", "TEM1_metal_v1", "TEM1_WT.fasta", "tem1_wt_model.cif")):
        wt = read_fasta(ROOT / f"test_data/{folder}/{fasta}")
        structure = get_struc_seq(str(FOLDSEEK_BIN), str(ROOT / f"test_data/{folder}/{cif}"), ["A"], plddt_mask=True)["A"]
        refs[protein] = (wt, structure[2])
    outputs, summary = [], []
    for task, protein, frame, has_activity in task_frames():
        if task.startswith("TEM1_metal_"):
            continue
        encoded = encode_variants(frame, protein, *refs[protein])
        selected = balanced_take(encoded, task, protein, has_activity)
        selected["task"] = task; selected["protein"] = protein
        outputs.append(selected)
        summary.append({"task": task, "protein": protein, "rows": len(selected), "unique_variants": selected.variant_id.nunique()})
    metal_v2_path = OUT / "metal_v2/manifest.csv.gz"
    if not metal_v2_path.exists():
        raise FileNotFoundError("Run prepare_tem1_metal_v2_benchmark.py before rebuilding the global manifest")
    metal_v2 = pd.read_csv(metal_v2_path, low_memory=False)
    outputs.append(metal_v2)
    for task, selected in metal_v2.groupby("task"):
        summary.append({"task": task, "protein": "TEM1", "rows": len(selected), "unique_variants": selected.variant_id.nunique()})
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.concat(outputs, ignore_index=True)
    manifest.to_csv(OUT / "conditioned_training_manifest.csv.gz", index=False, compression="gzip")
    pd.DataFrame(summary).to_csv(OUT / "task_summary.csv", index=False)
    unique = manifest[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id")
    unique.to_csv(OUT / "unique_variants.csv.gz", index=False, compression="gzip")
    (OUT / "metadata.json").write_text(json.dumps({"training_sizes": SIZES, "tasks": len(summary), "manifest_rows": len(manifest), "unique_variants": len(unique)}, indent=2) + "\n")
    print(json.dumps({"tasks": len(summary), "rows": len(manifest), "unique_variants": len(unique)}))


if __name__ == "__main__":
    main()

"""Build the deterministic, model-independent train/validation/test split.

Every temperature and kinetic target is split separately with a seed derived
from the task name. The split is sequence-disjoint per task, balanced between
active and inactive variants for the training block, and shared by every model
so that comparisons are paired.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import (
    REPO_ROOT,
    SCRIPTS_ROOT,
    CONDITIONED_ROOT,
    FOLDSEEK_BIN,
    TEM1_TEMPERATURE_DIR,
    TEM1_LONG_CSV,
)
sys.path.insert(0, str(SCRIPTS_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import hashlib
import json
import re

import numpy as np
import pandas as pd

from saprot_temperature_benchmark import read_fasta
from utils.foldseek_util import get_struc_seq

SIZES = [1000, 2000, 4000, 8000]
SPLIT_SIZES = (4861, 4861)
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
        score = sum(
            0 <= pos + offset - 1 < len(wt) and wt[pos + offset - 1] == src
            for muts in parsed
            if muts
            for src, pos, _ in muts
        )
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
            variant_id = hashlib.sha256(
                (protein + "|" + "".join(aa)).encode()
            ).hexdigest()[:20]
            rows.append(
                {
                    **record._asdict(),
                    "variant_id": variant_id,
                    "aa_sequence": "".join(aa),
                    "saprot_sequence": " ".join(tokens),
                    "position_offset": offset,
                }
            )
    return pd.DataFrame(rows)


def balanced_take(frame, task):
    rng = np.random.default_rng(seed_for(task))
    n_valid, n_test = SPLIT_SIZES
    active = frame.index[frame.activity.eq("active")].to_numpy()
    inactive = frame.index[frame.activity.eq("inactive")].to_numpy()
    remaining_count = len(frame) - 8000
    n_valid = n_test = min(n_valid, n_test, remaining_count // 2)
    required = 8000 + n_valid + n_test
    inactive_n = min(required - int(required * 0.8), len(inactive))
    active_n = required - inactive_n
    if len(active) < active_n or len(inactive) < inactive_n:
        raise ValueError(f"{task}: insufficient active/inactive rows")
    active = rng.choice(active, active_n, False)
    inactive = rng.choice(inactive, inactive_n, False)
    rng.shuffle(active)
    rng.shuffle(inactive)
    train = []
    a0 = i0 = 0
    for endpoint in SIZES:
        inn = round(endpoint * inactive_n / required)
        an = endpoint - inn
        block = np.concatenate([active[a0:an], inactive[i0:inn]])
        rng.shuffle(block)
        train.extend(block.tolist())
        a0, i0 = an, inn
    remaining = np.concatenate([active[a0:], inactive[i0:]])
    rng.shuffle(remaining)
    validation, test = remaining[:n_valid], remaining[n_valid : n_valid + n_test]
    selected = frame.loc[list(train) + list(validation) + list(test)].copy()
    selected["split"] = ["train"] * 8000 + ["validation"] * n_valid + ["test"] * n_test
    selected["train_rank"] = list(range(1, 8001)) + [np.nan] * (n_valid + n_test)
    return selected


def task_frames():
    long_table = pd.read_csv(TEM1_LONG_CSV).rename(
        columns={"value": "label", "Sample": "activity"}
    )
    long_table.activity = long_table.activity.str.lower()
    for (temperature, target), frame in long_table.groupby(["condition_value", "target"]):
        yield f"TEM1_temp_{temperature:g}_{target}", frame


def main():
    wt = read_fasta(TEM1_TEMPERATURE_DIR / "TEM1_WT.fasta")
    structure = get_struc_seq(
        str(FOLDSEEK_BIN), str(TEM1_TEMPERATURE_DIR / "tem1_wt_model.cif"), ["A"], plddt_mask=True
    )["A"]
    reference = (wt, structure[2])

    outputs, summary = [], []
    for task, frame in task_frames():
        encoded = encode_variants(frame, "TEM1", *reference)
        selected = balanced_take(encoded, task)
        selected["task"] = task
        selected["protein"] = "TEM1"
        outputs.append(selected)
        summary.append(
            {
                "task": task,
                "protein": "TEM1",
                "rows": len(selected),
                "unique_variants": selected.variant_id.nunique(),
            }
        )

    CONDITIONED_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = pd.concat(outputs, ignore_index=True)
    manifest.to_csv(
        CONDITIONED_ROOT / "conditioned_training_manifest.csv.gz",
        index=False,
        compression="gzip",
    )
    pd.DataFrame(summary).to_csv(CONDITIONED_ROOT / "task_summary.csv", index=False)
    unique = manifest[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates(
        "variant_id"
    )
    unique.to_csv(
        CONDITIONED_ROOT / "unique_variants.csv.gz", index=False, compression="gzip"
    )
    (CONDITIONED_ROOT / "metadata.json").write_text(
        json.dumps(
            {
                "training_sizes": SIZES,
                "tasks": len(summary),
                "manifest_rows": len(manifest),
                "unique_variants": len(unique),
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"tasks": len(summary), "rows": len(manifest), "unique_variants": len(unique)}))


if __name__ == "__main__":
    main()

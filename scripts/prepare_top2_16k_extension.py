"""Extend eligible temperature tasks to 16k without changing holdout sets."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paths import (
    REPO_ROOT,
    SCRIPTS_ROOT,
    CONDITIONED_ROOT,
    FOLDSEEK_BIN,
    TEM1_TEMPERATURE_DIR,
)
sys.path.insert(0, str(SCRIPTS_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from build_training_manifest import encode_variants, seed_for, task_frames
from saprot_temperature_benchmark import read_fasta
from utils.foldseek_util import get_struc_seq


OUT = CONDITIONED_ROOT / "top2_16k"


def reference():
    wt = read_fasta(TEM1_TEMPERATURE_DIR / "TEM1_WT.fasta")
    structure = get_struc_seq(
        str(FOLDSEEK_BIN),
        str(TEM1_TEMPERATURE_DIR / "tem1_wt_model.cif"),
        ["A"],
        plddt_mask=True,
    )["A"][2]
    return wt, structure


def top2_models():
    results = pd.read_csv(CONDITIONED_ROOT / "results/all_conditioned_models_all_sizes.csv")
    eight = results[results.train_size.eq(8000)].sort_values(
        ["task", "validation_spearman"], ascending=[True, False]
    )
    rows = []
    for task, frame in eight.groupby("task", sort=True):
        for rank, record in enumerate(frame.head(2).itertuples(index=False), start=1):
            rows.append(
                {
                    "task": task,
                    "model_rank_8k": rank,
                    "model": record.model,
                    "validation_spearman_8k": record.validation_spearman,
                    "validation_rmse_8k": record.validation_rmse,
                    "validation_mae_8k": record.validation_mae,
                }
            )
    return pd.DataFrame(rows)


def raw_availability(frame, old):
    available = frame[~frame.genotype.astype(str).isin(set(old.genotype.astype(str)))]
    counts = available.activity.value_counts()
    return len(available), int(counts.get("active", 0)), int(counts.get("inactive", 0))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(CONDITIONED_ROOT / "conditioned_training_manifest.csv.gz", low_memory=False)
    wt, structure = reference()
    extensions = []
    feasibility = []

    for task, frame in task_frames():
        old = manifest[manifest.task.eq(task)]
        if old.empty:
            continue
        available_rows, raw_active, raw_inactive = raw_availability(frame, old)
        raw_possible = raw_active >= 6400 and raw_inactive >= 1600
        encoded_active = encoded_inactive = 0
        reason = "eligible"
        if not raw_possible:
            limiting = "active" if raw_active < 6400 else "inactive"
            reason = f"insufficient unused {limiting} variants for an additional balanced 8k"
            eligible = False
        else:
            encoded = encode_variants(frame, "TEM1", wt, structure)
            encoded = encoded[~encoded.variant_id.isin(set(old.variant_id))].drop_duplicates("variant_id")
            counts = encoded.activity.value_counts()
            encoded_active = int(counts.get("active", 0))
            encoded_inactive = int(counts.get("inactive", 0))
            eligible = encoded_active >= 6400 and encoded_inactive >= 1600
            if not eligible:
                reason = "insufficient encodable variants after WT/source-residue validation"
            else:
                rng = np.random.default_rng(seed_for(task + "_16k_extension"))
                active = rng.choice(encoded.index[encoded.activity.eq("active")], 6400, replace=False)
                inactive = rng.choice(encoded.index[encoded.activity.eq("inactive")], 1600, replace=False)
                chosen = np.concatenate([active, inactive])
                rng.shuffle(chosen)
                extension = encoded.loc[chosen].copy()
                extension["split"] = "train"
                extension["train_rank"] = np.arange(8001, 16001)
                extension["task"] = task
                extension["protein"] = "TEM1"
                extensions.append(extension)
        feasibility.append(
            {
                "task": task,
                "protein": "TEM1",
                "available_raw_rows": available_rows,
                "available_raw_active": raw_active,
                "available_raw_inactive": raw_inactive,
                "available_encoded_active": encoded_active,
                "available_encoded_inactive": encoded_inactive,
                "can_expand_to_16k": eligible,
                "selected_train_size": 16000 if eligible else 8000,
                "reason": reason,
            }
        )

    extended = pd.concat([manifest] + extensions, ignore_index=True, sort=False)
    feasibility = pd.DataFrame(feasibility)
    top2 = top2_models().merge(
        feasibility[["task", "protein", "can_expand_to_16k", "selected_train_size", "reason"]],
        on="task",
        how="left",
    )
    unique = extended[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id")
    extended.to_csv(OUT / "conditioned_training_manifest_16k.csv.gz", index=False, compression="gzip")
    unique.to_csv(OUT / "unique_variants_16k.csv.gz", index=False, compression="gzip")
    feasibility.to_csv(OUT / "task_16k_feasibility.csv", index=False)
    top2.to_csv(OUT / "task_top2_models.csv", index=False)

    for task, frame in extended.groupby("task"):
        split_ids = {split: set(block.variant_id) for split, block in frame.groupby("split")}
        if split_ids["train"] & split_ids["validation"] or split_ids["train"] & split_ids["test"]:
            raise AssertionError(f"{task}: 16k extension leaks into a holdout")
        train = frame[frame.split.eq("train")]
        if feasibility.set_index("task").loc[task, "selected_train_size"] == 16000:
            if len(train) != 16000 or abs(train.activity.eq("inactive").mean() - .2) > 1e-12:
                raise AssertionError(f"{task}: expected a balanced 16k training set")
    print(
        {
            "tasks": extended.task.nunique(),
            "eligible_16k_tasks": int(feasibility.can_expand_to_16k.sum()),
            "manifest_rows": len(extended),
            "unique_variants": len(unique),
            "new_unique_variants": len(set(unique.variant_id) - set(manifest.variant_id)),
        }
    )
    print(feasibility[["task", "can_expand_to_16k", "selected_train_size", "reason"]].to_string(index=False))


if __name__ == "__main__":
    main()

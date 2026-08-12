"""Apply the frozen EYFP 35C SaProt fitness predictor to four remote GFPs."""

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
import json
import re
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(PLM_ROOT)
SAPROT = Path(REPO_ROOT)
BASE = OUTPUT_ROOT / "conditioned_training"
REMOTE = ROOT / "test_data/remote_GFP"
EMBEDDING_CACHE = BASE / "remote_gfp_transfer"
OUT = None
TASK = None
TEMPERATURE = None
MODEL = "SaProt-650M"
VALIDATION_SIZE = 3459
INACTIVE_FRACTION = 0.20
FOLDSEEK = str(FOLDSEEK_BIN)

sys.path.insert(0, str(SAPROT)); sys.path.insert(0, str(SCRIPTS_ROOT))
from saprot_temperature_benchmark import extract_embeddings
from utils.foldseek_util import get_struc_seq


def read_fasta(path):
    return "".join(line.strip() for line in path.read_text().splitlines() if not line.startswith(">"))


def apply_mutations(wt, mutation):
    if mutation.lower() == "wt":
        return wt
    sequence = list(wt)
    seen = set()
    for item in mutation.split(","):
        match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", item)
        if not match:
            return None
        source, position, destination = match.group(1), int(match.group(2)), match.group(3)
        index = position - 1
        if index in seen or not 0 <= index < len(wt) or wt[index] != source:
            return None
        seen.add(index); sequence[index] = destination
    return "".join(sequence)


def stratified_validation(frame, seed):
    frame = frame.groupby("mutation", as_index=False).normalized_log10_brightness.median()
    inactive = frame[frame.normalized_log10_brightness.le(-1.95)]
    active = frame[frame.normalized_log10_brightness.gt(-1.95)].copy()
    inactive_n = round(VALIDATION_SIZE * INACTIVE_FRACTION)
    active_n = VALIDATION_SIZE - inactive_n
    if len(active) < active_n or len(inactive) < inactive_n:
        raise ValueError("Insufficient active/inactive variants for the fixed external validation size")
    active["label_bin"] = pd.qcut(active.normalized_log10_brightness.rank(method="first"), 10, labels=False)
    active_selected, _ = train_test_split(active, train_size=active_n, random_state=seed, stratify=active.label_bin)
    inactive_selected = inactive.sample(inactive_n, random_state=seed + 1)
    wt = active[active.mutation.str.lower().eq("wt")]
    if len(wt) and not active_selected.mutation.str.lower().eq("wt").any():
        active_selected = pd.concat([active_selected.iloc[:-1], wt.iloc[[0]]], ignore_index=True)
    selected = pd.concat([active_selected.drop(columns="label_bin"), inactive_selected], ignore_index=True)
    return selected.sample(frac=1, random_state=seed + 2).reset_index(drop=True)


def build_remote_frame(name):
    folder = REMOTE / name
    wt = read_fasta(folder / f"{name}.fasta")
    source = pd.read_csv(folder / f"{name}_variants.csv")
    selected = stratified_validation(source, int.from_bytes(name.encode(), "little") % (2**32 - 1))
    cif = next(folder.glob("*.cif"))
    structure_aa, structure_tokens, combined = get_struc_seq(FOLDSEEK, str(cif), ["A"], plddt_mask=True)["A"]
    if structure_aa != wt:
        raise ValueError(f"{name}: FASTA and CIF sequence differ")
    wt_tokens = [combined[index:index + 2] for index in range(0, len(combined), 2)]
    rows = []
    for record in selected.itertuples(index=False):
        sequence = apply_mutations(wt, record.mutation)
        if sequence is None:
            continue
        tokens = [aa + token[1] for aa, token in zip(sequence, wt_tokens)]
        rows.append({
            "protein": name, "mutation": record.mutation, "genotype": f"{name}|{record.mutation}",
            "experimental_fitness": float(record.normalized_log10_brightness),
            "activity": "inactive" if record.normalized_log10_brightness <= -1.95 else "active",
            "aa_sequence": sequence, "sequence": " ".join(tokens),
        })
    result = pd.DataFrame(rows)
    if len(result) != VALIDATION_SIZE:
        raise ValueError(f"{name}: encoded {len(result)}/{VALIDATION_SIZE} selected variants")
    return result


def scores(actual, prediction):
    return {
        "spearman": float(spearmanr(actual, prediction).statistic),
        "rmse": float(mean_squared_error(actual, prediction) ** .5),
        "mae": float(mean_absolute_error(actual, prediction)),
    }


def aligned_identity(reference, sequence):
    aligner = PairwiseAligner()
    aligner.mode = "global"; aligner.match_score = 1; aligner.mismatch_score = 0
    aligner.open_gap_score = -1; aligner.extend_gap_score = -.1
    alignment = aligner.align(reference, sequence)[0]
    matches = aligned = 0
    for (start_a, end_a), (start_b, end_b) in zip(alignment.aligned[0], alignment.aligned[1]):
        length = min(end_a - start_a, end_b - start_b)
        aligned += length
        matches += sum(a == b for a, b in zip(reference[start_a:start_a + length], sequence[start_b:start_b + length]))
    return matches / aligned


def restore_frozen_head():
    head_path = OUT / f"eyfp{TEMPERATURE}_saprot_8k_frozen_head.joblib"
    provenance_path = OUT / "head_provenance.json"
    if head_path.exists() and provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        if provenance.get("remote_labels_used_for_fit") is False and provenance.get("source_task") == TASK:
            return joblib.load(head_path)
    manifest = pd.read_csv(BASE / "conditioned_training_manifest.csv.gz", low_memory=False)
    task = manifest[manifest.task.eq(TASK)]
    train = task[task.split.eq("train") & task.train_rank.le(8000)]
    validation = task[task.split.eq("validation")]
    cache = np.load(BASE / "saprot_650m_embeddings.npz", allow_pickle=True)
    lookup = {value: index for index, value in enumerate(cache["genotypes"].tolist())}
    results = pd.read_csv(BASE / "results/all_conditioned_models_all_sizes.csv")
    record = results[(results.task.eq(TASK)) & results.model.eq(MODEL) & results.train_size.eq(8000)].iloc[0]
    head = make_pipeline(StandardScaler(), Ridge(alpha=float(record.best_alpha)))
    head.fit(cache["embeddings"][[lookup[value] for value in train.variant_id]], train.label.to_numpy(np.float32))
    reproduced = scores(
        validation.label,
        head.predict(cache["embeddings"][[lookup[value] for value in validation.variant_id]]),
    )
    expected = {"spearman": record.validation_spearman, "rmse": record.validation_rmse, "mae": record.validation_mae}
    if max(abs(reproduced[key] - expected[key]) for key in expected) > 1e-3:
        raise AssertionError(f"Restored head does not reproduce the saved EYFP validation metrics: {reproduced} vs {expected}")
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(head, head_path)
    provenance_path.write_text(json.dumps({
        "source_task": TASK, "model": MODEL, "train_size": 8000, "best_alpha": float(record.best_alpha),
        "saved_validation_metrics": expected, "reproduced_validation_metrics": reproduced,
        "remote_labels_used_for_fit": False,
    }, indent=2) + "\n")
    return head


def plot_predictions(predictions, summary):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for axis, name in zip(axes.flat, sorted(predictions.protein.unique())):
        block = predictions[predictions.protein.eq(name)]
        score = summary[summary.protein.eq(name)].iloc[0]
        inactive = block[block.activity.eq("inactive")]; active = block[block.activity.eq("active")]
        axis.scatter(inactive.experimental_fitness, inactive.predicted_fitness, s=3, alpha=.10, color="#c75b63", linewidths=0)
        axis.scatter(active.experimental_fitness, active.predicted_fitness, s=3, alpha=.12, color="#39799b", linewidths=0)
        axis.set_title(name); axis.set_xlabel("Experimental fitness"); axis.set_ylabel("Predicted fitness"); axis.grid(alpha=.18)
        axis.text(.04, .96, f"n={len(block):,}\nSpearman(all)={score.spearman:.3f}\nSpearman(active)={score.active_spearman:.3f}\nRMSE={score.rmse:.3f}\nMAE={score.mae:.3f}",
                  transform=axis.transAxes, va="top", fontsize=8,
                  bbox={"facecolor": "white", "edgecolor": "#ccd4db", "alpha": .9, "pad": 4})
    fig.suptitle(f"Frozen EYFP {TEMPERATURE}C SaProt predictor: remote GFP transfer")
    fig.tight_layout(); fig.savefig(OUT / "remote_gfp_transfer_validation.png", dpi=180, bbox_inches="tight"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temperature", type=int, default=35, choices=[30, 35])
    args = parser.parse_args()
    global OUT, TASK, TEMPERATURE
    TEMPERATURE = args.temperature
    TASK = f"EYFP_temp_{TEMPERATURE}_fitness"
    OUT = BASE / ("remote_gfp_transfer" if TEMPERATURE == 35 else f"remote_gfp_transfer_{TEMPERATURE}C")
    head = restore_frozen_head()
    predictions = []
    for name in ("avGFP", "amacGFP", "cgreGFP", "ppluGFP2"):
        frame = build_remote_frame(name)
        cache_path = EMBEDDING_CACHE / f"{name}_saprot_embeddings.npz"
        embedding = extract_embeddings(frame, SAPROT_MODEL_DIR, cache_path, batch_size=32)
        frame["predicted_fitness"] = head.predict(embedding)
        frame.to_csv(OUT / f"{name}_validation_predictions.csv", index=False)
        predictions.append(frame)
    predictions = pd.concat(predictions, ignore_index=True)
    eyfp_wt = read_fasta(ROOT / "test_data/EYFP_TMP/WT-EYFP.fasta")
    rows = []
    for name, block in predictions.groupby("protein"):
        overall = scores(block.experimental_fitness, block.predicted_fitness)
        active = block[block.activity.eq("active")]
        active_score = scores(active.experimental_fitness, active.predicted_fitness)
        rows.append({
            "protein": name, "eyfp_aligned_sequence_identity": aligned_identity(eyfp_wt, read_fasta(REMOTE / name / f"{name}.fasta")),
            "n_validation": len(block), "active_count": len(active),
            "inactive_count": int(block.activity.eq("inactive").sum()), "inactive_fraction": float(block.activity.eq("inactive").mean()),
            **overall, "active_spearman": active_score["spearman"], "active_rmse": active_score["rmse"], "active_mae": active_score["mae"],
        })
    summary = pd.DataFrame(rows).sort_values("protein")
    summary.to_csv(OUT / "remote_gfp_transfer_summary.csv", index=False)
    predictions.to_csv(OUT / "all_remote_gfp_validation_predictions.csv.gz", index=False, compression="gzip")
    plot_predictions(predictions, summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

"""Train fair family-specific SaProt 8k fitness heads for four remote GFPs."""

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

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(PLM_ROOT)
SAPROT = Path(REPO_ROOT)
REMOTE = ROOT / "test_data/remote_GFP"
OUT = OUTPUT_ROOT / "conditioned_training/remote_gfp_family_training"
FOLDSEEK = str(FOLDSEEK_BIN)
TRAIN_ACTIVE, TRAIN_INACTIVE = 6400, 1600
HOLD_ACTIVE, HOLD_INACTIVE = 2767, 692
MODELS = ("avGFP", "amacGFP", "cgreGFP", "ppluGFP2")

sys.path.insert(0, str(SAPROT)); sys.path.insert(0, str(SCRIPTS_ROOT))
from evaluate_eyfp35_remote_gfp_transfer import aligned_identity, apply_mutations, read_fasta
from saprot_temperature_benchmark import extract_embeddings
from utils.foldseek_util import get_struc_seq


def seed_for(name):
    return int.from_bytes(name.encode(), "little") % (2**32 - 1)


def stratified_take(frame, size, seed):
    if len(frame) == size:
        return frame.copy()
    selected, _ = train_test_split(frame, train_size=size, random_state=seed, stratify=frame.label_bin)
    return selected.copy()


def build_split(name):
    folder = REMOTE / name
    wt = read_fasta(folder / f"{name}.fasta")
    raw = pd.read_csv(folder / f"{name}_variants.csv")
    raw = raw.groupby("mutation", as_index=False).normalized_log10_brightness.median()
    raw["aa_sequence"] = raw.mutation.map(lambda value: apply_mutations(wt, value))
    raw = raw[raw.aa_sequence.notna()].copy()
    raw["activity"] = np.where(raw.normalized_log10_brightness.le(-1.95), "inactive", "active")
    active = raw[raw.activity.eq("active")].copy(); inactive = raw[raw.activity.eq("inactive")].copy()
    active["label_bin"] = pd.qcut(active.normalized_log10_brightness.rank(method="first"), 10, labels=False)
    seed = seed_for(name)

    wt_row = active[active.mutation.str.lower().eq("wt")].iloc[[0]]
    active_without_wt = active[~active.index.isin(wt_row.index)]
    train_active = stratified_take(active_without_wt, TRAIN_ACTIVE - 1, seed)
    train_active = pd.concat([train_active, wt_row])
    active_remaining = active[~active.index.isin(train_active.index)]
    hold_active = stratified_take(active_remaining, 2 * HOLD_ACTIVE, seed + 1)
    validation_active, test_active = train_test_split(
        hold_active, test_size=HOLD_ACTIVE, random_state=seed + 2, stratify=hold_active.label_bin,
    )

    inactive_selected = inactive.sample(TRAIN_INACTIVE + 2 * HOLD_INACTIVE, random_state=seed + 3)
    train_inactive = inactive_selected.iloc[:TRAIN_INACTIVE]
    validation_inactive = inactive_selected.iloc[TRAIN_INACTIVE:TRAIN_INACTIVE + HOLD_INACTIVE]
    test_inactive = inactive_selected.iloc[TRAIN_INACTIVE + HOLD_INACTIVE:]

    pieces = []
    for split, active_part, inactive_part, split_seed in (
        ("train", train_active, train_inactive, seed + 4),
        ("validation", validation_active, validation_inactive, seed + 5),
        ("test", test_active, test_inactive, seed + 6),
    ):
        block = pd.concat([active_part, inactive_part]).sample(frac=1, random_state=split_seed).copy()
        block["split"] = split; pieces.append(block)
    selected = pd.concat(pieces, ignore_index=True).drop(columns="label_bin")

    cif = next(folder.glob("*.cif"))
    structure_aa, _, combined = get_struc_seq(FOLDSEEK, str(cif), ["A"], plddt_mask=True)["A"]
    if structure_aa != wt:
        raise ValueError(f"{name}: FASTA/CIF sequence mismatch")
    wt_tokens = [combined[index:index + 2] for index in range(0, len(combined), 2)]
    selected["protein"] = name
    selected["genotype"] = name + "|" + selected.mutation
    selected["sequence"] = selected.aa_sequence.map(lambda seq: " ".join(aa + token[1] for aa, token in zip(seq, wt_tokens)))
    selected = selected.rename(columns={"normalized_log10_brightness": "label"})
    return selected


def score(actual, prediction):
    return {
        "spearman": float(spearmanr(actual, prediction).statistic),
        "rmse": float(mean_squared_error(actual, prediction) ** .5),
        "mae": float(mean_absolute_error(actual, prediction)),
    }


def evaluate_subset(frame, prediction, activity=None):
    mask = np.ones(len(frame), dtype=bool) if activity is None else frame.activity.eq(activity).to_numpy()
    return score(frame.label.to_numpy()[mask], prediction[mask])


def plot_results(predictions, summary):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for axis, name in zip(axes.flat, sorted(predictions.protein.unique())):
        block = predictions[(predictions.protein.eq(name)) & predictions.split.eq("test")]
        report = summary[summary.protein.eq(name)].iloc[0]
        inactive = block[block.activity.eq("inactive")]; active = block[block.activity.eq("active")]
        axis.scatter(inactive.label, inactive.prediction, s=3, alpha=.10, color="#c75b63", linewidths=0)
        axis.scatter(active.label, active.prediction, s=3, alpha=.12, color="#39799b", linewidths=0)
        low = min(block.label.min(), block.prediction.quantile(.002)); high = max(block.label.max(), block.prediction.quantile(.998))
        axis.plot([low, high], [low, high], ls="--", lw=1, color="#263746")
        axis.set_title(name); axis.set_xlabel("Experimental fitness"); axis.set_ylabel("Predicted fitness"); axis.grid(alpha=.18)
        axis.text(.04, .96, f"Test n={len(block):,}\nSpearman(all)={report.test_spearman:.3f}\nSpearman(active)={report.test_active_spearman:.3f}\nRMSE={report.test_rmse:.3f}\nMAE={report.test_mae:.3f}",
                  transform=axis.transAxes, va="top", fontsize=8,
                  bbox={"facecolor": "white", "edgecolor": "#ccd4db", "alpha": .9, "pad": 4})
    fig.suptitle("Family-specific SaProt-650M 8k fitness training")
    fig.tight_layout(); fig.savefig(OUT / "remote_gfp_family_training_test_predictions.png", dpi=180, bbox_inches="tight"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_predictions, summaries = [], []
    eyfp_wt = read_fasta(ROOT / "test_data/EYFP_TMP/WT-EYFP.fasta")
    for name in MODELS:
        frame = build_split(name)
        frame.to_csv(OUT / f"{name}_fixed_split.csv.gz", index=False, compression="gzip")
        for split, expected_active, expected_inactive in (
            ("train", TRAIN_ACTIVE, TRAIN_INACTIVE),
            ("validation", HOLD_ACTIVE, HOLD_INACTIVE),
            ("test", HOLD_ACTIVE, HOLD_INACTIVE),
        ):
            block = frame[frame.split.eq(split)]
            if len(block[block.activity.eq("active")]) != expected_active or len(block[block.activity.eq("inactive")]) != expected_inactive:
                raise AssertionError(f"{name}/{split}: incorrect activity balance")
        cache = OUT / f"{name}_saprot_embeddings.npz"
        embeddings = extract_embeddings(frame, SAPROT_MODEL_DIR, cache, batch_size=32)
        train = frame[frame.split.eq("train")]; validation = frame[frame.split.eq("validation")]; test = frame[frame.split.eq("test")]
        train_index = train.index.to_numpy(); validation_index = validation.index.to_numpy(); test_index = test.index.to_numpy()
        head = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-3, 4, 15), cv=5, scoring="neg_root_mean_squared_error"),
        )
        head.fit(embeddings[train_index], train.label.to_numpy(np.float32))
        joblib.dump(head, OUT / f"{name}_saprot_8k_fitness_head.joblib")
        validation_prediction = head.predict(embeddings[validation_index]); test_prediction = head.predict(embeddings[test_index])
        validation_score = evaluate_subset(validation, validation_prediction)
        validation_active = evaluate_subset(validation, validation_prediction, "active")
        test_score = evaluate_subset(test, test_prediction)
        test_active = evaluate_subset(test, test_prediction, "active")
        summaries.append({
            "protein": name, "eyfp_aligned_sequence_identity": aligned_identity(eyfp_wt, read_fasta(REMOTE / name / f"{name}.fasta")),
            "model": "SaProt-650M", "train_size": len(train), "train_inactive_fraction": float(train.activity.eq("inactive").mean()),
            "n_validation": len(validation), "validation_spearman": validation_score["spearman"],
            "validation_active_spearman": validation_active["spearman"], "validation_rmse": validation_score["rmse"], "validation_mae": validation_score["mae"],
            "n_test": len(test), "test_spearman": test_score["spearman"], "test_active_spearman": test_active["spearman"],
            "test_rmse": test_score["rmse"], "test_mae": test_score["mae"], "test_nrmse": test_score["rmse"] / test.label.std(),
            "best_alpha": float(head[-1].alpha_),
        })
        for split, block, prediction in (("validation", validation, validation_prediction), ("test", test, test_prediction)):
            output = block[["protein", "mutation", "activity", "label", "aa_sequence"]].copy()
            output["prediction"] = prediction; output["split"] = split; all_predictions.append(output)
        print(name, summaries[-1], flush=True)

    summary = pd.DataFrame(summaries).sort_values("protein")
    predictions = pd.concat(all_predictions, ignore_index=True)
    summary.to_csv(OUT / "remote_gfp_family_training_summary.csv", index=False)
    predictions.to_csv(OUT / "all_remote_gfp_family_predictions.csv.gz", index=False, compression="gzip")

    transfer = pd.read_csv(OUTPUT_ROOT / "conditioned_training/remote_gfp_transfer/remote_gfp_transfer_summary.csv")
    comparison = summary[["protein", "test_spearman", "test_active_spearman"]].merge(
        transfer[["protein", "spearman", "active_spearman"]], on="protein",
    ).rename(columns={"spearman": "eyfp35_transfer_spearman", "active_spearman": "eyfp35_transfer_active_spearman"})
    comparison["family_training_gain"] = comparison.test_spearman - comparison.eyfp35_transfer_spearman
    comparison["family_training_active_gain"] = comparison.test_active_spearman - comparison.eyfp35_transfer_active_spearman
    comparison.to_csv(OUT / "family_training_vs_eyfp35_transfer.csv", index=False)
    plot_results(predictions, summary)
    (OUT / "metadata.json").write_text(json.dumps({
        "model": "SaProt-650M", "train_size": 8000, "validation_size": 3459, "test_size": 3459,
        "inactive_policy": "20% in train, validation, and test", "split_policy": "family-specific fixed split with active fitness decile stratification",
    }, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

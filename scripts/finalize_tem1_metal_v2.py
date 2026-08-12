"""Compare TEM1 metal v2, archive v1, and promote v2 into default outputs."""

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
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(PLM_ROOT)
SAPROT = Path(REPO_ROOT)
BASE = OUTPUT_ROOT / "conditioned_training"
V2 = BASE / "metal_v2"
RESULTS = BASE / "results"
ARCHIVE = V2 / "archive"
SOURCE_DIR = ROOT / "test_data/TEM1_metal_v2"
DEFAULT_DIR = ROOT / "test_data/TEM1_metal_v1"
UNIFIED = ROOT / "test_data/conditioned_plm_benchmarks_v1/TEM1_metal_kinetics_long.csv"


def load_v2_results():
    files = sorted((V2 / "results").glob("*.csv"))
    files = [path for path in files if not path.name.endswith("_predictions.csv")]
    result = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    if len(result) != 72 or result.groupby(["model", "task", "train_size"]).size().max() != 1:
        raise ValueError(f"Expected 72 unique v2 result rows, found {len(result)}")
    return result


def normalized_comparison(v2_results, old_results, old_manifest, v2_manifest):
    old_metal = old_results[old_results.task.str.startswith("TEM1_metal")].copy()
    old_metal["dataset_version"] = "TEM1_metal_v1"
    old_metal["target"] = np.where(old_metal.task.str.contains("log10Km"), "log10Km_median", "log10Vmax_median")
    old_std = old_manifest[(old_manifest.task.str.startswith("TEM1_metal")) & old_manifest.split.eq("test")].groupby("task").label.std()
    v2_std = v2_manifest[v2_manifest.split.eq("test")].groupby("task").label.std()
    old_metal["test_label_std"] = old_metal.task.map(old_std)
    v2_results = v2_results.copy(); v2_results["test_label_std"] = v2_results.task.map(v2_std)
    old_metal["nrmse"] = old_metal.rmse / old_metal.test_label_std
    v2_results["nrmse"] = v2_results.rmse / v2_results.test_label_std
    combined = pd.concat([old_metal, v2_results], ignore_index=True, sort=False)
    combined.to_csv(V2 / "v1_v2_all_results_comparison.csv", index=False)
    metrics = ["spearman", "rmse", "nrmse", "mae", "active_spearman", "active_rmse", "active_mae"]
    summary = combined.groupby(["dataset_version", "target", "model", "train_size"])[metrics].mean().reset_index()
    summary.to_csv(V2 / "v1_v2_summary_by_target_model_size.csv", index=False)

    eight = summary[summary.train_size.eq(8000)]
    old_mean = eight[eight.dataset_version.eq("TEM1_metal_v1")].groupby("model").spearman.mean()
    new_mean = eight[eight.dataset_version.eq("TEM1_metal_v2")].groupby("model").spearman.mean()
    decision = pd.DataFrame({"v1_mean_spearman_8k": old_mean, "v2_mean_spearman_8k": new_mean})
    decision["delta_spearman"] = decision.v2_mean_spearman_8k - decision.v1_mean_spearman_8k
    decision["promotion_threshold"] = 0.05
    decision["passes_threshold"] = decision.delta_spearman >= decision.promotion_threshold
    decision.to_csv(V2 / "promotion_decision.csv")
    if not decision.passes_threshold.all():
        raise RuntimeError("v2 did not improve mean 8k Spearman by at least 0.05 for every model")
    return combined, summary, decision


def archive_v1(old_results):
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    folder = ARCHIVE / "TEM1_metal_v1_previous"
    if not folder.exists():
        shutil.copytree(DEFAULT_DIR, folder)
    if not (ARCHIVE / "TEM1_metal_kinetics_long_v1.csv").exists():
        shutil.copy2(UNIFIED, ARCHIVE / "TEM1_metal_kinetics_long_v1.csv")
    if not (ARCHIVE / "conditioned_training_manifest_v1.csv.gz").exists():
        shutil.copy2(BASE / "conditioned_training_manifest.csv.gz", ARCHIVE / "conditioned_training_manifest_v1.csv.gz")
        shutil.copy2(BASE / "unique_variants.csv.gz", ARCHIVE / "unique_variants_v1.csv.gz")
        shutil.copy2(BASE / "metadata.json", ARCHIVE / "metadata_v1.json")
    old_results[old_results.task.str.startswith("TEM1_metal")].to_csv(ARCHIVE / "metal_v1_model_results.csv", index=False)


def make_long_table():
    raw = pd.read_csv(SOURCE_DIR / "KV_g_filtered_withinactive.csv")
    long = raw.melt(
        id_vars=["Ion", "genotype", "mutations", "group", "BC_n", "Sample", "Km_WT", "Vmax_WT", "nVmax", "nKm"],
        value_vars=["log10Km_median", "log10Vmax_median"], var_name="target", value_name="value",
    )
    long["protein"] = "TEM1"; long["condition_type"] = "metal_ion"
    long["condition_value"] = long.pop("Ion")
    long["mutation_count"] = long.pop("mutations")
    long["source_file"] = "KV_g_filtered_withinactive.csv"
    columns = ["protein", "condition_type", "condition_value", "genotype", "mutation_count", "group", "Sample", "target", "value",
               "BC_n", "Km_WT", "Vmax_WT", "nVmax", "nKm", "source_file"]
    return long[columns]


def promote_data(long):
    DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("KV_g_filtered_withinactive.csv", "TEM1_WT.fasta", "tem1_wt_model.cif"):
        shutil.copy2(SOURCE_DIR / name, DEFAULT_DIR / name)
    long.to_csv(DEFAULT_DIR / "TEM1_metal_kinetics_long.csv", index=False)
    long.to_csv(UNIFIED, index=False)
    long.to_csv(V2 / "TEM1_metal_kinetics_long.csv", index=False)


def merge_embedding_cache(default_path, v2_path):
    default = np.load(default_path, allow_pickle=True)
    v2 = np.load(v2_path, allow_pickle=True)
    ids = default["genotypes"].tolist(); known = set(ids)
    add = [index for index, value in enumerate(v2["genotypes"].tolist()) if value not in known]
    if not add:
        return
    embeddings = np.concatenate([default["embeddings"], v2["embeddings"][add]], axis=0)
    merged_ids = np.concatenate([default["genotypes"], v2["genotypes"][add]])
    np.savez_compressed(default_path, embeddings=embeddings.astype(np.float32), genotypes=merged_ids)


def promote_manifest(old_manifest, v2_manifest):
    manifest = pd.concat([old_manifest[~old_manifest.task.str.startswith("TEM1_metal")], v2_manifest], ignore_index=True, sort=False)
    unique = manifest[["variant_id", "protein", "aa_sequence", "saprot_sequence"]].drop_duplicates("variant_id")
    manifest.to_csv(BASE / "conditioned_training_manifest.csv.gz", index=False, compression="gzip")
    unique.to_csv(BASE / "unique_variants.csv.gz", index=False, compression="gzip")
    summary = manifest.groupby(["task", "protein"]).agg(rows=("variant_id", "size"), unique_variants=("variant_id", "nunique")).reset_index()
    summary.to_csv(BASE / "task_summary.csv", index=False)
    metadata = {
        "training_sizes": [1000, 2000, 4000, 8000], "tasks": int(manifest.task.nunique()),
        "manifest_rows": len(manifest), "unique_variants": len(unique),
        "tem1_metal_dataset": "v2", "tem1_metal_inactive_fraction_all_splits": 0.20,
        "tem1_metal_stratification": "activity and joint Km/Vmax quantile ranges",
    }
    (BASE / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def replace_model_results(v2_results):
    paths = {
        "SaProt-650M": RESULTS / "saprot_650m.csv",
        "DPLM-2-650M": RESULTS / "dplm2_650m_tem1.csv",
        "ESMC-600M": RESULTS / "esmc_600m_tem1.csv",
    }
    for model, path in paths.items():
        old = pd.read_csv(path)
        updated = pd.concat([old[~old.task.str.startswith("TEM1_metal")], v2_results[v2_results.model.eq(model)]], ignore_index=True, sort=False)
        updated = updated.sort_values(["task", "train_size"])
        updated.to_csv(path, index=False)
        path.with_suffix(".json").write_text(updated.to_json(orient="records", indent=2) + "\n")


def main():
    v2_results = load_v2_results()
    old_results = pd.read_csv(RESULTS / "all_conditioned_models_all_sizes.csv")
    old_manifest = pd.read_csv(BASE / "conditioned_training_manifest.csv.gz", low_memory=False)
    v2_manifest = pd.read_csv(V2 / "manifest.csv.gz", low_memory=False)
    _, _, decision = normalized_comparison(v2_results, old_results, old_manifest, v2_manifest)
    archive_v1(old_results)
    long = make_long_table(); promote_data(long)
    promote_manifest(old_manifest, v2_manifest)
    merge_embedding_cache(BASE / "saprot_650m_embeddings.npz", V2 / "saprot_650m_embeddings.npz")
    merge_embedding_cache(BASE / "dplm2_650m_tem1_embeddings.npz", V2 / "dplm2_650m_embeddings.npz")
    merge_embedding_cache(BASE / "esmc_600m_tem1_embeddings.npz", V2 / "esmc_600m_embeddings.npz")
    shutil.copy2(BASE / "esmc_600m_tem1_embeddings.npz", BASE / "esmc_600m_tem1_embeddings_compatible.npz")
    replace_model_results(v2_results)
    print(decision.to_string())
    print({"promoted_long_rows": len(long), "v2_results": len(v2_results), "global_manifest_rows": len(pd.read_csv(BASE / 'conditioned_training_manifest.csv.gz'))})


if __name__ == "__main__":
    main()

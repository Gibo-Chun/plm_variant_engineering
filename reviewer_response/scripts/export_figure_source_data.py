#!/usr/bin/env python3
"""Export tidy source-data CSVs for the AI figures shown in the Feishu revision doc.

Outputs to review_response/source_data/. Every file contains exactly the numbers
needed to redraw the corresponding figure(s); metrics are recomputed from the
saved per-variant predictions (no model is retrained).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

import review_common as rc
import review_plotting as rp

OUT = rc.TABLES.parent / "source_data"
PREDICTIONS = rc.TABLES.parent / "predictions"
GRADIENT = rc.TABLES.parent / "position_holdout_gradient"
TARGETS = (("log10Km_median", "Km"), ("log10Vmax_median", "Vmax"), ("log10Cata", "Cata"))
METHODS = (
    ("plm_saprot", "SaProt-650M"), ("plm_esmc", "ESMC-600M"), ("plm_dplm2", "DPLM-2-650M"),
    ("onehot_identity", "Substitution-ridge"), ("residue_wise", "Position-specific-ridge"),
    ("physicochemical", "Aggregate-feature-ridge"), ("hamming_count", "Hamming-mean"),
    ("additive_singles", "Additive-singles"),
)
PLM_METHODS = METHODS[:3]
COVER_METHODS = (("plm_saprot", "SaProt-650M"), ("plm_dplm2", "DPLM-2-650M"),
                 ("plm_esmc", "ESMC-600M"), ("onehot_identity", "Substitution-ridge"))
BINS = ("1", "2", "3", "4", "5+")


def four_metrics(y_true, y_pred) -> tuple[float, float, float, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 3 or np.unique(y_true).size < 2 or np.unique(y_pred).size < 2:
        return (np.nan, np.nan, np.nan, np.nan)
    return (float(spearmanr(y_true, y_pred).statistic),
            float(np.corrcoef(y_true, y_pred)[0, 1]),
            float(r2_score(y_true, y_pred)),
            float(mean_absolute_error(y_true, y_pred)))


def export_canonical_test_predictions() -> None:
    """S16-1 / S16-2 / Fig.7 / hamming-redraw inputs: per-variant canonical predictions."""
    for target, slug in TARGETS:
        frames = []
        for temp in rp.TEMPERATURES:
            task = f"TEM1_temp_{temp}_{target}"
            frame = pd.read_parquet(PREDICTIONS / f"{task}_predictions.parquet")
            frame = frame[frame.split.isin(["validation", "test"])].copy()
            frame["task"] = task
            frame["temperature"] = temp
            frames.append(frame)
        table = pd.concat(frames, ignore_index=True)
        table = table[["task", "temperature", "split", "genotype", "label", "activity",
                       *[m for m, _ in METHODS]]]
        table.to_csv(OUT / f"S16-1_test_predictions_{slug}.csv", index=False, float_format="%.6f")
        print(f"S16-1_test_predictions_{slug}.csv rows={len(table):,}")


def export_baseline_metrics() -> None:
    """S16-2 bars: four metrics per task x method x subset."""
    rows = []
    for target, slug in TARGETS:
        for temp in rp.TEMPERATURES:
            task = f"TEM1_temp_{temp}_{target}"
            frame = pd.read_parquet(PREDICTIONS / f"{task}_predictions.parquet")
            frame = frame[frame.split.eq("test")]
            for mkey, mname in METHODS:
                for subset in ("all", "active_only"):
                    sub = frame if subset == "all" else frame[frame.activity.eq("active")]
                    rho, pear, r2, mae = four_metrics(sub.label, sub[mkey])
                    rows.append({"task": task, "temperature": temp, "target": slug,
                                 "method": mname, "subset": subset, "n": len(sub),
                                 "spearman": rho, "pearson": pear, "r2": r2, "mae": mae})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "S16-2_baselines_4metrics.csv", index=False, float_format="%.6f")
    print(f"S16-2_baselines_4metrics.csv rows={len(table):,}")


def export_identity_covered() -> None:
    """S16-3 scatter: per-variant predictions on the identity-covered test subset."""
    for target, slug in TARGETS[:2]:
        frames = []
        for temp in rp.TEMPERATURES:
            task = f"TEM1_temp_{temp}_{target}"
            frame = pd.read_parquet(PREDICTIONS / f"{task}_predictions.parquet")
            train_subs = set().union(*(rc.genotype_substitutions(g)
                                       for g in frame[frame.split.eq("train")].genotype))
            mask = frame.genotype.map(lambda g: bool(rc.genotype_substitutions(g))
                                      and rc.genotype_substitutions(g) <= train_subs).to_numpy()
            covered = frame[frame.split.eq("test") & mask].copy()
            covered["task"] = task
            covered["temperature"] = temp
            frames.append(covered)
        table = pd.concat(frames, ignore_index=True)
        table = table[["task", "temperature", "genotype", "label",
                       *[m for m, _ in COVER_METHODS]]]
        table.to_csv(OUT / f"S16-3_identity_covered_source_{slug}.csv", index=False, float_format="%.6f")
        print(f"S16-3_identity_covered_source_{slug}.csv rows={len(table):,}")


def export_hamming_metrics() -> None:
    """Sxx17-1 / hamming figures: four metrics per task x method x distance bin."""
    membership = pd.read_parquet(rc.TABLES / "review2_17_test_distance_membership.parquet",
                                 columns=["task", "genotype", "distance_bin"])
    rows = []
    for target, slug in TARGETS:
        for temp in rp.TEMPERATURES:
            task = f"TEM1_temp_{temp}_{target}"
            frame = pd.read_parquet(PREDICTIONS / f"{task}_predictions.parquet")
            merged = (membership[membership.task.eq(task)][["genotype", "distance_bin"]]
                      .merge(frame, on="genotype", how="left", validate="one_to_one"))
            for mkey, mname in METHODS:
                for b in BINS:
                    sub = merged[merged.distance_bin.eq(b)]
                    rho, pear, r2, mae = four_metrics(sub.label, sub[mkey])
                    rows.append({"task": task, "temperature": temp, "target": slug,
                                 "method": mname, "distance_bin": b, "n": len(sub),
                                 "spearman": rho, "pearson": pear, "r2": r2, "mae": mae})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "Sxx17-1_hamming_4metrics.csv", index=False, float_format="%.6f")
    print(f"Sxx17-1_hamming_4metrics.csv rows={len(table):,}")


def export_s3_1_source() -> None:
    """S3-1 scatter: per-validation-variant coverage measures and predictions."""
    for target, slug in TARGETS[:2]:
        frames = []
        for temp in rp.TEMPERATURES:
            task = f"TEM1_temp_{temp}_{target}"
            frame = pd.read_parquet(PREDICTIONS / f"{task}_predictions.parquet")
            train = frame[frame.split.eq("train")]
            coverage = train.genotype.map(rc.genotype_positions).explode().value_counts()
            diversity = (train.genotype.map(
                lambda g: {(p, a) for _, p, a in rc.parse_genotype(g) or []}).explode().value_counts())
            val = frame[frame.split.eq("validation")].copy()
            val = val[val.genotype.map(lambda g: bool(rc.genotype_positions(g)))]
            records = []
            for row in val.itertuples(index=False):
                positions = sorted(rc.genotype_positions(row.genotype))
                cov = [float(coverage.get(p, 0.0)) for p in positions]
                div = [float(diversity.get((p, a), 0.0))
                       for _, p, a in rc.parse_genotype(row.genotype) or []]
                records.append({"cov_mean": np.mean(cov), "cov_min": np.min(cov),
                                "div_mean": np.mean(div), "div_min": np.min(div),
                                "label": row.label, "plm_saprot": row.plm_saprot,
                                "plm_esmc": row.plm_esmc, "plm_dplm2": row.plm_dplm2,
                                "genotype": row.genotype})
            sub = pd.DataFrame(records)
            sub["task"] = task
            sub["temperature"] = temp
            frames.append(sub)
        table = pd.concat(frames, ignore_index=True)
        table = table[["task", "temperature", "genotype", "cov_mean", "cov_min",
                       "div_mean", "div_min", "label", "plm_saprot", "plm_esmc", "plm_dplm2"]]
        table.to_csv(OUT / f"S3-1_coverage_error_source_{slug}.csv", index=False, float_format="%.6f")
        print(f"S3-1_coverage_error_source_{slug}.csv rows={len(table):,}")


def export_s3_3_source() -> None:
    """S3-3 learning curves: per task x model x training size."""
    table = pd.read_csv(rc.TABLES / "review3_3_nested_training_sizes.csv")
    table.to_csv(OUT / "S3-3_learning_source.csv", index=False)
    print(f"S3-3_learning_source.csv rows={len(table):,}")


def export_tables_18() -> None:
    """Supplementary tables 18-1 ... 18-6 as standalone CSVs."""
    audit = pd.read_csv(rc.TABLES / "review2_18_novelty_audit.csv")
    audit.to_csv(OUT / "S18-1_training_provenance_multi_mutants.csv", index=False)
    pd.read_csv(rc.TABLES / "review2_18_exact_single_mutants.csv").to_csv(
        OUT / "S18-2_constituent_substitutions.csv", index=False)
    audit[audit.level.eq("double")].to_csv(OUT / "S18-3_pair_cooccurrence.csv", index=False)
    pd.read_csv(rc.TABLES / "review2_18_recovery.csv").to_csv(
        OUT / "S18-4_position_excluded_recovery.csv", index=False)
    pd.read_csv(rc.TABLES / "review2_18_recovery_endpoint_summary.csv").to_csv(
        OUT / "S18-5_robust_variant_checks.csv", index=False)
    single = pd.read_csv(rc.TABLES / "review2_18_single_rank_deduplicated_vmax_summary.csv")
    double = pd.read_csv(rc.TABLES / "review2_18_double_rank_deduplicated_vmax_summary.csv")
    pd.concat([single, double], ignore_index=True).to_csv(
        OUT / "S18-6_rank_statistics.csv", index=False)
    print("S18-1 ... S18-6 written")


def export_coverage_position_source() -> None:
    """Coverage-by-position figures: position-level coverage / MAE / R2 tables."""
    pd.read_csv(rc.TABLES / "review3_1_position_coverage_accuracy.csv").to_csv(
        OUT / "R3-1_position_coverage_source.csv", index=False)
    pd.read_csv(rc.TABLES / "review3_1_coverage_interval_mae_summary.csv").to_csv(
        OUT / "R3-1_coverage_interval_summary.csv", index=False)
    print("R3-1 coverage sources written")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    export_canonical_test_predictions()
    export_baseline_metrics()
    export_identity_covered()
    export_hamming_metrics()
    export_s3_1_source()
    export_s3_3_source()
    export_coverage_position_source()
    export_tables_18()
    print(f"All source-data CSVs written to {OUT}")


if __name__ == "__main__":
    main()

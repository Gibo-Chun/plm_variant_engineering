#!/usr/bin/env python3
"""Validate target-separated summaries and links without retraining any head."""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

import common as rc
import plotting as rp


def verify_summary(source_path: Path, summary_path: Path, keys: list[str], metrics: list[tuple[str, str]]) -> int:
    source = rp.annotate_tasks(pd.read_csv(source_path))
    summary = pd.read_csv(summary_path)
    count = 0
    for row in summary.itertuples(index=False):
        group = source
        for key in keys:
            group = group[group[key].eq(getattr(row, key))]
        if group.temperature.nunique() != 6:
            raise AssertionError(f"{summary_path.name}: fewer than six source temperatures")
        if len(group) != 6:
            raise AssertionError(f"{summary_path.name}: duplicated source temperatures")
        for source_col, stem in metrics:
            observed = group[source_col].astype(float)
            for stat in ("mean", "sd"):
                expected = observed.mean() if stat == "mean" else observed.std(ddof=1)
                actual = getattr(row, f"{stat}_{stem}")
                np.testing.assert_allclose(actual, expected, equal_nan=True, rtol=1e-10, atol=1e-12)
            count += 1
    return count


def main() -> None:
    checks = {}
    checks["baseline_metric_comparisons"] = verify_summary(
        rc.METRICS / "baselines_all_tasks.csv",
        rc.METRICS / "baselines_by_target_summary.csv",
        ["target", "baseline_key", "split", "subset"],
        [("spearman", "spearman"), ("r2", "r2"), ("rmse", "rmse"), ("mae", "mae")],
    )
    prediction_columns_by_key = {
        "plm_saprot": "plm_saprot", "plm_esmc": "plm_esmc", "plm_dplm2": "plm_dplm2",
        "onehot_identity": "onehot_identity", "residue_wise": "residue_wise",
        "physicochemical": "physicochemical", "hamming_count": "hamming_count",
        "additive_singles": "additive_singles",
    }
    baseline_rows = pd.read_csv(rc.METRICS / "baselines_all_tasks.csv")
    baseline_rows = baseline_rows[baseline_rows.split.eq("test") & baseline_rows.subset.isin(["all", "active_only"])]
    predictions = {}
    for row in baseline_rows.itertuples(index=False):
        if row.task not in predictions:
            predictions[row.task] = pd.read_parquet(rc.METRICS.parent / "predictions" / f"{row.task}_predictions.parquet")
        selected = predictions[row.task]
        selected = selected[selected.split.eq("test")]
        if row.subset == "active_only":
            selected = selected[selected.activity.eq("active")]
        assert len(selected) == row.n
        independent_mae = mean_absolute_error(selected.label.astype(float), selected[prediction_columns_by_key[row.baseline_key]].astype(float))
        np.testing.assert_allclose(row.mae, independent_mae, rtol=1e-6, atol=2e-7)
    checks["baseline_mae_rows_recomputed_from_saved_predictions"] = len(baseline_rows)

    checks["novel_holdout_metric_comparisons"] = verify_summary(
        rc.METRICS / "holdout_substitution_novelty.csv",
        rc.METRICS / "holdout_substitution_novelty_by_target_summary.csv",
        ["target", "model", "subset"],
        [("spearman", "spearman"), ("spearman_active", "spearman_active"),
         ("r2", "r2"), ("r2_active", "r2_active"), ("mae", "mae"), ("mae_active", "mae_active")],
    )
    checks["hamming_metric_comparisons"] = verify_summary(
        rc.METRICS / "distance_bins.csv",
        rc.METRICS / "distance_bins_by_target_summary.csv",
        ["target", "model", "distance_bin"],
        [("spearman", "spearman"), ("r2", "r2"), ("mae", "mae")],
    )
    membership = pd.read_parquet(rc.METRICS / "distance_membership.parquet")
    hamming = pd.read_csv(rc.METRICS / "distance_bins.csv")
    prediction_columns = {"SaProt-650M": "plm_saprot", "ESMC-600M": "plm_esmc", "DPLM-2-650M": "plm_dplm2"}
    for row in hamming.itertuples(index=False):
        group = membership[membership.task.eq(row.task)]
        if row.distance_bin != "all":
            group = group[group.distance_bin.eq(row.distance_bin)]
        assert len(group) == row.n
        expected = mean_absolute_error(group.label.astype(float), group[prediction_columns[row.model]].astype(float))
        np.testing.assert_allclose(row.mae, expected, atol=1e-12, rtol=1e-12)
        assert np.isfinite(row.mae) and row.mae >= 0
    checks["hamming_mae_rows_recomputed_from_saved_predictions"] = len(hamming)
    checks["hamming_mae_formula"] = "mean(abs(predicted_log10_label - observed_log10_label))"
    checks["mae_is_nonnegative"] = True

    checks["coverage_correlation_comparisons"] = verify_summary(
        rc.METRICS / "position_coverage_correlation_by_task.csv",
        rc.METRICS / "position_coverage_correlation_by_target_summary.csv",
        ["target", "model"],
        [("spearman_coverage_vs_mae_active", "rho_coverage_active"),
         ("spearman_coverage_vs_mae_all", "rho_coverage_all"),
         ("spearman_diversity_vs_mae_active", "rho_diversity_active")],
    )

    source = rp.annotate_tasks(pd.read_csv(rc.METRICS / "training_size_scaling.csv"))
    learning = pd.read_csv(rc.METRICS / "training_size_scaling_by_target_summary.csv")
    label_variances = {}
    for path in sorted((rc.METRICS.parent / "predictions").glob("*_predictions.parquet")):
        task = path.name[: -len("_predictions.parquet")]
        frame = pd.read_parquet(path, columns=["label", "split"])
        label_variances[task] = {
            split: float(frame[frame.split.eq(split)].label.var(ddof=0))
            for split in ("validation", "test")
        }
    for row in source.itertuples(index=False):
        np.testing.assert_allclose(
            row.validation_r2, 1.0 - row.validation_rmse ** 2 / label_variances[row.task]["validation"],
            rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(
            row.test_r2, 1.0 - row.test_rmse ** 2 / label_variances[row.task]["test"],
            rtol=1e-9, atol=1e-12)
    checks["learning_r2_rows_rederived_from_rmse_and_label_variance"] = len(source)
    for row in learning.itertuples(index=False):
        group = source[source.target.eq(row.target) & source.model.eq(row.model) & source.train_size.eq(row.train_size)]
        expected_n = 4 if row.train_size == 16000 else 6
        assert group.temperature.nunique() == expected_n == row.n_temperature_tasks
        for metric in ("validation_spearman", "test_spearman", "validation_mae", "test_mae",
                       "validation_r2", "test_r2"):
            np.testing.assert_allclose(getattr(row, f"mean_{metric}"), group[metric].mean(), rtol=1e-10)
            np.testing.assert_allclose(getattr(row, f"sd_{metric}"), group[metric].std(ddof=1), rtol=1e-10)
    checks["learning_summary_rows"] = len(learning)

    test_metrics = pd.read_csv(rc.METRICS / "test_observed_vs_predicted_summary.csv")
    test_prediction_columns = {"SaProt-650M": "plm_saprot", "ESMC-600M": "plm_esmc"}
    for row in test_metrics.itertuples(index=False):
        frame = pd.read_parquet(rc.METRICS.parent / "predictions" / f"{row.task}_predictions.parquet",
                                columns=["label", "split", "plm_saprot", "plm_esmc"])
        frame = frame[frame.split.eq("test")]
        assert len(frame) == row.n
        y_true = frame.label.astype(float)
        y_pred = frame[test_prediction_columns[row.model]].astype(float)
        np.testing.assert_allclose(row.spearman, spearmanr(y_true, y_pred).statistic, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(row.mae, mean_absolute_error(y_true, y_pred), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(row.r2, r2_score(y_true, y_pred), rtol=1e-12, atol=1e-12)
    checks["test_pred_obs_rows_recomputed_from_saved_predictions"] = len(test_metrics)

    handover_dir = rc.METRICS.parent / "handover_test_predictions"
    if handover_dir.exists():
        handover_dir = rc.METRICS.parent / "handover_test_predictions"
        combined = pd.read_csv(handover_dir / "ALL_TASKS_test_pred_obs_saprot_esmc.csv")
        assert combined.columns.tolist() == ["task", "variant", "experimental_value",
                                             "saprot_prediction", "esmc_prediction"]
        assert combined.task.nunique() == 18 and len(combined) == 18 * 4861
        per_task = pd.read_csv(handover_dir / "TEM1_temp_35_log10Vmax_median_test_pred_obs.csv")
        assert per_task.columns.tolist() == ["variant", "experimental_value",
                                             "saprot_prediction", "esmc_prediction"]
        frame = pd.read_parquet(rc.METRICS.parent / "predictions" / "TEM1_temp_35_log10Vmax_median_predictions.parquet",
                                columns=["genotype", "label", "split", "plm_saprot", "plm_esmc"])
        frame = frame[frame.split.eq("test")].sort_values("genotype").reset_index(drop=True)
        per_task = per_task.sort_values("variant").reset_index(drop=True)
        assert per_task.variant.tolist() == frame.genotype.tolist()
        np.testing.assert_allclose(per_task.experimental_value, frame.label, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(per_task.saprot_prediction, frame.plm_saprot, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(per_task.esmc_prediction, frame.plm_esmc, rtol=1e-6, atol=1e-6)
        checks["handover_rows_verified"] = int(len(combined))
    else:
        checks["handover_rows_verified"] = "skipped (handover CSVs are not redistributed)"

    position_rows = rp.annotate_tasks(pd.read_csv(rc.METRICS / "position_coverage.csv"))
    edges = (0, 50, 80, 110, 140, np.inf)
    interval_labels = ("<50", "50–79", "80–109", "110–139", "≥140")
    position_rows["coverage_interval"] = pd.cut(
        position_rows.training_coverage, edges, labels=interval_labels, right=False,
    )
    assert position_rows.coverage_interval.notna().all()
    intervals_by_temperature = pd.read_csv(rc.METRICS / "position_coverage_interval_mae_by_temperature.csv")
    interval_summary = pd.read_csv(rc.METRICS / "position_coverage_interval_mae_summary.csv")
    for row in intervals_by_temperature.itertuples(index=False):
        group = position_rows[position_rows.task.eq(row.task) & position_rows.model.eq(row.model)
                              & position_rows.coverage_interval.eq(row.coverage_interval)]
        assert len(group) == row.n_positions and len(group) >= 14
        assert group.training_coverage.min() == row.min_observed_coverage
        assert group.training_coverage.max() == row.max_observed_coverage
        np.testing.assert_allclose(row.mean_mae, group.validation_mae_active_only.mean(), rtol=1e-12)
        np.testing.assert_allclose(row.mean_r2, group.validation_r2_active_only.mean(), rtol=1e-12)
        np.testing.assert_allclose(row.mean_coverage, group.training_coverage.mean(), rtol=1e-12)
    for row in interval_summary.itertuples(index=False):
        group = intervals_by_temperature[intervals_by_temperature.target.eq(row.target)
                                        & intervals_by_temperature.model.eq(row.model)
                                        & intervals_by_temperature.coverage_interval.eq(row.coverage_interval)]
        assert len(group) == group.temperature.nunique() == row.n_temperature_tasks == 6
        np.testing.assert_allclose(row.mean_mae, group.mean_mae.mean(), rtol=1e-10)
        np.testing.assert_allclose(row.sd_mae, group.mean_mae.std(ddof=1), rtol=1e-10)
        np.testing.assert_allclose(row.mean_r2, group.mean_r2.mean(), rtol=1e-10)
        np.testing.assert_allclose(row.sd_r2, group.mean_r2.std(ddof=1), rtol=1e-10)
        assert row.total_position_task_rows == group.n_positions.sum()
    checks["fixed_coverage_intervals"] = list(interval_labels)
    checks["coverage_position_rows_rebinned"] = len(position_rows)
    checks["coverage_interval_temperature_rows_verified"] = len(intervals_by_temperature)
    checks["coverage_interval_summary_rows"] = len(interval_summary)
    checks["minimum_positions_per_interval_per_temperature"] = int(intervals_by_temperature.n_positions.min())

    if rc.RAW_CSV.exists():
        raw = pd.read_csv(rc.RAW_CSV, usecols=["log10Km_median", "log10Vmax_median", "log10Cata"])
        delta = raw.log10Vmax_median - raw.log10Km_median
        good = raw.notna().all(axis=1)
        np.testing.assert_allclose(raw.loc[good, "log10Cata"], delta[good], rtol=1e-10, atol=1e-10)
        checks["cata_definition_rows_checked"] = int(good.sum())
    else:
        checks["cata_definition_rows_checked"] = "skipped (raw assay CSV not bundled)"

    generated = []
    for stem in ("baselines", "holdout_substitution_novelty", "distance_bins",
                 "test_observed_vs_predicted", "position_coverage", "training_size_scaling"):
        for target in rp.TARGETS:
            generated.append(f"{stem}_{rp.TARGET_SLUGS[target]}")
    generated.append("position_holdout_Vmax")
    if (rc.METRICS.parent / "position_holdout" / "summary.csv").exists():
        generated.append("position_holdout_active_only_Vmax")
    if (rc.METRICS.parent / "position_holdout" / "non_plm" / "comparison_summary.csv").exists():
        generated.extend([
            "position_holdout_nonplm_transferable_Vmax", "position_holdout_nonplm_transferable_active_only_Vmax",
            "position_holdout_nonplm_position_locked_controls_Vmax", "position_holdout_nonplm_paired_Vmax",
            "position_holdout_nonplm_paired_active_only_Vmax",
        ])
    for stem in generated:
        png, pdf = rc.PLOTS / f"{stem}.png", rc.PLOTS / f"{stem}.pdf"
        assert png.exists() or pdf.exists(), stem
        if png.exists():
            with Image.open(png) as image:
                image.verify()
        if pdf.exists():
            assert pdf.read_bytes().startswith(b"%PDF")
    checks["plot_files_verified"] = len(generated)

    r2_pattern = re.compile(r"R\s*²|explained variance", re.IGNORECASE)
    for stem in generated:
        pdf_path = rc.PLOTS / f"{stem}.pdf"
        if not pdf_path.exists():
            continue
        visible_text = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            check=True, capture_output=True, text=True,
        ).stdout
        assert r2_pattern.search(visible_text), stem
        assert "Spearman" in visible_text, stem
        assert "MAE" in visible_text or "Mean absolute error" in visible_text, stem
        if stem.startswith(("baselines_", "distance_bins_")):
            assert "Mean absolute error" in visible_text, stem
        if stem.startswith("position_coverage_"):
            assert not re.search(r"\bQ[1-5]\b|quintile", visible_text, flags=re.IGNORECASE), stem
            for boundary in ("50", "79", "80", "109", "110", "139", "140"):
                assert boundary in visible_text, (stem, boundary)
            assert "count interval" in visible_text, stem
    checks["coverage_plot_axes_show_real_counts"] = True
    checks["all_plots_show_rho_mae_and_r2"] = True

    docs = tuple(d for d in (rc.ANALYSIS_ROOT / "README.md",) if d.exists())
    for doc in docs:
        text = doc.read_text()
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if target.startswith(("http:", "https:")):
                continue
            assert (doc.parent / target).exists(), (doc.name, target)
        assert not any(placeholder in text for placeholder in ("PENDING", "XXX", "TODO"))
        assert r2_pattern.search(text), doc.name
        assert "MAE" in text, doc.name
    checks["document_links_checked"] = f"checked {len(docs)} bundled document(s)"
    checks["validation_report_uses_mae_and_r2"] = True

    script_dir = Path(__file__).resolve().parent
    for script in script_dir.glob("*.py"):
        ast.parse(script.read_text(), filename=str(script))
    checks["python_sources_parse"] = True
    report = rc.METRICS.parent / "validation_report.json"
    report.write_text(json.dumps({"status": "pass", "checks": checks}, indent=2) + "\n")
    print(report.read_text())


if __name__ == "__main__":
    main()

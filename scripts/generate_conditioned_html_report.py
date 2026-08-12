"""Generate a Chinese benchmark and strict candidate report with English charts."""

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

from html import escape
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(REPO_ROOT)
BASE = ROOT / "output/conditioned_training"
RESULTS = BASE / "results"
CANDIDATES = BASE / "candidates"
REPORT = BASE / "report"
IMAGES = REPORT / "images"
METAL_RAW = Path("/home/admin1/program/structure_SAE/integrated_wetlab_sae/data/TEM1/v1")
TABLE_EXPORT_DIR = REPORT / "data/table_exports"
TABLE_EXPORT_CONTEXT = "conditioned_plm_report"
TABLE_EXPORT_COUNTER = 0


def set_table_export_context(value):
    global TABLE_EXPORT_CONTEXT, TABLE_EXPORT_COUNTER
    TABLE_EXPORT_CONTEXT = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "report"
    TABLE_EXPORT_COUNTER = 0


def table_download_html(frame, columns):
    global TABLE_EXPORT_COUNTER
    TABLE_EXPORT_COUNTER += 1
    TABLE_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", "_".join(columns[:3])).strip("_")[:72] or "table"
    filename = f"{TABLE_EXPORT_CONTEXT}_{TABLE_EXPORT_COUNTER:03d}_{stem}.csv"
    path = TABLE_EXPORT_DIR / filename
    frame.to_csv(path, index=False)
    return (
        f'<p class="table-download">完整表：<a href="data/table_exports/{filename}" download>下载 {escape(filename)}</a> '
        f'（{len(frame):,} 行）<br><code>{escape(str(path))}</code></p>'
    )


def save_learning_curve(data, protein, path):
    subset = data[data.protein.eq(protein)]
    summary = subset.groupby(["model", "train_size"])[["spearman", "rmse", "mae"]].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for model, frame in summary.groupby("model"):
        for ax, metric, title in zip(axes, ["spearman", "rmse", "mae"], ["Mean Spearman", "Mean RMSE", "Mean MAE"]):
            ax.plot(frame.train_size, frame[metric], marker="o", label=model)
            ax.set_title(title); ax.set_xlabel("Training variants"); ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{protein}: Mean learning curves across conditioned tasks")
    fig.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def save_heatmap(data, protein, path):
    pivot = data[(data.protein.eq(protein)) & (data.train_size.eq(8000))].pivot(index="task", columns="model", values="spearman")
    fig, ax = plt.subplots(figsize=(8, max(5, len(pivot) * .34)))
    image = ax.imshow(pivot, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index, fontsize=7)
    ax.set_title(f"{protein}: Test Spearman at 8k")
    fig.colorbar(image, ax=ax, label="Spearman")
    fig.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def save_strict_counts(counts, path):
    keep = counts[counts.category.str.contains("EYFP_|all_temperatures|temperature_specific|adjacent_confirmed|metal_kinetics|strict_response|strict_inhibition|WT_exceeding|strong_inhibition")].copy()
    keep = keep[~keep.category.str.contains("predicted|nearest_to_strict")]
    labels = (keep.category.str.replace("TEM1_", "", regex=False).str.replace("EYFP_", "", regex=False)
              .str.replace("_", " ", regex=False))
    colors = np.where(keep.qualifying_count.eq(0), "#c94c4c", "#27857b")
    fig, ax = plt.subplots(figsize=(10, max(6, len(keep) * .31)))
    ax.barh(np.arange(len(keep)), keep.qualifying_count.clip(upper=1200), color=colors)
    ax.set_yticks(np.arange(len(keep)), labels, fontsize=7)
    ax.invert_yaxis(); ax.set_xlabel("Observed qualifying variants (bars clipped at 1,200)")
    ax.set_title("Strict and WT-referenced candidate counts"); ax.grid(axis="x", alpha=.2)
    fig.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def save_metal_scatter(path):
    files = sorted(METAL_RAW.glob("*.xlsx"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)
    for ax, source in zip(axes.flat, files):
        data = pd.read_excel(source).dropna(subset=["no_ion_activity", "ion_activity"])
        wt = data[data.genotype.eq("WT")].iloc[0]
        variants = data[~data.genotype.eq("WT")]
        if len(variants) > 18000:
            variants = variants.sample(18000, random_state=42)
        ax.scatter(variants.no_ion_activity, variants.ion_activity, s=4, alpha=.18, color="#476f8f", rasterized=True)
        ax.scatter([wt.no_ion_activity], [wt.ion_activity], marker="*", s=130, color="#e49a27", edgecolor="black", label="WT")
        ax.axvline(.05, color="#ba3f3f", ls="--", lw=1); ax.axhline(.05, color="#ba3f3f", ls="--", lw=1)
        ax.axvline(1.05, color="#27857b", ls=":", lw=1); ax.axhline(1.05, color="#27857b", ls=":", lw=1)
        ax.set_xlim(-.04, 1.8); ax.set_ylim(-.04, 1.8); ax.grid(alpha=.15)
        ax.set_title(source.stem.replace("3+", "").replace("2+", "")); ax.legend(loc="upper left", fontsize=8)
    for ax in axes[-1]: ax.set_xlabel("Activity without ion")
    for ax in axes[:, 0]: ax.set_ylabel("Activity with ion")
    fig.suptitle("TEM1 metal response landscape (strict cutoffs: inactive 0.05, high 1.05)")
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def save_metal_v2_learning_curves(summary, path):
    v2 = summary[summary.dataset_version.eq("TEM1_metal_v2")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    colors = {"SaProt-650M": "#27857b", "DPLM-2-650M": "#39799b", "ESMC-600M": "#e49a27"}
    for axis, target in zip(axes, ("log10Km_median", "log10Vmax_median")):
        block = v2[v2.target.eq(target)]
        for model, frame in block.groupby("model"):
            axis.plot(frame.train_size, frame.spearman, marker="o", color=colors[model], label=f"{model} overall")
            axis.plot(frame.train_size, frame.active_spearman, marker="s", ls="--", color=colors[model], alpha=.75,
                      label=f"{model} active-only")
        axis.set_title(target); axis.set_xlabel("Training variants"); axis.grid(alpha=.22); axis.set_ylim(-.02, .9)
    axes[0].set_ylabel("Test Spearman"); axes[1].legend(fontsize=7, ncol=2, loc="lower right")
    fig.suptitle("TEM1 metal v2: overall and active-only learning curves")
    fig.tight_layout(); fig.savefig(path, dpi=175, bbox_inches="tight"); plt.close(fig)


def save_metal_v1_v2_comparison(comparison, path):
    eight = comparison[comparison.train_size.eq(8000)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    models = ["SaProt-650M", "DPLM-2-650M", "ESMC-600M"]
    x = np.arange(len(models)); width = .35
    for axis, target in zip(axes, ("log10Km_median", "log10Vmax_median")):
        block = eight[eight.target.eq(target)]
        for offset, version, color in ((-width / 2, "TEM1_metal_v1", "#9aa6b2"), (width / 2, "TEM1_metal_v2", "#27857b")):
            values = [block[(block.model.eq(model)) & block.dataset_version.eq(version)].spearman.mean() for model in models]
            axis.bar(x + offset, values, width, color=color, label=version.replace("TEM1_metal_", ""))
        axis.set_xticks(x, models, rotation=18, ha="right"); axis.set_title(target); axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Mean test Spearman at 8k"); axes[0].legend()
    fig.suptitle("TEM1 metal dataset update: v1 versus v2")
    fig.tight_layout(); fig.savefig(path, dpi=175, bbox_inches="tight"); plt.close(fig)


def save_screened_proposal_counts(counts, path):
    frame = counts.sort_values("predicted_strict_hits")
    labels = frame.category.str.replace("TEM1_", "", regex=False).str.replace("EYFP_", "", regex=False).str.replace("_", " ", regex=False)
    colors = np.where(frame.predicted_strict_hits.gt(0), "#27857b", "#c94c4c")
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.barh(np.arange(len(frame)), frame.predicted_strict_hits, color=colors)
    ax.set_yticks(np.arange(len(frame)), labels, fontsize=8)
    ax.set_xlabel("SaProt-predicted strict hits among 2,500 proposals")
    ax.set_title("Novel recombinations passing all objective and adjacent-condition checks")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout(); fig.savefig(path, dpi=175, bbox_inches="tight"); plt.close(fig)


def save_mutation_count_reliability(summary, limits, path):
    families = limits.family.tolist()
    colors = {"SaProt-650M": "#27857b", "DPLM-2-650M": "#39799b", "ESMC-600M": "#e49a27"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for axis, family in zip(axes.flat, families):
        block = summary[summary.family.eq(family)]
        for model, frame in block.groupby("model"):
            axis.plot(frame.mutation_count, frame.median_spearman, marker="o", lw=1.7,
                      color=colors[model], label=model)
        maximum = int(limits.loc[limits.family.eq(family), "max_reliable_mutation_count"].iloc[0])
        axis.axhline(.5, color="#c94c4c", ls="--", lw=1, label="Stop threshold")
        axis.axvline(maximum, color="#687684", ls=":", lw=1)
        axis.set_title(family.replace("_", " "), fontsize=10)
        axis.set_xlabel("Mutation count"); axis.grid(alpha=.2); axis.set_ylim(-.05, 1.02)
    axes[0, 0].set_ylabel("Median validation Spearman")
    axes[1, 0].set_ylabel("Median validation Spearman")
    axes[1, 2].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(.96, .08), fontsize=8)
    fig.suptitle("Mutation-count reliability and the 0.50 stopping rule")
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def save_multimodel_candidate_counts(counts, path):
    pivot = counts.pivot(index="objective", columns="mutation_count", values="three_model_consensus_hits").fillna(0)
    pivot = pivot.reindex(columns=range(2, int(counts.mutation_count.max()) + 1), fill_value=0)
    labels = [value.replace("TEM1_", "").replace("EYFP_", "").replace("_", " ") for value in pivot.index]
    fig, axis = plt.subplots(figsize=(11, max(6.5, len(pivot) * .48)))
    image = axis.imshow(np.log1p(pivot.to_numpy()), aspect="auto", cmap="viridis")
    for row in range(len(pivot)):
        for column in range(len(pivot.columns)):
            value = int(pivot.iloc[row, column])
            color = "white" if np.log1p(value) > np.log1p(max(float(pivot.to_numpy().max()), 1)) * .52 else "#1d2939"
            axis.text(column, row, f"{value:,}", ha="center", va="center", fontsize=7, color=color)
    axis.set_xticks(range(len(pivot.columns)), pivot.columns)
    axis.set_yticks(range(len(pivot)), labels, fontsize=8)
    axis.set_xlabel("Mutation count"); axis.set_title("Three-model consensus hits by objective and mutation count")
    fig.colorbar(image, ax=axis, label="log(1 + consensus hits)", fraction=.025, pad=.02)
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def save_top2_16k_gain(decisions, path):
    frame = decisions[decisions.validation_spearman_gain_16k.notna()].copy()
    summary = frame.groupby("task").validation_spearman_gain_16k.mean().sort_values()
    colors = np.where(summary.ge(0), "#27857b", "#c94c4c")
    labels = summary.index.str.replace("TEM1_", "", regex=False).str.replace("EYFP_", "", regex=False)
    fig, ax = plt.subplots(figsize=(10, max(6, len(summary) * .34)))
    ax.barh(np.arange(len(summary)), summary, color=colors)
    ax.set_yticks(np.arange(len(summary)), labels, fontsize=8)
    ax.axvline(0, color="#687684", lw=1)
    ax.set_xlabel("Mean validation Spearman gain: 16k minus 8k")
    ax.set_title("Top2 task models: benefit from fixed-holdout 16k training")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def save_steering_candidate_heatmap(counts, path):
    pivot = counts.pivot(index="objective", columns="mutation_count", values="strict_hits").fillna(0)
    pivot = pivot.reindex(columns=range(2, int(counts.mutation_count.max()) + 1), fill_value=0)
    labels = [value.replace("TEM1_", "").replace("EYFP_", "").replace("_", " ") for value in pivot.index]
    fig, ax = plt.subplots(figsize=(11, max(6.5, len(pivot) * .48)))
    image = ax.imshow(np.log1p(pivot.to_numpy()), aspect="auto", cmap="viridis")
    maximum = max(float(pivot.to_numpy().max()), 1)
    for row in range(len(pivot)):
        for column in range(len(pivot.columns)):
            value = int(pivot.iloc[row, column])
            color = "white" if np.log1p(value) > np.log1p(maximum) * .52 else "#1d2939"
            ax.text(column, row, f"{value:,}", ha="center", va="center", fontsize=7, color=color)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot)), labels, fontsize=8)
    ax.set_xlabel("Mutation count")
    ax.set_title("Strict in-domain top2 steering hits")
    fig.colorbar(image, ax=ax, label="log(1 + strict hits)", fraction=.025, pad=.02)
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def table_html(frame, columns, n=12):
    columns = [column for column in columns if column in frame.columns]
    full = frame[columns].copy()
    display = full.head(n).copy()
    for column in display.select_dtypes(include="number"):
        display[column] = display[column].map(lambda value: f"{value:.4f}" if pd.notna(value) else "")
    return display.to_html(index=False, classes="data", border=0, escape=True) + table_download_html(full, columns)


def grouped_top(frame, n=3):
    return frame.sort_values(["category", "score"], ascending=[True, False]).groupby("category", sort=True).head(n)


def diagnostic_gallery(index, metrics):
    parts = []
    for protein in ("EYFP", "TEM1"):
        parts.append(f"<h3>{protein}：逐任务训练分布与验证预测</h3>")
        for row in index[index.protein.eq(protein)].itertuples(index=False):
            score = metrics[metrics.task.eq(row.task)].sort_values("model")
            table = table_html(score, ["model", "train_size", "n_validation", "active_count", "inactive_count", "spearman", "active_spearman", "rmse", "mae", "best_alpha"], 5)
            parts.append(
                f'<details class="taskdiag"><summary>{escape(row.task)}（train={row.train_rows:,}, validation={row.validation_rows:,}）</summary>'
                f'{table}<img loading="lazy" src="images/task_diagnostics/{escape(row.image)}" alt="{escape(row.task)} diagnostics"></details>'
            )
    return "".join(parts)


def main():
    REPORT.mkdir(parents=True, exist_ok=True); IMAGES.mkdir(parents=True, exist_ok=True)
    set_table_export_context("conditioned_plm_report")
    results = pd.read_csv(RESULTS / "all_conditioned_models_all_sizes.csv")
    baselines = pd.read_csv(CANDIDATES / "strict_baselines.csv")
    counts = pd.read_csv(CANDIDATES / "strict_candidate_counts.csv")
    eyfp = pd.read_csv(CANDIDATES / "EYFP_strict_observed_candidates.csv")
    tem1_temperature = pd.read_csv(CANDIDATES / "TEM1_temperature_strict_observed_candidates.csv")
    metal = pd.read_csv(CANDIDATES / "TEM1_metal_observed_candidates.csv")
    metal_proposals = pd.read_csv(CANDIDATES / "TEM1_metal_unvalidated_model_proposals.csv")
    metal_metrics = pd.read_csv(CANDIDATES / "TEM1_metal_proposal_model_metrics.csv")
    metal_kinetics_candidates = pd.read_csv(CANDIDATES / "TEM1_metal_kinetics_v2_strict_observed_candidates.csv")
    screened_proposals = pd.read_csv(CANDIDATES / "SaProt_screened_novel_strict_proposals.csv")
    screened_counts = pd.read_csv(CANDIDATES / "SaProt_screened_novel_strict_proposal_counts.csv")
    multimodel_candidates = pd.read_csv(CANDIDATES / "multimodel_crossvalidated_high_activity_candidates.csv")
    multimodel_counts = pd.read_csv(CANDIDATES / "multimodel_crossvalidated_candidate_counts.csv")
    multimodel_unique = pd.read_csv(CANDIDATES / "multimodel_high_activity_unique_variants.csv.gz")
    mutation_summary = pd.read_csv(CANDIDATES / "mutation_count_validation_spearman_summary.csv")
    reliability_limits = pd.read_csv(CANDIDATES / "mutation_count_reliability_limits.csv")
    top2_decisions = pd.read_csv(BASE / "top2_16k/top2_selected_training_size.csv")
    top2_models = pd.read_csv(BASE / "top2_16k/task_top2_models.csv")
    top2_feasibility = pd.read_csv(BASE / "top2_16k/task_16k_feasibility.csv")
    steering_candidates = pd.read_csv(BASE / "steering/top2_steered_candidates_final_enriched.csv", low_memory=False)
    steering_counts = pd.read_csv(BASE / "steering/top2_steered_candidate_counts_final.csv")
    eyfp_42_joint = pd.read_csv(
        CANDIDATES / "by_task/EYFP_42C_high_fitness_high_Tm_candidates.csv", low_memory=False
    )
    metal_mutation_audit = pd.read_csv(
        BASE / "report/by_type/data/TEM1_metal_top2_candidate_mutation_audit.csv", low_memory=False
    )
    single_condition_index = pd.read_csv(
        BASE / "candidates/by_task/single_condition/single_condition_candidate_file_index.csv"
    )
    wetlab_package_index = pd.read_csv(
        BASE / "candidates/wetlab_task_packages/task_package_index.csv"
    )
    metal_comparison = pd.read_csv(BASE / "metal_v2/v1_v2_all_results_comparison.csv")
    metal_summary = pd.read_csv(BASE / "metal_v2/v1_v2_summary_by_target_model_size.csv")
    promotion = pd.read_csv(BASE / "metal_v2/promotion_decision.csv")
    split_ranges = pd.read_csv(BASE / "metal_v2/split_range_summary.csv")
    diagnostic_metrics = pd.read_csv(RESULTS / "all_tasks_8k_validation_diagnostics.csv")
    diagnostic_index = pd.read_csv(RESULTS / "task_diagnostic_image_index.csv")

    save_learning_curve(results, "EYFP", IMAGES / "eyfp_learning_curves.png")
    save_learning_curve(results, "TEM1", IMAGES / "tem1_learning_curves.png")
    save_heatmap(results, "EYFP", IMAGES / "eyfp_task_heatmap.png")
    save_heatmap(results, "TEM1", IMAGES / "tem1_task_heatmap.png")
    save_strict_counts(counts, IMAGES / "strict_candidate_counts.png")
    save_metal_scatter(IMAGES / "tem1_metal_strict_scatter.png")
    save_metal_v2_learning_curves(metal_summary, IMAGES / "tem1_metal_v2_learning_curves.png")
    save_metal_v1_v2_comparison(metal_comparison, IMAGES / "tem1_metal_v1_v2_comparison.png")
    save_screened_proposal_counts(screened_counts, IMAGES / "saprot_screened_proposal_counts.png")
    save_mutation_count_reliability(mutation_summary, reliability_limits, IMAGES / "mutation_count_reliability.png")
    save_multimodel_candidate_counts(multimodel_counts, IMAGES / "multimodel_consensus_candidate_counts.png")
    save_top2_16k_gain(top2_decisions, IMAGES / "top2_16k_validation_gain.png")
    save_steering_candidate_heatmap(steering_counts, IMAGES / "top2_steering_strict_hits.png")

    model_summary = results[results.train_size.eq(8000)].groupby(["protein", "model"])[["spearman", "rmse", "mae"]].mean().reset_index()
    eyfp_top = grouped_top(eyfp, 4)
    temperature_top = grouped_top(tem1_temperature, 2)
    metal_top = grouped_top(metal[metal.category.str.contains("WT_exceeding|low_baseline|strong_inhibition")], 3)
    proposal_top = grouped_top(metal_proposals, 2)
    metal_kinetics_top = grouped_top(metal_kinetics_candidates, 3)
    screened_top = (screened_proposals.sort_values(["source_category", "predicted_strict_hit", "minimum_predicted_margin"],
                                                   ascending=[True, False, False]).groupby("source_category").head(2))
    multimodel_summary = multimodel_counts.groupby("objective").agg(
        raw_proposals=("raw_proposals", "sum"),
        consensus_hits=("three_model_consensus_hits", "sum"),
        exported=("exported", "sum"),
        max_mutation_count=("mutation_count", "max"),
    ).reset_index()
    multimodel_summary["consensus_fraction"] = multimodel_summary.consensus_hits / multimodel_summary.raw_proposals
    multimodel_top = (multimodel_candidates.sort_values("minimum_crossmodel_vmax_or_activity_margin", ascending=False)
                      .groupby("objective", sort=True).head(2))
    unique_candidate_counts = multimodel_unique[~multimodel_unique.is_wt].groupby("protein").size()
    multimodel_prediction_rows = 3 * (7 * int(unique_candidate_counts["EYFP"]) + 16 * int(unique_candidate_counts["TEM1"]))
    relevant_top2 = top2_decisions[top2_decisions.task.str.match(
        r"EYFP_(?:temp_(?:42|45)_fitness|45C_adj)|TEM1_(?:temp_.*_(?:log10Km_median|log10Vmax_median)|metal_.*_(?:log10Km_median|log10Vmax_median))"
    )].copy()
    selected_relevant_16k = relevant_top2[relevant_top2.selected_train_size.eq(16000)].copy()
    top2_gain_summary = relevant_top2.groupby("task").agg(
        top2_models=("model", lambda values: " + ".join(sorted(values))),
        selected_16k_models=("selected_train_size", lambda values: int((values == 16000).sum())),
        mean_validation_spearman_gain_16k=("validation_spearman_gain_16k", "mean"),
        mean_test_spearman_gain_16k=("test_spearman_gain_16k", "mean"),
    ).reset_index()
    steering_summary = steering_counts.groupby("objective").agg(
        raw_proposals=("raw_proposals", "sum"),
        strict_in_domain_hits=("strict_hits", "sum"),
        in_domain_directional_hits=("directional_hits", "sum"),
        extended_domain_hits=("extended_directional_hits", "sum"),
        exported=("exported", "sum"),
    ).reset_index()
    tier_order = {"strict": 0, "directional": 1, "exploratory_extended_domain": 2}
    steering_candidates["tier_rank"] = steering_candidates.selection_tier.map(tier_order)
    steering_top = (steering_candidates.sort_values(
        ["objective", "tier_rank", "minimum_standardized_margin"], ascending=[True, True, False]
    ).groupby("objective", sort=True).head(3))
    eyfp_steering_top = steering_top[steering_top.objective.eq("EYFP_45C_high_fitness_high_Tm")]
    eyfp_42_joint_top = eyfp_42_joint.sort_values("minimum_standardized_margin", ascending=False).head(30)
    temperature_steering_top = steering_top[steering_top.objective.str.contains(r"high_Vmax_low_Km|all_temperature_high_Vmax", regex=True)]
    metal_recommendation_order = {
        "strict_core": 0,
        "directional_core": 1,
        "strict_but_reliability_boundary": 2,
        "exploratory_or_unsupported": 3,
    }
    metal_mutation_audit["recommendation_rank"] = metal_mutation_audit.recommendation_status.map(
        metal_recommendation_order
    )
    metal_steering_top = metal_mutation_audit.sort_values(
        ["objective", "recommendation_rank", "minimum_standardized_margin"],
        ascending=[True, True, False],
    ).groupby("objective", sort=True).head(3)
    single_condition_index["condition_group"] = np.select(
        [
            single_condition_index.task.str.startswith("EYFP_pH_"),
            single_condition_index.task.str.startswith("EYFP_temp_"),
            single_condition_index.task.str.startswith("TEM1_temp_"),
            single_condition_index.task.str.startswith("TEM1_metal_"),
        ],
        ["EYFP pH", "EYFP temperature", "TEM1 temperature", "TEM1 metal"],
        default="other",
    )
    single_condition_summary = single_condition_index.groupby("condition_group").agg(
        tasks=("task", "nunique"), strict_qualifying_pool=("strict_hits", "sum"), exported=("exported", "sum")
    ).reset_index()
    wetlab_package_summary = wetlab_package_index.groupby("group").agg(
        tasks=("task", "nunique"),
        unfiltered_rows=("unfiltered_rows", "sum"),
        signal_filtered_rows=("signal_filtered_rows", "sum"),
        tasks_with_500_unfiltered=("unfiltered_rows", lambda values: int((values == 500).sum())),
        tasks_with_500_signal_filtered=("signal_filtered_rows", lambda values: int((values == 500).sum())),
        signal_filtered_shortfall_to_500=("signal_filtered_shortfall_to_500", "sum"),
    ).reset_index()
    metal_strict = counts[counts.category.str.contains(r"_strict_(?:response|inhibition)$", regex=True)]
    metal_count_view = counts[counts.category.str.contains("strict_response|strict_inhibition|WT_exceeding|low_baseline|strong_inhibition")
                              & ~counts.category.str.contains("predicted")]
    metal_v2_8k = metal_comparison[(metal_comparison.dataset_version.eq("TEM1_metal_v2")) & metal_comparison.train_size.eq(8000)]
    metal_v2_8k_summary = metal_v2_8k.groupby(["target", "model"])[["spearman", "active_spearman", "rmse", "nrmse", "mae"]].mean().reset_index()
    metal_split_view = split_ranges[split_ranges.split.isin(["validation", "test"])]
    task_gallery = diagnostic_gallery(diagnostic_index, diagnostic_metrics)
    sae_overview = ""
    sae_dir = BASE / "sae_analysis/metal_priority"
    if (sae_dir / "experimental_high_vmax_sae_classifier_metrics.csv").exists():
        sae_classifier = pd.read_csv(sae_dir / "experimental_high_vmax_sae_classifier_metrics.csv").iloc[0]
        sae_candidates = pd.read_csv(sae_dir / "metal_candidate_sae_interpretability_scores.csv")
        sae_supported = sae_candidates.groupby("analysis_group").sae_secondary_tiebreaker_eligible.sum().reset_index(
            name="supported_secondary_candidates"
        )
        sae_overview = f"""
<div class="note"><b>ESMC-6B SAE 金属候选复核：</b>实验 high-Vmax 对 inactive/WT-like 的五折 AUROC 为 {sae_classifier.sae_auroc:.3f}，高于 mutation-count baseline {sae_classifier.mutation_count_auroc:.3f}；该中等增量信号只作为 top2 候选的二级 tie-breaker，不单独证明活性或离子机制。<a href="../sae_analysis/metal_priority/TEM1_metal_ESMC6B_SAE_interpretability_report_zh.html">打开序列级图文报告</a>；<a href="../sae_analysis/metal_priority/residue_site_analysis/TEM1_metal_SAE_residue_mechanism_report_zh.html">打开 Ni 残基机制报告</a>。</div>
{table_html(sae_supported, ["analysis_group","supported_secondary_candidates"], 20)}
"""
    metal_priority_overview = ""
    metal_priority_path = CANDIDATES / "TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_priority.csv"
    if metal_priority_path.exists():
        metal_priority = pd.read_csv(metal_priority_path)
        metal_priority_top = metal_priority[metal_priority.combined_priority_rank_within_task.le(5)].sort_values(
            ["analysis_group", "combined_priority_rank_within_task"]
        )
        metal_priority_overview = f"""
<div class="note"><b>TEM1 金属实验优先级：</b>已将工程价值、ESMC-6B SAE 可解释性和多点实验复杂度合并评分。默认综合分为工程价值 60% + 可解释性 40%，4/5 点候选再扣除 3.5/7 分。下表列出七类目标各前 5。</div>
{table_html(metal_priority_top, ["objective_zh","variant","mutation_count","engineering_value_score","engineering_value_rank_within_task","interpretability_priority_score","interpretability_rank_within_task","experimental_complexity_penalty","combined_priority_score","combined_priority_rank_within_task","experimental_priority_tier"], 35)}
<p><a href="../candidates/TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_priority.csv">下载完整综合排名</a>；<a href="../candidates/TEM1_metal_experimental_priority/TEM1_metal_experimental_validation_top20_per_task.csv">下载每任务前 20</a>；<a href="../candidates/TEM1_metal_experimental_priority/README_zh.md">查看评分方法</a>。</p>
"""

    refs = [
        ("Yang et al., 2019", "Machine-learning-guided directed evolution for protein engineering", "https://doi.org/10.1038/s41592-019-0496-6"),
        ("Biswas et al., 2021", "Low-N protein engineering with data-efficient deep learning", "https://doi.org/10.1038/s41592-021-01100-y"),
        ("Dauparas et al., 2022", "Robust deep learning-based protein sequence design using ProteinMPNN", "https://doi.org/10.1126/science.add2187"),
        ("Madani et al., 2023", "Large language models generate functional protein sequences", "https://doi.org/10.1038/s41587-022-01618-2"),
        ("Watson et al., 2023", "De novo design of protein structure and function with RFdiffusion", "https://doi.org/10.1038/s41586-023-06415-8"),
        ("EVOLVEpro, 2025", "Rapid in silico directed evolution by a protein language model", "https://doi.org/10.1126/science.adr6006"),
        ("Active learning-assisted directed evolution, 2025", "Active learning-assisted directed evolution", "https://doi.org/10.1038/s41467-025-55987-8"),
    ]
    ref_html = "".join(f'<li><a href="{url}">{escape(author)}: {escape(title)}</a></li>' for author, title, url in refs)
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>条件化蛋白语言模型与严格变体筛选报告</title>
<style>body{{font-family:Arial,"Microsoft YaHei",sans-serif;margin:0;color:#1d2939;background:#edf1f4}}main{{max-width:1240px;margin:auto;background:white;padding:34px 46px}}h1,h2,h3{{color:#17324d}}h2{{border-bottom:2px solid #27857b;padding-bottom:7px;margin-top:38px}}h3{{margin-top:28px}}.note,.warn,.critical{{padding:12px 16px;margin:14px 0}}.note{{background:#edf7f5;border-left:4px solid #27857b}}.warn{{background:#fff4e5;border-left:4px solid #e49a27}}.critical{{background:#fdecec;border-left:4px solid #c94c4c}}img{{width:100%;margin:12px 0 24px}}table.data{{border-collapse:collapse;width:100%;font-size:12px;display:block;overflow-x:auto}}table.data th,table.data td{{padding:6px 8px;border-bottom:1px solid #ddd;text-align:left;white-space:nowrap}}table.data th{{background:#eef2f6}}.table-download{{font-size:12px;color:#59636e;margin:5px 0 18px}}.table-download code{{white-space:normal;word-break:break-all}}code{{background:#eef2f6;padding:2px 5px}}a{{color:#1769aa}}details.taskdiag{{border:1px solid #d7dee5;margin:10px 0;padding:0 14px;background:#fbfcfd}}details.taskdiag summary{{cursor:pointer;font-weight:600;padding:12px 0;color:#17324d}}details.taskdiag img{{margin-top:10px}}</style></head><body><main>
<h1>条件化蛋白语言模型训练与严格变体筛选报告</h1>
<div class="note"><b>按蛋白与实验类型拆分报告：</b><a href="by_type/EYFP_pH_report_zh.html">EYFP pH</a>；<a href="by_type/EYFP_temperature_report_zh.html">EYFP 温度与 Tm</a>；<a href="by_type/TEM1_temperature_report_zh.html">TEM1 温度动力学</a>；<a href="by_type/TEM1_metal_report_zh.html">TEM1 金属离子 v2</a>；<a href="../sae_analysis/metal_priority/TEM1_metal_ESMC6B_SAE_interpretability_report_zh.html">TEM1 金属候选 ESMC-6B SAE 序列解释</a>；<a href="../sae_analysis/metal_priority/residue_site_analysis/TEM1_metal_SAE_residue_mechanism_report_zh.html">TEM1 Ni 残基机制解释</a>。逐目标候选 CSV 及每列定义见<a href="../candidates/by_task/README_columns_zh.md">候选 CSV 数据字典</a>。</div>
<div class="note"><b>湿试验交付 CSV：</b>已为 <a href="../candidates/readable_by_task/EYFP_temperature/readable_candidate_file_index.csv">EYFP 温度</a>、<a href="../candidates/readable_by_task/EYFP_pH/readable_candidate_file_index.csv">EYFP pH</a> 和 <a href="../candidates/readable_by_task/TEM1_temperature/readable_candidate_file_index.csv">TEM1 温度</a> 建立逐任务精简文件。湿试验表只保留突变、突变数、完整突变序列、两个选定 PLM 的预测值、模型绝对差和 <code>wetlab_priority_score</code>。该分数按目标表型 70%、模型一致性 20%、较少突变 10% 计算，越高越优先；<a href="../candidates/readable_by_task/README_zh.md">查看全部文件与评分说明</a>。</div>
<div class="note"><b>信号肽过滤与全条件版本：</b>现已为 EYFP pH、EYFP 温度、TEM1 温度和 TEM1 金属共 45 个任务分别提供未过滤/信号肽过滤的简约版与全条件预测版。TEM1 排除 1–24 位突变；EYFP 按 AF3 连续 N 端 mean pLDDT &lt;70 并校正 KIEELE 六位编号偏移后排除候选编号 1–4。<a href="../candidates/wetlab_task_packages/README_zh.md">打开全部任务包与规则说明</a>；<a href="../candidates/wetlab_task_packages.zip">下载全部任务 ZIP</a>；<a href="../candidates/wetlab_task_packages/task_package_index.csv">下载索引</a>。</div>
<p>报告覆盖 EYFP 与 TEM1 的 39 个条件任务、SaProt-650M、DPLM-2-650M、ESMC-600M，以及 1k/2k/4k/8k 四种训练规模。TEM1 金属动力学已更新到含大量失活变体的 v2 数据；所有图仅使用英文标签。</p>
<div class="note">共完成 468 个监督拟合。三个模型共享相同变体、训练/验证/测试划分和 RidgeCV 回归头。TEM1 metal v2 的所有划分均精确保持 20% 失活，并按 Active/Inactive 与 Km/Vmax 联合分位区间分层。</div>
<div class="critical"><b>Km 方向修正：</b>此前报告错误地把高 Km 当作优化目标。现已全部修正为 <b>Km 越小越好</b>，所有 <code>high_Km</code> 推荐已删除并重新生成；Vmax 仍为越高越好。候选排序使用 <code>WT Km - candidate Km</code> 与 <code>candidate Vmax - WT Vmax</code>。</div>
<div class="note"><b>突变类型过滤：</b>训练编码与候选导出仅接受 20 种标准氨基酸之间的定长点替换。含 <code>*</code> 的提前终止或 stop-loss、插入缺失、移码和非标准氨基酸均不进入推荐候选；<a href="../candidates/filtered_invalid_or_stop_variants.csv">下载过滤审计</a>。</div>
{sae_overview}
{metal_priority_overview}
<h2>一、模型总体表现</h2>{table_html(model_summary,["protein","model","spearman","rmse","mae"],20)}
<img src="images/eyfp_learning_curves.png" alt="EYFP learning curves"><img src="images/tem1_learning_curves.png" alt="TEM1 learning curves">
<h2>二、任务级表现</h2><p>热图为 8k 训练规模的测试集 Spearman；RMSE 和 MAE 必须在同一任务内比较，因为不同实验指标量纲不同。</p>
<img src="images/eyfp_task_heatmap.png" alt="EYFP task heatmap"><img src="images/tem1_task_heatmap.png" alt="TEM1 task heatmap">
<h2>三、TEM1 金属动力学 v2 更新</h2>
<p>新数据共 312,303 行；70,632 条含终止密码子或无法映射到 WT 的序列不进入 PLM。固定基准包含 28,640 个唯一完整长度变体、6 个任务。Fe/Ni/Noion 的验证与测试规模分别为 4,665/2,905/4,860，训练、验证、测试均为 80% 活性和 20% 失活。</p>
<div class="note"><b>更新判定：</b>以六个金属任务的 8k 平均 Spearman 为主标准，v2 相对 v1 在三个模型上分别提高 0.232–0.243，均超过预设 0.05 晋升门槛，因此默认数据、manifest 和结果已切换到 v2。</div>
{table_html(promotion,["model","v1_mean_spearman_8k","v2_mean_spearman_8k","delta_spearman","promotion_threshold","passes_threshold"],10)}
<img src="images/tem1_metal_v1_v2_comparison.png" alt="TEM1 metal v1 versus v2"><img src="images/tem1_metal_v2_learning_curves.png" alt="TEM1 metal v2 learning curves">
<h3>8k 金属任务评分</h3>
{table_html(metal_v2_8k_summary,["target","model","spearman","active_spearman","rmse","nrmse","mae"],20)}
<div class="warn">Km 的总体 Spearman 提升显著，但活性子集 Spearman 仅约 0.04–0.05，主要增益来自识别固定端点的失活样本。Vmax 的活性子集 Spearman 达 0.588–0.682，说明其连续活性区间排序更可信。v1/v2 标签范围不同，绝对 RMSE 不宜直接横比；NRMSE 用各版本测试标签标准差归一化后更合理。</div>
<h3>验证/测试区间覆盖</h3>
{table_html(metal_split_view,["task","split","rows","inactive_count","inactive_fraction","minimum","q01","q10","median","q90","q99","maximum","unique_values"],30)}
<p><a href="../metal_v2/v1_v2_all_results_comparison.csv">完整 v1/v2 逐任务比较</a>；<a href="../metal_v2/v1_v2_summary_by_target_model_size.csv">按目标/模型/规模汇总</a>；<a href="../metal_v2/split_range_summary.csv">划分区间统计</a></p>
<h2>四、全部任务训练分布与验证预测</h2>
<p>以下 39 张图均使用共享的 8k 训练集。上方显示 Active/Inactive 实验标签分布；下方恢复为实验值 X、预测值 Y 的散点图。点尺寸设为 3、透明度约 0.10，重叠区域通过颜色累积显示数量；活性和失活变体分别使用蓝色与红色。每个面板同时报告总体 Spearman 和仅活性变体 Spearman，避免失活端点制造虚高印象。坐标包含全部实验值，预测轴采用 0.2%–99.8% 稳健范围；图外预测数量由 <code>Predictions clipped</code> 明示。</p>
{task_gallery}
<p><a href="../results/all_tasks_8k_validation_diagnostics.csv">下载 117 组验证指标</a>；<a href="../results/all_tasks_8k_validation_predictions.csv.gz">下载全部验证预测</a></p>
<h2>五、WT 与失活基线</h2>
<p>候选值必须和同一条件、同一指标的基线比较。pH fitness 的 WT=1、失活=0；温度 fitness 的 WT=0、失活=-2。TEM1 温度的失活值是各温度失活类中位数。金属表含实测 WT 行，失活门槛定义为≤0.05。</p>
{table_html(baselines,["protein","assay","condition","target","wt_value","inactive_value","baseline_status","note"],80)}
<p><a href="../candidates/strict_baselines.csv">下载完整基线表</a></p>
<h2>六、严格候选数量</h2>
<p>所有 EYFP 高荧光/热稳定性候选均超过相应 WT；TEM1 候选使用低 Km、高 Vmax 或高催化活性的正确方向。图中红色零值表示当前数据没有命中，而非缺失结果。</p>
{table_html(counts,["category","qualifying_count","exported_count","strict_threshold_note"],80)}
<img src="images/strict_candidate_counts.png" alt="Strict candidate counts">
<h2>七、EYFP 严格候选</h2>
<p>新增强酸耐受、全 pH 严格耐受和酸响应三类。强酸耐受要求 pH 4.5/5 均高于 1.10，且相邻 pH 6 仍超过 WT；全 pH 严格耐受要求全部七个 pH 均高于 1.05；严格酸响应要求 pH 4.5/5 超过 WT，而 pH 7/8/9/9.5 全部低于 0.20。严格酸响应实测仅 7 个，另提供 326 个中性碱性平均活性低于 0.80 的扩展层级。</p>
{table_html(eyfp_top,["variant","category","score","min_acid_fitness","min_pH_fitness","mean_pH_fitness","mean_neutral_basic_fitness","max_neutral_basic_fitness","fitness_45C","adj_tm","wt_primary","inactive_primary"],35)}
<p><a href="../candidates/EYFP_strict_observed_candidates.csv">下载 EYFP 严格/分级实测候选（{len(eyfp):,} 条）</a></p>
<h2>八、TEM1 温度与动力学严格候选</h2>
<p>Km 已修正为越小越好：全温低 Km 要求 20/35/42°C 均低于各自 WT，共 506 个实测命中并导出前 500 个。相邻温度复核要求低温 20/25°C、中温 30/35/40°C 或高温 40/42°C 同时满足目标；优先使用相邻条件实测值，而不是用预测替代已有实验。</p>
{table_html(temperature_top,["variant","category","score","candidate_value","value_20C","value_35C","value_42C","wt_primary","inactive_primary","wt_20C","wt_35C","wt_42C"],30)}
<p><a href="../candidates/TEM1_temperature_strict_observed_candidates.csv">下载 TEM1 温度严格实测候选（{len(tem1_temperature):,} 条）</a></p>
<h2>九、TEM1 metal v2 低 Km / 高 Vmax 候选</h2>
<p>每个 Fe、Ni、Noion 条件分别筛选低于 WT 的 Km、高于 WT 的 Vmax，以及二者同时满足的联合候选。联合严格命中分别为 Fe 438、Ni 320、Noion 538 个。</p>
{table_html(metal_kinetics_top,["variant","category","score","Ion","Sample","log10Km_median","log10Vmax_median","wt_Km","wt_Vmax","selection_rule"],30)}
<p><a href="../candidates/TEM1_metal_kinetics_v2_strict_observed_candidates.csv">下载 metal v2 严格实测候选（{len(metal_kinetics_candidates):,} 条）</a></p>
<h2>十、SaProt 相邻条件复核的新组合</h2>
<p>从严格实测候选的高贡献突变中生成 27,288 个未测 2–3 突变重组，再用 SaProt-650M 的 8k 条件头预测所有相邻 pH、相邻温度或同一金属条件的 Km/Vmax。模型门槛相对于同一回归头预测的 WT 计算，以减少 Ridge 收缩偏差。预测严格命中仍然只是优先实验名单，不等于已验证功能。</p>
{table_html(screened_counts,["category","raw_proposals","predicted_strict_hits","exported"],20)}
<img src="images/saprot_screened_proposal_counts.png" alt="SaProt screened proposal counts">
{table_html(screened_top,["variant","source_category","mutation_count","recombination_score","minimum_predicted_margin","predicted_strict_hit","evidence"],30)}
<p><a href="../candidates/SaProt_screened_novel_strict_proposals.csv">下载 SaProt 复核的新组合（{len(screened_proposals):,} 条）</a>；<a href="../candidates/SaProt_screened_novel_strict_proposal_counts.csv">下载命中计数</a></p>
<h2>十一、三模型交叉验证的高阶多点候选</h2>
<p>先按验证集中不同突变数的中位 Spearman 确定可靠上限：任一模型首次低于 0.50 后即停止在前一阶，不因更高阶小样本反弹而恢复。对应上限为 EYFP pH 3 点、TEM1 温度 Vmax 6 点、TEM1 温度催化活性 7 点、TEM1 metal Vmax 6 点。候选只组合目标条件下实测高于 WT 且未失活的单点；共建立 988 条“目标—单点”白名单和 16,325 条黑名单记录。</p>
{table_html(reliability_limits,["family","spearman_threshold","max_reliable_mutation_count","first_failed_mutation_count","rule"],10)}
<img src="images/mutation_count_reliability.png" alt="Mutation count reliability">
<p>两轮共评估 {int(multimodel_counts.raw_proposals.sum()):,} 条“目标—组合”记录，对应 {int((~multimodel_unique.is_wt).sum()):,} 条唯一未测序列，并产生 {multimodel_prediction_rows:,} 条候选—任务—模型预测。严格层要求 SaProt-650M、DPLM-2-650M 与 ESMC-600M 在所有相关条件均高于各自回归头预测的 WT。共识命中按目标和突变阶数分别最多导出 500 条，最终导出 {len(multimodel_candidates):,} 条记录、{multimodel_candidates.variant_id.nunique():,} 条唯一序列。</p>
<div class="note"><b>金属筛选：</b>本轮只优化 Vmax，不把 Km 纳入排序。Km 仅作为非致死安全约束：每个模型的候选预测 Km 必须低于“该模型预测 WT + 实验 WT 到失活端点距离的 80%”。Fe 的实验 WT/失活 Km 为 1.001/3.309，Ni 为 0.551/2.337（log10 标度）。</div>
{table_html(multimodel_summary,["objective","raw_proposals","consensus_hits","consensus_fraction","exported","max_mutation_count"],20)}
<img src="images/multimodel_consensus_candidate_counts.png" alt="Three-model consensus candidate counts">
<h3>代表候选</h3>
{table_html(multimodel_top,["objective","variant","mutation_count","minimum_crossmodel_vmax_or_activity_margin","minimum_margin_saprot","minimum_margin_dplm2","minimum_margin_esmc600","km_safety_margin_saprot","km_safety_margin_dplm2","km_safety_margin_esmc600","evidence"],30)}
<div class="warn">全温 Vmax/催化活性在白名单可达组合穷举后仍为 0 个三模型共识命中；低温和中温催化活性命中也很少。报告保留这些零值，说明模型在这些目标上没有足够一致的外推证据。所有多点候选均为未实验验证的代理模型优先级，不是已证实的高活性变体。</div>
<p><a href="../candidates/multimodel_crossvalidated_high_activity_candidates.csv">下载三模型严格候选</a>；<a href="../candidates/multimodel_crossvalidated_candidate_counts.csv">下载逐目标/阶数计数</a>；<a href="../candidates/multimodel_candidate_predictions.csv.gz">下载全部候选预测</a>；<a href="../candidates/high_activity_single_mutation_allowlist.csv">下载单点白名单</a>；<a href="../candidates/inactive_or_decreasing_single_mutation_blacklist.csv">下载排除清单</a></p>
<h2>十二、逐任务 top2 与 16k 收益评估</h2>
<p>本轮不再要求三个模型联合通过。每个任务先按固定 8k 验证 Spearman 锁定 top2：39 个原条件任务中 23 个为 SaProt-650M + ESMC-600M，16 个为 SaProt-650M + DPLM-2-650M；新建的 EYFP Tm 任务使用 SaProt-650M + DPLM-2-650M。候选必须通过所涉及每个任务自己的 top2，因此多目标可以由不同模型对分别约束。</p>
<p>16k 扩展保持原验证/测试 ID 不变，并只追加 6,400 个活性与 1,600 个失活训练样本。与本轮目标相关的 20 个可扩“任务—模型”对全部选择 16k，平均验证 Spearman 提升约 {relevant_top2.validation_spearman_gain_16k.mean():.4f}；45°C fitness 平均提升约 0.0078，Tm 约 0.0128，20–35°C Km/Vmax 约 0.008–0.018。40/42°C 与金属任务因剩余活性/失活类别不足而保留 8k。</p>
{table_html(top2_gain_summary,["task","top2_models","selected_16k_models","mean_validation_spearman_gain_16k","mean_test_spearman_gain_16k"],30)}
<img src="images/top2_16k_validation_gain.png" alt="Top2 16k validation gain">
<p><a href="../top2_16k/top2_selected_training_size.csv">下载逐模型训练规模决策</a>；<a href="../top2_16k/top2_8k_16k_results.csv">下载 8k/16k 完整指标</a>；<a href="../top2_16k/task_16k_feasibility.csv">下载 16k 可行性与限制原因</a></p>

<h2>十三、Steering 新变体生成与本轮评估</h2>
<p>首先对 EYFP 239 个可变位点和 TEM1 286 个位点进行全氨基酸单点饱和扫描，共 9,975 个替换，其中 6,816 个没有实验单点记录。每个任务的 Ridge 头在标准化 PLM 嵌入空间中定义表型方向；多目标使用验证 RMSE 标准化后的最小裕量和 Pareto/max-min 排序。候选生成采用单点方向筛选、分层组合、严格边界 beam steering，并对每条完整多点序列重新计算 PLM 嵌入。</p>
<div class="note"><b>已知坏突变排除：</b>若实验单点在目标条件下失活或方向相反，则不得进入该目标组合。每条最终序列至少包含一个实验中未测的单点替换；已测多点组合全部排除。EYFP 最多 4 点，TEM1 温度/金属最多 6 点，没有跨越突变数 Spearman 可靠上限。</div>
<div class="note"><b>适用域分层：</b>严格层要求所有 top2 方向正确，并且预测落在实验标签 0.1%–99.9% 区间外扩 10% 的范围内。方向性层仍在该范围内，但未达到离子严格幅度。扩展域探索层允许外扩 50% 标签跨度，只在严格/方向性层为空时导出，不能作为与严格候选等价的证据。</div>
{table_html(steering_summary,["objective","raw_proposals","strict_in_domain_hits","in_domain_directional_hits","extended_domain_hits","exported"],20)}
<img src="images/top2_steering_strict_hits.png" alt="Top2 steering strict hits">
<h3>EYFP 42°C 高 fitness + 高热稳定性</h3>
<p>新增任务把原联合目标中的 45°C fitness 替换为 42°C fitness，Tm 仍使用同一调整后熔解温度标签。42°C fitness 使用固定 8k 的 SaProt-650M + DPLM-2-650M 回归头，Tm 使用 16k 的相同两种 PLM。两个 fitness 预测均须相对各自 WT 至少 +0.05，两个 Tm 预测均须至少 +1°C，并同时通过 10% 标签适用域、逐突变数 Spearman ≥0.50、已测组合排除和坏单点排除。对完整现有 EYFP 池复核后得到 {len(eyfp_42_joint):,} 条严格候选，其中单/双/三/四点分别为 {int(eyfp_42_joint.mutation_count.eq(1).sum())}/{int(eyfp_42_joint.mutation_count.eq(2).sum())}/{int(eyfp_42_joint.mutation_count.eq(3).sum())}/{int(eyfp_42_joint.mutation_count.eq(4).sum())} 条。</p>
{table_html(eyfp_42_joint_top,["variant","mutation_count","predicted_42C_fitness_saprot_650m","predicted_42C_fitness_dplm2_650m","predicted_45C_adj_melting_temperature_saprot_650m","predicted_45C_adj_melting_temperature_dplm2_650m","fitness_margin_min","tm_margin_min","minimum_component_task_spearman"],20)}
<p><a href="../candidates/readable_by_task/EYFP_temperature/EYFP_42C_high_fitness_high_Tm_readable.csv" download>下载 42°C 湿试验精简候选</a>；<a href="../candidates/by_task/EYFP_42C_high_fitness_high_Tm_candidates.csv" download>下载 42°C 模型审计宽表</a></p>
<h3>EYFP 45°C 高 fitness + 高热稳定性</h3>
<p>原 45°C fitness 联合任务保持不变：两个 top2 模型均比各自预测 WT 高至少 0.05；Tm 要求均提高至少 1°C。严格适用域内共有 1,825 个命中，并按每个突变阶数最多 500 个导出 1,390 条。</p>
{table_html(eyfp_steering_top,["variant","mutation_count","selection_tier","predicted_fitness_min","fitness_margin_min","experimental_wt_fitness","experimental_inactive_fitness","predicted_tm_min","tm_margin_min","experimental_wt_tm","novel_single_substitution_count"],10)}
<h3>TEM1 全温 Vmax 与各温度高 Vmax/低 Km</h3>
<p>20/25/30/35/40/42°C 的高 Vmax+低 Km 严格命中分别为 20、39、849、1,013、2,439、2,916。全温高 Vmax 在严格 10% 适用域内只有 1 个低裕量命中；另有 481 个候选在六个温度的任务 top2 中全部高于 WT，但属于 50% 扩展域探索层。Km 始终按越低越好评分。</p>
{table_html(temperature_steering_top,["objective","variant","mutation_count","selection_tier","predicted_vmax_min","vmax_margin_min","experimental_wt_vmax","experimental_inactive_vmax","predicted_km_max","low_km_margin_min","experimental_wt_km","experimental_inactive_km"],30)}
<h3>TEM1 Fe/Ni 激活与抑制</h3>
<p>本节 top2 回归头经数据血缘审计确认来自 <code>TEM1_metal_v2/KV_g_filtered_withinactive.csv</code>，按用户更正解释为单一 1 mM 浓度，不使用旧 100 μM/1 mM 活性表训练。激活严格层要求加离子 Vmax 至少高于模型 WT 0.05，同时无离子 Vmax 至少下降 WT→失活距离的 50%；抑制规则相反。Km 不参与排名，只用于非致死安全检查。</p>
<div class="critical"><b>突变数降级：</b>金属 Vmax 在 6 点时 top2 任务 Spearman 约 0.53–0.63，7 点下降到约 0.15–0.19。原 478 条幅度严格候选中只有 Fe 激活的 2 条五点候选保留为严格核心；其余 476 条都是六点突变，现统一标为“严格条件命中但相关性边界”，不再作为高置信首选。</div>
{table_html(metal_steering_top,["objective","variant","mutation_count","selection_tier","recommendation_status","minimum_component_task_spearman","predicted_ion_vmax_min","predicted_ion_vmax_max","ion_gain_vs_wt_min","ion_drop_from_wt_min","experimental_ion_wt_vmax","experimental_ion_inactive_vmax","predicted_noion_vmax_min","predicted_noion_vmax_max","noion_gain_vs_wt_min","noion_drop_from_wt_min","experimental_noion_wt_vmax","experimental_noion_inactive_vmax","km_minimum_safety_margin"],30)}
<h3>方法调研结论</h3>
<p>可控蛋白生成可分为条件语言模型、梯度/代理模型闭环、guided discrete diffusion、activation steering、SAE 特征 steering 和 Feynman-Kac/粒子 steering。当前本地 DPLM2 README 仍将 classifier guidance 标为未实现，因此本轮采用模型无关的代理方向 steering，并由另一模型独立复核。相比直接修改单个 PLM 隐层，它更适合当前小样本实验标签，也能明确追踪每个任务的 WT 裕量、适用域和失败原因。</p>
<ul>
<li><a href="https://doi.org/10.1038/s41587-022-01618-2">ProGen: conditional protein language-model generation</a></li>
<li><a href="https://arxiv.org/abs/2305.20009">Protein Design with Guided Discrete Diffusion / LaMBO-2</a></li>
<li><a href="https://doi.org/10.1126/science.adr6006">EVOLVEpro: PLM-in-the-loop directed evolution</a></li>
<li><a href="https://arxiv.org/abs/2509.07983">Steering Protein Language Models</a></li>
<li><a href="https://arxiv.org/abs/2502.09135">Interpreting and Steering PLMs through Sparse Autoencoders</a></li>
<li><a href="https://arxiv.org/abs/2511.09216">Particle-based Feynman-Kac steering</a></li>
</ul>
<p><a href="../steering/top2_steered_candidates_final_enriched.csv">下载最终富集候选表</a>；<a href="../steering/top2_steered_candidate_counts_final.csv">下载逐目标/阶数计数</a>；<a href="../steering/top2_steered_candidate_predictions_final.csv.gz">下载候选 top2 原始预测与 WT</a>；<a href="../steering/steering_single_scores.csv.gz">下载全单点 steering 得分</a></p>
<div class="warn">本轮评估基于冻结 PLM 表示和线性代理头。严格适用域能降低不合理外推，但不能消除多点上位性、结构扰动或实验批次效应。扩展域候选应只进入较小的探索性验证批次；正式优先级应先选择严格层，并加入 WT、失活、组成单点和拆分组合对照。</div>
<h3>本轮综合评价</h3>
<div class="note"><b>训练规模：</b>固定验证/测试集下，本轮选择 16k 的 {len(selected_relevant_16k)} 个相关“任务—模型”对，验证与测试 Spearman 平均分别提高 {selected_relevant_16k.validation_spearman_gain_16k.mean():.4f} 和 {selected_relevant_16k.test_spearman_gain_16k.mean():.4f}，且两者均为正增益。提升稳定但幅度有限，说明 16k 对可扩任务有实际收益，但不支持在类别不足的 40/42°C 与金属任务上强行扩容。</div>
<div class="note"><b>候选强弱：</b>最终导出 {len(steering_candidates):,} 条目标记录、{steering_candidates.variant_id.nunique():,} 条唯一序列，其中严格适用域 {int(steering_candidates.strict_pass.sum()):,} 条。EYFP 双目标和 30–42°C TEM1 单温目标已有较大严格候选池；20/25°C、Ni 激活和全温高 Vmax 仍是薄弱目标，尤其全温目标仅 1 条严格命中，481 条扩展域记录不能视为严格证据。</div>
<div class="warn"><b>实验优先级：</b>首轮应从严格层按最小标准化裕量、序列多样性和较低突变数联合选样，并为每个多点候选同时测 WT、失活对照、组成单点和逐步组合。方向性层用于补充覆盖，扩展域层只建议小规模探索；在获得实测反馈前，不应把预测命中表述为已获得目标表型。</div>

<h2>十四、全部单条件高活性候选</h2>
<p>已覆盖 30 个单条件任务：EYFP 的 7 个 pH、8 个温度 fitness，TEM1 的 6 个温度 Vmax、6 个温度 Cata，以及 Fe、Ni、Noion 三个独立 Vmax 条件。共导出 {int(single_condition_index.exported.sum()):,} 条严格候选，30 个任务均非空。</p>
{table_html(single_condition_summary,["condition_group","tasks","strict_qualifying_pool","exported"],10)}
{table_html(single_condition_index,["task","strict_hits","exported","filename"],40)}
<div class="note"><b>WT 锚定：</b>CSV 同时保留模型原始预测和模型预测 WT。用于适用域判断的 WT 锚定预测定义为“实验 WT + 模型预测的变体相对模型 WT 裕量”，用于消除回归头绝对截距偏移；两个模型各自相对 WT 至少 +0.05 的门槛不变。</div>
<p><a href="../candidates/by_task/single_condition/README_columns_zh.md">下载 30 个单条件候选 CSV 与逐列数据字典</a>；<a href="../candidates/by_task/single_condition/single_condition_candidate_file_index.csv">下载文件和数量索引</a></p>

<h3>信号肽过滤与全条件预测任务包</h3>
<p>每个任务最多提供 500 条。严格或当前推荐候选不足 500 时保留全部并记录真实缺口，不用低置信候选补足；全条件版始终把目标条件放在前面，其余温度或 pH 按数值顺序排列。</p>
{table_html(wetlab_package_summary,["group","tasks","unfiltered_rows","signal_filtered_rows","tasks_with_500_unfiltered","tasks_with_500_signal_filtered","signal_filtered_shortfall_to_500"],10)}
<p><a href="../candidates/wetlab_task_packages/README_zh.md">查看 45 个任务的四版本下载目录</a>；<a href="../candidates/wetlab_task_packages/task_package_index.csv">下载任务数量和路径索引</a>；<a href="../candidates/wetlab_task_packages/signal_peptide_exclusion_audit.csv">下载 N 端突变排除审计</a>。</p>

<h2>十五、旧版独立 Fe/Ni 活性表附录</h2>
<div class="warn"><b>不参与当前推荐：</b>本节来自 <code>integrated_wetlab_sae/data/TEM1/v1</code> 的独立 100 μM/1 mM 活性表，与上一节的 TEM1_metal_v2 单浓度 Km/Vmax 数据不是同一标签体系，也没有参与当前 top2 steering。若实验目标以 v2 的 1 mM 条件为准，应使用上一节和 TEM1 金属 v2 拆分报告，本节只保留历史对照。</div>
<div class="critical"><b>严格结论：</b>四个金属条件中，“无金属≤0.05且加金属≥1.05”的严格响应命中均为 0；“无金属≥1.05且加金属≤0.05”的严格抑制命中也均为 0。金属条件专用加性回归模型也没有预测出越过两条门槛的组合，因此不能宣称已有 100–500 个严格合格变体。</div>
{table_html(metal_strict,["category","qualifying_count","exported_count"],20)}
<img src="images/tem1_metal_strict_scatter.png" alt="TEM1 metal response scatter">
<h3>可达到的强差异实测候选</h3>
<p>“WT-exceeding enhancement”确保加金属活性≥1.05且增益≥0.10，但无金属状态未必低活性；“low-baseline strong response”要求无金属≤0.50且增益≥0.25，但加金属后未必超过 WT；Ni 1 mM 的 492 条强抑制候选满足无金属≥0.80、加金属≤0.20。它们均与严格命中分开标记。</p>
{table_html(metal_count_view,["category","qualifying_count","exported_count"],30)}
{table_html(metal_top,["variant","condition","category","no_ion_activity","ion_activity","delta_activity","wt_no_ion_activity","wt_ion_activity","inactive_threshold","evidence"],35)}
<p><a href="../candidates/TEM1_metal_observed_candidates.csv">下载金属实测严格/放宽/近邻候选</a></p>
<h3>500 条/目标的未验证组合库</h3>
<p>每个金属条件和响应方向均导出 500 条组合，用突变存在/缺失 Ridge 模型按到严格区域的距离排序。当前 <b>8×500 条中预测严格命中仍为 0</b>；这些序列只是主动学习实验库，不是符合硬门槛的结果。建议先测试每条件最靠前且突变数较少的 24–48 条，并加入 WT、失活对照和构成突变拆分对照。</p>
{table_html(metal_metrics,["condition","target","n_train","n_test","spearman","rmse","mae","model"],20)}
{table_html(proposal_top,["variant","condition","objective","predicted_no_ion_activity","predicted_ion_activity","distance_to_strict_region","mutation_count","qualifies_strict","evidence"],20)}
<p><a href="../candidates/TEM1_metal_unvalidated_model_proposals.csv">下载 4,000 条未验证金属组合</a>；<a href="../candidates/TEM1_metal_proposal_model_metrics.csv">下载候选模型留出集指标</a></p>
<h2>十六、优化策略与实验决策</h2>
<p>单目标优化采用“条件专用代理模型→不确定性与序列多样性约束→小批量实验→迭代更新”。多目标优化采用 Pareto 前沿，不直接相加不同量纲指标；排序时只使用训练集内标准化后的分数。金属严格目标与当前数据分布之间存在明显空白，下一轮实验应优先扩大“低无金属活性且正离子增益”区域，而不是继续从总体最高活性样本中取样。</p>
<ul>{ref_html}</ul>
<div class="warn">模型预测不是实验验证，多突变组合可能有显著上位性。严格候选的“超过 WT”只表示在对应测量尺度上越过对照，不代表统计显著性；正式结论仍需生物学重复、置信区间和多重检验。</div>
<p>完整训练数值：<a href="../results/all_conditioned_models_all_sizes.csv">all_conditioned_models_all_sizes.csv</a></p>
</main></body></html>"""
    output = REPORT / "conditioned_plm_report_zh.html"
    output.write_text(html, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

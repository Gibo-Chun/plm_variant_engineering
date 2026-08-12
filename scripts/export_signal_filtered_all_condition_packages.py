"""Export wet-lab candidate packages with signal-peptide and all-condition views."""
from __future__ import annotations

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


import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(REPO_ROOT)
PLM = ROOT.parent
BASE = ROOT / "output/conditioned_training"
CANDIDATES = BASE / "candidates"
TOP2 = BASE / "top2_16k"
REPORT_DATA = BASE / "report/by_type/data"
OUT = CANDIDATES / "wetlab_task_packages"
MAX_ROWS = 500
MODEL_ORDER = ("SaProt-650M", "DPLM-2-650M", "ESMC-600M")
MODEL_SLUG = {
    "SaProt-650M": "saprot_650m",
    "DPLM-2-650M": "dplm2_650m",
    "ESMC-600M": "esmc_600m",
}

sys.path.insert(0, str(ROOT / "scripts"))
import generate_single_condition_candidates as single  # noqa: E402
from export_candidate_task_csvs import task_prefix  # noqa: E402
from export_readable_condition_candidate_csvs import (  # noqa: E402
    add_wetlab_priority_score,
    compact_frame,
    keep_task_predictions,
    prediction_pairs,
    relative_percentile,
    source_groups,
    task_name,
)
from crossvalidate_multimodel_high_activity_candidates import observed_variants  # noqa: E402
from generate_top2_steering_candidates import (  # noqa: E402
    experimental_single_sets,
    metal_endpoints,
)


def selected_results():
    decisions = pd.read_csv(TOP2 / "top2_selected_training_size.csv")
    results = pd.read_csv(TOP2 / "top2_8k_16k_results.csv")
    selected = decisions.merge(
        results,
        left_on=["task", "model", "selected_train_size"],
        right_on=["task", "model", "train_size"],
        how="left",
        validate="one_to_one",
    )
    return decisions, selected.set_index(["task", "model"])


def relevant_tasks(top2):
    patterns = (
        r"EYFP_pH_.+_fitness",
        r"EYFP_temp_\d+_fitness",
        r"EYFP_45C_adj_melting_temperature",
        r"TEM1_temp_\d+_(?:log10Vmax_median|log10Km_median|log10Cata)",
        r"TEM1_metal_(?:Fe|Ni|Noion)_log10Vmax_median",
    )
    mask = top2.task.map(lambda value: any(re.fullmatch(pattern, value) for pattern in patterns))
    return set(top2.loc[mask, "task"])


def predict_all_conditions(pool, decisions, results):
    manifest = pd.read_csv(TOP2 / "conditioned_training_manifest_16k.csv.gz", low_memory=False)
    task_set = relevant_tasks(decisions)
    ranked = pd.read_csv(TOP2 / "task_top2_models.csv").sort_values(["task", "model_rank_8k"])
    models_by_task = (
        ranked[ranked.task.isin(task_set)].groupby("task", sort=False).model.apply(list).to_dict()
    )
    tasks_by_model = {}
    for task, models in models_by_task.items():
        for model in models:
            tasks_by_model.setdefault(model, []).append(task)

    predictions = {}
    metadata_rows = []
    wt_ids = single.reference_ids()
    for model, tasks in tasks_by_model.items():
        model_protein = "EYFP" if model == "DPLM-2-650M" else "TEM1" if model == "ESMC-600M" else None
        training_cache = np.load(single.TRAINING_CACHE_PATHS[model], allow_pickle=True)
        training_features = training_cache["embeddings"]
        training_lookup = {
            value: index for index, value in enumerate(training_cache["genotypes"].tolist())
        }
        proteins = sorted(manifest.loc[manifest.task.isin(tasks), "protein"].unique())
        for protein in proteins:
            if model_protein is not None and protein != model_protein:
                continue
            task_pool = pool[pool.protein.eq(protein)].reset_index(drop=True)
            candidate_x = single.candidate_matrix(model, task_pool, wt_ids[protein])
            protein_tasks = sorted(
                task for task in tasks
                if manifest.loc[manifest.task.eq(task), "protein"].iloc[0] == protein
            )
            for task in protein_tasks:
                result = results.loc[(task, model)]
                size = int(result.selected_train_size)
                frame = manifest[manifest.task.eq(task)]
                train = frame[frame.split.eq("train") & frame.train_rank.le(size)]
                missing = set(train.variant_id) - set(training_lookup)
                if missing:
                    raise RuntimeError(f"{task}/{model}: missing {len(missing)} training embeddings")
                train_x = training_features[[training_lookup[value] for value in train.variant_id]]
                head = make_pipeline(StandardScaler(), Ridge(alpha=float(result.best_alpha)))
                head.fit(train_x, train.label.to_numpy(np.float32))
                values = head.predict(candidate_x)
                predictions[(task, model)] = {
                    "variant_ids": task_pool.variant_id.to_numpy(),
                    "prediction": values[:-1].astype(np.float32),
                    "wt_prediction": float(values[-1]),
                    "train_size": size,
                    "validation_rmse": float(result.validation_rmse),
                }
                metadata_rows.append({
                    "task": task,
                    "model": model,
                    "protein": protein,
                    "train_size": size,
                    "best_alpha": float(result.best_alpha),
                    "validation_rmse": float(result.validation_rmse),
                    "predicted_WT": float(values[-1]),
                    "candidate_rows": len(task_pool),
                })
                print(f"predicted {task} / {model} / {len(task_pool)}", flush=True)
            del candidate_x
        del training_features, training_lookup, training_cache
    return predictions, models_by_task, pd.DataFrame(metadata_rows)


def expanded_single_condition_rankings(pool, predictions, models_by_task, results):
    observed, bad, baselines = single.experimental_data()
    reliability = pd.read_csv(REPORT_DATA / "top2_mutation_count_spearman_by_task.csv")
    rho_lookup = reliability.groupby(["task", "mutation_count"]).spearman.min().to_dict()
    bounds = single.label_bounds()
    original_per_count = single.MAX_PER_COUNT
    original_per_task = single.MAX_PER_TASK
    single.MAX_PER_COUNT = 2500
    single.MAX_PER_TASK = 10000
    output = {}
    try:
        for task in single.TASKS:
            selected, _, _, _ = single.select_task(
                task, pool, models_by_task[task], predictions, observed, bad, baselines,
                rho_lookup, bounds,
            )
            compact, _ = keep_task_predictions(selected, prediction_pairs(selected))
            output[task] = add_wetlab_priority_score(compact)
    finally:
        single.MAX_PER_COUNT = original_per_count
        single.MAX_PER_TASK = original_per_task
    return output


def initial_low_confidence_prefix(cif_path, threshold=70.0):
    structure = MMCIFParser(QUIET=True).get_structure("reference", cif_path)
    chain = next(structure.get_models())["A"]
    rows = []
    for residue in chain:
        values = [atom.get_bfactor() for atom in residue.get_atoms()]
        rows.append((int(residue.id[1]), residue.resname, float(np.mean(values))))
    prefix = 0
    for position, _, confidence in rows:
        if confidence >= threshold:
            break
        prefix = position
    return prefix, rows


def signal_boundaries():
    eyfp_prefix, eyfp_rows = initial_low_confidence_prefix(
        PLM / "test_data/EYFP_TMP/wt-eyfp_model.cif"
    )
    tem1_prefix, tem1_rows = initial_low_confidence_prefix(
        PLM / "test_data/TEM1_metal_v2/tem1_wt_model.cif"
    )
    if eyfp_prefix != 10 or tem1_prefix != 24:
        raise RuntimeError(f"Unexpected N-terminal confidence prefixes: EYFP={eyfp_prefix}, TEM1={tem1_prefix}")
    boundaries = {
        "EYFP": {
            "candidate_position_end": eyfp_prefix - 6,
            "full_sequence_position_end": eyfp_prefix,
            "rule": "AF3 N-terminal consecutive mean pLDDT < 70; subtract fixed KIEELE offset 6",
        },
        "TEM1": {
            "candidate_position_end": 24,
            "full_sequence_position_end": 24,
            "rule": "User-specified residues 1-24 (H24); AF3 independently gives the same <70 prefix",
        },
    }
    confidence_rows = []
    for protein, values in (("EYFP", eyfp_rows), ("TEM1", tem1_rows)):
        for position, residue, confidence in values:
            confidence_rows.append({
                "protein": protein,
                "full_sequence_position": position,
                "residue": residue,
                "mean_plddt": confidence,
                "below_70": confidence < 70,
            })
    return boundaries, pd.DataFrame(confidence_rows)


def signal_mutations(value, boundary):
    hits = []
    for part in str(value).split(","):
        match = re.fullmatch(r"[A-Z](\d+)[A-Z]", part)
        if not match:
            raise ValueError(f"Malformed mutation: {part}")
        if int(match.group(1)) <= boundary:
            hits.append(part)
    return hits


def ordered_condition_tasks(group, task):
    if group == "EYFP_pH":
        natural = [f"EYFP_pH_{value}_fitness" for value in ("4.5", "5", "6", "7", "8", "9", "9.5")]
        if task == "EYFP_all_pH_high":
            return natural
        if task == "EYFP_strong_acid_high":
            targets = natural[:3]
            return targets + [value for value in natural if value not in targets]
        value = task.removeprefix("EYFP_pH_").removesuffix("_high_fitness").replace("_", ".")
        target = f"EYFP_pH_{value}_fitness"
        return [target] + [item for item in natural if item != target]

    if group == "EYFP_temperature":
        natural = [f"EYFP_temp_{value}_fitness" for value in (15, 20, 25, 30, 35, 40, 42, 45)]
        match = re.search(r"EYFP_(\d+)C", task)
        target = f"EYFP_temp_{match.group(1)}_fitness"
        if task.endswith("high_fitness_high_Tm"):
            return [target, "EYFP_45C_adj_melting_temperature"] + [
                item for item in natural if item != target
            ]
        return [target] + [item for item in natural if item != target] + [
            "EYFP_45C_adj_melting_temperature"
        ]

    if group == "TEM1_temperature":
        temperatures = (20, 25, 30, 35, 40, 42)
        if task == "TEM1_all_temperature_high_Vmax":
            return [f"TEM1_temp_{value}_log10Vmax_median" for value in temperatures]
        match = re.search(r"TEM1_(\d+)C", task)
        target_temperature = int(match.group(1))
        if task.endswith("high_Vmax_low_Km"):
            order = [target_temperature] + [value for value in temperatures if value != target_temperature]
            return [
                f"TEM1_temp_{value}_{target}"
                for value in order for target in ("log10Vmax_median", "log10Km_median")
            ]
        target = "log10Cata" if task.endswith("high_Cata") else "log10Vmax_median"
        order = [target_temperature] + [value for value in temperatures if value != target_temperature]
        return [f"TEM1_temp_{value}_{target}" for value in order]

    if group == "TEM1_metal":
        match = re.match(r"TEM1_(Fe|Ni|Noion)", task)
        primary = match.group(1)
        if task.endswith(("activation", "inhibition")):
            order = [primary, "Noion"] + [ion for ion in ("Fe", "Ni") if ion != primary]
        else:
            order = [primary] + [ion for ion in ("Fe", "Ni", "Noion") if ion != primary]
        return [f"TEM1_metal_{ion}_log10Vmax_median" for ion in order]
    raise ValueError((group, task))


def add_all_condition_predictions(frame, protein, tasks, pool, predictions, models_by_task):
    output = frame[["mutation", "mutation_count", "mutant_full_sequence"]].copy()
    protein_pool = pool[pool.protein.eq(protein)]
    variant_ids = output.mutation.map(protein_pool.set_index("variant").variant_id)
    if variant_ids.isna().any():
        raise RuntimeError(f"{protein}: {int(variant_ids.isna().sum())} package variants absent from pool")
    for task in tasks:
        prefix = task_prefix(task)
        models = [model for model in MODEL_ORDER if model in models_by_task[task]]
        if len(models) != 2:
            raise RuntimeError(f"{task}: expected two models, found {models}")
        columns = []
        for model in models:
            record = predictions[(task, model)]
            lookup = pd.Series(record["prediction"], index=record["variant_ids"])
            column = f"predicted_{prefix}_{MODEL_SLUG[model]}"
            output[column] = variant_ids.map(lookup)
            columns.append(column)
        output[f"abs_model_difference_{prefix}"] = np.abs(output[columns[0]] - output[columns[1]])
    priority_columns = [
        column for column in frame
        if column in {
            "wetlab_priority_score", "engineering_value_score", "interpretability_priority_score",
            "wetlab_priority_rank", "experimental_priority_tier", "recommendation_status",
            "minimum_component_task_spearman",
        }
    ]
    for column in priority_columns:
        output[column] = frame[column].to_numpy()
    return output


def standard_registries(expanded_singles):
    rows = []
    for group, paths in source_groups().items():
        for path in paths:
            task = task_name(path)
            if path.parent.name == "single_condition":
                source = pd.read_csv(path, usecols=["task"], nrows=1).task.iloc[0]
                ranked = expanded_singles[source]
            else:
                ranked, _ = compact_frame(path)
            rows.append({
                "group": group,
                "task": task,
                "protein": "EYFP" if group.startswith("EYFP") else "TEM1",
                "ranked": ranked,
                "original_source": str(path),
            })
    return rows


def model_prediction_series(predictions, task, model):
    record = predictions[(task, model)]
    return pd.Series(record["prediction"], index=record["variant_ids"])


def metal_response_rankings(pool, predictions, models_by_task):
    frame = pool[pool.protein.eq("TEM1") & pool.mutation_count.between(1, 5)].copy()
    experimentally_observed = observed_variants()
    experimental_sets = experimental_single_sets()
    reliability = pd.read_csv(REPORT_DATA / "top2_mutation_count_spearman_by_task.csv")
    rho_lookup = reliability.groupby(["task", "mutation_count"]).spearman.min().to_dict()
    manifest = pd.read_csv(
        TOP2 / "conditioned_training_manifest_16k.csv.gz", usecols=["task", "label"]
    )
    bounds = {}
    for task, task_frame in manifest.groupby("task"):
        lower = float(task_frame.label.quantile(0.001))
        upper = float(task_frame.label.quantile(0.999))
        padding = 0.10 * (upper - lower)
        bounds[task] = (lower - padding, upper + padding)
    endpoints = metal_endpoints()
    output = {}
    for ion in ("Fe", "Ni"):
        ion_task = f"TEM1_metal_{ion}_log10Vmax_median"
        noion_task = "TEM1_metal_Noion_log10Vmax_median"
        for mode in ("activation", "inhibition"):
            objective = f"TEM1_{ion}_{mode}"
            observed_singles, allowed_singles = experimental_sets[objective]
            scored = frame[~frame.variant.isin(experimentally_observed)].copy()
            scored["known_bad_component_count"] = scored.variant.map(
                lambda value: sum(part in observed_singles - allowed_singles for part in value.split(","))
            )
            signed_standardized = []
            plausibility = []
            extended_plausibility = []
            task_columns = {}
            for task, direction in (
                (ion_task, 1 if mode == "activation" else -1),
                (noion_task, -1 if mode == "activation" else 1),
            ):
                columns = []
                margins = []
                for model in [value for value in MODEL_ORDER if value in models_by_task[task]]:
                    record = predictions[(task, model)]
                    slug = MODEL_SLUG[model]
                    column = f"predicted_{task_prefix(task)}_{slug}"
                    scored[column] = scored.variant_id.map(model_prediction_series(predictions, task, model))
                    margin = scored[column] - record["wt_prediction"]
                    margins.append(margin)
                    signed_standardized.append(
                        direction * margin / max(record["validation_rmse"], 1e-8)
                    )
                    lower, upper = bounds[task]
                    plausibility.extend((scored[column].ge(lower), scored[column].le(upper)))
                    labels = manifest.loc[manifest.task.eq(task), "label"]
                    core_lower = float(labels.quantile(0.001))
                    core_upper = float(labels.quantile(0.999))
                    extended_padding = 0.50 * (core_upper - core_lower)
                    extended_plausibility.extend((
                        scored[column].ge(core_lower - extended_padding),
                        scored[column].le(core_upper + extended_padding),
                    ))
                    columns.append(column)
                task_columns[task] = (columns, margins)
                scored[f"abs_model_difference_{task_prefix(task)}"] = np.abs(
                    scored[columns[0]] - scored[columns[1]]
                )
            scored["minimum_standardized_margin"] = pd.concat(
                signed_standardized, axis=1
            ).min(axis=1)
            scored["minimum_component_task_spearman"] = scored.mutation_count.map(
                lambda count: min(
                    rho_lookup.get((ion_task, int(count)), np.nan),
                    rho_lookup.get((noion_task, int(count)), np.nan),
                )
            )
            directional_unbounded = (
                scored.minimum_standardized_margin.gt(0)
                & scored.known_bad_component_count.eq(0)
                & scored.minimum_component_task_spearman.ge(0.50)
            )
            directional = directional_unbounded & pd.concat(plausibility, axis=1).all(axis=1)
            extended_directional = directional_unbounded & pd.concat(
                extended_plausibility, axis=1
            ).all(axis=1)
            ion_margins = pd.concat(task_columns[ion_task][1], axis=1)
            noion_margins = pd.concat(task_columns[noion_task][1], axis=1)
            if mode == "activation":
                noion_drop = 0.5 * (
                    endpoints["Noion"]["wt_vmax"] - endpoints["Noion"]["inactive_vmax"]
                )
                strict = directional & ion_margins.min(axis=1).ge(0.05) & (-noion_margins).min(axis=1).ge(noion_drop)
            else:
                ion_drop = 0.5 * (
                    endpoints[ion]["wt_vmax"] - endpoints[ion]["inactive_vmax"]
                )
                strict = directional & noion_margins.min(axis=1).ge(0.05) & (-ion_margins).min(axis=1).ge(ion_drop)
            selected = scored[directional_unbounded].copy()
            selected["recommendation_status"] = np.select(
                [
                    strict.loc[selected.index],
                    directional.loc[selected.index],
                    extended_directional.loc[selected.index],
                ],
                ["strict_core", "directional_core", "directional_extended_domain"],
                default="directional_unbounded_exploratory",
            )
            phenotype = relative_percentile(selected.minimum_standardized_margin, True)
            agreement_values = selected[[
                f"abs_model_difference_{task_prefix(ion_task)}",
                f"abs_model_difference_{task_prefix(noion_task)}",
            ]].mean(axis=1)
            agreement = relative_percentile(agreement_values, False)
            simplicity = 1 - (selected.mutation_count - 1) / 4
            selected["wetlab_priority_score"] = (
                100 * (0.70 * phenotype + 0.20 * agreement + 0.10 * simplicity)
            ).round(2)
            base = selected[["variant", "mutation_count", "aa_sequence"]].rename(columns={
                "variant": "mutation", "aa_sequence": "mutant_full_sequence"
            })
            prediction_columns = []
            for task in (ion_task, noion_task):
                prediction_columns.extend(task_columns[task][0])
                prediction_columns.append(f"abs_model_difference_{task_prefix(task)}")
            for column in prediction_columns:
                base[column] = selected[column]
            base["wetlab_priority_score"] = selected.wetlab_priority_score
            base["recommendation_status"] = selected.recommendation_status
            base["minimum_component_task_spearman"] = selected.minimum_component_task_spearman
            base["_tier_rank"] = selected.recommendation_status.map({
                "strict_core": 4,
                "directional_core": 3,
                "directional_extended_domain": 2,
                "directional_unbounded_exploratory": 1,
            })
            output[objective] = base.sort_values(
                ["_tier_rank", "wetlab_priority_score", "mutation_count"],
                ascending=[False, False, True],
            ).reset_index(drop=True)
    return output


def metal_registries(expanded_singles, pool, predictions, models_by_task):
    response = metal_response_rankings(pool, predictions, models_by_task)
    curated = {}
    directory = CANDIDATES / "TEM1_metal_experimental_priority/by_objective"
    for path in sorted(directory.glob("*.csv")):
        source = pd.read_csv(path, low_memory=False).sort_values("combined_priority_rank_within_task")
        task = path.stem.removesuffix("_experimental_priority")
        curated[task] = {
            "path": path,
            "frame": pd.DataFrame({
                "mutation": source.variant,
                "engineering_value_score": source.engineering_value_score,
                "interpretability_priority_score": source.interpretability_priority_score,
                "previous_combined_priority_score": source.combined_priority_score,
                "previous_combined_priority_rank": source.combined_priority_rank_within_task,
                "experimental_priority_tier": source.experimental_priority_tier,
            }),
        }

    rows = []
    for task, prior_record in curated.items():
        prior = prior_record["frame"]
        match = re.fullmatch(r"TEM1_(Fe|Ni|Noion)_(.+)", task)
        ion, objective = match.groups()
        if objective in {"activation", "inhibition"}:
            ranked = response[task].copy()
        else:
            source_task = f"TEM1_metal_{ion}_log10Vmax_median"
            ranked = expanded_singles[source_task].copy()
        ranked = ranked.merge(prior, on="mutation", how="left")
        ranked["_previously_curated"] = ranked.previous_combined_priority_rank.notna().astype(int)
        ranked["_previous_rank"] = ranked.previous_combined_priority_rank.fillna(np.inf)
        secondary = ["_previously_curated", "_previous_rank"]
        ascending = [False, True]
        if "_tier_rank" in ranked:
            secondary.append("_tier_rank"); ascending.append(False)
        secondary += ["wetlab_priority_score", "mutation_count"]
        ascending += [False, True]
        ranked = ranked.sort_values(secondary, ascending=ascending).reset_index(drop=True)
        ranked = ranked.drop(columns=[column for column in ("_previously_curated", "_previous_rank", "_tier_rank") if column in ranked])
        ranked["wetlab_priority_rank"] = np.arange(1, len(ranked) + 1)
        compact_columns = ["mutation", "mutation_count", "mutant_full_sequence"]
        compact_columns += [
            column for column in ranked
            if column.startswith(("predicted_", "abs_model_difference_"))
        ]
        compact_columns += [
            column for column in (
                "wetlab_priority_score", "wetlab_priority_rank", "engineering_value_score",
                "interpretability_priority_score", "previous_combined_priority_score",
                "experimental_priority_tier", "recommendation_status",
                "minimum_component_task_spearman",
            ) if column in ranked
        ]
        ranked = ranked[list(dict.fromkeys(compact_columns))]
        rows.append({
            "group": "TEM1_metal",
            "task": task,
            "protein": "TEM1",
            "ranked": ranked.reset_index(drop=True),
            "original_source": str(prior_record["path"]),
        })
    return rows


def write_readme(index, boundaries):
    lines = [
        "# 全任务湿试验候选包", "",
        "每个任务均提供四个版本：未过滤简约版、信号肽过滤简约版、未过滤全条件预测版、信号肽过滤全条件预测版。所有文件最多 500 条，并保持原任务优先级顺序。严格候选不足 500 时保留全部候选，实际数量与缺口记录在索引中，不使用低置信候选补足。", "",
        "## 信号肽/低置信 N 端规则", "",
        f"- TEM1：排除任何包含 1–24 位突变的候选；24 位为 H。结构的连续 N 端 mean pLDDT <70 区间也恰为 1–24。",
        f"- EYFP：AF3 结构完整序列 1–10 位连续 mean pLDDT <70。实验突变编号不含固定 N 端 KIEELE 六位，因此排除候选编号 1–{boundaries['EYFP']['candidate_position_end']}。该规则是按用户指定的结构置信度操作定义，不表示 EYFP 生物学上已证实存在信号肽。", "",
        "## 全条件列", "",
        "- 每个条件均列出该任务 top2 PLM 的两个原始回归预测和绝对差。",
        "- 目标条件排在最前；其余温度或 pH 按数值从低到高排列。",
        "- EYFP 温度表最后补充 Tm；TEM1 Vmax+低 Km 表对每个温度依次给出 Vmax、Km。",
        "- fitness 越高越好；Tm 单位为摄氏度；Vmax、Km、Cata 保持训练标签的 log10 标度；Km 越低越好。", "",
        "- 金属响应任务保留 `recommendation_status`：`strict_core` 最优，随后依次为 `directional_core`、`directional_extended_domain` 和 `directional_unbounded_exploratory`；扩展/无界层不能与严格候选等价。", "",
        "## 目录版本", "",
        "| file | meaning |", "|---|---|",
        "| `unfiltered_compact.csv` | 不排除信号肽/N 端突变的简约版。 |",
        "| `signal_peptide_filtered_compact.csv` | 排除信号肽/N 端突变的简约版。 |",
        "| `unfiltered_all_conditions.csv` | 不过滤，并列出同类全部实验条件预测。 |",
        "| `signal_peptide_filtered_all_conditions.csv` | 过滤后，并列出同类全部实验条件预测。 |", "",
        "## 索引", "",
        "完整机器可读索引：[`task_package_index.csv`](task_package_index.csv)。", "",
        "全部任务压缩包：[`../wetlab_task_packages.zip`](../wetlab_task_packages.zip)。", "",
        "| group | task | available | unfiltered | filtered | filtered shortfall | directory |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in index.itertuples(index=False):
        lines.append(
            f"| `{row.group}` | `{row.task}` | {row.available_ranked_candidates} | "
            f"{row.unfiltered_rows} | {row.signal_filtered_rows} | {row.signal_filtered_shortfall_to_500} | "
            f"[`{row.task}`]({row.group}/{row.task}/) |"
        )
    (OUT / "README_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pool = single.build_pool()
    decisions, results = selected_results()
    predictions, models_by_task, model_metadata = predict_all_conditions(
        pool, decisions, results
    )
    model_metadata.to_csv(OUT / "all_condition_prediction_head_metadata.csv", index=False)
    expanded_singles = expanded_single_condition_rankings(
        pool, predictions, models_by_task, results
    )
    boundaries, confidence = signal_boundaries()
    confidence.to_csv(OUT / "reference_structure_residue_plddt.csv", index=False)
    pd.DataFrame([
        {"protein": protein, **values} for protein, values in boundaries.items()
    ]).to_csv(OUT / "signal_peptide_boundaries.csv", index=False)

    registries = standard_registries(expanded_singles) + metal_registries(
        expanded_singles, pool, predictions, models_by_task
    )
    index_rows = []
    audit_rows = []
    for registry in registries:
        group, task, protein = registry["group"], registry["task"], registry["protein"]
        ranked = registry["ranked"].drop_duplicates("mutation").reset_index(drop=True)
        boundary = boundaries[protein]["candidate_position_end"]
        hits = ranked.mutation.map(lambda value: signal_mutations(value, boundary))
        keep = hits.map(len).eq(0)
        for mutation, hit_values in zip(ranked.loc[~keep, "mutation"], hits[~keep]):
            audit_rows.append({
                "group": group,
                "task": task,
                "protein": protein,
                "mutation": mutation,
                "excluded_signal_region_mutations": ";".join(hit_values),
                "candidate_position_end": boundary,
            })

        unfiltered = ranked.head(MAX_ROWS).copy()
        filtered = ranked[keep].head(MAX_ROWS).copy()
        for frame in (unfiltered, filtered):
            if "wetlab_priority_rank" in frame:
                frame["wetlab_priority_rank"] = np.arange(1, len(frame) + 1)
        tasks = ordered_condition_tasks(group, task)
        unfiltered_all = add_all_condition_predictions(
            unfiltered, protein, tasks, pool, predictions, models_by_task
        )
        filtered_all = add_all_condition_predictions(
            filtered, protein, tasks, pool, predictions, models_by_task
        )
        directory = OUT / group / task
        directory.mkdir(parents=True, exist_ok=True)
        files = {
            "unfiltered_compact": unfiltered,
            "signal_peptide_filtered_compact": filtered,
            "unfiltered_all_conditions": unfiltered_all,
            "signal_peptide_filtered_all_conditions": filtered_all,
        }
        relative = {}
        for name, frame in files.items():
            path = directory / f"{name}.csv"
            frame.to_csv(path, index=False)
            relative[name] = str(path.relative_to(OUT))
        index_rows.append({
            "group": group,
            "task": task,
            "protein": protein,
            "signal_region_candidate_positions": f"1-{boundary}",
            "available_ranked_candidates": len(ranked),
            "unfiltered_rows": len(unfiltered),
            "signal_filtered_available_candidates": int(keep.sum()),
            "signal_filtered_rows": len(filtered),
            "unfiltered_shortfall_to_500": max(0, MAX_ROWS - len(unfiltered)),
            "signal_filtered_shortfall_to_500": max(0, MAX_ROWS - len(filtered)),
            "excluded_candidates_in_ranked_pool": int((~keep).sum()),
            "all_condition_task_order": ";".join(tasks),
            "original_source": registry["original_source"],
            **{f"{name}_file": value for name, value in relative.items()},
        })
        print(group, task, len(ranked), len(unfiltered), len(filtered), flush=True)

    index = pd.DataFrame(index_rows).sort_values(["group", "task"]).reset_index(drop=True)
    index.to_csv(OUT / "task_package_index.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(OUT / "signal_peptide_exclusion_audit.csv", index=False)
    write_readme(index, boundaries)
    print({
        "tasks": len(index),
        "csv_files": 4 * len(index) + 4,
        "tasks_unfiltered_500": int(index.unfiltered_rows.eq(500).sum()),
        "tasks_filtered_500": int(index.signal_filtered_rows.eq(500).sum()),
        "output": str(OUT),
    })


if __name__ == "__main__":
    main()

# Script Index

## Data Preparation

- `scripts/prepare_conditioned_benchmarks.py`：pH、金属离子、温度原始数据转统一 long-table。
- `scripts/build_conditioned_training_manifest.py`：生成固定、模型无关、活动平衡的训练/验证/测试 manifest。
- `scripts/prepare_tem1_metal_v2_benchmark.py`：TEM1 金属 v2 的 Km/Vmax 数值区间分层分割。
- `scripts/prepare_top2_16k_extension.py`：把可扩展任务补到 16k。

## Embedding Extraction

- `scripts/extract_conditioned_saprot_embeddings.py`：SaProt-650M。
- `scripts/analysis/extract_conditioned_dplm2.py`：DPLM-2-650M（EYFP）。
- `scripts/analysis/extract_conditioned_dplm2_tem1.py`：DPLM-2-650M（TEM1）。
- `scripts/tools/extract_conditioned_esmc600.py`：ESMC-600M。
- `scripts/extract_top2_16k_embeddings.py`：top2 16k 增量嵌入。
- `scripts/extract_tem1_metal_v2_embeddings.py`：TEM1 metal v2 嵌入复用与增量。

## Training And Evaluation

- `scripts/saprot_temperature_benchmark.py`：原始 SaProt benchmark 与通用评估函数。
- `scripts/analysis/dplm2_temperature_benchmark.py`：DPLM-2 公平 benchmark。
- `scripts/tools/esmc_temperature_benchmark.py`：ESMC-600M/6B 公平 benchmark。
- `scripts/fit_conditioned_embeddings.py`：conditioned manifest 多规模 RidgeCV 训练。
- `scripts/fit_tem1_metal_v2_embeddings.py`：TEM1 metal v2 多规模训练。
- `scripts/generate_all_task_validation_diagnostics.py`：验证集预测图与指标。
- `scripts/generate_tem1_temperature_publication_metrics.py`：TEM1 温度发表级指标。

## Candidate Generation And Screening

- `scripts/prepare_steering_saturation_scan.py`：单点饱和扫描。
- `scripts/prepare_multimodel_high_activity_candidates.py`：多模型高活性候选构建。
- `scripts/crossvalidate_multimodel_high_activity_candidates.py`：多模型交叉验证。
- `scripts/generate_top2_steering_candidates.py`：top2 模型 steering。
- `scripts/generate_single_condition_candidates.py`：单条件候选。
- `scripts/generate_saprot_screened_strict_proposals.py`：严格 WT 参照筛选。
- `scripts/select_strict_conditioned_candidates.py`：严格 conditioned 候选。
- `scripts/score_metal_noion_inactive_rescue.py`、`scripts/score_tem1_metal_full_scan_combinatorial_v5.py`：金属离子任务评分。
- `scripts/export_readable_condition_candidate_csvs.py`、`scripts/export_candidate_task_csvs.py`：可读 CSV 导出。

## Interpretability

- `scripts/prepare_combined_sae_interpretability.py`：combined SAE 分析集。
- `scripts/extract_combined_sae_interpretability.py`：ESMC-6B combined SAE 特征提取。
- `scripts/analyze_combined_sae_interpretability.py`：combined SAE 位点/特征/机制分析。
- `scripts/generate_tem1_metal_specific_sae_candidates_v3.py`、`scripts/generate_tem1_metal_full_specific_sae_candidates_v3.py`：TEM1 金属机制候选。
- `scripts/analyze_metal_sae_residue_features.py`：残基级 SAE 分析。

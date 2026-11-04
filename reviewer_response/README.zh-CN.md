[English](README.md) | **中文（简体）**

---

# 审稿意见回复分析（TEM-1 温度研究）

本目录收录答复 *"Temperature-resolved in vivo kinetic landscapes guide AI-driven tailoring of enzyme performance"*（Vita，稿件号 Vita-2026-0306）审稿意见时所使用的分析代码与汇总结果。每项分析对应一条审稿意见，脚本可从论文的确定性划分（以及重训实验所需的冻结 embedding 缓存）重新生成 `results/` 中的汇总表与图。

## 目录结构

```text
reviewer_response/
├── scripts/                    分析、绘图与校验脚本
├── results/
│   ├── tables/                 汇总指标（CSV，另含 1 个 membership parquet）
│   ├── figures/                出版级图 PDF（PNG 可由脚本重新生成）
│   ├── predictions/            逐变体预测（规范划分，18 个 parquet）
│   └── position_holdout_gradient/
│       ├── summary.csv                 梯度全量汇总（10/15/20%）
│       ├── primary_summary.csv         纯留出位置主结果切片
│       ├── metrics.csv                 逐任务/种子/比例/头的指标
│       ├── non_plm/                    匹配的非 PLM 头（8 种方法）
│       ├── design.json, split_feasibility.csv, held_positions.csv, validation.json
│       └── README.md
└── results/target_specific_validation.json    独立校验报告
```

## 分析内容与对应审稿意见

| 审稿意见 | 问题 | 脚本 | 随库结果 |
| --- | --- | --- | --- |
| 2-16 | 非 PLM 基线与冻结 PLM 头对比 | `r16_baselines.py`、`r16_figure.py` | `review2_16_baselines_*` |
| 2-16（补充） | 替换新颖性留出（全部已见/混合/全部未见） | `r16b_novel_holdout.py`、`r16b_figure.py` | `review2_16_novel_holdout_*` |
| 2-17 | 到最近训练变体的距离分层 | `r17_generalization.py`、`r17_hamming_mae.py`、`r17_figure.py` | `review2_17_hamming_*` |
| 2-17 | 位置留出重训（固定 8k，10/15/20%） | `prepare_position_gradient.py`、`r17_position_gradient.py`、`r17_nonplm_gradient.py`、`replay_nonplm_heads.py`、`canonicalize_nonplm_zero_features.py`、两个绘图脚本、两个校验脚本 | `results/position_holdout_gradient/`、`review2_17_position_holdout_*`、`review2_17_nonplm_*` |
| 2-18 | 12 个验证变体的新颖性；位置排除恢复分析 | `r18_novelty.py` | `review2_18_*`（补充表 S18-1…S18-6） |
| 3-1 | 位置覆盖度与预测误差 | `r31_coverage.py`、`r31_figure.py` | `review3_1_*` |
| 3-2 | 组成单突变的可得性 | `r32_missing_mutations.py` | `review3_2_*` |
| 3-3 | 嵌套训练规模（1k/2k/4k/8k） | `r33_nested_sizes.py` | `review3_3_*` |
| 补充 | 测试集实测值 vs 预测值（SaProt-650M / ESMC-600M） | `r34_test_pred_obs.py` | `review2_17_test_pred_obs_*` |
| 数据可得性 | 每张图的绘图源数据 CSV | `export_figure_source_data.py` | `results/source_data/`（可重新生成） |
| 稿件补充图 | S16-1…4、Sxx17-1/2、S3-1、S3-3 草稿 | `make_manuscript_supp_figs.py` | 可重新生成 |
| embedding | 验证变体/全库的 embedding 抽取 | `extract_response_embeddings.py`、`extract_universe_embeddings.py`、`extract_universe_dplm2.py` | `results/embeddings/`（可重新生成） |

`validate_target_figures.py` 会对随库的汇总表与图文件做独立复核（用已保存预测重算指标、PDF 文本检查、覆盖度区间检查）；原始 assay 与交接文件缺失时自动跳过对应检查。

## 路径与数据

所有路径在 `scripts/review_common.py` 中集中解析，支持仓库根目录 `.env`（见 `.env.example`）：

| 变量 | 含义 | 默认值 |
| --- | --- | --- |
| `PLM_CONDITIONED_ROOT` | 条件化训练根目录：8k/16k manifest、embedding 缓存、`results/` | `reviewer_response/data/conditioned_training` |
| `PLM_TEM1_RAW_DIR` | 原始温度分辨 assay 目录（assay CSV、WT FASTA/CIF） | `reviewer_response/data/raw_temperature_TEM1` |
| `PLM_TEM1_LONG_CSV` | 全库留出评估用的长表 | `$PLM_CONDITIONED_ROOT/TEM1_temperature_kinetics_long.csv` |
| `PLM_TEM1_RAW_CSV` | `PLM_TEM1_RAW_DIR` 内的原始 assay 文件名 | `KV_g_filtered_30_delete2p_forAI.csv` |
| `PLM_SAPROT_MODEL_DIR` | SaProt-650M 权重（仅抽取 embedding 需要） | `models/SaProt_650M_AF2` |
| `PLM_FOLDSEEK_BIN` | Foldseek 可执行文件（仅抽取需要） | `foldseek` |
| `PLM_DPLM_STRUCTURES_DIR` | DPLM-2 结构输入（仅抽取需要） | `data/dplm_structures` |

**不随库分发**的大体积输入：原始 assay 表、长表、条件化 manifest、冻结 embedding（`*.npz`）、拟合头（`*.joblib`）以及重训实验的逐配置预测；它们产生的汇总结果已提交在 `results/`。

## 复现

```bash
conda env create -f environment.yml        # 仓库根目录
conda activate plm_variant_engineering
cp .env.example .env                        # 按需填写 PLM_* 路径

cd reviewer_response/scripts
python r16_baselines.py                     # 生成汇总表
python r16_figure.py                        # 生成图 PDF/PNG
python validate_target_figures.py           # 独立校验
```

每个脚本均可独立运行，输出写入 `reviewer_response/results/`。重训实验还需要冻结 embedding 缓存，按 `prepare_position_gradient.py` → `r17_position_gradient.py` → `r17_nonplm_gradient.py` 顺序执行（详见 `results/position_holdout_gradient/README.md`）。

## 说明与注意事项

- 所有学习头均为**冻结** PLM embedding 上的 ridge 回归；本文不微调 PLM。
- 规范 8k/16k 划分为确定性、序列不相交；位置留出实验保留原 validation/test 序列，从完整 assay 池重新采样 8,000 条训练变体（3,600 active + 4,400 inactive）。
- 位置留出结果只展示 **10%、15%、20%**：5% 的纯留出评估组过小（test-only 仅 6–28 个变体），更大比例会明显缩小重训集；5% 档仍保留在 `metrics.csv` 中。
- 常数参考预测器（位置锁定 ridge、训练标签 mean/median）在纯留出位置上**不可排序**，其 Spearman 与 R² 记为 `NA`，绝不记 0。

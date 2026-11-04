[English](README.md) | **中文（简体）**

---

# PLM Variant Engineering

统一整理用于蛋白质突变文库建模的代码：用 SaProt-650M、DPLM-2-650M、ESMC-600M/6B 提取冻结嵌入，训练回归头，评估 Spearman / Pearson / RMSE / MAE / R²，并进行单点饱和扫描、多点组合、严格筛选、steering 和 combined SAE 可解释性分析。

该仓库是把此前分散在 `SaProt/`、`dplm/`、`esm/` 下的训练与筛选脚本整合后的可上传版本。所有脚本统一从 `scripts/paths.py` 读取路径，不再依赖 `/home/admin1` 下的固定目录。

## Layout

```text
scripts/                        训练、评估、候选筛选、报告脚本
scripts/paths.py                所有脚本共享的路径配置
scripts/analysis/               DPLM-2 嵌入提取与 benchmark 包装
scripts/tools/                  ESMC 嵌入提取与 benchmark 包装
src/plm_variant_engineering/    可安装的 Python 包与统一入口
utils/                          SaProt foldseek 等公共工具
vendor/byprot/                  DPLM-2/ByProt 运行源码（Apache-2.0）
vendor/openfold/                DPLM-2 PDB tokenization 所需 openfold 纯 Python 源码
data/                           数据目录（不提交原始大文件）
models/                         PLM checkpoint 目录（不提交权重）
output/                         输出目录（不提交生成文件）
tools/                          迁移/修复脚本
tests/                          冒烟测试
reviewer_response/              审稿意见回复分析、汇总结果与校验
```

## One Environment

仓库目标是尽可能只用一个 conda 环境运行三套模型。当前环境文件基于 Python 3.12、PyTorch 2.6、Biohub transformers（含 ESMC 架构）、DPLM-2/ByProt 和 SaProt 的 `transformers.EsmModel` 路径。

```bash
conda env create -f environment.yml
conda activate plm_variant_engineering
pip install -e . --no-deps
```

如果你已经安装了 `esmc` 等环境，也可以直接用同一个 Python 3.12 环境安装 `requirements.txt`。DPLM-2 的 `byprot` 与 openfold 纯 Python 代码已在 `vendor/` 内，`scripts/paths.py` 会在导入时自动加入 `sys.path`。

## Paths

复制 `.env.example` 为 `.env` 并填写本机路径：

```bash
cp .env.example .env
```

核心变量：

- `PLM_ROOT`：原始数据目录，预期包含 `test_data/EYFP_TMP`、`test_data/TEM1_metal_v2` 等。
- `PLM_DATA_ROOT`：本仓库数据目录，默认 `data/`。
- `PLM_OUTPUT_ROOT`：结果目录，默认 `output/`。
- `PLM_MODEL_ROOT`：本地模型目录，默认 `models/`。
- `PLM_FOLDSEEK_BIN`：Foldseek 可执行文件。
- `PLM_HF_HUB_ROOT`：Hugging Face hub 缓存。
- `PLM_SAPROT_MODEL_DIR`：SaProt_650M_AF2 checkpoint 目录。
- `PLM_DPLM_STRUCTURES_DIR`：DPLM-2 使用的 wild-type PDB 文件目录。
- `PLM_INTEGRATED_DATA_ROOT`：原始湿实验 pH/metal 数据目录。

## Quick Start

```bash
# 1. 从原始实验表生成统一 long-table
python run.py prepare-data

# 2. 生成模型无关、活动/数值区间均衡的训练-验证-测试清单
python run.py build-manifest

# 3. 分别提取三套模型嵌入（需要 GPU 和本地 checkpoint）
python run.py extract-saprot
python run.py extract-dplm2
python run.py extract-esmc600

# 4. 训练 RidgeCV 头并输出各训练规模指标
python scripts/fit_conditioned_embeddings.py \
  --model SaProt-650M \
  --embeddings output/conditioned_training/saprot_650m_embeddings.npz \
  --output output/conditioned_training/results/saprot_650m.csv

# 5. 验证集实验值 vs 预测值诊断图和指标
python run.py diagnostics
```

## Mini TEM1 Temperature Fixture

`data/mini_tem1_temperature/` 包含一个小型、可跟踪的 TEM1 温度 fixture：仅 7 个基因型、20–42°C、三个动力学目标。包含训练/验证/测试清单、mini 变体的真实 PLM 嵌入、已提交的 Ridge 头，以及一个无需 GPU 的评估器：

```bash
python -m pytest tests -q
python scripts/evaluate_mini_tem1_temperature.py
```

vendored OpenFold 代码仅用于把用户提交的 PDB/CIF 解析为 DPLM-2 结构 token。本仓库不附带 AlphaFold/ESMFold 结构预测栈或结构预测解码器。

候选筛选与 SAE 分析脚本均保留在 `scripts/` 中，具体入口见 `docs/scripts_index.md`。多数候选脚本读 `output/conditioned_training/candidates/` 与 `output/conditioned_training/top2_16k/`，可直接复用此前的生成结果，也可在准备好 manifest 和嵌入后重新运行。

## Data And Models

- 原始 TSV/CSV/CIF/FASTA 不提交到 GitHub，按 `data/README.md` 的目录结构放置。
- 完整训练集得到的 TEM1 温度 Ridge 头和 mini 嵌入会提交到 GitHub；完整基础
  PLM checkpoint 不提交，按 `models/README.md` 下载后可重新提取嵌入和训练。
- `output/` 下所有 `.npz`、`.csv.gz`、`.joblib`、HTML 和图片均通过 `.gitignore` 排除。

## Reproducibility

训练头使用固定随机种子和统一策略：

- 失活变体目标比例 20%
- 训练集 1k / 2k / 4k / 8k（部分任务扩展至 16k）
- 验证集和测试集按活动类别分层，金属任务额外按 Km/Vmax 联合五分位数分层
- 回归头为 `StandardScaler + RidgeCV`，指标包含 Spearman、Pearson、RMSE、MAE、R²
- 三个模型的训练集、验证集、测试集来自同一个 manifest，保证公平比较

## Licenses

本仓库代码基于 SaProt（MIT）、DPLM（Apache-2.0）和 Biohub ESM（MIT）的既有脚本整合。各 vendored 组件的许可证保留在对应 `vendor/` 目录中。

## 审稿意见回复分析

`reviewer_response/` 收录答复 TEM-1 温度论文审稿意见时所用的全部分析：非 PLM 基线、替换新颖性与距离分层留出、固定 8k 的位置留出重训实验（含匹配的非 PLM 头）、变体新颖性审计、覆盖度与训练规模分析、以及测试集实测值-预测值对比。汇总表、图 PDF、逐变体预测与校验报告提交在 `reviewer_response/results/` 下；原始 assay 表、manifest 与 embedding 缓存通过 `PLM_*` 环境变量引用。逐条意见对应关系与数据依赖见 `reviewer_response/README.md`。

# Fixed-8k Vmax position-held-out gradient

This directory replaces the earlier 30%/40% unequal-training-budget comparison as the current primary position test.

## Design

- Fractions: 5%, 10%, 15%, 20% of a 263-position universe, rounded down to 13, 26, 39, 52 positions.
- Actual fractions: 4.94%, 9.89%, 14.83%, 19.77%.
- Three prespecified seeds: 101, 202, 303. The held-position sets are nested within each seed and are shared across temperatures.
- Six Vmax temperatures: 20, 25, 30, 35, 40, 42 °C; SaProt-650M and ESMC-600M frozen embeddings.
- Both full-reference and position-excluded heads contain exactly 8,000 unique sequences, 3,600 active + 4,400 inactive.
- Full candidates come from the complete temperature-specific raw assay pool. Canonical validation/test sequences are reserved and never used to fit either head.
- Excluded-head candidates have no substitutions at any held position.
- Full and excluded heads use the same activity composition and training budget, prespecified candidate order, training-only scaler and five-fold CV alpha selection.

The original 6,400-active/1,600-inactive composition is infeasible at 40/42 °C after holding out even 5% of positions and reserving the original evaluation sequences. A common feasible composition was therefore fixed before model fitting. This new experiment cannot be described as an 80/20 refit or directly compared numerically with the original manuscript head without accounting for its different training composition.

## Evaluation and caution

The main figure shows canonical validation+test variants mutated exclusively at held-out positions. Exact test-only and validation-only results are retained in `metrics.csv` and `summary.csv`. Non-held-position-only and mixed-position evaluation groups are also recorded. The active-only sensitivity file uses the same predictions and excludes inactive labels only at scoring time.

Exclusive-held evaluation sample sizes per configuration are 19–46, 57–109, 111–213, and 187–334 for 5%, 10%, 15%, and 20%. The 5% test-only subset contains only 6–28 variants. Every configuration is retained; results are not filtered according to prediction performance. Small-group correlations are computed if n≥3 and labels/predictions are nonconstant, with `sparse_group=True` for n<30. Treat the 5% rank-correlation results as exploratory.

MAE = mean(abs(predicted log10Vmax − observed log10Vmax)), lower is better. Means and SD in the primary summary are equal-weight descriptive summaries over six temperatures × three position draws, not confidence intervals. Fractions have nested positions and evaluation groups; their scores are not independent. Multi-mutants overlap between position summaries. No causal or interaction-specific conclusion is established solely by this gradient.

## Files

- `held_positions.csv`: nested held positions per seed/fraction.
- `split_feasibility.csv`: available candidate counts, original 80/20 feasibility, actual train/evaluation sizes.
- `training_manifest.parquet`: 90 training designs (18 full reference + 72 position excluded), each 8,000 unique rows.
- `evaluation_manifest.parquet`: all canonical validation/test memberships by position category.
- `heads/`: 180 trained ridge heads (90 designs × two frozen PLMs).
- `predictions/`: configuration predictions with the original validation/test split retained.
- `per_configuration/`: 36 task/seed/model records used to assemble all metrics.
- `metrics.csv`: all 5,184 scores across models, fractions, subsets, splits, and evaluation groups.
- `summary.csv`: complete summary; `primary_summary.csv` selects all-label exclusive-held validation+test comparisons.
- `validation.json`: independent sequence/split/position checks and metric reconstruction.
- `feature_cache/`: subset of existing full-universe embedding caches used by all configurations.

Figures:

- [All-label PNG](../figures/review2_17_position_holdout_Vmax.png) · [PDF](../figures/review2_17_position_holdout_Vmax.pdf).
- [Active-only PNG](../figures/review2_17_position_holdout_active_only_Vmax.png) · [PDF](../figures/review2_17_position_holdout_active_only_Vmax.pdf).

## Reproduce

From `tem1_temperature_review/`, using the `plm_variant_engineering` environment:

```bash
python code/scripts/review_response/prepare_position_gradient.py
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python code/scripts/review_response/r17_position_gradient.py --workers 2
python code/scripts/review_response/validate_position_gradient.py
python code/scripts/review_response/r17_position_gradient_figure.py
python code/scripts/review_response/update_position_gradient_response.py
```

The embedding matrix is drawn from the existing 16k-source cache plus its full-universe missing extension. No new PLM weights or GPU embedding extraction are needed.

## Exact matched non-PLM comparison

The [non_plm supplement](non_plm/README.md) now contains full-reference and excluded fits for eight non-PLM methods on this exact training/evaluation design. The supplement stores 720 heads/reference predictors, 20,736 metric rows, and 41,472 paired PLM–baseline differences, with independent verification in [non_plm/validation.json](non_plm/validation.json).

The fair comparison does not show universal PLM ranking superiority. Physicochemical/structural ridge has excluded-head rank correlation similar to ESMC and higher than SaProt; both PLMs have lower MAE than the tested transferable ridge baselines. Position-specific and incomplete-additive pure-held predictions are constant, giving NA Spearman and a valid MAE. Some low-ranking/constant references have smaller MAE on the restricted near-WT evaluation subset; that does not establish ranking ability. Full results and both metric directions are retained.

## 中文核对

新评估使用5/10/15/20%梯度，三种种子、六个Vmax温度。72个位置排除设计均达到8000条独立序列，另有18个完整参考设计，两个PLM共180个ridge头。训练不重复采样，不放回留出位置，不使用原validation/test补充训练。由于40/42°C不能保持原80/20组成，新实验所有完整/排除头统一3600 active+4400 inactive，并另外报告active-only。5%纯留出位置组样本较少，作为探索性结果；未根据好坏挑选配置。旧30/40%结果仅留作历史数据。

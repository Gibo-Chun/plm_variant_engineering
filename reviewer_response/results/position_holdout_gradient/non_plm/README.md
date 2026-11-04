# Exact-manifest non-PLM full and position-excluded heads

This supplement fits eight non-PLM methods on **exactly the same ordered sequences and labels** as the existing SaProt/ESMC fixed-8k position-gradient experiment. No new random split is drawn. This is a **Vmax-only** comparison.

## Shared design

- Six temperatures: 20, 25, 30, 35, 40, 42 °C.
- Four nested held-position fractions: 5%, 10%, 15%, 20%.
- Three prespecified position seeds: 101, 202, 303.
- Every full-reference and excluded training set: 8,000 unique sequences, 3,600 active + 4,400 inactive.
- All methods read `../training_manifest.parquet` and `../evaluation_manifest.parquet` without resampling.
- The full-reference head has training fraction 0.0 and is reused at all four positive **evaluation** fractions within a task/seed.
- Canonical validation/test IDs are reserved from all training. Position-excluded training contains no held-position substitutions.
- Learned ridge models share the PLM StandardScaler + RidgeCV implementation: five training folds, alpha grid `np.logspace(-3, 4, 15)`, and training CV RMSE scoring. Each representation selects its own alpha. No validation/test labels are used for features, scaling, fitting, or hyperparameters.
- All-label and active-only scoring, original test-only, validation-only, combined validation+test, held-only/nonheld-only/mixed position groups are retained.

The common 45%/55% training composition is deliberate and differs from the original manuscript 80%/20% split. Feasibility at 40/42 °C prevents keeping the original active count at a fixed 8k. Both PLM and non-PLM references use this same altered composition, so the current comparison is internally matched but is not a direct refit of the original canonical head.

## Methods

| Code | Method | Information |
|---|---|---|
| `physicochemical_structure` | Physicochemical / structural ridge | Same 15 aggregate features as the previous benchmark: substitution scores, hydropathy/charge/mass changes, mutation counts/classes, WT structure pLDDT and RSA |
| `shared_substitution_type` | Shared substitution-type ridge | Counts of the 380 predefined source→destination amino-acid changes, shared across all positions; no position identity |
| `substitution_identity` | Position-specific substitution ridge | Binary indicators for substitution identities observed in the exact training set |
| `residue_properties` | Position × property ridge | Hydropathy, charge and residue-mass deltas at positions covered by ≥2 distinct training substitutions |
| `hamming_mean` | Hamming-count mean | Training-label mean for each distance-from-WT mutation count, training-global-mean fallback |
| `additive_singles` | Incomplete single-effect additive reference | Training exact-single-mutant effects centered on their mean, missing effects zero |
| `constant_mean` | Training-label mean | Constant training-label mean |
| `constant_median` | Training-label median | Constant training-label median |

The first four are CV-fitted ridge heads; the last four are training-derived references. Four kinetic-score references do not share a ridge fitting step because their definitions do not require one.

## Honest interpretation

On pure-held-position variants, the transferable physicochemical/structural baseline reaches mean excluded-head Spearman around 0.556–0.575 across fractions. ESMC reaches 0.556–0.569 and SaProt 0.445–0.494. Thus ESMC and that baseline have comparable ranking on average, and SaProt ranks below it. Both PLMs nevertheless have smaller MAE than the tested transferable physicochemical/structural and shared-substitution ridge baselines. The benefits depend on the metric and comparator; do not state universal PLM superiority in extrapolation.

Strictly position-specific identity/property heads return one constant prediction on pure-held positions because every relevant learned input is zero. The incomplete single-effect reference has no measured held-position constituent effects and likewise becomes constant. Spearman must be **NA**, not zero; MAE is still calculated. Equal zero-feature inputs are evaluated once to avoid floating-point pseudo-rankings. The artifact adjustment uses no evaluation labels and changes only machine-rounding differences.

Some constant controls have smaller MAE than a PLM on the predominantly active near-single-mutant evaluation subset, but cannot identify or rank favourable variants. Their low MAE is reported, not discarded. Hamming can also have smaller MAE at low held fractions while having much weaker ranking. Active-only figures preserve this metric distinction.

5% pure-held groups contain only 19–46 validation+test variants and 6–28 test-only variants. All seeds/configurations remain included, with `sparse_group` metadata. Fractions, temperatures and positions are not independent replicates; error bars are descriptive SD across six temperatures × three draws, not significance tests.

## Files and pairing

- `design.json`: feature and fitting definitions.
- `heads/`: 720 saved heads/reference predictors (90 exact training designs × eight methods); 360 are learned ridge heads.
- `training_audit.csv`: exact training-label/ID/activity fingerprint, features, CV and selected alpha per fitted/reference head.
- `predictions/`: 18 task/seed parquet files, with all method/head/fraction predictions.
- `metrics.csv`: 20,736 non-PLM scores, independently reconstructed.
- `summary.csv` and `primary_summary.csv`: non-PLM summaries, including finite-Spearman counts.
- `comparison_metrics.csv` and `comparison_summary.csv`: matched PLM plus non-PLM results.
- `paired_differences.csv`: 41,472 within-configuration PLM–baseline differences.
- `paired_summary.csv`: mean/SD and win counts over 18 task/seed configurations per fraction and stratum.
- `validation.json`: exact train/evaluation membership and label checks, reconstruction of all metrics and differences, constant-prediction handling.
- `head_replay_validation.json`: all 720 saved heads independently reloaded, genotype features rebuilt and 6,480 sampled predictions replayed; maximum difference below 9×10⁻¹⁶ log10 units.

Metric pairing keys: `task, temperature, seed, fraction, head_type, split, evaluation_group, activity_subset`. Prediction comparisons additionally require the same `variant_id`, observed `label`, `original_split`, `activity`, and `evaluation_group`. Pair **within the same head type**, not full PLM versus excluded baseline.

Differences: `Δρ = ρPLM − ρbaseline`; `ΔMAE = MAEbaseline − MAEPLM`. Positive means the PLM performs better. Undefined ρ differences remain NA; MAE differences may be negative even though each MAE is nonnegative. The zero line is retained in paired charts.

## Figures

- [Transferable features, full/excluded](../../figures/review2_17_nonplm_transfer_Vmax.png) · [PDF](../../figures/review2_17_nonplm_transfer_Vmax.pdf).
- [Active-only transfer comparison](../../figures/review2_17_nonplm_transfer_active_only_Vmax.png) · [PDF](../../figures/review2_17_nonplm_transfer_active_only_Vmax.pdf).
- [Position-specific/constant controls](../../figures/review2_17_nonplm_position_controls_Vmax.png) · [PDF](../../figures/review2_17_nonplm_position_controls_Vmax.pdf).
- [Paired PLM–baseline differences](../../figures/review2_17_nonplm_paired_Vmax.png) · [PDF](../../figures/review2_17_nonplm_paired_Vmax.pdf).
- [Active-only paired differences](../../figures/review2_17_nonplm_paired_active_only_Vmax.png) · [PDF](../../figures/review2_17_nonplm_paired_active_only_Vmax.pdf).

## Reproduction

From `tem1_temperature_review/`, using the existing `plm_variant_engineering` environment after the PLM gradient is available:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python code/scripts/review_response/r17_nonplm_gradient.py --workers 2
python code/scripts/review_response/validate_nonplm_gradient.py
python code/scripts/review_response/replay_nonplm_heads.py
python code/scripts/review_response/r17_nonplm_gradient_figure.py
python code/scripts/review_response/update_nonplm_gradient_response.py
```

No new PLM embeddings are required. The saved train/evaluation manifests are authoritative, and model selection uses training labels only.

## 中文核对

已补做八种非PLM的完整参考头和位置排除头，严格复用PLM同一8000序列、3600/4400组成及评估清单。共720个模型/参考头（360个ridge），重算20736条指标并核对41472条配对差值。公平对照不支持PLM全面外推最优：理化/结构特征排序与ESMC接近、高于SaProt；PLM对这些可迁移ridge的MAE更低。严格排除位置后，位置身份、位置性质、不完整加性等参考在纯留出变体上为常数，Spearman应为NA而非0，但MAE保留；有些常数参考的MAE更低也必须报告，不能解释为能排序好变体。5%小样本、共同训练组成改变、嵌套位置划分与多突变共享观测仍是限制。

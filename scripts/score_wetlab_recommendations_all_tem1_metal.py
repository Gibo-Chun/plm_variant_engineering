"""Add wet-lab recommendation scores to all TEM1 metal variant CSVs."""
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
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/admin1/github/PLM/SaProt/output/conditioned_training/combined_sae_interpretability_v2")
TREE = ROOT / "tem1_metal_only"
MASTER_PATH = TREE / "supplement/TEM1_metal_wetlab_recommendation_master.csv"
VAR_COLS = ["variant", "full_variant", "parent_variant", "minimal_variant", "mutation", "handoff_mutation"]
MUT_RE = re.compile(r"([A-Z])(\d+)([A-Z])")


def variant_value(row: pd.Series) -> str:
    for col in VAR_COLS:
        if col in row.index and pd.notna(row[col]):
            return str(row[col])
    return ""


def count_mutations(variant: str) -> int:
    if variant == "WT":
        return 0
    return sum(1 for part in variant.split(",") if MUT_RE.fullmatch(part.strip()))


def has_signal_mutation(variant: str) -> bool:
    return any(
        MUT_RE.fullmatch(part.strip()) and int(MUT_RE.fullmatch(part.strip()).group(2)) <= 23
        for part in variant.split(",")
    )


def first_available(row: pd.Series, columns: list[str]):
    for col in columns:
        if col in row.index and pd.notna(row[col]):
            try:
                return float(row[col])
            except (TypeError, ValueError):
                continue
    return np.nan


def score_row(row: pd.Series, file_margin_min: float, file_margin_max: float) -> tuple[float, str, str]:
    variant = variant_value(row)
    if has_signal_mutation(variant):
        return 0.0, "X", "信号肽已排除"
    reasons = []
    score = 40.0

    margin_cols = [
        "保守最小差值", "最小标准化差值", "Fe保守差值最小值",
        "Ni保守差值最小值", "Noion保守差值最小值", "相对WT最小差值",
        "engineering_value_priority", "round3_priority", "combined_experimental_priority",
    ]
    margin = first_available(row, margin_cols)
    if np.isfinite(margin):
        if file_margin_max > file_margin_min:
            margin_score = 20 * (margin - file_margin_min) / (file_margin_max - file_margin_min)
        else:
            margin_score = 10
        score += margin_score
        if margin_score >= 15:
            reasons.append("高保守差值")

    model_cols = [c for c in row.index if isinstance(c, str) and c.startswith("predicted_") and "log10Vmax" in c]
    ion_models = {}
    for col in model_cols:
        match = re.fullmatch(r"predicted_(Fe|Ni|Noion)_log10Vmax_(saprot_650m|esmc_600m)", col)
        if match:
            ion_models.setdefault(match.group(1), []).append(col)
    if ion_models:
        consistent = True
        diffs = []
        for ion, cols in ion_models.items():
            if len(cols) >= 2:
                values = [float(row[c]) for c in cols if pd.notna(row[c])]
                if len(values) >= 2:
                    diffs.append(abs(values[0] - values[1]))
        if diffs:
            mean_diff = float(np.mean(diffs))
            if mean_diff <= 0.15:
                score += 8
                reasons.append("双模型一致")
            elif mean_diff <= 0.30:
                score += 5
                reasons.append("双模型一致")

    if "specific_feature_count" in row.index and pd.notna(row["specific_feature_count"]):
        if float(row["specific_feature_count"]) > 0:
            score += 5
            reasons.append("特异SAE特征")
    if "max_activation_ratio" in row.index and pd.notna(row["max_activation_ratio"]):
        if float(row["max_activation_ratio"]) > 1:
            score += 5
            reasons.append("SAE强激活")
    if "specific_feature_score" in row.index and pd.notna(row["specific_feature_score"]):
        if float(row["specific_feature_score"]) > 0.5:
            score += 5
            reasons.append("SAE得分高")

    if "recommendation_evidence_tier" in row.index and pd.notna(row["recommendation_evidence_tier"]):
        tier = str(row["recommendation_evidence_tier"])
        if "mechanistically_supported" in tier:
            score += 15
            reasons.append("机制支持")
        elif "engineering_only_exploratory" in tier:
            score += 5
    if "recommendation_status" in row.index and pd.notna(row["recommendation_status"]):
        status = str(row["recommendation_status"])
        if "strict_core" in status:
            score += 10
            reasons.append("严格核心")
        elif "directional_core" in status:
            score += 5
    if "selection_tier" in row.index and pd.notna(row["selection_tier"]):
        if "strict" in str(row["selection_tier"]):
            score += 5
            reasons.append("严格筛选")

    mc = count_mutations(variant)
    if mc <= 2:
        score += 5
        reasons.append("低突变数")
    elif mc <= 4:
        score += 3
        reasons.append("中等突变数")
    else:
        score += 1

    score = max(0.0, min(100.0, score))
    if score >= 75:
        tier = "A"
    elif score >= 55:
        tier = "B"
    else:
        tier = "C"
    reason = ";".join(dict.fromkeys(reasons)) if reasons else "基准"
    return score, tier, reason


def main() -> None:
    files = [
        p for p in TREE.rglob("*.csv")
        if "wetlab_recommendation_master" not in str(p)
        and "wetlab_recommendation_unique" not in str(p)
        and "wetlab_recommendation_nonsignal" not in str(p)
    ]
    master_rows = []
    updated = 0
    for path in files:
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        if df.empty or not any(col in df for col in VAR_COLS):
            continue
        margin_cols = [
            "保守最小差值", "最小标准化差值", "Fe保守差值最小值",
            "Ni保守差值最小值", "Noion保守差值最小值", "相对WT最小差值",
            "engineering_value_priority", "round3_priority", "combined_experimental_priority",
        ]
        margin_values = pd.to_numeric(df[[c for c in margin_cols if c in df]].stack(), errors="coerce").dropna()
        mmin = float(margin_values.min()) if not margin_values.empty else np.nan
        mmax = float(margin_values.max()) if not margin_values.empty else np.nan
        scores = []
        tiers = []
        reasons = []
        for _, row in df.iterrows():
            score, tier, reason = score_row(row, mmin, mmax)
            scores.append(score)
            tiers.append(tier)
            reasons.append(reason)
            master_rows.append({
                "source_file": str(path.relative_to(TREE)),
                "variant": variant_value(row),
                "mutation_count": count_mutations(variant_value(row)),
                "contains_signal_peptide_mutation": has_signal_mutation(variant_value(row)),
                "wetlab_recommendation_score": score,
                "wetlab_recommendation_tier": tier,
                "wetlab_recommendation_reason": reason,
            })
        df["wetlab_recommendation_score"] = scores
        df["wetlab_recommendation_tier"] = tiers
        df["wetlab_recommendation_reason"] = reasons
        df.to_csv(path, index=False)
        updated += 1

    master = pd.DataFrame(master_rows)
    if not master.empty:
        master = master.sort_values(
            ["wetlab_recommendation_score", "wetlab_recommendation_tier"],
            ascending=[False, True],
        ).reset_index(drop=True)
        master["wetlab_recommendation_rank"] = master.index + 1
        MASTER_PATH.parent.mkdir(parents=True, exist_ok=True)
        master.to_csv(MASTER_PATH, index=False)
        best = master.loc[master.groupby("variant").wetlab_recommendation_score.idxmax()].sort_values(
            "wetlab_recommendation_score", ascending=False
        ).reset_index(drop=True)
        best["unique_wetlab_recommendation_rank"] = best.index + 1
        best.to_csv(TREE / "supplement/TEM1_metal_wetlab_recommendation_unique_variants.csv", index=False)
        nonsignal = best[~best.contains_signal_peptide_mutation].reset_index(drop=True)
        nonsignal["nonsignal_wetlab_recommendation_rank"] = nonsignal.index + 1
        nonsignal.to_csv(TREE / "supplement/TEM1_metal_wetlab_recommendation_nonsignal_variants.csv", index=False)
    print({
        "updated_files": updated,
        "scored_rows": len(master_rows),
        "master_path": str(MASTER_PATH),
        "tier_counts": master.wetlab_recommendation_tier.value_counts().to_dict() if not master.empty else {},
        "nonsignal_variants": int((~master.contains_signal_peptide_mutation).sum()) if not master.empty else 0,
    })


if __name__ == "__main__":
    main()

"""Shared plotting conventions for target-specific reviewer figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import review_common as rc

TEMPERATURES = (20, 25, 30, 35, 40, 42)
TARGETS = ("log10Km_median", "log10Vmax_median", "log10Cata")
TARGET_SLUGS = {
    "log10Km_median": "Km",
    "log10Vmax_median": "Vmax",
    "log10Cata": "Cata",
}
TARGET_LABELS = {
    "log10Km_median": "Km",
    "log10Vmax_median": "Vmax",
    "log10Cata": "Apparent catalytic efficiency (Vmax/Km)",
}
MODEL_ORDER = ("SaProt-650M", "ESMC-600M", "DPLM-2-650M")
MODEL_COLORS = {
    "SaProt-650M": "#16866f",
    "ESMC-600M": "#d5681b",
    "DPLM-2-650M": "#7560ad",
}
MODEL_MARKERS = {"SaProt-650M": "o", "ESMC-600M": "s", "DPLM-2-650M": "^"}
METHOD_ORDER = (
    "plm_saprot", "plm_esmc", "plm_dplm2", "onehot_identity",
    "residue_wise", "physicochemical", "hamming_count", "additive_singles",
)
METHOD_NAMES = {
    "plm_saprot": "Frozen-PLM ridge (SaProt-650M)",
    "plm_esmc": "Frozen-PLM ridge (ESMC-600M)",
    "plm_dplm2": "Frozen-PLM ridge (DPLM-2-650M)",
    "onehot_identity": "Substitution-identity ridge (no PLM)",
    "residue_wise": "Residue-wise property ridge (no PLM)",
    "physicochemical": "Physicochemical-property ridge (no PLM)",
    "hamming_count": "Hamming-distance-to-WT mean",
    "additive_singles": "Additive measured single-mutant effects",
}
METHOD_SHORT = {
    "plm_saprot": "SaProt-650M",
    "plm_esmc": "ESMC-600M",
    "plm_dplm2": "DPLM-2-650M",
    "onehot_identity": "Substitution identity",
    "residue_wise": "Residue-wise properties",
    "physicochemical": "Physicochemical features",
    "hamming_count": "Hamming mean",
    "additive_singles": "Additive singles",
}
METHOD_COLORS = {
    "plm_saprot": MODEL_COLORS["SaProt-650M"],
    "plm_esmc": MODEL_COLORS["ESMC-600M"],
    "plm_dplm2": MODEL_COLORS["DPLM-2-650M"],
    "onehot_identity": "#2876a6",
    "residue_wise": "#5994b7",
    "physicochemical": "#829fac",
    "hamming_count": "#818181",
    "additive_singles": "#a0a0a0",
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def annotate_tasks(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    extracted = result.task.str.extract(r"^TEM1_temp_(\d+)_(.+)$")
    if extracted.isna().any().any():
        raise ValueError("Unexpected task identifier")
    result["temperature"] = extracted[0].astype(int)
    result["target"] = extracted[1]
    if not result.target.isin(TARGETS).all():
        raise ValueError("Unknown target in input table")
    return result


def require_six_temperatures(frame: pd.DataFrame) -> None:
    actual = set(frame.temperature.unique())
    if actual != set(TEMPERATURES):
        raise ValueError(f"Expected six temperatures, found {sorted(actual)}")


def save_figure(fig, stem: str, target: str | None = None) -> Path:
    suffix = f"_{TARGET_SLUGS[target]}" if target is not None else ""
    path = rc.FIGURES / f"{stem}{suffix}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=350, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Wrote {path.name} and {path.with_suffix('.pdf').name}")
    return path


def finite_interval_limits(means, deviations, fallback=(0.0, 1.0), margin=0.08):
    means = np.asarray(means, dtype=float)
    deviations = np.asarray(deviations, dtype=float)
    good = np.isfinite(means)
    if not good.any():
        return fallback
    error = np.nan_to_num(deviations[good], nan=0.0)
    low = float(np.min(means[good] - error))
    high = float(np.max(means[good] + error))
    pad = max(margin, (high - low) * 0.06)
    return min(0.0, low - pad), high + pad

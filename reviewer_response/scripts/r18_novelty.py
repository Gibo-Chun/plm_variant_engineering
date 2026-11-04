#!/usr/bin/env python3
"""Review 2-18 / 3-2: novelty audit of the experimentally validated variants,
and a position-excluded retraining experiment testing whether the same
favourable mutations are recovered.

Part 1 (novelty audit, CPU only):
  for every validated variant: are its constituent single mutants / double
  combinations present in (a) the training split, (b) any split of the
  modelling pool, (c) the full filtered assay table (active or inactive);
  plus per-position training coverage.

Part 2 (recovery experiment):
  retrain the SaProt-650M and ESMC-600M ridge heads for the Vmax and Km tasks
  at 25/35/42 C after removing every training variant that carries a
  substitution at any of the 16 unique validated-variant positions (topping
  up when eligible extension variants are available), then score
  the wild type, the validated variants, all single mutants at those
  positions and all double mutants at their co-occurring position pairs.
  Recovery is quantified as (i) validated variants still predicted to beat
  WT, (ii) rank of validated singles among all 19 possible substitutions at
  their position, (iii) rank of validated doubles among all enumerated
  doubles at their position pair.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_common as rc
from extract_response_embeddings import VALIDATED, VALIDATED_42C, VALIDATED_ROBUST  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", module="sklearn")

ALPHAS = np.logspace(-3, 4, 15)
PAPER_FORMAT = lambda g: ",".join(f"{s}{p}{a}" for s, p, a in rc.parse_genotype(g))


def ridge():
    return make_pipeline(
        StandardScaler(), RidgeCV(alphas=ALPHAS, cv=5, scoring="neg_root_mean_squared_error")
    )


# ------------------------------------------------------------------ part 1
def part1(rows: list[dict]) -> pd.DataFrame:
    manifest = rc.load_manifest("8k")
    all_tasks = rc.TEM1_TEMPERATURE_TASKS
    train_subs, pool_subs = set(), set()
    train_pos_cover: dict[int, int] = {}
    train_pos_subs: dict[int, set] = {}
    for task in all_tasks:
        frame = rc.load_task(manifest, task)
        for g in frame[frame.split.eq("train")].genotype:
            muts = rc.parse_genotype(g) or []
            for s, p, a in muts:
                train_subs.add((s, p, a))
                train_pos_cover[p] = train_pos_cover.get(p, 0) + 1
                train_pos_subs.setdefault(p, set()).add((s, a))
        for g in frame.genotype:
            pool_subs.update(rc.parse_genotype(g) or [])

    raw = pd.read_csv(
        rc.RAW_CSV,
        usecols=["genotype", "Temperature", "Sample", "nVmax", "nKm", "nCata"],
    )
    raw_genos = set(raw.genotype.astype(str))
    raw_exact_single = {}
    raw_items = {}
    for g, temp, sample, nv, nk in zip(
        raw.genotype.astype(str), raw.Temperature, raw.Sample, raw.nVmax, raw.nKm
    ):
        genotype_items = g.split(",")
        for item in genotype_items:
            entry = raw_items.setdefault(item, {"temps": set(), "samples": set()})
            entry["temps"].add(int(temp))
            entry["samples"].add(str(sample))
        if len(genotype_items) == 1:
            item = genotype_items[0]
            entry = raw_exact_single.setdefault(
                item, {"temps": set(), "samples": set(), "measured": {}}
            )
            entry["temps"].add(int(temp))
            entry["samples"].add(str(sample))
            entry["measured"][int(temp)] = (
                float(nv) if pd.notna(nv) else None,
                float(nk) if pd.notna(nk) else None,
            )

    for genotype in VALIDATED:
        set_name = "42C_high_performance" if genotype in VALIDATED_42C else "temperature_robust"
        subs = sorted(rc.genotype_substitutions(genotype))
        singles = [(s, p, a) for s, p, a in subs]
        for s, p, a in singles:
            single = f"{s}_{p}_{a}"
            measured = raw_exact_single.get(single, {}).get("measured", {})
            measured_str = "; ".join(
                f"{t}C:nVmax={v[0]:.2f},nKm={v[1]:.2f}" if v and v[0] is not None else f"{t}C:NA"
                for t, v in sorted(measured.items())
            )
            exact_single_in_assay = single in raw_exact_single
            exact_single_in_training = any(
                g == single for g in _iter_split_genotypes(manifest, "train")
            )
            rows.append({
                "variant": PAPER_FORMAT(genotype), "set": set_name, "constituent": single,
                "level": "single",
                "in_training_split": single in {f"{x}_{y}_{z}" for x, y, z in train_subs},
                "exact_single_genotype_in_training": exact_single_in_training,
                "in_modelling_pool": single in {f"{x}_{y}_{z}" for x, y, z in pool_subs},
                "in_assay_table": single in raw_items,
                "exact_single_genotype_in_assay": exact_single_in_assay,
                "assay_temperatures": sorted(raw_items.get(single, {}).get("temps", [])),
                "assay_samples": sorted(raw_items.get(single, {}).get("samples", [])),
                "exact_single_measured_nVmax_nKm_by_temp": measured_str,
                "position_training_coverage": train_pos_cover.get(p, 0),
                "position_training_substitutions": len(train_pos_subs.get(p, set())),
            })
        for i in range(len(subs)):
            for j in range(i + 1, len(subs)):
                s1, p1, a1 = subs[i]
                s2, p2, a2 = subs[j]
                items = sorted([(p1, f"{s1}_{p1}_{a1}"), (p2, f"{s2}_{p2}_{a2}")])
                double = ",".join(x for _, x in items)
                item_set = {x for _, x in items}
                in_train = any(item_set <= set(g.split(",")) for g in _iter_split_genotypes(manifest, "train"))
                in_pool = any(item_set <= set(g.split(",")) for g in _iter_split_genotypes(manifest, None))
                contains_both = 0
                for g in raw_genos:
                    parts = set(g.split(","))
                    if item_set <= parts:
                        contains_both += 1
                rows.append({
                    "variant": PAPER_FORMAT(genotype), "set": set_name, "constituent": PAPER_FORMAT(double),
                    "level": "double",
                    "in_training_split": in_train,
                    "in_modelling_pool": in_pool,
                    "in_assay_table": contains_both > 0,
                    "assay_temperatures": [],
                    "assay_samples": [],
                    "position_training_coverage": "",
                    "position_training_substitutions": "",
                    "n_assay_supersets": contains_both,
                })
        rows.append({
            "variant": PAPER_FORMAT(genotype), "set": set_name, "constituent": PAPER_FORMAT(genotype),
            "level": "full_variant",
            "in_training_split": genotype in {g for g in _iter_split_genotypes(manifest, "train")},
            "in_modelling_pool": genotype in {g for g in _iter_split_genotypes(manifest, None)},
            "in_assay_table": genotype in raw_genos,
            "assay_temperatures": [], "assay_samples": [],
            "position_training_coverage": "", "position_training_substitutions": "",
        })
    return pd.DataFrame(rows)


def _iter_split_genotypes(manifest, split):
    seen = set()
    for task in rc.TEM1_TEMPERATURE_TASKS:
        frame = rc.load_task(manifest, task)
        sel = frame if split is None else frame[frame.split.eq(split)]
        for g in sel.genotype:
            if g not in seen:
                seen.add(g)
                yield g


# ------------------------------------------------------------------ part 2
def part2(rows: list[dict]) -> None:
    emb_dir = rc.REVIEW_ROOT / "review_response" / "embeddings"
    model_caches = {"saprot_650m": "saprot_16k", "esmc_600m": "esmc_16k"}
    new_embs = {
        slug: np.load(emb_dir / f"embeddings_{slug}.npz", allow_pickle=True) for slug in model_caches
    }
    wt = rc.read_wt()
    positions = sorted({p for g in VALIDATED for p in rc.genotype_positions(g)})
    tasks = [
        (t, k)
        for t in (25, 35, 42)
        for k in ("log10Vmax_median", "log10Km_median")
    ]

    manifest8, manifest16 = rc.load_manifest("8k"), rc.load_manifest("16k")
    for temp, target in tasks:
        task = f"TEM1_temp_{temp}_{target}"
        frame8 = rc.load_task(manifest8, task)
        frame16 = rc.load_task(manifest16, task)
        extension = frame16[
            ~frame16.variant_id.isin(set(frame8.variant_id)) & frame16.split.eq("train")
        ]
        tr8 = frame8[frame8.split.eq("train")]
        budget = len(tr8)
        removed_mask = tr8.genotype.map(
            lambda g: bool(rc.genotype_positions(g) & set(positions))
        )
        keep = tr8[~removed_mask]
        need = budget - len(keep)
        if need > 0:
            ext = extension[
                extension.genotype.map(lambda g: not (rc.genotype_positions(g) & set(positions)))
            ]
            keep = pd.concat([keep, ext.head(need)], ignore_index=True)
        n_removed = int(removed_mask.sum())

        # WT reference prediction per model
        for slug, cache in model_caches.items():
            genotypes16, features16 = rc.load_embeddings(cache)
            index16 = {g: i for i, g in enumerate(genotypes16)}
            X_tr = features16[[index16[v] for v in keep.variant_id]]
            y_tr = keep.label.to_numpy(dtype=np.float32)

            new = new_embs[slug]
            new_index = {g: i for i, g in enumerate(new["genotypes"].tolist())}
            model = ridge()
            model.fit(X_tr, y_tr)
            new_pred = model.predict(new["embeddings"])

            def pred_new(g: str) -> float:
                return float(new_pred[new_index[g]])

            wt_pred = pred_new("wild-type")
            for g in VALIDATED:
                rows.append({
                    "task": task, "model": rc.MODEL_DISPLAY[slug],
                    "genotype": PAPER_FORMAT(g), "kind": "validated_variant",
                    "prediction": pred_new(g), "wt_prediction": wt_pred,
                    "beats_wt": (pred_new(g) > wt_pred) if target.startswith("log10Vmax") else (pred_new(g) <= wt_pred),
                    "training_rows_removed": n_removed, "training_rows_kept": len(keep),
                })
            # singles ranking at each position
            singles_by_pos: dict[int, list[tuple[str, float]]] = {}
            for g in new["genotypes"].tolist():
                if g == "wild-type":
                    continue
                muts = rc.parse_genotype(g)
                if len(muts) == 1:
                    s, p, a = muts[0]
                    singles_by_pos.setdefault(p, []).append((g, pred_new(g)))
            for g in VALIDATED:
                for s, p, a in rc.parse_genotype(g):
                    single = f"{s}_{p}_{a}"
                    group = singles_by_pos.get(p, [])
                    if single not in {x[0] for x in group}:
                        continue
                    ordered = sorted(group, key=lambda x: x[1], reverse=target.startswith("log10Vmax"))
                    rank = [x[0] for x in ordered].index(single) + 1
                    rows.append({
                        "task": task, "model": rc.MODEL_DISPLAY[slug],
                        "genotype": PAPER_FORMAT(single), "kind": "single_rank",
                        "prediction": pred_new(single), "wt_prediction": wt_pred,
                        "beats_wt": (pred_new(single) > wt_pred) if target.startswith("log10Vmax") else (pred_new(single) <= wt_pred),
                        "rank_at_position": rank, "n_at_position": len(group),
                        "training_rows_removed": n_removed, "training_rows_kept": len(keep),
                    })
            # doubles ranking at each co-occurring pair
            doubles_by_pair: dict[tuple[int, int], list[tuple[str, float]]] = {}
            for g in new["genotypes"].tolist():
                muts = rc.parse_genotype(g)
                if muts and len(muts) == 2:
                    pair = tuple(sorted([muts[0][1], muts[1][1]]))
                    doubles_by_pair.setdefault(pair, []).append((g, pred_new(g)))
            for g in VALIDATED:
                muts = sorted(rc.parse_genotype(g), key=lambda m: m[1])
                if len(muts) < 2:
                    continue
                for i in range(len(muts)):
                    for j in range(i + 1, len(muts)):
                        pair_muts = [muts[i], muts[j]]
                        pair = (pair_muts[0][1], pair_muts[1][1])
                        double = ",".join(f"{s}_{p}_{a}" for s, p, a in pair_muts)
                        group = doubles_by_pair.get(pair, [])
                        if double not in {x[0] for x in group}:
                            continue
                        ordered = sorted(group, key=lambda x: x[1], reverse=target.startswith("log10Vmax"))
                        rank = [x[0] for x in ordered].index(double) + 1
                        rows.append({
                            "task": task, "model": rc.MODEL_DISPLAY[slug],
                            "genotype": PAPER_FORMAT(double), "kind": "double_rank",
                            "prediction": pred_new(double), "wt_prediction": wt_pred,
                            "beats_wt": (pred_new(double) > wt_pred) if target.startswith("log10Vmax") else (pred_new(double) <= wt_pred),
                            "rank_at_pair": rank, "n_at_pair": len(group),
                            "training_rows_removed": n_removed, "training_rows_kept": len(keep),
                        })
        print(f"[recovery] {task}: done (removed {n_removed}, kept {len(keep)})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-part1", action="store_true")
    parser.add_argument("--skip-part2", action="store_true")
    args = parser.parse_args()

    rows: list[dict] = []
    if not args.skip_part1:
        audit = part1(rows)
        audit.to_csv(rc.TABLES / "review2_18_novelty_audit.csv", index=False)
        print(audit.to_string(index=False))
    if not args.skip_part2:
        part2(rows)
    out = pd.DataFrame(rows)
    out.to_csv(rc.TABLES / "review2_18_recovery.csv", index=False)
    print(f"wrote {rc.TABLES / 'review2_18_recovery.csv'}")


if __name__ == "__main__":
    main()

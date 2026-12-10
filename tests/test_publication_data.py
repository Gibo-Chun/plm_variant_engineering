from __future__ import annotations

from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data" / "tem1_temperature"
SPLITS = DATA / "splits"
TEMPERATURES = (20, 25, 30, 35, 40, 42)
TARGETS = ("log10Km_median", "log10Vmax_median", "log10Cata")
EXPECTED = {"train": 8000, "validation": 4861, "test": 4861}


def test_split_files_cover_every_temperature_and_target() -> None:
    for temperature in TEMPERATURES:
        directory = SPLITS / f"{temperature}C"
        assert directory.is_dir(), directory
        for split, size in EXPECTED.items():
            path = directory / f"{split}.csv.gz"
            assert path.exists(), path.name
            frame = pd.read_csv(path, usecols=["task", "target"])
            assert set(frame.target) == set(TARGETS)
            counts = frame.groupby("task").size().to_dict()
            assert set(counts.values()) == {size}, (temperature, split, counts)


def test_split_membership_is_disjoint_within_each_task() -> None:
    members = {}
    for split in EXPECTED:
        frame = pd.read_csv(SPLITS / "35C" / f"{split}.csv.gz", usecols=["task", "variant_id"])
        for task, group in frame.groupby("task"):
            members.setdefault(task, {})[split] = set(group.variant_id)
    for task, splits in members.items():
        assert not splits["train"] & splits["validation"], task
        assert not splits["train"] & splits["test"], task
        assert not splits["validation"] & splits["test"], task


def test_labels_match_the_target_columns() -> None:
    frame = pd.read_csv(SPLITS / "35C" / "train.csv.gz")
    expected = frame.apply(lambda row: row[row.target], axis=1)
    assert (frame.label - expected).abs().max() < 1e-10
    assert frame.mutation_count.notna().all()
    assert frame.train_rank.notna().all()
    assert set(frame.train_rank) >= {1, 8000}


def test_unique_variants_and_raw_assay_are_present() -> None:
    unique = pd.read_csv(DATA / "unique_variants.csv.gz")
    assert len(unique) == 67_894
    assert unique.variant_id.is_unique
    assert unique.aa_sequence.notna().all()

    raw = pd.read_csv(DATA / "KV_g_filtered_30_delete2p_forAI.csv.gz", usecols=["genotype", "Temperature"])
    assert len(raw) == 280_097
    assert set(raw.Temperature.unique()) == set(TEMPERATURES)

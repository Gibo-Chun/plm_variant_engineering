from __future__ import annotations

import sys
from pathlib import Path

REVIEW_ROOT = Path(__file__).resolve().parents[1] / "reviewer_response"
REVIEW_SCRIPTS = REVIEW_ROOT / "scripts"
if str(REVIEW_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(REVIEW_SCRIPTS))


def test_review_paths_resolve_inside_package() -> None:
    import review_common as rc

    assert rc.REVIEW_ROOT == REVIEW_ROOT
    assert rc.TABLES == REVIEW_ROOT / "results" / "tables"
    assert rc.FIGURES == REVIEW_ROOT / "results" / "figures"


def test_bundled_review_results_present() -> None:
    import review_common as rc

    assert (rc.TABLES / "review2_16_baselines_all_tasks.csv").exists()
    assert (rc.TABLES / "review2_17_hamming_bins.csv").exists()
    assert (rc.TABLES / "review3_3_nested_training_sizes.csv").exists()
    assert len(sorted(rc.FIGURES.glob("review2_16_baselines_*.pdf"))) == 3
    assert (REVIEW_ROOT / "results" / "position_holdout_gradient" / "summary.csv").exists()


def test_genotype_parsing_roundtrip() -> None:
    import review_common as rc

    assert rc.parse_genotype("A_10_T,G_23_V") == [("A", 10, "T"), ("G", 23, "V")]
    assert rc.genotype_positions("A_10_T,G_23_V") == {10, 23}

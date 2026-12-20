"""Unit tests for mrcr.py: the official grader, bins, selection, interval."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mrcr  # noqa: E402


def test_grader_needs_the_hash_prefix():
    assert mrcr.grade_official("abcHello", "abcHello", "abc") == 1.0
    assert mrcr.grade_official(" abcHello", "abcHello", "abc") == 0
    assert mrcr.grade_official("Hello", "abcHello", "abc") == 0
    assert 0 < mrcr.grade_official("abcHellx", "abcHello", "abc") < 1


def test_bins_match_the_dataset_boundaries():
    assert mrcr.bin_of(4095) is None and mrcr.bin_of(4096) == 0 and mrcr.bin_of(8192) == 0
    assert mrcr.bin_of(8193) == 1 and mrcr.bin_of(131072) == 4 and mrcr.bin_of(131073) is None


def test_select_is_stratified_and_seeded():
    rows = [{"bin": b, "part": 0, "row": i} for b in range(5) for i in range(30)]
    a = mrcr.select(rows, 4, 1)
    assert [r["bin"] for r in a] == [b for b in range(5) for _ in range(4)]
    assert a == mrcr.select(rows, 4, 1) and len(mrcr.select(rows, 0, 1)) == 150


def test_bootstrap_interval_brackets_the_mean():
    lo, hi = mrcr.bootstrap_bin_mean({0: [0.2, 0.4, 0.6], 1: [1.0, 0.8, 0.9]}, 500, 0)
    assert lo <= 0.65 <= hi

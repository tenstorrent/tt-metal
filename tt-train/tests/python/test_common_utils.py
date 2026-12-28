# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device-free tests for shared array/name/shape helpers in ``ttml.common.utils``."""

from __future__ import annotations

import warnings

import ml_dtypes
import numpy as np

from ttml.common import utils as common_utils


def test_finite_range_and_iter_bounded_chunks(expect_error, monkeypatch):
    """Blocked float32 range checks for bfloat16 match direct min/max across block boundaries, extremes,
    ``-0.0``, non-finite skipping, and non-contiguous views; ``iter_bounded_chunks`` bounds chunk size."""
    monkeypatch.setattr(common_utils, "FINITE_RANGE_BLOCK", 5)
    bf16_max = ml_dtypes.finfo(ml_dtypes.bfloat16).max

    # 13 elements -> blocks of 5, 5, 3; includes -0.0 and +/- bf16 max across blocks.
    vals = np.array(
        [-0.0, 1.0, -2.5, 0.5, 3.0, -bf16_max, 0.25, 4.0, -1.0, 2.0, 0.0, bf16_max, -0.5],
        dtype=ml_dtypes.bfloat16,
    )
    lo, hi = common_utils.finite_range(vals, widen_f32=True)
    assert lo == np.float32(-bf16_max) and hi == np.float32(bf16_max)

    # F-contiguous and non-contiguous strided views spanning multiple blocks.
    grid = np.arange(-12, 12, dtype=ml_dtypes.bfloat16).reshape(4, 6)
    f_contig = np.asfortranarray(grid)
    assert f_contig.flags.f_contiguous and not f_contig.flags.c_contiguous
    assert common_utils.finite_range(f_contig, widen_f32=True) == (np.float32(-12.0), np.float32(11.0))

    strided = np.arange(-24, 24, dtype=ml_dtypes.bfloat16).reshape(6, 8)[::2, ::2]
    assert not strided.flags.c_contiguous and not strided.flags.f_contiguous
    assert common_utils.finite_range(strided, widen_f32=True) == (np.float32(-24.0), np.float32(14.0))

    nc_4d = np.arange(96, dtype=np.float32).reshape(1, 1, 8, 12)[:, :, ::2, ::3]
    # Shape (1, 1, 4, 4) -> inner stride_elems=4 > block_elems=3 exercises recursive inner-axis splitting.
    chunks = list(common_utils.iter_bounded_chunks(nc_4d, 3))
    assert chunks and all(chunk.size <= 3 for chunk in chunks)
    assert any(chunk.shape[-1] < nc_4d.shape[-1] for chunk in chunks)
    np.testing.assert_array_equal(
        np.concatenate([np.ascontiguousarray(c).reshape(-1) for c in chunks]),
        np.ascontiguousarray(nc_4d).reshape(-1),
    )
    for bad_blk in (0, -1):
        with expect_error(ValueError, "block_elems must be positive"):
            common_utils.iter_bounded_chunks(nc_4d, bad_blk)
        with expect_error(ValueError, "block_elems must be positive"):
            common_utils.finite_range(nc_4d, block_elems=bad_blk)
    with expect_error(TypeError, "block_elems must be int"):
        common_utils.iter_bounded_chunks(nc_4d, True)

    assert common_utils.finite_range(nc_4d, block_elems=5) == (np.float32(0.0), np.float32(81.0))
    all_nan_nc = np.full((6, 6), np.nan, dtype=ml_dtypes.bfloat16)[::2, ::2]
    assert common_utils.finite_range(all_nan_nc, widen_f32=True, block_elems=3) == (None, None)
    mixed_nan = np.array([np.nan, -2.0, np.inf, 3.0, -np.inf], dtype=ml_dtypes.bfloat16)
    assert common_utils.finite_range(mixed_nan, widen_f32=True, block_elems=2) == (np.float32(-2.0), np.float32(3.0))


def test_range_fits_dtype_warning_free():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert common_utils.range_fits_dtype(np.float32(-1e5), np.float32(1e5), np.dtype(np.float16)) is False
        assert common_utils.range_fits_dtype(np.float32(-100.0), np.float32(100.0), np.dtype(np.float16)) is True
    assert not caught, f"range_fits_dtype emitted unexpected warnings: {caught}"


def test_validate_names_and_classify_canonical_shape(expect_error):
    assert common_utils.validate_names(["b", "a", "b"], deduplicate=True) == ("b", "a")
    with expect_error(TypeError, "must be an iterable"):
        common_utils.validate_names(42)
    with expect_error(TypeError, "ordered iterable"):
        common_utils.validate_names(frozenset({"a"}), reject_unordered_set=True)
    with expect_error(ValueError, "non-empty strings"):
        common_utils.validate_names([""])

    assert common_utils.classify_canonical_shape((2, 4, 2), (2, 1, 1, 4, 2)) == "exact"
    assert common_utils.classify_canonical_shape((2, 4, 2), (2, 2, 4, 2)) == "mismatch"
    assert common_utils.classify_canonical_shape((1, 6, 4), (1, 1, 8, 4), allow_row_padding=True) == "pad_rows"
    assert common_utils.classify_canonical_shape((8, 4), (1, 1, 8, 4), allow_row_padding=True) == "exact"
    assert common_utils.classify_canonical_shape((2, 6, 4), (1, 1, 8, 4), allow_row_padding=True) == "mismatch"


def test_validate_finite_float_and_non_empty_str(expect_error):
    assert common_utils.validate_finite_float(2, name="x") == 2.0
    assert type(common_utils.validate_finite_float(np.float32(1.5), name="x")) is float
    assert common_utils.validate_finite_float(np.int64(-3), name="x") == -3.0
    assert common_utils.validate_finite_float(ml_dtypes.bfloat16(0.5), name="x") == 0.5
    for bad_type in (True, False, np.bool_(True), "1.0", None):
        with expect_error(TypeError, "must be a finite real number"):
            common_utils.validate_finite_float(bad_type, name="x")
    for bad_val in (float("nan"), float("inf"), float("-inf"), 10**400):
        with expect_error(ValueError, "must be finite"):
            common_utils.validate_finite_float(bad_val, name="x")

    assert common_utils.validate_non_empty_str("ok", name="s") == "ok"
    for bad_type in (123, None, ["a"]):
        with expect_error(TypeError, "must be a str"):
            common_utils.validate_non_empty_str(bad_type, name="s")
    for bad_val in ("", "   "):
        with expect_error(ValueError, "must be a non-empty string"):
            common_utils.validate_non_empty_str(bad_val, name="s")

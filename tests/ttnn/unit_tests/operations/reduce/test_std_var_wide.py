# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.var / ttnn.std over the last dimension of wide tensors with few rows (multicore split-W path).

A row of tiles that is wide enough is cut into fixed-size leaves; every leaf yields (mean, variance) on its own core
and a second program merges the leaves with Chan's formula in leaf order. The leaf size depends on the shape only, so
the result must not depend on the core grid. These tests check, against a float64 reference of the exact same inputs:
  * accuracy in FP32 ULPs, including inputs whose mean is far larger than their standard deviation,
  * bit-identical results on every core count,
  * agreement with the one-core-per-row path (same data inside a tensor that has too many rows for the wide path),
  * program-cache reuse with a changed scalar, and zero padding of the output tile.
"""

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_numeric_metrics, assert_with_ulp
from tests.ttnn.unit_tests.operations.reduce.test_reduction import enabled_program_cache

# Rows of tiles above which the wide path is not used (see select_wide_leaf_tiles); keep in sync.
WIDE_MAX_ROW_TILES = 64


def make_input(shape, mean, seed=1234):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32) + mean


def to_device(values, device, dtype=ttnn.float32):
    return ttnn.from_torch(values, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def reference(tt_input, torch_op, correction):
    # The reference is evaluated on what the device actually holds, in float64.
    quantised = ttnn.to_torch(tt_input).to(torch.float64)
    return torch_op(quantised, dim=-1, keepdim=True, correction=int(correction)).to(torch.float32)


def core_grid(num_cores, row_width=8):
    """The first `num_cores` cores in row-major order of an 8-wide grid, as a CoreRangeSet."""
    ranges = []
    full_rows, tail = divmod(num_cores, row_width)
    if full_rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(row_width - 1, full_rows - 1)))
    if tail:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(tail - 1, full_rows)))
    return ttnn.CoreRangeSet(set(ranges))


@pytest.mark.parametrize("ttnn_op,torch_op", [(ttnn.var, torch.var), (ttnn.std, torch.std)], ids=["var", "std"])
@pytest.mark.parametrize("correction", [False, True])
@pytest.mark.parametrize("mean", [0.0, 100.0, 10000.0], ids=["mean0", "mean1e2", "mean1e4"])
@pytest.mark.parametrize(
    "shape",
    [(1, 1, 32, 2048), (1, 1, 32, 8192), (1, 1, 64, 4096), (2, 1, 32, 6144), (1, 1, 32, 32768)],
    ids=["w2048", "w8192", "h64_w4096", "batch2_w6144", "w32768"],
)
def test_wide_accuracy_vs_float64(device, enabled_program_cache, shape, mean, correction, ttnn_op, torch_op):
    tt_input = to_device(make_input(shape, mean), device)
    expected = reference(tt_input, torch_op, correction)
    actual = ttnn.to_torch(ttnn_op(tt_input, dim=-1, keepdim=True, correction=correction))
    assert torch.isfinite(actual).all()
    # The error of std is half that of var; the one-core-per-row path is at 21-24 ulp for var on these inputs.
    assert_with_ulp(expected_result=expected, actual_result=actual, ulp_threshold=16 if ttnn_op is ttnn.var else 8)


@pytest.mark.parametrize("ttnn_op", [ttnn.var, ttnn.std], ids=["var", "std"])
@pytest.mark.parametrize("shape", [(1, 1, 32, 4096), (1, 1, 96, 2048)], ids=["w4096", "h96_w2048"])
def test_wide_result_independent_of_core_count(device, enabled_program_cache, shape, ttnn_op):
    tt_input = to_device(make_input(shape, 3.0), device)
    outputs = {}
    for num_cores in (1, 2, 3, 7, 16, 64, 80):
        output = ttnn_op(tt_input, dim=-1, keepdim=True, sub_core_grids=core_grid(num_cores))
        outputs[num_cores] = ttnn.to_torch(output)
    default_grid = ttnn.to_torch(ttnn_op(tt_input, dim=-1, keepdim=True))
    for num_cores, output in outputs.items():
        assert torch.equal(output, default_grid), f"{num_cores} cores differ from the default grid"


@pytest.mark.parametrize("ttnn_op", [ttnn.var, ttnn.std], ids=["var", "std"])
@pytest.mark.parametrize("correction", [False, True])
@pytest.mark.parametrize("mean", [0.0, 100.0])
def test_wide_matches_one_core_per_row_path(device, enabled_program_cache, mean, correction, ttnn_op):
    width = 2048
    # The first tile row of this tensor is the wide-path input; with more rows than the wide path accepts, the same
    # tensor takes the one-core-per-row path.
    rows = 32 * (WIDE_MAX_ROW_TILES + 1)
    values = make_input((1, 1, rows, width), mean)
    tt_many_rows = to_device(values, device)
    tt_few_rows = to_device(values[:, :, :32, :].contiguous(), device)
    per_row = ttnn.to_torch(ttnn_op(tt_many_rows, dim=-1, keepdim=True, correction=correction))[:, :, :32, :]
    wide = ttnn.to_torch(ttnn_op(tt_few_rows, dim=-1, keepdim=True, correction=correction))
    # Both are FP32 statistics of the same data and each is within about 20 ulp of the exact value; they differ only in
    # how the row is split and summed.
    assert_numeric_metrics(per_row, wide, rtol=3e-6, atol=0.0, frobenius_threshold=3e-6, check_pcc=False)


def test_wide_program_cache_and_scalar(device, enabled_program_cache):
    tt_input = to_device(make_input((1, 1, 32, 4096), 5.0), device)
    base = ttnn.to_torch(ttnn.var(tt_input, dim=-1, keepdim=True))
    for scalar in (2.5, -0.5, 1.0):
        scaled = ttnn.to_torch(ttnn.var(tt_input, dim=-1, keepdim=True, scalar=scalar))
        assert_with_ulp(expected_result=base * scalar * scalar, actual_result=scaled, ulp_threshold=2)
        scaled_std = ttnn.to_torch(ttnn.std(tt_input, dim=-1, keepdim=True, scalar=scalar))
        assert_with_ulp(expected_result=base.sqrt() * abs(scalar), actual_result=scaled_std, ulp_threshold=4)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b])
def test_wide_dtypes_and_output_padding(device, enabled_program_cache, dtype):
    tt_input = to_device(make_input((1, 1, 33, 4096), 1.0), device, dtype)
    expected = reference(tt_input, torch.var, True)
    output = ttnn.var(tt_input, dim=-1, keepdim=True)
    padded = output.cpu().to_torch_with_padded_shape()
    logical_h, logical_w = expected.shape[-2:]
    actual = padded[..., :logical_h, :logical_w].to(torch.float64)
    tolerance = 2e-5 if dtype == ttnn.float32 else 0.02
    assert_numeric_metrics(
        expected.to(torch.float64),
        actual,
        rtol=tolerance,
        atol=tolerance,
        frobenius_threshold=tolerance,
        check_pcc=False,
    )
    assert torch.isfinite(padded).all()
    padded[..., :logical_h, :logical_w] = 0
    assert torch.count_nonzero(padded) == 0


@pytest.mark.parametrize("ttnn_op,torch_op", [(ttnn.var, torch.var), (ttnn.std, torch.std)], ids=["var", "std"])
@pytest.mark.parametrize("shape", [(1, 1, 32, 65536), (1, 1, 32, 131072)], ids=["w65536", "w131072"])
@pytest.mark.slow
def test_very_wide(device, enabled_program_cache, shape, ttnn_op, torch_op):
    tt_input = to_device(make_input(shape, 50.0), device)
    expected = reference(tt_input, torch_op, True)
    actual = ttnn.to_torch(ttnn_op(tt_input, dim=-1, keepdim=True))
    assert_with_ulp(expected_result=expected, actual_result=actual, ulp_threshold=16 if ttnn_op is ttnn.var else 8)

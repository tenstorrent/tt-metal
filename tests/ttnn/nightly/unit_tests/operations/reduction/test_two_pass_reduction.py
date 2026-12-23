# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Covering set for the two-pass plans. Each plan is one shape; extra dtypes and
corrections are not crossed back in. Sanity retains a smaller sample."""

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_numeric_metrics
from tt_py_test_utils_common.utility_functions import is_blackhole, is_wormhole_b0, skip_for_slow_dispatch
from tests.ttnn.unit_tests.operations.reduce.test_reduction import enabled_program_cache
from tests.ttnn.unit_tests.operations.reduce.reduction_graph_utils import assert_width_shard_placement


def _single_core_grid():
    origin = ttnn.CoreCoord(0, 0)
    return ttnn.CoreRangeSet({ttnn.CoreRange(origin, origin)})


# One case per combine plan. bfloat16 and correction=False cover every shape. float32 and bfloat8
# are added only where the format changes the numeric path, and correction=True only where the
# compile-time Bessel divisor needs its own program.
_LANE_SHAPES = {
    "single_tile": ((1, 1, 32, 32), (-2, -1)),
    "two_columns_multiple_outputs": ((16, 1, 64, 64), (-2, -1)),
    "partial_height": ((2, 1, 65, 128), (-2, -1)),
    "batch_merge": ((2, 3, 33, 128), (1, 2, 3)),
    "uneven_tree": ((1, 1, 32, 10528), (-2, -1)),
    "four_batched_columns": ((1, 4, 33, 32), (1, 2, 3)),
    "three_columns": ((1, 1, 33, 96), (-2, -1)),
    "narrow_partial_width": ((1, 1, 65, 63), (-2, -1)),
    "narrow_batch_partial_width": ((2, 3, 33, 33), (1, 2, 3)),
    "partial_width_tail": ((1, 1, 33, 129), (-2, -1)),
    "hw_below_replay_boundary": ((1, 1, 480, 128), (-2, -1)),
    "hw_replay_partial_height": ((1, 1, 481, 128), (-2, -1)),
    "hw_replay_batch_columns": ((1, 4, 512, 32), (1, 2, 3)),
    "hw_replay_partial_width": ((1, 32, 481, 65), (-2, -1)),
    "hw_replay_narrow_single_core": ((1, 1, 512, 64), (-2, -1)),
    "hw_replay_narrow_multi_core": ((1, 32, 736, 96), (-2, -1)),
}
_LANE_EXTRA_DTYPE_SHAPES = (
    "single_tile",
    "partial_width_tail",
    "hw_below_replay_boundary",
    "hw_replay_partial_height",
    "uneven_tree",
)
_LANE_DTYPE_IDS = {ttnn.bfloat16: "bf16", ttnn.float32: "fp32", ttnn.bfloat8_b: "bfp8"}


def _lane_case(shape_id, dtype, correction):
    shape, dim = _LANE_SHAPES[shape_id]
    return pytest.param(
        dtype,
        correction,
        shape,
        dim,
        id=f"{shape_id}-correction={correction}-dtype={_LANE_DTYPE_IDS[dtype]}",
    )


_LANE_CASES = [_lane_case(shape_id, ttnn.bfloat16, False) for shape_id in _LANE_SHAPES]
_LANE_CASES += [
    _lane_case(shape_id, dtype, False)
    for shape_id in _LANE_EXTRA_DTYPE_SHAPES
    for dtype in (ttnn.float32, ttnn.bfloat8_b)
]
_LANE_CASES += [_lane_case(shape_id, ttnn.bfloat16, True) for shape_id in ("single_tile", "uneven_tree")]


@pytest.mark.parametrize("dtype,correction,shape,dim", _LANE_CASES)
def test_std_var_hw_compact_lane_combine(device, enabled_program_cache, dtype, correction, shape, dim):
    # Exercise the shared Wormhole/Blackhole SFPU combine and its scalar fallbacks. Distinct lane means
    # and nonzero lane variances exercise both terms and their relative scaling.
    torch.manual_seed(123)
    values = torch.randn(shape) + (torch.arange(shape[-1]) % 32).float() + 1024
    tt_input = ttnn.from_torch(values, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    quantised_input = ttnn.to_torch(tt_input).to(torch.float64)
    rtol = 2e-4 if dtype == ttnn.float32 else 0.01 if dtype == ttnn.bfloat16 else 0.03
    for torch_op, ttnn_op in ((torch.var, ttnn.var), (torch.std, ttnn.std)):
        expected = torch_op(quantised_input, dim=dim, keepdim=True, correction=int(correction))
        actual = ttnn.to_torch(ttnn_op(tt_input, dim=dim, keepdim=True, correction=correction)).to(torch.float64)
        assert torch.isfinite(actual).all()
        # Scalar or nearly constant variance outputs make correlation uninformative.
        assert_numeric_metrics(expected, actual, rtol=rtol, atol=1e-7, frobenius_threshold=rtol, check_pcc=False)


# Tail 1 is the scalar tail, 16 fills a face, 31 is the last column of the tile. Batch 3 repeats the
# unaligned-batch path already covered by 33. Replay height and bfloat8 stay on the scalar tail.
_PARTIAL_WIDTH_CASES = [
    pytest.param(ttnn.bfloat16, 1, 1, 33, id="tail1-batch1-partial_height-bf16"),
    pytest.param(ttnn.bfloat16, 16, 1, 33, id="tail16-batch1-partial_height-bf16"),
    pytest.param(ttnn.bfloat16, 31, 1, 33, id="tail31-batch1-partial_height-bf16"),
    pytest.param(ttnn.bfloat16, 1, 32, 33, id="tail1-batch32-partial_height-bf16"),
    pytest.param(ttnn.bfloat16, 1, 33, 33, id="tail1-batch33-partial_height-bf16"),
    pytest.param(ttnn.bfloat16, 1, 1, 512, id="tail1-batch1-replay-bf16"),
    pytest.param(ttnn.bfloat16, 31, 1, 512, id="tail31-batch1-replay-bf16"),
    pytest.param(ttnn.bfloat8_b, 1, 32, 512, id="tail1-batch32-replay-bfp8"),
    pytest.param(ttnn.float32, 16, 1, 512, id="tail16-batch1-replay-fp32"),
    pytest.param(ttnn.float32, 31, 33, 33, id="tail31-batch33-partial_height-fp32"),
    pytest.param(ttnn.bfloat8_b, 31, 33, 33, id="tail31-batch33-partial_height-bfp8"),
    pytest.param(ttnn.float32, 1, 32, 33, id="tail1-batch32-partial_height-fp32"),
]


@pytest.mark.parametrize("dtype,tail_columns,batches,height", _PARTIAL_WIDTH_CASES)
def test_std_var_hw_compact_partial_width(device, enabled_program_cache, dtype, tail_columns, batches, height):
    # Each batch contributes four compact leaves and a scalar tail. The tails
    # cross leaf boundaries, sometimes filling the final leaf exactly, while
    # the two outputs exercise repeated publication through the same buffers.
    width = 128 + tail_columns
    torch.manual_seed(31)
    values = torch.randn((2, batches, height, width)) * 2 + 1024
    values += torch.arange(width).float() * 0.125
    values += torch.arange(batches).reshape(1, batches, 1, 1).float() * 16
    tt_input = ttnn.from_torch(values, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_input = ttnn.fill_implicit_tile_padding(tt_input, -65536.0)
    reference_input = ttnn.to_torch(tt_input).double()
    dim = (1, 2, 3)
    tolerance = 2e-4 if dtype == ttnn.float32 else 0.02 if dtype == ttnn.bfloat16 else 0.04
    # correction and var/std hash to different programs. Repeat one scalar-tail case so the
    # second dispatch is a cache hit and still checks rebinding and padding.
    repeats = 2 if (dtype, tail_columns, batches, height) == (ttnn.bfloat16, 1, 1, 33) else 1
    for correction in (False, True):
        for torch_op, ttnn_op in ((torch.var, ttnn.var), (torch.std, ttnn.std)):
            expected = torch_op(reference_input, dim=dim, keepdim=True, correction=int(correction))
            for _ in range(repeats):
                output = ttnn_op(tt_input, dim=dim, keepdim=True, correction=correction)
                padded = output.cpu().to_torch_with_padded_shape()
                actual = padded[..., :1, :1].double()
                assert torch.isfinite(padded).all()
                assert_numeric_metrics(
                    expected, actual, rtol=tolerance, atol=1e-6, frobenius_threshold=tolerance, check_pcc=False
                )
                padding = padded.clone()
                padding[..., 0, 0] = 0
                assert torch.count_nonzero(padding) == 0


def test_std_w_streaming_output_padding_is_finite(device):
    torch.manual_seed(0)
    torch_input = -torch.rand((1, 1, 32, 96), dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.std(input_tensor, dim=-1, correction=False)
    padded_output = output_tensor.cpu().to_torch_with_padded_shape()

    assert torch.isfinite(padded_output).all()


@pytest.mark.skipif(not (is_blackhole() or is_wormhole_b0()), reason="Width sharding runs on Blackhole and Wormhole")
@pytest.mark.parametrize(
    "shards, width",
    [
        pytest.param(4, 4096, id="shards=4-width=4096"),
        pytest.param(4, 2097, id="shards=4-width=2097"),
        pytest.param(8, 8192, id="shards=8-width=8192"),
        pytest.param(8, 8191, id="shards=8-width=8191"),
        pytest.param(8, 8224, id="shards=8-width=8224"),
    ],
)
def test_fp32_width_shard_statistics(device, enabled_program_cache, shards, width):
    grid = device.compute_with_storage_grid_size()
    # One row group beyond eight-way capacity forces the four-way path on either grid.
    four_shard_tile_rows = grid.x * grid.y // 8 + 1
    shape = (1, 1, 32 * four_shard_tile_rows, width) if shards == 4 else (2, 1, 33, width)
    generator = torch.Generator().manual_seed(69121)
    values = torch.randn(shape, generator=generator) + 65536
    values += (torch.arange(shape[-1]) // 512) * 0.25
    values[..., 0, :] = 65536
    values[..., 1, :] = 65536
    values[..., 1, 0] = 65520
    values[..., 2, :] = 65536
    values[..., 2, -1] = 65520
    data = ttnn.from_torch(values, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    if width % 32:
        data = ttnn.fill_implicit_tile_padding(data, -65536.0)
    one_core = _single_core_grid()
    for torch_op, tt_op in ((torch.var, ttnn.var), (torch.std, ttnn.std)):
        assert_width_shard_placement(device, data, shards, tt_op)
        for correction in (False, True):
            # scalar is a runtime argument. The signed value stays on one aligned width.
            scalars = (1.0, -1.5) if width == 8192 else (1.0,)
            for scalar in scalars:
                kwargs = dict(dim=-1, keepdim=True, correction=correction, scalar=scalar)
                reference = torch_op(values.double() * scalar, dim=-1, keepdim=True, correction=int(correction))
                padded = tt_op(data, **kwargs).cpu().to_torch_with_padded_shape()
                actual = padded[..., : shape[-2], :1].double()
                single = ttnn.to_torch(tt_op(data, sub_core_grids=one_core, **kwargs)).double()
                torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-7)
                torch.testing.assert_close(actual, single, rtol=1e-3, atol=1e-6)
                assert torch.count_nonzero(padded[..., 1:]) == 0


@pytest.mark.skipif(not (is_blackhole() or is_wormhole_b0()), reason="Width sharding runs on Blackhole and Wormhole")
def test_fp32_width_shard_weighted_delta(device):
    # Each shard is constant. Some squared mean differences would flush to zero
    # before applying the population weight, even though the weighted term is normal.
    means = torch.tensor([-1.0, -1.5, -1.0, -1.5, 1.0, 1.5, 1.0, 1.5])
    values = means.repeat_interleave(64).repeat(32, 1) * (2.0**-63)
    data = ttnn.from_torch(values, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    for torch_op, tt_op in ((torch.var, ttnn.var), (torch.std, ttnn.std)):
        assert_width_shard_placement(device, data, 8, tt_op)
        ref = torch_op(values.double(), dim=-1, keepdim=True, correction=0)
        actual = ttnn.to_torch(tt_op(data, dim=-1, keepdim=True, correction=False))
        torch.testing.assert_close(actual.double(), ref, rtol=1e-5, atol=0)


_RESIDUAL_XFAIL = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="FP32 squared residuals around the shard mean can flush to zero before the Welford merge",
)
# single_core covers every pattern. One width-shard case remains as the known-failure sentinel.
_SMALL_RESIDUAL_CASES = [
    pytest.param(True, torch.var, ttnn.var, [3, 5], 64, 1.0, id="single_core-var-partial_loss"),
    pytest.param(True, torch.var, ttnn.var, [1, 1, 1, -1], 63, 1.0, id="single_core-var-minimum_normal"),
    pytest.param(True, torch.var, ttnn.var, [1, 1, 1, -1], 63, 2.0**63, id="single_core-var-scaled"),
    pytest.param(True, torch.std, ttnn.std, [3, 5], 64, 1.0, id="single_core-std-partial_loss"),
    pytest.param(True, torch.std, ttnn.std, [1, 1, 1, -1], 63, 1.0, id="single_core-std-minimum_normal"),
    pytest.param(True, torch.std, ttnn.std, [1, 1, 1, -1], 63, 2.0**63, id="single_core-std-scaled"),
    pytest.param(
        False,
        torch.std,
        ttnn.std,
        [3, 5],
        64,
        1.0,
        id="width_shards-std-partial_loss",
        marks=_RESIDUAL_XFAIL,
    ),
]


@pytest.mark.skipif(not (is_blackhole() or is_wormhole_b0()), reason="Width sharding runs on Blackhole and Wormhole")
@pytest.mark.parametrize(
    "single_core,torch_op,tt_op,pattern,exponent,scalar",
    _SMALL_RESIDUAL_CASES,
)
def test_fp32_width_shard_small_residuals(device, single_core, torch_op, tt_op, pattern, exponent, scalar):
    # Alternating signs by quarter give a global mean of zero. Within a shard,
    # the smaller residuals are 2^-64, whose squares fall below FP32's normal range.
    signs = torch.tensor([1.0, -1.0, 1.0, -1.0]).repeat_interleave(256)
    row = torch.tensor(pattern).repeat(signs.numel() // len(pattern)) * signs * (2.0**-exponent)
    values = row.repeat(32, 1)
    data = ttnn.from_torch(values, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    grid = _single_core_grid() if single_core else None
    actual = tt_op(data, dim=-1, keepdim=True, correction=False, scalar=scalar, sub_core_grids=grid)
    reference = torch_op(values.double() * scalar, dim=-1, keepdim=True, correction=0)
    torch.testing.assert_close(ttnn.to_torch(actual).double(), reference, rtol=1e-5, atol=0)


@pytest.mark.skipif(not (is_blackhole() or is_wormhole_b0()), reason="Width sharding runs on Blackhole and Wormhole")
@skip_for_slow_dispatch()
def test_fp32_width_shard_sub_device_fallback(device, enabled_program_cache):
    grid = device.compute_with_storage_grid_size()

    def partition(first_row, last_row):
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, first_row), ttnn.CoreCoord(grid.x - 1, last_row))})
        return ttnn.SubDevice([cores])

    # A column of eight workers would straddle the boundary between these partitions.
    manager = device.create_sub_device_manager([partition(0, 3), partition(4, grid.y - 1)], 3200)
    device.load_sub_device_manager(manager)
    try:
        values = torch.randn(32, 8192, generator=torch.Generator().manual_seed(69121))
        data = ttnn.from_torch(values, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        for torch_op, tt_op in ((torch.var, ttnn.var), (torch.std, ttnn.std)):
            assert_width_shard_placement(device, data, 1, tt_op)
            ref = torch_op(values.double(), dim=-1, keepdim=True, correction=0)
            actual = ttnn.to_torch(tt_op(data, dim=-1, keepdim=True, correction=False))
            torch.testing.assert_close(actual.double(), ref, rtol=1e-4, atol=0)
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


@pytest.mark.skipif(not (is_blackhole() or is_wormhole_b0()), reason="Width sharding runs on Blackhole and Wormhole")
@pytest.mark.parametrize(
    "width,base",
    [
        pytest.param(32768, 1025.0, id="aligned"),
        pytest.param(33024, 1025.0, id="past_shard_boundary"),
    ],
)
def test_fp32_width_shard_var_std_outlier_position(device, width, base):
    values = torch.full((32, width), base, dtype=torch.float32)
    # Identical populations in every row. Move the large residual from the
    # beginning to the end of a shard without changing the FP64 variance.
    for row, col in enumerate((0, 1, width // 8 - 1, width - 1)):
        values[row::4, col] = 0
    data = ttnn.from_torch(values, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    for torch_op, tt_op in ((torch.var, ttnn.var), (torch.std, ttnn.std)):
        assert_width_shard_placement(device, data, 8, tt_op)
        ref = torch_op(values.double(), dim=-1, keepdim=True, correction=0)
        actual = ttnn.to_torch(tt_op(data, dim=-1, keepdim=True, correction=False)).double()
        torch.testing.assert_close(actual, ref, rtol=2e-5, atol=0)


# Heights are the one-tile, retained-pair, and streaming paths. Width 128 stands in for both tile counts.
_HW_PADDING_CASES = [
    pytest.param(torch.float32, ttnn.float32, ttnn.std, 128, 32, id="std-fp32-one_tile"),
    pytest.param(torch.float32, ttnn.float32, ttnn.std, 128, 64, id="std-fp32-retained_pair"),
    pytest.param(torch.float32, ttnn.float32, ttnn.std, 128, 160, id="std-fp32-streaming"),
    pytest.param(torch.bfloat16, ttnn.bfloat8_b, ttnn.std, 128, 160, id="std-bfp8-streaming"),
    pytest.param(torch.float32, ttnn.float32, ttnn.var, 128, 64, id="var-fp32-retained_pair"),
]


@pytest.mark.parametrize("torch_dtype,ttnn_dtype,ttnn_op,width,height", _HW_PADDING_CASES)
def test_std_var_hw_output_padding_is_zero(device, torch_dtype, ttnn_dtype, ttnn_op, width, height):
    torch.manual_seed(0)
    # More outputs than either supported Gen1 compute grid ensures that the
    # one-entry combined buffer and partial/output packer formats are reused.
    # Ht >= 2 also leaves retained input in unused rows of the internal mean tile.
    torch_input = -torch.rand((1, 256, height, width), dtype=torch_dtype)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    quantized_input = ttnn.to_torch(input_tensor).double()
    torch_op = torch.var if ttnn_op == ttnn.var else torch.std
    expected = torch_op(quantized_input, dim=(-2, -1), keepdim=True, correction=0)

    output_tensor = ttnn_op(input_tensor, dim=(-2, -1), keepdim=True, correction=False)
    padded_output = output_tensor.cpu().to_torch_with_padded_shape()
    padding = padded_output.clone()
    padding[..., 0, 0] = 0

    assert torch.isfinite(padded_output).all()
    assert torch.count_nonzero(padding) == 0
    assert_numeric_metrics(
        expected, padded_output[..., :1, :1].double(), rtol=0.02, atol=1e-5, frobenius_threshold=0.02, check_pcc=False
    )


# Width 96 repeats the 3-tile path. A non-unit scalar is still a separate padding path for variance:
# H clears physical padding only for std, or for var when the post-multiply is not 1.
_WH_PADDING_CASES = [
    pytest.param(ttnn.std, torch.std, ttnn.float32, -1, 33, 1.0, id="std-fp32-W-width33"),
    pytest.param(ttnn.std, torch.std, ttnn.float32, -2, 33, 1.0, id="std-fp32-H-width33"),
    pytest.param(ttnn.std, torch.std, ttnn.float32, -1, 128, 1.0, id="std-fp32-W-width128"),
    pytest.param(ttnn.std, torch.std, ttnn.float32, -2, 128, 1.0, id="std-fp32-H-width128"),
    pytest.param(ttnn.std, torch.std, ttnn.bfloat16, -1, 33, 1.0, id="std-bf16-W-width33"),
    pytest.param(ttnn.std, torch.std, ttnn.bfloat16, -2, 33, 1.0, id="std-bf16-H-width33"),
    pytest.param(ttnn.var, torch.var, ttnn.float32, -1, 33, 1.0, id="var-fp32-W-width33"),
    pytest.param(ttnn.var, torch.var, ttnn.float32, -2, 33, 2.5, id="var-fp32-H-width33-scaled"),
    pytest.param(ttnn.std, torch.std, ttnn.bfloat8_b, -2, 128, 1.0, id="std-bfp8-H-width128"),
]


@pytest.mark.parametrize("ttnn_op,torch_op,dtype,dim,width,scalar", _WH_PADDING_CASES)
def test_std_var_w_h_output_padding_is_zero(device, ttnn_op, torch_op, dtype, dim, width, scalar):
    torch.manual_seed(17)
    # Repeated outputs exercise DST reuse, including retained-input and streaming paths.
    source = -torch.rand((1, 256, 33, width))
    input_tensor = ttnn.from_torch(source, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    quantised = ttnn.to_torch(ttnn.from_device(input_tensor)).double()
    reference = torch_op(quantised * scalar, dim=dim, correction=0, keepdim=True)
    output = ttnn_op(input_tensor, dim=dim, correction=False, keepdim=True, scalar=scalar)
    padded = output.cpu().to_torch_with_padded_shape()
    logical_h, logical_w = reference.shape[-2:]
    actual = padded[..., :logical_h, :logical_w].double()
    assert_numeric_metrics(
        reference,
        actual,
        rtol=1e-4 if dtype == ttnn.float32 else 0.03,
        atol=2e-6 if dtype == ttnn.float32 else 0.004,
        frobenius_threshold=1e-4 if dtype == ttnn.float32 else 0.03,
        check_pcc=False,
    )
    assert torch.isfinite(padded).all()
    padded[..., :logical_h, :logical_w] = 0
    assert torch.count_nonzero(padded) == 0


@pytest.mark.parametrize(
    "shape,dim",
    [
        # Odd tile counts keep these on the ordinary W replay and streaming paths.
        ((32, 8192 - 32), -1),
        ((32, 16384 - 32), -1),
        ((4096, 32), -2),
        ((4097, 32), -2),
        ((12289, 32), -2),
        ((4096, 64), (-2, -1)),
        ((4097, 64), (-2, -1)),
        ((12289, 64), (-2, -1)),
        ((4097, 128), (-2, -1)),
        ((12289, 128), (-2, -1)),
    ],
    ids=[
        "W_dynamic_l1_replay",
        "W_streaming_fallback",
        "H_l1_replay",
        "H_dynamic_l1_replay",
        "H_streaming_fallback",
        "HW_l1_replay",
        "HW_dynamic_l1_replay",
        "HW_streaming_fallback",
        "HW_compact_l1_replay",
        "HW_compact_streaming_fallback",
    ],
)
def test_var_fp32_large_reduction_translation_stability(device, shape, dim):
    """Keep a long FP32 reduction stable when the variance is tiny relative to its mean."""
    torch.manual_seed(123)
    torch_input = (torch.randn(shape, dtype=torch.float32) + 1e6).contiguous()
    torch_ref = torch.var(torch_input.to(torch.float64), dim=dim, keepdim=True, correction=True)

    tt_in = ttnn.from_torch(torch_input, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(ttnn.from_device(ttnn.var(tt_in, dim=dim, keepdim=True, correction=True)))

    assert_numeric_metrics(torch_ref, actual, rtol=1e-3, atol=1e-3, frobenius_threshold=2e-3, check_pcc=False)


@pytest.mark.parametrize("shards", [8, 1], ids=["default_grid", "single_core"])
def test_std_var_fp32_w_l1_replay_respects_occupied_l1(device, enabled_program_cache, shards):
    torch.manual_seed(20260731)
    options = dict(correction=True, sub_core_grids=_single_core_grid() if shards == 1 else None)
    # This FP32 row requires 512 KiB of replay storage.
    torch_input = (torch.randn((1, 1, 32, 4096), dtype=torch.float32) + 1e4).contiguous()
    warm_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    for ttnn_op in (ttnn.var, ttnn.std):
        assert_width_shard_placement(device, warm_input, shards, ttnn_op, **options)
        warm_output = ttnn_op(warm_input, dim=-1, keepdim=True, **options)
        ttnn.synchronize_device(device)
        warm_output.deallocate(force=True)
    warm_input.deallocate(force=True)

    # Reuse the same operation keys after allocator state changes. Without the
    # occupied-L1 cache discriminator, this resurrects the replay programs.
    # Leave enough room for streaming and the interleaved input, but not for
    # either full-row replay or an eight-way width shard and its gather buffers.
    memory_view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    replay_bytes = torch_input.numel() * torch_input.element_size()
    remaining_bytes_per_bank = replay_bytes // (8 if is_blackhole() or is_wormhole_b0() else 2)
    bf16_tile_bytes = 32 * 32 * 2
    free_bytes_per_bank = memory_view.largest_contiguous_bytes_free_per_bank
    if free_bytes_per_bank <= replay_bytes:
        pytest.skip("Initial L1 span is too small to exercise the replay-to-streaming transition")
    pressure_tiles_per_bank = (free_bytes_per_bank - remaining_bytes_per_bank) // bf16_tile_bytes
    pressure_tiles = pressure_tiles_per_bank * memory_view.num_banks
    l1_pressure = ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, 32, pressure_tiles * 32)),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.L1_MEMORY_CONFIG,
    )

    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    free_after_pressure = ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    assert 0 < free_after_pressure < replay_bytes
    warm_cache_entries = device.num_program_cache_entries()

    for torch_op, ttnn_op in ((torch.var, ttnn.var), (torch.std, ttnn.std)):
        reference = torch_op(torch_input.to(torch.float64), dim=-1, keepdim=True, correction=1)
        actual = ttnn.to_torch(ttnn.from_device(ttnn_op(tt_input, dim=-1, keepdim=True, **options)))

        assert torch.isfinite(actual).all()
        assert_numeric_metrics(reference, actual, rtol=1e-3, atol=1e-3, frobenius_threshold=2e-3, check_pcc=False)

    assert device.num_program_cache_entries() > warm_cache_entries
    assert l1_pressure.is_allocated()


@pytest.mark.skipif(not is_blackhole(), reason="The near-capacity reservation is calibrated for Blackhole L1")
@pytest.mark.parametrize("device_params", [{"l1_small_size": 1024 * 1024}], indirect=True)
@pytest.mark.parametrize("width", [8192, 32768], ids=["single_core", "width_shards"])
def test_std_var_fp32_w_l1_replay_preserves_l1_small(device, enabled_program_cache, width):
    torch.manual_seed(20260910)
    torch_input = torch.randn((1, 1, 32, width), dtype=torch.float32)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    core_grid = _single_core_grid()
    # Ignoring the reservation would admit 1 MiB of one-core replay at 8192,
    # or 556 KiB per core for eight shards at 32768. Neither fits ordinary L1.
    kwargs = dict(dim=-1, keepdim=True, correction=True, sub_core_grids=core_grid if width == 8192 else None)
    # Warm the cache while L1_SMALL is empty, before allocating the sentinel.
    for ttnn_op in (ttnn.var, ttnn.std):
        warm_output = ttnn_op(tt_input, **kwargs)
        ttnn.synchronize_device(device)
        warm_output.deallocate(force=True)

    sentinel_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1_SMALL,
        ttnn.ShardSpec(core_grid, (32, 16384), ttnn.ShardOrientation.ROW_MAJOR),
    )
    sentinel_reference = torch.full((1, 1, 32, 16384), 3.25, dtype=torch.bfloat16)
    sentinel = ttnn.from_torch(
        sentinel_reference,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=sentinel_memory_config,
    )

    for _ in range(2):
        for torch_op, ttnn_op in ((torch.var, ttnn.var), (torch.std, ttnn.std)):
            reference = torch_op(torch_input.to(torch.float64), dim=-1, keepdim=True, correction=1)
            actual = ttnn.to_torch(ttnn_op(tt_input, **kwargs))
            assert_numeric_metrics(reference, actual, rtol=1e-3, atol=1e-3, frobenius_threshold=2e-3, check_pcc=False)
            torch.testing.assert_close(ttnn.to_torch(sentinel), sentinel_reference, rtol=0, atol=0)


# correction=True changes the compile-time divisor. One HW bfloat16 case covers that program;
# the other dims and float32 stay on correction=False.
_WIDE_LOW_VARIANCE_CASES = [
    pytest.param(False, torch.bfloat16, ttnn.bfloat16, -1, id="correction=False-bf16-W"),
    pytest.param(False, torch.bfloat16, ttnn.bfloat16, -2, id="correction=False-bf16-H"),
    pytest.param(False, torch.bfloat16, ttnn.bfloat16, (-2, -1), id="correction=False-bf16-HW"),
    pytest.param(False, torch.float32, ttnn.float32, -1, id="correction=False-fp32-W"),
    pytest.param(False, torch.float32, ttnn.float32, -2, id="correction=False-fp32-H"),
    pytest.param(False, torch.float32, ttnn.float32, (-2, -1), id="correction=False-fp32-HW"),
    pytest.param(True, torch.bfloat16, ttnn.bfloat16, (-2, -1), id="correction=True-bf16-HW"),
]


@pytest.mark.parametrize("correction,torch_dtype,ttnn_dtype,dim", _WIDE_LOW_VARIANCE_CASES)
def test_std_var_wide_low_variance(device, torch_dtype, ttnn_dtype, correction, dim):
    # 10529 = 32 * 329 + 1: partial tail leaf, 8 carry levels, and 3 cross-level finalize_tree
    # merges, which neither 16385 (512 leaves) nor 131072 (4096 leaves) exercised, since both had a
    # single-bit leaf count. Detects a re-widened centered-moment block by ~43x the 1% tolerance.
    # The HW writer combines one equal-count partial per column. For sufficiently
    # wide inputs, directly subtracting the first and second moments of the partial
    # means can round to a negative M2 even though the input is non-constant.
    width = 10529
    torch_input = torch.full((1, 1, 32, width), 1.1015625, dtype=torch_dtype)
    torch_input[:, :, :, 0] = 0.0
    # The first sample is an unrepresentative anchor; nearly all samples are 1.1015625.
    # Transpose for H so that the long reduction sees the same sample sequence.
    if dim == -2:
        torch_input = torch_input.transpose(-2, -1).contiguous()

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    for torch_op, ttnn_op in ((torch.var, ttnn.var), (torch.std, ttnn.std)):
        reference = torch_op(torch_input.to(torch.float64), dim=dim, keepdim=True, correction=int(correction))
        output = ttnn_op(tt_input, dim=dim, keepdim=True, correction=correction)
        actual = ttnn.to_torch(ttnn.from_device(output)).to(torch.float64)

        assert torch.isfinite(actual).all()
        assert_numeric_metrics(reference, actual, rtol=0.01, atol=1e-15, frobenius_threshold=0.01)

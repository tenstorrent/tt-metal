# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Reductions on TILE tensors whose padded shape has whole tiles past the tile-rounded logical shape
(https://github.com/tenstorrent/tt-metal/issues/65486), as tilize_with_val_padding and reshape(t, logical, padded) make.
Each op must give the same result as on a tensor of the same values with the default padding, and leave its input alone.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal

pytestmark = pytest.mark.use_module_device

SHAPES = {
    "cols": ([1, 1, 64, 96], [1, 1, 64, 128]),
    "rows": ([1, 1, 64, 96], [1, 1, 128, 96]),
    "both_partial": ([1, 1, 50, 70], [1, 1, 96, 128]),
    "batches": ([2, 3, 64, 64], [2, 3, 96, 96]),
    "outer": ([1, 2, 64, 64], [2, 2, 64, 64]),
    "rank3": ([3, 40, 72], [3, 64, 128]),
}

PAD_VALUE = 7.0


def _plain(device, x, dtype=None):
    return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _padded(device, x, padded_shape, dtype=ttnn.bfloat16):
    row_major = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), PAD_VALUE)
    assert list(padded.shape) == list(x.shape) and list(padded.padded_shape) == padded_shape
    return padded


def _assert_same(expected, actual):
    """Equal values, with NaN equal to NaN: var and std over a dim of size 1 are NaN."""
    expected, actual = ttnn.to_torch(expected), ttnn.to_torch(actual)
    assert expected.shape == actual.shape
    same = (expected == actual) | ((expected != expected) & (actual != actual))
    assert same.all(), f"{(~same).sum().item()} of {same.numel()} values differ"


def _check(device, op, logical, padded_shape):
    torch.manual_seed(0)
    x = torch.randn(logical).bfloat16()
    padded = _padded(device, x, padded_shape)
    expected = op(_plain(device, x))
    actual = op(padded)
    _assert_same(expected, actual)
    # The reductions used to fill tile padding in the input's own buffer, over real tiles.
    assert_equal(x, ttnn.to_torch(padded))


REDUCTIONS = {name: getattr(ttnn, name) for name in ("sum", "mean", "max", "min", "prod", "var", "std")}


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("dim", [-1, -2, 0, None], ids=["w", "h", "outer", "all"])
@pytest.mark.parametrize("op", REDUCTIONS.values(), ids=REDUCTIONS.keys())
def test_reduction_whole_padding_tiles(device, op, dim, shape):
    _check(device, (lambda t: op(t)) if dim is None else (lambda t: op(t, dim=dim)), *shape)


INDEX_AND_SCAN_OPS = {
    "argmax_w": lambda t: ttnn.argmax(t, dim=-1),
    "argmax_h": lambda t: ttnn.argmax(t, dim=-2),
    "topk_values": lambda t: ttnn.topk(t, 5, dim=-1)[0],
    "topk_indices_h": lambda t: ttnn.topk(t, 5, dim=-2)[1],
    "sort_values": lambda t: ttnn.sort(t, dim=-1)[0],
    "sort_indices_h": lambda t: ttnn.sort(t, dim=-2)[1],
    "cumsum_w": lambda t: ttnn.cumsum(t, dim=-1),
    "cumsum_h": lambda t: ttnn.cumsum(t, dim=-2),
    "cumprod_w": lambda t: ttnn.cumprod(t, dim=-1),
}


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("op", INDEX_AND_SCAN_OPS.values(), ids=INDEX_AND_SCAN_OPS.keys())
def test_index_and_scan_ops_whole_padding_tiles(device, op, shape):
    _check(device, op, *shape)


@pytest.mark.parametrize(
    "shape",
    [SHAPES["cols"], SHAPES["both_partial"], SHAPES["batches"], ([1, 1, 320, 320], [1, 1, 352, 352])],
    # Above 64 tiles per plane var_hw and std_hw run as a composite rather than as one program.
    ids=["cols", "both_partial", "batches", "large_plane"],
)
@pytest.mark.parametrize("op", ["var_hw", "std_hw", "normalize_hw", "normalize_global"])
def test_hw_statistics_whole_padding_tiles(device, op, shape):
    _check(device, getattr(ttnn, op), *shape)


@pytest.mark.parametrize("name", ["cols", "rows", "both_partial", "batches", "outer"])
def test_fast_reduce_nc_whole_padding_tiles(device, name):
    logical, padded_shape = SHAPES[name]
    torch.manual_seed(0)
    x = torch.randn(logical).bfloat16()
    expected = ttnn.experimental.fast_reduce_nc(_plain(device, x), dims=[0])
    actual = ttnn.experimental.fast_reduce_nc(_padded(device, x, padded_shape), dims=[0])
    assert actual.shape == expected.shape
    # The result's logical shape includes the last tile's padding, whose contents are not defined.
    height, width = logical[-2:]
    assert_equal(ttnn.to_torch(expected)[..., :height, :width], ttnn.to_torch(actual)[..., :height, :width])


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bfloat16", "float32"])
def test_sum_of_reshaped_view_with_whole_padding_tiles(device, dtype):
    """reshape(t, logical, padded) relabels real tiles as padding, so their values are not a constant pad."""
    torch.manual_seed(0)
    x = torch.randn([1, 1, 96, 128]).bfloat16()
    view = ttnn.reshape(_plain(device, x, dtype), ttnn.Shape([1, 1, 64, 96]), ttnn.Shape([1, 1, 96, 128]))
    assert list(view.padded_shape) == [1, 1, 96, 128]
    kept = x[..., :64, :96].contiguous()
    assert_equal(ttnn.to_torch(ttnn.sum(_plain(device, kept, dtype), dim=-1)), ttnn.to_torch(ttnn.sum(view, dim=-1)))


@pytest.mark.parametrize("op", ["sort", "topk"])
@pytest.mark.parametrize("input_padded", [True, False], ids=["padded_input", "plain_input"])
@pytest.mark.parametrize("output_padded", [True, False], ids=["padded_output", "plain_output"])
def test_preallocated_outputs_with_whole_padding_tiles(device, op, input_padded, output_padded):
    logical, padded_shape = SHAPES["cols"]
    torch.manual_seed(0)
    x = torch.randn(logical).bfloat16()
    k = 32 if op == "topk" else logical[-1]
    run = (lambda t, **kw: ttnn.topk(t, k, dim=-1, **kw)) if op == "topk" else (lambda t, **kw: ttnn.sort(t, **kw))
    expected = run(_plain(device, x))

    out_shape = logical[:-1] + [k]
    out_padded_shape = logical[:-1] + [k + 32]
    zeros = torch.zeros(out_shape)

    def output(dtype):
        host = zeros.to(torch.int32) if dtype == ttnn.uint16 else zeros
        if not output_padded:
            return _plain(device, host, dtype)
        return ttnn.reshape(
            _plain(device, torch.nn.functional.pad(host, (0, 32)), dtype),
            ttnn.Shape(out_shape),
            ttnn.Shape(out_padded_shape),
        )

    outputs = (output(ttnn.bfloat16), output(ttnn.uint16))
    assert (list(outputs[0].padded_shape) == out_padded_shape) == output_padded
    run(
        _padded(device, x, padded_shape) if input_padded else _plain(device, x),
        **{"output_tensor" if op == "topk" else "out": outputs},
    )
    for reference, written in zip(expected, outputs):
        assert_equal(ttnn.to_torch(reference), ttnn.to_torch(written))


def test_rebuild_runs_on_the_callers_sub_core_grids(device):
    logical, padded_shape = SHAPES["both_partial"]
    grid = device.compute_with_storage_grid_size()
    if grid.x < 4 or grid.y < 4:
        pytest.skip("needs a core range away from core (0, 0)")
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(3, 3))})
    for op in (
        lambda t: ttnn.sum(t, dim=-1, sub_core_grids=cores),
        lambda t: ttnn.std(t, dim=-1, sub_core_grids=cores),
        lambda t: ttnn.argmax(t, dim=0, sub_core_grids=cores),
    ):
        _check(device, op, logical, padded_shape)

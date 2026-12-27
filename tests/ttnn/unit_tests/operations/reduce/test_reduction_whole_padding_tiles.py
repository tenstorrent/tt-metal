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


def _padded_output(device, logical, padded_shape, dtype):
    """A zeroed output whose padded shape has whole tiles past `logical`."""
    host = torch.zeros(padded_shape, dtype=torch.float32 if dtype in (ttnn.bfloat16, ttnn.float32) else torch.int32)
    output = ttnn.reshape(_plain(device, host, dtype), ttnn.Shape(logical), ttnn.Shape(padded_shape))
    assert list(output.shape) == logical and list(output.padded_shape) == padded_shape
    return output


@pytest.mark.parametrize("op", ["fast_reduce_nc", "prod"])
@pytest.mark.parametrize("padded_channels", [2, 3], ids=["plain_channels", "padded_channels"])
def test_nc_reduction_into_output_with_the_padded_height(device, op, padded_channels):
    """An output shaped like the input's padded H and W keeps those, but padding in N or C is still not data."""
    torch.manual_seed(0)
    x = torch.randn([2, 2, 64, 64]).bfloat16()
    output = _padded_output(device, [2, 1, 64, 64], [2, 1, 96, 64], ttnn.bfloat16)
    padded = _padded(device, x, [2, padded_channels, 96, 64])
    plain_output = _plain(device, torch.zeros([2, 1, 64, 64]), ttnn.bfloat16)
    if op == "prod":
        ttnn.prod(padded, output, dims=[1])
        ttnn.prod(_plain(device, x), plain_output, dims=[1])
    else:
        ttnn.experimental.fast_reduce_nc(padded, dims=[1], output=output)
        ttnn.experimental.fast_reduce_nc(_plain(device, x), dims=[1], output=plain_output)
    assert_equal(ttnn.to_torch(plain_output), ttnn.to_torch(output))


@pytest.mark.parametrize("input_padded_shape", [None, [2, 2, 64, 96]], ids=["plain_input", "padded_input"])
def test_fast_reduce_nc_into_output_with_more_padding_than_the_input(device, input_padded_shape):
    torch.manual_seed(0)
    x = torch.randn([2, 2, 64, 64]).bfloat16()
    tensor = _plain(device, x) if input_padded_shape is None else _padded(device, x, input_padded_shape)
    output = _padded_output(device, [2, 1, 64, 64], [2, 1, 96, 96], ttnn.bfloat16)
    ttnn.experimental.fast_reduce_nc(tensor, dims=[1], output=output)
    expected = ttnn.experimental.fast_reduce_nc(_plain(device, x), dims=[1])
    assert_equal(ttnn.to_torch(expected), ttnn.to_torch(output))


@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
def test_accumulation_into_output_with_whole_padding_tiles(device, op):
    torch.manual_seed(0)
    x = torch.randn([1, 1, 64, 96]).bfloat16()
    output = _padded_output(device, [1, 1, 64, 96], [1, 1, 64, 128], ttnn.bfloat16)
    getattr(ttnn, op)(_padded(device, x, [1, 1, 96, 96]), dim=-1, out=output)
    assert_equal(ttnn.to_torch(getattr(ttnn, op)(_plain(device, x), dim=-1)), ttnn.to_torch(output))


@pytest.mark.parametrize("op", ["fast_reduce_nc", "prod"])
@pytest.mark.parametrize("output_width", [70, 128], ids=["padding_tiles", "covers_padding"])
def test_nc_reduction_with_a_partial_last_tile(device, op, output_width):
    """The input's last data tile is partly padding and a whole padding tile follows it. The output has the padding
    tile either as padding or as data. The input must not change."""
    torch.manual_seed(0)
    x = (torch.rand([1, 2, 64, 70]) + 0.5).bfloat16()
    padded = _padded(device, x, [1, 2, 64, 128])
    output = ttnn.reshape(
        _plain(device, torch.zeros([1, 1, 64, 128]), ttnn.bfloat16),
        ttnn.Shape([1, 1, 64, output_width]),
        ttnn.Shape([1, 1, 64, 128]),
    )
    expected = _plain(device, torch.zeros([1, 1, 64, 70]), ttnn.bfloat16)
    if op == "prod":
        ttnn.prod(padded, output, dims=[1])
        ttnn.prod(_plain(device, x), expected, dims=[1])
        padding = PAD_VALUE**2
    else:
        ttnn.experimental.fast_reduce_nc(padded, dims=[1], output=output)
        ttnn.experimental.fast_reduce_nc(_plain(device, x), dims=[1], output=expected)
        padding = PAD_VALUE * 2
    result = ttnn.to_torch(output)
    assert_equal(ttnn.to_torch(expected), result[..., :70])
    assert (result[..., 70:] == padding).all()
    assert_equal(x, ttnn.to_torch(padded))


@pytest.mark.parametrize("op", ["fast_reduce_nc", "prod"])
@pytest.mark.parametrize(
    "padded_shape, output_padded_shape",
    [
        ([1, 3, 64, 128], [1, 1, 64, 128]),
        ([1, 3, 64, 96], [1, 1, 64, 96]),
        ([1, 2, 64, 128], [2, 1, 64, 128]),
        ([1, 3, 64, 128], [2, 1, 64, 128]),
    ],
    ids=["outer_and_padding_tiles", "outer_and_partial_tile", "output_outer", "both_outer"],
)
def test_nc_reduction_with_outer_padding_and_padding_as_output_data(device, op, padded_shape, output_padded_shape):
    """The output's data covers the input's padding columns, and an outer dim of the input or the output is padded too:
    the columns keep their values, the padded entries of the outer dim are left out."""
    torch.manual_seed(0)
    x = (torch.rand([1, 2, 64, 70]) + 0.5).bfloat16()
    padded = _padded(device, x, padded_shape)
    output = _padded_output(device, [1, 1] + output_padded_shape[2:], output_padded_shape, ttnn.bfloat16)
    expected = _plain(device, torch.zeros([1, 1, 64, 70]), ttnn.bfloat16)
    if op == "prod":
        ttnn.prod(padded, output, dims=[1])
        ttnn.prod(_plain(device, x), expected, dims=[1])
        padding = PAD_VALUE**2
    else:
        ttnn.experimental.fast_reduce_nc(padded, dims=[1], output=output)
        ttnn.experimental.fast_reduce_nc(_plain(device, x), dims=[1], output=expected)
        padding = PAD_VALUE * 2
    result = ttnn.to_torch(output)
    assert_equal(ttnn.to_torch(expected), result[..., :70])
    assert (result[..., 70:] == padding).all()


@pytest.mark.parametrize("op", ["sort", "topk"])
def test_rank_one_padded_outputs(device, op):
    """A rank-1 output padded to one more tile: its padding tile is filled too."""
    torch.manual_seed(0)
    x = torch.randperm(64).float().bfloat16()
    zeros = ttnn.from_torch(torch.zeros(64).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    values = ttnn.tilize_with_val_padding(zeros, ttnn.Shape([32, 96]), PAD_VALUE)
    zeros = ttnn.from_torch(
        torch.zeros(64, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    indices = ttnn.tilize_with_val_padding(zeros, ttnn.Shape([32, 96]), 7)
    assert list(values.shape) == [64] and list(values.padded_shape) == [32, 96]
    if op == "sort":
        ttnn.sort(_plain(device, x), dim=-1, descending=True, out=(values, indices))
    else:
        ttnn.topk(_plain(device, x), 64, dim=-1, output_tensor=(values, indices))
    expected = torch.sort(x.float(), descending=True)
    assert_equal(expected.values.bfloat16(), ttnn.to_torch(values))
    assert_equal(expected.indices.int(), ttnn.to_torch(indices).int())
    for output in (values, indices):
        assert (ttnn.from_device(output).to_torch_with_padded_shape()[..., 64:] == 0).all()


@pytest.mark.parametrize("op", ["fast_reduce_nc", "topk"])
def test_padded_output_rejects_sub_core_grids(device, op, expect_error):
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    values = _padded_output(device, [1, 1, 64, 64], [1, 1, 64, 96], ttnn.bfloat16)
    with expect_error(RuntimeError, "sub_core_grids is not supported with an output"):
        if op == "topk":
            indices = _plain(device, torch.zeros([1, 1, 64, 64], dtype=torch.int32), ttnn.uint16)
            x = _plain(device, torch.randn([1, 1, 64, 128]).bfloat16())
            ttnn.topk(x, 64, dim=-1, output_tensor=(values, indices), sub_core_grids=cores)
        else:
            x = _plain(device, torch.randn([1, 2, 64, 64]).bfloat16())
            ttnn.experimental.fast_reduce_nc(x, dims=[1], output=values, sub_core_grids=cores)


def test_topk_rejects_a_signal_before_the_copy_into_padded_indices(device, expect_error):
    x = _plain(device, torch.randn([1, 1, 32, 64]).bfloat16())
    outputs = (
        _plain(device, torch.zeros([1, 1, 32, 32]), ttnn.bfloat16),
        _padded_output(device, [1, 1, 32, 32], [1, 1, 32, 64], ttnn.uint16),
    )
    with expect_error(RuntimeError, "indices would be copied into it after the signal"):
        ttnn.topk(x, 32, dim=-1, output_tensor=outputs, prefetcher_signal_id=0)


def test_topk_rejects_narrow_padded_indices_output(device, expect_error):
    """32-bit index labels must not be narrowed into a UINT16 output, with whole padding tiles as without."""
    x = _plain(device, torch.randn([1, 1, 64, 96]).bfloat16())
    labels = _plain(
        device, (torch.arange(96, dtype=torch.int32) + 70000).expand(1, 1, 64, 96).contiguous(), ttnn.uint32
    )
    outputs = tuple(_padded_output(device, [1, 1, 64, 32], [1, 1, 64, 64], t) for t in (ttnn.bfloat16, ttnn.uint16))
    with expect_error(RuntimeError, "indices tensor"):
        ttnn.topk(x, 32, dim=-1, indices_tensor=labels, output_tensor=outputs)


@pytest.mark.parametrize("padded_index", [0, 1], ids=["padded_values", "padded_indices"])
def test_sort_into_outputs_of_different_layouts(device, padded_index):
    torch.manual_seed(0)
    x = torch.randn([1, 1, 64, 96]).bfloat16()
    outputs = []
    for i, dtype in enumerate((ttnn.bfloat16, ttnn.uint16)):
        if i == padded_index:
            outputs.append(_padded_output(device, [1, 1, 64, 96], [1, 1, 64, 128], dtype))
        else:
            host = torch.zeros([1, 1, 64, 96], dtype=torch.float32 if i == 0 else torch.int32)
            outputs.append(ttnn.from_torch(host, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device))
    layouts = [t.layout for t in outputs]
    ttnn.sort(_plain(device, x), dim=-1, out=tuple(outputs))
    assert [t.layout for t in outputs] == layouts
    for expected, actual in zip(ttnn.sort(_plain(device, x), dim=-1), outputs):
        assert_equal(ttnn.to_torch(expected), ttnn.to_torch(actual))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bfloat16", "float32"])
@pytest.mark.parametrize("logical", [[64, 96], [1, 1, 64, 96], [1, 1, 2, 64, 96]], ids=["rank2", "rank4", "rank5"])
def test_sort_into_padded_outputs_keeps_every_bit(device, dtype, logical):
    """The copy into an output with whole padding tiles must not change a value: signed zeros included."""
    torch.manual_seed(0)
    x = torch.randn(logical)
    x = torch.where(x.abs() < 0.3, torch.copysign(torch.zeros_like(x), x), x)
    x = x.bfloat16() if dtype == ttnn.bfloat16 else x
    padded_shape = logical[:-2] + [96, 128]
    plain = tuple(
        _plain(device, torch.zeros(logical, dtype=h), t)
        for h, t in ((torch.float32, dtype), (torch.int32, ttnn.uint32))
    )
    padded = tuple(_padded_output(device, logical, padded_shape, t) for t in (dtype, ttnn.uint32))
    for outputs in (plain, padded):
        ttnn.sort(_plain(device, x, dtype), dim=-1, out=outputs)
    for expected, actual in zip(plain, padded):
        expected, actual = ttnn.to_torch(expected), ttnn.to_torch(actual)
        assert_equal(expected, actual)
        if expected.is_floating_point():
            # The bfloat16 sort itself returns +0.0 for -0.0, so only float32 has a negative zero to keep.
            assert dtype == ttnn.bfloat16 or torch.signbit(expected[expected == 0]).any()
            assert torch.equal(torch.signbit(expected), torch.signbit(actual))

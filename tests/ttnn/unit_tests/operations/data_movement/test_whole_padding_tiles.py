# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ops on TILE tensors whose padded shape has whole tiles past the tile-rounded logical shape
(https://github.com/tenstorrent/tt-metal/issues/65486). tilize_with_val_padding makes one when
asked for a larger padded shape. Each op must give bit-identical results to the same op on a
tensor made from the same logical values with the default padding. The eltwise ops are covered in
tests/ttnn/unit_tests/operations/eltwise/test_eltwise_whole_padding_tiles.py.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal
from tt_py_test_utils_common.utility_functions import is_quasar

pytestmark = pytest.mark.use_module_device

# (logical shape, padded shape): extra tile columns, extra tile rows, both with a partial last
# tile, padding in every tile dim of a rank-4 batch, rank 3, padding in an outer dim, and rank 5.
_SHAPES = [
    ([1, 1, 64, 96], [1, 1, 64, 128]),
    ([1, 1, 64, 96], [1, 1, 128, 96]),
    ([1, 1, 50, 70], [1, 1, 96, 128]),
    ([2, 3, 64, 64], [2, 3, 96, 96]),
    ([3, 40, 72], [3, 64, 128]),
    ([1, 2, 64, 64], [2, 2, 64, 64]),
    ([2, 2, 1, 64, 96], [2, 2, 1, 64, 128]),
]

_PAD_VALUE = 7.0


def _copy_into(t):
    # Same padded shape as t, different values, so only a copy that writes every page matches.
    output = ttnn.neg(t)
    ttnn.copy(t, output)
    return output


_OPS = {
    "to_l1": lambda t: ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG),
    "to_l1_and_back": lambda t: ttnn.to_memory_config(
        ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG), ttnn.DRAM_MEMORY_CONFIG
    ),
    "copy": _copy_into,
    "reshape_same": lambda t: ttnn.reshape(t, t.shape),
    "reshape_flatten": lambda t: ttnn.reshape(t, [1, 1, -1, list(t.shape)[-1]]),
    "reshape_split_last": lambda t: ttnn.reshape(t, list(t.shape)[:-1] + [2, list(t.shape)[-1] // 2]),
}


@pytest.mark.parametrize("op", list(_OPS))
@pytest.mark.parametrize("logical_shape, padded_shape", _SHAPES, ids=[str(p) for _, p in _SHAPES])
def test_whole_padding_tiles(device, op, logical_shape, padded_shape):
    torch.manual_seed(0)
    torch_input = torch.randn(logical_shape).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE)
    assert list(padded.padded_shape) == padded_shape
    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)

    expected = ttnn.to_torch(_OPS[op](plain))
    result = ttnn.to_torch(_OPS[op](padded))
    assert_equal(expected, result)


@pytest.mark.skipif(
    is_quasar(), reason="Quasar gather takes only the last dim, and no unsigned index with partial tiles"
)
@pytest.mark.parametrize("dim", [-1, -2, -3])
@pytest.mark.parametrize("dtype, index_dtype", [(ttnn.bfloat16, ttnn.uint16), (ttnn.float32, ttnn.uint32)], ids=str)
@pytest.mark.parametrize("padded", ["input", "index", "both", "output", "all"])
def test_gather(device, padded, dtype, index_dtype, dim):
    def tile(t, dt, padded_shape=None):
        if padded_shape is None:
            return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
        row_major = ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        return ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE)

    for logical_shape, padded_shape in _SHAPES:
        torch.manual_seed(0)
        x = torch.randn(logical_shape)
        x = x.bfloat16() if dtype == ttnn.bfloat16 else x
        index = torch.randint(0, logical_shape[dim], logical_shape, dtype=torch.int32)
        tt_x = tile(x, dtype, padded_shape if padded in ("input", "both", "all") else None)
        tt_index = tile(index, index_dtype, padded_shape if padded in ("index", "both", "all") else None)
        output = None
        if padded in ("output", "all"):
            output = tile(torch.zeros_like(x), dtype, padded_shape)
        result = ttnn.gather(tt_x, dim, index=tt_index, out=output)
        expected = torch.gather(x, dim, index.long())
        assert_equal(expected, ttnn.to_torch(result))
        if output is not None:
            assert_equal(expected, ttnn.to_torch(output))
            assert list(output.padded_shape) == padded_shape


@pytest.mark.skipif(
    is_quasar(), reason="Quasar gather takes only the last dim, and no unsigned index with partial tiles"
)
def test_gather_rank_one_padded_output(device):
    torch.manual_seed(0)
    x = torch.randint(0, 1000, [96], dtype=torch.int32)
    index = torch.randint(0, 96, [96], dtype=torch.int32)
    tt_x = ttnn.from_torch(x, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_index = ttnn.from_torch(index, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device)
    zeros = ttnn.from_torch(torch.zeros_like(x), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output = ttnn.tilize_with_val_padding(zeros, ttnn.Shape([32, 128]), 7)
    assert list(output.shape) == [96] and list(output.padded_shape) == [32, 128]
    ttnn.gather(tt_x, 0, index=tt_index, out=output)
    assert_equal(torch.gather(x, 0, index.long()), ttnn.to_torch(output).int())
    # The padding tile is written as well.
    assert (ttnn.from_device(output).to_torch_with_padded_shape()[..., 96:] == 0).all()


@pytest.mark.skipif(
    is_quasar(), reason="Quasar gather takes only the last dim, and no unsigned index with partial tiles"
)
def test_gather_sub_core_grids(device, expect_error):
    """Padded operands are rebuilt on the given cores; a padded output needs a copy on the whole grid, so it is
    rejected."""
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(2, 2))})
    torch.manual_seed(0)
    x = torch.randn([1, 1, 64, 96]).bfloat16()
    index = torch.randint(0, 96, [1, 1, 64, 96], dtype=torch.int32)

    def padded(t, dtype):
        row_major = ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        return ttnn.tilize_with_val_padding(row_major, ttnn.Shape([1, 1, 64, 128]), _PAD_VALUE)

    tt_x, tt_index = padded(x, ttnn.bfloat16), padded(index, ttnn.uint16)
    result = ttnn.gather(tt_x, -1, index=tt_index, sub_core_grids=cores)
    assert_equal(torch.gather(x, -1, index.long()), ttnn.to_torch(result))
    with expect_error(RuntimeError, "sub_core_grids is not supported with an output that has whole padding tiles"):
        ttnn.gather(tt_x, -1, index=tt_index, out=padded(torch.zeros_like(x), ttnn.bfloat16), sub_core_grids=cores)


# Padding tiles that all come after the data tiles in page order: extra tile rows of a single batch, extra entries in
# the outermost dim, a single data tile padded in both tile dims, and extra tile rows below a single tile row.
_TRAILING_SHAPES = [
    ([1, 1, 64, 96], [1, 1, 128, 96]),
    ([1, 2, 64, 64], [2, 2, 64, 64]),
    ([1, 1, 32, 32], [1, 1, 64, 64]),
    ([1, 1, 32, 96], [1, 1, 64, 96]),
]


@pytest.mark.parametrize(
    "op",
    [
        lambda t: ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG),
        lambda t: ttnn.typecast(t, ttnn.float32),
    ],
    ids=["to_l1", "typecast"],
)
@pytest.mark.parametrize("logical_shape, padded_shape", _TRAILING_SHAPES, ids=[str(p) for _, p in _TRAILING_SHAPES])
def test_trailing_padding_tiles_copy_to_default_padding(device, op, logical_shape, padded_shape):
    """When every whole padding tile comes after the data tiles, an interleaved copy gives the output the default
    padded shape, as before, so consumers that don't handle whole padding tiles yet, such as matmul, still work."""
    torch.manual_seed(0)
    torch_input = torch.randn(logical_shape).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE)
    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)

    copied = op(padded)
    assert list(copied.padded_shape) == list(plain.padded_shape)
    weight = ttnn.from_torch(
        torch.randn([logical_shape[-1], 64]).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device, dtype=copied.dtype
    )
    assert_equal(ttnn.to_torch(ttnn.matmul(op(plain), weight)), ttnn.to_torch(ttnn.matmul(copied, weight)))


def test_copy_rejects_output_with_other_padded_shape(device, expect_error):
    """Interleaved tiles are copied in order, so a preallocated output has to share the input's padded shape."""
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape([1, 1, 64, 128]), _PAD_VALUE)
    plain = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "must equal the input tensor's padded shape"):
        ttnn.copy(padded, plain)


def test_typecast_rejects_output_with_other_padded_shape(device, expect_error):
    """Interleaved TILE typecast copies tiles in order, so a preallocated output needs the input's padded shape."""
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape([1, 1, 64, 128]), _PAD_VALUE)
    plain = ttnn.from_torch(torch_input.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "an interleaved preallocated TILE output needs the input's padded shape"):
        ttnn.typecast(padded, ttnn.float32, output_tensor=plain)


@pytest.mark.parametrize("preallocated", [False, True], ids=["default_output", "preallocated_output"])
def test_typecast_row_major_padded_input_keeps_unpadded_output(device, preallocated):
    """Row-major typecast maps logical rows to padded pages on both sides, so an untilize result with padded H goes
    into an output with the logical shape."""
    torch.manual_seed(0)
    torch_input = torch.randn([2, 1, 16, 32]).bfloat16()
    height_sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
            [32, 32],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    tile = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=height_sharded)
    row_major = ttnn.untilize(tile, memory_config=ttnn.DRAM_MEMORY_CONFIG, use_multicore=True)
    assert list(row_major.padded_shape) == [2, 1, 32, 32]

    output = None
    if preallocated:
        output = ttnn.allocate_tensor_on_device(
            ttnn.Shape([2, 1, 16, 32]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
    result = ttnn.typecast(row_major, ttnn.float32, output_tensor=output)
    assert list(result.padded_shape) == [2, 1, 16, 32]
    assert_equal(torch_input.float(), ttnn.to_torch(result))


def test_typecast_into_output_with_same_padded_shape(device):
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape([1, 1, 64, 128]), _PAD_VALUE)
    # A first typecast gives a float32 tensor with the input's padded shape; write into it again.
    output = ttnn.typecast(ttnn.neg(padded), ttnn.float32)
    assert list(output.padded_shape) == [1, 1, 64, 128]
    result = ttnn.typecast(padded, ttnn.float32, output_tensor=output)
    assert_equal(torch_input.float(), ttnn.to_torch(result))


def test_tilize_with_val_padding_padded_middle_dim_keeps_pad_value(device):
    """A padded middle dim makes the rank-5 tilize rebuild through a reshape; the partial-tile padding it keeps still
    holds the requested pad value."""
    torch.manual_seed(0)
    logical_shape = [2, 2, 3, 50, 70]
    torch_input = torch.randn(logical_shape).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    result = ttnn.tilize_with_val_padding(row_major, ttnn.Shape([2, 3, 4, 64, 96]), _PAD_VALUE)
    assert list(result.shape) == logical_shape
    assert_equal(torch_input, ttnn.to_torch(result))
    readback = ttnn.from_device(result).to_torch_with_padded_shape()
    padding = torch.ones(readback.shape, dtype=torch.bool)
    padding[tuple(slice(0, d) for d in logical_shape)] = False
    assert padding.any() and (readback[padding] == _PAD_VALUE).all()


@pytest.mark.parametrize(
    "logical_shape, padded_shape",
    [
        ([2, 2, 1, 64, 96], [2, 3, 1, 64, 96]),
        ([2, 2, 3, 64, 96], [2, 3, 4, 64, 96]),
    ],
)
def test_tilize_with_val_padding_padded_middle_dim(device, logical_shape, padded_shape):
    """A padded dim between 0 and rank-4 is folded with dim 0 into the 4D tilize, so the result is read back in
    logical order and gets the default padded shape instead of the requested one."""
    torch.manual_seed(0)
    torch_input = torch.randn(logical_shape).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    result = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE)
    assert list(result.shape) == logical_shape
    assert list(result.padded_shape) == logical_shape[:-2] + [-(-d // 32) * 32 for d in logical_shape[-2:]]
    assert_equal(torch_input, ttnn.to_torch(result))


@pytest.mark.parametrize(
    "logical_shape, padded_shape",
    [
        ([2, 2, 3, 64, 96], [2, 2, 4, 64, 128]),
        ([2, 2, 3, 64, 96], [3, 2, 4, 64, 96]),
    ],
)
def test_tilize_with_val_padding_padded_rank_minus_3_dim(device, logical_shape, padded_shape):
    """Dim rank-3 stays dim 1 of the 4D tilize, padding included, so the requested padded shape is kept: logical batch
    [0, 1, 0] starts after the padding batch of [0, 0], and the padding holds the pad value. A device op reads the
    logical values back in order. (The host's to_torch does not yet handle a padded dim before the last two.)"""
    torch.manual_seed(0)
    torch_input = torch.randn(logical_shape).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    result = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE)
    assert list(result.shape) == logical_shape
    assert list(result.padded_shape) == padded_shape
    expected = torch.full(padded_shape, _PAD_VALUE).bfloat16()
    expected[tuple(slice(0, d) for d in logical_shape)] = torch_input
    assert_equal(expected, ttnn.from_device(result).to_torch_with_padded_shape())
    assert_equal(torch_input, ttnn.to_torch(ttnn.add(result, 0.0)))


def _whole_padding_tiles(device, torch_input, padded_shape, dtype=ttnn.bfloat16):
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE, dtype=dtype)
    assert list(padded.padded_shape) == padded_shape
    return padded


def test_reshape_block_float4(device):
    """bfloat4_b cannot be row major, so rebuilding its tile grid goes through bfloat16."""
    if is_quasar():
        pytest.skip("Quasar's tilize takes no BFLOAT4_B output")
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    padded = _whole_padding_tiles(device, torch_input, [1, 1, 64, 128], ttnn.bfloat4_b)

    result = ttnn.reshape(padded, [1, 1, 32, 192])
    assert result.dtype == ttnn.bfloat4_b
    # Device and host quantize to bfloat4_b differently, so the reference is the tensor's own values.
    assert_equal(ttnn.to_torch(padded).reshape([1, 1, 32, 192]), ttnn.to_torch(result))


def test_reshape_keeps_requested_padding(device):
    """An explicit output padded shape that keeps the padding tiles stays a view of the same pages."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 2, 64, 96]).bfloat16()
    padded = _whole_padding_tiles(device, torch_input, [1, 2, 64, 128])

    result = ttnn.reshape(padded, ttnn.Shape([2, 1, 64, 96]), ttnn.Shape([2, 1, 64, 128]))
    assert list(result.padded_shape) == [2, 1, 64, 128]
    assert_equal(torch_input.reshape([2, 1, 64, 96]), ttnn.to_torch(result))


@pytest.mark.parametrize("logical_shape, new_shape", [([], [1]), ([], [1, 1]), ([2], [1, 2]), ([1, 2], [2])], ids=str)
def test_reshape_rank_0_and_1(device, logical_shape, new_shape):
    """TILE lays out ranks 0 and 1 as one 32x32 tile, which is their default padding, not whole padding tiles."""
    torch_input = torch.randn(logical_shape).bfloat16()
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)

    result = ttnn.reshape(tt_input, new_shape)
    assert list(result.shape) == new_shape
    assert_equal(torch_input.reshape(new_shape), ttnn.to_torch(result))


_RESHAPES = {
    "reshape_same": lambda t: ttnn.reshape(t, t.shape),
    "reshape_flatten": lambda t: ttnn.reshape(t, [1, 1, -1, list(t.shape)[-1]]),
    "reshape_split_last": lambda t: ttnn.reshape(t, list(t.shape)[:-1] + [2, list(t.shape)[-1] // 2]),
}


@pytest.mark.parametrize("op", list(_RESHAPES))
@pytest.mark.parametrize(
    "dtype, input_dtype",
    [
        (ttnn.bfloat8_b, ttnn.bfloat16),
        (ttnn.float32, ttnn.float32),
        (ttnn.int32, ttnn.int32),
        (ttnn.uint32, ttnn.uint32),
        (ttnn.uint16, ttnn.uint16),
    ],
    ids=["bfloat8_b", "float32", "int32", "uint32", "uint16"],
)
def test_reshape_whole_padding_tiles_dtypes(device, op, dtype, input_dtype):
    """The rebuild runs untilize_with_unpadding and tilize_with_val_padding in the tensor's own dtype."""
    if is_quasar() and dtype in (ttnn.bfloat8_b, ttnn.uint32):
        pytest.skip("Quasar's tilize takes no BFLOAT8_B or UINT32 format")
    torch.manual_seed(0)
    if dtype in (ttnn.int32, ttnn.uint32, ttnn.uint16):
        torch_input = torch.randint(0, 1000, [1, 1, 64, 96], dtype=torch.int32)
        pad_value = 7
    else:
        torch_input = torch.randn([1, 1, 64, 96])
        pad_value = _PAD_VALUE
    row_major = ttnn.from_torch(torch_input, dtype=input_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape([1, 1, 64, 128]), pad_value, dtype=dtype)
    assert list(padded.padded_shape) == [1, 1, 64, 128]

    result = _RESHAPES[op](padded)
    assert result.dtype == dtype
    # The reference is the tensor's own values, so bfloat8_b's device quantization drops out.
    expected = ttnn.to_torch(padded).reshape(list(result.shape))
    assert_equal(expected, ttnn.to_torch(result))


@pytest.mark.parametrize(
    "strategy, shard_shape, core_grid",
    [
        (ttnn.ShardStrategy.HEIGHT, (32, 96), (2, 1)),
        (ttnn.ShardStrategy.WIDTH, (64, 32), (3, 1)),
        (ttnn.ShardStrategy.BLOCK, (32, 32), (3, 2)),
    ],
    ids=["height", "width", "block"],
)
@pytest.mark.parametrize("op", ["copy", "to_memory_config", "interleaved_to_sharded"])
def test_whole_padding_tiles_to_sharded(device, op, strategy, shard_shape, core_grid):
    """A sharded output lays tiles out on the default tile grid, so the input is rebuilt on it first."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    padded = _whole_padding_tiles(device, torch_input, [1, 1, 64, 128])
    memory_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(x=core_grid[0], y=core_grid[1]),
        strategy=strategy,
        use_height_and_width_as_shard_shape=True,
    )

    if op == "copy":
        result = ttnn.from_torch(
            torch.zeros([1, 1, 64, 96]).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
        )
        ttnn.copy(padded, result)
    elif op == "to_memory_config":
        result = ttnn.to_memory_config(padded, memory_config)
    else:
        result = ttnn.interleaved_to_sharded(padded, memory_config)
    assert result.memory_config() == memory_config
    assert_equal(torch_input, ttnn.to_torch(result))


@pytest.mark.parametrize("op", list(_RESHAPES))
def test_reshape_whole_padding_tiles_uint8(device, op):
    """tilize_with_val_padding takes no uint8, so the rebuild widens to int32 and narrows back."""
    torch_input = (torch.arange(64 * 96, dtype=torch.int32) % 256).reshape([1, 1, 64, 96])
    row_major = ttnn.from_torch(torch_input, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.typecast(ttnn.tilize_with_val_padding(row_major, ttnn.Shape([1, 1, 64, 128]), 7), ttnn.uint8)
    assert padded.dtype == ttnn.uint8 and list(padded.padded_shape) == [1, 1, 64, 128]

    result = _RESHAPES[op](padded)
    assert result.dtype == ttnn.uint8
    assert_equal(torch_input.reshape(list(result.shape)), ttnn.to_torch(result).to(torch.int32))


def test_interleaved_to_sharded_grid_sized_after_normalizing(device):
    """The CoreCoord overload sizes its grid for the normalized tensor: [64, 96] in [64, 32] width shards needs 3 cores,
    though the input's padded width of 128 would need 4."""
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 96]).bfloat16()
    padded = _whole_padding_tiles(device, torch_input, [1, 1, 64, 128])
    result = ttnn.interleaved_to_sharded(
        padded, ttnn.CoreCoord(3, 1), [64, 32], ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.ShardOrientation.ROW_MAJOR
    )
    assert_equal(torch_input, ttnn.to_torch(result))


@pytest.mark.parametrize(
    "logical_shape, padded_shape, shard_shape",
    [
        ([1, 1, 3, 100, 158], [1, 1, 3, 128, 160], [2, 96, 96]),
        ([2, 2, 3, 64, 96], [2, 2, 3, 64, 96], [1, 64, 64]),
    ],
)
def test_tilize_with_val_padding_rank_5_to_nd_sharded(device, logical_shape, padded_shape, shard_shape):
    """A rank-5 tilize into ND-sharded memory gets its rank back through a reshape, which redistributes the shards."""
    torch.manual_seed(0)
    torch_input = torch.randn(logical_shape).bfloat16()
    row_major = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))])
    memory_config = ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.L1,
        nd_shard_spec=ttnn.NdShardSpec(ttnn.Shape(shard_shape), grid, ttnn.ShardOrientation.ROW_MAJOR),
    )
    result = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), 0.0, memory_config=memory_config)
    assert list(result.shape) == logical_shape
    assert_equal(torch_input, ttnn.to_torch(result))


@pytest.mark.parametrize(
    "logical_shape, padded_shape",
    [
        ([1, 1, 64, 96], [1, 1, 64, 128]),
        ([1, 1, 50, 70], [1, 1, 96, 128]),
        ([3, 40, 72], [3, 64, 128]),
        ([2, 2, 1, 64, 96], [2, 2, 1, 64, 128]),
    ],
)
@pytest.mark.parametrize("pad_value", [None, -2.5])
def test_reshape_rebuild_keeps_bfloat16_bits(device, logical_shape, padded_shape, pad_value):
    """Rebuilding a bfloat16 tensor on the default tile grid keeps every bit, NaNs included (packing bfloat16 would turn
    them into infinities, #31406), and pads with the requested value."""
    torch.manual_seed(0)
    full = (torch.randn(padded_shape) * 100).bfloat16()
    logical = tuple(slice(0, d) for d in logical_shape)
    values = full[logical].clone()
    bits = values.view(torch.int16).view(-1)
    bits[5], bits[6], bits[7], bits[-3] = 0x7FC0, -0x0040, 0x7F81, 0x7F80
    full[logical] = values
    viewed = ttnn.reshape(
        ttnn.from_torch(full, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.Shape(logical_shape),
        ttnn.Shape(padded_shape),
    )
    assert list(viewed.padded_shape) == padded_shape
    kwargs = {} if pad_value is None else {"pad_value": pad_value}
    rebuilt = ttnn.reshape(viewed, viewed.shape, **kwargs)
    assert list(rebuilt.padded_shape) != padded_shape
    result = ttnn.to_torch(rebuilt).contiguous()
    assert torch.equal(result.view(torch.int16), values.contiguous().view(torch.int16))
    padded_readback = ttnn.from_device(rebuilt).to_torch_with_padded_shape()
    if pad_value is not None:
        padding = torch.ones(list(rebuilt.padded_shape), dtype=torch.bool)
        padding[logical] = False
        assert (padded_readback[padding] == torch.tensor(pad_value).bfloat16()).all()


def test_reshape_small_tile_view_to_its_own_shape(device):
    """A tensor of 16x32 tiles viewed with a smaller logical shape reshapes to that shape as a view: the rebuild only
    takes 32x32 tiles."""
    torch.manual_seed(0)
    torch_input = torch.randn([32, 32]).bfloat16()
    full = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((16, 32)))
    viewed = ttnn.reshape(full, ttnn.Shape([16, 32]), ttnn.Shape([32, 32]))
    assert list(viewed.padded_shape) == [32, 32]
    result = ttnn.reshape(viewed, viewed.shape)
    assert list(result.shape) == [16, 32]
    assert_equal(torch_input[:16], ttnn.to_torch(result))


def test_small_tile_view_to_sharded_does_not_recurse(device, expect_error):
    """A small-tile tensor isn't normalized (the rebuild takes 32x32 tiles only), so converting a padded view of one to
    sharded memory reaches the copy's own validation instead of retrying the normalization forever."""
    torch_input = torch.randn([32, 32]).bfloat16()
    full = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((16, 32)))
    viewed = ttnn.reshape(full, ttnn.Shape([16, 32]), ttnn.Shape([32, 32]))
    memory_config = ttnn.create_sharded_memory_config(
        (32, 32),
        core_grid=ttnn.CoreGrid(x=1, y=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    with expect_error(RuntimeError, "same tile shape"):
        ttnn.to_memory_config(viewed, memory_config)


@pytest.mark.parametrize(
    "input_config, output_config",
    [(ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG), (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)],
    ids=["dram_to_l1", "l1_to_dram"],
)
def test_reshape_regrouping_leading_dims_to_another_memory(device, input_config, output_config):
    """Regrouping only the leading dims is a view in the input's memory. An output elsewhere needs a copy, which reads
    the input's tiles on the default tile grid, so the whole padding tiles have to go first."""
    torch.manual_seed(0)
    x = torch.randn([1, 2, 64, 96]).bfloat16()
    row_major = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_config)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape([1, 2, 64, 128]), 7.0, memory_config=input_config)
    result = ttnn.reshape(padded, ttnn.Shape([2, 1, 64, 96]), memory_config=output_config)
    assert result.memory_config().buffer_type == output_config.buffer_type
    assert torch.equal(ttnn.to_torch(result), x.reshape(2, 1, 64, 96))

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The Quasar data-movement copies (ttnn.experimental.quasar.*) on MX (OCP microscaling) tensors.

An MX tile (32-element blocks with a shared scale) can only be moved whole. The copies that move whole tiles (move,
reallocate, interleaved_to_sharded, sharded_to_interleaved, reshard, the N<->C transpose, whole-tile slice and
slice_write, zero whole-tile pad, reshape views) keep the MX bytes, so their results are compared exactly. Everything
else runs in bfloat16 and is packed back to MX (transpose over H / W, strided and sub-tile slices, pads with a fill
value or sub-tile padding, reshapes that change the tile structure), or returns bfloat16 where the output is row-major
(to_layout, padded_slice, fold).
"""

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.mx_test_utils import (
    check,
    mx_round_trip,
    pcc_floor,
    skip_unless_quasar,
    to_device,
)

DTYPES = [ttnn.mxfp8_e4m3, ttnn.mxint8, ttnn.mxfp4]
DTYPES_2 = [ttnn.mxfp8_e4m3, ttnn.mxint8]

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


def _check_exact(expected, actual):
    """A whole-tile copy keeps the MX bytes, so the dequantized values match bit for bit."""
    actual = actual.to(torch.float32)
    expected = expected.to(torch.float32)
    assert actual.shape == expected.shape, f"shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    assert torch.equal(expected, actual), "a whole-tile copy changed the MX values"


def _l1_sharded(shard_shape, num_cores, strategy=ttnn.ShardStrategy.HEIGHT):
    """`num_cores` L1 shards of `shard_shape`, one per core of a single row of the grid."""
    return ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=num_cores),
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _dram_banks(device):
    g = device.dram_grid_size()
    return g.x * g.y


def _dram_width(device, shard_shape):
    """Width shards over every DRAM bank. The shard grid of a DRAM tensor is in DRAM-bank coordinates."""
    g = device.dram_grid_size()
    banks = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
    spec = ttnn.ShardSpec(banks, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


# ---------------------------------------------------------------------------------------------------------------------
# move / reallocate: raw page copies.
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_move_mx_dram_to_l1(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 2, 64, 96)
    out = ttnn.experimental.quasar.move(to_device(device, x, dtype), memory_config=L1)
    assert out.dtype == dtype
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


def test_move_mx_within_dram(device):
    dtype = ttnn.mxint8
    # A dummy as big as the input is freed before the move, so the output lands on the dummy and the pages are copied.
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    dummy = to_device(device, torch.zeros_like(x), dtype)
    tt_input = to_device(device, x, dtype)
    ttnn.deallocate(dummy)
    out = ttnn.experimental.quasar.move(tt_input, memory_config=DRAM)
    assert out.dtype == dtype
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


def test_move_mx_height_sharded(device):
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    cfg = _l1_sharded((32, 32), 2)
    dummy = to_device(device, torch.zeros_like(x), dtype, memory_config=cfg)
    tt_input = to_device(device, x, dtype, memory_config=cfg)
    ttnn.deallocate(dummy)
    out = ttnn.experimental.quasar.move(tt_input)
    assert out.dtype == dtype
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


def test_reallocate_mx(device):
    dtype = ttnn.mxint8
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64)
    dummy = to_device(device, torch.zeros_like(x), dtype)
    tt_input = to_device(device, x, dtype)
    ttnn.deallocate(dummy)
    out = ttnn.experimental.quasar.reallocate(tt_input)
    assert out.dtype == dtype
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


# ---------------------------------------------------------------------------------------------------------------------
# interleaved_to_sharded / sharded_to_interleaved / to_memory_config.
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_interleaved_to_sharded_mx(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    out = ttnn.experimental.quasar.interleaved_to_sharded(to_device(device, x, dtype), _l1_sharded((32, 32), 2))
    assert out.dtype == dtype
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


@pytest.mark.parametrize("dtype", DTYPES_2)
def test_sharded_to_interleaved_mx(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    tt_input = to_device(device, x, dtype, memory_config=_l1_sharded((32, 32), 2))
    out = ttnn.experimental.quasar.sharded_to_interleaved(tt_input, DRAM)
    assert out.dtype == dtype
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


def test_interleaved_to_sharded_bf16_to_mx(device):
    # A dtype change runs the datacopy compute kernel: the unpacker reads bfloat16 and the packer writes MX.
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32).to(torch.bfloat16).float()
    out = ttnn.experimental.quasar.interleaved_to_sharded(
        to_device(device, x, ttnn.bfloat16), _l1_sharded((32, 32), 2), dtype
    )
    assert out.dtype == dtype
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


def test_sharded_to_interleaved_mx_to_bf16(device):
    dtype = ttnn.mxint8
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    tt_input = to_device(device, x, dtype, memory_config=_l1_sharded((32, 32), 2))
    out = ttnn.experimental.quasar.sharded_to_interleaved(tt_input, DRAM, ttnn.bfloat16)
    assert out.dtype == ttnn.bfloat16
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), 0.9999)


def test_to_memory_config_mx_interleaved_to_sharded(device):
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    out = ttnn.experimental.quasar.to_memory_config(to_device(device, x, dtype), _l1_sharded((32, 32), 2))
    assert out.dtype == dtype
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


def test_to_memory_config_mx_dram_to_l1_interleaved(device):
    # Interleaved -> interleaved has no quasar copy op and falls back to ttnn.copy, which has to take MX tiles.
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    out = ttnn.experimental.quasar.to_memory_config(to_device(device, x, dtype), L1)
    assert out.dtype == dtype
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


# ---------------------------------------------------------------------------------------------------------------------
# reshard: whole-page copies are supported; the two paths that address padded DRAM pages at the tile size are rejected.
# ---------------------------------------------------------------------------------------------------------------------


def test_reshard_mx_height_to_height_l1(device):
    dtype = ttnn.mxint8
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    tt_input = to_device(device, x, dtype, memory_config=_l1_sharded((32, 32), 2))
    out = ttnn.experimental.quasar.reshard(tt_input, _l1_sharded((64, 32), 1))
    assert out.dtype == dtype
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


def test_reshard_mx_height_to_width_l1(device):
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64)
    tt_input = to_device(device, x, dtype, memory_config=_l1_sharded((32, 64), 2))
    out = ttnn.experimental.quasar.reshard(tt_input, _l1_sharded((64, 32), 2, ttnn.ShardStrategy.WIDTH))
    assert out.dtype == dtype
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    _check_exact(mx_round_trip(x, dtype), ttnn.to_torch(out))


def test_reshard_mx_l1_to_dram_rejected(device, expect_error):
    # L1 height shards -> DRAM width shards takes the copy-local-shards path, which derives the DRAM page of an MX tile
    # from an L1 byte offset.
    dtype = ttnn.mxfp8_e4m3
    banks = _dram_banks(device)
    x = torch.randn(1, 1, 32, 32 * banks)
    tt_input = to_device(device, x, dtype, memory_config=_l1_sharded((32, 32 * banks), 1))
    with expect_error(RuntimeError, "reshard of an MX tensor"):
        ttnn.experimental.quasar.reshard(tt_input, _dram_width(device, [32, 32]))


def test_reshard_mx_dram_input_generic_rejected(device, expect_error):
    # DRAM width shards -> L1 height shards takes the generic path, which walks the DRAM shard at the tile size.
    dtype = ttnn.mxfp8_e4m3
    banks = _dram_banks(device)
    x = torch.randn(1, 1, 64, 32 * banks)
    tt_input = to_device(device, x, dtype, memory_config=_dram_width(device, [64, 32]))
    with expect_error(RuntimeError, "reshard of an MX tensor"):
        ttnn.experimental.quasar.reshard(tt_input, _l1_sharded((32, 32 * banks), 2))


# ---------------------------------------------------------------------------------------------------------------------
# to_layout: MX -> row-major comes out as bfloat16; row-major bfloat16 -> MX tiles.
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES_2)
def test_to_layout_mx_to_row_major(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    out = ttnn.experimental.quasar.to_layout(to_device(device, x, dtype), ttnn.ROW_MAJOR_LAYOUT)
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.dtype == ttnn.bfloat16
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", DTYPES_2)
def test_to_layout_row_major_bf16_to_mx_tile(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96).to(torch.bfloat16)
    rm = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.experimental.quasar.to_layout(rm, ttnn.TILE_LAYOUT, dtype=dtype)
    assert out.layout == ttnn.TILE_LAYOUT
    assert out.dtype == dtype
    check(mx_round_trip(x.float(), dtype), ttnn.to_torch(out), pcc_floor(dtype))


# ---------------------------------------------------------------------------------------------------------------------
# transpose: N<->C moves whole tiles; the other dims run in bfloat16 and are packed back to MX.
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES_2)
def test_transpose_mx_cn(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 32, 64)
    out = ttnn.experimental.quasar.transpose(to_device(device, x, dtype), 0, 1)
    assert out.dtype == dtype
    _check_exact(mx_round_trip(x, dtype).transpose(0, 1), ttnn.to_torch(out))


@pytest.mark.parametrize(
    "dtype, dim0, dim1",
    [(ttnn.mxfp8_e4m3, 2, 3), (ttnn.mxint8, 2, 3), (ttnn.mxfp8_e4m3, 1, 2)],
    ids=["mxfp8_HW", "mxint8_HW", "mxfp8_CH"],
)
def test_transpose_mx_via_bf16(device, dtype, dim0, dim1):
    torch.manual_seed(0)
    x = torch.randn(1, 2, 64, 96)
    out = ttnn.experimental.quasar.transpose(to_device(device, x, dtype), dim0, dim1)
    assert out.dtype == dtype
    golden = mx_round_trip(mx_round_trip(x, dtype).transpose(dim0, dim1), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_transpose_mx_sharded_rejected(device, expect_error):
    dtype = ttnn.mxfp8_e4m3
    tt_input = to_device(device, torch.randn(1, 1, 64, 32), dtype, memory_config=_l1_sharded((32, 32), 2))
    with expect_error(RuntimeError, "interleaved input and output only"):
        ttnn.experimental.quasar.transpose(tt_input, 2, 3)


# ---------------------------------------------------------------------------------------------------------------------
# slice / slice_write.
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES_2)
def test_slice_mx_whole_tiles(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 2, 64, 96)
    out = ttnn.experimental.quasar.slice(to_device(device, x, dtype), [0, 0, 32, 32], [1, 2, 64, 96], [1, 1, 1, 1])
    assert out.dtype == dtype
    _check_exact(mx_round_trip(x, dtype)[:, :, 32:64, 32:96], ttnn.to_torch(out))


@pytest.mark.parametrize(
    "dtype, shape, begins, ends, step",
    [
        (ttnn.mxfp8_e4m3, (1, 1, 64, 64), [0, 0, 16, 16], [1, 1, 48, 48], [1, 1, 1, 1]),
        (ttnn.mxint8, (1, 1, 64, 64), [0, 0, 16, 16], [1, 1, 48, 48], [1, 1, 1, 1]),
        (ttnn.mxfp8_e4m3, (1, 1, 64, 128), [0, 0, 0, 0], [1, 1, 64, 128], [1, 1, 1, 2]),
    ],
    ids=["mxfp8_sub_tile_begins", "mxint8_sub_tile_begins", "mxfp8_strided"],
)
def test_slice_mx_via_bf16(device, dtype, shape, begins, ends, step):
    torch.manual_seed(0)
    x = torch.randn(shape)
    out = ttnn.experimental.quasar.slice(to_device(device, x, dtype), begins, ends, step)
    assert out.dtype == dtype
    assert out.layout == ttnn.TILE_LAYOUT
    sliced = mx_round_trip(x, dtype)[tuple(slice(b, e, s) for b, e, s in zip(begins, ends, step))]
    check(mx_round_trip(sliced, dtype), ttnn.to_torch(out), pcc_floor(dtype))


def test_slice_mx_strided_sharded_rejected(device, expect_error):
    dtype = ttnn.mxfp8_e4m3
    tt_input = to_device(device, torch.randn(1, 1, 64, 32), dtype, memory_config=_l1_sharded((32, 32), 2))
    with expect_error(RuntimeError, "interleaved input and output only"):
        ttnn.experimental.quasar.slice(tt_input, [0, 0, 0, 0], [1, 1, 64, 32], [1, 1, 2, 1])


def test_slice_write_mx_tiled_sharded_input(device):
    # The one MX-correct slice_write: a sharded TILE input copied tile by tile into a TILE output of the same dtype.
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    tt_input = to_device(device, x, dtype, memory_config=_l1_sharded((32, 32), 2))
    tt_output = to_device(device, torch.zeros(1, 1, 128, 32), dtype)
    out = ttnn.experimental.quasar.slice_write(tt_input, tt_output, [0, 0, 32, 0], [1, 1, 96, 32], [1, 1, 1, 1])
    assert out.dtype == dtype
    expected = torch.zeros(1, 1, 128, 32)
    expected[:, :, 32:96, :] = mx_round_trip(x, dtype)
    _check_exact(expected, ttnn.to_torch(out))


def test_slice_write_mx_interleaved_input_rejected(device, expect_error):
    dtype = ttnn.mxfp8_e4m3
    tt_input = to_device(device, torch.randn(1, 1, 64, 32), dtype)
    tt_output = to_device(device, torch.zeros(1, 1, 128, 32), dtype)
    with expect_error(RuntimeError, "supports only a sharded TILE input"):
        ttnn.experimental.quasar.slice_write(tt_input, tt_output, [0, 0, 32, 0], [1, 1, 96, 32], [1, 1, 1, 1])


# ---------------------------------------------------------------------------------------------------------------------
# pad: whole zero tiles natively; a fill value or sub-tile padding runs in bfloat16.
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# reshape: views keep the tiles; a reshape that changes the tile structure runs in bfloat16.
# ---------------------------------------------------------------------------------------------------------------------


def test_reshape_mx_view(device):
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    x = torch.randn(1, 2, 64, 32)
    out = ttnn.experimental.quasar.reshape(to_device(device, x, dtype), [2, 1, 64, 32])
    assert out.dtype == dtype
    _check_exact(mx_round_trip(x, dtype).reshape(2, 1, 64, 32), ttnn.to_torch(out))


@pytest.mark.parametrize("dtype", DTYPES_2)
def test_reshape_mx_via_bf16(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64)
    out = ttnn.experimental.quasar.reshape(to_device(device, x, dtype), [1, 1, 32, 128])
    assert out.dtype == dtype
    golden = mx_round_trip(mx_round_trip(x, dtype).reshape(1, 1, 32, 128), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_reshape_mx_sharded_rejected(device, expect_error):
    dtype = ttnn.mxfp8_e4m3
    tt_input = to_device(device, torch.randn(1, 1, 64, 32), dtype, memory_config=_l1_sharded((32, 32), 2))
    with expect_error(RuntimeError, "supports interleaved input and output only"):
        ttnn.experimental.quasar.reshape(tt_input, [1, 1, 32, 64])


# ---------------------------------------------------------------------------------------------------------------------
# padded_slice / fold: row-major outputs, so an MX input comes out as bfloat16.
# ---------------------------------------------------------------------------------------------------------------------


def test_padded_slice_mx_tile_input(device):
    dtype = ttnn.mxfp8_e4m3
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    out = ttnn.experimental.quasar.padded_slice(
        to_device(device, x, dtype), [0, 0, 0, 0], [1, 1, 64, 32], [1, 1, 1, 1], memory_config=_l1_sharded((32, 32), 2)
    )
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    check(mx_round_trip(x, dtype), ttnn.to_torch(out).reshape(1, 1, 64, 32), pcc_floor(dtype))

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Regular ttnn data-movement ops on MX (OCP microscaling) tensors on Quasar.

An MX tile carries one shared exponent per 32-element block, so an op can move it natively only as whole tiles:
tile-aligned slice / split / roll, view, squeeze / unsqueeze of a leading dim, stack, and the sharding ops in L1.
Anything that moves single elements (unaligned or stepped slice, unaligned roll, scatter, sort) runs in bfloat16 and
is packed back to the input's MX format, so its golden is quantized twice. tilize / untilize convert between
row-major bfloat16 and MX tiles. Paths that cannot keep an MX tile whole are rejected.

A sharded MX tensor is only supported in L1: an MX tile (32 B of exponents plus the elements) is not a multiple of
the 64 B DRAM alignment, and the sharded kernels address a shard by tile size.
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
TWO_DTYPES = [ttnn.mxfp8_e4m3, ttnn.mxint8]
SHAPE = (1, 2, 64, 96)


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


def _height_sharded(num_shards, shard_shape=(32, 32), buffer_type=ttnn.BufferType.L1):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_shards - 1, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        buffer_type,
        ttnn.ShardSpec(grid, list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR),
    )


def _requantized(x, dtype):
    """Golden for an op that ran in bfloat16 on MX values and was packed back to MX."""
    return mx_round_trip(x, dtype)


# ---------------------------------------------------------------------------------------------------------------------
# slice
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_slice_mx_tile_aligned(device, dtype):
    """Tile-aligned starts, step 1: whole tiles are copied, the MX values are unchanged."""
    torch.manual_seed(0)
    x = torch.randn(SHAPE)
    out = ttnn.slice(to_device(device, x, dtype), [0, 1, 32, 32], [1, 2, 64, 96], [1, 1, 1, 1])
    assert out.dtype == dtype
    check(mx_round_trip(x, dtype)[0:1, 1:2, 32:64, 32:96], ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_slice_mx_unaligned_start(device, dtype):
    """A start inside a tile used to come back as bfloat16; it now runs in bfloat16 and is packed back to MX."""
    torch.manual_seed(0)
    x = torch.randn(SHAPE)
    out = ttnn.slice(to_device(device, x, dtype), [0, 0, 8, 5], [1, 2, 40, 69], [1, 1, 1, 1])
    assert out.dtype == dtype
    golden = _requantized(mx_round_trip(x, dtype)[:, :, 8:40, 5:69], dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", [ttnn.mxint8])
def test_slice_mx_stepped(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(SHAPE)
    out = ttnn.slice(to_device(device, x, dtype), [0, 0, 0, 0], [1, 2, 64, 96], [1, 1, 2, 2])
    assert out.dtype == dtype
    golden = _requantized(mx_round_trip(x, dtype)[:, :, ::2, ::2], dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_slice_mx_unaligned_sharded_rejected(device, expect_error):
    x = torch.randn(1, 1, 64, 32)
    tt = to_device(device, x, ttnn.mxint8, memory_config=_height_sharded(2))
    with expect_error(RuntimeError, "interleaved input and output only"):
        ttnn.slice(tt, [0, 0, 8, 0], [1, 1, 40, 32], [1, 1, 1, 1])


# ---------------------------------------------------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_split_mx_last_dim_tile_kernel(device, dtype):
    """Equal split of a tile-aligned last dim: the split kernel copies whole tiles."""
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 128)
    outs = ttnn.split(to_device(device, x, dtype), 64, 3)
    goldens = torch.split(mx_round_trip(x, dtype), 64, dim=3)
    assert len(outs) == len(goldens)
    for out, golden in zip(outs, goldens):
        assert out.dtype == dtype
        check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_split_mx_height_slice_fallback(device):
    """A split along H goes through ttnn.slice; tile-aligned pieces stay whole-tile copies."""
    dtype = ttnn.mxint8
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64)
    outs = ttnn.split(to_device(device, x, dtype), 32, 2)
    goldens = torch.split(mx_round_trip(x, dtype), 32, dim=2)
    assert len(outs) == len(goldens)
    for out, golden in zip(outs, goldens):
        assert out.dtype == dtype
        check(golden, ttnn.to_torch(out), pcc_floor(dtype))


# ---------------------------------------------------------------------------------------------------------------------
# roll
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", TWO_DTYPES)
@pytest.mark.parametrize(
    "shift, dim",
    [(32, 3), (5, 3), (1, 1)],
    ids=["W_whole_tile", "W_unaligned_via_bf16", "C_leading_dim"],
)
def test_roll_mx(device, dtype, shift, dim):
    torch.manual_seed(0)
    x = torch.randn(SHAPE)
    out = ttnn.roll(to_device(device, x, dtype), shift, dim)
    assert out.dtype == dtype
    golden = _requantized(torch.roll(mx_round_trip(x, dtype), shift, dim), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


def test_roll_mx_unaligned_sharded_rejected(device, expect_error):
    x = torch.randn(1, 1, 64, 32)
    tt = to_device(device, x, ttnn.mxint8, memory_config=_height_sharded(2))
    with expect_error(RuntimeError, "not a whole number of tiles"):
        ttnn.roll(tt, 5, 3)


# ---------------------------------------------------------------------------------------------------------------------
# scatter / sort (bfloat16 detour, MX result)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_scatter_mx(device, dtype):
    """scatter untilizes its operands to bfloat16; the result used to stay bfloat16 and is now packed back to MX."""
    torch.manual_seed(0)
    shape = (1, 1, 32, 64)
    x = torch.randn(shape)
    src = torch.randn(shape)
    index = torch.argsort(torch.rand(shape), dim=-1)
    tt_index = ttnn.from_torch(index.to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.scatter(to_device(device, x, dtype), -1, tt_index, to_device(device, src, dtype))
    assert out.dtype == dtype
    assert out.layout == ttnn.TILE_LAYOUT
    golden = _requantized(torch.scatter(mx_round_trip(x, dtype), -1, index, mx_round_trip(src, dtype)), dtype)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


# ---------------------------------------------------------------------------------------------------------------------
# randn
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# tilize / tilize_with_val_padding / untilize / untilize_with_unpadding
# ---------------------------------------------------------------------------------------------------------------------


def test_tilize_mx_tiny_tile_rejected(device, expect_error):
    x = torch.randn(1, 1, 32, 64).to(torch.bfloat16)
    rm = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "tiny tile heights"):
        ttnn.tilize(rm, dtype=ttnn.mxint8, tile=ttnn.Tile((16, 32)))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_tilize_with_val_padding_mx(device, dtype):
    """Row-major bfloat16 with a shape that is not tile aligned: padded in bfloat16, then packed to MX."""
    torch.manual_seed(0)
    x = torch.randn(1, 1, 40, 50).to(torch.bfloat16)
    rm = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT, dtype=dtype)
    assert out.layout == ttnn.TILE_LAYOUT
    assert out.dtype == dtype
    check(mx_round_trip(x.float(), dtype), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_untilize_with_unpadding_mx(device, dtype):
    """An MX tensor with implicit tile padding: untilized to bfloat16 and unpadded."""
    torch.manual_seed(0)
    x = torch.randn(1, 1, 40, 50)
    out = ttnn.to_layout(to_device(device, x, dtype), ttnn.ROW_MAJOR_LAYOUT)
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.dtype == ttnn.bfloat16
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


def test_untilize_mx_single_core(device):
    dtype = ttnn.mxint8
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 96)
    out = ttnn.untilize(to_device(device, x, dtype), use_multicore=False)
    assert out.dtype == ttnn.bfloat16
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_untilize_mx_l1_sharded_input(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    tt = to_device(device, x, dtype, memory_config=_height_sharded(2))
    out = ttnn.untilize(tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert out.dtype == ttnn.bfloat16
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


# ---------------------------------------------------------------------------------------------------------------------
# sharding ops and to_memory_config (whole-tile copies)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_interleaved_to_sharded_mx(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    out = ttnn.interleaved_to_sharded(to_device(device, x, dtype), _height_sharded(2))
    assert out.dtype == dtype
    assert out.is_sharded()
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


def test_interleaved_to_sharded_mx_dram_rejected(device, expect_error):
    """A DRAM shard pads each MX tile to the 64 B DRAM alignment, which the tile-size addressing cannot follow."""
    x = torch.randn(1, 1, 64, 32)
    with expect_error(RuntimeError, "not a multiple of the"):
        ttnn.interleaved_to_sharded(
            to_device(device, x, ttnn.mxint8), _height_sharded(2, buffer_type=ttnn.BufferType.DRAM)
        )


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_sharded_to_interleaved_mx(device, dtype):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    tt = to_device(device, x, dtype, memory_config=_height_sharded(2))
    out = ttnn.sharded_to_interleaved(tt, ttnn.DRAM_MEMORY_CONFIG)
    assert out.dtype == dtype
    assert not out.is_sharded()
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


def test_reshard_mx_l1(device):
    """L1 height shards of one tile regrouped into L1 height shards of two tiles."""
    dtype = ttnn.mxint8
    torch.manual_seed(0)
    x = torch.randn(1, 1, 128, 32)
    tt = to_device(device, x, dtype, memory_config=_height_sharded(4))
    out = ttnn.reshard(tt, _height_sharded(2, shard_shape=(64, 32)))
    assert out.dtype == dtype
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


def test_reshard_mx_dram_rejected(device, expect_error):
    x = torch.randn(1, 1, 64, 32)
    tt = to_device(device, x, ttnn.mxint8, memory_config=_height_sharded(2))
    with expect_error(RuntimeError, "reshard of an MX tensor"):
        ttnn.reshard(tt, _height_sharded(2, buffer_type=ttnn.BufferType.DRAM))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_to_memory_config_mx_round_trip(device, dtype):
    """Interleaved DRAM -> L1 height sharded -> interleaved L1, as ttnn.transpose tells MX callers to do."""
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 32)
    sharded = ttnn.to_memory_config(to_device(device, x, dtype), _height_sharded(2))
    assert sharded.dtype == dtype
    assert sharded.is_sharded()
    back = ttnn.to_memory_config(sharded, ttnn.L1_MEMORY_CONFIG)
    assert back.dtype == dtype
    assert not back.is_sharded()
    check(mx_round_trip(x, dtype), ttnn.to_torch(back), pcc_floor(dtype))


# ---------------------------------------------------------------------------------------------------------------------
# view / squeeze / unsqueeze / stack
# ---------------------------------------------------------------------------------------------------------------------


def test_view_mx(device):
    dtype = ttnn.mxint8
    torch.manual_seed(0)
    x = torch.randn(SHAPE)
    out = ttnn.view(to_device(device, x, dtype), (2, 1, 64, 96))
    assert out.dtype == dtype
    check(mx_round_trip(x, dtype).view(2, 1, 64, 96), ttnn.to_torch(out), pcc_floor(dtype))


# Only a leading dim: squeezing or unsqueezing one of the last two dims re-cuts the tiles and goes through
# ttnn.reshape's tiled path, whose MX handling is tracked with the reshape op.
def test_unsqueeze_mx_leading_dim(device):
    dtype = ttnn.mxint8
    torch.manual_seed(0)
    x = torch.randn(2, 64, 96)
    out = ttnn.unsqueeze(to_device(device, x, dtype), 0)
    assert out.dtype == dtype
    check(mx_round_trip(x, dtype).unsqueeze(0), ttnn.to_torch(out), pcc_floor(dtype))


def test_squeeze_mx_leading_dim(device):
    dtype = ttnn.mxint8
    torch.manual_seed(0)
    x = torch.randn(SHAPE)
    out = ttnn.squeeze(to_device(device, x, dtype), 0)
    assert out.dtype == dtype
    check(mx_round_trip(x, dtype).squeeze(0), ttnn.to_torch(out), pcc_floor(dtype))


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_stack_mx_leading_dim(device, dtype):
    torch.manual_seed(0)
    a = torch.randn(1, 64, 96)
    b = torch.randn(1, 64, 96)
    out = ttnn.stack([to_device(device, a, dtype), to_device(device, b, dtype)], 0)
    assert out.dtype == dtype
    golden = torch.stack([mx_round_trip(a, dtype), mx_round_trip(b, dtype)], 0)
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))

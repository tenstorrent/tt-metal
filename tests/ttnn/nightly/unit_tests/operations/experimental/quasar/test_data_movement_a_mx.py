# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Regular ttnn data-movement ops on MX (OCP microscaling) tensors on Quasar.

An MX tile is 32-element blocks with a shared scale, so an op carries MX natively only when it moves whole tiles
(clone, copy, indexed_fill, narrow, tile-aligned concat / repeat / pad with zero tiles, view reshapes). Every op that
moves single elements or sub-tile rows (gather, repeat_interleave, a concat along a tile-padded dim, a data-moving
reshape, a pad with a fill value or sub-tile padding, fill_implicit_tile_padding) runs in bfloat16 and packs the
result back to MX, which re-quantizes it. ttnn.fold and ttnn.nonzero cannot return MX (row-major / integer outputs),
so they decode the MX input to bfloat16.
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


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


def _randn(shape, seed=0):
    torch.manual_seed(seed)
    return torch.randn(shape)


def _check_mx(out, golden, dtype):
    assert out.dtype == dtype, f"output dtype {out.dtype}, expected {dtype}"
    assert out.layout == ttnn.TILE_LAYOUT, f"output layout {out.layout}"
    check(golden, ttnn.to_torch(out), pcc_floor(dtype))


# ---------------------------------------------------------------------------------------------------------------------
# concat
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", DTYPES)
def test_concat_mx_whole_tiles(device, dtype):
    # No tile padding on the concat dim: whole MX tiles are copied, so the values are those of the inputs.
    a, b = _randn((1, 1, 32, 32), 0), _randn((1, 1, 32, 64), 1)
    out = ttnn.concat([to_device(device, a, dtype), to_device(device, b, dtype)], dim=3)
    golden = torch.cat([mx_round_trip(a, dtype), mx_round_trip(b, dtype)], dim=3)
    _check_mx(out, golden, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_concat_mx_tile_padded_dim(device, dtype):
    # Tile padding on the concat dim: concatenated in bfloat16 and packed back to MX (it used to return BFLOAT16).
    a, b = _randn((1, 1, 32, 40), 0), _randn((1, 1, 32, 24), 1)
    out = ttnn.concat([to_device(device, a, dtype), to_device(device, b, dtype)], dim=3)
    golden = mx_round_trip(torch.cat([mx_round_trip(a, dtype), mx_round_trip(b, dtype)], dim=3), dtype)
    _check_mx(out, golden, dtype)


def test_concat_mx_mixed_dtypes_rejected(device, expect_error):
    a, b = _randn((1, 1, 32, 40), 0), _randn((1, 1, 32, 24), 1)
    with expect_error(RuntimeError, "MX inputs must all have the same dtype"):
        ttnn.concat([to_device(device, a, ttnn.mxint8), to_device(device, b, ttnn.bfloat16)], dim=3)


# ---------------------------------------------------------------------------------------------------------------------
# repeat_interleave, gather, nonzero: element-wise ops, composed through bfloat16
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", TWO_DTYPES)
@pytest.mark.parametrize("dim", [1, 3], ids=["C", "W"])
def test_repeat_interleave_mx(device, dtype, dim):
    x = _randn((1, 2, 32, 32))
    out = ttnn.repeat_interleave(to_device(device, x, dtype), 2, dim=dim)
    golden = mx_round_trip(torch.repeat_interleave(mx_round_trip(x, dtype), 2, dim=dim), dtype)
    _check_mx(out, golden, dtype)


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_gather_mx(device, dtype):
    x = _randn((1, 1, 32, 64))
    torch.manual_seed(1)
    index = torch.randint(0, 64, (1, 1, 32, 64), dtype=torch.int64)
    tt_index = ttnn.from_torch(index, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.gather(to_device(device, x, dtype), -1, index=tt_index)
    golden = mx_round_trip(torch.gather(mx_round_trip(x, dtype), -1, index), dtype)
    _check_mx(out, golden, dtype)


# ---------------------------------------------------------------------------------------------------------------------
# copy / assign / clone: whole-tile copies
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_copy_mx(device, dtype):
    x = _randn((1, 2, 32, 64))
    dst = to_device(device, torch.zeros(x.shape), dtype)
    ttnn.copy(to_device(device, x, dtype), dst)
    _check_mx(dst, mx_round_trip(x, dtype), dtype)


def test_assign_mx_to_l1(device):
    dtype = ttnn.mxfp4
    x = _randn((1, 2, 32, 64))
    out = ttnn.assign(to_device(device, x, dtype), memory_config=ttnn.L1_MEMORY_CONFIG)
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    _check_mx(out, mx_round_trip(x, dtype), dtype)


def test_copy_mx_dram_to_l1_keeps_neighbours(device):
    """An MXFP8 tile is 1056 bytes: a 1088-byte page in DRAM (64-byte alignment), a 1056-byte page in L1. A copy that
    moved the DRAM-sized entry into each L1 page would run 32 bytes into the next page or the next allocation."""
    torch.manual_seed(0)
    dtype = ttnn.mxfp8_e4m3
    shape = (1, 2, 64, 64)
    below, x, above = _randn(shape, 1), _randn(shape, 2), _randn(shape, 3)
    l1_below = to_device(device, below, dtype, ttnn.L1_MEMORY_CONFIG)
    dst = to_device(device, torch.zeros(shape), dtype, ttnn.L1_MEMORY_CONFIG)
    l1_above = to_device(device, above, dtype, ttnn.L1_MEMORY_CONFIG)
    ttnn.copy(to_device(device, x, dtype), dst)
    for tensor, reference in ((dst, x), (l1_below, below), (l1_above, above)):
        assert tensor.dtype == dtype
        torch.testing.assert_close(
            ttnn.to_torch(tensor).to(torch.float32), mx_round_trip(reference, dtype), rtol=0.0, atol=0.0
        )


def test_copy_mx_dtype_change_rejected(device, expect_error):
    x = _randn((1, 1, 32, 32))
    dst = to_device(device, torch.zeros(x.shape), ttnn.bfloat16)
    with expect_error(RuntimeError, "cannot change the dtype to or from an MX dtype"):
        ttnn.copy(to_device(device, x, ttnn.mxint8), dst)


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_clone_mx(device, dtype):
    x = _randn((1, 2, 32, 64))
    out = ttnn.clone(to_device(device, x, dtype))
    _check_mx(out, mx_round_trip(x, dtype), dtype)


def test_clone_mx_to_bfloat16(device):
    dtype = ttnn.mxfp8_e4m3
    x = _randn((1, 1, 32, 64))
    out = ttnn.clone(to_device(device, x, dtype), dtype=ttnn.bfloat16)
    assert out.dtype == ttnn.bfloat16
    check(mx_round_trip(x, dtype), ttnn.to_torch(out), pcc_floor(dtype))


# ---------------------------------------------------------------------------------------------------------------------
# fill_implicit_tile_padding / pad
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_fill_implicit_tile_padding_mx(device, dtype):
    # Filled in bfloat16 and packed back: the logical values survive a zero fill and the dtype is kept.
    x = _randn((1, 1, 40, 40))
    out = ttnn.fill_implicit_tile_padding(to_device(device, x, dtype), 0.0)
    _check_mx(out, mx_round_trip(x, dtype), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pad_mx_whole_zero_tiles(device, dtype):
    # Native: whole input tiles are copied and whole zero tiles appended.
    x = _randn((1, 1, 32, 32))
    out = ttnn.pad(to_device(device, x, dtype), [(0, 0), (0, 1), (0, 32), (0, 32)], value=0.0)
    golden = torch.nn.functional.pad(mx_round_trip(x, dtype), (0, 32, 0, 32, 0, 1), value=0.0)
    _check_mx(out, golden, dtype)


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_pad_mx_sub_tile_fill_value(device, dtype):
    # Sub-tile padding with a fill value: padded in bfloat16 and packed back to MX.
    x = _randn((1, 1, 32, 40))
    out = ttnn.pad(to_device(device, x, dtype), [(0, 0), (0, 0), (0, 0), (0, 24)], value=1.0)
    golden = mx_round_trip(torch.nn.functional.pad(mx_round_trip(x, dtype), (0, 24), value=1.0), dtype)
    _check_mx(out, golden, dtype)


# ---------------------------------------------------------------------------------------------------------------------
# reshape
# ---------------------------------------------------------------------------------------------------------------------
def test_reshape_mx_view(device):
    dtype = ttnn.mxint8
    x = _randn((1, 2, 32, 64))
    out = ttnn.reshape(to_device(device, x, dtype), (2, 1, 32, 64))
    _check_mx(out, mx_round_trip(x, dtype).reshape(2, 1, 32, 64), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_reshape_mx_moves_data(device, dtype):
    # The last dim changes, so tiles are rebuilt: reshaped in bfloat16 and packed back to MX.
    x = _randn((1, 1, 32, 64))
    out = ttnn.reshape(to_device(device, x, dtype), (1, 1, 64, 32))
    golden = mx_round_trip(mx_round_trip(x, dtype).reshape(1, 1, 64, 32), dtype)
    _check_mx(out, golden, dtype)


# ---------------------------------------------------------------------------------------------------------------------
# repeat / expand
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_repeat_mx_whole_tiles(device, dtype):
    x = _randn((1, 1, 32, 64))
    out = ttnn.repeat(to_device(device, x, dtype), (1, 2, 1, 1))
    _check_mx(out, mx_round_trip(x, dtype).repeat(1, 2, 1, 1), dtype)


@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_repeat_mx_tile_padded(device, dtype):
    # H is not tile-aligned: repeated in row-major bfloat16 and tilized back to the input's MX dtype.
    x = _randn((1, 1, 16, 32))
    out = ttnn.repeat(to_device(device, x, dtype), (1, 1, 2, 1))
    golden = mx_round_trip(mx_round_trip(x, dtype).repeat(1, 1, 2, 1), dtype)
    _check_mx(out, golden, dtype)


def test_expand_mx(device):
    dtype = ttnn.mxfp8_e4m3
    x = _randn((1, 1, 32, 64))
    out = ttnn.expand(to_device(device, x, dtype), (2, 1, 32, 64))
    _check_mx(out, mx_round_trip(x, dtype).expand(2, 1, 32, 64), dtype)


# ---------------------------------------------------------------------------------------------------------------------
# fold / indexed_fill / narrow
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", TWO_DTYPES)
def test_indexed_fill_mx(device, dtype):
    a, b = _randn((2, 1, 32, 32), 0), _randn((1, 1, 32, 32), 1)
    batch_id = ttnn.from_torch(
        torch.tensor([1], dtype=torch.int64).reshape(1, 1, 1, 1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    out = ttnn.indexed_fill(batch_id, to_device(device, a, dtype), to_device(device, b, dtype))
    golden = mx_round_trip(a, dtype).clone()
    golden[1] = mx_round_trip(b, dtype)[0]
    _check_mx(out, golden, dtype)


def test_narrow_mx(device):
    # A view of the input's buffer: no program runs. The DRAM start page must be a multiple of the bank count.
    dtype = ttnn.mxint8
    num_banks = 8
    x = _randn((2 * num_banks, 1, 32, 32))
    out = ttnn.narrow(to_device(device, x, dtype), 0, num_banks, num_banks)
    _check_mx(out, mx_round_trip(x, dtype)[num_banks:], dtype)

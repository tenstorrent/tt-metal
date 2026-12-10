# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Broadcasts other than over the rows: regime broadcast_resident_operand, by operand role.

1. Operand roles and the binding order (the larger role on tensor parameter "a": the operands are accepted in either
   order).
2. The public call on a broadcast over the columns, over both, over leading dimensions, and on shapes that stress the
   walk, bfloat16 and float32, DRAM and L1: bfloat16 within one rounding of the float64 sum, float32 exact.
3. Every thread ran, at every plan, into a sentinel-filled output, for each role pair; the knobs turned.
4. float32 special values through the vector-unit broadcasts.
5. One device session: after softmax, before a tt-metal untilize.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL, TORCH_DTYPE
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import (
    ROLE_COL,
    ROLE_FULL,
    ROLE_ROW,
    ROLE_SCALAR,
    core_set_for,
    operand_role,
    stream_chunk_for,
)

PLANS = [(1, 1, 1), (1, 2, 1), (2, 2, 2), (1, 4, 1), (2, 4, 2), (4, 4, 2)]


def _put(t, device, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _inputs(device, a_shape, b_shape, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG, seed=0):
    torch.manual_seed(seed)
    ta = torch.randn(a_shape).to(TORCH_DTYPE[dtype])
    tb = torch.randn(b_shape).to(TORCH_DTYPE[dtype])
    return ta, tb, _put(ta, device, dtype, memory_config), _put(tb, device, dtype, memory_config)


def _check(got, ta, tb):
    # one rounding of the float64 sum to the operands' dtype: exact for float32, bfloat16's own rounding
    expected = (ta.double() + tb.double()).to(ta.dtype).double()
    got = got.double()
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    if ta.dtype == torch.float32:
        assert torch.equal(got, expected), (got - expected).abs().max()
    else:
        assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


def test_roles():
    out = (1, 1, 32, 64)
    assert operand_role((1, 1, 32, 64), out) == ROLE_FULL
    assert operand_role((1, 1, 1, 64), out) == ROLE_ROW
    assert operand_role((1, 1, 32, 1), out) == ROLE_COL
    assert operand_role((1, 1, 1, 1), out) == ROLE_SCALAR
    assert operand_role((32, 64), (4, 8, 32, 64)) == ROLE_FULL
    # by elements, not tiles: one row against 17 is a row, though both are one tile high
    assert operand_role((1, 50), (17, 50)) == ROLE_ROW
    # a dimension of 1 in the result is no broadcast
    assert operand_role((1, 1), (1, 1)) == ROLE_FULL
    # widest chunk at the fewest tiles on the busiest cluster
    assert stream_chunk_for(1, 1, 2, 32, 1) == 1  # [1,1,32,64]: two clusters of one tile
    assert stream_chunk_for(32, 1, 2, 32, 1) == 2  # 32 rows of two tiles: one row per cluster
    assert stream_chunk_for(1, 1, 3, 32, 4) is None


CASES = {
    # one of each kind
    "over_w": ((1, 1, 32, 64), (1, 1, 32, 1)),
    "over_w_a_smaller": ((1, 1, 32, 1), (1, 1, 32, 64)),
    "scalar": ((1, 1, 64, 128), (1, 1, 1, 1)),
    "col_and_row": ((1, 1, 32, 1), (1, 1, 1, 64)),
    "leading": ((4, 8, 32, 64), (32, 64)),
    # the walk
    "row_and_col": ((1, 1, 1, 96), (1, 1, 70, 1)),  # a the row, b the column, non-aligned
    "scalar_first": ((1, 1), (3, 70, 50)),
    "over_w_tall": ((2, 1, 300, 256), (2, 3, 300, 1)),  # leading dims broadcast both ways
    "over_w_non_aligned": ((32, 17), (32, 1)),
    "scalar_per_image": ((2, 4, 64, 96), (2, 4, 1, 1)),
    "leading_both_ways": ((2, 1, 64, 96), (1, 3, 64, 96)),
    "leading_a_smaller": ((1, 128, 512), (4, 128, 512)),
    "col_and_row_many": ((2, 4, 128, 1), (1, 4, 1, 512)),  # 16 tiles per cluster: DEST_EXPAND_THREAD_PLAN in DRAM
}


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["dram", "l1"])
@pytest.mark.parametrize("case", list(CASES))
def test_public_call(device, case, placement, dtype):
    a_shape, b_shape = CASES[case]
    mem = ttnn.DRAM_MEMORY_CONFIG if placement == "dram" else ttnn.L1_MEMORY_CONFIG
    ta, tb, a, b = _inputs(device, a_shape, b_shape, dtype, mem)
    out = add(a, b)
    assert out.memory_config().buffer_type == mem.buffer_type
    _check(ttnn.to_torch(out), ta, tb)


def _run_into_sentinel(device, ta, tb, a, b, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG, **knobs):
    shape = torch.broadcast_shapes(ta.shape, tb.shape)
    out = _put(torch.full(shape, SENTINEL).to(TORCH_DTYPE[dtype]), device, dtype, memory_config)
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), **knobs)
    return ttnn.to_torch(out)


ROLE_PAIRS = {
    "full_col": ((2, 4, 128, 512), (2, 4, 128, 1)),
    "full_scalar": ((2, 4, 128, 512), (2, 1, 1, 1)),
    "col_row": ((2, 4, 128, 1), (1, 4, 1, 512)),
    "full_full": ((2, 4, 128, 512), (4, 128, 512)),
}


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("threads", PLANS, ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize("pair", list(ROLE_PAIRS))
def test_every_thread_ran(device, pair, threads, dtype):
    ta, tb, a, b = _inputs(device, *ROLE_PAIRS[pair], dtype)
    _check(_run_into_sentinel(device, ta, tb, a, b, dtype, threads=threads), ta, tb)


@pytest.mark.parametrize(
    "knobs",
    [
        {"chunk_tiles": 16},
        {"chunk_tiles": 2, "threads": (2, 2, 2)},  # blocks break at chunk boundaries inside a range
        {"chunk_tiles": 8, "sync_tiles": 4},
        {"chunk_tiles": 16, "sync_tiles": 8, "threads": (4, 4, 2)},
        {"b_resident_slices": 1, "chunk_tiles": 4, "threads": (4, 4, 2), "ring_depth_per_neo": 4},
        {"split_readers": False, "threads": (2, 4, 2)},  # one reader kernel serving both rings
    ],
    ids=lambda k: "-".join(f"{key}={value}" for key, value in k.items()),
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("pair", list(ROLE_PAIRS))
def test_knobs_turned(device, pair, dtype, knobs):
    mem = ttnn.L1_MEMORY_CONFIG
    ta, tb, a, b = _inputs(device, *ROLE_PAIRS[pair], dtype, mem)
    _check(_run_into_sentinel(device, ta, tb, a, b, dtype, mem, **knobs), ta, tb)


@pytest.mark.parametrize("pair", ["full_col", "full_scalar", "col_row"])
def test_float32_special_values(device, pair):
    """NaN, infinities and overflow through the vector-unit broadcasts are where IEEE arithmetic puts them."""
    a_shape, b_shape = ((1, 1, 64, 64), {"full_col": (1, 1, 64, 1), "full_scalar": (1, 1, 1, 1)}.get(pair))
    if pair == "col_row":
        a_shape, b_shape = (1, 1, 64, 1), (1, 1, 1, 64)
    specials = torch.tensor([1.5, -2.0, 0.0, -0.0, float("inf"), float("-inf"), float("nan"), 3.0e38, -3.0e38])
    torch.manual_seed(1)
    ta = specials[torch.randint(0, len(specials), a_shape)]
    tb = specials[torch.randint(0, len(specials), b_shape)]
    a, b = _put(ta, device, ttnn.float32), _put(tb, device, ttnn.float32)
    got = ttnn.to_torch(add(a, b))
    expected = ta + tb
    same = (got == expected) | (torch.isnan(got) & torch.isnan(expected))
    assert same.all(), f"{int((~same).sum())} elements differ"


def test_one_device_session(device):
    """After softmax and before a tt-metal untilize, in one session (implicit-sync tags handed back)."""
    x = _put(torch.randn(1, 1, 32, 64), device, ttnn.bfloat16)
    ttnn.experimental.quasar.softmax(x, dim=-1)
    for a_shape, b_shape in CASES.values():
        for dtype in (ttnn.bfloat16, ttnn.float32):
            ta, tb, a, b = _inputs(device, a_shape, b_shape, dtype)
            out = add(a, b)
            _check(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)), ta, tb)

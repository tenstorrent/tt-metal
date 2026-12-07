# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_split answers every ttnn.split call form (Refinement 2).

Each case builds one device input, runs the native ttnn.split on it as a black box and
g6_split on the same input, and compares: number and order of outputs, logical shape,
padded shape, dtype, layout, memory config (incl. shard spec), storage, and the values
bit for bit. Where ttnn.split raises, g6_split must raise the same exception class.

The grid covers the documented forms of ttnn.split (help(ttnn.split)): int and list/tuple
split_size, every dim (positive / negative / default), ranks 1..6, every dtype the native op
takes (bf16, fp32, bfp8_b, bfp4_b, int32, uint32, uint16, uint8), TILE and ROW_MAJOR, tile
aligned and not, DRAM / L1 interleaved, height / width / block sharded (L1 and DRAM,
ROW_MAJOR and COL_MAJOR orientation) inputs and outputs, memory_config with and without a
shard spec, zero-volume tensors, and the error forms. ttnn_unit_test_refusals.md lists no
refused call (no test of ttnn's unit suite calls ttnn.split); the forms of ttnn's nightly
universal split test are part of the grid.
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_split import g6_split

TILE = 32
TL = ttnn.TensorMemoryLayout
BT = ttnn.BufferType
RM = ttnn.ROW_MAJOR_LAYOUT
TI = ttnn.TILE_LAYOUT
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG

_TORCH_DTYPE = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.bfloat8_b: torch.float32,
    ttnn.bfloat4_b: torch.float32,
    ttnn.int32: torch.int32,
    ttnn.uint32: torch.int32,
    ttnn.uint16: torch.int32,
    ttnn.uint8: torch.int32,
}


def crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def sharded(layout, grid, shard_shape, buffer=BT.L1, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    return ttnn.MemoryConfig(layout, buffer, ttnn.ShardSpec(grid, shard_shape, orientation))


def H(n, shard, buffer=BT.L1, ori=ttnn.ShardOrientation.ROW_MAJOR):
    return sharded(
        TL.HEIGHT_SHARDED, crs(0, 0, 0, n - 1) if buffer == BT.L1 else crs(0, 0, n - 1, 0), shard, buffer, ori
    )


def W(n, shard):
    return sharded(TL.WIDTH_SHARDED, crs(0, 0, n - 1, 0), shard)


def B(gx, gy, shard):
    return sharded(TL.BLOCK_SHARDED, crs(0, 0, gx - 1, gy - 1), shard)


def NOSPEC(layout, buffer=BT.L1):
    return ttnn.MemoryConfig(layout, buffer)


def _make_input(shape, dtype, layout, mc, device, seed=0):
    torch.manual_seed(seed)
    tdt = _TORCH_DTYPE[dtype]
    if tdt.is_floating_point:
        x = torch.randn(shape, dtype=torch.float32).to(tdt)
    else:
        hi = 256 if dtype == ttnn.uint8 else (65536 if dtype == ttnn.uint16 else 1 << 30)
        x = torch.randint(0, hi, shape, dtype=torch.int64).to(tdt)
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mc)


def _bits(t):
    t = t.contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def _compare(stock, ours):
    assert isinstance(ours, list), f"expected a list, got {type(ours).__name__}"
    assert len(ours) == len(stock), f"output count {len(ours)} != stock {len(stock)}"
    for k, (s, o) in enumerate(zip(stock, ours)):
        assert list(o.shape) == list(s.shape), f"piece {k}: shape {list(o.shape)} != stock {list(s.shape)}"
        assert list(o.padded_shape) == list(
            s.padded_shape
        ), f"piece {k}: padded shape {list(o.padded_shape)} != stock {list(s.padded_shape)}"
        assert o.dtype == s.dtype, f"piece {k}: dtype {o.dtype} != stock {s.dtype}"
        assert o.layout == s.layout, f"piece {k}: layout {o.layout} != stock {s.layout}"
        assert o.storage_type() == s.storage_type(), f"piece {k}: storage {o.storage_type()} != {s.storage_type()}"
        assert (
            o.memory_config() == s.memory_config()
        ), f"piece {k}: memory config\n {o.memory_config()}\n!= stock\n {s.memory_config()}"
        if s.volume() == 0:
            continue
        got, ref = ttnn.to_torch(o), ttnn.to_torch(s)
        assert torch.equal(_bits(got), _bits(ref)), f"piece {k}: values differ from stock"


def _run_both(x, args, kwargs):
    stock_exc = ours_exc = None
    stock = ours = None
    try:
        stock = ttnn.split(x, *args, **kwargs)
    except Exception as e:  # noqa: BLE001 — the native op is a black box
        stock_exc = e
    try:
        ours = g6_split(x, *args, **kwargs)
    except Exception as e:  # noqa: BLE001
        ours_exc = e
    return stock, stock_exc, ours, ours_exc


def _check_case(device, shape, dtype, layout, in_mc, args, kwargs):
    x = _make_input(shape, dtype, layout, in_mc, device)
    stock, stock_exc, ours, ours_exc = _run_both(x, args, kwargs)
    if stock_exc is not None:
        assert ours_exc is not None, f"ttnn.split raised {type(stock_exc).__name__}: {stock_exc}; g6_split did not"
        assert isinstance(ours_exc, type(stock_exc)) or isinstance(
            stock_exc, type(ours_exc)
        ), f"error kind: g6_split raised {type(ours_exc).__name__}, ttnn.split {type(stock_exc).__name__}"
        return
    if ours_exc is not None:
        raise AssertionError(f"g6_split refused a call ttnn.split answers: {type(ours_exc).__name__}: {ours_exc}")
    _compare(stock, ours)
    # Pieces are new buffers, never views of x.
    addrs = [o.buffer_address() for o in ours if o.volume()]
    assert x.buffer_address() not in addrs


# --- the grid -----------------------------------------------------------------
# (id, shape, dtype, layout, input memory config, positional args, kwargs)
BF = ttnn.bfloat16
CASES = [
    # call styles / defaults
    ("pos-int", [64, 64], BF, TI, DRAM, (32, -1), {}),
    ("default-dim", [64, 64], BF, TI, DRAM, (32,), {}),
    ("kw-dim", [64, 64], BF, TI, DRAM, (32,), {"dim": 1}),
    ("kw-mc-none", [64, 64], BF, TI, DRAM, (32, 1), {"memory_config": None}),
    ("kw-mc-l1", [64, 64], BF, TI, DRAM, (32, 1), {"memory_config": L1}),
    ("list", [64, 96], BF, TI, DRAM, ([32, 64], -1), {}),
    ("tuple", [64, 96], BF, TI, DRAM, ((32, 64), -1), {}),
    ("list-of-one", [64, 64], BF, TI, DRAM, ([64], -1), {}),
    ("ss-gt-n", [64, 64], BF, TI, DRAM, (100, -1), {}),
    ("ss-eq-n", [64, 64], BF, TI, DRAM, (64, -1), {}),
    # ranks / dims
    ("rank1-tile", [64], BF, TI, DRAM, (32, 0), {}),
    ("rank1-tile-nonal", [100], BF, TI, DRAM, (30, 0), {}),
    ("rank1-rm", [64], BF, RM, DRAM, (16, 0), {}),
    ("rank3-rm-d1", [3, 4, 8], BF, RM, L1, (2, 1), {}),
    ("rank3-d0", [4, 64, 64], BF, TI, DRAM, (3, 0), {}),
    ("rank4-d1", [2, 3, 32, 64], BF, TI, DRAM, (2, -3), {}),
    ("rank5-d-1", [1, 2, 3, 32, 64], BF, TI, L1, (TILE, -1), {}),
    ("rank5-d-2", [2, 1, 3, 64, 32], BF, TI, L1, (TILE, -2), {}),
    ("rank6-d2", [1, 2, 3, 3, 32, 64], BF, TI, DRAM, (2, 2), {}),
    ("rank5-rm-d2", [2, 2, 5, 3, 8], BF, RM, DRAM, (2, 2), {}),
    # alignment (TILE element shifts)
    ("tile-nonal-w", [128, 100], BF, TI, DRAM, (50, -1), {}),
    ("tile-nonal-h", [100, 128], BF, TI, DRAM, (50, 0), {}),
    ("tile-padded-h-w-split", [100, 128], BF, TI, DRAM, (64, -1), {}),
    ("tile-padded-h-4way", [100, 128], BF, TI, DRAM, (32, -1), {}),
    ("tile-padded-batch", [2, 1, 100, 128], BF, TI, DRAM, (64, -1), {}),
    ("tile-w-remainder", [64, 48], BF, TI, DRAM, (32, -1), {}),
    ("tile-h-remainder", [48, 64], BF, TI, DRAM, (32, 0), {}),
    ("tile-w-16", [64, 64], BF, TI, DRAM, (16, -1), {}),
    ("tile-w-7-many", [32, 70], BF, TI, DRAM, (7, -1), {}),
    ("tile-h-5", [70, 64], BF, TI, L1, (5, -2), {}),
    ("tile-list-nonal", [64, 100], BF, TI, DRAM, ([10, 50, 40], -1), {}),
    ("tile-3d-nonal-h", [2, 72, 64], BF, TI, DRAM, (24, 1), {}),
    # dtypes
    ("fp32-tile", [64, 64], ttnn.float32, TI, DRAM, (32, -1), {}),
    ("fp32-tile-nonal", [64, 64], ttnn.float32, TI, DRAM, (20, -1), {}),
    ("fp32-rm", [64, 64], ttnn.float32, RM, L1, (TILE, -1), {}),
    ("bfp8-tile", [64, 64], ttnn.bfloat8_b, TI, DRAM, (32, -1), {}),
    ("bfp8-nonal-w", [64, 64], ttnn.bfloat8_b, TI, DRAM, (16, -1), {}),
    ("bfp8-nonal-h", [48, 64], ttnn.bfloat8_b, TI, DRAM, (16, 0), {}),
    ("bfp8-nonal-w40", [64, 96], ttnn.bfloat8_b, TI, DRAM, (40, -1), {}),
    ("bfp4-tile", [64, 64], ttnn.bfloat4_b, TI, DRAM, (32, -1), {}),
    ("bfp4-nonal", [64, 64], ttnn.bfloat4_b, TI, DRAM, (16, -1), {}),
    ("int32-tile", [64, 64], ttnn.int32, TI, DRAM, (32, -1), {}),
    ("int32-tile-nonal", [64, 64], ttnn.int32, TI, DRAM, (20, -1), {}),
    ("int32-rm-nonal", [64, 65], ttnn.int32, RM, DRAM, (13, -1), {}),
    ("uint32-tile-nonal", [64, 64], ttnn.uint32, TI, DRAM, (20, -1), {}),
    ("uint16-tile", [64, 64], ttnn.uint16, TI, DRAM, (32, -1), {}),
    ("uint16-tile-nonal", [64, 64], ttnn.uint16, TI, DRAM, (20, 0), {}),
    ("uint8-tile", [64, 64], ttnn.uint8, TI, DRAM, (32, -1), {}),
    ("uint8-tile-nonal-error", [64, 64], ttnn.uint8, TI, DRAM, (20, -1), {}),
    ("uint8-rm", [64, 64], ttnn.uint8, RM, DRAM, (16, -1), {}),
    ("uint8-rm-odd", [8, 33], ttnn.uint8, RM, DRAM, (5, -1), {}),
    # ROW_MAJOR
    ("rm-w", [64, 64], BF, RM, L1, (32, -1), {}),
    ("rm-h", [32, 64], BF, RM, L1, (TILE, 0), {}),
    ("rm-odd-w", [1, 55, 48], BF, RM, L1, (24, -1), {}),
    ("rm-odd-cut", [5, 7], BF, RM, DRAM, ([3, 4], -1), {}),
    ("rm-remainder-w", [64, 48], BF, RM, L1, (TILE, -1), {}),
    ("rm-remainder-h", [48, 64], BF, RM, L1, (TILE, 0), {}),
    ("rm-wide-row", [2, 40000], BF, RM, DRAM, (15000, -1), {}),
    ("rm-wide-row-h", [4, 40000], BF, RM, DRAM, (1, 0), {}),
    # memory configs: interleaved in / out
    ("l1-in-dram-out", [64, 64], BF, TI, L1, (TILE, -1), {"memory_config": DRAM}),
    ("dram-in-l1-out", [64, 64], BF, TI, DRAM, (TILE, 0), {"memory_config": L1}),
    ("l1-many-chunks", [1, 1, TILE, 32 * TILE], BF, TI, L1, (TILE, -1), {}),
    ("130-chunks", [TILE, 130 * TILE], BF, TI, L1, (TILE, -1), {"memory_config": L1}),
    # sharded inputs, default output
    ("H-in-split-w", [128, 64], BF, TI, H(4, [32, 64]), (32, -1), {}),
    ("H-in-split-h", [128, 64], BF, TI, H(4, [32, 64]), (32, 0), {}),
    ("H-in-rm-split-w", [128, 64], BF, RM, H(4, [32, 64]), (32, -1), {}),
    ("H-in-rm-split-w16", [128, 64], BF, RM, H(4, [32, 64]), (16, -1), {}),
    ("H-in-rm-split-h", [128, 64], BF, RM, H(4, [32, 64]), (64, 0), {}),
    ("H-in-split-h-2core", [128, 64], BF, TI, H(2, [64, 64]), (64, 0), {}),
    ("H-in-uneven", [128, 96], BF, TI, H(4, [32, 96]), (64, -1), {}),
    ("H-in-list", [128, 96], BF, TI, H(4, [32, 96]), ([32, 64], -1), {}),
    ("H-in-list-equal", [128, 96], BF, TI, H(4, [32, 96]), ([32, 32, 32], -1), {}),
    ("H-in-nonal", [128, 64], BF, TI, H(4, [32, 64]), (20, -1), {}),
    ("H-in-3d-split-d0", [4, 64, 64], BF, TI, H(4, [64, 64]), (2, 0), {}),
    ("H-in-col-major", [128, 64], BF, TI, H(4, [32, 64], ori=ttnn.ShardOrientation.COL_MAJOR), (32, -1), {}),
    ("H-in-dram-sharded", [128, 64], BF, TI, H(4, [32, 64], buffer=BT.DRAM), (32, -1), {}),
    ("W-in-split-w", [64, 128], BF, TI, W(4, [64, 32]), (64, -1), {}),
    ("W-in-split-h", [64, 128], BF, TI, W(4, [64, 32]), (32, 0), {}),
    ("W-in-rm-split-w", [64, 128], BF, RM, W(4, [64, 32]), (64, -1), {}),
    ("W-in-rm-split-h", [64, 128], BF, RM, W(4, [64, 32]), (32, 0), {}),
    ("W-in-3d-split-d0", [2, 64, 128], BF, TI, W(4, [128, 32]), (1, 0), {}),
    ("B-in-split-w", [128, 128], BF, TI, B(2, 2, [64, 64]), (64, -1), {}),
    ("B-in-split-h", [128, 128], BF, TI, B(2, 2, [64, 64]), (64, 0), {}),
    ("B-in-sub-tile", [64, 64], BF, TI, B(2, 2, [32, 32]), (32, -1), {}),
    ("B-in-rm-split-w", [128, 128], BF, RM, B(2, 2, [64, 64]), (64, -1), {}),
    (
        "H-in-1core",
        [TILE, 2 * TILE],
        BF,
        TI,
        sharded(TL.HEIGHT_SHARDED, crs(0, 0, 0, 0), [TILE, 2 * TILE]),
        (TILE, -1),
        {},
    ),
    ("H-in-4d-N2", [2, 1, 64, 64], BF, TI, H(4, [32, 64]), (TILE, -1), {}),
    ("B-in-4d-C2", [1, 2, 64, 64], BF, TI, B(2, 2, [64, 32]), (TILE, -1), {}),
    # sharded in -> explicit outputs
    ("H-in-dram-out", [128, 64], BF, TI, H(4, [32, 64]), (32, -1), {"memory_config": DRAM}),
    ("H-in-l1-out", [128, 64], BF, TI, H(4, [32, 64]), (32, -1), {"memory_config": L1}),
    ("H-in-H-out-explicit", [128, 64], BF, TI, H(4, [32, 64]), (32, -1), {"memory_config": H(4, [32, 32])}),
    ("H-in-H-out-explicit-2core", [128, 64], BF, TI, H(4, [32, 64]), (32, -1), {"memory_config": H(2, [64, 32])}),
    ("H-in-H-nospec", [128, 64], BF, TI, H(4, [32, 64]), (32, -1), {"memory_config": NOSPEC(TL.HEIGHT_SHARDED)}),
    ("H-in-B-nospec", [128, 128], BF, TI, H(4, [32, 128]), (64, -1), {"memory_config": NOSPEC(TL.BLOCK_SHARDED)}),
    ("H-in-W-nospec", [128, 128], BF, TI, H(4, [32, 128]), (64, -1), {"memory_config": NOSPEC(TL.WIDTH_SHARDED)}),
    ("B-in-B-nospec", [128, 128], BF, TI, B(2, 2, [64, 64]), (64, -1), {"memory_config": NOSPEC(TL.BLOCK_SHARDED)}),
    ("H-in-H-nospec-bad", [128, 64], BF, TI, H(4, [32, 64]), (32, 0), {"memory_config": NOSPEC(TL.HEIGHT_SHARDED)}),
    (
        "B-rm-in-B-nospec",
        [1, 1, 64, 128],
        BF,
        RM,
        B(2, 2, [32, 64]),
        (64, -1),
        {"memory_config": NOSPEC(TL.BLOCK_SHARDED)},
    ),
    ("H-in-list-dram", [96, 64], BF, TI, H(3, [32, 64]), ([32, 64], 0), {"memory_config": DRAM}),
    # interleaved in -> sharded outputs
    ("int-H-explicit", [128, 64], BF, TI, L1, (32, -1), {"memory_config": H(4, [32, 32])}),
    ("int-W-explicit", [64, 128], BF, TI, L1, (64, -1), {"memory_config": W(2, [64, 32])}),
    ("int-B-explicit", [64, 128], BF, TI, L1, (64, -1), {"memory_config": B(2, 2, [32, 32])}),
    ("int-H-explicit-wrong", [128, 64], BF, TI, L1, (32, -1), {"memory_config": H(4, [32, 64])}),
    ("int-H-nospec", [128, 64], BF, TI, L1, (32, -1), {"memory_config": NOSPEC(TL.HEIGHT_SHARDED)}),
    ("int-W-nospec", [64, 128], BF, TI, L1, (64, -1), {"memory_config": NOSPEC(TL.WIDTH_SHARDED)}),
    ("int-B-nospec", [64, 128], BF, TI, L1, (64, -1), {"memory_config": NOSPEC(TL.BLOCK_SHARDED)}),
    ("int-B-nospec-big", [256, 512], BF, TI, DRAM, (128, -1), {"memory_config": NOSPEC(TL.BLOCK_SHARDED)}),
    ("int-H-nospec-big", [6400, 64], BF, TI, DRAM, (32, -1), {"memory_config": NOSPEC(TL.HEIGHT_SHARDED)}),
    ("int-H-nospec-3d", [3, 100, 64], BF, TI, L1, (32, -1), {"memory_config": NOSPEC(TL.HEIGHT_SHARDED)}),
    ("int-W-nospec-big", [32, 12800], BF, TI, DRAM, (6400, -1), {"memory_config": NOSPEC(TL.WIDTH_SHARDED)}),
    ("int-H-nospec-rm", [128, 64], BF, RM, L1, (32, -1), {"memory_config": NOSPEC(TL.HEIGHT_SHARDED)}),
    ("int-W-nospec-rm", [64, 128], BF, RM, L1, (64, -1), {"memory_config": NOSPEC(TL.WIDTH_SHARDED)}),
    ("int-H-nospec-nonal", [100, 64], BF, TI, L1, (20, -1), {"memory_config": NOSPEC(TL.HEIGHT_SHARDED)}),
    ("int-H-nospec-dram", [128, 64], BF, TI, L1, (32, -1), {"memory_config": NOSPEC(TL.HEIGHT_SHARDED, BT.DRAM)}),
    ("int-H-nospec-split-h", [256, 64], BF, TI, DRAM, (64, 0), {"memory_config": NOSPEC(TL.HEIGHT_SHARDED)}),
    # zero volume
    ("zero-vol", [0, 64], BF, TI, DRAM, (32, -1), {}),
    ("zero-vol-rm", [3, 0, 8], BF, RM, DRAM, (4, -1), {}),
    # errors (ttnn.split raises; g6_split must raise the same kind)
    ("err-ss-zero", [64, 64], BF, TI, DRAM, (0, -1), {}),
    ("err-ss-neg", [64, 64], BF, TI, DRAM, (-1, -1), {}),
    ("err-list-zero", [64, 64], BF, TI, DRAM, ([0, 64], -1), {}),
    ("err-list-under", [64, 64], BF, TI, L1, ([32], -1), {}),
    ("err-list-over", [64, 64], BF, TI, L1, ([32, 64], -1), {}),
    ("err-list-neg-dim", [2, 64, 64], BF, TI, L1, ([32, 40], -2), {}),
    ("err-zero-split-dim", [64, 0], BF, TI, DRAM, (32, -1), {}),
    ("err-dim-oob", [64, 64], BF, TI, DRAM, (32, 2), {}),
    ("err-dim-oob-neg", [64, 64], BF, TI, DRAM, (32, -3), {}),
    ("err-dim-none", [64, 64], BF, TI, DRAM, (32, None), {}),
    ("err-mc-positional", [64, 64], BF, TI, DRAM, (32, -1, DRAM), {}),
    ("err-out-kw", [64, 64], BF, TI, DRAM, (32, -1), {"output_tensor": None}),
    ("err-split-sizes-kw", [64, 64], BF, TI, DRAM, (), {"split_sizes": [32, 32], "dim": -1}),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_g6_split_matches_ttnn_split(device, case):
    _, shape, dtype, layout, in_mc, args, kwargs = case
    _check_case(device, shape, dtype, layout, in_mc, args, kwargs)


def test_g6_split_all_keyword_call(device):
    x = _make_input([64, 64], BF, TI, DRAM, device)
    _compare(
        ttnn.split(input_tensor=x, split_size=32, dim=-1),
        g6_split(input_tensor=x, split_size=32, dim=-1),
    )


def test_g6_split_numpy_int(device):
    np = pytest.importorskip("numpy")
    x = _make_input([64, 64], BF, TI, DRAM, device)
    _compare(ttnn.split(x, np.int64(32), -1), g6_split(x, np.int64(32), -1))


def test_g6_split_float_split_size_raises(device, expect_error):
    """ttnn.split rejects a float split_size with TypeError (its binding takes int or list[int])."""
    x = _make_input([64, 64], BF, TI, DRAM, device)
    with expect_error(TypeError, ""):
        g6_split(x, 32.0, -1)


def test_g6_split_host_tensor_raises(expect_error):
    """ttnn.split crashes on a host input; g6_split raises instead (no device, no program)."""
    x = ttnn.from_torch(torch.zeros(64, 64, dtype=torch.bfloat16), dtype=BF, layout=TI)
    with expect_error(RuntimeError, ""):
        g6_split(x, 32, -1)


def test_g6_split_program_cache_reuse(device):
    """Same spec twice (cache hit on new buffers), then a different shape."""
    for layout in (TI, RM):
        for shape in ([128, 64], [128, 64], [64, 128]):
            x = _make_input(shape, BF, layout, L1, device, seed=shape[0])
            _compare(ttnn.split(x, 20, -1), g6_split(x, 20, -1))

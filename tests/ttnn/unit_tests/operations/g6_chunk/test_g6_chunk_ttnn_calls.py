# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2: g6_chunk answers every ttnn.chunk call itself.

Every case runs ttnn.chunk (black box, the reference) and g6_chunk on the same input and
compares the results: the number and order of outputs, and per output the shape, padded
shape, dtype, layout, memory config, storage, whether it is a view of the input, and the
values bit for bit. Where ttnn.chunk raises, g6_chunk must raise the same kind of error.

Cases: every call form of ttnn_unit_test_refusals.md (ttnn's own
tests/ttnn/unit_tests/base_functionality/test_chunk.py), then a systematic grid of the
native op's forms: dtypes x layouts, ranks 1..6, cuts on every kind of dim (batch, tile
axis aligned / inside a tile, row-major last dim), DRAM / L1 interleaved, height / width /
block sharded, zero-volume shapes, out-of-range / odd arguments, a host tensor.
"""

import math

import pytest
import torch
import ttnn

from ttnn.operations.g6_chunk import g6_chunk

FLOAT_TORCH = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.bfloat8_b: torch.float32,
    ttnn.bfloat4_b: torch.float32,
}
INT_RANGE = {
    ttnn.int32: (-(2**31), 2**31 - 1),
    ttnn.uint32: (0, 2**31 - 1),
    ttnn.uint16: (0, 2**16 - 1),
    ttnn.uint8: (0, 255),
}


def _torch_input(shape, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    if dtype in FLOAT_TORCH:
        return torch.randn(shape, generator=g, dtype=torch.float32).to(FLOAT_TORCH[dtype])
    lo, hi = INT_RANGE[dtype]
    return torch.randint(lo, hi, shape, generator=g, dtype=torch.int64).to(torch.int32)


def _make(device, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    t = _torch_input(shape, dtype)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mem)


def _bits(t):
    t = t.contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def _addr(t):
    return t.buffer_address() if t.storage_type() == ttnn.StorageType.DEVICE and t.is_allocated() else None


def _run(fn, *args):
    try:
        return fn(*args), None
    except Exception as e:  # noqa: BLE001 — the kind of error is what is compared
        return None, e


def _error_kind(e):
    for kind in (TypeError, RuntimeError, ValueError):
        if isinstance(e, kind):
            return kind
    return type(e)


def compare(x, chunks, dim):
    ref, ref_err = _run(ttnn.chunk, x, chunks, dim)
    out, out_err = _run(g6_chunk, x, chunks, dim)
    if ref_err is not None:
        assert out_err is not None, f"ttnn.chunk raised {type(ref_err).__name__}: {ref_err}; g6_chunk answered"
        kind = _error_kind(ref_err)
        assert isinstance(
            out_err, kind
        ), f"ttnn.chunk raised {kind.__name__}, g6_chunk {type(out_err).__name__}: {out_err}"
        return
    assert out_err is None, f"g6_chunk refused a call ttnn.chunk answers: {type(out_err).__name__}: {out_err}"
    assert isinstance(out, list)
    assert len(out) == len(ref), f"{len(out)} outputs, ttnn.chunk {len(ref)}"
    x_addr = _addr(x)
    for k, (o, e) in enumerate(zip(out, ref)):
        assert list(o.shape) == list(e.shape), f"piece {k} shape {list(o.shape)} != {list(e.shape)}"
        assert list(o.padded_shape) == list(
            e.padded_shape
        ), f"piece {k} padded {list(o.padded_shape)} != {list(e.padded_shape)}"
        assert o.dtype == e.dtype, f"piece {k} dtype {o.dtype} != {e.dtype}"
        assert o.layout == e.layout, f"piece {k} layout {o.layout} != {e.layout}"
        assert o.storage_type() == e.storage_type(), f"piece {k} storage {o.storage_type()} != {e.storage_type()}"
        assert o.memory_config() == e.memory_config(), f"piece {k} memory {o.memory_config()} != {e.memory_config()}"
        e_view = x_addr is not None and _addr(e) == x_addr and math.prod(e.shape) > 0
        o_view = x_addr is not None and _addr(o) == x_addr and math.prod(o.shape) > 0
        assert o_view == e_view, f"piece {k}: view {o_view}, ttnn.chunk view {e_view}"
        if math.prod(e.shape) == 0:
            continue
        got, want = ttnn.to_torch(o), ttnn.to_torch(e)
        assert got.dtype == want.dtype and list(got.shape) == list(want.shape)
        assert torch.equal(
            _bits(got), _bits(want)
        ), f"piece {k}: {int((_bits(got) != _bits(want)).sum())} elements differ"


# --- 1. the refusal file: ttnn's own test_chunk.py call forms (fp32 ROW_MAJOR L1) ---------

TEST_CHUNK_CASES = [
    ((50,), 7, 0),
    ((200,), 1, 0),
    ((4, 3), 5, 0),
    ((2, 4, 3), 2, 0),
    ((2, 4, 3), 2, 1),
    ((2, 3, 4, 2), 4, 2),
    ((2, 2, 2), 2, 0),
    ((10, 1, 1), 5, 0),
    ((2, 3, 4, 4, 2), 5, 3),
    ((1, 2, 2, 2, 2, 2), 3, 2),
    ((1, 2, 2, 2, 2, 2), 5, 4),
    ((1, 1, 1, 4, 2, 2), 5, 2),
    ((1, 1, 1, 2, 2, 3), 5, 3),
    ((1, 1, 1, 3, 2, 4), 5, 4),
    ((1, 1, 1, 3, 2, 4), 4, 2),
    ((1, 1, 1, 3, 2, 4), 6, 1),
    ((1, 1, 1, 3, 2, 4), 3, 5),
    ((1, 1, 1, 3, 2, 4), 7, 0),
    ((1, 1, 1, 4, 2, 4), 5, 4),
    ((1, 1, 1, 3, 2, 4), 8, 1),
]


@pytest.mark.parametrize("shape, chunks, dim", TEST_CHUNK_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_refusal_file_forms(device, shape, chunks, dim):
    # test_chunk.py: torch.arange fp32 -> from_torch (ROW_MAJOR) -> to_device L1
    tensor = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    x = ttnn.to_device(ttnn.from_torch(tensor), device, memory_config=ttnn.L1_MEMORY_CONFIG)
    compare(x, chunks, dim)


# --- 2. dtype x layout grid ----------------------------------------------------------------

TILE_DTYPES = [
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.int32,
    ttnn.uint32,
    ttnn.uint16,
    ttnn.uint8,
]
RM_DTYPES = [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8]

# (shape, chunks, dim): tile-aligned batch / H / W cuts, cuts inside a tile on H and W,
# rank 1, odd tails.
CUT_CASES = [
    ((64, 128), 2, -1),
    ((2, 96, 64), 3, -2),
    ((3, 64, 64), 2, 0),
    ((64, 100), 3, -1),
    ((100, 64), 3, -2),
    ((2, 40, 72), 2, 1),
    ((144, 64), 3, 0),
    ((50,), 7, 0),
    ((128,), 2, 0),
    ((1, 50), 7, -1),
    ((33, 64), 2, 0),
    ((64, 99), 3, -1),  # odd element shifts (funnel-shift paths)
    ((5, 37), 3, -1),
]


@pytest.mark.parametrize("dtype", TILE_DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("shape, chunks, dim", CUT_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_tile_grid(device, dtype, shape, chunks, dim):
    compare(_make(device, shape, dtype, ttnn.TILE_LAYOUT), chunks, dim)


@pytest.mark.parametrize("dtype", RM_DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("shape, chunks, dim", CUT_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_row_major_grid(device, dtype, shape, chunks, dim):
    compare(_make(device, shape, dtype, ttnn.ROW_MAJOR_LAYOUT), chunks, dim)


# --- 3. ranks, placements ------------------------------------------------------------------

RANK_CASES = [
    ((5, 3, 7, 33, 65), 3, 2),
    ((5, 3, 7, 33, 65), 4, -1),
    ((5, 3, 7, 33, 65), 2, -2),
    ((2, 1, 3, 2, 40, 64), 4, 3),
    ((2, 1, 3, 2, 40, 64), 3, -1),
    ((1, 1, 512, 18432 // 8), 2, -1),
]


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("mem", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
@pytest.mark.parametrize("shape, chunks, dim", RANK_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_ranks_and_interleaved_placements(device, layout, mem, shape, chunks, dim):
    compare(_make(device, shape, ttnn.bfloat16, layout, mem), chunks, dim)


def _sharded(shard, grid, strategy, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    return ttnn.create_sharded_memory_config(
        shard, grid, strategy, orientation, use_height_and_width_as_shard_shape=True
    )


H, W, B = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK
SHARD_CASES = [
    # (shape, layout, (shard, grid, strategy[, orientation]), chunks, dim)
    ((192, 64), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=1, x=3), H), 2, -2),
    ((192, 64), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=1, x=3), H), 3, -2),
    ((192, 64), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=1, x=3), H), 2, -1),
    ((192, 64), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=1, x=3), H), 4, -2),  # stock fails
    ((3, 64, 64), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=1, x=3), H), 2, 0),
    ((192, 96), ttnn.TILE_LAYOUT, ((64, 96), ttnn.CoreGrid(y=1, x=3), H), 3, -1),
    ((64, 192), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=1, x=3), W), 3, -1),
    ((64, 192), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=1, x=3), W), 2, -1),
    ((64, 192), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=1, x=3), W), 2, -2),
    ((128, 128), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=2, x=2), B), 2, -1),
    ((128, 128), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=2, x=2), B), 2, -2),
    ((128, 128), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=2, x=2), B), 3, -1),  # stock fails
    ((192, 64), ttnn.TILE_LAYOUT, ((64, 64), ttnn.CoreGrid(y=3, x=1), H, ttnn.ShardOrientation.COL_MAJOR), 2, -1),
    ((8, 64), ttnn.ROW_MAJOR_LAYOUT, ((3, 64), ttnn.CoreGrid(y=1, x=3), H), 2, -1),
    ((9, 64), ttnn.ROW_MAJOR_LAYOUT, ((3, 64), ttnn.CoreGrid(y=1, x=3), H), 3, 0),
    ((9, 64), ttnn.ROW_MAJOR_LAYOUT, ((3, 64), ttnn.CoreGrid(y=1, x=3), H), 2, 0),
    ((8, 96), ttnn.ROW_MAJOR_LAYOUT, ((8, 32), ttnn.CoreGrid(y=1, x=3), W), 3, -1),
    ((8, 96), ttnn.ROW_MAJOR_LAYOUT, ((8, 32), ttnn.CoreGrid(y=1, x=3), W), 2, 0),
]


@pytest.mark.parametrize("shape, layout, shard, chunks, dim", SHARD_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_sharded(device, shape, layout, shard, chunks, dim):
    compare(_make(device, shape, ttnn.bfloat16, layout, _sharded(*shard)), chunks, dim)


def test_dram_width_sharded(device):
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))]),
            (64, 64),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    compare(_make(device, (64, 192), ttnn.bfloat16, ttnn.TILE_LAYOUT, mem), 3, -1)


# --- 4. zero volume, odd arguments, host tensor -------------------------------------------

ZERO_CASES = [
    ((0, 4), ttnn.ROW_MAJOR_LAYOUT, 2, 0),
    ((4, 0), ttnn.ROW_MAJOR_LAYOUT, 2, 0),
    ((3, 0, 4), ttnn.ROW_MAJOR_LAYOUT, 2, 1),
    ((0, 64), ttnn.TILE_LAYOUT, 2, 0),
    ((64, 0), ttnn.TILE_LAYOUT, 2, 0),
    ((2, 0, 64), ttnn.TILE_LAYOUT, 2, 0),
]


@pytest.mark.parametrize("shape, layout, chunks, dim", ZERO_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_zero_volume(device, shape, layout, chunks, dim):
    compare(_make(device, shape, ttnn.float32, layout), chunks, dim)


ARG_CASES = [
    (1, 0),  # one piece: x itself
    (10, 0),  # chunks > N_d
    (0, 0),  # RuntimeError
    (-1, 0),  # TypeError
    (2.0, 0),  # TypeError
    (2, 1.0),  # TypeError
    (2, 2),  # dim == rank: RuntimeError
    (2, -3),  # dim == -(rank + 1): views of x
    (3, -3),
    (5, -3),
    (2, -4),  # RuntimeError
]


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("chunks, dim", ARG_CASES, ids=lambda v: str(v))
def test_arguments(device, layout, chunks, dim):
    compare(_make(device, (4, 7), ttnn.float32, layout), chunks, dim)


def test_keyword_form(device):
    x = _make(device, (4, 6), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    ref = ttnn.chunk(input_tensor=x, chunks=2, dim=1)
    out = g6_chunk(input_tensor=x, chunks=2, dim=1)
    assert len(out) == len(ref)
    for o, e in zip(out, ref):
        assert torch.equal(ttnn.to_torch(o), ttnn.to_torch(e))


def test_host_tensor(device):
    x = ttnn.from_torch(torch.arange(12.0).reshape(4, 3))
    compare(x, 2, 0)


# --- 5. Refinement 2b: ND-only sharded memory configs (no 2D shard spec) --------------------

ND_CASES = [
    # (shape, layout, nd shard shape, chunks, dim)
    ((4, 8, 64), ttnn.ROW_MAJOR_LAYOUT, (2, 4, 32), 2, 0),
    ((4, 8, 64), ttnn.ROW_MAJOR_LAYOUT, (2, 4, 32), 2, 1),
    ((4, 8, 64), ttnn.ROW_MAJOR_LAYOUT, (2, 4, 32), 3, -1),
    ((6, 8, 64), ttnn.ROW_MAJOR_LAYOUT, (2, 4, 32), 3, 0),
    ((5, 3, 40, 70), ttnn.ROW_MAJOR_LAYOUT, (2, 2, 7, 32), 2, 0),
    ((5, 3, 40, 70), ttnn.ROW_MAJOR_LAYOUT, (2, 2, 7, 32), 2, -2),
    ((5, 3, 40, 70), ttnn.ROW_MAJOR_LAYOUT, (2, 2, 7, 32), 3, -1),
    ((4, 64, 64), ttnn.TILE_LAYOUT, (2, 32, 64), 2, 0),
    ((4, 64, 64), ttnn.TILE_LAYOUT, (2, 32, 64), 2, 1),
    ((4, 64, 64), ttnn.TILE_LAYOUT, (2, 32, 64), 2, -1),
    ((4, 64, 64), ttnn.TILE_LAYOUT, (2, 32, 64), 3, 1),  # stock fails (shard alignment)
    ((6, 96, 64), ttnn.TILE_LAYOUT, (2, 64, 32), 3, 0),
    ((5, 3, 40, 70), ttnn.TILE_LAYOUT, (2, 2, 32, 32), 2, 1),
    ((5, 3, 40, 70), ttnn.TILE_LAYOUT, (2, 2, 32, 32), 2, -1),  # stock fails
    ((4, 64, 64), ttnn.TILE_LAYOUT, (1, 64, 64), 2, 0),  # ND-created, 2D-convertible
]


@pytest.mark.parametrize("buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM], ids=["l1", "dram"])
@pytest.mark.parametrize("shape, layout, shard, chunks, dim", ND_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_nd_sharded(device, buffer_type, shape, layout, shard, chunks, dim):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))])
    mem = ttnn.MemoryConfig(buffer_type, ttnn.NdShardSpec(ttnn.Shape(shard), grid))
    compare(_make(device, shape, ttnn.bfloat16, layout, mem), chunks, dim)


# --- 6. Refinement 2b: more than 256 pieces --------------------------------------------------

MANY_PIECE_CASES = [
    # (shape, layout, chunks, dim)
    ((32, 32 * 300), ttnn.TILE_LAYOUT, 300, -1),  # page_route, common args
    ((300 * 32, 64), ttnn.TILE_LAYOUT, 300, -2),
    ((300, 2, 32, 32), ttnn.TILE_LAYOUT, 300, 0),
    ((32, 16 * 300), ttnn.TILE_LAYOUT, 300, -1),  # tile_shift
    ((300, 64), ttnn.ROW_MAJOR_LAYOUT, 300, 0),
    ((4, 600), ttnn.ROW_MAJOR_LAYOUT, 300, -1),  # row_split
    ((1000, 64), ttnn.ROW_MAJOR_LAYOUT, 1000, 0),
    ((32, 32 * 4100), ttnn.TILE_LAYOUT, 4100, -1),  # above the common-arg budget: windowed
    ((4100, 32), ttnn.ROW_MAJOR_LAYOUT, 4100, 0),
    ((2, 8200), ttnn.ROW_MAJOR_LAYOUT, 4100, -1),
]


@pytest.mark.parametrize("shape, layout, chunks, dim", MANY_PIECE_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_many_pieces(device, shape, layout, chunks, dim):
    compare(_make(device, shape, ttnn.bfloat16, layout), chunks, dim)


WINDOWED_CASES = [
    # (shape, layout, dtype, chunks, dim) — run with the common-arg budget forced down to 3
    # pieces, so every path's windowed writer is exercised on small shapes.
    ((2, 64, 32 * 9), ttnn.TILE_LAYOUT, ttnn.bfloat16, 9, -1),
    ((3, 32 * 7, 64), ttnn.TILE_LAYOUT, ttnn.float32, 7, 1),
    ((7, 2, 32, 32), ttnn.TILE_LAYOUT, ttnn.bfloat16, 7, 0),
    ((2, 64, 100), ttnn.TILE_LAYOUT, ttnn.bfloat16, 7, -1),  # tile_shift
    ((2, 100, 64), ttnn.TILE_LAYOUT, ttnn.bfloat8_b, 6, -2),  # tile_shift + bfp8 convert
    ((3, 7, 40), ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 7, 1),  # seg, cut on a batch dim
    ((5, 99), ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, 9, -1),  # seg, cut on the last dim
    ((5, 99), ttnn.ROW_MAJOR_LAYOUT, ttnn.uint8, 9, -1),
    ((6, 37), ttnn.ROW_MAJOR_LAYOUT, ttnn.float32, 5, -1),
    ((50,), ttnn.ROW_MAJOR_LAYOUT, ttnn.float32, 7, 0),
]


@pytest.fixture
def small_piece_budget(monkeypatch):
    import ttnn.operations.g6_chunk.g6_chunk_program_descriptor as pd

    g6_module = __import__("sys").modules["ttnn.operations.g6_chunk.g6_chunk"]
    monkeypatch.setattr(pd, "MAX_PIECES", 3)
    monkeypatch.setattr(g6_module, "_PROGRAM_CACHE", {})
    yield


@pytest.mark.parametrize("mem", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
@pytest.mark.parametrize("shape, layout, dtype, chunks, dim", WINDOWED_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_windowed_writer(device, small_piece_budget, mem, shape, layout, dtype, chunks, dim):
    compare(_make(device, shape, dtype, layout, mem), chunks, dim)


# --- 7. Refinement 2b: ROW_MAJOR rows above the L1 staging budget ---------------------------

OVERSIZED_ROW_CASES = [
    # (shape, dtype, chunks, dim)
    ((2, 400000), ttnn.bfloat16, 2, -1),
    ((4, 400000), ttnn.bfloat16, 2, 0),
    ((2, 400001), ttnn.bfloat16, 3, -1),  # misaligned piece starts
    ((3, 200003), ttnn.float32, 2, 0),
    ((2, 1, 200003), ttnn.float32, 5, -1),
    ((2, 1400001), ttnn.uint8, 3, -1),  # odd byte offsets
]


@pytest.mark.parametrize("shape, dtype, chunks, dim", OVERSIZED_ROW_CASES, ids=lambda v: str(v).replace(" ", ""))
def test_oversized_rows(device, shape, dtype, chunks, dim):
    compare(_make(device, shape, dtype, ttnn.ROW_MAJOR_LAYOUT), chunks, dim)

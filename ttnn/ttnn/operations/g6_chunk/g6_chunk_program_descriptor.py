# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_chunk — ProgramDescriptor. One program per call; the regime is picked by ``plan_chunk``:

  page_route (op_design.md "flat-page-range staged copy"): every piece boundary is a page
    boundary — TILE cut on a batch dim or on a tile axis at a multiple of 32, ROW_MAJOR cut on
    any dim but the last. Two data-movement kernels, one CB, no compute kernel:
      reader (NCRISC / NoC0): x pages [start_page, start_page + core_pages) -> cb_page_stage,
                              block_tiles pages per CB push (load_block)
      writer (BRISC / NoC1):  cb_page_stage -> piece_k page q, routed by a carry cursor (store_block)
  row_split (Refinement 2): ROW_MAJOR cut on the last dim. Same reader (whole rows staged);
    g6_chunk_writer_rows.cpp writes each row's P segments as piece pages.
  tile_shift (Refinement 2): TILE cut on a tile axis inside a tile. g6_chunk_reader_shift.cpp
    stages per output tile its source tile (shift 0) or source tile pair; g6_chunk_writer_shift.cpp
    merges the pair into the shifted output tile. bfloat8_b: compute converts the pairs to
    bfloat16 (the dtype ttnn.chunk returns for such pieces).
  seg (Refinement 2b): ROW_MAJOR interleaved x whose whole-row staging exceeds the L1 budget, or
    a ROW_MAJOR call above MAX_PIECES. g6_chunk_reader_seg.cpp / g6_chunk_writer_seg.cpp move
    piece-row chunks of <= SEG_CHUNK_BYTES, piece-major (g6_chunk_seg_cursor.hpp).
  Above MAX_PIECES the writer is windowed (g6_chunk_piece_addr.hpp): tile_shift and seg walk
    piece-major, a tile-aligned TILE cut runs on the tile_shift kernels as all-direct copies.

Work split: contiguous flat-page ranges over the full compute grid
(``ttnn.split_work_to_cores(grid, total_pages, row_wise=True)``).

Blocking knobs — single source of truth; every dependent quantity (CB capacity, per-core
trip counts, CT arg ``block_tiles``) is derived from them in ``plan_work``:
    BLOCK_TILES      pages per CB slot / read barrier / write flush, clamped to the
                     largest per-core assignment
    CB_DEPTH_BLOCKS  blocks in flight in cb_page_stage (2 = double buffer)
    BANK_STAGGER     rotate each core's walk start inside its own range so core idx starts
                     on DRAM bank idx % num_banks (catalog `bank_stagger`); False = in order
    READER_NOC / WRITER_NOC  NoC per data-movement kernel (None = config default)
    WRITE_BLOCK_ROTATE  writer issues each block starting at this slot offset and wraps,
                     de-correlating its DRAM bank from the reader's; 0 = in order
    grid             core grid the split spans (defaults to the full compute grid)

Buffer addresses never enter CT args or the cache key; they travel as common runtime args
(reader: [x_addr]; writer: [piece_addr_0 .. piece_addr_{P-1}]) and are patched on every call.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# --- Blocking knobs (host constants) ---
BLOCK_TILES = 16
CB_DEPTH_BLOCKS = 2
BANK_STAGGER = False
WRITE_BLOCK_ROTATE = 0
# NoC per data-movement RISC: None keeps the Reader/WriterConfigDescriptor default;
# "NOC_0" / "NOC_1" pins it (reader stays on NCRISC, writer on BRISC).
READER_NOC = None
WRITER_NOC = None

# --- Regime knobs (Refinement 2) ---
# row_split: bytes of staged input rows per CB slot (the row analogue of BLOCK_TILES tiles).
ROW_BLOCK_BYTES = BLOCK_TILES * 2048
# tile_shift: output tiles per read barrier / CB quantum (a pair regime reads 2 source tiles each).
SHIFT_BLOCK_TILES = 8
# Writer-owned scratch ring (row_split gathers, tile_shift merges), flushed on wrap.
SCRATCH_SLOTS = 8

# --- Refinement 2b knobs ---
# seg regime (ROW_MAJOR rows too long to stage whole, or windowed RM calls): a unit is a chunk
# of at most SEG_CHUNK_BYTES of one piece row; SEG_BLOCK_BYTES of slots per CB quantum.
SEG_CHUNK_BYTES = 32768
SEG_BLOCK_BYTES = 65536

# --- Mechanism caps ---
# Piece base addresses travel as writer common RT args (one word per piece) up to MAX_PIECES.
# tt-metal bounds a Tensix kernel's unique + common RT args at RT_ARG_BUDGET words
# (max_runtime_args_tensix, tt_metal/impl/kernels/kernel.hpp — the 341 of kernel_types.hpp is
# the old portable floor that capped Phase 0 at 256); RT_ARG_RESERVE covers the watcher count
# words and the per-core args. Above MAX_PIECES the writer is "windowed": its work walks pieces
# in piece-major order and each core gets, as per-core args, only the addresses of the
# contiguous piece range it touches (Refinement 2b).
RT_ARG_BUDGET = 4096
RT_ARG_RESERVE = 16
MAX_PIECES = RT_ARG_BUDGET - RT_ARG_RESERVE
L1_BUDGET_BYTES = 1347776
TILE_HW = 32
# NoC source/destination alignment that is safe for DRAM and L1 alike (BH DRAM alignment).
NOC_ALIGN = 64

# CB indices (each single-producer / single-consumer; scratch is writer-private)
CB_PAGE_STAGE = 0  # page_route / row_split: x pages staged between reader and writer
CB_SCRATCH = 1  # row_split / tile_shift: writer-private gather / merge ring
CB_DIRECT = 2  # tile_shift: source tile of an output tile with shift 0
CB_PAIR = 3  # tile_shift: source tile pair of a shifted output tile (x dtype)
CB_PAIR_CVT = 4  # tile_shift, bfloat8_b x: the pair converted to bfloat16 by compute

REGIME_PAGE_ROUTE = "page_route"
REGIME_ROW_SPLIT = "row_split"
REGIME_TILE_SHIFT = "tile_shift"
REGIME_SEG = "seg"


def canonical_dim(dim, rank):
    return dim + rank if dim < 0 else dim


def split_params(n_d, chunks):
    """S (split size), P (pieces), L_last (last piece length) of a chunk of n_d > 0 elements."""
    S = math.ceil(n_d / chunks)
    P = max(math.ceil(n_d / S), 1)
    return S, P, n_d - S * (P - 1)


def _round_up(v, m):
    return -(-v // m) * m


def tile_axis(rank, d):
    """'H' / 'W' when the cut dim d is a tile axis of a TILE tensor, else None (batch dim)."""
    if rank == 1 or d == rank - 1:
        return "W"
    if d == rank - 2:
        return "H"
    return None


def page_grid(shape, layout, d, n_pin=1):
    """Page grid of a tensor and the page-grid index of logical dim d.

    TILE: shape[:-2] + [Ht, Wt] (rank 1 -> [1, Wt]). ROW_MAJOR: shape[:-1] + [n_pin], n_pin =
    pages per row (1 unless width/block sharded). Page ids run row-major over the grid.
    """
    shape = [int(v) for v in shape]
    r = len(shape)
    if layout == ttnn.TILE_LAYOUT:
        if r == 1:
            return [1, math.ceil(shape[0] / TILE_HW)], 1
        return shape[:-2] + [math.ceil(shape[-2] / TILE_HW), math.ceil(shape[-1] / TILE_HW)], d
    return shape[:-1] + [n_pin], d


def geometry(shape, chunks, d, layout=ttnn.TILE_LAYOUT, n_pin=1):
    """Page-route geometry of chunking `shape` along canonical dim d (pieces start on page
    boundaries). Returns A, total_pages, outer, A_d, inner, T, S, P, lt_last."""
    shape = [int(v) for v in shape]
    A, dp = page_grid(shape, layout, d, n_pin)
    S, P, _ = split_params(shape[d], chunks)
    if layout == ttnn.TILE_LAYOUT and tile_axis(len(shape), d) is not None:
        assert P == 1 or S % TILE_HW == 0, "tile_aligned cut expected"
        T = S // TILE_HW
    else:
        T = S
    A_d = A[dp]
    return {
        "A": A,
        "total_pages": math.prod(A),
        "outer": math.prod(A[:dp]),
        "A_d": A_d,
        "inner": math.prod(A[dp + 1 :]),
        "T": T,
        "S": S,
        "P": P,
        "lt_last": A_d - (P - 1) * T,
    }


def _tile_padded(shape, layout):
    """Shape with the tile axes rounded up to whole tiles for TILE (rank 1: the last dim only)."""
    shape = [int(v) for v in shape]
    if layout != ttnn.TILE_LAYOUT:
        return shape
    n = min(2, len(shape))
    return shape[:-n] + [_round_up(v, TILE_HW) for v in shape[-n:]]


def _piece_nd_memory_config(mem_cfg, x_shape, piece_shape, layout):
    """ND-only sharded x (no 2D shard spec): ttnn.chunk keeps x's grid / orientation /
    distribution and re-derives every dim of the shard from the piece's own shape:
    shard_i = ceil(piece_i / n_i), n_i = ceil(x_i / x_shard_i) shards of x along dim i
    (padded extents for TILE, the tile axes rounded up to the tile)."""
    nd = mem_cfg.nd_shard_spec
    x_pad = _tile_padded(x_shape, layout)
    p_pad = _tile_padded(piece_shape, layout)
    r = len(x_pad)
    x_shard = [int(v) for v in nd.shard_shape]
    x_shard = [1] * (r - len(x_shard)) + x_shard  # right-aligned
    n_tile_axes = min(2, r) if layout == ttnn.TILE_LAYOUT else 0
    shard = []
    for i in range(r):
        n_i = max(1, math.ceil(x_pad[i] / x_shard[i]))
        v = max(1, math.ceil(p_pad[i] / n_i))
        if i >= r - n_tile_axes:
            v = _round_up(v, TILE_HW)
        shard.append(v)
    shard = shard[r - len(nd.shard_shape) :] if len(nd.shard_shape) < r else shard
    spec = ttnn.NdShardSpec(ttnn.Shape(shard), nd.grid, nd.orientation, nd.shard_distribution_strategy)
    return ttnn.MemoryConfig(mem_cfg.buffer_type, spec)


def piece_memory_config(mem_cfg, piece_shape, layout, x_shape=None):
    """Memory config of a piece: interleaved -> x's; sharded -> same grid / strategy /
    orientation with the shard re-derived for the piece (ceil(extent / cores along the sharded
    axis), rounded up to the tile for TILE) — what ttnn.chunk returns. An ND-only sharded x
    re-derives its ND shard per dim (_piece_nd_memory_config)."""
    if not mem_cfg.is_sharded():
        return mem_cfg
    spec = mem_cfg.shard_spec
    if spec is None:
        return _piece_nd_memory_config(mem_cfg, x_shape, piece_shape, layout)
    shape = [int(v) for v in piece_shape]
    if layout == ttnn.TILE_LAYOUT:
        shape = (
            shape[:-2] + [_round_up(v, TILE_HW) for v in shape[-2:]]
            if len(shape) >= 2
            else [_round_up(shape[0], TILE_HW)]
        )
        if len(shape) == 1:
            shape = [TILE_HW] + shape
        align = TILE_HW
    else:
        align = 1
    height = math.prod(shape[:-1]) if len(shape) > 1 else 1
    width = shape[-1]
    grid = spec.grid
    n = grid.num_cores()
    bb = grid.bounding_box()
    nx = bb.end.x - bb.start.x + 1
    ny = bb.end.y - bb.start.y + 1
    lay = mem_cfg.memory_layout
    if lay == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        shard = [_round_up(math.ceil(height / n), align), width]
    elif lay == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        shard = [height, _round_up(math.ceil(width / n), align)]
    else:
        rows, cols = (ny, nx) if spec.orientation == ttnn.ShardOrientation.ROW_MAJOR else (nx, ny)
        shard = [_round_up(math.ceil(height / rows), align), _round_up(math.ceil(width / cols), align)]
    return ttnn.MemoryConfig(lay, mem_cfg.buffer_type, ttnn.ShardSpec(grid, shard, spec.orientation))


def plan_chunk(input_tensor, chunks, d):
    """Regime + piece specs (shape, dtype, memory config) of chunking x along canonical dim d.

    Raises RuntimeError where ttnn.chunk itself fails (see g6_chunk.validate)."""
    shape = [int(v) for v in input_tensor.shape]
    r = len(shape)
    layout = input_tensor.layout
    dtype = input_tensor.dtype
    mem_cfg = input_tensor.memory_config()
    S, P, L_last = split_params(shape[d], chunks)

    convert = False
    all_pairs = False
    if layout == ttnn.TILE_LAYOUT and r == 1 and dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint8):
        # ttnn.chunk routes every rank-1 TILE piece through untilize/tilize: bfloat8_b pieces
        # come back bfloat16 (even at a tile-aligned start), bfloat4_b / uint8 fail.
        if dtype != ttnn.bfloat8_b:
            raise RuntimeError(f"g6_chunk: a rank-1 {dtype} TILE tensor (ttnn.chunk: unsupported)")
        regime, convert, all_pairs = REGIME_TILE_SHIFT, True, True
    elif layout == ttnn.TILE_LAYOUT:
        axis = tile_axis(r, d)
        if axis is None or P == 1 or S % TILE_HW == 0:
            regime = REGIME_PAGE_ROUTE
        else:
            if mem_cfg.is_sharded():
                raise RuntimeError("g6_chunk: a sharded TILE tensor cut inside a tile (ttnn.chunk: shard alignment)")
            if dtype in (ttnn.bfloat4_b, ttnn.uint8):
                raise RuntimeError(f"g6_chunk: a {dtype} TILE tensor cut inside a tile (ttnn.chunk: unsupported)")
            regime = REGIME_TILE_SHIFT
            convert = dtype == ttnn.bfloat8_b
    else:
        regime = REGIME_PAGE_ROUTE if d < r - 1 else REGIME_ROW_SPLIT

    pieces = []
    for k in range(P):
        piece_shape = list(shape)
        piece_shape[d] = S if k < P - 1 else L_last
        piece_dtype = ttnn.bfloat16 if (convert and (all_pairs or (k * S) % TILE_HW != 0)) else dtype
        pieces.append((piece_shape, piece_dtype, piece_memory_config(mem_cfg, piece_shape, layout, shape)))
    return {
        "regime": regime,
        "S": S,
        "P": P,
        "L_last": L_last,
        "convert": convert,
        "all_pairs": all_pairs,
        "pieces": pieces,
    }


def plan_work(total_pages, grid):
    """Work distribution + effective block knobs (single source of truth for every knob)."""
    (num_cores, all_cores, group_1, group_2, pages_g1, pages_g2) = ttnn.split_work_to_cores(
        grid, total_pages, row_wise=True
    )
    core_pages_max = max(pages_g1, pages_g2)
    # Clamp so a core gets >= CB_DEPTH_BLOCKS blocks: reads of block i+1 overlap writes of block i
    # even when the core's range is short (Refinement 2: a one-block core serializes read/write).
    block_tiles = max(1, min(BLOCK_TILES, -(-core_pages_max // CB_DEPTH_BLOCKS)))
    return {
        "num_cores": num_cores,
        "all_cores": all_cores,
        "group_1": group_1,
        "group_2": group_2,
        "pages_g1": pages_g1,
        "pages_g2": pages_g2,
        "core_pages_max": core_pages_max,
        "block_tiles": block_tiles,
        "cb_depth_blocks": CB_DEPTH_BLOCKS,
        "bank_stagger": BANK_STAGGER,
        "write_rot": WRITE_BLOCK_ROTATE if WRITE_BLOCK_ROTATE < block_tiles else 0,
    }


def work_grid(input_tensor):
    """Cores a program spans: an L1-sharded x's own shard cores (its pages are local there, and
    the pieces' shards land on the same cores), else the full compute grid."""
    mem_cfg = input_tensor.memory_config()
    if mem_cfg.is_sharded() and mem_cfg.buffer_type == ttnn.BufferType.L1 and mem_cfg.shard_spec is not None:
        return mem_cfg.shard_spec.grid
    return input_tensor.device().compute_with_storage_grid_size()


def _core_ranges(work, grid):
    """[(core, start, count)] in split_work_to_cores' row-wise order."""
    n_g1 = work["group_1"].num_cores()
    if isinstance(grid, ttnn.CoreRangeSet):
        cores = ttnn.corerange_to_cores(grid, work["num_cores"], True)
    else:
        cores = ttnn.grid_to_cores(work["num_cores"], grid.x, grid.y, True)
    out, start = [], 0
    for idx, core in enumerate(cores):
        count = work["pages_g1"] if idx < n_g1 else work["pages_g2"]
        out.append((core, start, count))
        start += count
    return out


def walk_rotation(core_idx, start_page, core_pages, num_banks, enabled):
    """Pages to skip into [start_page, start_page + core_pages) before wrapping, so the
    core's first page lands on bank core_idx % num_banks (interleaved page p -> bank p % nb)."""
    if not enabled or core_pages == 0:
        return 0
    return ((core_idx - start_page) % num_banks) % core_pages


def _dm_config(default_cls, processor, noc_name):
    if noc_name is None:
        return default_cls()
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=getattr(ttnn.NOC, noc_name))


def l1_footprint_bytes(block_tiles, cb_depth_blocks, page_size):
    return cb_depth_blocks * block_tiles * page_size


def _cb(index, n_pages, page_size, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=n_pages * page_size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def _accessor_ct(tensor):
    return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())


def _check_footprint(cbs):
    total = sum(cb.total_size for cb in cbs)
    if total > L1_BUDGET_BYTES:
        raise RuntimeError(f"g6_chunk: L1 footprint {total} B exceeds {L1_BUDGET_BYTES} B")


class CachedProgram:
    """Shape-only parts of the program; buffer addresses are patched on every call.

    windows (windowed writer, P > MAX_PIECES): [(core, base_args, k0, k1)] — the writer's
    per-core args are rebuilt per call as base_args + [k0] + addresses of pieces k0..k1."""

    def __init__(self, kernels, reader_kernel, writer_kernel, cbs, P, windows=None):
        self.kernels = kernels
        self.reader_kernel = reader_kernel
        self.writer_kernel = writer_kernel
        self.cbs = cbs
        self.P = P
        self.windows = windows

    def descriptor(self, input_tensor, pieces):
        assert len(pieces) == self.P
        self.reader_kernel.common_runtime_args = [input_tensor.buffer_address()]
        addrs = [p.buffer_address() for p in pieces]
        if self.windows is None:
            self.writer_kernel.common_runtime_args = addrs
        else:
            rt = ttnn.RuntimeArgs()
            for core, base, k0, k1 in self.windows:
                rt[core.x][core.y] = base + [k0] + addrs[k0 : k1 + 1]
            self.writer_kernel.runtime_args = rt
        return ttnn.ProgramDescriptor(kernels=self.kernels, semaphores=[], cbs=self.cbs)


def piece_windows(ranges, units_main, P):
    """Windowed writer: [(core, [g_start, g_count], k0, k1)] — the contiguous piece range a
    core's piece-major unit range touches (units_main units per piece k < P-1)."""
    windows = []
    for core, g0, n in ranges:
        k0 = min(g0 // units_main, P - 1)
        k1 = min((g0 + max(n, 1) - 1) // units_main, P - 1)
        if (k1 - k0 + 1) + 3 + RT_ARG_RESERVE > RT_ARG_BUDGET:
            raise RuntimeError(f"g6_chunk: a core's piece window {k1 - k0 + 1} exceeds the runtime-arg budget")
        windows.append((core, [g0, n], k0, k1))
    return windows


def _rows_oversized(input_tensor, pieces, regime):
    """True when staging whole ROW_MAJOR rows (page_route / row_split at one row per block)
    cannot fit the L1 budget -> the seg regime streams the rows in chunks instead."""
    shape = [int(v) for v in input_tensor.shape]
    n_pin = _n_pin(input_tensor, shape)
    stage = CB_DEPTH_BLOCKS * n_pin * input_tensor.buffer_aligned_page_size()
    x_page = (input_tensor.buffer_page_size(), input_tensor.buffer_aligned_page_size())
    if regime == REGIME_ROW_SPLIT or any(
        (p.buffer_page_size(), p.buffer_aligned_page_size()) != x_page for p in pieces
    ):
        stage += SCRATCH_SLOTS * _round_up(max(p.buffer_page_size() for p in pieces), 16)
    return stage > L1_BUDGET_BYTES


def _n_pin(input_tensor, shape):
    """Pages per row of a ROW_MAJOR tensor (1 unless width/block sharded)."""
    rows = math.prod(shape[:-1]) if len(shape) > 1 else 1
    return max(1, input_tensor.buffer_num_pages() // max(rows, 1))


def build_program(input_tensor, pieces, chunks, d, grid=None, plan=None) -> CachedProgram:
    if grid is None:
        grid = work_grid(input_tensor)
    if plan is None:
        plan = plan_chunk(input_tensor, chunks, d)
    regime = plan["regime"]
    windowed = plan["P"] > MAX_PIECES
    if input_tensor.layout != ttnn.TILE_LAYOUT and (windowed or _rows_oversized(input_tensor, pieces, regime)):
        return _build_seg(input_tensor, pieces, chunks, d, grid, regime == REGIME_ROW_SPLIT, windowed)
    if regime == REGIME_ROW_SPLIT:
        return _build_row_split(input_tensor, pieces, chunks, d, grid)
    if regime == REGIME_TILE_SHIFT:
        return _build_tile_shift(input_tensor, pieces, chunks, d, grid, plan["all_pairs"], windowed=windowed)
    if windowed:
        # TILE page_route above MAX_PIECES: the tile_shift kernels walk it piece-major (every
        # output tile is a shift-0 direct copy), so each core touches a contiguous piece window.
        return _build_tile_shift(input_tensor, pieces, chunks, d, grid, route=True, windowed=True)
    return _build_page_route(input_tensor, pieces, chunks, d, grid)


def _reader_kernel(input_tensor, cores, block_pages, page_size, reader_rt):
    reader_ct = [CB_PAGE_STAGE, block_pages, page_size] + _accessor_ct(input_tensor)
    return ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_chunk_reader.cpp"),
        core_ranges=cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=_dm_config(ttnn.ReaderConfigDescriptor, ttnn.DataMovementProcessor.RISCV_1, READER_NOC),
    )


def _build_page_route(input_tensor, pieces, chunks, d, grid) -> CachedProgram:
    """Regime page_route: every piece boundary is a page boundary -> pure page permutation."""
    device = input_tensor.device()
    shape = [int(v) for v in input_tensor.shape]
    layout = input_tensor.layout
    n_pin = _n_pin(input_tensor, shape) if layout != ttnn.TILE_LAYOUT else 1
    geo = geometry(shape, chunks, d, layout, n_pin)
    assert geo["P"] == len(pieces)
    if not input_tensor.memory_config().is_sharded():
        assert geo["total_pages"] == input_tensor.buffer_num_pages(), "page grid disagrees with x's buffer"
    work = plan_work(geo["total_pages"], grid)

    page_size = input_tensor.buffer_aligned_page_size()
    if layout != ttnn.TILE_LAYOUT and any(
        (p.buffer_page_size(), p.buffer_aligned_page_size()) != (input_tensor.buffer_page_size(), page_size)
        for p in pieces
    ):
        # ND-sharded RM: the pieces page their rows differently from x -> whole-row route mode.
        return _build_row_split(input_tensor, pieces, chunks, d, grid, cut_last=False)
    for p in pieces:
        assert p.buffer_aligned_page_size() == page_size, "pieces must share x's page size"

    block_tiles = work["block_tiles"]
    all_cores = work["all_cores"]
    cbs = [_cb(CB_PAGE_STAGE, work["cb_depth_blocks"] * block_tiles, page_size, input_tensor.dtype, all_cores)]
    _check_footprint(cbs)

    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for idx, (core, start_page, core_pages) in enumerate(_core_ranges(work, grid)):
        rot = walk_rotation(idx, start_page, core_pages, num_banks, work["bank_stagger"])
        reader_rt[core.x][core.y] = [start_page, core_pages, rot]
        writer_rt[core.x][core.y] = [start_page, core_pages, rot]

    writer_ct = [
        CB_PAGE_STAGE,
        block_tiles,
        geo["inner"],
        geo["A_d"],
        geo["T"],
        geo["P"],
        geo["lt_last"],
        work["write_rot"],
        page_size,
    ]
    writer_ct += _accessor_ct(pieces[0]) + _accessor_ct(pieces[-1])

    reader_kernel = _reader_kernel(input_tensor, all_cores, block_tiles, page_size, reader_rt)
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_chunk_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * geo["P"],
        config=_dm_config(ttnn.WriterConfigDescriptor, ttnn.DataMovementProcessor.RISCV_0, WRITER_NOC),
    )
    return CachedProgram([reader_kernel, writer_kernel], reader_kernel, writer_kernel, cbs, geo["P"])


def _build_row_split(input_tensor, pieces, chunks, d, grid, cut_last=True) -> CachedProgram:
    """Regime row_split: ROW_MAJOR x cut along its last dim -> every row fans out into P segments.
    cut_last=False (route mode): x cut on a dim d < rank-1 whose pieces page rows differently
    from x -> every row is one whole-row segment of one piece."""
    shape = [int(v) for v in input_tensor.shape]
    S, P, L_last = split_params(shape[d], chunks)
    assert P == len(pieces)
    es = input_tensor.element_size()
    rows = math.prod(shape[:-1]) if len(shape) > 1 else 1
    n_pin = _n_pin(input_tensor, shape)
    pw_in = input_tensor.buffer_page_size() // es
    in_stride = input_tensor.buffer_aligned_page_size()

    def piece_pages(p):
        p_rows = math.prod([int(v) for v in p.shape][:-1]) if len(p.shape) > 1 else 1
        return p.buffer_page_size() // es, max(1, p.buffer_num_pages() // max(p_rows, 1)), p.buffer_aligned_page_size()

    pw_main, np_main, page_main = piece_pages(pieces[0])
    pw_last, np_last, page_last = piece_pages(pieces[-1])

    work = plan_work(rows, grid)
    row_bytes = n_pin * in_stride
    block_rows = max(1, min(work["core_pages_max"], ROW_BLOCK_BYTES // row_bytes))
    depth = work["cb_depth_blocks"]
    scratch_stride = _round_up(max(pw_main, pw_last) * es, 16)
    all_cores = work["all_cores"]
    cbs = [
        _cb(CB_PAGE_STAGE, depth * block_rows * n_pin, in_stride, input_tensor.dtype, all_cores),
        _cb(CB_SCRATCH, SCRATCH_SLOTS, scratch_stride, input_tensor.dtype, all_cores),
    ]
    _check_footprint(cbs)

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for core, start_row, num_rows in _core_ranges(work, grid):
        reader_rt[core.x][core.y] = [start_row * n_pin, num_rows * n_pin, 0]
        writer_rt[core.x][core.y] = [start_row, num_rows]

    writer_ct = [
        CB_PAGE_STAGE,
        CB_SCRATCH,
        block_rows,
        n_pin,
        pw_in,
        es,
        in_stride,
        S,
        P,
        L_last,
        pw_main,
        np_main,
        pw_last,
        np_last,
        page_main,
        page_last,
        SCRATCH_SLOTS,
        scratch_stride,
        int(cut_last),
        1 if cut_last else shape[d],
        1 if cut_last else math.prod(shape[d + 1 : -1]),
        shape[-1],
    ]
    writer_ct += _accessor_ct(pieces[0]) + _accessor_ct(pieces[-1])

    reader_kernel = _reader_kernel(input_tensor, all_cores, block_rows * n_pin, in_stride, reader_rt)
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_chunk_writer_rows.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * P,
        config=_dm_config(ttnn.WriterConfigDescriptor, ttnn.DataMovementProcessor.RISCV_0, WRITER_NOC),
    )
    return CachedProgram([reader_kernel, writer_kernel], reader_kernel, writer_kernel, cbs, P)


def shift_geometry(shape, chunks, d):
    """Output-tile geometry of regime tile_shift (cut on tile axis H or W, inside a tile)."""
    shape = [int(v) for v in shape]
    r = len(shape)
    axis = tile_axis(r, d)
    S, P, L_last = split_params(shape[d], chunks)
    if r == 1:
        batch, Ht, Wt = 1, 1, math.ceil(shape[0] / TILE_HW)
    else:
        batch = math.prod(shape[:-2])
        Ht, Wt = math.ceil(shape[-2] / TILE_HW), math.ceil(shape[-1] / TILE_HW)
    if axis == "H":
        outer, A_d, inner = batch, Ht, Wt
    else:
        outer, A_d, inner = batch * Ht, Wt, 1
    lt_main, lt_last = math.ceil(S / TILE_HW), math.ceil(L_last / TILE_HW)
    return {
        "axis": 0 if axis == "H" else 1,
        "outer": outer,
        "A_d": A_d,
        "inner": inner,
        "S": S,
        "P": P,
        "lt_main": lt_main,
        "lt_last": lt_last,
        "tiles_main": outer * lt_main * inner,
        "total": outer * inner * ((P - 1) * lt_main + lt_last),
    }


def shift_blocks(geo, g_start, g_count, block_tiles, all_pairs=False):
    """The (pair?, extent) block sequence a core walks — mirrors ShiftCursor::block_end."""
    blocks, g, g_end = [], g_start, g_start + g_count
    while g < g_end:
        k = min(g // geo["tiles_main"], geo["P"] - 1)
        e = g + block_tiles
        if k < geo["P"] - 1:
            e = min(e, (k + 1) * geo["tiles_main"])
        e = min(e, g_end)
        blocks.append((all_pairs or (k * geo["S"]) % TILE_HW != 0, e - g))
        g = e
    return blocks


def route_shift_geometry(shape, chunks, d):
    """A tile-aligned TILE cut (page_route) in tile_shift form: S counted in tiles * 32 so every
    output tile has shift 0 and maps to source tile k*T + t (piece-major walk)."""
    geo = geometry(shape, chunks, d, ttnn.TILE_LAYOUT)
    T = geo["T"]
    return {
        "axis": 0,
        "outer": geo["outer"],
        "A_d": geo["A_d"],
        "inner": geo["inner"],
        "S": T * TILE_HW,
        "P": geo["P"],
        "lt_main": T,
        "lt_last": geo["lt_last"],
        "tiles_main": geo["outer"] * T * geo["inner"],
        "total": geo["total_pages"],
    }


def _build_tile_shift(
    input_tensor, pieces, chunks, d, grid, all_pairs=False, route=False, windowed=False
) -> CachedProgram:
    """Regime tile_shift: TILE x cut inside a tile -> each shifted output tile is merged from 2
    source tiles by the writer (bfloat8_b sources converted to bfloat16 by compute first).
    route=True: a tile-aligned cut walked piece-major (all direct copies; windowed calls)."""
    shape = [int(v) for v in input_tensor.shape]
    geo = route_shift_geometry(shape, chunks, d) if route else shift_geometry(shape, chunks, d)
    P = geo["P"]
    assert P == len(pieces)
    dtype = input_tensor.dtype
    convert = dtype == ttnn.bfloat8_b and not route
    shift_dtype = ttnn.bfloat16 if convert else dtype
    in_tile = input_tensor.buffer_aligned_page_size()
    shift_tile = TILE_HW * TILE_HW * 2 if convert else in_tile  # bfloat16 tile when converting
    es = 2 if convert else input_tensor.element_size()

    work = plan_work(geo["total"], grid)
    block_tiles = max(1, min(SHIFT_BLOCK_TILES, work["core_pages_max"]))
    depth = work["cb_depth_blocks"]
    all_cores = work["all_cores"]
    cbs = [
        _cb(CB_DIRECT, depth * block_tiles, in_tile, dtype, all_cores),
        _cb(CB_PAIR, depth * 2 * block_tiles, in_tile, dtype, all_cores),
        _cb(CB_SCRATCH, SCRATCH_SLOTS, shift_tile, shift_dtype, all_cores),
    ]
    if convert:
        cbs.append(_cb(CB_PAIR_CVT, depth * 2 * block_tiles, shift_tile, shift_dtype, all_cores))
    _check_footprint(cbs)

    # Two accessor CT sets: shift-0 pieces (x dtype; piece 0 is one) and shifted pieces.
    shifted = [all_pairs or (k * geo["S"]) % TILE_HW != 0 for k in range(P)]
    direct_ct = _accessor_ct(pieces[shifted.index(False)] if False in shifted else pieces[0])
    shift_ct = _accessor_ct(pieces[shifted.index(True)]) if True in shifted else direct_ct
    for k, p in enumerate(pieces):
        if _accessor_ct(p) != (shift_ct if shifted[k] else direct_ct):
            raise RuntimeError("g6_chunk: tile_shift pieces need one accessor layout per shift class")

    ranges = _core_ranges(work, grid)
    windows = piece_windows(ranges, geo["tiles_main"], P) if windowed else None
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    for core, g_start, g_count in ranges:
        reader_rt[core.x][core.y] = [g_start, g_count]
        writer_rt[core.x][core.y] = [g_start, g_count]
        if convert:
            blocks = shift_blocks(geo, g_start, g_count, block_tiles, all_pairs)
            n_pair_blocks = sum(1 for pair, _ in blocks if pair)
            compute_rt[core.x][core.y] = [n_pair_blocks * 2 * block_tiles]

    common = [geo["outer"], geo["inner"], geo["A_d"], geo["S"], P, geo["lt_main"], geo["lt_last"], block_tiles]
    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_chunk_reader_shift.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_DIRECT, CB_PAIR] + common + [int(all_pairs)] + _accessor_ct(input_tensor),
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=_dm_config(ttnn.ReaderConfigDescriptor, ttnn.DataMovementProcessor.RISCV_1, READER_NOC),
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_chunk_writer_shift.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_DIRECT, CB_PAIR_CVT if convert else CB_PAIR, CB_SCRATCH]
        + common
        + [es, geo["axis"], SCRATCH_SLOTS, int(all_pairs), int(windowed)]
        + direct_ct
        + shift_ct,
        runtime_args=writer_rt,
        common_runtime_args=[] if windowed else [0] * P,
        config=_dm_config(ttnn.WriterConfigDescriptor, ttnn.DataMovementProcessor.RISCV_0, WRITER_NOC),
    )
    kernels = [reader_kernel, writer_kernel]
    if convert:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_chunk_compute.cpp"),
                core_ranges=all_cores,
                compile_time_args=[CB_PAIR, CB_PAIR_CVT],
                runtime_args=compute_rt,
                config=ttnn.ComputeConfigDescriptor(),
            )
        )
    return CachedProgram(kernels, reader_kernel, writer_kernel, cbs, P, windows)


def seg_geometry(shape, chunks, d, es, cut_last):
    """Unit geometry of regime seg (see g6_chunk_seg_cursor.hpp)."""
    shape = [int(v) for v in shape]
    S, P, L_last = split_params(shape[d], chunks)
    if cut_last:
        rows = math.prod(shape[:-1]) if len(shape) > 1 else 1
        rows_main, rows_last, width_main, width_last, A_d, inner = rows, rows, S, L_last, 1, 1
    else:
        outer, A_d, inner = math.prod(shape[:d]), shape[d], math.prod(shape[d + 1 : -1])
        rows_main, rows_last = outer * S * inner, outer * L_last * inner
        width_main = width_last = shape[-1]
    cw_bytes = min(SEG_CHUNK_BYTES, _round_up(max(width_main, width_last) * es, NOC_ALIGN))
    cw_e = cw_bytes // es
    nch_main, nch_last = math.ceil(width_main / cw_e), math.ceil(width_last / cw_e)
    return {
        "P": P,
        "S": S,
        "L_last": L_last,
        "cut_last": int(cut_last),
        "A_d": A_d,
        "inner": inner,
        "rows_main": rows_main,
        "rows_last": rows_last,
        "width_main": width_main,
        "width_last": width_last,
        "cw_e": cw_e,
        "cw_bytes": cw_bytes,
        "units_main": rows_main * nch_main,
        "total": (P - 1) * rows_main * nch_main + rows_last * nch_last,
    }


def _build_seg(input_tensor, pieces, chunks, d, grid, cut_last, windowed) -> CachedProgram:
    """Regime seg (Refinement 2b): ROW_MAJOR interleaved x whose rows are too long to stage whole,
    or a ROW_MAJOR call above MAX_PIECES. Units = chunks of piece rows, piece-major; the reader
    reads each chunk's source run from its aligned-down start, the writer realigns and stores it."""
    if input_tensor.memory_config().is_sharded() or any(p.memory_config().is_sharded() for p in pieces):
        raise RuntimeError("g6_chunk: oversized / windowed ROW_MAJOR rows need an interleaved x")
    shape = [int(v) for v in input_tensor.shape]
    es = input_tensor.element_size()
    geo = seg_geometry(shape, chunks, d, es, cut_last)
    P = geo["P"]
    assert P == len(pieces)
    # Read alignment: DRAM 64 B; an L1 x is read at 16 B so a read never runs past its page's
    # aligned end (an L1 buffer may sit at the top of the bank).
    align = NOC_ALIGN if input_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM else 16
    slot_stride = geo["cw_bytes"] + NOC_ALIGN

    work = plan_work(geo["total"], grid)
    depth = work["cb_depth_blocks"]
    block_units = max(1, min(SEG_BLOCK_BYTES // slot_stride, -(-work["core_pages_max"] // depth)))
    all_cores = work["all_cores"]
    cbs = [_cb(CB_PAGE_STAGE, depth * block_units, slot_stride, input_tensor.dtype, all_cores)]
    _check_footprint(cbs)

    ranges = _core_ranges(work, grid)
    windows = piece_windows(ranges, geo["units_main"], P) if windowed else None
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for core, g_start, g_count in ranges:
        reader_rt[core.x][core.y] = [g_start, g_count]
        writer_rt[core.x][core.y] = [g_start, g_count]

    cursor_ct = [
        P,
        geo["S"],
        geo["L_last"],
        geo["cut_last"],
        geo["A_d"],
        geo["inner"],
        geo["rows_main"],
        geo["rows_last"],
        geo["width_main"],
        geo["width_last"],
        geo["cw_e"],
    ]
    head = [CB_PAGE_STAGE, block_units, slot_stride, align, es]
    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_chunk_reader_seg.cpp"),
        core_ranges=all_cores,
        compile_time_args=head + [input_tensor.buffer_aligned_page_size()] + cursor_ct + _accessor_ct(input_tensor),
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=_dm_config(ttnn.ReaderConfigDescriptor, ttnn.DataMovementProcessor.RISCV_1, READER_NOC),
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_chunk_writer_seg.cpp"),
        core_ranges=all_cores,
        compile_time_args=head
        + [pieces[0].buffer_aligned_page_size()]
        + cursor_ct
        + [int(windowed), pieces[-1].buffer_aligned_page_size()]
        + _accessor_ct(pieces[0])
        + _accessor_ct(pieces[-1]),
        runtime_args=writer_rt,
        common_runtime_args=[] if windowed else [0] * P,
        config=_dm_config(ttnn.WriterConfigDescriptor, ttnn.DataMovementProcessor.RISCV_0, WRITER_NOC),
    )
    return CachedProgram([reader_kernel, writer_kernel], reader_kernel, writer_kernel, cbs, P, windows)

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_gather program descriptor: the plan (Blocking Model knobs), CBs, kernels, args.

Every block knob is defined once in G6GatherPlan (computed once per cache key) and every CB
size, trip count and kernel arg is derived from it. Index VALUES never reach the host: the
runtime args carry only buffer addresses and the per-core unit range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# Tile / face geometry constants (not knobs).
TILE_DIM = 32
TILE_ELEMS = TILE_DIM * TILE_DIM
FACE_DIM = 16
FACE_ELEMS = FACE_DIM * FACE_DIM
INDEX_ELEM_BYTES = 4  # uint32 (the default index element size; uint16 is 2)

# BB-05: L1 the op may use per core.
L1_BUDGET = 1347776

REGIME_WINDOW_LOOKUP = "window_lookup"
REGIME_ROW_GROUP_STREAM = "row_group_stream"
_REGIME_CT = {REGIME_WINDOW_LOOKUP: 0, REGIME_ROW_GROUP_STREAM: 1}

# Host knobs (Phase 0 values from op_design.md "Buffer-depth knobs" / "Mechanism caps").
INDEX_DEPTH = 2
WINDOW_DEPTH = 2
X_ROWS_DEPTH = 2
MAX_LOOKUPS_PER_BLOCK = 2048
ROW_GROUP_CHOICES = (32, 16, 8, 4, 2, 1)
# Regime B block extent cap (rows per group when the work quantum is finer than a tile).
MAX_ROWS_PER_GROUP = 8
# Regime B cap on each core's first group (clamped to [Q, R]; >= R disables). A short first read
# starts the select earlier, but measured slower on c3 (fp32 R=8: F=2 38.4 us vs F=R 35.5 us; the
# start-up read is not what binds), so it is parked disabled as a live knob.
FIRST_GROUP_ROWS = 32
# Regime B select split (Refinement 3): share of each group's select slots ((tile, face column)
# pieces, or whole tiles at R = 32) the reader (NCRISC) selects and stores itself, right after
# issuing the next group's reads; each of the NUM_SELECT_TRISCS select TRISCs (UNPACK, PACK) takes
# TRISC_SELECT_SHARE; the writer (BRISC) does the rest. Both 0 = the writer selects all (Phase 0).
READER_SELECT_SHARE = 0.25
TRISC_SELECT_SHARE = 0.25
NUM_SELECT_TRISCS = 2  # must match gen_gather_common.hpp

# CB slots (semantic names; one regime's pair exists per program).
CB_INDEX = 0  # A: cb_index_seg, B: cb_index_rows
CB_X = 1  # A: cb_x_windows, B: cb_x_rows
CB_SELECT_GO = 2  # B with TRISC select: reader -> TRISCs group-landed counter (no data)
CB_SELECT_DONE = 3  # B with TRISC select: TRISC t -> writer counter at CB_SELECT_DONE + t (no data)
SYNC_PAGE_BYTES = 16


@dataclass(frozen=True)
class G6GatherPlan:
    regime: str
    elem_bytes: int
    window_bytes: int
    segment_elems: int  # A: S
    segments_per_block: int  # A
    rows_per_group: int  # B: R (block extent: CB page rows, NoC piece rows)
    row_quantum: int  # B: Q (work-split unit rows, Q | R)
    first_group_rows: int  # B: F, cap on a core's first group (Q <= F <= R; F = R disables)
    reader_select_slots: int  # B: select slots per group the reader owns (writer owns the rest)
    trisc_select_slots: int  # B: select slots per group each select TRISC owns
    index_depth: int
    window_depth: int
    x_rows_depth: int
    num_tile_rows: int
    tensor_w_tiles: int
    tensor_k_tiles: int
    W: int
    K: int
    total_units: int
    num_cores: int
    footprint_bytes: int
    grid: tuple  # cores key: (x, y) of the full grid, or ("crs", json) of a sub_core_grids set
    idx_bytes: int = INDEX_ELEM_BYTES


def select_regime(W, K, e, window_bytes):
    return REGIME_WINDOW_LOOKUP if K * window_bytes <= W * e else REGIME_ROW_GROUP_STREAM


def _footprint_b(R, W, K, e, index_depth=INDEX_DEPTH, x_rows_depth=X_ROWS_DEPTH, ib=INDEX_ELEM_BYTES):
    # W, K: tile-padded extents (the CB pages hold whole tiles' face columns).
    return R * K * ib * index_depth + R * W * e * x_rows_depth


def _effective_depth(depth, max_blocks_per_core):
    """A second buffer only buys overlap when a core has a second block to fetch."""
    return max(1, min(depth, max_blocks_per_core))


def cores_key(device, sub_core_grids=None):
    """Hashable key of the cores a call may use: the full compute grid, or a sub_core_grids set."""
    if sub_core_grids is not None:
        return ("crs", sub_core_grids.to_json())
    grid = device.compute_with_storage_grid_size()
    return (int(grid.x), int(grid.y))


@lru_cache(maxsize=None)
def _split(grid, total_units):
    """split_work_to_cores(row_wise=True) -> (num_cores, all_cores, [(x, y, unit_start, num_units)], max per core)."""
    if grid[0] == "crs":
        cores = ttnn.CoreRangeSet.from_json(grid[1])
    else:
        cores = ttnn.CoreCoord(grid[0], grid[1])
    (num_cores, all_cores, g1, g2, n1, n2) = ttnn.split_work_to_cores(cores, total_units, row_wise=True)
    assignment = []
    start = 0
    for group, per_core in ((g1, n1), (g2, n2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            assignment.append((core.x, core.y, start, per_core))
            start += per_core
    assert start == total_units
    return num_cores, all_cores, tuple(assignment), max(n1, n2)


def _busiest_core_rows(grid, num_tile_rows, R):
    """Regime B balance metric: rows the busiest core selects with Q-row units (ceil(units/cores)*Q).

    Ties go to the larger quantum (row ranges aligned to bigger row blocks).
    """
    total_units = num_tile_rows * (TILE_DIM // R)
    return _split(grid, total_units)[3] * R


@lru_cache(maxsize=None)
def compute_plan(
    x_shape,
    idx_shape,
    e,
    grid,
    window_bytes,
    rows_per_group=None,
    row_quantum=None,
    first_group_rows=None,
    reader_select_slots=None,
    trisc_select_slots=None,
    idx_bytes=INDEX_ELEM_BYTES,
) -> G6GatherPlan:
    """The frozen plan. `rows_per_group` / `row_quantum` / `first_group_rows` / `reader_select_slots`
    force regime B's R / Q / F / reader / TRISC select share (tuning and bench knobs); None = auto."""
    N, C, H, W = x_shape
    K = idx_shape[-1]
    assert window_bytes % 64 == 0, f"gen_gather: DRAM read window {window_bytes} must be a multiple of 64"
    Ht = -(-H // TILE_DIM)
    Wt = -(-W // TILE_DIM)
    Kt = -(-K // TILE_DIM)
    num_tile_rows = N * C * Ht
    ib = idx_bytes
    Wp = Wt * TILE_DIM  # tile-padded extents (CB page geometry); W, K stay logical (clamp, regime)
    Kp = Kt * TILE_DIM
    if num_tile_rows * Wt >= 2**32 or num_tile_rows * Kt >= 2**32:
        raise ValueError("gen_gather: page id range exceeds uint32")
    regime = select_regime(W, K, e, window_bytes)
    # A piece of R_min face rows is a whole DRAM read window for both x and the index.
    R_min = max(1, window_bytes // (FACE_DIM * min(e, ib)))
    fits = [r for r in ROW_GROUP_CHOICES if r >= R_min and _footprint_b(r, Wp, Kp, e, ib=ib) <= L1_BUDGET]
    if regime == REGIME_ROW_GROUP_STREAM and not fits and rows_per_group is None:
        # Rows too wide to keep R_min of them resident: look each element up in its own window.
        regime = REGIME_WINDOW_LOOKUP

    if regime == REGIME_WINDOW_LOOKUP:
        S = max(FACE_DIM, window_bytes // e)
        assert FACE_ELEMS % S == 0, "gen_gather: a segment must lie within one face"
        total_units = num_tile_rows * Kt * (TILE_ELEMS // S)
        num_cores, _, _, max_per_core = _split(grid, total_units)
        spb = max(1, min(max_per_core, MAX_LOOKUPS_PER_BLOCK // S))
        max_blocks = -(-max_per_core // spb)
        index_depth = _effective_depth(INDEX_DEPTH, max_blocks)
        window_depth = _effective_depth(WINDOW_DEPTH, max_blocks)
        x_rows_depth = 0
        footprint = spb * S * (ib * index_depth + window_bytes * window_depth)
        R = 0
        Q = 0
        F = 0
        reader_slots = 0
        trisc_slots = 0
    else:
        S = 0
        spb = 0
        if not fits:
            raise ValueError(
                f"gen_gather: row group of {R_min} rows ({_footprint_b(R_min, Wp, Kp, e, ib=ib)} B) exceeds the L1 bound {L1_BUDGET} B"
            )
        # Block extent R (CB page rows, NoC piece rows) and work quantum Q (balance) are separate
        # knobs, Q | R. A whole-tile quantum implies a whole-tile group (R = Q = 32).
        if rows_per_group is not None:
            assert rows_per_group in fits, f"gen_gather: rows_per_group {rows_per_group} not in {fits}"
        if rows_per_group == TILE_DIM:
            q_choices = [TILE_DIM]
        else:
            q_choices = [q for q in fits if rows_per_group is None or q <= rows_per_group]
        if row_quantum is not None:
            assert row_quantum in q_choices, f"gen_gather: row_quantum {row_quantum} not in {q_choices}"
            Q = row_quantum
        else:
            # The writer's per-row select is the critical path: minimize the busiest core's rows.
            Q = min(q_choices, key=lambda q: (_busiest_core_rows(grid, num_tile_rows, q), -q))
        if Q == TILE_DIM:
            R = TILE_DIM
        elif rows_per_group is not None:
            R = rows_per_group
        else:
            R = max(r for r in fits if Q <= r <= min(FACE_DIM, MAX_ROWS_PER_GROUP))
        F = FIRST_GROUP_ROWS if first_group_rows is None else first_group_rows
        F = R if R == TILE_DIM else max(Q, min(R, F))
        assert F % Q == 0, f"gen_gather: first_group_rows {F} must be a multiple of row_quantum {Q}"
        total_units = num_tile_rows * (TILE_DIM // Q)
        num_cores, _, _, max_per_core = _split(grid, total_units)
        # Groups never cross an R-aligned row: a range of max_rows rows spans at most this many.
        max_groups = -(-(max_per_core * Q) // R) + (1 if R > Q else 0) + (1 if F < R else 0)
        index_depth = _effective_depth(INDEX_DEPTH, max_groups)
        x_rows_depth = _effective_depth(X_ROWS_DEPTH, max_groups)
        window_depth = 0
        num_slots = Kt if R == TILE_DIM else 2 * Kt
        reader_slots = (
            int(round(num_slots * READER_SELECT_SHARE)) if reader_select_slots is None else reader_select_slots
        )
        trisc_slots = int(round(num_slots * TRISC_SELECT_SHARE)) if trisc_select_slots is None else trisc_select_slots
        assert (
            reader_slots >= 0 and trisc_slots >= 0 and reader_slots + NUM_SELECT_TRISCS * trisc_slots <= num_slots
        ), f"gen_gather: select split reader {reader_slots} + {NUM_SELECT_TRISCS} x TRISC {trisc_slots} > {num_slots} slots"
        # The TRISCs locate group g's pages as g % depth of both CBs.
        assert index_depth == x_rows_depth
        footprint = _footprint_b(R, Wp, Kp, e, index_depth, x_rows_depth, ib)

    if footprint > L1_BUDGET:
        raise ValueError(f"gen_gather: L1 footprint {footprint} B exceeds the bound {L1_BUDGET} B")

    return G6GatherPlan(
        regime=regime,
        elem_bytes=e,
        window_bytes=window_bytes,
        segment_elems=S,
        segments_per_block=spb,
        rows_per_group=R,
        row_quantum=Q,
        first_group_rows=F,
        reader_select_slots=reader_slots,
        trisc_select_slots=trisc_slots,
        index_depth=index_depth,
        window_depth=window_depth,
        x_rows_depth=x_rows_depth,
        num_tile_rows=num_tile_rows,
        tensor_w_tiles=Wt,
        tensor_k_tiles=Kt,
        W=W,
        K=K,
        total_units=total_units,
        num_cores=num_cores,
        footprint_bytes=footprint,
        grid=grid,
        idx_bytes=ib,
    )


def _cb(index, page_size, num_pages, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=page_size * num_pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


# BB-07: the program description is built once per call signature. The cache key is the frozen
# plan (shapes, element size, grid, alignment -> every CT arg, CB and core range) plus the dtype
# (CB data format); index dtype/layout and the DRAM-interleaved placement of all three tensors are
# fixed by validate(). On a hit only the three buffer addresses in the runtime args are rewritten.
_DESCRIPTOR_CACHE = {}

# Runtime-arg slots that carry buffer addresses (the only per-call values).
_READER_X_ADDR, _READER_IDX_ADDR, _READER_OUT_ADDR = 0, 1, 4
_WRITER_OUT_ADDR = 0


def _build_program_descriptor(plan: G6GatherPlan, x, index, out) -> ttnn.ProgramDescriptor:
    _, all_cores, assignment, _ = _split(plan.grid, plan.total_units)
    e = plan.elem_bytes

    if plan.regime == REGIME_WINDOW_LOOKUP:
        S = plan.segment_elems
        cbs = [
            _cb(CB_INDEX, S * plan.idx_bytes, plan.segments_per_block * plan.index_depth, index.dtype, all_cores),
            _cb(CB_X, S * plan.window_bytes, plan.segments_per_block * plan.window_depth, x.dtype, all_cores),
        ]
    else:
        R = plan.rows_per_group
        cbs = [
            _cb(
                CB_INDEX, R * plan.tensor_k_tiles * TILE_DIM * plan.idx_bytes, plan.index_depth, index.dtype, all_cores
            ),
            _cb(CB_X, R * plan.tensor_w_tiles * TILE_DIM * e, plan.x_rows_depth, x.dtype, all_cores),
        ]
        if plan.trisc_select_slots > 0:
            for cb_id in [CB_SELECT_GO] + [CB_SELECT_DONE + t for t in range(NUM_SELECT_TRISCS)]:
                cbs.append(_cb(cb_id, SYNC_PAGE_BYTES, plan.x_rows_depth, ttnn.uint32, all_cores))

    common_ct = [
        _REGIME_CT[plan.regime],
        CB_INDEX,
        CB_X,
        e,
        plan.window_bytes,
        plan.segment_elems,
        plan.segments_per_block,
        plan.rows_per_group,
        plan.tensor_w_tiles,
        plan.tensor_k_tiles,
        plan.W,
        plan.row_quantum,
        plan.first_group_rows,
        plan.reader_select_slots,
        plan.x_rows_depth,
        plan.trisc_select_slots,
        CB_SELECT_GO,
        CB_SELECT_DONE,
        plan.idx_bytes,
    ]
    reader_ct = list(common_ct)
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer_ct = list(common_ct)
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    select_rt = ttnn.RuntimeArgs()
    for cx, cy, start, count in assignment:
        reader_rt[cx][cy] = [0, 0, start, count, 0]  # addresses patched per call
        writer_rt[cx][cy] = [0, start, count]
        select_rt[cx][cy] = [start, count]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_gather_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_gather_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    kernels = [reader, writer]
    if plan.trisc_select_slots > 0:
        # Integer select on the UNPACK/PACK TRISCs; no FPU/unpacker/packer use (no compute config).
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "gen_gather_select_trisc.cpp"),
                core_ranges=all_cores,
                compile_time_args=list(common_ct),
                runtime_args=select_rt,
                config=ttnn.ComputeConfigDescriptor(),
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def create_program_descriptor(plan: G6GatherPlan, x, index, out) -> ttnn.ProgramDescriptor:
    """The cached descriptor of (plan, dtype) with this call's buffer addresses patched in."""
    # The accessor CT args (DRAM vs L1 interleaved) and the CB formats complete the key.
    key = (plan, x.dtype, index.dtype, _placement(x), _placement(index), _placement(out))
    cached = _DESCRIPTOR_CACHE.get(key)
    if cached is None:
        pd = _build_program_descriptor(plan, x, index, out)
        reader_args = pd.kernels[0].runtime_args
        writer_args = pd.kernels[1].runtime_args
        cores = [(cx, cy) for cx, cy, _, _ in _split(plan.grid, plan.total_units)[2]]
        cached = (pd, [(reader_args[cx][cy], writer_args[cx][cy]) for cx, cy in cores])
        _DESCRIPTOR_CACHE[key] = cached
    pd, per_core_args = cached
    x_addr = x.buffer_address()
    idx_addr = index.buffer_address()
    out_addr = out.buffer_address()
    for r_args, w_args in per_core_args:
        r_args[_READER_X_ADDR] = x_addr
        r_args[_READER_IDX_ADDR] = idx_addr
        r_args[_READER_OUT_ADDR] = out_addr
        w_args[_WRITER_OUT_ADDR] = out_addr
    return pd


def _placement(t):
    mc = t.memory_config()
    return (mc.memory_layout, mc.buffer_type)


# ---------------------------------------------------------------------------
# Generic path "element_window" (Refinement 4): any rank / dim / layout / placement
# ---------------------------------------------------------------------------

REGIME_ELEMENT_WINDOW = "element_window"
REGIME_SLAB_SELECT = "slab_select"
DIM_W, DIM_H, DIM_B = 0, 1, 2
MAX_DIGITS = 8  # must match gen_gather_generic_common.hpp (rank <= 8)
GENERIC_DEPTH = 2  # CB pages (units in flight) for the index and window CBs
SLAB_DEPTH = 2  # resident slabs (the next one loads while the current is selected from)
RM_CHUNK_ELEMS = 1024  # ROW_MAJOR unit: max elements of one row chunk (one CB page)
RM_CHUNK_MIN = 32  # smallest chunk the slab mode shrinks to before falling back to windows
# Slab mode, ROW_MAJOR: chunk giving every core ~SLAB_UNITS_PER_CORE units, so each unit's select
# overlaps the next unit's index read and the busiest core is within one small unit of the mean
# (Perf 1, select_fast: rm_vocab busiest-core select 46.2k -> 10.7k cycles with the batched loop).
SLAB_UNITS_PER_CORE = 4
# Mode-choice cost model (measured on BH, 110 cores): slab bytes at the DRAM stream rate, plus a
# per-element L1 select; or one ~64 B window read per element.
DRAM_BW_TOTAL = 300e9
DRAM_BW_CORE = 25e9
SLAB_SELECT_NS = 10.0
WINDOW_LOOKUP_NS = 276.0
CB_G_INDEX = 0
CB_G_WIN = 1
CB_G_STAGE = 2
CB_G_SLAB = 3
STAGE_ALIGN = 64  # must match g6g::ALIGN


@dataclass(frozen=True)
class G6GatherGenericPlan:
    regime: str  # slab_select | element_window
    tiled: bool
    dim_case: int
    elem_bytes: int
    idx_bytes: int
    window_bytes: int
    unit_elems: int
    x_rm_split: bool
    io_rm_split: bool
    geometry: tuple  # common runtime args 3.. (everything but the three addresses)
    total_units: int
    num_cores: int
    depth: int
    slab_bytes: int
    slab_depth: int
    footprint_bytes: int
    grid: tuple


def _round_up(v, m):
    return -(-v // m) * m


def _generic_pages(unit_elems, ib, e, window_bytes, slab_mode):
    """(index, window, staging) CB page bytes: ALIGN-multiples with ALIGN slack for the kernels'
    rounded page start, a 64 B header in the index page, and ALIGN for the same-low-bits offset of a
    ROW_MAJOR partial page."""
    idx_page = _round_up(unit_elems * ib, STAGE_ALIGN) + 3 * STAGE_ALIGN
    win_page = 0 if slab_mode else _round_up(unit_elems * window_bytes, STAGE_ALIGN) + STAGE_ALIGN
    stage_page = _round_up(unit_elems * e, STAGE_ALIGN) + 2 * STAGE_ALIGN
    return idx_page, win_page, stage_page


def _largest_divisor_at_most(n, cap):
    for d in range(min(n, cap), 0, -1):
        if n % d == 0:
            return d
    return 1


def _rm_chunk(K_o, e, ib, idx_pages, out_pages, cap):
    i_pb, i_ppr = idx_pages[:2]
    o_pb, o_ppr = out_pages[:2]
    if i_ppr > 1 or o_ppr > 1:
        # A chunk never crosses an index or output page: it divides both pages' element counts.
        pe = math.gcd(i_pb // ib if i_ppr > 1 else K_o, o_pb // e if o_ppr > 1 else K_o)
        return _largest_divisor_at_most(pe, cap)
    return max(1, min(cap, K_o))


def compute_generic_plan(
    x_shape, idx_shape, dim, tiled, e, ib, window_bytes, grid, x_pages, idx_pages, out_pages, force_regime=None
):
    """x_shape / idx_shape: logical shapes of equal rank >= 2; dim in [0, rank).

    x_pages / idx_pages / out_pages: (page_bytes, pages_per_row, aligned_page_bytes) of each buffer.
    force_regime: tuning / test knob (slab_select | element_window); None = auto.
    """
    r = len(x_shape)
    nb = r - 2
    assert nb + 2 <= MAX_DIGITS, f"gen_gather: rank {r} > {MAX_DIGITS}"
    ob = list(idx_shape[:nb])
    xb = list(x_shape[:nb])
    H_o, K_o = idx_shape[-2], idx_shape[-1]
    H_i, W_i = x_shape[-2], x_shape[-1]
    D = x_shape[dim]
    dim_case = DIM_W if dim == r - 1 else (DIM_H if dim == r - 2 else DIM_B)
    # Input batch strides (in batch units); the gathered batch dim contributes through the index.
    sb = [0] * nb
    acc = 1
    for k in range(nb - 1, -1, -1):
        sb[k] = acc
        acc *= xb[k]
    stride_d = sb[dim] if dim_case == DIM_B else 0
    if dim_case == DIM_B:
        sb[dim] = 0
    x_pb, x_ppr, x_acc = x_pages
    i_pb, i_ppr, i_acc = idx_pages
    o_pb, o_ppr, o_acc = out_pages
    x_split = (not tiled) and x_ppr > 1
    io_split = (not tiled) and (i_ppr > 1 or o_ppr > 1)
    if tiled:
        Hu_o, Hu_i, Wt_i = -(-H_o // TILE_DIM), -(-H_i // TILE_DIM), -(-W_i // TILE_DIM)
        mul_b = stride_d * Hu_i * Wt_i
        tile_bytes = TILE_ELEMS * e
    else:
        Hu_o, Hu_i, Wt_i = H_o, H_i, 1
        mul_b = stride_d * H_i

    def budget(unit_elems, slab_mode, slab_bytes, depth, slab_depth):
        idx_page, win_page, stage_page = _generic_pages(unit_elems, ib, e, window_bytes, slab_mode)
        return (idx_page + win_page) * depth + stage_page + slab_depth * slab_bytes

    def slab_geometry(unit_elems):
        """(slab_count, slab_stride, slab_bytes, units sharing one slab) or None (no slab form)."""
        if tiled:
            count = {DIM_W: Wt_i, DIM_H: Hu_i, DIM_B: D}[dim_case]
            return count, 0, count * tile_bytes + STAGE_ALIGN
        if x_split:
            return None
        if dim_case == DIM_W:
            return 1, 0, _round_up(W_i * e, STAGE_ALIGN) + STAGE_ALIGN
        count = H_i if dim_case == DIM_H else D
        stride = _round_up(unit_elems * e + window_bytes, STAGE_ALIGN)
        return count, stride, count * stride + STAGE_ALIGN

    # Mode and chunk: the slab mode when its slab fits L1 (two resident if they fit), else windows.
    window_ue = TILE_ELEMS if tiled else _rm_chunk(K_o, e, ib, idx_pages, out_pages, RM_CHUNK_ELEMS)
    unit_elems = window_ue
    regime = REGIME_ELEMENT_WINDOW
    slab_count = slab_stride = slab_bytes = slab_depth = 0
    if force_regime != REGIME_ELEMENT_WINDOW:
        if not tiled:
            rows = 1
            for v in idx_shape[:-1]:
                rows *= v
            max_cores = _split(grid, 1 << 20)[0]
            target = -(-rows * K_o // (max_cores * SLAB_UNITS_PER_CORE))
            cap = max(RM_CHUNK_MIN, min(RM_CHUNK_ELEMS, _round_up(target, RM_CHUNK_MIN)))
            unit_elems = _rm_chunk(K_o, e, ib, idx_pages, out_pages, cap)
        cands = [unit_elems]
        if not tiled and dim_case != DIM_W:
            cands += [c for c in (512, 256, 128, 64, RM_CHUNK_MIN) if c < unit_elems]
            if io_split:
                cands = [c for c in cands if unit_elems % c == 0]
        for ue in cands:
            geo = slab_geometry(ue)
            if geo is None:
                break
            for sd in (SLAB_DEPTH, 1):
                if budget(ue, True, geo[2], GENERIC_DEPTH, sd) <= L1_BUDGET:
                    regime = REGIME_SLAB_SELECT
                    unit_elems = ue
                    slab_count, slab_stride, slab_bytes = geo
                    slab_depth = sd
                    break
            if regime == REGIME_SLAB_SELECT:
                break
        if regime != REGIME_SLAB_SELECT:
            unit_elems = window_ue
    if force_regime == REGIME_SLAB_SELECT:
        assert regime == REGIME_SLAB_SELECT, "gen_gather: the slab does not fit L1 for this call"
    elif regime == REGIME_SLAB_SELECT and force_regime is None:
        # Slab vs windows by estimated busiest-core time (a slab shared by few units can cost more
        # DRAM traffic than one window per element).
        ku = -(-K_o // TILE_DIM) if tiled else -(-K_o // unit_elems)
        hu = Hu_o
        units = hu * ku
        for v in ob:
            units *= v
        per_slab = {DIM_W: ku, DIM_H: hu, DIM_B: ob[dim] if dim_case == DIM_B else 1}[dim_case]
        ncores = _split(grid, units)[0]
        units_core = -(-units // ncores)
        loads_core = min(units_core, -(-units_core // per_slab) + 1)
        loads_total = min(units, -(-units // per_slab) + ncores)
        elems = 1
        for v in idx_shape:
            elems *= v
        elems_core = -(-elems // ncores)
        slab_ns = max(loads_total * slab_bytes / DRAM_BW_TOTAL, loads_core * slab_bytes / DRAM_BW_CORE) * 1e9
        slab_ns += elems_core * SLAB_SELECT_NS
        window_ns = elems_core * WINDOW_LOOKUP_NS
        if window_ns < slab_ns:
            regime = REGIME_ELEMENT_WINDOW
            unit_elems = window_ue
            slab_count = slab_stride = slab_bytes = slab_depth = 0

    Ku_o = -(-K_o // TILE_DIM) if tiled else -(-K_o // unit_elems)
    # Unit digits (natural order: batch dims, row / tile row, column chunk / tile column).
    ostr = [1] * nb
    for k in range(nb - 2, -1, -1):
        ostr[k] = ostr[k + 1] * ob[k + 1]
    digits = []  # (name, extent, m_out, m_src)
    for k in range(nb):
        m_out = ostr[k] * Hu_o * (Ku_o if tiled else 1)
        m_src = sb[k] * Hu_i * (Wt_i if tiled else 1)
        digits.append((("b", k), ob[k], m_out, m_src))
    digits.append(("hu", Hu_o, Ku_o if tiled else 1, (Wt_i if tiled else 1) if dim_case != DIM_H else 0))
    digits.append(("ku", Ku_o, 1 if tiled else 0, 1 if (tiled and dim_case != DIM_W) else 0))
    if regime == REGIME_SLAB_SELECT:
        # Units sharing a slab run consecutively: the coordinates the slab does not depend on go last.
        if dim_case == DIM_H:
            fast = ["hu"]
        elif dim_case == DIM_B:
            fast = [("b", dim)]
        else:
            fast = ["ku"]
        digits = [dg for dg in digits if dg[0] not in fast] + [dg for dg in digits if dg[0] in fast]
    names = [dg[0] for dg in digits]
    total_units = 1
    for dg in digits:
        total_units *= dg[1]
    geometry = [
        len(digits),
        H_o,
        K_o,
        Hu_i,
        Wt_i,
        D,
        mul_b,
        x_pb,
        x_ppr,
        i_pb,
        i_ppr,
        o_pb,
        o_ppr,
        x_acc,
        i_acc,
        o_acc,
        names.index("hu"),
        names.index("ku"),
        slab_count,
        slab_stride,
        W_i,
    ]
    pad = MAX_DIGITS - len(digits)
    geometry += [dg[1] for dg in digits] + [1] * pad
    geometry += [dg[2] for dg in digits] + [0] * pad
    geometry += [dg[3] for dg in digits] + [0] * pad
    num_cores, _, _, max_per_core = _split(grid, total_units)
    depth = _effective_depth(GENERIC_DEPTH, max_per_core)
    footprint = budget(unit_elems, regime == REGIME_SLAB_SELECT, slab_bytes, depth, slab_depth)
    if footprint > L1_BUDGET:
        raise ValueError(f"gen_gather: L1 footprint {footprint} B exceeds the bound {L1_BUDGET} B")
    return G6GatherGenericPlan(
        regime=regime,
        tiled=tiled,
        dim_case=dim_case,
        elem_bytes=e,
        idx_bytes=ib,
        window_bytes=window_bytes,
        unit_elems=unit_elems,
        x_rm_split=x_split,
        io_rm_split=io_split,
        geometry=tuple(int(v) for v in geometry),
        total_units=total_units,
        num_cores=num_cores,
        depth=depth,
        slab_bytes=slab_bytes,
        slab_depth=slab_depth,
        footprint_bytes=footprint,
        grid=grid,
    )


def _build_generic_descriptor(plan: G6GatherGenericPlan, x, index, out) -> ttnn.ProgramDescriptor:
    _, all_cores, assignment, _ = _split(plan.grid, plan.total_units)
    ue = plan.unit_elems
    slab_mode = plan.regime == REGIME_SLAB_SELECT
    idx_page, win_page, stage_page = _generic_pages(ue, plan.idx_bytes, plan.elem_bytes, plan.window_bytes, slab_mode)
    cbs = [
        _cb(CB_G_INDEX, idx_page, plan.depth, index.dtype, all_cores),
        _cb(CB_G_STAGE, stage_page, 1, x.dtype, all_cores),
    ]
    if slab_mode:
        cbs.append(_cb(CB_G_SLAB, plan.slab_bytes, plan.slab_depth, x.dtype, all_cores))
    else:
        cbs.append(_cb(CB_G_WIN, win_page, plan.depth, x.dtype, all_cores))
    ct = [
        int(plan.tiled),
        plan.dim_case,
        plan.elem_bytes,
        plan.idx_bytes,
        plan.window_bytes,
        ue,
        CB_G_INDEX,
        CB_G_WIN,
        CB_G_STAGE,
        int(plan.x_rm_split),
        int(plan.io_rm_split),
        int(slab_mode),
        CB_G_SLAB,
    ]
    reader_ct = list(ct)
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    writer_ct = list(ct)
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    common = [0, 0, 0] + list(plan.geometry)  # addresses patched per call
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for cx, cy, start, count in assignment:
        reader_rt[cx][cy] = [start, count]
        writer_rt[cx][cy] = [start, count]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_gather_generic_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_gather_generic_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=list(common),
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)


def _accessor_key(t):
    return tuple(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def create_generic_program_descriptor(plan: G6GatherGenericPlan, x, index, out) -> ttnn.ProgramDescriptor:
    """The cached generic descriptor of (plan, dtypes, accessor CT args) with this call's addresses."""
    key = (plan, x.dtype, index.dtype, _accessor_key(x), _accessor_key(index), _accessor_key(out))
    pd = _DESCRIPTOR_CACHE.get(key)
    if pd is None:
        pd = _build_generic_descriptor(plan, x, index, out)
        _DESCRIPTOR_CACHE[key] = pd
    addrs = (x.buffer_address(), index.buffer_address(), out.buffer_address())
    for k in range(2):
        args = pd.kernels[k].common_runtime_args
        for slot, addr in enumerate(addrs):
            args[slot] = addr
    return pd

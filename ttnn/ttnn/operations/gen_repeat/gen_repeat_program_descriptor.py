# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_repeat program descriptors: one device program per call, one of three regimes.

Shapes arrive canonical (x's shape and reps padded with leading 1s to one rank n).

- column_split_row_broadcast (TILE, x a single row of a single outer slice, H repeated):
  out tile columns split over the grid; one data-movement kernel loads the row-0 faces
  of its x tiles into out-tile slots, replicates row 0 in place by NoC loopback, and
  writes every out tile row of the column from that one slot.
- page_replicate (TILE whose repeated dims keep whole tiles, every ROW_MAJOR call): every
  out page is a copy of one x page (ROW_MAJOR: the x stick widened reps[-1] times). Work
  units (x page, repetition) are split x-page-major over the grid; a reader (NCRISC)
  reads each x page of its range once into a double-buffered CB, a writer (BRISC) stores
  it to every out page that repeats it.
- tile_gather (TILE, a repeated H or W that carries tile padding): out tiles split over
  the grid; one kernel per core loads the <= 3 x 3 x tiles an out tile draws from and
  gathers it element by element (shared-exponent blocks rebuilt for bfloat8_b).

The knobs below are the single source of every block extent, buffer depth and core
count; the CB sizes and every kernel trip count derive from them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---------------------------------------------------------------------------
# Knobs (read at call time, so a test or a tuning pass can monkeypatch them)
# ---------------------------------------------------------------------------

# Slot sets of cb_repeat_tiles; > 1 lets block b's writes drain while block b+1 loads.
REPEAT_BUFFER_DEPTH = 1
# L1 the model leaves to the op on every core (BB-05).
L1_BUDGET_BYTES = 1347776
# Upper bound on block_width_tiles; None means the L1 cap alone.
MAX_BLOCK_WIDTH_TILES = None
# Upper bound on active cores; None means the full compute-with-storage grid.
MAX_NUM_CORES = None
# page_replicate: slot sets of cb_pages (2 = reads of block b+1 overlap the writes of block b).
PAGE_BUFFER_DEPTH = 2
# page_replicate: upper bound on x pages per block; None means the L1 cap alone.
MAX_PAGE_BLOCK = 8
# tile_gather: upper bound on the row bands an out tile is split into (1, 2 or 4) to spread a
# few out tiles over more cores; the plan uses the largest that keeps units <= cores.
MAX_GATHER_ROW_PARTS = 4

REGIME = "column_split_row_broadcast"
REGIME_PAGES = "page_replicate"
REGIME_GATHER = "tile_gather"

CB_REPEAT_TILES = 0
CB_PAGES = 0
CB_GATHER_SCRATCH = 0

# Kernel-side array bounds (MAX_DIMS / MAX_OUTER_DIMS in the kernels) and the gather slot count.
MAX_PAGE_DIMS = 8
GATHER_SRC_SLOTS = 9
GATHER_OUT_SLOTS = 2


@dataclass(frozen=True)
class RepeatPlan:
    regime: str
    num_cores: int
    all_cores: object
    core_ranges: tuple  # ((CoreCoord, start_tile_col, core_w_tiles), ...)
    block_width_tiles: int
    max_block_width_tiles: int
    repeat_buffer_depth: int
    tensor_out_wt_tiles: int
    tensor_out_ht_tiles: int
    rows_to_fill: int
    out_page_size: int
    x_page_size: int
    face_row_bytes: int
    face_bytes: int
    face_cols: int
    face_h: int
    row0_faces_bytes: int
    x_wt_tiles: int


def _div_up(a, b):
    return (a + b - 1) // b


def _round_up(a, b):
    return _div_up(a, b) * b


def _prod(values):
    out = 1
    for v in values:
        out *= int(v)
    return out


def _device_key(device):
    try:
        return device.id()
    except Exception:  # noqa: BLE001 — a device without id() falls back to object identity
        return id(device)


def _is_block_float(dtype):
    return dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)


def _hw(in_shape, reps):
    """(outer x dims, outer reps, H, W, r_h, r_w) of a canonical call; rank 1 has H = 1."""
    if len(in_shape) == 1:
        return [], [], 1, in_shape[0], 1, reps[0]
    return list(in_shape[:-2]), list(reps[:-2]), in_shape[-2], in_shape[-1], reps[-2], reps[-1]


def select_regime(in_shape, reps, dtype, layout, tile_hw=32) -> str:
    """The regime of a canonical call that launches a program (out non-empty, not a view)."""
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        return REGIME_PAGES
    outer, outer_reps, H, W, r_h, r_w = _hw(in_shape, reps)
    h_whole = H % tile_hw == 0 or r_h == 1
    w_whole = W % tile_hw == 0 or r_w == 1
    if h_whole and w_whole:
        return REGIME_PAGES
    if H == 1 and _prod(outer) == 1 and w_whole and not _is_block_float(dtype):
        return REGIME
    return REGIME_GATHER


def merge_page_dims(dims, reps):
    """Merge a page grid's (dim, rep) pairs without changing the out page order: drop (1, 1),
    fuse neighbours that are both unrepeated (dims multiply) or both size 1 (reps multiply)."""
    merged = []
    for d, r in zip(dims, reps):
        d, r = int(d), int(r)
        if d == 1 and r == 1:
            continue
        if merged and merged[-1][1] == 1 and r == 1:
            merged[-1] = (merged[-1][0] * d, 1)
        elif merged and merged[-1][0] == 1 and d == 1:
            merged[-1] = (1, merged[-1][1] * r)
        else:
            merged.append((d, r))
    return merged or [(1, 1)]


def _cache_key(input_tensor, output_tensor, in_shape, reps):
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    in_mc = input_tensor.memory_config()
    out_mc = output_tensor.memory_config()
    return (
        tuple(int(d) for d in in_shape),
        tuple(int(r) for r in reps),
        input_tensor.dtype,
        input_tensor.layout,
        tuple(input_tensor.tile.tile_shape),
        tuple(input_tensor.tile.face_shape),
        str(in_mc),  # placement incl. shard spec: sharded TensorAccessor args are compile-time
        str(out_mc),
        _device_key(device),
        (grid.x, grid.y),
        REPEAT_BUFFER_DEPTH,
        L1_BUDGET_BYTES,
        MAX_BLOCK_WIDTH_TILES,
        MAX_NUM_CORES,
        PAGE_BUFFER_DEPTH,
        MAX_PAGE_BLOCK,
        MAX_GATHER_ROW_PARTS,
    )


def _grid_split(device, units):
    """(num_cores, all_cores, [(core, first_unit, unit_count), ...]) over min(units, grid) cores."""
    grid = device.compute_with_storage_grid_size()
    grid_cores = grid.x * grid.y
    max_num_cores = grid_cores if MAX_NUM_CORES is None else max(1, min(int(MAX_NUM_CORES), grid_cores))
    core_set = ttnn.num_cores_to_corerangeset(min(units, max_num_cores), grid, row_wise=True)
    num_cores, all_cores, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(
        core_set, units, row_wise=True
    )
    ranges = []
    first = 0
    for group, count in ((group_1, per_core_1), (group_2, per_core_2)):
        if count == 0:
            continue
        for core in ttnn.corerange_to_cores(group, row_wise=True):
            ranges.append((core, first, count))
            first += count
    assert first == units
    return num_cores, all_cores, ranges


# ---------------------------------------------------------------------------
# Regime column_split_row_broadcast
# ---------------------------------------------------------------------------


def _make_plan(input_tensor, in_shape, reps) -> RepeatPlan:
    device = input_tensor.device()

    tile_h, tile_w = (int(v) for v in input_tensor.tile.tile_shape)
    face_h, face_w = (int(v) for v in input_tensor.tile.face_shape)
    element_size = int(input_tensor.element_size())
    face_row_bytes = face_w * element_size
    face_bytes = face_h * face_row_bytes
    face_cols = tile_w // face_w
    row0_faces_bytes = face_cols * face_bytes
    # The loopback copies move one face row between L1 addresses; the HAL's L1 alignment is
    # the larger of the NoC L1 read and write alignments.
    l1_noc_alignment = int(ttnn.get_l1_alignment())
    assert face_row_bytes % l1_noc_alignment == 0, f"face row of {face_row_bytes} B breaks L1 NoC alignment"

    # x and out share dtype, layout and tile, so one page size describes both.
    page_size = int(input_tensor.buffer_aligned_page_size())
    assert page_size % ttnn.get_dram_alignment() == 0, "slot stride must keep the DRAM-read alignment"
    assert row0_faces_bytes <= page_size

    out_shape = [int(d) * int(r) for d, r in zip(in_shape, reps)]
    _, _, _, w_in, _, _ = _hw(in_shape, reps)
    h_out = out_shape[-2] if len(out_shape) > 1 else 1
    w_out = out_shape[-1]
    tensor_out_wt_tiles = _div_up(w_out, tile_w)
    tensor_out_ht_tiles = _prod(out_shape[:-2]) * _div_up(h_out, tile_h)
    rows_to_fill = min(h_out, tile_h)

    num_cores, all_cores, core_ranges = _grid_split(device, tensor_out_wt_tiles)
    per_core_1 = core_ranges[0][2]

    max_block_width_tiles = L1_BUDGET_BYTES // (REPEAT_BUFFER_DEPTH * page_size)
    if MAX_BLOCK_WIDTH_TILES is not None:
        max_block_width_tiles = min(max_block_width_tiles, int(MAX_BLOCK_WIDTH_TILES))
    if max_block_width_tiles < 1:
        raise ValueError(
            f"gen_repeat: one slot set of {REPEAT_BUFFER_DEPTH} x {page_size} B exceeds the L1 budget "
            f"of {L1_BUDGET_BYTES} B"
        )
    block_width_tiles = min(per_core_1, max_block_width_tiles)

    return RepeatPlan(
        regime=REGIME,
        num_cores=num_cores,
        all_cores=all_cores,
        core_ranges=tuple(core_ranges),
        block_width_tiles=block_width_tiles,
        max_block_width_tiles=max_block_width_tiles,
        repeat_buffer_depth=REPEAT_BUFFER_DEPTH,
        tensor_out_wt_tiles=tensor_out_wt_tiles,
        tensor_out_ht_tiles=tensor_out_ht_tiles,
        rows_to_fill=rows_to_fill,
        out_page_size=page_size,
        x_page_size=page_size,
        face_row_bytes=face_row_bytes,
        face_bytes=face_bytes,
        face_cols=face_cols,
        face_h=face_h,
        row0_faces_bytes=row0_faces_bytes,
        x_wt_tiles=_div_up(w_in, tile_w),
    )


def _build_descriptor(plan: RepeatPlan, input_tensor, output_tensor) -> ttnn.ProgramDescriptor:
    cb_repeat_tiles = ttnn.CBDescriptor(
        total_size=plan.repeat_buffer_depth * plan.block_width_tiles * plan.out_page_size,
        core_ranges=plan.all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_REPEAT_TILES,
                data_format=output_tensor.dtype,
                page_size=plan.out_page_size,
            )
        ],
    )

    ct_args = [
        CB_REPEAT_TILES,
        plan.block_width_tiles,
        plan.repeat_buffer_depth,
        plan.rows_to_fill,
        plan.tensor_out_wt_tiles,
        plan.tensor_out_ht_tiles,
        plan.out_page_size,
        plan.x_page_size,
        plan.row0_faces_bytes,
        plan.face_row_bytes,
        plan.face_bytes,
        plan.face_cols,
        plan.face_h,
        plan.x_wt_tiles,
    ]
    ct_args.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    ct_args.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    rt_args = ttnn.RuntimeArgs()
    for core, start_tile_col, core_w_tiles in plan.core_ranges:
        rt_args[core.x][core.y] = [start_tile_col, core_w_tiles]

    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_repeat_dataflow.cpp"),
        core_ranges=plan.all_cores,
        compile_time_args=ct_args,
        runtime_args=rt_args,
        common_runtime_args=[input_tensor.buffer_address(), output_tensor.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )

    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb_repeat_tiles])


# ---------------------------------------------------------------------------
# Regime page_replicate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PagePlan:
    regime: str
    num_cores: int
    all_cores: object
    core_ranges: tuple  # ((CoreCoord, unit_first, unit_count, page_first, page_count), ...)
    dims: tuple  # merged ((D_k, R_k), ...) of the x page grid
    rep_total: int
    rep_w: int  # ROW_MAJOR stick widening (1 for TILE)
    x_page_size: int
    x_page_bytes: int
    out_page_size: int
    out_page_bytes: int
    slot_bytes: int
    block_pages: int
    buffer_depth: int
    widen_by_noc: int
    x_row_pages: int  # pages one ROW_MAJOR row spans (a width-cut shard), 1 else
    x_seg_bytes: int
    x_seg_stride: int
    out_row_pages: int
    out_seg_bytes: int
    out_seg_stride: int


def _noc_alignment(tensor):
    if tensor.memory_config().buffer_type == ttnn.BufferType.DRAM:
        return int(ttnn.get_dram_alignment())
    return int(ttnn.get_l1_alignment())


def _row_segments(tensor, row_bytes):
    """(pages per row, bytes of a full page, aligned slot pitch of a page) of a ROW_MAJOR row of row_bytes.

    A sharded ROW_MAJOR tensor's page is one shard-width piece of a row; interleaved (or a shard as wide as the
    row) holds the row in one page."""
    page_bytes = int(tensor.buffer_page_size())
    if tensor.layout != ttnn.ROW_MAJOR_LAYOUT or not tensor.is_sharded() or page_bytes >= row_bytes:
        return 1, row_bytes, row_bytes
    return _div_up(row_bytes, page_bytes), page_bytes, _round_up(page_bytes, _noc_alignment(tensor))


def _make_page_plan(input_tensor, output_tensor, in_shape, reps) -> PagePlan:
    device = input_tensor.device()
    x_page_size = int(input_tensor.buffer_aligned_page_size())
    out_page_size = int(output_tensor.buffer_aligned_page_size())
    align = max(int(ttnn.get_dram_alignment()), int(ttnn.get_l1_alignment()))

    if input_tensor.layout == ttnn.TILE_LAYOUT:
        tile_h, tile_w = (int(v) for v in input_tensor.tile.tile_shape)
        outer, outer_reps, H, W, r_h, r_w = _hw(in_shape, reps)
        page_dims = outer + [_div_up(H, tile_h), _div_up(W, tile_w)]
        page_reps = outer_reps + [r_h, r_w]
        rep_w = 1
        x_page_bytes = x_page_size
        out_page_bytes = out_page_size
    else:
        element_size = int(input_tensor.element_size())
        page_dims = list(in_shape[:-1])
        page_reps = list(reps[:-1])
        rep_w = int(reps[-1])
        x_page_bytes = int(in_shape[-1]) * element_size
        out_page_bytes = x_page_bytes * rep_w
    dims = merge_page_dims(page_dims, page_reps)
    if len(dims) > MAX_PAGE_DIMS:
        raise ValueError(f"gen_repeat: {len(dims)} page dims after merging exceed the kernel bound {MAX_PAGE_DIMS}")

    num_x_pages = _prod(d for d, _ in dims)
    rep_total = _prod(r for _, r in dims)
    units = num_x_pages * rep_total
    num_cores, all_cores, unit_ranges = _grid_split(device, units)

    core_ranges = []
    max_pages = 0
    for core, unit_first, unit_count in unit_ranges:
        page_first = unit_first // rep_total
        page_last = (unit_first + unit_count - 1) // rep_total
        page_count = page_last - page_first + 1
        max_pages = max(max_pages, page_count)
        core_ranges.append((core, unit_first, unit_count, page_first, page_count))

    x_row_pages, x_seg_bytes, x_seg_stride = _row_segments(input_tensor, x_page_bytes)
    out_row_pages, out_seg_bytes, out_seg_stride = _row_segments(output_tensor, out_page_bytes)
    slot_bytes = _round_up(
        max(out_page_bytes, x_page_bytes, x_row_pages * x_seg_stride, out_row_pages * out_seg_stride, 1), align
    )
    block_cap = L1_BUDGET_BYTES // (PAGE_BUFFER_DEPTH * slot_bytes)
    if MAX_PAGE_BLOCK is not None:
        block_cap = min(block_cap, int(MAX_PAGE_BLOCK))
    if block_cap < 1:
        raise ValueError(
            f"gen_repeat: {PAGE_BUFFER_DEPTH} slots of {slot_bytes} B exceed the L1 budget of {L1_BUDGET_BYTES} B"
        )
    block_pages = max(1, min(max_pages, block_cap))

    return PagePlan(
        regime=REGIME_PAGES,
        num_cores=num_cores,
        all_cores=all_cores,
        core_ranges=tuple(core_ranges),
        dims=tuple(dims),
        rep_total=rep_total,
        rep_w=rep_w,
        x_page_size=x_page_size,
        x_page_bytes=x_page_bytes,
        out_page_size=out_page_size,
        out_page_bytes=out_page_bytes,
        slot_bytes=slot_bytes,
        block_pages=block_pages,
        buffer_depth=PAGE_BUFFER_DEPTH,
        widen_by_noc=int(x_page_bytes % int(ttnn.get_l1_alignment()) == 0),
        x_row_pages=x_row_pages,
        x_seg_bytes=x_seg_bytes,
        x_seg_stride=x_seg_stride,
        out_row_pages=out_row_pages,
        out_seg_bytes=out_seg_bytes,
        out_seg_stride=out_seg_stride,
    )


def _build_page_descriptor(plan: PagePlan, input_tensor, output_tensor) -> ttnn.ProgramDescriptor:
    cb_pages = ttnn.CBDescriptor(
        total_size=plan.buffer_depth * plan.block_pages * plan.slot_bytes,
        core_ranges=plan.all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_PAGES, data_format=output_tensor.dtype, page_size=plan.slot_bytes)
        ],
    )

    reader_ct = [
        CB_PAGES,
        plan.block_pages,
        plan.x_page_size,
        plan.x_page_bytes,
        plan.slot_bytes,
        plan.rep_w,
        plan.widen_by_noc,
        plan.x_row_pages,
        plan.x_seg_bytes,
        plan.x_seg_stride,
        plan.out_row_pages,
        plan.out_seg_bytes,
        plan.out_seg_stride,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    writer_ct = [
        CB_PAGES,
        plan.block_pages,
        plan.out_page_size,
        plan.out_page_bytes,
        plan.slot_bytes,
        len(plan.dims),
        plan.out_row_pages,
        plan.out_seg_bytes,
        plan.out_seg_stride,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    # Out page strides of the merged grid (row-major over D_k * R_k).
    out_dims = [d * r for d, r in plan.dims]
    strides = [_prod(out_dims[k + 1 :]) for k in range(len(out_dims))]
    dim_args = []
    for (d, r), stride in zip(plan.dims, strides):
        dim_args.extend([d, r, stride, d * stride])

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for core, unit_first, unit_count, page_first, page_count in plan.core_ranges:
        reader_rt[core.x][core.y] = [page_first, page_count]
        writer_rt[core.x][core.y] = [unit_first, unit_count, page_count]

    addresses = [input_tensor.buffer_address(), output_tensor.buffer_address()]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_repeat_page_reader.cpp"),
        core_ranges=plan.all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=list(addresses),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_repeat_page_writer.cpp"),
        core_ranges=plan.all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=list(addresses) + [plan.rep_total] + dim_args,
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=[cb_pages])


# ---------------------------------------------------------------------------
# Regime tile_gather
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GatherPlan:
    regime: str
    num_cores: int
    all_cores: object
    core_ranges: tuple  # ((CoreCoord, unit_first, unit_count), ...); unit = out tile * row_parts + band
    row_parts: int
    outer: tuple  # merged ((D_k, R_k), ...) of the outer dims
    hw: tuple  # (H, W, H_out, W_out, Ht, Wt, Ht_out, Wt_out)
    page_size: int
    slot_bytes: int
    elem_size: int
    is_bfp8: int
    bfp_exp_bytes: int


def _make_gather_plan(input_tensor, in_shape, reps) -> GatherPlan:
    device = input_tensor.device()
    tile_h, tile_w = (int(v) for v in input_tensor.tile.tile_shape)
    face_h, face_w = (int(v) for v in input_tensor.tile.face_shape)
    assert (tile_h, tile_w, face_h, face_w) == (32, 32, 16, 16), "tile_gather assumes 32x32 tiles of 16x16 faces"
    outer, outer_reps, H, W, r_h, r_w = _hw(in_shape, reps)
    H_out, W_out = H * r_h, W * r_w
    Ht, Wt, Ht_out, Wt_out = _div_up(H, tile_h), _div_up(W, tile_w), _div_up(H_out, tile_h), _div_up(W_out, tile_w)
    merged = merge_page_dims(outer, outer_reps)
    if len(merged) > MAX_PAGE_DIMS:
        raise ValueError(f"gen_repeat: {len(merged)} outer dims after merging exceed the kernel bound {MAX_PAGE_DIMS}")
    out_tiles = _prod(d * r for d, r in merged) * Ht_out * Wt_out
    is_bfp8 = int(input_tensor.dtype == ttnn.bfloat8_b)
    grid = device.compute_with_storage_grid_size()
    row_parts = 1
    while not is_bfp8 and row_parts * 2 <= MAX_GATHER_ROW_PARTS and out_tiles * row_parts * 2 <= grid.x * grid.y:
        row_parts *= 2
    num_cores, all_cores, core_ranges = _grid_split(device, out_tiles * row_parts)

    page_size = int(input_tensor.buffer_aligned_page_size())
    align = max(int(ttnn.get_dram_alignment()), int(ttnn.get_l1_alignment()))
    if not is_bfp8 and _is_block_float(input_tensor.dtype):
        raise ValueError(f"gen_repeat: tile_gather does not rebuild {input_tensor.dtype} blocks")
    num_exp = 4 * face_h
    bfp_exp_bytes = _round_up(num_exp, int(ttnn.get_l1_alignment())) if is_bfp8 else 0
    return GatherPlan(
        regime=REGIME_GATHER,
        num_cores=num_cores,
        all_cores=all_cores,
        core_ranges=tuple(core_ranges),
        row_parts=row_parts,
        outer=tuple(merged),
        hw=(H, W, H_out, W_out, Ht, Wt, Ht_out, Wt_out),
        page_size=page_size,
        slot_bytes=_round_up(page_size, align),
        elem_size=0 if is_bfp8 else int(input_tensor.element_size()),
        is_bfp8=is_bfp8,
        bfp_exp_bytes=bfp_exp_bytes,
    )


def _build_gather_descriptor(plan: GatherPlan, input_tensor, output_tensor) -> ttnn.ProgramDescriptor:
    scratch = ttnn.CBDescriptor(
        total_size=(GATHER_SRC_SLOTS + GATHER_OUT_SLOTS) * plan.slot_bytes,
        core_ranges=plan.all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_GATHER_SCRATCH, data_format=output_tensor.dtype, page_size=plan.slot_bytes
            )
        ],
    )
    ct = [
        CB_GATHER_SCRATCH,
        plan.page_size,
        plan.slot_bytes,
        plan.elem_size,
        plan.is_bfp8,
        len(plan.outer),
        plan.bfp_exp_bytes,
        plan.row_parts,
    ]
    ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    rt = ttnn.RuntimeArgs()
    for core, first, count in plan.core_ranges:
        rt[core.x][core.y] = [first, count]
    common = [input_tensor.buffer_address(), output_tensor.buffer_address(), *plan.hw]
    for d, r in plan.outer:
        common.extend([d, r])
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_repeat_tile_gather.cpp"),
        core_ranges=plan.all_cores,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[scratch])


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

_PLAN_CACHE = {}
_DESCRIPTOR_CACHE = {}


def _get_plan(input_tensor, output_tensor, in_shape, reps, key=None):
    key = key if key is not None else _cache_key(input_tensor, output_tensor, in_shape, reps)
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        regime = select_regime(in_shape, reps, input_tensor.dtype, input_tensor.layout)
        if regime == REGIME:
            plan = _make_plan(input_tensor, in_shape, reps)
        elif regime == REGIME_PAGES:
            plan = _make_page_plan(input_tensor, output_tensor, in_shape, reps)
        else:
            plan = _make_gather_plan(input_tensor, in_shape, reps)
        _PLAN_CACHE[key] = plan
    return plan


_BUILDERS = {
    REGIME: _build_descriptor,
    REGIME_PAGES: _build_page_descriptor,
    REGIME_GATHER: _build_gather_descriptor,
}


def get_program(input_tensor, output_tensor, in_shape, reps) -> ttnn.ProgramDescriptor:
    """The cached descriptor for this call, with the x / out addresses refreshed.

    The key holds every value that shapes the program; buffer addresses are the
    only per-call values and live in common runtime args 0 and 1 of every kernel.
    """
    key = _cache_key(input_tensor, output_tensor, in_shape, reps)
    desc = _DESCRIPTOR_CACHE.get(key)
    if desc is None:
        plan = _get_plan(input_tensor, output_tensor, in_shape, reps, key)
        desc = _BUILDERS[plan.regime](plan, input_tensor, output_tensor)
        _DESCRIPTOR_CACHE[key] = desc
    else:
        for kernel in desc.kernels:
            common_args = kernel.common_runtime_args
            common_args[0] = input_tensor.buffer_address()
            common_args[1] = output_tensor.buffer_address()
    return desc


def plan_report(input_tensor, output_tensor, in_shape, reps) -> dict:
    plan = _get_plan(input_tensor, output_tensor, in_shape, reps)
    if plan.regime == REGIME:
        return {
            "regime": plan.regime,
            "num_cores": plan.num_cores,
            "block_width_tiles": plan.block_width_tiles,
            "repeat_buffer_depth": plan.repeat_buffer_depth,
            "num_blocks": max(_div_up(w, plan.block_width_tiles) for _, _, w in plan.core_ranges),
            "cores": [
                {"core": (core.x, core.y), "role": "repeat", "start_tile_col": start, "core_w_tiles": w}
                for core, start, w in plan.core_ranges
            ],
        }
    if plan.regime == REGIME_PAGES:
        return {
            "regime": plan.regime,
            "num_cores": plan.num_cores,
            "dims": plan.dims,
            "block_pages": plan.block_pages,
            "buffer_depth": plan.buffer_depth,
            "cores": [
                {
                    "core": (core.x, core.y),
                    "role": "reader+writer",
                    "unit_first": uf,
                    "unit_count": uc,
                    "page_first": pf,
                    "page_count": pc,
                }
                for core, uf, uc, pf, pc in plan.core_ranges
            ],
        }
    return {
        "regime": plan.regime,
        "num_cores": plan.num_cores,
        "outer": plan.outer,
        "hw": plan.hw,
        "row_parts": plan.row_parts,
        "cores": [
            {"core": (core.x, core.y), "role": "gather", "unit_first": first, "unit_count": count}
            for core, first, count in plan.core_ranges
        ],
    }

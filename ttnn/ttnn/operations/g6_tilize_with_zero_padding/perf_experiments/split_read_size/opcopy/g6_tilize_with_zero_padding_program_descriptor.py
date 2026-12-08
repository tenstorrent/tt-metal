# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_tilize_with_zero_padding ProgramDescriptor — regime R-grid (op_design.md "Blocking Model").

Work unit u = (row_block, col_block) with row_block = u // num_col_blocks, col_block = u % num_col_blocks.
A row block is BLOCK_TILE_ROWS tile rows (the last one of the tensor may be shorter); a column block
is block_width_tiles tile columns (a divisor of Wt, chosen by `select_split`). Units are spread over
the grid with ttnn.split_work_to_cores, contiguous ranges per core.

Each unit is split into pieces (SUB_BLOCKS, the pipeline grain): piece (t, p) = tile row t x
piece_tiles = block_width_tiles / sub_blocks tile columns, laid out piece-major in the CB.

  reader  (NCRISC/NoC0): per unit, one cb_rows_in reservation; the padding rows of each image's last
                         tile row zero-filled in L1 (async_write_zeros); each piece's live row chunks
                         (piece_tiles*64 B per row) read under its own transaction id (READ_TRIDS ring),
                         each piece pushed as soon as its trid retires (zero barrier before the first).
  compute (TRISCs):      compute_kernel_lib::tilize<piece_tiles> over UInt16 CBs (bit-exact).
  writer  (BRISC/NoC1):  per piece, whole 2048 B tile writes; one flush per piece, one barrier at end.
  STAGGER rotates each unit's row-read and tile-write issue order so the grid's cores do not all
  open on the same DRAM bank.

Both CBs are UInt16: the bf16 bytes are reinterpreted so the unpacker/packer move bits unchanged
(bf16 CBs canonicalize NaN and flush subnormals / -0 — op_design.md engine-path decision).
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER_SOURCE = str(KERNEL_DIR / "g6_tilize_with_zero_padding_reader.cpp")
COMPUTE_SOURCE = str(KERNEL_DIR / "g6_tilize_with_zero_padding_compute.cpp")
WRITER_SOURCE = str(KERNEL_DIR / "g6_tilize_with_zero_padding_writer.cpp")
LOCAL_SHARD_SOURCE = str(KERNEL_DIR / "g6_tilize_with_zero_padding_local_shard.cpp")

TILE_HEIGHT = 32
TILE_WIDTH = 32

# --- Blocking knobs (single source of truth) --------------------------------------------------
# Tile rows per block (tile_row axis). Phase 0: 1 (= the whole per-core assignment at the chosen split).
BLOCK_TILE_ROWS = 1
# Granularity floor of the column split: block_width_tiles >= min(Wt, MIN_BLOCK_WIDTH_TILES).
MIN_BLOCK_WIDTH_TILES = 4
# L1 bytes the two CBs of one core may take (block width is capped so a block fits; 1.5 MB L1 minus
# firmware / kernel / allocator headroom).
CB_L1_BUDGET = 1024 * 1024
# Forced column-block count (None = cost-function choice). Perf lamp L1 / L2 knob.
FORCE_NUM_COL_BLOCKS = None
# CB depths in blocks.
IN_DEPTH_BLOCKS = 2
OUT_DEPTH_BLOCKS = 2
# Work-split traversal order across the grid.
ROW_WISE = True
# Pipeline grain (Refinement 1): pieces per tile row of a unit along width. The effective factor is
# the largest divisor of block_width_tiles <= SUB_BLOCKS (1 = one push per unit). Each piece is
# read under its own transaction id, pushed as soon as it lands, tilized and written on its own,
# so read / tilize / write of consecutive pieces overlap inside a core.
SUB_BLOCKS = 1
# Transaction-id ring depth of the reader: pieces in flight before the oldest is retired.
READ_TRIDS = 4
# Bank stagger (lamp L4): rotate each unit's row-read and tile-write issue order by the unit index so
# the grid does not open every block on the same DRAM bank. Reader and writer twins share this knob.
STAGGER = True
# Regime R-shard (Refinement 3): tilize a resident L1 shard in place when input and output share one
# tile-aligned shard spec (zero-copy CBs). False routes sharded tensors through the R-grid accessor path.
LOCAL_SHARD = True

# --- CB slots -----------------------------------------------------------------------------------
CB_ROWS_IN = 0
CB_TILES_OUT = 1
# Length of the per-CB unpack_to_dest_mode list the JIT build expects.
NUM_CB_SLOTS = 64

# RT arg index of the buffer address (reader: src, writer: dst) — patched on a cache hit.
RT_ADDR = 0

_DESCRIPTOR_CACHE = {}

# Per-stage device zones (kernels/g6_tilize_with_zero_padding_zones.hpp): built in only when the env var
# G6_DEVICE_ZONES=1 is set when the descriptor is built, so a plain profiled run pays nothing for them.
DEVICE_ZONES = os.environ.get("G6_DEVICE_ZONES", "0") == "1"


def _defines():
    return [("G6_DEVICE_ZONES", "1")] if DEVICE_ZONES else []


def _div_up(a, b):
    return (a + b - 1) // b


def padded_shape(shape):
    *lead, h, w = shape
    return tuple(lead) + (_div_up(h, TILE_HEIGHT) * TILE_HEIGHT, _div_up(w, TILE_WIDTH) * TILE_WIDTH)


def select_split_base(num_row_blocks, width_tiles, num_cores, column_bytes=0, **_):
    """Pinned split-selection function (op_design.md): returns num_col_blocks.

    column_bytes = L1 bytes one tile column of a block costs across both CBs (all depths); a block
    must fit CB_L1_BUDGET. The MIN_BLOCK_WIDTH_TILES floor is dropped only when no divisor at or above
    it fits (e.g. a prime tile width far wider than L1: Refinement 3).
    """
    if FORCE_NUM_COL_BLOCKS is not None:
        assert width_tiles % FORCE_NUM_COL_BLOCKS == 0
        return FORCE_NUM_COL_BLOCKS
    floor = min(width_tiles, MIN_BLOCK_WIDTH_TILES)
    divisors = [k for k in range(1, width_tiles + 1) if width_tiles % k == 0]
    fits = [k for k in divisors if (width_tiles // k) * column_bytes <= CB_L1_BUDGET] or divisors[-1:]
    candidates = [k for k in fits if width_tiles // k >= floor] or fits
    best = None
    for k in candidates:
        cost = _div_up(num_row_blocks * k, num_cores) * BLOCK_TILE_ROWS * (width_tiles // k)
        if best is None or cost < best[0]:  # strict: ties keep the smaller k (coarser block)
            best = (cost, k)
    return best[1]


# --- split_read_size experiment: byte cost model ------------------------------------------------
# "base" = the HEAD rule above; "cost" = select_split_cost.
SPLIT_RULE = "base"
# Chip-wide cost of one input row-read request, in byte-equivalents of the busiest core's traffic.
READ_REQUEST_BYTES = 32


def select_split_cost(
    num_row_blocks,
    width_tiles,
    num_cores,
    column_bytes=0,
    *,
    live_rows,
    elem_bytes,
    out_tile_bytes,
    page_bytes,
    input_dram,
):
    """num_col_blocks k minimizing  busiest-core bytes + READ_REQUEST_BYTES * chip-wide row reads.

    busiest-core bytes = units_per_core * (live rows per unit * row chunk bytes + block tiles * out tile bytes)
    chip-wide row reads = live_rows * (requests per row: one per column block, or one per page it spans);
    they cost only when the input is in DRAM (an L1 input is spread over every worker core's L1).
    Same candidate set as the HEAD rule (divisors of Wt, L1 cap, MIN_BLOCK_WIDTH_TILES floor); ties keep
    the smaller k.
    """
    if FORCE_NUM_COL_BLOCKS is not None:
        assert width_tiles % FORCE_NUM_COL_BLOCKS == 0
        return FORCE_NUM_COL_BLOCKS
    floor = min(width_tiles, MIN_BLOCK_WIDTH_TILES)
    divisors = [k for k in range(1, width_tiles + 1) if width_tiles % k == 0]
    fits = [k for k in divisors if (width_tiles // k) * column_bytes <= CB_L1_BUDGET] or divisors[-1:]
    candidates = [k for k in fits if width_tiles // k >= floor] or fits
    rows_per_unit = live_rows / (num_row_blocks * 1.0)
    best = None
    for k in candidates:
        bw = width_tiles // k
        chunk = bw * TILE_WIDTH * elem_bytes
        units_per_core = _div_up(num_row_blocks * k, num_cores)
        core_bytes = units_per_core * BLOCK_TILE_ROWS * (rows_per_unit * chunk + bw * out_tile_bytes)
        requests = live_rows * k * _div_up(chunk, page_bytes)
        cost = core_bytes + (READ_REQUEST_BYTES if input_dram else 0) * requests
        if best is None or cost < best[0]:
            best = (cost, k)
    return best[1]


def select_split(*args, **kwargs):
    if SPLIT_RULE == "cost":
        return select_split_cost(*args, **kwargs)
    return select_split_base(*args, **kwargs)


def geometry(input_tensor):
    """Fold the input's logical shape into (n_images, height, width); rank 1 is one row (height 1).

    rows_per_image is the input's page stride per image (its padded height; = height for a plain RM tensor).
    """
    shape = tuple(input_tensor.shape)
    padded = tuple(input_tensor.padded_shape)
    if len(shape) == 1:
        return 1, 1, shape[0], 1
    n_images = 1
    for d in shape[:-2]:
        n_images *= d
    return n_images, shape[-2], shape[-1], padded[-2]


def plan(geom, num_cores, column_bytes=0, elem_bytes=2, out_tile_bytes=2048, page_bytes=None, input_dram=True):
    """Blocking plan (BB-08): exposed for inspection. geom = geometry(input_tensor); column_bytes as
    in select_split."""
    n_images, h, w, rows_per_image = geom
    tile_rows_per_image = _div_up(h, TILE_HEIGHT)
    tensor_tile_rows = n_images * tile_rows_per_image
    width_tiles = _div_up(w, TILE_WIDTH)
    num_row_blocks = _div_up(tensor_tile_rows, BLOCK_TILE_ROWS)
    num_col_blocks = select_split(
        num_row_blocks,
        width_tiles,
        num_cores,
        column_bytes,
        live_rows=n_images * h,
        elem_bytes=elem_bytes,
        out_tile_bytes=out_tile_bytes,
        page_bytes=page_bytes or w * elem_bytes,
        input_dram=input_dram,
    )
    block_width_tiles = width_tiles // num_col_blocks
    num_units = num_row_blocks * num_col_blocks
    sub_blocks = max(d for d in range(1, min(SUB_BLOCKS, block_width_tiles) + 1) if block_width_tiles % d == 0)
    return {
        "height": h,
        "width": w,
        "rows_per_image": rows_per_image,
        "tile_rows_per_image": tile_rows_per_image,
        "tensor_tile_rows": tensor_tile_rows,
        "width_tiles": width_tiles,
        "num_row_blocks": num_row_blocks,
        "num_col_blocks": num_col_blocks,
        "block_width_tiles": block_width_tiles,
        "num_units": num_units,
        "num_active_cores": min(num_units, num_cores),
        "sub_blocks": sub_blocks,
        "piece_tiles": block_width_tiles // sub_blocks,
        "read_trids": READ_TRIDS,
    }


def _work_assignment(grid_size, sub_core_grids, num_units):
    if sub_core_grids is None:
        num_cores = min(grid_size.x * grid_size.y, num_units)
        core_grid = ttnn.num_cores_to_corerangeset(num_cores, grid_size, ROW_WISE)
    else:
        num_cores = min(sub_core_grids.num_cores(), num_units)
        start = sub_core_grids.ranges()[0].start
        core_grid = ttnn.num_cores_to_corerangeset_in_subcoregrids(start, num_cores, sub_core_grids, ROW_WISE)
    (_, all_cores, group_1, group_2, units_g1, units_g2) = ttnn.split_work_to_cores(core_grid, num_units, ROW_WISE)
    assignment = []
    start = 0
    for group, per_core in ((group_1, units_g1), (group_2, units_g2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, ROW_WISE):
            assignment.append((core, start, per_core))
            start += per_core
    assert start == num_units, f"work split covers {start} of {num_units} units"
    return all_cores, assignment


def _tile_rows_in_units(p, unit_start, num_units):
    """Total tile rows (= tilize blocks) across units [unit_start, unit_start + num_units)."""
    total = 0
    for u in range(unit_start, unit_start + num_units):
        row_block = u // p["num_col_blocks"]
        first = row_block * BLOCK_TILE_ROWS
        total += min(BLOCK_TILE_ROWS, p["tensor_tile_rows"] - first)
    return total


def engine_formats(in_dtype, out_dtype):
    """CB data formats + compute config of the tilize: (in_fmt, out_fmt, fp32_dest_acc_en, unpack_to_dest).

    Same dtype in and out: the bytes move bit-for-bit through an unsigned-integer view of the element
    width (UInt16, or UInt32 with fp32 DEST + UnpackToDestFp32), so NaN payloads, -0 and subnormals
    survive. A dtype change (`output_dtype`): the input CB carries the input dtype, the output CB the
    output dtype, and the unpacker/packer convert. The DEST mode of each conversion is the one whose
    output is bit-identical to ttnn.tilize_with_zero_padding (measured pair by pair over every
    input x output dtype, test_g6_tilize_with_zero_padding_ttnn_calls.py): fp32 DEST (+ UnpackToDestFp32)
    for a Float32 input and for bfloat16 -> bfloat8_b, 16-bit DEST otherwise.
    """
    if in_dtype == out_dtype:
        fmt = _RAW_VIEW[in_dtype]
        return fmt, fmt, fmt == ttnn.uint32, fmt == ttnn.uint32
    if in_dtype == ttnn.float32:
        return in_dtype, out_dtype, True, True
    return in_dtype, out_dtype, (in_dtype, out_dtype) == (ttnn.bfloat16, ttnn.bfloat8_b), False


_RAW_VIEW = {
    ttnn.bfloat16: ttnn.uint16,
    ttnn.uint16: ttnn.uint16,
    ttnn.float32: ttnn.uint32,
    ttnn.int32: ttnn.uint32,
    ttnn.uint32: ttnn.uint32,
}


def _build(input_tensor, out, grid_size, sub_core_grids):
    num_cores = grid_size.x * grid_size.y if sub_core_grids is None else sub_core_grids.num_cores()
    in_fmt, out_fmt, fp32_dest, unpack_to_dest = engine_formats(input_tensor.dtype, out.dtype)
    in_tile_bytes = ttnn.tile_size(in_fmt)
    out_tile_bytes = ttnn.tile_size(out_fmt)
    column_bytes = BLOCK_TILE_ROWS * (IN_DEPTH_BLOCKS * in_tile_bytes + OUT_DEPTH_BLOCKS * out_tile_bytes)
    p = plan(
        geometry(input_tensor),
        num_cores,
        column_bytes,
        input_tensor.element_size(),
        out_tile_bytes,
        input_tensor.buffer_page_size(),
        input_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM,
    )
    bw = p["block_width_tiles"]
    elem_bytes = input_tensor.element_size()
    chunk_bytes = bw * TILE_WIDTH * elem_bytes  # one input row's share of a column block
    assert chunk_bytes * TILE_HEIGHT == bw * in_tile_bytes
    row_bytes = p["width"] * elem_bytes  # live bytes of one input row (W tail: the rest of the chunk is zeroed)
    # Input pages: one per row (interleaved / height-sharded) or row_pages per row (width / block sharded).
    page_bytes = input_tensor.buffer_page_size()
    row_pages = _div_up(row_bytes, page_bytes)

    all_cores, assignment = _work_assignment(grid_size, sub_core_grids, p["num_units"])
    block_pages = BLOCK_TILE_ROWS * bw

    cbs = [
        ttnn.CBDescriptor(
            total_size=IN_DEPTH_BLOCKS * block_pages * in_tile_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_ROWS_IN, data_format=in_fmt, page_size=in_tile_bytes)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=OUT_DEPTH_BLOCKS * block_pages * out_tile_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_TILES_OUT, data_format=out_fmt, page_size=out_tile_bytes)
            ],
        ),
    ]

    reader_ct = [
        CB_ROWS_IN,
        bw,
        BLOCK_TILE_ROWS,
        p["num_col_blocks"],
        p["tensor_tile_rows"],
        p["tile_rows_per_image"],
        p["height"],
        chunk_bytes,
        p["sub_blocks"],
        p["read_trids"],
        int(STAGGER),
        row_bytes,
        p["rows_per_image"],
        row_pages,
        page_bytes,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())

    writer_ct = [
        CB_TILES_OUT,
        bw,
        BLOCK_TILE_ROWS,
        p["num_col_blocks"],
        p["tensor_tile_rows"],
        p["width_tiles"],
        out_tile_bytes,
        p["sub_blocks"],
        int(STAGGER),
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    compute_ct = [CB_ROWS_IN, CB_TILES_OUT, p["piece_tiles"]]

    src_addr = input_tensor.buffer_address()
    dst_addr = out.buffer_address()
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    cores = []
    for core, unit_start, num_units in assignment:
        reader_rt[core.x][core.y] = [src_addr, unit_start, num_units]
        writer_rt[core.x][core.y] = [dst_addr, unit_start, num_units]
        compute_rt[core.x][core.y] = [_tile_rows_in_units(p, unit_start, num_units) * p["sub_blocks"]]
        cores.append((core.x, core.y))

    compute_config = _compute_config(fp32_dest, unpack_to_dest)

    reader = ttnn.KernelDescriptor(
        kernel_source=READER_SOURCE,
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        defines=_defines(),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=WRITER_SOURCE,
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        defines=_defines(),
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=COMPUTE_SOURCE,
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        defines=_defines(),
        config=compute_config,
    )
    descriptor = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    return descriptor, cores, p


_LEGACY_SHARDED = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


def local_shard_regime(input_tensor, out):
    """Regime R-shard: input and output carry the same L1 shard spec whose shard is whole tiles, and
    the tensor needs no padding (H, W multiples of 32), so each core's input shard and output shard
    hold the same region: the core tilizes its resident shard in place (zero-copy CBs, no NoC)."""
    mc = input_tensor.memory_config()
    if mc.buffer_type != ttnn.BufferType.L1 or mc.memory_layout not in _LEGACY_SHARDED or mc.shard_spec is None:
        return False
    if out.memory_config() != mc:
        return False
    sh, sw = mc.shard_spec.shape
    n_images, h, w, rows_per_image = geometry(input_tensor)
    return (
        sh % TILE_HEIGHT == 0
        and sw % TILE_WIDTH == 0
        and h % TILE_HEIGHT == 0
        and w % TILE_WIDTH == 0
        and rows_per_image == h
        and len(input_tensor.shape) >= 2
    )


def _build_local_shard(input_tensor, out):
    """Every core of the shard grid tilizes its whole shard (a short last shard's extra rows / columns
    lie outside the tensor in both buffers, so tilizing them is harmless)."""
    sh, sw = input_tensor.memory_config().shard_spec.shape
    shard_cores = input_tensor.memory_config().shard_spec.grid
    in_fmt, out_fmt, fp32_dest, unpack_to_dest = engine_formats(input_tensor.dtype, out.dtype)
    shard_tile_rows = sh // TILE_HEIGHT
    shard_tile_cols = sw // TILE_WIDTH
    num_tiles = shard_tile_rows * shard_tile_cols

    cb_in = ttnn.cb_descriptor_from_sharded_tensor(CB_ROWS_IN, input_tensor)
    cb_in.format_descriptors = [
        ttnn.CBFormatDescriptor(buffer_index=CB_ROWS_IN, data_format=in_fmt, page_size=ttnn.tile_size(in_fmt))
    ]
    cb_out = ttnn.cb_descriptor_from_sharded_tensor(CB_TILES_OUT, out)
    cb_out.format_descriptors = [
        ttnn.CBFormatDescriptor(buffer_index=CB_TILES_OUT, data_format=out_fmt, page_size=ttnn.tile_size(out_fmt))
    ]

    compute_rt = ttnn.RuntimeArgs()
    for core in ttnn.corerange_to_cores(shard_cores, None, True):
        compute_rt[core.x][core.y] = [shard_tile_rows]

    reader = ttnn.KernelDescriptor(
        kernel_source=LOCAL_SHARD_SOURCE,
        core_ranges=shard_cores,
        compile_time_args=[CB_ROWS_IN, num_tiles, 1],
        runtime_args=ttnn.RuntimeArgs(),
        defines=_defines(),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=LOCAL_SHARD_SOURCE,
        core_ranges=shard_cores,
        compile_time_args=[CB_TILES_OUT, num_tiles, 0],
        runtime_args=ttnn.RuntimeArgs(),
        defines=_defines(),
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=COMPUTE_SOURCE,
        core_ranges=shard_cores,
        compile_time_args=[CB_ROWS_IN, CB_TILES_OUT, shard_tile_cols],
        runtime_args=compute_rt,
        defines=_defines(),
        config=_compute_config(fp32_dest, unpack_to_dest),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=[cb_in, cb_out])


def _compute_config(fp32_dest, unpack_to_dest):
    config = ttnn.ComputeConfigDescriptor()
    config.fp32_dest_acc_en = fp32_dest
    if unpack_to_dest:
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CB_SLOTS
        modes[CB_ROWS_IN] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes
    return config


def get_program_descriptor(device, input_tensor, out, sub_core_grids=None):
    """Return the (cached, BB-07) descriptor with src/dst addresses patched to this call's buffers.

    R-shard (zero-copy) descriptors are rebuilt per call: their CBs are bound to this call's buffers."""
    if LOCAL_SHARD and sub_core_grids is None and local_shard_regime(input_tensor, out):
        return _build_local_shard(input_tensor, out)
    grid_size = device.compute_with_storage_grid_size()
    key = (
        id(device),
        grid_size.x,
        grid_size.y,
        tuple(input_tensor.shape),
        tuple(input_tensor.padded_shape),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.memory_config(),
        out.dtype,
        out.memory_config(),
        str(sub_core_grids),
        BLOCK_TILE_ROWS,
        MIN_BLOCK_WIDTH_TILES,
        FORCE_NUM_COL_BLOCKS,
        SPLIT_RULE,
        READ_REQUEST_BYTES,
        IN_DEPTH_BLOCKS,
        OUT_DEPTH_BLOCKS,
        ROW_WISE,
        SUB_BLOCKS,
        READ_TRIDS,
        STAGGER,
        DEVICE_ZONES,
    )
    entry = _DESCRIPTOR_CACHE.get(key)
    if entry is None:
        entry = _build(input_tensor, out, grid_size, sub_core_grids)
        _DESCRIPTOR_CACHE[key] = entry
        return entry[0]

    descriptor, cores, _ = entry
    src_addr = input_tensor.buffer_address()
    dst_addr = out.buffer_address()
    reader, writer, _compute = descriptor.kernels
    for x, y in cores:
        reader.runtime_args[x][y][RT_ADDR] = src_addr
        writer.runtime_args[x][y][RT_ADDR] = dst_addr
    return descriptor

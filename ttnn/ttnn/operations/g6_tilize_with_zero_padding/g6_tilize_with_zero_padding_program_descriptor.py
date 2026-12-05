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

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER_SOURCE = str(KERNEL_DIR / "g6_tilize_with_zero_padding_reader.cpp")
COMPUTE_SOURCE = str(KERNEL_DIR / "g6_tilize_with_zero_padding_compute.cpp")
WRITER_SOURCE = str(KERNEL_DIR / "g6_tilize_with_zero_padding_writer.cpp")

TILE_HEIGHT = 32
TILE_WIDTH = 32

# --- Blocking knobs (single source of truth) --------------------------------------------------
# Tile rows per block (tile_row axis). Phase 0: 1 (= the whole per-core assignment at the chosen split).
BLOCK_TILE_ROWS = 1
# Granularity floor of the column split: block_width_tiles >= min(Wt, MIN_BLOCK_WIDTH_TILES).
MIN_BLOCK_WIDTH_TILES = 4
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

# --- CB slots -----------------------------------------------------------------------------------
CB_ROWS_IN = 0
CB_TILES_OUT = 16
# Engine view of the bf16 bytes (bit-exact path, probe_002).
CB_DATA_FORMAT = ttnn.uint16

# RT arg index of the buffer address (reader: src, writer: dst) — patched on a cache hit.
RT_ADDR = 0

_DESCRIPTOR_CACHE = {}


def _div_up(a, b):
    return (a + b - 1) // b


def padded_shape(shape):
    *lead, h, w = shape
    return tuple(lead) + (_div_up(h, TILE_HEIGHT) * TILE_HEIGHT, _div_up(w, TILE_WIDTH) * TILE_WIDTH)


def select_split(num_row_blocks, width_tiles, num_cores):
    """Pinned split-selection function (op_design.md): returns num_col_blocks."""
    if FORCE_NUM_COL_BLOCKS is not None:
        assert width_tiles % FORCE_NUM_COL_BLOCKS == 0
        return FORCE_NUM_COL_BLOCKS
    floor = min(width_tiles, MIN_BLOCK_WIDTH_TILES)
    best = None
    for k in range(1, width_tiles + 1):
        if width_tiles % k or width_tiles // k < floor:
            continue
        cost = _div_up(num_row_blocks * k, num_cores) * BLOCK_TILE_ROWS * (width_tiles // k)
        if best is None or cost < best[0]:  # strict: ties keep the smaller k (coarser block)
            best = (cost, k)
    return best[1]


def plan(input_shape, grid_size):
    """Blocking plan (BB-08): exposed for inspection."""
    d0, d1, h, w = input_shape
    n_images = d0 * d1
    tile_rows_per_image = _div_up(h, TILE_HEIGHT)
    tensor_tile_rows = n_images * tile_rows_per_image
    width_tiles = _div_up(w, TILE_WIDTH)
    num_row_blocks = _div_up(tensor_tile_rows, BLOCK_TILE_ROWS)
    num_cores = grid_size.x * grid_size.y
    num_col_blocks = select_split(num_row_blocks, width_tiles, num_cores)
    block_width_tiles = width_tiles // num_col_blocks
    num_units = num_row_blocks * num_col_blocks
    sub_blocks = max(d for d in range(1, min(SUB_BLOCKS, block_width_tiles) + 1) if block_width_tiles % d == 0)
    return {
        "height": h,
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


def _work_assignment(grid_size, num_units):
    num_cores = min(grid_size.x * grid_size.y, num_units)
    core_grid = ttnn.num_cores_to_corerangeset(num_cores, grid_size, ROW_WISE)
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


def _build(input_tensor, out, grid_size):
    p = plan(tuple(input_tensor.shape), grid_size)
    bw = p["block_width_tiles"]
    tile_bytes = ttnn.tile_size(out.dtype)
    elem_bytes = input_tensor.element_size()
    chunk_bytes = bw * TILE_WIDTH * elem_bytes  # one input row's share of a column block
    assert chunk_bytes * TILE_HEIGHT == bw * tile_bytes

    all_cores, assignment = _work_assignment(grid_size, p["num_units"])
    block_pages = BLOCK_TILE_ROWS * bw

    cbs = [
        ttnn.CBDescriptor(
            total_size=IN_DEPTH_BLOCKS * block_pages * tile_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_ROWS_IN, data_format=CB_DATA_FORMAT, page_size=tile_bytes)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=OUT_DEPTH_BLOCKS * block_pages * tile_bytes,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_TILES_OUT, data_format=CB_DATA_FORMAT, page_size=tile_bytes)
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
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())

    writer_ct = [
        CB_TILES_OUT,
        bw,
        BLOCK_TILE_ROWS,
        p["num_col_blocks"],
        p["tensor_tile_rows"],
        p["width_tiles"],
        tile_bytes,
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

    reader = ttnn.KernelDescriptor(
        kernel_source=READER_SOURCE,
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=WRITER_SOURCE,
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=COMPUTE_SOURCE,
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(),
    )
    descriptor = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    return descriptor, cores, p


def get_program_descriptor(device, input_tensor, out):
    """Return the (cached, BB-07) descriptor with src/dst addresses patched to this call's buffers."""
    grid_size = device.compute_with_storage_grid_size()
    key = (
        id(device),
        grid_size.x,
        grid_size.y,
        tuple(input_tensor.shape),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.memory_config(),  # output memory config = input's (BB-07: complete key)
        BLOCK_TILE_ROWS,
        MIN_BLOCK_WIDTH_TILES,
        FORCE_NUM_COL_BLOCKS,
        IN_DEPTH_BLOCKS,
        OUT_DEPTH_BLOCKS,
        ROW_WISE,
        SUB_BLOCKS,
        READ_TRIDS,
        STAGGER,
    )
    entry = _DESCRIPTOR_CACHE.get(key)
    if entry is None:
        entry = _build(input_tensor, out, grid_size)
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

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_group_norm, the lanes path (Refinement 4): the layouts in which a group or a channel lies INSIDE a tile.

One `ttnn.generic_op` program for three layouts of x (TILE, tile padding allowed on both of its last two dims):
- ROWS, contiguous rank 3 (N, C, L): each sample is a (C, L) matrix; a channel is a tile ROW, a group C / G
  consecutive rows (groups narrower than a tile share it). The affine is per row.
- COLS, channels_last (N, 1, HxW, C): each sample is an (HxW, C) matrix; a channel is a tile COLUMN, a group C / G
  consecutive columns. The affine is per column.
- GRID, contiguous rank 2 (N, C) (HxW = 1): ONE (N, C) matrix; a sample is a tile row, a group C / G consecutive
  columns of it: N * G statistics of C / G elements each.

Why not the NCHW program (aten_group_norm_nchw.py) or the engine: both hold a statistic or an affine coefficient
constant over a whole tile (NCHW: a channel is whole planes; the engine: a channel is a whole tile column of an
aligned layout with packed spread matrices). Here the coefficient changes from one tile row (or column) to the next,
so the program carries per-lane coefficient TILES: float32 tables of 32 values (column 0 for a per-row value, row 0
for a per-column value) that the unpacker broadcasts into DEST without loss (unary_bcast of a float32 id unpacked
to DEST), and per-row / per-column partial sums.

Blocking model (op_design.md, *Lanes path*):
- Unit (the core-assignment grain; a unit holds whole statistics, so no cross-core combine): ROWS the smallest run of
  a sample's tile rows holding whole groups (lcm(C / G, 32) / 32 tile rows), COLS a sample, GRID one tile row of
  (N, C) (32 samples). A unit's tiles are a contiguous run of x's flat tile order. Units are split over the grid in
  contiguous chunks; a core walks its units one after another, each resident in L1 (cb_x is sized to the largest
  unit and every unit takes all of its pages, so each starts at the ring's base).
- Windows (one DEST acquire each): the moment update accumulates d = x - p lane-wise in two fp32 DEST tiles over a
  window's tiles, padded lanes selected to 0. ROWS: a window is a tile row (per-row pivots, then a row sum per row);
  COLS: a tile column (per-column pivots, a column sum per column); GRID: a group (per-sample pivots over the group's
  columns, a row sum per sample).
- Solve: ROWS / COLS on the reader (float64 sums of the row / column partials per group, then e, var, rstd,
  mean = p + e, as the NCHW path), the tables of the normalize written per tile row / column. GRID on the SFPU
  (N * G statistics): e = S1 / L, var = max(S2 / L - e^2, 0), rstd = 1 / sqrt(var + eps) (NaN when var + eps < 0),
  mean = p + e, per sample lane.
- Residency: a unit stays in L1 when it fits (`resident`: x crosses DRAM once). Otherwise (ROWS / COLS, `streamed`)
  its tiles go through a ring twice in window order, pass 1 for the moments and pass 2 for the normalize (2R + 1W),
  and each group's pivot element is read from DRAM by itself. GRID units (one tile row) always stay resident.
- Normalize: y = (x - mean) * a + b, a = rstd * w (the reader's float32 product; GRID: ((x - mean) * rstd) * w + b),
  in fp32 on the SFPU, rounded once; padding stored as 0.
- mean / rstd: ROWS / COLS records to core 0 (16 bytes per group, the NCHW path's assembly); GRID: each unit's core
  writes its own tile row of the (N, G) tiles.

Every knob below is a module constant read only by `_plan`; the kernels derive everything else from the plan.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from . import aten_group_norm_engine as _engine

KERNEL_DIR = Path(__file__).parent / "kernels"
TILE = 32

# ---------------------------------------------------------------------------------------------------------------
# Knobs (single source)
# ---------------------------------------------------------------------------------------------------------------
LOAD_BATCH_TILES = 8  # x tiles read per reader barrier
STORE_BATCH_TILES = 8  # output tiles written per writer barrier
OUTPUT_DEPTH_BATCHES = 2  # cb_out depth in store batches
TABLE_DEPTH_WINDOWS = 2  # cb_pivots / cb_coefs / cb_partials depth in windows (the reader fills one while compute uses one)
STREAM_RING_BATCHES = 8  # streamed regime (ROWS / COLS): cb_x is a ring of this many load batches
L1_BUDGET_BYTES = _engine.L1_BUDGET_BYTES  # per-core L1 the op's CBs may take (shared with the engine)
# Refinement 5: a float32 x is unpacked straight to DEST (cb_x: every consumer is a CopyTile into the SFPU passes),
# so no element loses its low 13 mantissa bits in SrcA (tf32). Off: through SrcA, tf32-grade.
FP32_X_TO_DEST = True

ROWS, COLS, GRID = 0, 1, 2
MODE_NAMES = {ROWS: "rows", COLS: "cols", GRID: "grid"}

NOC_ROW_READ_BYTES = 64  # one aligned read of a weight / bias face row (16 elements)
FACE_ROW_ELEMS = 16
SLOT_BYTES = 16  # one statistics record (4 float32 words), the NoC's L1 write alignment
SEG_WORDS = 4
COEFS_PER_WINDOW = 3  # ROWS / COLS normalize tables per tile row / column: mean, rstd * weight, bias

# CB indices
CB_X = 0  # the unit's x tiles (resident while the unit is processed)
CB_OUT = 1  # normalized tiles, compute -> writer
CB_PIVOTS = 2  # reader -> compute: one float32 pivot table per moment window
CB_PARTIALS = 3  # compute -> reader (ROWS / COLS): two float32 tiles per window (row / column sums of d, d^2)
CB_COEFS = 4  # reader -> compute: normalize tables (ROWS / COLS: 4 per window; GRID: weight, bias per tile column)
CB_GSTATS = 5  # GRID, compute -> compute: mean, rstd tiles per group (per-sample values in column 0)
CB_GSTATS_OUT = 6  # GRID with statistics, compute -> writer: the same two tiles per group
CB_STAGE = 7  # reader scratch: weight / bias face rows, group sums (float64), group records
CB_STATS_INBOX = 8  # core 0 (ROWS / COLS with statistics): (mean, rstd) records of every (sample, group)
CB_STATS_TILES = 9  # the writer's (N, G) mean / rstd tile images before they are written

SEM_STATS = 0  # core 0: (sample, group) records arrived

TABLE_CBS = (CB_PIVOTS, CB_COEFS, CB_GSTATS)  # float32 ids read only by unary_bcast: unpacked straight to DEST
NUM_CB_SLOTS = 64


def _round_up(value, multiple):
    return -(-value // multiple) * multiple


def _float_bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def lanes_mode(shape, memory_format):
    """The lanes layout of a call, or None when the call belongs to another program."""
    if memory_format == "channels_last":
        return COLS
    return {2: GRID, 3: ROWS}.get(len(shape))


def _geometry(shape, memory_format, num_groups):
    mode = lanes_mode(shape, memory_format)
    if mode == COLS:
        n, _, hxw, c = (int(d) for d in shape)
        mats, rows, cols, channels = n, hxw, c, c
        group_elems = (c // num_groups) * hxw
    elif mode == ROWS:
        n, c, length = (int(d) for d in shape)
        mats, rows, cols, channels = n, c, length, c
        group_elems = (c // num_groups) * length
    else:
        n, c = (int(d) for d in shape)
        mats, rows, cols, channels = 1, n, c, c
        group_elems = c // num_groups
    row_tiles, col_tiles = -(-rows // TILE), -(-cols // TILE)
    group_channels = channels // num_groups
    if mode == ROWS:
        block_rows = min(row_tiles, math.lcm(group_channels, TILE) // TILE)
        units_per_mat = -(-row_tiles // block_rows)
    elif mode == COLS:
        block_rows, units_per_mat = row_tiles, 1
    else:
        block_rows, units_per_mat = 1, row_tiles
    return dict(
        mode=mode,
        n_samples=int(shape[0]),
        channels=channels,
        num_groups=num_groups,
        group_channels=group_channels,
        group_elems=group_elems,
        mats=mats,
        rows=rows,
        cols=cols,
        row_tiles=row_tiles,
        col_tiles=col_tiles,
        last_rows=rows - TILE * (row_tiles - 1),
        last_cols=cols - TILE * (col_tiles - 1),
        block_rows=block_rows,  # tile rows of a unit (ROWS: the last unit of a sample may hold fewer)
        units_per_mat=units_per_mat,
        num_units=mats * units_per_mat,
        unit_tiles=block_rows * col_tiles,  # tiles of the largest unit
    )


def _plan(shape, memory_format, dtype, num_groups, grid, has_weight, has_bias, write_stats, l1_budget_bytes):
    geo = _geometry(shape, memory_format, num_groups)
    mode = geo["mode"]
    gx, gy = int(grid.x), int(grid.y)
    num_cores = max(1, min(gx * gy, geo["num_units"]))
    base, extra = divmod(geo["num_units"], num_cores)
    cores, first = [], 0
    for i in range(num_cores):
        count = base + (1 if i < extra else 0)
        cores.append(dict(core=(i % gx, i // gx), unit_first=first, unit_count=count))
        first += count

    tile_bytes = ttnn.tile_size(dtype)
    fp32_tile = ttnn.tile_size(ttnn.float32)
    channels, groups = geo["channels"], geo["num_groups"]
    # groups a unit holds: ROWS 32 * block_rows / (C / G) (or all of a sample's), COLS / GRID all of them
    unit_groups = groups if mode != ROWS else min(groups, -(-TILE * geo["block_rows"] // geo["group_channels"]))
    wb_rows = -(-channels // FACE_ROW_ELEMS) if (has_weight or has_bias) else 0
    # [weight / bias face rows][float64 sums per group][records per group][streamed: one pivot row read per group]
    stage_bytes = 2 * NOC_ROW_READ_BYTES * wb_rows + 2 * 8 * unit_groups + SLOT_BYTES * unit_groups
    n_records = geo["n_samples"] * groups
    stat_tiles = -(-geo["n_samples"] // TILE) * -(-groups // TILE)
    group_tiles = -(-groups // TILE)  # GRID: stats tiles of one tile row of samples

    windows = TABLE_DEPTH_WINDOWS

    def inventory(x_pages, streamed):
        stage = stage_bytes + (NOC_ROW_READ_BYTES * unit_groups if streamed else 0)
        inv = [
            # (cb, pages, page bytes, dtype)
            (CB_X, x_pages, tile_bytes, dtype),
            (CB_OUT, OUTPUT_DEPTH_BATCHES * STORE_BATCH_TILES, tile_bytes, dtype),
            (CB_PIVOTS, windows, fp32_tile, ttnn.float32),
            (CB_STAGE, 1, _round_up(max(stage, NOC_ROW_READ_BYTES), NOC_ROW_READ_BYTES), ttnn.float32),
        ]
        if mode == GRID:
            inv += [
                (CB_COEFS, 2 * windows, fp32_tile, ttnn.float32),
                (CB_GSTATS, 2 * groups, fp32_tile, ttnn.float32),
            ]
            if write_stats:
                inv += [
                    (CB_GSTATS_OUT, 2 * windows, fp32_tile, ttnn.float32),
                    (CB_STATS_TILES, 2 * group_tiles, tile_bytes, dtype),
                ]
        else:
            inv += [
                (CB_PARTIALS, 2 * windows, fp32_tile, ttnn.float32),
                (CB_COEFS, COEFS_PER_WINDOW * windows, fp32_tile, ttnn.float32),
            ]
            if write_stats:
                inv += [
                    (CB_STATS_INBOX, 1, _round_up(SLOT_BYTES * n_records, NOC_ROW_READ_BYTES), ttnn.float32),
                    (CB_STATS_TILES, 2 * stat_tiles, tile_bytes, dtype),
                ]
        return inv

    def l1_of(inv):
        return sum(p * b for _, p, b, _ in inv)

    streamed = False
    inv = inventory(geo["unit_tiles"], False)
    if mode != GRID and l1_of(inv) > l1_budget_bytes:
        # The unit does not stay resident: stream it twice through a ring (pass 1 moments, pass 2 normalize).
        streamed = True
        inv = inventory(min(geo["unit_tiles"], STREAM_RING_BATCHES * LOAD_BATCH_TILES), True)
    l1_bytes = sum(p * b for _, p, b, _ in inv)
    if l1_bytes > l1_budget_bytes:
        raise ValueError(
            f"aten_group_norm: the {MODE_NAMES[mode]} plan needs {l1_bytes} B of L1 per core (budget {l1_budget_bytes}; "
            f"units of {geo['unit_tiles']} tiles, {groups} groups)"
        )
    return dict(
        geo,
        regime="streamed" if streamed else "resident",
        x_pages=inv[0][1],
        cores=cores,
        num_cores=num_cores,
        max_units=max(c["unit_count"] for c in cores),
        unit_groups=unit_groups,
        wb_rows=wb_rows,
        stat_tiles=stat_tiles,
        group_tiles=group_tiles,
        cb_inventory=inv,
        l1_bytes_per_core=l1_bytes,
        tile_bytes=tile_bytes,
    )


def plan_lanes(x, num_groups, memory_format="contiguous", *, has_weight=False, has_bias=False, write_stats=False,
               l1_budget_bytes=None):
    """The plan a call would run (tests may assert its mode and split)."""
    return _plan(
        tuple(int(d) for d in x.shape),
        memory_format,
        x.dtype,
        int(num_groups),
        x.device().compute_with_storage_grid_size(),
        has_weight,
        has_bias,
        write_stats,
        L1_BUDGET_BYTES if l1_budget_bytes is None else l1_budget_bytes,
    )


def _core_range_set(cores):
    ranges = []
    for x, y in sorted(cores, key=lambda c: (c[1], c[0])):
        if ranges and ranges[-1][2] == y and ranges[-1][1] + 1 == x:
            ranges[-1][1] = x
        else:
            ranges.append([x, x, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(x1, y)) for x0, x1, y in ranges])


def _create_program_descriptor(x, out, weight, bias, stats, *, plan, epsilon, cfg):
    device = x.device()
    mean, rstd = stats if stats is not None else (None, None)
    all_cores = _core_range_set([c["core"] for c in plan["cores"]])
    write_stats = stats is not None
    elem_bytes = 4 if x.dtype == ttnn.float32 else 2

    cbs = [
        ttnn.CBDescriptor(
            total_size=pages * page_bytes,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb, data_format=dt, page_size=page_bytes)],
        )
        for cb, pages, page_bytes, dt in plan["cb_inventory"]
    ]

    named = [
        ("mode", plan["mode"]),
        ("cb_x", CB_X),
        ("cb_out", CB_OUT),
        ("cb_pivots", CB_PIVOTS),
        ("cb_partials", CB_PARTIALS),
        ("cb_coefs", CB_COEFS),
        ("cb_gstats", CB_GSTATS),
        ("cb_gstats_out", CB_GSTATS_OUT),
        ("cb_stage", CB_STAGE),
        ("cb_stats_inbox", CB_STATS_INBOX),
        ("cb_stats_tiles", CB_STATS_TILES),
        ("sem_stats", SEM_STATS),
        ("n_samples", plan["n_samples"]),
        ("channels", plan["channels"]),
        ("num_groups", plan["num_groups"]),
        ("group_channels", plan["group_channels"]),
        ("group_elems", plan["group_elems"]),
        ("rows", plan["rows"]),
        ("cols", plan["cols"]),
        ("row_tiles", plan["row_tiles"]),
        ("col_tiles", plan["col_tiles"]),
        ("last_rows", plan["last_rows"]),
        ("last_cols", plan["last_cols"]),
        ("block_rows", plan["block_rows"]),
        ("units_per_mat", plan["units_per_mat"]),
        ("unit_tiles", plan["unit_tiles"]),
        ("coefs_per_window", COEFS_PER_WINDOW),
        ("streamed", 1 if plan["regime"] == "streamed" else 0),
        ("x_pages", plan["x_pages"]),
        ("unit_groups", plan["unit_groups"]),
        ("wb_rows", plan["wb_rows"]),
        ("stat_tiles", plan["stat_tiles"]),
        ("group_tiles", plan["group_tiles"]),
        ("has_weight", 1 if weight is not None else 0),
        ("has_bias", 1 if bias is not None else 0),
        ("write_stats", 1 if write_stats else 0),
        ("eps_bits", _float_bits(epsilon)),
        ("inv_group_elems_bits", _float_bits(1.0 / plan["group_elems"])),
        ("elem_bytes", elem_bytes),
        ("load_batch_tiles", LOAD_BATCH_TILES),
        ("store_batch_tiles", STORE_BATCH_TILES),
        ("row_read_bytes", NOC_ROW_READ_BYTES),
        ("slot_bytes", SLOT_BYTES),
        ("seg_words", SEG_WORDS),
    ]

    reader_ct = []
    for t in (x, weight, bias):
        reader_ct.extend((ttnn.TensorAccessorArgs(t) if t is not None else ttnn.TensorAccessorArgs()).get_compile_time_args())
    writer_ct = []
    for t in (out, mean, rstd):
        writer_ct.extend((ttnn.TensorAccessorArgs(t) if t is not None else ttnn.TensorAccessorArgs()).get_compile_time_args())

    stats_core = device.worker_core_from_logical_core(ttnn.CoreCoord(*plan["cores"][0]["core"]))
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, c in enumerate(plan["cores"]):
        x0, y0 = c["core"]
        reader_rt[x0][y0] = [c["unit_first"], c["unit_count"], stats_core.x, stats_core.y]
        writer_rt[x0][y0] = [c["unit_first"], c["unit_count"], 1 if i == 0 else 0]
        compute_rt[x0][y0] = [c["unit_first"], c["unit_count"]]

    unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * NUM_CB_SLOTS
    for cb in TABLE_CBS:
        unpack_to_dest_mode[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if x.dtype == ttnn.float32 and FP32_X_TO_DEST and cfg.fp32_dest_acc_en:
        unpack_to_dest_mode[CB_X] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=cfg.math_fidelity,
        math_approx_mode=cfg.math_approx_mode,
        fp32_dest_acc_en=cfg.fp32_dest_acc_en,
        dst_full_sync_en=cfg.dst_full_sync_en,
    )
    compute_config.unpack_to_dest_mode = unpack_to_dest_mode
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "lanes_group_norm_reader.cpp"),
            core_ranges=all_cores,
            compile_time_args=reader_ct,
            named_compile_time_args=named,
            runtime_args=reader_rt,
            common_runtime_args=[0, 0, 0],
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "lanes_group_norm_writer.cpp"),
            core_ranges=all_cores,
            compile_time_args=writer_ct,
            named_compile_time_args=named,
            runtime_args=writer_rt,
            common_runtime_args=[0, 0, 0],
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "lanes_group_norm_compute.cpp"),
            core_ranges=all_cores,
            compile_time_args=[],
            named_compile_time_args=named,
            runtime_args=compute_rt,
            config=compute_config,
        ),
    ]
    descriptor = ttnn.ProgramDescriptor(
        kernels=kernels,
        semaphores=[ttnn.SemaphoreDescriptor(id=SEM_STATS, core_ranges=all_cores, initial_value=0)],
        cbs=cbs,
    )
    return {"descriptor": descriptor, "plan": plan}


def _patch(cached, x, out, weight, bias, stats):
    mean, rstd = stats if stats is not None else (None, None)
    descriptor = cached["descriptor"]
    descriptor.kernels[0].common_runtime_args = [
        x.buffer_address(),
        weight.buffer_address() if weight is not None else 0,
        bias.buffer_address() if bias is not None else 0,
    ]
    descriptor.kernels[1].common_runtime_args = [
        out.buffer_address(),
        mean.buffer_address() if mean is not None else 0,
        rstd.buffer_address() if rstd is not None else 0,
    ]
    return descriptor


_PROGRAMS = {}


def _key(x, weight, bias, stats, num_groups, epsilon, memory_format, output_memory_config, cfg, budget):
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    return (
        device.id(),
        (int(grid.x), int(grid.y)),
        tuple(int(d) for d in x.shape),
        memory_format,
        str(x.dtype),
        str(x.memory_config()),
        None if weight is None else str(weight.memory_config()),
        None if bias is None else str(bias.memory_config()),
        None if stats is None else tuple(str(t.memory_config()) for t in stats),
        int(num_groups),
        struct.pack("<f", float(epsilon)),
        str(output_memory_config),
        str(cfg.math_fidelity),
        bool(cfg.math_approx_mode),
        bool(cfg.fp32_dest_acc_en),
        FP32_X_TO_DEST,
        budget,
    )


def lanes_group_norm(x, weight, bias, num_groups, epsilon, *, memory_format, stats_outputs, output_memory_config, cfg):
    """The lanes program: one generic_op. Returns out; `stats_outputs` (mean, rstd) are written when given."""
    device = x.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([int(d) for d in x.shape]), x.dtype, ttnn.TILE_LAYOUT, device, output_memory_config
    )

    def program(budget):
        key = _key(x, weight, bias, stats_outputs, num_groups, epsilon, memory_format, output_memory_config, cfg, budget)
        cached = _PROGRAMS.get(key)
        if cached is None:
            plan = _plan(
                tuple(int(d) for d in x.shape),
                memory_format,
                x.dtype,
                int(num_groups),
                device.compute_with_storage_grid_size(),
                weight is not None,
                bias is not None,
                stats_outputs is not None,
                budget,
            )
            cached = _create_program_descriptor(
                x, out, weight, bias, stats_outputs, plan=plan, epsilon=float(epsilon), cfg=cfg
            )
            _PROGRAMS[key] = cached
        return cached

    cached = program(L1_BUDGET_BYTES)
    free = _engine._l1_free_bytes(device)
    if cached["plan"]["l1_bytes_per_core"] > free:
        quantum = _engine.L1_BUDGET_QUANTUM
        cached = program(max(0, free - _engine.L1_FREE_MARGIN_BYTES) // quantum * quantum)
    descriptor = _patch(cached, x, out, weight, bias, stats_outputs)
    io = [x]
    if weight is not None:
        io.append(weight)
    if bias is not None:
        io.append(bias)
    io.append(out)
    if stats_outputs is not None:
        io.extend(stats_outputs)
    ttnn.generic_op(io, descriptor)
    return out

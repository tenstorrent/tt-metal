# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""g6_permute, regime rows_tile_scatter: plan (input-tile split, block knobs) and ProgramDescriptor.

Work unit: one input tile, the page p_in(n, a, bt, wt) = ((n * tensor_a + a) * tensor_bt + bt) * tensor_wt + wt.
Each core owns a contiguous page range and cuts it into blocks of block_in_tiles pages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

REGIME = "rows_tile_scatter"

TILE_ROWS = 32
FACE_COLS = 16

CB_INPUT_TILES = 0

# Buffer-depth knob of cb_input_tiles; the allocated depth is min(INPUT_DEPTH, max_blocks_per_core).
INPUT_DEPTH = 2
# L1 the model leaves per core, the output's own L1 pages included (BB-05).
L1_OP_BUDGET_BYTES = 1347776
# Tuning cap on block_in_tiles on top of the L1 cap; None keeps the design value
# min(max_core_in_tiles, block_cap).
BLOCK_IN_TILES_LIMIT = None
# Each tile's row walk starts at a mod rows_live(bt), so cores with neighbouring a write different pages first.
STAGGER_ROWS = 1

READER_KERNEL_INDEX = 0
WRITER_KERNEL_INDEX = 1


@dataclass
class Plan:
    regime: str
    num_cores: int
    tensor_in_tiles: int
    tiles_per_core_g1: int
    tiles_per_core_g2: int
    block_in_tiles: int
    block_cap: int
    input_depth: int
    max_blocks_per_core: int
    num_blocks_g1: int
    num_blocks_g2: int
    stagger_rows: int
    core_roles: dict
    shape: tuple = ()
    tensor_at: int = 0
    tensor_bt: int = 0
    tensor_wt: int = 0
    all_cores: object = None
    assignment: list = field(default_factory=list)  # [(CoreCoord, start_page, num_pages)]


def _div_up(a, b):
    return (a + b - 1) // b


def worker_grid(device):
    """The grid the input-tile split spreads over; part of the program cache key."""
    return device.compute_with_storage_grid_size()


def out_l1_bytes_per_core(output_buffer_type, out_num_pages, out_bank_page_bytes, device):
    """The output's own L1 pages on one core; they count against L1_OP_BUDGET_BYTES (BB-05)."""
    if output_buffer_type != ttnn.BufferType.L1:
        return 0
    num_l1_banks = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
    return _div_up(out_num_pages, num_l1_banks) * out_bank_page_bytes


def split_units(grid, num_units, row_wise=False):
    """split_work_to_cores over the full grid plus each core's contiguous unit range, cores walked in
    the fill order: (num_cores, all_cores, units_g1, units_g2, [(core, start, count)]).
    Column-first is the default: a partly filled grid then starts its kernels ~300 ns closer
    together (Qwen cells, 12 to 32 cores); full-grid regimes measure flat either way."""
    num_cores, all_cores, core_group_1, core_group_2, units_g1, units_g2 = ttnn.split_work_to_cores(
        grid, num_units, row_wise=row_wise
    )
    assignment = []
    start = 0
    for group, per_core in ((core_group_1, units_g1), (core_group_2, units_g2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, row_wise):
            assignment.append((core, start, per_core))
            start += per_core
    assert start == num_units
    return num_cores, all_cores, units_g1, units_g2, assignment


# Unit split weighting for DRAM input (split_units_weighted): a core's share goes as
# run ** -SPLIT_RUN_ALPHA, run = the worker columns in its run of consecutive worker NoC columns.
# Perf 2: the DRAM reads of a worker row enter a run of columns over the run's boundary links, so the
# cores of the long run (7 columns between the DRAM columns on p150b) drain slower than those of the
# short one (4): equal split, FLUX_73 per-core finish spread ~9.5k cycles. 0.5: FLUX_73 23.2 -> 22.3 us,
# FLUX_74 80.6 -> 79.7 (flat); 1.0 overshoots (FLUX_74 84.4). L1 input splits equally: its banks sit one
# per worker, and the weighting only adds skew there (FLUX_74 L1 67.5 -> 77.8 us at 0.5).
# Measured carve-outs (they call split_units): rows_tile_scatter in DRAM ([1,64,100,256] 76.4 -> 81.9 us,
# [1,32,256,512] 173.9 -> 181.4) and nhwc_rm_transpose in DRAM ([1,128,256,32] 43.5 -> 45.1 us); both
# write scattered small pages, and their slow cores are not the long run's.
SPLIT_RUN_ALPHA = 0.5
# Fewer units than this per core: equal split (the weighted share must stay >= 1 unit).
SPLIT_WEIGHTED_MIN_UNITS_PER_CORE = 4

_COLUMN_RUNS = {}


def worker_column_runs(device, grid):
    """Per logical x: the worker columns in its run of consecutive worker NoC x coordinates. A gap in
    the worker x coordinates is a non-worker (DRAM, harvested, ...) column. Part of the cache key;
    fixed per device, so computed once."""
    key = (device.id(), grid.x, grid.y)
    runs = _COLUMN_RUNS.get(key)
    if runs is None:
        xs = [device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x for x in range(grid.x)]
        runs, start = [], 0
        for i in range(1, len(xs) + 1):
            if i == len(xs) or xs[i] != xs[i - 1] + 1:
                runs += [i - start] * (i - start)
                start = i
        runs = _COLUMN_RUNS[key] = tuple(runs)
    return runs


def split_units_weighted(device, grid, num_units, buffer_type, row_wise=False):
    """split_units with unequal contiguous ranges on DRAM input: a core's share is proportional to
    run ** -SPLIT_RUN_ALPHA (run = worker_column_runs of its column), largest-remainder rounded, cores
    walked in the same fill order. L1 input, or fewer than SPLIT_WEIGHTED_MIN_UNITS_PER_CORE units per
    core, is split_units. Returns split_units's tuple with units_g1 / units_g2 = max / min count."""
    if (
        buffer_type != ttnn.BufferType.DRAM
        or SPLIT_RUN_ALPHA == 0
        or num_units < SPLIT_WEIGHTED_MIN_UNITS_PER_CORE * grid.x * grid.y
    ):
        return split_units(grid, num_units, row_wise)
    num_cores, all_cores, core_group_1, core_group_2, _, _ = ttnn.split_work_to_cores(
        grid, num_units, row_wise=row_wise
    )
    cores = [c for group in (core_group_1, core_group_2) for c in ttnn.corerange_to_cores(group, None, row_wise)]
    runs = worker_column_runs(device, grid)
    weights = [runs[c.x] ** -SPLIT_RUN_ALPHA for c in cores]
    exact = [num_units * w / sum(weights) for w in weights]
    counts = [int(e) for e in exact]
    for i in sorted(range(len(cores)), key=lambda i: counts[i] - exact[i])[: num_units - sum(counts)]:
        counts[i] += 1
    assert sum(counts) == num_units and min(counts) >= 1
    assignment, start = [], 0
    for core, count in zip(cores, counts):
        assignment.append((core, start, count))
        start += count
    return num_cores, all_cores, max(counts), min(counts), assignment


def knob_key():
    """Host knobs that reach this regime's CT args; part of the program cache key."""
    return (INPUT_DEPTH, BLOCK_IN_TILES_LIMIT, STAGGER_ROWS)


def build_plan(input_tensor, canonical_dims) -> Plan:
    assert tuple(canonical_dims) == (0, 2, 1, 3), f"only regime {REGIME} is built"
    assert INPUT_DEPTH >= 1
    N, A, B, W = (int(d) for d in input_tensor.shape)
    tensor_at = _div_up(A, TILE_ROWS)
    tensor_bt = _div_up(B, TILE_ROWS)
    tensor_wt = _div_up(W, TILE_ROWS)
    tensor_in_tiles = N * A * tensor_bt * tensor_wt
    tensor_out_tiles = N * B * tensor_at * tensor_wt
    assert tensor_in_tiles == input_tensor.buffer_num_pages()
    in_page_bytes = input_tensor.buffer_page_size()

    out_l1 = out_l1_bytes_per_core(
        input_tensor.memory_config().buffer_type, tensor_out_tiles, in_page_bytes, input_tensor.device()
    )
    block_cap = (L1_OP_BUDGET_BYTES - out_l1) // (INPUT_DEPTH * in_page_bytes)
    if block_cap < 1:
        raise RuntimeError(
            f"g6_permute: shape {[N, A, B, W]} leaves no room for one input block within "
            f"{L1_OP_BUDGET_BYTES} B of L1 per core (output pages take {out_l1} B)"
        )

    # Equal split: the DRAM weighting measured slower here (SPLIT_RUN_ALPHA).
    num_cores, all_cores, tiles_g1, tiles_g2, assignment = split_units(
        worker_grid(input_tensor.device()), tensor_in_tiles
    )

    block_in_tiles = min(tiles_g1, block_cap)
    if BLOCK_IN_TILES_LIMIT is not None:
        block_in_tiles = min(block_in_tiles, BLOCK_IN_TILES_LIMIT)
    assert block_in_tiles >= 1
    max_blocks_per_core = _div_up(tiles_g1, block_in_tiles)
    input_depth = min(INPUT_DEPTH, max_blocks_per_core)

    core_roles = {f"{c.x},{c.y}": f"{REGIME} reader+writer input pages [{s}, {s + n})" for c, s, n in assignment}

    return Plan(
        regime=REGIME,
        num_cores=num_cores,
        tensor_in_tiles=tensor_in_tiles,
        tiles_per_core_g1=tiles_g1,
        tiles_per_core_g2=tiles_g2,
        block_in_tiles=block_in_tiles,
        block_cap=block_cap,
        input_depth=input_depth,
        max_blocks_per_core=max_blocks_per_core,
        num_blocks_g1=_div_up(tiles_g1, block_in_tiles),
        num_blocks_g2=_div_up(tiles_g2, block_in_tiles),
        stagger_rows=STAGGER_ROWS,
        core_roles=core_roles,
        shape=(N, A, B, W),
        tensor_at=tensor_at,
        tensor_bt=tensor_bt,
        tensor_wt=tensor_wt,
        all_cores=all_cores,
        assignment=assignment,
    )


def _start_coords(plan: Plan, page):
    """(n, a, bt, wt) of input page `page`; the kernels advance them without dividing."""
    wt = page % plan.tensor_wt
    rest = page // plan.tensor_wt
    bt = rest % plan.tensor_bt
    rest //= plan.tensor_bt
    A = plan.shape[1]
    return rest // A, rest % A, bt, wt


def create_program_descriptor(plan: Plan, input_tensor, output_tensor) -> ttnn.ProgramDescriptor:
    """Descriptor for one plan. Buffer addresses are common runtime args (index 0) so a cached
    descriptor is re-dispatched by patching them; everything else is fixed per plan."""
    N, A, B, W = plan.shape
    in_page_bytes = input_tensor.buffer_page_size()
    face_row_bytes = FACE_COLS * input_tensor.element_size()
    assert in_page_bytes == output_tensor.buffer_page_size()
    assert in_page_bytes == 4 * FACE_COLS * face_row_bytes

    cbs = [
        ttnn.CBDescriptor(
            total_size=plan.input_depth * plan.block_in_tiles * in_page_bytes,
            core_ranges=plan.all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=CB_INPUT_TILES, data_format=input_tensor.dtype, page_size=in_page_bytes
                )
            ],
        )
    ]

    shared_ct_args = [
        CB_INPUT_TILES,
        A,
        B,
        plan.tensor_at,
        plan.tensor_bt,
        plan.tensor_wt,
        plan.block_in_tiles,
        face_row_bytes,
        in_page_bytes,
        plan.stagger_rows,
    ]
    reader_ct_args = [*shared_ct_args, *ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()]
    writer_ct_args = [*shared_ct_args, *ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()]

    per_core_rt_args = ttnn.RuntimeArgs()
    for core, start, count in plan.assignment:
        per_core_rt_args[core.x][core.y] = [start, count, *_start_coords(plan, start)]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_permute_reader.cpp"),
        core_ranges=plan.all_cores,
        compile_time_args=reader_ct_args,
        runtime_args=per_core_rt_args,
        common_runtime_args=[input_tensor.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_permute_writer.cpp"),
        core_ranges=plan.all_cores,
        compile_time_args=writer_ct_args,
        runtime_args=per_core_rt_args,
        common_runtime_args=[output_tensor.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )
    kernels = [None, None]
    kernels[READER_KERNEL_INDEX] = reader
    kernels[WRITER_KERNEL_INDEX] = writer
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

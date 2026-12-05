# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_triu program descriptor: the plan (Blocking Model knobs), CBs, kernels, args.

Every block knob (block_tiles, cb_depth_blocks, num_cores, min_tiles_per_core) is defined once
here; CB page counts, per-core (first_tile, core_tiles) and kernel trip counts derive from it.
The diagonal `d` is a common runtime arg rewritten on every call, so calls that differ only in
`d` share one cached program (op_design.md R4).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE_DIM = 32

# BB-05: L1 the op may use per core.
L1_BUDGET = 1347776

# Host knobs (op_design.md Blocking Model; values co-tuned on device in Refinement 1, see changelog.md).
CB_DEPTH_BLOCKS = 2  # requested depth of cb_input_tiles in blocks
MIN_TILES_PER_CORE = 4  # R1: c1 runs on 64 cores x 4 tiles (-8% vs 110 cores x 2-3 tiles); c2 still fills the grid
BLOCK_TILES_REQUEST = None  # None = whole per-core assignment (clamped by the L1 cap)
# Tile -> core assignment: "cyclic" (core k owns t = k + m*num_cores; balances reads, staggers banks)
# or "contiguous" (core k owns one consecutive range of flat tile indices, split_work_to_cores style).
# R1: contiguous measured faster on c1 / c4 (~-8%) and c2 (~-6%), so it is the default.
CORE_ASSIGNMENT = "contiguous"
_ASSIGNMENTS = ("cyclic", "contiguous")

# CB slots (semantic names).
CB_INPUT_TILES = 0
CB_ZERO_TILE = 1

# Common runtime-arg slots (per-call values).
_COMMON_ADDR = 0  # reader: input address, writer: output address
_COMMON_DIAGONAL = 1  # clamped d, int32 bit pattern
_NUM_COMMON_ARGS = 2


@dataclass(frozen=True)
class G6TriuPlan:
    tensor_h_tiles: int
    tensor_w_tiles: int
    total_tiles: int
    page_bytes: int
    num_cores: int
    core_tiles_max: int
    block_tiles: int
    block_tiles_cap: int
    cb_depth_blocks: int
    eff_depth: int
    num_blocks_max: int
    footprint_bytes: int
    grid: tuple
    core_assignment: str
    tile_stride: int  # distance between consecutive entries of a core's tile list (kernel CT arg)


def _div_up(a, b):
    return -(-a // b)


@lru_cache(maxsize=None)
def compute_plan(
    shape, page_bytes, grid, cb_depth_blocks, min_tiles_per_core, block_tiles_request, core_assignment="cyclic"
) -> G6TriuPlan:
    if core_assignment not in _ASSIGNMENTS:
        raise ValueError(f"g6_triu: core_assignment must be one of {_ASSIGNMENTS}, got {core_assignment!r}")
    H, W = shape[-2], shape[-1]
    batch = 1
    for s in shape[:-2]:
        batch *= s
    Ht = _div_up(H, TILE_DIM)
    Wt = _div_up(W, TILE_DIM)
    total_tiles = batch * Ht * Wt

    grid_cores = grid[0] * grid[1]
    num_cores = max(1, min(grid_cores, _div_up(total_tiles, min_tiles_per_core)))
    core_tiles_max = _div_up(total_tiles, num_cores)

    block_tiles_cap = (L1_BUDGET - page_bytes) // (page_bytes * cb_depth_blocks)
    block_tiles = core_tiles_max if block_tiles_request is None else block_tiles_request
    block_tiles = max(1, min(block_tiles, core_tiles_max, block_tiles_cap))
    num_blocks_max = _div_up(core_tiles_max, block_tiles)
    eff_depth = max(1, min(cb_depth_blocks, num_blocks_max))
    footprint = page_bytes * (block_tiles * eff_depth + 1)
    if footprint > L1_BUDGET:
        raise ValueError(f"g6_triu: L1 footprint {footprint} B exceeds the bound {L1_BUDGET} B")

    return G6TriuPlan(
        tensor_h_tiles=Ht,
        tensor_w_tiles=Wt,
        total_tiles=total_tiles,
        page_bytes=page_bytes,
        num_cores=num_cores,
        core_tiles_max=core_tiles_max,
        block_tiles=block_tiles,
        block_tiles_cap=block_tiles_cap,
        cb_depth_blocks=cb_depth_blocks,
        eff_depth=eff_depth,
        num_blocks_max=num_blocks_max,
        footprint_bytes=footprint,
        grid=grid,
        core_assignment=core_assignment,
        tile_stride=num_cores if core_assignment == "cyclic" else 1,
    )


def core_assignment(plan: G6TriuPlan):
    """Per-core (x, y, first_tile, core_tiles); a core's list is t = first_tile + m * plan.tile_stride.

    cyclic: core k owns t = k + m*num_cores. contiguous: core k owns one consecutive range; the first
    total % num_cores cores get one extra tile. Either way the per-core counts are identical.
    """
    cores = ttnn.grid_to_cores(plan.num_cores, plan.grid[0], plan.grid[1], True)
    base, extra = divmod(plan.total_tiles, plan.num_cores)
    out = []
    start = 0
    for k, core in enumerate(cores):
        core_tiles = base + (1 if k < extra else 0)
        first_tile = k if plan.core_assignment == "cyclic" else start
        out.append((core.x, core.y, first_tile, core_tiles))
        start += core_tiles
    return out


def _core_range_set(assignment):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y, _, _ in assignment])


def _cb(index, page_size, num_pages, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=page_size * num_pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def _build_program_descriptor(plan: G6TriuPlan, input_tensor, output_tensor) -> ttnn.ProgramDescriptor:
    assignment = core_assignment(plan)
    cores = _core_range_set(assignment)
    dtype = input_tensor.dtype

    cbs = [
        _cb(CB_INPUT_TILES, plan.page_bytes, plan.block_tiles * plan.eff_depth, dtype, cores),
        _cb(CB_ZERO_TILE, plan.page_bytes, 1, dtype, cores),
    ]

    geometry_ct = [plan.block_tiles, plan.tensor_w_tiles, plan.tensor_h_tiles, plan.tile_stride, plan.page_bytes]
    reader_ct = [CB_INPUT_TILES] + geometry_ct
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    writer_ct = [CB_INPUT_TILES, CB_ZERO_TILE] + geometry_ct
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for x, y, first_tile, core_tiles in assignment:
        reader_rt[x][y] = [first_tile, core_tiles]
        writer_rt[x][y] = [first_tile, core_tiles]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_triu_reader.cpp"),
        core_ranges=cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0] * _NUM_COMMON_ARGS,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_triu_writer.cpp"),
        core_ranges=cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * _NUM_COMMON_ARGS,
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)


# BB-07: built once per key (the frozen plan carries shape, page size, grid and every knob; dtype is
# the CB format; layout and DRAM-interleaved placement are fixed by validate()). On a hit only the
# common runtime args change: the two buffer addresses and the clamped diagonal.
_DESCRIPTOR_CACHE = {}


def create_program_descriptor(plan: G6TriuPlan, input_tensor, output_tensor, d: int) -> ttnn.ProgramDescriptor:
    key = (plan, input_tensor.dtype)
    pd = _DESCRIPTOR_CACHE.get(key)
    if pd is None:
        pd = _build_program_descriptor(plan, input_tensor, output_tensor)
        _DESCRIPTOR_CACHE[key] = pd
    d_bits = d & 0xFFFFFFFF
    reader, writer = pd.kernels[0], pd.kernels[1]
    reader.common_runtime_args = [input_tensor.buffer_address(), d_bits]
    writer.common_runtime_args = [output_tensor.buffer_address(), d_bits]
    return pd

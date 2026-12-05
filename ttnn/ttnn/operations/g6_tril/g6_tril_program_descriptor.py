# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_tril program descriptor: the plan (Blocking Model knobs), CBs, kernels, args.

Every block knob is defined once (module constants / G6TrilPlan) and every CB size, trip count
and kernel arg derives from it. Nothing that depends on the diagonal is compiled in: d_eff is a
common runtime arg of both kernels, patched on every call together with the buffer address, so
one cached program serves every diagonal of a shape (rule 4, BB-07).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE_DIM = 32
REGIME_STORE_ROUTE = "store_route"

# BB-05: L1 the op may use per core.
L1_BUDGET_BYTES = 1347776

# Host knobs (op_design.md "Committed scheme" / "Buffer-depth knobs" / "Mechanism caps").
MIN_TILES_PER_CORE = 1
INPUT_DEPTH = 2

# Refinement 1 latency-chain knobs (single source; carried in G6TrilPlan, compiled as CT switches).
# MASK_FACE_NOC_ZERO: the all-zero faces of a partial tile are zeroed by one NoC write from the
#   firmware-zeroed MEM_ZEROS_BASE instead of RISC stores (the mask was the critical link of c1).
# ZERO_SOURCE: "mem_zeros" writes every zero output tile straight from MEM_ZEROS_BASE (MEM_ZEROS_SIZE
#   chunks); "zero_page" fills one resident zero page first (prepare_zero_tile + barrier).
MASK_FACE_NOC_ZERO = True
ZERO_SOURCE_MEM_ZEROS = "mem_zeros"
ZERO_SOURCE_ZERO_PAGE = "zero_page"
ZERO_SOURCE = ZERO_SOURCE_ZERO_PAGE
# NZ_REVERSE_CORES: split the nonzero list over the cores in reverse order, so the +1 extras of the two
#   class lists land on disjoint cores (balanced per-core write count, and most cut tiles of a lower
#   triangle sit on single-nonzero-tile cores).
NZ_REVERSE_CORES = True
# CORE_PLACEMENT: how core index c maps onto the grid (noc_placement): "row" enumerates row by row;
#   "diagonal" walks the anti-diagonals x + y = const, so consecutive list ranks (consecutive DRAM
#   banks) are spread over both grid axes.
PLACEMENT_ROW = "row"
PLACEMENT_DIAGONAL = "diagonal"
CORE_PLACEMENT = PLACEMENT_ROW
# BANK_STAGGER: each core walks its nonzero and zero ranges from offset (core % count), wrapping.
BANK_STAGGER = False

# Refinement 2 cross-RISC knobs (single source; carried in G6TrilPlan, compiled as CT switches).
# MASK_SPLIT: a partial tile is written face by face; zero faces straight from MEM_ZEROS_BASE, and its
#   partial faces are masked in parallel on both DM RISCs (reader: even-ordinal, writer: odd-ordinal).
#   The reader pushes a block as soon as it lands.
MASK_SPLIT = False
# READER_ZERO_PCT: share (%) of each core's zero-list range written by the reader (tail of the range,
#   after its first read barrier, from its own zero page); 0 = the writer writes every zero tile.
READER_ZERO_PCT = 50
# READ_TRID: per-tile read transaction ids; each tile is pushed to the writer as soon as it lands.
READ_TRID = False

# CB slots (semantic names).
CB_INPUT_TILES = 0  # nonzero input tiles, reader -> writer, masked in place
CB_ZERO_TILE = 1  # one resident 0x0000 page: source of the writer's zero-tile writes
CB_READER_ZERO_TILE = 2  # the reader's own 0x0000 page (READER_ZERO_PCT > 0): source of its zero writes


def block_tiles_cap(tile_bytes: int) -> int:
    """Largest block whose depth-INPUT_DEPTH ring plus the two zero pages fits the L1 bound."""
    return (L1_BUDGET_BYTES - 2 * tile_bytes) // (INPUT_DEPTH * tile_bytes)


@dataclass(frozen=True)
class G6TrilPlan:
    regime: str
    H: int
    W: int
    tensor_h_tiles: int
    tensor_w_tiles: int
    total_tiles: int
    grid: tuple
    num_cores: int
    block_tiles: int
    input_depth: int
    tile_bytes: int
    footprint_bytes: int
    mask_face_noc_zero: bool
    zero_source: str
    nz_reverse_cores: bool
    core_placement: str
    bank_stagger: bool
    mask_split: bool
    reader_zero_pct: int
    read_trid: bool


@lru_cache(maxsize=None)
def compute_plan(H: int, W: int, grid: tuple, tile_bytes: int) -> G6TrilPlan:
    ht = -(-H // TILE_DIM)
    wt = -(-W // TILE_DIM)
    total = ht * wt
    if total >= 2**31 or H >= 2**30 or W >= 2**30:
        raise ValueError("g6_tril: shape exceeds the int32 kernel arithmetic range")
    grid_cores = grid[0] * grid[1]
    num_cores = min(grid_cores, -(-total // MIN_TILES_PER_CORE))
    per_core = -(-total // num_cores)
    block_tiles = max(1, min(per_core, block_tiles_cap(tile_bytes)))
    max_blocks_per_core = -(-per_core // block_tiles)
    input_depth = max(1, min(INPUT_DEPTH, max_blocks_per_core))
    if not 0 <= READER_ZERO_PCT <= 100:
        raise ValueError("g6_tril: READER_ZERO_PCT must be a percentage")
    zero_pages = (1 if ZERO_SOURCE == ZERO_SOURCE_ZERO_PAGE else 0) + (1 if READER_ZERO_PCT > 0 else 0)
    footprint = tile_bytes * (block_tiles * input_depth + zero_pages)
    if footprint > L1_BUDGET_BYTES:
        raise ValueError(f"g6_tril: L1 footprint {footprint} B exceeds the bound {L1_BUDGET_BYTES} B")
    return G6TrilPlan(
        regime=REGIME_STORE_ROUTE,
        H=H,
        W=W,
        tensor_h_tiles=ht,
        tensor_w_tiles=wt,
        total_tiles=total,
        grid=grid,
        num_cores=num_cores,
        block_tiles=block_tiles,
        input_depth=input_depth,
        tile_bytes=tile_bytes,
        footprint_bytes=footprint,
        mask_face_noc_zero=MASK_FACE_NOC_ZERO,
        zero_source=ZERO_SOURCE,
        nz_reverse_cores=NZ_REVERSE_CORES,
        core_placement=CORE_PLACEMENT,
        bank_stagger=BANK_STAGGER,
        mask_split=MASK_SPLIT,
        reader_zero_pct=READER_ZERO_PCT,
        read_trid=READ_TRID,
    )


def _core_coords(plan: G6TrilPlan):
    """Core index c -> (x, y) under the plan's placement (noc_placement)."""
    gx, gy = plan.grid
    if plan.core_placement == PLACEMENT_DIAGONAL:
        order = sorted(((x, y) for y in range(gy) for x in range(gx)), key=lambda xy: (xy[0] + xy[1], xy[1]))
    else:
        order = [(c % gx, c // gx) for c in range(gx * gy)]
    return order[: plan.num_cores]


def _core_range_set(plan: G6TrilPlan) -> ttnn.CoreRangeSet:
    gx = plan.grid[0]
    if plan.core_placement != PLACEMENT_ROW and plan.num_cores < gx * plan.grid[1]:
        return ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in _core_coords(plan)]
        )
    full_rows, tail = divmod(plan.num_cores, gx)
    ranges = []
    if full_rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if tail:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(tail - 1, full_rows)))
    return ttnn.CoreRangeSet(ranges)


def _cb(index, page_size, num_pages, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=page_size * num_pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


# BB-07: built once per plan (+ dtype); the plan fixes shape, grid and every knob, and validate()
# fixes dtype/layout/placement. On a hit only the common RT args (address, d_eff) are rewritten.
_DESCRIPTOR_CACHE = {}

# Common RT arg slots; mirror COMMON_ARG_ADDR / COMMON_ARG_D_EFF in kernels/g6_tril_common.hpp.
_COMMON_ARG_ADDR = 0
_COMMON_ARG_D_EFF = 1
_COMMON_ARG_OUT_ADDR = 2
_NUM_COMMON_ARGS = 3


def _build_program_descriptor(plan: G6TrilPlan, x, out) -> ttnn.ProgramDescriptor:
    cores = _core_range_set(plan)
    cbs = [_cb(CB_INPUT_TILES, plan.tile_bytes, plan.block_tiles * plan.input_depth, x.dtype, cores)]
    if plan.zero_source == ZERO_SOURCE_ZERO_PAGE:
        cbs.append(_cb(CB_ZERO_TILE, plan.tile_bytes, 1, x.dtype, cores))
    if plan.reader_zero_pct > 0:
        cbs.append(_cb(CB_READER_ZERO_TILE, plan.tile_bytes, 1, x.dtype, cores))
    common_ct = [
        plan.tensor_h_tiles,
        plan.tensor_w_tiles,
        plan.num_cores,
        plan.block_tiles,
        CB_INPUT_TILES,
        CB_ZERO_TILE,
        plan.tile_bytes,
        int(plan.mask_face_noc_zero),
        int(plan.zero_source == ZERO_SOURCE_MEM_ZEROS),
        int(plan.nz_reverse_cores),
        int(plan.bank_stagger),
        int(plan.mask_split),
        plan.reader_zero_pct,
        CB_READER_ZERO_TILE,
        int(plan.read_trid),
    ]
    # The reader also carries the output accessor (mask_split face writes, reader zero writes).
    reader_ct = (
        common_ct
        + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    )
    writer_ct = common_ct + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for c, (cx, cy) in enumerate(_core_coords(plan)):
        reader_rt[cx][cy] = [c]
        writer_rt[cx][cy] = [c]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_tril_reader.cpp"),
        core_ranges=cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0] * _NUM_COMMON_ARGS,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_tril_writer.cpp"),
        core_ranges=cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * _NUM_COMMON_ARGS,
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)


def create_program_descriptor(plan: G6TrilPlan, x, out, d_eff: int) -> ttnn.ProgramDescriptor:
    """The cached descriptor of (plan, dtype) with this call's addresses and d_eff patched in."""
    key = (plan, x.dtype)
    pd = _DESCRIPTOR_CACHE.get(key)
    if pd is None:
        pd = _build_program_descriptor(plan, x, out)
        _DESCRIPTOR_CACHE[key] = pd
    d_word = d_eff & 0xFFFFFFFF
    reader, writer = pd.kernels
    for kernel, addr in ((reader, x.buffer_address()), (writer, out.buffer_address())):
        args = [0] * _NUM_COMMON_ARGS
        args[_COMMON_ARG_ADDR] = addr
        args[_COMMON_ARG_D_EFF] = d_word
        args[_COMMON_ARG_OUT_ADDR] = out.buffer_address()
        kernel.common_runtime_args = args
    return pd

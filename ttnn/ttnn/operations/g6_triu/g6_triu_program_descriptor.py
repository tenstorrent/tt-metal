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
# R2 cross-RISC rebalance. Within each tile class of a core's list, the reader (NCRISC / NoC0) issues the
# output write of READER_*_SHARE / SHARE_DEN of the tiles itself (evenly spread); the writer (BRISC / NoC1)
# issues the rest. 0 = writer writes all (the R1 shape, byte-identical schedule on the writer side).
SHARE_DEN = 4  # granularity of both shares (single source)
READER_ZERO_SHARE = 0  # zero-class tiles from the reader's zero page; R2: any share > 0 measured +12-35% on c1
READER_NZ_SHARE = 2  # keep (and non-split edge) tiles from their CB slots after the reader's barrier; R2: c2 -11%
# Edge-mask placement: "reader" = the reader clears every edge tile before its push (Phase 0 / R1);
# "owner" = whichever RISC writes an edge tile clears it just before writing it;
# "split" = each edge tile is halved: the reader clears + writes rows 0-15 (NoC0), the writer rows 16-31 (NoC1).
EDGE_MASK_RISC = "split"  # R2: c1 / c4 -20% (the RISC-V edge clear was the critical stage on diagonal cores)
_EDGE_MASK = {"reader": 0, "owner": 1, "split": 2}  # kernel CT encoding (g6_triu::EdgeMask)
# R3 issue order: rotate each core's walk to start at list position (first_tile // dram_banks) % core_tiles, so
# the grid's concurrent first requests spread over every DRAM bank instead of piling onto the few banks the
# contiguous per-core runs open on (c1: 4-tile runs on 8 banks -> 2 banks). False = R2 order (rot 0 everywhere).
BANK_STAGGER = True

# CB slots (semantic names).
CB_INPUT_TILES = 0
CB_ZERO_TILE = 1  # writer's zero page
CB_ZERO_TILE_READER = 2  # reader's zero page (allocated only when READER_ZERO_SHARE > 0 or EDGE_MASK_RISC == "split")
CB_RM_STAGING = 3  # R4 ROW_MAJOR input: reader-private staging (Staged) or cb_rm_rows, reader -> compute (Compute)

# R4 tile element formats: (elem_bits, data_offset). Block-float tiles carry 64 B of shared exponents before the
# 4 faces of sign+mantissa data; zeroing an element = clearing its data bits (g6_triu_tile_class.hpp TileFmt).
TILE_FORMATS = {
    ttnn.bfloat16: (16, 0),
    ttnn.float32: (32, 0),
    ttnn.int32: (32, 0),
    ttnn.uint32: (32, 0),
    ttnn.bfloat8_b: (8, 64),
    ttnn.bfloat4_b: (4, 64),
}
# R4 ROW_MAJOR input tilize (kernel g6_triu::RmMode). Direct segment reads need the 16-element face-row segment to
# keep source and destination congruent modulo the NoC read alignment (Blackhole DRAM: 64 B; L1: 16 B).
RM_TILE, RM_DIRECT, RM_STAGED, RM_COMPUTE = 0, 1, 2, 3
NOC_DRAM_READ_ALIGN = 64
NOC_L1_READ_ALIGN = 16
# R4 host knob, ROW_MAJOR input tilize (measured on device, see changelog.md):
#   "compute" (default) = one read per row of each run of consecutive nonzero tiles into a row-major block, masked
#            there; the tilize helper on a compute kernel turns it into tiles, through uint16 / uint32 CBs (and a
#            32-bit DEST for 4-byte elements) so it stays a bit copy. bf16 512^2 6.6 us, 2048^2 33 us; f32 / int32
#            512^2 8.2 us (stock 13.5 / 153 / 23-25 us);
#   "direct" = 64 face-row-segment reads per tile straight into face order where the NoC read alignment allows
#            (4-byte elements, or an L1 input), else compute (f32 / int32 512^2 18 us: read-latency bound);
#   "staged" = row-run reads + RISC-V face rearrange (always legal; 1.4-1.9x stock: RISC-V L1 copies are slow).
RM_TILIZE = "compute"
_RM_TILIZE_MODES = ("compute", "direct", "staged")
# R4: block width (tiles) of the compute-tilize path when BLOCK_TILES_REQUEST is None (None = the whole per-core
# assignment, measured best: bf16 2048^2 33 us vs 38 / 43 / 58 us at 16 / 8 / 4; a block is also the tilize width
# and bounds a row read's length, and longer row reads are what the read-latency-bound reader needs).
RM_COMPUTE_BLOCK_TILES = None

# Common runtime-arg slots (per-call values).
_COMMON_ADDR = 0  # reader: input address, writer: output address
_COMMON_DIAGONAL = 1  # clamped d, int32 bit pattern
_COMMON_READER_OUT_ADDR = 2  # reader only: output address (R2 reader-issued writes)
_NUM_COMMON_ARGS = 4  # reader: [in addr, d, out addr, row split]; writer: [out addr, d, row split]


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
    share_den: int = SHARE_DEN
    reader_zero_share: int = 0
    reader_nz_share: int = 0
    edge_mask: str = "reader"
    dram_banks: int = 0  # R3 bank stagger: DRAM bank count of the interleaved buffers; 0 = off (no rotation)
    elem_bits: int = 16  # R4 tile format (TILE_FORMATS)
    data_offset: int = 0
    rm_mode: int = RM_TILE  # R4 input tilize mode
    in_page_bytes: int = 0  # input page: the tile page (TILE) or one row page (ROW_MAJOR)
    in_pages_per_row: int = 1
    row_split: bool = False  # R4: stock's int32 wrap of (i + diagonal), see g6_triu.py


def _div_up(a, b):
    return -(-a // b)


@lru_cache(maxsize=None)
def compute_plan(
    shape,
    page_bytes,
    grid,
    cb_depth_blocks,
    min_tiles_per_core,
    block_tiles_request,
    core_assignment="cyclic",
    reader_zero_share=0,
    reader_nz_share=0,
    edge_mask="reader",
    share_den=SHARE_DEN,
    dram_banks=0,
    fmt=(16, 0),
    rm_mode=RM_TILE,
    in_page_bytes=0,
    in_pages_per_row=1,
    row_split=False,
    rm_block_tiles=None,
) -> G6TriuPlan:
    if core_assignment not in _ASSIGNMENTS:
        raise ValueError(f"g6_triu: core_assignment must be one of {_ASSIGNMENTS}, got {core_assignment!r}")
    if edge_mask not in _EDGE_MASK:
        raise ValueError(f"g6_triu: edge_mask must be one of {tuple(_EDGE_MASK)}, got {edge_mask!r}")
    for share in (reader_zero_share, reader_nz_share):
        if not 0 <= share <= share_den:
            raise ValueError(f"g6_triu: reader shares must lie in [0, {share_den}], got {share}")
    elem_bits, data_offset = fmt
    if rm_mode == RM_COMPUTE:
        # the compute kernel owns cb_input_tiles' production: the reader masks row-major pages before tilize and
        # the writer issues every write (the Phase-0 / R1 write shape)
        edge_mask, reader_zero_share, reader_nz_share = "reader", 0, 0
    if (data_offset or row_split) and edge_mask == "split":
        # Split halves are contiguous byte ranges only without an exponent section, and the row-split mask is
        # not a diagonal: the RISC that writes an edge tile masks the whole tile instead.
        edge_mask = "owner"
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

    # RM_STAGED: one staging page per block slot; RM_COMPUTE: a row-major page per input-CB page
    staged = {RM_STAGED: 1, RM_COMPUTE: cb_depth_blocks}.get(rm_mode, 0)
    block_tiles_cap = (L1_BUDGET - 2 * page_bytes) // (page_bytes * (cb_depth_blocks + staged))
    if block_tiles_request is None and rm_mode == RM_COMPUTE:
        block_tiles_request = rm_block_tiles
    block_tiles = core_tiles_max if block_tiles_request is None else block_tiles_request
    block_tiles = max(1, min(block_tiles, core_tiles_max, block_tiles_cap))
    num_blocks_max = _div_up(core_tiles_max, block_tiles)
    eff_depth = max(1, min(cb_depth_blocks, num_blocks_max))
    split = edge_mask == "split"  # split edge halves source their all-zero faces from each RISC's zero page
    writer_zero_page = reader_zero_share < share_den or split
    reader_zero_page = reader_zero_share > 0 or split
    zero_pages = int(writer_zero_page) + int(reader_zero_page)
    rm_pages = {RM_STAGED: 1, RM_COMPUTE: eff_depth}.get(rm_mode, 0)
    footprint = page_bytes * (block_tiles * (eff_depth + rm_pages) + zero_pages)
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
        share_den=share_den,
        reader_zero_share=reader_zero_share,
        reader_nz_share=reader_nz_share,
        edge_mask=edge_mask,
        dram_banks=dram_banks,
        elem_bits=elem_bits,
        data_offset=data_offset,
        rm_mode=rm_mode,
        in_page_bytes=in_page_bytes or page_bytes,
        in_pages_per_row=in_pages_per_row,
        row_split=row_split,
    )


def core_assignment(plan: G6TriuPlan):
    """Per-core (x, y, first_tile, core_tiles, walk_rot); a core's list is t = first_tile + m * plan.tile_stride.

    cyclic: core k owns t = k + m*num_cores. contiguous: core k owns one consecutive range; the first
    total % num_cores cores get one extra tile. Either way the per-core counts are identical.
    walk_rot (R3): the list position the core's walk starts at (then wraps); 0 when plan.dram_banks == 0.
    """
    cores = ttnn.grid_to_cores(plan.num_cores, plan.grid[0], plan.grid[1], True)
    base, extra = divmod(plan.total_tiles, plan.num_cores)
    out = []
    start = 0
    for k, core in enumerate(cores):
        core_tiles = base + (1 if k < extra else 0)
        first_tile = k if plan.core_assignment == "cyclic" else start
        walk_rot = (first_tile // plan.dram_banks) % core_tiles if plan.dram_banks else 0
        out.append((core.x, core.y, first_tile, core_tiles, walk_rot))
        start += core_tiles
    return out


def _core_range_set(assignment):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y, *_ in assignment])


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

    # RM_COMPUTE moves 2-byte elements through the tilizer as raw 16-bit integers: a float format would canonicalize
    # NaN / -0.0 / subnormals on unpack (stock's tilize does); uint16 keeps the bit copy. Same tile layout.
    wide = plan.elem_bits == 32
    tilize_dtype = (ttnn.uint32 if wide else ttnn.uint16) if plan.rm_mode == RM_COMPUTE else dtype
    cbs = [_cb(CB_INPUT_TILES, plan.page_bytes, plan.block_tiles * plan.eff_depth, tilize_dtype, cores)]
    split = plan.edge_mask == "split"
    if plan.reader_zero_share < plan.share_den or split:
        cbs.append(_cb(CB_ZERO_TILE, plan.page_bytes, 1, dtype, cores))
    if plan.reader_zero_share > 0 or split:
        cbs.append(_cb(CB_ZERO_TILE_READER, plan.page_bytes, 1, dtype, cores))
    if plan.rm_mode == RM_STAGED:
        cbs.append(_cb(CB_RM_STAGING, plan.page_bytes, plan.block_tiles, dtype, cores))
    elif plan.rm_mode == RM_COMPUTE:  # cb_rm_rows: reader -> compute, same depth as cb_input_tiles
        cbs.append(_cb(CB_RM_STAGING, plan.page_bytes, plan.block_tiles * plan.eff_depth, tilize_dtype, cores))

    geometry_ct = [plan.block_tiles, plan.tensor_w_tiles, plan.tensor_h_tiles, plan.tile_stride, plan.page_bytes]
    split_ct = [plan.reader_zero_share, plan.reader_nz_share, plan.share_den, _EDGE_MASK[plan.edge_mask]]
    fmt_ct = [plan.elem_bits, plan.data_offset, int(plan.row_split)]
    rm_ct = [plan.rm_mode, plan.in_page_bytes, plan.in_pages_per_row, CB_RM_STAGING]
    reader_ct = [CB_INPUT_TILES, CB_ZERO_TILE_READER] + geometry_ct + split_ct + fmt_ct + rm_ct
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    writer_ct = [CB_INPUT_TILES, CB_ZERO_TILE] + geometry_ct + split_ct + fmt_ct
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for x, y, first_tile, core_tiles, walk_rot in assignment:
        reader_rt[x][y] = [first_tile, core_tiles, walk_rot]
        writer_rt[x][y] = [first_tile, core_tiles, walk_rot]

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
        common_runtime_args=[0] * (_NUM_COMMON_ARGS - 1),  # no reader-only output address
        config=ttnn.WriterConfigDescriptor(),
    )
    kernels = [reader, writer]
    if plan.rm_mode == RM_COMPUTE:
        compute_rt = ttnn.RuntimeArgs()
        for x, y, _, core_tiles, _ in assignment:
            compute_rt[x][y] = [core_tiles]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_triu_compute.cpp"),
                core_ranges=cores,
                compile_time_args=[CB_RM_STAGING, CB_INPUT_TILES, plan.block_tiles, int(wide)],
                runtime_args=compute_rt,
                config=_compute_config(wide),
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def _compute_config(wide):
    """32-bit elements tilize through a 32-bit DEST (unpacked straight to DEST), so the copy is lossless."""
    cfg = ttnn.ComputeConfigDescriptor()
    if wide:
        cfg.fp32_dest_acc_en = True
        modes = [ttnn.UnpackToDestMode.Default] * 64  # one per CB slot
        modes[CB_RM_STAGING] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    return cfg


# BB-07: built once per key (the frozen plan carries shape, page sizes, grid, tile format, tilize mode and every
# knob; dtype is the CB format; the two memory configs fix the accessor args). On a hit only the common runtime
# args change: the two buffer addresses, the clamped diagonal and the row-split threshold.
_DESCRIPTOR_CACHE = {}


def _placement_key(tensor):
    return (str(tensor.memory_config()), tensor.layout)


def create_program_descriptor(
    plan: G6TriuPlan, input_tensor, output_tensor, d: int, split: int = 0
) -> ttnn.ProgramDescriptor:
    key = (plan, input_tensor.dtype, _placement_key(input_tensor), _placement_key(output_tensor))
    pd = _DESCRIPTOR_CACHE.get(key)
    if pd is None:
        pd = _build_program_descriptor(plan, input_tensor, output_tensor)
        _DESCRIPTOR_CACHE[key] = pd
    d_bits = d & 0xFFFFFFFF
    reader, writer = pd.kernels[0], pd.kernels[1]
    reader.common_runtime_args = [input_tensor.buffer_address(), d_bits, output_tensor.buffer_address(), split]
    writer.common_runtime_args = [output_tensor.buffer_address(), d_bits, split]
    return pd

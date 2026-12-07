# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# PROVENANCE: port of origin/main 4ce3c493b43 qwen38_flash_next fused/greedy_tail (kernels verbatim; the launchers are
# unchanged except the kernel root and the removal of the qwen38 ``lm_head`` / ``Qwen38GreedyCandidates`` glue).

"""``greedy_tail``: the greedy epilogue's candidates and resolve as three data-movement programs around one gather.

Per chip (vocab shard of ``vocab / 4 = 62080`` columns) ``scan`` keeps each core's maximum of the local bf16 logits with
its lowest id; ``merge`` on one core picks the local maximum (lowest id on ties, as ttnn.argmax) and writes a packed fp32
row ``[value | local id | 0 ...]`` per user (64 bytes, the DRAM grain: ``PACKED_LANES_ROWS = 16``).  CANDIDATE TENSOR
FORMAT of this task: ``packed`` fp32 ROW_MAJOR ``[1,1,rows,16]`` per chip, row u = user u.  After ONE ``all_gather`` over
the 1x4 mesh (dim 3 -> ``[1,1,rows,4*16]``), ``resolve`` on one core takes the first maximum of ``value_d -
owner_tie_break[d]`` in owner order (lowest chip wins an exact bf16 tie, as the single-device argmax would) and writes
``id + vocab_starts[owner]`` (fp32, exact below 2^24) into lane u of an fp32 TILE token row ``[1,1,1,32]``.

Lanes (rows 1..32, row u = user u) run the lane-split scan: one core per (row, tile group).  ``candidates`` (rows == 1
only) additionally writes the shard's top-``CANDIDATES`` pairs for the sampling path; the 32-user decode step does not use it.
"""

from __future__ import annotations

import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.registry import BITWISE, FusedKernel, register

NAME = "greedy_tail"
# program.kernel_source is rooted at the qwen38 tree; this package's kernels live next to this file
KERNEL_ROOT = "models/demos/blackhole/qwen4_35b_a3b/ttnn/fused"


def kernel_source(file: str) -> str:
    relative = f"{KERNEL_ROOT}/{NAME}/kernels/{file}"
    if not (fp.REPO_ROOT / relative).is_file():
        raise FileNotFoundError(f"fused kernel source {relative} is absent under {fp.REPO_ROOT}")
    return relative


CANDIDATES = 32  # the sampler's candidates per chip (rows == 1 form only)
TILE = fp.TILE
KERNELS = {name: kernel_source(f"{name}.cpp") for name in ("scan", "merge", "resolve", "find")}
CB_STAGE = 0
SCAN_CORES = 40  # the one-row scan's cores
LANE_SPLIT_ENV = "QWEN4_FUSED_GREEDY_TAIL_LANE_SPLIT"  # 0 runs the lanes' per-core all-rows scan
LANE_SPLIT_CORES = 128  # (row, tile-group) items over at most this many cores
TOKEN_ROW_SHAPE = (1, 1, 1, TILE)
GREEDY_TIE_BREAK_EPS = 2.0**-16  # owner d's bf16 maximum is lowered by d * eps in fp32 so the lowest owner wins ties


def lane_split(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(LANE_SPLIT_ENV, "1").strip() != "0"


SCAN_STAGE_PAGES = 4  # 49 tiles x 128 bytes of face rows + the 16-byte pair
MERGE_STAGE_PAGES = 2  # zero tile + pairs + out
RESOLVE_STAGE_PAGES = 3  # fp32 zero tile (4 KB) + three 64-byte reads
PACKED_LANES = 2  # the two-lane packed row [value | float(id)] (rows == 1 only)
PACKED_LANES_ROWS = 16  # the 64-byte packed rows (the DRAM grain), [value | float(id) | zeros]: the decode step's form
_ZERO_TILES: dict[int, tuple] = {}


def prepare(mesh):
    """One zero bf16 tile and one zero fp32 tile ``[1,1,32,32]`` per mesh, uploaded once (before trace capture)."""

    key = id(mesh)
    if key not in _ZERO_TILES:
        zeros = torch.zeros(1, 1, TILE, TILE)
        _ZERO_TILES[key] = tuple(
            ttnn.from_torch(
                zeros, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            for dtype in (ttnn.bfloat16, ttnn.float32)
        )
    return _ZERO_TILES[key]


class ResolveConstants:
    """The replicated resolve constants for ``devices`` vocab shards of ``vocab_per_chip`` columns (from the config):
    ``tie_break`` d * 2^-16 and ``vocab_starts`` d * vocab_per_chip, both fp32 ROW_MAJOR ``[1,1,1,devices]``."""

    def __init__(self, mesh, cfg: Qwen4Config, devices: int = 4, mesh_mapper=None, vocab_per_chip: int | None = None):
        per = (
            cfg.per_chip(devices).vocab_per_chip if vocab_per_chip is None else vocab_per_chip
        )  # K5: a pruned head's rows per chip
        owners = torch.arange(devices, dtype=torch.float32).reshape(1, 1, 1, devices)
        kw = dict(dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if mesh_mapper is not None:
            kw["mesh_mapper"] = mesh_mapper
        self.devices, self.vocab_per_chip = devices, per
        self.tie_break = ttnn.from_torch(owners * GREEDY_TIE_BREAK_EPS, **kw)
        self.vocab_starts = ttnn.from_torch(owners * per, **kw)


def _one_core(mesh):
    core = ttnn.CoreCoord(0, 0)
    return core, ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])


def _rows_of(logits) -> int:
    shape = tuple(int(v) for v in logits.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or logits.dtype != ttnn.bfloat16 or logits.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"greedy_tail logits must be bf16 TILE [1,1,rows,vocab], got {logits.dtype} {logits.layout} {shape}"
        )
    if shape[3] % TILE:
        raise ValueError(f"greedy_tail logits width must be whole tiles, got {shape[3]}")
    return shape[2]


def merge_stage_pages(rows: int, cores: int, packed_lanes: int, candidates: int = 0) -> int:
    """The merge's staging for ``rows`` rows: the zero tile, the pairs rows, the packed rows and the indices row; with
    ``candidates`` the cores' lists, the vocab-start read and the shard row after them (merge.cpp's layout)."""

    if rows == 1 and packed_lanes == PACKED_LANES and not candidates:
        return MERGE_STAGE_PAGES
    pairs_bytes = ((16 * cores) + 63) & ~63
    if not candidates:
        return -(-(2048 + rows * pairs_bytes + rows * 4 * packed_lanes + 64) // 2048)
    lists = ((2048 + rows * pairs_bytes + rows * 4 * packed_lanes + 128) + 63) & ~63
    return -(-(lists + cores * 8 * candidates + 64 + 8 * candidates) // 2048)


def greedy_candidates(
    logits,
    *,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
    packed_lanes: int = PACKED_LANES,
    candidates: int = 0,
    vocab_start=None,
) -> tuple:
    """``(local_values bf16 TILE [1,1,rows,1], local_indices uint32 [1,1,rows], packed fp32 ROW_MAJOR
    [1,1,rows,packed_lanes])`` of the ``rows`` valid rows; row r's lane of the value tile is (r, 0).

    With ``candidates`` (rows = 1) the same programs also return the shard's candidate row, fp32 ROW_MAJOR
    ``[1,1,1,2 * candidates]`` = [values | global ids], the ids rebased by ``vocab_start``."""

    rows = _rows_of(logits)
    if not 1 <= rows <= TILE:
        raise ValueError(f"greedy_tail candidates take 1..{TILE} rows (one row tile), got {rows}")
    if packed_lanes not in (PACKED_LANES, PACKED_LANES_ROWS):
        raise ValueError(f"packed_lanes must be {PACKED_LANES} or {PACKED_LANES_ROWS}, got {packed_lanes}")
    if candidates not in (0, CANDIDATES):
        raise ValueError(f"candidates is 0 or {CANDIDATES}, got {candidates}")
    if candidates and rows != 1:
        raise ValueError("the candidate row folds into the one-row scan (the decode step)")
    if candidates and vocab_start is None:
        raise ValueError("the candidate row needs the shard's vocab-start tile")
    mesh = logits.device()
    tiles = int(logits.shape[3]) // TILE
    zero_bf16, _zero_fp32 = prepare(mesh)
    grid = mesh.compute_with_storage_grid_size()
    split = rows > 1 and lane_split()
    if split:
        # (row, tile group) items in linear core order: core r * G + g takes row r, tile group g
        groups = max(1, min(LANE_SPLIT_CORES // rows, tiles, grid.x * grid.y // rows))
        ranges = fp.split_work(tiles, mesh, cores=groups)
        cores = fp.split_work(rows * len(ranges), mesh, cores=rows * len(ranges))
        work = [
            fp.CoreWork(core=c.core, start=ranges[i % len(ranges)].start, count=ranges[i % len(ranges)].count)
            for i, c in enumerate(cores)
        ]
        item_row = [i // len(ranges) for i in range(len(work))]
        item_group = [i % len(ranges) for i in range(len(work))]
        pairs_per_row = len(ranges)
    else:
        work = fp.split_work(tiles, mesh, cores=min(SCAN_CORES, tiles, grid.x * grid.y))
        item_row = [0] * len(work)
        item_group = list(range(len(work)))
        pairs_per_row = len(work)
    grid = fp.core_rectangle(work, mesh)
    pairs_lanes = -(-4 * pairs_per_row // 16) * 16  # 16 bytes per pair, the row padded to the 64-byte DRAM read grain
    pairs = fp.allocate((1, 1, rows, pairs_lanes), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    lists = row = None
    if candidates:
        if 128 * max(w.count for w in work) + 16 + 8 * candidates > 2048 * SCAN_STAGE_PAGES:
            raise ValueError("the scan's staging cannot hold its tiles' face rows, the pair and the candidate list")
        lists = fp.allocate((1, 1, len(work), 2 * candidates), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
        row = fp.allocate((1, 1, 1, 2 * candidates), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    scan_tensors = [logits, pairs] + ([lists] if candidates else [])
    defines = [("GT_CANDIDATE_ROW", "1")] if candidates else []  # the kernels' list / row branches (see scan.cpp)
    scan = fp.reader_kernel(
        KERNELS["scan"],
        grid,
        [a for t in scan_tensors for a in fp.accessor_args(t)],
        [
            (
                w.core,
                [logits.buffer_address(), pairs.buffer_address(), w.start, w.count, item_group[i]]
                + ([lists.buffer_address()] if candidates else [0])
                + ([item_row[i]] if split else []),
            )
            for i, w in enumerate(work)
        ],
        defines=defines,
        named={
            "cb_stage": CB_STAGE,
            "lanes_per_tile": TILE,
            "rows": rows,
            "candidates": candidates,
            "lane_split": int(split),
        },
    )
    if rows == 1:
        scan_pages = SCAN_STAGE_PAGES
    elif split:
        scan_pages = -(
            -(128 * max(w.count for w in work) + 16) // 2048
        )  # 128 bytes per tile (its two grains) + the pair
    else:
        scan_pages = max(w.count for w in work) + 1  # one 2 KB slot per tile + the pairs
    fp.run_program(
        scan_tensors,
        fp.program_descriptor([scan], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, 2048, scan_pages, grid)]),
    )
    values = fp.allocate((1, 1, rows, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, memory_config)
    indices = fp.allocate((1, 1, rows), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    packed = fp.allocate((1, 1, rows, packed_lanes), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    core, one = _one_core(mesh)
    tensors = [pairs, zero_bf16, values, indices, packed] + ([lists, vocab_start, row] if candidates else [])
    cores = pairs_per_row  # the merge compares the pairs of each row: the tile groups (lane_split) or the scan cores
    merge = fp.reader_kernel(
        KERNELS["merge"],
        one,
        [a for t in tensors for a in fp.accessor_args(t)],
        [(core, [t.buffer_address() for t in tensors])],
        defines=defines,
        named={
            "cb_stage": CB_STAGE,
            "cores": cores,
            "rows": rows,
            "packed_lanes": packed_lanes,
            "candidates": candidates,
        },
    )
    fp.run_program(
        tensors,
        fp.program_descriptor(
            [merge],
            cbs=[
                fp.cb_descriptor(
                    CB_STAGE, ttnn.bfloat16, 2048, merge_stage_pages(rows, cores, packed_lanes, candidates), one
                )
            ],
        ),
    )
    ttnn.deallocate(pairs)
    if candidates:
        ttnn.deallocate(lists)
    for tensor in (values, indices, packed) + ((row,) if candidates else ()):
        tensor.update_tensor_topology(logits.tensor_topology())  # local partials, as the chain's argmax / max outputs
    return (values, indices, packed, row) if candidates else (values, indices, packed)


def reduce_groups(vocab: int, limit: int = 128) -> int:
    """Largest divisor G <= ``limit`` of the vocab's tile rows (62080 -> 1940 tile rows -> G = 97, 20 tiles per group)."""
    tile_rows = vocab // TILE
    best = max((g for g in range(1, min(limit, tile_rows) + 1) if tile_rows % g == 0), default=1)
    if best < 16:
        raise ValueError(f"no usable reduce grouping for {tile_rows} tile rows (best divisor <= {limit} is {best})")
    return best


def greedy_candidates_transposed(logits, *, memory_config=ttnn.L1_MEMORY_CONFIG, groups: int | None = None):
    """The decode tail's candidates WITHOUT scalar scans of the whole vocabulary: stock transpose (``[1,1,rows,V]`` ->
    ``[1,1,V,32]``), a free reshape to ``[G, V/G, 32]`` and a stock reduce-H max (multi-core over the G groups), then ONE
    data-movement program (``find.cpp``, one core per user) that picks the first winning group and the first matching id
    inside it.  Returns ``packed`` fp32 ROW_MAJOR ``[1,1,rows,16]`` (``greedy_candidates``' ``PACKED_LANES_ROWS`` format).
    """

    rows = _rows_of(logits)
    if not 1 <= rows <= TILE:
        raise ValueError(f"greedy_tail takes 1..{TILE} rows, got {rows}")
    mesh = logits.device()
    width = int(logits.shape[3])
    g = reduce_groups(width) if groups is None else groups
    tiles = width // TILE
    group_tiles = tiles // g
    if g * group_tiles != tiles:
        raise ValueError(f"groups {g} must divide the {tiles} tile columns")
    transposed = ttnn.transpose(logits, -2, -1, memory_config=memory_config)
    grouped = ttnn.reshape(transposed, (g, 1, width // g, TILE))
    m1 = ttnn.max(grouped, dim=-2, keepdim=True, memory_config=memory_config)  # [G,1,1,32] TILE
    packed = fp.allocate(
        (1, 1, rows, PACKED_LANES_ROWS), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    work = fp.split_work(rows, mesh, cores=rows)  # one user per core
    grid = fp.core_rectangle(work, mesh)
    pages = -(-(g * 64 + 2 * 64 * group_tiles + 64) // 2048)
    tensors = [logits, m1, packed]
    find = fp.reader_kernel(
        KERNELS["find"],
        grid,
        [a for t in tensors for a in fp.accessor_args(t)],
        [(w.core, [logits.buffer_address(), m1.buffer_address(), packed.buffer_address(), w.start]) for w in work],
        named={"cb_stage": CB_STAGE, "groups": g, "group_tiles": group_tiles},
    )
    fp.run_program(
        tensors,
        fp.program_descriptor([find], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, 2048, pages, grid)]),
    )
    for t in (transposed, grouped, m1):
        ttnn.deallocate(t)
    packed.update_tensor_topology(logits.tensor_topology())
    return packed


def greedy_candidates_composed(logits, *, memory_config=ttnn.DRAM_MEMORY_CONFIG) -> tuple:
    """The stock chain op for op (9 programs); ``packed`` is the 2-lane ``[value | id]`` row."""

    rows = _rows_of(logits)
    row_major = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
    local_indices = ttnn.argmax(row_major, dim=-1, keepdim=False)
    ttnn.deallocate(row_major)
    columns = 32
    width = int(logits.shape[3])
    grid_rows = ((width + columns - 1) // columns + 31) // 32 * 32
    padded = ttnn.pad(logits, [(0, 0), (0, 0), (0, 0), (0, grid_rows * columns - width)], value=-1e30)
    grid = ttnn.reshape(padded, (1, rows, grid_rows, columns))
    partial = ttnn.max(grid, dim=-1)
    partial_rows = ttnn.reshape(partial, (1, 1, rows, grid_rows))
    local_values = ttnn.max(partial_rows, dim=-1, keepdim=True)
    for tensor in (padded, grid, partial, partial_rows):
        ttnn.deallocate(tensor)
    values_fp32 = ttnn.typecast(
        ttnn.to_layout(local_values, ttnn.ROW_MAJOR_LAYOUT), ttnn.float32, memory_config=memory_config
    )
    index_fp32 = ttnn.typecast(ttnn.reshape(local_indices, (1, 1, rows, 1)), ttnn.float32, memory_config=memory_config)
    packed = ttnn.concat([values_fp32, index_fp32], dim=3, memory_config=memory_config)
    ttnn.deallocate(values_fp32)
    ttnn.deallocate(index_fp32)
    return local_values, local_indices, packed


def resolve(gathered, tie_break, vocab_starts, *, into=None, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The token row (fp32 TILE ``[1,1,1,32]``, lane r = row r's global id, other lanes 0.0) from the gathered packed
    rows ``[1,1,rows,devices*stride]``; ``into`` (a resident token row of that shape) receives the same tile."""

    devices = int(tie_break.shape[3])
    shape = tuple(int(v) for v in gathered.shape)
    if into is not None and (
        tuple(into.shape) != TOKEN_ROW_SHAPE or into.dtype != ttnn.float32 or into.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"greedy_tail resolve copies into an fp32 TILE token row {TOKEN_ROW_SHAPE}")
    if (
        gathered.dtype != ttnn.float32
        or gathered.layout != ttnn.ROW_MAJOR_LAYOUT
        or len(shape) != 4
        or shape[:2] != (1, 1)
        or not 1 <= shape[2] <= TILE
        or shape[3] % devices
        or shape[3] // devices not in (PACKED_LANES, PACKED_LANES_ROWS)
    ):
        raise ValueError(
            f"greedy_tail resolve takes the fp32 ROW_MAJOR gathered packed rows [1,1,rows,{devices}*(2|16)], got {shape}"
        )
    rows, stride = shape[2], shape[3] // devices
    mesh = gathered.device()
    _zero_bf16, zero_fp32 = prepare(mesh)
    token_row = fp.allocate(TOKEN_ROW_SHAPE, ttnn.float32, ttnn.TILE_LAYOUT, mesh, memory_config)
    core, one = _one_core(mesh)
    tensors = [gathered, tie_break, vocab_starts, zero_fp32, token_row, token_row if into is None else into]
    kernel = fp.reader_kernel(
        KERNELS["resolve"],
        one,
        [a for t in tensors for a in fp.accessor_args(t)],
        [(core, [t.buffer_address() for t in tensors])],
        named={
            "cb_stage": CB_STAGE,
            "devices": devices,
            "copy_into": 0 if into is None else 1,
            "rows": rows,
            "stride": stride,
        },
    )
    row_bytes = (devices * stride * 4 + 63) & ~63
    pages = RESOLVE_STAGE_PAGES if rows == 1 and stride == PACKED_LANES else -(-(4096 + rows * row_bytes + 128) // 4096)
    fp.run_program(
        tensors,
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.float32, 4096, pages, one)]),
    )
    token_row.update_tensor_topology(tie_break.tensor_topology())  # replicated, as the chain's token row
    return token_row


register(
    FusedKernel(
        name=NAME,
        replaces="greedy_candidates (9 programs) and the lanes' resolve (two gathers, tie-break, argmax, rebase, gather, "
        "pad, relayouts) of the decode tail as the same three programs over the lane rows and one gather",
        tolerance=BITWISE,
        fused=greedy_candidates,
        composed=greedy_candidates_composed,
        gate=None,  # the single-chip device test is the gate (real logits with ties vs the chain's ops)
    )
)

# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_split — the full ttnn.split call surface, answered by g6_split's own device programs.

    g6_split(input_tensor, split_size, dim=0, *, memory_config=None) -> list[ttnn.Tensor]

split_size is an int (chunks of split_size, the last one shorter) or a list/tuple of chunk
sizes that sum to shape[dim]. Every rank, dtype, layout (TILE / ROW_MAJOR) and memory config
(DRAM / L1, interleaved / height / width / block sharded) ttnn.split takes is accepted; the
output memory config, dtype and padded shape follow ttnn.split's rules (see
`_output_memory_configs` / `_output_dtypes`).

Exactly one device program runs per call (none for zero-volume tensors):
  * regime A, permute (reader + writer, op_design.md): every output page is one whole input
    page — TILE cuts on tile boundaries (or along a batch dim), ROW_MAJOR cuts along a row
    dim with equal page widths;
  * regime B, gather (kernels/g6_split_gather.cpp): output pages assembled from parts of
    input pages — TILE cuts inside a tile, ROW_MAJOR cuts along the last dim, page-width
    changes between input and output, very wide rows.
"""

from __future__ import annotations

import math
import operator

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_split_program_descriptor import (
    BLOCK_TILES,
    effective_cb_depth_blocks,
    L1_BUDGET_BYTES,
    PERMUTE_MAX_PAGE_BYTES,
    build_program_gather,
    build_program_owner,
    build_program_permute,
    geometry,
    l1_footprint_bytes,
    plan_work,
    rm_page_width,
)

TILE = 32
_BFP_DTYPES = (ttnn.bfloat8_b, ttnn.bfloat4_b)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def _sizes_of(n_d, split_size):
    if isinstance(split_size, (list, tuple)):
        return [int(s) for s in split_size]
    s = int(split_size)
    if s <= 0:
        return []
    return [s] * (n_d // s) + ([n_d % s] if n_d % s else []) if n_d >= s else ([n_d] if n_d else [])


def tag_alignment(inputs, axes):
    """inputs = (scenario,), scenario = {"shape", "split_size", "dim"}."""
    scenario = inputs[0]
    shape = list(scenario["shape"]) or [1]
    rank = len(shape)
    d = scenario["dim"] % rank
    offs = [0]
    for s in _sizes_of(shape[d], scenario["split_size"])[:-1]:
        offs.append(offs[-1] + s)
    cut_misaligned = any(o % TILE for o in offs)
    if shape[-1] % TILE or (d == rank - 1 and cut_misaligned):
        return "w_non_aligned"
    if (rank >= 2 and shape[-2] % TILE) or (rank >= 2 and d == rank - 2 and cut_misaligned):
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.int32,
        ttnn.uint32,
        ttnn.uint16,
        ttnn.uint8,
    ],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _parse_split_size(split_size):
    """int-like -> int; list/tuple of int-likes -> list. TypeError otherwise (like ttnn.split)."""
    if isinstance(split_size, (list, tuple)):
        try:
            return [operator.index(s) for s in split_size]
        except TypeError:
            raise TypeError(f"g6_split: split_size entries must be integers, got {split_size!r}") from None
    try:
        return operator.index(split_size)
    except TypeError:
        raise TypeError(f"g6_split: split_size must be an int or a list of ints, got {split_size!r}") from None


def _chunk_sizes(n_d, split_size):
    """Chunk sizes along the split dim, raising RuntimeError where ttnn.split raises TT_FATAL."""
    if isinstance(split_size, list):
        sizes = split_size
        if not sizes:
            raise RuntimeError("g6_split: split_sizes must not be empty")
        if any(s <= 0 for s in sizes):
            raise RuntimeError(f"g6_split: split_size should be greater than 0, instead got: {sizes}")
        if sum(sizes) != n_d:
            raise RuntimeError(
                f"g6_split: split_sizes must sum exactly to the size of dimension ({n_d}), got {sizes} (sum {sum(sizes)})"
            )
        return list(sizes)
    if split_size <= 0:
        raise RuntimeError(f"g6_split: split_size must be greater than 0, but got: {split_size}")
    sizes = _sizes_of(n_d, split_size)
    if not sizes:
        raise RuntimeError("g6_split: split_sizes must not be empty")
    return sizes


def validate(input_tensor, split_size, dim=0, memory_config=None):
    """Runtime gate. Returns (sizes, d): the chunk sizes and the normalised dim."""
    if not isinstance(input_tensor, ttnn.Tensor):
        raise TypeError(f"g6_split: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    split_size = _parse_split_size(split_size)
    try:
        dim = operator.index(dim)
    except TypeError:
        raise TypeError(f"g6_split: dim must be an int, got {dim!r}") from None
    if memory_config is not None and not isinstance(memory_config, ttnn.MemoryConfig):
        raise TypeError(f"g6_split: memory_config must be a ttnn.MemoryConfig, got {type(memory_config).__name__}")
    shape = [int(v) for v in input_tensor.shape]
    rank = len(shape)
    if not (-rank <= dim < rank):
        raise RuntimeError(
            f"g6_split: Index is out of bounds for the rank, should be between {-rank} and {rank - 1} however is {dim}"
        )
    d = dim % rank
    sizes = _chunk_sizes(shape[d], split_size)
    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        raise RuntimeError("g6_split: input_tensor must be on device")

    axes = {"dtype": input_tensor.dtype, "layout": input_tensor.layout}
    scenario = {"shape": shape, "split_size": split_size, "dim": dim}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_split: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_split: unsupported combination (refinement candidate): {exc}")

    footprint = l1_footprint_bytes(BLOCK_TILES, effective_cb_depth_blocks(), 4096)
    if footprint > L1_BUDGET_BYTES:
        raise ValueError(f"g6_split: L1 footprint {footprint} B exceeds {L1_BUDGET_BYTES} B")
    return sizes, d


# ---------------------------------------------------------------------------
# Output specs (ttnn.split's rules, observed black-box)
# ---------------------------------------------------------------------------


def _offsets(sizes):
    offs, o = [], 0
    for s in sizes:
        offs.append(o)
        o += s
    return offs


def _tiled_dims(rank):
    return {rank - 1, rank - 2} if rank >= 2 else {rank - 1}


def _output_dtypes(x, sizes, d):
    """bfloat8_b / bfloat4_b pieces that start inside a tile come back as bfloat16."""
    rank = len(x.shape)
    out = []
    for off in _offsets(sizes):
        if x.layout == ttnn.TILE_LAYOUT and x.dtype in _BFP_DTYPES and d in _tiled_dims(rank) and off % TILE:
            out.append(ttnn.bfloat16)
        else:
            out.append(x.dtype)
    return out


def _rescaled_spec(spec, along_width, K, layout):
    """The input shard spec with its extent along the split axis divided by K (None if invalid)."""
    h, w = int(spec.shape[0]), int(spec.shape[1])
    if along_width:
        if w % K:
            return None
        w //= K
    else:
        if h % K:
            return None
        h //= K
    if layout == ttnn.TILE_LAYOUT and (h % TILE or w % TILE):
        return None
    if h == 0 or w == 0:
        return None
    return ttnn.ShardSpec(spec.grid, [h, w], spec.orientation)


def _physical_2d(shape, layout):
    """[height, width] of the 2D-flattened tensor (TILE: tile-padded)."""
    shape = list(shape) or [1]
    if layout == ttnn.TILE_LAYOUT:
        if len(shape) == 1:
            shape = [1] + shape
        shape = shape[:-2] + [math.ceil(shape[-2] / TILE) * TILE, math.ceil(shape[-1] / TILE) * TILE]
    return math.prod(shape[:-1]), shape[-1]


def _synthesized_spec(shape, layout, memory_layout, grid):
    H, W = _physical_2d(shape, layout)
    rows = max(1, math.ceil(H / TILE))
    cols = max(1, math.ceil(W / TILE))
    n = grid.x * grid.y
    if memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        per = math.ceil(rows / n)
        cores = math.ceil(rows / per)
        return ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(cores, grid, True), [per * TILE, W], ttnn.ShardOrientation.ROW_MAJOR
        )
    if memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        per = math.ceil(cols / n)
        cores = math.ceil(cols / per)
        return ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(cores, grid, True), [H, per * TILE], ttnn.ShardOrientation.ROW_MAJOR
        )
    py = math.ceil(rows / grid.y)
    px = math.ceil(cols / grid.x)
    ny = math.ceil(rows / py)
    nx = math.ceil(cols / px)
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))})
    return ttnn.ShardSpec(core_grid, [py * TILE, px * TILE], ttnn.ShardOrientation.ROW_MAJOR)


def _output_memory_configs(x, sizes, d, piece_shapes, memory_config):
    rank = len(x.shape)
    K = len(sizes)
    in_mc = x.memory_config()
    along_width = d == rank - 1
    equal = all(s == sizes[0] for s in sizes)

    if memory_config is None:
        if not in_mc.is_sharded():
            return [in_mc] * K
        if equal and in_mc.shard_spec is not None:
            spec = _rescaled_spec(in_mc.shard_spec, along_width, K, x.layout)
            if spec is not None:
                return [ttnn.MemoryConfig(in_mc.memory_layout, in_mc.buffer_type, spec)] * K
        return [ttnn.DRAM_MEMORY_CONFIG] * K

    if memory_config.is_sharded() and memory_config.shard_spec is None and memory_config.nd_shard_spec is None:
        if in_mc.is_sharded() and in_mc.memory_layout == memory_config.memory_layout and in_mc.shard_spec is not None:
            spec = _rescaled_spec(in_mc.shard_spec, along_width, K, x.layout)
            if spec is None:
                raise RuntimeError(
                    f"g6_split: the input shard spec {in_mc.shard_spec} cannot be rescaled for {K} chunks along dim {d}"
                )
            return [ttnn.MemoryConfig(memory_config.memory_layout, memory_config.buffer_type, spec)] * K
        if rank == 1:
            raise RuntimeError("g6_split: a rank-1 tensor cannot take a synthesized shard spec")
        grid = x.device().compute_with_storage_grid_size()
        out = []
        for shape in piece_shapes:
            if shape[-1] % TILE:
                out.append(ttnn.DRAM_MEMORY_CONFIG)
                continue
            spec = _synthesized_spec(shape, x.layout, memory_config.memory_layout, grid)
            out.append(ttnn.MemoryConfig(memory_config.memory_layout, memory_config.buffer_type, spec))
        return out
    return [memory_config] * K


# ---------------------------------------------------------------------------
# Plan report (BB-08)
# ---------------------------------------------------------------------------


def plan(x_shape, split_size, dim, device):
    d = dim % 4
    geo = geometry(x_shape, split_size, d)
    work = plan_work(geo["P"], device.compute_with_storage_grid_size())
    return {
        "num_cores": work["num_cores"],
        "pages_per_core_max": work["max_pages_per_core"],
        "block_tiles": work["block_tiles"],
        "K": geo["K"],
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_PROGRAM_CACHE = {}


def _spec_key(t):
    return (
        tuple(int(v) for v in t.shape),
        tuple(int(v) for v in t.padded_shape),
        t.dtype,
        t.layout,
        str(t.memory_config()),
    )


def _choose_regime(x, pieces, sizes, d):
    """('permute', page_lens, page_dim) or ('gather', None, None)."""
    rank = len(x.shape)
    offs = _offsets(sizes)
    if x.layout == ttnn.TILE_LAYOUT:
        tiled = _tiled_dims(rank)
        if d in tiled and any(o % TILE for o in offs):
            if x.dtype == ttnn.bfloat4_b:
                raise RuntimeError("g6_split: a bfloat4_b TILE split must cut on tile boundaries (as ttnn.split)")
            if x.dtype == ttnn.uint8:
                raise RuntimeError(
                    "g6_split: Can only tilize bfloat16/float32 or int32/uint32/uint16 tensors "
                    "(a uint8 TILE split must cut on tile boundaries)"
                )
            return "gather", None, None
        dg = d + (1 if rank == 1 else 0)
        if d in tiled:
            n_tiles = math.ceil(int(x.padded_shape[d - rank]) / TILE)
            lens = [s // TILE for s in sizes[:-1]]
            lens.append(n_tiles - sum(lens))
        else:
            lens = list(sizes)
        return "permute", lens, dg
    pw_in = rm_page_width(x)
    if (
        d < rank - 1
        and x.buffer_aligned_page_size() <= PERMUTE_MAX_PAGE_BYTES
        and all(rm_page_width(p) == pw_in and p.buffer_page_size() == x.buffer_page_size() for p in pieces)
    ):
        return "permute", list(sizes), d
    return "gather", None, None


def g6_split(input_tensor, split_size, dim=0, *, memory_config=None) -> list:
    sizes, d = validate(input_tensor, split_size, dim, memory_config)

    device = input_tensor.device()
    shape = [int(v) for v in input_tensor.shape]
    piece_shapes = []
    for L in sizes:
        s = list(shape)
        s[d] = L
        piece_shapes.append(s)
    dtypes = _output_dtypes(input_tensor, sizes, d)
    mcs = _output_memory_configs(input_tensor, sizes, d, piece_shapes, memory_config)
    pieces = [
        ttnn.allocate_tensor_on_device(ttnn.Shape(s), dt, input_tensor.layout, device, mc)
        for s, dt, mc in zip(piece_shapes, dtypes, mcs)
    ]
    if math.prod(shape) == 0:
        return pieces  # zero volume: nothing to move, no program (like ttnn.split)

    key = (
        _spec_key(input_tensor),
        tuple(_spec_key(p) for p in pieces),
        tuple(sizes),
        d,
        id(device),
    )
    program = _PROGRAM_CACHE.get(key)
    if program is None:
        regime, page_lens, dg = _choose_regime(input_tensor, pieces, sizes, d)
        if regime == "permute":
            # x in L1: its owner cores write the pages out directly (no read, no CB); the
            # reader/writer pipeline only where that cannot run (DRAM x, oversize run table).
            program = build_program_owner(input_tensor, pieces, page_lens, dg)
            if program is None:
                program = build_program_permute(input_tensor, pieces, page_lens, dg)
        else:
            program = build_program_gather(input_tensor, pieces, sizes, d)
        _PROGRAM_CACHE[key] = program

    # One dispatch; generic_op's return (the last io tensor) is ignored.
    ttnn.generic_op([input_tensor, *pieces], program.descriptor(input_tensor, pieces))
    return pieces

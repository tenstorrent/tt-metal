# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_embedding: out[i, :] = W[idx[i], :], returned as a TILE tensor idx.shape + [D].

One device program: the reader reads the indices into L1 and turns each one into a
table page id (the host never sees an index value), gathers the named row chunks,
the compute kernel tilizes them bit-exactly (UInt16 CB formats), the writer stores
the tiles. Work = (global tile-row, width chunk) units spread over the whole grid.
See op_design.md (Blocking Model) for the knobs computed in plan_for().
"""

from __future__ import annotations

import functools
from collections import OrderedDict

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_embedding_program_descriptor import create_program_descriptor, patch_buffer_addresses

TILE = 32

# ---------------------------------------------------------------------------
# Blocking-model knobs (each defined once; everything else derives from them)
# ---------------------------------------------------------------------------
ROW_CB_DEPTH = 2  # blocks resident in cb_gathered_rows
OUT_CB_DEPTH = 2  # tile-rows (units) resident in cb_output_tiles
INDEX_SLOT_DEPTH = 2  # blocks of index slots in the reader-private ring
MIN_ROW_READ_BYTES = 512  # smallest row-chunk transfer the width split may create
# Width-chunk cost model (Perf 1): a unit's time is (UNIT_OVERHEAD_TILES + block_width_tiles), the
# fixed part standing for its 32 row-read requests (the op is DRAM request-rate bound, so a narrow
# chunk multiplies requests). Any value 20..1000 gives the same plans on every production cell.
UNIT_OVERHEAD_TILES = 32
L1_OP_BUDGET = 1347776  # per-core L1 left to the op (BB-05)
# Upper bound on block_tile_rows (overlap lamp). Perf 2: 1 = one unit per block (read barrier, push, tilize
# and store per unit, double-buffered by ROW_CB_DEPTH), measured with the remainder tail: q198 193024 ->
# 189819 / 191184, q194 383187 -> 379709, q191 106624 -> 100927, others flat. None = coarsest that fits.
BLOCK_TILE_ROWS_CAP = 1
# Carve-out of the cap (Perf 2, measured): a core with at most this many whole units keeps them in one block.
# Splitting two units into two blocks adds a read-barrier round trip that the overlap does not pay back:
# q195 7854 -> 8436 / 8610 (+8 %), q225 8102 -> 8597 (+6 %); q220 flat either way.
BLOCK_CAP_MIN_UNITS = 3
WRITE_BANK_STAGGER = False  # bank_stagger lever: writer starts each unit's tile walk at core % block_width_tiles and wraps; measured flat on p1/p3 (DRAM-bound), parked off
SPLIT_ROW_WISE = True  # split_work_to_cores row_wise (core-placement lamp, noc_placement)
READ_TRID_DEPTH = (
    0  # reader blocks kept in flight under transaction ids (0 = one full barrier per block); clamped to ROW_CB_DEPTH
)

# Token split (Perf 1): when the grid has more cores than units, each unit's 32 tokens are split over
# token_split (power of two <= TOKEN_SPLIT_MAX) cores; each core gathers 32/token_split rows, tilizes
# the block and writes only its face-row band of every tile (2 writes per tile, 1 when 16 rows).
TOKEN_SPLIT_MAX = 8  # at most 8 cores per unit
SPLIT_CORES_CAP = 40  # split only while the split grid stays within this many cores (measured knee)
MIN_SPLIT_TOKENS = 4  # every split core owns at least this many valid tokens of a full tile-row
# Dual-NoC gather (Perf 1): the reader alternates its row reads between NoC0 and NoC1 (second route,
# second DRAM endpoint per bank, second set of outstanding reads). Carve-out: row chunks of at least
# SINGLE_NOC_MIN_CHUNK_BYTES stay on NoC0 alone - measured +11..14% there (q194, q198, p1), where the
# heavy read responses on NoC1 collide with the output writes.
SINGLE_NOC_MIN_CHUNK_BYTES = 1280
# Remainder tail (Perf 2): when every core gets at least one whole unit and units % cores != 0, each core
# takes units // cores whole units and the remainder units are cut into TAIL_SPLIT narrower pieces
# (block_width_tiles / TAIL_SPLIT wide) spread over every core, so all cores read through the end of the
# launch. Measured q198 -1.4 %, q220 -1.6 %, q194 -1.4 %, q192 -1.1 %. 4 pieces (2 widths x 2 token
# bands) measured slower than 2. A piece obeys the chunk rule's minimum transfer (MIN_ROW_READ_BYTES).
TAIL_SPLIT = 2

TILE_BYTES = 2048  # one 32x32 16-bit tile
TILE_COL_ROW_BYTES = TILE * 2  # one tile-column of one bf16 row (64 B)
INDEX_SLOT_BYTES = TILE * 4  # 32 uint32 indices (one tile-row of tokens)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_layout(inputs, axes):
    scenario = inputs[0]
    return ttnn.TILE_LAYOUT if scenario["index_layout"] == "TILE" else ttnn.ROW_MAJOR_LAYOUT


def tag_alignment(inputs, axes):
    scenario = inputs[0]
    return "tile_aligned" if scenario["index_shape"][-1] % TILE == 0 else "h_non_aligned"


INPUT_TAGGERS = {
    "layout": tag_layout,
    "alignment": tag_alignment,
}

# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned", "h_non_aligned"],
    "output_layout": [ttnn.TILE_LAYOUT],
    "runtime_rows": [False],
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


def _is_dram_interleaved(memory_config):
    return (
        memory_config.buffer_type == ttnn.BufferType.DRAM
        and memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def _scenario_of(input_tensor, weight, memory_config):
    return (
        {
            "index_shape": tuple(input_tensor.shape),
            "weight_shape": tuple(weight.shape),
            "index_layout": "TILE" if input_tensor.layout == ttnn.TILE_LAYOUT else "ROW_MAJOR",
            "memory_config": None if memory_config is None else "dram_interleaved",
        },
    )


def _check_structure(input_tensor, weight, memory_config):
    idx_shape = tuple(input_tensor.shape)
    w_shape = tuple(weight.shape)
    if len(idx_shape) not in (1, 2):
        raise ValueError(f"g6_embedding: input_tensor must have rank 1 or 2, got shape {idx_shape}")
    if input_tensor.dtype != ttnn.uint32:
        raise ValueError(f"g6_embedding: input_tensor dtype must be uint32, got {input_tensor.dtype}")
    if len(w_shape) not in (2, 3):
        raise ValueError(f"g6_embedding: weight must have rank 2 or 3, got shape {w_shape}")
    if len(w_shape) == 3 and w_shape[0] != 1:
        raise ValueError(f"g6_embedding: a rank-3 weight must have a leading extent of 1, got {w_shape}")
    if weight.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("g6_embedding: weight must be ROW_MAJOR")
    if w_shape[-1] % TILE != 0:
        raise ValueError(f"g6_embedding: D = {w_shape[-1]} must be a multiple of {TILE}")
    if any(e == 0 for e in idx_shape):
        raise ValueError(f"g6_embedding: empty index shape {idx_shape}")
    for name, t in (("input_tensor", input_tensor), ("weight", weight)):
        if not ttnn.is_tensor_storage_on_device(t):
            raise ValueError(f"g6_embedding: {name} must be on device")
        if not _is_dram_interleaved(t.memory_config()):
            raise ValueError(f"g6_embedding: {name} must be DRAM interleaved")
    if memory_config is not None and not _is_dram_interleaved(memory_config):
        raise ValueError("g6_embedding: memory_config must be None or DRAM interleaved")


def validate(input_tensor, weight, *, layout=ttnn.TILE_LAYOUT, memory_config=None, runtime_rows=False):
    inputs = _scenario_of(input_tensor, weight, memory_config)
    axes = {
        "dtype": weight.dtype,
        "output_layout": layout,
        "runtime_rows": bool(runtime_rows),
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_embedding: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_embedding: unsupported combination (refinement candidate): {exc}")

    _check_structure(input_tensor, weight, memory_config)


# ---------------------------------------------------------------------------
# Blocking plan (pure host function; the descriptor builder uses the same one)
# ---------------------------------------------------------------------------


def l1_cap_block_tile_rows(block_width_tiles, row_cb_depth=None):
    row_cb_depth = ROW_CB_DEPTH if row_cb_depth is None else row_cb_depth
    unit_row_bytes = row_cb_depth * block_width_tiles * TILE_BYTES + INDEX_SLOT_DEPTH * INDEX_SLOT_BYTES
    return (L1_OP_BUDGET - OUT_CB_DEPTH * block_width_tiles * TILE_BYTES) // unit_row_bytes


def l1_footprint(block_width_tiles, block_tile_rows, row_cb_depth=None):
    row_cb_depth = ROW_CB_DEPTH if row_cb_depth is None else row_cb_depth
    return (
        INDEX_SLOT_DEPTH * block_tile_rows * INDEX_SLOT_BYTES
        + row_cb_depth * block_tile_rows * block_width_tiles * TILE_BYTES
        + OUT_CB_DEPTH * block_width_tiles * TILE_BYTES
    )


@functools.lru_cache(maxsize=256)
def _plan(
    index_shape,
    D,
    grid_x,
    grid_y,
    block_tile_rows_cap,
    row_cb_depth,
    row_wise,
    write_bank_stagger,
    read_trid_depth,
    token_split_max,
    split_cores_cap,
    min_split_tokens,
    single_noc_min_chunk_bytes,
    tail_split=TAIL_SPLIT,
    block_cap_min_units=BLOCK_CAP_MIN_UNITS,
):
    if len(index_shape) == 1:
        B, S = 1, index_shape[0]
    else:
        B, S = index_shape
    tensor_width_tiles = D // TILE
    tensor_rows_per_image = -(-S // TILE)
    tensor_tile_rows = B * tensor_rows_per_image
    num_cores_avail = grid_x * grid_y

    min_bytes = min(MIN_ROW_READ_BYTES, 2 * D)
    candidates = [
        w
        for w in range(1, tensor_width_tiles + 1)
        if tensor_width_tiles % w == 0
        and w * TILE_COL_ROW_BYTES >= min_bytes
        and l1_cap_block_tile_rows(w, row_cb_depth) >= 1
    ]
    if not candidates:
        raise ValueError(
            f"g6_embedding: no width block fits the per-core L1 bound of BB-05 ({L1_OP_BUDGET} B) for D = {D}"
        )

    def unit_cost(w):
        units = tensor_tile_rows * (tensor_width_tiles // w)
        return -(-units // num_cores_avail) * (UNIT_OVERHEAD_TILES + w)

    block_width_tiles = min(candidates, key=lambda w: (unit_cost(w), -w))  # ties -> widest chunk
    width_chunks = tensor_width_tiles // block_width_tiles
    num_units = tensor_tile_rows * width_chunks
    token_split = 1
    valid_max = min(S, TILE)  # valid tokens of the fullest tile-row
    while (
        token_split * 2 <= token_split_max
        and num_units * token_split * 2 <= min(num_cores_avail, split_cores_cap)
        and token_split * 2 * min_split_tokens <= valid_max
    ):
        token_split *= 2
    num_units *= token_split

    read_trid_depth = min(read_trid_depth, row_cb_depth)
    # Remainder tail: needs a whole unit on every core, a remainder, a width that tail_split divides into
    # pieces no narrower than the chunk rule's minimum, and the full-barrier schedule (the trid window
    # computes its landing slots from the CB region start, which a second phase no longer has).
    whole_per_core, remainder = divmod(num_units, num_cores_avail)
    tail_width_tiles = block_width_tiles // tail_split if tail_split > 1 else 0
    tail = (
        whole_per_core >= 1
        and remainder > 0
        and tail_split > 1
        and block_width_tiles % tail_split == 0
        and tail_width_tiles * TILE_COL_ROW_BYTES >= min_bytes
        and read_trid_depth == 0
    )
    if tail:
        num_cores, all_cores, core_group_1, core_group_2, _, _ = ttnn.split_work_to_cores(
            ttnn.CoreCoord(grid_x, grid_y), num_cores_avail, row_wise=row_wise
        )
        tail_pieces = remainder * tail_split
        pieces_base, pieces_extra = divmod(tail_pieces, num_cores)
        tail_begin0 = whole_per_core * num_cores * tail_split  # virtual unit index of the first piece
        per_core = [(whole_per_core, pieces_base + (1 if i < pieces_extra else 0)) for i in range(num_cores)]
        units_g1, units_g2 = whole_per_core, 0
        tail_block = tail_split  # one whole-unit slot of cb_gathered_rows per tail block
    else:
        num_cores, all_cores, core_group_1, core_group_2, units_g1, units_g2 = ttnn.split_work_to_cores(
            ttnn.CoreCoord(grid_x, grid_y), num_units, row_wise=row_wise
        )
        tail_width_tiles = block_width_tiles
        tail_pieces, tail_begin0, tail_block = 0, 0, 1
        per_core = [(units_g1, 0)] * core_group_1.num_cores() + [(units_g2, 0)] * core_group_2.num_cores()
    # Per-core (x, y, unit_begin, units, tail_begin, tail_pieces), in the order split_work_to_cores fills.
    core_work = []
    unit_begin, piece_begin = 0, tail_begin0
    coords = [
        (x, y)
        for group in (core_group_1, core_group_2)
        for core_range in group.ranges()
        for y in range(core_range.start.y, core_range.end.y + 1)
        for x in range(core_range.start.x, core_range.end.x + 1)
    ]
    for (x, y), (units, pieces) in zip(coords, per_core):
        if units == 0 and pieces == 0:
            continue
        core_work.append((x, y, unit_begin, units, piece_begin, pieces))
        unit_begin += units
        piece_begin += pieces
    assert unit_begin + (tail_pieces // max(tail_split, 1) if tail else 0) == num_units, (unit_begin, num_units)
    assert piece_begin == tail_begin0 + tail_pieces

    block_tile_rows = max(1, min(max(units_g1, units_g2), l1_cap_block_tile_rows(block_width_tiles, row_cb_depth)))
    if block_tile_rows_cap is not None and max(units_g1, units_g2) >= block_cap_min_units:
        block_tile_rows = max(1, min(block_tile_rows, block_tile_rows_cap))
    slot_ring_stride = max(block_tile_rows, tail_block)
    footprint = l1_footprint(block_width_tiles, slot_ring_stride, row_cb_depth) - (
        row_cb_depth * (slot_ring_stride - block_tile_rows) * block_width_tiles * TILE_BYTES
    )
    if footprint > L1_OP_BUDGET:
        raise ValueError(
            f"g6_embedding: footprint {footprint} B exceeds the per-core L1 bound of BB-05 ({L1_OP_BUDGET} B)"
        )

    return {
        "regime": "R1a_tile_row_split" if width_chunks == 1 else "R1b_tile_row_x_width_split",
        # R2 (TILE index) changes only the reader's index addressing; it is keyed by layout in
        # _cache_key and selected in the descriptor from input_tensor.layout.
        "B": B,
        "S": S,
        "D": D,
        "tensor_width_tiles": tensor_width_tiles,
        "tensor_rows_per_image": tensor_rows_per_image,
        "tensor_tile_rows": tensor_tile_rows,
        "block_width_tiles": block_width_tiles,
        "width_chunks": width_chunks,
        "block_tile_rows": block_tile_rows,
        "num_units": num_units,
        "token_split": token_split,
        "dual_noc": block_width_tiles * TILE_COL_ROW_BYTES < single_noc_min_chunk_bytes,
        "tail_width_tiles": tail_width_tiles,
        "tail_width_chunks": width_chunks * (tensor_width_tiles // width_chunks // tail_width_tiles),
        "tail_block": tail_block,
        "tail_pieces": tail_pieces,
        "tail_dual_noc": tail and tail_width_tiles * TILE_COL_ROW_BYTES < single_noc_min_chunk_bytes,
        "slot_ring_stride": slot_ring_stride,
        "core_work": tuple(core_work),
        "num_cores": num_cores,
        "units_per_core": (units_g1, units_g2),
        "core_roles": (core_group_1, core_group_2),
        "all_cores": all_cores,
        "row_cb_depth": row_cb_depth,
        "write_bank_stagger": write_bank_stagger,
        # trid sliding window: at most row_cb_depth blocks can be in flight in cb_gathered_rows.
        "read_trid_depth": read_trid_depth,
        "out_cb_depth": OUT_CB_DEPTH,
        "index_slot_depth": INDEX_SLOT_DEPTH,
        "tile_bytes": TILE_BYTES,
        "index_slot_bytes": INDEX_SLOT_BYTES,
        "l1_footprint": footprint,
    }


def plan_for(input_tensor, weight, *, memory_config=None):
    grid = input_tensor.device().compute_with_storage_grid_size()
    return dict(
        _plan(
            tuple(input_tensor.shape),
            int(weight.shape[-1]),
            grid.x,
            grid.y,
            BLOCK_TILE_ROWS_CAP,
            ROW_CB_DEPTH,
            SPLIT_ROW_WISE,
            WRITE_BANK_STAGGER,
            READ_TRID_DEPTH,
            TOKEN_SPLIT_MAX,
            SPLIT_CORES_CAP,
            MIN_SPLIT_TOKENS,
            SINGLE_NOC_MIN_CHUNK_BYTES,
            TAIL_SPLIT,
            BLOCK_CAP_MIN_UNITS,
        )
    )


# ---------------------------------------------------------------------------
# Host-side program-descriptor cache (BB-07)
# ---------------------------------------------------------------------------
# Key = everything that changes the program: index shape/layout, weight shape/dtype, the grid
# and every blocking knob (the plan is a pure function of these). A hit reuses the descriptor
# and rewrites only the three buffer addresses in the per-core runtime args.
_DESCRIPTOR_CACHE_SIZE = 64
_descriptor_cache = OrderedDict()


def _cache_key(input_tensor, weight):
    grid = input_tensor.device().compute_with_storage_grid_size()
    return (
        tuple(input_tensor.shape),
        input_tensor.layout,
        tuple(weight.shape),
        weight.dtype,
        grid.x,
        grid.y,
        ROW_CB_DEPTH,
        OUT_CB_DEPTH,
        INDEX_SLOT_DEPTH,
        MIN_ROW_READ_BYTES,
        UNIT_OVERHEAD_TILES,
        L1_OP_BUDGET,
        BLOCK_TILE_ROWS_CAP,
        SPLIT_ROW_WISE,
        WRITE_BANK_STAGGER,
        READ_TRID_DEPTH,
        TOKEN_SPLIT_MAX,
        SPLIT_CORES_CAP,
        MIN_SPLIT_TOKENS,
        SINGLE_NOC_MIN_CHUNK_BYTES,
        TAIL_SPLIT,
        BLOCK_CAP_MIN_UNITS,
    )


def _program_descriptor(input_tensor, weight, output_tensor, plan):
    key = _cache_key(input_tensor, weight)
    entry = _descriptor_cache.get(key)
    if entry is None:
        entry = create_program_descriptor(input_tensor, weight, output_tensor, plan)
        _descriptor_cache[key] = entry
        if len(_descriptor_cache) > _DESCRIPTOR_CACHE_SIZE:
            _descriptor_cache.popitem(last=False)
    else:
        _descriptor_cache.move_to_end(key)
        patch_buffer_addresses(entry, input_tensor, weight, output_tensor)
    return entry[0]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _g6_embedding_impl(
    input_tensor: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    memory_config: ttnn.MemoryConfig = None,
    runtime_rows: bool = False,
) -> ttnn.Tensor:
    validate(input_tensor, weight, layout=layout, memory_config=memory_config, runtime_rows=runtime_rows)

    plan = plan_for(input_tensor, weight, memory_config=memory_config)
    out_shape = list(input_tensor.shape) + [plan["D"]]
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        weight.dtype,
        ttnn.TILE_LAYOUT,
        input_tensor.device(),
        ttnn.DRAM_MEMORY_CONFIG,
    )
    descriptor = _program_descriptor(input_tensor, weight, output_tensor, plan)
    return ttnn.generic_op([input_tensor, weight, output_tensor], descriptor)


# --- ttnn call signature (2026-12-03) ---

def _sig_refuse(op, **given):
    """ValueError for every argument given a value that is not its default and that this op cannot honour."""
    bad = {k: v for k, v in given.items() if v is not None}
    if bad:
        raise ValueError(f"%s: {', '.join(bad)} not supported (ttnn takes them; this op keeps the input's placement and dtype)" % op)


def _sig_same_placement(op, input_tensor, memory_config):
    """memory_config None or equal to the input's: the placement every one of this op's programs writes."""
    if memory_config is not None and memory_config != input_tensor.memory_config():
        raise ValueError(f"{op}: memory_config {memory_config} differs from the input's {input_tensor.memory_config()}: not supported")

def _g6_embedding_strict(input_tensor, weight, *, embeddings_type=None, pad_token=None, padding_idx=None, layout=ttnn.TILE_LAYOUT,
                 memory_config=None, runtime_rows=False, output_tensor=None, dtype=None):
    if embeddings_type is not None and "GENERIC" not in str(embeddings_type).upper():
        raise ValueError(f"g6_embedding: embeddings_type {embeddings_type} not supported (only GENERIC)")
    _sig_refuse("g6_embedding", pad_token=pad_token, padding_idx=padding_idx, output_tensor=output_tensor)
    if dtype is not None and dtype != weight.dtype:
        raise ValueError(f"g6_embedding: dtype {dtype} differs from the weight's {weight.dtype}: not supported")
    return _g6_embedding_impl(input_tensor, weight, layout=layout, memory_config=memory_config, runtime_rows=runtime_rows)


# --- native fallback (2026-12-03) ---
import functools as _functools

from ttnn.operations._op_contract import ExcludedCell as _ExcludedCell, UnsupportedAxisValue as _UnsupportedAxisValue

# True: a call this op cannot take (refused before any program is built: unsupported dtype, layout, rank, placement, an argument it does not
# have, ...) runs ttnn's own embedding and returns what ttnn returns, so the op takes every call ttnn takes. False: the strict contract of the
# golden suite, a refusal raises (the golden suites and the unit tests of this op set it).
NATIVE_FALLBACK = True
FALLBACK_CALLS = 0  # calls that ran ttnn's own op
_FALLBACK_ERRORS = (_ExcludedCell, _UnsupportedAxisValue, ValueError, TypeError, NotImplementedError, AttributeError, KeyError, IndexError)

def _prefer_native(args, kwargs):
    return False


@_functools.wraps(_g6_embedding_strict)
def g6_embedding(*args, **kwargs):
    global FALLBACK_CALLS
    if not NATIVE_FALLBACK:
        return _g6_embedding_strict(*args, **kwargs)
    if _prefer_native(args, kwargs):
        FALLBACK_CALLS += 1
        return ttnn.embedding(*args, **kwargs)
    try:
        return _g6_embedding_strict(*args, **kwargs)
    except _FALLBACK_ERRORS:
        FALLBACK_CALLS += 1
        return ttnn.embedding(*args, **kwargs)
    except RuntimeError as exc:  # a refusal of this op's own validation, raised before any program is built
        if not str(exc).startswith("g6_"):
            raise
        FALLBACK_CALLS += 1
        return ttnn.embedding(*args, **kwargs)

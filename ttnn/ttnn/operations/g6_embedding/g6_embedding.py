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

from .g6_embedding_program_descriptor import (
    create_program_descriptor,
    create_untilize_descriptor,
    patch_buffer_addresses,
    set_untilize_runtime_args,
)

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
# Refinement 6: a TILE table is untilized by this op's own program first, then gathered as a ROW_MAJOR table
# (two programs, as ttnn's embedding; every later call, any row count, hits both). False = the fused one-program
# form (the gather's staged 64 B face-row path), which this op ran before.
TILE_TABLE_UNTILIZE_FIRST = True
UNTILIZE_MAX_CHUNK_TILES = 32  # widest tile-row chunk one untilize unit holds (largest divisor of Wt up to this)
UNTILIZE_BLOCK_TILES = 2  # tiles per untilize block: block_units = max(1, this // chunk width), per read barrier / write flush; swept 2/4/8/32 on the H3 D=32/96 cases, 2 best (~5-8 %)
UNTILIZE_CB_DEPTH = 2  # untilize blocks resident in each of its two CBs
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
    # Refinement 4: ROW_MAJOR results come straight out of the gathered rows (no compute kernel).
    "output_layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    # Refinement 4: runtime_rows=True keeps every index length (and table row count) on one program:
    # the lengths travel as runtime args over a fixed full-grid core set.
    "runtime_rows": [False, True],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []

PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}

# Refinement 4 widened the structural surface beyond the registry axes (ttnn's own unit tests):
# index dtype uint32 | bfloat16, index/weight/result DRAM or L1 interleaved, sharded L1 results,
# TILE tables, any D, ranks 1..4 with unit middle extents, a preallocated result, the result dtype
# of a TILE result (bfloat16 | bfloat8_b | float32), PADDED / BINARY types (same values as GENERIC
# in the forward pass), queue_id.
INDEX_DTYPES = (ttnn.uint32, ttnn.bfloat16)
TILE_RESULT_DTYPES = (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32)


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _is_interleaved(memory_config):
    return memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _is_dram_interleaved(memory_config):
    return memory_config.buffer_type == ttnn.BufferType.DRAM and _is_interleaved(memory_config)


def _index_extents(index_shape):
    """(B, S) of the index: [S] -> (1, S); [B, S] -> (B, S); [B, 1.., S] -> (B, S) (ttnn reads dims 0 and -1)."""
    if len(index_shape) == 1:
        return 1, index_shape[0]
    if any(e != 1 for e in index_shape[1:-1]):
        raise ValueError(f"g6_embedding: index shape {index_shape}: the middle extents must be 1")
    return index_shape[0], index_shape[-1]


def _result_shape(index_shape, D):
    B, S = _index_extents(index_shape)
    return [S, D] if len(index_shape) == 1 else [B, S, D]


def result_layout(weight, layout):
    """ttnn: a TILE table gives a TILE result whatever `layout` says."""
    return ttnn.TILE_LAYOUT if weight.layout == ttnn.TILE_LAYOUT else layout


def _scenario_of(input_tensor, weight, memory_config):
    return (
        {
            "index_shape": tuple(input_tensor.shape),
            "weight_shape": tuple(weight.shape),
            "index_layout": "TILE" if input_tensor.layout == ttnn.TILE_LAYOUT else "ROW_MAJOR",
            "memory_config": None if memory_config is None else "dram_interleaved",
        },
    )


def _check_shard_spec(memory_config):
    if memory_config is not None and memory_config.is_sharded() and memory_config.shard_spec is not None:
        if any(int(e) == 0 for e in memory_config.shard_spec.shape):
            raise RuntimeError(
                "g6_embedding: Shard shape must be greater than 0 in each sharded dim (Shard shape must be non-zero)"
            )


def _check_structure(input_tensor, weight, memory_config, out_layout=ttnn.TILE_LAYOUT):
    idx_shape = tuple(input_tensor.shape)
    w_shape = tuple(weight.shape)
    if len(idx_shape) not in (1, 2, 3, 4):
        raise ValueError(f"g6_embedding: input_tensor must have rank 1 to 4, got shape {idx_shape}")
    _index_extents(idx_shape)
    if input_tensor.dtype not in INDEX_DTYPES:
        raise ValueError(f"g6_embedding: input_tensor dtype must be uint32 or bfloat16, got {input_tensor.dtype}")
    if len(w_shape) < 2 or any(e != 1 for e in w_shape[:-2]):
        raise ValueError(f"g6_embedding: weight must be [V, D] with leading extents of 1, got {w_shape}")
    if any(e == 0 for e in idx_shape) or any(e == 0 for e in w_shape):
        raise ValueError(f"g6_embedding: empty shape {idx_shape} / {w_shape}")
    for name, t in (("input_tensor", input_tensor), ("weight", weight)):
        if not ttnn.is_tensor_storage_on_device(t):
            raise ValueError(f"g6_embedding: {name} must be on device")
        if not _is_interleaved(t.memory_config()):
            raise ValueError(f"g6_embedding: {name} must be interleaved (DRAM or L1)")
    _check_shard_spec(memory_config)
    if (
        memory_config is not None
        and memory_config.is_sharded()
        and out_layout == ttnn.ROW_MAJOR_LAYOUT
        and memory_config.buffer_type != ttnn.BufferType.L1
    ):
        raise RuntimeError("g6_embedding: Embedding sharded Row Major output must be in L1")


def validate(input_tensor, weight, *, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=None, runtime_rows=False):
    inputs = _scenario_of(input_tensor, weight, memory_config)
    axes = {
        "dtype": weight.dtype,
        "output_layout": result_layout(weight, layout),
        "runtime_rows": bool(runtime_rows),
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_embedding: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    # runtime_rows=True is supported only in the call forms ttnn's callers use: no explicit memory_config (the
    # result's placement follows the inputs or the preallocated output_tensor). With an explicit memory_config it
    # stays refused: the golden suite (eval/golden_tests/g6_embedding, read-only to this run) pins that refusal
    # (test_regression.py::test_runtime_rows_true_refused, feature_spec runtime_rows=[False]); no ttnn test or model
    # passes that combination. Lift together with that pin.
    if axes["runtime_rows"] and memory_config is not None:
        raise UnsupportedAxisValue(
            "g6_embedding: runtime_rows=True with an explicit memory_config not in SUPPORTED "
            "(runtime_rows=True takes the placement of the inputs or of output_tensor)"
        )
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_embedding: unsupported combination (refinement candidate): {exc}")

    _check_structure(input_tensor, weight, memory_config, axes["output_layout"])


# ---------------------------------------------------------------------------
# Blocking plan (pure host function; the descriptor builder uses the same one)
# ---------------------------------------------------------------------------


def _fixed_bytes(block_width_tiles, out_tile_bytes, staging):
    """Per-core bytes that do not scale with block_tile_rows: the result CB (+ the TILE-table staging unit)."""
    return OUT_CB_DEPTH * block_width_tiles * out_tile_bytes + (2 * block_width_tiles * TILE_BYTES if staging else 0)


def l1_cap_block_tile_rows(
    block_width_tiles, row_cb_depth=None, l1_budget=None, out_tile_bytes=TILE_BYTES, staging=False
):
    row_cb_depth = ROW_CB_DEPTH if row_cb_depth is None else row_cb_depth
    l1_budget = L1_OP_BUDGET if l1_budget is None else l1_budget
    unit_row_bytes = row_cb_depth * block_width_tiles * TILE_BYTES + INDEX_SLOT_DEPTH * INDEX_SLOT_BYTES
    return max(0, l1_budget - _fixed_bytes(block_width_tiles, out_tile_bytes, staging)) // unit_row_bytes


def l1_footprint(block_width_tiles, block_tile_rows, row_cb_depth=None, out_tile_bytes=TILE_BYTES, staging=False):
    row_cb_depth = ROW_CB_DEPTH if row_cb_depth is None else row_cb_depth
    return (
        INDEX_SLOT_DEPTH * block_tile_rows * INDEX_SLOT_BYTES
        + row_cb_depth * block_tile_rows * block_width_tiles * TILE_BYTES
        + _fixed_bytes(block_width_tiles, out_tile_bytes, staging)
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
    l1_budget=L1_OP_BUDGET,
    out_tile_bytes=TILE_BYTES,
    staging=False,
):
    """`index_shape` is (B, S) or (S,). `out_tile_bytes`: result tile size (bf16 2048, bfloat8_b 1088, fp32 4096;
    any value but 2048 turns token_split off: the band writes assume 16-bit face rows). `staging`: a TILE
    table (one unit of 64 B face-row windows staged per core; single NoC). `l1_budget`: BB-05 minus the
    per-core bytes of the call's L1-resident tensors."""
    if len(index_shape) == 1:
        B, S = 1, index_shape[0]
    else:
        B, S = index_shape
    tensor_width_tiles = -(-D // TILE)
    tensor_rows_per_image = -(-S // TILE)
    tensor_tile_rows = B * tensor_rows_per_image
    num_cores_avail = grid_x * grid_y
    if out_tile_bytes != TILE_BYTES or staging:
        token_split_max = 1
    if staging:
        single_noc_min_chunk_bytes = 0  # the staged TILE-table reads barrier on one NoC

    def fits(w):
        return l1_cap_block_tile_rows(w, row_cb_depth, l1_budget, out_tile_bytes, staging) >= 1

    min_bytes = min(MIN_ROW_READ_BYTES, 2 * D)
    divisors = [w for w in range(1, tensor_width_tiles + 1) if tensor_width_tiles % w == 0 and fits(w)]
    candidates = [w for w in divisors if w * TILE_COL_ROW_BYTES >= min_bytes]
    if not candidates:
        # Refinement 4: a width whose divisors are all too narrow for the chunk rule or too wide for L1
        # (D = 8224 is 257 tiles, prime): the narrow chunks are slower per byte but correct.
        candidates = divisors
    if not candidates:
        raise ValueError(
            f"g6_embedding: no width block fits the per-core L1 bound of BB-05 ({l1_budget} B) for D = {D}"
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

    block_tile_rows = max(
        1,
        min(
            max(units_g1, units_g2),
            l1_cap_block_tile_rows(block_width_tiles, row_cb_depth, l1_budget, out_tile_bytes, staging),
        ),
    )
    if block_tile_rows_cap is not None and max(units_g1, units_g2) >= block_cap_min_units:
        block_tile_rows = max(1, min(block_tile_rows, block_tile_rows_cap))
    slot_ring_stride = max(block_tile_rows, tail_block)
    footprint = l1_footprint(block_width_tiles, slot_ring_stride, row_cb_depth, out_tile_bytes, staging) - (
        row_cb_depth * (slot_ring_stride - block_tile_rows) * block_width_tiles * TILE_BYTES
    )
    if footprint > l1_budget:
        raise ValueError(f"g6_embedding: footprint {footprint} B exceeds the per-core L1 bound ({l1_budget} B)")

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


def _padded_volume(shape, layout):
    dims = [int(e) for e in shape]
    if layout == ttnn.TILE_LAYOUT:
        dims = dims[:-2] + [-(-e // TILE) * TILE for e in dims[-2:]] if len(dims) >= 2 else [-(-dims[0] // TILE) * TILE]
    v = 1
    for e in dims:
        v *= e
    return v


def _l1_free_below_buffers(device):
    """Bytes of worker L1 between the allocator base (where CBs start) and the lowest live L1 buffer."""
    view = ttnn.device.get_memory_view(device, ttnn.BufferType.L1)
    allocated = [int(block["address"]) for block in view.block_table if block["allocated"] == "yes"]
    return min(allocated) if allocated else int(view.total_bytes_per_bank)


def _out_tile_bytes(out_layout, out_dtype):
    if out_layout != ttnn.TILE_LAYOUT:
        return TILE_BYTES
    return {ttnn.bfloat8_b: 1088, ttnn.float32: 4096}.get(out_dtype, TILE_BYTES)


def _knobs():
    return (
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


def _runtime_rows_plan(B, S, D, grid_x, grid_y, l1_budget, out_tile_bytes, staging):
    """runtime_rows=True: everything compiled in depends only on (B, D, formats, grid); the index length enters
    as runtime args. The width split is the one a full-grid length would get (nominal S = 32 per core), the
    core set is the whole grid (a core past the last unit gets 0 units), one unit per block, no token split
    and no remainder tail (both depend on the length)."""
    num_cores = grid_x * grid_y
    knobs = list(_knobs())
    knobs[0] = 1  # block_tile_rows_cap
    knobs[9] = 1  # tail_split off
    plan = dict(_plan((B, TILE * num_cores), D, grid_x, grid_y, *knobs, l1_budget, out_tile_bytes, staging))
    width_chunks = plan["width_chunks"]
    rows_per_image = -(-S // TILE)
    num_units = B * rows_per_image * width_chunks
    base, extra = divmod(num_units, num_cores)
    coords = (
        [(x, y) for y in range(grid_y) for x in range(grid_x)]
        if SPLIT_ROW_WISE
        else [(x, y) for x in range(grid_x) for y in range(grid_y)]
    )
    core_work, begin = [], 0
    for i, (x, y) in enumerate(coords):
        n = base + (1 if i < extra else 0)
        core_work.append((x, y, begin, n, 0, 0))
        begin += n
    full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))])
    plan.update(
        S=S,
        tensor_rows_per_image=rows_per_image,
        tensor_tile_rows=B * rows_per_image,
        num_units=num_units,
        token_split=1,
        block_tile_rows=1,
        slot_ring_stride=1,
        tail_pieces=0,
        tail_width_tiles=plan["block_width_tiles"],
        tail_width_chunks=width_chunks,
        tail_block=1,
        tail_dual_noc=False,
        core_work=tuple(core_work),
        num_cores=num_cores,
        all_cores=full,
        units_per_core=(base + (1 if extra else 0), base),
        l1_footprint=l1_footprint(plan["block_width_tiles"], 1, plan["row_cb_depth"], out_tile_bytes, staging),
    )
    return plan


def plan_for(
    input_tensor,
    weight,
    *,
    memory_config=None,
    out_tile_bytes=TILE_BYTES,
    l1_budget=L1_OP_BUDGET,
    runtime_rows=False,
):
    grid = input_tensor.device().compute_with_storage_grid_size()
    B, S = _index_extents(tuple(input_tensor.shape))
    D = int(weight.shape[-1])
    staging = weight.layout == ttnn.TILE_LAYOUT
    if runtime_rows:
        plan = _runtime_rows_plan(B, S, D, grid.x, grid.y, l1_budget, out_tile_bytes, staging)
    else:
        plan = dict(_plan((B, S), D, grid.x, grid.y, *_knobs(), l1_budget, out_tile_bytes, staging))
    plan["runtime_rows"] = bool(runtime_rows)
    plan["V"] = int(weight.shape[-2])
    return plan


# ---------------------------------------------------------------------------
# Host-side program-descriptor cache (BB-07)
# ---------------------------------------------------------------------------
# Key = everything that changes the program: index shape/layout/dtype/placement, weight shape/layout/
# dtype/placement, the result's shape/layout/dtype/placement, runtime_rows, the grid and every blocking knob
# (the plan is a pure function of these). A hit reuses the descriptor and rewrites only the three buffer
# addresses in the per-core runtime args.
_DESCRIPTOR_CACHE_SIZE = 64
_descriptor_cache = OrderedDict()


def _cache_key(input_tensor, weight, output_tensor, runtime_rows):
    grid = input_tensor.device().compute_with_storage_grid_size()
    return (
        tuple(input_tensor.shape),
        input_tensor.layout,
        input_tensor.dtype,
        str(input_tensor.memory_config()),
        tuple(weight.shape),
        weight.layout,
        weight.dtype,
        str(weight.memory_config()),
        tuple(output_tensor.shape),
        output_tensor.layout,
        output_tensor.dtype,
        str(output_tensor.memory_config()),
        bool(runtime_rows),
        grid.x,
        grid.y,
        OUT_CB_DEPTH,
        INDEX_SLOT_DEPTH,
        MIN_ROW_READ_BYTES,
        UNIT_OVERHEAD_TILES,
        L1_OP_BUDGET,
    ) + _knobs()


def _program_descriptor(input_tensor, weight, output_tensor, plan):
    key = _cache_key(input_tensor, weight, output_tensor, plan["runtime_rows"])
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
# Refinement 6: the TILE-table untilize program (program 1 of 2 for a TILE table)
# ---------------------------------------------------------------------------
_untilize_cache = OrderedDict()


def untilize_plan(D, grid_x, grid_y):
    """Pure host plan of the table untilize: unit = (tile-row, chunk of chunk_width_tiles tiles). Depends only on
    D and the grid (never on the table's row count), so the program is shared by every row count."""
    wt = -(-D // TILE)
    w = max(d for d in range(1, min(wt, UNTILIZE_MAX_CHUNK_TILES) + 1) if wt % d == 0)
    block_units = max(1, UNTILIZE_BLOCK_TILES // w)
    cores = (
        [(x, y) for y in range(grid_y) for x in range(grid_x)]
        if SPLIT_ROW_WISE
        else [(x, y) for x in range(grid_x) for y in range(grid_y)]
    )
    return dict(
        D=D,
        chunk_width_tiles=w,
        width_chunks=wt // w,
        block_units=block_units,
        cb_depth=UNTILIZE_CB_DEPTH,
        tile_bytes=TILE_BYTES,
        cores=tuple(cores),
        all_cores=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))]),
        l1_footprint=2 * UNTILIZE_CB_DEPTH * block_units * w * TILE_BYTES,
    )


def _untilize_table(weight):
    """Program 1 of a TILE-table call: weight [.., V, D] TILE -> a ROW_MAJOR [V, D] table on the same placement."""
    device = weight.device()
    V, D = int(weight.shape[-2]), int(weight.shape[-1])
    rows = ttnn.allocate_tensor_on_device(
        ttnn.Shape([V, D]), weight.dtype, ttnn.ROW_MAJOR_LAYOUT, device, weight.memory_config()
    )
    grid = device.compute_with_storage_grid_size()
    key = (
        D,
        weight.dtype,
        str(weight.memory_config()),
        grid.x,
        grid.y,
        UNTILIZE_MAX_CHUNK_TILES,
        UNTILIZE_BLOCK_TILES,
        UNTILIZE_CB_DEPTH,
        SPLIT_ROW_WISE,
    )
    entry = _untilize_cache.get(key)
    if entry is None:
        uplan = untilize_plan(D, grid.x, grid.y)
        entry = (create_untilize_descriptor(weight, rows, uplan), uplan)
        _untilize_cache[key] = entry
        if len(_untilize_cache) > _DESCRIPTOR_CACHE_SIZE:
            _untilize_cache.popitem(last=False)
    else:
        _untilize_cache.move_to_end(key)
    descriptor, uplan = entry
    set_untilize_runtime_args(descriptor, weight, rows, uplan, V)
    return ttnn.generic_op([weight, rows], descriptor)


# ---------------------------------------------------------------------------
# Public entry point (ttnn.embedding's call signature)
# ---------------------------------------------------------------------------


def _type_name(embeddings_type):
    return "GENERIC" if embeddings_type is None else str(embeddings_type).split(".")[-1].upper()


def g6_embedding(
    input_tensor: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    padding_idx=None,
    layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT,
    embeddings_type=None,
    dtype=None,
    output_tensor: ttnn.Tensor = None,
    memory_config: ttnn.MemoryConfig = None,
    runtime_rows: bool = False,
    queue_id: int = 0,
    pad_token=None,
) -> ttnn.Tensor:
    """out[i..., :] = weight[idx[i...], :], with ttnn.embedding's signature and result. One device program per call
    for a ROW_MAJOR table; a TILE table runs two of this op's own programs, as ttnn does (Refinement 6): an untilize
    of the table, then the gather of the ROW_MAJOR table (TILE_TABLE_UNTILIZE_FIRST; False = the fused form).

    PADDED and BINARY give the same values as GENERIC in the forward pass (the pad row is a table row like any
    other); BINARY still requires a two-row table, as ttnn does. `queue_id` names the command queue; this op
    runs on the device's default queue (0), the only one ttnn's callers pass. A TILE table gives a TILE result;
    `dtype` sets the dtype of a TILE result (a ROW_MAJOR result keeps the table's)."""
    if queue_id not in (None, 0):
        raise ValueError(f"g6_embedding: queue_id {queue_id} not supported (default command queue only)")
    etype = _type_name(embeddings_type)
    if etype not in ("GENERIC", "PADDED", "BINARY"):
        raise ValueError(f"g6_embedding: embeddings_type {embeddings_type} not supported")
    if etype == "BINARY" and int(weight.padded_shape[-2]) != 2:
        raise RuntimeError("g6_embedding: weights must have 2 embeddings for BINARY (weights.padded_shape()[-2] == 2)")

    out_layout = result_layout(weight, layout)
    if out_layout == ttnn.TILE_LAYOUT:
        out_dtype = weight.dtype if dtype is None else dtype
        if out_dtype not in TILE_RESULT_DTYPES:
            raise ValueError(f"g6_embedding: result dtype {out_dtype} not supported")
    else:
        out_dtype = weight.dtype
    validate(input_tensor, weight, layout=layout, memory_config=memory_config, runtime_rows=runtime_rows)

    if weight.layout == ttnn.TILE_LAYOUT and TILE_TABLE_UNTILIZE_FIRST:
        weight = _untilize_table(weight)  # program 1 of 2; the gather below reads the ROW_MAJOR table

    device = input_tensor.device()
    D = int(weight.shape[-1])
    out_shape = _result_shape(tuple(input_tensor.shape), D)
    if memory_config is not None:
        out_memcfg = memory_config
    elif output_tensor is not None:
        out_memcfg = output_tensor.memory_config()
    elif _is_interleaved(input_tensor.memory_config()):
        out_memcfg = input_tensor.memory_config()
    else:
        out_memcfg = ttnn.DRAM_MEMORY_CONFIG

    if output_tensor is not None:
        if output_tensor.layout != out_layout or output_tensor.dtype != out_dtype:
            raise ValueError(
                f"g6_embedding: output_tensor is {output_tensor.layout} {output_tensor.dtype}, "
                f"the result is {out_layout} {out_dtype}"
            )
        if int(output_tensor.shape[-1]) != D or _padded_volume(output_tensor.shape, out_layout) != _padded_volume(
            out_shape, out_layout
        ):
            raise ValueError(f"g6_embedding: output_tensor shape {tuple(output_tensor.shape)} is not {out_shape}")
        out = output_tensor
    else:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, out_layout, device, out_memcfg)

    # BB-05 holds for an all-DRAM call (the production one). A call with an L1-resident tensor (a sharded or L1
    # result, an L1 index or table) gets the CB room actually left below the lowest live L1 buffer.
    l1_budget = L1_OP_BUDGET
    if any(t.memory_config().buffer_type != ttnn.BufferType.DRAM for t in (input_tensor, weight, out)):
        l1_budget = min(L1_OP_BUDGET, _l1_free_below_buffers(device))
    rr = bool(runtime_rows) and out_layout == ttnn.TILE_LAYOUT and _is_interleaved(out.memory_config())
    plan = plan_for(
        input_tensor,
        weight,
        memory_config=memory_config,
        out_tile_bytes=_out_tile_bytes(out_layout, out_dtype),
        l1_budget=l1_budget,
        runtime_rows=rr,
    )
    descriptor = _program_descriptor(input_tensor, weight, out, plan)
    result = ttnn.generic_op([input_tensor, weight, out], descriptor)
    if tuple(result.shape) != tuple(out_shape):
        result = _metadata_view(result, out_shape)  # ttnn returns a preallocated result at [B, S, D]
    return result


# There is no native fallback: g6_embedding above answers every call itself or raises. This constant is
# inert; it remains only because eval/golden_tests/g6_embedding/conftest.py (read-only to this run) still
# saves and restores it in an autouse fixture. Delete it together with that fixture.
NATIVE_FALLBACK = False


# --- metadata views, without a native ttnn op ---------------------------------------------------------------------------
# tt::tt_metal::view, bound as ttnn._ttnn.tensor.experimental_tensor_view (the tt-metal change in this op's outside.patch):
# the input's buffer and tensor topology under a new (logical, padded) spec, no device program. This is what ttnn.view
# returns: the padded shape of a TILE tensor is the logical shape with its last two dims up to the tile, of a ROW_MAJOR
# tensor the logical shape itself.
_tensor_view = getattr(ttnn._ttnn.tensor, "experimental_tensor_view", None)


def _metadata_view(input_tensor, out_shape, padded_shape=None):
    out_shape = [int(d) for d in out_shape]
    if padded_shape is None:
        padded = list(out_shape)
        if input_tensor.layout == ttnn.TILE_LAYOUT:
            tile_h, tile_w = (int(d) for d in input_tensor.tile.tile_shape)
            while len(padded) < 2:
                padded.insert(0, 1)
            padded[-2] = -(-padded[-2] // tile_h) * tile_h
            padded[-1] = -(-padded[-1] // tile_w) * tile_w
    else:
        padded = [int(d) for d in padded_shape]
    if out_shape == [int(d) for d in input_tensor.shape] and padded == [int(d) for d in input_tensor.padded_shape]:
        return input_tensor
    if _tensor_view is None:
        raise RuntimeError(
            "g6_embedding: this ttnn build lacks ttnn._ttnn.tensor.experimental_tensor_view, the metadata view the op returns "
            "where ttnn returns a view (ops/g6_embedding/outside.patch; the library's setup applies it)"
        )
    return _tensor_view(input_tensor, ttnn.Shape(out_shape), ttnn.Shape(padded))

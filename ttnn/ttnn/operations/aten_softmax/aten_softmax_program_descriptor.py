# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_softmax — program descriptors, one builder per regime family (op_design.md → Blocking Model → Regimes).

Built regimes (all dim_kind last; one reader / compute / writer source, the regime is a compile-time id):

- `last_resident` (row_length short): each core owns a contiguous range of tile rows
  (`ttnn.split_work_to_cores(..., row_wise=True)` over the full compute grid) and walks it in blocks of
  `block_tile_rows` whole tile rows; the whole block stays resident in L1 across the max, exp, sum and emit phases,
  so x crosses DRAM once and out once.
- `last_split_row` (row_length long, segment fits): each long tile row goes to a group of G consecutive cores; core j
  of a group owns a contiguous `row_tile` segment, resident across its passes. Every core computes its segment's
  (m_j, s_j = sum exp(x - m_j)); ONE exchange combines them: members write their stats into the group root's gather
  tiles (NoC write + semaphore), the root folds M = max m_j and S = sum s_j exp(m_j - M) and multicasts (M, 1/S or
  log S) back (`ttnn.Mcast`). The emit is exp(x - m_j) * exp(m_j - M) / S (log: (x - M) - log S). x crosses DRAM once.
- `last_streaming` (row_length long, segment does not fit): the same group split (G may be 1), but each core streams
  its segment in `chunk_tiles` chunks: an online lane-wise (max, sum) pass, the exchange (G > 1), then a second read
  for the emit (x crosses DRAM twice, out once). Per-core L1 is closed-form in `chunk_tiles` for any row length.

R6 (occupancy): a SHORT row whose tile rows leave the grid under-filled also runs `last_split_row`
(`short_row_split_plan`, measured break-evens): the one-row split above when G = cores // tile_rows >= 2, else the
ragged split — K tile rows per group of G consecutive cores, the group's rows flattened and balanced over its cores, so
a core holds one or two row pieces (the second in its own x / max CBs); piece p of row k sends its stats to gather tile
p, row k, the root folds the gather tiles elementwise and multicasts the (M, normalizer) tiles whole (row k = row k's
stats). The fewest rows per group that lowers the per-core bound is taken: a group's emit waits for its slowest member.

The column family (R4; dim_kind second_last / outer) — a row runs down a tile column (second_last: `line_tiles` = Ht
tiles at page stride Wt, reduced inside each tile by REDUCE_COL, its stats row-0 valid and broadcast down columns) or
across whole tiles (outer: `line_tiles` = n tiles at page stride inner_tiles, folded elementwise, its stats whole
tiles). A "line" is the independent unit: a (col_batch, tile_col) tile column or a (pre, inner_tile) tile position.
Lines are split over the full grid like tile rows; a block is `block_lines` consecutive lines (block_tile_cols /
block_inner_tiles), laid out row-major [element][line] in cb_input_tiles (DRAM page order, the lines contiguous):
- `second_last_resident` / `outer_resident` (short): the block is resident across max, exp, sum and emit (x once).
- `second_last_streaming` / `outer_streaming` (long): each block is streamed in `chunk_tiles`-element chunks: R2's
  online lane-wise (max, sum) per line, then a second read for the emit (x twice, out once); L1 closed-form.

Non-aligned shapes (R5) run every regime unchanged on the compute side: `tile_padding` describes the image's partial
tiles once, and the reader / writer receive it — whether H / W are padded as named compile-time args (pad_rows /
pad_cols, which gate the code), the extents as common runtime args (one program serves every shape with the same
flags) — the reader writes -inf into the padding along dim before the push, the writer zeroes the output padding
before the DRAM write (aten_softmax_padding.hpp).

Every block / depth knob below is a single host constant or a single derivation; CB capacities, loop trip counts and
the grid are computed from them (l1_ledger.md is the per-CB record).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import ttnn

from .aten_softmax import LONG_ROW_TILES, TILE

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---------------------------------------------------------------------------
# Host constants (single sources; op_design.md → Circular Buffers)
# ---------------------------------------------------------------------------

FP32_TILE_BYTES = TILE * TILE * 4  # a Float32 32x32 tile (every compute-side intermediate page)
SCALER_DTYPE = ttnn.bfloat16  # reduce-scaler page format (read only by the bfloat16 FPU MAX path, R2)
X_DEPTH = 1  # cb_input_tiles depth, in blocks, of the column family's resident block (and RESIDENT_BLOCK_BYTES)
# R7: last_resident's cb_input_tiles depth when a core runs several blocks and that many fit L1 — the reader loads
# block b+1 while compute runs block b's max / exp (and log_softmax's emit, which holds x), instead of after its pop.
X_DEPTH_PREFETCH = 2
# cb_row_max, cb_lane_sum (the row's lane-wise exp sums, full tile) and cb_row_norm: one tile each per tile row
STATS_TILES_PER_TILE_ROW = 3
# R7: last_resident also keeps cb_lane_max, the row's lane-wise max folded as x lands (one tile per tile row)
LAST_RESIDENT_STATS_TILES = STATS_TILES_PER_TILE_ROW + 1
OUT_DEPTH = 2  # cb_output_tiles depth, in writer batches (compute packs batch k+1 while the writer drains batch k)
OUT_BATCH_MAX = 8  # writer batch cap (tiles per wait / write burst / pop)
# R7: bytes per reader push of a resident block / segment (each push under its own NoC transaction id, so the reads
# stay in flight across the pushes); the max folds each batch as it lands (fold_rows_max_as_landed). In bytes: the NoC
# moves bytes, so a bfloat16 batch holds twice the tiles of a float32 one.
READ_BATCH_BYTES = 8 * FP32_TILE_BYTES
MAX_ON_ARRIVAL = None  # None: derived (max_on_arrival); True / False: forced (measurement only)
# R7: NoCs a resident read stream alternates its batches over where the op's end waits for the LAST core's data. On
# one NoC a core's grid position orders the arrivals (measured (7040,2048): first blocks land from 20 us on the bottom
# row to 165 us on the top one); over both, the responses return on two routes and the arrivals even out. That wins
# where the end is the last arrival plus a long chain — several blocks per core ((7040,2048) f32 335.1 -> 320.5 us,
# median of 3), or one exchange group spanning the grid ((32,151936) 170.1 -> 165.1 us) — and loses where small
# independent units let the earliest finishers start the DRAM-write-bound drain early (prefill (1,16,128,1024): one
# block per core 75.5 -> 79.4, 3-core ragged groups 66.8 -> 73.0 us). Only without output tile padding: the writer's
# zero-fill reads drain-barrier NoC 1, whose read counter both RISCs share.
# Perf 1: in last_resident the reader alternates NoCs for a core's FIRST block only; from block 1 on the writer drains
# the previous block on NoC 1, so the reads stay on NoC 0. With Perf 1's faster exp core the all-blocks alternation
# measured (7040,2048) f32 softmax 370.0 us (block 0's writes now overlap block 1's NoC 1 reads); first block only
# 328.4 (median of 3; 322 before the exp change, inside the noise band), log f32 332.5 -> 322.6, bf16 213 -> 185 us.
READ_NOCS = 2


def read_nocs(shape, waits_for_last_arrival):
    """The resident read stream's NoC count (R7): READ_NOCS where the end waits for the last arrival and the output
    has no tile padding, else 1."""
    p = tile_padding(shape)
    return READ_NOCS if waits_for_last_arrival and p.h_last == TILE and p.w_last == TILE else 1


def exp_core_sfpi(x_dtype, mode, all_multi_block_short_ring):
    """Perf 1 carve-out, narrowed in Perf 2: compile the SFPI exp core (kernel define ATEN_SOFTMAX_EXP_SFPI) instead of
    Blackhole's hand-scheduled core — only for float32 softmax / safe_softmax on last_resident where EVERY core has
    several blocks and the output ring cannot hold a whole block (last_resident_blocking: float32 rows of ~93-117 tiles,
    where it does not fit next to x_depth 2). Measured there ((7040,3584) f32, every core 2 blocks): softmax SFPI 551.4 /
    553.2 vs the Blackhole core 582.0 / 576.7 us, safe_softmax 550.4 / 551.9 vs 581.3 / 581.0 (+5 %); a whole ring at
    x_depth 1 was +2.9 %. Where only some cores have a second block the carve-out itself measured slower ((3584,3584)
    f32 softmax, 2 of 110 cores: SFPI 393.0 / 391.0 vs 340.7 / 341.3 us), so it is not taken there
    (perf_experiments/breakdown_r2/sfpi_carveout.txt). Perf 1's reason (A/B vs the pre-Perf-1 op): the pair core's faster exp starts block
    0's output writes while block 1 is still being read ((7040,2048) softmax 320.2 -> 335.5 us); padding the pair core
    back to the SFPI core's speed removed it (+0.0 %), so the cause is DM timing — which the whole-block ring removes
    where it fits (pair2 + whole ring 305.4 vs SFPI + whole ring 306.1 us, perf_experiments/multiblock_dm_order).
    Multi-block log_softmax and bfloat16 are faster with the pair core and keep it."""
    return all_multi_block_short_ring and x_dtype == ttnn.float32 and mode != "log_softmax"


# Perf 2 (zero_prewrite): the carve-outs of the writer's pre-zero path, each a measured regression with it on
# (perf_experiments/zero_prewrite, whole op, Blackhole p150b). PREZERO_OUTPUT = False switches it off everywhere.
PREZERO_OUTPUT = True
PREZERO_CARVE_OUT_REGIMES = (
    "last_streaming",  # the streamed stats pass is read-request-bound; the zero writes starve it (bf16 +40 %, f32 +7 %)
    "second_last_resident",  # the whole-page zero write re-writes h/32 of a page in a DRAM-bound cell (+8 % at h = 24)
)


def prezero_output(regime, multi_block):
    """Whether the writer writes the output's row padding as whole zero pages while it waits for the exchange's stats
    or for the core's first output batch, and later only the valid face-row runs of those tiles (aten_softmax_writer.cpp,
    Perf 2). On everywhere the output has row-padded tiles — measured win on last_split_row (vocab (1,151936) f32
    115.5 -> 76.1 us), flat on one-block last_resident and outer_resident — except the measured regressions:
    PREZERO_CARVE_OUT_REGIMES and multi-block last_resident (DRAM-bound throughout: (4,16,100,1024) f32 +3.7 %, median
    of 3). The writer compiles it out when the output has no row padding."""
    if not PREZERO_OUTPUT or regime in PREZERO_CARVE_OUT_REGIMES:
        return False
    return not (regime == "last_resident" and multi_block)


def read_batch_tiles_for(x_tile_bytes, row_tiles):
    """The reader's push quantum within a resident row: READ_BATCH_BYTES of x, at most the row."""
    return max(1, min(READ_BATCH_BYTES // x_tile_bytes, row_tiles))


def max_on_arrival(row_tiles, read_batch_tiles):
    """Whether the max folds a resident row as its read batches land (R7: fold_rows_max_as_landed + a one-tile
    finalize) instead of reducing the row once resident: only for a row of >= 2 batches — a one-batch row has no
    arrival to overlap, and the lane-max pack + finalize measured slower there (bfloat16 (1,16,128,128) 9.16 -> 9.70 us).
    Measured neutral-to-positive on multi-batch rows in either dtype."""
    if MAX_ON_ARRIVAL is not None:
        return MAX_ON_ARRIVAL
    return row_tiles > read_batch_tiles


# R7: read batches in flight per core (one NoC transaction id each; Blackhole / Wormhole have ids 1..15 besides the
# untagged 0) — bytes in flight per core = READ_WINDOW_BATCHES * READ_BATCH_BYTES.
READ_WINDOW_BATCHES = 4
# Eltwise-chain DEST lanes: tiles per DEST window in the streamed segment's emit chain (per-element inits paid once
# per lane group); the chain clamps to what fits fp32 half-sync DEST (DEST_AUTO_LIMIT = 4).
CHAIN_LANES = 2
FP32_HALF_SYNC_DEST_TILES = 4  # DEST_AUTO_LIMIT under fp32_dest_acc_en + half sync (the compute config below)
# Exp pass (exp_lane_sum_rows): x tiles per DEST window; the window's last slot holds the col-broadcast row max (one
# broadcast unpack per window) and, after the SFPU pass, the window's lane-wise exp sum.
EXP_BLOCK_LANES = FP32_HALF_SYNC_DEST_TILES - 1
# Emit pass (emit_rows): the broadcast stats tiles each DEST window holds after its input tiles — softmax /
# safe_softmax the normalizer; log_softmax the max and the log sum. The rest of fp32 half-sync DEST is input tiles.
EMIT_STATS_TILES = {"softmax": 1, "safe_softmax": 1, "log_softmax": 2}


def _emit_block_lanes(mode):
    return FP32_HALF_SYNC_DEST_TILES - EMIT_STATS_TILES[mode]


# The streamed segment's emit recomputes exp(x - M) from x: x, M and the normalizer are loaded first in every mode.
STREAM_EMIT_CHAIN_SLOTS = 3

# --- long rows (last_split_row / last_streaming) ---
# Streamed segment: cb_input_tiles holds STREAM_X_DEPTH chunks of chunk_tiles, so the reader loads chunk c+1 while
# compute folds chunk c. chunk_tiles = min(segment, STREAM_CHUNK_TILES), capped by STREAM_BLOCK_BYTES.
STREAM_X_DEPTH = 2
STREAM_CHUNK_TILES = 32
# Pipelining vs per-chunk cost: every chunk pays one DEST window, a (L, S) state reload + one rescale exp tile; the
# first chunk's DRAM read is not overlapped. 32 tiles keep the per-chunk term ~3% and the fill one chunk deep.
STREAM_BLOCK_BYTES = LONG_ROW_TILES * FP32_TILE_BYTES  # L1 cap on the streamed x window (512 KiB)
# Exchange: member j of a group writes its (m_j, s_j) as row (j % 32) of gather tile (j // 32) at the root, so one
# gather tile carries 32 members and the root's combine is ceil(G / 32) tiles per stat, not G.
GATHER_MEMBERS_PER_TILE = TILE
EXCHANGE_STATS = 2  # (m_j, s_j) up to the root; (M, 1/S or log S) back down
STATS_VECTOR_BYTES = TILE * 4  # one tile row's 32 float32 stats (the multicast payload per stat)
STATS_CHUNK_BYTES = STATS_VECTOR_BYTES // 2  # one 16-column face row (64 B): the NoC unit of the gather

# --- column family (second_last / outer) ---
# Stats tiles a streamed line keeps (one each): second_last the lane max L, the lane sum S, the row-0 max m, the
# finalize terms S * exp(L - m) and the normalizer; outer L (= its max M), S and the normalizer (no finalize).
COLUMN_STREAM_STATS_TILES = {"second_last": 5, "outer": 3}

# --- short-row split (R6: last_split_row as the occupancy successor of last_resident) ---
# A short row is split only when the split saves at least this many tiles of per-core row work: below it, the
# exchange's gather + combine + multicast rendezvous costs more than the tiles it removes. Measured break-evens
# (changelog R6), keyed by the split's layout and x's tile bytes: the one-row split's exchange (a REDUCE_COL combine
# over a G-member gather) costs about 10 float32 tiles and, a bfloat16 tile being cheaper to compute, 11 bfloat16
# ones; a ragged split's 3-core groups combine elementwise in one DEST window: 10 tiles in either dtype.
SPLIT_MIN_SAVED_TILES = {
    "one_row": {FP32_TILE_BYTES: 10, FP32_TILE_BYTES // 2: 11},
    "ragged": {FP32_TILE_BYTES: 10, FP32_TILE_BYTES // 2: 10},
}
# A ragged split never gives a core more than one row's worth of tiles, so a core's range holds at most the tail of
# one row and the head of the next.
RAGGED_MAX_PIECES = 2
# The root folds one gather tile per piece position of a row: at most as many as a one-row split of the full grid.
RAGGED_MAX_GATHER_TILES = 4

SEM_GATHER = 0  # members -> root: one increment per member (root included)
SEM_MCAST_BASE = 1  # ttnn.Mcast allocates its data-ready / consumer-ready semaphores from this id
MCAST_PREFIX = "mcast"

# mode → compute CT `mode_id` (compile-time mode selection). The kernel receives this whole table as CT args, so the
# ids have this one definition.
MODE_ID = {"softmax": 0, "safe_softmax": 1, "log_softmax": 2}
# regime → CT `regime_id` (one kernel source per role; the regime is compile-time). Passed whole, like MODE_ID: the
# dim_kind-last ids positionally, the column family's (R4) as named compile-time args `regime_<name>`.
REGIME_ID = {
    "last_resident": 0,
    "last_split_row": 1,
    "last_streaming": 2,
    "second_last_resident": 3,
    "second_last_streaming": 4,
    "outer_resident": 5,
    "outer_streaming": 6,
}
COLUMN_REGIMES = ("second_last_resident", "second_last_streaming", "outer_resident", "outer_streaming")

# CB indices (semantic names; the numeric slot is just the buffer index). Passed to the kernels as CT args.
CB_INPUT_TILES = 0  # x tiles of the current block / chunk (reader → compute)
CB_REDUCE_SCALER = 1  # constant reduce scaler tile (reader → compute)
CB_ROW_MAX = 2  # per-tile-row max, col-0 valid (compute → compute)
CB_EXP_TILES = 3  # exp(x - max) of the current block (compute → compute)
CB_ROW_NORM = 4  # per-tile-row 1/sum, log sum or exchange factor, col-0 valid (compute → compute)
CB_OUTPUT_TILES = 5  # output tiles, streamed (compute → writer)
CB_LANE_MAX = 6  # streamed: running lane-wise max L (compute → compute)
CB_LANE_SUM = 7  # lane-wise exp sums: resident / split, one tile per tile row; streamed, the running S relative to L
# (compute → compute)
CB_STATS_LOCAL = 8  # exchange: this core's (m_j, s_j), col-0 valid (compute → writer)
CB_GATHER_MAX = 9  # exchange: the group's m_j as rows (members' writers → root reader → root compute)
CB_GATHER_SUM = 10  # exchange: the group's s_j as rows (same)
CB_COMBINE_MAX = 11  # unallocated since Perf 2 (the one-DEST-window combine); keeps its exchange arg slot
CB_COMBINE_TERMS = 12  # unallocated since Perf 2 (the one-DEST-window combine); keeps its exchange arg slot
CB_STATS_GLOBAL_OUT = 13  # exchange: (M, normalizer), row-0 valid (root compute → root reader)
CB_GLOBAL_MAX = 14  # exchange: M, col-0 valid (reader → compute)
CB_GLOBAL_NORM = 15  # exchange: 1/S or log S, col-0 valid (reader → compute)
CB_STATS_LANDING = 16  # exchange: the multicast (M, normalizer) tiles (root reader → members' readers; scratch)
CB_STATS_STAGE = 17  # exchange: the writer's outgoing 64 B face-row chunks + the pad chunks (writer scratch)
CB_PAD_ZEROS = 18  # non_aligned output: one zeroed tile, the source of the writer's padding zero runs (writer scratch)
CB_INPUT_TAIL = 19  # ragged split: x tiles of the core's second piece (reader → compute)
CB_ROW_MAX_TAIL = 20  # ragged split: the second piece's max, col-0 valid (compute → compute)

NUM_CIRCULAR_BUFFERS = 64  # length of ComputeConfigDescriptor.unpack_to_dest_mode (one entry per CB index)


# ---------------------------------------------------------------------------
# Geometry and knob derivations
# ---------------------------------------------------------------------------


def _resident_tile_row_bytes(row_tiles, x_tile_bytes, x_depth=X_DEPTH, stats_tiles=STATS_TILES_PER_TILE_ROW):
    """L1 one tile row of a resident block holds: x_depth x pages and one float32 exp page per row tile, plus the
    tile row's stats tiles. The single definition behind RESIDENT_BLOCK_BYTES, the column family's block and
    last_resident's (block_tile_rows, x_depth)."""
    return row_tiles * (x_depth * x_tile_bytes + FP32_TILE_BYTES) + stats_tiles * FP32_TILE_BYTES


# The resident set of the longest short float32 tile row: block_tile_rows >= 1 always fits.
RESIDENT_BLOCK_BYTES = _resident_tile_row_bytes(LONG_ROW_TILES, FP32_TILE_BYTES)
# A ragged split core holds up to its tile count in each x CB (head and tail piece) plus its exps: capped so that set
# stays within the last_resident budget (and the long-row L1 bound).
RAGGED_MAX_CORE_TILES = RESIDENT_BLOCK_BYTES // (3 * FP32_TILE_BYTES)


def _last_dim_geometry(shape):
    """(total_tile_rows, row_tiles) for dim_kind last: per-image, ceil-based (rank 1 is one (1, W) tile row)."""
    h = shape[-2] if len(shape) > 1 else 1
    w = shape[-1]
    batch = math.prod(shape[:-2]) if len(shape) > 2 else 1
    total_tile_rows = batch * (-(-h // TILE))
    row_tiles = -(-w // TILE)
    return total_tile_rows, row_tiles


class TilePadding(NamedTuple):
    """An image's tile padding (x's last two dims H x W; rank 1 (W,) is one (1, W) row): ht x wt tiles, of which the
    last tile row holds h_last valid rows and the last tile column w_last valid columns (32: no padding)."""

    ht: int
    wt: int
    h_last: int
    w_last: int


def tile_padding(shape):
    h = shape[-2] if len(shape) > 1 else 1
    w = shape[-1]
    ht, wt = -(-h // TILE), -(-w // TILE)
    return TilePadding(ht=ht, wt=wt, h_last=h - (ht - 1) * TILE, w_last=w - (wt - 1) * TILE)


def _padding_args(shape):
    """The reader / writer's padding (aten_softmax_padding.hpp TilePadding): (named compile-time args pad_rows / pad_cols
    and the writer's zero-source CB id, common runtime args [ht, wt, h_last, w_last] in field order)."""
    p = tile_padding(shape)
    named = [("pad_rows", int(p.h_last < TILE)), ("pad_cols", int(p.w_last < TILE)), ("cb_pad_zeros", CB_PAD_ZEROS)]
    return named, list(p)


def _pad_cbs(shape, out_dtype, out_tile_bytes, core_ranges):
    """The writer's zero-source scratch tile, only when the output has tile padding (l1_ledger.md)."""
    p = tile_padding(shape)
    if p.h_last == TILE and p.w_last == TILE:
        return []
    return [_cb(CB_PAD_ZEROS, out_dtype, out_tile_bytes, 1, core_ranges)]


def _max_divisor_at_most(n, cap):
    """Largest d <= cap that divides n (the writer batch must divide the row so its pops tile the CB ring)."""
    for d in range(min(n, cap), 0, -1):
        if n % d == 0:
            return d
    return 1


def _tile_row_split(grid_size, total_tile_rows):
    """Contiguous tile-row ranges over the grid, cores walked row-wise.

    Returns (all_cores, [(core, start_tile_row, core_tile_rows), ...], core_tile_rows_max)."""
    (
        _num_cores,
        all_cores,
        core_group_1,
        core_group_2,
        rows_per_core_g1,
        rows_per_core_g2,
    ) = ttnn.split_work_to_cores(grid_size, total_tile_rows, row_wise=True)

    assignment = []
    start = 0
    for group, rows in ((core_group_1, rows_per_core_g1), (core_group_2, rows_per_core_g2)):
        if rows == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            assignment.append((core, start, rows))
            start += rows
    assert start == total_tile_rows, f"work split covers {start} of {total_tile_rows} tile rows"
    return all_cores, assignment, rows_per_core_g1


def _stream_emit_lanes(emit_slots, out_batch_tiles):
    """Emit-chain lane width: as many lanes of `emit_slots` DEST slots as fit fp32 half-sync DEST (capped by
    CHAIN_LANES), and a divisor of the writer batch so a pushed lane group never straddles the output ring."""
    lanes_fit = max(1, min(CHAIN_LANES, FP32_HALF_SYNC_DEST_TILES // emit_slots))
    return math.gcd(lanes_fit, out_batch_tiles)


class LastResidentBlocking(NamedTuple):
    """Every last_resident work-split and block knob, derived once (the builder and the tests read this)."""

    total_tile_rows: int
    row_tiles: int  # tensor row stride, in tiles
    all_cores: object  # ttnn.CoreRangeSet
    assignment: list  # [(core, start_tile_row, core_tile_rows), ...]
    core_tile_rows_max: int
    block_row_tiles: int  # row_tile extent (the whole row: no combine in this regime)
    block_tile_rows: int  # tile_row extent (coarsest that fits L1 at x_depth, leaving x_depth blocks to overlap)
    x_depth: int  # cb_input_tiles depth, in blocks (R7: X_DEPTH_PREFETCH where a core has blocks to prefetch)
    read_batch_tiles: int  # reader push quantum within a tile row (R7: the max folds each batch as it lands)
    read_nocs: int  # NoCs the read stream alternates over (R7: 2 for several blocks per core, without padding)
    out_batch_tiles: int  # writer batch; divides block_row_tiles
    exp_block_lanes: int
    emit_lanes: int  # input tiles per emit_rows DEST window
    out_depth: int  # cb_output_tiles depth, in writer batches (Perf 2: one whole block on multi-block cores)


def _last_resident_fixed_bytes(out_tile_bytes, out_batch_tiles, out_depth=OUT_DEPTH):
    """The L1 a last_resident core holds independently of its block: the scaler, the output ring and the writer's
    zero-source tile (non_aligned; counted always, so the block never depends on the alignment)."""
    return ttnn.tile_size(SCALER_DTYPE) + (out_depth * out_batch_tiles + 1) * out_tile_bytes


def whole_block_ring(blocking):
    """Whether a multi-block last_resident core's output ring holds one whole block (Perf 2)."""
    return blocking.out_depth * blocking.out_batch_tiles >= blocking.block_tile_rows * blocking.row_tiles


def last_resident_blocking(shape, x_tile_bytes, grid_size, mode="softmax", *, block_tile_rows=None, x_depth=None):
    """Work split and block knobs of regime last_resident (op_design.md → Blocking Model → Axes / Mechanism caps).

    `x_tile_bytes` (4096 float32, 2048 bfloat16) sizes the x part of the resident set, so a bfloat16 x fits more tile
    rows per block; `mode` sets the emit pass's lane width. R7: the block and the input depth are co-tuned against the
    real per-core L1 budget (get_max_worker_l1_unreserved_size): a core with several tile rows double-buffers its
    input (X_DEPTH_PREFETCH) where two blocks fit, and its block is the coarsest that fits at that depth but leaves
    x_depth blocks, so the prefetch always has a block to overlap. `block_tile_rows` / `x_depth` override the derived
    values (tests and sweeps); each is checked against the same budget."""
    total_tile_rows, row_tiles = _last_dim_geometry(shape)
    assert row_tiles <= LONG_ROW_TILES, "last_resident needs a short row (validate() routes long rows elsewhere)"

    # --- Work distribution: tile_row across cores ---
    all_cores, assignment, core_tile_rows_max = _tile_row_split(grid_size, total_tile_rows)

    # row_tile: the whole row is resident (no combine needed in this regime).
    block_row_tiles = row_tiles
    # Writer batch: divides the row so every pop pair tiles the OUT_DEPTH-batch ring exactly.
    out_batch_tiles = _max_divisor_at_most(block_row_tiles, OUT_BATCH_MAX)
    # (block_tile_rows, x_depth): what fits the L1 left after the fixed CBs.
    budget = ttnn.get_max_worker_l1_unreserved_size() - _last_resident_fixed_bytes(x_tile_bytes, out_batch_tiles)

    def rows_fit(depth):
        return budget // _resident_tile_row_bytes(block_row_tiles, x_tile_bytes, depth, LAST_RESIDENT_STATS_TILES)

    if x_depth is None:
        x_depth = X_DEPTH_PREFETCH if core_tile_rows_max >= 2 and rows_fit(X_DEPTH_PREFETCH) >= 1 else 1
    fit = rows_fit(x_depth)
    if block_tile_rows is None:
        # coarsest that fits, but at least x_depth blocks per core (a prefetch needs a next block)
        block_tile_rows = max(1, min(fit, -(-core_tile_rows_max // x_depth)))
    assert 1 <= x_depth and 1 <= block_tile_rows <= fit, (x_depth, block_tile_rows, fit)
    # Perf 2 (perf_experiments/multiblock_dm_order): a core with several blocks gets an output ring of one whole block,
    # where that fits next to the (x_depth, block) already derived — never at their expense. With the OUT_DEPTH-batch
    # ring the write-starved cores' block-0 emit stalls on its slow writes and their writer then idles through block
    # 1's exp; with the whole block in L1, block 1's exp overlaps the drain: (7040,2048) f32 softmax 317.6 -> 305.4,
    # log f32 322.3 -> 306.2 us (medians of 3), and the pair2 exp core no longer slows it (exp_core_sfpi). A ring
    # smaller than a block measured worse than either (half a block: 354.9 us), so there is no partial fallback.
    out_depth = OUT_DEPTH
    if core_tile_rows_max > block_tile_rows:
        whole = block_tile_rows * block_row_tiles // out_batch_tiles
        room = ttnn.get_max_worker_l1_unreserved_size() - _last_resident_fixed_bytes(
            x_tile_bytes, out_batch_tiles, whole
        )
        block_bytes = _resident_tile_row_bytes(block_row_tiles, x_tile_bytes, x_depth, LAST_RESIDENT_STATS_TILES)
        if whole > out_depth and room >= block_tile_rows * block_bytes:
            out_depth = whole
    # Lanes: DEST tiles per window less the broadcast stats each window holds. The exp pass packs cb_exp_tiles (one
    # whole block, reserved upfront) and the emit pushes cb_output_tiles per tile, so neither constrains the lanes.
    return LastResidentBlocking(
        total_tile_rows=total_tile_rows,
        row_tiles=row_tiles,
        all_cores=all_cores,
        assignment=assignment,
        core_tile_rows_max=core_tile_rows_max,
        block_row_tiles=block_row_tiles,
        block_tile_rows=block_tile_rows,
        x_depth=x_depth,
        read_batch_tiles=read_batch_tiles_for(x_tile_bytes, block_row_tiles),
        # several blocks per core: the end is the last core's first block + its whole chain
        read_nocs=read_nocs(shape, core_tile_rows_max > block_tile_rows),
        out_batch_tiles=out_batch_tiles,
        exp_block_lanes=EXP_BLOCK_LANES,
        emit_lanes=_emit_block_lanes(mode),
        out_depth=out_depth,
    )


# ---------------------------------------------------------------------------
# Long rows: last_split_row / last_streaming
# ---------------------------------------------------------------------------


def long_row_group_size(total_tile_rows, row_tiles, num_cores):
    """G: cores per tile row of a one-row split. The tile rows alone cannot fill the grid, so each is split over the
    cores they leave: G = max(1, min(row_tiles, num_cores // total_tile_rows)) (op_design.md → Regimes)."""
    return max(1, min(row_tiles, num_cores // total_tile_rows))


class SplitPlan(NamedTuple):
    """A last_split_row group geometry: groups of `group_size` consecutive cores, each owning `rows_per_group` tile
    rows (the last group may own fewer). rows_per_group == 1 is R2's one-row split (a row's segments are the group's
    members); > 1 is R6's ragged split (the group's rows, flattened, are balanced over its cores, so a core may hold
    the tail of one row and the head of the next)."""

    rows_per_group: int
    group_size: int
    core_tiles_max: int  # the per-core work bound, tiles


def _ragged_group_pieces(rows, row_tiles, g):
    """A ragged group's rows (rows x row_tiles tiles, flattened row-major) balanced over its g cores: the first
    (rows * row_tiles) % g cores take one extra tile, never the root (core g - 1). Returns, per core, its pieces as
    [k, seg_start, seg_tiles, position among row k's pieces], and the piece count of each row."""
    base, extra = divmod(rows * row_tiles, g)
    row_counts = [0] * rows
    core_pieces = []
    a = 0
    for j in range(g):
        b = a + base + (j < extra)
        pieces = []
        for k in range(a // row_tiles, (b - 1) // row_tiles + 1) if b > a else ():
            lo, hi = max(a, k * row_tiles), min(b, (k + 1) * row_tiles)
            pieces.append([k, lo - k * row_tiles, hi - lo, row_counts[k]])
            row_counts[k] += 1
        core_pieces.append(pieces)
        a = b
    return core_pieces, row_counts


def split_plan(total_tile_rows, row_tiles, num_cores, rows_per_group):
    """The last_split_row geometry with `rows_per_group` tile rows per group, or None when it is not legal or does not
    lower the per-core bound below a whole row.
    - rows_per_group == 1 (R2's one-row split): G = min(row_tiles, num_cores // total_tile_rows) >= 2 cores per row.
    - rows_per_group == K > 1 (R6's ragged segment balance, for when an integer G cannot lower the bound): ceil(R / K)
      groups of G = num_cores // groups cores, each group's K rows balanced over its cores (_ragged_group_pieces). Legal
      when every core gets a tile and at most one row's worth (so at most RAGGED_MAX_PIECES pieces), a row has at most
      RAGGED_MAX_GATHER_TILES pieces (the root folds one gather tile per piece position) and the core's resident set
      (two x CBs + exps) fits RAGGED_MAX_CORE_TILES; K <= GATHER_MEMBERS_PER_TILE (one gather row per tile row)."""
    if rows_per_group == 1:
        group_size = long_row_group_size(total_tile_rows, row_tiles, num_cores)
        return SplitPlan(1, group_size, -(-row_tiles // group_size)) if group_size > 1 else None
    if not 2 <= rows_per_group <= min(total_tile_rows, GATHER_MEMBERS_PER_TILE):
        return None
    groups = -(-total_tile_rows // rows_per_group)
    group_size = num_cores // groups
    last_rows = total_tile_rows - (groups - 1) * rows_per_group
    if group_size <= rows_per_group or last_rows * row_tiles < group_size:
        return None
    core_pieces, row_counts = _ragged_group_pieces(rows_per_group, row_tiles, group_size)
    tiles = max(sum(pc[2] for pc in cp) for cp in core_pieces)
    if tiles >= row_tiles or tiles > RAGGED_MAX_CORE_TILES or max(row_counts) > RAGGED_MAX_GATHER_TILES:
        return None
    return SplitPlan(rows_per_group, group_size, tiles)


def short_row_split_plan(total_tile_rows, row_tiles, num_cores, x_tile_bytes):
    """R6: the split of a short row on an under-filled grid, or None to stay last_resident. The plan with the FEWEST
    rows per group that lowers the per-core bound: a group's emit waits for its slowest member, and the members' DRAM
    reads land up to ~15 us apart, so the smallest groups keep the cores (and their output writes) staggered like
    last_resident's — measured on (1,16,128,1024): 2 rows / 3 cores 69.4 us < 16 / 27 70.3 < 32 / 55 74.6 (resident
    76.9), though the larger groups hold fewer tiles per core. Taken when it saves at least SPLIT_MIN_SAVED_TILES tiles
    of per-core work over last_resident (what the exchange rendezvous costs; measured, changelog R6)."""
    resident_tiles = -(-total_tile_rows // num_cores) * row_tiles
    for rows_per_group in range(1, min(total_tile_rows, GATHER_MEMBERS_PER_TILE) + 1):
        plan = split_plan(total_tile_rows, row_tiles, num_cores, rows_per_group)
        if plan is not None:
            layout = "one_row" if rows_per_group == 1 else "ragged"
            min_saved = SPLIT_MIN_SAVED_TILES[layout][x_tile_bytes]
            return plan if resident_tiles - plan.core_tiles_max >= min_saved else None
    return None


def last_dim_regime(shape, num_cores, x_tile_bytes=None):
    """dim_kind last. Short rows: last_resident, or last_split_row on an under-filled grid where the split wins (R6;
    the break-even depends on x's tile bytes, required for a short row). Long rows: last_split_row when a G-core
    group's segments fit residency (<= LONG_ROW_TILES tiles), else last_streaming (R2)."""
    total_tile_rows, row_tiles = _last_dim_geometry(shape)
    if row_tiles <= LONG_ROW_TILES:
        split = short_row_split_plan(total_tile_rows, row_tiles, num_cores, x_tile_bytes)
        return "last_split_row" if split is not None else "last_resident"
    group_size = long_row_group_size(total_tile_rows, row_tiles, num_cores)
    return "last_split_row" if -(-row_tiles // group_size) <= LONG_ROW_TILES else "last_streaming"


class SplitPiece(NamedTuple):
    """One exchanged row piece of a split core: a contiguous segment of one tile row and where its (m_j, s_j) go."""

    tile_row: int
    seg_start: int  # first row tile of the segment
    seg_tiles: int
    gather_tile: int  # the root's gather tile its stats land in ...
    gather_row: int  # ... and the row (one-row split: member j at (j // 32, j % 32); ragged: (position, row k))
    pad_tiles: int  # ragged: the row's last piece also pads gather tiles gather_tile + 1 .. + pad_tiles at gather_row
    landing_row: int  # the row of the multicast (M, normalizer) tiles that holds its tile row's stats


class LongRowCore(NamedTuple):
    core: object  # ttnn.CoreCoord (logical)
    start_tile_row: int
    core_tile_rows: int
    seg_start: int  # first row tile of this core's segment
    seg_tiles: int  # segment length, tiles
    member_index: int  # index within the group (gather row); the root is member G - 1
    root: object  # ttnn.CoreCoord (logical) of the group root
    pieces: tuple = ()  # exchange (G > 1): the core's SplitPieces, piece 0 = (start_tile_row, seg_start, seg_tiles)
    gather_count: int = 0  # exchange, root: the gather increments it waits for (one per piece of its group)


class LastLongBlocking(NamedTuple):
    """Every last_split_row / last_streaming work-split and block knob, derived once (the builder and the tests read
    this)."""

    regime: str  # "last_split_row" | "last_streaming"
    total_tile_rows: int
    row_tiles: int  # tensor row stride, in tiles
    group_size: int  # G cores per group (1: no exchange)
    rows_per_group: int  # tile rows a group owns: 1 (one-row split) or > 1 (ragged split, R6)
    all_cores: object  # ttnn.CoreRangeSet
    assignment: list  # [LongRowCore, ...]
    seg_tiles_max: int  # the longest segment (piece) any core holds
    core_tiles_max: int  # the most tiles any core holds (the sum of its pieces)
    max_pieces: int  # the most pieces any core holds (1, or 2 in a ragged split)
    tail_tiles_max: int  # the longest second piece (cb_input_tail's capacity; 0 without one)
    chunk_tiles: int  # row_tile extent per compute pass: the whole segment (resident) or one stream chunk
    x_depth_chunks: int  # cb_input_tiles depth, in chunks
    read_batch_tiles: int  # resident segment: reader push quantum (R7: the max folds each batch as it lands)
    read_nocs: int  # NoCs the resident read stream alternates over (R7: 2 for a one-row split, without padding)
    gather_tiles: int  # gather / combine tiles per stat at the root: ceil(G / 32), or a ragged row's most pieces
    out_batch_tiles: int
    exp_block_lanes: int
    emit_lanes: int  # split: input tiles per emit_rows DEST window; streamed: the emit chain's DEST lanes


def _group_cores(grid_size, count):
    """The first `count` cores in row-major grid order (the ttnn.Mcast receiver order): group t is [t*G, (t+1)*G)."""
    cores = [ttnn.CoreCoord(k % grid_size.x, k // grid_size.x) for k in range(count)]
    return cores, ttnn.CoreRangeSet([]).merge(ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))


def _one_row_split_assignment(grid_size, total_tile_rows, row_tiles, g):
    """R2's split: group t = G consecutive cores owns tile row t. Segments are balanced: the first row_tiles % G
    members take one extra tile; the root (member G - 1) never does. Member j's stats are gather row j % 32 of gather
    tile j // 32; the combined stats are row 0 of the multicast tiles."""
    cores, all_cores = _group_cores(grid_size, total_tile_rows * g)
    base, extra = divmod(row_tiles, g)
    assignment = []
    for t in range(total_tile_rows):
        root = cores[t * g + g - 1]
        for j in range(g):
            seg_start = j * base + min(j, extra)
            seg = base + (j < extra)
            piece = SplitPiece(t, seg_start, seg, j // GATHER_MEMBERS_PER_TILE, j % GATHER_MEMBERS_PER_TILE, 0, 0)
            assignment.append(LongRowCore(cores[t * g + j], t, 1, seg_start, seg, j, root, (piece,), g))
    return all_cores, assignment, -(-g // GATHER_MEMBERS_PER_TILE)


def _ragged_split_assignment(grid_size, total_tile_rows, row_tiles, rows_per_group, g):
    """R6's ragged split: group t = G consecutive cores owns tile rows [t*K, (t+1)*K), balanced over its cores by
    _ragged_group_pieces, so a core's range may end one row and start the next. A piece at position p among its row's
    pieces sends its stats to gather tile p, row k (the row's index in the group); the row's last piece pads the
    gather tiles after it at row k; the combined stats come back as row k of the multicast tiles."""
    groups = -(-total_tile_rows // rows_per_group)
    cores, all_cores = _group_cores(grid_size, groups * g)
    plans = []
    for t in range(groups):
        rows = min(rows_per_group, total_tile_rows - t * rows_per_group)
        core_pieces, row_counts = _ragged_group_pieces(rows, row_tiles, g)
        assert all(1 <= len(cp) <= RAGGED_MAX_PIECES for cp in core_pieces), core_pieces
        plans.append((core_pieces, row_counts))
    gather_tiles = max(max(row_counts) for _, row_counts in plans)
    assignment = []
    for t, (core_pieces, row_counts) in enumerate(plans):
        r0 = t * rows_per_group
        root = cores[t * g + g - 1]
        gather_count = sum(len(cp) for cp in core_pieces)
        for j, pieces in enumerate(core_pieces):
            split_pieces = tuple(
                SplitPiece(r0 + k, seg_start, seg, pos, k, gather_tiles - 1 - pos if pos == row_counts[k] - 1 else 0, k)
                for k, seg_start, seg, pos in pieces
            )
            first = split_pieces[0]
            assignment.append(
                LongRowCore(
                    cores[t * g + j],
                    first.tile_row,
                    1,
                    first.seg_start,
                    first.seg_tiles,
                    j,
                    root,
                    split_pieces,
                    gather_count,
                )
            )
    return all_cores, assignment, gather_tiles


def last_long_blocking(
    shape,
    x_tile_bytes,
    grid_size,
    mode="softmax",
    *,
    regime=None,
    group_size=None,
    chunk_tiles=None,
    rows_per_group=None,
):
    """Work split and block knobs of last_split_row / last_streaming: long rows (R2) and, on an under-filled grid, the
    short-row split (R6). `regime`, `group_size`, `chunk_tiles` and `rows_per_group` override the derived values
    (tests pin a regime or a geometry with them); every override is checked against the same bounds."""
    total_tile_rows, row_tiles = _last_dim_geometry(shape)
    num_cores = grid_size.x * grid_size.y

    # --- Group geometry: G cores per group, K tile rows per group ---
    plan = None
    if row_tiles <= LONG_ROW_TILES and group_size is None and rows_per_group is None:
        plan = short_row_split_plan(total_tile_rows, row_tiles, num_cores, x_tile_bytes)
    if plan is not None:
        g, k_rows = plan.group_size, plan.rows_per_group
    else:
        g = group_size if group_size is not None else long_row_group_size(total_tile_rows, row_tiles, num_cores)
        k_rows = rows_per_group if rows_per_group is not None else 1
    assert 1 <= g <= num_cores, f"group size {g} outside [1, {num_cores}]"
    ragged = k_rows > 1
    if ragged:
        assert k_rows <= GATHER_MEMBERS_PER_TILE and g > k_rows, (k_rows, g)
        assert -(-total_tile_rows // k_rows) * g <= num_cores, "the ragged groups do not fit the grid"
    else:
        assert g <= row_tiles, f"group size {g} outside [1, {row_tiles}]"
        assert g == 1 or total_tile_rows * g <= num_cores, "an exchanging one-row group owns exactly one tile row"

    if g == 1:
        # One core per tile row (or several rows per core): the last_resident split, whole rows streamed.
        all_cores, split, _ = _tile_row_split(grid_size, total_tile_rows)
        assignment = [LongRowCore(core, start, rows, 0, row_tiles, 0, core) for core, start, rows in split]
        gather_tiles = 0
    elif ragged:
        all_cores, assignment, gather_tiles = _ragged_split_assignment(grid_size, total_tile_rows, row_tiles, k_rows, g)
    else:
        all_cores, assignment, gather_tiles = _one_row_split_assignment(grid_size, total_tile_rows, row_tiles, g)
    pieces = [c.pieces or ((c.start_tile_row, c.seg_start, c.seg_tiles),) for c in assignment]
    seg_tiles_max = max(pc[2] for ps in pieces for pc in ps)
    core_tiles_max = max(
        sum(pc[2] for pc in ps) * (1 if c.pieces else c.core_tile_rows) for c, ps in zip(assignment, pieces)
    )
    max_pieces = max(len(ps) for ps in pieces)
    tail_tiles_max = max((ps[1][2] for ps in pieces if len(ps) > 1), default=0)

    natural = "last_split_row" if seg_tiles_max <= LONG_ROW_TILES else "last_streaming"
    regime = regime or natural
    assert regime in ("last_split_row", "last_streaming"), regime
    assert regime == "last_streaming" or seg_tiles_max <= LONG_ROW_TILES, "a resident segment must fit"
    assert regime == "last_split_row" or not ragged, "a ragged split is resident"
    assert regime == "last_streaming" or g > 1, "last_split_row exchanges: G > 1"

    streamed = regime == "last_streaming"
    if streamed:
        # Coarsest chunk within the stream window's L1 cap; STREAM_CHUNK_TILES (or the override) trades pipeline
        # fill against the per-chunk state reload.
        cap = STREAM_BLOCK_BYTES // (STREAM_X_DEPTH * x_tile_bytes)
        chunk = min(seg_tiles_max, chunk_tiles if chunk_tiles is not None else STREAM_CHUNK_TILES, cap)
        x_depth_chunks = STREAM_X_DEPTH
    else:
        assert chunk_tiles is None, "a resident segment is one block"
        chunk = seg_tiles_max
        x_depth_chunks = 1
    assert chunk >= 1

    # Writer batch. G == 1 cores run whole rows back to back, so the batch divides the row (pops tile the ring);
    # G > 1 cores own one segment per piece: the writer caps each batch at the ring end, so ragged runs never straddle
    # the ring (the emit pushes one tile at a time, so any batching of the consumer is legal).
    out_batch_tiles = _max_divisor_at_most(row_tiles, OUT_BATCH_MAX) if g == 1 else min(OUT_BATCH_MAX, seg_tiles_max)
    if streamed:
        # The streamed emit chain pushes per lane group; a non-last chunk's last lane group must be whole (the ring
        # stays lane-aligned across chunks).
        emit_lanes = math.gcd(_stream_emit_lanes(STREAM_EMIT_CHAIN_SLOTS, out_batch_tiles), chunk)
    else:
        emit_lanes = _emit_block_lanes(mode)
    return LastLongBlocking(
        regime=regime,
        total_tile_rows=total_tile_rows,
        row_tiles=row_tiles,
        group_size=g,
        rows_per_group=k_rows,
        all_cores=all_cores,
        assignment=assignment,
        seg_tiles_max=seg_tiles_max,
        core_tiles_max=core_tiles_max,
        max_pieces=max_pieces,
        tail_tiles_max=tail_tiles_max,
        chunk_tiles=chunk,
        x_depth_chunks=x_depth_chunks,
        read_batch_tiles=read_batch_tiles_for(x_tile_bytes, chunk),
        # a one-row split's group waits for its slowest member (G cores per row); a ragged split's small groups do not
        read_nocs=read_nocs(shape, not streamed and g > 1 and k_rows == 1),
        gather_tiles=gather_tiles,
        out_batch_tiles=out_batch_tiles,
        exp_block_lanes=EXP_BLOCK_LANES,
        emit_lanes=emit_lanes,
    )


# ---------------------------------------------------------------------------
# Column family: second_last_* / outer_*
# ---------------------------------------------------------------------------


class ColumnGeometry(NamedTuple):
    """Where the lines of a dim_kind second_last / outer x sit in its tile pages (per-image, ceil-based).

    Line u (u in [0, total_lines)) is line `u % lines_per_batch` of batch `u // lines_per_batch`; its element t is page
    (u // lines_per_batch) * batch_page_stride + u % lines_per_batch + t * elem_page_stride."""

    kind: str  # "second_last" | "outer"
    total_lines: int
    line_tiles: int  # tiles along a row: Ht (second_last) or n (outer)
    lines_per_batch: int  # Wt (second_last: tile columns of an image) or inner_tiles (outer)
    elem_page_stride: int  # page distance between consecutive tiles of a line (= lines_per_batch)
    batch_page_stride: int  # pages per batch: line_tiles * elem_page_stride


def column_geometry(shape, dim):
    """Tile index space of dim_kind second_last ([col_batch, col_tile, tile_col]) or outer ([pre, n, inner_tile])
    (op_design.md → Blocking Model)."""
    rank = len(shape)
    d = dim % rank
    assert rank >= 2 and d <= rank - 2, "the column family needs dim below the last"
    ht = -(-shape[-2] // TILE)
    wt = -(-shape[-1] // TILE)
    if d == rank - 2:
        kind, batches, line_tiles, lines_per_batch = "second_last", math.prod(shape[:-2]), ht, wt
    else:
        kind, batches, line_tiles = "outer", math.prod(shape[:d]), shape[d]
        lines_per_batch = math.prod(shape[d + 1 : -2]) * ht * wt
    return ColumnGeometry(
        kind=kind,
        total_lines=batches * lines_per_batch,
        line_tiles=line_tiles,
        lines_per_batch=lines_per_batch,
        elem_page_stride=lines_per_batch,
        batch_page_stride=line_tiles * lines_per_batch,
    )


def column_regime(shape, dim):
    """`<kind>_resident` when a line fits residency (<= LONG_ROW_TILES tiles), else `<kind>_streaming`."""
    g = column_geometry(shape, dim)
    return f"{g.kind}_resident" if g.line_tiles <= LONG_ROW_TILES else f"{g.kind}_streaming"


def _column_line_bytes(kind, streamed, chunk, x_tile_bytes):
    """L1 one line of a column block holds. Resident: the last_resident tile-row set over `chunk` (= the whole line)
    tiles (x, exp, and the max / lane sum / normalizer). Streamed: STREAM_X_DEPTH chunks of x plus the stats tiles."""
    if not streamed:
        return _resident_tile_row_bytes(chunk, x_tile_bytes)
    return STREAM_X_DEPTH * chunk * x_tile_bytes + COLUMN_STREAM_STATS_TILES[kind] * FP32_TILE_BYTES


class ColumnBlocking(NamedTuple):
    """Every column-family work-split and block knob, derived once (the builder and the tests read this)."""

    regime: str
    geometry: ColumnGeometry
    all_cores: object  # ttnn.CoreRangeSet
    assignment: list  # [(core, start_line, core_lines), ...]
    core_lines_max: int
    block_lines: int  # lines per block: block_tile_cols (second_last) / block_inner_tiles (outer)
    chunk_tiles: int  # elements per compute pass: the whole line (resident) or one stream chunk
    x_pages: int  # cb_input_tiles capacity
    out_batch_tiles: int  # writer batch; divides every per-line output run (chunk_tiles and the line's tail chunk)
    exp_block_lanes: int
    emit_lanes: int  # resident: input tiles per emit_lines DEST window; streamed: the emit chain's DEST lanes


def column_blocking(
    shape, dim, x_tile_bytes, grid_size, mode="softmax", *, regime=None, chunk_tiles=None, block_lines=None
):
    """Work split and block knobs of the column regimes (op_design.md → Blocking Model, `col_batch` / `tile_col` /
    `pre` / `inner_tile` rows). Lines are independent, so they are spread over the full grid in contiguous ranges
    (`split_work_to_cores(row_wise=True)`, the tile-row split); a block is the coarsest number of consecutive lines
    that fits the regime's L1 budget, up to the core's assignment (blocks may cross a batch: every line addresses its
    own pages). `regime` / `chunk_tiles` / `block_lines` override the derived values (tests); each is checked."""
    g = column_geometry(shape, dim)
    natural = column_regime(shape, dim)
    regime = regime or natural
    assert regime in (f"{g.kind}_resident", f"{g.kind}_streaming"), regime
    streamed = regime.endswith("_streaming")
    assert streamed or g.line_tiles <= LONG_ROW_TILES, "a resident line must fit (row_length short)"

    all_cores, assignment, core_lines_max = _tile_row_split(grid_size, g.total_lines)
    if streamed:
        cap = STREAM_BLOCK_BYTES // (STREAM_X_DEPTH * x_tile_bytes)
        chunk = min(g.line_tiles, chunk_tiles if chunk_tiles is not None else STREAM_CHUNK_TILES, cap)
        budget, x_depth = STREAM_BLOCK_BYTES, STREAM_X_DEPTH
    else:
        assert chunk_tiles is None, "a resident line is one block"
        chunk = g.line_tiles
        budget, x_depth = RESIDENT_BLOCK_BYTES, X_DEPTH
    assert chunk >= 1
    fit = max(1, min(core_lines_max, budget // _column_line_bytes(g.kind, streamed, chunk, x_tile_bytes)))
    if block_lines is None:
        block_lines = fit
    assert 1 <= block_lines <= fit, f"block_lines {block_lines} outside [1, {fit}]"

    # Writer batch: the emit pushes each line's run of `chunk` (and a line's tail chunk) tiles in line order, so the
    # batch divides both — every pop pair then tiles the OUT_DEPTH-batch ring exactly.
    out_batch_tiles = _max_divisor_at_most(math.gcd(chunk, g.line_tiles), OUT_BATCH_MAX)
    if streamed:
        emit_lanes = _stream_emit_lanes(STREAM_EMIT_CHAIN_SLOTS, out_batch_tiles)
    else:
        emit_lanes = _emit_block_lanes(mode)
    return ColumnBlocking(
        regime=regime,
        geometry=g,
        all_cores=all_cores,
        assignment=assignment,
        core_lines_max=core_lines_max,
        block_lines=block_lines,
        chunk_tiles=chunk,
        x_pages=x_depth * chunk * block_lines,
        out_batch_tiles=out_batch_tiles,
        exp_block_lanes=EXP_BLOCK_LANES,
        emit_lanes=emit_lanes,
    )


def column_l1_bound(x_tile_bytes, out_tile_bytes):
    """Closed-form per-core L1 bound of the column regimes, for ANY line length: a resident block is at most
    RESIDENT_BLOCK_BYTES (one line of <= LONG_ROW_TILES tiles always fits), a streamed one at most STREAM_BLOCK_BYTES of
    x window + stats (or one line, whose x window is capped at STREAM_BLOCK_BYTES), plus the scaler and output ring."""
    fixed = ttnn.tile_size(SCALER_DTYPE) + (OUT_DEPTH * OUT_BATCH_MAX + 1) * out_tile_bytes  # + the pad zero source
    streamed = STREAM_BLOCK_BYTES + max(COLUMN_STREAM_STATS_TILES.values()) * FP32_TILE_BYTES
    return fixed + max(RESIDENT_BLOCK_BYTES, streamed)


def _cb(index, dtype, page_size, num_pages, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def last_long_cbs(blocking, x_dtype, x_tile_bytes, out_dtype, out_tile_bytes):
    """The long-row regimes' CBs (l1_ledger.md) and the float32 ones compute reads (UnpackToDestFp32). Every CB is
    placed on every core of the program, so a CB sits at the same L1 address on each of them: members write the
    root's gather tiles at their own get_write_ptr(), and the multicast lands at the sender's address."""
    all_cores = blocking.all_cores
    streamed = blocking.regime == "last_streaming"
    gather_tiles = blocking.gather_tiles
    pieces = blocking.max_pieces
    x_window = blocking.x_depth_chunks * blocking.chunk_tiles
    # Streamed: one tile for the lane-sum finalize. Resident: every piece's exps, held until its emit.
    exp_pages = 1 if streamed else blocking.core_tiles_max
    cbs = [
        _cb(CB_INPUT_TILES, x_dtype, x_tile_bytes, x_window, all_cores),
        _cb(CB_REDUCE_SCALER, SCALER_DTYPE, ttnn.tile_size(SCALER_DTYPE), 1, all_cores),
        _cb(CB_ROW_MAX, ttnn.float32, FP32_TILE_BYTES, 1, all_cores),
        _cb(CB_EXP_TILES, ttnn.float32, FP32_TILE_BYTES, exp_pages, all_cores),
        _cb(CB_ROW_NORM, ttnn.float32, FP32_TILE_BYTES, 1, all_cores),
        _cb(CB_OUTPUT_TILES, out_dtype, out_tile_bytes, OUT_DEPTH * blocking.out_batch_tiles, all_cores),
        _cb(CB_LANE_SUM, ttnn.float32, FP32_TILE_BYTES, 1, all_cores),
        # streamed: the running lane max L; resident (R7): a piece's lane max, folded as its x lands
        _cb(CB_LANE_MAX, ttnn.float32, FP32_TILE_BYTES, 1, all_cores),
    ]
    fp32_cbs = [CB_ROW_MAX, CB_EXP_TILES, CB_ROW_NORM, CB_LANE_SUM, CB_LANE_MAX]
    if blocking.group_size > 1:
        cbs += [
            _cb(CB_STATS_LOCAL, ttnn.float32, FP32_TILE_BYTES, EXCHANGE_STATS, all_cores),
            _cb(CB_GATHER_MAX, ttnn.float32, FP32_TILE_BYTES, gather_tiles, all_cores),
            _cb(CB_GATHER_SUM, ttnn.float32, FP32_TILE_BYTES, gather_tiles, all_cores),
            _cb(CB_STATS_GLOBAL_OUT, ttnn.float32, FP32_TILE_BYTES, EXCHANGE_STATS, all_cores),
            _cb(CB_GLOBAL_MAX, ttnn.float32, FP32_TILE_BYTES, pieces, all_cores),
            _cb(CB_GLOBAL_NORM, ttnn.float32, FP32_TILE_BYTES, pieces, all_cores),
            _cb(CB_STATS_LANDING, ttnn.float32, EXCHANGE_STATS * FP32_TILE_BYTES, 1, all_cores),
            _cb(CB_STATS_STAGE, ttnn.float32, _stats_stage_bytes(pieces), 1, all_cores),
        ]
        fp32_cbs += [CB_GATHER_MAX, CB_GATHER_SUM, CB_GLOBAL_MAX, CB_GLOBAL_NORM]
    if pieces > 1:
        # The second piece's x and max sit in their own CBs: the first piece's stay resident (log_softmax x, the
        # softmax max) while the second's stats run, and the block operations read from the front of a CB.
        cbs += [
            _cb(CB_INPUT_TAIL, x_dtype, x_tile_bytes, blocking.tail_tiles_max, all_cores),
            _cb(CB_ROW_MAX_TAIL, ttnn.float32, FP32_TILE_BYTES, 1, all_cores),
        ]
        fp32_cbs += [CB_ROW_MAX_TAIL]
    return cbs, fp32_cbs


def column_cbs(blocking, x_dtype, x_tile_bytes, out_dtype, out_tile_bytes):
    """The column regimes' CBs (l1_ledger.md) and the float32 ones compute reads (UnpackToDestFp32). Every stats CB
    holds one tile per line of a block."""
    all_cores = blocking.all_cores
    lines = blocking.block_lines
    streamed = blocking.regime.endswith("_streaming")
    second_last = blocking.geometry.kind == "second_last"
    cbs = [
        _cb(CB_INPUT_TILES, x_dtype, x_tile_bytes, blocking.x_pages, all_cores),
        _cb(CB_REDUCE_SCALER, SCALER_DTYPE, ttnn.tile_size(SCALER_DTYPE), 1, all_cores),
        _cb(CB_ROW_NORM, ttnn.float32, FP32_TILE_BYTES, lines, all_cores),
        _cb(CB_OUTPUT_TILES, out_dtype, out_tile_bytes, OUT_DEPTH * blocking.out_batch_tiles, all_cores),
        _cb(CB_LANE_SUM, ttnn.float32, FP32_TILE_BYTES, lines, all_cores),
    ]
    fp32_cbs = [CB_ROW_NORM, CB_LANE_SUM]
    if not streamed:
        # As last_resident: the line max, and the block's exp tiles (the emit re-reads them).
        cbs += [
            _cb(CB_ROW_MAX, ttnn.float32, FP32_TILE_BYTES, lines, all_cores),
            _cb(CB_EXP_TILES, ttnn.float32, FP32_TILE_BYTES, lines * blocking.chunk_tiles, all_cores),
        ]
        fp32_cbs += [CB_ROW_MAX, CB_EXP_TILES]
    else:
        # The running lane max L (outer: the line max itself); second_last also its row-0 max and finalize terms.
        cbs += [_cb(CB_LANE_MAX, ttnn.float32, FP32_TILE_BYTES, lines, all_cores)]
        fp32_cbs += [CB_LANE_MAX]
        if second_last:
            cbs += [
                _cb(CB_ROW_MAX, ttnn.float32, FP32_TILE_BYTES, lines, all_cores),
                _cb(CB_EXP_TILES, ttnn.float32, FP32_TILE_BYTES, lines, all_cores),
            ]
            fp32_cbs += [CB_ROW_MAX, CB_EXP_TILES]
    return cbs, fp32_cbs


def _stats_stage_bytes(pieces):
    """The writer's stage: each piece's (m_j, s_j) as 4 face-row chunks, then one -FLT_MAX and one zero chunk (the
    ragged split's gather padding)."""
    return pieces * EXCHANGE_STATS * STATS_VECTOR_BYTES + 2 * STATS_CHUNK_BYTES


def long_row_l1_bound(x_tile_bytes, out_tile_bytes, num_cores):
    """Closed-form per-core L1 bound of the long-row regimes, for ANY row length: the x window is at most
    LONG_ROW_TILES resident tiles (+ as many exp tiles) or STREAM_BLOCK_BYTES streamed, the rest is a fixed handful of
    tiles plus the exchange, whose gather grows with the group (G <= num_cores), not with the row."""
    gather_tiles = -(-num_cores // GATHER_MEMBERS_PER_TILE)
    fixed = (
        ttnn.tile_size(SCALER_DTYPE)
        + (OUT_DEPTH * OUT_BATCH_MAX + 1) * out_tile_bytes  # + the pad zero source (non_aligned)
        + 4 * FP32_TILE_BYTES  # row max, lane sum, row norm, lane max
    )
    # stats_local + global_out + landing, gather / terms per gather tile, combine max, global max / norm per piece,
    # the tail piece's max; the writer's stage.
    exchange = (
        3 * EXCHANGE_STATS + 3 * gather_tiles + 2 + 2 * RAGGED_MAX_PIECES
    ) * FP32_TILE_BYTES + _stats_stage_bytes(RAGGED_MAX_PIECES)
    # a resident segment (x + exps), or a ragged split core's two x CBs + exps
    resident = max(
        LONG_ROW_TILES * (x_tile_bytes + FP32_TILE_BYTES), RAGGED_MAX_CORE_TILES * (2 * x_tile_bytes + FP32_TILE_BYTES)
    )
    streamed = STREAM_BLOCK_BYTES + FP32_TILE_BYTES  # x window + finalize exp tile
    return fixed + exchange + max(resident, streamed)


def _check_l1(cbs, regime):
    l1_total = sum(cb.total_size for cb in cbs)
    l1_budget = ttnn.get_max_worker_l1_unreserved_size()
    assert l1_total <= l1_budget, f"aten_softmax {regime}: CBs need {l1_total} B of L1, budget {l1_budget} B"
    return l1_total


def _compute_config(x_dtype, fp32_cbs):
    """HiFi4, fp32 DEST, exact SFPU. Lossless float32 unpack (UnpackToDestFp32) on every float32 CB compute reads:
    copy_tile / unary_bcast must not route a float32 operand through the 19-bit SrcA/SrcB registers. A bfloat16 x
    keeps Default: it is lossless in SrcA, and its MAX takes the FPU path (reduce_tile reads it through SrcA, which
    an UnpackToDestFp32 CB cannot feed). The bfloat16 output is rounded once, by the packer, from float32 DEST."""
    unpack_modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
    if x_dtype == ttnn.float32:
        unpack_modes[CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        unpack_modes[CB_INPUT_TAIL] = ttnn.UnpackToDestMode.UnpackToDestFp32
    for cb_index in fp32_cbs:
        unpack_modes[cb_index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    config.unpack_to_dest_mode = unpack_modes
    return config


def _regime_ct_args(regime):
    return [REGIME_ID[regime], REGIME_ID["last_resident"], REGIME_ID["last_split_row"], REGIME_ID["last_streaming"]]


def _mode_ct_args(mode):
    return [MODE_ID[mode], MODE_ID["softmax"], MODE_ID["safe_softmax"], MODE_ID["log_softmax"]]


def _column_regime_named_args():
    """The column family's REGIME_ID entries, as named compile-time args (every kernel of every regime gets them, so a
    kernel compares its regime_id against the whole table)."""
    return [(f"regime_{name}", REGIME_ID[name]) for name in COLUMN_REGIMES]


# Exchange CB ids, in the order every kernel receives them (one list, so the three kernels agree).
_EXCHANGE_CBS = [
    CB_LANE_MAX,
    CB_LANE_SUM,
    CB_STATS_LOCAL,
    CB_GATHER_MAX,
    CB_GATHER_SUM,
    CB_COMBINE_MAX,
    CB_COMBINE_TERMS,
    CB_STATS_GLOBAL_OUT,
    CB_GLOBAL_MAX,
    CB_GLOBAL_NORM,
    CB_STATS_LANDING,
    CB_STATS_STAGE,
]


def _kernels(
    x,
    out,
    *,
    regime,
    mode,
    all_cores,
    row_tiles,
    block_row_tiles,
    block_tile_rows,
    out_batch_tiles,
    exp_block_lanes,
    emit_lanes,
    group_size,
    gather_tiles,
    per_core,
    fp32_cbs,
    rows_per_group=1,
    read_batch_tiles=None,
    read_nocs_count=1,
    compute_defines=(),
    prezero=False,
    out_ring_batches=OUT_DEPTH,
):
    """Reader / writer / compute descriptors. `per_core` = [(core, reader_rt, writer_rt, compute_rt), ...].
    `rows_per_group`: the split's tile rows per exchange group (1 except in a ragged split)."""
    shared = [row_tiles, block_row_tiles, block_tile_rows, group_size, gather_tiles, SEM_GATHER]
    shared += _regime_ct_args(regime) + _EXCHANGE_CBS

    reader_ct_args = [CB_INPUT_TILES, CB_REDUCE_SCALER] + shared
    reader_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer_ct_args = [CB_OUTPUT_TILES, out_batch_tiles] + shared
    writer_ct_args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    compute_ct_args = [
        CB_INPUT_TILES,
        CB_REDUCE_SCALER,
        CB_ROW_MAX,
        CB_EXP_TILES,
        CB_ROW_NORM,
        CB_OUTPUT_TILES,
        exp_block_lanes,
        emit_lanes,
    ]
    compute_ct_args += shared + _mode_ct_args(mode)

    reader_rt_args = ttnn.RuntimeArgs()
    writer_rt_args = ttnn.RuntimeArgs()
    compute_rt_args = ttnn.RuntimeArgs()
    for core, reader_rt, writer_rt, compute_rt in per_core:
        reader_rt_args[core.x][core.y] = reader_rt
        writer_rt_args[core.x][core.y] = writer_rt
        compute_rt_args[core.x][core.y] = compute_rt

    named_read_batch = read_batch_tiles if read_batch_tiles is not None else block_row_tiles
    # The ragged split's (R6) layout and its second piece's CBs; the writer's ring size (it caps batches at the end).
    named_ct_args = _column_regime_named_args() + [
        ("split_rows_per_group", rows_per_group),
        ("cb_input_tail", CB_INPUT_TAIL),
        ("cb_row_max_tail", CB_ROW_MAX_TAIL),
        ("out_ring_tiles", out_ring_batches * out_batch_tiles),
        # R7: a resident block / segment arrives in pushes of read_batch_tiles (None: one push per chunk)
        ("read_batch_tiles", named_read_batch),
        ("read_window_batches", READ_WINDOW_BATCHES),
        ("max_on_arrival", int(max_on_arrival(block_row_tiles, named_read_batch))),
        ("read_nocs", read_nocs_count),
        ("prezero", int(prezero)),  # Perf 2: the writer's pre-zero path (prezero_output)
    ]
    # Perf 1 (row_padded_sfpu_scope): the compute's row scope — each image's last tile row holds rows_valid = h_last
    # valid rows (32: none padded), image_tile_rows tile rows per image (the compute finds a row's image position).
    pad = tile_padding(tuple(x.shape))
    compute_named_ct_args = named_ct_args + [("rows_valid", pad.h_last), ("image_tile_rows", pad.ht)]
    # The padding goes to the dataflow kernels only: the compute is identical for aligned and non-aligned x.
    pad_named_ct_args, pad_common_rt_args = _padding_args(tuple(x.shape))
    dataflow_named_ct_args = named_ct_args + pad_named_ct_args
    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_softmax_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        named_compile_time_args=dataflow_named_ct_args,
        runtime_args=reader_rt_args,
        common_runtime_args=pad_common_rt_args,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0 (also the exchange multicast sender)
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_softmax_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        named_compile_time_args=dataflow_named_ct_args,
        runtime_args=writer_rt_args,
        common_runtime_args=pad_common_rt_args,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )
    compute_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_softmax_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=compute_ct_args,
        named_compile_time_args=compute_named_ct_args,
        runtime_args=compute_rt_args,
        defines=list(compute_defines),
        config=_compute_config(x.dtype, fp32_cbs),
    )
    return reader_kernel, writer_kernel, compute_kernel


# ---------------------------------------------------------------------------
# Regime: last_resident
# ---------------------------------------------------------------------------


def _create_last_resident(x, out, *, mode, grid_size, block_tile_rows=None, x_depth=None):
    x_tile_bytes = x.buffer_page_size()
    out_tile_bytes = out.buffer_page_size()

    # --- Work distribution and block knobs (single derivation: last_resident_blocking) ---
    blocking = last_resident_blocking(
        tuple(x.shape), x_tile_bytes, grid_size, mode, block_tile_rows=block_tile_rows, x_depth=x_depth
    )
    all_cores = blocking.all_cores
    block_tiles = blocking.block_tile_rows * blocking.block_row_tiles

    # --- Circular buffers (l1_ledger.md) ---
    scaler_tile_bytes = ttnn.tile_size(SCALER_DTYPE)
    cbs = [
        _cb(CB_INPUT_TILES, x.dtype, x_tile_bytes, blocking.x_depth * block_tiles, all_cores),
        _cb(CB_REDUCE_SCALER, SCALER_DTYPE, scaler_tile_bytes, 1, all_cores),
        _cb(CB_ROW_MAX, ttnn.float32, FP32_TILE_BYTES, blocking.block_tile_rows, all_cores),
        _cb(CB_EXP_TILES, ttnn.float32, FP32_TILE_BYTES, block_tiles, all_cores),
        _cb(CB_ROW_NORM, ttnn.float32, FP32_TILE_BYTES, blocking.block_tile_rows, all_cores),
        _cb(CB_OUTPUT_TILES, out.dtype, out_tile_bytes, blocking.out_depth * blocking.out_batch_tiles, all_cores),
        _cb(CB_LANE_SUM, ttnn.float32, FP32_TILE_BYTES, blocking.block_tile_rows, all_cores),
        _cb(CB_LANE_MAX, ttnn.float32, FP32_TILE_BYTES, blocking.block_tile_rows, all_cores),
    ]
    cbs += _pad_cbs(tuple(x.shape), out.dtype, out_tile_bytes, all_cores)
    _check_l1(cbs, "last_resident")

    x_addr = x.buffer_address()
    out_addr = out.buffer_address()
    row_tiles = blocking.row_tiles
    multi_block = blocking.core_tile_rows_max > blocking.block_tile_rows
    all_multi_block = min(rows for _, _, rows in blocking.assignment) > blocking.block_tile_rows
    per_core = [
        (
            core,
            [x_addr, start, rows, 0, row_tiles, 0],
            [out_addr, start, rows, 0, row_tiles, 0, 0, 0],
            [rows, 0, 0, 0, start],
        )
        for core, start, rows in blocking.assignment
    ]
    reader, writer, compute = _kernels(
        x,
        out,
        regime="last_resident",
        mode=mode,
        all_cores=all_cores,
        row_tiles=row_tiles,
        block_row_tiles=blocking.block_row_tiles,
        block_tile_rows=blocking.block_tile_rows,
        out_batch_tiles=blocking.out_batch_tiles,
        exp_block_lanes=blocking.exp_block_lanes,
        emit_lanes=blocking.emit_lanes,
        group_size=1,
        gather_tiles=0,
        per_core=per_core,
        fp32_cbs=(CB_ROW_MAX, CB_EXP_TILES, CB_ROW_NORM, CB_LANE_SUM, CB_LANE_MAX),
        read_batch_tiles=blocking.read_batch_tiles,
        read_nocs_count=blocking.read_nocs,
        out_ring_batches=blocking.out_depth,
        compute_defines=(
            [("ATEN_SOFTMAX_EXP_SFPI", "1")]
            if exp_core_sfpi(x.dtype, mode, all_multi_block and not whole_block_ring(blocking))
            else []
        ),
        prezero=prezero_output("last_resident", multi_block),
    )
    ttnn.attach_absent_mcast(reader, MCAST_PREFIX)  # no exchange in this regime
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)


# ---------------------------------------------------------------------------
# Regimes: last_split_row / last_streaming
# ---------------------------------------------------------------------------


def _create_last_long(x, out, *, mode, grid_size, regime, group_size=None, chunk_tiles=None, rows_per_group=None):
    x_tile_bytes = x.buffer_page_size()
    out_tile_bytes = out.buffer_page_size()
    device = x.device()

    blocking = last_long_blocking(
        tuple(x.shape),
        x_tile_bytes,
        grid_size,
        mode,
        regime=regime,
        group_size=group_size,
        chunk_tiles=chunk_tiles,
        rows_per_group=rows_per_group,
    )
    regime = blocking.regime
    all_cores = blocking.all_cores
    streamed = regime == "last_streaming"
    exchange = blocking.group_size > 1
    gather_tiles = blocking.gather_tiles

    cbs, fp32_cbs = last_long_cbs(blocking, x.dtype, x_tile_bytes, out.dtype, out_tile_bytes)
    cbs += _pad_cbs(tuple(x.shape), out.dtype, out_tile_bytes, all_cores)
    _check_l1(cbs, regime)

    # --- Runtime args ---
    x_addr = x.buffer_address()
    out_addr = out.buffer_address()
    row_tiles = blocking.row_tiles
    per_core = []
    no_piece = SplitPiece(0, 0, 0, 0, 0, 0, 0)  # a core's absent second piece (seg_tiles 0)
    for c in blocking.assignment:
        is_root = int(exchange and c.member_index == blocking.group_size - 1)
        root_virtual = device.worker_core_from_logical_core(c.root)
        p0, p1 = (c.pieces + (no_piece, no_piece))[:2] if c.pieces else (no_piece, no_piece)
        per_core.append(
            (
                c.core,
                [x_addr, c.start_tile_row, c.core_tile_rows, c.seg_start, c.seg_tiles, is_root, c.gather_count]
                + [p0.landing_row, p1.tile_row, p1.seg_start, p1.seg_tiles, p1.landing_row],
                [out_addr, c.start_tile_row, c.core_tile_rows, c.seg_start, c.seg_tiles, root_virtual.x, root_virtual.y]
                + [p0.gather_tile, p0.gather_row, p0.pad_tiles]
                + [p1.tile_row, p1.seg_start, p1.seg_tiles, p1.gather_tile, p1.gather_row, p1.pad_tiles],
                # compute: ..., then the global tile rows of piece 0 and piece 1 (Perf 1 row scope)
                [c.core_tile_rows, c.seg_tiles, is_root, p1.seg_tiles, c.start_tile_row, p1.tile_row],
            )
        )

    reader, writer, compute = _kernels(
        x,
        out,
        regime=regime,
        mode=mode,
        all_cores=all_cores,
        row_tiles=row_tiles,
        block_row_tiles=blocking.chunk_tiles,
        block_tile_rows=1,
        out_batch_tiles=blocking.out_batch_tiles,
        exp_block_lanes=blocking.exp_block_lanes,
        emit_lanes=blocking.emit_lanes,
        group_size=blocking.group_size,
        gather_tiles=gather_tiles,
        per_core=per_core,
        fp32_cbs=fp32_cbs,
        rows_per_group=blocking.rows_per_group,
        read_batch_tiles=None if streamed else blocking.read_batch_tiles,
        read_nocs_count=blocking.read_nocs,
        prezero=prezero_output(regime, False),
    )
    descriptor = ttnn.ProgramDescriptor(cbs=cbs)
    if exchange:
        descriptor.semaphores = [ttnn.SemaphoreDescriptor(id=SEM_GATHER, core_ranges=all_cores, initial_value=0)]
        # One multicast channel, one group per G consecutive row-major cores (a tile row, or a ragged split's
        # rows_per_group rows), the root (member G - 1) the fixed sender. The root's reader sends on NoC0.
        mcast = ttnn.Mcast(
            device,
            ttnn.McastConfig(),
            all_cores,
            blocking.group_size,
            ttnn.McastFixedSenderConfig(sender_index=blocking.group_size - 1),
        )
        mcast.attach(descriptor, MCAST_PREFIX, [reader], SEM_MCAST_BASE)
    else:
        ttnn.attach_absent_mcast(reader, MCAST_PREFIX)
    descriptor.kernels = [reader, writer, compute]
    return descriptor


# ---------------------------------------------------------------------------
# Regimes: second_last_resident / second_last_streaming / outer_resident / outer_streaming
# ---------------------------------------------------------------------------


def _create_columns(x, out, *, dim, mode, grid_size, regime, chunk_tiles=None, block_lines=None):
    x_tile_bytes = x.buffer_page_size()
    out_tile_bytes = out.buffer_page_size()

    # --- Work distribution and block knobs (single derivation: column_blocking) ---
    blocking = column_blocking(
        tuple(x.shape),
        dim,
        x_tile_bytes,
        grid_size,
        mode,
        regime=regime,
        chunk_tiles=chunk_tiles,
        block_lines=block_lines,
    )
    g = blocking.geometry

    cbs, fp32_cbs = column_cbs(blocking, x.dtype, x_tile_bytes, out.dtype, out_tile_bytes)
    cbs += _pad_cbs(tuple(x.shape), out.dtype, out_tile_bytes, blocking.all_cores)
    _check_l1(cbs, blocking.regime)

    # --- Runtime args: the core's line range and where its lines' pages sit ---
    x_addr = x.buffer_address()
    out_addr = out.buffer_address()
    pages = [g.lines_per_batch, g.elem_page_stride, g.batch_page_stride]
    per_core = [
        (core, [x_addr, start, lines] + pages, [out_addr, start, lines] + pages + [0, 0], [lines, 0, 0])
        for core, start, lines in blocking.assignment
    ]
    reader, writer, compute = _kernels(
        x,
        out,
        regime=blocking.regime,
        mode=mode,
        all_cores=blocking.all_cores,
        row_tiles=g.line_tiles,
        block_row_tiles=blocking.chunk_tiles,
        block_tile_rows=blocking.block_lines,
        out_batch_tiles=blocking.out_batch_tiles,
        exp_block_lanes=blocking.exp_block_lanes,
        emit_lanes=blocking.emit_lanes,
        group_size=1,
        gather_tiles=0,
        per_core=per_core,
        fp32_cbs=fp32_cbs,
        prezero=prezero_output(blocking.regime, False),
    )
    ttnn.attach_absent_mcast(reader, MCAST_PREFIX)  # no exchange in the column family
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)


def create_program_descriptor(
    x,
    out,
    *,
    dim,
    mode,
    regime,
    grid_size=None,
    group_size=None,
    chunk_tiles=None,
    block_lines=None,
    rows_per_group=None,
    block_tile_rows=None,
    x_depth=None,
):
    """The ProgramDescriptor for `regime` (selected by aten_softmax._select_regime). `grid_size` defaults to the
    device's full compute grid (a parameter, never inlined). `group_size` / `chunk_tiles` / `block_lines` /
    `block_tile_rows` / `x_depth` are knob overrides (None: derived): group_size for the long-row regimes, chunk_tiles
    for any streamed regime, block_lines for the column family, block_tile_rows / x_depth for last_resident."""
    if grid_size is None:
        grid_size = x.device().compute_with_storage_grid_size()
    if regime in COLUMN_REGIMES:
        assert group_size is None and rows_per_group is None, "the column family has no row split"
        assert block_tile_rows is None and x_depth is None, "block_tile_rows / x_depth are last_resident knobs"
        return _create_columns(
            x,
            out,
            dim=dim,
            mode=mode,
            grid_size=grid_size,
            regime=regime,
            chunk_tiles=chunk_tiles,
            block_lines=block_lines,
        )
    assert block_lines is None, "dim_kind last derives its block from the tile rows"
    if regime == "last_resident":
        assert group_size is None and chunk_tiles is None and rows_per_group is None, "last_resident has no split knobs"
        return _create_last_resident(
            x, out, mode=mode, grid_size=grid_size, block_tile_rows=block_tile_rows, x_depth=x_depth
        )
    assert block_tile_rows is None and x_depth is None, "block_tile_rows / x_depth are last_resident knobs"
    return _create_last_long(
        x,
        out,
        mode=mode,
        grid_size=grid_size,
        regime=regime,
        group_size=group_size,
        chunk_tiles=chunk_tiles,
        rows_per_group=rows_per_group,
    )

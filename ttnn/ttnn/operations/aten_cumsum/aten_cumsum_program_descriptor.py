# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_cumsum program descriptor — regimes `stream_rows` / `row_split_exchange` (dim last), `stream_columns` (dim
second-last) and `stream_outer` (an earlier dim).

Blocking model (op_design.md -> Blocking Model; l1_ledger.md). Every regime views x's tiles as
`units x scan steps`, tile (u, s) at page `(u // A) * L * A + u % A + s * A`:

| regime | unit (independent, spread over the grid) | A (unit_stride) | L (scan_tiles) | block |
|---|---|---|---|---|
| `stream_rows` | row of tiles (`lead * h_tiles`) | 1 | `w_tiles` | `block_units` whole rows, or a W-segment of one |
| `stream_columns` | column of tiles (`lead * w_tiles`) | `w_tiles` | `h_tiles` | `block_units` whole columns, or an H-segment of one |
| `stream_outer` | tile position (`outer_lead * inner`) | `inner` | `D` | `block_units` positions x `block_scan` steps (step-major) |

- dim_kind outer runs `stream_outer_slab` (perf round 1; `_outer_slab_program_descriptor`, kernels
  aten_cumsum_outer_slab_*.cpp) unless the tile positions fill the grid at least OUTER_LEGACY_MIN_GRID_FILLS times:
  a work unit is (position, slab of R rows of the tile image), the reader lands a slab's steps back to back in CB tiles,
  and compute scans them with the carry in SFPU registers across one DEST window (no per-step carry round trip).

- The units are spread over the whole compute grid with split_work_to_cores(row_wise=True). The scan axis stays whole
  on one core, except in `row_split_exchange` (Refinement 3): when the rows of tiles under-fill the grid, each row's
  W range is split into K resident chunks, one per core (`_row_split_chunks`, the design's predicate). Each core scans
  its chunk locally, sends its (hi, lo) state band to the row's root (its first chunk core), the root multicasts the
  gathered bands to the row's K cores (ttnn.Mcast), and each core folds the bands before its own into an offset that
  it adds to its resident local prefix before the write-back.
- `row0_compact` (Refinement 6) composes with the row split when x has one valid row per tile (H == 1, rank 1
  included) and a chunk spans whole groups of tiles (`tensor_w_tiles >= ROW0_COMPACT_MIN_W_TILES`): the reader lands
  only row 0 of each tile (two 64 B face rows), 32 tiles' row 0 compacted into one tile (lane r = a contiguous segment
  of the chunk); compute scans the compacted tiles and adds a cross-lane exclusive prefix of the 32 segment totals to
  the chunk's offset. Perf round 2: the row-0 reads are split over both NoCs (reader face-0 rows, writer face-1 rows,
  one block under local flags SEM_R0_RESERVED / SEM_R0_LANDED) with nothing else in flight; after the band exchange
  (SEM_R0_EXCH_DONE) the writer pads one bank-affine run of output pages (`_row0_pad_runs`) and the reader writes each
  tile's row 0.
- The whole-tile row split moves every other block of a chunk on the other DM RISC's NoC (Refinement 8,
  ROW_SPLIT_ALT_*_PERIOD; kernels/aten_cumsum_alt_noc.hpp): the writer reads it on NoC1 before its writes, the reader
  writes its result on NoC0 after the exchange, so both NoCs carry each of the split's serialized DRAM phases.
- Single-source knobs: BLOCK_TILES_MAX (block extent) and CB_DEPTH (buffer depth). Every CB page count and every
  kernel trip count derives from them; nothing is sized from a whole-op dimension. DEST_WINDOW_TILES derives from
  the compute-config flags (FP32_DEST_ACC_EN, DST_FULL_SYNC_EN) that also configure the kernel.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
TILE = 32

# ---- Block knobs (single source of truth) ----
# Tiles per block (block_row_tiles x block_w_tiles <= BLOCK_TILES_MAX). Not the minimal unit: 4x the fp32 half-sync
# DEST window and past the catalog's barrier-batching sweet spot (examples/double_buffer).
BLOCK_TILES_MAX = 16
# Blocks per CB: 2 = the reader fills block k+1 while compute scans block k (and compute packs k+1 while the writer
# drains k).
CB_DEPTH = 2
# ---- Compute config (fixed by the contract: float32 accumulation on a 32-bit DEST; no compute_kernel_config) ----
FP32_DEST_ACC_EN = True
DST_FULL_SYNC_EN = False
# One DEST acquire, derived from the two flags exactly as the kernel library's DEST_AUTO_LIMIT is
# (ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp, get_dest_limit): 16 / 8 tiles full / half sync, halved for a 32-bit DEST.
# It floors the overlap cap below, so a capped block still fills a DEST acquire.
DEST_WINDOW_TILES = (16 if DST_FULL_SYNC_EN else 8) // (2 if FP32_DEST_ACC_EN else 1)

# ---- CB slots (semantic names) ----
# Intermediates (carry, local prefix, bands) are in the accumulator dtype: float32 for a float result, int32 for an
# integer one (Refinement 5); both 32-bit, tagged UnpackToDestFp32.
CB_INPUT_TILES = 0  # x tiles from DRAM/L1, x's dtype: fp32 / int32 tagged UnpackToDestFp32, bf16 through srcA (exact)
CB_OUTPUT_TILES = 1  # scanned tiles to the writer, the result holder dtype (fp32, bf16 or int32)
CB_CARRY_HI = 2  # stream_outer: per-position carry hi (compute -> compute), accumulator dtype, UnpackToDestFp32
CB_CARRY_LO = 3  # stream_outer, float results: per-position carry lo (compute -> compute), fp32, UnpackToDestFp32
CB_LOCAL_PREFIX = 4  # row_split_exchange: the chunk's local prefix, resident and transposed (compute -> compute)
CB_STATE_BAND = 5  # row_split_exchange: the chunk's (hi, lo) state band (compute -> writer, sent to the root)
CB_TOTALS_GATHER = 6  # row_split_exchange: the row's gathered bands (root: remote writes; others: multicast) -> compute
CB_LANE_OFFSETS = 7  # row0_compact: the 32 segments' exclusive prefix as one band (compute -> compute)
CB_ZERO_PAGE = 8  # row0_compact: the writer's source of zeros for the output padding (writer only, zeroed once)
CB_IDENTITY_ROW = 9  # row0_compact, op "prod": one tile row of x-format 1s, the reader's fill for slots past the chunk
CB_INPUT_ALT = 10  # whole-tile row split, ROW_SPLIT_ALT_READ_PERIOD: x blocks the writer reads on NoC1 (-> compute)
CB_OUTPUT_ALT = 11  # whole-tile row split, ROW_SPLIT_ALT_WRITE_PERIOD: result blocks the reader writes on NoC0

# ---- Regimes (compute CT arg `regime`; the compute kernel's kRegime* constants) ----
REGIME_ROWS = 0  # stream_rows, dim_kind "last"
REGIME_COLUMNS = 1  # stream_columns, dim_kind "second_last"
REGIME_OUTER = 2  # stream_outer, dim_kind "outer"
REGIME_ROW_SPLIT = 3  # row_split_exchange, dim_kind "last" when a row's W range splits over >= 2 cores
_REGIME_OF_DIM_KIND = {"last": REGIME_ROWS, "second_last": REGIME_COLUMNS, "outer": REGIME_OUTER}

# ---- row_split_exchange knobs (single source; op_design.md -> Regimes, the regime's predicate) ----
# Fewest W tiles per chunk core: a row splits into at most w_tiles // MIN_CHUNK_TILES chunks. Perf round 2 (measured,
# Blackhole p150b): 1, so a row of tiles spreads over every idle core however short its chunks get -- the exchange's
# fixed cost is smaller than the parallel DRAM and scan time it buys: (64, 2048) 7.77 -> 6.64 us (32 -> 110 cores),
# (3, 50, 200) 5.39 -> 4.16 (6 -> 42), (32, 4096) 8.32 -> 7.81, bf16 (96, 1024) 6.76 -> 5.38, prod (64, 2048) 7.33 ->
# 6.38, int32 (64, 2048) 7.29 -> 6.23, (4, 64, 1024) 9.69 -> 8.91, (16, 64, 96) 4.38 -> 4.43 (flat); was 4.
MIN_CHUNK_TILES = 1
# Carve-out (measured regression): row0_compact keeps 4. Its chunk costs a compacted-page scan plus the lane-offset
# pass whatever its length, so short chunks regress there: (1, 2048) 6.55 -> 7.91 us at 1, (1, 4096) 7.16 -> 9.49.
ROW0_COMPACT_MIN_CHUNK_TILES = 4
# Most W tiles one core holds resident (its local prefix lives in L1 between the scan and the offset add).
RESIDENT_CHUNK_TILES_MAX = 128
# One chunk's exported state: the (hi, lo) carry of its 32 SFPU lanes (one per x row), each pair of 32-lane fp32
# vectors stored from row form into one 4-row group of DEST = 256 contiguous bytes of a packed fp32 tile. Slot j of a
# gather tile is bytes [j * BAND_BYTES, (j + 1) * BAND_BYTES), SFPU address 4 * j.
BAND_BYTES = 2 * 32 * 4
# Bank stagger (catalog bank_stagger) for the row split: all chunk cores walk one row of pages in lockstep, so their
# first pages sit on a few DRAM banks (page p is in bank p % num_banks; chunk starts are multiples of the chunk length).
# Each core issues its block's pages from a per-core rotation that puts its first request on bank (core % num_banks),
# on both the read and the write side (compiled in by the ISSUE_ROTATION define). False = plain order, the walk every
# other regime compiles.
# Parked at False: measured neutral (Refinement 3: (32, 32768) 30.9 / 30.9 us off vs 29.7 / 30.9 on, (1, 151936)
# 121.9 / 122.5 off vs 123.4 / 123.3 on) -- the row split's write phase is not bank-start bound. A live knob for the
# perf rounds.
BANK_STAGGER = False
# Block cap inside a chunk. The row split serializes around the exchange: the scan of the chunk's last read block and
# the offset add of its first output block run with no DRAM traffic beside them, so the chunk's block is capped finer
# than BLOCK_TILES_MAX. Refinement 3 measured 8 on the whole-tile (1, 151936) split (126.6 us at 16, 121.2 at 8, 124.4
# at 4). Refinement 8 (with the both-NoC dataflow below, which puts every other block on the other DM RISC, so each
# RISC still has a block in flight while compute scans one): (32, 32768) 28.5 us at 2 / 29.6 at 3 / 30.9 at 5 without
# it; with it 23.8 at 1, 24.3 at 2, 25.1 at 3; (32, 4096) 7.9 at 1 vs 8.7 at 2; (64, 2048) 7.4 at 1 vs 8.1 at 2.
ROW_SPLIT_BLOCK_TILES_MAX = 1
# row0_compact's block cap, in compacted pages (TILE tiles' row 0 each; its own dataflow, not the whole-tile one): the
# Refinement 6 value. (1, 500000) (5 pages per chunk): 220.6 us at 8 vs 224.1 at 1; (1, 151936) (2 pages) flat.
ROW0_COMPACT_BLOCK_PAGES_MAX = 8
# ---- row0_compact knobs (Refinement 6; op_design.md -> Regimes, `row0_compact`) ----
# One compacted tile holds row 0 of TILE tiles (one per x row of the compacted tile = one SFPU lane), so the regime
# needs at least that many W tiles in a row (the design's predicate: tensor_w_tiles >= 32). Shorter rows keep the
# whole-tile row split / stream_rows (Refinement 1).
ROW0_COMPACT_MIN_W_TILES = TILE
# The regime's switch: False = every H == 1 row runs the whole-tile row split (Refinement 3), a live A/B knob.
ROW0_COMPACT_ENABLED = True
# row0_compact's DRAM schedule (perf round 2, measured; perf_experiments/row0_dram_requests). The output's zero padding
# (31/32 of the regime's DRAM traffic, ~430-460 GB/s at best) and the row-0 reads (9496 x 64 B for (1, 151936),
# request-bound) share the DRAM: a write stream running beside the reads queues them (the replies of the top rows'
# reads arrived at ~43 us although issued by 2.5 us), and the reads gate the band exchange. So:
#   1. a pure read phase: the reader reads each tile's face-0 row on NoC0, the writer its face-1 row on NoC1 (both DRAM
#      endpoints of the bank; 18.7 us alone on one NoC, 11.7 split), landing in the same reserved block under local
#      flags (SEM_R0_RESERVED: reader -> writer, SEM_R0_LANDED: writer -> reader);
#   2. after the row's band exchange (SEM_R0_EXCH_DONE, reader -> writer) the writer pads ONE run of output pages,
#      bank-affine (`_row0_pad_runs`: the pages of one DRAM bank, adjacent there, from a core whose NoC1 route to that
#      bank is short) — ~464 GB/s, ~92% of the DRAM spec peak; the runs of all cores partition the output;
#   3. the reader writes each tile's row 0 (two 64 B face rows) on NoC0, beside the padding (row 0 is never padded).
# Measured on (1, 151936) float32 sum: 59.0-59.3 -> 54.8-55.0 us (median 59.00 -> 54.88 of 4 alternated runs);
# (1, 500000) 192.3 -> 169.5; (1, 151936) prod 59.2 -> 54.6; (151936,) int32 58.8 -> 54.8; (4, 1, 37000) 62.8 -> 54.1;
# (1, 4096) (K = 32) 7.18 -> 7.18. Each of the three parts alone (or the pairs) measured 62-95 us; a position-agnostic
# padding assignment (bank = core index mod banks) 83.4 us, a wrong side 89.4 us. Rejected (measured): one 1088 B read
# per tile (62.2), bank-ordered reads (65.3), throttled padding before the exchange (63.4-66.3), whole-page / per-bank-
# run padding (59.8 / 64.2-74.4), a merged [0, 1088) row-0 write (68.6); perf round 1's PAD_LOCAL (writer forward from
# t = 0, reader backward after the exchange) is the code this replaces.
# Both NoCs for the whole-tile row split's DRAM traffic (Refinement 8; kernels/aten_cumsum_alt_noc.hpp). The split
# serializes its reads (every chunk is read before the exchange) and its writes (after it), so one DM RISC's NoC idles
# in each phase. Every P-th block of a chunk (b % P == P - 1) moves on the other RISC instead: P = ROW_SPLIT_ALT_READ_
# PERIOD -> the writer (BRISC) reads it on NoC1 into cb_input_alt; P = ROW_SPLIT_ALT_WRITE_PERIOD -> the reader (NCRISC)
# writes it on NoC0 from cb_output_alt, after the exchange. Dedicated NoC mode (each RISC on its own NoC; dynamic NoC
# mode deadlocked the root's multicast against its writer's NoC0 writes). 0 = off: the Refinement 3 dataflow, compiled
# out (ALT_NOC_DATAFLOW). NoC0 reads and NoC1 writes are the fast directions here (measured on (32, 32768): the swapped
# assignment ran reads to 17.4 us and writes to 47 us, vs 11 / 31), so the other NoC takes the minority share.
# Measured on (32, 32768) at ROW_SPLIT_BLOCK_TILES_MAX = 2: 28.5 us off, 27.5 reads only (period 2), 25.7 writes only,
# 24.3 both, 24.9 at 3 / 3 and 3 / 2 (reads / writes); with the block cap at 1: 23.8.
ROW_SPLIT_ALT_READ_PERIOD = 2
ROW_SPLIT_ALT_WRITE_PERIOD = 2
# Semaphores of the exchange: the root's band-arrival counter, then the multicast channel's (ttnn.Mcast.attach).
SEM_BANDS_ARRIVED = 0
SEM_MCAST_BASE = 1
# row0_compact: the read split's and the exchange's local flag words (each written by one DM RISC of a core, read by the
# other). Above the multicast channel's ids (asserted after its attach).
# L1 output: the reader's share of each core's padding run, % (_row0_pad_runs). Measured on (1, 151936) L1: 0 28.7 us,
# 25 23.2, 30 22.2, 35 20.0 / 20.9, 40 21.7 / 22.1, 45 23.2, 50 24.6 (21.8 before this round).
ROW0_L1_READER_PAD_PCT = 35
SEM_R0_RESERVED = 8  # reader -> writer: blocks of cb_input_tiles reserved
SEM_R0_LANDED = 9  # writer -> reader: blocks whose face-1 rows have landed
SEM_R0_EXCH_DONE = 10  # reader -> writer: the row's band exchange is done (the padding may start)

# ---- stream_outer_slab (perf round 1, perf_experiments/outer_multistep; kernels aten_cumsum_outer_slab_*.cpp) ----
# dim_kind outer as a SLAB-SLICED scan: a slab = R rows of the 64-row fp32 DEST image of a tile (R = 16 a face, 8 half a
# face); work unit = (tile position, slab), so few positions still fill the grid; the reader lands slab s of a unit's
# steps back to back in CB tiles (64 / R steps per tile), compute scans each SFPU vector of the slab across the steps
# resident in one DEST window with (hi, lo) in LREGs, the writer puts each slab back. Carry-free when a unit's steps fit
# one window (T = ceil(D R / 64) <= DEST_WINDOW_TILES tiles); else windows of OUTER_SLAB_CARRY_WINDOW_TILES x tiles + one
# carry tile, packed / unpacked once per window. Same per-element arithmetic as stream_outer (bit-identical output).
# Measured (Blackhole p150b): (8, 4, 32, 64) 8.70 -> 2.82 us, (64, 2, 64, 32) 57.2 -> 7.65, (8, 1, 320, 384) (120
# positions) 23.3 -> 20.1.
# Carve-out (measured regression): when the positions fill the grid at least OUTER_LEGACY_MIN_GRID_FILLS times, the
# regime is DRAM-bound with no parallelism to gain, and stream_outer's whole-page transfers win: (4, 2, 320, 384) (240
# positions, D = 4) 21.5 legacy vs 22.2-22.6 slab, (16, 2, 320, 384) (240, D = 16) 84.8 vs 91.5; (4, 8, 320, 384) (960)
# 83.3 vs 84.4 (flat). Those shapes keep stream_outer.
OUTER_LEGACY_MIN_GRID_FILLS = 2
OUTER_SLAB_CARRY_WINDOW_TILES = 3  # carry mode: x tiles per window (the 4th DEST slot holds the carry tile)
CB_OUTER_CARRY = 2  # stream_outer_slab carry mode: the (hi, lo) carry tile between windows (compute -> compute)

# compute RT arg sentinel: x's last W tile is not in this core's W range (never matches a W position).
_NO_EDGE = 0xFFFFFFFF

# Length of the per-CB unpack_to_dest_mode list (NUM_CIRCULAR_BUFFERS on Blackhole; jit_build requires >= 64).
_NUM_CB_MODES = 64

# Narrow integer results (Refinement 5): compute CT arg `narrow` (the kernel's kNarrow* constants); each output is
# wrapped to its width before the pack. Every other result (float, int32, int64 held in int32) is 0 = none.
NARROW_OF_RESULT = {"int16": 1, "int8": 2, "uint8": 3}


def _block_geometry(scan_tiles: int, units_per_core_max: int, *, positions: bool, max_tiles: int = BLOCK_TILES_MAX):
    """(block_units, block_scan). A line-scan block (stream_rows / stream_columns) holds as many whole scan lines as
    fit when a line is shorter than the block cap, else a scan segment of one line: the carry lives in SFPU registers,
    so one line is scanned at a time. A positions block (stream_outer) holds block_units tile positions (as many as fit)
    x block_scan steps of the outer dim: its carry lives in L1 per position, so a block may span several steps, and a
    core with few positions still moves a DEST window of tiles per NoC barrier.

    The cap is BLOCK_TILES_MAX, lowered so that a core's assignment spans at least CB_DEPTH blocks (op_design.md perf
    lamp "Overlap"): a core whose whole assignment is one block cannot overlap read, scan and write. Measured on
    (1, 32, 64, 256) (8 tiles per core): 15.2 us as one block, 12.5 us as two. Never below one DEST window. Long
    assignments keep the full BLOCK_TILES_MAX block."""
    core_tiles = units_per_core_max * scan_tiles
    overlap_cap = max(DEST_WINDOW_TILES, -(-core_tiles // CB_DEPTH))
    block_cap = min(max_tiles, overlap_cap)
    if positions:
        block_units = max(1, min(block_cap, units_per_core_max))
        # Steps per block: fill one DEST window of tiles per NoC barrier when a core has fewer positions than that,
        # never past the cap. Measured: one position per core at one step per block is one tile per barrier (D = 64:
        # 29.8 us dataflow floor, 7.5 us with steps batched); a core with >= DEST_WINDOW_TILES positions keeps one step
        # per block, since coarser blocks only cost pipelining there (240 positions x D = 4: 20.5 -> 22.3 us at 2
        # blocks per core instead of 4).
        steps_to_fill = max(1, DEST_WINDOW_TILES // block_units)
        return block_units, max(1, min(scan_tiles, block_cap // block_units, steps_to_fill))
    block_scan = min(scan_tiles, block_cap)
    if scan_tiles >= block_cap:
        block_units = 1
    else:
        block_units = max(1, min(block_cap // scan_tiles, units_per_core_max))
    return block_units, block_scan


def _scan_geometry(shape, dim_kind: str, dim: int):
    """Tile geometry of x as units x scan steps (module docstring table): (units, unit_stride, scan_tiles, w_tiles,
    h_tiles, w_tail, h_tail). Alignment-aware: rank 1 (W,) is (1, W); the tails are the valid columns / rows of the
    last W tile / last row of tiles (TILE = that dim is aligned)."""
    W = shape[-1]
    H = shape[-2] if len(shape) > 1 else 1
    lead = math.prod(shape[:-2]) if len(shape) > 2 else 1
    w_tiles = -(-W // TILE)
    h_tiles = -(-H // TILE)
    w_tail = W - (w_tiles - 1) * TILE
    h_tail = H - (h_tiles - 1) * TILE
    if dim_kind == "last":
        return lead * h_tiles, 1, w_tiles, w_tiles, h_tiles, w_tail, h_tail
    if dim_kind == "second_last":
        return lead * w_tiles, w_tiles, h_tiles, w_tiles, h_tiles, w_tail, h_tail
    assert dim_kind == "outer" and 0 <= dim < len(shape) - 2, (dim_kind, dim, shape)
    inner = math.prod(shape[dim + 1 : -2]) * h_tiles * w_tiles
    outer_lead = math.prod(shape[:dim])
    return outer_lead * inner, inner, shape[dim], w_tiles, h_tiles, w_tail, h_tail


def _ordered_cores(num_cores, grid):
    """Cores in split_work_to_cores' order (row-wise), group 1 first."""
    return ttnn.grid_to_cores(num_cores, grid.x, grid.y, True)


def _row_split_chunks(dim_kind: str, units: int, scan_tiles: int, grid_cores: int, tiles_per_page: int = 1) -> int:
    """K, the chunks per row of tiles: the design's `row_split_exchange` predicate (op_design.md -> Regimes). A row
    splits when the rows of tiles leave cores idle (chunks_per_row = min(grid_cores // rows, w_tiles //
    MIN_CHUNK_TILES) >= 2; ROW0_COMPACT_MIN_CHUNK_TILES for row0_compact, tiles_per_page > 1) and a chunk fits resident
    (ceil(w_tiles / K) <= RESIDENT_CHUNK_TILES_MAX resident pages; row0_compact holds tiles_per_page = TILE tiles' row 0
    per page). 1 = no split (stream_rows)."""
    if dim_kind != "last":
        return 1
    min_chunk = ROW0_COMPACT_MIN_CHUNK_TILES if tiles_per_page > 1 else MIN_CHUNK_TILES
    chunks = min(grid_cores // units, scan_tiles // min_chunk)
    if chunks < 2 or -(-scan_tiles // (chunks * tiles_per_page)) > RESIDENT_CHUNK_TILES_MAX:
        return 1
    return chunks


def _row0_compact_eligible(shape, dim_kind: str, w_tiles: int, x_dtype, out_dtype) -> bool:
    """The design's `row0_compact` predicate (op_design.md -> Regimes): dim last, one valid row per tile (H == 1; rank 1
    is one row of (1, W)) and at least ROW0_COMPACT_MIN_W_TILES tiles along W. The regime composes with the row split
    (it applies where the split does). Its dataflow moves whole 64 B face rows, so x and the result are 32-bit holders
    (float32 / int32; every numeric variant of those, the narrow integer results included); a bfloat16 side keeps the
    whole-tile split."""
    one_row = len(shape) == 1 or shape[-2] == 1
    wide = (ttnn.float32, ttnn.int32)
    return (
        ROW0_COMPACT_ENABLED
        and dim_kind == "last"
        and one_row
        and w_tiles >= ROW0_COMPACT_MIN_W_TILES
        and x_dtype in wide
        and out_dtype in wide
    )


def _row0_row_bytes(page_size: int) -> int:
    """Bytes of one face row of a 32-bit tile page (4 faces of 16 rows): what row0_compact moves per face."""
    return page_size // 4 // 16


def _row0_pad_runs(device, cores, out) -> list:
    """row0_compact's padding assignment (perf round 2): per core (in `cores` order) a (writer run, reader run) pair of
    output-page runs (first, stride, count) — page first + stride * j for j < count — all runs together partitioning
    the output.

    DRAM output: bank-affine. Page p sits in bank p % banks, pages p, p + banks, ... adjacent there; each core pads a
    contiguous run of ONE bank's pages, from the bank whose writer-NoC (NOC_1) route is short: the device's
    harvesting-aware anchors (`get_optimal_dram_bank_to_logical_worker_assignment(NOC_1)`, one logical worker per bank,
    next to the bank's NOC_1 endpoint) put a core on the side of the anchor column at or left of it (NOC_1 runs -x, so a
    core right of a DRAM column reaches it in a few hops, one left of it wraps the torus) and, of that side's banks, on
    the one whose anchor row is the last at or above the core's (NOC_1 runs -y). A bank's pages split over its cores in
    contiguous runs; a bank no used core lands on borrows one from the largest group (a partial grid). Measured on
    (1, 151936): 54.8 us with these anchors, 55.4 with a hand table of the same chip's physical layout, 83.4 with
    bank = core index mod banks, 89.4 with the wrong side for one column.
    The reader's run is empty for a DRAM output (all padding on the writer's NoC1 after the exchange: measured faster
    than sharing it with the reader's NoC0, which carries the row-0 writes).
    L1 output (carve-out, measured): the DRAM-bank geometry has no meaning there (inexpressible), and the padding is
    NoC-bound rather than DRAM-bound, so each core's contiguous run of the output's pages (stride 1, an equal split in
    core order) is shared between its writer (from t = 0) and its reader (after the exchange, ROW0_L1_READER_PAD_PCT):
    (1, 151936) L1 34.2 us with the writer alone after the exchange, 28.7 from t = 0, 20.0-20.9 shared 65 / 35, 21.8
    before this round."""
    total_pages = out.buffer_num_pages()
    none = (0, 1, 0)
    if out.memory_config().buffer_type != ttnn.BufferType.DRAM:
        runs, start = [], 0
        per, extra = divmod(total_pages, len(cores))
        for i in range(len(cores)):
            count = per + (1 if i < extra else 0)
            half = count * ROW0_L1_READER_PAD_PCT // 100
            runs.append(((start, 1, count - half), (start + count - half, 1, half)))
            start += count
        return runs
    banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    anchors = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
    anchors = dict(anchors.items()) if hasattr(anchors, "items") else dict(enumerate(anchors))
    assert sorted(anchors) == list(range(banks)), (sorted(anchors), banks)
    cols = sorted({c.x for c in anchors.values()})
    groups = {b: [] for b in range(banks)}
    for i, core in enumerate(cores):
        col = max([c for c in cols if c <= core.x], default=cols[0])
        side = sorted((c.y, b) for b, c in anchors.items() if c.x == col)
        above = [b for y, b in side if y <= core.y]
        groups[above[-1] if above else side[0][1]].append(i)
    while any(not members for members in groups.values()):
        empty = next(b for b, members in groups.items() if not members)
        donor = max(groups, key=lambda b: len(groups[b]))
        assert len(groups[donor]) > 1, "row0_compact: fewer cores than DRAM banks"
        groups[empty].append(groups[donor].pop())
    runs = [(none, none)] * len(cores)
    for b, members in groups.items():
        pages_b = -(-(total_pages - b) // banks) if total_pages > b else 0
        per, extra = divmod(pages_b, len(members))
        s0 = 0
        for gi, i in enumerate(members):
            count = per + (1 if gi < extra else 0)
            runs[i] = ((b + banks * s0, banks, count), none)
            s0 += count
    assert sum(w[2] + r[2] for w, r in runs) == total_pages
    return runs


def _identity_bits(op: str, x_dtype) -> int:
    """The scan's identity as x's bits (x is converted to the result's dtype in compute, after the reader): 0 for a sum;
    for a product 1 as int32 (int32 x) or 1.0f (float32 x). row0_compact holds 32-bit x only."""
    if op == "sum":
        return 0
    return 1 if x_dtype == ttnn.int32 else 0x3F800000


def _outer_slab_rows(positions: int, grid_cores: int) -> int:
    """Slab rows R (measured): faces (16) when face units fill the grid (positions x 4 >= grid cores), else half faces
    (8: twice the units). Quarter faces (4) measured slower (256 B DRAM transfers); whole tiles (64) slower on the one
    shape where they are carry-free."""
    return 16 if positions * 4 >= grid_cores else 8


def _outer_slab_program_descriptor(x, out, *, dim: int, result: str | None, op: str, grid) -> ttnn.ProgramDescriptor:
    """Regime `stream_outer_slab` (module docstring, OUTER_SLAB_* knobs)."""
    prod = op == "prod"
    shape = list(x.shape)
    positions, inner, D, w_tiles, h_tiles, w_tail, h_tail = _scan_geometry(shape, "outer", dim)
    in_page = x.buffer_page_size()
    out_page = out.buffer_page_size()

    # ---- Numerics (as create_program_descriptor's) ----
    int_result = out.dtype == ttnn.int32
    x_int = x.dtype == ttnn.int32
    x_via_srca = x.dtype == ttnn.bfloat16
    round_output = out.dtype == ttnn.bfloat16
    round_input = round_output and x.dtype in (ttnn.float32, ttnn.int32)
    x_int_to_float = x_int and not int_result
    x_float_to_int = int_result and not x_int
    narrow = NARROW_OF_RESULT.get(result, 0)
    assert narrow == 0 or int_result, (result, out.dtype)
    acc_dtype = ttnn.int32 if int_result else ttnn.float32

    # ---- Slab and work split: units = positions x slabs, contiguous runs over the grid ----
    R = _outer_slab_rows(positions, grid.x * grid.y)
    S = 64 // R
    units = positions * S
    (num_cores, all_cores, core_group_1, _, units_1, units_2) = ttnn.split_work_to_cores(grid, units, True)
    cores = _ordered_cores(num_cores, grid)
    num_g1 = core_group_1.num_cores()

    # ---- Windows / blocks ----
    T = -(-D // S)  # CB tiles of one unit's steps
    carry = T > DEST_WINDOW_TILES
    if carry:
        assert R <= 16, "carry mode holds R / 2 <= 8 vectors per half of the carry tile"
        upw = 1
        wsteps = OUTER_SLAB_CARRY_WINDOW_TILES * S
        block_tiles = OUTER_SLAB_CARRY_WINDOW_TILES
    else:
        upw = max(1, min(DEST_WINDOW_TILES // T, units_1))
        wsteps = D
        block_tiles = upw * T

    def _cb(cb_index, pages, page_size, data_format):
        return ttnn.CBDescriptor(
            total_size=pages * page_size,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=cb_index, data_format=data_format, page_size=page_size)
            ],
        )

    cbs = [
        _cb(CB_INPUT_TILES, CB_DEPTH * block_tiles, in_page, x.dtype),
        _cb(CB_OUTPUT_TILES, CB_DEPTH * block_tiles, out_page, out.dtype),
    ]
    if carry:
        cbs.append(_cb(CB_OUTER_CARRY, 1, ttnn.tile_size(acc_dtype), acc_dtype))

    # reader / writer: [cb, page size, inner, D, T, units per window, carry, window steps, block tiles, R,
    # TensorAccessorArgs...]
    dm_ct = [inner, D, T, upw, int(carry), wsteps, block_tiles, R]
    reader_ct = [CB_INPUT_TILES, in_page, *dm_ct, *ttnn.TensorAccessorArgs(x).get_compile_time_args()]
    writer_ct = [CB_OUTPUT_TILES, out_page, *dm_ct, *ttnn.TensorAccessorArgs(out).get_compile_time_args()]
    # compute: [cb_in, cb_out, cb_carry, D, T, units per window, carry, window steps, block tiles, has edges,
    #           x_via_srca, round_input, round_output, int_scan, x_int_to_float, x_float_to_int, narrow, op_prod,
    #           pack format differs from the carry's, R]
    compute_ct = [
        CB_INPUT_TILES,
        CB_OUTPUT_TILES,
        CB_OUTER_CARRY,
        D,
        T,
        upw,
        int(carry),
        wsteps,
        block_tiles,
        int(w_tail < TILE or h_tail < TILE),
        int(x_via_srca),
        int(round_input),
        int(round_output),
        int(int_result),
        int(x_int_to_float),
        int(x_float_to_int),
        narrow,
        int(prod),
        int(out.dtype != acc_dtype),
        R,
    ]

    # Unit order (measured): slab-major for R < 16 (a core's consecutive units are the same slab of consecutive
    # positions, spread over DRAM banks; RT arg = positions), position-major for faces (RT arg 0).
    slab_major = R < 16 and S > 1
    order_arg = positions if slab_major else 0
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    start = 0
    for i, core in enumerate(cores):
        n = units_1 if i < num_g1 else units_2
        reader_rt[core.x][core.y] = [x.buffer_address(), start, n, order_arg]
        writer_rt[core.x][core.y] = [out.buffer_address(), start, n, order_arg]
        compute_rt[core.x][core.y] = [n, start, w_tiles, h_tiles, w_tail, h_tail, order_arg]
        start += n
    assert start == units

    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=FP32_DEST_ACC_EN,
        math_approx_mode=False,
        dst_full_sync_en=DST_FULL_SYNC_EN,
    )
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CB_MODES
    if x.dtype in (ttnn.float32, ttnn.int32):
        modes[CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if carry:
        modes[CB_OUTER_CARRY] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_config.unpack_to_dest_mode = modes

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_cumsum_outer_slab_reader.cpp"),
            core_ranges=all_cores,
            compile_time_args=reader_ct,
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_cumsum_outer_slab_writer.cpp"),
            core_ranges=all_cores,
            compile_time_args=writer_ct,
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_cumsum_outer_slab_compute.cpp"),
            core_ranges=all_cores,
            compile_time_args=compute_ct,
            runtime_args=compute_rt,
            config=compute_config,
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def create_program_descriptor(
    x: ttnn.Tensor, out: ttnn.Tensor, *, dim_kind: str, dim: int, result: str | None = None, op: str = "sum"
) -> ttnn.ProgramDescriptor:
    """result: the result dtype's name (aten_cumsum.result_dtype); it picks the narrow wrap of an int16 / int8 / uint8
    result (None: no wrap, the holder's own width). op: "sum" (torch.cumsum) or "prod" (torch.cumprod, Refinement 7: the
    same regimes, blocks and dataflow with x for + and 1 for 0, a compute variant of its own). Everything else about the
    numeric variant follows from x's and the output's holder dtypes."""
    assert op in ("sum", "prod"), op
    prod = op == "prod"
    device = x.device()

    # ---- Tile geometry (alignment-aware) ----
    shape = list(x.shape)
    units, unit_stride, scan_tiles, w_tiles, h_tiles, w_tail, h_tail = _scan_geometry(shape, dim_kind, dim)
    # Edge tails (non_aligned): compile-time, so each alignment variant is its own compute build and the aligned build
    # carries no edge code.

    in_page_size = x.buffer_page_size()
    out_page_size = out.buffer_page_size()
    assert (
        x.buffer_num_pages() == units * scan_tiles
    ), f"aten_cumsum: page count {x.buffer_num_pages()} != units {units} x scan tiles {scan_tiles}"
    assert out.buffer_num_pages() == x.buffer_num_pages()

    # ---- Regime selection (op_design.md -> Regimes): one regime per dim_kind; dim last splits each row of tiles into
    # num_chunks resident W chunks (row_split_exchange) exactly when the design's predicate holds ----
    grid = device.compute_with_storage_grid_size()
    # dim_kind outer: stream_outer_slab, except where the positions fill the grid OUTER_LEGACY_MIN_GRID_FILLS times
    # (measured carve-out, see OUTER_LEGACY_MIN_GRID_FILLS): there stream_outer below.
    if dim_kind == "outer" and units < OUTER_LEGACY_MIN_GRID_FILLS * grid.x * grid.y:
        return _outer_slab_program_descriptor(x, out, dim=dim, result=result, op=op, grid=grid)
    compact_eligible = _row0_compact_eligible(shape, dim_kind, w_tiles, x.dtype, out.dtype)
    rows_per_page = TILE if compact_eligible else 1  # row0_compact: TILE tiles' row 0 per compacted page
    num_chunks = _row_split_chunks(dim_kind, units, scan_tiles, grid.x * grid.y, rows_per_page)
    regime = REGIME_ROW_SPLIT if num_chunks > 1 else _REGIME_OF_DIM_KIND[dim_kind]
    row_split = regime == REGIME_ROW_SPLIT
    # row0_compact (Refinement 6): the row split over compacted tiles. Compute scans pages of TILE segments (one per
    # lane) and never sees x's padding rows (the reader lands row 0 only) or the output's (the writer writes them as
    # zeros), so its build has no edge passes: the writer zeroes the W padding of x's last tile in its row 0.
    compact = row_split and compact_eligible
    # Both-NoC dataflow of the whole-tile row split (ROW_SPLIT_ALT_*_PERIOD; row0_compact has its own dataflow).
    alt_read_period = ROW_SPLIT_ALT_READ_PERIOD if row_split and not compact else 0
    alt_write_period = ROW_SPLIT_ALT_WRITE_PERIOD if row_split and not compact else 0
    alt_read, alt_write = alt_read_period != 0, alt_write_period != 0

    # ---- Work distribution: units (independent) over the whole grid; in the row split, (unit, chunk) pairs ----
    work_items = units * num_chunks
    (num_cores, all_cores, core_group_1, core_group_2, items_1, items_2) = ttnn.split_work_to_cores(
        grid, work_items, True
    )
    cores = _ordered_cores(num_cores, grid)
    num_g1 = core_group_1.num_cores()
    assert num_g1 + (core_group_2.num_cores() if items_2 > 0 else 0) == num_cores
    # start_unit is a prefix sum in this order, so it must be the split's own order (op_design.md, Key Risks:
    # "Core order vs split order"): group 1's cores first, then group 2's.
    assert all(core_group_1.contains(c) for c in cores[:num_g1]) and all(
        core_group_2.contains(c) for c in cores[num_g1:]
    ), "aten_cumsum: grid_to_cores order does not match split_work_to_cores' core groups"

    # Per-core (start_unit, core_units, start_s, core_s, chunk index). Line / position regimes: a run of whole units.
    # Row split: core c holds chunk k = c % K of row c // K; a row's W tiles split into K near-equal chunks, the longer
    # ones first (the last chunks also fold the most bands, so they get the shorter scans).
    assignments = []
    if row_split:
        assert items_1 == 1 and num_cores == work_items
        chunk_base, chunk_extra = divmod(scan_tiles, num_chunks)
        chunk_max = chunk_base + (1 if chunk_extra else 0)
        for c in range(num_cores):
            u, k = divmod(c, num_chunks)
            start_s = k * chunk_base + min(k, chunk_extra)
            assignments.append((u, 1, start_s, chunk_base + (1 if k < chunk_extra else 0), k))
        # A chunk's pages: its tiles, or (row0_compact) its compacted tiles, rows_per_page tiles' row 0 each.
        units_per_core_max, scan_per_core_max = 1, -(-chunk_max // rows_per_page)
    else:
        start_unit = 0
        for i in range(num_cores):
            core_units = items_1 if i < num_g1 else items_2
            assignments.append((start_unit, core_units, 0, scan_tiles, 0))
            start_unit += core_units
        assert start_unit == units
        units_per_core_max, scan_per_core_max = items_1, scan_tiles

    # ---- Block geometry ----
    if row_split:
        block_cap = ROW0_COMPACT_BLOCK_PAGES_MAX if compact else ROW_SPLIT_BLOCK_TILES_MAX
    else:
        block_cap = BLOCK_TILES_MAX
    block_units, block_scan = _block_geometry(
        scan_per_core_max, units_per_core_max, positions=(regime == REGIME_OUTER), max_tiles=block_cap
    )
    block_tiles = block_units * block_scan
    cb_pages = CB_DEPTH * block_tiles

    # ---- Circular buffers ----
    def _cb(cb_index, pages, page_size, data_format):
        return ttnn.CBDescriptor(
            total_size=pages * page_size,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=cb_index, data_format=data_format, page_size=page_size)
            ],
        )

    # ---- Numeric variant (Refinements 4-5): each (x dtype, result dtype) pair is its own compute build ----
    # bfloat16 x (also bool's 0 / 1) is unpacked through srcA (Blackhole unpacks only 32-bit formats straight to DEST;
    # bfloat16 fits srcA's tf32 exactly); float32 and int32 x unpack straight to DEST. x is converted to the result's
    # dtype first, as torch converts first: int32 -> float32 (RNE), float -> int32 (truncation), float32 -> bfloat16
    # (RNE; int32 into a bfloat16 result goes through float32, as torch's does). A float result accumulates in float32
    # (a bfloat16 result rounded once, ties to even, before the pack); an integer result in wrapping int32 arithmetic,
    # wrapped to a narrow result's width before the pack.
    assert x.dtype in (ttnn.float32, ttnn.bfloat16, ttnn.int32), x.dtype
    assert out.dtype in (ttnn.float32, ttnn.bfloat16, ttnn.int32), out.dtype
    int_result = out.dtype == ttnn.int32
    x_int = x.dtype == ttnn.int32
    x_via_srca = x.dtype == ttnn.bfloat16
    round_output = out.dtype == ttnn.bfloat16
    round_input = round_output and x.dtype in (ttnn.float32, ttnn.int32)
    x_int_to_float = x_int and not int_result
    x_float_to_int = int_result and not x_int
    narrow = NARROW_OF_RESULT.get(result, 0)
    assert narrow == 0 or int_result, (result, out.dtype)
    # The accumulator dtype: the format of every intermediate CB (both 32-bit, one tile = 4096 B).
    acc_dtype = ttnn.int32 if int_result else ttnn.float32
    # The carry is one value per element (an integer sum's, any product's: Refinement 7), else the compensated float32
    # (hi, lo) pair of a float sum.
    single_carry = int_result or prod

    cbs = [
        _cb(CB_INPUT_TILES, cb_pages, in_page_size, x.dtype),
        _cb(CB_OUTPUT_TILES, cb_pages, out_page_size, out.dtype),
    ]
    acc_page_size = ttnn.tile_size(acc_dtype)
    if regime == REGIME_OUTER:
        # One accumulator tile per position of the block per carry half: each step pops a position's tile before it
        # pushes the next step's, so block_units pages close the FIFO (l1_ledger.md, cb_carry_hi / cb_carry_lo). A
        # single carry (an integer sum, a product) is one tile: no lo half.
        for cb_index in (CB_CARRY_HI,) if single_carry else (CB_CARRY_HI, CB_CARRY_LO):
            cbs.append(_cb(cb_index, block_units, acc_page_size, acc_dtype))
    bands_per_tile = acc_page_size // BAND_BYTES
    if row_split:
        # The chunk's local prefix stays resident from the scan to the offset add: every block of the longest chunk at
        # its nominal block_tiles (compute pushes them all before it pops one), bounded by RESIDENT_CHUNK_TILES_MAX.
        local_pages = -(-scan_per_core_max // block_scan) * block_tiles
        cbs.append(_cb(CB_LOCAL_PREFIX, local_pages, acc_page_size, acc_dtype))
        cbs.append(_cb(CB_STATE_BAND, 1, acc_page_size, acc_dtype))
        # Bands of chunks 0..K-2 (the last chunk's total is nobody's offset), bands_per_tile per page.
        cbs.append(_cb(CB_TOTALS_GATHER, -(-(num_chunks - 1) // bands_per_tile), acc_page_size, acc_dtype))
    if alt_read:
        cbs.append(_cb(CB_INPUT_ALT, cb_pages, in_page_size, x.dtype))  # cb_input_tiles' twin, written by the writer
    if alt_write:
        cbs.append(_cb(CB_OUTPUT_ALT, cb_pages, out_page_size, out.dtype))  # cb_output_tiles' twin, read by the reader
    if compact:
        # The segments' exclusive prefix, one band (compute -> compute, between the band export and the fold).
        cbs.append(_cb(CB_LANE_OFFSETS, 1, acc_page_size, acc_dtype))
        # The writer's zero source for the output padding: one output page, zeroed once (the largest zero range of a
        # tile is three faces less one face row).
        cbs.append(_cb(CB_ZERO_PAGE, 1, out_page_size, out.dtype))
        if prod:
            # A product's identity is 1, not 0: slots past the chunk are filled from one tile row of x-format 1s
            # (written once by the reader), so they multiply their segments by 1.
            cbs.append(_cb(CB_IDENTITY_ROW, 1, _row0_row_bytes(in_page_size), x.dtype))

    # ---- Compile-time args (shape-derived extents and knobs; no addresses) ----
    # reader / writer: [cb, page_size, unit_stride, scan_tiles, block_units, block_scan, step_major,
    #                   TensorAccessorArgs..., (row split) exchange args]; step_major: stream_outer's in-block slot order
    # (s * units_valid + r)
    step_major = int(regime == REGIME_OUTER)
    reader_ct_args = [CB_INPUT_TILES, in_page_size, unit_stride, scan_tiles, block_units, block_scan, step_major]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer_ct_args = [CB_OUTPUT_TILES, out_page_size, unit_stride, scan_tiles, block_units, block_scan, step_major]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    if row_split:
        # reader (the whole exchange: band export, gather, multicast): [cb_state_band, cb_totals_gather, bands-arrived
        # semaphore, bands gathered (K - 1), band bytes]
        reader_ct_args.extend([CB_STATE_BAND, CB_TOTALS_GATHER, SEM_BANDS_ARRIVED, num_chunks - 1, BAND_BYTES])
    if compact:
        # writer: [cb_zero_page, valid columns of x's last tile (zeroed past them in its row 0), the padding's claim
        # words (front, back)]
        # writer: [cb_zero_page, the flags (reserved, landed, exch_done), cb_input_tiles, its ring depth in blocks,
        # pad_after_exchange, TensorAccessorArgs(x)...] (its share of the row-0 reads, then its padding run)
        # pad_after_exchange: a DRAM output's padding waits for the exchange (the reads must not queue behind it); an L1
        # output's goes out at once (carve-out, measured: (1, 151936) L1 21.8 us -> 34.2 with the wait).
        pad_after_exchange = int(out.memory_config().buffer_type == ttnn.BufferType.DRAM)
        writer_ct_args.extend([CB_ZERO_PAGE, SEM_R0_RESERVED, SEM_R0_LANDED, SEM_R0_EXCH_DONE, CB_INPUT_TILES, CB_DEPTH])
        writer_ct_args.append(pad_after_exchange)
        writer_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        # reader: [the bits slots past the chunk are filled with (the op's identity in x's format: 0 for a sum, the
        # loopback zero path; 1.0f / int 1 for a product), cb_identity_row, the flags (reserved, landed, exch_done),
        # then the result rows: cb_output_tiles, out page size, valid columns of x's last tile (zeroed past them in its
        # row 0), cb_zero_page (the writer's, for an L1 output's reader share of the padding), TensorAccessorArgs(out)]
        assert in_page_size == out_page_size, "row0_compact: 32-bit x and result (the writer reads x at the out page)"
        reader_ct_args.extend([_identity_bits(op, x.dtype), CB_IDENTITY_ROW])
        reader_ct_args.extend([SEM_R0_RESERVED, SEM_R0_LANDED, SEM_R0_EXCH_DONE])
        reader_ct_args.extend([CB_OUTPUT_TILES, out_page_size, w_tail, CB_ZERO_PAGE])
        reader_ct_args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    if alt_read or alt_write:
        # Both-NoC dataflow (ALT_NOC_DATAFLOW): each DM kernel also moves the other tensor's alt blocks.
        # reader: [alt_read_period, alt_write_period, cb_output_alt, out page size, TensorAccessorArgs(out)...]
        reader_ct_args.extend([alt_read_period, alt_write_period, CB_OUTPUT_ALT, out_page_size])
        reader_ct_args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        # writer: [alt_read_period, alt_write_period, cb_input_alt, x page size, TensorAccessorArgs(x)...]
        writer_ct_args.extend([alt_read_period, alt_write_period, CB_INPUT_ALT, in_page_size])
        writer_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    # compute: [cb_in, cb_out, block_units, block_scan, w_tail, h_tail, regime, cb_carry_hi, cb_carry_lo,
    #           cb_local_prefix, cb_state_band, cb_totals_gather, bands per gather tile, x_via_srca, round_input,
    #           round_output, int_scan, x_int_to_float, x_float_to_int, narrow, row0_compact, cb_lane_offsets, op_prod,
    #           cb_input_alt, alt_read_period, cb_output_alt, alt_write_period]
    # row0_compact: compute sees no padding (tails = TILE), see `compact` above.
    compute_ct_args = [
        CB_INPUT_TILES,
        CB_OUTPUT_TILES,
        block_units,
        block_scan,
        TILE if compact else w_tail,
        TILE if compact else h_tail,
        regime,
        CB_CARRY_HI,
        CB_CARRY_LO,
        CB_LOCAL_PREFIX,
        CB_STATE_BAND,
        CB_TOTALS_GATHER,
        bands_per_tile,
        int(x_via_srca),
        int(round_input),
        int(round_output),
        int(int_result),
        int(x_int_to_float),
        int(x_float_to_int),
        narrow,
        int(compact),
        CB_LANE_OFFSETS,
        int(prod),
        CB_INPUT_ALT,
        alt_read_period,
        CB_OUTPUT_ALT,
        alt_write_period,
    ]

    # ---- Runtime args: per-core unit range and scan range ----
    # compute also gets where its edges are:
    # - stream_rows / stream_columns / row split: [core_units, core_s, s_edge_pos, unit_period, unit_phase0] — the scan
    #   position of x's last tile along the scan within this core's range (W edge for rows, H edge for columns; ~0 when
    #   the range stops short of it), and the period / phase of the unit edge (rows of tiles per matrix for rows: H
    #   edge; tiles per row of tiles for columns: W edge). Row split adds [chunk index k, gather tiles to fold, 1 when
    #   the chunk exports its band (k < K - 1)].
    # - stream_outer: [core_units, D, w_tiles, h_tiles, first position's tile index within its matrix].
    # reader / writer: [addr, start_unit, core_units, start_s, core_s, issue rotation (bank stagger; 0 = plain order)];
    # row split, reader adds [k, gather tiles, root's virtual NoC x, y, 1 when the chunk exports its band] (the root =
    # chunk 0 of the row). row0_compact: core_s stays the chunk's tiles for the reader / writer (they walk its tiles'
    # row 0); compute's core_s is its compacted pages.
    # Bank stagger: issue rotation per core, so that its first page lands on bank (core index % num_banks).
    def _num_banks(t):
        return ttnn.get_memory_view(device, t.memory_config().buffer_type).num_banks

    x_banks, out_banks = _num_banks(x), _num_banks(out)
    stagger = row_split and BANK_STAGGER

    pad_runs = _row0_pad_runs(device, cores, out) if compact else None

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    x_addr = x.buffer_address()
    out_addr = out.buffer_address()
    unit_period = w_tiles if regime == REGIME_COLUMNS else h_tiles
    for i, core in enumerate(cores):
        start_unit, core_units, start_s, core_s, k = assignments[i]
        first_page = start_unit * scan_tiles + start_s  # the row split's first page (unit_stride 1)
        x_rot = (i - first_page) % x_banks if stagger else 0
        out_rot = (i - first_page) % out_banks if stagger else 0
        reader_rt[core.x][core.y] = [x_addr, start_unit, core_units, start_s, core_s, x_rot]
        writer_rt[core.x][core.y] = [out_addr, start_unit, core_units, start_s, core_s, out_rot]
        if regime == REGIME_OUTER:
            compute_rt[core.x][core.y] = [core_units, scan_tiles, w_tiles, h_tiles, start_unit % (w_tiles * h_tiles)]
        else:
            s_edge_pos = scan_tiles - 1 - start_s if start_s + core_s == scan_tiles else _NO_EDGE
            compute_s = -(-core_s // rows_per_page)  # row0_compact: the chunk's compacted pages
            compute_rt[core.x][core.y] = [core_units, compute_s, s_edge_pos, unit_period, start_unit % unit_period]
        if row_split:
            gather_tiles = -(-k // bands_per_tile)  # tiles holding bands 0..k-1 (0 on the root)
            root = device.worker_core_from_logical_core(cores[i - k])
            exports_band = int(k + 1 < num_chunks)
            reader_rt[core.x][core.y].extend([k, gather_tiles, root.x, root.y, exports_band])
            if alt_read or alt_write:  # the other tensor's address: the reader writes out, the writer reads x
                reader_rt[core.x][core.y].append(out_addr)
                writer_rt[core.x][core.y].append(x_addr)
            if compact:  # the reader writes the result rows; the writer reads x (face-1 rows) and pads its run
                reader_rt[core.x][core.y].extend([out_addr, *pad_runs[i][1]])
                writer_rt[core.x][core.y].extend([x_addr, *pad_runs[i][0]])
            compute_rt[core.x][core.y].extend([k, gather_tiles, exports_band])

    # Row split: the bands are a dataflow exchange compiled only into the split's reader / writer (ROW_SPLIT_EXCHANGE).
    dm_defines = [("ROW_SPLIT_EXCHANGE", "1")] if row_split else []
    if compact:  # the row-0 dataflow (compacting reads, zero-padding writes) is compiled in only where it is used
        dm_defines.append(("ROW0_COMPACT", "1"))
    if stagger:  # the per-core issue rotation is compiled in only where it is used
        dm_defines.append(("ISSUE_ROTATION", "1"))
    if alt_read or alt_write:  # the both-NoC dataflow is compiled in only where it is used
        dm_defines.append(("ALT_NOC_DATAFLOW", "1"))
    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_cumsum_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        defines=dm_defines,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_cumsum_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        defines=dm_defines,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )

    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=FP32_DEST_ACC_EN,
        math_approx_mode=False,
        dst_full_sync_en=DST_FULL_SYNC_EN,
    )
    # float32 and int32 x unpack straight into the 32-bit DEST (bypasses srcA's 19 bits; int32 bits unchanged); so do the
    # stream_outer carry tiles and the row split's local prefix and gathered bands (float32 or int32). Assign the whole
    # list once.
    # Init ownership: the stream_rows / stream_columns / row split compute kernels emit copy_init and then the scan
    # element's init ONCE per pass; the row scan's transpose_dest_init overwrites the math MOP copy_init programmed. That
    # is correct while the copy is a 32-bit unpack-to-dest copy_tile, which runs no math MOP. bfloat16 x goes through
    # srcA (the tag would not apply to a 16-bit format anyway), so its row-scan stages re-own the inits per tile in the
    # kernel (RowScanStage, kReownInits): transpose_dest_init before the scan, the datacopy init restored after it.
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CB_MODES
    if x.dtype in (ttnn.float32, ttnn.int32):
        modes[CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
    modes[CB_INPUT_ALT] = modes[CB_INPUT_TILES]  # the alt read blocks unpack exactly as cb_input_tiles'
    if regime == REGIME_OUTER:
        modes[CB_CARRY_HI] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if not single_carry:
            modes[CB_CARRY_LO] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if row_split:
        modes[CB_LOCAL_PREFIX] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[CB_TOTALS_GATHER] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if compact:
        modes[CB_LANE_OFFSETS] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_config.unpack_to_dest_mode = modes

    compute_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_cumsum_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=compute_ct_args,
        runtime_args=compute_rt,
        config=compute_config,
    )

    if not row_split:
        return ttnn.ProgramDescriptor(kernels=[reader_kernel, writer_kernel, compute_kernel], semaphores=[], cbs=cbs)

    # ---- Row split exchange: the root's band-arrival counter + one multicast channel per row (group of K cores) ----
    # Each row's K cores are consecutive in the row-major core order, which is how Mcast partitions its receivers; the
    # group's first core (chunk 0) is the fixed sender. No pre-handshake: a receiver's landing region (its gather CB)
    # is untouched until the data arrives, and the program launch initializes every core's semaphores first.
    semaphores = [ttnn.SemaphoreDescriptor(id=SEM_BANDS_ARRIVED, core_ranges=all_cores, initial_value=0)]
    if compact:  # the read split's and the exchange's flag words, 0 at every launch
        for sem_id in (SEM_R0_RESERVED, SEM_R0_LANDED, SEM_R0_EXCH_DONE):
            semaphores.append(ttnn.SemaphoreDescriptor(id=sem_id, core_ranges=all_cores, initial_value=0))
    descriptor = ttnn.ProgramDescriptor(semaphores=semaphores, cbs=cbs)
    mcast = ttnn.Mcast(
        device,
        ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=False),  # the reader's NoC (ReaderConfigDescriptor)
        all_cores,
        num_chunks,
        ttnn.McastFixedSenderConfig(sender_index=0),
    )
    mcast.attach(descriptor, "bands_mcast", [reader_kernel], SEM_MCAST_BASE)
    assert mcast.next_semaphore_id() <= SEM_R0_RESERVED, "the multicast's semaphores overlap row0_compact's flag words"
    descriptor.kernels = [reader_kernel, writer_kernel, compute_kernel]
    return descriptor

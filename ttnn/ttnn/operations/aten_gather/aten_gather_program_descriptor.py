# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_gather — ProgramDescriptors of the built regimes (op_design.md, Blocking Model).

Topology (every regime): a reader (NCRISC, NoC0) and a writer (BRISC, NoC1) per core, NO compute kernel (bits never
pass the unpacker / packer). row_gather on large read-dominated shapes swaps the two NoCs on the rectangle's east half
(READ_NOC_SPLIT: a second kernel range per RISC, same sources). Work is split output-stationary: the output tiles are split in contiguous ranges across
one rectangle of cores (row-wise, `_rectangle_and_assignment`). Each regime is its own reader / writer pair:

  row_gather   (embedding; index_select along rows) units (matrix, tile_row, tile_col) row-major; a segment is this
               core's tiles of one output tile row of one matrix, sharing one ids read and one row resolution.
    reader:  fetch_ids_block -> resolve_rows_block -> gather_rows_block   (ids DRAM -> cb_ids; x DRAM -> cb_staging)
             -> place_rows_block (its share of each page's rows)          (cb_staging -> cb_output_tiles)
    writer:  place_rows_block (the other rows) -> store_tiles_block        (cb_staging -> cb_output_tiles -> output)
  tile_gather  (index_select along an outer dim) units (p, qt, k) with the index position k innermost; a block is this
               core's positions of one tile position inside one index tile; equal entries share one staged tile.
    reader:  fetch_ids_block -> group_block -> stage_tiles_block           (ids -> cb_ids; x tiles -> cb_tiles)
    writer:  store_tiles_block                                              (cb_tiles -> every repeating output page)
  col_select   (index_select along the last dim) units as row_gather; per output tile the distinct source tiles of its
               columns are staged (deduped within a block of the tile row) and elements copied by RISC loads / stores.
    reader:  fetch_ids_block -> stage_block -> copy_block                   (ids -> cb_ids; x -> cb_x_slots -> cb_out)
    writer:  store_tiles_block (zero padding rows, whole-tile write)        (cb_out -> output)
  gather_*     (gather along cols / rows / an outer dim: R2) one reader / writer pair, the regime a CT arg; a block is
               this core's output tiles sharing one stage (cols: x's tile row; rows: x's tile column; outer: the A x tiles
               at one tile position), staged once per block; every element picked by its own index entry.
    reader:  stage_row_block -> fetch_index_block -> pick_block (faces 0/2) (x -> cb_stage; index -> cb_idx; -> cb_out)
    writer:  pick_block (faces 1/3) -> store_tiles_block                    (cb_stage, cb_idx -> cb_out -> output)

Every knob is defined once here (module constants, passed as CT args); the per-core range and the tensor geometry are
RT args (index values never leave the device, so a second call with new ids is a program-cache hit).
"""

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE_HEIGHT = 32
TILE_WIDTH = 32
FACE_HEIGHT = 16
FACE_WIDTH = 16

# ---- streaming-quantum and buffer-depth knobs (op_design.md "Buffer-depth knobs") ----
# A cb_staging page carries the row spans of STAGING_ROWS consecutive rows of one output tile (one transaction id per
# page): the reader retires a page as soon as ITS reads land and the writer moves those rows while the tile's later
# pages are still in flight, so only the last page's moves trail the last read (TILE_HEIGHT = one page per tile).
# Measured (Qwen3 prefill, device kernel ns): 32 rows 15.0 us, 16 -> 14.8, 8 -> 14.5, 4 -> 15.6, 2 -> 17.6 (per-page
# handshake ~215 cycles vs the trailing moves of the last page).
STAGING_ROWS = 8
STAGING_PAGES_PER_TILE = -(-TILE_HEIGHT // STAGING_ROWS)
NOC_MAX_TRANSACTION_ID = 0xF  # trids 1..15; the reader tags each cb_ids page and each cb_staging page with its own id
IDS_DEPTH = 2  # cb_ids pages: the next segment's ids read is in flight while this segment's rows are read
# cb_staging pages: the row reads of two output tiles in flight per core, capped by the transaction-id ring (one trid
# per cb_ids page, per cb_staging page, and one for the reader's face-row moves)
STAGING_DEPTH = min(2 * STAGING_PAGES_PER_TILE, NOC_MAX_TRANSACTION_ID - IDS_DEPTH - 1)
# cb_output_tiles slots (reader -> writer): both RISCs assemble tile k+1 while tile k's DRAM write drains. The writer
# hands a slot back to the reader OUT_DEPTH - 1 tiles after issuing its write (each slot's write carries its own write
# trid on the writer's NoC, so only ITS write is waited for); 3 makes that wait free (the write was issued a whole tile
# earlier), 2 would stall the writer on the write it just issued.
OUT_DEPTH = 3
# split moves: of a full STAGING_ROWS page the reader (NCRISC, NoC0) moves the face rows of the first READER_MOVE_ROWS
# rows right after the page's reads land, the writer (BRISC, NoC1) the rest; a partial page splits in proportion
# (floor: a one-row page stays with the writer). One RISC issues a face-row move in ~34 cycles (command-buffer bound), so
# the moves trailing the last read halve. 0 = the writer moves every row.
READER_MOVE_ROWS = STAGING_ROWS // 2
# ids of a tile row with > 16 valid rows: two 64-B face-row reads (1) instead of one 1088-B span (0). The ids pages live
# in the DRAM banks that also serve x's spans, and the read phase is bound by those banks' request service.
IDS_SPLIT_READ = 1

# ---- mechanism caps ----
NOC_MAX_TRANSACTION_ID_COUNT = 255  # reads outstanding per trid: one staging page carries <= STAGING_ROWS reads
# A span must land in L1 congruent to its DRAM address mod this (Blackhole NOC_DRAM_READ_ALIGNMENT_BYTES = 64; it is
# also a multiple of Wormhole's 32 and of the 16-B L1 read rule, so one value serves every placement of x).
LANDING_ALIGN_BYTES = 64


def _align_up(v, a):
    return (v + a - 1) // a * a


HEADER_BYTES = _align_up(STAGING_ROWS * 4, LANDING_ALIGN_BYTES)  # uint32 landing offsets of the page's rows

assert 1 <= STAGING_ROWS <= TILE_HEIGHT
assert IDS_DEPTH >= 1 and STAGING_DEPTH >= 1 and OUT_DEPTH >= 1
assert IDS_DEPTH + STAGING_DEPTH + 2 <= NOC_MAX_TRANSACTION_ID, "one trid per cb_ids / cb_staging page + moves + table"
assert 2 <= OUT_DEPTH <= NOC_MAX_TRANSACTION_ID, "one write trid per cb_output_tiles slot (writer NoC); lazy pop"
assert 0 <= READER_MOVE_ROWS <= STAGING_ROWS
assert STAGING_ROWS <= NOC_MAX_TRANSACTION_ID_COUNT

# ---- tile_gather knobs ----
# cb_tiles pages: one staged source tile each (+ a 64-B header); the reads of up to TG_DEPTH tiles are in flight per
# core behind their own trids while the writer writes earlier pages.
TG_DEPTH = 8
TG_HEADER_BYTES = LANDING_ALIGN_BYTES  # {mask of the block positions the tile fills, output page of the block's k0}

# ---- col_select knobs ----
# CS_READ_AHEAD output tiles have their source reads in flight while the reader copies the current one.
CS_READ_AHEAD = 1
# a block (run of a core's output tiles of one tile row) holds at most CS_BLOCK_SLOTS distinct source tiles; a source
# staged for an earlier tile of the block is not re-read. One output tile may need 32 distinct tiles.
CS_BLOCK_SLOTS = 32
# reader-private ring of x tiles (dedup stage): the tiles not yet copied span at most CS_READ_AHEAD + 1 blocks, + one
# block a slower picker may still read (Perf 2 I7: the reader waits every picker's done count before overwriting)
CS_X_SLOTS = (CS_READ_AHEAD + 2) * CS_BLOCK_SLOTS
CS_DEDUP_BUCKETS = 2 * CS_BLOCK_SLOTS  # open-addressing table on the reader's stack, load <= 1/2
CS_OUT_DEPTH = 2  # cb_out pages: the reader copies tile k + 1 while the writer writes tile k

# ---- gather knobs (R2: gather_cols_staged_row, gather_rows, gather_outer) ----
GA_IDX_DEPTH = 3  # cb_idx pages: index tiles k + 1, k + 2 on the wire while tile k is picked (one trid each)
GA_STAGE_DEPTH = 2  # cb_stage pages at most: the next block's stage on the wire while this block is picked
GA_OUT_DEPTH = 2  # cb_out pages: the RISCs pick tile k + 1 while tile k's write drains
GA_WRITER_PICKS = 1  # the writer picks too: staged, its pick_rows range [cum[0], cum[1]); direct, face column 1
# Elements of a face row picked per batch (their index loads issued back to back, then the clamps and addresses, then
# the element loads, then the stores): a divisor of 16. Measured on attn_topk / sort_values: changelog R2.
GA_PICK_BATCH = 16
# fetch_index_block (R5): an index tile with at most this many valid rows (<= 16) is read as its two valid face-row runs
# (face 0 / face 1 rows 0..vr-1: 2 reads of vr * 64 B) instead of one span (face 0 whole + face 1 rows 0..vr-1: one read
# of 1024 + vr * 64 B). 0 = always the span. Measured flat on topp_sort (1 valid row: 8 vs 0, with and without sparse
# writes: 108.9 / 110.0 vs 109.0 / 110.3 us, 80.9 / 79.9 vs 80.2 / 80.0 us), so parked at 0 (byte-identical).
GA_IDX_FACE_ROWS_MAX = 0
# sparse writes (R5): when every output tile has the same vr <= GA_SPARSE_WRITES_MAX_ROWS valid rows (one output tile
# row per output matrix; its padding is at least half the tile), the writer writes each tile's padding rows to DRAM
# from one zeroed source (cb_out page 0's padding rows, never picked into) while the stage is in flight, and only the
# valid rows after the picks (2 writes each, no per-tile zeroing). 0 = whole-tile writes with per-tile zeroing.
# Measured (device ns, medians of 5 where noted): topp_sort 109.4 -> 80.3 us; (1, 32768) f32 27.4 -> 19.8 us; (1, 8192)
# bf16 14.4 -> 13.1; last_token f32 5.79 -> 5.57 (med 5), bf16 3.85 -> 3.90 (med 5, +1.3 %: noise band).
GA_SPARSE_WRITES = 1
GA_SPARSE_WRITES_MAX_ROWS = FACE_HEIGHT
# A block's stage is resident in L1 (the staged regimes); a stage larger than this is the deferred streamed regime.
RESIDENT_BUDGET_BYTES = 1 << 20
MAX_MAP_DIMS = 6  # leading dims of a rank <= 8 tensor (gather_common.hpp MixedRadixMap)
GEOMETRY_WORDS = 12 + 4 * MAX_MAP_DIMS  # gather_common.hpp Geometry::WORDS (the shared RT args of both kernels)
# gather_cols_shared_row (R5): stage_row_block's shared realization. When ONE x tile row feeds every core of the
# rectangle (one output tile row of one output matrix, split over >= 2 cores), each core reads only 1/P of the row's
# (tile half, tile) units from DRAM, the slices are gathered on one root core (unicast writes + a count on the root's
# GA_GATHER_SEM) and the root multicasts the whole row once (ttnn.Mcast, fixed sender, no handshake), so x's valid face
# rows cross DRAM once instead of once per core; pick_block and the writer are unchanged. 0 = every owning core stages
# the row itself (the staged realization). Admitted only when the staged realization would re-read at least
# GA_SHARED_ROW_MIN_REREAD_BYTES beyond one copy ((P - 1) * stage_bytes; below it the per-core reads are cheaper than the
# share's sync). Measured (device ns, medians of 5): (32, 128) bf16 on 4 cores (24 KiB re-read) staged 7.70 / shared
# 8.27 us; (32, 256) 112 KiB 8.30 / 8.71; (1, 512) f32 480 KiB 2.96 / 3.69; (32, 512) 480 KiB 9.13 / 9.26; (32, 1024)
# 1.9 MiB 13.94 / 10.35; (1, 2048) f32 8 MiB 15.27 / 6.76; (1, 8192) bf16 58.7 / 14.4; topp_sort 1949 / 108.7 (without
# sparse writes). Topology: every core multicasting its own slice to the rectangle measured 572 us on topp_sort (the
# multicasts reserve one path and serialize badly: one at a time 221 us, 2 / 5 / 10 at a time 263 / 340 / ~530 us), so
# the row goes out as ONE multicast from the root (gather 1 k cycles, 607-KB multicast 13.6 k cycles).
GA_SHARED_ROW = 1
GA_SHARED_ROW_MIN_REREAD_BYTES = 1 << 20
GA_SHARED_ROW_ROOT = (0, 0)  # logical core of the rectangle that gathers the slices and multicasts the row
GA_GATHER_SEM = 0  # the root's slice counter; the stage_mcast channel's semaphores follow it
STAGE_MCAST = "stage_mcast"  # the reader's channel prefix (named CT args stage_mcast_ct_offset / _rt_offset)
GATHER_REGIMES = {"gather_cols_staged_row": 0, "gather_rows": 1, "gather_outer": 2}

assert IDS_DEPTH + TG_DEPTH <= NOC_MAX_TRANSACTION_ID, "tile_gather: one trid per cb_ids slot and per cb_tiles page"
assert GA_IDX_DEPTH + GA_STAGE_DEPTH <= NOC_MAX_TRANSACTION_ID, "gather: one trid per cb_idx and per cb_stage page"
assert GA_STAGE_DEPTH in (1, 2) and GA_IDX_DEPTH >= 1 and GA_OUT_DEPTH >= 1
assert GA_PICK_BATCH >= 1 and FACE_WIDTH % GA_PICK_BATCH == 0
assert 0 <= GA_IDX_FACE_ROWS_MAX <= FACE_HEIGHT
assert 1 <= GA_SPARSE_WRITES_MAX_ROWS < TILE_HEIGHT, "sparse writes need padding rows (vr < 32)"
assert IDS_DEPTH + CS_READ_AHEAD + 1 <= NOC_MAX_TRANSACTION_ID, "col_select: one trid per ids slot and per tile"
assert CS_BLOCK_SLOTS >= TILE_WIDTH and CS_X_SLOTS >= (CS_READ_AHEAD + 1) * CS_BLOCK_SLOTS
assert CS_DEDUP_BUCKETS & (CS_DEDUP_BUCKETS - 1) == 0 and CS_DEDUP_BUCKETS >= 2 * CS_BLOCK_SLOTS

# ---- CB indices (semantic names) ----
CB_IDS = 0  # ids span of the segment's ids tile (reader-private: resolved, then the slot is reused)
CB_STAGING = 1  # row_gather: header + STAGING_ROWS landing slots of row spans of one output tile (reader -> writer)
CB_OUTPUT_TILES = (
    2  # row_gather: assembly slots of output tiles (reader -> writer: both move rows in; NoC write source)
)
CB_TILES = 1  # tile_gather: header + one staged source tile (reader -> writer; the NoC write source)
CB_X_SLOTS = 1  # col_select: ring of staged x tiles (reader-private: the RISC copy source)
CB_OUT = 2  # col_select: assembled output tiles (reader -> writer; the NoC write source)
CB_GA_IDX = 0  # gather: index tiles at the output positions (reader -> writer; both RISCs pick from them)
CB_GA_STAGE = 1  # gather: the block's staged x (reader -> writer; both RISCs pick from it)
CB_GA_OUT = 2  # gather: output tiles (reader picks faces 0 / 2, writer faces 1 / 3; the NoC write source)


def core_rectangle(num_tiles, grid, narrow=False):
    """The widest (narrow: the narrowest) rectangle of the most cores, at most min(num_tiles, grid.x * grid.y)."""
    p_max = min(num_tiles, grid.x * grid.y)
    best = (1, 1)
    for gy in range(1, grid.y + 1):
        gx = min(grid.x, p_max // gy)
        width = -gx if narrow else gx
        if gx >= 1 and (gx * gy, width) > (best[0] * best[1], -best[0] if narrow else best[0]):
            best = (gx, gy)
    return best  # wide: 32 -> 8x4, 48 -> 8x6, 16 -> 8x2, >=110 -> 11x10; narrow: 32 -> 4x8, 48 -> 6x8, 16 -> 2x8


# Which end of the rectangle the contiguous ranges start from. On Blackhole the DRAM read responses (NoC0) reach the
# worker rows in order of their physical row, bottom first: measured on Qwen3 prefill, a one-tile core's reads complete
# at ~4.5k cycles in the bottom row and ~16k in the top row. split_work_to_cores gives the remainder's extra tile to
# the first cores of the walk, so the walk starts at the bottom row (rows bottom-up, x ascending: still contiguous
# row-wise ranges). Measured: prefill 14.6 -> 14.0 us (median of 3 vs 3 + 3 single runs); no change where every core
# owns the same count.
ASSIGN_ROWS_BOTTOM_UP = True


# noc_placement (R3, row_gather): with every reader on NoC0 and every writer on NoC1, a read-dominated shape (each
# valid output row costs a 544-B span read, each output tile one 2-KiB write) loads NoC0 ~8x more than NoC1, and the
# read phase is bound by NoC0's delivery, not by the DRAM banks: its service order starves whole regions (the west
# columns / top rows finished last, ~1.5k cycles after their banks' other tiles). With the split, the readers of the
# rectangle's east ceil(gx / 2) columns issue on NoC1 and their writers on NoC0 (each NoC still serves one RISC per core,
# as dedicated-NoC mode requires); the west floor(gx / 2) columns keep reader NoC0 / writer NoC1. Same kernel sources: a
# second kernel range per RISC (compiled with the other NOC_INDEX), which costs ~0.5 us of dispatch per call.
# Measured (device ns: A/B in one session, medians; per call: 20 calls per replayed trace):
#   Qwen3 prefill 13756 -> 9806 ns device, 13.80 -> 10.33 us per call (east 5 / 7 columns 10753 / 10571 ns; west half on
#   NoC1 10200; alternate columns 10486; checkerboard 13102; top half of the rows 11189); OPT positions 190 -> 132 us;
#   ids (1, 96) 11.18 -> 8.57 us per call; (4, 32) 15.23 -> 10.82; kv_select_rows 6.40 -> 5.97.
# It is kept off where it loses (per call):
#   - few spans (launch cost > gain): decode 2.80 -> 3.34 us, D = 128 with 1024 spans 5.40 -> 5.54 (2048: 7.87 -> 6.25);
#   - write-heavy tiles (< NOC_SPLIT_MIN_ROWS valid rows: the split also moves half the writes onto NoC0): ids (4, 8)
#     5.62 -> 6.12, (16, 1) 7.02 -> 8.60;
#   - x's DRAM banks partitioned between the halves (tile column % banks fixed per rectangle column, as RoBERTa's 24
#     tile columns on 8 rectangle columns): 5304 -> 5996 ns.
READ_NOC_SPLIT = 1
# With the split, hand the remainder's extra tiles to the earliest-served cores of both halves (_work_assignment): the
# final prefill timeline's last core was a two-tile core in the east half's bottom row (NoC1 serves it last). Measured
# flat (prefill 9950 -> 10104 ns, A/B median of 9: noise), so parked at 0 (the bottom-up walk) as a live knob.
SPLIT_AWARE_WALK = 0
NOC_SPLIT_MIN_SPANS = 1280  # span reads per call (break-even between 1024 and 1472 on the shapes above)
NOC_SPLIT_MIN_ROWS = 16  # mean valid rows per output tile (read bytes >= ~4x the write bytes)

# column-resident realization (Perf 1, row_gather; kernels/row_gather_column.{hpp,cpp}, graduated from
# perf_experiments/opt_column_resident variant ts_mcast). The span realization reads one 544-B span per (selected row,
# table tile column): 8.5x the 64 useful bytes — OPT positions (2048 ids into a (2050, 1024) table) read 35.6 MB and sat
# at the chip's DRAM rate (~134 us at the measured ~296 GB/s). Here the output tiles are walked column-major by KEY (one
# x tile column), the cores are grouped per key in rectangles (one key per group), the group's root reads the table's
# tile column whole (x_tile_rows 2-KiB reads, COL_MC_CHUNKS chunks) and multicasts each landed chunk to its group, and
# every selected row is placed from L1 (two self-aimed face-row moves) — DRAM reads ~one copy of the table. Both RISCs
# assemble and write their own tiles (no per-tile handshake). It replaced R4's resident_table (a whole small table per
# core: every shape that predicate admitted has reuse >= 4 x cores here).
# It is row_gather's realization except the carve-out _span_rows (host, exact, from shapes and the grid):
#   measured regression  reuse (selected rows per table tile row of a key) < COL_MIN_REUSE: rotary_dim80 (0.23) 0.87x,
#                        64 ids into OPT's table (0.98) 0.49x; at >= 2.9 every measured bf16 cell is flat or wins.
#                        4-byte dtypes read their rows unamplified on the span side (direct 64-B face rows), so they
#                        need reuse >= COL_MIN_REUSE_4B: roberta float32 (2.94) measured 0.96x (6966 vs 6712 ns, A/B
#                        medians of 7); kv_select_rows float32 (23) 1.94x, opt_positions float32 (31.5) 3.25x;
#   inexpressible        a column over COL_BUDGET_BYTES of L1 (Qwen3 9.7 MB, CLIP 3.1 MB), over 255 tile rows (one trid's
#                        outstanding reads), or keys that do not fit the grid as one-key groups.
# Measured (Blackhole p150b, device ns, Perf 1 I2; spans -> column): opt_positions bf16 134199 -> 35959 (3.73x), f32 /
# int32 3.25x; kv_select_rows bf16 1.61x, f32 1.94x; t5_bias 18747 -> 10363 (1.81x vs resident_table); roberta bf16
# 1.18x, f32 / int32 -3.4 % / -2.2 % (medians of 4-5: edge of the noise band); 256 ids into OPT's table 1.04x.
COL_MIN_REUSE = 2
COL_MIN_REUSE_4B = 4  # just above the last measured 4-byte loser (2.94); untested between it and 23
COL_BUDGET_BYTES = 640 * 1024  # resident column bytes per core
COL_IDS_BATCH = 16  # tiles whose ids are read / resolved per batch per RISC (the first batch under the column load)
COL_OUT_DEPTH = 3  # output slots per RISC
COL_MC_CHUNKS = 4  # the root's column load in chunks, each multicast as soon as it lands
COL_LOADER_NC_FRAC = 0.4  # a loading core's NCRISC share of its tiles (it also issues the column / the multicast)
CB_COL_IDS = 0  # this RISC's ids batches (2 halves of COL_IDS_BATCH tile rows' ids) + the semaphore source word
CB_COL_TABLE = 1  # the resident table tile column
CB_COL_OUT = 2  # both RISCs' output slot rings
CB_COL_SRC = 3  # both RISCs' resolved row sources (L1 addresses in the column)
SEM_COL = 0  # the group's column-resident flag

# direct reads (R4, row_gather): no staging — each output row's two face-row parts (only the valid columns' bytes) are
# read straight into the output slot, so neither the span's other 15 rows nor the face-row moves are paid. Legal where
# the source is congruent with the slot row: from DRAM for 4-byte dtypes (a 64-B face row always sits at 0 mod 64; bf16's 32-B rows would not: the rejected
# row_gather_direct32). One knob per source (op_design.md perf lamp "4-byte dtypes"). Measured (float32, device ns,
# in-session A/B medians of 7, span -> direct): prefill-shaped (32768, 1024) x (1, 128) 14873 -> 14031, RoBERTa 7074 ->
# 6661, OPT positions 213.9 -> 199.8 us, batched_decode 2029 -> 1879, kv_select_rows 7485 -> 7217; T5 bias (bf16,
# resident) 24132 -> 18136 (DRAM spans: 178653). Direct keeps out_reader_window = 2 tiles in flight per core whatever
# OUT_DEPTH (the writer's lagged pop): OUT_DEPTH 4 / 6 measured flat on the prefill shape.
DIRECT_READS_4B = 1

# ids_broadcast (R6, row_gather): fetch_ids_block's broadcast realization. The ids of a tile row are reuse-shared along
# the tile columns (every core of the tile row reads the same <= 32 ids), and the FIRST segment's ids read is the first
# dependent DRAM round trip of every core (the later segments' ids are prefetched IDS_DEPTH ahead, off the critical
# path). With the broadcast, one root core reads the first-segment ids of the leading `keys` output tile rows (every
# core's first segment starts in one of them) — two 64-B face rows per key, ids_key_bytes apart in cb_ids slot 0 — and
# multicasts them once to the rectangle (ttnn.Mcast, fixed sender, no handshake: slot 0 is written once per call);
# every other core waits for it instead of reading DRAM. The channel is attached to every rectangle of >= 2 cores (one
# program per rectangle whatever the shape: the cache-hit property of the RT-arg geometry) and a call uses it when its
# RT arg ids_keys > 0: admitted (host, exact) when the keys fit one cb_ids page and each key is shared by at least
# IDS_BCAST_MIN_CORES_PER_KEY cores. 0 = no channel (attach_absent_mcast: the receive / send code compiles out), every
# core reads its own ids.
# Measured (Blackhole p150b, in-session A/B medians of 9, device ns; per call in a replayed trace, 20 calls per trace):
#   Qwen3 prefill  off 9956 / on 10745 (+7.9 %; root at logical (4, 1), an early-launching NoC0 core: 10521, +5.7 %);
#                  per call 10.33 / 11.15-11.27 us
#   Qwen3 decode   off 2164 / on 2227 (+2.9 %; root (4, 1): 2430); per call 2.80 / 2.81 us
# Why (per-core zone timeline, prefill, cycles from the first kernel start): per-core reads land at median 1220 / max
# 1660 (220 requests of 64 B on 4 banks: only ~400 cycles of queueing between the median and the last core); with the
# broadcast the root issues its 8 key reads only after its own late launch (the rectangle's corner starts ~250 cycles
# after the median core) plus ~500 cycles of read issue, and the multicast then reaches the 11 x 10 rectangle 450-1000
# cycles after the send (~130 cycles more per column) — ids land at median ~2070 / max ~2400. The multicast's delivery
# tail alone exceeds the contention it removes, and the requests it saves never compete with x's spans (the ids land
# before any span is issued). Parked off as a live knob.
IDS_BROADCAST = 0
IDS_BCAST_MIN_CORES_PER_KEY = 4
# The root: the logical core (IDS_BCAST_ROOT_X, IDS_BCAST_ROOT_Y) clamped into the rectangle's NoC0 reader columns (the
# west half under the NoC read split): the multicast leaves on the root's reader NoC.
IDS_BCAST_ROOT_X = 0
IDS_BCAST_ROOT_Y = 0
IDS_MCAST = "ids_mcast"  # the row_gather reader's channel prefix (named CT args ids_mcast_ct_offset / _rt_offset)
IDS_MCAST_FIRST_SEM = 0  # row_gather has no other semaphore

# decode_sparse_write (R7, row_gather): on a one-tile-row output whose tiles hold few valid rows (Qwen3 decode: one row
# per tile, one tile per core) the chain ids read -> span read -> local face-row move -> whole-tile write is fully
# dependent, and the move plus the 2-KiB write trailed the span by ~765 cycles per core (zones: move 210, write issue
# 137, write ack 331). With the sparse write the READER writes each valid row's two face rows straight from its landed
# span to the output page (2 face-row writes, 16-B congruent; the write command buffer is programmed before the span
# wait; no cb_staging handshake, no loopback move) and the WRITER writes every tile's padding rows (padding_row_ranges)
# from MEM_ZEROS at kernel start, while the ids are in flight (cb_output_tiles is not allocated). Admitted (host,
# exact, compile time) for staged spans (not direct), an aligned width (partial face-row tails would need RISC zero
# stores after the write), and outputs of a single tile row of <= SPARSE_WRITE_MAX_ROWS rows per matrix (the design
# lamp: <= 1 valid row). 0 disables it (staged moves + whole-tile writes, as R6).
# SPARSE_RECT: the rectangle of the sparse_write programs (_rectangle_and_assignment placement; every other program
# keeps 0, the widest at the grid origin). On Blackhole p150b the cores launch from the grid's middle columns outward
# (median NCRISC start after the first core: physical x = 6 / 11 at 0-135 cycles, x = 1 / 2 at 480-600), and a
# decode-shaped call is one dependent chain per core, so its wall is the latest-launched core's chain: the narrowest
# rectangle with its columns centred cuts the launch skew 590 -> 270 cycles (its chains run ~80 cycles longer: 8 cores
# per column share the column's NoC links).
# Measured (Qwen3 decode, device kernel ns, in-session A/B medians of 15): sparse off 2147; sparse 8 x 4 at the origin
# 2022 (-5.8 %); 8 x 4 centred 1910 (-11.0 %); 4 x 8 centred 1847 (-14.0 %). Ablations (same session family): without
# the padding writes 1943 vs 2027 with them — ~3/4 of that is the ids page's DRAM bank, which also holds 4 output tiles'
# padding (skipping only those: 1965): the padding delays the late cores' ids reads by ~150 cycles.
SPARSE_WRITE = 1
SPARSE_WRITE_MAX_ROWS = 1
# The sparse_write programs' rectangle: 0 widest at the origin, 1 widest centred, 2 narrowest centred.
SPARSE_RECT = 2


def _ids_broadcast_keys(g, assignment):
    """row_gather's ids_broadcast predicate (host, exact, from shapes and the assignment): the number of leading output
    row tiles (keys) the root reads and multicasts — every core's first segment starts in one of them — or 0 when every
    core reads its own ids."""
    num_cores = len(assignment)
    if not IDS_BROADCAST or num_cores < 2:
        return 0
    assert all(n > 0 for _, _, n in assignment), "every core of the rectangle receives the broadcast"
    keys = 1 + max(first // g["tensor_col_tiles"] for _, first, _ in assignment)
    if keys * g["ids_key_bytes"] > g["ids_span_bytes"] or num_cores < IDS_BCAST_MIN_CORES_PER_KEY * keys:
        return 0
    return keys


def _sparse_write(g, direct):
    """row_gather's decode_sparse_write predicate (host, exact, compile time): 1 when the reader writes the valid rows
    from its landed spans and the writer only the padding rows."""
    return int(
        bool(SPARSE_WRITE) and not direct and g["last_cols"] == TILE_WIDTH and g["tensor_rows"] <= SPARSE_WRITE_MAX_ROWS
    )


def _split_read_nocs(device, x, g, assignment, gx, x0=0):
    """Whether row_gather's readers split over both NoCs (the east ceil(gx / 2) rectangle columns read on NoC1; the
    rectangle's columns are x0 .. x0 + gx - 1)."""
    spans = g["num_matrices"] * g["tensor_rows"] * g["tensor_col_tiles"]
    rows_per_tile = g["tensor_rows"] / g["tensor_row_tiles"]
    if not READ_NOC_SPLIT or gx < 2 or spans < NOC_SPLIT_MIN_SPANS or rows_per_tile < NOC_SPLIT_MIN_ROWS:
        return False
    if x.memory_config().buffer_type == ttnn.BufferType.DRAM:
        dram = device.dram_grid_size()
        num_banks = dram.x * dram.y
    else:
        grid = device.compute_with_storage_grid_size()
        num_banks = grid.x * grid.y
    if g["tensor_col_tiles"] % num_banks:
        return True  # a span's bank depends on its id: every bank is read through both NoCs
    # x page = m * x_matrix_pages + (v // 32) * tensor_col_tiles + c, all but c multiples of num_banks: bank c % banks
    west, east = set(), set()
    for core, first, n in assignment:
        for u in range(first, first + n):
            (west if core.x - x0 < gx // 2 else east).add(u % g["tensor_col_tiles"] % num_banks)
    return bool(west & east)


def _reader_writer_kernels(rect, reader, writer, split_read_nocs=False):
    """KernelDescriptors of a reader (NCRISC) / writer (BRISC) pair over `rect` (gx columns from its start).

    reader / writer = (kernel file, CT args, RuntimeArgs over the rect). Without the split: one range, reader NoC0 /
    writer NoC1. With it (gx >= 2): the east ceil(gx / 2) columns form a second range with reader NoC1 / writer NoC0.
    """
    (box,) = rect.ranges()  # the rectangle box.start .. box.end
    x0, y0, x1, y1 = box.start.x, box.start.y, box.end.x, box.end.y
    gx = x1 - x0 + 1
    groups = [(rect, ttnn.NOC.NOC_0)]
    if split_read_nocs and gx >= 2:
        half = gx // 2
        groups = [
            (
                ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0 + half - 1, y1))]),
                ttnn.NOC.NOC_0,
            ),
            (
                ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0 + half, y0), ttnn.CoreCoord(x1, y1))]),
                ttnn.NOC.NOC_1,
            ),
        ]
    kernels = []
    for cores, reader_noc in groups:
        writer_noc = ttnn.NOC.NOC_1 if reader_noc == ttnn.NOC.NOC_0 else ttnn.NOC.NOC_0
        core_list = ttnn.corerange_to_cores(cores, None, True)
        for (source, ct_args, rt_args), processor, noc in (
            (reader, ttnn.DataMovementProcessor.RISCV_1, reader_noc),
            (writer, ttnn.DataMovementProcessor.RISCV_0, writer_noc),
        ):
            group_rt = ttnn.RuntimeArgs()
            for c in core_list:
                group_rt[c.x][c.y] = rt_args[c.x][c.y]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / source),
                    core_ranges=cores,
                    compile_time_args=ct_args,
                    runtime_args=group_rt,
                    config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc),
                )
            )
    return kernels


def _work_assignment(rect_cores, num_tiles, split_gx=0):
    """Contiguous output-tile ranges over the rectangle, row-wise: [(core, first_tile, num_tiles)].

    split_gx > 0: the readers of columns >= split_gx // 2 read on NoC1 (READ_NOC_SPLIT), whose service order is NoC0's
    mirrored (top rows first): the walk then takes the west half bottom-up and the east half top-down, interleaved by row
    rank, so the remainder's extra tiles go to the earliest-served cores of both halves (SPLIT_AWARE_WALK)."""
    _, _, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(rect_cores, num_tiles, row_wise=True)
    counts = []  # per-core tile counts in walk order: the larger group first
    for group, per_core in ((group_1, per_core_1), (group_2, per_core_2)):
        if per_core == 0:
            continue
        counts.extend([per_core] * len(ttnn.corerange_to_cores(group, None, True)))
    cores = ttnn.corerange_to_cores(rect_cores, None, True)  # row-wise
    if split_gx and SPLIT_AWARE_WALK:
        x0, y1 = min(c.x for c in cores), max(c.y for c in cores)
        cores = sorted(cores, key=lambda c: ((y1 - c.y) if c.x - x0 < split_gx // 2 else c.y, c.x))
    elif ASSIGN_ROWS_BOTTOM_UP:
        cores = sorted(cores, key=lambda c: (-c.y, c.x))
    assert len(cores) == len(counts), f"{len(cores)} cores vs {len(counts)} per-core counts"
    assignment = []
    first = 0
    for core, per_core in zip(cores, counts):
        assignment.append((core, first, per_core))
        first += per_core
    assert first == num_tiles, f"work split covers {first} of {num_tiles} tiles"
    return assignment


def _prod(dims):
    p = 1
    for v in dims:
        p *= v
    return p


def _tiles(n, tile):
    return (n + tile - 1) // tile


def _last_valid(n, tile):
    """Valid elements of the last tile along a dim of size n (tile when n is a multiple of it: aligned)."""
    return n - (_tiles(n, tile) - 1) * tile


def _dtype_geometry(x, index):
    """Face / tile geometry of x's dtype and of the int32 index (CT args of every regime)."""
    elem_bytes = x.element_size()
    g = {"elem_bytes": elem_bytes}
    g["face_row_bytes"] = FACE_WIDTH * elem_bytes
    g["face_bytes"] = FACE_HEIGHT * FACE_WIDTH * elem_bytes
    g["x_page_bytes"] = x.buffer_aligned_page_size()
    # ids geometry (index is int32): entry (b, t) of an index tile lives in face row b % 16 of face (b >= 16) * 2 +
    # (t >= 16): one face row holds 16 entries, the face 1 / 3 half of a row is ids_face_bytes further.
    index_elem_bytes = index.element_size()
    g["ids_face_row_bytes"] = FACE_WIDTH * index_elem_bytes
    g["ids_face_bytes"] = FACE_HEIGHT * FACE_WIDTH * index_elem_bytes
    g["ids_span_bytes"] = g["ids_face_bytes"] + g["ids_face_row_bytes"]
    g["ids_key_bytes"] = 2 * g["ids_face_row_bytes"]  # row_gather ids_broadcast: one key = a tile row's two face rows
    g["index_page_bytes"] = index.buffer_aligned_page_size()
    assert g["ids_span_bytes"] % LANDING_ALIGN_BYTES == 0, "ids slots must stay 64-B aligned"
    return g


def _row_gather_geometry(x, dim, index, output, mode):
    """The tensor geometry the row_gather kernels address.

    Output matrices m = 0..M-1 of `tensor_rows` rows each (each padded to whole tile rows on its own):
      embedding     ids (..., B, T) viewed as (L, B, T): output matrix m = ids row m (M = L * B), one table
                    (x_matrix_pages = 0); the ids of row m are row m % B of ids tile row (m // B, (m % B) // 32).
      index_select  along x's rows: output matrix m = x's matrix m (M = prod(x.shape[:-2])), every matrix shares the
                    1-D index (ids_rows = 1); x's matrix m starts at page m * x_tile_rows * tensor_col_tiles.
    """
    x_shape = list(x.shape)
    index_shape = list(index.shape)
    index_padded = list(index.padded_shape)
    g = _dtype_geometry(x, index)
    g["table_rows"] = x_shape[-2]  # V: the clamp bound (rows of x's matrix / the table)
    g["tensor_rows"] = index_shape[-1]  # T (embedding) / n (index_select): rows of every output matrix
    g["tensor_row_tiles"] = _tiles(g["tensor_rows"], TILE_HEIGHT)
    g["tensor_col_tiles"] = list(output.padded_shape)[-1] // TILE_WIDTH
    assert list(x.padded_shape)[-1] // TILE_WIDTH == g["tensor_col_tiles"], "x and output share the tile columns"
    g["last_cols"] = _last_valid(x_shape[-1], TILE_WIDTH)  # non_aligned: only these columns of the last tile move
    if mode == "embedding":
        g["num_matrices"] = _prod(index_shape[:-1])
        g["ids_rows"] = g["num_matrices"]
        g["x_matrix_pages"] = 0
    else:
        g["num_matrices"] = _prod(x_shape[:-2])
        g["ids_rows"] = 1
        g["x_matrix_pages"] = _tiles(x_shape[-2], TILE_HEIGHT) * g["tensor_col_tiles"]
    g["ids_b"] = index_shape[-2] if len(index_shape) >= 2 else 1
    g["ids_row_tiles"] = index_padded[-2] // TILE_HEIGHT
    g["ids_col_tiles"] = index_padded[-1] // TILE_WIDTH
    assert g["ids_row_tiles"] == _tiles(g["ids_b"], TILE_HEIGHT), f"index padded shape {index_padded}"
    assert g["ids_col_tiles"] == g["tensor_row_tiles"], f"index padded shape {index_padded}"
    g["num_tiles"] = output.buffer_num_pages()
    assert g["num_tiles"] == g["num_matrices"] * g["tensor_row_tiles"] * g["tensor_col_tiles"], (
        f"row_gather: {g['num_tiles']} output pages vs {g['num_matrices']} matrices x "
        f"{g['tensor_row_tiles']} x {g['tensor_col_tiles']} tiles"
    )

    # dtype geometry of x (CT): a table row is two face rows, face_bytes apart; one span covers both.
    g["span_bytes"] = g["face_bytes"] + g["face_row_bytes"]
    # A span lands at slot + (src_offset mod LANDING_ALIGN): the slot holds the span plus its largest landing shift.
    max_landing_shift = max(
        (half * 2 * g["face_bytes"] + r * g["face_row_bytes"]) % LANDING_ALIGN_BYTES
        for half in range(2)
        for r in range(FACE_HEIGHT)
    )
    g["slot_bytes"] = _align_up(g["span_bytes"] + max_landing_shift, LANDING_ALIGN_BYTES)
    g["tile_bytes"] = output.buffer_aligned_page_size()
    assert g["slot_bytes"] % LANDING_ALIGN_BYTES == 0, "slot_bytes keeps every landing slot 64-B aligned"
    assert HEADER_BYTES % LANDING_ALIGN_BYTES == 0
    return g


def _rectangle_and_assignment(device, num_tiles, placement=0):
    """One rectangle of cores sized to the output tiles, and its contiguous row-wise ranges.

    placement (row_gather sparse_write, SPARSE_RECT): 0 the widest rectangle at the grid's origin (every other regime);
    1 the widest with its columns centred in the grid; 2 the narrowest (tallest) with its columns centred."""
    grid = device.compute_with_storage_grid_size()
    gx, gy = core_rectangle(num_tiles, grid, narrow=placement == 2)
    x0 = (grid.x - gx + 1) // 2 if placement else 0
    rect = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, 0), ttnn.CoreCoord(x0 + gx - 1, gy - 1))])
    return rect, _work_assignment(rect, num_tiles)


def _cb(rect, index_, page_bytes, depth, dtype):
    """A CB of `depth` pages (capacities in depth knobs; pages from the dtype geometry, never a tensor dim)."""
    return ttnn.CBDescriptor(
        total_size=depth * page_bytes,
        core_ranges=rect,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index_, data_format=dtype, page_size=page_bytes)],
    )


def _row_gather_program_descriptor(x, dim, index, output, mode):
    device = x.device()
    g = _row_gather_geometry(x, dim, index, output, mode)
    grid = device.compute_with_storage_grid_size()
    _column_geometry(g, mode)
    if not _span_rows(g, grid):
        return _row_gather_column_program_descriptor(x, index, output, g)
    num_cores = _prod(core_rectangle(g["num_tiles"], grid))  # every placement holds this many cores
    direct = int(bool(DIRECT_READS_4B) and g["face_row_bytes"] % LANDING_ALIGN_BYTES == 0)
    sparse_write = _sparse_write(g, direct)
    rect, assignment = _rectangle_and_assignment(device, g["num_tiles"], SPARSE_RECT if sparse_write else 0)
    assert len(assignment) == num_cores
    (box,) = rect.ranges()
    x0, gx = box.start.x, box.end.x - box.start.x + 1
    split_read_nocs = _split_read_nocs(device, x, g, assignment, gx, x0)
    if split_read_nocs and SPLIT_AWARE_WALK:
        assignment = _work_assignment(rect, g["num_tiles"], split_gx=gx)
        split_read_nocs = _split_read_nocs(device, x, g, assignment, gx, x0)  # the same tiles, other cores: re-check
    ids_keys = _ids_broadcast_keys(g, assignment)

    staging_page_bytes = HEADER_BYTES + STAGING_ROWS * g["slot_bytes"]
    # split moves only where some page has a row for the reader (its first page: min(32, T, STAGING_ROWS) rows); else
    # 0, and the reader / writer compile without the cb_output_tiles handshake (decode: one valid row per tile). Direct
    # reads have no moves (the handshake is implied).
    first_page_rows = min(TILE_HEIGHT, g["tensor_rows"], STAGING_ROWS)
    reader_move_rows = READER_MOVE_ROWS if first_page_rows * READER_MOVE_ROWS // STAGING_ROWS >= 1 else 0
    if direct or sparse_write:
        reader_move_rows = 0
    cbs = [_cb(rect, CB_IDS, g["ids_span_bytes"], IDS_DEPTH, index.dtype)]
    if not sparse_write:  # sparse_write: the valid rows go out from cb_staging, the padding from MEM_ZEROS
        cbs.append(_cb(rect, CB_OUTPUT_TILES, g["tile_bytes"], OUT_DEPTH, output.dtype))
    if not direct:
        cbs.append(_cb(rect, CB_STAGING, staging_page_bytes, STAGING_DEPTH, x.dtype))

    # ---- reader (NCRISC / NoC0) ----
    reader_ct_args = [
        CB_IDS,
        CB_STAGING,
        IDS_DEPTH,
        STAGING_DEPTH,
        STAGING_ROWS,
        g["face_row_bytes"],
        g["face_bytes"],
        g["span_bytes"],
        g["slot_bytes"],
        HEADER_BYTES,
        LANDING_ALIGN_BYTES,
        g["ids_face_row_bytes"],
        g["ids_face_bytes"],
        g["ids_span_bytes"],
        g["x_page_bytes"],
        g["index_page_bytes"],
        CB_OUTPUT_TILES,
        reader_move_rows,
        IDS_SPLIT_READ,
        g["last_cols"],
        g["elem_bytes"],
        direct,
        OUT_DEPTH,
        g["tile_bytes"],
        g["ids_key_bytes"],
        sparse_write,
    ]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct_args.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    reader_ct_args.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())

    # ---- writer (BRISC / NoC1) ----
    writer_ct_args = [
        CB_STAGING,
        CB_OUTPUT_TILES,
        OUT_DEPTH,
        STAGING_ROWS,
        g["face_row_bytes"],
        g["face_bytes"],
        g["slot_bytes"],
        HEADER_BYTES,
        g["tile_bytes"],
        reader_move_rows,
        g["last_cols"],
        g["elem_bytes"],
        direct,
        sparse_write,
    ]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())

    reader_rt_args = ttnn.RuntimeArgs()
    writer_rt_args = ttnn.RuntimeArgs()
    x_addr = x.buffer_address()
    index_addr = index.buffer_address()
    out_addr = output.buffer_address()
    for core, first_tile, num_tiles in assignment:
        reader_rt_args[core.x][core.y] = [
            x_addr,
            index_addr,
            g["table_rows"],
            g["tensor_rows"],
            g["tensor_row_tiles"],
            g["tensor_col_tiles"],
            first_tile,
            num_tiles,
            g["x_matrix_pages"],
            g["ids_rows"],
            g["ids_b"],
            g["ids_row_tiles"],
            g["ids_col_tiles"],
            ids_keys,
            out_addr,
        ]
        writer_rt_args[core.x][core.y] = [
            out_addr,
            g["tensor_rows"],
            g["tensor_row_tiles"],
            g["tensor_col_tiles"],
            first_tile,
            num_tiles,
        ]

    kernels = _reader_writer_kernels(
        rect,
        ("row_gather_reader.cpp", reader_ct_args, reader_rt_args),
        ("row_gather_writer.cpp", writer_ct_args, writer_rt_args),
        split_read_nocs=split_read_nocs,
    )
    readers = [k for k in kernels if k.kernel_source.endswith("row_gather_reader.cpp")]
    descriptor = ttnn.ProgramDescriptor(cbs=cbs)
    if IDS_BROADCAST and len(assignment) >= 2:
        # the root's key multicast to the rectangle, on the root's reader NoC (NoC0: the root is in the west columns)
        gy_rect = box.end.y - box.start.y + 1
        noc0_cols = gx // 2 if split_read_nocs else gx  # _reader_writer_kernels: the west half reads on NoC0
        root_x, root_y = min(IDS_BCAST_ROOT_X, noc0_cols - 1), min(IDS_BCAST_ROOT_Y, gy_rect - 1)  # rect-relative
        ids_mcast = ttnn.Mcast(
            device,
            ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=False),
            rect,
            gx * gy_rect,
            ttnn.McastFixedSenderConfig(sender_index=root_y * gx + root_x),  # row-major rank of the root
        )
        ids_mcast.attach(descriptor, IDS_MCAST, readers, IDS_MCAST_FIRST_SEM)
    else:
        for reader in readers:
            ttnn.attach_absent_mcast(reader, IDS_MCAST)
    descriptor.kernels = kernels
    return descriptor


def _column_geometry(g, mode):
    """The column-resident realization's geometry (in place): keys = x tile columns (x matrix, tile column), units per
    key W = output matrices per key x output tile rows, the column's bytes."""
    g["x_tile_rows"] = _tiles(g["table_rows"], TILE_HEIGHT)
    g["n_x_mats"] = 1 if mode == "embedding" else g["num_matrices"]
    g["mpk"] = g["num_matrices"] // g["n_x_mats"]  # output matrices per key
    g["keys"] = g["n_x_mats"] * g["tensor_col_tiles"]
    g["W"] = g["mpk"] * g["tensor_row_tiles"]  # units per key
    g["col_bytes"] = g["x_tile_rows"] * g["x_page_bytes"]
    assert g["keys"] * g["W"] == g["num_tiles"]


def _grouped_plan(g, grid):
    """Group shape (gw, gh) per key: the most cores with every key's group a rectangle of at most W cores, tall strips
    preferred. (gw, gh, groups per grid row), or None when the keys do not fit the grid as groups."""
    best = None
    for gh in range(1, grid.y + 1):
        for gw in range(1, grid.x + 1):
            if gw * gh > g["W"]:
                continue
            nx, ny = grid.x // gw, grid.y // gh
            if nx * ny < g["keys"]:
                continue
            score = (g["keys"] * gw * gh, -gw)
            if best is None or score > best[0]:
                best = (score, gw, gh, nx)
    return None if best is None else best[1:]


def _span_rows(g, grid):
    """The column-resident realization's carve-out (host, exact, from shapes and the grid; ids values are never read):
    True when row_gather keeps the span realization — the selected rows re-use a key's table tile rows less than
    COL_MIN_REUSE times (measured slower), or the column cannot be resident (over COL_BUDGET_BYTES, over one trid's 255
    outstanding reads) or the keys do not fit the grid as one-key groups."""
    reuse = g["mpk"] * g["tensor_rows"] / g["x_tile_rows"]
    return (
        reuse < (COL_MIN_REUSE if g["elem_bytes"] == 2 else COL_MIN_REUSE_4B)
        or g["col_bytes"] > COL_BUDGET_BYTES
        or g["x_tile_rows"] > NOC_MAX_TRANSACTION_ID_COUNT
        or _grouped_plan(g, grid) is None
    )


def _grouped_assignment(device, g):
    """One key per group of cores: [(core, first_unit, n_units, group)] over the groups' bounding rectangle; group =
    (x0, y0, gw, gh) logical (None for an idle core of the rectangle)."""
    grid = device.compute_with_storage_grid_size()
    gw, gh, nx = _grouped_plan(g, grid)
    out = []
    used_x, used_y = 0, 0
    for key in range(g["keys"]):
        gx0, gy0 = (key % nx) * gw, (key // nx) * gh
        per, rem = divmod(g["W"], gw * gh)
        first = key * g["W"]
        members = [(gx0 + i, gy0 + j) for j in range(gh) for i in range(gw)]  # row-major in the group
        for r, (cx, cy) in enumerate(members):
            cnt = per + (1 if r < rem else 0)
            out.append((ttnn.CoreCoord(cx, cy), first, cnt, (gx0, gy0, gw, gh)))
            first += cnt
        used_x, used_y = max(used_x, gx0 + gw), max(used_y, gy0 + gh)
    rect = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(used_x - 1, used_y - 1))])
    taken = {(c.x, c.y) for c, _, _, _ in out}
    for c in ttnn.corerange_to_cores(rect, None, True):
        if (c.x, c.y) not in taken:
            out.append((c, 0, 0, None))
    return rect, out


def _column_share_args(device, core, n, group):
    """(share_role, [mc_x0, mc_y0, mc_x1, mc_y1, mc_dests, mc_loopback]) of a core (virtual NoC0 coordinates): role 0
    loads its own column (a one-core group), 1 the group's root (loads + multicasts), 2 a receiver."""
    if group is None or n == 0 or group[2] * group[3] < 2:
        return 0, [0, 0, 0, 0, 0, 0]
    gx0, gy0, gw, gh = group
    role = 1 if (core.x, core.y) == (gx0, gy0) else 2
    if gw == 1:  # a vertical strip, the root on top: the others form a rectangle (no loopback)
        lo, hi, loop, dests = (gx0, gy0 + 1), (gx0, gy0 + gh - 1), 0, gh - 1
    elif gh == 1:
        lo, hi, loop, dests = (gx0 + 1, gy0), (gx0 + gw - 1, gy0), 0, gw - 1
    else:
        lo, hi, loop, dests = (gx0, gy0), (gx0 + gw - 1, gy0 + gh - 1), 1, gw * gh
    a = device.worker_core_from_logical_core(ttnn.CoreCoord(*lo))
    b = device.worker_core_from_logical_core(ttnn.CoreCoord(*hi))
    return role, [a.x, a.y, b.x, b.y, dests, loop]


def _row_gather_column_program_descriptor(x, index, output, g):
    """row_gather's column-resident realization (row_gather_column.cpp on both RISCs: CT loader 1 on NCRISC / NoC0,
    0 on BRISC / NoC1)."""
    device = x.device()
    rect, assignment = _grouped_assignment(device, g)
    max_keys = 1  # one key per group: every core's units share one column
    assert g["col_bytes"] <= COL_BUDGET_BYTES and g["x_tile_rows"] <= NOC_MAX_TRANSACTION_ID_COUNT
    ids_slot = 2 * g["ids_face_row_bytes"]
    cbs = [
        _cb(rect, CB_COL_IDS, ids_slot, 4 * COL_IDS_BATCH + 1, index.dtype),  # 2 RISCs x 2 halves + the flag source
        _cb(rect, CB_COL_TABLE, g["x_page_bytes"], max_keys * g["x_tile_rows"], x.dtype),
        _cb(rect, CB_COL_OUT, g["tile_bytes"], 2 * COL_OUT_DEPTH, output.dtype),
        _cb(rect, CB_COL_SRC, TILE_HEIGHT * 4, 2 * COL_IDS_BATCH, ttnn.uint32),
    ]

    def ct_args(loader):
        a = [
            int(loader),
            CB_COL_IDS,
            CB_COL_TABLE,
            CB_COL_OUT,
            CB_COL_SRC,
            COL_IDS_BATCH,
            COL_OUT_DEPTH,
            g["face_row_bytes"],
            g["face_bytes"],
            g["elem_bytes"],
            g["last_cols"],
            g["x_page_bytes"],
            g["tile_bytes"],
            g["ids_face_row_bytes"],
            g["ids_face_bytes"],
            g["index_page_bytes"],
            max_keys,
            COL_MC_CHUNKS,
        ]
        a.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        a.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
        a.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
        return a

    reader_rt_args = ttnn.RuntimeArgs()
    writer_rt_args = ttnn.RuntimeArgs()
    for core, first, n, group in assignment:
        role, mc = _column_share_args(device, core, n, group)
        common = [
            x.buffer_address(),
            index.buffer_address(),
            output.buffer_address(),
            g["table_rows"],
            g["tensor_rows"],
            g["tensor_row_tiles"],
            g["tensor_col_tiles"],
            first,
            n,
            g["x_matrix_pages"],
            g["ids_rows"],
            g["ids_b"],
            g["ids_row_tiles"],
            g["ids_col_tiles"],
            g["x_tile_rows"],
            g["W"],
            g["mpk"],
            role,
            *mc,
            SEM_COL,
        ]
        # the BRISC takes local units [0, nb), the NCRISC [nb, n); a loading core's NCRISC the smaller share
        nb = n - int(n * COL_LOADER_NC_FRAC) if role != 2 else (n + 1) // 2
        reader_rt_args[core.x][core.y] = common + [nb, n - nb]
        writer_rt_args[core.x][core.y] = common + [0, nb]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "row_gather_column.cpp"),
        core_ranges=rect,
        compile_time_args=ct_args(True),
        runtime_args=reader_rt_args,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0: the column load + multicast
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "row_gather_column.cpp"),
        core_ranges=rect,
        compile_time_args=ct_args(False),
        runtime_args=writer_rt_args,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )
    sems = [ttnn.SemaphoreDescriptor(id=SEM_COL, core_ranges=rect, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=sems, cbs=cbs)


def _tile_gather_program_descriptor(x, dim, index, output, mode):
    """index_select along an outer dim d: x viewed as (P, A, Q, matrix tiles), output as (P, n, Q, matrix tiles)."""
    device = x.device()
    x_shape = list(x.shape)
    x_padded = list(x.padded_shape)
    rank = len(x_shape)
    d = dim + rank if dim < 0 else dim
    assert d < rank - 2, "tile_gather moves whole matrices: dim before the last two"
    g = _dtype_geometry(x, index)
    tiles_per_matrix = (x_padded[-2] // TILE_HEIGHT) * (x_padded[-1] // TILE_WIDTH)
    src_dim = x_shape[d]  # A
    num_ids = list(index.shape)[0]  # n
    qt_tiles = _prod(x_shape[d + 1 : -2]) * tiles_per_matrix  # QT
    num_tiles = _prod(x_shape[:d]) * num_ids * qt_tiles
    assert output.buffer_num_pages() == num_tiles, f"tile_gather: {output.buffer_num_pages()} pages vs {num_tiles}"
    tile_bytes = output.buffer_aligned_page_size()
    assert tile_bytes == g["x_page_bytes"], "whole x tiles are output tiles"
    page_bytes = TG_HEADER_BYTES + tile_bytes
    assert page_bytes % LANDING_ALIGN_BYTES == 0

    rect, assignment = _rectangle_and_assignment(device, num_tiles)
    cbs = [
        _cb(rect, CB_IDS, g["ids_span_bytes"], IDS_DEPTH, index.dtype),
        _cb(rect, CB_TILES, page_bytes, TG_DEPTH, x.dtype),
    ]
    reader_ct_args = [
        CB_IDS,
        CB_TILES,
        IDS_DEPTH,
        TG_DEPTH,
        TG_HEADER_BYTES,
        tile_bytes,
        g["ids_face_row_bytes"],
        g["ids_face_bytes"],
        g["ids_span_bytes"],
        g["x_page_bytes"],
        g["index_page_bytes"],
    ]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct_args.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    # partial matrices (non_aligned): the writer zeroes x's padding rows / columns in the staged copy of an edge tile
    mat_col_tiles = x_padded[-1] // TILE_WIDTH
    last_rows, last_cols = _last_valid(x_shape[-2], TILE_HEIGHT), _last_valid(x_shape[-1], TILE_WIDTH)
    partial = int(last_rows < TILE_HEIGHT or last_cols < TILE_WIDTH)
    writer_ct_args = [CB_TILES, TG_HEADER_BYTES, tile_bytes, partial, g["elem_bytes"]]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())

    reader_rt_args = ttnn.RuntimeArgs()
    writer_rt_args = ttnn.RuntimeArgs()
    for core, first_tile, n_tiles in assignment:
        reader_rt_args[core.x][core.y] = [
            x.buffer_address(),
            index.buffer_address(),
            src_dim,
            num_ids,
            qt_tiles,
            first_tile,
            n_tiles,
        ]
        writer_rt_args[core.x][core.y] = [
            output.buffer_address(),
            qt_tiles,
            n_tiles,
            tiles_per_matrix,
            mat_col_tiles,
            last_rows,
            last_cols,
        ]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "tile_gather_reader.cpp"),
        core_ranges=rect,
        compile_time_args=reader_ct_args,
        runtime_args=reader_rt_args,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "tile_gather_writer.cpp"),
        core_ranges=rect,
        compile_time_args=writer_ct_args,
        runtime_args=writer_rt_args,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)


# col_select's pickers and row stage (Perf 2 / I7, graduated from perf_experiments/col_select_pickers, variant auto;
# kernels/col_select_{reader,writer,trisc}.cpp, col_select_pick.hpp, col_select_share.hpp). The element copy (one RISC,
# ~7 cycles per element: 7.3k of channel_select's ~15.6k cycles) runs on FIVE pickers — NCRISC, BRISC and the three
# TRISCs (no math in this op; CB stream-counter sync as gather_trisc.cpp) — each copying its units [cum[p], cum[p+1]) of
# a tile's 256 face-row units from a per-tile plan of column sources. Work units are row halves of output tiles
# (faces 2h, 2h + 1: twice the cores) when twice the tiles still fit the grid and a tile row holds more than 16 rows.
# The stage is the ROW stage — the block's whole x (half) tile row, read once per group of <= CS_GROUP_MAX cores that
# own it and shared by slice pushes (each member reads 1/P of the row's tiles, pushes its slice into every peer's fresh
# slot: NoC0 east / NoC1 west) — except where it measurably loses or cannot be expressed, which keep the op's DEDUP
# stage (each output tile's distinct source tiles into a private ring):
#   measured regression  the row stage would read more DRAM bytes than the dedup stage for a uniformly random index
#                        (_cs_row_pays, shapes only): wide x (1, 2048, 4096) / 20 ids row 50272 ns vs dedup 15951;
#   inexpressible        a row over 255 tiles (one trid's reads) or CS_STAGE_DEPTH rows over CS_ROW_BUDGET bytes of L1.
# Groups are capped at CS_GROUP_MAX consecutive cores (measured: one 110-core group (1, 32, 1024) / 3520 ids 22584 ns,
# capped at 16 9825, at 4 / 2 6177 / 7393 on channel_select vs 5704 uncapped there).
# Measured (Blackhole p150b, device kernel ns, profiled; the op's col_select -> this): channel_select bf16 11620 ->
# 5724 / 5852, f32 15299 -> 7566, int32 15219 -> 7458, sorted index 9260 -> 5761, (4, 100, 1000) / 300 ids f32 22285 ->
# 11052, (8, 128, 1024) / 512 ids 47662 -> 22920, (16, 8, 1024) / 256 ids 10179 -> 6934, (1, 32, 1024) / 3520 ids
# 19364 -> 9825, (1, 2048, 4096) / 20 ids (dedup stage) 18350 -> 15867. Options: copy on 2 RISCs 9349, on 5 (dedup
# stage) 8064; row stage on 1 RISC 10457, + 5 pickers 7474; row halves + dedup + 5 pickers 7904.
CS_PICK_CUM = (51, 102, 154, 205, 256)  # picker p copies units [cum[p - 1], cum[p]) of a tile's 256 (cum[-1] = 0)
CS_STAGE_DEPTH = 2  # row stage: slots (block n -> slot n % depth)
CS_ROW_BUDGET = 768 * 1024  # row stage: CS_STAGE_DEPTH x row bytes of L1 at most
CS_GROUP_MAX = 16  # row stage: a row's participants split into near-equal groups of <= this many consecutive cores
CS_MASK_WORDS = 4  # col_select_share.hpp CsBlock::MASK_WORDS
CS_BLOCK_WORDS = 6 + CS_MASK_WORDS  # CsBlock::WORDS
CS_PLAN_BYTES = 128  # one tile's plan page (cb_plan)
CS_SYNC_CB_BYTES = 16  # the stream-counter CBs (no data)
CB_CS_PLAN, CB_CS_READY, CB_CS_DONE0, CB_CS_SLICE = 3, 4, 5, 9  # CB_CS_DONE0 .. CB_CS_DONE0 + 3
SEM_CS0 = 0  # row stage: slot s's arrival counter


def _cs_geometry(x, index, output):
    x_shape = list(x.shape)
    x_padded = list(x.padded_shape)
    g = _dtype_geometry(x, index)
    g["tensor_rows"] = x_shape[-2] if len(x_shape) >= 2 else 1  # H (a 1-D x is one row)
    g["tensor_row_tiles"] = x_padded[-2] // TILE_HEIGHT
    assert g["tensor_row_tiles"] == _tiles(g["tensor_rows"], TILE_HEIGHT), f"x padded shape {x_padded}"
    g["x_cols"] = x_shape[-1]  # W: the clamp bound
    g["x_col_tiles"] = x_padded[-1] // TILE_WIDTH
    g["num_ids"] = list(index.shape)[0]
    g["out_col_tiles"] = list(output.padded_shape)[-1] // TILE_WIDTH
    g["num_tiles"] = output.buffer_num_pages()
    g["tile_bytes"] = output.buffer_aligned_page_size()
    assert g["num_tiles"] == _prod(x_shape[:-2]) * g["tensor_row_tiles"] * g["out_col_tiles"]
    assert g["tile_bytes"] == g["x_page_bytes"], "x tiles and output tiles share the dtype"
    return g


def _cs_blocks(first, n, out_col_tiles):
    """The unit rows of a core's contiguous unit range, in order (one block each)."""
    rows = []
    u = first
    while u < first + n:
        rt = u // out_col_tiles
        rows.append(rt)
        u = (rt + 1) * out_col_tiles
    return rows


def _cs_rsplit(g, device):
    """Row halves (2 units per output tile, twice the cores) when the doubled unit count still fits the grid and the
    tile rows hold more than 16 rows (else the second halves are padding only)."""
    grid = device.compute_with_storage_grid_size()
    return 2 if 2 * g["num_tiles"] <= grid.x * grid.y and g["tensor_rows"] > FACE_HEIGHT else 1


def _cs_row_pays(g, assignment):
    """The row stage's DRAM bytes (each unit row's x row once, split over its group) do not exceed the dedup stage's
    under a uniformly random index (each core segment of n units reads E[distinct source tiles of 32 n draws])."""
    T = g["x_col_tiles"]
    vrows = set()
    dedup = 0.0
    for _, first, n in assignment:
        u = first
        while u < first + n:
            v = u // g["out_col_tiles"]
            seg = min(first + n, (v + 1) * g["out_col_tiles"]) - u
            vrows.add(v)
            dedup += T * (1.0 - (1.0 - 1.0 / T) ** (TILE_WIDTH * seg))
            u += seg
    return len(vrows) * T <= dedup


def _cs_row_expressible(g):
    row_bytes = g["x_col_tiles"] * g["tile_bytes"]
    return g["x_col_tiles"] <= NOC_MAX_TRANSACTION_ID_COUNT and CS_STAGE_DEPTH * row_bytes <= CS_ROW_BUDGET


def _cs_empty_vrow(g, rsplit):
    """vrow -> True when the unit row holds no valid row (the second half of a tile row of <= 16 rows)."""

    def empty(vrow):
        if rsplit == 1:
            return False
        rt, h = divmod(vrow, 2)
        rows = min(TILE_HEIGHT, g["tensor_rows"] - (rt % g["tensor_row_tiles"]) * TILE_HEIGHT)
        return h == 1 and rows <= FACE_HEIGHT

    return empty


def _cs_group_plan(assignment, out_col_tiles, x_col_tiles, coords, empty):
    """The row stage's groups (host, exact, from shapes): per walk position k, the CsBlock words of its fresh block
    ordinals 0 .. CS_STAGE_DEPTH - 1 (p0 = p1 = 0: private), and the groups {unit row: [[walk positions]...]}."""
    owners = {}
    for k, (_, first, n) in enumerate(assignment):
        for b, rt in enumerate(_cs_blocks(first, n, out_col_tiles)):
            owners.setdefault(rt, []).append((k, b))
    words = [[0] * (CS_STAGE_DEPTH * CS_BLOCK_WORDS) for _ in assignment]
    groups = {}
    for rt, lst in owners.items():
        parts = [(k, b) for k, b in lst if b < CS_STAGE_DEPTH]
        if len(parts) < 2 or empty(rt):  # an all-padding row half reads nothing: nothing to share
            continue
        n_sub = -(-len(parts) // CS_GROUP_MAX)
        for q in range(n_sub):  # near-equal consecutive groups
            sub = parts[q * len(parts) // n_sub : (q + 1) * len(parts) // n_sub]
            if len(sub) < 2:
                continue
            ks = [k for k, _ in sub]
            assert ks == list(range(ks[0], ks[0] + len(ks))), ks
            assert all(b == 0 for _, b in sub[1:])
            assert len(sub) <= 32 * CS_MASK_WORDS
            p0, p1, first_slot = ks[0], ks[-1] + 1, sub[0][1]
            P = len(sub)
            slices = [(i * x_col_tiles // P, (i + 1) * x_col_tiles // P) for i in range(P)]
            nonempty = {i for i in range(P) if slices[i][1] > slices[i][0]}
            for i, (k, b) in enumerate(sub):
                t0, t1 = slices[i]
                mask = [0] * CS_MASK_WORDS  # bit j set: peer j's copy goes on NoC1 (the writer; west), clear: NoC0
                mx, my = coords[k]
                for j, (kk, _) in enumerate(sub):
                    if kk == k:
                        continue
                    px, py = coords[kk]
                    if px < mx or (px == mx and py < my):
                        mask[j >> 5] |= 1 << (j & 31)
                words[k][b * CS_BLOCK_WORDS : (b + 1) * CS_BLOCK_WORDS] = [
                    p0,
                    p1,
                    first_slot,
                    t0,
                    t1,
                    len(nonempty - {i}),
                ] + mask
            groups.setdefault(rt, []).append(ks)
    return words, groups


def _cs_plan(device, g):
    """(rsplit, stage_mode, rect, assignment) of a col_select call: stage_mode 1 = row stage, 0 = dedup stage."""
    rsplit = _cs_rsplit(g, device)
    rect, assignment = _rectangle_and_assignment(device, g["num_tiles"] * rsplit)
    row = _cs_row_expressible(g) and _cs_row_pays(g, assignment)
    return rsplit, int(row), rect, assignment


def _col_select_program_descriptor(x, dim, index, output, mode):
    """index_select along the last dim: output tile (m, R, C) column j = x column clamp(index[32 C + j])."""
    device = x.device()
    g = _cs_geometry(x, index, output)
    tile_bytes = g["tile_bytes"]
    rsplit, stage_mode, rect, assignment = _cs_plan(device, g)
    sd = CS_STAGE_DEPTH
    cum = CS_PICK_CUM
    num_trisc = 3
    writer_picks = 1
    row_bytes = g["x_col_tiles"] * (tile_bytes if rsplit == 1 else 2 * g["face_bytes"])  # compact half rows
    if stage_mode == 0:
        stage_cb = _cb(rect, CB_X_SLOTS, tile_bytes, CS_X_SLOTS, x.dtype)
        x_arg = CS_X_SLOTS
    else:
        stage_cb = _cb(rect, CB_X_SLOTS, row_bytes, sd, x.dtype)
        x_arg = sd
    cbs = [
        _cb(rect, CB_IDS, g["ids_span_bytes"], IDS_DEPTH, index.dtype),
        stage_cb,
        _cb(rect, CB_OUT, tile_bytes, CS_OUT_DEPTH, output.dtype),
        _cb(rect, CB_CS_PLAN, CS_PLAN_BYTES, CS_OUT_DEPTH, index.dtype),
    ]
    sync_cbs = [CB_CS_READY] + [CB_CS_DONE0 + t for t in range(4)] + ([CB_CS_SLICE] if stage_mode == 1 else [])
    cbs += [_cb(rect, cb, CS_SYNC_CB_BYTES, 1, index.dtype) for cb in sync_cbs]

    reader_ct_args = [
        CB_IDS,
        CB_X_SLOTS,
        CB_OUT,
        IDS_DEPTH,
        x_arg,
        CS_BLOCK_SLOTS,
        CS_READ_AHEAD,
        g["elem_bytes"],
        g["face_row_bytes"],
        g["face_bytes"],
        tile_bytes,
        g["ids_face_row_bytes"],
        g["ids_face_bytes"],
        g["ids_span_bytes"],
        g["x_page_bytes"],
        g["index_page_bytes"],
        CS_DEDUP_BUCKETS,
        stage_mode,
        CB_CS_PLAN,
        CS_OUT_DEPTH,
        num_trisc,
        writer_picks,
        cum[0],
        CB_CS_READY,
        CB_CS_DONE0,
        CB_CS_SLICE,
        SEM_CS0,
        row_bytes if stage_mode == 1 else 0,
        rsplit,
    ]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct_args.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    writer_ct_args = [
        CB_OUT,
        g["face_row_bytes"],
        g["face_bytes"],
        tile_bytes,
        _last_valid(g["num_ids"], TILE_WIDTH),
        g["elem_bytes"],
        CB_CS_PLAN,
        CS_OUT_DEPTH,
        num_trisc,
        writer_picks,
        cum[0],
        cum[1],
        CB_CS_READY,
        CB_CS_DONE0,
        stage_mode,
        CB_X_SLOTS,
        sd if stage_mode == 1 else 0,
        row_bytes if stage_mode == 1 else 0,
        CB_CS_SLICE,
        SEM_CS0,
        rsplit,
    ]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    trisc_ct_args = [
        CB_OUT,
        CB_CS_PLAN,
        CS_OUT_DEPTH,
        CS_OUT_DEPTH,
        g["elem_bytes"],
        g["face_row_bytes"],
        g["face_bytes"],
        tile_bytes,
        CB_CS_READY,
        CB_CS_DONE0,
        cum[1],
        cum[2],
        cum[3],
        cum[4],
        rsplit,
    ]

    words, noc_table = None, []
    if stage_mode == 1:
        coords = []
        for core, _, _ in assignment:
            v = device.worker_core_from_logical_core(core)
            coords.append((v.x, v.y))
        noc_table = [cx | (cy << 16) for cx, cy in coords]
        words, _ = _cs_group_plan(assignment, g["out_col_tiles"], g["x_col_tiles"], coords, _cs_empty_vrow(g, rsplit))

    reader_rt_args, writer_rt_args, trisc_rt_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for k, (core, first, n) in enumerate(assignment):
        blk = words[k] if words else []
        reader_rt_args[core.x][core.y] = [
            x.buffer_address(),
            index.buffer_address(),
            g["x_cols"],
            g["x_col_tiles"],
            g["tensor_rows"],
            g["tensor_row_tiles"],
            g["out_col_tiles"],
            g["num_ids"],
            first,
            n,
            k,
        ] + blk
        writer_rt_args[core.x][core.y] = [
            output.buffer_address(),
            g["tensor_rows"],
            g["tensor_row_tiles"],
            g["out_col_tiles"],
            first,
            n,
            g["num_ids"],
            k,
        ] + blk
        trisc_rt_args[core.x][core.y] = [
            g["tensor_rows"],
            g["tensor_row_tiles"],
            g["out_col_tiles"],
            g["num_ids"],
            first,
            n,
        ]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "col_select_reader.cpp"),
        core_ranges=rect,
        compile_time_args=reader_ct_args,
        runtime_args=reader_rt_args,
        common_runtime_args=noc_table,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "col_select_writer.cpp"),
        core_ranges=rect,
        compile_time_args=writer_ct_args,
        runtime_args=writer_rt_args,
        common_runtime_args=noc_table,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )
    trisc = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "col_select_trisc.cpp"),
        core_ranges=rect,
        compile_time_args=trisc_ct_args,
        runtime_args=trisc_rt_args,
        config=ttnn.ComputeConfigDescriptor(),  # TRISC0/1/2 as pickers (no math)
    )
    sems = []
    if stage_mode == 1:
        sems = [ttnn.SemaphoreDescriptor(id=SEM_CS0 + s, core_ranges=rect, initial_value=0) for s in range(sd)]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, trisc], semaphores=sems, cbs=cbs)


def _pow2_at_least(v):
    p = 1
    while p < v:
        p <<= 1
    return p


def _map_args(dims):
    """A mixed-radix map (output coordinate -> x page offset) over dims [(output size, x page stride)], outer to inner:
    size-1 dims dropped, contiguous neighbours merged, front-padded with (1, 0) to MAX_MAP_DIMS pairs."""
    merged = []
    for size, stride in dims:
        if size == 1:
            continue
        if merged and merged[-1][1] == size * stride:
            merged[-1] = (merged[-1][0] * size, stride)
        else:
            merged.append((size, stride))
    assert len(merged) <= MAX_MAP_DIMS, f"{len(merged)} map dims"
    merged = [(1, 0)] * (MAX_MAP_DIMS - len(merged)) + merged
    return [v for pair in merged for v in pair]


def gather_geometry(regime, x_shape, index_shape, dim, elem_bytes):
    """The geometry of a gather regime from shapes only (select_variant's resident predicate uses it too).

    Output = the index's shape; output tile (o, R, C) of output matrix o (over the index's leading dims).
      gather_cols_staged_row  units (o, R, C) row-major; block key (o, R); stage = x's tile row (xm(o), R): the face
                              rows of the output's valid rows of every x tile of it (two half buffers).
      gather_rows             units (o, C, R), R innermost; block key (o, C); stage = x's tile column (xm(o), C).
      gather_outer            units (p', q', t', k), the index position k along d innermost; block key (p', q', t');
                              stage = the A = x.size(d) x tiles at that tile position.
    """
    rank = len(x_shape)
    d = dim + rank if dim < 0 else dim
    lead = max(rank - 2, 0)
    x_rows = x_shape[-2] if rank >= 2 else 1
    out_rows = index_shape[-2] if rank >= 2 else 1
    x_row_tiles, x_col_tiles = _tiles(x_rows, TILE_HEIGHT), _tiles(x_shape[-1], TILE_WIDTH)
    out_row_tiles, out_col_tiles = _tiles(out_rows, TILE_HEIGHT), _tiles(index_shape[-1], TILE_WIDTH)
    face_row_bytes = FACE_WIDTH * elem_bytes
    face_bytes = FACE_HEIGHT * face_row_bytes
    tile_bytes = 4 * face_bytes
    x_tpm, out_tpm = x_row_tiles * x_col_tiles, out_row_tiles * out_col_tiles

    def x_stride(k):  # x pages between consecutive coordinates of leading dim k
        return _prod(x_shape[k + 1 : lead]) * x_tpm

    g = {
        "regime": GATHER_REGIMES[regime],
        "out_rows": out_rows,
        "out_row_tiles": out_row_tiles,
        "out_col_tiles": out_col_tiles,
        "x_col_tiles": x_col_tiles,
        "qt_tiles": 1,
        "t_tiles": 1,
        "compact": 0,
        "num_tiles": _prod(index_shape[:lead]) * out_tpm,
        # non_aligned: valid columns of the output's last tile column (the rest picked, then zeroed)
        "last_cols": _last_valid(index_shape[-1], TILE_WIDTH),
    }
    if regime == "gather_cols_staged_row":
        assert d == rank - 1
        vr_max = min(TILE_HEIGHT, out_rows)  # the stage holds the face rows of the output's valid rows only
        halves = 2 if vr_max > FACE_HEIGHT else 1
        face_stride = face_bytes  # one span per tile half
        if halves * x_col_tiles * 2 * face_stride > RESIDENT_BUDGET_BYTES:
            # compact stage (vr < 16 only): the valid face rows of each face, rounded to a power of two >= the DRAM
            # landing alignment (two reads per tile instead of one span)
            g["compact"] = 1
            face_stride = max(LANDING_ALIGN_BYTES, _pow2_at_least(min(vr_max, FACE_HEIGHT) * face_row_bytes))
        g.update(
            inner=out_col_tiles,
            last=x_shape[-1] - 1,
            stage_count=x_col_tiles,
            stage_stride=1,
            stage_bytes=halves * x_col_tiles * 2 * face_stride,
            map_a=[(index_shape[k], x_stride(k)) for k in range(lead)],
            map_b=[],
        )
    elif regime == "gather_rows":
        assert d == rank - 2
        g.update(
            inner=out_row_tiles,
            last=x_rows - 1,
            stage_count=x_row_tiles,
            stage_stride=x_col_tiles,
            stage_bytes=x_row_tiles * tile_bytes,
            map_a=[(index_shape[k], x_stride(k)) for k in range(lead)],
            map_b=[],
        )
    else:
        assert regime == "gather_outer" and d < lead
        g.update(
            inner=index_shape[d],
            last=x_shape[d] - 1,
            stage_count=x_shape[d],
            stage_stride=x_stride(d),
            stage_bytes=x_shape[d] * tile_bytes,
            map_a=[(index_shape[k], x_stride(k)) for k in range(d)],
            map_b=[(index_shape[k], x_stride(k)) for k in range(d + 1, lead)],
            qt_tiles=_prod(index_shape[d + 1 : lead]) * out_tpm,
            t_tiles=out_tpm,
        )
    return g


def _shared_row_slices(regime, g, assignment):
    """gather_cols_shared_row's predicate and split (host, exact, from shapes and the assignment): per core of the
    assignment the (first unit, units) of its slice of the row's units u = h * x_col_tiles + s (tile half h, x tile s),
    or None when every owning core stages the row itself."""
    if not GA_SHARED_ROW or GATHER_REGIMES[regime] != GATHER_REGIMES["gather_cols_staged_row"]:
        return None
    num_cores = len(assignment)
    halves = 2 if min(TILE_HEIGHT, g["out_rows"]) > FACE_HEIGHT else 1
    units = halves * g["x_col_tiles"]
    one_key = g["num_tiles"] == g["inner"]  # one output tile row of one output matrix: one block, one x tile row
    reread = (num_cores - 1) * g["stage_bytes"]  # what the staged realization reads beyond one copy of the row
    if not one_key or num_cores < 2 or units < num_cores or reread < GA_SHARED_ROW_MIN_REREAD_BYTES:
        return None
    assert all(n > 0 for _, _, n in assignment), "every core of a shared stage owns output tiles (and sends a slice)"
    per, extra = divmod(units, num_cores)
    slices, first = [], 0
    for k in range(num_cores):
        n = per + (1 if k < extra else 0)
        slices.append((first, n))
        first += n
    assert first == units
    return slices


# Group-shared stage (Perf 2 / I6, graduated from perf_experiments/group_shared_stage, variant slice_split_late;
# kernels/gather_group_share.hpp). The staged regimes stage a block's x block (cols: x's tile row; rows: x's tile
# column; outer: the A tiles at one tile position) once per CORE: sort_values re-read each 32-KiB x tile row on ~9 cores
# (110 stages = 3.4 MiB for 384 KiB of unique rows) and the stage was its wall. Every core whose block of that key sits
# in a fresh cb_stage slot (block ordinal < stage_depth: never used before in the call) joins the key's group (a
# contiguous range of the walk, any shape); each member reads 1/P of the stage's units from DRAM and unicast-writes its
# slice into the same bytes of every peer's slot (split pushes: NCRISC on NoC0 / BRISC on NoC1, whichever route is
# shorter), then counts it on the peer's slot semaphore (GS_SEM0 + slot); the index prologue waits for the core's first
# slice. It is the staged regimes' stage everywhere a key has >= 2 participants, except the measured carve-out below
# (GS_MIN_REREAD_BYTES: tiny re-reads keep the private stage); the R5 shared row (one
# key over the whole rectangle with >= GA_SHARED_ROW_MIN_REREAD_BYTES of re-read: its root gather + one multicast) is
# the other shared realization and keeps those programs (a program uses at most one).
# Measured (Blackhole p150b, device kernel ns, profiled; private stage -> group-shared): sort_values bf16 17981 -> 11654
# (medians of 3), f32 26593 -> 14891, (4, 64, 2048) bf16 perm 56400 -> 30436 (cores spanning two keys: slot 1 shared),
# (2, 32, 4096) bf16 perm 83839 -> 37661 (two 55-core groups), gather_outer (16, 2, 64, 128) 20945 -> 12862, gather_rows
# (8, 256, 64) 10625 -> 10416 (flat). Options: one owner per group sending the whole stage 16464; slices with every push
# on NoC0 14720; slices read before the index 12036; a serpentine walk 11433 (flat vs 11654: the op's walk is kept).
GS_SEM0 = 12  # slot s's arrival counter: GS_SEM0 + s (GA_GATHER_SEM 0 and the stage_mcast channel's after it; gate 8)
GS_LANDED0 = 14  # slot s's slice landed (reader -> writer, a local flag: the writer's split pushes)
GS_MASK_WORDS = 4  # gather_group_share.hpp GsBlock::MASK_WORDS: groups of <= 128 participants
GS_BLOCK_WORDS = 7 + GS_MASK_WORDS  # GsBlock::WORDS
# The carve-out (measured regression, host, exact, from shapes): a key whose private stages would re-read less than
# GS_MIN_REREAD_BYTES beyond one copy ((P - 1) x the stage) keeps them — the push + count round trip is not amortized.
# In-session A/B (shared / private, device ns, medians of 7): gather_rank5 (2,3,4,32,64) d1 (6 KiB per key, P = 2, one
# tile per core) 5321 / 4793 = 1.110 (the only loser); (1,16,128,128) cols full index (8 KiB, P = 2) 13764 / 14598 =
# 0.943; rank5 (2,6,4,32,64) (36 KiB) 0.842, f32 (72 KiB) 0.712, (2,12,4,32,64) (172 KiB) 0.618; (4,64,256) cols perm
# (112 KiB) 0.789; gather_rows (8,256,64) (112 KiB) 0.949; gather_outer (16,2,64,128) (229 KiB) 0.621; sort_values
# (480 KiB) 0.641. The threshold sits between the measured loser (6 KiB) and the smallest measured winner (8 KiB).
GS_MIN_REREAD_BYTES = 8 * 1024
# NoC torus size (virtual coordinates) per arch: hop counts for the split-push heuristic only (never correctness)
GS_NOC_TORUS = {"BLACKHOLE": (17, 12), "WORMHOLE_B0": (10, 12)}


def _gs_hops(src, dst, noc, torus):
    (sx, sy), (dx, dy) = src, dst
    w, h = torus
    if noc == 0:
        return (dx - sx) % w + (dy - sy) % h
    return (sx - dx) % w + (sy - dy) % h


def _gs_stage_units(g, kp, face_row_bytes, tile_bytes, bands=1, br=TILE_HEIGHT):
    """(first unit, units, unit_bytes) of block key' kp's stage (kp = key * bands + band; cols: (tile half, x tile)
    pairs u = h * X + s of 2 * face_stride bytes, as the kernels' stage_view; rows / outer: x tiles); units = 0 when the
    band is empty (no stage)."""
    key, b = divmod(kp, bands)
    if g["regime"] == GATHER_REGIMES["gather_cols_staged_row"]:
        r = key % g["out_row_tiles"]
        vr = min(TILE_HEIGHT, g["out_rows"] - r * TILE_HEIGHT)
        nr0 = min(vr, FACE_HEIGHT)
        fs = FACE_HEIGHT * face_row_bytes
        if g["compact"]:
            fs = LANDING_ALIGN_BYTES
            while fs < nr0 * face_row_bytes:
                fs <<= 1
        X = g["x_col_tiles"]
        if bands == 1:
            return 0, (2 if vr > FACE_HEIGHT else 1) * X, 2 * fs
        r0, nb = _gather_band(vr, b, br)
        return (r0 // FACE_HEIGHT) * X, (X if nb else 0), 2 * fs
    if g["regime"] == GATHER_REGIMES["gather_outer"] and bands > 1:
        t = key % g["t_tiles"]
        vr = min(TILE_HEIGHT, g["out_rows"] - (t // g["out_col_tiles"]) * TILE_HEIGHT)
        _, nb = _gather_band(vr, b, br)
        return 0, (g["stage_count"] if nb else 0), tile_bytes
    return 0, g["stage_count"], tile_bytes


def _group_plan(g, assignment, stage_depth, coords, torus, face_row_bytes, tile_bytes, bands=1, br=TILE_HEIGHT):
    """The group-shared stage's plan (host, exact, from shapes and the assignment): per walk position k, the GsBlock
    words of its block ordinals 0 and 1 (zeros when private), plus the groups {key': [walk positions]} (key' = key *
    bands + band: I9's row bands; a band's group shares that band's stage rows). coords[k] = (x, y) NoC coordinates of
    walk position k."""
    inner = g["inner"]
    plan = [[[0] * GS_BLOCK_WORDS, [0] * GS_BLOCK_WORDS] for _ in assignment]
    groups = {}
    members = {}  # key -> [(k, ordinal)] of the participants (a fresh slot)
    for k, (_, first, n) in enumerate(assignment):
        if n == 0:
            continue
        k0, k1 = first // inner, (first + n - 1) // inner
        for j, key in enumerate(range(k0, k1 + 1)):
            if j < stage_depth and j < 2:
                members.setdefault(key, []).append((k, j))
    for key, mem in members.items():
        if len(mem) < 2:
            continue
        ub, units, unit_bytes = _gs_stage_units(g, key, face_row_bytes, tile_bytes, bands, br)
        if units == 0 or (len(mem) - 1) * units * unit_bytes < GS_MIN_REREAD_BYTES:
            continue  # an empty band, or the private stage's re-read is below the share's measured break-even
        ks = [k for k, _ in mem]
        assert ks == list(range(ks[0], ks[0] + len(ks))), f"key {key}: participants {ks} not contiguous"
        # only the first participant may hold the key in slot 1 (it started in an earlier key); the rest start here
        assert all(j == 0 for _, j in mem[1:]), f"key {key}: {mem}"
        P = len(mem)
        assert P <= 32 * GS_MASK_WORDS, f"key {key}: {P} participants"
        p0, p1, first_slot = ks[0], ks[-1] + 1, mem[0][1]
        per, extra = divmod(units, P)
        split = [per + (1 if i < extra else 0) for i in range(P)]
        u0 = ub
        for i, (k, j) in enumerate(mem):
            mask = [0] * GS_MASK_WORDS  # bit q set: the copy to peer q goes on NoC1 (the writer), clear: NoC0
            ties = 0
            for q in range(P):
                if q == i:
                    continue
                h0 = _gs_hops(coords[k], coords[ks[q]], 0, torus)
                h1 = _gs_hops(coords[k], coords[ks[q]], 1, torus)
                if h1 < h0 or (h1 == h0 and ties % 2):
                    mask[q >> 5] |= 1 << (q & 31)
                ties += h1 == h0
            plan[k][j] = [p0, p1, first_slot, u0, split[i], u0 * unit_bytes, split[i] * unit_bytes] + mask
            u0 += split[i]
        assert u0 == ub + units
        groups[key] = ks
    return plan, groups


# gather_cols' DIRECT realization (Perf 1, kernels/gather_direct*.{hpp,cpp}): no stage — each valid output element
# reads only the 16-B word holding its x element (one 64-B lane per element of a scratch slot, two slots per RISC) and
# is copied from there. It is the regime's realization except where it measurably loses: blocks DENSE in picks (picks
# per output tile row > GA_DIRECT_MAX_RATIO x the staged row's reads) keep stage_row_block / the shared row, because a
# pick costs one small DRAM read here (chip-wide ~0.7 small reads per cycle). Measured (Blackhole p150b, Perf 1 I1):
# topk_sampling (ratio 0.002) 246.8 -> 2.7 us; (1, 4096) -> 32 cols (0.25) 2.12x; (4, 4096) -> 32 (1) 1.25x;
# (8, 4096) -> 32 (2) 0.88x; (32, 4096) -> 64 (8) 0.59x; topp_sort (16) 0.36x; attn_topk (128) 0.15x;
# sort_values (512) 0.13x — break-even ~1.5.
GA_DIRECT_MAX_RATIO = 1.5
GA_DIRECT_LANE = 64  # landing bytes per element (gather_direct.hpp LANE: the DRAM read congruence)
GA_DIRECT_SLOTS = 2  # scratch slots per RISC: tile k + 1's reads in flight while tile k is picked
CB_GA_SCRATCH = 1  # gather direct: the scratch slots (the reader's, then the writer's) — cb_stage's index
# sparse writes' padding gate (Perf 1 I3, gather_reader / gather_writer): a local flag the reader sets once its first
# stage's reads have landed; the writer streams no padding before it. Its own semaphore id (0: the shared row's slice
# counter, 1: the stage_mcast channel's).
GA_GATE_SEM = 8
# more pickers (Perf 1 I4, kernels/gather_trisc.cpp): the three TRISCs (idle: the op has no math) pick their range of
# every output tile's 2 * vr face rows next to the reader and the writer — 5 pickers per core instead of 2 (each RISC
# picks at ~15 cycles per element; the picks were ~half of a dense gather call). The reader publishes tile k ready
# (stage + index landed, cb_out page reserved) on CB_GA_READY's tiles_received stream counter; TRISC t publishes its
# picks done on CB_GA_DONE0 + t's; the writer waits for all three before it releases the index page and writes the tile.
# Split points (cumulative, in 1/256 of the tile's 2 * vr face rows): reader, writer, TRISC0, TRISC1, TRISC2.
# Carve-out (host, from shapes): tiles of a single valid row (out_rows < GA_TRISC_MIN_OUT_ROWS: 2 face rows cannot keep
# more than 2 pickers busy and the per-tile handshake costs) keep the 2-RISC split — measured last_token 0.946x,
# topp_sort 0.927x with TRISCs. Measured (Blackhole p150b, device ns, Perf 1 I4): attn_topk bf16 10070 -> 6864, f32
# 11468 -> 8387, int32 11511 -> 8320; sort_values 23811 -> 17994; smaller_index 8542 -> 5538; gather_rank5 6411 -> 4779;
# (8, 256, 64) rows 17149 -> 10905; (16, 2, 64, 128) outer 25697 -> 20910; 2 / 4 valid rows per tile flat.
GA_PICK_CUM_TRISC = (51, 102, 154, 205, 256)
GA_PICK_CUM_2RISC = (128, 256, 256, 256, 256)
GA_TRISC_MIN_OUT_ROWS = 2
CB_GA_READY = 3  # sync only: its tiles_received stream register counts the tiles ready for the TRISC pickers
CB_GA_DONE0 = 4  # CB_GA_DONE0 + t: TRISC t's tiles picked
GA_SYNC_CB_BYTES = 16


def _trisc_pickers(g):
    """TRISC pickers of a staged gather program (host, from shapes): 0 — the carve-out — when every output tile holds a
    single valid row, else 3."""
    return 0 if g["out_rows"] < GA_TRISC_MIN_OUT_ROWS else 3


def _dense_picks(regime, g, index_shape):
    """The direct realization's carve-out (host, from shapes only — index values are never read on the host): True
    when the regime keeps its staged realization — every regime but gather_cols, and gather_cols blocks whose picks
    per output tile row exceed GA_DIRECT_MAX_RATIO x the staged row's reads (measured slower there)."""
    if GATHER_REGIMES[regime] != GATHER_REGIMES["gather_cols_staged_row"]:
        return True
    vr = min(TILE_HEIGHT, g["out_rows"])
    halves = 2 if vr > FACE_HEIGHT else 1
    stage_reads = halves * g["x_col_tiles"] * (2 if g["compact"] else 1)
    return vr * index_shape[-1] > GA_DIRECT_MAX_RATIO * stage_reads


def _sparse_writes(g):
    """The writer's sparse-writes predicate (host, exact, from shapes): every output tile has the same vr <=
    GA_SPARSE_WRITES_MAX_ROWS valid rows (one output tile row per output matrix), so one page's padding rows are the
    zero source of every tile."""
    return int(bool(GA_SPARSE_WRITES) and g["out_rows"] <= GA_SPARSE_WRITES_MAX_ROWS)


# Row-band work units (Perf 2 / I9, graduated from perf_experiments/few_tile_split, variant h2r; kernels: the `bands` /
# `band_rows` named CT args of gather_reader / gather_writer, gather_trisc's bands / br, gather_pick.hpp band_rows). The
# staged regimes' unit was one output tile, so a call with fewer output tiles than cores left cores idle while the busy
# ones were pick-bound (smaller_index: 16 tiles on 16 cores, 1024 picks each). Every output tile is split into two row
# bands of its valid rows — halves when vr > 16, else 8 or 4 rows — and the unit is one band (unit u -> key' = u //
# inner = key * bands + band: the op's walk, inner unchanged); a band stages only its rows of the x block (rows: the
# whole tile column, the gathered axis), reads only its index rows, the 5 pickers split its 2 * nb face rows, and it
# writes only its rows (+ the tile's padding rows from the band holding the last valid row). The rectangle holds at
# least `units` cores whenever the units fit the grid (_gather_band_assignment: no core holds two bands). It is the
# staged regimes' work split everywhere except (inexpressible as built): tiles of <= 4 valid rows (no band of >= 4
# rows to split), and the R5 shared row (one key over the whole rectangle: its root gather + multicast is one row) —
# those keep whole tiles, and with them sparse writes (bands > 1 write their own row runs instead).
# Measured (Blackhole p150b, device ns, profiled; whole tiles -> bands): smaller_index bf16 5505 -> 4557 (medians of 3),
# f32 6344 -> 5364, attn_topk bf16 6946 -> 6664 (medians of 3), f32 8564 -> 7534, gather_rank5 4867 -> 4118, sort_values
# 11841 -> 11374 (192 tiles: 384 bands balance better), gather_rows (8, 256, 64) 10404 -> 10399 (flat), cols
# (2,64,1024)->(2,64,256) 8933 -> 6508, rows (4,256,64)->(4,128,64) 6817 -> 5839, outer (6,2,64,128)->(3,...) 5734 ->
# 5188, vr 16 (4,16,512)->(4,16,256) 5659 -> 5127. Options: bands on the op's rectangle (6 cores holding 2 bands on a
# 96-unit cell) 0.906x there; 4 bands of 8 rows attn_topk 0.871x; 8 bands of 4 rows 0.649x; two exact reads per band
# instead of one span 5679 vs 4557; quarter bands sharing their half's stage (the group share) 4991.
def _gather_band(vr, b, br):
    """(r0, nb) of band b (br rows from r0 = b * br) of an output tile with vr valid rows (gather_pick.hpp band_rows)."""
    r0 = b * br
    nb = (min(vr, r0 + br) - r0) if vr > r0 else 0
    return r0, nb


def _gather_band_rows(g, r5):
    """Band rows br of a staged gather program (host, from shapes): 32 = whole tiles (the R5 shared row; vr <= 4)."""
    vr = min(TILE_HEIGHT, g["out_rows"])
    if r5:
        return TILE_HEIGHT
    return FACE_HEIGHT if vr > FACE_HEIGHT else 8 if vr > 8 else 4 if vr > 4 else TILE_HEIGHT


def _gather_band_assignment(device, units):
    """The smallest (then widest) rectangle at the grid's origin with >= units cores (units <= grid cores), one unit per
    core over the op's walk (rows bottom-up, x ascending; the walk's last cores own none). More units than the grid:
    the op's rectangle and ranges."""
    grid = device.compute_with_storage_grid_size()
    if units > grid.x * grid.y:
        return _rectangle_and_assignment(device, units)
    best = None
    for gy in range(1, grid.y + 1):
        gx = -(-units // gy)
        if gx <= grid.x and (best is None or (gx * gy, -gx) < (best[0] * best[1], -best[0])):
            best = (gx, gy)
    gx, gy = best
    rect = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    cores = sorted(ttnn.corerange_to_cores(rect, None, True), key=lambda c: (-c.y, c.x))
    return rect, [(c, min(k, units), 1 if k < units else 0) for k, c in enumerate(cores)]


def _gather_program_descriptor(x, dim, index, output, mode, regime):
    """gather along cols / rows / an outer dim (gather_common.hpp): one reader / writer pair, the regime a CT arg."""
    device = x.device()
    x_shape, index_shape = list(x.shape), list(index.shape)
    dg = _dtype_geometry(x, index)
    g = gather_geometry(regime, x_shape, index_shape, dim, dg["elem_bytes"])
    if not _dense_picks(regime, g, index_shape):
        return _gather_cols_direct_program_descriptor(x, index, output, dg, g)
    assert g["stage_bytes"] <= RESIDENT_BUDGET_BYTES, "select_variant admits resident stages only"
    assert list(index.padded_shape) == list(output.padded_shape), "the index tile of an output tile shares its page"
    assert output.buffer_num_pages() == g["num_tiles"], f"gather: {output.buffer_num_pages()} pages vs {g['num_tiles']}"
    tile_bytes = output.buffer_aligned_page_size()
    assert tile_bytes == dg["x_page_bytes"] == 4 * dg["face_bytes"]
    idx_page_bytes = dg["index_page_bytes"]
    stage_page_bytes = _align_up(g["stage_bytes"], LANDING_ALIGN_BYTES)

    # I9 row bands: the R5 shared row is decided on whole tiles; where it applies the program keeps whole tiles
    _, tile_assignment = _rectangle_and_assignment(device, g["num_tiles"])
    br = _gather_band_rows(g, _shared_row_slices(regime, g, tile_assignment) is not None)
    bands = 1 if br >= TILE_HEIGHT else -(-min(TILE_HEIGHT, g["out_rows"]) // br)
    if bands > 1:
        rect, assignment = _gather_band_assignment(device, g["num_tiles"] * bands)
    else:
        rect, assignment = _rectangle_and_assignment(device, g["num_tiles"])
    sparse = _sparse_writes(g) if bands == 1 else 0
    # cb_stage depth: a second page only when some core has a second block and two stages fit the budget
    max_blocks = 1
    for _, first, n in assignment:
        if n:
            max_blocks = max(max_blocks, (first + n - 1) // g["inner"] - first // g["inner"] + 1)
    stage_depth = 2 if GA_STAGE_DEPTH >= 2 and max_blocks >= 2 and 2 * stage_page_bytes <= RESIDENT_BUDGET_BYTES else 1
    cbs = [
        _cb(rect, CB_GA_IDX, idx_page_bytes, GA_IDX_DEPTH, index.dtype),
        _cb(rect, CB_GA_STAGE, stage_page_bytes, stage_depth, x.dtype),
        _cb(rect, CB_GA_OUT, tile_bytes, GA_OUT_DEPTH, output.dtype),
    ]
    num_trisc = _trisc_pickers(g)
    cum = GA_PICK_CUM_TRISC if num_trisc else GA_PICK_CUM_2RISC
    assert GA_WRITER_PICKS, "the staged split points give the writer a range of every tile's face rows"
    if num_trisc:  # the sync counters' CBs (no data: their tiles_received stream registers are the counters)
        cbs += [
            _cb(rect, cb, GA_SYNC_CB_BYTES, 1, index.dtype)
            for cb in [CB_GA_READY] + [CB_GA_DONE0 + t for t in range(3)]
        ]
    reader_ct_args = [
        g["regime"],
        CB_GA_IDX,
        CB_GA_STAGE,
        CB_GA_OUT,
        GA_IDX_DEPTH,
        stage_depth,
        GA_WRITER_PICKS,
        dg["elem_bytes"],
        dg["face_row_bytes"],
        dg["face_bytes"],
        tile_bytes,
        dg["ids_face_row_bytes"],
        dg["ids_face_bytes"],
        idx_page_bytes,
        stage_page_bytes,
        LANDING_ALIGN_BYTES,
        g["compact"],
        NOC_MAX_TRANSACTION_ID_COUNT,
        dg["x_page_bytes"],
        dg["index_page_bytes"],
        GA_PICK_BATCH,
        g["last_cols"],
        GA_GATHER_SEM,
        GA_IDX_FACE_ROWS_MAX,
        sparse,
        GA_GATE_SEM,
        cum[0],
        num_trisc,
        CB_GA_READY,
    ]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct_args.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    writer_ct_args = [
        g["regime"],
        CB_GA_IDX,
        CB_GA_STAGE,
        CB_GA_OUT,
        GA_WRITER_PICKS,
        dg["elem_bytes"],
        dg["face_row_bytes"],
        dg["face_bytes"],
        tile_bytes,
        dg["ids_face_row_bytes"],
        dg["ids_face_bytes"],
        LANDING_ALIGN_BYTES,
        g["compact"],
        GA_PICK_BATCH,
        g["last_cols"],
        sparse,
        GA_OUT_DEPTH,
        GA_GATE_SEM,
        cum[0],
        cum[1],
        num_trisc,
        CB_GA_DONE0,
    ]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    trisc_ct_args = [
        g["regime"],
        CB_GA_IDX,
        CB_GA_STAGE,
        CB_GA_OUT,
        GA_IDX_DEPTH,
        stage_depth,
        GA_OUT_DEPTH,
        dg["elem_bytes"],
        dg["face_row_bytes"],
        dg["face_bytes"],
        tile_bytes,
        dg["ids_face_row_bytes"],
        dg["ids_face_bytes"],
        idx_page_bytes,
        stage_page_bytes,
        LANDING_ALIGN_BYTES,
        g["compact"],
        GA_PICK_BATCH,
        g["last_cols"],
        CB_GA_READY,
        CB_GA_DONE0,
        cum[1],
        cum[2],
        cum[3],
        cum[4],
        bands,
        br,
    ]

    shared = [
        g["inner"],
        g["last"],
        g["out_rows"],
        g["out_row_tiles"],
        g["out_col_tiles"],
        g["x_col_tiles"],
        g["stage_count"],
        g["stage_stride"],
        g["qt_tiles"],
        g["t_tiles"],
    ]
    shared += _map_args(g["map_a"]) + _map_args(g["map_b"])
    slices = _shared_row_slices(regime, g, assignment) if bands == 1 else None
    root = ttnn.CoreCoord(*GA_SHARED_ROW_ROOT)
    root_noc = device.worker_core_from_logical_core(root)
    # I6 group-shared stage (every program without the R5 shared row): the walk's NoC coordinates and the groups
    coords = []
    for core, _, _ in assignment:
        v = device.worker_core_from_logical_core(core)
        coords.append((v.x, v.y))
    groups = {}
    if slices is None:
        torus = GS_NOC_TORUS.get(str(device.arch()).split(".")[-1], GS_NOC_TORUS["BLACKHOLE"])
        plan, groups = _group_plan(
            g, assignment, stage_depth, coords, torus, dg["face_row_bytes"], tile_bytes, bands, br
        )
    gs_on = int(bool(groups))
    noc_table = [cx | (cy << 16) for cx, cy in coords] if gs_on else []
    reader_rt_args = ttnn.RuntimeArgs()
    writer_rt_args = ttnn.RuntimeArgs()
    trisc_rt_args = ttnn.RuntimeArgs()
    for k, (core, first_tile, n_tiles) in enumerate(assignment):
        geometry = [first_tile, n_tiles] + shared
        assert len(geometry) == GEOMETRY_WORDS
        # shared stage: this core's slice, the root's NoC coordinates, and (root only) the slices it waits for
        is_root = slices is not None and (core.x, core.y) == GA_SHARED_ROW_ROOT
        share_args = list(slices[k]) if slices else [0, 0]
        share_args += [root_noc.x, root_noc.y, len(assignment) - 1 if is_root else 0]
        # group-shared stage: this core's walk position + its block ordinals' GsBlock words (none without a group)
        gs_args = [k] + plan[k][0] + plan[k][1] if gs_on else []
        reader_rt_args[core.x][core.y] = [x.buffer_address(), index.buffer_address()] + geometry + share_args + gs_args
        writer_rt_args[core.x][core.y] = [output.buffer_address()] + geometry + gs_args
        trisc_rt_args[core.x][core.y] = geometry
    gs_named = [("gs_share", gs_on), ("gs_sem0", GS_SEM0), ("gs_landed0", GS_LANDED0)]
    gs_named += [("bands", bands), ("band_rows", br)]  # I9 row bands (both data-movement kernels)

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gather_reader.cpp"),
        core_ranges=rect,
        compile_time_args=reader_ct_args,
        named_compile_time_args=gs_named,
        runtime_args=reader_rt_args,
        common_runtime_args=noc_table,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gather_writer.cpp"),
        core_ranges=rect,
        compile_time_args=writer_ct_args,
        named_compile_time_args=gs_named + [("gs_stage_page_bytes", stage_page_bytes)],
        runtime_args=writer_rt_args,
        common_runtime_args=noc_table,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )
    kernels = [reader, writer]
    if num_trisc:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "gather_trisc.cpp"),
                core_ranges=rect,
                compile_time_args=trisc_ct_args,
                runtime_args=trisc_rt_args,
                config=ttnn.ComputeConfigDescriptor(),  # TRISC0/1/2 as pickers (no math)
            )
        )
    descriptor = ttnn.ProgramDescriptor(cbs=cbs)
    gate = [ttnn.SemaphoreDescriptor(id=GA_GATE_SEM, core_ranges=rect, initial_value=0)] if sparse else []
    if gs_on:  # the group-shared stage's slot counters and slice-landed flags
        gate += [ttnn.SemaphoreDescriptor(id=GS_SEM0 + s, core_ranges=rect, initial_value=0) for s in range(2)]
        gate += [ttnn.SemaphoreDescriptor(id=GS_LANDED0 + s, core_ranges=rect, initial_value=0) for s in range(2)]
    descriptor.semaphores = gate
    if slices:
        # the root's slice counter, then the row multicast from the root to the rectangle (the reader's NoC0)
        descriptor.semaphores = [ttnn.SemaphoreDescriptor(id=GA_GATHER_SEM, core_ranges=rect, initial_value=0)] + gate
        (box,) = rect.ranges()
        gx = box.end.x + 1
        stage_mcast = ttnn.Mcast(
            device,
            ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=False),
            rect,
            gx * (box.end.y + 1),
            ttnn.McastFixedSenderConfig(sender_index=root.y * gx + root.x),  # row-major rank of the root
        )
        stage_mcast.attach(descriptor, STAGE_MCAST, [reader], GA_GATHER_SEM + 1)
    else:
        ttnn.attach_absent_mcast(reader, STAGE_MCAST)
    descriptor.kernels = kernels
    return descriptor


def _gather_cols_direct_program_descriptor(x, index, output, dg, g):
    """gather_cols' direct realization (gather_direct.hpp): the gather regimes' geometry, work split, index window and
    sparse writes; no stage — scratch slots of one 64-B lane per element instead."""
    device = x.device()
    assert list(index.padded_shape) == list(output.padded_shape), "the index tile of an output tile shares its page"
    assert output.buffer_num_pages() == g["num_tiles"], f"gather: {output.buffer_num_pages()} pages vs {g['num_tiles']}"
    tile_bytes = output.buffer_aligned_page_size()
    assert tile_bytes == dg["x_page_bytes"] == 4 * dg["face_bytes"]
    idx_page_bytes = dg["index_page_bytes"]
    # one RISC's elements of a tile: its face column(s) of every valid row; a lane each + a 4-B landing-address table
    slot_elems = min(TILE_HEIGHT, g["out_rows"]) * (FACE_WIDTH if GA_WRITER_PICKS else TILE_WIDTH)
    slot_bytes = _align_up(slot_elems * (GA_DIRECT_LANE + 4), GA_DIRECT_LANE)

    rect, assignment = _rectangle_and_assignment(device, g["num_tiles"])
    cbs = [
        _cb(rect, CB_GA_IDX, idx_page_bytes, GA_IDX_DEPTH, index.dtype),
        _cb(rect, CB_GA_SCRATCH, slot_bytes, 2 * GA_DIRECT_SLOTS, x.dtype),  # the reader's slots, then the writer's
        _cb(rect, CB_GA_OUT, tile_bytes, GA_OUT_DEPTH, output.dtype),
    ]
    common_ct = [
        CB_GA_IDX,
        CB_GA_SCRATCH,
        CB_GA_OUT,
        GA_IDX_DEPTH,
        GA_WRITER_PICKS,
        dg["elem_bytes"],
        dg["face_row_bytes"],
        dg["face_bytes"],
        tile_bytes,
        dg["ids_face_row_bytes"],
        dg["ids_face_bytes"],
        idx_page_bytes,
        dg["x_page_bytes"],
    ]
    reader_ct_args = common_ct + [
        dg["index_page_bytes"],
        g["last_cols"],
        slot_elems,
        slot_bytes,
        NOC_MAX_TRANSACTION_ID_COUNT,
        GA_IDX_FACE_ROWS_MAX,
    ]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct_args.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    writer_ct_args = common_ct + [
        g["last_cols"],
        slot_elems,
        slot_bytes,
        NOC_MAX_TRANSACTION_ID_COUNT,
        _sparse_writes(g),
        GA_OUT_DEPTH,
    ]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    writer_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())

    shared = [
        g["inner"],
        g["last"],
        g["out_rows"],
        g["out_row_tiles"],
        g["out_col_tiles"],
        g["x_col_tiles"],
        g["stage_count"],
        g["stage_stride"],
        g["qt_tiles"],
        g["t_tiles"],
    ]
    shared += _map_args(g["map_a"]) + _map_args(g["map_b"])
    reader_rt_args = ttnn.RuntimeArgs()
    writer_rt_args = ttnn.RuntimeArgs()
    for core, first_tile, n_tiles in assignment:
        geometry = [first_tile, n_tiles] + shared
        assert len(geometry) == GEOMETRY_WORDS
        reader_rt_args[core.x][core.y] = [x.buffer_address(), index.buffer_address()] + geometry
        writer_rt_args[core.x][core.y] = [output.buffer_address(), x.buffer_address()] + geometry
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gather_direct_reader.cpp"),
        core_ranges=rect,
        compile_time_args=reader_ct_args,
        runtime_args=reader_rt_args,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gather_direct_writer.cpp"),
        core_ranges=rect,
        compile_time_args=writer_ct_args,
        runtime_args=writer_rt_args,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)


def _gather_variant(regime):
    return lambda x, dim, index, output, mode: _gather_program_descriptor(x, dim, index, output, mode, regime)


_VARIANTS = {
    "row_gather": _row_gather_program_descriptor,
    "tile_gather": _tile_gather_program_descriptor,
    "col_select": _col_select_program_descriptor,
    **{regime: _gather_variant(regime) for regime in GATHER_REGIMES},
}


def create_program_descriptor(variant, x, dim, index, output, mode):
    """The program of the selected regime (one program per call)."""
    return _VARIANTS[variant](x, dim, index, output, mode)

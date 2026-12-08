# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ProgramDescriptor for aten_strided_copy: regimes `tile_copy` (Phase 0), `row_gather` (Refinement 1),
`tile_copy_repeat` (Refinement 2), `tile_transpose` (Refinement 4), `element_gather_tile` and `element_gather_general`
(Refinement 5).

Topology (op_design.md -> Blocking Model, binding):
- dst-major split: contiguous ranges of the flattened output-tile index (the tile walk), spread row-wise over
  min(grid, ceil(tensor_out_tiles / MIN_TILES_PER_CORE)) cores with split_work_to_cores. Light views (one-row output
  matrices: the decode head splits) use MIN_TILES_PER_CORE_LIGHT, run on whole grid rows (LIGHT_VIEW_FULL_ROWS, spare
  cores idle) and get no per-core runtime args (CORE_START_FROM_INDEX): Refinement 3, set on trace time per call.
- reader (NCRISC, NoC0) `assemble_tile_block`: per block of `block_tiles` output tiles, the valid face-row bands
  of each addressed source tile land at their own in-tile offset in a `cb_tile_block` slot; every other byte of
  the slot is zeroed from MEM_ZEROS (the padding bands by the writer, before it waits on the block, with
  ZERO_FILL_IN_WRITER); one read barrier per block (+1 when the block holds column tails).
- writer (BRISC, NoC1) `store_tile_block`: whole-tile DRAM writes, one flush per block, one barrier per core.
- No compute kernel.

Regime `row_gather` (h_non_aligned rows views: an output tile gathers its rows from several source tiles) keeps the
core count, the contiguous per-core ranges, the block knobs (block_tiles also capped by GATHER_STAGING_BUDGET) and
`cb_tile_block`, and has its own reader and writer (`aten_strided_copy_row_gather_{reader,writer}.cpp`, shared code
in `row_gather_common.hpp`). Source pieces are staged in `cb_src_staging` at their own in-tile offset mod 64 (the
Blackhole DRAM rule) and moved into their slot rows by local L1 -> L1 NoC reads. Its walk is in element space (matrix,
row, col per dim) because a row step can carry across source tiles, and it moves the dim whose consecutive indices are
consecutive rows of one source tile innermost (the gather group, GATHER_GROUP_EXTENT); the writer follows the same walk
over dst pages. When consecutive output rows are whole source matrices apart (head split / merge), the reader builds
one band plan per block, publishes it through `cb_gather_plan`, and the reader (even rows, NoC0) and writer (odd rows,
NoC1) each stage and move their rows (GATHER_SPLIT_ROWS), merged band reads (GATHER_MERGE_ROWS), in transaction-id row
chunks (GATHER_CHUNK_ROWS). Other row steps take the reader's general per-piece path.

Shared staging (Refinement 6, GATHER_SHARE_STAGING): when a uniform-rows view's gather group splits evenly over a share
group of n consecutive cores (c tiles each, one block per core; `_share_group_shape`), each core's plan covers the whole
gather group, its reader stages its owner rows of every group band ONCE (1-KiB bands instead of every core re-reading
its own rows with the merged face gap), the group handshakes on one semaphore (SHARE_SEM_ID), and both RISCs move their
own pieces from the owners' staging by remote L1 reads (row_gather_common.hpp).

Regime `tile_copy_repeat` (tile_aligned views with a repeat dim: size > 1, stride 0 — expand, and slices that narrow an
expand) is `tile_copy` with the repeat dims moved innermost in each core's walk. The reader is the `tile_copy` reader,
unchanged, run over the walk WITHOUT the repeat dims: it assembles each distinct source tile once per core into a
`cb_tile_block` slot. The writer (the `tile_copy` writer's REPEAT_WALK branch) walks every output page over per-dim
dst page strides, repeat dims innermost, and writes each slot to every page of its repeat group that the core owns. The
work split hands out whole repeat groups when there are at least as many groups as cores (no group cut, every source
tile read by one core), else output tiles (one re-read per cut group).

Regime `tile_transpose` (transpose views: the last two dims swapped, K^T) is the regime of the PRE-transpose view
(size[-2:] and stride[-2:] swapped back, a rows / slice / expand view of the same alignment: tile_copy, tile_copy_repeat
or row_gather) with a compute stage between its reader and its writer (`transpose=True`). The reader assembles each
pre-transpose tile, padding zeroed in pre-transpose coordinates (zero is a fixed point of the permutation, so the fill
commutes with the transpose; the writer fill is off), into `cb_src_tiles`; the compute kernel
(`aten_strided_copy_transpose_compute.cpp`) transposes each tile into `cb_tile_block`; the writer walks dst pages with
the pre-transpose tile column / row dims' page strides swapped (pre tile (i, j) is output tile (j, i)). Both CBs carry an
integer format of the element width (`_transpose_compute_format`: bfloat16 -> UInt16), so the unpacker, DEST and the
packer move bit patterns. row_gather's reader gathers alone there (GATHER_SPLIT_ROWS off: the writer drains the compute
output and cannot co-assemble the reader's CB).

Regimes `element_gather_tile` (w_non_aligned views: output runs that start mid-tile) and `element_gather_general`
(general views: an output row is not one run of storage) walk row_gather's element-space walk without a gather group (so
walk dims 0 / 1 are the tile column / row and the walk is in output order) and write through the tile_copy writer (its
dst-page walk for repeat dims and transposes; ZERO_FILL_IN_WRITER as everywhere). Two reader mechanisms, chosen here per
view (`face_mode`), one kernel each, with one compile-time / common argument layout:
- FACE (element_gather_tile, views aligned at face granularity: `_runs_aligned_at(..., FACE_DIM)`, a 16-element shift),
  `aten_strided_copy_element_gather_reader.cpp`: each output face is one source face, read from DRAM straight into the
  slot face (face-aligned offsets keep the Blackhole 64-B DRAM rule), <= 4 reads per tile.
- SEGMENT (element_gather_tile at any other shift; element_gather_general), `aten_strided_copy_element_segment_reader.cpp`
  on `element_segment_common.hpp` (Perf 1): each source FACE's valid rows staged on first touch into a tile-keyed cache
  (`cb_src_staging`, ELEMENT_STAGE_BUDGET per gathering RISC), the segments recorded once and replayed as RISC copies of
  constant staged step. Both RISCs gather (`segment_split`): the writer,
  `aten_strided_copy_element_segment_writer.cpp`, takes rows [split, rows) of every output tile, except where it cannot
  (a transpose stage or a repeat walk behind the reader: the reader gathers alone).
Both are bound by per-core work, so element gather views spread at MIN_TILES_PER_CORE_ELEMENT (one tile per core) with
the light views' dispatch policy (CORE_START_FROM_INDEX, LIGHT_VIEW_FULL_ROWS).
A transpose whose runs start mid-tile is the element_gather_tile regime of its pre-transpose view plus the transpose stage.

Kernel-argument policy (program-cache decision): all view geometry (walk extents/strides, base tile, valid
rows/cols, per-core start state) is runtime with a FIXED count (MAX_WALK_RANK walk slots, always), so the program
hash depends only on (dtype, regime, core ranges, block_tiles, CB sizes). Compile-time args carry kernel-shape
constants only. With CORE_START_FROM_INDEX (by default for light views) there are no per-core runtime args at all: each
core derives its start state from its logical core index and common args, so a call's dispatch cost no longer grows per
core.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- Blocking-model knobs: each defined once; every dependent quantity derives from them ----
BLOCK_TILES_CAP = 32  # cap on block_tiles (output tiles per CB handshake / read barrier)
TILE_CB_DEPTH = 2  # cb_tile_block depth in blocks (reader assembles block k+1 while the writer drains block k)
# Balanced blocks (Refinement 6, the double_buffer co-tune): a core holding more than BLOCK_TILES_CAP tiles splits into
# ceil(tiles / cap) EQUAL blocks instead of full blocks plus a remainder, so the second block overlaps a whole first one.
BALANCED_BLOCKS = False
# Grid sizing: cores = min(grid, ceil(tensor_out_tiles / MIN_TILES_PER_CORE)). Design Phase 0 value 8; turned to 4
# by the design's "grid synchronization" lamp (Blackhole p150b, measured — see changelog.md): Llama decode head split
# 2.94 us/call in a trace (8: 3.67, 2: 3.64), Llama prefill head split 3.38 us kernel (8: 4.08).
MIN_TILES_PER_CORE = 4
# Grid sizing for plain tile_copy views (Refinement 8; not light, not transposed, no repeat dim). row_gather keeps
# MIN_TILES_PER_CORE (its share groups are sized from it: 3 tiles per core would cost the Qwen3 prefill its shared
# staging). Measured (Blackhole, kernel ns, 3-run medians, 4 -> 3 / 2 tiles per core, bfloat16 | float32):
#   k_clone [1, 8, 64, 128]        1811 -> 1706 / 1670 | 2477 -> 2248 / 2204
#   Llama prefill head split       3148 -> 2992 / 3059 | 5970 -> 5703 / 5774
#   rotary_half_hi                 2579 -> 2476 / 2722 | 4266 -> 4267 / 4592
# 6 tiles per core: slower on all three. The 4-byte views gain as much as the 2-byte ones: a tile count, not bytes.
MIN_TILES_PER_CORE_COPY = 3
# Grid sizing for light views (Refinement 3): a view whose output matrices are at most LIGHT_VIEW_MAX_ROWS rows tall (the
# decode head splits: one valid row per tile) carries a few bytes per tile, so neither DRAM bandwidth nor row_gather's
# band sharing is at stake; the per-core cost is the fixed prologue + per-tile issue, so it spreads at
# MIN_TILES_PER_CORE_LIGHT. Measured (Blackhole, kernel ns, 4 -> 2 -> 1 tiles per core): Llama decode 2084 -> 1754 ->
# 1575, Qwen3 decode 2830 -> 2461 -> 2326. Not global: the Qwen3 prefill head split (row_gather, 256 tiles) went
# 9973 -> 13790 ns at 110 cores, whose ranges no longer line up with its gather groups. 1 row is the measured class.
MIN_TILES_PER_CORE_LIGHT = 1
LIGHT_VIEW_MAX_ROWS = 1
# Whole-row core set for light views (Refinement 3; needs CORE_START_FROM_INDEX): True = a light view's kernels run on
# whole grid rows, ONE rectangle; the spare cores of the last row get no tiles (their derived count is 0) and exit. The
# busy cores are the same as with row-major rows, only the dispatch changes. Measured (Blackhole, trace time per call of
# an EMPTY two-kernel program without per-core args): one rectangle 1.62-1.75 us at 11/22/33/55/66/110 cores; a ragged
# last row (two rectangles) 2.00-2.54 us at 12/32/56/64. A light view's kernel is short enough for that floor to bind;
# heavier views are kernel-bound in a trace. Tried and rejected: a compact w x h rectangle of exactly the target count
# (64 -> 8 x 8) — kernel time +8-14% on the Llama head splits (tall blocks sit farther from DRAM).
LIGHT_VIEW_FULL_ROWS = True
MAX_WALK_RANK = 8  # walk-descriptor slots, always emitted in full (generic_op hashes arg counts, not values)
# Overlap lamp: split a core's assignment into at least this many blocks so the reader assembles block k+1 while
# the writer stores block k. 1 = the design's Phase 0 value (one block when core_out_tiles <= BLOCK_TILES_CAP).
# Measured 2 on the Llama prefill head split: flat (4.08 -> 4.19 us) — reads and writes share the DRAM bandwidth
# there, so overlapping them buys nothing yet. Kept live at the no-op default.
TARGET_BLOCKS_PER_CORE = 1
# The same overlap knob for tile_transpose, whose three stages (read, transpose, write) run back to back on a core that
# holds one block: more blocks let compute transpose block k while the reader assembles k + 1 and the writer stores
# k - 1 (cb_src_tiles / cb_tile_block are SRC_TILES_CB_DEPTH / TILE_CB_DEPTH blocks deep). Measured (Blackhole, kernel
# ns, 1 / 2 / 4): K^T [1, 8, 64, 128] (4 tiles per core) 2070 / 2291 / 3046 — per-block handshakes across three kernels
# cost more than the overlap buys at a few tiles per core; K^T over 1024 slots 11346 / 11507 (writer-bound, like its
# tile_copy twin at 11324). Kept live at 1.
TRANSPOSE_BLOCKS_PER_CORE = 1
# Streaming push (Refinement 8; tile_copy reader -> (transpose compute ->) writer): a block's reads are still issued back
# to back under one handshake, but each sub-block of STREAM_PUSH_TILES slots carries its own NoC transaction id and is
# pushed as soon as its own reads land; the consumers wait cumulatively, so a core's transpose and writes start on its
# first tiles while the rest of its block is still in flight, without the second read round trip that a smaller block
# costs (TARGET_BLOCKS_PER_CORE 2: +20 %, Refinement 6). The overlap the double_buffer lamp wanted, inside one block.
# Rounded to a divisor of block_tiles with at most NOC_MAX_TRANSACTION_ID sub-blocks; only on blocks without padding
# work on the reader (no reader zero fill, no column tails) and without BANK_STAGGER. 0 = off (one push per block).
# Measured (Blackhole, kernel ns, 3-run medians, off -> 1 / 2):
#   tile_transpose, K^T over 1024 slots (9-10 tiles per core): bfloat16 11535 -> 10975 / 10969, float32 22913 -> 22487 /
#   22708; K^T at 2 tiles per core 1997 -> 1898 (bfloat16), 2792 -> 2653 (float32): the transpose of tile k overlaps the
#   reads of k + 1.. -> on for transposes (STREAM_PUSH_TILES_TRANSPOSE).
#   tile_copy: k_clone [1, 8, 64, 128] at 4 tiles per core 1802 -> 1679 (bfloat16), 2412 -> 2339 (float32), but the
#   DRAM-bound Llama prefill head split 3241 -> 3411 (bfloat16), 6275 -> 6914 (float32): its writes then mix with the
#   grid's reads at the DRAM ceiling; rotary_half_hi, many_blocks, repeat_kv within noise -> parked off for copies.
STREAM_PUSH_TILES = 0
STREAM_PUSH_TILES_TRANSPOSE = 1
NOC_MAX_TRANSACTION_ID = 15  # transaction ids 1..15 (0 = untagged): sub-blocks beyond share an id (still correct)

TILE_DIM = 32
# row_gather gather group: at most this many consecutive indices of the gather dim (an outer dim whose step is a
# whole number of source rows < 32, so consecutive indices are consecutive rows of one source tile) are moved to the
# innermost walk position, so one staged band per source tile serves that many output tiles of a core. 1 = output
# order (no reorder; every piece is its own band). Capped per view by 32 / rows-per-step and by a divisor of the
# dim's extent.
GATHER_GROUP_EXTENT = TILE_DIM
# row_gather pass pipelining: a block's rows are staged in chunks of this many rows (a power of two), each under its own
# NoC transaction id, so the piece moves of chunk k run while chunks k+1.. are still arriving from DRAM. 32 = one chunk
# per block (stage everything, then move). The kernels also cap a chunk at 128 reads. Measured (Blackhole, split on):
# 32 / 8 / 4 rows -> Qwen3 prefill head split 11.78 / 10.60 / 10.06 us, head merge 9.76 / 9.84 / 9.17 us.
GATHER_CHUNK_ROWS = 4
# row_gather DRAM request shape: a band of at least this many rows is staged by ONE read spanning both face columns
# (the rows of face column 0, the gap, the rows of face column 1) instead of two reads. Small DRAM reads are bound by
# the request rate, not bytes (measured: merging cut the Qwen3 prefill head split 15.1 -> 11.2 us, head merge 18.0 ->
# 11.5 us). A large value disables it.
GATHER_MERGE_ROWS = 2
# row_gather split: the writer (BRISC / NoC1) stages and moves the odd rows of every block while the reader (NCRISC /
# NoC0) does the even ones (catalog `split_reader`; measured: Qwen3 prefill 12.3 -> 10.65 us, head merge 13.1 -> 9.9).
# 0 = the reader gathers alone (the writer only stores).
GATHER_SPLIT_ROWS = 1
# Zero-fill placement (every regime; kernels/partial_tile_common.hpp): True = the writer fills the class zero runs of a
# block's partial tiles into their cb_tile_block slots before it waits on the block (it is otherwise idle until the
# reader pushes), so the fill leaves the reader's critical path; False = the reader fills them with its data reads, as
# in Phase 0. Column tails (padding columns inside the valid rows) stay with the reader either way: they overlap its
# band reads.
ZERO_FILL_IN_WRITER = True
# Per-core start state (every regime; kernels/work_split_common.hpp): True = no per-core runtime args; each core derives
# its range of the walk (count, first tile, walk digits, row_gather's level positions) from its logical core index and a
# few common args (grid width, the split's group sizes and unit), with a handful of divisions in its prologue. The
# dispatcher writes per-core args one core at a time on every call, so they set the time per call in a trace (measured,
# Blackhole, an EMPTY two-kernel program: 2.70 us/call on 16 cores with per-core args vs 2.08 without; 4.68 vs 2.53 on
# 64; 5.27 vs 1.73 on 110). False = per-core runtime args, as in Phase 0. "light" (default) = only for light views (see
# MIN_TILES_PER_CORE_LIGHT): their kernels are short enough for the dispatch floor to bind, while the derivation's
# prologue (~150-300 cycles of L1 loads and divisions before the first read) costs heavier views kernel time (measured,
# 3-run medians: Llama prefill head split 3149 -> 3368 ns, repeat_kv 2267 -> 2336) that a kernel-bound trace hides no
# dispatch for. The element gather views (Refinement 5) spread at one tile per core too (MIN_TILES_PER_CORE_ELEMENT) and
# take the same policy (and LIGHT_VIEW_FULL_ROWS), as do the repeat views (Refinement 6, MIN_TILES_PER_CORE_REPEAT: their
# trace was dispatch-bound, 3.66 us per call for a 2.2 us kernel). True = every view.
CORE_START_FROM_INDEX = "light"
# row_gather staging budget per core: caps row_gather's block_tiles so cb_src_staging stays within it.
GATHER_STAGING_BUDGET = 192 * 1024
# row_gather shared staging (Refinement 6; row_gather_common.hpp gather_rows_shared): True = when a uniform-rows view's
# gather group splits evenly over a share group of n >= 2 consecutive cores (c tiles each, one block per core: the
# smallest divisor c >= MIN_TILES_PER_CORE of the gather extent whose core count fits the grid), each core stages its
# 1/n of the group's rows as WHOLE group bands, once per group, and moves its pieces from the owners' staging by remote
# L1 reads after one semaphore handshake. Without it every core re-reads each band of its own few rows (the head split:
# 4 cores x 640-B merged reads of a 1-KiB band, 2.5x the bytes). False = per-core staging (Refinement 1).
GATHER_SHARE_STAGING = True
# shared staging: RISCs per core that stage owner rows. 1 = the reader alone, on NoC0 (both RISCs still move pieces when
# GATHER_SPLIT_ROWS); 2 = the reader the even owner rows, the writer the odd ones on NoC1.
GATHER_SHARE_STAGERS = 1
SHARE_SEM_ID = 0  # the share group's semaphore (row_gather with shared staging only)
# Staging slack bound: the largest NoC DRAM read alignment of the supported archs (Blackhole 64 B, Wormhole 32 B). A
# staged band sits at an address congruent to its in-tile source offset mod this value.
MAX_DRAM_READ_ALIGNMENT = 64
POS_WORDS = 3  # an element position / delta in row_gather's walk: (matrix, row, col)
NUM_CIRCULAR_BUFFERS = 64  # entries of ComputeConfigDescriptor.unpack_to_dest_mode (one per CB index)
FACE_DIM = 16
NUM_FACES = 4
# Partial-tile classes: bit ROW_PARTIAL = on the last tile row with valid rows < 32, bit COL_PARTIAL = on the last tile
# column with valid cols < 32. Class 0 (full) is one whole-page read; classes 1..3 follow a run table built here once
# per view.
ROW_PARTIAL = 1
COL_PARTIAL = 2
NUM_PARTIAL_CLASSES = 3
MAX_DATA_RUNS = 4  # coalesced face-row bands per tile: <= one per face
MAX_ZERO_RUNS = 4  # coalesced padding ranges per tile: <= one per face
CLASS_TABLE_WORDS = 2 + MAX_DATA_RUNS + MAX_ZERO_RUNS  # [n_data, n_zero, data runs, zero runs]
# MAX_WALK_RANK, MAX_DATA_RUNS, MAX_ZERO_RUNS, ROW_PARTIAL and COL_PARTIAL fix the runtime-arg layout and the class
# encoding the reader decodes; they are passed to it as compile-time args (single source of truth: this file).

# Grid sizing for the element gather views (Refinement 5; with CORE_START_FROM_INDEX and LIGHT_VIEW_FULL_ROWS, like the
# light views). Both mechanisms are bound by per-core work: SEGMENT moves elements by RISC copies (~38k cycles per full
# tile), FACE issues a DRAM read per output face (4 per tile, 4x tile_copy's). Measured (Blackhole, kernel ns at 4 / 2 / 1
# tiles per core): head_split_dim80 2866 / 2347 / 1861, cols_from_16 2964 / 2323 / 1925 (its tile_copy twin 1876 / 1659 /
# 1617); time per call in a trace, 4 tiles per core with per-core args / 1 with per-core args / 1 derived on the core:
# head_split_dim80 3.16 / 5.80 / 2.67 us, cols_from_16 3.37 / 4.76 / 2.57 us.
MIN_TILES_PER_CORE_ELEMENT = 1
# Grid sizing for tile_copy_repeat views (Refinement 6; with CORE_START_FROM_INDEX and LIGHT_VIEW_FULL_ROWS, like the
# light views): a core reads its distinct source tiles once and writes each repeat_extent times, so a repeat view moves
# little per output tile and is fixed-cost bound (repeat_kv: 384 KiB, ~0.85 us at DRAM speed). Measured (Blackhole,
# repeat_kv / kv_window_repeat, kernel ns 3-run medians; time per call in a 200-call trace):
#   4 tiles per core, per-core args (before): 2219 / 2323 ns, 3.66 / 3.67 us per call
#   2 tiles per core, per-core args:          2056 / 2064 ns, 4.75 / 4.74 us per call (64 cores of per-core args)
#   2 tiles per core, start derived on core:  2157 / 2103 ns, 2.57 / 2.58 us per call
#   1 tile per core, start derived on core:   2188 / 2170 ns, 2.56 / 2.59 us per call
# R2 asked for this knob to be judged on trace time: 2 with the derived start wins it and does not lose kernel time.
MIN_TILES_PER_CORE_REPEAT = 2
# Grid sizing for tile_transpose views (Refinement 8; with CORE_START_FROM_INDEX and LIGHT_VIEW_FULL_ROWS, like the light
# views). A core's three stages (read, transpose, write) run back to back on its block, so a few tiles per core cost a
# serial chain of whole-block stages; at one tile per core every core's chain is one tile long and the grid's DRAM
# requests spread over 4x the cores. K^T is a decode-layer op, so the dispatch policy is judged on trace time per call as
# well. Measured (Blackhole, K^T [1, 8, 64, 128], kernel ns, 4 / 2 / 1 tiles per core, per-core args): bfloat16 2100 /
# 1871 / 1779, float32 3373 / 2664 / 2420 (see changelog.md -> Refinement 8).
MIN_TILES_PER_CORE_TRANSPOSE = 1
# Bank stagger (design lamp, catalog `bank_stagger`; tile_copy / tile_copy_repeat reader, tile_copy writer): each core
# rotates its in-block issue order to start at slot (core index mod block extent), so the grid's reads and writes at
# any step spread over the DRAM banks instead of all cores hitting the bank of their range's first page. False = in-order
# issue (byte-identical kernels).
BANK_STAGGER = False
# element gather, SEGMENT mechanism: bytes of cb_src_staging per core, a cache of whole source tiles (one DRAM read per
# distinct tile; a tile shared by neighbouring output tiles stays resident across them). Must hold FACE_DIM tiles (an
# output face row can need one per element): bfloat16 32 slots, 4-byte dtypes 16.
ELEMENT_STAGE_BUDGET = 64 * 1024

# tile_transpose: cb_src_tiles depth in blocks (reader assembles block k+1 while compute transposes block k); collapses to
# 1 when every core holds a single block, like cb_tile_block. cb_tile_block (compute -> writer) keeps TILE_CB_DEPTH.
SRC_TILES_CB_DEPTH = 2

# ---- CB indices ----
CB_TILE_BLOCK = 0  # finished output tiles (valid data + zeroed padding), reader (tile_transpose: compute) -> writer
CB_SRC_STAGING = 1  # row_gather: staged source bands (+ piece table); element gather SEGMENT: the staged-tile cache
CB_GATHER_PLAN = 2  # row_gather only: one page per block, the uniform-rows band plan, reader -> writer
CB_SRC_TILES = 3  # tile_transpose only: pre-transpose tiles (valid data + zeroed padding), reader -> compute
# row_shuffle: cb_src_tiles carries the source chunks (reader -> compute, one 16 x 16 face per page), cb_tile_block the
# scattered output chunks (compute -> writer), and this one a zeroed half tile (the head merge's padding halves)
CB_ZERO_HALF = 4
CB_WINDOW_SYNC = 5  # transposed-window path (Perf 2): the writer's half-tile signal to the transpose stage
NO_CB = 0xFF  # a CB index compile-time arg that names no CB
# GatherPlan (row_gather_common.hpp): 9 header words + 5 words per band (at most one band per plan tile)
PLAN_HEADER_WORDS = 9
PLAN_BAND_WORDS = 5

# row_shuffle (Perf 1): the reader pushes cb_src_tiles in batches of this many chunks (each under its own NoC transaction
# id), so the packer starts on the first chunks while the rest are on the wire (measured: 4 of 16, the bench default)
ROW_SHUFFLE_PUSH_CHUNKS = 4
# row_shuffle (Perf 2, perf_experiments/rs_overlap): views of at most this many units split each unit by face column
# (q-split: twice the units, so twice the cores at one unit per core). Measured (Blackhole, kernel ns): 32 tokens of a
# Qwen3 head split (8 units) f32 4452 -> 3437, bf16 3308 -> 2819; Qwen3 prefill of 128 tokens (32 units) 3-5 % slower
# (the per-transaction cost of the halved reads / writes outweighs the extra cores).
ROW_SHUFFLE_QSPLIT_MAX_UNITS = 16
# row_shuffle bfloat16 faces per DEST batch (Perf 3, perf_experiments/rs_bf16_batch): one raw srcA unpack MOP + one math
# MOP per batch; chunk-major = 4 chunks, one 4-face packer pass per face column (16 / 32 measured no better, and they
# leave more faces to shuffle after the last read lands)
ROW_SHUFFLE_KF_BF16 = 8

# data-movement regimes; tile_transpose = one of them + the transpose stage
REGIMES = ("tile_copy", "row_gather", "tile_copy_repeat", "element_gather_tile", "element_gather_general")
ELEMENT_GATHER_REGIMES = ("element_gather_tile", "element_gather_general")

_U32 = 0xFFFFFFFF


def _derive_tile_walk(src_shape, size, stride, storage_offset):
    """Host derivation of the tile walk (op_design.md -> Work Distribution -> Host derivation of the tile walk).

    Returns (walk, src_base_tile, last_tile_valid_rows, last_tile_valid_cols, tensor_out_tiles), with walk a list of
    MAX_WALK_RANK (extent, source-tile stride, dst page stride) triples: dim 0 = output tile column, dim 1 = output
    tile row (both kept, never merged or dropped), dims 2.. = outer dims with size > 1 (innermost first, merged when
    linear in source tiles — consecutive outer dims are always linear in dst pages), padded with (1, 0, 0). A repeat
    dim (stride 0) has source-tile stride 0.
    """
    W = src_shape[-1]
    H = src_shape[-2] if len(src_shape) >= 2 else 1
    src_tile_cols = -(-W // TILE_DIM)
    src_tile_rows = -(-H // TILE_DIM)

    def tile_of(e):
        m, rem = divmod(e, W * H)
        row, col = divmod(rem, W)
        return ((m * src_tile_rows + row // TILE_DIM) * src_tile_cols + col // TILE_DIM, row % TILE_DIM, col % TILE_DIM)

    W_o = size[-1]
    H_o = size[-2] if len(size) >= 2 else 1
    out_tile_cols = -(-W_o // TILE_DIM)
    out_tile_rows = -(-H_o // TILE_DIM)

    src_base_tile, r0, c0 = tile_of(storage_offset)
    assert r0 == 0 and c0 == 0, "tile_aligned view must start at in-tile position (0, 0)"

    # never evaluate tile_of for a dim of extent 1: its stride means nothing and may point past the storage
    tc_stride = tile_of(storage_offset + TILE_DIM * stride[-1])[0] - src_base_tile if out_tile_cols > 1 else 0
    tr_stride = tile_of(storage_offset + TILE_DIM * stride[-2])[0] - src_base_tile if out_tile_rows > 1 else 0
    walk = [(out_tile_cols, tc_stride, 1), (out_tile_rows, tr_stride, out_tile_cols)]

    outer = []
    dst_stride = out_tile_cols * out_tile_rows
    for k in range(len(size) - 3, -1, -1):  # innermost outer dim first
        if size[k] > 1:
            s = tile_of(storage_offset + stride[k])[0] - src_base_tile
            if outer and s == outer[-1][0] * outer[-1][1]:
                outer[-1] = (outer[-1][0] * size[k], outer[-1][1], outer[-1][2])  # linear with the previous dim: merge
            else:
                outer.append((size[k], s, dst_stride))
        dst_stride *= size[k]
    walk += outer
    assert len(walk) <= MAX_WALK_RANK
    walk += [(1, 0, 0)] * (MAX_WALK_RANK - len(walk))

    last_tile_valid_rows = H_o - TILE_DIM * (out_tile_rows - 1)
    last_tile_valid_cols = W_o - TILE_DIM * (out_tile_cols - 1)
    tensor_out_tiles = math.prod(size[:-2]) * out_tile_rows * out_tile_cols
    assert tensor_out_tiles == math.prod(e for e, _, _ in walk)
    return walk, src_base_tile, last_tile_valid_rows, last_tile_valid_cols, tensor_out_tiles


def _walk_start_state(start, walk, src_base_tile):
    """Mixed-radix digits of `start` over the walk extents (dim 0 fastest), the matching source tile id and dst page."""
    idx = []
    rem = start
    for extent, _, _ in walk:
        idx.append(rem % extent)
        rem //= extent
    src_tile = src_base_tile + sum(i * s for i, (_, s, _) in zip(idx, walk))
    dst_page = sum(i * d for i, (_, _, d) in zip(idx, walk))
    return idx, src_tile, dst_page


def _derive_repeat_walk(walk):
    """tile_copy_repeat: split the tile walk into the reader's walk over distinct source tiles and the writer's walk
    over output pages.

    Repeat dims are the outer dims whose source-tile stride is 0 (size > 1, stride 0): every index along them is the
    same source tile, so the whole output tile is the same. The reader walk drops them (tc and tr stay dims 0 and 1,
    where the reader's partial-tile classes look). The writer walk puts them innermost, followed by the reader walk's
    dims in the same order, so output position i of the writer walk is repeat index i % repeat_extent of distinct tile
    i // repeat_extent. Returns (reader_walk, writer_walk, num_repeat_dims, repeat_extent), both walks padded to
    MAX_WALK_RANK.
    """
    pad = (1, 0, 0)
    repeat = [d for d in walk[2:] if d[0] > 1 and d[1] == 0]
    distinct = walk[:2] + [d for d in walk[2:] if d[0] > 1 and d[1] != 0]
    writer = repeat + distinct
    assert len(writer) <= MAX_WALK_RANK
    return (
        distinct + [pad] * (MAX_WALK_RANK - len(distinct)),
        writer + [pad] * (MAX_WALK_RANK - len(writer)),
        len(repeat),
        math.prod(e for e, _, _ in repeat),
    )


def _transpose_dst_strides(walk, col_dim=0, row_dim=1):
    """tile_transpose: the walk enumerates PRE-transpose tiles (matrix b, pre tile row i, pre tile column j); pre tile
    (i, j) transposes into output tile (row j, column i), output page b * tiles_per_matrix + j * out_tile_cols + i with
    out_tile_cols = the pre tile rows (walk[row_dim]'s extent). So the column dim's dst page stride becomes that extent
    and the row dim's becomes 1; outer dims (and a gather dim) keep theirs: a matrix holds the same tile count."""
    walk = [list(w) for w in walk]
    walk[col_dim][2] = walk[row_dim][0]
    walk[row_dim][2] = 1
    return walk


def _transpose_compute_format(dtype):
    """tile_transpose CB data format and compute config per dtype: an integer format of the element width, so no float
    conversion happens anywhere (bit-exact). bfloat16 -> UInt16 (the 16-bit unpack -> srcA -> DEST path, measured
    bit-exact). 4-byte dtypes (Refinement 7) take transpose_tile's 32-bit unpack-to-DEST path, never the 19-bit source
    registers: Float32 / Int32 CB formats with fp32_dest_acc_en and UnpackToDestFp32 on the input CB (cb_src_tiles,
    consumed only by transpose_tile's unpack-to-DEST; measured bit-exact on NaN payloads, +-inf, -0.0, subnormals,
    1 + 2^-23 and the int32 extremes).
    Returns (cb_data_format, fp32_dest_acc_en, unpack_to_dest_on_input)."""
    if dtype == ttnn.bfloat16:
        return ttnn.uint16, False, False
    if dtype in (ttnn.float32, ttnn.int32):
        return dtype, True, True
    raise ValueError(f"tile_transpose: no bit-exact transpose format for {dtype}")


def _class_run_table(cls, valid_rows, valid_cols, face_row_bytes):
    """Byte runs of one partial-tile class, each packed as (start << 16) | length, at identical in-tile offsets in
    the source page and the slot. Data runs: the valid face-row bands (rows >= `rows` are never read). Zero runs:
    every other byte. Adjacent ranges of the same kind are coalesced. Column tails (padding columns inside the
    valid rows of column-partial tiles) are not in the table: they follow the read barrier."""
    face_bytes = FACE_DIM * face_row_bytes
    rows = valid_rows if cls & ROW_PARTIAL else TILE_DIM
    col_partial = bool(cls & COL_PARTIAL)
    right_faces_empty = col_partial and valid_cols <= FACE_DIM  # cols <= 16: faces 1, 3 carry no data
    segments = []  # (is_data, start, end)
    for f in range(NUM_FACES):
        p, q = divmod(f, 2)
        n_p = min(max(rows - FACE_DIM * p, 0), FACE_DIM)
        data = 0 if (right_faces_empty and q == 1) else n_p * face_row_bytes
        start = f * face_bytes
        for is_data, a, b in ((True, start, start + data), (False, start + data, start + face_bytes)):
            if b == a:
                continue
            if segments and segments[-1][0] == is_data and segments[-1][2] == a:
                segments[-1] = (is_data, segments[-1][1], b)
            else:
                segments.append((is_data, a, b))
    data_runs = [(a << 16) | (b - a) for d, a, b in segments if d]
    zero_runs = [(a << 16) | (b - a) for d, a, b in segments if not d]
    assert len(data_runs) <= MAX_DATA_RUNS and len(zero_runs) <= MAX_ZERO_RUNS
    return (
        [len(data_runs), len(zero_runs)]
        + data_runs
        + [0] * (MAX_DATA_RUNS - len(data_runs))
        + zero_runs
        + [0] * (MAX_ZERO_RUNS - len(zero_runs))
    )


def _derive_row_gather_walk(src_shape, size, stride, storage_offset, gather_group_extent=GATHER_GROUP_EXTENT):
    """Host derivation of row_gather's walk (op_design.md -> Regimes -> row_gather).

    Positions are element positions in src, split as (matrix, row, col) with row < H and col < W. Every delta is
    split the same way, so the reader adds a delta with at most one carry per component and never divides. A view
    tagged h_non_aligned starts every 32-element piece on a 32-aligned src column inside one src row (tag_alignment's
    w test), so (row, col) names one source face row pair: tile = m*STPM + (row>>5)*STC + (col>>5), in-tile row
    row & 31.

    Walk dims, each (extent, element delta, dst page stride): tc and tr are always kept (their indices carry the
    partial-tile classes); outer dims with size > 1 follow innermost first, merged when linear. When an outer dim steps
    by d whole source rows (0 < d < 32), up to GATHER_GROUP_EXTENT consecutive values of it move innermost, so the
    tiles of a core's block that share a source tile ask for adjacent rows of it and pass A stages them as one band.

    Returns a dict: walk (MAX_WALK_RANK entries), col_dim / row_dim (walk index of tc / tr), row_delta (the element
    delta between consecutive rows of an output tile), geometry (W, H, src tile cols, src tiles per matrix),
    valid rows / cols of the last tile row / column, tensor_out_tiles, gather_extent.
    """
    W = src_shape[-1]
    H = src_shape[-2] if len(src_shape) >= 2 else 1
    src_tile_cols = -(-W // TILE_DIM)
    src_tile_rows = -(-H // TILE_DIM)

    W_o = size[-1]
    H_o = size[-2] if len(size) >= 2 else 1
    out_tile_cols = -(-W_o // TILE_DIM)
    out_tile_rows = -(-H_o // TILE_DIM)
    t_h = stride[-2] if len(size) >= 2 else 0

    # never use the stride of a dim of extent 1: it means nothing and may point past the storage
    tc = [out_tile_cols, TILE_DIM * stride[-1] if out_tile_cols > 1 else 0, 1]
    tr = [out_tile_rows, TILE_DIM * t_h if out_tile_rows > 1 else 0, out_tile_cols]
    outer = []  # innermost first
    dst_stride = out_tile_cols * out_tile_rows
    for k in range(len(size) - 3, -1, -1):
        if size[k] > 1:
            if outer and stride[k] == outer[-1][0] * outer[-1][1]:
                outer[-1][0] *= size[k]  # linear with the previous dim in element space and in dst pages: merge
            else:
                outer.append([size[k], stride[k], dst_stride])
        dst_stride *= size[k]

    def rows_per_step(delta):  # d when delta is d whole src rows inside one src matrix, else 0
        return delta // W if delta % W == 0 and delta < W * H else 0

    walk, col_dim, row_dim, gather_extent = [tc, tr] + outer, 0, 1, 1
    candidates = [
        (rows_per_step(delta), i) for i, (_, delta, _) in enumerate(outer) if 0 < rows_per_step(delta) < TILE_DIM
    ]
    if candidates:
        d, i = min(candidates)
        extent, delta, dst = outer[i]
        cap = min(gather_group_extent, TILE_DIM // d, extent)
        group = max(g for g in range(1, cap + 1) if extent % g == 0)
        rest = outer[:i] + ([[extent // group, group * delta, group * dst]] if group < extent else []) + outer[i + 1 :]
        if group > 1 and 3 + len(rest) <= MAX_WALK_RANK:
            walk, col_dim, row_dim, gather_extent = [[group, delta, dst], tc, tr] + rest, 1, 2, group
    assert len(walk) <= MAX_WALK_RANK
    walk += [[1, 0, 0]] * (MAX_WALK_RANK - len(walk))

    tensor_out_tiles = math.prod(size[:-2]) * out_tile_rows * out_tile_cols
    assert tensor_out_tiles == math.prod(e for e, _, _ in walk)
    row_delta = t_h if H_o > 1 else 0
    return {
        "walk": walk,
        "col_dim": col_dim,
        "row_dim": row_dim,
        "row_delta": row_delta,
        # uniform rows: consecutive output rows are whole source matrices apart (or there is one row), so row r of
        # every tile is row 0's piece shifted by r * row_tile_step source tiles; None = general per-piece walk
        "row_tile_step": row_delta // (W * H) * src_tile_rows * src_tile_cols if row_delta % (W * H) == 0 else None,
        "W": W,
        "H": H,
        "src_tile_cols": src_tile_cols,
        "src_tiles_per_matrix": src_tile_rows * src_tile_cols,
        "valid_rows": H_o - TILE_DIM * (out_tile_rows - 1),
        "valid_cols": W_o - TILE_DIM * (out_tile_cols - 1),
        "tensor_out_tiles": tensor_out_tiles,
        "gather_extent": gather_extent,
    }


def _share_group_shape(rg, tensor_out_tiles, grid_cells):
    """row_gather shared staging: (n, c) = the share group's core count and tiles per core, or None.

    The cores of a group hold consecutive tiles of one gather group (walk dim 0 = the gather dim, extent G), so every
    plan row's bands are the same source rows for all of them. Needs uniform rows that are not repeated (every row its
    own staged set), more than one row, and G = n * c with c a divisor of G, at least MIN_TILES_PER_CORE, whose core
    count tensor_out_tiles / c fits the grid (the smallest such c: the most cores). Every core then holds exactly c
    tiles, one block."""
    G = rg["gather_extent"]
    if not GATHER_SHARE_STAGING or G < 2 or rg["col_dim"] != 1 or not rg["row_tile_step"]:
        return None
    if rg["row_delta"] == 0:  # one output row per tile: nothing to share
        return None
    for c in range(1, G):
        if G % c == 0 and c >= MIN_TILES_PER_CORE and c <= BLOCK_TILES_CAP and tensor_out_tiles // c <= grid_cells:
            assert tensor_out_tiles % c == 0  # the walk is whole gather groups
            return G // c, c
    return None


def _split_position(e, W, H):
    """Element index -> [matrix, row, col] (also used for deltas: each component stays below its radix)."""
    return [e // (W * H), e % (W * H) // W, e % W]


def _element_start_state(start, walk, W, H, storage_offset):
    """Per-core start of an element-space walk (row_gather, element gather): digits of `start` over the walk extents (dim
    0 fastest), the position of every level (level d = the tile whose digits 0..d-1 are zero and d.. are this core's,
    split as [matrix, row, col]), and the dst page."""
    idx = []
    rem = start
    for extent, _, _ in walk:
        idx.append(rem % extent)
        rem //= extent
    bases = []
    for d in range(len(walk)):
        e = storage_offset + sum(i * delta for i, (_, delta, _) in zip(idx[d:], walk[d:]))
        bases += _split_position(e, W, H)
    dst_page = sum(i * dst for i, (_, _, dst) in zip(idx, walk))
    return idx, bases, dst_page


def _row_gather_start_state(start, rg, storage_offset):
    """Per-core start of row_gather's walk (`_element_start_state` over rg's walk)."""
    return _element_start_state(start, rg["walk"], rg["W"], rg["H"], storage_offset)


def _reader_start_table(kind, assignments, table_cores, rect_w, repeat_extent, reader_walk, base):
    """Perf 2 (perf_experiments/start_table): the per-core start table the spread views' readers take instead of deriving
    their start on the core (CORE_START_FROM_INDEX), appended to their COMMON args (multicast once, no per-core dispatch
    cost): [rect_w, then one fixed-size entry per kernel core in row-major order (idle cores: zeros)].
      kind "tile":    [slots, source tile, digit 0, digit 1, first walk position]                  (tile_copy reader)
      kind "face":    [slots, digit 0, digit 1, level 0 (m, row, col), first walk position]          (FACE reader)
      kind "segment": [slots, first output tile, digit 0, digit 1, level 0, first walk position]     (SEGMENT, both RISCs)
    A one-slot core reads only its entry (no division, no split-arg load); a multi-slot core derives its other digits /
    levels from the first walk position as before. base: the walk's source base tile ("tile") or (W, H, storage offset)
    (the element kinds). Bounded at 8 words per core whatever the walk rank."""
    words = {"tile": 5, "face": 7, "segment": 8}[kind]
    table = [rect_w]
    for k in range(table_cores):
        if k >= len(assignments):
            table += [0] * words
            continue
        _, first, count = assignments[k]
        slot0 = first // repeat_extent
        slots = (first + count - 1) // repeat_extent - slot0 + 1
        if kind == "tile":
            idx, src_tile, _ = _walk_start_state(slot0, reader_walk, base)
            table += [slots, src_tile & _U32, idx[0], idx[1], slot0]
        else:
            W, H, storage_offset = base
            idx, levels, _ = _element_start_state(slot0, reader_walk, W, H, storage_offset)
            head = [slots] if kind == "face" else [slots, first]
            table += [*head, idx[0], idx[1], *levels[:3], slot0]
    return table


def _runs_aligned_at(src_shape, size, stride, storage_offset, granule):
    """tag_alignment's test for a run view (rows / slice / expand: every output row is one run of storage), at a granule
    of `granule` elements in both dims instead of the tile's 32: True when every output granule x granule block is one
    source block of that grid at identical in-block positions. At FACE_DIM it is element_gather_tile's FACE predicate:
    every output face is one source face (the source's face grid is the 16-grid of each matrix, whatever its tile
    padding). At TILE_DIM it equals tag_alignment(...) == "tile_aligned" for run views (pinned by a unit test)."""
    g = granule
    W = src_shape[-1]
    H = src_shape[-2] if len(src_shape) > 1 else 1
    H_o, t_h = (size[-2], stride[-2]) if len(size) > 1 else (1, 0)
    L, M, s = size[-1], H_o, t_h
    outer = [(z, t) for z, t in zip(size[:-2], stride[:-2]) if z > 1]
    steps = outer + ([(M, s)] if M > 1 else [])
    if W % g == 0:
        w_ok = storage_offset % g == 0 and all(t % g == 0 for _, t in steps)
    else:  # source rows end mid-block, so a run must also stay inside one source row
        w_ok = (
            all(x % W % g == 0 for x in [storage_offset] + [t for _, t in steps])
            and storage_offset % W + sum((z - 1) * (t % W) for z, t in steps) + L <= W
        )
    if not w_ok:
        return False
    if M > 1 and s != W:
        return False
    if H == 1:
        return M == 1
    if storage_offset % W + sum((z - 1) * (t % W) for z, t in outer) + L > W:
        return False
    if H % g == 0:
        return storage_offset // W % g == 0 and all(t // W % g == 0 for _, t in outer)
    return (
        all(x // W % H % g == 0 for x in [storage_offset] + [t for _, t in outer])
        and storage_offset // W % H + sum((z - 1) * (t // W % H) for z, t in outer) + M <= H
    )


def _segment_step_table(step):
    """element gather SEGMENT: for each in-face index x (0..15) of an element, how many steps of `step` (a component of
    the split column delta) stay inside its face, the element itself included; FACE_DIM when the component is 0 (never
    binds: a segment is at most one output face row). Packed 4 per word, little-endian, for the kernel's byte reads."""
    table = [FACE_DIM if step == 0 else (FACE_DIM - 1 - x) // step + 1 for x in range(FACE_DIM)]
    return [sum(v << (8 * i) for i, v in enumerate(table[k : k + 4])) for k in range(0, FACE_DIM, 4)]


def _row_gather_staging(tile_bytes, face_row_bytes):
    """Per-tile staging bounds of row_gather's cb_src_staging (the reader checks them; see row_gather_common.hpp).

    General path: two face-column regions of 32 pieces per tile at max(alignment, face row) each, then the piece
    table (one L1 address per piece). Uniform path: 32 row sets, each holding the block's bands; per piece a band
    costs at most 2 * (face row + alignment) staged as two reads, or face row + (face + alignment) / GATHER_MERGE_ROWS
    staged as one merged read, plus one alignment unit per row set.
    """
    face_bytes = FACE_DIM * face_row_bytes
    align = MAX_DRAM_READ_ALIGNMENT
    general_half_per_tile = TILE_DIM * max(align, face_row_bytes)
    general_per_tile = 2 * general_half_per_tile + TILE_DIM * 4
    piece = max(2 * (face_row_bytes + align), face_row_bytes + -(-(face_bytes + align) // GATHER_MERGE_ROWS))
    uniform_per_tile = TILE_DIM * (piece + align)
    return {
        "general_half_per_tile": general_half_per_tile,
        "bytes_per_tile": max(general_per_tile, uniform_per_tile),
        "uniform_per_piece": piece + align,  # one tile's piece in one row set (shared staging sizes row sets by it)
    }


def create_program_descriptor(src, output, size, stride, storage_offset, regime="tile_copy", transpose=False):
    """`regime` is the data-movement regime of the view (size, stride, storage_offset). transpose=True builds
    tile_transpose: (size, stride) is then the PRE-transpose view (the output's last two dims swapped back), `output` the
    transposed tensor, and a compute stage transposes every tile between the reader and the writer."""
    assert regime in REGIMES, regime
    assert GATHER_CHUNK_ROWS & (GATHER_CHUNK_ROWS - 1) == 0 and 1 <= GATHER_CHUNK_ROWS <= TILE_DIM
    src_shape = tuple(int(d) for d in src.shape)
    repeat_extent = 1  # output tiles per distinct source tile in walk order (tile_copy_repeat only; 1 elsewhere)
    num_repeat_dims = 0
    element = regime in ELEMENT_GATHER_REGIMES
    face_mode = False  # element gather: FACE (one DRAM read per output face) instead of SEGMENT (staged RISC copies)
    if regime in ("tile_copy", "tile_copy_repeat"):
        walk, src_base_tile, valid_rows, valid_cols, tensor_out_tiles = _derive_tile_walk(
            src_shape, size, stride, storage_offset
        )
        if transpose:
            walk = _transpose_dst_strides(walk)
        reader_walk = writer_walk = walk  # writer_walk: the dst-page walk (REPEAT_WALK writer branch)
        if regime == "tile_copy_repeat":
            reader_walk, writer_walk, num_repeat_dims, repeat_extent = _derive_repeat_walk(walk)
            assert repeat_extent > 1, "tile_copy_repeat needs a repeat dim"
    elif element:
        # row_gather's element-space walk in output order (no gather group: dims 0 / 1 stay the tile column / row, which
        # the partial-tile classes and the tile_copy writer's zero fill read); repeat dims (element delta 0) leave the
        # reader's walk as in tile_copy_repeat, so each distinct output tile is gathered once
        eg = _derive_row_gather_walk(src_shape, size, stride, storage_offset, gather_group_extent=1)
        walk = _transpose_dst_strides(eg["walk"]) if transpose else eg["walk"]
        reader_walk = writer_walk = walk
        if any(extent > 1 and delta == 0 for extent, delta, _ in walk[2:]):
            reader_walk, writer_walk, num_repeat_dims, repeat_extent = _derive_repeat_walk(walk)
        valid_rows, valid_cols, tensor_out_tiles = eg["valid_rows"], eg["valid_cols"], eg["tensor_out_tiles"]
        face_mode = regime == "element_gather_tile" and _runs_aligned_at(
            src_shape, size, stride, storage_offset, FACE_DIM
        )
    else:
        rg = _derive_row_gather_walk(src_shape, size, stride, storage_offset)
        if transpose:
            rg["walk"] = _transpose_dst_strides(rg["walk"], rg["col_dim"], rg["row_dim"])
        valid_rows, valid_cols, tensor_out_tiles = rg["valid_rows"], rg["valid_cols"], rg["tensor_out_tiles"]
    assert tensor_out_tiles == output.buffer_num_pages(), (tensor_out_tiles, output.buffer_num_pages())

    tile_bytes = src.buffer_page_size()  # one TILE page; output has the same dtype, so the same page
    assert tile_bytes == output.buffer_page_size()

    # ---- work distribution: dst-major, contiguous ranges of the walk, row-wise (same for every regime) ----
    device = src.device()
    grid = device.compute_with_storage_grid_size()
    light = (size[-2] if len(size) >= 2 else 1) <= LIGHT_VIEW_MAX_ROWS
    segment_mode = element and not face_mode  # element gather by staged RISC copies
    repeat_view = regime == "tile_copy_repeat" and not transpose
    if light:
        min_tiles_per_core = MIN_TILES_PER_CORE_LIGHT
    elif element:
        min_tiles_per_core = MIN_TILES_PER_CORE_ELEMENT
    elif transpose:
        min_tiles_per_core = MIN_TILES_PER_CORE_TRANSPOSE
    elif repeat_view:
        min_tiles_per_core = MIN_TILES_PER_CORE_REPEAT
    elif regime == "tile_copy":
        min_tiles_per_core = MIN_TILES_PER_CORE_COPY
    else:
        min_tiles_per_core = MIN_TILES_PER_CORE
    # views spread over the grid at a few tiles per core: the light views, the element gather views, the repeat views and
    # the transposes; they get no per-core runtime args (CORE_START_FROM_INDEX: each core derives its start state) and
    # whole grid rows (LIGHT_VIEW_FULL_ROWS)
    spread = light or element or repeat_view or transpose
    from_index = CORE_START_FROM_INDEX is True or (CORE_START_FROM_INDEX == "light" and spread)
    # ZERO_FILL_IN_WRITER for this view: only a view with partial tiles has padding to fill; a full-tile view builds the
    # kernels exactly as without the knob (no writer fill code, no per-core class args)
    # tile_transpose: the writer drains the compute output, so the padding is filled by the reader, in pre-transpose
    # coordinates (into cb_src_tiles, which the writer never sees)
    zero_fill_in_writer = ZERO_FILL_IN_WRITER and (valid_rows < TILE_DIM or valid_cols < TILE_DIM) and not transpose
    # the writer walks dst pages (REPEAT_WALK branch) for repeat dims and for transposed tiles; otherwise the walk is in
    # dst page order
    dst_walk = num_repeat_dims > 0 or transpose
    # the reader's output CB: cb_tile_block, or cb_src_tiles in front of the transpose stage
    cb_reader_out = CB_SRC_TILES if transpose else CB_TILE_BLOCK
    # row_gather shared staging: n cores of c tiles per gather group (None: per-core staging)
    num_cores_target = min(grid.x * grid.y, max(1, -(-tensor_out_tiles // min_tiles_per_core)))
    share = None
    if regime == "row_gather" and not transpose and not light:
        share = _share_group_shape(rg, tensor_out_tiles, grid.x * grid.y)
        # only at the per-core path's core count or more: the moves (one NoC read per face-row piece, the same count
        # either way) are spread over the cores, so fewer cores cost more than the shared bands save (measured: head
        # merge 512 tiles, shared on 64 cores 12.1 us vs per-core staging on 110 cores 8.8 us)
        if share is not None and tensor_out_tiles // share[1] < num_cores_target:
            share = None
    if share is not None:
        num_cores_target = tensor_out_tiles // share[1]
    core_set = ttnn.num_cores_to_corerangeset(num_cores_target, grid, True)
    rect_w = min(num_cores_target, grid.x)  # row width of the row-major core order (work_split_common.hpp)
    kernel_cores = None  # the kernels' core set: all_cores (the busy cores), or whole rows for a light view
    if spread and LIGHT_VIEW_FULL_ROWS and from_index:
        rect_h = -(-num_cores_target // rect_w)
        kernel_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(rect_w - 1, rect_h - 1))})
    # split unit: whole repeat groups (repeat_extent output tiles of one source tile) when every core can get one, so no
    # group is cut and each source tile is read by exactly one core; else single output tiles (a cut group is read by
    # each core that holds part of it). 1 for the regimes without repeat dims.
    split_unit = repeat_extent if tensor_out_tiles // repeat_extent >= num_cores_target else 1
    (_, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2) = ttnn.split_work_to_cores(
        core_set, tensor_out_tiles // split_unit, row_wise=True
    )
    assignments = []  # (core, first output tile in walk order, output tiles), in the split's row-wise core order
    start = 0
    for group, units in ((core_group_1, units_per_core_1), (core_group_2, units_per_core_2)):
        if units == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            assignments.append((core, start, units * split_unit))
            start += units * split_unit
    assert start == tensor_out_tiles
    # CORE_START_FROM_INDEX: the kernels recompute each core's range from [core-set width, n1, u1, u2, split_unit, live
    # rank of the kernel's walk] and the core's row-major linear index in the core set (work_split_common.hpp); hold the
    # split to that contract
    n1 = len(ttnn.corerange_to_cores(core_group_1, None, True)) if units_per_core_1 else 0
    split_args = [rect_w, len(assignments), n1, units_per_core_1, units_per_core_2, split_unit]
    table_cores = rect_w * -(-num_cores_target // rect_w)  # start-table entries: every core of the row-major rectangle

    def live_rank(walk):  # 1 + the highest dim of extent > 1 (walk_digits / the level loop stop there)
        return max([d + 1 for d, w in enumerate(walk) if w[0] > 1], default=1)

    for k, (core, first, count) in enumerate(assignments):
        assert core.y * rect_w + core.x == k, (k, core)
    if kernel_cores is None:
        kernel_cores = all_cores
        units = units_per_core_1 if k < n1 else units_per_core_2
        first_unit = k * units_per_core_1 if k < n1 else n1 * units_per_core_1 + (k - n1) * units_per_core_2
        assert (first, count) == (first_unit * split_unit, units * split_unit), (k, first, count)

    def core_slots(first, count):
        """cb_tile_block slots a core fills for output tiles [first, first + count) of the walk: one per distinct source
        tile (repeat group touched); = count when repeat_extent is 1."""
        return (first + count - 1) // repeat_extent - first // repeat_extent + 1

    # ---- block knobs (derived once, here) ----
    core_slots_max = max(core_slots(first, count) for _, first, count in assignments)
    blocks_per_core = TRANSPOSE_BLOCKS_PER_CORE if transpose else TARGET_BLOCKS_PER_CORE
    block_tiles = min(-(-core_slots_max // blocks_per_core), BLOCK_TILES_CAP)
    if BALANCED_BLOCKS:  # the same block count, evened out (38 tiles: 19 + 19 instead of 32 + 6)
        block_tiles = -(-core_slots_max // -(-core_slots_max // block_tiles))
    face_row_bytes = FACE_DIM * src.element_size()
    plan_tiles = block_tiles  # row_gather: tiles one band plan covers (its arrays' capacity)
    if regime == "row_gather":
        stage = _row_gather_staging(tile_bytes, face_row_bytes)
        block_tiles = max(1, min(block_tiles, GATHER_STAGING_BUDGET // stage["bytes_per_tile"]))
        plan_tiles = block_tiles
        if share is not None:
            share_n, share_c = share
            # every core holds share_c tiles in one block; its plan covers the whole gather group
            assert all(count == share_c for _, _, count in assignments) and block_tiles == share_c, (share, block_tiles)
            plan_tiles = share_n * share_c
    num_blocks_max = -(-core_slots_max // block_tiles)
    cb_depth_blocks = min(TILE_CB_DEPTH, num_blocks_max)  # a single-block core gains nothing from a second slot
    # streaming push: the tile_copy reader's blocks (and the transpose / writer behind it) in sub-blocks of push_tiles
    # slots, when the reader has no padding work (zero fill in the writer or full tiles; no column tails)
    reader_pads = (valid_rows < TILE_DIM or valid_cols < TILE_DIM) and not zero_fill_in_writer
    col_tails = valid_cols < TILE_DIM and valid_cols != FACE_DIM
    push_tiles = block_tiles
    stream_knob = STREAM_PUSH_TILES_TRANSPOSE if transpose else STREAM_PUSH_TILES
    if stream_knob and regime in ("tile_copy", "tile_copy_repeat") and not (reader_pads or col_tails or BANK_STAGGER):
        # the smallest divisor of block_tiles from the knob up that keeps every sub-block on its own transaction id
        push_tiles = next(
            d
            for d in range(min(stream_knob, block_tiles), block_tiles + 1)
            if block_tiles % d == 0 and block_tiles // d <= NOC_MAX_TRANSACTION_ID
        )

    # ---- circular buffers ----
    # tile_transpose: both tile CBs pass through unpack / DEST / pack, so they carry the bit-exact integer format;
    # elsewhere cb_tile_block is a dataflow-only payload in src's dtype
    tile_format = src.dtype
    tile_cbs = [(CB_TILE_BLOCK, cb_depth_blocks)]  # (CB index, depth in blocks)
    if transpose:
        tile_format, fp32_dest_acc_en, unpack_to_dest = _transpose_compute_format(src.dtype)
        tile_cbs.append((CB_SRC_TILES, min(SRC_TILES_CB_DEPTH, num_blocks_max)))
    cbs = [
        ttnn.CBDescriptor(
            total_size=depth * block_tiles * tile_bytes,
            core_ranges=kernel_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=tile_format, page_size=tile_bytes)
            ],
        )
        for index, depth in tile_cbs
    ]
    # element gather SEGMENT, both RISCs gather (Perf 1): the writer takes rows [split, rows) of every output tile
    # wherever it is the plain tile_copy writer draining the reader's CB with the start derived on the core. Where it
    # cannot take part — a transpose stage (the writer drains compute) or a repeat walk (each slot goes to several
    # pages) — the reader gathers alone.
    segment_split = segment_mode and not dst_walk and from_index and not BANK_STAGGER and push_tiles == block_tiles
    if segment_mode:
        stage_tiles = ELEMENT_STAGE_BUDGET // tile_bytes  # per gathering RISC
        assert stage_tiles >= FACE_DIM, "an output face row can need one staged tile per element"
        cbs.append(
            ttnn.CBDescriptor(
                total_size=(2 if segment_split else 1) * stage_tiles * tile_bytes,
                core_ranges=kernel_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_SRC_STAGING, data_format=src.dtype, page_size=tile_bytes)
                ],
            )
        )
    if regime == "row_gather":
        stage_half_bytes = block_tiles * stage["general_half_per_tile"]
        stage_bytes = block_tiles * stage["bytes_per_tile"]
        if share is not None:
            # a core stages its owner rows (<= ceil(32 / n)) of the whole group's bands: one row set per row
            share_set_bytes = plan_tiles * stage["uniform_per_piece"] + MAX_DRAM_READ_ALIGNMENT
            stage_bytes = max(stage_bytes, -(-TILE_DIM // share_n) * share_set_bytes)
        plan_page_bytes = 4 * (PLAN_HEADER_WORDS + PLAN_BAND_WORDS * plan_tiles)
        for index, nbytes in ((CB_SRC_STAGING, stage_bytes), (CB_GATHER_PLAN, plan_page_bytes)):
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=nbytes,
                    core_ranges=kernel_cores,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=index, data_format=src.dtype, page_size=nbytes)
                    ],
                )
            )

    # ---- runtime args ----
    class_tables = []
    for cls in range(1, NUM_PARTIAL_CLASSES + 1):
        class_tables += _class_run_table(cls, valid_rows, valid_cols, face_row_bytes)
    if element:
        W, H = eg["W"], eg["H"]
        t_w = stride[-1] if size[-1] > 1 else 0  # a dim of extent 1 never steps
        col_step = _split_position(t_w, W, H)
        reader_common = [
            src.buffer_address(),
            valid_rows,
            valid_cols,
            W,
            H,
            eg["src_tile_cols"],
            eg["src_tiles_per_matrix"],
            # one output row, one output column, a face of rows, a face of columns (unused ones never step)
            *_split_position(eg["row_delta"], W, H),
            *col_step,
            *_split_position(FACE_DIM * eg["row_delta"], W, H),
            *_split_position(FACE_DIM * t_w, W, H),
            *_segment_step_table(col_step[2]),  # in-face steps along the column step: by in-face column, then row
            *_segment_step_table(col_step[1]),
            *[extent for extent, _, _ in reader_walk],
            *[c for _, delta, _ in reader_walk for c in _split_position(delta, W, H)],
            *class_tables,
        ]
        if from_index:
            reader_common += [storage_offset, repeat_extent, *split_args, live_rank(reader_walk)]
            reader_common += _reader_start_table(
                "face" if face_mode else "segment",
                assignments,
                table_cores,
                rect_w,
                repeat_extent,
                reader_walk,
                (W, H, storage_offset),
            )
    elif regime != "row_gather":
        reader_common = [
            src.buffer_address(),
            valid_rows,
            valid_cols,
            *[extent for extent, _, _ in reader_walk],
            *[s & _U32 for _, s, _ in reader_walk],
            *class_tables,
        ]
        if from_index:
            reader_common += [src_base_tile & _U32, repeat_extent, *split_args, live_rank(reader_walk)]
            reader_common += _reader_start_table(
                "tile", assignments, table_cores, rect_w, repeat_extent, reader_walk, src_base_tile
            )
    if regime != "row_gather":
        writer_common = [output.buffer_address()]
        if dst_walk:
            writer_common += [
                num_repeat_dims,
                *[extent for extent, _, _ in writer_walk],
                *[dst for _, _, dst in writer_walk],
            ]
        # zero-fill placement (only with the writer fill): the slot classes follow the reader walk's tile column / row
        if zero_fill_in_writer:
            writer_common += [valid_rows, valid_cols, reader_walk[0][0], reader_walk[1][0], *class_tables]
        if from_index:
            writer_walk_rank = live_rank(writer_walk) if dst_walk else 1  # walk in dst page order: no digits
            writer_common += [*split_args, writer_walk_rank, repeat_extent]
    else:
        W, H = rg["W"], rg["H"]
        reader_common = [
            src.buffer_address(),
            valid_rows,
            valid_cols,
            W,
            H,
            rg["src_tile_cols"],
            rg["src_tiles_per_matrix"],
            rg["col_dim"],
            rg["row_dim"],
            *_split_position(rg["row_delta"], W, H),
            1 if rg["row_tile_step"] is not None else 0,  # uniform rows: the reader's band plan holds for every row
            rg["row_tile_step"] or 0,
            *[extent for extent, _, _ in rg["walk"]],
            *[c for _, delta, _ in rg["walk"] for c in _split_position(delta, W, H)],
            *class_tables,
        ]
        writer_common = [
            output.buffer_address(),
            src.buffer_address(),
            valid_cols,
            *[extent for extent, _, _ in rg["walk"]],
            *[dst for _, _, dst in rg["walk"]],
        ]
        # zero-fill placement (only with the writer fill): the classes follow the walk's (gather group,) tile column,
        # tile row dims
        if zero_fill_in_writer:
            writer_common += [valid_rows, rg["col_dim"], *class_tables]
        if from_index:
            reader_common += [storage_offset, *split_args, live_rank(rg["walk"])]
            writer_common += [*split_args, live_rank(rg["walk"])]
        if share is not None:
            # shared staging: [n, c, core-set row width, NoC xy of every busy core in split order (x | y << 16)]
            coords = []
            for core, _, _ in assignments:
                v = device.worker_core_from_logical_core(core)
                coords.append(v.x | (v.y << 16))
            share_common = [share_n, share_c, rect_w, *coords]
            reader_common += share_common
            writer_common += share_common

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for core, first, count in [] if from_index else assignments:
        if regime == "row_gather":
            idx, bases, dst_page = _row_gather_start_state(first, rg, storage_offset)
            reader_rt[core.x][core.y] = [count, *idx, *bases]
            writer_rt[core.x][core.y] = [count, dst_page, *idx]
            continue
        # the reader: the distinct output tiles of this core's range (one per repeat group; else every output tile)
        slots = core_slots(first, count)
        if element:
            idx, levels, _ = _element_start_state(first // repeat_extent, reader_walk, W, H, storage_offset)
            reader_rt[core.x][core.y] = [slots, *idx, *levels]
        else:
            idx, src_tile, _ = _walk_start_state(first // repeat_extent, reader_walk, src_base_tile)
            reader_rt[core.x][core.y] = [slots, src_tile & _U32, *idx]
        if not dst_walk:
            writer_args = [count, first]  # walk order = dst page order
        else:
            widx, _, dst_page = _walk_start_state(first, writer_walk, 0)
            writer_args = [slots, count, dst_page, *widx]
        if zero_fill_in_writer:
            writer_args += [idx[0], idx[1]]  # zero-fill placement: the first slot's tile column / row
        writer_rt[core.x][core.y] = writer_args

    # ---- kernels ----
    # every writer: [ZERO_FILL_IN_WRITER, the class-table layout and class bits] (partial_tile_common.hpp)
    partial_tile_ct = [1 if zero_fill_in_writer else 0, MAX_DATA_RUNS, MAX_ZERO_RUNS, ROW_PARTIAL, COL_PARTIAL]
    start_ct = 1 if from_index else 0  # every kernel: CORE_START_FROM_INDEX for this view
    if regime != "row_gather":
        if element:
            reader_source = (
                "aten_strided_copy_element_gather_reader.cpp"
                if face_mode
                else "aten_strided_copy_element_segment_reader.cpp"
            )
            reader_ct = [cb_reader_out, block_tiles, tile_bytes, 1 if face_mode else 0, CB_SRC_STAGING]
            reader_ct.append(stage_tiles if segment_mode else 0)
        else:
            reader_source = "aten_strided_copy_reader.cpp"
            reader_ct = [cb_reader_out, block_tiles, tile_bytes]
        stagger_width = rect_w if BANK_STAGGER else 0  # BANK_STAGGER: the core-set row width (core index), 0 = off
        writer_source = "aten_strided_copy_writer.cpp"
        # REPEAT_WALK: 0 = tile_copy (contiguous dst pages, one write per slot); 1 = the dst-page walk: tile_copy_repeat
        # (one write per output page of the slot's repeat group) and tile_transpose (transposed page strides)
        writer_ct = [CB_TILE_BLOCK, block_tiles, tile_bytes, 1 if dst_walk else 0, MAX_WALK_RANK]
        writer_ct += partial_tile_ct + [start_ct, stagger_width, push_tiles]
        writer_ct.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    else:
        reader_source = "aten_strided_copy_row_gather_reader.cpp"
        reader_ct = [
            cb_reader_out,
            block_tiles,
            tile_bytes,
            CB_SRC_STAGING,
            stage_half_bytes,
            stage_bytes,
            GATHER_CHUNK_ROWS,
            CB_GATHER_PLAN,
            plan_page_bytes,
            GATHER_MERGE_ROWS,
            0
            if transpose
            else GATHER_SPLIT_ROWS,  # tile_transpose: the writer drains compute, the reader gathers alone
        ]
        writer_source = "aten_strided_copy_row_gather_writer.cpp"
        writer_ct = [CB_TILE_BLOCK, block_tiles, tile_bytes, CB_SRC_STAGING, CB_GATHER_PLAN, GATHER_CHUNK_ROWS]
        writer_ct.append(MAX_WALK_RANK)
        writer_ct += partial_tile_ct + [start_ct]
        writer_ct += [1 if share is not None else 0, plan_tiles, SHARE_SEM_ID, GATHER_SHARE_STAGERS]  # shared staging
        writer_ct.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
        writer_ct.extend(ttnn.TensorAccessorArgs(src).get_compile_time_args())
    reader_ct += [MAX_WALK_RANK, MAX_DATA_RUNS, MAX_ZERO_RUNS, ROW_PARTIAL, COL_PARTIAL, partial_tile_ct[0], start_ct]
    if regime in ("tile_copy", "tile_copy_repeat"):
        reader_ct += [stagger_width, push_tiles]
    if regime == "row_gather":
        reader_ct += [1 if share is not None else 0, plan_tiles, SHARE_SEM_ID, GATHER_SHARE_STAGERS]  # shared staging
    # the src accessor's args follow (SRC_ACCESSOR_CT_ARG in each reader: 12 for tile_copy, 22 for row_gather, 13 for
    # the element gather)
    reader_ct.extend(ttnn.TensorAccessorArgs(src).get_compile_time_args())
    if regime == "row_gather":
        # the general path's mechanism (Perf 1): segment runs when consecutive output rows are consecutive source rows
        # (windows / narrowed rows), else per piece; compile-time so a kernel carries only the path its view takes
        general_runs = rg["row_tile_step"] is None and _split_position(rg["row_delta"], rg["W"], rg["H"]) == [0, 1, 0]
        reader_ct.append(1 if general_runs else 0)
    if segment_mode:
        reader_ct.append(2 if segment_split else 1)  # halves: the RISCs that gather
    if segment_split:
        # the element segment writer: the tile_copy writer's args, then [index of the reader's common args inside its
        # own, cb_src_staging, staged-tile slots per RISC, src accessor args]; its common args: its own, then the
        # reader's (it derives the same walk); its staging half follows the reader's in cb_src_staging
        writer_source = "aten_strided_copy_element_segment_writer.cpp"
        writer_ct += [len(writer_common), CB_SRC_STAGING, stage_tiles]
        writer_ct.extend(ttnn.TensorAccessorArgs(src).get_compile_time_args())
        writer_common = writer_common + reader_common
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / reader_source),
        core_ranges=kernel_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=reader_common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / writer_source),
        core_ranges=kernel_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=writer_common,
        config=ttnn.WriterConfigDescriptor(),
    )

    kernels = [reader, writer]
    if transpose:
        # transpose_tile_block: no per-core args; the slot count comes from the split ([work_split::SPLIT_ARGS, repeat
        # extent]; the live-rank slot is unused there)
        compute_config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=fp32_dest_acc_en)
        if unpack_to_dest:
            modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
            modes[CB_SRC_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
            compute_config.unpack_to_dest_mode = modes
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "aten_strided_copy_transpose_compute.cpp"),
                core_ranges=kernel_cores,
                compile_time_args=[CB_SRC_TILES, CB_TILE_BLOCK, block_tiles, push_tiles, NO_CB],
                runtime_args=ttnn.RuntimeArgs(),
                common_runtime_args=[*split_args, 1, repeat_extent],
                config=compute_config,
            )
        )
    semaphores = []
    if share is not None:  # the share group handshake (row_gather_common.hpp)
        semaphores.append(ttnn.SemaphoreDescriptor(id=SHARE_SEM_ID, core_ranges=kernel_cores, initial_value=0))
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)


# ---------------------------------------------------------------------------
# row_shuffle (Perf 1): the head split / head merge as a compute-engine row shuffle (row_shuffle_common.hpp)
# ---------------------------------------------------------------------------


def row_shuffle_plan(src_shape, size, stride, storage_offset):
    """The row_shuffle geometry of a view, or None when its unit mapping cannot express the view (the op then keeps
    row_gather). Expressible: out = src.transpose(-3, -2) of src [*batch, A, B, D] read whole — storage offset 0, the
    batch dims and the three last dims in place (a dim of size 1 may carry any stride) — with D a multiple of 32 (whole
    tile columns). A and B need not be multiples of 16 (perf_experiments/rs_partial): a unit moves 16 x 16 face rows, the
    last 16-block of each may be partial (a_last / b_last valid). That is every Qwen3 / Llama head split and head merge,
    any token / head count (8-head GQA splits included), any batch; windows, offsets and partial columns are not
    (row_gather). (One-row views — decode, A = 1 — are expressible, but the op dispatches them to the light row path,
    measured faster.) Returns a dict: units and the geometry args (row_shuffle_common.hpp)."""
    src_shape = [int(v) for v in src_shape]
    if storage_offset != 0 or len(src_shape) < 3 or len(size) != len(src_shape):
        return None
    *batch, a, b, d = src_shape
    if d % TILE_DIM or a == 0 or b == 0 or d == 0:
        return None
    if list(size) != [*batch, b, a, d]:
        return None
    contiguous = [1] * len(src_shape)
    for k in range(len(src_shape) - 2, -1, -1):
        contiguous[k] = contiguous[k + 1] * src_shape[k + 1]
    want = [*contiguous[:-3], contiguous[-2], contiguous[-3], 1]  # the B dim (stride D) before the A dim (stride B D)
    if any(sz != 1 and st != w for sz, st, w in zip(size, stride, want)):
        return None
    n_batch = math.prod(batch) if batch else 1
    ct_n = d // TILE_DIM
    br = -(-b // TILE_DIM)  # source tile rows per source matrix
    ar = -(-a // TILE_DIM)  # output tile rows per output matrix
    a16, b16 = -(-a // FACE_DIM), -(-b // FACE_DIM)  # 16-blocks, the last one possibly partial
    return {
        "units": n_batch * b16 * a16 * ct_n,
        "a16": a16,
        "b16": b16,
        "ct_n": ct_n,
        "src_mat_pages": br * ct_n,
        "dst_mat_pages": ar * ct_n,
        "src_batch_pages": a * br * ct_n,
        "dst_batch_pages": b * ar * ct_n,
        # the last A block is an even 16-row half (A % 32 in [1, 16]): its output tiles' other half is padding
        "zero_last": 1 if 1 <= a % TILE_DIM <= FACE_DIM else 0,
        "a_last": a - FACE_DIM * (a16 - 1),  # source chunks of the last A block (its chunks >= a_last: zero slots)
        "b_last": b - FACE_DIM * (b16 - 1),  # output chunks of the last B block (its chunks >= b_last: not written)
    }


def create_row_shuffle_descriptor(src, output, plan):
    """ProgramDescriptor of the row_shuffle regime (row_shuffle_common.hpp): reader (one DRAM read per source chunk /
    face, trid-batched pushes) -> compute (batched raw unpack + 4-interface packer scatter) -> writer (chunk / face /
    face-piece writes, early zero halves). Units go round robin over the fewest cores that give the busiest core's finish
    time (measured: T = 512 14.8 -> 11.6 us against contiguous blocks); every kernel derives its units on the core (no
    per-core runtime args). Bit-exact formats: _transpose_compute_format (bfloat16 as UInt16; 4-byte dtypes unpack to
    DEST in 32 bits).

    Perf 2 (perf_experiments/rs_overlap) pipelines a core's read -> shuffle -> write chain, one rule over the unit count
    and the face size:
      - at most ROW_SHUFFLE_QSPLIT_MAX_UNITS units: q-split units (one face column each, twice the cores), and for
        4-byte dtypes each output face is written in two row pieces as soon as they are packed;
      - else one unit per core with 4-byte dtypes: face-column-major reads (face column 0 of every chunk first), so
        face column 0 is shuffled and written while face column 1 is on the wire, + the two-piece face writes;
      - else (several units per core, or bfloat16 above the q-split range) the chunk-major reads and the face-column /
        chunk writes: there, measured, 512-B face reads cost 10-17 % (bf16) and face-major reads +7 % on multi-unit
        cores (f32, 512 tokens).
    The compute is raw LLK on every dtype, cb_in pages of 4 faces: 4-byte dtypes unpack to DEST, one call per batch of
    8 / 16 faces (Perf 2: 77 -> 17 ns per face); bfloat16 one srcA unpack MOP + one math MOP per batch of
    ROW_SHUFFLE_KF_BF16 faces (Perf 3: 39 -> 12-14 ns per face); both pack with 4-interface packer passes."""
    device = src.device()
    grid = device.compute_with_storage_grid_size()
    fmt, fp32_dest_acc_en, unpack_to_dest = _transpose_compute_format(src.dtype)
    face_bytes = FACE_DIM * FACE_DIM * src.element_size()
    tile_bytes = NUM_FACES * face_bytes
    chunk_bytes = 2 * face_bytes
    four_byte = face_bytes >= 1024  # 1-KiB faces: face reads / two-piece face writes pay off

    nq = 1 if plan["units"] <= ROW_SHUFFLE_QSPLIT_MAX_UNITS else 2  # face columns per kernel unit
    units = plan["units"] * (2 // nq)
    n_cores = min(grid.x * grid.y, units)
    per_core = -(-units // n_cores)  # units of the busiest core; the fewest cores with that finish time
    n_cores = -(-units // per_core)
    ranges = []
    for y in range(-(-n_cores // grid.x)):
        x_end = min(grid.x, n_cores - y * grid.x) - 1
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(x_end, y)))
    cores = ttnn.CoreRangeSet(ranges)

    depth = 2 if per_core > 1 else 1  # unit u + 1's reads overlap unit u's compute / writes
    split_push = per_core == 1  # one unit per core: the writer stores face column 0 while face column 1 is packed
    face_major = nq == 2 and per_core == 1 and four_byte  # face-column-major reads
    ws = 2 if four_byte and (nq == 1 or face_major) else 1  # row pieces per output face write
    halves = 2 if (split_push and nq == 2) else 1
    # the compute's raw LLK path, cb_in pages of 4 faces (whole 32 x 32 tiles), one unpack per DEST batch: 4-byte dtypes
    # unpack to the 32-bit DEST (Perf 2, perf_experiments/rs_compute_32bit), 8 faces face-column-major / q-split, 16
    # chunk-major; bfloat16 through srcA (Perf 3, perf_experiments/rs_bf16_batch), ROW_SHUFFLE_KF_BF16 faces
    wide = four_byte
    kf = (8 if (face_major or nq == 1) else 16) if wide else ROW_SHUFFLE_KF_BF16
    page_faces = 4
    push_pages = 2 * ROW_SHUFFLE_PUSH_CHUNKS  # faces per reader push
    face_tile = ttnn.TileDescriptor(FACE_DIM, FACE_DIM)

    def cb(index, total, page, tile=None):
        fd = ttnn.CBFormatDescriptor(index, fmt, page, tile) if tile else ttnn.CBFormatDescriptor(index, fmt, page)
        return ttnn.CBDescriptor(total_size=total, core_ranges=cores, format_descriptors=[fd])

    unit_bytes = 16 * nq * face_bytes  # a kernel unit: 16 chunks (q-split: 16 faces)
    cbs = [
        cb(CB_SRC_TILES, depth * unit_bytes, tile_bytes),
        cb(CB_TILE_BLOCK, depth * unit_bytes, face_bytes, face_tile),
    ]
    has_zero = plan["zero_last"] != 0
    if has_zero:
        cbs.append(cb(CB_ZERO_HALF, chunk_bytes, chunk_bytes))

    geometry = [
        units,
        n_cores,
        grid.x,  # row width of the row-major core order
        plan["a16"],
        plan["b16"],
        plan["ct_n"],
        plan["src_mat_pages"],
        plan["dst_mat_pages"],
        plan["src_batch_pages"],
        plan["dst_batch_pages"],
        plan["zero_last"],
        plan["a_last"],
        plan["b_last"],
    ]
    order = 1 if face_major else 0
    partial_a = 1 if plan["a_last"] < FACE_DIM else 0  # the reader fills the missing chunks' slots with zeros
    reader_ct = [CB_SRC_TILES, face_bytes, push_pages, tile_bytes, order, nq, page_faces, partial_a]
    reader_ct.extend(ttnn.TensorAccessorArgs(src).get_compile_time_args())
    writer_ct = [CB_TILE_BLOCK, CB_ZERO_HALF, face_bytes, halves, tile_bytes, 1 if has_zero else 0, nq, ws]
    writer_ct.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    compute_ct = [CB_SRC_TILES, CB_TILE_BLOCK, kf, push_pages, 1 if split_push else 0, order, nq, ws, 1 if wide else 0]
    compute_config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=fp32_dest_acc_en)
    if unpack_to_dest:
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
        modes[CB_SRC_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_config.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_strided_copy_row_shuffle_reader.cpp"),
            core_ranges=cores,
            compile_time_args=reader_ct,
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[src.buffer_address(), *geometry],
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_strided_copy_row_shuffle_writer.cpp"),
            core_ranges=cores,
            compile_time_args=writer_ct,
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[output.buffer_address(), *geometry],
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_strided_copy_row_shuffle_compute.cpp"),
            core_ranges=cores,
            compile_time_args=compute_ct,
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=geometry,
            config=compute_config,
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def row_light_applies(size):
    """The light row path (Perf 2, kernels/aten_strided_copy_row_light.cpp) serves every non-transposed view of the
    row_gather, tile_copy and tile_copy_repeat regimes whose output tiles each hold one valid row (output matrices of
    one row): decode head splits (row_gather and tile-aligned), last-token slices, single-row selects, rotary halves in
    decode, with or without repeat dims. (A transpose view never qualifies: its pre-transpose rows are W_o > 1 long.)
    The element gather regimes keep their own paths: their rows are not whole 32-element pieces."""
    return (size[-2] if len(size) >= 2 else 1) <= 1


def create_row_light_descriptor(src, output, size, stride, storage_offset):
    """ProgramDescriptor of the light row path: one BRISC / NoC1 kernel per core (row_light_common.hpp), no
    circular-buffer handshake. Each output tile's row 0 is read straight from DRAM into a slot shifted so that it is
    congruent with its source row (Blackhole 64-B DRAM read rule), the padding is filled from MEM_ZEROS under the reads,
    and the tile is written whole. Grid: the op's light-view policy (MIN_TILES_PER_CORE_LIGHT, whole grid rows, no
    per-core runtime args); each core's first-tile position comes from a per-core table in the common args (multicast
    once), so a one-tile core runs no division."""
    src_shape = tuple(int(d) for d in src.shape)
    rg = _derive_row_gather_walk(src_shape, list(size), list(stride), storage_offset, gather_group_extent=1)
    assert rg["valid_rows"] == 1, rg
    walk = rg["walk"]
    W, H = rg["W"], rg["H"]
    tiles = rg["tensor_out_tiles"]
    assert tiles == output.buffer_num_pages(), (tiles, output.buffer_num_pages())
    lin = 1  # output order: walk index == dst page
    for extent, _, dst in walk:
        assert extent == 1 or dst == lin, walk
        lin *= extent
    tile_bytes = src.buffer_page_size()
    assert tile_bytes == output.buffer_page_size()
    face_row_bytes = FACE_DIM * src.element_size()

    grid = src.device().compute_with_storage_grid_size()
    target = min(grid.x * grid.y, max(1, -(-tiles // MIN_TILES_PER_CORE_LIGHT)))
    core_set = ttnn.num_cores_to_corerangeset(target, grid, True)
    rect_w = min(target, grid.x)
    rect_h = -(-target // rect_w)
    (_, _, g1, g2, u1, u2) = ttnn.split_work_to_cores(core_set, tiles, row_wise=True)
    n1 = len(ttnn.corerange_to_cores(g1, None, True)) if u1 else 0
    busy = n1 + (len(ttnn.corerange_to_cores(g2, None, True)) if u2 else 0)
    kernel_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(rect_w - 1, rect_h - 1))})
    live = max([d + 1 for d, w in enumerate(walk) if w[0] > 1], default=1)
    split_args = [rect_w, busy, n1, u1, u2, 1, live]
    block_tiles = min(max(u1, u2), BLOCK_TILES_CAP)

    extents = [w[0] for w in walk]
    deltas = [w[1] for w in walk]
    carry = [(deltas[d] - sum((extents[k] - 1) * deltas[k] for k in range(d))) & _U32 for d in range(MAX_WALK_RANK)]
    common = [
        src.buffer_address(),
        output.buffer_address(),
        rg["valid_cols"],
        W,
        H,
        rg["src_tile_cols"],
        rg["src_tiles_per_matrix"],
        extents[0],
        *extents,
        *carry,
        *_split_position(deltas[0], W, H),
        *split_args,
    ]
    for cls in range(1, NUM_PARTIAL_CLASSES + 1):
        common += _class_run_table(cls, rg["valid_rows"], rg["valid_cols"], face_row_bytes)
    # per-core start table, one entry per kernel core (idle cores: zeros), so the arg count depends on the core set only
    first = 0
    for k in range(rect_w * rect_h):
        if k >= busy:
            common += [0, 0, 0, 0]
            continue
        idx, rem = [], first
        for extent in extents:
            idx.append(rem % extent)
            rem //= extent
        e = storage_offset + sum(i * dl for i, dl in zip(idx, deltas))
        common += [*_split_position(e, W, H), idx[0]]
        first += u1 if k < n1 else u2
    assert first == tiles

    pitch = tile_bytes + MAX_DRAM_READ_ALIGNMENT  # a slot: the tile at slot + shift (< 64 B)
    cbs = [
        ttnn.CBDescriptor(
            total_size=block_tiles * pitch,
            core_ranges=kernel_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_TILE_BLOCK, data_format=src.dtype, page_size=pitch)
            ],
        )
    ]
    ct = [
        tile_bytes,
        MAX_WALK_RANK,
        CB_TILE_BLOCK,
        block_tiles,
        pitch,
        ROW_PARTIAL,
        COL_PARTIAL,
        MAX_DATA_RUNS,
        MAX_ZERO_RUNS,
    ]
    ct += list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
    ct += list(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_strided_copy_row_light.cpp"),
        core_ranges=kernel_cores,
        compile_time_args=ct,
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=common,
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)


# transposed-window path (Perf 2): the writer assembles dst rows [TRANSPOSE_WINDOW_SPLIT_ROW, 32) of each pre-transpose
# tile beside the reader (two RISCs issuing reads: the request rate is what binds these views). It needs the core's
# tiles in one block, so it holds at most TRANSPOSE_WINDOW_SPLIT_CAP tiles (L1: two tile CBs + both RISCs' staging,
# < 700 KB at 64 4-byte tiles); a core with more runs the reader alone (two blocks; measured flat against the old path).
TRANSPOSE_WINDOW_SPLIT_ROW = 16
TRANSPOSE_WINDOW_SPLIT_CAP = 64
TRANSPOSE_WINDOW_ENTRY = 7  # per-core table entry: [count, m, row, col, class, first dst page, first walk index]


def transpose_window_applies(src_shape, pre_size, pre_stride, storage_offset):
    """True when a transpose view's pre-transpose row_gather view takes consecutive source rows (one output row after
    the other, one source row apart: the K^T windows that start mid-tile), the views the transposed-window path serves.
    Other row_gather pre-views (uniform rows, a step over rows) keep create_program_descriptor's row_gather path."""
    rg = _derive_row_gather_walk(
        tuple(src_shape), list(pre_size), list(pre_stride), storage_offset, gather_group_extent=1
    )
    return rg["row_tile_step"] is None and _split_position(rg["row_delta"], rg["W"], rg["H"]) == [0, 1, 0]


def create_transpose_window_descriptor(src, output, size, stride, storage_offset):
    """ProgramDescriptor of the transposed-window path (Perf 2, perf_experiments/transpose_window_lean): (size, stride)
    is the PRE-transpose view. Reader (aten_strided_copy_transpose_window_reader.cpp) and writer (..._writer.cpp)
    assemble each pre-transpose tile into cb_src_tiles — every segment straight from DRAM where its slot is congruent mod
    64, else staged + one local move — the reader rows [0, 16), the writer rows [16, 32) plus the padding, signalled
    through CB_WINDOW_SYNC; the transpose stage (aten_strided_copy_transpose_compute.cpp) transposes; the writer stores.
    Every core takes its start from a per-core table in the common args (no band plan, no plan handoff, no division on a
    one-tile core). Grid: the op's transpose policy (MIN_TILES_PER_CORE_TRANSPOSE, whole grid rows, no per-core args).
    Bit-exact formats: _transpose_compute_format."""
    src_shape = tuple(int(d) for d in src.shape)
    rg = _derive_row_gather_walk(src_shape, list(size), list(stride), storage_offset, gather_group_extent=1)
    assert rg["row_tile_step"] is None and _split_position(rg["row_delta"], rg["W"], rg["H"]) == [0, 1, 0], rg
    assert rg["col_dim"] == 0 and rg["row_dim"] == 1
    walk = _transpose_dst_strides(rg["walk"], 0, 1)
    W, H = rg["W"], rg["H"]
    tiles = rg["tensor_out_tiles"]
    assert tiles == output.buffer_num_pages(), (tiles, output.buffer_num_pages())
    tile_bytes = src.buffer_page_size()
    assert tile_bytes == output.buffer_page_size()
    face_row_bytes = FACE_DIM * src.element_size()

    grid = src.device().compute_with_storage_grid_size()
    target = min(grid.x * grid.y, max(1, -(-tiles // MIN_TILES_PER_CORE_TRANSPOSE)))
    core_set = ttnn.num_cores_to_corerangeset(target, grid, True)
    rect_w = min(target, grid.x)
    rect_h = -(-target // rect_w)
    (_, _, g1, g2, u1, u2) = ttnn.split_work_to_cores(core_set, tiles, row_wise=True)
    n1 = len(ttnn.corerange_to_cores(g1, None, True)) if u1 else 0
    busy = n1 + (len(ttnn.corerange_to_cores(g2, None, True)) if u2 else 0)
    kernel_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(rect_w - 1, rect_h - 1))})
    live = max([d + 1 for d, w in enumerate(walk) if w[0] > 1], default=1)
    split_args = [rect_w, busy, n1, u1, u2, 1, live]
    core_max = max(u1, u2)
    split = core_max <= TRANSPOSE_WINDOW_SPLIT_CAP  # cannot: the writer half needs one-block cores
    split_row = TRANSPOSE_WINDOW_SPLIT_ROW if split else 0
    block_tiles = min(core_max, TRANSPOSE_WINDOW_SPLIT_CAP if split else BLOCK_TILES_CAP)
    num_blocks_max = -(-core_max // block_tiles)
    assert not split or num_blocks_max == 1

    extents = [w[0] for w in walk]
    deltas = [w[1] for w in walk]
    dst_strides = [w[2] for w in walk]
    carry = [(deltas[d] - sum((extents[k] - 1) * deltas[k] for k in range(d))) & _U32 for d in range(MAX_WALK_RANK)]
    valid_rows, valid_cols = rg["valid_rows"], rg["valid_cols"]
    common = [
        src.buffer_address(),
        output.buffer_address(),
        W,
        H,
        rg["src_tile_cols"],
        rg["src_tiles_per_matrix"],
        valid_rows,
        valid_cols,
        *extents,
        *carry,
        *_split_position(deltas[0], W, H),
        *dst_strides,
        *split_args,
    ]
    for cls in range(1, NUM_PARTIAL_CLASSES + 1):
        common += _class_run_table(cls, valid_rows, valid_cols, face_row_bytes)
    first = 0
    for k in range(rect_w * rect_h):  # one entry per kernel core (idle cores: count 0)
        if k >= busy:
            common += [0] * TRANSPOSE_WINDOW_ENTRY
            continue
        count = u1 if k < n1 else u2
        idx, rem = [], first
        for extent in extents:
            idx.append(rem % extent)
            rem //= extent
        e = storage_offset + sum(i * dl for i, dl in zip(idx, deltas))
        cls = (COL_PARTIAL if idx[0] == extents[0] - 1 and valid_cols < TILE_DIM else 0) | (
            ROW_PARTIAL if idx[1] == extents[1] - 1 and valid_rows < TILE_DIM else 0
        )
        dst_page = sum(i * s for i, s in zip(idx, dst_strides))
        common += [count, *_split_position(e, W, H), cls, dst_page, first]
        first += count
    assert first == tiles

    tile_format, fp32_dest_acc_en, unpack_to_dest = _transpose_compute_format(src.dtype)
    depth = min(2, num_blocks_max)
    # staging per RISC: two face-column regions, each <= 32 face rows + one DRAM-alignment slack per segment per tile
    stage_half = block_tiles * (TILE_DIM * face_row_bytes + 6 * MAX_DRAM_READ_ALIGNMENT)
    stage_bytes = (2 if split else 1) * 2 * stage_half

    def cb(index, nbytes, page, fmt):
        return ttnn.CBDescriptor(
            total_size=nbytes,
            core_ranges=kernel_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
        )

    cbs = [
        cb(CB_SRC_TILES, depth * block_tiles * tile_bytes, tile_bytes, tile_format),
        cb(CB_TILE_BLOCK, depth * block_tiles * tile_bytes, tile_bytes, tile_format),
        cb(CB_SRC_STAGING, stage_bytes, stage_bytes, src.dtype),
    ]
    if split:
        cbs.append(cb(CB_WINDOW_SYNC, 32, 16, tile_format))

    part = [ROW_PARTIAL, COL_PARTIAL, MAX_DATA_RUNS, MAX_ZERO_RUNS]
    reader_ct = [CB_SRC_TILES, block_tiles, tile_bytes, CB_SRC_STAGING, stage_half, MAX_WALK_RANK, *part, split_row]
    reader_ct += list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
    writer_ct = [CB_TILE_BLOCK, block_tiles, tile_bytes, MAX_WALK_RANK, *part, CB_SRC_TILES, split_row]
    writer_ct += [CB_SRC_STAGING, stage_half, CB_WINDOW_SYNC]
    writer_ct += list(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    writer_ct += list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
    compute_config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=fp32_dest_acc_en)
    if unpack_to_dest:
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
        modes[CB_SRC_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_config.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_strided_copy_transpose_window_reader.cpp"),
            core_ranges=kernel_cores,
            compile_time_args=reader_ct,
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=common,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_strided_copy_transpose_window_writer.cpp"),
            core_ranges=kernel_cores,
            compile_time_args=writer_ct,
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=common,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_strided_copy_transpose_compute.cpp"),
            core_ranges=kernel_cores,
            compile_time_args=[
                CB_SRC_TILES,
                CB_TILE_BLOCK,
                block_tiles,
                block_tiles,
                CB_WINDOW_SYNC if split else NO_CB,
            ],
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[*split_args, 1],  # [work_split::SPLIT_ARGS, repeat extent]
            config=compute_config,
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts for max_pool2d: the plan of a call (its regimes, the split of the work over clusters
and threads, the blocks, the buffers) and the program built from it. The base regimes are `fold_band` and
`fold_band_dram_out`; the others are layered on them (REGIME_* below).

Vocabulary: a *position* is one output pixel (n, i, j), flattened p = (n*H_out + i)*W_out + j,
which is also the output stick order. A *block* is Pb consecutive positions x Cb channels, folded over all K
window elements; it is bt ring entries ("tiles") of row-major sticks, entry_stick_bytes apart, g per entry.

Work distribution:
    interleaved input   the op's height split: whole rounds of C blocks dealt to clusters, one output
                        shard height S = r*C*Pb per cluster (the last one ragged); output HEIGHT_SHARDED
                        over the clusters engaged (or DRAM interleaved in `fold_band_dram_out`). An image too
                        small to fill the grid at one entry per NEO gets row-aligned blocks of fewer positions
                        (`_grid_filling_block_positions`), and with one round per NEO the clusters may instead
                        take column tiles (C consecutive output rows x Pb columns, `column_tiles`), writing to
                        the result shards of the cores that hold their positions
    interleaved input,  the caller's scheme (`applied_shard_scheme`): C cut into n_col groups of whole
    width / block       channel_quantum channels over the grid's columns; positions over one row (width: every
                        core holds all P) or grid.y rows (block); RM stages its group's bytes of each full-C page
                        (in_byte_off, in_read_bytes), TILE its group's tile columns (in_col_off)
    height-sharded      the input's grid; cluster k owns output rows [k*S_out, (k+1)*S_out),
                        S_out = ceil(P / n_shards); output HEIGHT_SHARDED on the same grid
    width-sharded       the input's grid; every cluster owns all P positions of its channel shard; output
                        WIDTH_SHARDED on the same grid
    block-sharded       the input's grid; the cluster of shard row y, column x owns output rows
                        [y*S_out, (y+1)*S_out), S_out = ceil(P / shard rows), of column x's channels;
                        output BLOCK_SHARDED on the same grid
    All four are one function, `cluster_plans`, of each cluster's (row, column) of the split.
Inside a cluster NEO t owns blocks [t*rounds, (t+1)*rounds) (contiguous); the last round is padded with
pad blocks (no reads, no writes, compute only).

Thread plan (R, C, W) = THREAD_PLAN = (4, 4, 2): reader thread t stages the band of NEO t and gathers its
window elements (R == C); writer thread w drains NEOs w, w+W, ... in strict entry rotation.

Rings (both STRIDED, capacity counted per NEO):
    cb_window_sticks   reader -> compute, WINDOW_DEPTH * bt entries per NEO; reader explicit sync, one
                       reserve / barrier / push per GATHER_ELEMS * bt entries
    cb_pooled_sticks   compute -> writer, POOLED_DEPTH * bt entries per NEO; writer explicit sync, one
                       wait / barrier / pop per block (bt entries)
Scratchpad `band` (reader): one slot per reader thread holding the non-resident input pages of the
footprint box of its NEO's current chunk of `band_blocks` blocks; or, for an interleaved input whose reader threads
then stage fewer pages each (`_band_options`), one slot per cluster holding the box of all its positions, staged by
its R reader threads together and released by the semaphore BAND_READY (`core_shared_band`).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
E = ttnn.experimental

# --- Cluster model (Quasar); Python has no query for these. ---
FREE_DM_HARTS = 6  # of 8 DM cores: DM0 serves the ring interrupts, DM1 the remapper
NEOS = 4
RING_MAX_BYTES = 1_048_560  # a DFB ring is at most 1 MiB - 16 B
TILE_DIM = 32  # tile height/width in elements (layout fact of every generation)
FACE_DIM = TILE_DIM // 2  # a tile face is FACE_DIM x FACE_DIM; a TILE gather piece is one face row

# --- Knobs. Each is defined once; everything below derives from them. ---
# Thread plan (R readers, C compute threads, W writers): R == C (a reader stages exactly its NEO's band),
# W | C, R + W <= FREE_DM_HARTS.
THREAD_PLAN = (4, 4, 2)
# Ring depths, in blocks of bt entries per NEO.
# A window ring of 4 blocks measured faster than one of 2, a pooled ring of 1 or 3 no faster than one of 2: the
# reader's gather binds, not the ring.
WINDOW_DEPTH = 4  # gather up to 3 elements ahead of the one the NEO folds
POOLED_DEPTH = 2  # fold block b+1 while the writer drains block b
# Window elements per gather batch (one reserve, one barrier, one push of GATHER_ELEMS * bt entries). A batch
# must not straddle the ring's wrap, so WINDOW_DEPTH is a whole number of batches; WINDOW_DEPTH >= 2 *
# GATHER_ELEMS keeps one batch gathering while the NEO folds the other.
GATHER_ELEMS = 1
# Row-major stick runs (gather_runs, the reader's fast gather): a gather batch is a window row, kw elements (at most
# RM_BATCH_MAX), and the window ring holds two batches per NEO, so a batch's reads are in flight together and its
# barrier and handshake are paid once per window row instead of once per element. Measured on YOLOv8l's SPPF pool
# (5x5, stride 1): a batch of one window row was the fastest, smaller batches and a batch of the whole window slower.
# 0 turns it off (GATHER_ELEMS / WINDOW_DEPTH everywhere).
RM_BATCH_MAX = 8
# Window elements the NEO folds in one SFPU pass (the N-operand fold of sfpu_max_fold.h), capped by the DEST
# slots beside the bt maxima and by the end of the NEO's slice of cb_window_sticks.
FOLD_GROUP = 3
# Largest block, in ring entries (bt), a NEO folds per pass: None = one DEST section's accumulators (n_acc =
# dest_tiles() - 1: 3 at 32-bit DEST, 7 at 16-bit). A smaller cap cuts a core's share into more, smaller rounds per
# NEO.
BLOCK_TILES_CAP = None
# One band per cluster where it stages fewer pages than one per NEO (`core_shared_band`).
SHARED_BAND = True
# The separable fold of a column-tile cluster (regime `separable_fold`), where it gives a NEO fewer
# window elements to gather and fold than the direct fold: False keeps every cluster on the direct fold.
SEPARABLE_FOLD = True
# separable_fold, stride 1 along W: read a pooled row's element as one piece of the column tile's adjacent sticks
# instead of one piece per stick, where the whole row lies inside the image (band pages as wide as entry sticks).
# It measured no faster than a piece per stick (the fold binds once the reads shrink), so it stays off; the kernel
# keeps the path.
ROW_RUN_READS = False
# A float32 input (the carry fold): window elements loaded per DEST section beside the carried maxima.
# SrcA is narrower than 32 bits, so the window ring is unpacked straight to DEST, which lands a section's operands
# before its first SFPU op; the running maxima go to the next section through RING_CARRY. A section holds
# bt * (1 + CARRY_SECTION_ELEMS) tiles, so the block cap is dest_tiles() // (1 + CARRY_SECTION_ELEMS): bt = 1 at
# 32-bit DEST in half sync (4 tiles), 2 in full sync. The compute kernel fills each section to DEST's tiles.
CARRY_SECTION_ELEMS = 3
# A sharded input's halo: the reader stages the neighbouring shard's pages on their own transaction id and gathers
# the window rows that lie wholly in its own shard first (the rows rotated); it waits for the stage-in only before the
# first window row that reads the band (max is commutative). False: the stage-in's barrier before the first element.
# Off by default: with STAGE_RUNS the halo is one read, and the residency predicate costs about as much as waiting
# for it.
HALO_OVERLAP = False
# A row-major sharded input's stage-in: the sticks of a box run that lie in one source shard are adjacent in that
# shard's L1 and in the band slot, so the run is one read instead of one per stick. A TILE input's pages are whole
# tiles already, a few per halo, and it measured slower there, so the host gates it to row-major inputs with a
# row-shard neighbour, the ones that stage a halo (the kernel serves TILE too). False: one read per page.
STAGE_RUNS = True
# A TILE input's untilize band: the TILE gather copies a stick as 2*ct face-row pieces of 32 B (four per 64-channel
# stick), and those pieces bound it. With this on, each reader thread copies its NEO's footprint tile-rows (whole
# tiles) into RING_TILES, the NEO untilizes them (kernel-library `untilize`) into RING_RM, a BLOCKED ring holding one
# block of ct tiles = 32 row-major sticks per tile-row, and the gather reads one piece per stick from there. Per-NEO
# bands only (the path of a sharded input), one channel block, the result in the input's dtype, a bfloat16 input; the
# NEO's whole footprint in one chunk. False: the face-row gather.
UNTILIZE_TILES = True
UNTILIZE_IN_DEPTH = 2  # RING_TILES: tile-rows (of ct tiles) in flight per NEO
# Gather runs: with stride 1 along W, the sticks of consecutive output positions of one output row for one
# window element are consecutive input columns: consecutive pages of the resident shard or the band slot (RM), or
# consecutive rows of an untilized tile-row (TILE, untilize band). Where the source's page stride is the entry stick,
# a run of them inside the image is one read instead of one per stick; an element clamped at the image's edge is read
# alone. The direct fold only (separable_fold reads whole pooled rows already). False: one read per stick.
GATHER_RUNS = True
# Vertical-first fold (regime `vertical_first`): max over kh x kw = max
# over kw of the max over kh, the vertical pass done in the TILE domain. With the input's row pitch a multiple of 16
# (W % 16 == 0, or a tiled nhwc / hwc input), every image row starts at a whole tile or at half a tile, so the V-row
# slot q of an image row (its columns [32q, 32q + 32)) is one whole tile of the input, or the bottom half of one tile
# and the top half of the next (faces 2-3 then faces 0-1, each a contiguous half of its tile): a valid tile for a
# positionwise max. Reader thread t copies, for each output row of its NEO, the kh window rows' slots (clamped in
# window space) into RING_TILES; NEO t folds the kh operands of a slot in DEST and packs the slot row-major into
# RING_RM with pack_untilize_dest (no separate untilize, no box copy). The output blocks then gather kw sticks per
# position from those V rows (stride sw), folded and written as before. NEO ranges are whole output rows (each NEO
# computes the V rows of its own output rows). False: the untilize band.
VERTICAL_FIRST = True
VFIRST_IN_DEPTH = 2  # RING_TILES: V rows (kh x slots x ct operand tiles each) in flight per NEO
# Output blocks the V rows run ahead of the horizontal pass: before output block b the NEO computes the V rows block
# b + VFIRST_LOOKAHEAD reaches (the reader copies their operands before gathering block b), so the reader gathers block
# b while the NEO folds the next V rows. 0: the V rows of block b just before it (reader and NEO wait on each other).
VFIRST_LOOKAHEAD = 1
# With dw == 1 the source column of window element b at output column j is clamp(j*sw - left + b) whatever the window,
# so element b's sticks are element b + sw's of the same entry one position later: one read for the run of a segment
# instead of one per stick (the elements are gathered from b = kw - 1 down, so b + sw's entry has landed). Needs
# sw < kw and sw < WINDOW_DEPTH (the source entry is still in the ring).
VFIRST_SHIFT_READS = True
# The selection's weight of an untilized tile (the untilize band's unpack + pack of a box tile) against a tile folded
# (copy_tile + binary_max_tile): vertical-first is taken where its busiest NEO folds no more tiles than the direct fold
# plus the untilize band's tiles weighted by this. 1: not measured apart; the calls it was set on (ResNet-50's stem
# pool at batch 16 among them) take vertical-first at any weight in [0.05, 2].
VFIRST_UNTILIZE_WEIGHT = 1
# Strided horizontal pass (regime `strided_h`, layered on vertical-first): the NEO packs each V row into a frame of
# RING_VROWS, a ring it produces and consumes itself (a frame an entry: a guard slot of -inf, the V row's slots, tail
# slots the last tile group's strided reads reach), and unpacks the kw horizontal operands of 32 output columns at a
# time straight from the frame with a strided tilize unpack (row pitch sw sticks), so the reader gathers nothing; it
# pushes the V rows' operands a slot at a time (the NEO's fold then waits for one slot's operands, not a row's, which
# measured faster although the reader pays more barriers). The output row's tile groups are packed row-major into
# RING_POOLED, BLOCKED with an output row (h_groups * ct entries) a block, which the writer drains in one run. Taken
# where its gate holds (C a multiple of 32, every cluster's range starting on an output row, the left padding within
# the guard slot, no real output column reaching past the image row on the right) and its busiest NEO's folded tiles
# are no more than vertical-first's plus the gather reads it removes weighted by VSH_READ_WEIGHT.
VFIRST_STRIDED_H = True
VSH_DEPTH = 2  # RING_VROWS: frames per NEO
VSH_LOOKAHEAD = 1  # V rows the vertical pass runs ahead of the horizontal one (< VSH_DEPTH)
# Shared window rows (on strided_h): with dilation 1, consecutive V rows of a NEO share window rows wherever sh < kh.
# Reader thread t copies each distinct input row its NEO's V rows need once, into the slot batches of the first V row
# that needs it (a batch per (V row, slot) of kh*ct entries, as before, holding only that V row's new rows); NEO t
# folds V row k from its own batches and from those of up to vreuse_lag() V rows before it, and pops a V row's batches
# once no later V row needs them. RING_TILES then holds VREUSE_AHEAD + 1 + vreuse_lag() V rows of batches per NEO. It
# shortens the reader's chain. False: every V row copies its kh window rows.
VROW_REUSE = True
VREUSE_MIN_EXTRA_ROWS = 1  # V rows a NEO needs past lag + 1 to take it (with only two V rows a NEO it measured slower)
VREUSE_AHEAD = 0  # V rows of batches the reader may run ahead of the lagged front (1 measured the same)
# Regime vrow_in_place (on strided_h): the NEO's unpacker reads each V-row operand tile from the resident input shard
# through a buffer descriptor on the shard's L1 address (a mid-tile row's slot composed face by face in SrcA); the
# reader stages only the window rows that are not wholly resident (the halo, whole tile-rows) into RING_TILES, once.
VROW_IN_PLACE = True
# A NEO folds its halo-dependent leading V rows last (the writer follows the same rotation), so it starts when the
# compute kernels start and not after the data-movement kernels' halo copy.
VIP_ROTATE = True
# Regime pack_in_place (on vrow_in_place): where every engaged cluster's output rows lie in a shard of the result on
# its own core, the NEO's packer writes each output row straight into that shard (a pack descriptor on the shard's
# address, a per-call runtime arg) and the program has no pooled ring and no writer.
PACK_IN_PLACE = True
# Regime flat_rows: a row-major sharded input with stride (1, 1) and dilation (1, 1), one tile of channels a core.
# Each cluster keeps one padded band in an L1 buffer the host allocates per call (FLAT_BUF): the input rows its output
# rows need, each at a pitch of W + g sticks (g = max(left, right) guard sticks of -inf between two rows; a row outside
# the image stays -inf), staged with one NoC read a row. In that flat padded space the pool is shift-invariant, so a
# NEO folds a unit of 32 padded sticks with kh strided tilize unpacks straight from the band (stick offsets a * pitch),
# then folds the tile's rows in place in DEST (a stick is a tile row: the sliding maximum of kw rows on the SFPU,
# kernels/h_in_dest.h) and packs the unit's real row segments straight into the result shard (row-range packs,
# kernels/pack_rows.h): kh operand tiles and the segments' packs for a unit of 32 - (kw - 1) output sticks, with no
# gather, no ring, no writer kernel and no copy of the result. The band's -inf is packed by NEO 0 (one SFPU fill)
# before the data-movement kernels start.
FLAT_ROWS = True
# Reader threads of the regime's program: they stage the band (its segments dealt round-robin) and copy the result out
# (the NEOs dealt round-robin). A data-movement thread issues its reads one after another and starts after the compute
# threads, so the threads share the reads: four measured the fastest, with the stage segments cut evenly over them.
FLAT_READERS = 4
# Regime flat_rows on a row-major input interleaved in L1: on. Nothing of such an input is resident: a band row is W
# stick pieces, the cluster's tile of channels out of each full-C page, and the pages are dealt over the L1 banks (page
# f on bank f % banks, a bank's pages one aligned page apart). The reader threads walk the cluster's pages in runs of
# one bank, the source latched once a run and a read a piece (`flat_stage_pieces`), so the stage-in is bound by the
# reads a thread issues, not by its bytes; and the regime cuts the result itself (`flat_interleaved_cut`: a tile of
# channels and whole output rows a shard, in the scheme the caller names or the op's own).
FLAT_INTERLEAVED = True
# Its reader threads (the regime has no writer kernel: up to FREE_DM_HARTS). The stage-in gets faster with every
# thread up to 4; beyond that the pieces land no sooner (the threads' barriers wait longer).
FLAT_READERS_INTERLEAVED = 4
# Where the L1 banks outnumber the threads a data-movement kernel may have (`flat_page_order`), the reader threads
# walk the cluster's pages in page order, thread k the pages k, k + R, ..., a piece with its own bank
# (flat_rows_reader.cpp, FLAT_PAGE_ORDER), and they are this many: on the part's 32 banks page order at 5 threads
# measured faster than runs of one bank at 4 threads, and than page order at 4 or 6. With two banks (a device of two
# clusters) a thread's pages lie in one bank and the runs of one bank are one latch a thread, which measured faster
# than page order at any thread count: so the runs stay there.
FLAT_READERS_PAGE_ORDER = 5
# Words the reader's runtime args keep unused after the stage-in's segments. Where the kernels' runtime args fall in
# L1 moves the call's time a little: the words shift the kernels' text in 16-byte steps against the 64-byte lines of
# the instruction caches (a period of 16 words), and a line a thread runs for the first time costs it a miss on the
# call's critical path (a data-movement thread's first reads). The words follow the segments, so a thread's first
# loads are pairs at 8-byte boundaries. 0, 4, 8 and 12 words were measured on the calls of the regime; no reserved
# word is the value, the best on the call that matters most (YOLOv8l's SPPF pool, block-sharded).
FLAT_RT_RESERVED = 0
# Regime neo_staged_band (split fold-band+flat-rows+neo-staged-band): what is resident on the cluster is done by the
# compute kernel before the data-movement kernel starts. NEO 0 moves the band rows that lie in the cluster's own shard
# of the input into the band itself (a tilize unpack from the shard and a pack at the row's band stick, ceil(W / 32)
# tiles a row; kernels/neo_stage.h), so the reader threads stage the other rows only (the halo); and each NEO folds the
# operand tiles of a unit that hold no reader's stick while the reader works, then folds the others in (`flat_late`).
# A call with no halo row (every cluster holds its whole band: a width shard, one shard, a shard an image) takes it
# too: NEO 0 stages every band row and the reader threads stage none.
FLAT_NEO_STAGE = True
# Tiles NEO 0 stages at most: every resident band row of the cluster, or none where they are more tiles than this (the
# reader then stages them). One NEO packs the band's tiles one after another and no unit of the cluster starts before
# it is done, so beyond some size the reader's threads, which share the rows, are sooner. Measured faster with it at 20
# and at 24 tiles a cluster; nothing larger was timed. A part of the rows is not taken: staging only some of a
# cluster's resident tiles measured slower than all of them (the reader's rows then land after NEO 0's, later than
# without it).
FLAT_NEO_STAGE_TILES = 24
# The reader's thread 0 stages no row where the other threads can take the rows with one segment each and the busiest
# of them then stages under this many rows more than with it: its kernel starts later than the others', and a row it
# stages is on every NEO's path that waits for it. Measured on YOLOv8l's SPPF pool, block-sharded (4 halo rows a
# cluster): two rows on each of two threads were faster than a row on each of the four; a second segment on one thread
# in place of thread 0's one was slower: so one segment a thread.
FLAT_READER0_LATE_ROWS = 4
# The folds on the NEO's SFPU thread (kernels/sfpu_thread.h): under vrow_in_place the NEO's fourth compute thread
# (TRISC3) runs every SFPU fold, so the FPU copies DEST section n + 1 while the SFPU folds section n (a section: math's
# copies -> the SFPU thread's folds -> the pack, on Tensix semaphores 5 and 6 beside MATH_PACK). Every tile of a DEST
# column block holds its whole window in slots of its own, one fold pass a tile (`sfpu_thread_block_tiles`). Where it
# cannot apply: a window wider than 4 (the fold's 4 operand registers) or than a DEST section, half-sync DEST only (the
# handshake flips banks), the in-place V feed only (the vrow-reuse and per-slot feeds were not built with it).
SFPU_THREAD = True
# A gather read (one NoC read of the vertical-first gather) against a folded tile (copy_tile + the SFPU max) in the
# strided-h selection, both counted on the busiest NEO / reader thread (the strided pass's unpacked tiles, whole tiles
# even where the SFPU folds only the real rows of a last group, VFIRST_REAL_ROW_FOLDS). Set on ResNet-50's 3x3 stride-2
# pool of 32 x 32 images with 64 and with 128 channels on a device of two clusters, plan (4, 4, 2), strided-h against
# vertical-first: with 64 channels strided-h folds 6 tiles more and saves 68 reads, with 128 it folds 12 more and saves
# 72, and with the fp32-compare fold of sfpu_max_fold.h it measured faster on both, so the weight is at least
# 12 / 72 = 0.167; every call measured takes strided-h at 0.2. The strided pass's tiles still cost a little more than
# a direct-fold tile (the re-inits between the two passes), which the weight absorbs.
VSH_READ_WEIGHT = 0.2
# Vertical-first's folds fold only a tile's real rows: a V-row slot's columns inside the image row (the last slot of
# W = 112: 16 of 32), and under strided_h the last tile group's output columns (W_out = 56: 24 of 32).
VFIRST_REAL_ROW_FOLDS = True
# Shard spread: a height-sharded input fixes where the result lives (sharded like the input, on its cores), not which
# clusters pool it. With one shard per cluster most of the grid idles (ResNet-50's one-shard call ran on 1 cluster of
# 32, bound by the per-NEO gather), so each shard row's positions are dealt to the shard's own cluster, which reads its
# share in place from its shard as before, and to helper clusters from the grid's idle ones, which stage their
# footprint from the shard's core through the input's accessor (non-local reads) and write their sticks into the
# shard's result through the output's accessor. SHARD_SPREAD_MAX caps the clusters per shard row (None: as many as the
# idle grid gives). The helpers' footprints all come from the one core of their shard, and overlapping windows (and a
# TILE input's whole tile-rows) make them overlap: past a point that core's port binds, not the gather. So the widest
# spread is taken whose helpers stage at most SHARD_SPREAD_READ_FACTOR times their shard's bytes from it (measured,
# plan (4, 4, 2), on ResNet-50's one-shard and two-shard TILE calls: a spread to 4 clusters a shard, 1.1x and 2.3x the
# shard's bytes, was the fastest; to 8 clusters, 2.7x and 5.3x, slower; to the whole grid no faster than no spread).
# False: the shard's cluster pools all of its positions.
SHARD_SPREAD = True
SHARD_SPREAD_MAX = None
SHARD_SPREAD_READ_FACTOR = 2.5
# Writer runs: a sharded result's consecutive positions of one pooled ring entry that fall in one shard
# (`Plan.out_run_rows()`, the shard height in rows) are a run, found with one accessor lookup: one write where the
# entry's stick pitch is the result's aligned page and a channel block covers its page whole (`out_run_whole()`), else
# a write per stick at the run's base + the page stride. False, an interleaved result, or a caller's shards narrower
# than a channel block (split_sticks): a lookup and a write per stick.
WRITER_RUNS = True
# The choice among per-NEO bands, a shared band and column tiles (`_band_options`) weighs a NEO's window elements
# against the pages its busiest reader thread stages, one element as one page: weighing the elements moved YOLOv8's
# SPPF pool of an interleaved input from the contiguous shared band to column tiles, which measured faster.
ELEMENT_PAGE_WEIGHT = 1
# The separable fold against the direct fold, in window elements of a direct fold whose gather is batched (gather
# runs: a window row a batch, `window_batch`). An element gathered one to a batch (its own reserve, read barrier and
# push: every element of the separable fold, and the direct fold's own where it gathers no runs) counts
# SEPARABLE_ELEMENT_WEIGHT; a read the reader thread issues SEPARABLE_READ_WEIGHT (a run an element where the direct
# fold gathers runs; a stick at a time in the separable fold's horizontal pass, so its reads grow with the column
# tile's width); the horizontal pass itself (the pooled rows through cb_hmax_sticks, their copies into hband, the
# reader threads' second meet) SEPARABLE_PASS_ELEMENTS. Set by three measured differences:
#   YOLOv8l's SPPF pool (5x5 stride 1, row-major in L1, 25 column tiles of 4 columns), the direct fold with 5 batches
#     a NEO against 25 (RM_BATCH_MAX 1): what an element costs more for a batch of its own;
#   the same call, the separable fold (15 elements, 47 reads) against the direct fold (25 elements): slower;
#   the 8 x 8 x 64 call on the whole grid (5x5 stride 1, row-major in L1, column tiles of one column: 17 reads), the
#     separable fold against the direct fold: faster.
# The three weights are the ratios those differences give.
SEPARABLE_ELEMENT_WEIGHT = 1.42
SEPARABLE_PASS_ELEMENTS = 3.1
SEPARABLE_READ_WEIGHT = 0.088
# L1 kept back from the unreserved region (reserve knob; the regime predicate's margin).
L1_RESERVE_BYTES = 65_536

RING_WINDOW = "cb_window_sticks"
RING_POOLED = "cb_pooled_sticks"
RING_HMAX = "cb_hmax_sticks"
RING_CARRY = "cb_carry_sticks"  # float32 input: compute -> compute, the running maxima carried between DEST sections  # separable_fold: compute -> reader, the NEO's horizontally pooled input rows
RING_TILES = "cb_input_tiles"  # untilize band: reader -> compute, the NEO's footprint tiles
RING_RM = "cb_rm_rows"  # untilize band: compute -> reader (BLOCKED, ct tiles a block), the tile-rows untilized
RING_VROWS = (
    "cb_vrows"  # strided_h: compute -> compute (STRIDED, a frame an entry), the V rows the horizontal pass reads
)
BAND = "band"
# No ring on the compute kernel's unpack and math threads under vrow_in_place:
# the firmware walks every ring a TRISC takes part in before the kernel starts. The V-row frames live in a scratchpad
# the compute kernel owns (VROWS_PAD, VSH_DEPTH frames a NEO, in place of RING_VROWS), the compute semaphore VROWS_FULL
# counting the frames packed and not yet read; the NEO's halo goes to an L1 buffer the host allocates per call (HALO_BUF,
# one shard a cluster: C regions of vip_halo_tiles tiles, then C flag words 16 B apart, in place of RING_TILES), the
# reader writing the call's epoch (HALO_EPOCH_TAG | a counter seeded per process) into the NEO's flag once its halo has
# landed, the unpacker polling for it and clearing it.
VROWS_PAD = "vrows"
VROWS_FULL = "vrows_full"
HALO_BUF = "halo"
HALO_FLAG_BYTES = 16
HALO_EPOCH_TAG = 0x5A000000
_HALO_EPOCH = [random.getrandbits(24)]
BAND_READY = "band_ready"  # semaphore of a shared band: one up per reader thread once its share has landed
# flat_rows: a cluster's per-call L1 buffer (the band, the NEOs' output frames, then the flag words: C "band cleared"
# words the packers write, R "band staged" words the reader threads write, C "units packed" words the packers write),
# and the call's epoch in the flags: a multiple of FLAT_EPOCH_STEP, so a NEO's "units packed" word counts up from it.
FLAT_BUF = "flat"
FLAT_FLAG_BYTES = 16
FLAT_EPOCH_STEP = 4096
_FLAT_EPOCH = [random.getrandbits(20)]

REGIME_FOLD_BAND = "fold_band"
REGIME_FOLD_BAND_DRAM_OUT = "fold_band_dram_out"
# The regimes layered on a base one (`split_name` names a plan's split by them, "a+b+c").
REGIME_SHARD_SPREAD = "shard_spread"  # a height shard's positions dealt to idle helper clusters
REGIME_CORE_SHARED_BAND = "core_shared_band"  # one band per cluster, contiguous NEO ranges
REGIME_COLUMN_TILES = "column_tiles"  # a cluster takes C output rows x Pb columns, one shared band
REGIME_SEPARABLE_FOLD = "separable_fold"  # column tiles pool their rows horizontally first
REGIME_UNTILIZED_BAND = "untilized_band"  # a TILE input's footprint untilized once by the NEO
REGIME_VERTICAL_FIRST = "vertical_first"  # the vertical pass in the TILE domain, then kw sticks
REGIME_STRIDED_H = "strided_h"  # vertical-first's horizontal pass by a strided tilize unpack, no gather
REGIME_VROW_IN_PLACE = "vrow_in_place"  # strided_h's V operands unpacked from the shard itself
REGIME_PACK_IN_PLACE = "pack_in_place"  # vrow_in_place's output rows packed into the result shard
REGIME_FLAT_ROWS = "flat_rows"  # a padded row-major band per cluster, kh + kw strided unpacks a unit, no gather
REGIME_NEO_STAGED = "neo_staged_band"  # flat_rows' resident band rows staged by NEO 0, operands pre-folded
BASE_REGIMES = (REGIME_FOLD_BAND, REGIME_FOLD_BAND_DRAM_OUT)
LAYERED_REGIMES = (
    REGIME_SHARD_SPREAD,
    REGIME_CORE_SHARED_BAND,
    REGIME_COLUMN_TILES,
    REGIME_SEPARABLE_FOLD,
    REGIME_UNTILIZED_BAND,
    REGIME_VERTICAL_FIRST,
    REGIME_STRIDED_H,
    REGIME_VROW_IN_PLACE,
    REGIME_PACK_IN_PLACE,
    REGIME_FLAT_ROWS,
    REGIME_NEO_STAGED,
)  # the order a split's name lists them in


def model_name(regime):
    """A regime's name in a split's name: the REGIME_* value with hyphens for underscores."""
    return regime.replace("_", "-")


def split_name(p):
    """The split a plan runs, by name: the base regime, then the regimes layered on it, joined by "+"."""
    parts = [p.regime]
    if p.spread:
        parts.append(REGIME_SHARD_SPREAD)
    if p.shared_band:
        parts.append(REGIME_COLUMN_TILES if any(cp.tile_cols for cp in p.cores) else REGIME_CORE_SHARED_BAND)
    if p.separable:
        parts.append(REGIME_SEPARABLE_FOLD)
    if p.untilize_tiles and not p.vfirst:
        parts.append(REGIME_UNTILIZED_BAND)
    if p.vfirst:
        parts.append(REGIME_VERTICAL_FIRST)
    if p.vsh:
        parts.append(REGIME_STRIDED_H)
    if vrow_in_place(p):
        parts.append(REGIME_VROW_IN_PLACE)
    if pack_in_place(p):
        parts.append(REGIME_PACK_IN_PLACE)
    if p.flat:
        parts.append(REGIME_FLAT_ROWS)
    if neo_staged(p):
        parts.append(REGIME_NEO_STAGED)
    return "+".join(model_name(part) for part in parts)


def _wanted(split):
    """The regimes a pinned split names (None: the op picks). Raises ValueError on a name that is no split."""
    if split is None:
        return None
    parts = [part.replace("-", "_") for part in split.split("+")]
    if (
        parts[0] not in BASE_REGIMES
        or any(part not in LAYERED_REGIMES for part in parts[1:])
        or len(set(parts)) != len(parts)
    ):
        raise ValueError(
            f"max_pool2d: no split {split!r} (a base regime of "
            f"{tuple(map(model_name, BASE_REGIMES))}, then regimes of "
            f"{tuple(map(model_name, LAYERED_REGIMES))})"
        )
    return frozenset(parts)


# Why a pinned layer did not take the call: the regime's predicate that failed.
_LAYER_PREDICATES = {
    REGIME_SHARD_SPREAD: "a height-sharded input (one shard column, not [H, W]) with idle clusters, whose helper NEOs "
    "stage at most SHARD_SPREAD_READ_FACTOR times their shard's bytes from it (SHARD_SPREAD on)",
    REGIME_CORE_SHARED_BAND: "an interleaved input (nothing resident) whose cluster band fits L1 (SHARED_BAND on)",
    REGIME_COLUMN_TILES: "an interleaved input split by height in one round per NEO, Pb < W_out, the tiles within the "
    "grid, and their cluster band in L1 (SHARED_BAND on)",
    REGIME_SEPARABLE_FOLD: "column tiles with bt = 1, one channel block, not [H, W], the result in the input's dtype, "
    "h_blocks*kw + kh < kh*kw, and its ring and hband in L1 (SEPARABLE_FOLD on)",
    REGIME_UNTILIZED_BAND: "a bfloat16 TILE input on per-NEO bands, one channel block, the result in the input's "
    "dtype, not [H, W], and its two rings in L1 (UNTILIZE_TILES on)",
    REGIME_VERTICAL_FIRST: "a bfloat16 TILE input on per-NEO bands, one channel block, the result in the input's dtype, "
    "not [H, W], the input's row pitch a multiple of 16, kh >= 2, its busiest NEO folding no more "
    "tiles than the direct fold and the untilize band, and its two rings in L1 (VERTICAL_FIRST on)",
    REGIME_STRIDED_H: "vertical-first with C a multiple of 32, every cluster's range starting on an output row, the left "
    "padding within one slot (32 sticks), no real output column reaching past the image row on the "
    "right, and its rings in L1 (VFIRST_STRIDED_H on)",
    REGIME_VROW_IN_PLACE: "strided-h on a TILE input whose every engaged cluster holds its rows resident (a height "
    "shard of whole channels, no shard spread) and whose largest NEO halo fits a ring "
    "(VROW_IN_PLACE on)",
    REGIME_PACK_IN_PLACE: "vrow-in-place with the result height-sharded in L1, every engaged cluster's output rows "
    "(whole rows) inside one shard of it on the cluster's own core, a result page of exactly "
    "ct * 32 channels, and W_out a multiple of 32 or above 32 (PACK_IN_PLACE on)",
    REGIME_FLAT_ROWS: "a row-major input sharded in L1 (not [H, W], no shard spread) with image rows whole in its shards "
    "(at most FLAT_STAGE_SEGMENTS runs of band rows a cluster), or interleaved in L1 with C a multiple "
    "of 32 whose C / 32 channel groups fit the grid (its columns, or all of it for width shards of one "
    "image; FLAT_INTERLEAVED on); bfloat16 in and out, stride (1, 1) and dilation (1, 1), exactly 32 "
    "channels a core (a stick one tile wide), the result where the op places it (no memory_config), every engaged "
    "cluster's positions whole output rows of one image inside its own result shard, fewer operand "
    "tiles on its busiest NEO (units * (kh + kw)) than the direct fold's (rounds * bt * kh * kw) and, "
    "for an interleaved input, than the busiest NEO of the split the op takes otherwise, and its band "
    "in L1 (FLAT_ROWS on)",
    REGIME_NEO_STAGED: "flat-rows on a sharded input whose shard holds at least 32 sticks, with a cluster whose band "
    "has rows resident on it (at most FLAT_NEO_STAGE_TILES tiles of them) (FLAT_NEO_STAGE on)",
}


def validate_thread_plan(plan):
    r, c, w = plan
    if not (c in (1, 2, 4) and c <= NEOS and r == c and w >= 1 and c % w == 0 and r + w <= FREE_DM_HARTS):
        raise ValueError(
            f"max_pool2d thread plan (R, C, W) = {plan}: need C in {{1, 2, 4}}, R == C, W | C, R + W <= {FREE_DM_HARTS}"
        )


def _ceil(a, b):
    return -(-a // b)


def _roundup(a, b):
    return _ceil(a, b) * b


def _next_pow2(x):
    return 1 << max(0, int(x - 1).bit_length())


def dest_is_32_bit(compute_config, out_dtype=None):
    """Whether DEST runs 32-bit: the caller's fp32_dest_acc_en, or a float32 result. The target's
    packer has no pack of a float32 tile from a 16-bit DEST (ttsim: `tensix_pack_op: in_data_format=5
    tile_format=0`), so a float32 result from a bfloat16 input takes the 32-bit accumulator whatever the caller's
    flag. A maximum is a selection, so the result is bit-exact either way; a float32 input under False is refused
    before this, in validate(). Every other call keeps the caller's flag."""
    return bool(compute_config.fp32_dest_acc_en) or out_dtype == ttnn.float32


def dest_tiles(compute_config, out_dtype=None):
    """Tiles of one DEST section (host mirror of kernel_lib/dest_helpers.hpp get_dest_limit)."""
    full_sync = bool(getattr(compute_config, "dst_full_sync_en", False))
    fp32 = dest_is_32_bit(compute_config, out_dtype)
    return (8 if fp32 else 16) if full_sync else (4 if fp32 else 8)


def unpacks_to_dest(input_dtype):
    """Whether the compute kernel's rings are unpacked straight to DEST: a float32 window ring (SrcA would drop its
    mantissa to 10 bits, and the max must be exact). A bfloat16 one goes through SrcA: exact, and UnpackToDest of a
    bf16 page into 32-bit DEST aborts ttsim. The mode is kernel-wide on Quasar, so the carry ring takes it too."""
    return input_dtype == ttnn.float32


def compute_hw_config(compute_config, input_dtype=ttnn.bfloat16, untilize=False, out_dtype=None, window_ring=True):
    """ComputeConfigDescriptor -> ComputeHardwareConfig. fpu_math_fidelity is always set (ttsim gap); the
    window ring is unpacked to SrcA for bfloat16 and to DEST for float32 (`unpacks_to_dest`); RING_TILES (the
    untilize band, `untilize`) to SrcA. `window_ring` False: the program binds no window ring (`binds_window_ring`)."""
    if unpacks_to_dest(input_dtype):
        modes = {RING_WINDOW: E.UnpackMode.UnpackToDest, RING_CARRY: E.UnpackMode.UnpackToDest}
    else:
        modes = {RING_WINDOW: E.UnpackMode.UnpackToSrc, **({RING_TILES: E.UnpackMode.UnpackToSrc} if untilize else {})}
    if not window_ring:
        modes.pop(RING_WINDOW)
    return E.ComputeHardwareConfig(
        fpu_math_fidelity=compute_config.math_fidelity,
        sfpu_precision_mode=E.Precision.Approximate if compute_config.math_approx_mode else E.Precision.Precise,
        enable_32_bit_dest=dest_is_32_bit(compute_config, out_dtype),
        double_buffer_dest=not bool(getattr(compute_config, "dst_full_sync_en", False)),
        unpack_modes=modes,
    )


# ---------------------------------------------------------------------------
# Geometry (the C++ reader mirrors decompose / footprint_box exactly)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Geometry:
    n: int
    h: int
    w: int
    c: int
    kh: int
    kw: int
    sh: int
    sw: int
    dh: int
    dw: int
    top: int
    left: int
    h_out: int
    w_out: int
    # The input tensor's form: "flattened" [1, 1, N*H*W, C], "nhwc", "hwc" or "hw" [H, W]. Row-major, the
    # first three hold the same pages; tiled, "nhwc"/"hwc" tile each image row (W, C) on its own (row_pitch), and
    # "hw" holds one channel with the positions across its pages (the input's page grid, `Plan.page_h/page_w`).
    form: str = "flattened"

    @property
    def positions(self):
        return self.n * self.h_out * self.w_out

    @property
    def window_extent(self):
        return self.kh * self.kw

    def decompose(self, p):
        per_image = self.h_out * self.w_out
        n, rem = divmod(p, per_image)
        i, j = divmod(rem, self.w_out)
        return n, i, j

    def footprint_box(self, p_first, p_last, tile_cols=0):
        """(r_lo, r_hi, c_lo, c_hi): the input rows (global image rows n*H + r) and columns the windows of
        positions [p_first, p_last] read, after the in-window clamp. The columns are the windows' span when
        the range lies in one output row, all W otherwise. `tile_cols` > 0: the positions are a column tile,
        output columns [j(p_first), j(p_first) + tile_cols) of every output row from p_first's to p_last's."""
        n0, i0, j0 = self.decompose(p_first)
        n1, i1, j1 = self.decompose(p_last)
        r_lo = n0 * self.h + max(0, i0 * self.sh - self.top)
        r_hi = n1 * self.h + min(self.h - 1, i1 * self.sh - self.top + self.dh * (self.kh - 1))
        if tile_cols:
            j1 = j0 + tile_cols - 1
        if tile_cols or (n0 == n1 and i0 == i1):
            c_lo = max(0, j0 * self.sw - self.left)
            c_hi = min(self.w - 1, j1 * self.sw - self.left + self.dw * (self.kw - 1))
        else:
            c_lo, c_hi = 0, self.w - 1
        return r_lo, r_hi, c_lo, c_hi


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


@dataclass
class CorePlan:
    core: object
    p_start: int
    num_positions: int
    rounds: int
    res_lo: int  # resident input page-rows [res_lo, res_hi): RM flat sticks, TILE tile-rows
    res_hi: int
    in_col_off: int  # RM: the core's page column (width shard); TILE: its first tile column
    out_col_off: int  # the core's output page column (width shard)
    band_blocks: int = 0
    # RM: the bytes of an input page the core stages, from in_byte_off on (its channel group of an interleaved
    # input's full-C pages; the whole page otherwise). Set by make_plan.
    in_byte_off: int = 0
    in_read_bytes: int = 0
    # NEO t's positions are [t*neo_stride, t*neo_stride + neo_positions) of the core's (clipped to num_positions).
    # Contiguous ranges (the default): both rounds*Pb. A column tile: stride W_out, so the NEOs
    # take the same output columns of consecutive output rows and their footprints overlap in all but one row.
    neo_stride: int = 0
    neo_positions: int = 0
    # separable_fold: the cluster's horizontal pass, h_blocks blocks per NEO (NEO t pools input rows
    # t, t + C, ... of its box); 0 on the direct fold.
    h_blocks: int = 0
    # Untilize band: tile-rows each NEO of the cluster untilizes (the largest NEO box; 0: none, or off).
    untilize_rows: int = 0
    # Vertical-first: V rows each NEO of the cluster computes (its whole output rows, the same count for every
    # NEO: pad rows past the real positions are folded and never read) and the output column of each NEO's first
    # position (the same for every NEO: the NEO ranges are whole multiples of W_out apart).
    v_rows: int = 0
    v_j0: int = 0

    @property
    def tile_cols(self):
        """Output columns of a column tile; 0 for contiguous NEO ranges."""
        return self.neo_positions if self.neo_stride != self.neo_positions else 0


@dataclass
class Plan:
    regime: str
    geo: Geometry
    plan: tuple
    tiled: bool
    elem_bytes: int
    tile_bytes: int
    # The result's element and ring-entry sizes (the pooled ring holds the result's dtype): a stick of
    # the pooled ring is entry_stick_bytes * out_elem_bytes / elem_bytes apart.
    out_elem_bytes: int
    out_tile_bytes: int
    core_channels: int
    block_channels: int
    num_channel_blocks: int
    last_block_channels: int
    entry_stick_bytes: int
    positions_per_tile: int
    block_positions: int
    block_tiles: int
    in_page_bytes: int
    in_page_cols: int
    band_page_bytes: int
    band_slot_pages: int
    out_page_cols: int
    # One band per cluster (`core_shared_band`): its R reader threads stage the cluster's footprint
    # box once, each every R-th page, and meet at the BAND_READY semaphore before gathering; False: one band per
    # reader thread holding its NEO's chunk box (`fold_band`'s default).
    shared_band: bool = False
    cores: list = field(default_factory=list)
    core_set: object = None
    output_memory: object = None
    output_shape: list = None
    # The result's placement is not the op's own: regime `fold_band_dram_out`'s DRAM result, or a `memory_config`
    # the caller names (interleaved, one full-C page per position, or sharded with the caller's shard
    # spec). The op's split then ignores the result's pages: a cluster writes its channels through the output's
    # accessor wherever they fall (`out_page_ch`).
    out_named: bool = False
    # Channels of one output page: a row of the result's shard (the op's own sharding: the core's channels; a sharded
    # config the caller names: its shard width), or C (an interleaved result). A stick of a channel block is written
    # per output page column it spans.
    out_page_ch: int = 0
    l1_bytes: int = 0
    # The input's page function. A position f = (n*H + r)*W + col of every form but "hw"
    # sits on matrix row (f // W)*row_pitch + f % W of the input's 2-D physical shape: W, unless a tiled "nhwc"/"hwc"
    # pads every image row to whole tiles. An "hw" input (one channel) has position (r, col) at element (r, col):
    # page (r // page_h, col // page_w) of in_page_cols page columns, a single element of it.
    row_pitch: int = 0
    hw: bool = False
    page_h: int = 1
    page_w: int = 1
    # Regime `separable_fold`: max over the kh x kw window = max over kh of the max over kw. The
    # column-tile clusters pool every input row of their box horizontally first (h_blocks blocks of kw elements per
    # NEO, one entry each, packed to RING_HMAX and gathered by the readers into the band scratchpad's hband: one tile
    # per input row, after the band), then each NEO folds its output row's kh rows of hband (kh elements). A NEO
    # gathers and folds h_blocks*kw + kh elements instead of kh*kw.
    separable: bool = False
    hband_rows: int = 0  # input rows of the largest cluster box: hband's tiles
    # A float32 input: the fold carries its running maxima between DEST sections through RING_CARRY (bt entries per
    # NEO: one section's maxima are reloaded before the next are packed).
    carry: bool = False
    # A sharded input: page-rows of one source shard (RM sticks, TILE tile-rows), consecutive in its
    # L1 at the band's page stride, so a run of them inside one shard is staged in one read. 0: one read per page
    # (every TILE input and interleaved input, STAGE_RUNS).
    stage_run_rows: int = 0
    # Untilize band: the tiles of a tile-row (ct, the core's tile columns), 0 when off.
    untilize_tiles: int = 0
    # Shard spread: a height shard's positions are dealt to its cluster and idle helper clusters.
    spread: bool = False
    # Vertical-first: on; the V-row slots of an image row (ceil(W / 32)); the tiles of one DEST column block
    # of the vertical fold (ct, or its largest divisor that leaves a scratch tile in DEST). untilize_tiles holds ct.
    vfirst: bool = False
    v_slots: int = 0
    v_block_tiles: int = 0
    # Strided horizontal pass (regime strided_h): on; the slots of a frame after its guard slot (the V row's slots and
    # the tail the last tile group's strided reads reach); the tile groups of 32 output columns of an output row.
    vsh: bool = False
    vsh_slots: int = 0
    h_groups: int = 0
    # The V-row reuse feed refused because its deeper RING_TILES (vreuse_depth V rows) does not fit: the per-slot feed.
    vreuse_refused: bool = False
    # vrow_in_place left out by a pinned split that does not name it.
    vip_off: bool = False
    pip_off: bool = False
    # Regime flat_rows: on; its layout (`FlatLayout`); left out by a pinned split that does not name it; the
    # page-rows (sticks) of one shard of a sharded input (0: not sharded), the stage-in's run length.
    flat: bool = False
    flat_lay: object = None
    flat_off: bool = False
    flat_shard_rows: int = 0
    # neo_staged_band left out by a pinned split that does not name it.
    neo_off: bool = False
    # flat_rows on an interleaved input: the L1 banks its pages are dealt over (0: a sharded input).
    flat_banks: int = 0

    def vsh_frame_tiles(self):
        """Tiles of one frame of RING_VROWS: the guard slot and vsh_slots slots of ct tiles."""
        return (1 + self.vsh_slots) * self.untilize_tiles

    @property
    def out_entry_stick_bytes(self):
        """Bytes from one position's stick to the next in a pooled ring entry. Under strided_h the ring holds an output
        row's sticks as pack_untilize_dest writes them, ct tiles wide (C * out_elem: the gate has C = ct * 32), not
        the entry stick's power of two (C = 96: 192 bytes, not 256)."""
        if self.vsh:
            return self.untilize_tiles * TILE_DIM * self.out_elem_bytes
        return self.entry_stick_bytes * self.out_elem_bytes // self.elem_bytes

    def footprint_rings(self):
        _, c, _ = self.plan
        hmax = self.tile_bytes * c * max((cp.h_blocks for cp in self.cores), default=0) if self.separable else 0
        carry = self.tile_bytes * c * self.block_tiles if self.carry else 0
        return (
            c * self.block_tiles * (self.tile_bytes * window_batch(self)[1] + self.out_tile_bytes * POOLED_DEPTH)
            + hmax
            + carry
            + self.footprint_untilize()
        )

    def untilize_ring_entries(self):
        """(RING_TILES, RING_RM) entries in all (C NEOs), 0 when the untilize band is off. Vertical-first: RING_TILES
        holds VFIRST_IN_DEPTH V rows of kh x slots x ct operand tiles per NEO, RING_RM every V row of the NEO."""
        if not self.untilize_tiles:
            return 0, 0
        _, c, _ = self.plan
        if self.vfirst:
            per_row = self.v_slots * self.untilize_tiles
            rows = max((cp.v_rows for cp in self.cores), default=0)
            if self.vsh and vrow_in_place(self):  # RING_TILES holds the NEO's halo tile-rows only
                return max(1, vip_halo_tiles(self)) * c, VSH_DEPTH * self.vsh_frame_tiles() * c
            if self.vsh:  # RING_VROWS in place of RING_RM
                depth = vreuse_depth(self) if vrow_reuse(self) else VFIRST_IN_DEPTH
                return depth * self.geo.kh * per_row * c, VSH_DEPTH * self.vsh_frame_tiles() * c
            return VFIRST_IN_DEPTH * self.geo.kh * per_row * c, max(1, rows) * per_row * c
        rows = max((cp.untilize_rows for cp in self.cores), default=0)
        return UNTILIZE_IN_DEPTH * self.untilize_tiles * c, max(1, rows) * self.untilize_tiles * c

    def footprint_untilize(self):
        return sum(self.untilize_ring_entries()) * self.tile_bytes

    @property
    def hmax_entries(self):
        """Entries per NEO of RING_HMAX: every horizontal block of the NEO, so the fold never waits on the reader."""
        return max((cp.h_blocks for cp in self.cores), default=0)

    @property
    def fold_extent(self):
        """Window elements of one output block: kh rows of hband (separable_fold), else the whole window."""
        if self.vfirst:
            return self.geo.kw
        return self.geo.kh if self.separable else self.geo.window_extent

    def matrix_row(self, f):
        """The input's physical row of position f (every form but "hw")."""
        return f // self.geo.w * self.row_pitch + f % self.geo.w

    def out_run_rows(self):
        """Consecutive output rows of one shard of the result the writer covers from one destination lookup (knob
        WRITER_RUNS): the shard height of a sharded result whose channel blocks each lie in one page column (rows
        [k*h, (k+1)*h) of a page column are consecutive pages of one shard, out_page_stride() apart); 1 otherwise: an
        interleaved result (its pages round-robin over banks), or a caller's shards narrower than a channel block
        (split_sticks)."""
        config = self.output_memory
        if (
            not WRITER_RUNS
            or config is None
            or config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            or config.shard_spec is None
            or self.splits_sticks()
        ):
            return 1
        return max(1, int(config.shard_spec.shape[0]))

    def out_page_stride(self):
        """Bytes from one row's page to the next in a shard of a sharded result: its aligned page."""
        return _roundup(self.out_page_ch * self.out_elem_bytes, ttnn.get_l1_alignment())

    def out_run_whole(self):
        """Whether a run is one write: its sticks lie out_entry_stick_bytes apart in the ring entry, which is
        the page stride, and every channel block covers its page whole (so the bytes between two sticks land in a
        page's alignment padding, never on another block's channels). False: the run's sticks are written one by
        one from its one lookup (the destination base + the page stride): the entry stick is a power of two and the
        page is not (C*elem not a power of two: C = 24, 48, 100, ...), or a block narrower than the page."""
        if self.out_run_rows() <= 1 or self.out_page_stride() != self.out_entry_stick_bytes:
            return False
        for cp in self.cores:
            for cblk in range(self.num_channel_blocks):
                ch0 = cp.out_col_off * self.core_channels + cblk * self.block_channels
                nch = self.last_block_channels if cblk + 1 == self.num_channel_blocks else self.block_channels
                if ch0 % self.out_page_ch != 0 or nch != self.out_page_ch:
                    return False
        return True

    def splits_sticks(self):
        """Whether some channel block of some cluster spans more than one output page (the writer then cuts a stick
        at the page columns; else one write per stick)."""
        for cp in self.cores:
            for cblk in range(self.num_channel_blocks):
                ch0 = cp.out_col_off * self.core_channels + cblk * self.block_channels
                nch = self.last_block_channels if cblk + 1 == self.num_channel_blocks else self.block_channels
                if ch0 % self.out_page_ch + nch > self.out_page_ch:
                    return True
        return False

    def band_slot_bytes(self):
        return max(1, self.band_slot_pages) * self.band_page_bytes

    def footprint_band(self):
        r, _, _ = self.plan
        hband = self.hband_rows * self.tile_bytes if self.separable else 0
        return (1 if self.shared_band else r) * self.band_slot_bytes() + hband


def _channel_blocks(core_channels, tile_bytes, elem_bytes):
    """(Cb, number of blocks, last block's width). A stick of a block never exceeds one ring entry (a stricter
    clamp than a block's n_acc tiles: one position never straddles two non-adjacent STRIDED entries)."""
    cap = tile_bytes // elem_bytes
    if core_channels <= cap:
        return core_channels, 1, core_channels
    cb = cap // TILE_DIM * TILE_DIM
    nblk = _ceil(core_channels, cb)
    return cb, nblk, core_channels - (nblk - 1) * cb


def _gathered_stick_channels(cb, tiled):
    """Channels one gathered stick of a Cb-channel block occupies in its ring entry. RM: Cb. TILE: the gather
    copies whole face rows, so Cb rounded up to a face row; the lanes past C (tile padding) are folded with the
    rest and never written out."""
    return _roundup(cb, FACE_DIM) if tiled else cb


def _block_positions(s_core_max, pb_max, g, c):
    """Pb for a per-core share of s_core_max positions: the coarsest even cut over C NEOs, in whole entries; a share
    smaller than C whole entries is cut evenly below one entry instead, so every NEO gets positions (rounding it
    up to an entry left NEOs idle, e.g. YOLOv8's width-sharded 8 x 8 call on 2 of 4 NEOs)."""
    if s_core_max <= 0:
        return g
    rounds = _ceil(_ceil(s_core_max, pb_max), c)
    per_neo = _ceil(s_core_max, c * rounds)
    return per_neo if per_neo < g else min(pb_max, _roundup(per_neo, g))


def _grid_filling_block_positions(geo, neo_slots, g):
    """Pb for an image too small to give every one of `neo_slots` NEOs a whole entry (occupancy
    against the halo). A NEO's cost is its band, its gather (Pb*K sticks) and its fold (K entries, whatever Pb),
    and with one block per NEO it is paid once per NEO, in parallel: the smallest block that still deals the image
    in one round over all the NEOs is the cheapest, Pb = ceil(P / neo_slots), however many clusters it engages
    (measured: YOLOv8's 8 x 8 SPPF call is faster on 16 clusters at Pb = 1 than on one at Pb = 16). A block that
    straddles two output rows has a footprint box of whole input rows, so Pb is raised to
    the next size that keeps every block inside one output row (Pb | W_out) or makes it whole rows (W_out | Pb),
    within one entry (g); with none there, ceil(P / neo_slots) stands."""
    lo = _ceil(geo.positions, neo_slots)
    for pb in range(lo, g + 1):
        if geo.w_out % pb == 0 or pb % geo.w_out == 0:
            return pb
    return min(lo, g)


def _box_pages(plan, cp, q_lo, q_hi, tile_cols=0):
    """Band pages of the footprint box of the core's positions [q_lo, q_hi) (a column tile of `tile_cols`
    columns, or contiguous), 0 when the box is wholly resident: nothing is staged."""
    geo = plan.geo
    r_lo, r_hi, c_lo, c_hi = geo.footprint_box(cp.p_start + q_lo, cp.p_start + q_hi - 1, tile_cols)
    if plan.hw:  # the box's pages of the input's page grid; never resident (the split ignores an [H, W] shard)
        return (r_hi // plan.page_h - r_lo // plan.page_h + 1) * (c_hi // plan.page_w - c_lo // plan.page_w + 1)
    if plan.tiled:
        ct_core = _ceil(plan.core_channels, TILE_DIM)  # the last tile column may be partial (C not a multiple of 32)
        lo, hi = plan.matrix_row(r_lo * geo.w + c_lo) // TILE_DIM, plan.matrix_row(r_hi * geo.w + c_hi) // TILE_DIM
        pages = (hi - lo + 1) * ct_core
    else:
        lo, hi = r_lo * geo.w + c_lo, r_hi * geo.w + c_hi
        pages = (r_hi - r_lo + 1) * (c_hi - c_lo + 1)
    return 0 if lo >= cp.res_lo and hi < cp.res_hi else pages


def _neo_chunks(plan, cp, band_blocks):
    """The (q_lo, q_hi) position ranges of the core's chunks of `band_blocks` blocks, NEO by NEO (empty ones out)."""
    _, c, _ = plan.plan
    pb = plan.block_positions
    for t in range(c):
        neo_first = t * cp.neo_stride
        neo_end = min(neo_first + cp.neo_positions, cp.num_positions)
        for b0 in range(0, cp.rounds, band_blocks):
            q_lo, q_hi = neo_first + b0 * pb, min(neo_first + min(b0 + band_blocks, cp.rounds) * pb, neo_end)
            if q_lo < q_hi:
                yield q_lo, q_hi


def _band_slot_pages(plan, cp, band_blocks):
    """Pages one band slot needs for core plan `cp`: a per-NEO band chunked by `band_blocks`, its largest chunk
    box; a shared band, the box of all the core's positions. 0 if every box is resident."""
    if plan.shared_band:
        return _box_pages(plan, cp, 0, cp.num_positions, cp.tile_cols) if cp.num_positions else 0
    return max((_box_pages(plan, cp, q_lo, q_hi) for q_lo, q_hi in _neo_chunks(plan, cp, band_blocks)), default=0)


def _stage_cost(plan, cores, shared):
    """(pages the busiest reader thread stages, pages staged in all) of a split: one box per cluster, every R-th
    page of it per thread (shared), or each NEO's own box (each NEO's range one chunk)."""
    r, _, _ = plan.plan
    if shared:
        boxes = [_box_pages(plan, cp, 0, cp.num_positions, cp.tile_cols) for cp in cores if cp.num_positions]
        return max([_ceil(b, r) for b in boxes], default=0), sum(boxes)
    boxes = [
        _box_pages(plan, cp, q_lo, q_hi) for cp in cores for q_lo, q_hi in _neo_chunks(plan, cp, max(1, cp.rounds))
    ]
    return max(boxes, default=0), sum(boxes)


def _band_options(plan, tiles, separable_ok=False):
    """[(shared, core plans)] of the stage-in options, cheapest first (on a small interleaved image the halo is paid in
    the stage-in). Its cost is two-fold: every reader thread issues its pages one after another (a small page's
    read costs its issue: the busiest thread's count binds), and all clusters together read the input's bytes
    from DRAM at its bandwidth (a large page's read costs its bytes: the total binds). The options: one band per
    NEO (`fold_band`), one per cluster over the same contiguous split (`core_shared_band`, each thread staging
    every R-th page), or one per cluster over column tiles (`tiles`; None if the split has none). The cheapest by
    the busiest thread's pages, then by the total; a tie keeps the simpler split. Only for an interleaved input,
    whose every footprint page is staged.
    The busiest thread's pages are weighed together with the window elements each NEO gathers and folds (one element
    counted as one page): the same K for every option of the direct fold, fewer for column tiles under regime
    `separable_fold` (`separable_ok`: the result's dtype allows it)."""
    if not SHARED_BAND or any(cp.res_hi > cp.res_lo for cp in plan.cores):
        return [(False, plan.cores)]
    k = _direct_elements(plan)

    def cost(cores, shared, elems=k):
        busiest, total = _stage_cost(plan, cores, shared)
        return busiest + ELEMENT_PAGE_WEIGHT * elems, total

    options = [(cost(plan.cores, False), False, plan.cores), (cost(plan.cores, True), True, plan.cores)]
    if tiles:
        blocks = _separable_blocks(plan, tiles) if separable_ok else None
        elems = _separable_elements(plan, max(blocks.values()), max(cp.neo_positions for cp in tiles)) if blocks else k
        options.append((cost(tiles, True, elems), True, tiles))
    return [(shared, cores) for _, shared, cores in sorted(options, key=lambda option: option[0])]


def _direct_elements(plan):
    """A NEO's window elements under the direct fold, weighed for the selection with their reads: one each
    and a run each where the gather batches them (gather runs), else a batch each and a read a position."""
    k = plan.geo.window_extent
    if window_batch(plan)[0] > 1:
        return k * (1 + SEPARABLE_READ_WEIGHT)
    return k * (SEPARABLE_ELEMENT_WEIGHT + SEPARABLE_READ_WEIGHT * plan.block_positions)


def _separable_elements(plan, h_blocks, positions):
    """A NEO's window elements under the separable fold in the same measure: h_blocks * kw + kh elements, each a batch
    of its own; the horizontal pass's reads, a stick at a time over the column tile's `positions`, the pooled rows'
    copies and the vertical pass's row reads; and the pass."""
    geo = plan.geo
    reads = h_blocks * geo.kw * positions + h_blocks + geo.kh
    return (
        SEPARABLE_ELEMENT_WEIGHT * (h_blocks * geo.kw + geo.kh)
        + SEPARABLE_PASS_ELEMENTS
        + SEPARABLE_READ_WEIGHT * reads
    )


def _separable_blocks(plan, cores, pinned=False):
    """{core plan: h_blocks} of regime `separable_fold` for column-tile clusters, or None where the direct fold gives
    a NEO no more window elements. A cluster's box holds n_rows input rows; NEO t pools rows t, t + C, ...
    horizontally (h_blocks = ceil(n_rows / C) blocks of kw elements), then its output row from kh of them: h_blocks*kw
    + kh elements against kh*kw. Only a column tile has output rows of the same columns to share pooled rows with (a
    contiguous range lies in one output row); one entry per block (bt = 1) and one channel block."""
    geo = plan.geo
    _, c, _ = plan.plan
    if not (SEPARABLE_FOLD and cores and all(cp.tile_cols for cp in cores)) or plan.hw:
        return None
    if plan.block_tiles != 1 or plan.num_channel_blocks != 1 or any(cp.rounds != 1 for cp in cores):
        return None
    blocks = {}
    for cp in cores:
        r_lo, r_hi, _, _ = geo.footprint_box(cp.p_start, cp.p_start + cp.num_positions - 1, cp.tile_cols)
        blocks[id(cp)] = _ceil(r_hi - r_lo + 1, c)
    h_max = max(blocks.values())
    # One gather batch never straddles the horizontal stream's end (the reader then waits on the fold).
    if h_max * geo.kw + geo.kh >= geo.window_extent or (h_max * geo.kw) % GATHER_ELEMS:
        return None
    # The selection: its weighed elements and its pass against the direct fold's. A pinned split skips it.
    if not pinned and _separable_elements(plan, h_max, max(cp.neo_positions for cp in cores)) >= _direct_elements(plan):
        return None
    return blocks


def _shard_coords(layout, shard_grid, cores):
    """(shard row y, shard column x) of each core of a sharded input's grid (row-major shard orientation, the only one validate() accepts):
    height sharding deals the shards to the cores in order down one column, width sharding along one row, block
    sharding over the grid's rectangle by the core's place in it."""
    if layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        return [(k, 0) for k in range(len(cores))]
    if layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        return [(0, k) for k in range(len(cores))]
    if layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        origin = shard_grid.bounding_box().start
        return [(core.y - origin.y, core.x - origin.x) for core in cores]
    raise NotImplementedError(f"max_pool2d: no work split for an input with memory layout {layout}")


def cluster_plans(cores, coords, positions, s_out, pb, c_threads, *, resident_page_rows, col_pages):
    """One CorePlan per cluster from its (row y, column x) of the split: output positions
    [y*s_out, min((y+1)*s_out, positions)) x the channels of column x. `resident_page_rows` input page-rows
    (RM sticks, TILE tile-rows) of shard row y are in the cluster's own L1 (0: none, an interleaved input);
    column x's input pages start at page column x*col_pages (RM: one page per shard column; TILE: its tile
    columns) and its output pages at page column x. The one split of every placement: an interleaved input
    is column 0 of rows of the op's choosing, height sharding one column, width sharding one row, block
    sharding both."""
    plans = []
    for core, (y, x) in zip(cores, coords):
        p0 = min(y * s_out, positions)
        npos = max(0, min(s_out, positions - p0))
        rounds = _ceil(_ceil(npos, pb), c_threads)
        plans.append(
            CorePlan(
                core,
                p0,
                npos,
                rounds,
                y * resident_page_rows,
                (y + 1) * resident_page_rows,
                x * col_pages,
                x,
                neo_stride=rounds * pb,
                neo_positions=rounds * pb,
            )
        )
    return plans


def spread_shards(geo, grid, cores, plans, s_out, g, pb_max, c_threads, n_ws, box_bytes, shard_bytes):
    """(core plans, Pb) of the shard spread of a height-sharded input, or None where it does not apply.
    Shard row y's positions [y*s_out, ...) go to k clusters: its own (the shard's core, its resident page-rows
    unchanged) and k - 1 idle clusters of the grid (nothing resident: every footprint page is staged through the
    input's accessor). The share is cut as for a small interleaved image: the smallest block that
    deals a shard row in one round over its k*C NEOs, raised to keep a block inside one output row or whole rows;
    a share larger than C entries keeps the sharded split's whole entries over its k clusters. The widest k whose
    helper NEOs stage (`box_bytes(p_first, p_last)` each) at most SHARD_SPREAD_READ_FACTOR * `shard_bytes` from
    their shard's core is taken."""
    if not SHARD_SPREAD or n_ws != 1:
        return None
    taken = {(core.x, core.y) for core in cores}
    free = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
    k_max = 1 + len(free) // len(plans)
    if SHARD_SPREAD_MAX is not None:
        k_max = min(k_max, SHARD_SPREAD_MAX)

    def split(k):
        lo = _ceil(s_out, k * c_threads)
        if lo <= g:
            pb = next((b for b in range(lo, g + 1) if geo.w_out % b == 0 or b % geo.w_out == 0), lo)
            s_sub = pb * c_threads
        else:  # whole rounds of whole entries per cluster
            pb = _block_positions(_ceil(s_out, k), pb_max, g, c_threads)
            s_sub = _roundup(_ceil(s_out, k), pb * c_threads)
        if _ceil(s_out, s_sub) < 2:
            return None
        helpers = iter(free)
        spread, worst = [], 0
        for cp in plans:
            end = cp.p_start + cp.num_positions
            staged = 0
            for h in range(_ceil(max(1, cp.num_positions), s_sub)):
                p0 = cp.p_start + h * s_sub
                npos = max(0, min(s_sub, end - p0))
                rounds = _ceil(_ceil(npos, pb), c_threads)
                core, res_lo, res_hi = (cp.core, cp.res_lo, cp.res_hi) if h == 0 else (next(helpers), 0, 0)
                spread.append(
                    CorePlan(
                        core,
                        p0,
                        npos,
                        rounds,
                        res_lo,
                        res_hi,
                        cp.in_col_off,
                        cp.out_col_off,
                        neo_stride=rounds * pb,
                        neo_positions=rounds * pb,
                    )
                )
                for t in range(c_threads if h else 0):
                    q_lo, q_hi = t * rounds * pb, min((t + 1) * rounds * pb, npos)
                    staged += box_bytes(p0 + q_lo, p0 + q_hi - 1) if q_lo < q_hi else 0
            worst = max(worst, staged)
        return (spread, pb) if worst <= SHARD_SPREAD_READ_FACTOR * shard_bytes else None

    for k in range(k_max, 1, -1):
        spread = split(k)
        if spread:
            return spread
    return None


def column_tiles(geo, pb, c_threads, cores):
    """Core plans of the column-tile split: every cluster takes C consecutive output rows (counted
    over the batch) x Pb output columns, one block per NEO (NEO t: row t of the tile). None when the tiles would
    not be the contiguous split's shape (a block of whole rows) or need more clusters than `cores`."""
    rows, w_out = geo.n * geo.h_out, geo.w_out
    if pb >= w_out:
        return None
    row_tiles, col_tiles = _ceil(rows, c_threads), _ceil(w_out, pb)
    if row_tiles * col_tiles > cores:
        return None
    plans = []
    for k in range(row_tiles * col_tiles):
        rt, ct = divmod(k, col_tiles)
        tile_rows, j0 = min(c_threads, rows - rt * c_threads), ct * pb
        width = min(pb, w_out - j0)
        plans.append(
            CorePlan(
                None,
                rt * c_threads * w_out + j0,
                (tile_rows - 1) * w_out + width,
                1,
                0,
                0,
                0,
                0,
                neo_stride=w_out,
                neo_positions=width,
            )
        )
    return plans


def channel_quantum(elem_bytes, align):
    """The finest channel cut of an interleaved input: one tile column (TILE), widened until a cut's bytes are a
    multiple of `align` so an RM partial-page read starts and ends on the buffer's alignment."""
    q = TILE_DIM
    while (q * elem_bytes) % align:
        q *= 2
    return q


def channel_groups(c, max_groups, quantum):
    """(groups, channels per group) of a channel cut of an interleaved input over at most `max_groups` cores:
    the most groups that deal C's quanta evenly (every group the same whole number of quanta, so every
    group's TILE columns exist; only the last group's last quantum may hold channels past C). One group: C."""
    units = _ceil(c, quantum)
    groups = max(n for n in range(1, min(units, max(1, max_groups)) + 1) if units % n == 0)
    return groups, (c if groups == 1 else units // groups * quantum)


def _interleaved_share(num_pages, page_bytes, device):
    """Bytes of one L1 bank an L1-interleaved tensor of `num_pages` pages takes (its pages dealt over every bank)."""
    banks = device.compute_with_storage_grid_size()
    return _ceil(num_pages * _roundup(page_bytes, ttnn.get_l1_alignment()), banks.x * banks.y)


def l1_budget(input_tensor, reserve_bytes):
    """Bytes the program's buffers may take on a cluster, beside the tensors already in its L1."""
    budget = ttnn.get_max_worker_l1_unreserved_size() - reserve_bytes
    config = input_tensor.memory_config()
    if config.buffer_type == ttnn.BufferType.L1:
        if config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
            budget -= _interleaved_share(
                input_tensor.buffer_num_pages(), input_tensor.buffer_aligned_page_size(), input_tensor.device()
            )
        else:
            sh_h, sh_w = config.shard_spec.shape
            budget -= sh_h * sh_w * input_tensor.element_size()
    return budget


def l1_free(device):
    """Bytes of a cluster's L1 the allocator can still give in one piece (the same on every cluster: the banks are
    allocated in step), or None where the device does not say."""
    try:
        return int(ttnn.device.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
    except (AttributeError, RuntimeError):
        return None


def _plan_separable(p, budget, out_shard_bytes, same_dtype, pinned=False):
    """Turn a column-tile plan `p` into regime `separable_fold` where `_separable_blocks` finds a gain and its rings
    and hband fit L1. The pooled rows travel in the input's dtype: only a result of the same dtype (the fold then
    packs both rings alike)."""
    blocks = _separable_blocks(p, p.cores, pinned) if same_dtype else None
    if not blocks:
        return
    geo = p.geo
    for cp in p.cores:
        cp.h_blocks = blocks[id(cp)]
    p.separable = True
    p.hband_rows = max(
        (lambda box: box[1] - box[0] + 1)(
            geo.footprint_box(cp.p_start, cp.p_start + cp.num_positions - 1, cp.tile_cols)
        )
        for cp in p.cores
    )
    p.l1_bytes = p.footprint_rings() + out_shard_bytes + p.footprint_band()
    if p.l1_bytes > budget:  # the direct fold of the same split
        for cp in p.cores:
            cp.h_blocks = 0
        p.separable, p.hband_rows = False, 0
        p.l1_bytes = p.footprint_rings() + out_shard_bytes + p.footprint_band()


def _untilize_rows(plan, cp):
    """Tile-rows of the largest footprint box of the core's NEOs (each NEO's range one chunk), as the reader's
    stage_band walks them: tile-rows matrix_row(r_lo*W + c_lo) // 32 .. matrix_row(r_hi*W + c_hi) // 32."""
    rows = 0
    for q_lo, q_hi in _neo_chunks(plan, cp, max(1, cp.rounds)):
        r_lo, r_hi, c_lo, c_hi = plan.geo.footprint_box(cp.p_start + q_lo, cp.p_start + q_hi - 1)
        lo = plan.matrix_row(r_lo * plan.geo.w + c_lo) // TILE_DIM
        hi = plan.matrix_row(r_hi * plan.geo.w + c_hi) // TILE_DIM
        rows = max(rows, hi - lo + 1)
    return rows


def _plan_untilize(p, fixed, budget):
    """Turn a per-NEO-band TILE plan into the untilize band when its rings fit L1: every NEO's range is one
    chunk, no page is staged into the band (the tiles go straight into RING_TILES), RING_RM holds the largest NEO
    box's tile-rows."""
    saved = [(cp.band_blocks, cp.untilize_rows) for cp in p.cores]
    for cp in p.cores:
        cp.band_blocks = max(1, cp.rounds)
        cp.untilize_rows = _untilize_rows(p, cp) if cp.num_positions else 0
    p.untilize_tiles = _ceil(p.core_channels, TILE_DIM)
    saved_slot, p.band_slot_pages = p.band_slot_pages, 0
    l1 = fixed + p.footprint_untilize() + p.footprint_band()
    if p.untilize_tiles > 0 and l1 <= budget:
        p.l1_bytes = l1
        return
    p.untilize_tiles, p.band_slot_pages = 0, saved_slot
    for cp, (bb, ur) in zip(p.cores, saved):
        cp.band_blocks, cp.untilize_rows = bb, ur


def _vfirst_block_tiles(ct, d_tiles):
    """Tiles of one DEST column block of the vertical fold: ct when ct running maxima and a scratch tile fit one DEST
    section, else ct's largest divisor that does (pack_untilize_dest packs a column block of a row-major block)."""
    return max(b for b in range(1, ct + 1) if ct % b == 0 and b + 1 <= d_tiles)


def sfpu_thread_block_tiles(p, compute_config):
    """The DEST column block of strided-h with the folds on the NEO's SFPU thread (knob SFPU_THREAD), or 0 where
    that scheme does not apply. Every tile of a block holds its whole window (kh operands in the V pass, kw in the H
    pass) in DEST slots of its own, so the FPU copies a whole section before the SFPU thread folds it and never writes a
    slot the SFPU still reads: ct's largest divisor b with b * max(kh, kw) <= the section's tiles (b = 1 for a 3x3 window
    in a 4-tile float32 half). Not where it cannot be: a window of 1 or wider than 4 (the fold's operand registers) or
    than the section, full-sync DEST (the handshake flips banks), or a V feed other than in place (built for none)."""
    if not (SFPU_THREAD and p.vsh and vrow_in_place(p)) or getattr(compute_config, "dst_full_sync_en", False):
        return 0
    d_tiles = dest_tiles(compute_config, ttnn.float32 if p.out_elem_bytes == 4 else ttnn.bfloat16)
    window = max(p.geo.kh, p.geo.kw)
    if not 2 <= min(p.geo.kh, p.geo.kw) or not window <= min(4, d_tiles):
        return 0
    ct = p.untilize_tiles
    return max(b for b in range(1, ct + 1) if ct % b == 0 and b * window <= d_tiles)


def binds_window_ring(p):
    """Whether the program binds the window ring (RING_WINDOW). Not under vrow_in_place, which never moves it:
    its handle there cost the NEO's first operand a poll of the reader's firmware publish. Safe because that feed's
    input is never float32: a float32 window ring is the operand unpacked to DEST that makes the compute kernel's
    UnpackToDestEn true (kernel-wide on Quasar), but a float32 input is a carry fold, which vertical-first refuses."""
    return not vrow_in_place(p)


def vfirst_shift_reads(p):
    """Whether the vertical-first gather reads window element b from element b + sw's entry (VFIRST_SHIFT_READS): the
    source column of element b at output column j is clamp(j*sw - left + b) only with dw == 1; element b + sw must
    exist, still be in the ring and have landed (one element per gather batch)."""
    geo = p.geo
    return VFIRST_SHIFT_READS and geo.dw == 1 and geo.sw < geo.kw and geo.sw < WINDOW_DEPTH and GATHER_ELEMS == 1


def vfirst_row_reads(p, start):
    """Reads that copy the V-row slots of the image row starting at matrix row `start` (ct tiles per slot): a whole tile
    per slot when the row starts on a tile, else the two halves of each slot's tile pair, less the second half of a
    last slot that lies past the row (W % 32 == 16)."""
    ct, slots, w = p.untilize_tiles, p.v_slots, p.geo.w
    if start % TILE_DIM == 0:
        return slots * ct
    return sum(1 + (TILE_DIM * q + FACE_DIM < w) for q in range(slots)) * ct


def vsh_element_offsets(geo):
    """(view row offset, stick in the view row) of each horizontal element b of the strided horizontal pass: element b
    of output column j is stick j*sw + b*dw - left = sw*(j + d) + s."""
    return [divmod(b * geo.dw - geo.left, geo.sw) for b in range(geo.kw)]


def vrow_in_place(p):
    """Whether the strided_h V pass reads its operands in place (regime vrow_in_place, knob VROW_IN_PLACE): a TILE input whose every engaged cluster
    holds its own rows resident (a height shard: its tiles (tr - res_lo) * ct + c, one tile page apart), no shard
    spread (a helper holds nothing), and the halo ring (vip_halo_tiles per NEO) within a ring."""
    if not (VROW_IN_PLACE and p.vsh and p.tiled and not p.spread and not p.hw) or p.vip_off:
        return False
    engaged = [cp for cp in p.cores if cp.num_positions]
    if not engaged or any(cp.res_hi <= cp.res_lo or cp.in_col_off for cp in engaged):
        return False
    if p.in_page_cols != p.untilize_tiles or p.in_page_bytes != p.tile_bytes:
        return False
    return vip_halo_tiles(p) * C_OF(p) * p.tile_bytes <= RING_MAX_BYTES


def _out_shard_cores(p):
    """The cores of the result's shards in shard order (None: not a height-sharded L1 result)."""
    config = p.output_memory
    if (
        config is None
        or config.buffer_type != ttnn.BufferType.L1
        or config.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        or config.shard_spec is None
    ):
        return None
    spec = config.shard_spec
    return ttnn.corerange_to_cores(spec.grid, None, spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)


def pip_row_offset(p, cp):
    """The shard row of the result that holds cluster cp's first output position, or None where pack_in_place cannot
    write the cluster's rows there (another core's shard, rows across a shard's end, a partial output row)."""
    cores = _out_shard_cores(p)
    if cores is None:
        return None
    shard_h = int(p.output_memory.shard_spec.shape[0])
    w_out = p.geo.w_out
    k = cp.p_start // shard_h
    if (
        k >= len(cores)
        or (cores[k].x, cores[k].y) != (cp.core.x, cp.core.y)
        or cp.v_j0
        or cp.p_start % w_out
        or cp.num_positions % w_out
        or (cp.p_start + cp.num_positions - 1) // shard_h != k
    ):
        return None
    return cp.p_start - k * shard_h


def pack_in_place(p):
    """Whether the NEOs pack their output rows straight into the result shard (regime pack_in_place, knob
    PACK_IN_PLACE): vrow_in_place, a height-sharded L1 result whose aligned page is the packed stick (ct * 32 channels of
    the result's dtype: the stick pitch of pack_untilize with full_ct_dim ct), every engaged cluster's whole output
    rows in one shard on its own core, and W_out a multiple of 32 or above 32 (the last tile group of a row then ends
    at W_out; a narrower row's group would pack past the row's end)."""
    if not PACK_IN_PLACE or p.pip_off or not vrow_in_place(p):
        return False
    if p.geo.w_out % TILE_DIM and p.geo.w_out < TILE_DIM:
        return False
    if p.out_page_stride() != p.untilize_tiles * TILE_DIM * p.out_elem_bytes or p.out_page_ch != p.core_channels:
        return False
    engaged = [cp for cp in p.cores if cp.num_positions]
    return bool(engaged) and all(pip_row_offset(p, cp) is not None for cp in engaged)


def _vip_neo_rows(p, cp, t):
    """NEO t's real V rows (image, output row), as the kernels walk them (vr_n0, vr_i0, vr_rows, vr_real)."""
    geo = p.geo
    first = cp.p_start // geo.w_out
    vr_rows = cp.neo_stride // geo.w_out
    real = max(0, min(_ceil(cp.num_positions, geo.w_out) - t * vr_rows, cp.v_rows))
    return [divmod(first + t * vr_rows + k, geo.h_out) for k in range(real)]


def _vip_window_rows(geo, n, i):
    """The kh window rows of output row i of image n, clamped in window space, as global image rows."""
    r0 = i * geo.sh - geo.top
    rows = []
    for a in range(geo.kh):
        rr = r0 + a * geo.dh
        if rr < 0:
            rr = r0 + ((-r0 + geo.dh - 1) // geo.dh) * geo.dh
        elif rr > geo.h - 1:
            rr = r0 + ((geo.h - 1 - r0) // geo.dh) * geo.dh
        rows.append(n * geo.h + rr)
    return rows


def _vip_row_tiles(p, g):
    start = g * p.row_pitch
    return start // TILE_DIM, (start + p.geo.w - 1) // TILE_DIM


def _vip_resident(cp, tiles):
    return tiles[0] >= cp.res_lo and tiles[1] < cp.res_hi


def vip_halo(p, cp, t):
    """NEO t's halo: the tile-rows (lo, hi) that hold its window rows not wholly resident, or None."""
    lo = hi = None
    for n, i in _vip_neo_rows(p, cp, t):
        for g in _vip_window_rows(p.geo, n, i):
            tiles = _vip_row_tiles(p, g)
            if not _vip_resident(cp, tiles):
                lo = tiles[0] if lo is None else min(lo, tiles[0])
                hi = tiles[1] if hi is None else max(hi, tiles[1])
    return None if lo is None else (lo, hi)


def vip_halo_tiles(p):
    """RING_TILES entries per NEO under vrow_in_place: the largest NEO halo (whole tile-rows of ct tiles)."""
    most = 0
    for cp in p.cores:
        if not cp.num_positions:
            continue
        for t in range(C_OF(p)):
            h = vip_halo(p, cp, t)
            if h:
                most = max(most, (h[1] - h[0] + 1) * p.untilize_tiles)
    return most


def vip_rot(p, cp, t):
    """The V row NEO t folds first (VIP_ROTATE): past its leading V rows that read a halo row, unless all of them do."""
    if not VIP_ROTATE:
        return 0
    rows = _vip_neo_rows(p, cp, t)
    lead = 0
    for n, i in rows:
        if all(_vip_resident(cp, _vip_row_tiles(p, g)) for g in _vip_window_rows(p.geo, n, i)):
            break
        lead += 1
    return lead if lead < len(rows) else 0


def vrow_reuse(p):
    """Whether the strided_h V-row feed copies each distinct window row once (VROW_REUSE): dilation 1 (a V row's window
    rows are one range of image rows, clamped), sh < kh (consecutive V rows share rows), and NEOs with at least VREUSE_MIN_EXTRA_ROWS V rows past the lag + 1
    whose rows the start-up reads anyway (with v_rows <= lag + 1 the call is bound by the first V row's reads, which
    both feeds copy alike, and the one shared row a NEO saves is less than the feed's bookkeeping: it
    measured slower there). Not where its ring (vreuse_depth V rows of batches) does not fit and the per-slot feed's
    does (Plan.vreuse_refused, set by _plan_strided_h)."""
    if not (VROW_REUSE and p.vsh and p.geo.dh == 1 and vreuse_lag(p.geo) >= 1):  # sh < kh: rows to share
        return False
    if vrow_in_place(p):  # every window row is read in place: nothing to share
        return False
    if p.vreuse_refused:  # its ring does not fit where the per-slot feed's does (_plan_strided_h)
        return False
    rows = max((cp.v_rows for cp in p.cores if cp.num_positions), default=0)
    return rows >= vreuse_lag(p.geo) + 1 + VREUSE_MIN_EXTRA_ROWS


def vreuse_lag(geo):
    """V rows back a window row can be shared over: V rows k and k - d share a row iff d * sh <= kh - 1."""
    return (geo.kh - 1) // geo.sh


def vreuse_depth(p):
    """V rows of slot batches RING_TILES holds per NEO under vrow_reuse: the lagged front, the open V row, the ahead."""
    return vreuse_lag(p.geo) + 1 + VREUSE_AHEAD


def vreuse_hist(geo):
    """The compute kernel's V-row history (a power of two above the lag)."""
    h = 1
    while h < vreuse_lag(geo) + 2:
        h *= 2
    return h


def vsh_gate(p):
    """Whether regime strided_h can take a vertical-first plan (the regime table's predicate), and the frame slots it
    needs after the guard: every real output column's window inside the image row on the right (a padded column on the
    right would read the next row's sticks), the left padding within the guard slot, C a multiple of 32 (a stick is ct
    rows one tile wide, so 32 output columns are ct pooled entries), every cluster's range starting on an output row
    (an output row is a block)."""
    geo = p.geo
    if not (VFIRST_STRIDED_H and p.vfirst and p.core_channels % TILE_DIM == 0 and geo.c == p.core_channels):
        return False, 0
    if geo.w_out < 1 or (geo.w_out - 1) * geo.sw - geo.left + (geo.kw - 1) * geo.dw > geo.w - 1:
        return False, 0
    if -min(d for d, _ in vsh_element_offsets(geo)) * geo.sw > TILE_DIM:
        return False, 0
    if any(cp.num_positions and cp.v_j0 for cp in p.cores):
        return False, 0
    groups = _ceil(geo.w_out, TILE_DIM)
    reach = geo.sw * (TILE_DIM * groups - 1) + max(d * geo.sw + s for d, s in vsh_element_offsets(geo))
    return True, max(p.v_slots, _ceil(reach + 1, TILE_DIM))


def _plan_strided_h(p, out_shard_bytes, budget, pinned):
    """Layer regime strided_h on a vertical-first plan where its gate holds, its rings fit L1 and (unless the split is
    pinned) its busiest NEO folds no more tiles than vertical-first's plus the gather reads it removes weighted by
    VSH_READ_WEIGHT. The block becomes an output row (Pb = W_out, h_groups * ct entries). Returns whether it took it."""
    geo = p.geo
    ok, fslots = vsh_gate(p)
    if not ok:
        return False
    ct = p.untilize_tiles
    groups = _ceil(geo.w_out, TILE_DIM)
    engaged = [cp for cp in p.cores if cp.num_positions]
    vf_h = max((cp.rounds for cp in engaged), default=0) * geo.kw * p.block_tiles
    vsh_h = max((cp.v_rows for cp in engaged), default=0) * groups * ct * geo.kw
    reads = vfirst_gather_reads(p)
    saved = (p.block_positions, p.block_tiles, p.l1_bytes, [cp.rounds for cp in p.cores])
    p.vsh, p.vsh_slots, p.h_groups = True, fslots, groups
    p.block_positions, p.block_tiles = geo.w_out, groups * ct
    for cp in engaged:
        cp.rounds = cp.v_rows
        cp.band_blocks = max(1, cp.rounds)

    def fits():
        l1 = p.footprint_rings() + out_shard_bytes + p.footprint_band()
        rings_fit = (
            max(p.untilize_ring_entries()) * p.tile_bytes <= RING_MAX_BYTES
            and p.block_tiles * C_OF(p) * max(window_batch(p)[1] * p.tile_bytes, POOLED_DEPTH * p.out_tile_bytes)
            <= RING_MAX_BYTES
        )
        return l1, l1 <= budget and rings_fit

    l1, fit = fits()
    if not fit and vrow_reuse(p):  # the reuse feed's vreuse_depth V rows of batches: strided_h on the per-slot feed
        p.vreuse_refused = True
        l1, fit = fits()
    if fit and (pinned or vsh_h <= vf_h + VSH_READ_WEIGHT * reads):
        p.l1_bytes = l1
        return True
    p.vsh, p.vsh_slots, p.h_groups, p.vreuse_refused = False, 0, 0, False
    p.block_positions, p.block_tiles, p.l1_bytes, rounds = saved
    for cp, r in zip(p.cores, rounds):
        cp.rounds = r
        cp.band_blocks = max(1, r)
    return False


def C_OF(p):
    return p.plan[1]


def vfirst_gather_reads(p):
    """Reads of vertical-first's horizontal gather on its busiest reader thread (the plan's blocks, as the reader walks
    them: a stick per position and element, or per output-row segment of an entry its first stick and one read for the
    rest where element b reads element b + sw's entry)."""
    geo = p.geo
    _, c, _ = p.plan
    g = p.positions_per_tile
    shifted = sum(1 for b in range(geo.kw) if vfirst_shift_reads(p) and b + geo.sw < geo.kw)
    busiest = 0
    for cp in p.cores:
        for t in range(c):
            neo_first = t * cp.neo_stride
            neo_end = min(neo_first + cp.neo_positions, cp.num_positions)
            reads = 0
            for blk in range(cp.rounds):
                blk_first = neo_first + blk * p.block_positions
                blk_end = min(blk_first + p.block_positions, neo_end)
                for q_begin in range(blk_first, blk_end, g):
                    remaining = min(q_begin + g, blk_end) - q_begin
                    j = (cp.p_start + q_begin) % geo.w_out
                    while remaining:
                        seg = min(geo.w_out - j, remaining)
                        remaining -= seg
                        reads += (geo.kw - shifted) * seg + shifted * (1 + (seg > 1))
                        j = 0
            busiest = max(busiest, reads)
    return busiest


def _plan_vertical_first(p, out_shard_bytes, budget, d_tiles, pb_max, same_dtype, pinned):
    """Turn a per-NEO-band TILE plan into the vertical-first fold where its gate holds, its rings fit L1, and
    (unless the split is pinned) its busiest NEO folds no more tiles than the direct fold of the same split plus the
    untilize band's tiles (VFIRST_UNTILIZE_WEIGHT). The NEO ranges become whole output rows (each NEO computes the V
    rows of its own output rows), and the block is cut again for them: the coarsest even cut of the largest NEO range
    in whole entries (as `_block_positions` cuts a core's share). Returns whether it took the plan."""
    geo = p.geo
    _, c, _ = p.plan
    if not (
        VERTICAL_FIRST
        and p.tiled
        and not p.hw
        and not p.carry
        and same_dtype
        and p.num_channel_blocks == 1
        and not p.shared_band
        and p.row_pitch % FACE_DIM == 0
        and geo.kh >= 2
    ):
        return False
    ct = _ceil(p.core_channels, TILE_DIM)
    engaged = [cp for cp in p.cores if cp.num_positions]
    direct = max((cp.rounds for cp in engaged), default=0) * geo.window_extent * p.block_tiles
    untilized = max((cp.untilize_rows for cp in p.cores), default=0) * p.untilize_tiles
    saved_cores = [(cp.neo_stride, cp.neo_positions, cp.rounds, cp.band_blocks, cp.untilize_rows) for cp in p.cores]
    saved = (p.untilize_tiles, p.band_slot_pages, p.l1_bytes, p.block_positions, p.block_tiles)
    slots = _ceil(geo.w, TILE_DIM)
    g = p.positions_per_tile
    neo_max = max((_ceil(cp.num_positions, geo.w_out * c) * geo.w_out for cp in engaged), default=0)
    pb = min(pb_max, _roundup(_ceil(neo_max, _ceil(neo_max, pb_max)), g)) if neo_max else p.block_positions
    p.block_positions, p.block_tiles = pb, _ceil(pb * p.entry_stick_bytes, p.tile_bytes)
    bt = p.block_tiles
    for cp in engaged:
        rows = _ceil(cp.num_positions, geo.w_out * c)
        cp.neo_stride = cp.neo_positions = rows * geo.w_out
        cp.rounds = _ceil(cp.neo_positions, pb)
        cp.band_blocks = max(1, cp.rounds)
        cp.untilize_rows = 0
        cp.v_j0 = cp.p_start % geo.w_out
        cp.v_rows = (cp.v_j0 + cp.neo_positions - 1) // geo.w_out + 1
    fold = max((cp.v_rows * slots * ct * geo.kh + cp.rounds * geo.kw * bt for cp in engaged), default=0)
    p.vfirst, p.untilize_tiles, p.v_slots, p.v_block_tiles = True, ct, slots, _vfirst_block_tiles(ct, d_tiles)
    p.band_slot_pages = 0
    l1 = p.footprint_rings() + out_shard_bytes + p.footprint_band()
    rings_fit = max(p.untilize_ring_entries()) * p.tile_bytes <= RING_MAX_BYTES
    if l1 <= budget and rings_fit and (pinned or fold <= direct + VFIRST_UNTILIZE_WEIGHT * untilized):
        p.l1_bytes = l1
        return True
    p.vfirst, p.v_slots, p.v_block_tiles = False, 0, 0
    p.untilize_tiles, p.band_slot_pages, p.l1_bytes, p.block_positions, p.block_tiles = saved
    for cp, (stride, npos, rounds, bb, ur) in zip(p.cores, saved_cores):
        cp.neo_stride, cp.neo_positions, cp.rounds, cp.band_blocks, cp.untilize_rows = stride, npos, rounds, bb, ur
        cp.v_rows = cp.v_j0 = 0
    return False


@dataclass(frozen=True)
class FlatLayout:
    """Regime flat_rows in sticks (a stick: one aligned page of 32 channels): the band's geometry and where the band
    and the flag words lie in a cluster's per-call buffer (FLAT_BUF)."""

    pitch: int  # sticks from one band row to the next: W + guard
    guard: int  # -inf sticks between two band rows: max(left, right)
    unit: int  # output sticks a unit (one V tile, folded along its rows in DEST) yields: 32 - (kw - 1)
    band_tiles: int  # the band in 32-stick tiles: what the NEOs fill with -inf, every stick a V unpack may read
    units_max: int  # the units per NEO of the largest cluster
    flags: int  # byte offset of the flag words (FLAT_FLAG_BYTES apart: C cleared, R staged)
    total_bytes: int
    readers: int  # reader threads (FLAT_READERS)


def flat_right(geo):
    """Sticks past an image row's end the rightmost window reaches (the right padding as the output size implies it)."""
    return max(0, geo.w_out + geo.kw - 1 - geo.left - geo.w)


def flat_cluster(p, cp):
    """(output rows, band rows, units, units per NEO) of cluster cp under flat_rows. The cluster's output rows are
    rows of one image; band row u is image row (first output row - top + u), and output stick (row i, column j) of the
    cluster is padded stick i * pitch + j, which unit (i * pitch + j) // unit folds."""
    geo = p.geo
    rows = cp.num_positions // geo.w_out
    if not rows:
        return 0, 0, 0, 0
    pitch = geo.w + max(geo.left, flat_right(geo))
    units = _ceil((rows - 1) * pitch + geo.w_out, TILE_DIM - (geo.kw - 1))
    return rows, rows + geo.kh - 1, units, _ceil(units, p.plan[1])


def flat_first_row(p, cp):
    """(image, output row in it) of cluster cp's first output row."""
    return divmod(cp.p_start // p.geo.w_out, p.geo.h_out)


FLAT_STAGE_SEGMENTS = 6  # stage-in segments a cluster may have (the reader's runtime args)


def flat_band_rows(p, cp):
    """The band rows of cluster cp that lie inside the image, for a sharded input: [(band row, row shard of the input,
    the row's first stick in that shard)]."""
    geo = p.geo
    image, i0 = flat_first_row(p, cp)
    rows = []
    for u in range(flat_cluster(p, cp)[1]):
        r = i0 - geo.top + u
        if 0 <= r < geo.h:
            rows.append((u, *divmod((image * geo.h + r) * geo.w, p.flat_shard_rows)))
    return rows


def flat_neo_run(p, cp):
    """(first band row, rows, first stick in the cluster's own shard) of the band rows NEO 0 of cluster cp stages
    itself (regime neo_staged_band, knob FLAT_NEO_STAGE): the band rows resident on the cluster (one run: consecutive
    rows of one image in one shard), where they are at most FLAT_NEO_STAGE_TILES tiles. None where the input is not
    sharded, its shard is under one tile of sticks (a tile is unpacked whole: 32 sticks of the shard), or a pinned
    split leaves the regime out."""
    if (
        not FLAT_NEO_STAGE
        or p.neo_off
        or not p.flat_shard_rows
        or p.flat_shard_rows < TILE_DIM
        or cp.res_hi <= cp.res_lo
    ):
        return 0, 0, 0
    own = [(u, stick) for u, shard, stick in flat_band_rows(p, cp) if shard * p.flat_shard_rows == cp.res_lo]
    if not own or len(own) * _ceil(p.geo.w, TILE_DIM) > FLAT_NEO_STAGE_TILES:
        return 0, 0, 0
    return own[0][0], len(own), own[0][1]


def neo_staged(p):
    """Regime neo_staged_band: a flat_rows plan on which NEO 0 of some cluster stages band rows itself."""
    return bool(p.flat and any(flat_neo_run(p, cp)[1] for cp in p.cores if cp.num_positions))


def flat_neo_tiles(p, cp):
    """[(first stick in the shard, first band stick)] of the tiles NEO 0 of cluster cp stages, as the compute kernel
    walks them (flat_rows_compute.cpp, `staged`): ceil(W / 32) a row, and a tile that would pass the shard's end drawn
    back to end with it (a row wider than a tile packs it that much earlier)."""
    geo, lay = p.geo, p.flat_lay
    u0, rows, stick0 = flat_neo_run(p, cp)
    per_row = _ceil(geo.w, TILE_DIM)
    tiles = []
    for row in range(rows):
        for k in range(per_row):
            src = stick0 + row * geo.w + k * TILE_DIM
            dst = (u0 + row) * lay.pitch + geo.left + k * TILE_DIM
            over = max(0, src + TILE_DIM - p.flat_shard_rows)
            tiles.append((src - over, dst - over if per_row > 1 else dst))
    return tiles


def flat_clear_tiles(p, cp):
    """-inf tiles NEO 0 of cluster cp packs over the band: the band outside its own rows' packs, or the whole band
    where it stages no row or a row's guard reaches past the row's last tile (flat_rows_compute.cpp, `clear_whole`)."""
    geo, lay = p.geo, p.flat_lay
    tiles = flat_neo_tiles(p, cp)
    last = geo.w - (_ceil(geo.w, TILE_DIM) - 1) * TILE_DIM
    if not tiles or last + lay.guard > TILE_DIM:
        return lay.band_tiles
    return _ceil(tiles[0][1], TILE_DIM) + _ceil(max(0, lay.band_tiles * TILE_DIM - tiles[-1][1] - TILE_DIM), TILE_DIM)


def flat_stage_segments(p, cp):
    """The stage-in of cluster cp as segments, runs of consecutive band rows inside the image that lie in one shard of
    the input and that NEO 0 does not stage itself (`flat_neo_run`): [(row shard of the input, first band row, rows,
    the run's first stick in that shard)]."""
    geo = p.geo
    u0, own, _ = flat_neo_run(p, cp)
    segs = []
    for u, shard, stick in flat_band_rows(p, cp):
        if u0 <= u < u0 + own:
            continue
        if segs and segs[-1][0] == shard and segs[-1][1] + segs[-1][2] == u:
            segs[-1][2] += 1
        else:
            segs.append([shard, u, 1, stick])

    # The reader threads take a segment each in turn (thread k the segments k, k + R, ...): a long run is cut so that no
    # thread stages more than its share of the rows (a width shard's rows are one run), while the segments stay within
    # the reader's runtime args.
    def cut(threads):
        share = _ceil(sum(seg[2] for seg in segs), threads)
        return [
            [shard, u + first, min(share, rows - first), stick + first * geo.w]
            for shard, u, rows, stick in segs
            for first in range(0, rows, share)
        ]

    def busiest(placed):
        return max((sum(seg[2] for seg in placed[k::FLAT_READERS]) for k in range(FLAT_READERS)), default=0)

    whole = cut(FLAT_READERS)
    whole = whole if len(whole) <= FLAT_STAGE_SEGMENTS else segs
    # Without thread 0 (FLAT_READER0_LATE_ROWS): the segments of the other threads, an empty one in each of its places.
    slots = [k for k in range(FLAT_STAGE_SEGMENTS) if k % FLAT_READERS]
    rest = cut(FLAT_READERS - 1) if FLAT_READERS > 1 else []
    if rest and len(rest) < FLAT_READERS:  # (one segment a thread: a second costs it more than thread 0's late start)
        placed = [[0, 0, 0, 0] for _ in range(slots[len(rest) - 1] + 1)]
        for k, seg in zip(slots, rest):
            placed[k] = seg
        if busiest(placed) - busiest(whole) < FLAT_READER0_LATE_ROWS:
            return placed
    return whole


def flat_early(p, cp):
    """(early_lo, early_hi, wait_lo, wait_hi) of cluster cp: the band sticks [early_lo, early_hi) hold no row the
    reader stages, so they are final once NEO 0 has published the band (its -inf and its own rows); wait_lo and wait_hi
    are the reader threads (a bit each) that stage a row before them and after them. An interleaved input: every row
    inside the image is the reader's, in pieces dealt over all its threads."""
    geo, lay = p.geo, p.flat_lay
    r = lay.readers
    end = 0x7FFFFFFF
    if p.flat_banks:
        _, pages, u = flat_stage_pages(p, cp)
        return (0, u * lay.pitch + geo.left, 0, (1 << r) - 1) if pages else (0, end, 0, 0)
    u0, own, _ = flat_neo_run(p, cp)
    lo, hi, wait_lo, wait_hi = 0, end, 0, 0
    for k, (_, u, rows, _) in enumerate(flat_stage_segments(p, cp)):  # the reader's thread k % R takes segment k
        if not rows:
            continue
        if own and u < u0:
            lo = max(lo, (u + rows - 1) * lay.pitch + geo.left + geo.w)
            wait_lo |= 1 << (k % r)
        else:
            hi = min(hi, u * lay.pitch + geo.left)
            wait_hi |= 1 << (k % r)
    return lo, hi, wait_lo, wait_hi


def flat_late(p, cp, m):
    """Operand tiles of unit m of cluster cp that are folded only after the reader has staged its rows, as the compute
    kernel decides it (flat_rows_compute.cpp): (operands, reader threads waited for). Operand a holds band sticks
    m * unit + a * pitch + [0, 32); of them the unit's real outputs (padded sticks [first, last]) are fed by the V rows
    first .. last + kw - 1."""
    geo, lay = p.geo, p.flat_lay
    rows = flat_cluster(p, cp)[0]
    early_lo, early_hi, wait_lo, wait_hi = flat_early(p, cp)
    base = m * lay.unit
    end = base + lay.unit - 1
    i, x = divmod(base, lay.pitch)
    first = base if x < geo.w_out else (i + 1) * lay.pitch
    i, x = divmod(end, lay.pitch)
    last = end if x < geo.w_out else i * lay.pitch + geo.w_out - 1
    if i >= rows:
        last = (rows - 1) * lay.pitch + geo.w_out - 1
    late, wait = [], 0
    if first <= last:
        for a in range(geo.kh):
            below = first + a * lay.pitch < early_lo
            above = last + geo.kw + a * lay.pitch > early_hi
            if below or above:
                late.append(a)
                wait |= (wait_lo if below else 0) | (wait_hi if above else 0)
    return late, wait


def flat_interleaved_cut(geo, grid, scheme):
    """Regime flat_rows' cut of the result of an interleaved input: (split, output rows a shard), or None where it has
    none. One tile of channels a core (C / 32 channel groups) and whole output rows of one image a shard, the rows dealt
    over as many row groups as the split has. `scheme` None, the op's own choice: blocks, the channel groups
    along the grid's columns and the rows over its rows (width shards where that is one row of shards: the same
    placement); height shards for C = 32; width shards over the whole grid, every cluster holding every row, where the
    groups outnumber the grid's columns. A caller's scheme: where its own channel cut is a tile a core."""
    groups, rest = divmod(geo.c, TILE_DIM)
    if rest:
        return None
    cores, own = grid.x * grid.y, scheme is None
    if own:
        scheme = "height" if groups == 1 else "block" if groups <= grid.x else "width"
    max_groups, row_groups = {"height": (1, cores), "width": (cores, 1), "block": (grid.x, grid.y)}[scheme]
    if groups > max_groups:
        return None
    total = geo.n * geo.h_out
    rows = _ceil(total, row_groups)
    if geo.n > 1:  # a shard's rows in one image: a divisor of H_out
        rows = next((d for d in range(rows, geo.h_out + 1) if geo.h_out % d == 0), None)
        if rows is None:
            return None
    if own and scheme == "block" and rows >= total:
        scheme = "width"
    return scheme, rows


def flat_stage_pages(p, cp):
    """The stage-in of cluster cp from an interleaved input: (first page, pages, first band row). Its band rows inside
    the image are consecutive pages of the tensor, W a row."""
    geo = p.geo
    image, i0 = flat_first_row(p, cp)
    r0 = i0 - geo.top  # band row 0 as an image row
    lo, hi = max(0, r0), min(geo.h, r0 + flat_cluster(p, cp)[1])
    if hi <= lo:
        return 0, 0, 0
    return (image * geo.h + lo) * geo.w, (hi - lo) * geo.w, lo - r0


def flat_page_order(banks):
    """Whether the reader threads walk an interleaved input's pages in page order, a piece with its own
    bank: where the banks outnumber the threads a data-movement kernel may have, so that a thread's pages are spread
    over more banks than it could take runs of. Else (and never for a sharded input, `banks` 0) runs of one bank."""
    return banks > FREE_DM_HARTS


def flat_readers(banks):
    """Reader threads of regime flat_rows on an input interleaved over `banks` L1 banks (0: a sharded input)."""
    if not banks:
        return FLAT_READERS
    return FLAT_READERS_PAGE_ORDER if flat_page_order(banks) else FLAT_READERS_INTERLEAVED


def flat_stage_step(p):
    """Pages between two pieces of a run of the interleaved stage-in: the banks, times the reader threads that share
    one where the threads outnumber the banks (a run lies in one bank)."""
    return p.flat_banks * _ceil(p.flat_lay.readers, p.flat_banks)


def flat_stage_pieces(p, cp):
    """(stick pieces, runs) of each reader thread in the stage-in of cluster cp from an interleaved input, as the reader
    walks it (flat_rows_reader.cpp): run i is the cluster's pages i, i + step, ..., and thread k takes runs k, k + R, ....
    """
    _, pages, _ = flat_stage_pages(p, cp)
    step, r = flat_stage_step(p), p.flat_lay.readers
    if flat_page_order(p.flat_banks):  # thread k the pages k, k + R, ..., under one latch
        return [(len(range(k, pages, r)), 1 if k < pages else 0) for k in range(r)]
    runs = [len(range(i, pages, step)) for i in range(min(step, pages))]
    return [(sum(runs[k::r]), len(runs[k::r])) for k in range(r)]


def _busiest_fold_tiles(p):
    """Operand tiles the busiest NEO of a plan without flat_rows folds: every window element of every block and channel
    block (separable_fold: its two passes)."""
    return max(
        (
            cp.rounds * p.num_channel_blocks * p.fold_extent * p.block_tiles + cp.h_blocks * p.geo.kw
            for cp in p.cores
            if cp.num_positions
        ),
        default=0,
    )


def _plan_flat_rows(p, out_shard_bytes, budget, pinned):
    """Regime flat_rows (knob FLAT_ROWS) where its predicate holds (`_LAYER_PREDICATES`), its buffer fits L1
    and, unless the split is pinned, its busiest NEO unpacks fewer operand tiles than the direct fold's folds. Sets
    p.flat and p.flat_lay."""
    geo = p.geo
    if (
        not FLAT_ROWS
        or p.flat_off
        or not (p.flat_shard_rows or p.flat_banks)
        or p.tiled
        or p.hw
        or p.carry
        or p.spread
        or p.out_named
        or (geo.sh, geo.sw, geo.dh, geo.dw) != (1, 1, 1, 1)
        or geo.kw > TILE_DIM
    ):
        return False
    if p.flat_shard_rows % geo.w:  # image rows whole in the input's shards: a band row is one read
        return False
    stick = TILE_DIM * p.elem_bytes  # one tile of channels: the unpacker's and the packer's row is the aligned page
    # What a cluster reads of an input page: the page, or its own stick of an interleaved input's full-C page.
    in_stick = max(cp.in_read_bytes for cp in p.cores) if p.flat_banks else p.in_page_bytes
    if (
        p.elem_bytes != 2
        or p.out_elem_bytes != 2
        or p.core_channels != TILE_DIM
        or p.band_page_bytes != stick
        or in_stick != stick
        or p.out_page_stride() != stick
        or p.out_page_ch != p.core_channels
    ):
        return False
    config = p.output_memory
    if config is None or config.shard_spec is None or config.buffer_type != ttnn.BufferType.L1:
        return False
    shard_h, per_image = int(config.shard_spec.shape[0]), geo.h_out * geo.w_out
    engaged = [cp for cp in p.cores if cp.num_positions]
    for cp in engaged:
        last = cp.p_start + cp.num_positions - 1
        if (
            cp.p_start % geo.w_out
            or cp.num_positions % geo.w_out
            or cp.p_start // per_image != last // per_image
            or cp.p_start // shard_h != last // shard_h
        ):
            return False
    if not engaged:
        return False
    _, c, _ = p.plan
    guard = max(geo.left, flat_right(geo))
    pitch, unit = geo.w + guard, TILE_DIM - (geo.kw - 1)
    shapes = [flat_cluster(p, cp) for cp in engaged]
    units_max = max(upn for _, _, _, upn in shapes)
    band_sticks = max(
        max(band_rows * pitch + guard, (units - 1) * unit + TILE_DIM + (geo.kh - 1) * pitch)
        for _, band_rows, units, _ in shapes
    )
    # And every tile NEO 0 packs a staged row with (a row's last tile reaches past the row's sticks).
    for cp in engaged:
        u0, own, _ = flat_neo_run(p, cp)
        if own:
            band_sticks = max(band_sticks, (u0 + own - 1) * pitch + geo.left + _roundup(geo.w, TILE_DIM))
    band_tiles = _ceil(band_sticks, TILE_DIM)
    flags = band_tiles * TILE_DIM * stick
    readers = flat_readers(p.flat_banks)
    total = flags + FLAT_FLAG_BYTES * (c + readers)
    direct = max(cp.rounds for cp in engaged) * geo.window_extent * p.block_tiles
    if units_max >= FLAT_EPOCH_STEP // 2 or out_shard_bytes + total > budget:
        return False
    if not p.flat_banks and max(len(flat_stage_segments(p, cp)) for cp in engaged) > FLAT_STAGE_SEGMENTS:
        return False
    if not pinned and units_max * (geo.kh + geo.kw) >= direct:
        return False
    p.flat = True
    p.flat_lay = FlatLayout(
        pitch=pitch,
        guard=guard,
        unit=unit,
        band_tiles=band_tiles,
        units_max=units_max,
        flags=flags,
        total_bytes=total,
        readers=readers,
    )
    p.band_slot_pages = 0
    p.l1_bytes = out_shard_bytes + total
    return True


def make_plan(
    input_tensor,
    geo,
    compute_config,
    *,
    plan=THREAD_PLAN,
    l1_reserve_bytes=L1_RESERVE_BYTES,
    force_regime=None,
    sliced=False,
    scheme=None,
    out_config=None,
    out_dtype=None,
    may_slice=True,
    split=None,
):
    """Regime selection, work split, block sizes and band sizing.

    `sliced`: the caller asked for the sliced result (a DRAM-interleaved input, two or more slices), which
    is regime `fold_band_dram_out` whatever L1 would allow.
    `scheme`: the sharding of the result of an interleaved input, "height" (the op's own choice, also for None),
    "width" or "block" (`applied_shard_scheme`). A sliced result is in DRAM whatever it says.
    `out_config`: a `ttnn.MemoryConfig` the caller names for the result (in place of the op's own sharding and of
    `scheme`): the result `[1, 1, P, C]` interleaved in that buffer (one full-C page per position), or sharded in L1
    with the config's own shard spec (one page per shard row, written through the accessor by
    channel; the op's split stays its own). Not for regime `fold_band_dram_out`, whose result is the sliced one
    in DRAM.
    `out_dtype`: the result's dtype (None: the input's); regime `separable_fold` only where they agree.
    `may_slice`: whether a DRAM input that does not fit L1 at once may fall back to the sliced result; False
    when the caller fixed the slicing to none (`Op2DL1Full` or one slice: pooled at once).
    `split`: the name of a split (`split_name`) the call must run (None: the op's own pick, the selection below). Each
    regime it names is required and each it leaves out is not taken; ValueError when the call cannot run it."""
    want = _wanted(split)
    validate_thread_plan(plan)
    r_threads, c_threads, _ = plan
    device = input_tensor.device()
    config = input_tensor.memory_config()
    layout = config.memory_layout
    sharded = layout != ttnn.TensorMemoryLayout.INTERLEAVED
    in_dram = config.buffer_type == ttnn.BufferType.DRAM
    tiled = input_tensor.layout == ttnn.TILE_LAYOUT
    elem = input_tensor.element_size()
    tile_bytes = TILE_DIM * TILE_DIM * elem
    out_elem = 4 if (out_dtype or input_tensor.dtype) == ttnn.float32 else 2
    carry = unpacks_to_dest(input_tensor.dtype)
    l1_align, dram_align = ttnn.get_l1_alignment(), ttnn.get_dram_alignment()
    # One DEST section: bt accumulators and a scratch tile (SrcA path), or bt carried maxima and CARRY_SECTION_ELEMS
    # window elements of bt tiles each (the carry fold of a float32 input).
    d_tiles = dest_tiles(compute_config, out_dtype or input_tensor.dtype)
    n_acc = max(1, d_tiles // (1 + CARRY_SECTION_ELEMS)) if carry else d_tiles - 1
    block_tiles_max = n_acc if BLOCK_TILES_CAP is None else max(1, min(BLOCK_TILES_CAP, n_acc))
    budget = l1_budget(input_tensor, l1_reserve_bytes)
    # Regime flat_rows allocates its band as a tensor of its own, per call, and (it has no output frames) a band
    # of the size of the input passes the budget above: it is also held to what the allocator still has, the caller's
    # other tensors in L1 counted (a pool of a one-shard [16384, 32] input beside its earlier result ran out of L1).
    free = l1_free(device)
    flat_budget = budget if free is None else min(budget, free - l1_reserve_bytes)
    grid = device.compute_with_storage_grid_size()
    P = geo.positions
    same_dtype = out_dtype is None or out_dtype == input_tensor.dtype

    # Channels per core, the input's page columns and the cores of a sharded input. A sharded input fixes the
    # split: shard (row y, column x) of its grid owns output rows y and channels x. Height sharding is
    # one shard column, width sharding one shard row; block sharding both.
    # An [H, W] input (one channel) is sharded over positions, not channels: its shards are not the op's blocks, so
    # the op splits it as an interleaved input (every page staged through the accessor) and shards the result the
    # way the input is sharded, as for the scheme a caller names.
    hw = geo.form == "hw"
    if sharded and hw:
        scheme = {
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED: "height",
            ttnn.TensorMemoryLayout.WIDTH_SHARDED: "width",
            ttnn.TensorMemoryLayout.BLOCK_SHARDED: "block",
        }[layout]
        sharded = False
    if sharded:
        shard_grid = config.shard_spec.grid
        cores = ttnn.corerange_to_cores(shard_grid, None, True)
        shard_rows, shard_cols = config.shard_spec.shape
        coords = _shard_coords(layout, shard_grid, cores)
        n_row_shards = 1 + max(y for y, _ in coords)
        n_ws_sharded = 1 + max(x for _, x in coords)
        core_channels_sharded = shard_cols if n_ws_sharded > 1 else geo.c
    else:
        shard_grid = cores = coords = None
        own_scheme = scheme is None  # the result's sharding is the op's choice
        scheme = scheme or "height"
    ct_total = _ceil(geo.c, TILE_DIM)
    in_page_bytes = input_tensor.buffer_page_size()
    in_align = dram_align if in_dram else l1_align
    # The page function. Tiled "nhwc"/"hwc": each image row of W positions starts a tile row. "hw": the
    # page grid of the [H, W] tensor (a tile, or a row-major page of the tensor's row or of its width shard).
    row_pitch = _roundup(geo.w, TILE_DIM) if tiled and geo.form in ("nhwc", "hwc") else geo.w
    page_h, page_w = (TILE_DIM, TILE_DIM) if tiled else (1, in_page_bytes // elem)

    def build(regime, cut=None):
        # `cut`: regime flat_rows' cut of an interleaved input (`flat_interleaved_cut`), in place of the split below.
        out_dram = regime == REGIME_FOLD_BAND_DRAM_OUT
        named = None if out_dram else out_config
        # A result placed where the regime or the caller says (interleaved in DRAM or L1, or the caller's shards);
        # its sticks start on the buffer's alignment, and a stick in DRAM on the DRAM alignment.
        out_named = out_dram or named is not None
        out_in_dram = out_dram or (named is not None and named.buffer_type == ttnn.BufferType.DRAM)
        named_sharded = named is not None and named.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        # An interleaved input: the caller's scheme cuts the channels into n_ws groups over the grid's
        # columns (width, block); the op's own split (height, and every named result) keeps them whole.
        if not sharded and cut:
            split, n_ws, core_channels = cut[0], geo.c // TILE_DIM, TILE_DIM
        elif not sharded:
            split = "height" if out_named else scheme
            max_groups = {"height": 1, "width": grid.x * grid.y, "block": grid.x}[split]
            n_ws, core_channels = channel_groups(geo.c, max_groups, channel_quantum(elem, in_align))
        else:
            n_ws, core_channels = n_ws_sharded, core_channels_sharded
        in_page_cols = _ceil(geo.w, page_w) if hw else ct_total if tiled else (1 if not sharded else n_ws)
        # RM bytes staged per page: the core's channel group of an interleaved input's full-C page, else the page.
        in_stage_bytes = in_page_bytes if tiled or sharded or n_ws == 1 else core_channels * elem
        band_page_bytes = _roundup(in_stage_bytes, in_align)
        cb, ncb, cb_last = _channel_blocks(core_channels, tile_bytes, elem)
        stick_align = max(l1_align, dram_align) if out_in_dram else l1_align
        # Both rings' sticks on the alignment: the pooled ring's are out_elem / elem times the window ring's.
        entry_stick = _next_pow2(
            max(_gathered_stick_channels(cb, tiled and not hw) * elem, stick_align, _ceil(stick_align * elem, out_elem))
        )
        assert entry_stick <= tile_bytes
        g = tile_bytes // entry_stick
        pb_max = block_tiles_max * g

        core_plans = []
        if not sharded:
            # Rows of the position split: the whole grid (height), its rows beside the channel groups (block),
            # one (width: every core of the result holds every position).
            n_cols = n_ws
            units = _ceil(P, g)
            grid_cores = {"height": grid.x * grid.y, "width": 1, "block": grid.y}[split]
            if units <= grid_cores * c_threads:
                pb = _grid_filling_block_positions(geo, grid_cores * c_threads, g)
            else:
                pb = min(pb_max, _roundup(_ceil(P, grid_cores * c_threads), g))
            n_blocks = _ceil(P, pb)
            rounds_total = _ceil(n_blocks, c_threads)
            r = _ceil(rounds_total, grid_cores)
            n_cores = _ceil(rounds_total, r)
            s = r * c_threads * pb
            if cut:  # whole output rows a cluster, the block of a sharded input's shard of that height
                s = cut[1] * geo.w_out
                pb, n_cores, r = _block_positions(s, pb_max, g, c_threads), _ceil(P, s), 0
            if split == "block":  # n_cores rows x n_cols columns from the grid's corner: (core.y, core.x)
                core_set = ttnn.CoreRangeSet(
                    {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n_cols - 1, n_cores - 1))}
                )
            else:
                core_set = ttnn.num_cores_to_corerangeset(n_cores * n_cols, grid, True)
            core_list = ttnn.corerange_to_cores(core_set, None, True)
            coord_of = {
                "height": lambda k, core: (k, 0),
                "width": lambda k, core: (0, k),
                "block": lambda k, core: (core.y, core.x),
            }[split]
            core_plans = cluster_plans(
                core_list,
                [coord_of(k, core) for k, core in enumerate(core_list)],
                P,
                s,
                pb,
                c_threads,
                resident_page_rows=0,
                col_pages=_ceil(core_channels, TILE_DIM) if tiled and n_cols > 1 else 0,
            )
            # The column-tile alternative of the op's own split (one round per NEO): the clusters it engages come
            # from the grid's corner like the contiguous split's, whatever the result's shard grid.
            tiles = column_tiles(geo, pb, c_threads, grid_cores) if split == "height" and r == 1 else None
            if tiles:
                tile_set = ttnn.num_cores_to_corerangeset(len(tiles), grid, True)
                for cp, core in zip(tiles, ttnn.corerange_to_cores(tile_set, None, True)):
                    cp.core = core
            for cp in core_plans + (tiles or []):  # RM: the core's channel group of every full-C page
                c_base = cp.out_col_off * core_channels if n_cols > 1 else 0
                cp.in_byte_off = 0 if tiled else c_base * elem
                cp.in_read_bytes = (
                    in_page_bytes
                    if tiled or n_cols == 1
                    else min(in_stage_bytes, _roundup((geo.c - c_base) * elem, in_align))
                )
            shard_h = P if split == "width" else s  # a width shard holds every position
            if out_named:
                out_memory = ttnn.DRAM_MEMORY_CONFIG if out_dram else named
            else:
                out_memory = ttnn.MemoryConfig(
                    {
                        "height": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                        "width": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                        "block": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
                    }[split],
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(core_set, [shard_h, core_channels], ttnn.ShardOrientation.ROW_MAJOR),
                )
            out_shard_bytes = None if out_named else shard_h * core_channels * out_elem
        else:  # the input's grid and scheme: shard row y -> output rows [y*s_out, ...), shard column x -> channels
            core_set = shard_grid
            tiles = None
            s_out = _ceil(P, n_row_shards)
            pb = _block_positions(s_out, pb_max, g, c_threads)
            rows_per_page = TILE_DIM if tiled else 1
            core_plans = cluster_plans(
                cores,
                coords,
                P,
                s_out,
                pb,
                c_threads,
                resident_page_rows=shard_rows // rows_per_page,
                col_pages=_ceil(core_channels, TILE_DIM) if tiled else 1,
            )
            ct_core = _ceil(core_channels, TILE_DIM)

            def box_bytes(p_first, p_last):  # the pages a NEO with nothing resident stages for these positions
                r_lo, r_hi, c_lo, c_hi = geo.footprint_box(p_first, p_last)
                if tiled:
                    tile_rows = (r_hi * row_pitch + c_hi) // TILE_DIM - (r_lo * row_pitch + c_lo) // TILE_DIM + 1
                    return tile_rows * ct_core * band_page_bytes
                return (r_hi - r_lo + 1) * (c_hi - c_lo + 1) * band_page_bytes

            shard_bytes = shard_rows // rows_per_page * (ct_core if tiled else 1) * band_page_bytes
            spread = (
                spread_shards(geo, grid, cores, core_plans, s_out, g, pb_max, c_threads, n_ws, box_bytes, shard_bytes)
                if want is None or REGIME_SHARD_SPREAD in want
                else None
            )
            if spread:
                core_plans, pb = spread
            for cp in core_plans:
                cp.in_read_bytes = in_page_bytes
            # A shard's pages sit in its core's L1 one aligned page apart, the band's page stride.
            assert band_page_bytes == input_tensor.buffer_aligned_page_size(), (band_page_bytes, in_page_bytes)
            if out_named:  # a sharded input is in L1: its result in DRAM only when the caller names it
                out_memory = named
                out_shard_bytes = None
            else:
                out_memory = ttnn.MemoryConfig(
                    layout,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(core_set, [s_out, core_channels], ttnn.ShardOrientation.ROW_MAJOR),
                )
                out_shard_bytes = s_out * core_channels * out_elem
            if spread:  # the program runs on the shards' cores and their helpers; the result stays on the shards'
                core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cp.core, cp.core) for cp in core_plans])
        if named_sharded:  # the caller's shard spec: one page per shard row, a shard on each core of its grid
            sh_h, sh_w = named.shard_spec.shape
            out_page_ch = sh_w
            out_shard_bytes = sh_h * _roundup(sh_w * out_elem, l1_align)
        else:  # the op's own shards (a row of the core's channels), or a full-C interleaved page
            out_page_ch = geo.c if out_named else core_channels
        if out_shard_bytes is None:  # an interleaved result: in L1 its pages take a share of every bank
            out_shard_bytes = 0 if out_in_dram else _interleaved_share(P, geo.c * out_elem, device)
        out_page_cols = _ceil(geo.c, out_page_ch) if out_named else n_ws

        bt = _ceil(pb * entry_stick, tile_bytes)
        assert bt <= n_acc, (bt, n_acc)
        p = Plan(
            regime=regime,
            geo=geo,
            plan=plan,
            tiled=tiled,
            elem_bytes=elem,
            tile_bytes=tile_bytes,
            out_elem_bytes=out_elem,
            out_tile_bytes=TILE_DIM * TILE_DIM * out_elem,
            carry=carry,
            core_channels=core_channels,
            block_channels=cb,
            num_channel_blocks=ncb,
            last_block_channels=cb_last,
            entry_stick_bytes=entry_stick,
            positions_per_tile=g,
            block_positions=pb,
            block_tiles=bt,
            in_page_bytes=in_page_bytes,
            in_page_cols=in_page_cols,
            band_page_bytes=band_page_bytes,
            band_slot_pages=0,
            out_page_cols=out_page_cols,
            cores=core_plans,
            core_set=core_set,
            output_memory=out_memory,
            out_named=out_named,
            out_page_ch=out_page_ch,
            output_shape=[geo.n, geo.h_out, geo.w_out, geo.c] if out_dram else [1, 1, P, geo.c],
            row_pitch=row_pitch,
            hw=hw,
            page_h=page_h,
            page_w=page_w,
            # Only where a halo is staged: a row-major input with a row-shard neighbour (width-sharded: all resident).
            stage_run_rows=shard_rows if sharded and not tiled and (n_row_shards > 1 or spread) and STAGE_RUNS else 0,
            spread=bool(sharded and spread),
        )
        # Regime flat_rows: a padded band per cluster and kh + kw strided unpacks a unit, where it applies.
        p.flat_off = want is not None and REGIME_FLAT_ROWS not in want
        p.neo_off = want is not None and REGIME_NEO_STAGED not in want
        p.flat_shard_rows = int(shard_rows) if sharded else 0
        p.flat_banks = grid.x * grid.y if cut else 0
        if _plan_flat_rows(p, out_shard_bytes, flat_budget, pinned=want is not None):
            return p, True
        if cut:  # the cut serves no other regime
            return p, False
        # band_blocks: the NEO's whole range per stage-in when it fits, else the largest that fits. A shared band
        # is one chunk (the cluster's box), kept only when that fits.
        fixed = p.footprint_rings() + out_shard_bytes
        # The cheapest shared band that fits; per-NEO bands when those are cheaper, or when none fits.
        options = _band_options(p, tiles, same_dtype)
        if want is not None:  # a pinned split: its own band only (per-NEO bands when it names no shared one)
            kind = next((part for part in (REGIME_COLUMN_TILES, REGIME_CORE_SHARED_BAND) if part in want), None)
            options = [
                (shared, cores_)
                for shared, cores_ in options
                if (REGIME_COLUMN_TILES if shared and cores_ is tiles else REGIME_CORE_SHARED_BAND if shared else None)
                == kind
            ] or [(False, core_plans)]
        for p.shared_band, shared_cores in options:
            if not p.shared_band:
                break
            for cp in shared_cores:
                cp.band_blocks = max(1, cp.rounds)
            p.band_slot_pages = max(_band_slot_pages(p, cp, cp.band_blocks) for cp in shared_cores)
            p.l1_bytes = fixed + p.footprint_band()
            if p.l1_bytes <= budget:
                if shared_cores is not core_plans:  # column tiles: their clusters run the program
                    p.cores, p.core_set = shared_cores, tile_set
                    if want is None or REGIME_SEPARABLE_FOLD in want:
                        _plan_separable(p, budget, out_shard_bytes, same_dtype, pinned=want is not None)
                return p, True
        p.shared_band = False
        slot = 0
        for cp in core_plans:
            cp.band_blocks = max(1, cp.rounds)
            while True:
                pages = _band_slot_pages(p, cp, cp.band_blocks)
                if fixed + r_threads * max(1, max(slot, pages)) * band_page_bytes <= budget or cp.band_blocks == 1:
                    break
                cp.band_blocks = max(1, cp.band_blocks // 2)
            slot = max(slot, pages)
        p.band_slot_pages = slot
        p.l1_bytes = fixed + p.footprint_band()
        fits = p.l1_bytes <= budget
        if (
            UNTILIZE_TILES
            and tiled
            and not hw
            and not carry
            and same_dtype
            and ncb == 1
            and (want is None or REGIME_UNTILIZED_BAND in want)
        ):
            _plan_untilize(p, fixed, budget)
        p.vip_off = want is not None and REGIME_VROW_IN_PLACE not in want
        p.pip_off = want is not None and REGIME_PACK_IN_PLACE not in want
        if want is None or REGIME_VERTICAL_FIRST in want:
            if _plan_vertical_first(
                p, out_shard_bytes, budget, d_tiles, pb_max, same_dtype, pinned=want is not None
            ) and (want is None or REGIME_STRIDED_H in want):
                _plan_strided_h(p, out_shard_bytes, budget, pinned=want is not None)
        return p, fits or p.untilize_tiles != 0

    if sliced:
        assert in_dram and not sharded, "a sliced call has a DRAM-interleaved input"
    if want is not None:  # the base regime the pinned split names, where its predicate holds
        force_regime = REGIME_FOLD_BAND_DRAM_OUT if REGIME_FOLD_BAND_DRAM_OUT in want else REGIME_FOLD_BAND
        if force_regime == REGIME_FOLD_BAND_DRAM_OUT and not (in_dram and not sharded):
            raise ValueError(f"max_pool2d: split {split!r}: fold-band-dram-out needs an input interleaved in DRAM")
        if force_regime == REGIME_FOLD_BAND and sliced:
            raise ValueError(
                f"max_pool2d: split {split!r}: the call asks for the sliced result, which only "
                "fold-band-dram-out returns"
            )
    regime = force_regime or (REGIME_FOLD_BAND_DRAM_OUT if sliced else REGIME_FOLD_BAND)
    p, fits = build(regime)
    if not fits and force_regime is None and not sharded and in_dram and may_slice:
        p, fits = build(REGIME_FOLD_BAND_DRAM_OUT)
    # Regime flat_rows on an input interleaved in L1 has a cut of its own (`flat_interleaved_cut`), so it is
    # planned beside the split above and taken where its busiest NEO unpacks fewer operand tiles than that split's
    # folds (or that split does not fit); a pinned split that names it takes it wherever its predicate holds.
    if (
        FLAT_ROWS
        and FLAT_INTERLEAVED
        and not sharded
        and not in_dram
        and not tiled
        and not hw
        and out_config is None
        and regime == REGIME_FOLD_BAND
        and (want is None or REGIME_FLAT_ROWS in want)
    ):
        cut = flat_interleaved_cut(geo, grid, None if own_scheme else scheme)
        q, taken = build(regime, cut) if cut else (None, False)
        if taken and (
            want is not None or not fits or q.flat_lay.units_max * (geo.kh + geo.kw) < _busiest_fold_tiles(p)
        ):
            p, fits = q, True
    if want is not None and fits and split_name(p) != split.replace("_", "-"):
        got = {part.replace("-", "_") for part in split_name(p).split("+")}
        failed = sorted(want - got) or sorted(got - want)
        raise ValueError(
            f"max_pool2d: split {split!r} cannot take the call (it gets {split_name(p)!r}): "
            + "; ".join(
                f"{model_name(name)} needs {_LAYER_PREDICATES[name]}" for name in failed if name in _LAYER_PREDICATES
            )
        )
    if not fits and want is not None:
        raise ValueError(
            f"max_pool2d: split {split!r}: one block's footprint does not fit L1 " f"({p.l1_bytes} > {budget} B)"
        )
    if not fits:
        raise NotImplementedError(
            f"max_pool2d: one block's footprint does not fit L1 ({p.l1_bytes} > {budget} B): regime `column_band` "
            "is deferred"
        )
    assert (
        max(p.tile_bytes * window_batch(p)[1], p.out_tile_bytes * POOLED_DEPTH) * p.block_tiles * plan[1]
        <= RING_MAX_BYTES
    )
    return p


# ---------------------------------------------------------------------------
# The ProgramSpec
# ---------------------------------------------------------------------------


def gather_runs(p: Plan):
    """Whether the program gathers stick runs (GATHER_RUNS): stride 1 along W, the direct fold of sticks (not an [H, W]
    input), and a source page stride equal to the entry stick: an RM band page (the resident shard's pages have the
    same aligned size), or a TILE untilized row of the untilize band."""
    if not GATHER_RUNS or p.geo.sw != 1 or p.separable or p.hw or p.vfirst:
        return False
    if p.tiled:
        return bool(p.untilize_tiles) and p.untilize_tiles * TILE_DIM * p.elem_bytes == p.entry_stick_bytes
    return p.band_page_bytes == p.entry_stick_bytes


def window_batch(p: Plan):
    """(gather elements a batch, window ring depth in elements per NEO) of the program: a window row a batch and two
    batches deep where the reader gathers row-major stick runs (RM_BATCH_MAX), GATHER_ELEMS / WINDOW_DEPTH
    elsewhere. The ring stays within RING_MAX_BYTES."""
    if RM_BATCH_MAX < 1 or not gather_runs(p) or p.tiled:
        return GATHER_ELEMS, WINDOW_DEPTH
    ge = min(p.geo.kw, RM_BATCH_MAX)
    while ge > 1 and 2 * ge * p.block_tiles * p.plan[1] * p.tile_bytes > RING_MAX_BYTES:
        ge -= 1
    return ge, 2 * ge


def fast_gather_only(p: Plan):
    """Whether every block of the program takes the reader's fast gather: row-major stick runs (gather_runs)
    and every core's resident range whole image rows, or empty, so that every window row of a block lies wholly in the
    resident shard or wholly in the band. Elsewhere the reader decides per block (a window row that straddles the
    resident range takes the per-entry gather)."""
    if not gather_runs(p) or p.tiled:
        return False
    w = p.geo.w
    return all(cp.res_hi <= cp.res_lo or (cp.res_lo % w == 0 and cp.res_hi % w == 0) for cp in p.cores)


def create_program_artifacts(input_tensor, output, p: Plan, compute_config, *, neo_mask=None):
    """The ProgramSpec, run args and tensor indices of one max_pool2d dispatch, and the per-call buffers that go between
    the input and the result in generic_op's io list (vrow_in_place: the halo buffer).

    `neo_mask` is a test probe (bit t clear: the writers still drain NEO t's entries but store none of
    them; under pack_in_place NEO t's packer packs none of its rows), so a test can show that every NEO's positions
    came from that NEO. Default: every NEO."""
    if p.flat:  # regime flat_rows: a program of its own (two kernels, no ring)
        return create_flat_rows_artifacts(input_tensor, output, p, compute_config, neo_mask=neo_mask)
    R, C, W = p.plan
    gather_elems, window_depth = window_batch(p)
    assert window_depth % gather_elems == 0, "a gather batch never straddles the window ring's wrap"
    if neo_mask is None:
        neo_mask = (1 << C) - 1
    geo = p.geo
    window_ring = binds_window_ring(p)
    assert window_ring or not unpacks_to_dest(input_tensor.dtype), "no window ring only where none is unpacked to DEST"
    sfpu_cbw = sfpu_thread_block_tiles(p, compute_config)  # 0: the folds on the math thread
    in_place = vrow_in_place(p)
    pip = pack_in_place(p)
    vrows_neo_bytes = VSH_DEPTH * p.vsh_frame_tiles() * p.tile_bytes if in_place else 0
    halo_neo_bytes = vip_halo_tiles(p) * p.tile_bytes if in_place else 0
    extra_io = []  # per-call buffers between the input and the result in generic_op's io list
    halo_addr = halo_epoch = 0
    if in_place:
        words = (C * halo_neo_bytes + HALO_FLAG_BYTES * C) // 4
        cores = ttnn.CoreRangeSet(p.core_set) if not isinstance(p.core_set, ttnn.CoreRangeSet) else p.core_set
        memcfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
        )
        halo = ttnn.allocate_tensor_on_device(
            ttnn.Shape([cores.num_cores(), words]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, input_tensor.device(), memcfg
        )
        extra_io.append(halo)
        halo_addr = int(halo.buffer_address())
        _HALO_EPOCH[0] = (_HALO_EPOCH[0] + 1) & 0xFFFFFF
        halo_epoch = HALO_EPOCH_TAG | _HALO_EPOCH[0]
    rings = (
        [
            E.DataflowBufferSpec(
                unique_id=RING_WINDOW,
                entry_size=p.tile_bytes,
                num_entries=window_depth * p.block_tiles * C,
                data_format_metadata=input_tensor.dtype,
            ),
        ]
        if window_ring
        else []
    ) + (
        []
        if pip
        else [
            E.DataflowBufferSpec(
                unique_id=RING_POOLED,
                entry_size=p.out_tile_bytes,
                num_entries=POOLED_DEPTH * p.block_tiles * C,
                data_format_metadata=output.dtype,
            ),
        ]
    )
    if p.carry:  # the running maxima between DEST sections, float32 (the input's dtype)
        rings.append(
            E.DataflowBufferSpec(
                unique_id=RING_CARRY,
                entry_size=p.tile_bytes,
                num_entries=p.block_tiles * C,
                data_format_metadata=input_tensor.dtype,
            )
        )
    if p.separable:  # the pooled rows, in the input's dtype (they come back through RING_WINDOW)
        rings.append(
            E.DataflowBufferSpec(
                unique_id=RING_HMAX,
                entry_size=p.tile_bytes,
                num_entries=p.hmax_entries * C,
                data_format_metadata=input_tensor.dtype,
            )
        )
    if (
        p.untilize_tiles and not in_place
    ):  # the NEO's footprint tiles in, its untilized tile-rows out (ct tiles a block)
        n_tiles, n_rm = p.untilize_ring_entries()
        rings += [
            E.DataflowBufferSpec(
                unique_id=RING_TILES,
                entry_size=p.tile_bytes,
                num_entries=n_tiles,
                data_format_metadata=input_tensor.dtype,
            ),
            # strided_h: a compute -> compute ring is STRIDED on both sides (intra-Tensix), so a frame is one entry
            E.DataflowBufferSpec(
                unique_id=RING_VROWS,
                entry_size=p.vsh_frame_tiles() * p.tile_bytes,
                num_entries=VSH_DEPTH * C,
                data_format_metadata=input_tensor.dtype,
            )
            if p.vsh
            else E.DataflowBufferSpec(
                unique_id=RING_RM, entry_size=p.tile_bytes, num_entries=n_rm, data_format_metadata=input_tensor.dtype
            ),
        ]

    def pooled_binding(endpoint):  # strided_h: an output row a block; otherwise STRIDED
        if not p.vsh:
            return (E.producer_of if endpoint == E.DFBBinding.EndpointType.PRODUCER else E.consumer_of)(
                RING_POOLED, RING_POOLED
            )
        return E.DFBBinding(
            dfb_spec_name=RING_POOLED,
            accessor_name=RING_POOLED,
            endpoint_type=endpoint,
            access_pattern=E.DFBAccessPattern.BLOCKED,
            block_size=p.block_tiles,
        )

    def rm_binding(endpoint):
        return E.DFBBinding(
            dfb_spec_name=RING_RM,
            accessor_name=RING_RM,
            endpoint_type=endpoint,
            access_pattern=E.DFBAccessPattern.BLOCKED,
            block_size=p.untilize_tiles,
        )

    Endpoint = E.DFBBinding.EndpointType
    defines = {
        **({"SHARED_BAND": "1"} if p.shared_band else {}),
        **({"SEPARABLE": "1"} if p.separable else {}),
        **({"ROW_RUNS": "1"} if p.separable and ROW_RUN_READS else {}),
        **({"CARRY": "1"} if p.carry else {}),
        **({"UNTILIZE": "1"} if p.untilize_tiles and not p.vfirst else {}),
        **({"VFIRST": "1"} if p.vfirst else {}),
        **({"GATHER_RUNS": "1"} if gather_runs(p) else {}),
        **({"FAST_GATHER_ONLY": "1"} if fast_gather_only(p) else {}),
        **({"VIP": "1"} if p.vsh else {}),
        **({"VREUSE": "1"} if vrow_reuse(p) else {}),
        **({"VINPLACE": "1"} if vrow_in_place(p) else {}),
        **({"SFPU_THREAD": "1"} if sfpu_cbw else {}),
        **({"PACK_IN_PLACE": "1"} if pip else {}),
    }
    sep_args = ["h_blocks"] if p.separable else []  # runtime args of separable_fold only
    sep_args += ["untilize_rows"] if p.untilize_tiles and not p.vfirst else []  # and of the untilize band
    sep_args += ["v_rows", "v_j0"] if p.vfirst else []  # and of vertical-first
    compute_args = ["rounds"] + sep_args + (["neo_positions"] if p.vfirst else [])
    # vrow_reuse: the cluster's first output row (image vr_n0, row vr_i0), output rows per NEO and real output rows,
    # so that the NEO finds its V rows' window rows without a division.
    vr_args = ["vr_n0", "vr_i0", "vr_rows", "vr_real"] if vrow_reuse(p) or in_place else []
    compute_args += vr_args
    vip_args = ["vip_rot", "vip_res_lo", "vip_res_hi", "vip_shard_addr"] if in_place else []
    compute_args += vip_args
    halo_args = ["halo_addr", "halo_epoch"] if in_place else []
    compute_args += halo_args
    pip_args = ["pip_out_addr"] if pip else []
    compute_args += pip_args
    band = E.ScratchpadSpec(unique_id=BAND, size_per_node=p.footprint_band())
    tensor_parameters = [
        E.TensorParameter(unique_id="input", spec=input_tensor.spec),
        E.TensorParameter(unique_id="output", spec=output.spec),
    ] + [E.TensorParameter(unique_id=HALO_BUF, spec=t.spec) for t in extra_io]
    plan_ct = {"reader_threads": R, "compute_threads": C, "writer_threads": W}
    block_ct = {
        "block_tiles": p.block_tiles,
        "block_positions": p.block_positions,
        "positions_per_tile": p.positions_per_tile,
        "entry_stick_bytes": p.entry_stick_bytes,
        "num_channel_blocks": p.num_channel_blocks,
        "block_channels": p.block_channels,
        "last_block_channels": p.last_block_channels,
        "elem_bytes": p.elem_bytes,
    }
    reader_ct = {
        **plan_ct,
        **block_ct,
        "gather_elems": gather_elems,
        "window_depth": window_depth,
        "tiled": int(p.tiled),
        "core_channels": p.core_channels,
        "in_page_cols": p.in_page_cols,
        "in_page_bytes": p.in_page_bytes,
        "band_page_bytes": p.band_page_bytes,
        "band_slot_pages": p.band_slot_pages,
        "img_h": geo.h,
        "img_w": geo.w,
        "out_h": geo.h_out,
        "out_w": geo.w_out,
        "kernel_h": geo.kh,
        "kernel_w": geo.kw,
        "stride_h": geo.sh,
        "stride_w": geo.sw,
        "dilation_h": geo.dh,
        "dilation_w": geo.dw,
        "pad_top": geo.top,
        "pad_left": geo.left,
        "row_pitch": p.row_pitch,
        "hw_form": int(p.hw),
        "page_h": p.page_h,
        "page_w": p.page_w,
        "separable": int(p.separable),
        "band_slot_bytes": p.band_slot_bytes(),
        "halo_overlap": int(HALO_OVERLAP),
        "stage_run_rows": p.stage_run_rows,
        "v_slots": p.v_slots,
        "v_shift_reads": int(p.vfirst and vfirst_shift_reads(p)),
        "v_lookahead": VFIRST_LOOKAHEAD,
        "vip_halo_tiles": vip_halo_tiles(p) if in_place else 0,
        "halo_neo_bytes": halo_neo_bytes,
    }
    # Writer runs: the plan's run rows, its page pitch checked against the buffer the program writes.
    run_rows = p.out_run_rows()
    if run_rows > 1:
        assert output.buffer_aligned_page_size() == p.out_page_stride(), (
            output.buffer_aligned_page_size(),
            p.out_page_stride(),
        )
    writer_ct = {
        **plan_ct,
        **block_ct,
        "out_elem_bytes": p.out_elem_bytes,
        "out_entry_stick_bytes": p.out_entry_stick_bytes,
        "out_page_cols": p.out_page_cols,
        "out_page_ch": p.out_page_ch,
        "split_sticks": int(p.splits_sticks()),
        "out_run_rows": run_rows,
        "out_run_whole": int(p.out_run_whole()),
        "neo_mask": int(neo_mask),
    }
    compute_ct = {
        "compute_threads": C,
        "block_tiles": p.block_tiles,
        "num_channel_blocks": p.num_channel_blocks,
        "window_extent": p.fold_extent,
        "row_extent": geo.kw,
        "window_depth": window_depth,
        "fold_group": FOLD_GROUP,
        "carry_reformat": int(p.carry and output.dtype != input_tensor.dtype),
        "untilize_tiles": p.untilize_tiles,
        "v_slots": p.v_slots,
        "vfold_extent": geo.kh,
        "v_block_tiles": sfpu_cbw or p.v_block_tiles,
        "block_positions": p.block_positions,
        "out_w": geo.w_out,
        "v_lookahead": VFIRST_LOOKAHEAD,
        "frame_slots": p.vsh_slots,
        "h_groups": p.h_groups,
        "stride_w": geo.sw,
        "dilation_w": geo.dw,
        "pad_left": geo.left,
        "vsh_depth": VSH_DEPTH,
        "vsh_lookahead": VSH_LOOKAHEAD,
        "img_w_vf": geo.w,
        "real_row_folds": int(VFIRST_REAL_ROW_FOLDS),
        "img_h_vr": geo.h,
        "out_h_vr": geo.h_out,
        "stride_h_vr": geo.sh,
        "pad_top_vr": geo.top,
        "vr_depth": vreuse_depth(p) if vrow_reuse(p) else 0,
        "vr_hist": vreuse_hist(geo),
        "dilation_h_vip": geo.dh,
        "row_pitch_vip": p.row_pitch,
        "vip_halo_tiles": vip_halo_tiles(p) if in_place else 0,
        "vrows_neo_bytes": vrows_neo_bytes,
        "halo_neo_bytes": halo_neo_bytes,
        "neo_mask": int(neo_mask),
    }

    reader = E.KernelSpec(
        unique_id="reader",
        source=str(KERNEL_DIR / "max_pool2d_reader.cpp"),
        hw_config=E.create_reader_datamovement_config(disable_dfb_implicit_sync_for_all=True),
        num_threads=R,
        compiler_options=E.KernelSpec.CompilerOptions(defines=defines),
        dfb_bindings=([E.producer_of(RING_WINDOW, RING_WINDOW)] if window_ring else [])
        + ([E.consumer_of(RING_HMAX, RING_HMAX)] if p.separable else [])
        + ([E.producer_of(RING_TILES, RING_TILES)] if p.untilize_tiles and not in_place else [])
        + ([rm_binding(Endpoint.CONSUMER)] if p.untilize_tiles and not p.vsh else []),
        semaphore_bindings=[E.KernelSpec.SemaphoreBinding(semaphore_spec_name=BAND_READY, accessor_name=BAND_READY)]
        if p.shared_band
        else [],
        scratchpad_bindings=[E.ScratchpadBinding(scratchpad_spec_name=BAND, accessor_name=BAND)],
        # pack_in_place: no writer, and ProgramSpec wants every tensor parameter bound; the reader carries the result's
        # accessor unused (the packer writes the result through the per-call pip_out_addr).
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="input")]
        + ([E.TensorBinding(tensor_parameter_name=HALO_BUF, accessor_name=HALO_BUF)] if in_place else [])
        + ([E.TensorBinding(tensor_parameter_name="output", accessor_name="output")] if pip else []),
        compile_time_args=reader_ct,
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=[
                "p_start",
                "num_positions",
                "rounds",
                "neo_stride",
                "neo_positions",
                "band_blocks",
                "res_lo",
                "res_hi",
                "in_col_off",
                "in_byte_off",
                "in_read_bytes",
            ]
            + sep_args
            + halo_args
        ),
    )
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "max_pool2d_compute.cpp"),
        hw_config=compute_hw_config(
            compute_config,
            input_tensor.dtype,
            untilize=bool(p.untilize_tiles) and not in_place,
            out_dtype=output.dtype,
            window_ring=window_ring,
        ),
        num_threads=C,
        compiler_options=E.KernelSpec.CompilerOptions(defines=defines),
        dfb_bindings=([E.consumer_of(RING_WINDOW, RING_WINDOW)] if window_ring else [])
        + ([] if pip else [pooled_binding(Endpoint.PRODUCER)])
        + ([E.producer_of(RING_HMAX, RING_HMAX)] if p.separable else [])
        + ([E.producer_of(RING_CARRY, RING_CARRY), E.consumer_of(RING_CARRY, RING_CARRY)] if p.carry else [])
        + ([E.consumer_of(RING_TILES, RING_TILES)] if p.untilize_tiles and not in_place else [])
        + ([rm_binding(Endpoint.PRODUCER)] if p.untilize_tiles and not p.vsh else [])
        + (
            [E.producer_of(RING_VROWS, RING_VROWS), E.consumer_of(RING_VROWS, RING_VROWS)]
            if p.vsh and not in_place
            else []
        ),
        scratchpad_bindings=[E.ScratchpadBinding(scratchpad_spec_name=VROWS_PAD, accessor_name=VROWS_PAD)]
        if in_place
        else [],
        semaphore_bindings=[E.KernelSpec.SemaphoreBinding(semaphore_spec_name=VROWS_FULL, accessor_name=VROWS_FULL)]
        if in_place
        else [],
        compile_time_args=compute_ct,
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=compute_args),
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "max_pool2d_writer.cpp"),
        hw_config=E.create_writer_datamovement_config(disable_dfb_implicit_sync_for_all=True),
        num_threads=W,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={**({"POOLED_BLOCKED": "1"} if p.vsh else {}), **({"VIP_ROT": "1"} if in_place else {})}
        ),
        dfb_bindings=[pooled_binding(Endpoint.CONSUMER)],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
        compile_time_args=writer_ct,
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["p_start", "num_positions", "rounds", "neo_stride", "neo_positions", "out_ch_base"]
            + vip_args[:1]
        ),
    )
    kernels = [reader, compute] + ([] if pip else [writer])  # pack_in_place: the packers write the result
    spec = E.ProgramSpec(
        name="max_pool2d",
        kernels=kernels,
        dataflow_buffers=rings,
        scratchpads=[band]
        + (
            [
                E.ScratchpadSpec(
                    unique_id=VROWS_PAD, size_per_node=vrows_neo_bytes * C, data_format_metadata=input_tensor.dtype
                )
            ]
            if in_place
            else []
        ),
        semaphores=([E.SemaphoreSpec(unique_id=BAND_READY, target_nodes=p.core_set)] if p.shared_band else [])
        + ([E.SemaphoreSpec(unique_id=VROWS_FULL, target_nodes=p.core_set)] if in_place else []),
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=[k.unique_id for k in kernels], target_nodes=p.core_set)],
    )

    def per_core(attr):
        return {cp.core: int(getattr(cp, attr)) for cp in p.cores}

    # The core's first channel: the writer finds its output page column and the offset in it from this and
    # `out_page_ch` (its own page column of the op's sharded result, a byte offset into a full-C interleaved page, or
    # the page columns of the caller's shards it spans).
    out_ch_base = {cp.core: int(cp.out_col_off) * p.core_channels for cp in p.cores}

    vr_values = {}
    if vr_args:
        first = {cp.core: divmod(cp.p_start // geo.w_out, geo.h_out) for cp in p.cores}
        vr_values = {
            "vr_n0": {core: int(n) for core, (n, _) in first.items()},
            "vr_i0": {core: int(i) for core, (_, i) in first.items()},
            "vr_rows": {cp.core: int(cp.neo_stride // geo.w_out) for cp in p.cores},
            "vr_real": {cp.core: int(_ceil(cp.num_positions, geo.w_out)) for cp in p.cores},
        }

    vip_values = {}
    if in_place:
        rot = {}
        for cp in p.cores:
            assert cp.v_rows < 256, "vip_rot holds a byte per NEO"
            rot[cp.core] = sum((vip_rot(p, cp, t) if cp.num_positions else 0) << (8 * t) for t in range(C))
        vip_values = {
            "vip_rot": rot,
            "vip_res_lo": per_core("res_lo"),
            "vip_res_hi": per_core("res_hi"),
            "vip_shard_addr": {cp.core: int(input_tensor.buffer_address()) for cp in p.cores},
        }

    halo_values = (
        {"halo_addr": {cp.core: halo_addr for cp in p.cores}, "halo_epoch": {cp.core: halo_epoch for cp in p.cores}}
        if in_place
        else {}
    )
    pip_values = {}
    if pip:  # the cluster's first output row in its result shard, per call (a cached program writes this call's buffer)
        assert output.buffer_aligned_page_size() == p.out_page_stride(), (
            output.buffer_aligned_page_size(),
            p.out_page_stride(),
        )
        pip_values["pip_out_addr"] = {
            cp.core: int(output.buffer_address()) + (pip_row_offset(p, cp) or 0) * p.out_page_stride() for cp in p.cores
        }
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(
                kernel="reader",
                runtime_arg_values={
                    **{
                        name: per_core(name)
                        for name in (
                            "p_start",
                            "num_positions",
                            "rounds",
                            "neo_stride",
                            "neo_positions",
                            "band_blocks",
                            "res_lo",
                            "res_hi",
                            "in_col_off",
                            "in_byte_off",
                            "in_read_bytes",
                            *sep_args,
                        )
                    },
                    **halo_values,
                },
            ),
            E.KernelRunArgs(
                kernel="compute",
                runtime_arg_values={
                    **{
                        name: per_core(name)
                        for name in compute_args
                        if name not in vr_args
                        and name not in vip_args
                        and name not in halo_args
                        and name not in pip_args
                    },
                    **vr_values,
                    **vip_values,
                    **halo_values,
                    **pip_values,
                },
            ),
        ]
        + (
            []
            if pip
            else [
                E.KernelRunArgs(
                    kernel="writer",
                    runtime_arg_values={
                        **{
                            name: per_core(name)
                            for name in ("p_start", "num_positions", "rounds", "neo_stride", "neo_positions")
                        },
                        "out_ch_base": out_ch_base,
                        **({"vip_rot": vip_values["vip_rot"]} if in_place else {}),
                    },
                ),
            ]
        )
    )
    indices = {"input": 0, **{HALO_BUF: 1 + k for k in range(len(extra_io))}, "output": 1 + len(extra_io)}
    return spec, run_args, indices, extra_io


def create_flat_rows_artifacts(input_tensor, output, p: Plan, compute_config, *, neo_mask=None):
    """The ProgramSpec, run args, tensor indices and per-call buffer of regime flat_rows: the reader kernel
    (FLAT_READERS threads: the band's stage-in) and the compute kernel (C NEOs: the band's -inf, then per unit kh
    unpacks of the band, the fold along the tile's rows in DEST, and the unit's real row segments packed straight into
    the result shard). No ring, no scratchpad, no semaphore, no writer: the kernels meet on flag words in the
    per-call buffer (the call's epoch).

    `neo_mask` (a test probe): bit t clear, NEO t's packer packs none of its units into the result."""
    _, C, _ = p.plan
    lay, geo = p.flat_lay, p.geo
    R = lay.readers
    if neo_mask is None:
        neo_mask = (1 << C) - 1
    stick = p.band_page_bytes
    assert output.buffer_aligned_page_size() == stick
    assert p.flat_banks or input_tensor.buffer_aligned_page_size() == stick
    cores = ttnn.CoreRangeSet(p.core_set) if not isinstance(p.core_set, ttnn.CoreRangeSet) else p.core_set
    words = lay.total_bytes // 4
    memcfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
    )
    buf = ttnn.allocate_tensor_on_device(
        ttnn.Shape([cores.num_cores(), words]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, input_tensor.device(), memcfg
    )
    _FLAT_EPOCH[0] = (_FLAT_EPOCH[0] + 1) & 0xFFFFF
    epoch = _FLAT_EPOCH[0] * FLAT_EPOCH_STEP
    shared_ct = {
        "reader_threads": R,
        "compute_threads": C,
        "kernel_h": geo.kh,
        "kernel_w": geo.kw,
        "pitch": lay.pitch,
        "unit_sticks": lay.unit,
        "band_tiles": lay.band_tiles,
        "flags_off": lay.flags,
        "stick_bytes": stick,
    }
    # The stage-in's segments: each shard's core as the kernels address it, the run's L1 address there, where it lands.
    config = input_tensor.memory_config()
    segments = {}
    if p.flat_banks:
        # An interleaved input: one segment a cluster, its pages. In the segment's four args: the first page,
        # the byte offset of the cluster's stick in a page, where the first stick lands, the pages.
        for cp in p.cores:
            first, pages, u = flat_stage_pages(p, cp)
            segments[cp.core] = [(first, cp.in_byte_off, (u * lay.pitch + geo.left) * stick, pages)]
    else:
        shard_cores = ttnn.corerange_to_cores(config.shard_spec.grid, None, True)
        shard_coords = _shard_coords(config.memory_layout, config.shard_spec.grid, shard_cores)
        core_at = dict(zip(shard_coords, shard_cores))
        column_of = {(core.x, core.y): x for (_, x), core in zip(shard_coords, shard_cores)}
        device = input_tensor.device()
        for cp in p.cores:
            segments[cp.core] = []
            for shard, u, rows, first in flat_stage_segments(p, cp):
                at = device.worker_core_from_logical_core(core_at[(shard, column_of[(cp.core.x, cp.core.y)])])
                segments[cp.core].append(
                    (
                        int(at.x) | int(at.y) << 16,
                        int(input_tensor.buffer_address()) + first * stick,
                        (u * lay.pitch + geo.left) * stick,
                        rows,
                    )
                )
    stage_segs = max((len(s) for s in segments.values()), default=0)
    assert stage_segs <= FLAT_STAGE_SEGMENTS
    reader_ct = {**shared_ct, "img_w": geo.w, "stage_segs": stage_segs}
    reader_defines = {}
    if p.flat_banks:  # the reader's stage-in over the L1 banks: a kernel of its own by this define
        reader_ct["in_page_stride"] = int(input_tensor.buffer_aligned_page_size())
        reader_defines["FLAT_BANKS"] = str(p.flat_banks)
        if flat_page_order(p.flat_banks):
            reader_defines["FLAT_PAGE_ORDER"] = "1"
    compute_ct = {
        **shared_ct,
        "fold_group": FOLD_GROUP,
        "img_w": geo.w,
        "out_w": geo.w_out,
        "shard_sticks": p.flat_shard_rows,
        "neo_mask": int(neo_mask),
    }
    # NEO 0 stages rows of its own on some cluster: the compute kernel that does, and pre-folds (a kernel of its own
    # by this define; without it the kernel and its runtime args are the ones of an input with nothing resident).
    neo = neo_staged(p)
    compute_defines = {"FLAT_NEO": "1"} if neo else {}
    shard_h = int(p.output_memory.shard_spec.shape[0])

    def values(fn):
        return {cp.core: int(fn(cp)) for cp in p.cores}

    shared_rt = {
        "flat_addr": values(lambda cp: buf.buffer_address()),
        "flat_epoch": values(lambda cp: epoch),
    }
    compute_rt = {
        **shared_rt,
        "n_units": values(lambda cp: flat_cluster(p, cp)[2]),
        "units_per_neo": values(lambda cp: flat_cluster(p, cp)[3]),
        "out_rows": values(lambda cp: flat_cluster(p, cp)[0]),
        # The cluster's first output stick in its own result shard, per call (a cached program writes this call's buffer).
        "out_addr": values(lambda cp: output.buffer_address() + (cp.p_start % shard_h) * stick),
    }
    if neo:
        # The staging kernel's own: the rows NEO 0 stages (the cluster's shard of the input, the run's first stick
        # there, its first band stick, its rows) and what a unit's operands wait for (`flat_early`).
        compute_rt.update(
            {
                "in_addr": values(lambda cp: input_tensor.buffer_address()),
                "neo_rows": values(lambda cp: flat_neo_run(p, cp)[1]),
                "neo_src": values(lambda cp: flat_neo_run(p, cp)[2]),
                "neo_dst": values(lambda cp: flat_neo_run(p, cp)[0] * lay.pitch + geo.left),
                **{
                    name: values(lambda cp, j=j: flat_early(p, cp)[j])
                    for j, name in enumerate(("early_lo", "early_hi", "wait_lo", "wait_hi"))
                },
            }
        )
    # What a reader thread loads before its first read, as pairs at 8-byte boundaries (a pair is one 64-bit load in the
    # kernel, `arg_pair`): (flat_addr, flat_epoch), then the stage-in's segments.
    reader_rt = {
        **shared_rt,
        # The stage-in's segments, four args each in this order (the reader indexes them): xy, src, dst, rows.
        **{
            f"seg{k}_{name}": values(lambda cp, k=k, j=j: segments[cp.core][k][j] if k < len(segments[cp.core]) else 0)
            for k in range(FLAT_STAGE_SEGMENTS)
            for j, name in enumerate(("xy", "src", "dst", "rows"))
        },
        **{f"reserved{i}": values(lambda cp: 0) for i in range(FLAT_RT_RESERVED)},
    }
    reader = E.KernelSpec(
        unique_id="reader",
        source=str(KERNEL_DIR / "flat_rows_reader.cpp"),
        hw_config=E.create_reader_datamovement_config(disable_dfb_implicit_sync_for_all=True),
        num_threads=R,
        tensor_bindings=[
            E.TensorBinding(tensor_parameter_name="input", accessor_name="input"),
            E.TensorBinding(tensor_parameter_name=FLAT_BUF, accessor_name=FLAT_BUF),
            E.TensorBinding(tensor_parameter_name="output", accessor_name="output"),
        ],
        compile_time_args=reader_ct,
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=list(reader_rt)),
        **({"compiler_options": E.KernelSpec.CompilerOptions(defines=reader_defines)} if reader_defines else {}),
    )
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "flat_rows_compute.cpp"),
        hw_config=compute_hw_config(compute_config, input_tensor.dtype, out_dtype=output.dtype, window_ring=False),
        num_threads=C,
        compile_time_args=compute_ct,
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=list(compute_rt)),
        **({"compiler_options": E.KernelSpec.CompilerOptions(defines=compute_defines)} if compute_defines else {}),
    )
    spec = E.ProgramSpec(
        name="max_pool2d_flat_rows",
        kernels=[reader, compute],
        dataflow_buffers=[],
        scratchpads=[],
        semaphores=[],
        tensor_parameters=[
            E.TensorParameter(unique_id="input", spec=input_tensor.spec),
            E.TensorParameter(unique_id="output", spec=output.spec),
            E.TensorParameter(unique_id=FLAT_BUF, spec=buf.spec),
        ],
        work_units=[E.WorkUnitSpec(name="main", kernels=["reader", "compute"], target_nodes=p.core_set)],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="reader", runtime_arg_values=reader_rt),
            E.KernelRunArgs(kernel="compute", runtime_arg_values=compute_rt),
        ]
    )
    return spec, run_args, {"input": 0, FLAT_BUF: 1, "output": 2}, [buf]

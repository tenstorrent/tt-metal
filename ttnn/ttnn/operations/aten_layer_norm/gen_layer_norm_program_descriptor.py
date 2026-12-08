# SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_layer_norm -- plan selection and ProgramDescriptor (regimes `row_resident`, `width_split_combine`).

Blocking Model (op_design.md): a block is `block_height` tile-rows x `block_width_tiles` tiles, resident on
the core that owns the rows. Every block factor, buffer depth and batching quantum is a field of `Plan` (single
source); CB page counts, kernel arguments and the footprint are derived from the plan, never restated.

`width_split_combine` (sharded inputs): the shard cuts the width, so a *group* of cores shares the same tile-rows.
Every core consumes its own shard in place (CBs backed on the input / output shard), reduces its width slice
with the full-width 1/W, and the group combines mean and variance through its root core: partial tiles are
gathered into `cb_gather` on the root, the root adds them and multicasts the result back (ttnn.Mcast).

Program reuse (BB-07): `build_program()` caches the kernel and CB descriptors per call signature. A repeat call
only refreshes the runtime values (buffer addresses, epsilon), which live in the kernels' common runtime
arguments; the per-core runtime arguments hold the work split only and never change for a signature.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

import ttnn

from ttnn.operations._op_contract import SupportRefusal

KERNEL_DIR = Path(__file__).parent / "kernels"
TILE_DIM = 32

# --- knobs (single sources) --------------------------------------------------------------------------------
L1_BUDGET_BYTES = 1048576  # per-core allowance the model leaves to the op (BB-05)
INPUT_DEPTH_BLOCKS = 1  # blocks of read-ahead in cb_input_tiles
OUTPUT_DEPTH = 2  # cb_output_tiles = OUTPUT_DEPTH x WRITE_BATCH_TILES
WRITE_BATCH_TILES = 4  # output tiles per writer flush
# A float32 input of `row_resident` (TILE, no residual): (output_depth, write_batch_tiles). Its last pass is
# SFPU-bound (0.25 us per tile), so a flush per tile gets every tile on its way as it is packed instead of
# holding three for the fourth; same ring (8 pages). Measured in changelog.md, Refinement 11 (32x32 tiles,
# weight + bias: 44.0 -> 42.8 us).
OUTPUT_WINDOW_FLOAT32 = (8, 1)
# ROW_MAJOR input / output: tile-rows of sticks buffered on each side of the compute kernel (cb_input_sticks in
# front of the tilize, cb_output_sticks behind the untilize). Candidates in order of preference: 2 overlaps the
# NoC transfer of one tile-row with the tilize / untilize of the next; 1 is the minimum (a tile-row is the
# quantum of both helpers). select_plan takes the first that leaves room for one resident tile-row.
STICK_DEPTH_ROWS = (2, 1)
# `affine_broadcast` (row_resident): from this many cores on, weight and bias are read once by an injector core
# and multicast to the others instead of being read by every core. Set from the measurement (Refinement 3,
# changelog; bfloat16, 32 width tiles, weight + bias, device kernel ns, per-core read -> broadcast):
#   DRAM input: 24 cores 25.9 -> 27.0 us (loss), 32 cores 28.9 -> 27.1 (win), 48 cores 38.9 -> 29.6 (win)
#   L1 input:   32 cores 25.2 -> 26.9 us (loss), 40 cores 29.6 -> 26.7 (win), 48 cores 33.8 -> 27.9 (win)
# The broadcast has a fixed cost (two sends, each with its acknowledgements); the per-core read grows with the
# number of cores contending for the same pages, and an L1 input leaves less of that cost hidden behind its
# own (faster) reads. Keyed by where the input lives; the minimum meaningful value is 2 (one receiver).
AFFINE_BROADCAST_MIN_CORES = {ttnn.BufferType.DRAM: 32, ttnn.BufferType.L1: 40}
# Residual pre-add on an interleaved input: x and r are streamed to compute in batches of this many tiles (one
# read barrier per batch, both tensors), RESIDUAL_STREAM_DEPTH batches buffered per stream CB so the reads of
# one batch overlap the add of the previous one. Candidates in order of preference; select_plan takes the first
# that leaves room for one resident tile-row (the sum is the resident block: no second block-sized buffer).
RESIDUAL_BATCH_TILES = (8, 4, 2, 1)
RESIDUAL_STREAM_DEPTH = 2
# `width_split_combine` on an interleaved input (a row too wide for one core): width tiles per core the logical
# split aims for. Fewer tiles per core spread the row over more cores but grow the root's combine (it adds
# (stat_tiles + 1) x group_size tiles per tile-row) and cb_gather on every core. Measured (Refinement 5,
# (1,1,32,16384) bfloat16, weight + bias, fp32 DEST, DRAM, device kernel, one fresh-cache run per value):
#   tiles per core 64 (8 cores) 47.2 us | 32 (16) 30.4 | 16 (32) 24.3 | 8 (64) 28.3 | 5 (103) 35.2
# Development override "group_size"; the grid-fill measurement on many-row tensors is Refinement 7's.
WIDTH_SPLIT_CORE_TILES = 16

# normalize_block: y = ((c * w) * rstd) + b as plain FPU binaries, one pass over the block each, the intermediate
# packed back into cb_centered (True) -- or as one chain fused through DEST (False). Measured: changelog.md,
# Refinement 6. Development override "affine_round_trip".
AFFINE_ROUND_TRIP = True
# normalize_block as ONE pass fused through DEST (`compute_fusion`; Refinement 8): the FPU operations of the round
# trip -- c * w, * rstd, + b -- with the intermediates kept in DEST by DEST reuse instead of packed back into
# cb_centered, so the output streams to the writer from the first tile. Bit-identical to the round trip. The
# bias must be a full-tile operand then (a DEST-reuse operand takes no broadcast): cb_bias_expanded,
# block_width_tiles pages of the bias format, filled once per kernel (expand_bias_block). Taken when a bias is
# present, the data is not float32 (its bias add is the SFPU's), and the buffer fits L1 without shrinking the
# block; otherwise the round trip stays. Development override "affine_fused".
AFFINE_FUSED = False
# `affine_early` (with affine_fused, operands not broadcast): every core reads weight and bias at kernel start
# on the idle writer RISC (NoC1) instead of behind block 0's input reads on the reader, so expand_bias_block
# runs in the shadow of the input read. Development override "affine_early".
AFFINE_EARLY = True
# The round trip of normalize_block in sub-blocks (`double_buffer` / streaming; Refinement 8): the three FPU
# passes (c * w, * rstd, + b) run over this many width tiles of a tile-row at a time, through cb_normalize_window
# (that many pages of the intermediate format), instead of over the whole block in place in cb_centered. The
# first output tiles exist after one sub-block and the DRAM writes are spread over normalize_block instead of
# landing from every core at once behind it. Same operations per tile: bit-identical. Candidates in order of
# preference; select_plan takes the first that is narrower than the row and whose window fits L1 without
# shrinking the block, else 0 = whole-block passes. Measured (changelog.md, Refinement 8; bfloat16, weight +
# bias, device kernel us, whole-block passes -> sub-blocks of 8):
#   fp32 DEST, DRAM: 32x32 tiles 25.3 -> 22.8 | 24x32 22.3 -> 19.6 | 48x32 28.9 -> 26.7 | 72x32 33.8 -> 32.9
#                    8x32 17.3 -> 17.1 | bias only 32x32 22.2 -> 21.0
#   fp32 DEST, L1:   32x32 19.2 -> 17.9 | 72x32 30.7 -> 27.7
#   16-bit DEST:     32x32 21.3 / 20.9 / 22.0 -> 22.7 / 22.4 / 22.4   -- a loss: fp32 DEST only
#   ROW_MAJOR 16x64: 43.6 / 43.3 -> 44.7 / 44.9                       -- a loss: TILE output only
#   sub-blocks of 4: 32x32 23.7 (vs 22.9 at 8, 23.4 at 16); 72x96 (the flagged profile, whose L1 has no room
#                    for 8) 86.0 .. 86.7 -> 88.1 .. 90.7   -- a loss: no fallback below 8
# Development override "normalize_subblock_tiles" (one value; 0 = off; it also lifts the measured-win gate).
NORMALIZE_SUBBLOCK_TILES = (8,)
# `compute_block_size` inside a pass: tiles the streamed passes of the sub-blocked round trip put through one DEST
# window (one CB wait / pop / reserve / push and one DEST hand-over per that many tiles instead of per tile). The
# eltwise chain clamps it to what DEST holds (4 tiles at fp32 DEST, 8 at 16-bit); the plan reduces it to a divisor
# of the sub-block and uses it for the pass into the output only when the row width and the output ring are
# multiples of it (a window is one linear run of pages and must not straddle a ring's end). 1 = per tile.
# Development override "chain_block_tiles".
CHAIN_BLOCK_TILES = 4
# SFPU scope of the variance post-op in row_variance_block / combine_block (`sfpu_tile_scope`): the statistic is
# column 0 of its tile, so the post-op runs on the two faces holding it (VectorMode::C, 16 of 32 vector
# iterations). Development override "stat_column_scope".
STAT_COLUMN_SCOPE = True
# load_block of a TILE input (`trid_double_issue`): tile-rows of a block whose reads are on the wire at once,
# by rolling transaction ids; 1 = one drain-everything barrier per tile-row. Acts only inside a block of several
# tile-rows (the window never crosses a block). Development override "read_trid_depth".
READ_TRID_DEPTH = 1
# Placement of a short line of cores in `row_resident` (`noc_placement`): "row" = the first cores of the grid
# taken row-wise (split_work_to_cores); "diagonal" = core i at (i, i) when the line fits the grid's diagonal
# (num_cores <= min(grid)) and the affine operands are not broadcast (the multicast wants a rectangle); longer
# lines stay row-wise. Development override "core_line" (else, on the exact path, core_line_for() below).
# "reversed" (aten_layer_norm Refinement 6): the grid taken row-wise from its LAST core backwards, so the first cores
# of the work split -- the ones split_work_to_cores gives one tile-row more -- sit in the grid's bottom rows. Measured
# (Blackhole p150b, 110 cores reading an interleaved DRAM input on NoC0, (2, 4096, 640)): a core's first tile-row
# lands at ~5 us in the bottom grid row and ~28 us in the top one, one grid row after the other; the row split put
# its 3-row cores in the top rows, which then ran three rows of math behind a 28 us start.
CORE_LINE_ROW, CORE_LINE_DIAGONAL, CORE_LINE_REVERSED = "row", "diagonal", "reversed"
CORE_LINE = CORE_LINE_ROW


# NoC swap of the grid's right-hand columns (aten_layer_norm Perf 1; perf_experiments/noc_split). Reads come in on NoC0
# and writes go out on NoC1 (the reader / writer defaults); on a full-grid DRAM-bound call the NoC1 writes of the
# grid's right-hand columns congest: their writers end 7-30 us after their compute ((2, 4096, 640) stats=True). The
# cores of the NOC_SWAP_COLUMNS rightmost logical columns swap them (reader NoC1, writer NoC0, dedicated mode): they
# find those links nearly empty and unload the busy ones. Every global mix measured slower (all reads NoC1 / writes
# NoC0: 93.9 us; alternating tiles or batches 70.9-75.1; per DRAM column 69.8-79.6 -- vs 66.0), and 4 columns was the
# best of the position rules (Blackhole p150b, an 11-column grid). The affine broadcast's injector keeps its writer on
# NoC1 (its multicast on NoC0: 71-72 us). Measured (bf16 weight + bias, device kernel us, with the reversed core line;
# same session, swap vs none): (2, 4096, 640) stats=True 56.2-56.9 vs 63.2-63.6, stats=False 50.7-52.1 vs 55.6-55.9;
# k = 2 (2, 320, 64, 64) 46.5-48.8 vs 53.9-54.6; (2, 1024, 1280) one row per core 29.7-30.0 vs 31.0-31.7, float32
# 54.4-55.8 vs 61.1-62.2; (4, 1024, 2048) 89.3-89.9 vs 91.2-92.8 (stats=False flat). (On the whole-page affine
# broadcast that preceded the packed one, one row per core measured slower: the swapped cores' NoC1 reads delayed the
# injector's affine reads -- no longer so.) Development override "noc_swap" (0 = never).
NOC_SWAP_COLUMNS = 4


def noc_swapped(plan, core, injector):
    """Whether `core` (logical) of an exact `row_resident` plan takes the swapped NoCs."""
    if not plan_knob("noc_swap", 1):
        return False
    if not plan.exact_statistics or plan.fill_parts or plan.regime != REGIME_ROW_RESIDENT:
        return False
    return core.x >= plan.grid[0] - NOC_SWAP_COLUMNS and (core.x, core.y) != (injector.x, injector.y)


def core_line_for(plan):
    """The line of an exact `row_resident` plan when no override sets it: "reversed" (device kernel us, row ->
    reversed: (2, 4096, 640) stats=False 64.6 -> 57.5; (2, 1024, 1280), one tile-row per core, 37.4 -> 36.2 / 36.6).
    Refinement 6 kept the row line for the mean / rstd stores with several tile-rows per core ((2, 4096, 640)
    stats=True 65.2 -> 66.8: the right-hand writers' NoC1 congestion); Perf 1's NoC swap of those columns
    (noc_swapped) clears it -- reversed + swap 56.2-56.9 vs row 63.2-63.6 -- and at two rows per core the lines measure
    the same ((4, 1024, 2048) 89.3-91.9 vs 90.2-90.8), so the reversed line is every exact plan's."""
    if "core_line" in PLAN_OVERRIDES or not plan.exact_statistics or plan.exact_split > 1 or plan.fill_parts:
        return plan.core_line
    return CORE_LINE_REVERSED


# Grid fill of `row_resident` (`width_split`, `tensix_all_reduce` lamps; Refinement 7): when the tile_row split
# leaves cores idle (one tile-row per core, fewer tile-rows than cores), the spare cores turn as many tile-rows as
# they can into `width_split_combine` groups of GRID_FILL_GROUP_SIZE cores; the other tile-rows stay one per
# core (a mixed split: two kernel sets in one program, one affine broadcast over both).
# GRID_FILL selects the calls that take it, from the measurement (changelog.md, Refinement 7; device kernel us,
# tile_row split -> mixed split, 110-core grid, DRAM input):
#   no affine:     72x96 tiles 77.5 -> 74.2 | 72x96 16-bit DEST 74.6 -> 71.1 | 72x32 30.1 -> 28.3 | 96x64 68.2 -> 63.9
#   weight only:   72x96 81.9 -> 78.1 | 96x64 68.9 -> 66.6
#   weight + bias: 72x96 86.4 -> 90.6 (median of 5; 86.5 .. 100.6)   -- a loss, and noisy
#   float32 weight 72x32 68.7 -> 60.9 | partial width, no affine 63x32 28.4 -> 26.8
#   L1 input, weight only, 72x32: 26.7 -> 28.3 -- a loss
#   every tile-row on a group (no single rows; 72x96 as 36 groups of 2 / 3): 121.0 / 117.2 vs 85.8 -- a loss
# "no_bias" = DRAM-input calls without a bias and without a residual whose mix keeps single rows; "off" = never;
# "always" = every call the mix can be built for (development: tests and A/B runs).
# Development overrides "grid_fill", "grid_fill_group_size".
GRID_FILL_OFF, GRID_FILL_NO_BIAS, GRID_FILL_ALWAYS = "off", "no_bias", "always"
GRID_FILL = GRID_FILL_NO_BIAS
GRID_FILL_GROUP_SIZE = 2

# `width_split_combine`: one combine kernel (and one multicast object, partitioned into the groups) over every
# group instead of one per group, wherever the groups are the consecutive chunks of one rectangle of cores
# (launch cost per kernel group; changelog.md, Refinement 9). Development override "combine_single_kernel".
COMBINE_SINGLE_KERNEL = True

# `width_split_combine`, the gather of a rendezvous: a share is column 0 of a tile (one value per element row)
# and the root's sum is element-wise, so the combine kernel sends those 32 values instead of the 1024-value
# tile and the root's compute adds them in the tile's first 32 lanes (gen_layer_norm_combine.cpp). Same
# operands, same order: bit-identical. Measured (changelog.md, Refinement 9; device kernel us, tiles -> values):
# WIDTH_SHARDED 1x128 tiles on 32 cores 14.6 -> 10.8 | BLOCK_SHARDED 32x32 tiles on 8x8 cores 25.2 -> 24.0 (with the
# gather's count sent without a write barrier in front of it).
# Development override "compact_gather" (0 = whole tiles).
COMPACT_GATHER = True

# compact_gather, a block of several tile-rows (Refinement 11): the 32 values of every tile-row of a share sit
# side by side in ONE tile (tile-row r in lanes [32 r, 32 r + 32)), so a member sends one NoC write per operand
# instead of one per tile-row and operand, and the root's compute sums one row of tiles and finishes the
# statistic once per block instead of once per tile-row (the sum is lane-wise: same operands, same order,
# bit-identical). A tile holds TILE_DIM tile-rows; taller blocks keep one tile per tile-row.
# Measured in changelog.md, Refinement 11. Development override "packed_gather" (0 = a tile per tile-row).
PACKED_GATHER = True
GATHER_WHOLE_TILES, GATHER_COMPACT, GATHER_PACKED = 0, 1, 2  # the kernels' gather mode

# compact_gather: the combine kernel compacts each tile of a share when compute has pushed it instead of behind
# the whole share (its 32 loads and stores per tile are what the gather waits for: 0.24 us per tile). Measured
# in changelog.md, Refinement 11. Development override "gather_streamed".
GATHER_STREAMED = True

# `width_split_combine` under fp32 DEST: the low part of a mean share (share - hi) goes to the root as the SFPU
# subtract leaves it, without the pass that expanded it to full tiles (the root reads column 0 only, and its
# FPU intake cuts the value exactly as that pass's did). Bit-identical. Development override "share_lo_direct".
SHARE_LO_DIRECT = True


def gather_mode(plan):
    """How a share travels to the root (knobs COMPACT_GATHER, PACKED_GATHER)."""
    if not plan.compact_gather:
        return GATHER_WHOLE_TILES
    packed = plan_knob("packed_gather", PACKED_GATHER) and 1 < plan.block_height <= TILE_DIM
    return GATHER_PACKED if packed else GATHER_COMPACT


# `width_split_combine`, the broadcast of a rendezvous: with the handshake every member signals "ready" to the
# root before each send. The protocol does not need it (a statistic CB holds exactly one block's tiles, a member
# has consumed the previous block's before it produces the share the root waits for, and it never reads the
# landing CB before its receive() returns), but without it -- counter signal, as the affine broadcast -- the
# op measured slower (changelog.md, Refinement 9; device kernel us, with -> without, re-measured with the
# receivers waiting for their absolute round): WIDTH_SHARDED 1x128 tiles on 32 cores 10.4 -> 11.3 |
# BLOCK_SHARDED 32x32 tiles on 8x8 cores 23.7 -> 24.3. Parked on.
# Development override "combine_handshake".
COMBINE_HANDSHAKE = True

# load_block of a TILE input, `row_mean_block` under the read (Refinement 9): the reader pushes a tile-row in
# batches of this many tiles as their reads land (one transaction id per batch; the reads are still all issued
# back to back) and row_mean_block waits for each tile when it reaches it (kernels/gen_layer_norm_streamed_mean.hpp)
# instead of for the whole block -- compute no longer idles through the input read. Same reduce, same order:
# bit-identical. 0 = one barrier and one push per tile-row. Measured (changelog.md, Refinement 9; 32x32 tiles
# on 32 cores, DRAM, device kernel us, one push per tile-row -> batches of 2 / 4 / 8 / 16):
#   float32 (SFPU sum, 7 us of compute for the row), weight + bias: 50.8 -> 46.6 / 46.4 / 47.2 / 48.2
#   bfloat16 (FPU sum, 0.5 us), no affine: 20.6 -> - / 20.75 / 20.97 / 20.6 .. 20.7   -- flat: float32 only
# Development override "input_push_tiles" (it also lifts the float32 gate).
INPUT_PUSH_TILES = 4
# Operand tiles the streamed SFPU row sum of a float32 input adds per SFPU pass (Refinement 11;
# kernels/gen_layer_norm_streamed_mean.hpp, accumulate_dest_tiles): the running sum stays in a register across
# the adds of a pass. Same adds, same order: bit-identical. At most DEST capacity - 1 = 3 under fp32 DEST;
# 1 = one add_binary_tile per tile (the previous sequence). Measured in changelog.md, Refinement 11.
MEAN_ACCUMULATE_TILES = 3
# Block operations of the compute kernel compiled as functions of their own instead of inlined into kernel_main:
# a bit per operation, in the order of the kernel's `BlockOp` (residual_add, row_mean, share_split, combine,
# mean_split, center, square_accumulate, row_variance, weight, normalize, layout). Same statements in the same
# order (outputs bit-identical); only the compiler's code changes. 0 = everything inlined (the previous build).
# Development override "block_ops_outlined". Measured in changelog.md, Refinement 12.
BLOCK_OPS_OUTLINED = 0


def block_ops_outlined():
    return int(plan_knob("block_ops_outlined", BLOCK_OPS_OUTLINED))


# center_block of a float32 input (kernel `center_mode`):
#   2 (CENTER_EXACT, the default) = one pass, c = s - (mean_hi + cut(mean_lo)) with SFPU operations only; mean_lo
#       is read by a column broadcast (split_block loses its expanding pass). Refinement 19: the FPU intake of a
#       second pass cut the partly centred value to its own precision, which loses the spread of a row whose mean
#       is ~1e4 times it (a row near 2e6 with a spread of 100: 0.015 sigma off, 0.003 with the exact centre).
#   1 = two passes (s - mean_hi into cb_centered, then a plain FPU subtract of the expanded mean_lo in place),
#   0 = one chain with a DEST-reuse subtract.
# A bfloat16 input keeps the one chain (0): there s - mean_hi is an FPU result, and that one does NOT read back
# from cb_centered as the DEST-reuse operand does (the outputs change; changelog.md, Refinement 12).
# Development override "center_round_trip" (1 reaches bfloat16 inputs too; 2 there runs as 1).
CENTER_EXACT = 2
CENTER_ROUND_TRIP = CENTER_EXACT


# Tiles per DEST window of center_block: its chain's steps run over this many tiles of a tile-row at a time, so
# the inits a chain of different steps re-issues are paid once per window instead of once per tile (the chain
# clamps the window to what DEST holds; 1 = per tile, the previous form). Same operations per tile: bit-identical.
# Development override "center_window_tiles".
CENTER_WINDOW_TILES = 4
# The same for the chains of split_block (hi / lo of the mean and of a mean share; one tile per tile-row of the
# block). Parked at 1 (per tile): windows of 2 measured flat, windows of 4 slower on a block of 4 tile-rows (the
# share then reaches the combine kernel in one piece and its compaction no longer runs under the split).
# Development override "stat_window_tiles".
STAT_WINDOW_TILES = 1


# The same for the whole-block passes of normalize_block (the round trip where it is not sub-blocked) and for
# weight_block. Development override "pass_window_tiles".
PASS_WINDOW_TILES = 4


# The exact statistics (cb_row_mean, cb_partial_exact) carry a second CB index on the same allocation, without
# the unpack-to-DEST tag: split_block reads hi through it instead of from a copy in cb_row_stat (one pass less per
# split), and center_block reads mean_hi through it. fp32 DEST only. Development override "stat_views".
STAT_VIEWS = True


# Packed gather: the combined statistic is multicast as packed (block_height x 32 values) and unfolded into the
# block's column-0 tiles by every receiver, instead of unfolded by the root and multicast as whole tiles.
# Development override "unfold_at_receiver".
UNFOLD_AT_RECEIVER = True


# float32 tiles the SFPU reads (the row sum, the centre) reach DEST several per unpack-to-DEST hand-over
# (kernels/gen_layer_norm_streamed_mean.hpp, copy_tiles_to_dest) instead of one hand-over per tile. Same values
# in the same DEST slots: bit-identical. Development override "block_unpack" (0 = per tile).
BLOCK_UNPACK = True


def stat_views(fp32_dest_acc_en):
    return bool(plan_knob("stat_views", STAT_VIEWS)) and split_mean(fp32_dest_acc_en)


def center_round_trip(dtype, fp32_dest_acc_en):
    if not split_mean(fp32_dest_acc_en):
        return 0  # 16-bit DEST: one subtract
    return int(
        PLAN_OVERRIDES.get("center_round_trip", CENTER_ROUND_TRIP if exact_input(dtype, fp32_dest_acc_en) else 0)
    )


NOC_TRANSACTION_IDS = 15  # ids a kernel can tag reads with (1 .. NOC_MAX_TRANSACTION_ID)

# Read waves of `row_resident` (Refinement 9): the cores take turns at the input's first block -- core i of the
# work split is in wave i % waves and starts its reads when core i - 1 has its block (a semaphore the reader of
# core i - 1 raises; wave 0 starts at once). Every core issuing every read at once makes the memory serve the
# cores interleaved, so they all get their block at the end of the read and then all write at once (the write
# tail is bound by the memory: 32 x 32 tiles, no affine, 20.7 us; 16.9 with the writes stubbed); in waves the
# same bytes take the same time but the cores finish one wave behind the other, and so do their statistics and
# their writes. {call form: (waves, minimum cores per wave)}, set from the measurement (changelog.md,
# Refinement 9; DRAM, one tile-row per core, device kernel us, 1 wave -> 2 -> 4):
#   no affine:  32x32 tiles 20.65 -> 19.1 -> 18.5 (3: 18.2, 8: 23.0) | 16-bit DEST 16.8 -> 15.3 -> 14.7
#               48x32 24.3 -> 22.7 -> 21.2 | 32x96 50.8 -> 48.9 -> 47.0 | float32 32x32 39.7 -> 38.8 -> 38.2
#   float32, weight + bias: 32x32 46.3 / 46.5 -> 44.8 / 45.2 -> 46.5 | 8x32 (8 cores) 36.5 -> 38.5  -- 2 waves
#               of at least 16 cores
#   not taken (1 wave): weight + bias 32x32 22.3 / 22.7 -> 22.6 / 22.8 -> 23.1; weight only 21.0 -> 21.5 -> 22.1;
#               16-bit DEST weight only 17.6 -> 17.8 -> 18.6; the flagged 72x96 weight + bias 87.0 -> 87.1 -> 87.4
#               (flat); and, although they measured faster once, bias only 20.7 -> 20.0 -> 19.3 and 16-bit DEST
#               weight + bias 21.3 -> 20.7 -> 19.8 (one run each; the affine forms do not agree with each other).
# Development override "read_waves" (one value for every call the reader's plain load_block serves; 1 = off).
READ_WAVES = {"no_affine": (4, 8), "float32_affine": (2, 16)}
# Tiles of its first block a core has received when it hands the turn to the next wave (streamed pushes only: the
# float32 row sum under the read); 0 = the whole block. Development override "wave_release_tiles".
WAVE_RELEASE_TILES = 0
# Cores of a read-wave plan that are in no chain (the last ones of the work split): they read with the first
# wave, so the later waves are smaller than the first. 0 = waves of equal size. Development override
# "wave_free_cores".
WAVE_FREE_CORES = 0

# Tile padding of a partial width: the padding columns of the last width tile are zeroed before compute reads
# it (float32 / bfloat16 lanes only; kernels/gen_layer_norm_padding.hpp) -- by the reader as the tiles of an
# interleaved input land (the row's last tile is read first, so the stores run under the rest of the row), by
# the combine kernel in a resident shard -- so padding that holds inf or NaN never reaches the statistics: what
# the native op returns for such a tensor (Refinement 16). Measured in changelog.md, Refinement 16.
# Development override "sanitize_padding" (0 = the padding is read as it is).
SANITIZE_PADDING = True

# Exact statistics (aten_layer_norm Refinement 1; kernels/gen_layer_norm_exact.hpp): a 16-bit TILE input under
# fp32 DEST in `row_resident` computes its statistics and its output on the SFPU at full fp32 (the matrix unit only
# moves bfloat16 tiles into DEST), per tile-row -- the float32 result rounded once, instead of statistics that pass
# through the matrix unit's 11-bit operands and its aligning adder. It replaces the block schedule's centred copy
# (cb_centered) and the hi / lo statistic CBs by one float32 stats tile per tile-row. Development override
# "exact_statistics" (0 = the engine's FPU statistics).
EXACT_STATISTICS = True
# Pages of the stats CB of the exact path (one float32 tile per tile-row: mean | rstd). 2: the next row's
# statistics may be packed while the current row's output is still being produced.
EXACT_STATS_PAGES = 2
# Output tiles per DEST window of the exact normalize (kernel `exact_normalize_window`): the stats tile and one
# packed affine tile (w / b of EXACT_AFFINE_TILES_PER_PACKED column tiles, built once per kernel) are loaded once per
# window. Clamped to the fp32 DEST slots (4) the stats tile and the affine tile leave, and with an affine operand to
# one packed tile: 2 with weight / bias, 3 without. 1 = per tile. Development override "exact_normalize_window".
EXACT_NORMALIZE_WINDOW = 3
EXACT_AFFINE_TILES_PER_PACKED = 2  # the kernel's affine_tiles_per_packed
# cb_output_tiles of the exact path = EXACT_OUTPUT_DEPTH x WRITE_BATCH_TILES pages (it has the L1 of the dropped
# cb_centered): the normalize no longer stalls on a full ring while the writer's stores compete with the other cores'
# input reads. Measured (Blackhole, bfloat16, weight + bias, device kernel us; depth 2 -> 5 -> 10 -> 15 -> 20):
#   (2, 4096, 640), 110 cores, 2-3 tile-rows each: 66.5 -> 63.4 -> 62.4 -> 63.3 -> 63.5
#   (2, 1024, 1280), 64 cores, 1 tile-row each:    38.9 -> 37.2 -> 37.1 -> 37.1 -> 37.2
# The engine's OUTPUT_DEPTH is the fallback where a row does not fit L1 with it. Development override
# "output_depth" (both paths).
EXACT_OUTPUT_DEPTH = 10
CB_AFFINE_PACKED = 25  # exact_statistics: the packed affine tiles (kernel cb_affine_packed)
# The mean / rstd outputs (aten_layer_norm Refinement 2; Plan.emit_statistics, exact path only): compute packs a
# float32 mean tile and rstd tile per tile-row (column 0, zeros elsewhere) into CB_STATISTICS_OUT; the writer stores
# them as page r of the mean and rstd tensors. EXACT_STATISTICS_OUT_ROWS pairs of pages: 1 is deadlock-free (the
# writer releases a pair behind its own flush, before it waits for that row's output); 2 lets the next row's
# statistics be packed while the writer has not reached the current row yet. Development override
# "exact_statistics_out_rows".
CB_STATISTICS_OUT = 26
STATISTICS_DTYPE = ttnn.float32  # mean / rstd, for every x dtype (torch's GPU semantics)
STATISTICS_OUT_TILES = 2  # pages per tile-row: mean, rstd (the kernels' statistics_out_tiles)
EXACT_STATISTICS_OUT_ROWS = 2


# The exact width split (aten_layer_norm Refinement 6; Plan.exact_split): on the exact path (k = 1, `row_resident`) a
# tile-row's width is cut across a group of cores, each holding a slice of every tile-row of its group. Each core
# reduces its slice to a partial (the slice's mean and M2 per row: two passes, as a whole row), the group exchanges the
# partials (the writer: every member receives all of them) and every member merges them by Chan's parallel update in
# member order (gen_layer_norm_exact.hpp, combine_statistics) -- one rendezvous per tile-row, statistics exact like a
# whole row's. It fills the grid when there are few tile-rows (6 for the 77-token CLIP shapes) and evens out the cores'
# work when the tile-rows do not divide over them.
# EXACT_SPLIT: cores per group, 0 = exact_split_group() chooses, 1 = whole rows. Development override "exact_split".
# ONE_PASS_STATISTICS (aten_layer_norm Refinement 6; exact path, k = 1, whole width tiles; compute kernel
# `one_pass_statistics`): a row's statistics in one pass under its reads -- lane-wise sums of x - K and (x - K)^2, K the
# lane's first element, merged across the row's lanes by Chan's update -- instead of the sum under the reads and a
# second pass for the squared deviations once the row has landed. Development override "one_pass_statistics".
EXACT_SPLIT = 0
ONE_PASS_STATISTICS = False
# The writer releases a row's mean / rstd pages behind the flush of the output batch they precede rather than behind a
# flush of their own (writer kernel `deferred_statistics_pop`). Development override "deferred_statistics_pop".
DEFERRED_STATISTICS_POP = False
EXACT_SPLIT_GRID_SHARE = 2  # split only when tile-rows x this <= the grid's cores
EXACT_SPLIT_MIN_WIDTH_TILES = 16  # ... and a row has at least this many width tiles
EXACT_SPLIT_DEPTH = 2  # row sets of cb_gather (the writer's exchange keeps a group within one row of each other)
# Cores per group at most (the compute kernel sizes its compile-time merge weights by the group: 8 bytes per member of
# TRISC local data). 128 covers a whole Blackhole grid (110 cores) for the widest rows (aten_layer_norm Refinement 7).
EXACT_SPLIT_MAX_GROUP = 128
EXACT_SPLIT_PARTIAL_PAGES = 1  # cb_partial: one float32 partial per tile-row on its way to the exchange
CB_PARTIAL_SPLIT = 12  # the exact split: this slice's partial (compute -> writer); the engine's CB_PARTIAL index
CB_GATHER_SPLIT = 14  # the exact split: the group's partials of a row (every member's writer -> compute)


def exact_split_geometry(tensor_tile_rows, tensor_width_tiles, grid_cores, group):
    """(group, slice_tiles, last_slice_tiles, groups, rows_per_group) of an exact width split into `group` slices:
    no empty slice (the group shrinks to ceil(width / slice)), the groups take consecutive tile-rows."""
    slice_tiles = div_up(tensor_width_tiles, group)
    group = div_up(tensor_width_tiles, slice_tiles)
    last_slice_tiles = tensor_width_tiles - (group - 1) * slice_tiles
    groups = max(1, min(tensor_tile_rows, grid_cores // group))
    rows_per_group = div_up(tensor_tile_rows, groups)
    groups = div_up(tensor_tile_rows, rows_per_group)
    return group, slice_tiles, last_slice_tiles, groups, rows_per_group


def exact_split_group(tensor_tile_rows, tensor_width_tiles, grid_cores):
    """Cores per group of the exact width split (knob EXACT_SPLIT): the forced value, or the cost model's group. A
    core's time is about b x (its slice's tiles) + c x (the group: the exchange writes and the merge grow with it), with
    b ~ c ~ 0.5 us measured (Blackhole, 77-token rows, one tile-row per group: (2, 77, 768) g = 3 / 4 / 8 / 12: 8.3 /
    7.2 / 7.8 / 8.6 us; (2, 77, 1280) g = 4 / 5 / 8 / 14: 9.7 / 9.4 / 9.6 / 11.4; (2, 77, 2048) g = 4 / 8 / 16: 13.7 /
    11.7 / 13.8), so b Wt / g + c g is least at g = sqrt(Wt). Only where the tile-row split leaves at least half the
    grid idle (EXACT_SPLIT_GRID_SHARE) and a row is wide enough for the exchange to pay (EXACT_SPLIT_MIN_WIDTH_TILES):
    with more tile-rows the cores would each read their own affine slice (as many bytes again as the input on
    (2, 1024, 1280): measured no faster, changelog.md) and a group's rendezvous serializes every row."""
    limit = max(1, min(tensor_width_tiles, EXACT_SPLIT_MAX_GROUP, grid_cores // max(1, tensor_tile_rows)))
    forced = int(plan_knob("exact_split", EXACT_SPLIT))
    if forced:
        return max(1, min(forced, tensor_width_tiles, EXACT_SPLIT_MAX_GROUP, grid_cores))
    if tensor_tile_rows * EXACT_SPLIT_GRID_SHARE > grid_cores or tensor_width_tiles < EXACT_SPLIT_MIN_WIDTH_TILES:
        return 1
    return max(1, min(math.isqrt(tensor_width_tiles), limit))


def exact_split_cost(tensor_tile_rows, tensor_width_tiles, grid_cores, group):
    """exact_split_group's cost model, in units of b = c: a group's tile-rows x (its slice's tiles + the group)."""
    group, slice_tiles, _, _, rows_per_group = exact_split_geometry(
        tensor_tile_rows, tensor_width_tiles, grid_cores, group
    )
    return rows_per_group * (slice_tiles + group)


def exact_split_wide_groups(tensor_tile_rows, tensor_width_tiles, grid_cores):
    """Groups to try, best first, for a row too wide for one core's L1 (aten_layer_norm Refinement 7): the split is
    then the only exact plan, whatever the tile-rows. The forced group (knob EXACT_SPLIT) first, then every group of
    2 .. min(Wt, EXACT_SPLIT_MAX_GROUP, grid) by exact_split_cost (ties: fewer cores); the caller takes the first that
    fits L1 -- the cheapest group whose slice one core can hold (sqrt(Wt) for one tile-row where that fits)."""
    limit = max(1, min(tensor_width_tiles, EXACT_SPLIT_MAX_GROUP, grid_cores))
    groups = sorted(
        range(2, limit + 1), key=lambda g: (exact_split_cost(tensor_tile_rows, tensor_width_tiles, grid_cores, g), g)
    )
    forced = int(plan_knob("exact_split", EXACT_SPLIT))
    if 2 <= forced <= limit:
        groups.remove(forced)
        groups.insert(0, forced)
    return groups


def statistics_out_pages():
    """Pages of CB_STATISTICS_OUT (knob EXACT_STATISTICS_OUT_ROWS, at least one pair)."""
    return STATISTICS_OUT_TILES * max(1, int(plan_knob("exact_statistics_out_rows", EXACT_STATISTICS_OUT_ROWS)))


def exact_normalize_window(n_affine, norm_dims=1):
    """Output tiles per DEST window of the exact normalize (knob EXACT_NORMALIZE_WINDOW, clamped). k >= 2 with weight /
    bias: one output tile per window (its own w / b tiles take the slots behind the stats tile)."""
    dest_slots = 4  # fp32 DEST, half sync (the exact path's gate)
    limit = dest_slots - 1 - (1 if n_affine else 0)
    if n_affine:
        limit = min(limit, EXACT_AFFINE_TILES_PER_PACKED)
    if n_affine and norm_dims >= 2:
        limit = 1
    return max(1, min(int(plan_knob("exact_normalize_window", EXACT_NORMALIZE_WINDOW)), limit))


# Development overrides of the plan (tests of multi-row blocks and ragged tails on small shapes). Part of the
# program cache key. Keys: "grid" -> (x, y) compute grid to split over; "block_height" -> upper bound;
# "affine_broadcast_min_cores" -> AFFINE_BROADCAST_MIN_CORES for this call (A/B measurements);
# "regime" -> REGIME_WIDTH_SPLIT_COMBINE selects the logical width split for an interleaved input that would fit
# `row_resident`; "group_size" -> cores per group the logical width split starts its search from.
PLAN_OVERRIDES: dict = {}


def plan_knob(name, default):
    """A plan knob: its module constant, or the development override of the same (lower-case) name."""
    return type(default)(PLAN_OVERRIDES.get(name, default))


REGIME_ROW_RESIDENT = "row_resident"
REGIME_WIDTH_SPLIT_COMBINE = "width_split_combine"

# --- CB indices ----------------------------------------------------------------------------------------------
CB_INPUT_TILES = 0
CB_REDUCE_MASK = 1
CB_WEIGHT = 2
CB_BIAS = 3
CB_ROW_STAT = 4
CB_ROW_SCRATCH = 5
CB_CENTERED = 6
CB_ROW_MEAN = 7  # exact row mean, unpack-to-DEST (fp32 DEST only)
CB_ROW_MEAN_LO = 8  # mean - mean_hi, expanded (fp32 DEST only)
CB_ROW_TAIL = 9  # masked last width tile per tile-row, unpack-to-DEST (float32 input, partial width)
CB_ROW_SUM = 10  # row sum of the full width tiles, unpack-to-DEST (float32 input, partial width, > 1 width tile)
CB_RSTD_IN = 11  # width_split_combine: group rstd as delivered by the root's multicast
CB_PARTIAL = 12  # width_split_combine: this core's share of a statistic, on its way to the root
CB_PARTIAL_EXACT = 13  # width_split_combine, fp32 DEST: exact share of the mean, unpack-to-DEST
CB_GATHER = 14  # width_split_combine: the group's shares, written by every member into the root's copy
CB_COMBINED = 15  # width_split_combine: the group statistic the root multicasts
CB_OUTPUT_TILES = 16
CB_INPUT_STICKS = 17  # ROW_MAJOR input: sticks of one tile-row as the reader delivers them (tile-sized pages)
CB_OUTPUT_STICKS = 18  # ROW_MAJOR output: untilized sticks of one tile-row on their way to the writer
CB_INPUT_STREAM = 19  # residual pre-add: x on its way to the add (stream window, or the input shard itself)
CB_RESIDUAL_STREAM = 20  # residual pre-add: r on its way to the add (stream window, or the residual shard)
CB_BIAS_EXPANDED = 21  # affine_fused: the bias as full tiles, the DEST-reuse operand of normalize_block
CB_NORMALIZE_WINDOW = 22  # normalize sub-blocks: one sub-block of the round trip (normalize_subblock_tiles pages)
CB_ROW_MEAN_FPU = 23  # stat_views: second index on cb_row_mean's allocation, not unpack-to-DEST (an FPU operand)
CB_PARTIAL_EXACT_FPU = 24  # stat_views: the same for cb_partial_exact
STAT_VIEW_OF = {CB_ROW_MEAN: CB_ROW_MEAN_FPU, CB_PARTIAL_EXACT: CB_PARTIAL_EXACT_FPU}
NUM_CIRCULAR_BUFFERS = 64  # length of the per-CB unpack_to_dest_mode vector
MASK_PLACEHOLDER_VALID = TILE_DIM - 1  # mask tile nobody reads (see reduce_mask_valid)

# --- width_split_combine resources ---------------------------------------------------------------------------
SEM_GATHER_PROGRESS = 0  # on the root: shares written into cb_gather so far (cumulative)
SEM_MCAST_BASE = 1  # first semaphore id of the multicast channel (ttnn.Mcast allocates from here)
COMBINED_ROUNDS = 2  # statistics combined per block (mean, variance): lifetimes of cb_combined per block
COMBINE_NOC = ttnn.NOC.NOC_1  # the combine kernel runs in the writer slot (BRISC, NoC1); its multicast uses it

# --- affine_broadcast resources ------------------------------------------------------------------------------
AFFINE_MCAST_PREFIX = "affine_mcast"  # named-argument prefix of the writer's multicast channel
AFFINE_MCAST_NOC = ttnn.NOC.NOC_1  # the writer's NoC (BRISC): the broadcast runs beside the input reads on NoC0
SEM_AFFINE_MCAST_BASE = 0  # row_resident has no other semaphore
AFFINE_INJECTOR_INDEX = 0  # position in the work split of the core that reads the operands and multicasts


class RegimeNotBuilt(SupportRefusal):
    """The call selects a regime of the Blocking Model that is not built yet."""


@dataclass(frozen=True)
class Plan:
    """The plan a call selects (BB-08). Pure function of the call signature and the device grid."""

    regime: str
    block_height: int  # tile-rows per block
    block_width_tiles: int  # width tiles per block (whole row in `row_resident`)
    num_cores: int
    footprint_bytes: int  # per-core L1 of the op's CBs
    max_resident_tile_rows: int
    tensor_tile_rows: int
    tensor_width_tiles: int
    max_core_tile_rows: int
    input_depth_blocks: int
    output_depth: int
    write_batch_tiles: int
    read_batch_tiles: int
    grid: tuple
    # width_split_combine only (defaults describe `row_resident`: no group, rows contiguous in the input CB)
    group_size: int = 1  # cores sharing the same tile-rows
    num_groups: int = 0
    input_row_stride: int = 0  # tile pitch of a tile-row in the shard (= shard width in tiles)
    last_width_tiles: int = 0  # valid width tiles of the group's last member (ragged last shard)
    stat_tiles: int = 1  # tiles a member sends per tile-row for the mean (2 under fp32 DEST: hi + lo)
    # weight / bias are read once (injector core) and multicast to the other cores: `row_resident`, and both
    # parts of a mixed split (the group cores receive the whole row of pages and use their slice of it)
    affine_broadcast: bool = False
    # normalize_block is one pass fused through DEST with the bias pre-expanded into cb_bias_expanded (knob
    # AFFINE_FUSED); affine_early: the writer RISC of every core reads the operands at kernel start and the
    # expansion runs before the first block (knob AFFINE_EARLY).
    affine_fused: bool = False
    affine_early: bool = False
    # The round trip of normalize_block runs in sub-blocks of this many width tiles (knob
    # NORMALIZE_SUBBLOCK_TILES); 0 = every pass covers the whole block.
    normalize_subblock_tiles: int = 0
    # Tiles per DEST window of the streamed passes of the sub-blocked round trip (knob CHAIN_BLOCK_TILES,
    # clamped to the CBs those passes reserve in: the window and the output); 1 = per tile.
    chain_block_tiles: int = 1
    # The last pass of the sub-blocked round trip packs chain_block_tiles tiles per window into the output too:
    # only when every such window is whole and aligned in the output ring.
    output_blocked: bool = False
    # ROW_MAJOR input and output (row_resident only): the reader delivers sticks, compute tilizes them into the
    # resident block and untilizes the result; stick_depth_rows tile-rows of sticks are buffered on each side.
    row_major: bool = False
    stick_depth_rows: int = 0
    # Residual pre-add (residual_add_block): s = x + r is the resident block. residual_batch_tiles: tiles per
    # reader batch of x and r on an interleaved input (0: no residual, or the operands are resident shards).
    residual: bool = False
    residual_batch_tiles: int = 0
    # width_split_combine on an INTERLEAVED input: the groups are a logical width split of the tile-rows; every
    # core reads its width slice through an accessor and the combine kernel writes its slice of the output.
    logical_split: bool = False
    # normalize_block (compute kernel): True = every affine step is a plain FPU binary whose result makes a round
    # trip through L1 (in place in cb_centered); False = one chain fused through DEST (DEST-reuse multiply, SFPU
    # bias add). Knob AFFINE_ROUND_TRIP.
    affine_round_trip: bool = field(default_factory=lambda: plan_knob("affine_round_trip", AFFINE_ROUND_TRIP))
    # SFPU scope of the variance post-op (scale, + epsilon, rsqrt): True = the faces of column 0 only (the
    # statistic lives there), False = the whole tile. Knob STAT_COLUMN_SCOPE.
    stat_column_scope: bool = field(default_factory=lambda: plan_knob("stat_column_scope", STAT_COLUMN_SCOPE))
    # load_block of a TILE input: tile-rows of a block kept on the wire at once by rolling transaction ids
    # (1 = one barrier per tile-row). Knob READ_TRID_DEPTH.
    read_trid_depth: int = field(default_factory=lambda: plan_knob("read_trid_depth", READ_TRID_DEPTH))
    # row_resident: placement of the line of cores, CORE_LINE_ROW or CORE_LINE_DIAGONAL (knob CORE_LINE).
    core_line: str = field(default_factory=lambda: plan_knob("core_line", CORE_LINE))
    # width_split_combine: only column 0 of a share travels to the root (knob COMPACT_GATHER).
    compact_gather: bool = field(default_factory=lambda: plan_knob("compact_gather", COMPACT_GATHER))
    # row_resident: the cores read the input's first block in this many waves, one behind the other (knob
    # READ_WAVES); 1 = every core reads at once.
    read_waves: int = 1
    # Where this plan's work sits in the tensor and on the grid (non-zero only for a part of a mixed split):
    # its first tile-row, and the index of its first core in the grid taken row-wise.
    first_tile_row: int = 0
    first_core: int = 0
    # The exact-statistics path (knob EXACT_STATISTICS; `row_resident` only): no cb_centered, no hi / lo statistic
    # CBs, one float32 stats tile per tile-row (EXACT_STATS_PAGES pages).
    exact_statistics: bool = False
    # The mean / rstd outputs (exact path only): CB_STATISTICS_OUT and the writer's stores of them.
    emit_statistics: bool = False
    # normalized_shape's length k (aten_layer_norm Refinement 5). k >= 2 (exact path only): a "tile-row" of the plan
    # is one group -- the tensor's tiles of one (H, W) matrix (k = 2) or of several whole ones (k >= 3), consecutive
    # in its page order -- so tensor_tile_rows counts groups and block_width_tiles is a group's tiles (group_geometry).
    norm_dims: int = 1
    # The exact width split (aten_layer_norm Refinement 6, knob EXACT_SPLIT): cores sharing each tile-row, every one a
    # slice of block_width_tiles tiles (the last one split_last_tiles); 1 = whole rows. split_groups groups of
    # exact_split cores, each taking max_core_tile_rows consecutive tile-rows (the last group fewer).
    exact_split: int = 1
    split_last_tiles: int = 0
    split_groups: int = 0
    # Grid fill (knob GRID_FILL_GROUP_SIZE): the mixed split's two parts, each a complete Plan of its own cores --
    # (`row_resident` part: one tile-row per core, `width_split_combine` part: one tile-row per group). Empty =
    # the plan is not mixed. On a mixed plan the fields above describe the split as a whole (num_cores, the
    # larger footprint) and the `row_resident` part's block.
    fill_parts: tuple = ()


def div_up(numerator, denominator):
    return -(-int(numerator) // int(denominator))


def round_up(value, multiple):
    return div_up(value, multiple) * int(multiple)


def tensor_geometry(shape, norm_dims=1):
    """(W, H, num_images, tensor_tile_rows, tensor_width_tiles, partial_width) of a logical shape. `norm_dims` >= 2
    (aten_layer_norm Refinement 5): the plan's "tile-rows" are the groups and its width tiles a group's tiles
    (group_geometry); W, H, num_images and partial_width keep their meaning (the matrices' padding)."""
    shape = [int(d) for d in shape]
    width = shape[-1]
    height = shape[-2] if len(shape) >= 2 else 1
    num_images = 1
    for d in shape[:-2]:
        num_images *= d
    tensor_tile_rows = num_images * div_up(height, TILE_DIM)  # per-image tile padding
    tensor_width_tiles = div_up(width, TILE_DIM)
    if norm_dims >= 2:
        tensor_tile_rows, tensor_width_tiles = group_geometry(shape, norm_dims)[:2]
    return width, height, num_images, tensor_tile_rows, tensor_width_tiles, width % TILE_DIM


def group_geometry(shape, norm_dims):
    """(num_groups, group_tiles, matrix_width_tiles, elements) of normalized_shape = shape[-k:], k = norm_dims >= 2
    (aten_layer_norm Refinement 5). A group is prod(shape[-k:-2]) whole (H, W) matrices of x, each Ht x Wt tiles in
    the tensor's tile order, one after the other: group g is the tiles [g * group_tiles, (g + 1) * group_tiles) --
    one contiguous run of pages, like a tile-row. `elements` = N, the divisor of mean and variance."""
    shape = [int(d) for d in shape]
    k = int(norm_dims)
    assert 2 <= k <= len(shape)
    matrices = math.prod(shape[len(shape) - k : -2])
    matrix_width_tiles = div_up(shape[-1], TILE_DIM)
    group_tiles = matrices * div_up(shape[-2], TILE_DIM) * matrix_width_tiles
    return math.prod(shape[: len(shape) - k]), group_tiles, matrix_width_tiles, math.prod(shape[len(shape) - k :])


def group_elements(shape, norm_dims):
    """N, the elements of one group: W for k = 1, prod(normalized_shape) otherwise."""
    return int(shape[-1]) if norm_dims < 2 else group_geometry(shape, norm_dims)[3]


def group_width_tiles(shape, norm_dims):
    """The compute kernel's `group_width_tiles`: Wt of the matrices of a group of k >= 2 dims, 0 for k = 1."""
    return 0 if norm_dims < 2 else group_geometry(shape, norm_dims)[2]


def mid_dtype(fp32_dest_acc_en):
    """Format of every compute-produced intermediate."""
    return ttnn.float32 if fp32_dest_acc_en else ttnn.bfloat16


def reduce_mask_dtype(block_dtype):
    """Format of the 0/1 mask tile of the partial-width mean: the resident block's (resident_dtype). The reduce
    helper folds the last width tile as srcA x mask (srcB) under ONE data-format configuration, taken from the
    input CB (reduce_helpers_compute.inl, fold_partial_last), so the mask must carry that CB's format."""
    return block_dtype


def resident_dtype(dtype, residual, resident_shard=False, fp32_dest_acc_en=False, row_major=False):
    """Format of the resident block (cb_input_tiles): the input's -- except the sum s = x + r where the block is
    compute's own allocation and not the tensor's data, which keeps the bits the input's format would round off:
      bfloat8_b input: bfloat16, so the sum is not rounded to 7 bits under a shared exponent before the
        statistics read it (Refinement 16: the native op's test of this form asks for PCC 0.9999; a block-float
        sum measured 0.99988, the native op 0.99992).
      bfloat16 TILE input under fp32 DEST: float32. The sum of two 8-bit mantissas needs 9 bits or more, and a
        row whose mean is large against its spread loses the spread in a bfloat16 sum (Refinement 19: x and r
        near 5000 with a spread of 64 measured PCC 0.985; the native op's test asks for atol 0.025). The block
        stays an FPU operand: its intake keeps more bits than the sum has.
    On resident shards the sum is packed into the output shard and keeps its format; a ROW_MAJOR input is tilized
    into and untilized out of the block in its own format."""
    if not residual or resident_shard:
        return dtype
    if dtype == ttnn.bfloat8_b:
        return ttnn.bfloat16
    if dtype == ttnn.bfloat16 and fp32_dest_acc_en and not row_major:
        return ttnn.float32
    return dtype


def bias_valid_columns(dtype, has_bias, partial_width):
    """Valid columns of the last width tile when the bias lanes past them must be zeroed at load, else 0: a
    block-float output shares one exponent per row of 16 values, and its padding columns carry the bias."""
    return partial_width if (dtype == ttnn.bfloat8_b and has_bias) else 0


def exact_input(dtype, fp32_dest_acc_en):
    """The input CB is unpack-to-DEST: a float32 input is cut to 11 significant bits by any FPU intake, so the
    statistics read it through the SFPU instead (compute kernel, `exact_input`). fp32 DEST only: with a 16-bit
    DEST (Refinement 14) the caller asked for 16-bit intermediates, and a float32 input takes the path of a
    bfloat16 input -- its tiles are FPU operands, converted by the unpacker; only the CB formats differ."""
    return dtype == ttnn.float32 and bool(fp32_dest_acc_en)


def truncated_intakes(dtype, fp32_dest_acc_en, weight_dtype):
    """Operands of more than 11 significant bits that the FPU multiplies of normalize_block take in (an intake
    truncates to 11): of a float32 block the centred value and rstd, and with a weight the product so far and
    the weight itself when it is float32. The compute kernel scales rstd by the mean loss of that many
    truncations (kernel: `truncated_intakes`). 0: nothing is truncated (a 16-bit block)."""
    if not exact_input(dtype, fp32_dest_acc_en):
        return 0
    if weight_dtype is None:
        return 2
    return 4 if weight_dtype == ttnn.float32 else 3


def exact_statistics(dtype, fp32_dest_acc_en, row_major=False, residual=False, partial_width=0, affine_dtype=None):
    """The exact-statistics path (knob EXACT_STATISTICS) applies: a bfloat16 or float32 TILE input under fp32 DEST,
    no residual, weight / bias (if any) in the input's format (the packed affine tiles are copied into DEST under
    the input's unpack configuration). A float32 input (aten_layer_norm Refinement 4) reaches DEST through
    unpack-to-DEST -- x, weight and bias, the packed affine tiles (exact_affine_unpack_to_dest_cbs) -- so it is never
    a matrix-unit operand either. Any width (aten_layer_norm Refinement 3): the padding columns of a partial last
    width tile are dropped by selection in DEST (gen_layer_norm_exact.hpp), so this path needs neither the reader's
    padding sanitization nor a mask tile (sanitize_columns, reduce_mask_valid). The regime must be `row_resident`
    (select_plan)."""
    return bool(
        plan_knob("exact_statistics", EXACT_STATISTICS)
        and dtype in (ttnn.bfloat16, ttnn.float32)
        and affine_dtype in (None, dtype)
        and fp32_dest_acc_en
        and not row_major
        and not residual
    )


def split_mean(fp32_dest_acc_en):
    """The row mean is subtracted as mean_hi + mean_lo (compute kernel, `split_mean`): fp32 DEST only."""
    return bool(fp32_dest_acc_en)


def row_stat_cbs(dtype, fp32_dest_acc_en, block_width_tiles, partial_width):
    """Indices of the per-tile-row statistic CBs (block_height pages of mid_format each). Single source of the
    CB list, the footprint and the unpack-to-DEST tags."""
    cbs = [CB_ROW_STAT, CB_ROW_SCRATCH]
    if split_mean(fp32_dest_acc_en):
        cbs += [CB_ROW_MEAN, CB_ROW_MEAN_LO]
        if exact_input(dtype, fp32_dest_acc_en) and partial_width:
            cbs.append(CB_ROW_TAIL)
            if block_width_tiles > 1:
                cbs.append(CB_ROW_SUM)
    return cbs


def unpack_to_dest_cbs(dtype, fp32_dest_acc_en, residual_dtype=None):
    """CBs the compute kernel reloads into DEST at full fp32 (never an FPU operand). `residual_dtype`: the
    residual's own format when it differs from the input's (None: the input's) -- the tag is a property of a
    float32 CB, so a 16-bit or block-float residual of a float32 input reaches DEST through the plain unpack."""
    if not split_mean(fp32_dest_acc_en):
        return []
    tagged = [CB_ROW_MEAN, CB_PARTIAL_EXACT]
    if exact_input(dtype, fp32_dest_acc_en):
        # cb_input_sticks: the lossless tilize of a float32 ROW_MAJOR input unpacks its sticks straight to DEST.
        # The residual streams: x and r meet in DEST (SFPU add), so a float32 sum keeps every bit it can.
        tagged += [CB_INPUT_TILES, CB_ROW_TAIL, CB_ROW_SUM, CB_INPUT_STICKS, CB_INPUT_STREAM]
        if residual_dtype in (None, ttnn.float32):
            tagged.append(CB_RESIDUAL_STREAM)
    return tagged


def exact_affine_unpack_to_dest_cbs(dtype, fp32_dest_acc_en, exact):
    """The exact path's affine CBs a float32 input adds to unpack_to_dest_cbs (aten_layer_norm Refinement 4):
    weight and bias reach DEST by a row broadcast, which a float32 operand only survives through unpack-to-DEST (its
    srcB broadcast keeps 11 significant bits; Blackhole's unpack-to-DEST row broadcast moves all 32 bits), and the
    packed affine tiles by a copy. On this path they are read by nothing else (pack_affine, row_normalize)."""
    if exact and exact_input(dtype, fp32_dest_acc_en):
        return [CB_WEIGHT, CB_BIAS, CB_AFFINE_PACKED]
    return []


def reduce_mask_valid(dtype, fp32_dest_acc_en, partial_width, exact=False):
    """Valid columns of the mask tile the reader prepares; 0 = no mask tile. An aligned float32 input still
    gets one: the SFPU reduce waits for its scaler operand (one tile) without reading it. `exact`: the
    exact-statistics path, which selects around the padding in DEST and reads no mask."""
    if exact:
        return 0
    if partial_width:
        return partial_width
    return MASK_PLACEHOLDER_VALID if exact_input(dtype, fp32_dest_acc_en) else 0


@dataclass(frozen=True)
class ShardGeometry:
    """How a WIDTH_SHARDED / BLOCK_SHARDED tile tensor lies on the cores. Shard `i` (row-major over the shard
    grid) is on `cores[i]`, the shard spec's cores taken in its orientation. A group = the shards of one
    shard-grid row = the cores sharing the same tile-rows; `groups[g][m]` is member `m` (width slice `m`)."""

    shard_height_tiles: int
    shard_width_tiles: int
    num_groups: int
    group_size: int
    last_width_tiles: int
    groups: tuple  # ((x, y) per member) per group

    def plan_key(self):
        return (
            self.shard_height_tiles,
            self.shard_width_tiles,
            self.num_groups,
            self.group_size,
            self.last_width_tiles,
        )


def shard_geometry(input_tensor):
    """ShardGeometry of a sharded input, or None for an interleaved one. Raises ValueError for a shard spec
    that does not cover the tensor."""
    memory_config = input_tensor.memory_config()
    if memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return None
    spec = memory_config.shard_spec
    _, _, _, tensor_tile_rows, tensor_width_tiles, _ = tensor_geometry(input_tensor.shape)
    shard_h, shard_w = int(spec.shape[0]), int(spec.shape[1])
    if shard_h % TILE_DIM or shard_w % TILE_DIM:
        raise ValueError(f"gen_layer_norm: shard shape {[shard_h, shard_w]} is not a multiple of the tile")
    shard_height_tiles, shard_width_tiles = shard_h // TILE_DIM, shard_w // TILE_DIM
    group_size = div_up(tensor_width_tiles, shard_width_tiles)
    if memory_config.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        num_groups = 1
        if shard_height_tiles < tensor_tile_rows:
            raise ValueError("gen_layer_norm: a WIDTH_SHARDED shard must hold every row of the tensor")
    else:
        num_groups = div_up(tensor_tile_rows, shard_height_tiles)
    row_wise = spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
    cores = ttnn.corerange_to_cores(spec.grid, None, row_wise)
    if len(cores) < num_groups * group_size:
        raise ValueError(
            f"gen_layer_norm: the shard grid has {len(cores)} cores, the tensor needs {num_groups * group_size} shards"
        )
    groups = tuple(
        tuple((cores[g * group_size + m].x, cores[g * group_size + m].y) for m in range(group_size))
        for g in range(num_groups)
    )
    return ShardGeometry(
        shard_height_tiles=shard_height_tiles,
        shard_width_tiles=shard_width_tiles,
        num_groups=num_groups,
        group_size=group_size,
        last_width_tiles=tensor_width_tiles - (group_size - 1) * shard_width_tiles,
        groups=groups,
    )


def stat_tiles(fp32_dest_acc_en):
    """Tiles a member sends to the root per tile-row for the mean. Under fp32 DEST the share has more bits than
    the root's FPU add takes in, so it travels as hi (what an FPU operand keeps) + lo (the rest)."""
    return 2 if split_mean(fp32_dest_acc_en) else 1


def width_split_row_stat_pages(dtype, fp32_dest_acc_en, last_width_tiles, partial_width):
    """{CB index: pages per block_height} of the per-tile-row CBs of `width_split_combine`, cb_gather excluded.
    Allocated identically on every core (the multicast and the gather address the same CB on another core)."""
    pages = {index: 1 for index in row_stat_cbs(dtype, fp32_dest_acc_en, last_width_tiles, partial_width)}
    # Lifetimes per block: the mean share (stat_tiles per tile-row), then the variance share. Sized so a block
    # is exactly one ring cycle: the combine kernel reads a round's tiles as one contiguous run.
    pages[CB_PARTIAL] = stat_tiles(fp32_dest_acc_en) + 1
    pages[CB_COMBINED] = COMBINED_ROUNDS
    pages[CB_RSTD_IN] = 1
    if split_mean(fp32_dest_acc_en):
        pages[CB_PARTIAL_EXACT] = 1
    return pages


def width_split_footprint_terms(
    block_width_tiles,
    mid_tile,
    aff_tile,
    n_affine,
    mask_tile,
    n_row_pages,
    gather_row,
    in_tile=0,
    stream_tiles=0,
    stream_bytes=0,
    resident_tile=None,
):
    """(row_bytes, fixed_bytes) of `width_split_combine` (l1_ledger.md). Sharded input: the shards are the
    tensors' own L1 (in_tile = 0, stream_tiles = 0). Logical split of an interleaved input: cb_input_tiles is an
    allocation (in_tile per resident tile), `stream_tiles` input-format pages are the output window and
    `stream_bytes` the residual streams."""
    # cb_centered + statistics + cb_gather (+ the resident input slice)
    resident_tile = in_tile if resident_tile is None else resident_tile  # (resident_dtype)
    row_bytes = (block_width_tiles + n_row_pages + gather_row) * mid_tile + block_width_tiles * resident_tile
    fixed_bytes = block_width_tiles * aff_tile * n_affine + mask_tile + stream_tiles * in_tile + stream_bytes
    return row_bytes, fixed_bytes


def residual_batch_candidates(residual, block_width_tiles):
    """Reader batch sizes (tiles of x and of r per barrier) to try, best first; (0,) without a streamed residual."""
    if not residual:
        return (0,)
    return tuple(dict.fromkeys(min(batch, block_width_tiles) for batch in RESIDUAL_BATCH_TILES))


def residual_stream_bytes(residual_batch_tiles, in_tile, residual_tile, row_major=False):
    """Bytes of the residual stream CBs together: x in the input's format, r in its own. A ROW_MAJOR input has
    no stream of x (its sticks are tilized into the resident block and r is added to it in place)."""
    return RESIDUAL_STREAM_DEPTH * residual_batch_tiles * ((0 if row_major else in_tile) + residual_tile)


def footprint_terms(
    block_width_tiles,
    in_tile,
    mid_tile,
    aff_tile,
    n_affine,
    mask_tile,
    plan_knobs,
    n_row_stat,
    input_stick_tiles=0,
    stream_bytes=0,
    resident_tile=None,
    exact=False,
    statistics=False,
    packed_affine=True,
):
    """(row_bytes, fixed_bytes) of l1_ledger.md. In front of the resident block: `input_stick_tiles` input-format
    pages of cb_input_sticks (ROW_MAJOR), or `stream_bytes` of the two residual streams. `exact`: the
    exact-statistics path -- no cb_centered and no per-tile-row statistic CBs, EXACT_STATS_PAGES stats tiles.
    `statistics` (exact only): the mean / rstd outputs' CB_STATISTICS_OUT. `packed_affine` (exact only): the packed
    affine tiles exist (k = 1; a group of k >= 2 dims reads its weight / bias tiles as they are)."""
    input_depth_blocks, output_depth, write_batch_tiles = plan_knobs
    resident_tile = in_tile if resident_tile is None else resident_tile  # (resident_dtype)
    if exact:
        row_bytes = block_width_tiles * input_depth_blocks * resident_tile
    else:
        row_bytes = block_width_tiles * (input_depth_blocks * resident_tile + mid_tile) + n_row_stat * mid_tile
    fixed_bytes = (
        block_width_tiles * aff_tile * n_affine
        + (output_depth * write_batch_tiles + input_stick_tiles) * in_tile
        + stream_bytes
        + mask_tile
        + (EXACT_STATS_PAGES * mid_tile if exact else 0)
        + (
            div_up(block_width_tiles, EXACT_AFFINE_TILES_PER_PACKED) * aff_tile
            if exact and n_affine and packed_affine
            else 0
        )
        + (statistics_out_pages() * ttnn.tile_size(STATISTICS_DTYPE) if exact and statistics else 0)
    )
    return row_bytes, fixed_bytes


def _select_width_split_plan(
    shard, dtype, fp32_dest_acc_en, affine_dtype, n_affine, grid_xy, geometry, residual=False
) -> Plan:
    """`width_split_combine` on a sharded input: one block = the whole resident shard, clamped only by L1
    (the root's gather buffer grows with group_size x block_height)."""
    _, _, _, tensor_tile_rows, tensor_width_tiles, partial_width = geometry
    shard_height_tiles, shard_width_tiles, num_groups, group_size, last_width_tiles = shard
    mid_tile = ttnn.tile_size(mid_dtype(fp32_dest_acc_en))
    aff_tile = ttnn.tile_size(affine_dtype) if n_affine else 0
    mask_tile = ttnn.tile_size(reduce_mask_dtype(dtype))
    n_row_pages = sum(width_split_row_stat_pages(dtype, fp32_dest_acc_en, last_width_tiles, partial_width).values())
    gather_row = stat_tiles(fp32_dest_acc_en) * group_size
    row_bytes, fixed_bytes = width_split_footprint_terms(
        shard_width_tiles, mid_tile, aff_tile, n_affine, mask_tile, n_row_pages, gather_row
    )
    max_resident_tile_rows = (L1_BUDGET_BYTES - fixed_bytes) // row_bytes if fixed_bytes <= L1_BUDGET_BYTES else 0
    max_core_tile_rows = min(shard_height_tiles, tensor_tile_rows)
    block_height = min(max_core_tile_rows, max_resident_tile_rows)
    if "block_height" in PLAN_OVERRIDES and block_height:
        block_height = max(1, min(block_height, int(PLAN_OVERRIDES["block_height"])))
    return Plan(
        regime=REGIME_WIDTH_SPLIT_COMBINE,
        block_height=block_height,
        block_width_tiles=shard_width_tiles,
        num_cores=num_groups * group_size,
        footprint_bytes=block_height * row_bytes + fixed_bytes if block_height else 0,
        max_resident_tile_rows=max_resident_tile_rows,
        tensor_tile_rows=tensor_tile_rows,
        tensor_width_tiles=tensor_width_tiles,
        max_core_tile_rows=max_core_tile_rows,
        input_depth_blocks=INPUT_DEPTH_BLOCKS,
        output_depth=plan_knob("output_depth", OUTPUT_DEPTH),
        write_batch_tiles=plan_knob("write_batch_tiles", WRITE_BATCH_TILES),
        read_batch_tiles=shard_width_tiles,
        grid=tuple(grid_xy),
        group_size=group_size,
        num_groups=num_groups,
        input_row_stride=shard_width_tiles,
        last_width_tiles=last_width_tiles,
        stat_tiles=stat_tiles(fp32_dest_acc_en),
        residual=bool(residual),  # x and r are resident shards, the sum goes into the output shard: no new L1
    )


def _select_logical_split_plan(
    dtype,
    fp32_dest_acc_en,
    affine_dtype,
    n_affine,
    grid_xy,
    geometry,
    residual,
    group_size_target=None,
    core_budget=None,
    first_tile_row=0,
    first_core=0,
    residual_dtype=None,
    row_major=False,
) -> Plan:
    """`width_split_combine` on an interleaved input: the tile-rows are cut into `group_size` width slices of
    `block_width_tiles` tiles, one per core (the last one may be narrower); the cores of a group share the same
    tile-rows and combine their statistics exactly as the shards of a sharded input do. group_size starts at
    ceil(width / WIDTH_SPLIT_CORE_TILES) and moves to the nearest value whose footprint leaves one resident
    tile-row; the groups then take as many of the grid's cores as there are tile-rows to give them.
    As a part of a mixed split (grid fill): `geometry` holds the part's tile-rows, `group_size_target` its group
    size, `core_budget` the cores it may take, `first_tile_row` / `first_core` where it sits.
    `row_major`: the input and output are ROW_MAJOR -- every core reads and writes its width slice of the
    sticks (stick_depth_rows tile-rows of them buffered on each side) and normalizes back into its resident
    slice, as in `row_resident`; there is no output window."""
    _, _, _, tensor_tile_rows, tensor_width_tiles, partial_width = geometry
    grid_cores = grid_xy[0] * grid_xy[1] if core_budget is None else int(core_budget)
    in_tile = ttnn.tile_size(dtype)
    residual_tile = ttnn.tile_size(residual_dtype) if residual_dtype is not None else in_tile
    resident_tile = ttnn.tile_size(resident_dtype(dtype, residual, False, fp32_dest_acc_en, row_major))
    mid_tile = ttnn.tile_size(mid_dtype(fp32_dest_acc_en))
    aff_tile = ttnn.tile_size(affine_dtype) if n_affine else 0
    mask_tile = ttnn.tile_size(reduce_mask_dtype(resident_dtype(dtype, residual, False, fp32_dest_acc_en, row_major)))

    def fit(group_size):
        """(max_resident_tile_rows, row_bytes, fixed_bytes, block_width_tiles, group_size, last, batch, sticks)."""
        block_width_tiles = div_up(tensor_width_tiles, group_size)
        group_size = div_up(tensor_width_tiles, block_width_tiles)  # no empty slice
        last_width_tiles = tensor_width_tiles - (group_size - 1) * block_width_tiles
        n_row_pages = sum(width_split_row_stat_pages(dtype, fp32_dest_acc_en, last_width_tiles, partial_width).values())
        fronts = [
            (stick_depth_rows, batch)
            for stick_depth_rows in (STICK_DEPTH_ROWS if row_major else (0,))
            for batch in residual_batch_candidates(residual, block_width_tiles)
        ]
        for stick_depth_rows, batch in fronts:
            # Input-format pages beside the resident slice: the output window, or (ROW_MAJOR) both stick CBs.
            stream_tiles = (
                2 * stick_depth_rows * block_width_tiles
                if row_major
                else plan_knob("output_depth", OUTPUT_DEPTH) * plan_knob("write_batch_tiles", WRITE_BATCH_TILES)
            )
            row_bytes, fixed_bytes = width_split_footprint_terms(
                block_width_tiles,
                mid_tile,
                aff_tile,
                n_affine,
                mask_tile,
                n_row_pages,
                stat_tiles(fp32_dest_acc_en) * group_size,
                in_tile=in_tile,
                stream_tiles=stream_tiles,
                stream_bytes=residual_stream_bytes(batch, in_tile, residual_tile, row_major),
                resident_tile=resident_tile,
            )
            rows = (L1_BUDGET_BYTES - fixed_bytes) // row_bytes if fixed_bytes <= L1_BUDGET_BYTES else 0
            if rows >= 1:
                break
        return rows, row_bytes, fixed_bytes, block_width_tiles, group_size, last_width_tiles, batch, stick_depth_rows

    max_group = min(grid_cores, tensor_width_tiles)
    if group_size_target is None:
        group_size_target = PLAN_OVERRIDES.get("group_size", div_up(tensor_width_tiles, WIDTH_SPLIT_CORE_TILES))
    target = int(group_size_target)
    target = max(2, min(target, max_group))
    chosen = None
    for group_size in list(range(target, max_group + 1)) + list(range(target - 1, 1, -1)):
        candidate = fit(group_size)
        if candidate[0] >= 1:
            chosen = candidate
            break
    if chosen is None:  # no split of the row fits: require_built() refuses the call
        return Plan(
            regime=REGIME_WIDTH_SPLIT_COMBINE,
            block_height=0,
            block_width_tiles=tensor_width_tiles,
            num_cores=0,
            footprint_bytes=0,
            max_resident_tile_rows=0,
            tensor_tile_rows=tensor_tile_rows,
            tensor_width_tiles=tensor_width_tiles,
            max_core_tile_rows=0,
            input_depth_blocks=INPUT_DEPTH_BLOCKS,
            output_depth=plan_knob("output_depth", OUTPUT_DEPTH),
            write_batch_tiles=plan_knob("write_batch_tiles", WRITE_BATCH_TILES),
            read_batch_tiles=tensor_width_tiles,
            grid=tuple(grid_xy),
            residual=bool(residual),
            logical_split=True,
            row_major=bool(row_major),
        )
    (
        max_resident_tile_rows,
        row_bytes,
        fixed_bytes,
        block_width_tiles,
        group_size,
        last_width_tiles,
        batch,
        stick_depth_rows,
    ) = chosen
    num_groups = max(1, min(tensor_tile_rows, grid_cores // group_size))
    group_tile_rows = div_up(tensor_tile_rows, num_groups)
    num_groups = div_up(tensor_tile_rows, group_tile_rows)
    block_height = min(group_tile_rows, max_resident_tile_rows)
    if "block_height" in PLAN_OVERRIDES:
        block_height = max(1, min(block_height, int(PLAN_OVERRIDES["block_height"])))
    return Plan(
        regime=REGIME_WIDTH_SPLIT_COMBINE,
        block_height=block_height,
        block_width_tiles=block_width_tiles,
        num_cores=num_groups * group_size,
        footprint_bytes=block_height * row_bytes + fixed_bytes,
        max_resident_tile_rows=max_resident_tile_rows,
        tensor_tile_rows=tensor_tile_rows,
        tensor_width_tiles=tensor_width_tiles,
        max_core_tile_rows=group_tile_rows,
        input_depth_blocks=1,  # the resident slice is exactly one block
        output_depth=plan_knob("output_depth", OUTPUT_DEPTH),
        write_batch_tiles=plan_knob("write_batch_tiles", WRITE_BATCH_TILES),
        read_batch_tiles=block_width_tiles,
        grid=tuple(grid_xy),
        group_size=group_size,
        num_groups=num_groups,
        input_row_stride=block_width_tiles,
        last_width_tiles=last_width_tiles,
        stat_tiles=stat_tiles(fp32_dest_acc_en),
        residual=bool(residual),
        residual_batch_tiles=batch,
        logical_split=True,
        first_tile_row=first_tile_row,
        first_core=first_core,
        row_major=bool(row_major),
        stick_depth_rows=stick_depth_rows,
    )


def grid_fill_split(tensor_tile_rows, grid_cores, group_size):
    """(single_rows, group_rows) of the mixed split: every tile-row has a core, and the spare cores turn as many
    tile-rows as they can into groups of `group_size` cores (each such tile-row takes group_size - 1 of them)."""
    group_rows = min(tensor_tile_rows, (grid_cores - tensor_tile_rows) // (group_size - 1))
    return tensor_tile_rows - group_rows, group_rows


def logical_shard_geometry(plan: Plan):
    """The ShardGeometry of a logical width split (Plan.logical_split): group g = cores [g * group_size,
    (g + 1) * group_size) of the plan's cores (the grid taken row-wise, from plan.first_core on), member m =
    width slice m, member 0 = the root."""
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(plan.grid[0] - 1, plan.grid[1] - 1))])
    cores = ttnn.corerange_to_cores(grid, None, True)[plan.first_core :]
    groups = tuple(
        tuple((cores[g * plan.group_size + m].x, cores[g * plan.group_size + m].y) for m in range(plan.group_size))
        for g in range(plan.num_groups)
    )
    return ShardGeometry(
        shard_height_tiles=plan.max_core_tile_rows,
        shard_width_tiles=plan.block_width_tiles,
        num_groups=plan.num_groups,
        group_size=plan.group_size,
        last_width_tiles=plan.last_width_tiles,
        groups=groups,
    )


def plan_geometry(plan: Plan, shard):
    """The group geometry build_program() needs: the input's own shards, or the plan's logical width split."""
    if shard is None and plan.regime == REGIME_WIDTH_SPLIT_COMBINE and plan.num_groups:
        return logical_shard_geometry(plan)
    return shard


def affine_broadcast_min_cores(input_buffer_type):
    """The `affine_broadcast` threshold of a call (knob AFFINE_BROADCAST_MIN_CORES, or its development override)."""
    if "affine_broadcast_min_cores" in PLAN_OVERRIDES:
        return max(2, int(PLAN_OVERRIDES["affine_broadcast_min_cores"]))
    return AFFINE_BROADCAST_MIN_CORES.get(input_buffer_type, max(AFFINE_BROADCAST_MIN_CORES.values()))


def select_plan(
    shape,
    dtype,
    fp32_dest_acc_en,
    affine_dtype,
    n_affine,
    grid_xy,
    shard=None,
    input_buffer_type=ttnn.BufferType.DRAM,
    row_major=False,
    residual=False,
    has_bias=None,
    residual_dtype=None,
    statistics=False,
    norm_dims=1,
) -> Plan:
    """Regime selection (op_design.md, Work Distribution). Never looks at free L1. `norm_dims`: normalized_shape's
    length k (aten_layer_norm Refinement 5) -- k >= 2 is built on the exact path in `row_resident` only, one group per
    plan "tile-row" (group_geometry); a call it does not take gets a plan that is not built (require_built refuses
    it, and aten_layer_norm's exact_path_or_refuse). `statistics`: the call also
    writes mean / rstd (Plan.emit_statistics; the exact path only -- elsewhere the plan does not emit them and the
    caller refuses). `shard` is
    ShardGeometry.plan_key() of a sharded input (the shard fixes the core assignment), None otherwise.
    `input_buffer_type`: where an interleaved input lives (it sets the `affine_broadcast` threshold).
    `row_major`: the input (and so the output) is ROW_MAJOR -- same split, sticks at the kernel boundary.
    `residual`: a residual (TILE) is pre-added; `residual_dtype`: its format when it is not the
    input's (it sizes the residual stream of an interleaved input). `has_bias`: one of the n_affine operands is the
    bias (None: unknown -- any affine operand counts as one); it gates the grid fill."""
    has_bias = n_affine > 0 if has_bias is None else bool(has_bias)
    matrices = norm_dims >= 2  # groups of whole matrices (aten_layer_norm Refinement 5)
    geometry = tensor_geometry(shape, norm_dims)
    _, _, _, tensor_tile_rows, tensor_width_tiles, partial_width = geometry
    if shard is not None and matrices:
        raise RegimeNotBuilt("gen_layer_norm: normalized_shape over k >= 2 dims of a sharded input is not built")
    if shard is not None:
        return _select_width_split_plan(
            shard, dtype, fp32_dest_acc_en, affine_dtype, n_affine, grid_xy, geometry, residual
        )
    grid_xy = tuple(PLAN_OVERRIDES.get("grid", grid_xy))
    num_cores = min(tensor_tile_rows, grid_xy[0] * grid_xy[1])
    max_core_tile_rows = div_up(tensor_tile_rows, num_cores) if num_cores else 0  # zero-volume: no rows

    in_tile = ttnn.tile_size(dtype)
    residual_tile = ttnn.tile_size(residual_dtype) if residual_dtype is not None else in_tile
    resident_tile = ttnn.tile_size(resident_dtype(dtype, residual, False, fp32_dest_acc_en, row_major))
    mid_tile = ttnn.tile_size(mid_dtype(fp32_dest_acc_en))
    aff_tile = ttnn.tile_size(affine_dtype) if n_affine else 0
    block_width_tiles = tensor_width_tiles
    mask_tile = ttnn.tile_size(reduce_mask_dtype(resident_dtype(dtype, residual, False, fp32_dest_acc_en, row_major)))
    n_row_stat = len(row_stat_cbs(dtype, fp32_dest_acc_en, block_width_tiles, partial_width))
    exact = exact_statistics(dtype, fp32_dest_acc_en, row_major, residual, partial_width, affine_dtype)
    # ROW_MAJOR: the resident block is compute's own (tilized into, normalized back into, untilized out of), so
    # it is exactly one block; the writer drains whole tile-rows of sticks; both stick CBs hold
    # stick_depth_rows tile-rows.
    # Residual: the sum block is compute's own too (x and r stream in front of it), so it is one block as well.
    # ROW_MAJOR input with a (TILE) residual: the sticks are tilized into the block and r, streamed, is added
    # to it in place -- both fronts.
    front_candidates = [
        (depth, batch, exact_depth)
        for depth in (STICK_DEPTH_ROWS if row_major else (0,))
        for batch in residual_batch_candidates(residual, block_width_tiles)
        for exact_depth in ((EXACT_OUTPUT_DEPTH, OUTPUT_DEPTH) if exact else (OUTPUT_DEPTH,))
    ]

    def tile_knobs(exact_depth):
        """(input depth, output depth, write batch) of a TILE input without a residual; exact: `exact_depth` pages."""
        output_depth, write_batch = (
            OUTPUT_WINDOW_FLOAT32 if exact_input(dtype, fp32_dest_acc_en) else (OUTPUT_DEPTH, WRITE_BATCH_TILES)
        )
        if exact:
            output_depth = exact_depth
        return INPUT_DEPTH_BLOCKS, plan_knob("output_depth", output_depth), plan_knob("write_batch_tiles", write_batch)

    for stick_depth_rows, residual_batch_tiles, exact_depth in front_candidates:
        if row_major:
            knobs = (1, stick_depth_rows, block_width_tiles)
        elif residual:
            knobs = (1, plan_knob("output_depth", OUTPUT_DEPTH), plan_knob("write_batch_tiles", WRITE_BATCH_TILES))
        else:
            knobs = tile_knobs(exact_depth)
        row_bytes, fixed_bytes = footprint_terms(
            block_width_tiles,
            in_tile,
            mid_tile,
            aff_tile,
            n_affine,
            mask_tile,
            knobs,
            n_row_stat,
            input_stick_tiles=stick_depth_rows * block_width_tiles,
            stream_bytes=residual_stream_bytes(residual_batch_tiles, in_tile, residual_tile, row_major),
            resident_tile=resident_tile,
            exact=exact,
            statistics=statistics,
            packed_affine=not matrices,
        )
        max_resident_tile_rows = (L1_BUDGET_BYTES - fixed_bytes) // row_bytes if fixed_bytes <= L1_BUDGET_BYTES else 0
        if max_resident_tile_rows >= 1:
            break
    input_depth_blocks, output_depth, write_batch_tiles = knobs

    force_split = PLAN_OVERRIDES.get("regime") == REGIME_WIDTH_SPLIT_COMBINE and tensor_width_tiles >= 2
    # A row too wide for one core's L1 on the exact path (aten_layer_norm Refinement 7): the exact width split below
    # takes it -- the slice of a group of cores one core can hold -- instead of the engine's logical split (whose
    # statistics pass through the matrix unit and which has no mean / rstd outputs).
    exact_split_shape = exact and not matrices and not row_major and not residual and tensor_width_tiles >= 2
    wide_exact = exact_split_shape and max_resident_tile_rows < 1 and not force_split and num_cores > 0
    # A group of k >= 2 dims: the exact path in `row_resident`, a whole group resident on one core (no width split of
    # a group is built: its statistics would not be exact, and they combine over several tile-rows).
    resident = (max_resident_tile_rows >= 1 or wide_exact) and (
        not matrices or (exact and not row_major and not residual)
    )
    if (max_resident_tile_rows < 1 or force_split) and num_cores and not matrices and not wide_exact:
        # The row does not fit one core: cut the width across a group of cores instead.
        return _select_logical_split_plan(
            dtype,
            fp32_dest_acc_en,
            affine_dtype,
            n_affine,
            grid_xy,
            geometry,
            residual,
            residual_dtype=residual_dtype,
            row_major=row_major,
        )
    affine_fused = False
    subblock_tiles = 0
    if resident:
        regime = REGIME_ROW_RESIDENT
        block_height = min(max_core_tile_rows, max_resident_tile_rows)
        if "block_height" in PLAN_OVERRIDES:
            block_height = max(1, min(block_height, int(PLAN_OVERRIDES["block_height"])))
        # affine_fused: one more fixed buffer (the expanded bias); never at the price of a smaller block.
        expanded_bias_bytes = block_width_tiles * aff_tile
        affine_fused = bool(
            has_bias
            and not exact
            and plan_knob("affine_fused", AFFINE_FUSED)
            and plan_knob("affine_round_trip", AFFINE_ROUND_TRIP)
            and not exact_input(dtype, fp32_dest_acc_en)
            and fixed_bytes + expanded_bias_bytes + block_height * row_bytes <= L1_BUDGET_BYTES
        )
        if affine_fused:
            fixed_bytes += expanded_bias_bytes
        # Sub-blocks of the round trip (its FPU bias add: a bias, 16-bit data), whole rows only. By default only
        # where they measured faster (NORMALIZE_SUBBLOCK_TILES): fp32 DEST, a TILE output that streams to the
        # writer (a ROW_MAJOR block is untilized as a whole behind normalize_block: measured slower); with or
        # without a residual (Refinement 11: 30.7 -> 27.1 us on 32x32 tiles). The development override reaches
        # every case.
        subblock_gate = (fp32_dest_acc_en and not row_major) or ("normalize_subblock_tiles" in PLAN_OVERRIDES)
        if (
            has_bias
            and subblock_gate
            and not exact
            and not exact_input(dtype, fp32_dest_acc_en)
            and not affine_fused
            and plan_knob("affine_round_trip", AFFINE_ROUND_TRIP)
        ):
            for tiles in normalize_subblock_candidates():
                window_bytes = tiles * mid_tile
                if 0 < tiles < block_width_tiles and (
                    fixed_bytes + window_bytes + block_height * row_bytes <= L1_BUDGET_BYTES
                ):
                    subblock_tiles = tiles
                    fixed_bytes += window_bytes
                    break
        footprint = block_height * row_bytes + fixed_bytes
    else:
        regime = REGIME_WIDTH_SPLIT_COMBINE
        block_height = 0
        footprint = 0
    # Tiles per DEST window of the sub-blocked passes: a divisor of the sub-block (a window is one linear run in
    # the window CB). The last pass uses it only when its windows in the output ring are whole and aligned.
    chain_block = (
        math.gcd(subblock_tiles, max(1, plan_knob("chain_block_tiles", CHAIN_BLOCK_TILES))) if subblock_tiles else 1
    )
    output_ring = block_height * block_width_tiles if row_major else output_depth * write_batch_tiles
    plan = Plan(
        regime=regime,
        block_height=block_height,
        block_width_tiles=block_width_tiles,
        num_cores=num_cores,
        footprint_bytes=footprint,
        max_resident_tile_rows=max_resident_tile_rows,
        tensor_tile_rows=tensor_tile_rows,
        tensor_width_tiles=tensor_width_tiles,
        max_core_tile_rows=max_core_tile_rows,
        input_depth_blocks=input_depth_blocks,
        output_depth=output_depth,
        write_batch_tiles=write_batch_tiles,
        read_batch_tiles=block_width_tiles,  # one read barrier per tile-row
        grid=grid_xy,
        affine_broadcast=(
            regime == REGIME_ROW_RESIDENT
            and n_affine > 0
            and num_cores >= affine_broadcast_min_cores(input_buffer_type)
        ),
        row_major=bool(row_major),
        stick_depth_rows=stick_depth_rows,
        residual=bool(residual),
        residual_batch_tiles=residual_batch_tiles,
        affine_fused=affine_fused,
        normalize_subblock_tiles=subblock_tiles,
        chain_block_tiles=chain_block,
        output_blocked=chain_block > 1 and block_width_tiles % chain_block == 0 and output_ring % chain_block == 0,
        exact_statistics=exact and regime == REGIME_ROW_RESIDENT,
        emit_statistics=bool(statistics) and exact and regime == REGIME_ROW_RESIDENT,
        norm_dims=int(norm_dims),
    )
    plan = replace(
        plan,
        affine_early=bool(plan.affine_fused and not plan.affine_broadcast and plan_knob("affine_early", AFFINE_EARLY)),
    )
    if plan.exact_statistics and exact_split_shape:
        # The exact width split (aten_layer_norm Refinement 6): the same exact path on a slice of every tile-row.
        # A row that fits one core takes it by exact_split_group's policy (with the whole row's knobs); a row that does
        # not (Refinement 7) takes the cheapest group whose slice fits (exact_split_wide_groups), with the first knobs
        # that fit. Every core reads its own affine slice: no broadcast.
        grid_cores = grid_xy[0] * grid_xy[1]
        if wide_exact:
            candidates = [
                (group, split_knobs)
                for group in exact_split_wide_groups(tensor_tile_rows, tensor_width_tiles, grid_cores)
                for split_knobs in (tile_knobs(EXACT_OUTPUT_DEPTH), tile_knobs(OUTPUT_DEPTH))
            ]
        else:
            candidates = [
                (
                    exact_split_group(tensor_tile_rows, tensor_width_tiles, grid_cores),
                    (input_depth_blocks, output_depth, write_batch_tiles),
                )
            ]
        for split_group, split_knobs in candidates:
            group, slice_tiles, last_slice_tiles, groups, rows_per_group = exact_split_geometry(
                tensor_tile_rows, tensor_width_tiles, grid_cores, split_group
            )
            if group < 2:
                continue
            row_bytes, fixed_bytes = footprint_terms(
                slice_tiles,
                in_tile,
                mid_tile,
                aff_tile,
                n_affine,
                mask_tile,
                split_knobs,
                n_row_stat,
                resident_tile=resident_tile,
                exact=True,
                statistics=statistics,
            )
            fixed_bytes += (EXACT_SPLIT_PARTIAL_PAGES + EXACT_SPLIT_DEPTH * div_up(group, 2)) * mid_tile
            split_rows = (L1_BUDGET_BYTES - fixed_bytes) // row_bytes if fixed_bytes <= L1_BUDGET_BYTES else 0
            if split_rows < 1:
                continue
            split_block = min(rows_per_group, split_rows)
            if "block_height" in PLAN_OVERRIDES:
                split_block = max(1, min(split_block, int(PLAN_OVERRIDES["block_height"])))
            plan = replace(
                plan,
                block_height=split_block,
                block_width_tiles=slice_tiles,
                num_cores=groups * group,
                footprint_bytes=split_block * row_bytes + fixed_bytes,
                max_resident_tile_rows=split_rows,
                max_core_tile_rows=rows_per_group,
                input_depth_blocks=split_knobs[0],
                output_depth=split_knobs[1],
                write_batch_tiles=split_knobs[2],
                read_batch_tiles=slice_tiles,
                affine_broadcast=False,
                exact_split=group,
                split_last_tiles=last_slice_tiles,
                split_groups=groups,
            )
            break
    if wide_exact and plan.exact_split < 2:
        # No slice of the row fits one core on this grid: the engine's logical split (not exact: the entry refuses it).
        return _select_logical_split_plan(
            dtype,
            fp32_dest_acc_en,
            affine_dtype,
            n_affine,
            grid_xy,
            geometry,
            residual,
            residual_dtype=residual_dtype,
            row_major=row_major,
        )
    plan = _grid_fill(
        plan, dtype, fp32_dest_acc_en, affine_dtype, n_affine, geometry, input_buffer_type, has_bias, residual_dtype
    )
    if plan.regime == REGIME_ROW_RESIDENT:
        plan = replace(plan, core_line=core_line_for(plan))
    return replace(plan, read_waves=read_waves(plan, input_buffer_type, dtype, fp32_dest_acc_en, n_affine))


def read_waves(plan: Plan, input_buffer_type, dtype, fp32_dest_acc_en, n_affine):
    """Waves the cores of a `row_resident` plan read their first block in (knob READ_WAVES), 1 = all at once.
    Structural: the reader's plain load_block (TILE input, no residual) and a plan of one part. By default only
    the calls that measured faster (READ_WAVES); the development override reaches every structural case."""
    if plan.regime != REGIME_ROW_RESIDENT or plan.fill_parts or plan.row_major or plan.residual:
        return 1
    if plan.exact_split > 1:
        return 1  # the exact width split: not measured (its cores read a slice each)
    if "read_waves" in PLAN_OVERRIDES:
        waves = int(PLAN_OVERRIDES["read_waves"])
        return waves if 2 <= waves <= plan.num_cores else 1
    if input_buffer_type != ttnn.BufferType.DRAM or plan.max_core_tile_rows != 1:
        return 1  # not measured: an L1 input, several tile-rows per core
    if n_affine == 0:
        waves, cores_per_wave = READ_WAVES["no_affine"]
    elif exact_input(dtype, fp32_dest_acc_en):
        waves, cores_per_wave = READ_WAVES["float32_affine"]
    else:
        return 1
    return waves if waves >= 2 and plan.num_cores >= waves * cores_per_wave else 1


def _grid_fill(
    plan, dtype, fp32_dest_acc_en, affine_dtype, n_affine, geometry, input_buffer_type, has_bias, residual_dtype=None
) -> Plan:
    """The mixed split (knobs GRID_FILL, GRID_FILL_GROUP_SIZE) layered on a `row_resident` plan, or the plan
    itself: the gate does not select the call, the tile_row split already fills the grid (or gives a core
    several tile-rows), the input is ROW_MAJOR (no logical width split of sticks), or the group does not fit."""
    mode = plan_knob("grid_fill", GRID_FILL)
    group_size = plan_knob("grid_fill_group_size", GRID_FILL_GROUP_SIZE)
    grid_cores = plan.grid[0] * plan.grid[1]
    measured_win = not has_bias and not plan.residual and input_buffer_type == ttnn.BufferType.DRAM
    if (
        mode == GRID_FILL_OFF
        or plan.exact_statistics  # its width-split part would not be exact
        or (mode != GRID_FILL_ALWAYS and not measured_win)
        or group_size < 2
        or plan.regime != REGIME_ROW_RESIDENT
        or plan.row_major
        or plan.tensor_width_tiles < group_size
        or plan.max_core_tile_rows != 1
        or plan.tensor_tile_rows >= grid_cores
    ):
        return plan
    single_rows, group_rows = grid_fill_split(plan.tensor_tile_rows, grid_cores, group_size)
    if group_rows < 1 or (single_rows == 0 and mode != GRID_FILL_ALWAYS):
        return plan
    split_geometry = geometry[:3] + (group_rows,) + geometry[4:]
    split_part = _select_logical_split_plan(
        dtype,
        fp32_dest_acc_en,
        affine_dtype,
        n_affine,
        plan.grid,
        split_geometry,
        plan.residual,
        group_size_target=group_size,
        core_budget=grid_cores - single_rows,
        first_tile_row=single_rows,
        first_core=single_rows,
        residual_dtype=residual_dtype,
    )
    if split_part.group_size != group_size or split_part.num_groups != group_rows or split_part.block_height != 1:
        return plan  # the footprint moved the group size: not the split the knob asked for
    if single_rows == 0:
        return split_part  # every tile-row got a group: the plain logical width split
    # One affine broadcast over both parts (the injector is a `row_resident` core): a group core then holds the
    # whole row of weight / bias pages instead of its slice.
    num_cores = single_rows + split_part.num_cores
    broadcast = n_affine > 0 and num_cores >= affine_broadcast_min_cores(input_buffer_type)
    if broadcast:
        aff_tile = ttnn.tile_size(affine_dtype)
        split_part = replace(
            split_part,
            affine_broadcast=True,
            footprint_bytes=split_part.footprint_bytes
            + (plan.tensor_width_tiles - split_part.block_width_tiles) * aff_tile * n_affine,
        )
        if split_part.footprint_bytes > L1_BUDGET_BYTES:
            return plan
    # The mixed split keeps the round trip (one copy of the operands' CBs spans both parts).
    if plan.affine_fused:
        plan = replace(
            plan,
            affine_fused=False,
            affine_early=False,
            footprint_bytes=plan.footprint_bytes - plan.block_width_tiles * ttnn.tile_size(affine_dtype),
        )
    row_part = replace(
        plan,
        num_cores=single_rows,
        tensor_tile_rows=single_rows,
        affine_broadcast=broadcast,
        core_line=CORE_LINE_ROW,  # the groups follow the line row-wise
    )
    return replace(
        plan,
        num_cores=num_cores,
        footprint_bytes=max(row_part.footprint_bytes, split_part.footprint_bytes),
        affine_broadcast=broadcast,
        core_line=CORE_LINE_ROW,
        fill_parts=(row_part, split_part),
    )


def input_push_tiles(plan: Plan, block_width_tiles, dtype, fp32_dest_acc_en):
    """Tiles per push of a tile-row the reader loads for a kernel build of `block_width_tiles` width tiles
    (knob INPUT_PUSH_TILES), 0 = one push per tile-row. Streamed only where the reader's plain load_block runs
    and the row pitch is the slice: a TILE input read through an accessor, no residual (compute owns the
    resident block then), no rolling ids across tile-rows, and not a narrower last slice of a logical split.
    (A float32 input of partial width still waits for the whole block in compute: its mean is several helper
    calls over the block; the batched pushes are harmless there.)"""
    tiles = plan_knob("input_push_tiles", INPUT_PUSH_TILES)
    sfpu_sum = exact_input(dtype, fp32_dest_acc_en) or plan.exact_statistics
    if not sfpu_sum and "input_push_tiles" not in PLAN_OVERRIDES:
        return 0  # measured flat on the FPU sum of a 16-bit input (0.5 us for a 32-tile row): SFPU sums only
    resident_shard = plan.regime == REGIME_WIDTH_SPLIT_COMBINE and not plan.logical_split
    if (
        tiles <= 0
        or resident_shard
        or plan.row_major
        or plan.residual
        or plan.read_trid_depth > 1
        or (plan.input_row_stride or block_width_tiles) != block_width_tiles
    ):
        return 0
    return max(tiles, div_up(block_width_tiles, NOC_TRANSACTION_IDS))


def normalize_subblock_candidates():
    """Sub-block sizes to try, best first (knob NORMALIZE_SUBBLOCK_TILES or its one-value override)."""
    if "normalize_subblock_tiles" in PLAN_OVERRIDES:
        return (int(PLAN_OVERRIDES["normalize_subblock_tiles"]),)
    return NORMALIZE_SUBBLOCK_TILES


def require_built(plan: Plan):
    if plan.regime == REGIME_WIDTH_SPLIT_COMBINE and plan.num_groups:
        if plan.block_height < 1:
            raise RegimeNotBuilt(
                f"gen_layer_norm: one tile-row of a group of {plan.group_size} shards of "
                f"{plan.block_width_tiles} tiles does not fit the per-core L1 budget of {L1_BUDGET_BYTES} bytes "
                f"in regime {REGIME_WIDTH_SPLIT_COMBINE!r}"
            )
        return
    if plan.regime != REGIME_ROW_RESIDENT:
        # ROW_MAJOR rows that do not fit `row_resident`, or a row no width split over this grid makes fit.
        raise RegimeNotBuilt(
            f"gen_layer_norm: one tile-row of {plan.tensor_width_tiles} tiles does not fit the per-core L1 budget "
            f"of {L1_BUDGET_BYTES} bytes in regime {REGIME_ROW_RESIDENT!r}, and no built form of "
            f"{REGIME_WIDTH_SPLIT_COMBINE!r} takes this call"
        )


def packed_affine_broadcast(plan, has_weight, has_bias):
    """The packed affine broadcast (aten_layer_norm Perf 1): the broadcast's injector packs the affine (pack_affine) and
    its writer multicasts the packed tiles instead of weight / bias pages; the other cores never pack. Every call that
    broadcasts an exact k = 1 affine of whole rows takes it. Not where it cannot apply: k >= 2 applies weight / bias as
    whole tiles (no packed tile), the exact width split and the mixed split read their own operands, and below
    AFFINE_BROADCAST_MIN_CORES nothing is broadcast (measured: the per-core reads beat even the packed broadcast there,
    (24, 32, 384) 10.5 -> 10.7 us, (16, 32, 256) 7.7 -> 8.1 us). Measured (Blackhole p150b, bfloat16 weight + bias,
    stats=True, vs the whole-page broadcast): (2, 1024, 1280) 36.6 -> 35.5 us, float32 72.3 -> 65.1 us, (2, 4096, 640)
    flat (perf_experiments/affine_early)."""
    return bool(
        plan.exact_statistics
        and plan.affine_broadcast
        and plan.norm_dims < 2
        and not plan.fill_parts
        and plan.exact_split <= 1
        and plan.regime == REGIME_ROW_RESIDENT
        and (has_weight or has_bias)
    )


def kernel_defines():
    """Compiler defines of every kernel: none, or the development override "kernel_defines" (ablation switches
    of a profiling run, e.g. ("CKL_ELTWISE_CHAIN_SKIP_COMPUTE", "1"); part of the program cache key)."""
    return [(str(name), str(value)) for name, value in PLAN_OVERRIDES.get("kernel_defines", ())]


def fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def resolve_compute_config(compute_kernel_config) -> ttnn.ComputeConfigDescriptor:
    """The ComputeConfigDescriptor of a native DeviceComputeKernelConfig (or the descriptor itself)."""
    if isinstance(compute_kernel_config, ttnn.ComputeConfigDescriptor):
        return compute_kernel_config
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=compute_kernel_config.math_fidelity,
        math_approx_mode=bool(compute_kernel_config.math_approx_mode),
        fp32_dest_acc_en=bool(compute_kernel_config.fp32_dest_acc_en),
        dst_full_sync_en=bool(compute_kernel_config.dst_full_sync_en),
    )


def _work_split(plan: Plan):
    """[(core, core_first_tile_row, core_tile_rows)] and the CoreRangeSet: contiguous tile-row ranges, row-wise."""
    grid = ttnn.CoreCoord(plan.grid[0], plan.grid[1])
    num_cores, all_cores, group_1, group_2, rows_1, rows_2 = ttnn.split_work_to_cores(
        grid, plan.tensor_tile_rows, row_wise=True
    )
    assert num_cores == plan.num_cores and rows_1 == plan.max_core_tile_rows
    split = []
    first = 0
    for group, rows in ((group_1, rows_1), (group_2, rows_2)):
        if rows == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            split.append((core, first, rows))
            first += rows
    assert first == plan.tensor_tile_rows and len(split) == plan.num_cores
    if plan.core_line == CORE_LINE_DIAGONAL and num_cores <= min(plan.grid) and not plan.affine_broadcast:
        # Same work per position of the line; only the physical cores move.
        split = [(ttnn.CoreCoord(i, i), first, rows) for i, (_, first, rows) in enumerate(split)]
        all_cores = _core_range_set([(core.x, core.y) for core, _, _ in split])
    elif plan.core_line == CORE_LINE_REVERSED:
        # Same work per position of the line, the line laid from the grid's last core backwards.
        cores = _grid_cores_reversed(plan.grid)
        split = [(cores[i], first, rows) for i, (_, first, rows) in enumerate(split)]
        all_cores = _core_range_set([(core.x, core.y) for core, _, _ in split])
    return split, all_cores


def _grid_cores_reversed(grid_xy):
    """The cores of the grid taken row-wise, last core first (CORE_LINE_REVERSED)."""
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_xy[0] - 1, grid_xy[1] - 1))])
    return list(reversed(ttnn.corerange_to_cores(grid, None, True)))


def _exact_split_assignment(plan: Plan):
    """The exact width split's cores (Plan.exact_split): [(core, first_tile_row, tile_rows, member, group cores)],
    the grid taken row-wise -- group g is cores [g * exact_split, (g + 1) * exact_split), member m holds slice m of
    tile-rows [g * max_core_tile_rows, ...) -- and the CoreRangeSet of them all."""
    if plan.core_line == CORE_LINE_REVERSED:
        cores = _grid_cores_reversed(plan.grid)[: plan.num_cores]
    else:
        grid = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(plan.grid[0] - 1, plan.grid[1] - 1))]
        )
        cores = ttnn.corerange_to_cores(grid, None, True)[: plan.num_cores]
    assignment = []
    for g in range(plan.split_groups):
        group = cores[g * plan.exact_split : (g + 1) * plan.exact_split]
        first = g * plan.max_core_tile_rows
        rows = min(plan.max_core_tile_rows, plan.tensor_tile_rows - first)
        for member, core in enumerate(group):
            assignment.append((core, first, rows, member, group))
    assert len(assignment) == plan.num_cores
    return assignment, _core_range_set([(core.x, core.y) for core in cores])


def _cb(index, dtype, num_pages, core_ranges, view_index=None):
    """`view_index`: a second CB index on the same allocation (same pages and format; its own pointers and its
    own unpack mode)."""
    page_size = ttnn.tile_size(dtype)
    indices = [index] if view_index is None else [index, view_index]
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=buffer_index, data_format=dtype, page_size=page_size)
            for buffer_index in indices
        ],
    )


def _core_range_set(cores):
    """The cores as a CoreRangeSet: one rectangle when they fill their bounding box, else one range per core."""
    cores = [(int(x), int(y)) for x, y in cores]
    xs, ys = [x for x, _ in cores], [y for _, y in cores]
    if cores and (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) == len(set(cores)) == len(cores):
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(min(xs), min(ys)), ttnn.CoreCoord(max(xs), max(ys)))])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def _group_order(groups):
    """The McastCoreOrder in which the groups (equal sizes) are the consecutive chunks of their cores, when
    those cores fill one rectangle; None otherwise (the groups then get a channel each)."""
    cores = [(int(x), int(y)) for group in groups for x, y in group]
    if len({len(group) for group in groups}) != 1 or len(set(cores)) != len(cores):
        return None
    xs, ys = sorted({x for x, _ in cores}), sorted({y for _, y in cores})
    if len(xs) * len(ys) != len(cores) or xs[-1] - xs[0] + 1 != len(xs) or ys[-1] - ys[0] + 1 != len(ys):
        return None
    if cores == [(x, y) for y in ys for x in xs]:
        return ttnn.McastCoreOrder.RowMajor
    if cores == [(x, y) for x in xs for y in ys]:
        return ttnn.McastCoreOrder.ColumnMajor
    return None


def _accessor_args(tensor):
    args = ttnn.TensorAccessorArgs(tensor) if tensor is not None else ttnn.TensorAccessorArgs()
    return args.get_compile_time_args()


def _runtime_args(per_core):
    runtime_args = ttnn.RuntimeArgs()
    for (x, y), values in per_core.items():
        runtime_args[x][y] = values
    return runtime_args


class _Program:
    """Kernel and CB descriptors of one call signature; only the common runtime arguments (and the CBs backed
    on a shard) change per call."""

    def __init__(
        self,
        plan,
        shard,
        input_tensor,
        weight,
        bias,
        residual,
        output_tensor,
        compute_config,
        program_hash,
        statistics_tensors=None,
    ):
        """`statistics_tensors`: (mean, rstd) when plan.emit_statistics, else None."""
        self.plan = plan
        assert plan.emit_statistics == (statistics_tensors is not None)
        self.statistics_tensors = statistics_tensors
        self.program_hash = program_hash
        self.semaphores = []
        self.kernels = []
        self.readers = []
        self.computes = []
        self.writers = []
        self.combines = []
        assert plan.residual == (residual is not None)
        # The input (and residual, output) shards are consumed in place: a sharded input, not a logical split.
        self.resident_shard = plan.regime == REGIME_WIDTH_SPLIT_COMBINE and not plan.logical_split
        self.dtype = input_tensor.dtype
        self.residual_dtype = residual.dtype if residual is not None else None
        self.weight_dtype = weight.dtype if weight is not None else None
        self.fp32_dest = bool(compute_config.fp32_dest_acc_en)
        self.block_dtype = resident_dtype(
            self.dtype, residual is not None, self.resident_shard, self.fp32_dest, plan.row_major
        )
        self.mid = mid_dtype(self.fp32_dest)
        self.width, self.height, num_images, tensor_tile_rows, tensor_width_tiles, self.partial_width = tensor_geometry(
            input_tensor.shape, plan.norm_dims
        )
        # The divisor of mean and variance (W; a group of k >= 2 dims: its N) and the matrices' width in tiles (the
        # compute kernel's group_width_tiles, 0 for k = 1): aten_layer_norm Refinement 5.
        self.elements = group_elements(input_tensor.shape, plan.norm_dims)
        self.group_width_tiles = group_width_tiles(input_tensor.shape, plan.norm_dims)
        self.has_weight, self.has_bias = weight is not None, bias is not None
        present = weight if weight is not None else bias
        # ROW_MAJOR weight / bias: one stick of 32 values per width tile, read into row 0 of the CB's tile page.
        self.affine_sticks = present is not None and present.layout == ttnn.ROW_MAJOR_LAYOUT
        self.compute_config = compute_config
        self.cbs = []
        self.next_semaphore_id = SEM_AFFINE_MCAST_BASE  # first id no part's own channels use
        # A mixed split under affine_broadcast: one channel and one copy of the operands' CBs over both parts
        # (allocated first, over every core at once, so the copy has the same address everywhere).
        self.shared_broadcast = bool(plan.fill_parts) and plan.affine_broadcast
        if self.shared_broadcast:
            grid = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(plan.grid[0] - 1, plan.grid[1] - 1))]
            )
            cores = ttnn.corerange_to_cores(grid, None, True)[: plan.num_cores]
            self.broadcast_ranges = _core_range_set([(core.x, core.y) for core in cores])
            self.broadcast_injector = cores[AFFINE_INJECTOR_INDEX]
            for index, operand in ((CB_WEIGHT, weight), (CB_BIAS, bias)):
                if operand is not None:
                    self.cbs.append(_cb(index, operand.dtype, plan.tensor_width_tiles, self.broadcast_ranges))
        # One build per part: the plan itself, or the two parts of a mixed split (disjoint cores and tile-rows;
        # each part's kernels, CBs and semaphores are its regime's own, read from self.plan = the part).
        for part in plan.fill_parts or (plan,):
            self.plan = part
            if part.regime == REGIME_WIDTH_SPLIT_COMBINE:
                geometry = shard if not part.logical_split else logical_shard_geometry(part)
                self._build_width_split(geometry, input_tensor, weight, bias, residual, output_tensor)
            else:
                # Pages of the tensors: tiles, or one stick per row for a ROW_MAJOR input (no tile padding of H).
                pages = num_images * self.height if part.row_major else tensor_tile_rows * tensor_width_tiles
                assert pages == input_tensor.buffer_num_pages()
                # (A sharded output of an interleaved input is addressed by the same page ids through its
                # accessor; its buffer may hold more pages than the tensor: the padding of ragged shards.)
                assert output_tensor.buffer_num_pages() >= input_tensor.buffer_num_pages()
                self._build_row_resident(input_tensor, weight, bias, residual, output_tensor)
        self.plan = plan
        if self.shared_broadcast:
            self._attach_affine_broadcast(
                input_tensor.device(), self.broadcast_ranges, self.broadcast_injector, self.writers + self.combines
            )

    def _attach_affine_broadcast(self, device, core_ranges, injector, kernels):
        """affine_broadcast: one channel over `core_ranges`, the injector a member of it. cb_weight / cb_bias
        are allocated identically on every core, so the injector's own copy is the source and its address the
        landing address. No ready handshake: a receiver never touches the landing CBs before its receive()
        returns (ReceiverPipe contract). Counter signal: one count per operand, so the sends need no
        interleaving with the receives."""
        channel = ttnn.ProgramDescriptor()
        ttnn.Mcast(
            device,
            ttnn.McastConfig(noc=AFFINE_MCAST_NOC, handshake=False, data_ready=ttnn.McastDataReady.Counter),
            core_ranges,
            core_ranges.num_cores(),
            ttnn.McastExplicitFixedSenderConfig([ttnn.CoreCoord(injector.x, injector.y)]),
        ).attach(channel, AFFINE_MCAST_PREFIX, kernels, self.next_semaphore_id)
        self.semaphores += list(channel.semaphores)

    # --- pieces shared by the regimes: one source for every kernel's argument layout ---------------------------

    def _reader(
        self,
        core_ranges,
        per_core,
        block_width_tiles,
        partial_width,
        input_tensor,
        weight,
        bias,
        residual,
        read_wave_semaphore=None,
        noc_swap=False,
    ):
        """`input_tensor` / `residual`: None when this kernel reads nothing of them (resident shards).
        `read_wave_semaphore`: id of the read waves' semaphore (the per-core arguments then carry the chain).
        `noc_swap`: the cores of this kernel read on NoC1 (noc_swapped)."""
        plan = self.plan
        # Under affine_broadcast / affine_early the writer kernel owns load_affine.
        loads_affine = not plan.affine_broadcast and not plan.affine_early
        compile_time_args = [
            plan.block_height,
            block_width_tiles,
            plan.read_batch_tiles,
            int(self.has_weight and loads_affine),
            int(self.has_bias and loads_affine),
            reduce_mask_valid(self.dtype, self.fp32_dest, partial_width, plan.exact_statistics),
            int(self.resident_shard),  # the input is this core's own shard: nothing to read
            self._row_stride(block_width_tiles),
            int(plan.row_major),
            self.height,
            int(self.affine_sticks),
            bias_valid_columns(self.dtype, self.has_bias, partial_width),
            plan.tensor_width_tiles,
            int(plan.residual),
            plan.residual_batch_tiles,
            min(plan.read_trid_depth, max(plan.block_height, 1)),  # the window never crosses a block
            input_push_tiles(plan, block_width_tiles, self.dtype, self.fp32_dest),
            int(read_wave_semaphore is not None),
            read_wave_semaphore or 0,
            max(0, int(plan_knob("wave_release_tiles", WAVE_RELEASE_TILES))),
            # (the exact path drops the padding in DEST itself: nothing to zero in L1)
            partial_width if plan_knob("sanitize_padding", SANITIZE_PADDING) and not plan.exact_statistics else 0,
            int(plan.norm_dims >= 2),  # weight / bias of a group's shape: whole tiles
        ]
        compile_time_args += (
            _accessor_args(input_tensor) + _accessor_args(weight) + _accessor_args(bias) + _accessor_args(residual)
        )
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gen_layer_norm_reader.cpp"),
            core_ranges=core_ranges,
            compile_time_args=compile_time_args,
            runtime_args=_runtime_args(per_core),
            defines=kernel_defines(),
            config=(
                ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
                if noc_swap
                else ttnn.ReaderConfigDescriptor()
            ),
        )
        self.readers.append(kernel)
        return kernel

    def _row_stride(self, block_width_tiles):
        """Tile pitch of a tile-row in the resident block of a kernel built for `block_width_tiles` width tiles:
        the plan's (the shard width; a logical split's slice width) -- or, ROW_MAJOR, the build's own width:
        its resident block is an allocation of exactly that width (see _build_width_split)."""
        if self.plan.row_major:
            return block_width_tiles
        return self.plan.input_row_stride or block_width_tiles

    def _stat_view(self, index):
        """The second index of a statistic CB under stat_views, else None."""
        return STAT_VIEW_OF.get(index) if stat_views(self.fp32_dest) else None

    def _output_window_tiles(self, block_width_tiles):
        """DEST window of the pass that packs a streamed output (compute kernel, `output_window_tiles`): the
        knob's window as the chain will run it, or 1 (per tile) when a window of it could straddle the end of
        the ring it packs into -- the rows and the ring must both be whole numbers of windows."""
        plan = self.plan
        dest_tiles = (4 if self.fp32_dest else 8) * (2 if self.compute_config.dst_full_sync_en else 1)
        # The pass with an SFPU bias add (float32 input) holds two DEST slots per tile.
        slots = 2 if (self.has_bias and exact_input(self.dtype, self.fp32_dest)) else 1
        window = min(max(1, int(plan_knob("pass_window_tiles", PASS_WINDOW_TILES))), dest_tiles // slots)
        ring = plan.block_height * block_width_tiles if plan.row_major else plan.output_depth * plan.write_batch_tiles
        return window if (block_width_tiles % window == 0 and ring % window == 0) else 1

    def _center_mode(self, ring_aligned):
        """The kernel's centre mode. CENTER_EXACT is one pass and runs on any ring; the round trip's in-place
        pass moves the block along the ring, so a narrower last slice keeps the fused chain."""
        mode = center_round_trip(self.dtype, self.fp32_dest)
        if mode == CENTER_EXACT and not exact_input(self.dtype, self.fp32_dest):
            mode = 1  # the exact centre is the SFPU path of a float32 input
        return mode if (ring_aligned or mode == CENTER_EXACT) else 0

    def _compute(self, core_ranges, per_core, block_width_tiles, partial_width, elements=None, emit_statistics=None):
        """`elements`: the divisor of this build's statistics (default: W, or a group's N); `emit_statistics`: this
        build packs the mean / rstd outputs (default: the plan's). The exact width split passes both per variant."""
        plan = self.plan
        elements = self.elements if elements is None else elements
        emit_statistics = plan.emit_statistics if emit_statistics is None else emit_statistics
        # cb_centered is a ring of block_height x plan.block_width_tiles pages on every core. The kernel of a
        # group's narrower last slice fills less than a ring per block, so its blocks do not start at the ring
        # base: every pass of it stays per tile (wrap-safe) -- no DEST window (a linear run of tiles), and no
        # centre round trip (its in-place pass moves the block along the ring).
        ring_aligned = block_width_tiles == plan.block_width_tiles
        compile_time_args = [
            plan.block_height,
            block_width_tiles,
            int(self.has_weight),
            int(self.has_bias),
            partial_width,
            elements,  # W, or a group's N (k >= 2), or this slice's valid elements (exact width split)
            int(exact_input(self.dtype, self.fp32_dest)),
            int(reduce_mask_valid(self.dtype, self.fp32_dest, partial_width, plan.exact_statistics) != 0),
            int(plan.regime == REGIME_WIDTH_SPLIT_COMBINE),
            self._row_stride(block_width_tiles),
            plan.group_size,
            int(plan.row_major),
            int(plan.residual),
            int(self.resident_shard),
            int(plan.affine_round_trip and self.has_bias),  # path-gated: the bias add is what it speeds up
            int(plan.stat_column_scope),
            # A group core under affine_broadcast holds the whole row of weight / bias pages, not its slice.
            int(plan.regime == REGIME_WIDTH_SPLIT_COMBINE and plan.affine_broadcast),
            int(plan.affine_fused),
            int(plan.affine_early),
            plan.normalize_subblock_tiles,
            plan.chain_block_tiles,
            int(plan.output_blocked),
            int(
                input_push_tiles(plan, block_width_tiles, self.dtype, self.fp32_dest) != 0
            ),  # row_mean_block runs under the reader's stream
            max(1, min(3, int(plan_knob("mean_accumulate_tiles", MEAN_ACCUMULATE_TILES)))),
            int(gather_mode(plan) == GATHER_PACKED),
            int(plan_knob("share_lo_direct", SHARE_LO_DIRECT)),
            block_ops_outlined(),
            self._center_mode(ring_aligned),
            max(1, int(plan_knob("center_window_tiles", CENTER_WINDOW_TILES))) if ring_aligned else 1,
            max(1, int(plan_knob("stat_window_tiles", STAT_WINDOW_TILES))),
            max(1, int(plan_knob("pass_window_tiles", PASS_WINDOW_TILES))) if ring_aligned else 1,
            self._output_window_tiles(block_width_tiles) if ring_aligned else 1,
            int(stat_views(self.fp32_dest)),
            int(plan_knob("block_unpack", BLOCK_UNPACK)),
            truncated_intakes(self.dtype, self.fp32_dest, self.weight_dtype),
            int(plan.exact_statistics),
            exact_normalize_window(int(self.has_weight) + int(self.has_bias), plan.norm_dims),
            int(emit_statistics),
            self.height,  # H: the exact path's tile padding of an image's last tile-row
            self.group_width_tiles,  # k >= 2: the matrices' Wt (0: a group is one row)
        ]
        # The exact width split: cores per group, the row's W, the valid elements of a body slice / of the last one.
        compile_time_args += list(self._split_counts()) if plan.exact_split > 1 else [1, 0, 0, 0]
        compile_time_args.append(int(plan_knob("one_pass_statistics", ONE_PASS_STATISTICS)))  # (aligned k = 1 only)
        compile_time_args.append(int(packed_affine_broadcast(plan, self.has_weight, self.has_bias)))
        # The kernel's config is this program's own copy: the unpack-to-DEST tags are a property of the CBs.
        kernel_config = ttnn.ComputeConfigDescriptor(
            math_fidelity=self.compute_config.math_fidelity,
            math_approx_mode=bool(self.compute_config.math_approx_mode),
            fp32_dest_acc_en=self.fp32_dest,
            dst_full_sync_en=bool(self.compute_config.dst_full_sync_en),
        )
        tagged = unpack_to_dest_cbs(self.dtype, self.fp32_dest, self.residual_dtype)
        tagged += exact_affine_unpack_to_dest_cbs(self.dtype, self.fp32_dest, plan.exact_statistics)
        if plan.exact_split > 1:
            tagged.append(CB_GATHER_SPLIT)  # the group's float32 partials: copied into DEST, merged on the SFPU
        if tagged:
            modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
            for index in tagged:
                modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
            kernel_config.unpack_to_dest_mode = modes
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gen_layer_norm_compute.cpp"),
            core_ranges=core_ranges,
            compile_time_args=compile_time_args,
            runtime_args=_runtime_args(per_core),
            defines=kernel_defines(),
            config=kernel_config,
        )
        self.computes.append(kernel)
        return kernel

    # --- regime `row_resident` ------------------------------------------------------------------------------------

    def _residual_stream_cbs(self, input_tensor, residual, core_ranges):
        """The stream windows of x and r in front of the pre-add (interleaved input with a residual)."""
        pages = RESIDUAL_STREAM_DEPTH * self.plan.residual_batch_tiles
        if self.plan.row_major:  # x arrives as sticks: only r streams
            return [_cb(CB_RESIDUAL_STREAM, residual.dtype, pages, core_ranges)]
        return [
            _cb(CB_INPUT_STREAM, input_tensor.dtype, pages, core_ranges),
            _cb(CB_RESIDUAL_STREAM, residual.dtype, pages, core_ranges),
        ]

    def _split_counts(self):
        """(cores per group, the row's W, valid elements of a body slice, of the last slice) of the exact width
        split: the compute kernel's split_count arguments (merge weights, rstd's divisor)."""
        plan = self.plan
        body = plan.block_width_tiles * TILE_DIM
        return plan.exact_split, self.width, body, self.width - (plan.exact_split - 1) * body

    def _row_writer(
        self, core_ranges, per_core, block_width_tiles, emit_statistics, output_tensor, weight, bias, noc_swap=False
    ):
        """The writer kernel of `row_resident` (store_block; load_affine under affine_broadcast / affine_early; the
        exact width split's exchange)."""
        plan = self.plan
        writer_loads = plan.affine_broadcast or plan.affine_early  # the writer kernel owns load_affine
        split_semaphore = self.split_semaphore if plan.exact_split > 1 else 0
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gen_layer_norm_writer.cpp"),
            core_ranges=core_ranges,
            compile_time_args=[
                block_width_tiles,
                plan.write_batch_tiles,
                int(self.has_weight and writer_loads),
                int(self.has_bias and writer_loads),
                int(plan.row_major),
                self.height,
                int(self.affine_sticks),
                bias_valid_columns(self.dtype, self.has_bias, self.partial_width),
                int(emit_statistics),
                int(plan.norm_dims >= 2),  # weight / bias of a group's shape: whole tiles
                plan.exact_split,
                EXACT_SPLIT_DEPTH,
                split_semaphore,
                plan.tensor_width_tiles,
                int(plan_knob("deferred_statistics_pop", DEFERRED_STATISTICS_POP)),
                int(packed_affine_broadcast(plan, self.has_weight, self.has_bias)),
            ]
            + _accessor_args(output_tensor)
            + _accessor_args(weight)
            + _accessor_args(bias)
            + _accessor_args(self.statistics_tensors[0] if plan.emit_statistics else None),
            runtime_args=_runtime_args(per_core),
            defines=kernel_defines(),
            config=(
                ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
                if noc_swap
                else ttnn.WriterConfigDescriptor()
            ),
        )
        self.writers.append(writer)
        return writer

    def _build_row_resident(self, input_tensor, weight, bias, residual, output_tensor):
        plan = self.plan
        block = plan.block_height * plan.block_width_tiles
        mid = self.mid
        device = input_tensor.device()
        split_rows = plan.exact_split > 1
        if split_rows:
            # The exact width split: every CB over every core of the split, so the gather pages a member writes into
            # sit at the same address on all of them.
            assignment, core_ranges = _exact_split_assignment(plan)
            split = [(core, first, rows) for core, first, rows, _, _ in assignment]
        else:
            split, core_ranges = _work_split(plan)

        cbs = [
            _cb(CB_INPUT_TILES, self.block_dtype, plan.input_depth_blocks * block, core_ranges),
            _cb(CB_REDUCE_MASK, reduce_mask_dtype(self.block_dtype), 1, core_ranges),
        ]
        if split_rows:
            cbs.append(_cb(CB_PARTIAL_SPLIT, mid, EXACT_SPLIT_PARTIAL_PAGES, core_ranges))
            cbs.append(_cb(CB_GATHER_SPLIT, mid, EXACT_SPLIT_DEPTH * div_up(plan.exact_split, 2), core_ranges))
        if not plan.exact_statistics:
            cbs.append(_cb(CB_CENTERED, mid, block, core_ranges))
        output_pages = plan.output_depth * plan.write_batch_tiles
        if plan.row_major:
            # Sticks at the boundary, in tile-sized pages (block_width_tiles pages = the 32 sticks of a tile-row).
            # There is no cb_output_tiles: compute normalizes back into its own resident block (cb_input_tiles).
            stick_pages = plan.stick_depth_rows * plan.block_width_tiles
            cbs.append(_cb(CB_INPUT_STICKS, input_tensor.dtype, stick_pages, core_ranges))
            cbs.append(_cb(CB_OUTPUT_STICKS, output_tensor.dtype, output_pages, core_ranges))
        else:
            cbs.append(_cb(CB_OUTPUT_TILES, output_tensor.dtype, output_pages, core_ranges))
        if plan.exact_statistics:
            # One float32 stats tile per tile-row (mean | rstd), unpack-to-DEST (unpack_to_dest_cbs): cb_row_mean.
            cbs.append(_cb(CB_ROW_MEAN, mid, EXACT_STATS_PAGES, core_ranges))
            present = weight if weight is not None else bias
            if present is not None and plan.norm_dims < 2:  # k >= 2 reads its w / b tiles as they are
                packed = div_up(plan.block_width_tiles, EXACT_AFFINE_TILES_PER_PACKED)
                cbs.append(_cb(CB_AFFINE_PACKED, present.dtype, packed, core_ranges))
            if plan.emit_statistics:
                # mean / rstd tiles on their way to the writer; packed in cb_row_mean's format (no pack reconfig)
                # (the exact width split: every core has the CB, the group's first member fills it)
                assert mid == STATISTICS_DTYPE
                cbs.append(_cb(CB_STATISTICS_OUT, STATISTICS_DTYPE, statistics_out_pages(), core_ranges))
        else:
            for index in row_stat_cbs(input_tensor.dtype, self.fp32_dest, plan.block_width_tiles, self.partial_width):
                cbs.append(_cb(index, mid, plan.block_height, core_ranges, self._stat_view(index)))
        if self.has_weight and not self.shared_broadcast:
            cbs.append(_cb(CB_WEIGHT, weight.dtype, plan.block_width_tiles, core_ranges))
        if self.has_bias and not self.shared_broadcast:
            cbs.append(_cb(CB_BIAS, bias.dtype, plan.block_width_tiles, core_ranges))
        if plan.affine_fused:
            cbs.append(_cb(CB_BIAS_EXPANDED, bias.dtype, plan.block_width_tiles, core_ranges))
        if plan.normalize_subblock_tiles:
            cbs.append(_cb(CB_NORMALIZE_WINDOW, mid, plan.normalize_subblock_tiles, core_ranges))
        if plan.residual:
            cbs += self._residual_stream_cbs(input_tensor, residual, core_ranges)

        # Read waves: core i of the split is in wave i % read_waves and takes its turn from core i - 1 (the
        # chains are the runs of read_waves consecutive cores; the first core of a run starts at once).
        read_wave_semaphore = None
        if plan.read_waves > 1:
            read_wave_semaphore = self.next_semaphore_id
            self.next_semaphore_id += 1
            self.semaphores.append(
                ttnn.SemaphoreDescriptor(id=read_wave_semaphore, core_ranges=core_ranges, initial_value=0)
            )
        if split_rows:
            # The exact width split's exchange counter (one per core; the writer raises it on every member).
            self.split_semaphore = self.next_semaphore_id
            self.next_semaphore_id += 1
            self.semaphores.append(
                ttnn.SemaphoreDescriptor(id=self.split_semaphore, core_ranges=core_ranges, initial_value=0)
            )

        reader_rt, writer_rt, compute_rt = {}, {}, {}
        # Kernel variants of the exact width split: (width tiles, partial width, emits mean / rstd, last member) ->
        # cores. The group's first member writes the mean / rstd, its last one holds the ragged slice; whole rows:
        # one build.
        variants = {}
        for core_index, (core, core_first_tile_row, core_tile_rows) in enumerate(split):
            first_width_tile, member, width_tiles, partial_width, emits, last = (
                0,
                0,
                plan.block_width_tiles,
                0,
                False,
                False,
            )
            if split_rows:
                _, _, _, member, group = assignment[core_index]
                last = member == plan.exact_split - 1
                first_width_tile = member * plan.block_width_tiles
                width_tiles = plan.split_last_tiles if last else plan.block_width_tiles
                partial_width = self.partial_width if last else 0
                emits = plan.emit_statistics and member == 0
            else:
                partial_width, emits = self.partial_width, plan.emit_statistics
            variants.setdefault((width_tiles, partial_width, emits, last), []).append((core.x, core.y))
            # Bank stagger of the shared affine pages; a lone reader (the injector) has nobody to stagger against.
            affine_rotation = 0 if plan.affine_broadcast else core_index % width_tiles
            reader_rt[(core.x, core.y)] = [core_first_tile_row, core_tile_rows, affine_rotation, first_width_tile]
            if read_wave_semaphore is not None:
                # The last WAVE_FREE_CORES cores are in no chain: they read with the first wave.
                chained = len(split) - min(len(split), max(0, int(plan_knob("wave_free_cores", WAVE_FREE_CORES))))
                waits = core_index % plan.read_waves != 0 and core_index < chained
                signals = (core_index + 1) % plan.read_waves != 0 and core_index + 1 < chained
                successor = split[core_index + 1][0] if signals else core
                successor = device.worker_core_from_logical_core(ttnn.CoreCoord(successor.x, successor.y))
                reader_rt[(core.x, core.y)] += [int(waits), int(signals), successor.x, successor.y]
            writer_rt[(core.x, core.y)] = [
                core_first_tile_row,
                core_tile_rows,
                affine_rotation,
                first_width_tile,
                member,
            ]
            if split_rows:
                for peer in group:  # the group's cores, member order (NoC coordinates)
                    worker = device.worker_core_from_logical_core(ttnn.CoreCoord(peer.x, peer.y))
                    writer_rt[(core.x, core.y)] += [worker.x, worker.y]
            # (the fifth: the core's first tile-row -- the exact path finds the images' last tile-rows from it)
            # (the sixth: this core is the affine broadcast's injector -- the packed broadcast's packing core)
            compute_rt[(core.x, core.y)] = [
                core_tile_rows,
                0,
                0,
                0,
                core_first_tile_row,
                int(core_index == AFFINE_INJECTOR_INDEX),
            ]

        kernels = []
        injector = split[AFFINE_INJECTOR_INDEX][0]
        for (width_tiles, partial_width, emits, last), cores in variants.items():
            ranges = core_ranges if len(variants) == 1 else _core_range_set(cores)
            # The reader / writer pair of each NoC assignment (noc_swapped: the grid's right-hand columns swap NoCs)
            swapped = [c for c in cores if noc_swapped(plan, ttnn.CoreCoord(*c), injector)]
            unswapped = [c for c in cores if c not in swapped]
            nocs = [(unswapped, False), (swapped, True)] if swapped else [(cores, False)]
            writers = []
            for subset, swap in nocs:
                if not subset:
                    continue
                subset_ranges = ranges if len(nocs) == 1 else _core_range_set(subset)
                kernels.append(
                    self._reader(
                        subset_ranges,
                        {c: reader_rt[c] for c in subset},
                        width_tiles,
                        partial_width,
                        input_tensor,
                        weight,
                        bias,
                        residual,
                        read_wave_semaphore,
                        noc_swap=swap,
                    )
                )
                writers.append(
                    self._row_writer(
                        subset_ranges,
                        {c: writer_rt[c] for c in subset},
                        width_tiles,
                        emits,
                        output_tensor,
                        weight,
                        bias,
                        noc_swap=swap,
                    )
                )
            kernels += writers
            if self.shared_broadcast:
                pass  # the channel spans both parts of the mixed split: attached once both are built
            elif plan.affine_broadcast:
                self._attach_affine_broadcast(device, core_ranges, injector, writers)
            else:
                for writer in writers:
                    ttnn.attach_absent_mcast(writer, AFFINE_MCAST_PREFIX)
            # The divisor of a split slice's partial: its valid elements (the ragged last slice's own).
            elements = None
            if split_rows:
                _, _, body_count, last_count = self._split_counts()
                elements = last_count if last else body_count
            kernels.append(
                self._compute(ranges, {c: compute_rt[c] for c in cores}, width_tiles, partial_width, elements, emits)
            )
        self.kernels += kernels
        self.cbs += cbs

    # --- regime `width_split_combine` -----------------------------------------------------------------------------

    def _build_width_split(self, shard, input_tensor, weight, bias, residual, output_tensor):
        plan = self.plan
        logical = plan.logical_split
        device = input_tensor.device()
        mid = self.mid
        all_cores = [core for group in shard.groups for core in group]
        core_ranges = _core_range_set(all_cores)

        # CBs: identical on every core, so a CB has the same L1 address on a member and on its root.
        cbs = [
            _cb(CB_REDUCE_MASK, reduce_mask_dtype(self.block_dtype), 1, core_ranges),
            _cb(CB_CENTERED, mid, plan.block_height * plan.block_width_tiles, core_ranges),
            _cb(CB_GATHER, mid, plan.stat_tiles * plan.group_size * plan.block_height, core_ranges),
        ]
        row_pages = width_split_row_stat_pages(self.dtype, self.fp32_dest, plan.last_width_tiles, self.partial_width)
        for index, pages in row_pages.items():
            cbs.append(_cb(index, mid, pages * plan.block_height, core_ranges, self._stat_view(index)))
        if self.has_weight and not self.shared_broadcast:
            cbs.append(_cb(CB_WEIGHT, weight.dtype, plan.block_width_tiles, core_ranges))
        if self.has_bias and not self.shared_broadcast:
            cbs.append(_cb(CB_BIAS, bias.dtype, plan.block_width_tiles, core_ranges))
        if logical and not plan.row_major:
            # No shard to sit on: the resident slice and the output window are allocations, as in `row_resident`.
            cbs.append(_cb(CB_INPUT_TILES, self.block_dtype, plan.block_height * plan.block_width_tiles, core_ranges))
            cbs.append(
                _cb(CB_OUTPUT_TILES, output_tensor.dtype, plan.output_depth * plan.write_batch_tiles, core_ranges)
            )
        if logical and plan.residual:
            cbs += self._residual_stream_cbs(input_tensor, residual, core_ranges)

        # Kernel variants: the group's last member holds the ragged last shard (fewer valid width tiles, and the
        # only partial tile); block_width_tiles and partial_width are compile-time, so it gets its own build.
        last_cores = [group[-1] for group in shard.groups]
        body_cores = [core for group in shard.groups for core in group[:-1]]
        if plan.last_width_tiles == plan.block_width_tiles and self.partial_width == 0:
            variants = [(all_cores, plan.block_width_tiles, 0)]
        else:
            variants = [
                (body_cores, plan.block_width_tiles, 0),
                (last_cores, plan.last_width_tiles, self.partial_width),
            ]

        reader_rt, compute_rt, combine_rt = {}, {}, {}
        for group_index, group in enumerate(shard.groups):
            part_tile_row = group_index * shard.shard_height_tiles  # within the plan's own tile-rows
            core_tile_rows = min(shard.shard_height_tiles, plan.tensor_tile_rows - part_tile_row)
            first_tile_row = plan.first_tile_row + part_tile_row
            root = device.worker_core_from_logical_core(ttnn.CoreCoord(group[0][0], group[0][1]))
            for member, core in enumerate(group):
                first_width_tile = member * shard.shard_width_tiles
                width_tiles = plan.last_width_tiles if member == len(group) - 1 else plan.block_width_tiles
                reader_rt[core] = [first_tile_row, core_tile_rows, 0, first_width_tile]
                # Where the slice sits in the row of affine pages (read under affine_broadcast only).
                tiles_after = plan.tensor_width_tiles - first_width_tile - width_tiles
                compute_rt[core] = [core_tile_rows, int(member == 0), first_width_tile, tiles_after]
                combine_rt[core] = [
                    core_tile_rows,
                    member,
                    root.x,
                    root.y,
                    first_tile_row,
                    first_width_tile,
                    width_tiles,
                ]

        kernels = []
        for cores, block_width_tiles, partial_width in variants:
            if not cores:
                continue
            ranges = _core_range_set(cores)
            if plan.row_major:
                # ROW_MAJOR: the resident slice (tilized into, normalized back into, untilized out of) and the
                # stick CBs are exactly this build's width -- a narrower last slice gets rings of its own
                # width, so its blocks are whole ring cycles and every tile-row is one linear run, as in
                # `row_resident`. Appended behind every CB above: those are allocated first, identically on
                # every core, and keep the same address on a member and on its root.
                cbs.append(_cb(CB_INPUT_TILES, self.block_dtype, plan.block_height * block_width_tiles, ranges))
                stick_pages = plan.stick_depth_rows * block_width_tiles
                cbs.append(_cb(CB_INPUT_STICKS, input_tensor.dtype, stick_pages, ranges))
                cbs.append(_cb(CB_OUTPUT_STICKS, output_tensor.dtype, stick_pages, ranges))
            kernels.append(
                self._reader(
                    ranges,
                    {c: reader_rt[c] for c in cores},
                    block_width_tiles,
                    partial_width,
                    input_tensor if logical else None,
                    weight,
                    bias,
                    residual if logical else None,
                )
            )
            kernels.append(self._compute(ranges, {c: compute_rt[c] for c in cores}, block_width_tiles, partial_width))

        # One combine kernel and one multicast channel per group; the groups are disjoint, so every channel
        # reuses the same semaphore ids.
        descriptor = ttnn.ProgramDescriptor()
        descriptor.semaphores = [
            ttnn.SemaphoreDescriptor(id=SEM_GATHER_PROGRESS, core_ranges=core_ranges, initial_value=0)
        ]
        # store_block of the combine kernel: retire the output shard's pages, or (logical split) write this
        # core's width slice of the output through an accessor.
        combine_ct = [
            plan.block_height,
            plan.group_size,
            plan.stat_tiles,
            plan.input_row_stride,
            SEM_GATHER_PROGRESS,
            int(logical),
            plan.tensor_width_tiles,
            plan.write_batch_tiles,
            int(self.has_weight and plan.affine_broadcast),  # operands this kernel receives from the broadcast
            int(self.has_bias and plan.affine_broadcast),
            gather_mode(plan),
            int(plan.compact_gather and plan_knob("gather_streamed", GATHER_STREAMED)),
            int(stat_views(self.fp32_dest)),
            int(plan_knob("unfold_at_receiver", UNFOLD_AT_RECEIVER)),
            # Resident shards: the last member's kernel zeroes the padding columns and hands its shard over.
            self.partial_width if (self.resident_shard and plan_knob("sanitize_padding", SANITIZE_PADDING)) else 0,
            int(plan.residual),
            int(plan.row_major),  # store_block writes this core's width slice of the output sticks
            self.height,
        ] + _accessor_args(output_tensor if logical else None)
        # One kernel group for the whole regime wherever the groups allow it (the dispatcher launches a program
        # kernel group by kernel group: 8 groups of BLOCK-sharded cores with a combine kernel each started
        # ~2.7 us after one kernel over all of them, Refinement 9): a single combine kernel and a single
        # multicast object partitioned into the groups. Otherwise one kernel and channel per group.
        order = _group_order(shard.groups) if plan_knob("combine_single_kernel", COMBINE_SINGLE_KERNEL) else None
        if order is not None:
            channels = [(all_cores, [group[0] for group in shard.groups], order)]
        else:
            channels = [(list(group), [group[0]], ttnn.McastCoreOrder.RowMajor) for group in shard.groups]
        for cores, senders, receiver_order in channels:
            ranges = _core_range_set(cores)
            combine = ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "gen_layer_norm_combine.cpp"),
                core_ranges=ranges,
                compile_time_args=list(combine_ct),
                runtime_args=_runtime_args({c: combine_rt[c] for c in cores}),
                defines=kernel_defines(),
                config=ttnn.WriterConfigDescriptor(),
            )
            mcast = ttnn.Mcast(
                device,
                (
                    ttnn.McastConfig(noc=COMBINE_NOC)
                    if plan_knob("combine_handshake", COMBINE_HANDSHAKE)
                    else ttnn.McastConfig(noc=COMBINE_NOC, handshake=False, data_ready=ttnn.McastDataReady.Counter)
                ),
                ranges,
                plan.group_size,
                ttnn.McastExplicitFixedSenderConfig([ttnn.CoreCoord(x, y) for x, y in senders]),
                receiver_order,
            )
            mcast.attach(descriptor, "mcast", [combine], SEM_MCAST_BASE)
            self.next_semaphore_id = max(self.next_semaphore_id, mcast.next_semaphore_id())
            if not self.shared_broadcast:
                ttnn.attach_absent_mcast(combine, AFFINE_MCAST_PREFIX)
            kernels.append(combine)
            self.combines.append(combine)
        self.semaphores += list(descriptor.semaphores)
        self.kernels += kernels
        self.cbs += cbs

    def descriptor(
        self, input_tensor, weight, bias, residual, output_tensor, epsilon, statistics_tensors=None
    ) -> ttnn.ProgramDescriptor:
        """Refresh the runtime values and hand out the program description."""
        cbs = list(self.cbs)
        shard_input = self.resident_shard
        if shard_input:
            # A core's own shard is consumed, and produced, in place: no NoC access. With inplace=True the
            # output tensor IS the input tensor and both CBs sit on the same buffer.
            if residual is None:
                cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_INPUT_TILES, input_tensor))
            else:
                # Residual: x and r are read from their own shards and the sum s = x + r is packed straight
                # into the destination -- the output shard is the resident block (cb_input_tiles) until
                # center_block has drained it and normalize_block packs the result over it. The input shard
                # is only written when it is the output (inplace=True).
                cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_INPUT_STREAM, input_tensor))
                cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_RESIDUAL_STREAM, residual))
                cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_INPUT_TILES, output_tensor))
            cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_OUTPUT_TILES, output_tensor))
        for reader in self.readers:
            reader.common_runtime_args = [
                0 if shard_input else input_tensor.buffer_address(),
                weight.buffer_address() if weight is not None else 0,
                bias.buffer_address() if bias is not None else 0,
                0 if (shard_input or residual is None) else residual.buffer_address(),
            ]
        for combine in self.combines:
            combine.common_runtime_args = [0 if shard_input else output_tensor.buffer_address()]
        mean, rstd = statistics_tensors if statistics_tensors is not None else (None, None)
        for writer in self.writers:
            writer.common_runtime_args = [
                output_tensor.buffer_address(),
                weight.buffer_address() if weight is not None else 0,
                bias.buffer_address() if bias is not None else 0,
                mean.buffer_address() if mean is not None else 0,
                rstd.buffer_address() if rstd is not None else 0,
            ]
        for compute in self.computes:
            compute.common_runtime_args = [fp32_bits(epsilon)]
        descriptor = ttnn.ProgramDescriptor(kernels=self.kernels, semaphores=self.semaphores, cbs=cbs)
        descriptor.custom_program_hash = self.program_hash
        return descriptor


_PROGRAM_CACHE: dict = {}


def _tensor_key(tensor):
    if tensor is None:
        return None
    return (
        tuple(int(d) for d in tensor.shape),
        tuple(int(d) for d in tensor.padded_shape),
        str(tensor.dtype),
        str(tensor.layout),
        str(tensor.memory_config()),
    )


def build_program(
    plan, shard, input_tensor, weight, bias, residual, output_tensor, compute_config, epsilon, statistics_tensors=None
):
    """The program description of a call: cached per signature, runtime values refreshed per call. `shard` is
    the group geometry (plan_geometry(): the input's shards, or the plan's logical width split; None in
    `row_resident`); `output_tensor` is the input tensor itself for an in-place call. `statistics_tensors`: (mean,
    rstd) of a plan that emits them (one placement: the writer reads both through one set of accessor arguments)."""
    if statistics_tensors is not None:
        mean, rstd = statistics_tensors
        assert _tensor_key(mean) == _tensor_key(rstd), "mean and rstd: one shape, dtype, layout and placement"
    device = input_tensor.device()
    key = (
        "gen_layer_norm",
        device.id(),
        _tensor_key(input_tensor),
        _tensor_key(weight),
        _tensor_key(bias),
        _tensor_key(residual),
        _tensor_key(output_tensor),
        _tensor_key(statistics_tensors[0]) if statistics_tensors is not None else None,
        output_tensor is input_tensor,
        str(compute_config.math_fidelity),
        bool(compute_config.math_approx_mode),
        bool(compute_config.fp32_dest_acc_en),
        bool(compute_config.dst_full_sync_en),
        plan,
        shard,
        tuple(kernel_defines()),
        plan_knob("combine_single_kernel", COMBINE_SINGLE_KERNEL),
        plan_knob("combine_handshake", COMBINE_HANDSHAKE),
        # Refinement 11: knobs read when the kernels are built (not fields of the plan).
        plan_knob("packed_gather", PACKED_GATHER),
        plan_knob("gather_streamed", GATHER_STREAMED),
        plan_knob("share_lo_direct", SHARE_LO_DIRECT),
        plan_knob("mean_accumulate_tiles", MEAN_ACCUMULATE_TILES),
        block_ops_outlined(),  # Refinement 12
        plan_knob("center_round_trip", CENTER_ROUND_TRIP),
        plan_knob("center_window_tiles", CENTER_WINDOW_TILES),
        plan_knob("stat_window_tiles", STAT_WINDOW_TILES),
        plan_knob("pass_window_tiles", PASS_WINDOW_TILES),
        plan_knob("wave_release_tiles", WAVE_RELEASE_TILES),
        plan_knob("stat_views", STAT_VIEWS),
        plan_knob("unfold_at_receiver", UNFOLD_AT_RECEIVER),
        plan_knob("wave_free_cores", WAVE_FREE_CORES),
        plan_knob("block_unpack", BLOCK_UNPACK),  # Refinement 13
        plan_knob("exact_normalize_window", EXACT_NORMALIZE_WINDOW),  # aten_layer_norm Refinement 1
        plan_knob("sanitize_padding", SANITIZE_PADDING),  # Refinement 16
        plan_knob("exact_statistics_out_rows", EXACT_STATISTICS_OUT_ROWS),  # aten_layer_norm Refinement 2
        plan_knob("one_pass_statistics", ONE_PASS_STATISTICS),  # aten_layer_norm Refinement 6
        plan_knob("deferred_statistics_pop", DEFERRED_STATISTICS_POP),
        plan_knob("core_line", CORE_LINE),
    )
    program = _PROGRAM_CACHE.get(key)
    if program is None:
        program_hash = hash(key) & 0xFFFFFFFFFFFFFFFF
        program = _Program(
            plan,
            shard,
            input_tensor,
            weight,
            bias,
            residual,
            output_tensor,
            compute_config,
            program_hash,
            statistics_tensors,
        )
        _PROGRAM_CACHE[key] = program
    return program.descriptor(input_tensor, weight, bias, residual, output_tensor, epsilon, statistics_tensors)

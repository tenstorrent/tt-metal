# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_group_norm's engine: the adopted gen_group_norm, group normalisation of a channels-last (N, 1, H*W, C)
tensor as ONE device program.

ADOPTED (aten_group_norm Phase 0, 2026-12-04): this file is tt-op-lib's `gen_group_norm` op (github.com/kgrujcic-tt/
tt-op-lib, ops/gen_group_norm/op/gen_group_norm.py, campaign op-lib-g45, tt-metal 308bbf675c5), renamed and otherwise
unchanged except: its registry is renamed NATIVE_INPUT_TAGGERS / NATIVE_SUPPORTED / NATIVE_EXCLUSIONS /
validate_native (it describes the native ttnn.group_norm call space the engine mirrors, NOT aten_group_norm's
registry, which lives in aten_group_norm.py), and its kernels include an op-local compatibility shim
(kernels/adopt_compat_*.hpp) for this tt-metal base. aten_group_norm.py is the public entry: it validates the ATen
call and calls gen_group_norm() below with the engine's native arguments. Do not call this module directly.

Entry point, the engine's native-API declarations (NATIVE_INPUT_TAGGERS, NATIVE_SUPPORTED, NATIVE_EXCLUSIONS,
validate_native) and the plan report. The program itself (CBs, kernels, arguments) is built by
aten_group_norm_program_descriptor.py from the plan object this file produces: every block extent, buffer depth
and core assignment has one source, the plan.

Scheme (op_design.md): every core keeps its slice of the input resident in L1, centres it once against a pivot
the group root multicasts, gathers per-channel sum(d) / sum(d*d) on the root, and the root multicasts the
per-channel scale and shift back. One dispatch per call.

Two regimes of that one scheme, selected by the input's memory layout:
- resident_row_split (interleaved): the plan splits each sample's tile rows over the grid and the reader loads
  each core's block.
- shard_resident (HEIGHT_SHARDED / BLOCK_SHARDED): the caller's shard grid is the split. The block is the core's
  own shard, consumed where it lies (zero-copy CBs, no accessor), the output is produced in the output shard on
  the same core, and a combine group is the cores holding one (sample, channel chunk). A ROW_MAJOR shard is
  tilized after load and / or untilized before store inside the same program (the math stays on tiles);
  inplace=True produces the result in the input shard and returns the input tensor.

A third regime where an interleaved slice cannot stay resident (no resident plan fits L1):
- streamed_two_pass: every core owns one tile column of one sample and works through its rows a sub-block at a
  time, twice: pass 1 centres a sub-block and takes its moments, pass 2 reads it again, centres, normalises and
  stores it. The input crosses its source tier twice; pivot, gather, solve and multicast are the same.
"""

from __future__ import annotations

import contextlib
import math
import struct

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_group_norm_program_descriptor import (
    NUM_STATS,
    SPREAD_MATRICES,
    cb_inventory,
    cb_inventory_bytes,
    create_program_descriptor,
    patch_buffer_addresses,
    handoff_tiles_of,
)

TILE = 32


class CallRefused(ValueError, RuntimeError):
    """A call this op refuses. The native op refuses with a RuntimeError and this op's refusals have been
    ValueError since its first spec, so a refusal is both; where the native op refuses the same call the message
    carries the native wording."""


_ML = ttnn.TensorMemoryLayout
_BT = ttnn.BufferType

# ---------------------------------------------------------------------------
# Blocking-model knobs (single source; the plan and the program descriptor derive everything from these)
# ---------------------------------------------------------------------------
L1_BUDGET_BYTES = 1048576  # per-core L1 the model leaves to the op (BB-05)
BLOCK_SAMPLES = 1  # a block never spans samples: the sample is the combine-group boundary
PIVOT_ROWS_TILES = 1  # tile rows of the sample the pivot is the mean of
MIN_BLOCK_ROWS_TILES = 1  # grid-synchronisation lamp: least tile rows a core of a sample group owns
LOAD_BATCH_TILES_MAX = 8  # reads issued per reader barrier
STORE_BATCH_TILES_MAX = 2  # tiles per writer hand-over: writes are issued this many at a time as they arrive
BANK_STAGGER = True  # per-core start column of the load / normalize / store walks (DRAM bank order)
SOLO_COMBINE = True  # a combine group of one core skips the rendezvous with itself (bfloat16 statistics)
SOLVE_PACK_MIN_COLS = 2  # least channel tile columns of a block for which the root packs its solve rows into one tile
OUTPUT_DEPTH_BATCHES = 8  # cb_output_tiles depth, in store batches: the writes in flight per writer barrier
# Least tiles of a loaded block per reader hand-over (whole channel tile columns): centre and moments run on a
# chunk while the next ones load, and each chunk costs one helper setup per operation. A value of at least the
# block hands it over at once (no streaming).
STREAM_CHUNK_TILES = 10
# Least tiles of a sample for its blocks to be streamed: below it the load is short against the per-chunk helper
# setups and streaming does not pay (measured: 512 and 1024 tiles +1 %, 4096 tiles -6 %, 8192 tiles -2 %).
STREAM_MIN_SAMPLE_TILES = 2048
# Load throttle: the most chunks of a streamed block the reader may have issued ahead of the chunk the compute
# kernel is working on (0: no throttle). A full-grid DRAM load is served a grid row at a time, each core at many
# times the rate it computes at, and the rows served last get their whole block in one late burst that they then
# work off alone; reads a core cannot use yet only keep the DRAM from those rows. Measured on the flagged profile
# (median of 23 launches): off 66.9 us, 1 chunk 66.0, 2 chunks 65.7, 3 chunks 66.7 (of 4 chunks: no throttle).
LOAD_AHEAD_CHUNKS = 2
# Row split placement: when set, group index i sits on the i-th core from the END of the group's row-major run,
# which puts the root (index 0) and the cores that take the remainder rows on the last grid rows (the ones a
# full-grid DRAM load serves first). Placement only: the blocks, the gather rows and every sum order are the
# same either way. Measured slower on the flagged profile (71.0 against 68.6 us), so it is off.
GROUP_PLACEMENT_REVERSED = False
# Channel chunks of the row split (interleaved input). Groups are independent, so the channel tile columns can be
# cut into equal chunks of whole groups, each chunk a set of combine groups of its own on its own run of cores
# (the split a BLOCK_SHARDED input brings with it). Every per-channel buffer scales with the chunk width. Policy:
#   - the one-chunk plan fits L1: COL_CHUNKS_FILL_GRID puts the cores the row split leaves idle (a sample with
#     fewer tile rows than its share of the grid) to work, with the most chunks that keep every core's tile rows
#     as they are in the one-chunk plan. The moment sums of a channel column are then taken over the same rows in
#     the same order, so the outputs are the same bits (measured), and more chunks was faster at every width down
#     to one column per core (measured, (1,1,1024,1024) G = 8: 1 chunk 64.6 us, 2 chunks 40.0 us; (1,1,128,512):
#     24.8 / 15.9 / 11.2 / 9.1 / 6.8 us at 1 / 2 / 4 / 8 / 16 chunks). Off: one chunk whenever it fits.
#   - it does not fit: the fitting chunk count that puts the most cores to work, the fewest chunks among equals
#     (the rows per core may change there: there is no one-chunk result to keep).
# COL_CHUNKS_MAX bounds both searches (None: up to one chunk per group unit / per core).
COL_CHUNKS_FILL_GRID = True
COL_CHUNKS_MAX = None
# Banked split (interleaved input whose tile columns are the DRAM banks: tensor_cols_tiles == number of banks, so
# page (row, col) lies on bank col). Every core then owns ONE tile column, i.e. reads and writes ONE bank, and the
# cores of a bank are one column of the grid on that bank's side of the chip (the device's own bank -> worker
# assignment for the write NoC). No link is then shared by two banks, in either direction: a whole-grid
# interleaved store reaches about 60 % of the DRAM's write rate on this NoC (every core's writes to the four
# endpoint rows queue behind each other in its grid column), a one-bank-per-core store reaches all of it.
# The outputs are the same bits as the row split's: a core's block is cut into `slots`, the row ranges the cores
# of the one-chunk row split own, and it hands over one pair of moment rows per slot, to the gather row of that
# range, so every sum is taken over the same tiles in the same order.
#   BANKED_SPLIT              the policy switch (off: the row split as before)
#   BANKED_MIN_SAMPLE_TILES   least tiles of the sample (0: every sample that has the ranges, i.e. at least a grid
#                             column of tile rows). Measured against the row split / channel chunks at 4096, 2048,
#                             1800, 1024, 880, 512, 256, 128 and 80 tiles: 65.8 -> 40.5, 45.2 -> 24.4, 41.1 -> 21.2,
#                             37.0 -> 16.2, 35.8 -> 15.1, 25.9 -> 11.1, 13.6 -> 7.8, 9.9 -> 6.0, 8.7 -> 6.4 us:
#                             faster at every size, so no threshold is set
#   BANKED_LOAD_BATCH_TILES   reads in flight per core: the readers of one bank flood its request path when
#                             each keeps more in flight (measured, flagged profile: 1: 45.1 us, 2: 40.5, 3: 40.8,
#                             4: 41.3, 8: 42.5, 16: 43.7)
#   BANKED_OUTPUT_DEPTH_BATCHES  cb_output_tiles depth in store batches (None: the whole block). The cores of a
#                             bank's column queue on one link and the ones upstream are served last; with the
#                             whole block normalised ahead they then only have to write (measured: 8 batches
#                             44.0 us, 16: 43.0, the block: 41.2)
# Spread exchange (straddling groups, interleaved input): a channel chunk narrower than a group period. Groups
# then cross the chunks, so the chunk roots of a period (one combine group each, as for any channel chunk) trade
# their partial group sums: each contracts its own columns to one group-space row, sends it to every root of the
# period, and expands the sum of the rows for its own columns. Every per-channel buffer is a chunk wide instead of
# a period wide. Policy: only where no plan of whole periods fits L1 (a plan that fits keeps its split and its
# bits); the chunk count is then chosen as for any other plan that does not fit (most cores, fewest chunks).
SPREAD_EXCHANGE = True
# Resident shards whose plan does not fit L1 (the split is the caller's; see _shard_plan). Both are off for a plan
# that fits, which keeps its buffers and its bits.
SHARD_STAGE_WINDOW = True
SHARD_STAT_PAGES_BFLOAT16 = True
# Compact statistics (resident shards of whole group periods, straddling groups): what crosses a kernel or a
# core is no longer one row tile per channel column and statistic. Every core contracts its own moment rows to
# group space (one tile per period and statistic), the root gathers and scales those, expands one statistic at
# a time, and the scale / shift rows travel packed 32 columns to a tile (exact row copies by the writers). The
# rendezvous CBs and the work rings are then one statistic's rows long, not two.
#   "fallback"  only where no other plan of the shard fits L1 (a plan that fits keeps its buffers and its bits)
#   "always"    every shard the scheme holds for (the unit tests pin it on small shapes this way)
#   "off"       never
SHARD_COMPACT_STATS = "fallback"
# Exact pivot (float32 input with float32 statistics). The pivot of a group is what every element of the group is
# centred by before the moments are taken; the FPU reads its operands at a 10-bit mantissa, so a pivot that came
# through it (a mean of truncated values, truncated again when it is broadcast) leaves d = x - pivot far from
# centred when the mean of a group is large against its spread ([1e6 - 64, 1e6 + 64): d of 512 to 640 at a step
# of 0.5 to 1 where 576 +- 37 were to be resolved), and can never cancel a constant group (x = 1e38: d of 1e35,
# whose square is not a float32). With the knob the pivot is p = r + m, where r is one element of the group, bit
# for bit (the root's reader copies it onto the group's lanes), and m the mean of x - r over the pivot rows (the
# same reduce and spread as before, on a difference taken in DEST); p travels as before and every core's writer
# copies its row onto the 32 rows of its tile, which the centring reads straight into DEST. A constant group then
# has d = 0 exactly. Off: the pivot of the bfloat16 path (the mean through the FPU, broadcast by the FPU).
# EXACT_PIVOT_REGIME: "dynamic": per block, the root's reader compares a few elements of every group with the
# group's r; only where those of some group all lie within 2^-PIVOT_TIGHT_BITS of it (same sign) is the exact
# pivot taken for the block. Any other block takes the plain pivot, whose error (2^-9 of the mean) is then small
# against the spread: the outputs of such calls are the bits they were before the knob, at the time they took.
# "always": every block (compact statistics, whose pivot payload has no page for the regime word, are always so).
EXACT_PIVOT = True
EXACT_PIVOT_REGIME = "dynamic"
PIVOT_TIGHT_BITS = 6
# Grid pivot (bfloat16 input under an fp32 DEST). d = x - pivot is stored back into the bfloat16 block. Where the
# step of x is coarser than the pivot (|x| in [4, 8): 2^-5, the pivot of zero-mean data: thousandths) the stored d
# is x - pivot rounded to that step, off by up to half of it, while the shift is exact: the extremes of a large
# sample are then wrong by up to pivot * scale * weight on top of the output's own step. With the knob the pivot
# of a group is rounded to a multiple of a power of two taken from the group's data, so that d is exact:
#   the root's reader looks at PIVOT_GRID_SAMPLES elements of each group (integer work) and takes the step of the
#   largest, 2^(its exponent - 7). Tight group (all samples of one sign and within 2^-PIVOT_GRID_TIGHT_BITS of the
#   first): that step times 2^PIVOT_GRID_TIGHT_MARGIN_BITS (the data's own grid: |d| is small against |x| there,
#   so d has few bits, and a constant group keeps d = 0). Any other group: times 2^PIVOT_GRID_MARGIN_BITS, the
#   headroom for elements larger than every sample (the grid of a group whose largest element is up to 2^margin
#   binades above its samples' is a multiple of the step of that element); the samples of such a group are spread
#   over at least 2^-PIVOT_GRID_TIGHT_BITS of their size, so the pivot moves by a fraction of the spread only
#   (|e| <= 2^(margin - 8) of the largest sample: e^2 / v stays below 1).
#   The reader hands over c = 1.5 * 2^23 * step per lane (row 0 of one tile per channel column, on the pages of
#   cb_handoff_out as the exact pivot's values), and the root's compute kernel rounds the pivot rows by
#   (p + c) - c in the fp32 DEST: two row-scoped SFPU operations per channel column.
# Off under a 16-bit DEST (the rounding needs the 24-bit sum; those calls keep their bits and their time), for a
# float32 input (its d is stored at 24 bits; EXACT_PIVOT) and in the spread exchange (a root holds a part of each
# group, and the group's roots must round by one step).
# Two realisations, by the group width (the kernels' `pivot_grid_scalar`):
#   groups of whole tile columns   one constant per column: the reader writes one word per column and the two SFPU
#                                  operations are scalar ones on the spread matmul's own DEST tile (its
#                                  post-compute hook). Measured: within noise from 80 cores up, +0.45 us on one tile.
#   narrower or straddling groups  a constant per lane: the reader writes row 0 of a tile per column and the root
#                                  runs one chain over the pivot row tiles (about 0.75 us + 0.04 us per column).
# The reader's work is per group (4 samples, about 10 ns each) and serial on the pivot every core of the group
# waits for. On a block of many narrow groups whose rows are short that is the op's time (a 16-column block of
# 128 groups of 4: +6.5 us on 26.6 us; of 64 groups of 8: +3.8 us; of 512 groups of 1: +17 us, measured), so:
#   PIVOT_GRID_MIN_GROUP_CHANNELS   groups narrower than this keep the plain pivot (at the default every sample
#                                   has a lane of its own)
#   PIVOT_GRID_MAX_BLOCK_GROUPS     a block of more narrow / straddling groups than this keeps the plain pivot
# and those calls keep their bits and their time.
PIVOT_GRID = True
PIVOT_GRID_SAMPLES = 4
PIVOT_GRID_MIN_GROUP_CHANNELS = 4
PIVOT_GRID_MAX_BLOCK_GROUPS = 32
PIVOT_GRID_TIGHT_BITS = 2
PIVOT_GRID_MARGIN_BITS = 4
PIVOT_GRID_TIGHT_MARGIN_BITS = 0
# Exact statistics (aten_group_norm Refinement 1: a bfloat16 input under an fp32 DEST, rounded once like torch).
# The FPU takes every operand at a 10-bit mantissa (SrcA / SrcB hold tf32), so a float32 statistic that passes it
# (the column sum of the second-moment rows, the gather reduce over the cores, the group spread matmul with its
# constant k, the solve's CopyTile, the scale / shift operands of normalize) is cut to ~2^-11 of itself: measured
# rstd off by 1.6e-3 relative and 35-50 % of the bfloat16 outputs not the correctly rounded value. With the knob:
#   - every float32 statistic reaches DEST without SrcA / SrcB: the reduces that sum them run on the SFPU
#     (ReduceFp32Mode::Accurate on ids unpacked straight to DEST), and the FPU matmuls of the group spread see them
#     as three tf32-exact parts on rows 0 / 4 / 8 of the row tile (split in DEST), summed back on the SFPU; the
#     spread's constant k is applied in fp32 on the SFPU, the spread matrices are 0 / 1;
#   - normalize is y = shift + d * scale in one fp32 SFPU multiply-add (scale / shift rows broadcast straight into
#     DEST, losslessly), rounded once by the packer;
#   - the stored centred block d = x - pivot is exact in bfloat16: the pivot is 0 unless the group is tight (its
#     samples within 2^-PIVOT_GRID_TIGHT_BITS of each other, one sign), where it is the grid pivot on the data's own
#     step (|d| <= |x| there); where the grid pivot does not apply (narrow groups, the spread exchange) it is 0.
#     A pivot elsewhere stores d = x - pivot rounded (16 % of the elements of x = 2 randn + 0.5, measured), which is
#     an error of the output itself.
# Off: the engine's bfloat16 / tf32-grade numerics (the native op's).
EXACT_STATS = True
# The normalize half of it on its own knob (same eligibility): y = shift + d * scale in one fp32 SFPU multiply-add.
# Off: the FPU's row-broadcast multiply and dest-reuse add, whose scale / shift operands are cut to tf32.
EXACT_NORMALIZE = True
# Grid pivot under exact statistics: the rounding constant of a group that is not tight is the largest finite
# exponent, so (p + c) - c = 0 (exact centring by zero). PIVOT_GRID_MARGIN_BITS is the native-grade setting.
PIVOT_GRID_LOOSE_ZERO_BITS = 255
BANKED_SPLIT = True
BANKED_MIN_SAMPLE_TILES = 0
# Streamed two pass (regime streamed_two_pass; interleaved input): a core's slice that cannot stay resident. Every
# core owns ONE tile column of one sample (the banked split's shape: its slots are row ranges of that column) and
# works through its rows a SUB-BLOCK (a slot) at a time, twice: pass 1 loads a sub-block, centres it, takes its
# moments and lets it go; after the combine, pass 2 loads it again, centres it, normalises it and stores it. The
# input crosses its source tier twice; nothing else of the scheme changes (shared pivot, one gather, one solve,
# one scale / shift multicast). Policy: only where no resident plan fits L1 (a plan that fits keeps its split and
# its bits).
#   TWO_PASS                the policy switch (off: such a call is refused, as before)
#   TWO_PASS_RING_CHUNKS    sub-blocks the input ring holds: the next one loads while this one is worked on
#   TWO_PASS_OUTPUT_DEPTH_BATCHES  cb_output_tiles depth in store batches (the row split's window)
# The sub-block itself is not a constant: its tile rows are the most that fit L1 beside everything else
# (_two_pass_plan), evened out over the core's rows; a short last sub-block is a smaller runtime extent.
TWO_PASS = True
TWO_PASS_RING_CHUNKS = 2
TWO_PASS_OUTPUT_DEPTH_BATCHES = OUTPUT_DEPTH_BATCHES
# The L1 that is free. L1_BUDGET_BYTES is what a model is expected to leave to the op, and the plan of a call is
# chosen against it wherever its CBs then fit below the lowest L1 allocation of the device at the call. Where
# they do not (another tensor holds that L1), the plan is chosen again against what IS free, rounded down to
# L1_BUDGET_QUANTUM (one program per quantum, not per byte) less L1_FREE_MARGIN_BYTES.
L1_BUDGET_QUANTUM = 16384
L1_FREE_MARGIN_BYTES = 4096
BANKED_LOAD_BATCH_TILES = 2
BANKED_OUTPUT_DEPTH_BATCHES = None


# ---------------------------------------------------------------------------
# 1. NATIVE_INPUT_TAGGERS  (inputs = (shape, num_groups)): the native ttnn.group_norm call space, not aten_group_norm's
# ---------------------------------------------------------------------------
def tag_num_groups(inputs, axes):
    return inputs[1]


def tag_alignment(inputs, axes):
    shape = inputs[0]
    hw, c = shape[-2], shape[-1]
    if c % TILE != 0:
        return "c_non_aligned"
    if hw % TILE != 0:
        return "hw_non_aligned"
    return "tile_aligned"


def tag_group_alignment(inputs, axes):
    c = inputs[0][-1]
    g = axes["num_groups"] if "num_groups" in axes else inputs[1]
    per_group = c // g if g else 0
    if per_group and per_group % TILE == 0:
        return "tile_groups"
    if 0 < per_group < TILE and TILE % per_group == 0:
        return "sub_tile_groups"
    return "straddling_groups"


NATIVE_INPUT_TAGGERS = {
    "num_groups": tag_num_groups,
    "alignment": tag_alignment,
    "group_alignment": tag_group_alignment,
}

# ---------------------------------------------------------------------------
# 2. NATIVE_SUPPORTED  (the adopted op's own history: Phase 0 + Refinement 1: the interleaved path is complete; Refinement 2: TILE shards, in place
#    of the caller's shard grid, HEIGHT_SHARDED and BLOCK_SHARDED in both orientations; Refinement 4: ROW_MAJOR
#    shards in and / or out, inplace, negative_mask (derived data, not read), C not a multiple of 32;
#    Refinement 13: C not a multiple of 32 on an interleaved input as well, no new axis value)
# ---------------------------------------------------------------------------
NATIVE_SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "fp32_dest_acc_en": [True, False],
    "num_groups": [1, 2, 3, 4, 16, 32],
    "alignment": ["tile_aligned", "hw_non_aligned", "c_non_aligned"],
    "group_alignment": ["tile_groups", "sub_tile_groups", "straddling_groups"],
    "affine": ["weight_bias", "weight", "bias", "no_affine"],
    "affine_dtype": [ttnn.bfloat16, ttnn.float32, "none"],
    "input_mask": ["given", "none"],
    "use_welford": [False, True],
    "memory_layout": [_ML.INTERLEAVED, _ML.HEIGHT_SHARDED, _ML.BLOCK_SHARDED],
    "in_buffer": [_BT.DRAM, _BT.L1],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "output_layout": ["inherit", ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "output_memory": ["default", "same", "dram_interleaved", "l1_interleaved"],
    "inplace": [False, True],
    "core_grid": ["none", "explicit"],
    "num_out_blocks": ["none", "auto", "explicit"],
    "negative_mask": ["none", "given"],
    "orientation": ["none", ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR],
}

# Size axes: a count is a shape, not a list. The values listed in SUPPORTED are the tags of the golden suite's
# cells (the harness reads them); validate() does not gate on membership for these axes, every value the call
# checks accept (num_groups: a positive divisor of C) goes through the same code path.
SIZE_AXES = ("num_groups",)

# ---------------------------------------------------------------------------
# 3. NATIVE_EXCLUSIONS
# ---------------------------------------------------------------------------
NATIVE_EXCLUSIONS = [
    # Precision convention (the native op refuses it too): a float32 input needs an fp32 DEST.
    {"dtype": ttnn.float32, "fp32_dest_acc_en": False},
]

PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# Compute configuration
# ---------------------------------------------------------------------------
def default_compute_kernel_config(dtype=None, use_welford=False):
    """The one default of this op (the native group_norm default)."""
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=True,
        fp32_dest_acc_en=bool(use_welford) or dtype == ttnn.float32,
        packer_l1_acc=False,
        dst_full_sync_en=False,
    )


def _resolve_compute_config(compute_kernel_config, dtype, use_welford):
    # The factory above is the only default: a caller's config is used as given, and a field a foreign config
    # object does not carry falls back to the factory's value, never to a second literal.
    default = default_compute_kernel_config(dtype, use_welford)
    cfg = default if compute_kernel_config is None else compute_kernel_config
    return {
        "math_fidelity": getattr(cfg, "math_fidelity", default.math_fidelity),
        "math_approx_mode": bool(getattr(cfg, "math_approx_mode", default.math_approx_mode)),
        "fp32_dest_acc_en": bool(getattr(cfg, "fp32_dest_acc_en", default.fp32_dest_acc_en)),
        "dst_full_sync_en": bool(getattr(cfg, "dst_full_sync_en", default.dst_full_sync_en)),
    }


# ---------------------------------------------------------------------------
# Host helpers
# ---------------------------------------------------------------------------
def _affine_axis(weight, bias):
    if weight is not None and bias is not None:
        return "weight_bias"
    if weight is not None:
        return "weight"
    if bias is not None:
        return "bias"
    return "no_affine"


def _affine_tiled(weight, bias):
    """weight / bias in the ATen form, (C,) TILE (aten_group_norm Refinement 2), instead of the native packed sticks."""
    present = weight if weight is not None else bias
    return present is not None and present.layout == ttnn.TILE_LAYOUT


def _stats_roles(cores, sample_rows_tiles, channels, num_groups, block_width_tiles):
    """Who writes which (sample, group) of mean / rstd (aten_group_norm Refinement 2), or None for no root.

    The statistics are (N, G) tiles: sample n is row n % 32 of tile row n // 32, and a tile row's 32 groups (a
    WINDOW, w = g // 32) are its two 16-element face rows. A root owns the groups whose first channel lies in its
    channel chunk (each group exactly once). The OWNER of window w of a sample is the root that owns group 32 w; it
    writes that row of the window whole (2 face rows per statistic, disjoint 16-byte-aligned writes). The other
    roots whose groups fall into it (only a root whose first group is not on a window boundary: its first window)
    are its CONTRIBUTORS: each sends its row image (its values on their lanes, zeros elsewhere) to row `rank` of
    the owner's landing tile, and the owner ORs the rows into its own. Only the last window of an owner can have
    contributors. Annotates every root dict in `cores` with its role and returns (most windows a root touches,
    blocks of the landing: the most blocks of an owner that gathers, 0 when no owner gathers)."""
    cpg = channels // num_groups
    roots = [c for c in cores if c["index_in_group"] == 0]
    by_samples = {}
    for c in roots:
        lo_ch = c["block_col_start"] * TILE
        hi_ch = lo_ch + block_width_tiles * TILE
        c["stats_g_lo"] = min(num_groups, -(-lo_ch // cpg))
        c["stats_g_hi"] = min(num_groups, -(-hi_ch // cpg))
        c["stats_sample"] = c["first_tile_row"] // sample_rows_tiles
        c["stats_rank"] = 0
        c["stats_owner"] = c["core"]
        c["stats_contributors"] = 0
        if c["stats_g_hi"] > c["stats_g_lo"]:
            by_samples.setdefault((c["stats_sample"], c["num_blocks"]), []).append(c)
    windows_max = 0
    landing_blocks = 0
    for members in by_samples.values():
        members.sort(key=lambda c: c["stats_g_lo"])
        for c in members:
            lo, hi = c["stats_g_lo"], c["stats_g_hi"]
            windows_max = max(windows_max, (hi - 1) // TILE - lo // TILE + 1)
            if lo % TILE == 0:
                continue
            window = lo // TILE
            owner = next(m for m in members if m["stats_g_lo"] <= window * TILE < m["stats_g_hi"])
            owner["stats_contributors"] += 1
            c["stats_rank"] = owner["stats_contributors"]
            c["stats_owner"] = owner["core"]
        for c in members:
            if c["stats_contributors"]:
                assert c["stats_contributors"] < TILE
                landing_blocks = max(landing_blocks, c["num_blocks"])
    return windows_max, landing_blocks


def _output_memory_axis(input_tensor, memory_config):
    if memory_config is None:
        return "default"
    if memory_config == input_tensor.memory_config():
        return "same"
    if memory_config.memory_layout == _ML.INTERLEAVED:
        return "l1_interleaved" if memory_config.buffer_type == _BT.L1 else "dram_interleaved"
    return "other"


def _num_out_blocks_axis(value):
    if value is None:
        return "none"
    return "auto" if value == -1 else "explicit"


def _on_device(tensor):
    try:
        return tensor.storage_type() == ttnn.StorageType.DEVICE and tensor.is_allocated()
    except Exception:  # noqa: BLE001
        return False


def _channel_split(input_tensor, num_groups, core_grid):
    """The channel split n of the native op for an interleaved input (it defines the packing of weight / bias /
    masks, not this op's work split), and the grid that defines it."""
    device = input_tensor.device()
    n_samples, _, hw, channels = (int(d) for d in input_tensor.shape)
    device_grid = device.compute_with_storage_grid_size()
    aligned = channels % TILE == 0
    if core_grid is None and not aligned:
        # The native grid helper is defined for whole-tile C only; the packing below does not depend on a grid.
        grid = None
    elif core_grid is None:
        grid = ttnn.determine_expected_group_norm_dram_grid_size(
            device=device, num_channels=channels, num_groups=num_groups, input_nhw=n_samples * hw, num_batches=n_samples
        )
    else:
        grid = core_grid
        if grid.x < 1 or grid.y < 1 or grid.x > device_grid.x or grid.y > device_grid.y:
            raise CallRefused(
                f"gen_group_norm: core_grid {grid.x}x{grid.y} is outside the device grid "
                f"{device_grid.x}x{device_grid.y}"
            )
    if not aligned:
        # C not a multiple of 32: the native op reads weight / bias in plain channel order, the n = 1 packing
        # (measured by black-box calls: every other n misplaces the channels past the first chunk).
        return 1, grid
    for n in range(min(int(grid.x), num_groups), 0, -1):
        if channels % n == 0 and (channels // n) % TILE == 0 and num_groups % n == 0:
            return n, grid
    raise CallRefused(
        f"gen_group_norm: no channel split for core_grid x={grid.x}, C={channels}, num_groups={num_groups}"
    )


def _native_takes_grid(grid, n_split, n_samples, tile_rows):
    """Whether the native op takes an explicit core_grid for an interleaved input (it refuses the others, and so
    does this op: a caller's grid is the native op's contract, though this op's work split does not use it).
    The native virtual rows, (grid.x // n) * grid.y, must fit and divide the tile rows of all samples, and hold
    whole samples or whole numbers of rows per sample (rule measured by black-box calls, probe_045 / probe_051)."""
    virtual_rows = (int(grid.x) // n_split) * int(grid.y)
    return (
        0 < virtual_rows <= tile_rows
        and tile_rows % virtual_rows == 0
        and (virtual_rows <= n_samples or virtual_rows % n_samples == 0)
    )


def _unaligned_groups_fit(channels, num_groups):
    """An interleaved input whose C is not a multiple of 32: what the root's group spread needs. Groups that
    divide a tile repeat in every tile column (the padding lanes are groups of their own). Any other group size
    never realigns with the tile columns inside the tensor, so the whole width is one group period, contracted
    to one group-space tile: one lane per group."""
    return TILE % (channels // num_groups) == 0 or num_groups <= TILE


def _resolve_queue_id(queue_id):
    """The command queue of the call: None (the thread's current queue) or the id the caller names, an int or a
    ttnn.QueueId as the native op takes it (anything else: TypeError, as there). Whether the device has that
    queue is the device's own check at dispatch, the one that refuses the native op."""
    if queue_id is None:
        return None
    try:
        if isinstance(queue_id, bool):
            raise TypeError("bool")
        return int(queue_id if isinstance(queue_id, ttnn.QueueId) else ttnn.QueueId(queue_id))
    except (TypeError, ValueError, IndexError, OverflowError) as error:
        raise TypeError(f"gen_group_norm: queue_id must be None, an int or a ttnn.QueueId, got {queue_id!r}") from error


def _validate_call(
    input_tensor,
    num_groups,
    input_mask,
    weight,
    bias,
    memory_config,
    dtype,
    core_grid,
    inplace,
    output_layout,
    num_out_blocks,
    negative_mask,
    use_welford,
):
    """Everything the native op refuses: CallRefused, before any registry decision."""
    if not isinstance(input_tensor, ttnn.Tensor) or not _on_device(input_tensor):
        raise CallRefused("gen_group_norm: the input must be an allocated tensor on a device")
    shape = [int(d) for d in input_tensor.shape]
    if len(shape) != 4:
        raise CallRefused(f"gen_group_norm: the input must have rank 4 (N, 1, H*W, C), got {shape}")
    if shape[1] != 1:
        raise CallRefused(f"gen_group_norm: dim 1 of the input must be 1, got {shape}")
    if not isinstance(num_groups, int) or isinstance(num_groups, bool) or num_groups <= 0:
        raise CallRefused(f"gen_group_norm: num_groups must be greater than 0 (an integer), got {num_groups!r}")
    n_samples, _, hw, channels = shape
    if channels % num_groups != 0:
        raise CallRefused(f"gen_group_norm: C={channels} is not divisible by num_groups={num_groups}")
    if input_tensor.dtype not in (ttnn.bfloat16, ttnn.float32):
        raise CallRefused(f"gen_group_norm: input dtype must be bfloat16 or float32, got {input_tensor.dtype}")
    if dtype is not None and dtype != input_tensor.dtype:
        raise CallRefused("gen_group_norm: the dtype argument must be None or the input's dtype")

    mem = input_tensor.memory_config()
    layout = input_tensor.layout
    interleaved = mem.memory_layout == _ML.INTERLEAVED
    if mem.memory_layout == _ML.WIDTH_SHARDED:
        raise CallRefused("gen_group_norm: a WIDTH_SHARDED input is not supported")
    padded = [int(d) for d in input_tensor.padded_shape]
    if (padded[0] * padded[2]) % TILE != 0:
        raise CallRefused("gen_group_norm: padded N * H*W must be divisible by the tile size (32)")
    if layout == ttnn.TILE_LAYOUT:
        tile_shape = tuple(input_tensor.tile.tile_shape)
        if tile_shape != (TILE, TILE):
            raise CallRefused(f"gen_group_norm: GroupNorm TILE input requires tile shape 32x32, got {tile_shape}")
    out_layout = layout if output_layout is None else output_layout
    if interleaved:
        if layout != ttnn.TILE_LAYOUT:
            raise CallRefused("gen_group_norm: an interleaved (non-sharded) input must be in TILE layout")
        if inplace:
            raise CallRefused("gen_group_norm: Tile layout requires non-inplace tensors (inplace=False)")
        if out_layout != ttnn.TILE_LAYOUT:
            raise CallRefused("gen_group_norm: the output of an interleaved input must be TILE")
        if channels % TILE != 0 and not _unaligned_groups_fit(channels, num_groups):
            raise CallRefused(
                f"gen_group_norm: an interleaved input with C={channels} not a multiple of 32 needs groups that "
                f"divide a tile ({TILE} % (C / num_groups) == 0) or num_groups <= {TILE}, got num_groups={num_groups}"
            )
    elif layout == ttnn.ROW_MAJOR_LAYOUT and hw % TILE != 0:
        raise CallRefused("gen_group_norm: H*W of a ROW_MAJOR input must be a multiple of the tile height (32)")
    elif out_layout == ttnn.ROW_MAJOR_LAYOUT and hw % TILE != 0 and n_samples > 1:
        # The ROW_MAJOR output holds the samples back to back while the TILE input pads each to whole tiles, so
        # a sample's rows start inside another sample's tile row (on another core, with a shard per sample).
        # The native op runs this call and returns rows displaced by the padding (measured: probe_039).
        raise CallRefused(
            "gen_group_norm: a ROW_MAJOR output of several samples needs H*W to be a multiple of 32 "
            "(the samples of a TILE input are padded to whole tiles, the rows of the output are not)"
        )
    elif out_layout == ttnn.TILE_LAYOUT and int(mem.shard_spec.shape[1]) % TILE != 0:
        raise CallRefused("gen_group_norm: a TILE output needs a shard width that is a multiple of 32")
    if inplace and layout == ttnn.TILE_LAYOUT:
        raise CallRefused("gen_group_norm: Tile layout requires non-inplace tensors (inplace=False)")
    if inplace and out_layout != layout:
        raise CallRefused("gen_group_norm: inplace=True needs an output layout that is the input's")

    device = input_tensor.device()
    for name, tensor in (
        ("Weight", weight),
        ("Bias", bias),
        ("Input mask", input_mask),
        ("Negative mask", negative_mask),
    ):
        if tensor is None:
            continue
        if not isinstance(tensor, ttnn.Tensor) or not _on_device(tensor):
            raise CallRefused(f"gen_group_norm: {name} must be on device (an allocated tensor on the input's)")
        if tensor.device() != device:
            raise CallRefused(f"gen_group_norm: {name} is on another device than the input")

    if negative_mask is not None:
        if use_welford:
            raise CallRefused("gen_group_norm: Negative mask is not supported with use_welford=True")
        if interleaved or layout != ttnn.ROW_MAJOR_LAYOUT or out_layout != ttnn.ROW_MAJOR_LAYOUT:
            raise CallRefused("gen_group_norm: negative_mask needs a sharded ROW_MAJOR input and output")

    if num_out_blocks is not None:
        if not isinstance(num_out_blocks, int) or num_out_blocks < -1 or num_out_blocks == 0:
            raise CallRefused(f"gen_group_norm: num_out_blocks must be None, -1 or >= 1, got {num_out_blocks!r}")
        if num_out_blocks >= 1 and core_grid is None:
            raise CallRefused("gen_group_norm: an explicit num_out_blocks needs core_grid")

    if not interleaved and memory_config is not None and memory_config != mem:
        # The result of a sharded input is produced in place of the shard grid, on the cores that hold the input.
        raise CallRefused("gen_group_norm: a sharded input's memory_config must be None or the input's memory config")

    n_split = 1
    zero_volume = n_samples == 0 or hw == 0 or channels == 0
    if mem.memory_layout == _ML.BLOCK_SHARDED and not zero_volume:
        # The native channel split of block shards: the shards across the width.
        n_split = max(1, -(-padded[3] // int(mem.shard_spec.shape[1])))
    if interleaved and not zero_volume:
        n_split, grid = _channel_split(input_tensor, num_groups, core_grid)
        # C not a multiple of 32 is left out: the native virtual columns there are not this op's n (probe_051:
        # the rule with n = 1 refuses grids the native op takes), so every such grid is taken as before.
        if (
            core_grid is not None
            and channels % TILE == 0
            and not _native_takes_grid(grid, n_split, n_samples, padded[0] * padded[2] // TILE)
        ):
            raise CallRefused(
                f"gen_group_norm: Requested core_grid (x={grid.x}, y={grid.y}) is invalid for the input dimensions: "
                f"num_virtual_rows={(int(grid.x) // n_split) * int(grid.y)} must be at most and divide the "
                f"{padded[0] * padded[2] // TILE} tile rows, and be divisible by num_batches={n_samples}"
            )
        if num_out_blocks is not None and num_out_blocks >= 1:
            block_h = max(1, (padded[0] * padded[2] // TILE) // int(grid.y))
            if num_out_blocks > block_h:
                raise CallRefused(
                    f"gen_group_norm: num_out_blocks={num_out_blocks} exceeds the per-core block height {block_h}"
                )

    if weight is not None and bias is not None:
        if weight.dtype != bias.dtype or weight.layout != bias.layout:
            raise CallRefused("gen_group_norm: weight and bias must share dtype and layout")
    # Packed length: n chunks of C / n channels, each zero-padded to a multiple of 32.
    chunk = -(-(channels // n_split) // TILE) * TILE
    for name, tensor in (("weight", weight), ("bias", bias)):
        if tensor is None:
            continue
        if tensor.layout == ttnn.TILE_LAYOUT:
            # The ATen form (aten_group_norm Refinement 2): a (C,) TILE tensor, channel c on row 0, column c % 32 of
            # tile c // 32, read as it is by the root's reader (_affine_tiled). Interleaved inputs only (the shard
            # regime reads its weight / bias per shard chunk in the packed form).
            if [int(d) for d in tensor.shape] != [channels] or not interleaved:
                raise CallRefused(
                    f"gen_group_norm: a TILE {name} must be the ATen form ({channels},) of an interleaved input, got "
                    f"{[int(d) for d in tensor.shape]}"
                )
            if tensor.dtype not in (ttnn.bfloat16, ttnn.float32):
                raise CallRefused(f"gen_group_norm: {name} must be bfloat16 or float32")
            if tensor.memory_config().memory_layout != _ML.INTERLEAVED:
                raise CallRefused(f"gen_group_norm: {name} must be interleaved")
            continue
        if tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise CallRefused(f"gen_group_norm: {name} must be ROW_MAJOR sticks [1, 1, K, 32]")
        if tensor.dtype not in (ttnn.bfloat16, ttnn.float32):
            raise CallRefused(f"gen_group_norm: {name} must be bfloat16 or float32")
        tshape = [int(d) for d in tensor.shape]
        volume = 1
        for d in tshape:
            volume *= d
        # Exactly the packed length of this call's n (interleaved: the native virtual columns; sharded: the
        # shards across the width).
        if not tshape or tshape[-1] != TILE or volume != n_split * chunk:
            raise CallRefused(
                f"gen_group_norm: {name} shape {tshape} is not the packed form [1, 1, {n_split * chunk // TILE}, 32]"
            )
        if tensor.memory_config().memory_layout != _ML.INTERLEAVED:
            raise CallRefused(f"gen_group_norm: {name} must be interleaved")

    if input_mask is not None:
        if input_mask.layout != ttnn.TILE_LAYOUT:
            raise CallRefused("gen_group_norm: input_mask must be TILE")
        mshape = [int(d) for d in input_mask.shape]
        allowed_g = [num_groups]
        if layout == ttnn.TILE_LAYOUT and hw % TILE != 0:
            allowed_g.append(2 * num_groups)
        # dim 3 is 32 * block_wt of the native packing (the tile span of a group inside its channel chunk).
        if (
            len(mshape) != 4
            or mshape[1] not in allowed_g
            or mshape[2] != TILE
            or mshape[3] <= 0
            or mshape[3] % TILE != 0
            or mshape[3] > chunk
        ):
            raise CallRefused(
                f"gen_group_norm: input_mask shape {mshape} is not a native form "
                f"[1, {num_groups}, 32, 32 * block_wt] of this call"
            )


# ---------------------------------------------------------------------------
# 4. validate_native(): the engine's call checks (aten_group_norm.validate runs first and refuses what the engine would)
# ---------------------------------------------------------------------------
_VALIDATED = {}


def _signature(
    input_tensor,
    num_groups,
    epsilon,
    input_mask,
    weight,
    bias,
    memory_config,
    dtype,
    core_grid,
    inplace,
    output_layout,
    num_out_blocks,
    cfg,
    negative_mask,
    use_welford,
):
    def tensor_sig(t):
        if t is None:
            return None
        try:
            return (tuple(int(d) for d in t.shape), str(t.dtype), str(t.layout), str(t.memory_config()), _on_device(t))
        except Exception:  # noqa: BLE001
            return ("host", id(t))

    try:
        device = input_tensor.device()
        dev_grid = device.compute_with_storage_grid_size()
        dev_sig = (device.id(), int(dev_grid.x), int(dev_grid.y))
    except Exception:  # noqa: BLE001
        dev_sig = None
    return (
        tensor_sig(input_tensor),
        num_groups,
        struct.pack("<f", float(epsilon)),
        tensor_sig(input_mask),
        tensor_sig(weight),
        tensor_sig(bias),
        None if memory_config is None else str(memory_config),
        None if dtype is None else str(dtype),
        None if core_grid is None else (int(core_grid.x), int(core_grid.y)),
        bool(inplace),
        None if output_layout is None else str(output_layout),
        num_out_blocks,
        (str(cfg["math_fidelity"]), cfg["math_approx_mode"], cfg["fp32_dest_acc_en"], cfg["dst_full_sync_en"]),
        tensor_sig(negative_mask),
        bool(use_welford),
        dev_sig,
    )


def validate_native(
    input_tensor,
    *,
    num_groups,
    epsilon=1e-12,
    input_mask=None,
    weight=None,
    bias=None,
    memory_config=None,
    dtype=None,
    core_grid=None,
    inplace=True,
    output_layout=None,
    num_out_blocks=None,
    compute_kernel_config=None,
    negative_mask=None,
    use_welford=False,
    queue_id=None,
):
    """Runtime gate. Malformed call -> ValueError; cell outside SUPPORTED -> UnsupportedAxisValue; cell in
    EXCLUSIONS -> ExcludedCell. Returns the resolved compute config and the registry cell."""
    _resolve_queue_id(queue_id)
    _validate_call(
        input_tensor,
        num_groups,
        input_mask,
        weight,
        bias,
        memory_config,
        dtype,
        core_grid,
        inplace,
        output_layout,
        num_out_blocks,
        negative_mask,
        use_welford,
    )
    cfg = _resolve_compute_config(compute_kernel_config, input_tensor.dtype, use_welford)
    mem = input_tensor.memory_config()
    present = weight if weight is not None else bias
    axes = {
        "dtype": input_tensor.dtype,
        "fp32_dest_acc_en": cfg["fp32_dest_acc_en"],
        "affine": _affine_axis(weight, bias),
        "affine_dtype": present.dtype if present is not None else "none",
        "input_mask": "given" if input_mask is not None else "none",
        "use_welford": bool(use_welford),
        "memory_layout": mem.memory_layout,
        "in_buffer": mem.buffer_type,
        "layout": input_tensor.layout,
        "output_layout": "inherit" if output_layout is None else output_layout,
        "output_memory": _output_memory_axis(input_tensor, memory_config),
        "inplace": bool(inplace),
        "core_grid": "none" if core_grid is None else "explicit",
        "num_out_blocks": _num_out_blocks_axis(num_out_blocks),
        "negative_mask": "given" if negative_mask is not None else "none",
        "orientation": mem.shard_spec.orientation if mem.memory_layout != _ML.INTERLEAVED else "none",
    }
    inputs = ([int(d) for d in input_tensor.shape], int(num_groups))
    for axis_name, tagger in NATIVE_INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in NATIVE_SUPPORTED.items():
        if axis in SIZE_AXES:
            continue
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_group_norm: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in NATIVE_EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_group_norm: unsupported combination (refinement candidate): {exc}")
    return cfg, axes


# ---------------------------------------------------------------------------
# Plan (BB-08): the one object the program is built from
# ---------------------------------------------------------------------------
def _row_work_split(n_samples, sample_rows_tiles, tail_valid_rows, grid_x, num_cores, position_offset=0, col_start=0):
    """resident_row_split, one channel chunk: (cores_per_sample, nominal block_rows_tiles, per-core assignments).
    The chunk starts at tile column `col_start` and has `num_cores` cores: the positions from `position_offset`
    on in row-major order, position p being (p % grid_x, p // grid_x); a sample's group is a run of consecutive
    positions, taken from its end when GROUP_PLACEMENT_REVERSED."""
    cores = []
    if n_samples <= num_cores:
        cores_per_sample = max(1, min(num_cores // n_samples, sample_rows_tiles // MIN_BLOCK_ROWS_TILES))

        def core_at(sample, index):
            if GROUP_PLACEMENT_REVERSED:
                index = cores_per_sample - 1 - index
            position = position_offset + sample * cores_per_sample + index
            return (position % grid_x, position // grid_x)

        base, rem = divmod(sample_rows_tiles, cores_per_sample)
        block_rows_tiles = base + (1 if rem else 0)
        for sample in range(0, n_samples, BLOCK_SAMPLES):
            row = sample * sample_rows_tiles
            for index in range(cores_per_sample):
                # The remainder rows go to the first cores; with a padded tail they go to the last cores instead,
                # so that the core masking the tail in place holds a full nominal block (its ring is at its base).
                heavy = index >= cores_per_sample - rem if tail_valid_rows else index < rem
                rows = base + (1 if heavy else 0)
                cores.append(
                    {
                        "core": core_at(sample, index),
                        "root": core_at(sample, 0),
                        "index_in_group": index,
                        "num_blocks": 1,
                        "first_tile_row": row,
                        "block_rows_tiles": rows,
                        "block_col_start": col_start,
                        # Interleaved: C is whole tiles, so the packed weight / bias is one stick per column.
                        "affine_stick_start": col_start,
                        "masks_tail": int(bool(tail_valid_rows) and index == cores_per_sample - 1),
                    }
                )
                row += rows
    else:
        # More samples than cores: every core owns whole samples and is its own group root.
        cores_per_sample = 1
        block_rows_tiles = sample_rows_tiles
        base, rem = divmod(n_samples, num_cores)
        sample = 0
        for index in range(num_cores):
            owned = base + (1 if index < rem else 0)
            flat = position_offset + index
            cores.append(
                {
                    "core": (flat % grid_x, flat // grid_x),
                    "root": (flat % grid_x, flat // grid_x),
                    "index_in_group": 0,
                    "num_blocks": owned,
                    "first_tile_row": sample * sample_rows_tiles,
                    "block_rows_tiles": sample_rows_tiles,
                    "block_col_start": col_start,
                    "affine_stick_start": col_start,
                    "masks_tail": int(bool(tail_valid_rows)),
                }
            )
            sample += owned
    return cores_per_sample, block_rows_tiles, cores


def _banked_columns(device, grid_x, num_banks):
    """Banked split: the grid column (logical x) of each DRAM bank's cores, or None when the device does not offer
    one column per bank on the bank's own side. The sides are read off the device: its optimal worker per bank
    for the write NoC is the core next to the bank's endpoint, so the distinct x of those workers are the first
    grid columns of the chip's halves, and a bank takes a column of its half."""
    try:
        workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
    except Exception:  # noqa: BLE001  no such query on this device: no banked plan
        return None
    if len(workers) != num_banks:
        return None
    side_starts = sorted({int(w.x) for w in workers})
    columns = []
    taken = {}
    for worker in workers:
        start = int(worker.x)
        end = min([x for x in side_starts if x > start] + [grid_x])
        column = start + taken.get(start, 0)
        taken[start] = taken.get(start, 0) + 1
        if column >= end:
            return None
        columns.append(column)
    return columns


def _banked_work_split(ref_cores, columns, grid_y):
    """Banked split: (cores_per_sample, nominal block_rows_tiles, most slots of a core, per-core assignments), or
    None when the reference ranges cannot be dealt out. `ref_cores` are the cores of the one-chunk row split of
    the (one) sample: each is a row range and a gather row. The `grid_y` cores of a bank's grid column share those
    ranges in order; a core's ranges ("slots") all have the same number of tile rows (the kernels walk a block
    as slots x rows), so the cores are dealt to the runs of equal ranges in proportion to their tiles."""
    runs = []  # [first reference index, count, tile rows per range]
    for index, ref in enumerate(ref_cores):
        if runs and runs[-1][2] == ref["block_rows_tiles"]:
            runs[-1][1] += 1
        else:
            runs.append([index, 1, ref["block_rows_tiles"]])
    if len(runs) > grid_y or any(count < 1 for _, count, _ in runs):
        return None
    total = sum(count * rows for _, count, rows in runs)
    shares = [max(1, (grid_y * count * rows) // total) for _, count, rows in runs]
    while sum(shares) < grid_y:  # the cores left over go where a core holds the most tiles
        heaviest = max(range(len(runs)), key=lambda k: runs[k][1] * runs[k][2] / shares[k])
        shares[heaviest] += 1
    while sum(shares) > grid_y:
        lightest = min(
            (k for k in range(len(runs)) if shares[k] > 1), key=lambda k: runs[k][1] * runs[k][2] / shares[k]
        )
        shares[lightest] -= 1
    if any(share > count for share, (_, count, _) in zip(shares, runs)):
        return None
    spans = []  # per core of a column: (first reference index, slots, tile rows per slot)
    for share, (first, count, rows) in zip(shares, runs):
        base, rem = divmod(count, share)
        for k in range(share):
            slots = base + (1 if k < rem else 0)
            spans.append((first, slots, rows))
            first += slots
    cores = []
    for col, x in enumerate(columns):
        for y, (first, slots, rows) in enumerate(spans):
            cores.append(
                {
                    "core": (x, y),
                    "root": (x, 0),
                    "index_in_group": first,  # the gather row of the core's first slot (0: the root)
                    "num_blocks": 1,
                    "first_tile_row": ref_cores[first]["first_tile_row"],
                    "block_rows_tiles": rows,
                    "num_slots": slots,
                    "block_col_start": col,
                    "affine_stick_start": col,
                    "masks_tail": 0,
                }
            )
    return grid_y, max(rows for _, _, rows in spans), max(slots for _, slots, _ in spans), cores


def _two_pass_work_split(n_samples, sample_rows_tiles, tensor_cols_tiles, grid_x, grid_y, columns, sub_rows):
    """streamed_two_pass: (cores_per_sample, most slots of a core, gather rows, most tile rows of a core, per-core
    assignments), or None when the grid does not hold a core per (sample, tile column).

    A combine group is one tile column of one sample, on `cores_per_sample` cores that share its tile rows in
    order. A core's rows are cut into slots (sub-blocks) of `sub_rows` tile rows, the last one what is left; every
    slot is one gather row of the group (`index_in_group` is the row of the core's first slot, 0 on the root).

    Placement: `columns` (the grid column of each DRAM bank's cores, _banked_columns) when the tile columns are
    the banks and a grid column divides evenly among the samples: the banked split's placement, a bank's cores on
    its own side of the chip and the group a run of a grid column. Otherwise consecutive runs in row-major order,
    as for any channel chunk."""
    num_groups_of_cores = n_samples * tensor_cols_tiles
    banked = columns is not None and len(columns) == tensor_cols_tiles and grid_y % n_samples == 0
    cores_per_sample = grid_y // n_samples if banked else (grid_x * grid_y) // num_groups_of_cores
    cores_per_sample = min(cores_per_sample, sample_rows_tiles // MIN_BLOCK_ROWS_TILES)
    if cores_per_sample < 1:
        return None

    def core_at(sample, col, index):
        if banked:
            return (columns[col], sample * cores_per_sample + index)
        position = (sample * tensor_cols_tiles + col) * cores_per_sample + index
        return (position % grid_x, position // grid_x)

    base, rem = divmod(sample_rows_tiles, cores_per_sample)
    cores = []
    gather_rows = slots_nominal = 0
    for sample in range(n_samples):
        for col in range(tensor_cols_tiles):
            row = sample * sample_rows_tiles
            gather_row = 0
            for index in range(cores_per_sample):
                rows = base + (1 if index < rem else 0)
                slots = -(-rows // sub_rows)
                cores.append(
                    {
                        "core": core_at(sample, col, index),
                        "root": core_at(sample, col, 0),
                        "index_in_group": gather_row,  # the gather row of the core's first slot (0: the root)
                        "num_blocks": 1,
                        "first_tile_row": row,
                        "block_rows_tiles": sub_rows,  # tile rows of a full slot
                        "num_slots": slots,
                        "last_slot_rows": rows - (slots - 1) * sub_rows,
                        "block_col_start": col,
                        "affine_stick_start": col,
                        "masks_tail": 0,
                    }
                )
                row += rows
                gather_row += slots
                slots_nominal = max(slots_nominal, slots)
            gather_rows = max(gather_rows, gather_row)
    return cores_per_sample, slots_nominal, gather_rows, base + (1 if rem else 0), cores


def _shard_work_split(input_tensor, n_samples, sample_rows_tiles, tail_valid_rows):
    """shard_resident: (block_width_tiles, cores_per_sample, nominal block_rows_tiles, blocks per shard, per-core
    assignments), read off the input's shard spec. Shard (r, c) holds tile rows [r * S, (r + 1) * S) of the tensor
    and channel chunk c; a combine group is the shards of one sample and one chunk, its root the shard with the
    sample's first rows. A shard of several whole samples is that many blocks on its core, each a group of its own.

    Shard -> core: HEIGHT_SHARDED shards follow the grid in the spec's orientation. BLOCK_SHARDED shards are a 2D
    grid: ROW_MAJOR puts the chunks along x and the rows along y, COL_MAJOR the chunks along y and the rows
    along x.

    A ROW_MAJOR shard may be any number of channels wide: its block is the tile columns that cover it, the
    lanes past the shard width being padding the kernels keep at zero.
    """
    mem = input_tensor.memory_config()
    spec = mem.shard_spec
    block = mem.memory_layout == _ML.BLOCK_SHARDED
    row_major = spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
    shard_h, shard_w = (int(v) for v in spec.shape)
    tensor_w = int(input_tensor.padded_shape[3])
    if shard_h % TILE != 0 or (input_tensor.layout == ttnn.TILE_LAYOUT and shard_w % TILE != 0):
        raise CallRefused(
            f"gen_group_norm: a shard must be whole tile rows (and whole tiles for a TILE input), got "
            f"{[shard_h, shard_w]}"
        )
    shard_rows_tiles = shard_h // TILE
    chunk_tiles = -(-shard_w // TILE)
    if tensor_w % shard_w != 0 or (not block and shard_w != tensor_w):
        raise CallRefused(f"gen_group_norm: shards of {shard_w} channels do not tile the {tensor_w} channels")
    n_chunks = tensor_w // shard_w
    shard_blocks = 1
    if n_samples > 1 and sample_rows_tiles % shard_rows_tiles != 0:
        if shard_rows_tiles % sample_rows_tiles != 0:
            raise CallRefused(
                f"gen_group_norm: a shard of {shard_h} rows cuts samples of {sample_rows_tiles * TILE} rows "
                "(a shard must lie inside one sample or hold whole samples)"
            )
        shard_blocks = shard_rows_tiles // sample_rows_tiles
    cores_per_sample = 1 if shard_blocks > 1 else -(-sample_rows_tiles // shard_rows_tiles)
    row_shards = -(-n_samples // shard_blocks) if shard_blocks > 1 else n_samples * cores_per_sample

    box = spec.grid.bounding_box()
    x0, y0 = int(box.start.x), int(box.start.y)
    grid_w, grid_h = int(box.end.x) - x0 + 1, int(box.end.y) - y0 + 1
    if block:
        along_rows, along_chunks = (grid_h, grid_w) if row_major else (grid_w, grid_h)
        if row_shards > along_rows or n_chunks > along_chunks:
            raise CallRefused("gen_group_norm: the shard grid does not hold the input's shards")

        def core_of(r, c):
            return (x0 + c, y0 + r) if row_major else (x0 + r, y0 + c)

    else:
        ordered = ttnn.corerange_to_cores(spec.grid, None, row_major)
        if row_shards > len(ordered):
            raise CallRefused("gen_group_norm: the shard grid does not hold the input's shards")

        def core_of(r, c):
            return (int(ordered[r].x), int(ordered[r].y))

    cores = []
    for r in range(row_shards if shard_blocks > 1 else 0):
        # Whole samples per shard: every sample is a block of its own group on the shard's core.
        for chunk in range(n_chunks):
            cores.append(
                {
                    "core": core_of(r, chunk),
                    "root": core_of(r, chunk),
                    "index_in_group": 0,
                    "num_blocks": min(shard_blocks, n_samples - r * shard_blocks),
                    "first_tile_row": r * shard_rows_tiles,
                    "block_rows_tiles": sample_rows_tiles,
                    "block_col_start": chunk * chunk_tiles,
                    "affine_stick_start": chunk * chunk_tiles,
                    "masks_tail": int(bool(tail_valid_rows)),
                }
            )
    for sample in range(n_samples if shard_blocks == 1 else 0):
        for index in range(cores_per_sample):
            r = sample * cores_per_sample + index
            rows = min(shard_rows_tiles, sample_rows_tiles - index * shard_rows_tiles)
            masks_tail = int(bool(tail_valid_rows) and index == cores_per_sample - 1)
            if masks_tail and rows != shard_rows_tiles:
                # The tail mask is applied in place at the ring base of the centred block (a full shard).
                raise CallRefused(
                    "gen_group_norm: H*W not a multiple of 32 with a partly filled last shard is not supported"
                )
            for chunk in range(n_chunks):
                cores.append(
                    {
                        "core": core_of(r, chunk),
                        "root": core_of(sample * cores_per_sample, chunk),
                        "index_in_group": index,
                        "num_blocks": 1,
                        "first_tile_row": r * shard_rows_tiles,
                        "block_rows_tiles": rows,
                        "block_col_start": chunk * chunk_tiles,
                        # Packed weight / bias: n_chunks chunks, each padded to whole sticks.
                        "affine_stick_start": chunk * chunk_tiles,
                        "masks_tail": masks_tail,
                    }
                )
    return chunk_tiles, cores_per_sample, shard_rows_tiles // shard_blocks, shard_blocks, cores


def _build_plan(
    input_tensor,
    *,
    num_groups,
    weight,
    bias,
    cfg,
    output_layout=None,
    inplace=False,
    col_chunks=1,
    banked_columns=None,
    stage_rows_tiles=None,
    stat_dtype=None,
    compact_stats=False,
    two_pass_rows=None,
    l1_budget_bytes=None,
    write_stats=False,
):
    """The plan of one split. `banked_columns` (the grid column of each tile column's cores) asks for the banked
    split; the plan comes back with row_slots False when the reference ranges cannot be dealt out.
    `two_pass_rows` (the tile rows of a sub-block) asks for the streamed two pass, placed on `banked_columns`
    where they hold; the plan comes back with two_pass False when the grid does not hold its groups.
    `l1_budget_bytes` (None: L1_BUDGET_BYTES) is the L1 the plan is judged against.
    `stage_rows_tiles` (None: the block), `stat_dtype` (None: the DEST format) and `compact_stats` are the shard
    fallbacks of _shard_plan; the plan comes back with compact_stats False where the scheme does not hold.
    `write_stats` (aten_group_norm Refinement 2): the program also writes mean and rstd, (N, G) tiles of the
    input's dtype, from the group roots (_stats_roles)."""
    device = input_tensor.device()
    # Layout legs (shard_resident only; an interleaved input and its output are TILE): the math is on tiles, a
    # ROW_MAJOR input is tilized after load and a ROW_MAJOR output untilized before store, inside the program.
    input_row_major = input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT
    output_row_major = (input_tensor.layout if output_layout is None else output_layout) == ttnn.ROW_MAJOR_LAYOUT
    # Shard width not a multiple of 32 (ROW_MAJOR in and out): sticks are staged in a zero-padded block.
    sticks_padded = False
    shard_stick_bytes = 0
    n_samples, _, hw, channels = (int(d) for d in input_tensor.shape)
    grid = device.compute_with_storage_grid_size()
    grid_x, grid_y = int(grid.x), int(grid.y)
    num_cores = grid_x * grid_y

    sample_rows_tiles = -(-hw // TILE)
    tensor_cols_tiles = -(-channels // TILE)
    block_width_tiles = tensor_cols_tiles  # resident_row_split: channels are not split across cores
    channels_per_group = channels // num_groups
    group_lanes = min(channels_per_group, TILE)
    group_tiles = max(1, channels_per_group // TILE)
    pivot_rows_tiles = min(PIVOT_ROWS_TILES, sample_rows_tiles)
    # H*W not a multiple of 32: the sample's last tile row holds `tail_valid_rows` real rows, the rest is
    # padding of unknown content. The core that owns that tile row masks it after centring (masks_tail), and
    # the pivot is the mean of real positions only.
    tail_valid_rows = hw % TILE
    pivot_positions = min(TILE * pivot_rows_tiles, hw)
    pivot_tail_rows = tail_valid_rows if pivot_rows_tiles == sample_rows_tiles else 0
    # Straddling groups (C/G neither a divisor nor a multiple of 32). Group and tile boundaries coincide every
    # `group_period_tiles` tile columns (lcm(C/G, 32) channels, at most 32 whole groups). The root spreads each
    # period through one group-space tile (lane = group) with one lane-membership tile per column of the period.
    group_straddling = tag_group_alignment(([n_samples, 1, hw, channels], num_groups), {}) == "straddling_groups"
    group_period_tiles = math.lcm(channels_per_group, TILE) // TILE if group_straddling else 1
    shard_resident = input_tensor.memory_config().memory_layout != _ML.INTERLEAVED
    # Channels the membership tiles of a period cover (the period's lanes; fewer when the period is cut short).
    spread_channels = group_period_tiles * TILE
    if group_straddling and not shard_resident and tensor_cols_tiles % group_period_tiles != 0:
        # C not a multiple of 32: the tensor ends inside a period. The whole width is then the one period
        # (at most 32 groups, validated), and the padding lanes past C belong to no group: they add nothing to
        # a group's sums and get a zero pivot, scale and shift.
        group_period_tiles = tensor_cols_tiles
        spread_channels = channels

    shard_blocks = 1
    if shard_resident:
        # The caller's shard grid is the work split: one block = one shard (or each of its whole samples), on the
        # core that holds it.
        block_width_tiles, cores_per_sample, block_rows_tiles, shard_blocks, cores = _shard_work_split(
            input_tensor, n_samples, sample_rows_tiles, tail_valid_rows
        )
        shard_width = int(input_tensor.memory_config().shard_spec.shape[1])
        whole_groups = shard_width % channels_per_group == 0
        if whole_groups and block_width_tiles % group_period_tiles != 0 and shard_width // channels_per_group <= TILE:
            # Straddling groups in a shard that is not whole tiles wide: the shard ends inside a group period.
            # The block is then the one period (one lane of the group-space tile per group), and the padding
            # lanes past the shard width belong to no group, as for an interleaved C that is not whole tiles.
            group_period_tiles = block_width_tiles
            spread_channels = shard_width
        # Whole groups per shard, in a tile-column structure the root's spread holds: whole periods, or the one
        # cut short above (groups inside a tile or of whole tiles repeat in every column: the padding lanes of a
        # shard that is not whole tiles wide then form groups of their own, all zero).
        if not whole_groups or block_width_tiles % group_period_tiles != 0:
            raise CallRefused(
                f"gen_group_norm: a shard of {shard_width} channels ({block_width_tiles} tile columns) does not "
                f"hold whole groups of {channels_per_group} channels"
            )
        if input_row_major and output_row_major:
            sticks_padded = shard_width % TILE != 0
            shard_stick_bytes = shard_width * (4 if input_tensor.dtype == ttnn.float32 else 2)
    row_slots = False
    two_pass = False
    max_core_rows_tiles = 0
    if not shard_resident and two_pass_rows is not None:
        # Streamed two pass: one tile column per core, its rows in sub-blocks (slots) that are loaded twice.
        split = _two_pass_work_split(
            n_samples, sample_rows_tiles, tensor_cols_tiles, grid_x, grid_y, banked_columns, two_pass_rows
        )
        if split is not None:
            row_slots = two_pass = True
            block_width_tiles = 1
            col_chunks = tensor_cols_tiles
            block_rows_tiles = two_pass_rows
            cores_per_sample, slots_nominal, gather_rows, max_core_rows_tiles, cores = split
            # What is resident: the input ring, a whole number of sub-blocks.
            nominal_block_tiles = TWO_PASS_RING_CHUNKS * two_pass_rows
    elif not shard_resident and banked_columns is not None:
        # Banked split: one tile column per core, the row ranges of the one-chunk row split as its slots.
        gather_rows, _, ref_cores = _row_work_split(n_samples, sample_rows_tiles, tail_valid_rows, grid_x, num_cores)
        banked = _banked_work_split(ref_cores, banked_columns, grid_y)
        if banked is not None:
            row_slots = True
            block_width_tiles = 1
            col_chunks = tensor_cols_tiles
            cores_per_sample, block_rows_tiles, slots_nominal, cores = banked
            nominal_block_tiles = max(c["block_rows_tiles"] * c["num_slots"] for c in cores)
    if shard_resident or row_slots:
        pass
    else:
        # `col_chunks` equal channel chunks, each with an equal run of cores (every chunk uses the same number,
        # so the combine groups stay consecutive runs of the grid).
        assert tensor_cols_tiles % col_chunks == 0 and col_chunks <= num_cores
        block_width_tiles = tensor_cols_tiles // col_chunks
        cores = []
        for chunk in range(col_chunks):
            cores_per_sample, block_rows_tiles, chunk_cores = _row_work_split(
                n_samples,
                sample_rows_tiles,
                tail_valid_rows,
                grid_x,
                num_cores // col_chunks,
                position_offset=len(cores),
                col_start=chunk * block_width_tiles,
            )
            cores += chunk_cores
    # Bank stagger: the column a core's load, normalize and store walks start at. Consecutive pages of a tile row
    # lie on consecutive DRAM banks, so cores that start at different columns are on different banks at any
    # moment. A resident shard is neither loaded nor stored: column 0.
    for flat, c in enumerate(cores):
        c["stagger_col"] = flat % block_width_tiles if BANK_STAGGER and not shard_resident else 0
        # Tile rows of the core's last slot (streamed two pass: what its rows leave; else a slot like the others).
        c.setdefault("last_slot_rows", c["block_rows_tiles"])
    # Spread exchange: a block narrower than the group period. The roots of one sample's chunks of one period
    # ("peers", in column order) trade partial group sums; a root's membership tiles are those of its columns.
    spread_exchange = group_straddling and block_width_tiles % group_period_tiles != 0
    assert not spread_exchange or (not shard_resident and group_period_tiles % block_width_tiles == 0)
    spread_peers = group_period_tiles // block_width_tiles if spread_exchange else 0
    spread_tiles = min(group_period_tiles, block_width_tiles) if group_straddling else SPREAD_MATRICES
    if spread_exchange:
        periods = {}
        for c in cores:
            if c["index_in_group"] == 0:
                key = (c["first_tile_row"], c["block_col_start"] // group_period_tiles)
                periods.setdefault(key, []).append(c)
        for roots in periods.values():
            roots.sort(key=lambda c: c["block_col_start"])
            assert len(roots) == spread_peers
            for index, c in enumerate(roots):
                c["spread_peer_index"] = index
                c["spread_peer_roots"] = [peer["core"] for peer in roots]
    # Combine groups (one root each): the cores sharing a root, in index order.
    groups = {}
    for c in cores:
        groups.setdefault(c["root"], []).append(c)
    groups = [
        {"root": root, "cores": [c["core"] for c in sorted(members, key=lambda c: c["index_in_group"])]}
        for root, members in groups.items()
    ]

    if not row_slots:
        # A block is `slots` x rows tiles. Without the banked split a slot is a tile column of the block and the
        # gather has one row per core of the group.
        slots_nominal = block_width_tiles
        gather_rows = cores_per_sample
        nominal_block_tiles = block_rows_tiles * block_width_tiles
        for c in cores:
            c["num_slots"] = block_width_tiles
    assert all(c["block_rows_tiles"] == block_rows_tiles for c in cores if c["masks_tail"])
    gather_tiles_per_col = -(-gather_rows // TILE)
    if shard_resident:
        # Nothing is loaded or stored: one credit hand-over per block on each side.
        load_batch_tiles = store_batch_tiles = nominal_block_tiles
    else:
        assert spread_exchange or block_width_tiles % group_period_tiles == 0
        # Barrier / hand-over quanta only: a ragged last batch is issued as it is, so neither has to divide the block.
        load_batch_tiles = min(nominal_block_tiles, BANKED_LOAD_BATCH_TILES if row_slots else LOAD_BATCH_TILES_MAX)
        store_batch_tiles = min(nominal_block_tiles, STORE_BATCH_TILES_MAX)
    # Streamed block: a loaded bfloat16 block only. A resident shard is there at once, and a float32 block is
    # centred through an id that is unpacked straight to DEST, which normalize_block cannot read the block by.
    # The chunks are runs of slots: tile columns of the block, or (banked split) its row ranges.
    streamed = (
        not shard_resident
        and input_tensor.dtype != ttnn.float32
        and (row_slots or sample_rows_tiles * block_width_tiles >= STREAM_MIN_SAMPLE_TILES)
    )
    stream_cols = min(slots_nominal, -(-STREAM_CHUNK_TILES // block_rows_tiles)) if streamed else slots_nominal
    if two_pass:
        # The chunk of a two-pass block is one slot, its sub-block (float32 as well: both passes centre into
        # cb_centred_tiles and read it back, nothing is read through cb_input_tiles by the FPU). The input ring
        # is the throttle: the reader has a sub-block's pages only once the compute kernel let one go.
        streamed = False
        stream_cols = 1
    # Columns per centre + moments chunk and per moment hand-over of a core (compute kernel and writer walk the
    # hand-off by it): the stream chunk, or the whole block on the core that masks a padded tail in place.
    # Load throttle: only where the block has more chunks than the reader may run ahead. The tail-masking core
    # takes its block as one chunk, so it is not throttled (it would wait for a credit that needs the whole block).
    stream_chunks = -(-slots_nominal // stream_cols)
    load_ahead_chunks = LOAD_AHEAD_CHUNKS if streamed and stream_chunks > LOAD_AHEAD_CHUNKS else 0
    # Slots of one moment hand-over, which the rendezvous CBs and the work rings are sized by: the block's
    # (the writer pops the hand-off once per block), or a sub-block's (streamed two pass: once per sub-block).
    handoff_slots = stream_cols if two_pass else slots_nominal
    for c in cores:
        one_chunk = bool(tail_valid_rows and c["masks_tail"])
        c["moment_chunk_cols"] = slots_nominal if one_chunk else stream_cols
        c["load_ahead_chunks"] = 0 if one_chunk else load_ahead_chunks
    # cb_output_tiles capacity = the writes in flight per writer barrier; never more than a block.
    output_depth_batches = BANKED_OUTPUT_DEPTH_BATCHES if row_slots else OUTPUT_DEPTH_BATCHES
    if two_pass:
        output_depth_batches = TWO_PASS_OUTPUT_DEPTH_BATCHES
    output_window_tiles = (
        nominal_block_tiles
        if output_depth_batches is None
        else min(nominal_block_tiles, output_depth_batches * store_batch_tiles)
    )

    present = weight if weight is not None else bias
    affine_dtype = present.dtype if present is not None else input_tensor.dtype
    if stat_dtype is None:
        stat_dtype = ttnn.float32 if cfg["fp32_dest_acc_en"] else ttnn.bfloat16
    stage_rows_tiles = block_rows_tiles if stage_rows_tiles is None else stage_rows_tiles
    # Packed solve (root): the per-column stat rows share the rows of one tile, so the SFPU solve runs on
    # ceil(block_width / 32) tiles instead of block_width. The rows are packed and unpacked by matmuls against
    # 0 / 1 selectors, where the statistics are the FPU's SrcA operand (about 10 mantissa bits): exact for
    # bfloat16 statistics (bit-identical results, measured), lossy for float32 ones (relative RMS of a float32
    # cell 0.00090 -> 0.00104, measured), which therefore keep one row tile per column.
    # Compact statistics hold for a resident shard of whole group periods of straddling groups (the group-space
    # tile of a period is what the cores trade); `group_cols` is the periods of a block.
    compact_stats = bool(compact_stats and shard_resident and group_straddling)
    group_cols = block_width_tiles // spread_tiles if compact_stats else 0
    # Writing mean / rstd reads them off the solve's per-column rows (one row tile per column, float32 statistics):
    # neither the packed solve nor the solo combine (both bfloat16 statistics only) takes part.
    solve_packed = (
        block_width_tiles >= SOLVE_PACK_MIN_COLS
        and stat_dtype == ttnn.bfloat16
        and not compact_stats
        and not write_stats
    )
    # Solo combine: a group of one core hands the pivot, its moments and the scale / shift rows to itself inside
    # the compute kernel (no multicast to itself, no scatter / gather through the writer). The moment rows are
    # then copied where the gather reduce summed them: the same bits for bfloat16 statistics, not for float32
    # ones (the reduce rounds them through the FPU; a float32 cell differed in 13 % of its elements, measured),
    # which keep the rendezvous path.
    solo_group = (
        SOLO_COMBINE
        and cores_per_sample == 1
        and stat_dtype == ttnn.bfloat16
        and not compact_stats
        and not row_slots  # a slot's moment rows go to a gather row of their own: through the writer
        and not write_stats
    )
    # Exact pivot: a float32 input whose statistics are float32 pages, in a block of whole groups (not the spread
    # exchange, whose roots hold a part of each group), whose pivot rows fit one work ring.
    exact_pivot = (
        EXACT_PIVOT
        and input_tensor.dtype == ttnn.float32
        and stat_dtype == ttnn.float32
        and not spread_exchange
        and pivot_rows_tiles * block_width_tiles <= handoff_tiles_of(block_width_tiles, handoff_slots, group_cols)
    )
    # Grid pivot: a bfloat16 input under an fp32 DEST, in a block of whole groups (see PIVOT_GRID).
    pivot_grid = (
        PIVOT_GRID
        and input_tensor.dtype == ttnn.bfloat16
        and bool(cfg["fp32_dest_acc_en"])
        and not spread_exchange
        and channels_per_group >= PIVOT_GRID_MIN_GROUP_CHANNELS
        and (
            (not group_straddling and channels_per_group % TILE == 0)  # one constant per tile column
            or -(-block_width_tiles * TILE // channels_per_group) <= PIVOT_GRID_MAX_BLOCK_GROUPS
        )
    )
    # Exact statistics (see EXACT_STATS): a bfloat16 input with float32 statistics, interleaved (the shard regime
    # keeps its own moment walks). The group spread is exact except in the spread exchange (its partial sums cross
    # cores as float32 rows and are summed through the FPU), where it stays tf32-grade.
    exact_eligible = (
        input_tensor.dtype == ttnn.bfloat16
        and stat_dtype == ttnn.float32
        and not compact_stats
        and not shard_resident
        and not solo_group
    )
    exact_stats = EXACT_STATS and exact_eligible
    exact_normalize = EXACT_NORMALIZE and exact_eligible
    exact_spread = exact_stats and not spread_exchange
    # Where the grid pivot does not apply, exact statistics centre on 0 (d = x, exact).
    zero_pivot = exact_stats and not pivot_grid
    # The regime word travels on the page behind the pivot tiles of a payload (compact statistics have none).
    pivot_regime_dynamic = exact_pivot and EXACT_PIVOT_REGIME == "dynamic" and not compact_stats
    assert not pivot_regime_dynamic or handoff_tiles_of(block_width_tiles, handoff_slots) > block_width_tiles
    # mean / rstd (aten_group_norm Refinement 2): the roots' roles, and the bytes of their row images (a row of
    # 32 groups per window and statistic) and of the owners' landing tiles (one row per contributor and block).
    stats_windows = stats_landing_blocks = 0
    stats_row_bytes = TILE * (4 if input_tensor.dtype == ttnn.float32 else 2)
    if write_stats:
        assert not (shard_resident or compact_stats or solo_group or solve_packed)
        stats_windows, stats_landing_blocks = _stats_roles(
            cores, sample_rows_tiles, channels, num_groups, block_width_tiles
        )
    stats_stage_bytes = NUM_STATS * (stats_windows + stats_landing_blocks * TILE) * stats_row_bytes
    # The solve's statistics are read from one work ring (cb_solve_src of the compute kernel); mean / rstd are packed
    # into the other one, which is empty from the spread to the end of the block.
    stats_ring = "work_b" if (solve_packed or exact_spread) else "work_a"
    # One CB inventory: the regime predicate below and the program's CBDescriptors are both derived from it.
    inventory = cb_inventory(
        nominal_block_tiles=nominal_block_tiles,
        output_window_tiles=output_window_tiles,
        pivot_rows_tiles=pivot_rows_tiles,
        block_width_tiles=block_width_tiles,
        slots_nominal=handoff_slots,
        # Streamed two pass: the pivot stays in cb_bcast_in for pass 2, the scale / shift payload lands behind it.
        bcast_payloads=2 if two_pass else 1,
        gather_tiles_per_col=gather_tiles_per_col,
        spread_tiles=spread_tiles,
        tail_mask_tiles=1 if tail_valid_rows else 0,
        solve_packed=solve_packed,
        in_dtype=input_tensor.dtype,
        out_dtype=input_tensor.dtype,
        affine_dtype=affine_dtype,
        stat_dtype=stat_dtype,
        shard_resident=shard_resident,
        input_row_major=input_row_major,
        output_row_major=output_row_major,
        inplace=inplace,
        sticks_padded=sticks_padded,
        shard_stick_bytes=shard_stick_bytes,
        shard_blocks=shard_blocks,
        stage_tiles=stage_rows_tiles * block_width_tiles,
        load_credit_pages=stream_chunks if load_ahead_chunks else 0,
        spread_peers=spread_peers,
        group_cols=group_cols,
        exact_pivot=exact_pivot,
        pivot_grid=pivot_grid,
        exact_stats=exact_stats,
        exact_normalize=exact_normalize,
        stats_stage_bytes=stats_stage_bytes if write_stats else 0,
        stats_ring=stats_ring if write_stats else None,
    )
    l1_bytes_per_core = cb_inventory_bytes(inventory)

    return {
        # --- the report keys of BB-08 ---
        "regime": "shard_resident" if shard_resident else ("streamed_two_pass" if two_pass else "resident_row_split"),
        "grid": (grid_x, grid_y),
        "cores_per_sample": cores_per_sample,
        "num_blocks_per_core": max(c["num_blocks"] for c in cores),
        "block_rows_tiles": block_rows_tiles,
        "block_width_tiles": block_width_tiles,
        "col_chunks": 1 if shard_resident else col_chunks,
        "gather_tiles_per_col": gather_tiles_per_col,
        "row_slots": row_slots,  # banked split: the slots of a block are row ranges of one tile column
        "slots_nominal": slots_nominal,
        "gather_rows": gather_rows,
        "l1_bytes_per_core": l1_bytes_per_core,
        "l1_budget_bytes": L1_BUDGET_BYTES if l1_budget_bytes is None else l1_budget_bytes,
        # --- every other knob the program is built from ---
        "two_pass": two_pass,  # streamed two pass: the block is loaded twice, a sub-block (slot) at a time
        "sub_block_rows_tiles": block_rows_tiles if two_pass else 0,
        "sub_block_tiles": block_rows_tiles * stream_cols if two_pass else 0,  # the input ring's quantum
        "ring_chunks": TWO_PASS_RING_CHUNKS if two_pass else 0,
        "max_core_rows_tiles": max_core_rows_tiles,
        "handoff_slots": handoff_slots,
        "shard_resident": shard_resident,
        "input_row_major": input_row_major,
        "output_row_major": output_row_major,
        "inplace": bool(inplace),
        "sticks_padded": sticks_padded,
        "shard_stick_bytes": shard_stick_bytes,
        "shard_blocks": shard_blocks,  # blocks (whole samples) a resident shard holds
        "stage_rows_tiles": stage_rows_tiles,  # tile rows of the padded-stick staging block per hand-over
        "groups": groups,  # the cores of each combine group, root first
        "block_samples": BLOCK_SAMPLES,
        "nominal_block_tiles": nominal_block_tiles,
        "sample_rows_tiles": sample_rows_tiles,
        "tensor_cols_tiles": tensor_cols_tiles,
        "pivot_rows_tiles": pivot_rows_tiles,
        "load_batch_tiles": load_batch_tiles,
        "store_batch_tiles": store_batch_tiles,
        "stream_chunk_tiles": STREAM_CHUNK_TILES,
        "stream_min_sample_tiles": STREAM_MIN_SAMPLE_TILES,
        "stream_cols": stream_cols,
        "load_ahead_chunks": load_ahead_chunks,
        "group_placement_reversed": GROUP_PLACEMENT_REVERSED,
        "output_depth_batches": output_depth_batches,
        "output_window_tiles": output_window_tiles,
        "bank_stagger": BANK_STAGGER,
        "solve_pack_min_cols": SOLVE_PACK_MIN_COLS,
        "solve_packed": solve_packed,
        "solo_combine": SOLO_COMBINE,
        "solo_group": solo_group,
        "exact_pivot": exact_pivot,  # float32: the pivot is a group element plus a mean, never through the FPU
        "pivot_regime_dynamic": pivot_regime_dynamic,  # ... only for the blocks whose groups are tight (reader)
        "pivot_tight_bits": PIVOT_TIGHT_BITS,
        "pivot_grid": pivot_grid,  # bfloat16 under an fp32 DEST: the pivot is rounded to the group's data grid
        "pivot_grid_samples": PIVOT_GRID_SAMPLES,
        "pivot_grid_tight_bits": PIVOT_GRID_TIGHT_BITS,
        "pivot_grid_margin_bits": PIVOT_GRID_LOOSE_ZERO_BITS if exact_stats else PIVOT_GRID_MARGIN_BITS,
        "pivot_grid_tight_margin_bits": PIVOT_GRID_TIGHT_MARGIN_BITS,
        "exact_stats": exact_stats,  # float32 statistics never through SrcA / SrcB; normalize in one fp32 MAD
        "exact_spread": exact_spread,  # ... including the group spread (not the spread exchange)
        "exact_normalize": exact_normalize,  # normalize as one fp32 SFPU multiply-add (own knob)
        "zero_pivot": zero_pivot,  # exact statistics without the grid pivot: the pivot is 0
        # aten_group_norm Refinement 2: weight / bias as (C,) TILE tensors; mean / rstd written by the roots.
        "affine_tiled": _affine_tiled(weight, bias),
        "write_stats": bool(write_stats),
        "stats_windows": stats_windows,  # most 32-group windows a root's groups touch
        "stats_landing_blocks": stats_landing_blocks,  # landing tiles per statistic on an owner (0: no gather)
        "stats_row_bytes": stats_row_bytes,  # one row of a mean / rstd tile (32 elements)
        "stats_stage_bytes": stats_stage_bytes,
        "stats_ring": stats_ring,  # the work ring mean / rstd are packed into on a root
        # One run per payload (the NoC splits a multicast into bursts itself): the rows, or their packed tiles.
        "mcast_send_tiles": NUM_STATS * (-(-block_width_tiles // TILE) if compact_stats else block_width_tiles),
        "compact_stats": compact_stats,
        "group_cols": group_cols,  # group periods of a block (compact statistics; 0 otherwise)
        "group_lanes": group_lanes,
        "group_tiles": group_tiles,
        "num_groups": num_groups,
        "channels_per_group": channels_per_group,
        "positions": hw,
        "tail_valid_rows": tail_valid_rows,
        "pivot_positions": pivot_positions,
        "pivot_tail_rows": pivot_tail_rows,
        "group_straddling": group_straddling,
        "group_period_tiles": group_period_tiles,
        "spread_channels": spread_channels,
        "spread_tiles": spread_tiles,
        "spread_exchange": spread_exchange,
        "spread_peers": spread_peers,  # chunk roots of a group period that trade partial group sums (0: none)
        "num_samples": n_samples,
        "num_participating_cores": len(cores),
        "stat_dtype": stat_dtype,
        "affine_dtype": affine_dtype,
        "cores": cores,
        "cb_inventory": inventory,
    }


def _fits(plan):
    return plan["l1_bytes_per_core"] <= plan["l1_budget_bytes"]


def _row_split(plan):
    """The tile rows of each core of the plan's first channel chunk, in plan order (every chunk has the same)."""
    return [
        (c["index_in_group"], c["num_blocks"], c["first_tile_row"], c["block_rows_tiles"], c["masks_tail"])
        for c in plan["cores"]
        if c["block_col_start"] == 0
    ]


def _select_plan(input_tensor, **build):
    """The plan of a call (the COL_CHUNKS_* policy): the one-chunk plan, cut into more channel chunks to fill the
    grid when it fits L1 and to fit L1 when it does not. When no chunk count fits, the streamed two pass; when
    that does not hold either, the one-chunk plan is returned and _check_regime refuses it. `l1_budget_bytes`
    in `build` (None: L1_BUDGET_BYTES) is the L1 every candidate is judged against."""
    plan = _build_plan(input_tensor, **build, compact_stats=SHARD_COMPACT_STATS == "always")
    if plan["shard_resident"]:
        return plan if _fits(plan) else _shard_plan(input_tensor, plan, build)
    # A chunk is whole groups whose tile-column structure repeats: whole group periods (straddling groups),
    # whole groups (groups of whole tiles), any tile column (groups inside a tile).
    unit = plan["group_period_tiles"] if plan["group_straddling"] else plan["group_tiles"]
    units = plan["tensor_cols_tiles"] // unit
    num_cores = plan["grid"][0] * plan["grid"][1]
    limit = min(units, num_cores, COL_CHUNKS_MAX or units)
    banked = _banked_plan(input_tensor, plan, build)
    if banked is not None:
        return banked
    if _fits(plan):
        if not COL_CHUNKS_FILL_GRID:
            return plan
        # Most chunks first: every chunk repeats the one-chunk plan's cores, so more chunks is more cores.
        for col_chunks in range(min(limit, num_cores // plan["num_participating_cores"]), 1, -1):
            if units % col_chunks:
                continue
            candidate = _build_plan(input_tensor, **build, col_chunks=col_chunks)
            if _fits(candidate) and _row_split(candidate) == _row_split(plan):
                return candidate
        return plan
    best = _best_fitting(input_tensor, build, [n for n in range(2, limit + 1) if units % n == 0])
    if best is None and SPREAD_EXCHANGE and plan["group_straddling"]:
        # No plan of whole group periods fits: chunks that divide a period, their roots trading partial group sums.
        period, cols = plan["group_period_tiles"], plan["tensor_cols_tiles"]
        chunk_counts = [
            n
            for n in range(2, min(cols, num_cores, COL_CHUNKS_MAX or cols) + 1)
            if cols % n == 0 and period % (cols // n) == 0 and cols // n < period
        ]
        best = _best_fitting(input_tensor, build, chunk_counts)
    if best is None:
        best = _two_pass_plan(input_tensor, plan, build)
    return plan if best is None else best


def _two_pass_plan(input_tensor, plan, build):
    """The streamed two pass of a call none of whose resident plans fits L1 (`plan`: its one-chunk row split), or
    None. What the kernels need of it: groups inside a tile column (a core holds one column), whole tile rows (no
    padded tail to mask inside a sub-block) and a core per (sample, tile column).
    The sub-block is the coarsest that fits: every tile row of it is TWO_PASS_RING_CHUNKS tiles of the input ring,
    and a smaller sub-block only adds gather rows, so the search walks down from what the budget could hold at
    most. It is then evened out over the rows of a core (the same count of sub-blocks, the last one not a stub)."""
    if not TWO_PASS or plan["tail_valid_rows"] or plan["group_straddling"] or plan["group_tiles"] != 1:
        return None
    grid_x, _ = plan["grid"]
    columns = _banked_columns(input_tensor.device(), grid_x, plan["tensor_cols_tiles"]) if BANKED_SPLIT else None
    row_bytes = TWO_PASS_RING_CHUNKS * ttnn.tile_size(input_tensor.dtype)
    rows = max(1, plan["l1_budget_bytes"] // row_bytes)
    best = None
    while rows >= 1:
        candidate = _build_plan(input_tensor, **build, banked_columns=columns, two_pass_rows=rows)
        if not candidate["two_pass"]:
            return None
        if rows > candidate["max_core_rows_tiles"]:
            rows = candidate["max_core_rows_tiles"]  # a core's whole slice: nothing coarser exists
            continue
        if _fits(candidate):
            best = candidate
            break
        over = candidate["l1_bytes_per_core"] - candidate["l1_budget_bytes"]
        rows -= max(1, -(-over // row_bytes))
    if best is None:
        return None
    core_rows = best["max_core_rows_tiles"]
    even = -(-core_rows // (-(-core_rows // rows)))
    if even != rows:
        candidate = _build_plan(input_tensor, **build, banked_columns=columns, two_pass_rows=even)
        if _fits(candidate):
            best = candidate
    return best


def _shard_plan(input_tensor, plan, build):
    """A resident shard whose plan does not fit L1: the split is the caller's, so what can give is this op's own
    buffers. In order (the first that fits; `plan` itself when none does, which _check_regime refuses):
    - SHARD_STAGE_WINDOW: the padded-stick staging block as a window of tile rows instead of the whole block,
      the most rows that fit (a divisor of the block's rows: every hand-over is then a whole window).
    - SHARD_STAT_PAGES_BFLOAT16: a bfloat16 input whose statistics are float32 (an fp32 DEST) keeps them in
      bfloat16 pages: the precision of the op's bfloat16 statistics, on an output that is bfloat16 anyway.
      Not for a float32 input, whose output would lose the precision the caller asked for.
    - SHARD_COMPACT_STATS: the statistics in group space and packed rows (see the knob), then with the two above."""
    rows = plan["block_rows_tiles"]
    windows = [None]
    if SHARD_STAGE_WINDOW and plan["sticks_padded"]:
        windows += [r for r in range(rows - 1, 0, -1) if rows % r == 0]
    stat_dtypes = [None]
    if SHARD_STAT_PAGES_BFLOAT16 and input_tensor.dtype == ttnn.bfloat16 and plan["stat_dtype"] == ttnn.float32:
        stat_dtypes.append(ttnn.bfloat16)
    for compact_stats in (False, True) if SHARD_COMPACT_STATS == "fallback" else (plan["compact_stats"],):
        for stat_dtype in stat_dtypes:
            for window in windows:
                if stat_dtype is None and window is None and compact_stats == plan["compact_stats"]:
                    continue
                candidate = _build_plan(
                    input_tensor, **build, stage_rows_tiles=window, stat_dtype=stat_dtype, compact_stats=compact_stats
                )
                if candidate["compact_stats"] == compact_stats and _fits(candidate):
                    return candidate
    return plan


def _best_fitting(input_tensor, build, chunk_counts):
    """Of the plans with these channel chunk counts, the one that fits L1 and puts the most cores to work (the
    fewest chunks among equals), or None."""
    best = None
    for col_chunks in sorted(chunk_counts):
        candidate = _build_plan(input_tensor, **build, col_chunks=col_chunks)
        if _fits(candidate) and (
            best is None or candidate["num_participating_cores"] > best["num_participating_cores"]
        ):
            best = candidate
    return best


def _banked_plan(input_tensor, plan, build):
    """The banked split of a call whose one-chunk row split is `plan` (the BANKED_* policy), or None. What the
    kernels need of it: one sample, whole tile rows (no padded tail to mask inside a slot), groups inside a tile
    column (a core holds one), tile columns that are the DRAM banks, and a one-chunk plan to take the ranges of."""
    if not (
        BANKED_SPLIT
        and _fits(plan)
        and plan["num_samples"] == 1
        and plan["tail_valid_rows"] == 0
        and not plan["group_straddling"]
        and plan["group_tiles"] == 1
        and plan["sample_rows_tiles"] * plan["tensor_cols_tiles"] >= BANKED_MIN_SAMPLE_TILES
    ):
        return None
    grid_x, grid_y = plan["grid"]
    columns = _banked_columns(input_tensor.device(), grid_x, plan["tensor_cols_tiles"])
    if columns is None or plan["cores_per_sample"] < grid_y:
        return None
    candidate = _build_plan(input_tensor, **build, banked_columns=columns)
    return candidate if candidate["row_slots"] and _fits(candidate) else None


def plan_gen_group_norm(input_tensor, **call):
    """The plan a call selects (BB-08). It depends on shape, dtypes and the device grid only, never on where the
    caller placed its tensors, except where the L1 that is free at the call does not hold that plan's CBs
    (_pressured_plan). Raises exactly what the call itself would raise."""
    stats_outputs = call.pop("stats_outputs", None)
    cfg, _ = validate_native(input_tensor, **call)
    build = dict(
        num_groups=call["num_groups"],
        weight=call.get("weight"),
        bias=call.get("bias"),
        cfg=cfg,
        output_layout=call.get("output_layout"),
        inplace=call.get("inplace", True),
        write_stats=stats_outputs is not None,
    )
    plan = _select_plan(input_tensor, **build, l1_budget_bytes=L1_BUDGET_BYTES)
    _check_regime(plan)
    budget = _pressured_budget(input_tensor, plan["shard_resident"], plan["l1_bytes_per_core"])
    if budget is not None:
        pressured = _select_plan(input_tensor, **build, l1_budget_bytes=budget)
        if _fits(pressured):
            return pressured
    return plan


def _check_regime(plan):
    if plan["l1_bytes_per_core"] > plan["l1_budget_bytes"]:
        report = {k: v for k, v in plan.items() if k not in ("cores", "cb_inventory", "groups")}
        raise CallRefused(
            f"gen_group_norm: this shape needs more L1 per core than the op may use (regime {plan['regime']} "
            f"does not hold at any channel chunking, and streamed_two_pass holds only for groups inside a tile "
            f"column, whole tile rows and a core per sample and tile column): {report}"
        )


def _l1_free_bytes(device):
    """L1 below the device's lowest L1 allocation: what the CBs of a program may take at this moment (the device
    refuses a program whose CB region reaches an allocated buffer)."""
    view = ttnn.get_memory_view(device, _BT.L1)
    if int(view.total_bytes_allocated_per_bank) == 0:
        return int(view.total_bytes_per_bank)
    return min(int(block["address"]) for block in view.block_table if block["allocated"] == "yes")


def _pressured_budget(input_tensor, shard_resident, l1_bytes_per_core):
    """None where the CBs of a plan of `l1_bytes_per_core` fit the L1 that is free now (every call that fits keeps
    its plan), else the budget to choose the plan again with. A resident shard is the caller's own L1: its plan is
    not chosen by this."""
    if shard_resident:
        return None
    free = _l1_free_bytes(input_tensor.device())
    if l1_bytes_per_core <= free:
        return None
    return max(0, free - L1_FREE_MARGIN_BYTES) // L1_BUDGET_QUANTUM * L1_BUDGET_QUANTUM


# ---------------------------------------------------------------------------
# Program cache (BB-07): the description is built once per key; addresses are patched per call
# ---------------------------------------------------------------------------
_PROGRAMS = {}


def _program_key(
    input_tensor,
    weight,
    bias,
    output_memory_config,
    output_layout,
    inplace,
    num_groups,
    epsilon,
    cfg,
    stats_outputs=None,
):
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    present = weight if weight is not None else bias
    return (
        device.id(),
        (int(grid.x), int(grid.y)),
        tuple(int(d) for d in input_tensor.padded_shape),
        tuple(int(d) for d in input_tensor.shape),
        str(input_tensor.dtype),
        None if present is None else str(present.dtype),
        weight is not None,
        bias is not None,
        int(num_groups),
        struct.pack("<f", float(epsilon)),
        str(input_tensor.memory_config()),
        str(output_memory_config),
        str(input_tensor.layout),
        str(output_layout),
        bool(inplace),
        None if weight is None else str(weight.memory_config()),
        None if bias is None else str(bias.memory_config()),
        None if present is None else str(present.layout),
        None if stats_outputs is None else tuple(str(t.memory_config()) for t in stats_outputs),
        str(cfg["math_fidelity"]),
        cfg["math_approx_mode"],
        cfg["fp32_dest_acc_en"],
        cfg["dst_full_sync_en"],
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def gen_group_norm(
    input_tensor: ttnn.Tensor,
    *,
    num_groups: int,
    epsilon: float = 1e-12,
    input_mask=None,
    weight=None,
    bias=None,
    memory_config=None,
    dtype=None,
    core_grid=None,
    inplace: bool = True,
    output_layout=None,
    num_out_blocks=None,
    compute_kernel_config=None,
    negative_mask=None,
    use_welford: bool = False,
    queue_id=None,
    stats_outputs=None,
) -> ttnn.Tensor:
    """The engine's call (the native ttnn.group_norm argument list). aten_group_norm Refinement 2 extends it with
    `stats_outputs`: (mean, rstd), (N, num_groups) TILE tensors of the input's dtype allocated by the caller, which
    the same program writes (torch's native_group_norm statistics: mean and 1 / sqrt(var + eps) per sample and
    group, rounded once from float32); weight / bias may then also be the ATen (C,) TILE tensors."""
    queue = _resolve_queue_id(queue_id)
    # validate() first, once per call signature.
    early_cfg = None
    try:
        early_cfg = _resolve_compute_config(compute_kernel_config, getattr(input_tensor, "dtype", None), use_welford)
        signature = _signature(
            input_tensor,
            num_groups,
            epsilon,
            input_mask,
            weight,
            bias,
            memory_config,
            dtype,
            core_grid,
            inplace,
            output_layout,
            num_out_blocks,
            early_cfg,
            negative_mask,
            use_welford,
        )
    except Exception:  # noqa: BLE001  an unhashable / malformed call is validated without the cache
        signature = None
    cfg = _VALIDATED.get(signature) if signature is not None else None
    if cfg is None:
        cfg, _ = validate_native(
            input_tensor,
            num_groups=num_groups,
            epsilon=epsilon,
            input_mask=input_mask,
            weight=weight,
            bias=bias,
            memory_config=memory_config,
            dtype=dtype,
            core_grid=core_grid,
            inplace=inplace,
            output_layout=output_layout,
            num_out_blocks=num_out_blocks,
            compute_kernel_config=compute_kernel_config,
            negative_mask=negative_mask,
            use_welford=use_welford,
        )
        if signature is not None:
            _VALIDATED[signature] = cfg

    device = input_tensor.device()
    if memory_config is not None:
        output_memory_config = memory_config
    elif input_tensor.memory_config().memory_layout != _ML.INTERLEAVED:
        output_memory_config = input_tensor.memory_config()  # sharded: produced in the input's shard grid
    else:
        output_memory_config = ttnn.DRAM_MEMORY_CONFIG

    out_layout = input_tensor.layout if output_layout is None else output_layout

    def allocate_output():
        # inplace: the result is produced in the input's own shard and the input tensor is returned.
        if inplace:
            return input_tensor
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([int(d) for d in input_tensor.shape]),
            input_tensor.dtype,
            out_layout,
            device,
            output_memory_config,
        )

    if any(int(d) == 0 for d in input_tensor.shape):
        # Zero volume: an empty tensor of the same shape, dtype and layout, and no program.
        return allocate_output()

    # input_mask / negative_mask are derived data: validated above and never read. core_grid and num_out_blocks
    # define the native packing only; this op's own split comes from the plan.
    if stats_outputs is not None:
        n_samples, _, _, _ = (int(d) for d in input_tensor.shape)
        for t in stats_outputs:
            if (
                [int(d) for d in t.shape] != [n_samples, num_groups]
                or t.dtype != input_tensor.dtype
                or t.layout != ttnn.TILE_LAYOUT
                or t.memory_config().memory_layout != _ML.INTERLEAVED
                or input_tensor.memory_config().memory_layout != _ML.INTERLEAVED
            ):
                raise CallRefused(
                    f"gen_group_norm: stats_outputs must be interleaved ({n_samples}, {num_groups}) TILE tensors of "
                    f"the input's dtype, for an interleaved input"
                )
    base_key = _program_key(
        input_tensor, weight, bias, output_memory_config, out_layout, inplace, num_groups, epsilon, cfg, stats_outputs
    )
    build = dict(
        num_groups=num_groups,
        weight=weight,
        bias=bias,
        cfg=cfg,
        output_layout=output_layout,
        inplace=inplace,
        write_stats=stats_outputs is not None,
    )
    # The program of a call is the one planned against L1_BUDGET_BYTES ...
    key = base_key + (L1_BUDGET_BYTES,)
    cached = _PROGRAMS.get(key)
    if cached is None:
        plan = _select_plan(input_tensor, **build, l1_budget_bytes=L1_BUDGET_BYTES)
        _check_regime(plan)

    # An explicit queue_id: allocation and dispatch run on that queue (the device refuses one it does not have).
    with contextlib.nullcontext() if queue is None else ttnn.command_queue(queue):
        output_tensor = allocate_output()

        # ... unless another tensor holds the L1 its CBs need: then the one planned against what is free now
        # (one program per budget quantum; the call after that tensor is gone finds the first program again).
        reference = plan if cached is None else cached
        budget = _pressured_budget(input_tensor, reference["shard_resident"], reference["l1_bytes_per_core"])
        if budget is not None:
            pressured_key = base_key + (budget,)
            pressured = _PROGRAMS.get(pressured_key)
            if pressured is None:
                pressured_plan = _select_plan(input_tensor, **build, l1_budget_bytes=budget)
                if _fits(pressured_plan):
                    key, cached, plan = pressured_key, None, pressured_plan
            else:
                key, cached = pressured_key, pressured

        if cached is None:
            cached = create_program_descriptor(
                input_tensor,
                output_tensor,
                weight,
                bias,
                plan=plan,
                epsilon=float(epsilon),
                cfg=cfg,
                stats_outputs=stats_outputs,
            )
            _PROGRAMS[key] = cached
        descriptor = patch_buffer_addresses(cached, input_tensor, output_tensor, weight, bias, stats_outputs)

        io_tensors = [input_tensor]
        if weight is not None:
            io_tensors.append(weight)
        if bias is not None:
            io_tensors.append(bias)
        io_tensors.append(output_tensor)  # the outputs are last (inplace: the input again), mean / rstd behind it
        if stats_outputs is not None:
            io_tensors.extend(stats_outputs)
        result = ttnn.generic_op(io_tensors, descriptor)
    if inplace:
        return input_tensor
    return output_tensor if stats_outputs is not None else result

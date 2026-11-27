# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""g1_minimal_matmul_split program descriptor (op_design.md, Blocking Model).

Host side of the blocking scheme (every tensor interleaved, DRAM or L1):
  * choose_split()    -- the core-assignment knob: logical (grid_m, grid_n) factorization of the output
                         (rect / rect_t / flat / bank placements). Every candidate is blocked (choose_blocking)
                         and ranked by its estimated time (split_cost: max of the padded K-walk, the DRAM
                         stream, the busiest core's reads and writes), then read traffic, W, cores.
  * choose_blocking() -- the extent knobs (block_m_tiles, block_n_tiles, block_k_tiles / num_k_blocks /
                         last_block_k_tiles), solved coarsest-first against the L1 budget (S1..S4), plus the
                         derived output subblock (sb_h, sb_w) and the buffer depths.
Every CB page count, kernel loop trip count and grid size derives from those knobs; each knob is defined once and
handed to the kernels as a CT / RT arg.

Regimes (operand_mode, the reader CT arg): R1 `interleaved_out_split` (0, every core reads its own operands; the
R1e tall-narrow form multicasts a resident B per rectangle, R1_B_MCAST), R1a `interleaved_2d_mcast` (1, A along
grid row lines, B down column lines; split lines put the A line on the writer RISC), R1b
`interleaved_stream_mcast_a` (2, A broadcast from the writer RISC, B per core; the bank placement streams each
core's B columns as contiguous DRAM bank runs, swiglu via the partner exchange). The output is `chunks` equal-width
tensors: every output tile column maps to its chunk in the writer (kernels/out_chunks.hpp).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE = 32

# ---- CB indices (op_design.md, Circular Buffers) ----
CB_ACT_TILES = 0  # A K-blocks, reader -> compute
CB_WEIGHT_TILES = 1  # B K-blocks, reader -> compute
CB_BIAS_ROW = 2  # bias N-block row, reader -> compute, one per block
# R1a split lines (Refinement 16): one K-block staging buffer per line stream, raw scratch of ONE RISC (no CB protocol):
# the injector reads its next turn there, then multicasts it into the line's ring slot.
CB_ACT_STAGE = 6  # A row line, writer
CB_WEIGHT_STAGE = 7  # B column line, reader
CB_OUTPUT_TILES = 16  # output row groups, compute -> writer
CB_PARTIALS = 24  # K-accumulator (packer L1 acc), compute -> compute; num_k_blocks > 1 or epilogue != none
CB_XCHG = 25  # swiglu partner exchange: the partner's accumulated block (partials format), writer -> compute
CB_XCHG_TOKEN = 26  # swiglu partner exchange: "block packed into cb_partials", compute -> writer (one page)
XCHG_TOKEN_BYTES = 16

# ---- Epilogue kinds (compile-time arg shared by reader and compute) ----
# The host epilogue is "none" / "bias" / "swiglu"; the bias tensor is orthogonal to it. A swiglu walk with a bias row is
# its own kernel code (Refinement 1): the reader reads the row in B's (gate, up) column map, compute adds it on the
# swiglu chain's operand loads (or in place before the partner exchange's export).
EPILOGUES = {"none": 0, "bias": 1, "swiglu": 3}
EPILOGUE_SWIGLU_BIAS = 4


def epilogue_code(epilogue, row):
    """The kernels' epilogue CT value: EPILOGUES, or EPILOGUE_SWIGLU_BIAS for swiglu with a bias row."""
    return EPILOGUE_SWIGLU_BIAS if epilogue == "swiglu" and row is not None else EPILOGUES[epilogue]


# ---- Buffer-depth knobs ----
DEPTH_ACT = 2  # A K-blocks in flight
DEPTH_WEIGHT = 2  # B K-blocks in flight
DEPTH_OUT = 2  # output row groups in flight (the floor; the solve grows it to a whole block, see _out_block)
# Epilogue chain DEST lanes per acquire (eltwise_chain block_size; the chain clamps it to DEST).
EPILOGUE_BLOCK_TILES = 4
# swiglu silu precision knob: the fp32-precision sigmoid (exp polynomial + Newton reciprocal per row)
# made the epilogue SFPU-bound. With a non-fp32 output the bf16-precision sigmoid is enough (the output
# rounding dominates); a float32 output always keeps the fp32 sigmoid.
SWIGLU_FAST_SILU = True

# ---- Blocking knobs ----
BLOCK_K_FLOOR = 8  # smallest K-block the solve accepts (clamped to tensor_k_tiles)
# Precision knob, 16-bit DEST only: the longest K chain accumulated inside DEST before the packer
# folds it into cb_partials (packer L1 accumulation). A bf16 DEST running sum swamps small addends,
# so the error grows with the in-DEST chain: K = 16384 as one 171-tile K-block measured rel-RMS 0.185
# (stock ttnn.matmul 0.027); capped at 8 tiles 0.019 (32 tiles: 0.046). fp32 DEST is uncapped.
DEST16_BLOCK_K_MAX = 8
# A per-core walk that would be ONE K-block (S1, whole region resident) is split into this many K-blocks
# when K allows (>= BLOCK_K_FLOOR each): otherwise compute waits for the whole read and the second slot of
# the depth-2 operand CBs is dead L1. 2 measured 0.79x on 384x1536x1024, 0.92x on 32x1024x2048, neutral
# elsewhere. 1 = unsplit.
SINGLE_WALK_K_BLOCKS = 2
# R1a K-walk granularity (Refinement 11): an R1a walk of fewer K-blocks than this is re-split into this many
# (each >= BLOCK_K_FLOOR and still above the R1a gate MCAST_MIN_KBLOCK_BYTES). The coarsest K-block that fits
# L1 left mid-M walks at 2-3 K-blocks, and every R1a K-block is a serial chain (line injector read ->
# barrier -> A line multicast -> B line multicast) that nothing overlaps before compute's first block: text
# encoder o_proj 512x4096x2560 (3 K-blocks of 43) 96.1 -> 85.1 us at 8, Qwen prefill M = 512 rows -4 to
# -12%. 1 = the coarsest K-block (no re-split). Multi-K-block walks only (a one-K-block walk accumulates K
# in DEST; splitting it would change precision, not speed), and only where the Perf 2 head ramp does not
# already shorten the fill (the raw walk: 384x1536x1024 bias measured +5% with both).
MIN_K_BLOCKS = 8
# R1a injector stall-shadow (Refinement 11). Each R1a K-block is a serial chain on the line injector: read its
# line's K-block (barrier), then multicast it; the zones of text-encoder down 512x16384x5120 show the readers
# never waiting on CB space (DM-bound, 545 us against a ~425 us K-walk). 2: the injector issues K-block kb+1's
# reads (own transaction id) before it multicasts kb, so read and multicast overlap; needs operand rings of
# R1A_PREFETCH_DEPTH K-blocks (compute holds kb-1 while kb goes out and kb+1 lands; the solve shrinks block_k
# to fit). Plain R1a helper walks only (the raw walk's head ramp schedules its own deliveries; residency walks
# are one K-block). 1 = read, barrier, multicast (no overlap). Measured: FLUX proj_out 2048x3072x128 (A line
# injectors ~4x the K-walk) 66.6 -> 58.8 us; where the K-walk is about as long as the injector stream it
# loses (text-encoder o_proj 85.4 -> 89.3 us, Qwen M = 512 rows +4..8%, text-encoder down flat), so it is
# gated to injector-bound walks: split_cost's busiest-core read term >= R1A_PREFETCH_MIN_RATIO x the K-walk.
R1A_INJECTOR_AHEAD = 2
R1A_PREFETCH_DEPTH = 3
R1A_PREFETCH_MIN_RATIO = 2.0
# R1a split lines (Refinement 16, kernels/line_stream.hpp). The R1a reader ran both lines: per K-block it received
# (or read + multicast) A, then B, so a core acked B(kb) only after A(kb) landed, and ONE fixed core per line issued
# every tile read of its line (text encoder / Qwen3.8 M = 512: a B line is 1920 bfp4 tile reads at ~35 RISC cycles
# each -- 50 us of a 97 us data-movement-only walk, with the whole line waiting on it). True: the A row lines move to
# the writer RISC (BRISC / NoC1, which then produces cb_act_tiles, as R1b's A stream), the B column lines stay on the
# reader, and both rotate their injectors over the line (round r from line core r % line length), each injector
# issuing its next turn's reads as soon as that turn's ring slot is free. Plain R1a helper walks without the head
# ramp, operand residency, the injector prefetch or batches. False: the fixed-injector R1a reader.
R1A_SPLIT_LINES = True
# ... on walks whose busiest line injector (split_cost's busiest-core read term, the fixed-injector R1a price) is at
# least this fraction of the K-walk: data-movement-heavy walks. Measured (device us, fixed -> split): ratio ~1.0-1.1
# (text encoder qkv / o_proj, Qwen3.8 M = 512 rows) -15..-26 %; 0.73 (Qwen3.8 M = 1024 qkvg / in_proj / down) -2..-10 %;
# 0.65 (Qwen3.8 qkvg M = 4096) +6 %; 0.52-0.55 (out_proj M = 1024 / 2048 / 4096, compute- and output-bound) flat to
# +3 %. Above R1A_PREFETCH_MIN_RATIO the fixed injectors' prefetch keeps the walk (see _r1a_split_shape).
R1A_SPLIT_MIN_RATIO = 0.7
R1A_SPLIT_ACT_NOC = ttnn.NOC.NOC_1  # the writer RISC's NoC (BRISC, WriterConfigDescriptor)
# The Perf 2 K head ramp (kernels/g1_minimal_matmul_split_kschedule.hpp) on every split-lines walk, the helper walk included:
# the first rounds are a third .. five sixths of a K-block, so round 0's read and multicast land early.
R1A_SPLIT_RAMP = True
# Rounds ahead over which a split-lines injector spreads its turn's reads (kernels/line_stream.hpp, issue pacing).
R1A_LINE_WINDOW = 2
# ... and at round 0 a later turn spreads its share over this many extra rounds (round 0's own read stays ahead).
R1A_LINE_STARTUP_SHARE = 1
# Epilogue-none K-walk (Refinement 11): True runs an R1 / R1a / R1b epilogue-none multi-K-block walk with 1 x sb_w
# subblocks on the raw K-walk (kw::matmul_accumulate_interm, Perf 1: no per-tile DEST-offset write) into
# cb_partials, then an identity copy to the output, instead of matmul_block<Out>'s last-K-block partials reload.
# False: the helper walk. Measured: FLUX single QKV / out 1176 -> 1121 / 1492 -> 1428 us, Qwen prefill qkvg
# M = 4096 390 -> 374 us; on walks whose data movement binds, the copy tail (serialized after the walk, where the
# helper's reload overlapped its last K-block) loses 2-4% (text-encoder qkv / o_proj, Qwen M = 512 in_proj), so
# it is gated to compute-bound splits: split_cost's K-walk >= NONE_RAW_WALK_MIN_RATIO x every other term.
NONE_RAW_WALK = True
NONE_RAW_WALK_MIN_RATIO = 1.25
# Column clip (Refinement 3): the epilogue-none raw K-walk computes only each block's valid columns (the region's
# cols_valid, which the reader / writer already clip to), so a block that overhangs its region -- PERF FOCUS 1's 29
# columns in two 15-wide N-blocks -- skips the padded column instead of computing it (a 1 x tail subblock on a row
# walk). False: every block computes its nominal width (the pre-Refinement-3 walk).
CLIP_PADDED_COLUMNS = True
# K head ramp on the epilogue-none raw walk (Refinement 3): the raw K-walk lays A out with the delivery's row stride
# (GM_COMPACT_A) whatever the epilogue, so the head ramp's short first deliveries (kernels/..._kschedule.hpp) apply to
# the epilogue-none raw walk too: compute starts after a fraction of the first K-block instead of a whole one.
# False: the epilogue-none walk keeps the legacy [block_k.., last] deliveries.
NONE_RAW_WALK_RAMP = True
# Operand residency knob (Refinement 8). A per-core walk that is ONE block with ONE K-block that K cannot
# split (S1, K < SINGLE_WALK_K_BLOCKS * BLOCK_K_FLOOR: short-K shapes, whose output is many times their
# inputs, so the output write stream binds) reads its whole A and B before compute starts, and the
# output stream only starts after that. Split the region into this many blocks along ONE axis instead:
# the smaller per-core operand (bytes) is read once and held fronted across the blocks (matmul_block
# WaitAndRetainOnLastBlock on it, the caller pops it after its last block), the other one streams one
# block at a time, so compute and the first writes start after the resident operand + one block.
# A resident -> N-blocks (`act_resident`), B resident -> M-blocks (`weight_resident`). PERF FOCUS 3
# (32 x 512x128x1024, bf8b): 4 measured best (8-column B blocks: 2 / 4 / 8 blocks 74.9 / 65.0 /
# 68.5 us on the 32x2x1 split). 1 = off (the whole region as one block).
RESIDENT_SPLIT_BLOCKS = 4
# Refinement 19 (tall, narrow R1 splits: PDL's 1x1 convs read in place). A in-flight cap: a plain R1 core retires its
# A reads every this many tiles (a two-chunk transaction-id ring, so 1-2x of it are in flight) instead of issuing
# the whole K-block and one barrier. When every core of a large split bursts its K-block at once, the NoC collapses
# (all-to-all L1-interleaved reads, every core's barrier ending at the same instant): decoder res2 32768x256x32 on
# 103 cores 25.9 -> 16.1 us with drain barriers every 8 tiles (4: 16.8, 16: 21.4). With the two-chunk ring and the
# B multicast, 4 measured best (dec res2 / res3.0 conv1 / dec res3: 2 -> 13.8 / 28.0 / 10.9, 4 -> 12.1 / 27.5 / 9.9,
# 8 -> 12.3 / 29.6 / 15.1, off -> 21.7 / 30.0 / 20.3 us). 0 = off (one barrier per K-block).
R1_A_INFLIGHT_TILES = 4
# ... and its rows' K tiles go out from a per-row rotated start (bank stagger), so the split's cores do not all walk
# the DRAM banks in the same order (with K a multiple of the 8 banks every row starts on bank 0): res4.0 conv1
# 21.6 -> 20.6 us, the rest flat.
R1_A_STAGGER = True
# ... only on splits of at least this many cores: on a smaller split each core's own read rate binds and the cap costs
# it (dec res3 8192x512x64 on 37 cores 12.4 -> 16.8 us at 2; res3.0 conv1 on 27 cores 41.2 -> 44.4).
R1_A_INFLIGHT_MIN_CORES = 64
# B multicast on a plain R1 walk with B resident (Refinement 19): one injector per rectangle of the split's cores
# reads B (+ the bias / gate row in cb_weight_tiles' tail) once and multicasts it handshake-free (the walk's only B
# delivery). False: every core reads all of B and the row itself -- the same pages from every core, a bank-serialized
# DRAM hot spot on a split over the whole grid (res3.0 conv1 32768x256x128 on 103 cores: ~17 us).
R1_B_MCAST = True
R1_B_INJECTOR = 0  # the group core (row-major) that reads and multicasts
# ... distributed (parked): up to GM_R1_B_SLICES (kernel default 4) group cores each read a K-row slice of B and
# multicast it in slice order (rotating senders, Counter signal), so the slices' DRAM reads overlap. Correct, but every
# measured setting loses to the one injector: res4.0 conv1 20.6 us -> 57 with every core sending at once (concurrent
# multicasts into one rectangle serialize), 23.9 / 25.0 with 2 / 4 ordered slices (res3 shortcut 16.8 -> 19.5 / 21.8).
# False: one fixed injector per group.
R1_B_DISTRIBUTED = False
R1_B_MCAST_GROUPS = 2  # split cost: B reads of a multicast split (its rectangles; a flat split's full rows + the rest)
# Output write batching knob (Refinement 8, R1): row groups the writer drains per wait / flush / pop
# (the largest divisor of the block's row groups <= this; cb_output_tiles holds DEPTH_OUT batches).
# Measured flat to +1.6% on PERF FOCUS 3 at 4 / 8 (the writer never stalled on its per-row-group flush:
# the DRAM write stream itself binds), so it is parked at 1 = one row group (the Refinement 7 shape).
OUT_WRITE_BATCH_ROW_GROUPS = 1
# Tail write split knob (Perf, tail_writes_both_nocs; R1 / R1a / R1b): the core's LAST block's output rows
# are written TAIL_NC_PCT % by the reader RISC on NoC0 (idle once its K-walk is done), the rest by the
# writer on NoC1. NoC0-only writes measured 1.11x slower than NoC1-only on PERF FOCUS 1's 11x10 grid (the
# DRAM-column links concentrate them), so NoC0 takes the smaller share: 36 % (5 of 14 tiles) measured best
# (PERF FOCUS 1, epilogue stubbed: write tail 60 -> 43 us, ~414 GB/s; 25 / 30 / 43 / 50 % all worse).
# It is the descriptor's only write path (R1 / R1a / R1b).
TAIL_NC_PCT = 36
# Perf 2 (perf_experiments/final_drain): the dynamic tail split's unit width (tiles per row) and the reader's queue
# depth. Measured on the focus: unit 4 / queue 2 960.9 us; queue 4 969.5 (worse).
TAIL_DYN_UNIT = 4
TAIL_DYN_QUEUE = 2
# Tail write policy knob (Perf 1 of tournament 2, t2_tail_write_stream; R1b bank-local split, DRAM output, Blackhole).
# Every core of the bank split writes ONE bank. Under the TAIL_NC_PCT split ~2/3 of a core's tail went out on NoC1 to
# the bank's NoC1 endpoint, which sits in another grid row than the bank's NoC0 endpoint (the cores' home row): those
# writes climbed 2-11 rows (NoC1 runs north, then west) and merged with other rows' streams on the endpoint rows --
# te_gate 512x5120x16384: write tail 338 -> 404 us at ~260 GB/s, a smooth x / y end-time gradient. True: per core,
# the host prices the NoC0 path (reader, NoC0 endpoint) and the NoC1 path (writer, NoC1 endpoint) in hops on the NoC
# torus (bank_tail_policy) and puts the whole tail on the shorter one (ties: TAIL_NC_PCT); each RISC keeps its own
# NoC's endpoints. Measured te_gate 404 -> 380 us (subagent, alone). Not graduated: the writer addressing the bank's
# NoC0 endpoint from NoC1 (375 us) -- cross-NoC endpoint use, and the mirror case (NoC0 into the NoC1 endpoints)
# corrupted DRAM; the NoC0 endpoint is CMFW's telemetry port (SYS-1419). False: TAIL_NC_PCT on every core.
TAIL_POLICY = True
# NoC torus (columns, rows) per arch, for bank_tail_policy's hop counts (Blackhole only: measured there).
TAIL_POLICY_TORUS = {"BLACKHOLE": (17, 12)}
# Subblock tie-break knob (same DEST area): True prefers the square-most subblock (fewest operand
# unpacks per K step). Measured on PERF FOCUS 1 (LoFi, block 6x28): 2x2 477.8 us vs 1x4 463.7 us, so
# the wide subblock stays the default.
SUBBLOCK_MIN_UNPACK = False
Q_N_MAX = 4  # subblock quantum on core_n_tiles (a 4-tile subblock always exists)
# Core-assignment knob: a factorization whose per-core output tiles W are within (1 + GRID_W_SLACK)
# of the best W competes on aggregate DRAM read traffic (R summed over the used cores). R1 has no
# operand reuse across cores, so it is DRAM-bound on every measured shape (HiFi2 ~= HiFi4); ranking
# W strictly first picked e.g. a 1x108 N-only split for M=9472, K=5120, N=3456 (W 296 vs 324) that
# made every core read all of A (10.5 GB instead of 1.3 GB, 4.5x slower).
GRID_W_SLACK = 0.25
# Split-ranking cost model (Refinement 11). The W-slack + traffic ranking above never let a split trade
# per-core work for traffic or injector load: FLUX proj_out 2048x3072x128 kept a 64x1 R1 split that re-read
# all of B on every core (161 us; 11x4 R1a 64 us), text-encoder qkv 512x5120x3072 an R1b split capped by
# its single A injector (233 us; 8x8 R1a 136 us), and the FLUX single blocks 9x9 / 9x10 splits over
# 11x10 / 11x9 ones that do 12-18% less work per core. True: rank every candidate by split_cost (cycles):
#   max(padded K-walk, (operand reads + output writes) / DRAM rate, busiest reading core / one core's rate)
# with the K-walk = the core's padded block work (nb_m*block_m x nb_n*block_n, every core walks it) x K x
# the tile-K cost (FPU cycles per fidelity phase, or the subblock's operand unpacks when they bind).
# False: the legacy ranking (W within GRID_W_SLACK, then traffic).
SPLIT_COST_MODEL = True
FPU_CYCLES_PER_TILE_K = 17.5  # per fidelity phase (LoFi 1, HiFi2 2, HiFi3 3, HiFi4 4); measured 16.6-18.0 LoFi
UNPACK_CYCLES_PER_TILE = 12  # one operand tile unpack per K step: a 1 x w subblock costs (1 + w) / w of it
# Operand-aware unpack cost (Refinement 16, SUBBLOCK_UNPACK_AWARE). Per K step an sb_h x sb_w subblock unpacks sb_h A
# tiles (SrcB, each reused across the sb_w columns) and sb_w B tiles (SrcA, reused across the sb_h rows) on the two
# unpackers, so an output tile costs max(FPU, unpack(A) / sb_w, unpack(B) / sb_h), unpack(t) = bytes /
# UNPACK_BYTES_PER_CYCLE + UNPACK_TILE_CYCLES. Calibrated on Qwen3.8 prefill (bf16 A, bfp4 B, LoFi), compute alone:
# 2 x 1 subblocks (q512 qkvg) 24 cycles per tile-K, 3 x 1 (q1024 in_proj) 23.6, against 17.5 for 1 x 4 -- a bf16 A
# tile under a one-column subblock outruns the LoFi FPU. True: the R1 family's subblock choice and the split ranking
# use it; False: the symmetric UNPACK_CYCLES_PER_TILE model and the area-first subblock choice.
SUBBLOCK_UNPACK_AWARE = True
UNPACK_BYTES_PER_CYCLE = 100
UNPACK_TILE_CYCLES = 3
DRAM_BYTES_PER_CYCLE = 296  # ~400 GB/s interleaved tile reads / writes at 1.35 GHz
# One core's operand stream: an R1 core reading its own A + B (proj_out 13x1: 1.77 MB per core in 78 us,
# ~23 GB/s), an R1a line injector reading its line's K-block then multicasting it (serial; proj_out 11x4:
# 1.18 MB per A line in 63.9 us, 8x4: 1.57 MB in 81 us, ~19 GB/s). R1b's injector has its own price
# (ACT_STREAM_INJECTOR_COST, inside read_traffic).
CORE_READ_BYTES_PER_CYCLE = 15
# One core's output stream (the writer's tile writes + per-row-group flush): PERF FOCUS 3 (17.8 MB of 1088 B
# tiles) wrote 557 KB per core in 69.8 us on a 32-core split (~8 GB/s) against 66.6 us on 96 cores.
CORE_WRITE_BYTES_PER_CYCLE = 6
L1_RESERVE_BYTES = 0  # L1 held back for foreign tensors
# Split-ranking cost of an operand byte read from L1 (interleaved L1 tensor) relative to one read from
# DRAM (Refinement 8). DRAM bandwidth is what R1 runs out of -- including on write-bound shapes, where
# DRAM operand reads compete with the output stream -- while L1-sourced reads only load the NoC.
# PERF FOCUS 3 (B in L1): ranked at 1.0 the split re-read A (DRAM) 3x to save L1 B reads (32x1x3,
# 6.6 MB of DRAM reads); discounted it reads A once (32x3x1, B re-read from L1). 1.0 = bytes are bytes.
L1_READ_COST = 0.25
# Regime knob: sub-select R1a `interleaved_2d_mcast` (row / column operand multicast) whenever the split
# is a 2-D physical rectangle. False keeps every core reading its own operands from DRAM (plain R1).
OPERAND_MCAST = True
# R1a gate: the larger operand K-block an injector multicasts per round must reach this many bytes.
# Each round serializes injector read -> handshake -> multicast, so tiny K-blocks are latency-bound and
# a core reading its own operands (R1) wins: 64x16384x256 16-bit DEST (64 K-blocks of 16 KB / 16 KB,
# 16 cores) measured 119.8 us under R1a vs 107.7 us under R1. Every R1a winner of the guard set
# multicasts >= 51 KB on at least one operand.
MCAST_MIN_KBLOCK_BYTES = 32 * 1024
# R1a injector placement knob. False: every line injects from its first core, so core (0, 0) reads and
# multicasts BOTH operands each K-block (the serial critical path of the data movement). True: the
# injectors are staggered along the lines (in-line index = offset + line index, wrapped) with offsets
# chosen so no core injects both operands, and the DRAM readers spread over the grid.
STAGGER_INJECTORS = True
# R1a folded split (Refinement 5): also offer logical grids one axis of which is longer than the physical grid width,
# folded onto it -- the main rectangle as rect / rect_t, each extra band of the long axis in a spare physical row
# below it ("fold_t": extra M-bands, N-band j at x = j; "fold": extra N-bands, M-band i at x = i). Every core still
# owns an equal core_m x core_n region (the walk is unchanged); only the line topology is irregular: one line of
# the other axis gains a second rectangle (its cell in each extra row). Single-block QKV 72 x 288 tiles on 11 x 10:
# a 12 x 9 fold gives 6 x 32 = 192 tiles per core on 108 cores, where every rectangle split needs >= 7 x 29 = 203.
FOLD_SPLIT = True
# A fold candidate is taken only when its split_cost beats the best non-folded candidate by this fraction: the
# second rectangle of its irregular lines is a cost split_cost does not price.
FOLD_MIN_GAIN = 0.03
# Extra bands a fold may add (spare physical rows it occupies).
FOLD_MAX_EXTRA_BANDS = 1
# The regime a fold is for: a compute-bound walk -- split_cost's K-walk term at least this multiple of every other
# term, for the fold and for the rectangle split it displaces. The fold buys per-core balance, so it pays only where
# the busiest core's tile count sets the time; on a balanced split its unpriced irregular line loses. Measured (fold
# vs rectangle, us; walk / other of the fold): single-block QKV HiFi2 none 1037 vs 1058 (1.54), swiglu 1012 vs 1104
# (1.54), bias 1040 vs 1111 (1.54), GELU 1342 vs 1419 (1.54), HiFi4 1884 vs 1938 (3.08); 512x5120x3072 bfp8 B swiglu
# HiFi4 149 vs 179 (1.93), fp32 A x bfp8 B HiFi4 168 vs 168 (1.58). Refused: 384x1536x3072 fp32 A x bfp8 B HiFi4 65 vs
# 62 (1.32); 512x5120x3072 fp32 A HiFi4 215 vs 173 (1.03), swiglu 191 vs 186 (1.03); VAE QKV HiFi4 195 vs 187 (1.00).
FOLD_MIN_WALK_RATIO = 1.5
# The fold's irregular lines (weight lines of "fold_t", act lines of "fold"), i.e. their extra cell(s):
#   "receive"   -- a main-rectangle injector multicasts to the main part and sends the K-block again to the extra cell
#                  (a second rectangle: a full extra copy serialized on the injector's NoC port);
#   "inject"    -- the line injects from its (first) extra cell: its own rectangle is a loopback, so the injector sends
#                  each K-block once, to the main part;
#   "self_read" -- each extra cell reads its own operand (a self-only group): one more DRAM pass over that operand.
# Single-block QKV (12 x 9 fold_t, device us): receive 1043.0 / 1044.2, inject 1037.1 / 1037.5, self_read 1100.1 --
# data movement only: 952.0, 886.6, 1060.1 (compute only 965.7; the 11 x 10 rectangle split it replaces 1058.4).
FOLD_EXTRA_CELL = "inject"
# Regime knob (Refinement 9): sub-select R1b `interleaved_stream_mcast_a` on a 1-D N split (grid_m == 1,
# every core owns all rows, so A is reuse-shared by every core): every core streams its own B columns
# from DRAM while ONE injector reads each A K-block and broadcasts it to all cores, on the writer RISC
# (BRISC / NoC1) so the A handshake never stalls the B stream. Plain R1 re-reads A on every core
# (FLUX timestep linear_2: 96 x 384 KB). False keeps plain R1 on 1-D N splits.
ACT_STREAM_MCAST = True
# R1b gate: the A K-block the injector broadcasts per round must reach this many bytes (each round is
# one handshake with every core of the split; below it a core reading its own A is cheaper).
ACT_STREAM_MIN_KBLOCK_BYTES = 32 * 1024
# R1b operand CB depth (K-blocks in flight, cb_act_tiles and cb_weight_tiles) of a K-walk (S2 / S3; the
# solve shrinks block_k to fit). Every core waits for the A round of each K-block, so the slowest core's
# B read of a K-block gates the next broadcast; deeper rings give that coupling slack and let the B stream
# run ahead of compute. PERF FOCUS 4: depth 2 / 3 / 4 = 683 / 666 / 633 us (B-stream floor 578 us).
ACT_STREAM_DEPTH = 4
# ... the shallowest ring choose_blocking falls back to so the K-walk keeps the core's rows in one M-block (B streamed
# once); >= the rotating injectors + 1 (an injector reserves through its next turn).
ACT_STREAM_MIN_DEPTH = 3
# R1b injector stall-shadow: A K-blocks the injector keeps in flight (read trids), so the DRAM read of
# K-block kb+1 overlaps the multicast of kb (clamped to the act ring depth). 1 = read, barrier, send.
ACT_STREAM_AHEAD = 2
# R1b injector cost in the split ranking: one core reads every A byte and multicasts it (A read + multicast
# measured ~23 GB/s on the writer RISC), while the interleaved B stream of the whole split runs at ~411
# GB/s, so an A byte through the injector is worth this many streamed bytes. R1b ranks at
# max(A + B, A * cost): text-encoder down 512x16384x5120 (A = 19% of B) measured 732 us under R1b against
# 552 us under R1a and is refused; FLUX context_embedder 256x15360x3072 (8%) keeps R1b (350 us vs 2226).
ACT_STREAM_INJECTOR_COST = 18
# R1b injector: index of the broadcasting core in the split's row-wise core order.
ACT_STREAM_INJECTOR = 0
# R1b B stream ahead (Refinement 4 of g1_minimal_matmul_split, master.md trid_double_issue): K-blocks of B bank-run
# reads each reader keeps in flight (a transaction id per K-block, only the oldest retired before its push; clamped
# to the B ring depth). 1 = read, barrier, push one K-block at a time (the Phase 0 stream).
ACT_STREAM_B_AHEAD = 1
# R1b rotating injectors (Refinement 15): A K-block round r is read and multicast by injector r % n, each injector
# reading its next turn while the others multicast (one injector reads + multicasts serially: Qwen3.8 M = 128 down
# streamed its 1.1 MB A in 38 us). n cores evenly spaced in the split's row-wise order; clamped below the act ring
# depth (an injector reserves through its next turn); the bank-local split only (one rectangle, as the helper's
# rotating senders need; a small flat split of thin rounds measured slower). Measured 1 / 2 / 3 on the R15 set:
# M = 128 down 46.1 / 41.7 / 41.3 us, FLUX attn-out 113 / 109 / 107, context_embedder 260 / 253 / 251, the rest flat.
# 1 = the single fixed injector (ACT_STREAM_INJECTOR).
ACT_STREAM_INJECTORS = 3
# R1b NoC: the writer RISC's (BRISC, WriterConfigDescriptor).
ACT_STREAM_NOC = ttnn.NOC.NOC_1
# R1b bank-local B stream (Refinement 15). An interleaved DRAM page p lives in bank p % banks at bank offset
# (p // banks) * page, so the B columns n, n + banks, n + 2 * banks, ... of one K row are consecutive pages of ONE
# bank. Small-M weight streaming was bound by the B stream's per-tile reads (Qwen3.8 M = 128 gate_up: 576 B bfp4
# pages, 25 MB at ~300 GB/s, the slowest cores 3x behind the fastest), and its flat 1-D split is two rectangles,
# so the A broadcast went out twice. True: the split candidate `bank` -- the whole compute grid (one multicast
# rectangle), each core owning a run of bank-strided units (B columns; swiglu: (gate, up) pairs) of one bank
# class, read as ONE contiguous bank run per K row (two under swiglu) and placed by BANK_LOCAL_PLACEMENT; the
# output columns follow the same stride. The split cost model ranks it beside the flat R1b split. False: off.
ACT_STREAM_BANK_LOCAL = True
# Core -> bank-class assignment of the `bank` split (bank_layout). "row" (measured best): a bank's units go to the
# cores of its home row -- the row of its optimal NoC0 reader (get_optimal_dram_bank_to_logical_worker_assignment,
# R4's workers) -- so its read responses travel one grid row and never turn into a column (Qwen3.8 M = 128 down,
# B alone: 34 us vs ~95 us when a bank's cores spread over rows: on NoC0 a core's B rate fell 3-4x with the rows
# its responses crossed). "near": each class takes, in turn, its nearest free core (Manhattan); "spread": row-major
# cores dealt round-robin over the classes.
BANK_LOCAL_PLACEMENT = "row"
# Core -> home distance of the "row" placement (the shared-home-row split, the fill order, the run order).
# "east" (Refinement 4 of g1_minimal_matmul_split): NoC0 delivers a bank's read responses EAST along its endpoint's
# row first (the home core is the endpoint's first worker to the east), then down the core's column, so the x term
# is the eastward distance (x - hx) mod gx. On Blackhole banks 0 and 4 share an endpoint row (home row 9): splitting
# it by |x - hx| gave bank 4 cores at x 4..6 whose responses wrap round the row through bank 0's first links, so
# bank 0's stream was the slowest of the eight (prompt-stream QKV: its cores' mean B time 254 vs 248-251 us, the
# op's wall). "manhattan": |x - hx| + |y - hy| (Refinement 15's metric).
BANK_LOCAL_ROW_METRIC = "east"
# Grid rows of the bank-local split (its rectangle is the first rows): None = the whole grid (with "row" placement
# every row either homes a bank or fills in for the most loaded one); an int pins a band of the first rows.
BANK_LOCAL_ROWS = None
# swiglu under the bank-local split with (gate, up) PAIR units (BANK_LOCAL_SWIGLU_XCHG off). A (gate, up) pair's two
# tiles live in banks 2s and 2s + 1, whose home rows differ, so half of every core's bytes cross grid rows: Qwen3.8 M = 128 gate_up B alone 76 us (home rows only) /
# 100 us (filled) vs 93 us flat, the whole op 101 / 111 vs 109 us; FLUX FF1 667 vs 631 us. False: swiglu keeps the
# flat R1b split.
BANK_LOCAL_SWIGLU = False
# "row" placement: True = every core of no home row joins the most loaded class (by units per core), nearest its
# homes; False = home rows only (the other cores idle).
BANK_LOCAL_ROW_FILL = True
# swiglu under the bank-local split with a gate / up PARTNER EXCHANGE (tournament 2, t2p2_swiglu_bank_exchange): the
# split's unit is one B column (8 classes, every core streams ONE bank on its home row, as the non-swiglu split), so a
# core owns gate columns (even banks) or up columns (odd banks). After the K-walk an up core ships its accumulated up
# block (cb_partials: the K-accumulated value in the partials format, fp32 under fp32_dest_acc_en) to the gate
# core(s) owning the matching gate columns (writer RISC, NoC writes into their CB_XCHG + a semaphore handshake); the
# gate core runs the swiglu epilogue on (its partials, CB_XCHG) and writes the output. True: every swiglu cell the
# bank split can express takes it; False: BANK_LOCAL_SWIGLU decides (pair units).
BANK_LOCAL_SWIGLU_XCHG = True
# The exchange's output rows: True = shared (an even block_m: the gate core keeps rows [0, block_m / 2) and sends the
# rest of its gate tiles to the up core, which keeps rows [block_m / 2, block_m): both halves of the epilogue and of
# the exchange run in parallel); False = one-sided (the up core ships its whole block, the gate core runs every row).
BANK_LOCAL_SWIGLU_XCHG_SPLIT = True
# The swiglu cells that take the exchange split. "r1b" (measured): the cells whose own choice is an R1b walk -- the flat
# 1-D N split it replaces (Qwen3.8 M = 128 gate_up 108.8 -> 69.1 us, M = 256 138.7 -> 102.2, M = 32 96.5 -> 75.2, FLUX
# FF1 623.7 -> 524.0). "all": also the R1a cells -- the split cost model ranks the bank split ahead there but it loses
# (Qwen3.8 M = 512 gate_up R1a 156.2 us -> 206.1 us: every core streams all 16 A rows).
BANK_LOCAL_SWIGLU_XCHG_SCOPE = "r1b"
# Split-ranking prices of the bank-local split: its B stream's DRAM rate (bank runs: ~460 GB/s at 1.35 GHz) and
# its A injector (one rectangle: each A byte is multicast once) in streamed-byte equivalents (cf. ACT_STREAM_*).
BANK_LOCAL_DRAM_BYTES_PER_CYCLE = 330
BANK_LOCAL_INJECTOR_COST = 9
# ... and the A stream's per-round floor (handshake + multicast latency of one K-block round, ~2 us measured).
BANK_LOCAL_ROUND_CYCLES = 2700
# N quantum on a 1-D N split (Refinement 9). Q_N_MAX makes a 4-wide subblock exist when a core owns one
# tile row; when it owns all rows (grid_m == 1) a subblock of height h (the largest power of two <= 4
# dividing core_m) needs only q_n = Q_N_MAX / h columns. FLUX FF1 256x6144x18432 swiglu: core_n 8 -> 6
# (72 -> 96 cores), subblock 2x2. False: Q_N_MAX regardless of core_m.
Q_N_ROW_AWARE = True
# Perf tooling (Refinement 15, /perf-measure ablations): defines appended to every R1-family kernel. Payload stubs
# that keep every handshake, barrier and trip count: SKIP_COMPUTE + CKL_ELTWISE_CHAIN_SKIP_COMPUTE (the math),
# GM_ABLATE_A (the R1b injector's A reads), GM_ABLATE_A_SEND (the R1b multicast payload, 32 B per round),
# GM_ABLATE_B (the reader's B reads), GM_ABLATE_DM (every operand read / line delivery), GM_ABLATE_OUT (the output
# tile writes, writer and reader tail share; Perf 1), '+'-separated (a G1_MINIMAL_MATMUL_SPLIT_KNOBS value).
# Empty = production.
ABLATE_DEFINES = ""


def _cdiv(a, b):
    return -(-a // b)


def _round_up(a, b):
    return _cdiv(a, b) * b


def _pow2_floor(x):
    p = 1
    while p * 2 <= x:
        p *= 2
    return p


def _divisors(x):
    return [d for d in range(1, x + 1) if x % d == 0]


@dataclass(frozen=True)
class Geometry:
    tensor_m_tiles: int  # lead * ceil(M / 32): A's leading dims fold into M (B has no batch)
    tensor_k_tiles: int
    tensor_n_tiles: int
    out_n_tiles: int
    a_tile_bytes: int
    b_tile_bytes: int
    o_tile_bytes: int
    p_tile_bytes: int
    p_dtype: object
    dest_limit: int
    block_k_cap: int  # longest in-DEST K chain (DEST16_BLOCK_K_MAX with 16-bit DEST, else all of K)
    epilogue: str = "none"
    row_tile_bytes: int = 0  # bias tile bytes, else 0
    a_in_l1: bool = False  # operand A / B is an L1 tensor (split ranking: L1_READ_COST)
    b_in_l1: bool = False
    out_in_l1: bool = False  # the output is an L1 tensor (Refinement 19: its writes load the NoC, not DRAM)
    fidelity_phases: int = 4  # math fidelity passes per tile-K (split_cost); LoFi 1 .. HiFi4 4
    # Refinement 15: DRAM banks of an interleaved DRAM B whose aligned page is exactly its tile (consecutive pages
    # of a bank are contiguous: the bank-local stream can read bank runs), else 0; output tensors (chunks).
    b_banks: int = 0
    out_chunks: int = 1
    bank_home: tuple = ()  # per DRAM bank: its optimal NoC0 reader (x, y) (bank-local placement)
    # BANK_LOCAL_SWIGLU_XCHG: swiglu on one-column bank units (gate and up columns on different cores, exchanged)
    xchg: bool = False

    @property
    def swiglu(self):
        return self.epilogue == "swiglu"

    @property
    def q_n_min(self):
        # swiglu: whole (gate, up) tile pairs per core and per block (N % 64 == 0 makes Nt even).
        return 2 if self.swiglu and not self.xchg else 1

    def out_block_n(self, block_n_tiles):
        # xchg: a gate core's block is all gate columns, one output column each
        return block_n_tiles // 2 if self.swiglu and not self.xchg else block_n_tiles


@dataclass(frozen=True)
class GridChoice:
    grid_m: int  # used logical grid along each axis
    grid_n: int
    core_m_tiles: int
    core_n_tiles: int
    q_n: int
    # "rect" (x=n, y=m), "rect_t" (x=m, y=n), "flat" (row-wise list), "bank" (Refinement 15) or a fold of rect /
    # rect_t ("fold" / "fold_t", Refinement 5: FOLD_SPLIT, fold_core())
    placement: str


@dataclass(frozen=True)
class Blocking:
    block_m_tiles: int
    block_n_tiles: int
    block_k_tiles: int
    num_k_blocks: int
    last_block_k_tiles: int
    sb_h: int
    sb_w: int
    epilogue: str = "none"
    # B read once per core and retained across its M-blocks (RESIDENT_SPLIT_BLOCKS); needs one K-block
    # and the core's whole column range in one N-block.
    weight_resident: bool = False
    # A read once per core M-block and retained across its N-blocks (the twin: B streams in N-blocks);
    # needs one K-block.
    act_resident: bool = False
    # Output row groups the writer drains per wait / flush / pop (cb_output_tiles holds depth_out batches).
    write_batch: int = 1
    # Operand CB depths in K-blocks (cb_act_tiles, cb_weight_tiles): DEPTH_ACT / DEPTH_WEIGHT, or
    # ACT_STREAM_DEPTH on an R1b K-walk. The L1 solve and the CB sizes both read them here.
    depth_act: int = DEPTH_ACT
    depth_weight: int = DEPTH_WEIGHT
    # R1a split lines (Refinement 16): one K-block staging buffer per operand line stream (CB_ACT_STAGE /
    # CB_WEIGHT_STAGE), priced by the L1 solve. Only a walk solved with it runs the split lines.
    line_staging: bool = False
    # cb_output_tiles capacity in write batches (Perf 1, _out_block): one whole block where the solve can pay for it,
    # else DEPTH_OUT.
    depth_out: int = DEPTH_OUT

    @property
    def use_partials(self):
        # The K-accumulator exists for a multi-K-block walk, and always under an epilogue (the
        # matmul packs its last K-block there for the epilogue to read: LastBlockTarget::Interm).
        return self.num_k_blocks > 1 or self.epilogue != "none"


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


_FIDELITY_PHASES = {
    ttnn.MathFidelity.LoFi: 1,
    ttnn.MathFidelity.HiFi2: 2,
    ttnn.MathFidelity.HiFi3: 3,
    ttnn.MathFidelity.HiFi4: 4,
}


def _out_list(out):
    """The `chunks` output tensors (equal width, one memory config / dtype / shape). The geometry is the LOGICAL
    output, the chunks side by side."""
    return list(out) if isinstance(out, (list, tuple)) else [out]


def _geometry(a, b, out, fp32_dest_acc_en, epilogue="none", row=None, math_fidelity=None):
    outs = _out_list(out)
    out = outs[0]
    a_shape = list(a.shape)
    b_shape = list(b.shape)
    lead_prod = 1
    for d in a_shape[:-2]:
        lead_prod *= d
    # B is one (K, N) matrix (its leading dims are 1): A's leading dims fold into M, each image tile-padded on its own.
    img_m_tiles = _cdiv(a_shape[-2], TILE)
    tensor_k_tiles = _cdiv(a_shape[-1], TILE)
    tensor_n_tiles = _cdiv(b_shape[-1], TILE)
    out_n_tiles = sum(_cdiv(list(o.shape)[-1], TILE) for o in outs)
    p_dtype = ttnn.float32 if fp32_dest_acc_en else ttnn.bfloat16
    return Geometry(
        tensor_m_tiles=lead_prod * img_m_tiles,
        tensor_k_tiles=tensor_k_tiles,
        tensor_n_tiles=tensor_n_tiles,
        out_n_tiles=out_n_tiles,
        a_tile_bytes=ttnn.tile_size(a.dtype),
        b_tile_bytes=ttnn.tile_size(b.dtype),
        o_tile_bytes=ttnn.tile_size(out.dtype),
        p_tile_bytes=ttnn.tile_size(p_dtype),
        p_dtype=p_dtype,
        dest_limit=4 if fp32_dest_acc_en else 8,
        block_k_cap=tensor_k_tiles if fp32_dest_acc_en else min(tensor_k_tiles, DEST16_BLOCK_K_MAX),
        epilogue=epilogue,
        row_tile_bytes=ttnn.tile_size(row.dtype) if row is not None else 0,
        a_in_l1=a.memory_config().buffer_type == ttnn.BufferType.L1,
        b_in_l1=b.memory_config().buffer_type == ttnn.BufferType.L1,
        out_in_l1=out.memory_config().buffer_type == ttnn.BufferType.L1,
        fidelity_phases=_FIDELITY_PHASES.get(math_fidelity, 4),
        b_banks=_bank_run_banks(b),
        out_chunks=len(outs),
        bank_home=_bank_homes(b),
    )


def _bank_homes(t):
    """Per DRAM bank, its optimal NoC0 reader's logical (x, y) (bank-local placement), when B streams bank runs."""
    if not _bank_run_banks(t):
        return ()
    opt = ttnn.get_optimal_dram_bank_to_logical_worker_assignment(t.device(), ttnn.NOC.NOC_0)
    return tuple((c.x, c.y) for c in opt)


def _out_rot_banks(t):
    """Interleaved bank count of an output tensor's buffer (out_chunks' bank-staggered row walk), else 0."""
    mc = t.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return 0
    return ttnn.get_memory_view(t.device(), mc.buffer_type).num_banks


def _bank_run_banks(t):
    """Banks of an interleaved DRAM tensor whose aligned page equals its tile (bank runs are contiguous), else 0."""
    mc = t.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return 0
    if t.layout != ttnn.TILE_LAYOUT or t.buffer_aligned_page_size() != ttnn.tile_size(t.dtype):
        return 0
    return ttnn.get_memory_view(t.device(), ttnn.BufferType.DRAM).num_banks


# ---------------------------------------------------------------------------
# Work split (core-assignment knob)
# ---------------------------------------------------------------------------


def _placement_for(gm, gn, gx, gy):
    if gm <= gy and gn <= gx:
        return "rect"
    if gm <= gx and gn <= gy:
        return "rect_t"
    if gm == 1 or gn == 1:
        return "flat"
    if FOLD_SPLIT and gx < gm <= gx + FOLD_MAX_EXTRA_BANDS and gn <= gx and gn + (gm - gx) <= gy:
        return "fold_t"  # rect_t over M-bands < gx; M-band gx + t in row gn + t (N-band j at x = j)
    if FOLD_SPLIT and gx < gn <= gx + FOLD_MAX_EXTRA_BANDS and gm <= gx and gm + (gn - gx) <= gy:
        return "fold"  # rect over N-bands < gx; N-band gx + t in row gm + t (M-band i at x = i)
    return None


FOLDS = ("fold", "fold_t")


def fold_core(placement, gx, gm, gn, i, j):
    """Logical region (i, j) -> physical (x, y) of a folded split (FOLD_SPLIT)."""
    if placement == "fold_t":
        return (i, j) if i < gx else (j, gn + i - gx)
    return (j, i) if j < gx else (i, gm + j - gx)


def _row_subblock_h(geom: Geometry, gm: int, core_m: int):
    """Q_N_ROW_AWARE: the subblock height a 1-D N split (gm == 1) contributes to the DEST area (the
    largest power of two <= Q_N_MAX dividing core_m), so the N quantum only has to supply the rest."""
    if not Q_N_ROW_AWARE or gm != 1:
        return 1
    h = 1
    while h * 2 <= Q_N_MAX and core_m % (h * 2) == 0:
        h *= 2
    return h


def grid_candidates(geom: Geometry, gx: int, gy: int):
    """Every legal (grid_m, grid_n) factorization as a GridChoice (used grid, deduplicated)."""
    C = gx * gy
    tm, tn = geom.tensor_m_tiles, geom.tensor_n_tiles
    seen = {}
    for gm in range(1, min(tm, C) + 1):
        for gn in range(1, min(tn, C // gm) + 1):
            core_m = _cdiv(tm, gm)
            n_per = _cdiv(tn, gn)
            q_n = max(geom.q_n_min, min(Q_N_MAX // _row_subblock_h(geom, gm, core_m), _pow2_floor(n_per)))
            # SPLIT_COST_MODEL (Refinement 11): also the epilogue's own quantum, so a column count that the
            # 4-tile subblock quantum would round away stays a candidate (Qwen in_proj M = 1024: 11x10
            # with 3x13 regions instead of 8x11 with 4x12); split_cost prices its narrower subblock.
            for q in (q_n, geom.q_n_min) if SPLIT_COST_MODEL else (q_n,):
                core_n = _round_up(n_per, q)
                um, un = _cdiv(tm, core_m), _cdiv(tn, core_n)
                placement = _placement_for(um, un, gx, gy)
                if placement is None:
                    continue
                grid = GridChoice(um, un, core_m, core_n, q, placement)
                seen.setdefault((um, un, core_m, core_n, q), grid)
    return list(seen.values()) + bank_candidates(geom, gx, gy)


def bank_eligible(geom: Geometry):
    """ACT_STREAM_BANK_LOCAL: B interleaved in DRAM with contiguous bank runs; swiglu only under BANK_LOCAL_SWIGLU
    (pair units) or the partner exchange. Any chunk count: the writer maps every strided output column to its chunk
    (out_chunks::write_row)."""
    return ACT_STREAM_BANK_LOCAL and (BANK_LOCAL_SWIGLU or not geom.swiglu or geom.xchg) and geom.b_banks > 0


def bank_classes(geom: Geometry):
    """(unit, U, sizes): the bank-local stream's units (one B column, or a swiglu (gate, up) pair of 2) fall in U
    = banks / unit classes -- unit i is in class i % U, so class u's units are U apart and, for unit = 1, all in
    bank u (unit = 2: gates in bank 2u, ups in 2u + 1) whenever the row length is a multiple of the banks."""
    unit = 2 if geom.swiglu and not geom.xchg else 1
    U = geom.b_banks // unit
    n_units = geom.tensor_n_tiles // unit
    return unit, U, [len(range(u, n_units, U)) for u in range(U)]


def _even_runs(n, cores):
    """n units cut into `cores` contiguous runs, as even as possible (the longer runs first): [(t0, w)]."""
    out, t = [], 0
    for i in range(cores):
        w = n // cores + (1 if i < n % cores else 0)
        out.append((t, w))
        t += w
    return out


def bank_layout(geom: Geometry, gx: int, rows: int, placement=None):
    """The bank-local split of the first `rows` grid rows: {(x, y): (class u, first class unit t0, units w)} for
    every core of the rectangle (w = 0: an idle core), by BANK_LOCAL_PLACEMENT; None when infeasible.
      "row"    each class owns the cores of its banks' home rows (the row of the bank's optimal NoC0 reader, so
               the bank's responses never turn into a grid column); a row homing two classes is split by x.
               Cores outside every home row idle. A class's units go to its cores in even runs, nearest first.
      "near"   each class takes, in turn, its nearest free core (Manhattan to its homes),
               quotas tracking the class sizes.
      "spread" row-major cores dealt round-robin over the classes. Both work min(cores, units) cores."""
    placement = placement or BANK_LOCAL_PLACEMENT
    unit, U, sizes = bank_classes(geom)
    cores = [(x, y) for y in range(rows) for x in range(gx)]
    homes = [[geom.bank_home[unit * u + i] for i in range(unit)] for u in range(U)]
    local = geom.tensor_n_tiles % geom.b_banks == 0  # a class's units stay in its banks on every K row
    if placement == "row" and local:

        def dist(c, homes_u):  # BANK_LOCAL_ROW_METRIC
            east = BANK_LOCAL_ROW_METRIC == "east"
            return min(((c[0] - hx) % gx if east else abs(c[0] - hx)) + abs(c[1] - hy) for hx, hy in homes_u)

        members = {u: [] for u in range(U)}
        for x, y in cores:
            cands = [(dist((x, y), [(hx, hy)]), u) for u in range(U) for hx, hy in homes[u] if hy == y]
            if cands:
                members[min(cands)[1]].append((x, y))
        if any(not members[u] for u in range(U) if sizes[u]):
            return None
        # BANK_LOCAL_ROW_FILL: the cores of no home row join, one at a time, the class whose cores carry the most
        # units (banks sharing a home row would otherwise stream on half the cores), nearest to its homes first.
        spare = [xy for xy in cores if all(xy not in m for m in members.values())] if BANK_LOCAL_ROW_FILL else []
        for _ in range(len(spare)):
            u = max(range(U), key=lambda u: (sizes[u] / len(members[u]) if members[u] else 0, -u))
            xy = min(spare, key=lambda c: (dist(c, homes[u]), c[1], c[0]))
            spare.remove(xy)
            members[u].append(xy)
        out = {xy: (0, 0, 0) for xy in cores}
        for u in range(U):
            near = sorted(members[u], key=lambda c: (dist(c, homes[u]), c))
            for xy, (t0, w) in zip(near, _even_runs(sizes[u], len(near))):
                out[xy] = (u, t0, w)
        return out
    working = min(len(cores), sum(sizes))  # more cores than units: the rest idle
    quota = [0] * U  # each core goes to the class whose busiest core is busiest
    for _ in range(working):
        u = max(
            (u for u in range(U) if quota[u] < sizes[u]),
            key=lambda u: (_cdiv(sizes[u], quota[u]) if quota[u] else 1 << 30, -u),
        )
        quota[u] += 1
    runs = {u: [(u, t0, w) for t0, w in _even_runs(sizes[u], quota[u])] for u in range(U)}
    out = {}
    if placement == "near" and local:
        free = list(cores)
        while any(runs.values()):
            for u in range(U):
                if runs[u]:
                    xy = min(
                        free, key=lambda c: (min(abs(c[0] - hx) + abs(c[1] - hy) for hx, hy in homes[u]), c[1], c[0])
                    )
                    free.remove(xy)
                    out[xy] = runs[u].pop(0)
    else:
        order = [runs[u][i] for i in range(max(quota)) for u in range(U) if i < quota[u]]
        out = dict(zip(cores, order))
    return {xy: out.get(xy, (0, 0, 0)) for xy in cores}


def bank_candidates(geom: Geometry, gx: int, gy: int):
    """R1b bank-local splits: the first `rows` grid rows (one multicast rectangle), every working core one bank-class
    run (bank_layout); the nominal per-core width is the longest run."""
    if not bank_eligible(geom):
        return []
    unit, _, _ = bank_classes(geom)
    out = []
    for rows in [gy if BANK_LOCAL_ROWS is None else BANK_LOCAL_ROWS]:
        layout = bank_layout(geom, gx, rows)
        if layout is None or gx * rows < 2:
            continue
        core_n = unit * max(w for _, _, w in layout.values())
        out.append(GridChoice(1, gx * rows, geom.tensor_m_tiles, core_n, unit, "bank"))
    return out


def bank_core_columns(geom: Geometry, grid: GridChoice, gx: int):
    """{(x, y): (col0, cols_valid)} in B columns for a `bank` split (bank_layout): units U * unit columns apart."""
    unit, U, _ = bank_classes(geom)
    layout = bank_layout(geom, gx, grid.grid_n // gx)
    return {xy: (unit * (u + U * t0), unit * w) for xy, (u, t0, w) in layout.items()}


def uses_operand_mcast(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """Regime R1a predicate: a 2-D split mapped onto a physical rectangle, so every grid
    line (cores sharing a row region, or a column region) is a physical row or column of cores, and a
    K-block large enough to amortize the per-round line handshake (MCAST_MIN_KBLOCK_BYTES)."""
    kblock_bytes = blk.block_k_tiles * max(blk.block_m_tiles * geom.a_tile_bytes, blk.block_n_tiles * geom.b_tile_bytes)
    return (
        OPERAND_MCAST
        and grid.grid_m > 1
        and grid.grid_n > 1
        and grid.placement in ("rect", "rect_t", *FOLDS)
        and kblock_bytes >= MCAST_MIN_KBLOCK_BYTES
    )


def uses_act_stream(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """Regime R1b predicate: a 1-D N split over more than one core (every core
    owns all rows, so every core needs every A K-block), with an A K-block large enough to amortize the
    per-round handshake with every core (ACT_STREAM_MIN_KBLOCK_BYTES), on a weight-streaming shape (B
    bytes >= output bytes): the A rounds share the writer RISC with the output, so on a write-bound shape
    they would serialize behind the drains (x_embedder 2048x128x3072: 48.5 -> 62.8 us)."""
    b_bytes = geom.tensor_k_tiles * geom.tensor_n_tiles * geom.b_tile_bytes
    out_bytes = geom.tensor_m_tiles * geom.out_n_tiles * geom.o_tile_bytes
    return (
        ACT_STREAM_MCAST
        and b_bytes >= out_bytes
        and grid.grid_m == 1
        and grid.grid_n > 1
        and blk.block_k_tiles * blk.block_m_tiles * geom.a_tile_bytes >= ACT_STREAM_MIN_KBLOCK_BYTES
    )


def k_head_ramp(blk: "Blocking", mode: int, epilogue: str, split: bool = False, none_raw: bool = False):
    """Perf 2 head ramp (kernels/g1_minimal_matmul_split_kschedule.hpp) -> (ramp, compact_a) for an R1-descriptor walk.

    The ramp is the K-walk's delivery schedule wherever it can be expressed. Carve-outs (inexpressible, not
    unmeasured):
      - R1b: the writer's A stream runs its own K loop over nominal K-blocks;
      - residency walks and one-K-block walks: one delivery by construction (a ramp there would introduce
        packer L1 accumulation where K accumulates wholly in DEST -- a precision change, not a speedup);
      - R1a on the matmul_block helper walk (epilogue none, sb_h > 1): the helper strides A rows by block_k, so A
        cannot be compacted and a short head delivery still multicasts a full A slot (the ramp's mechanism is
        gone: measured flat to +2.3%). Not under the split lines (`split`, Refinement 16): there the A slot goes out on
        its own RISC and the ramp's short head is what lets the first round land early (R1A_SPLIT_RAMP).
    compact_a: A laid out with the delivery's row stride -- the raw K-walk only (epilogue, 1 x sb_w subblocks).
    none_raw (Refinement 3, NONE_RAW_WALK_RAMP): an epilogue-none walk that runs on the raw K-walk (none_raw_walk()),
    so it is a raw walk too.
    """
    raw_walk = (epilogue != "none" or none_raw) and blk.sb_h == 1 and not (blk.weight_resident or blk.act_resident)
    if mode == 2 or blk.weight_resident or blk.act_resident or blk.num_k_blocks <= 1:
        return False, False
    if mode == 1 and not raw_walk and not (split and R1A_SPLIT_RAMP):
        return False, False
    return True, raw_walk


def _attach_k_head_ramp(readers, compute, blk, mode, epilogue, writer=None, none_raw=False):
    """`writer`: the split lines' A-line writer (it walks the same deliveries), else None. `none_raw`: the
    epilogue-none walk runs on the raw K-walk and takes the ramp (NONE_RAW_WALK_RAMP)."""
    ramp, compact_a = k_head_ramp(blk, mode, epilogue, split=writer is not None, none_raw=none_raw)
    if not ramp:
        return
    defs = [("GM_K_RAMP", "1"), ("GM_COMPACT_A", "1" if compact_a else "0")]
    for k in [*readers, compute] + ([writer] if writer is not None else []):
        k.defines = list(k.defines) + defs


def none_raw_walk(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """NONE_RAW_WALK: the epilogue-none multi-K-block walk runs on the raw K-walk (compute GM_NONE_RAW_WALK): a
    compute-bound split (K-walk >= NONE_RAW_WALK_MIN_RATIO x every other split_cost term) whose subblock the raw walk
    expresses (the kernel's kwalk_expressible: no residency, sb_w >= sb_h or sb_w == 1)."""
    if not (NONE_RAW_WALK and geom.epilogue == "none" and blk.num_k_blocks > 1):
        return False
    if blk.weight_resident or blk.act_resident or not (blk.sb_w >= blk.sb_h or blk.sb_w == 1):
        return False
    walk, *streams = split_cost_terms(geom, grid, blk)
    return walk >= NONE_RAW_WALK_MIN_RATIO * max(streams)


def r1_b_mcast_split(geom: Geometry, grid: GridChoice):
    """R1_B_MCAST's split shape: an M-only split (every core owns all of N) over > 1 core."""
    return R1_B_MCAST and grid.grid_n == 1 and grid.grid_m > 1 and grid.placement in ("flat", "rect", "rect_t")


def r1_b_mcast(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """R1_B_MCAST: the plain R1 walk with B resident (one B delivery per core) on an M-only split."""
    return r1_b_mcast_split(geom, grid) and blk.weight_resident and operand_mode(geom, grid, blk) == 0


def r1_a_inflight(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """R1_A_INFLIGHT_TILES on a plain R1 M-only split (grid_n == 1: every core streams its own rows of A) over at
    least R1_A_INFLIGHT_MIN_CORES cores, else 0 (off). Elsewhere the cap only serializes a core's read latency."""
    cores = grid.grid_m * grid.grid_n
    m_only = grid.grid_n == 1
    if not R1_A_INFLIGHT_TILES or not m_only or cores < R1_A_INFLIGHT_MIN_CORES:
        return 0
    return R1_A_INFLIGHT_TILES if operand_mode(geom, grid, blk) == 0 else 0


def r1a_prefetch(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """R1A_INJECTOR_AHEAD: the plain R1a helper walk with rings deep enough for the injector stall-shadow."""
    mode = operand_mode(geom, grid, blk)
    return (
        R1A_INJECTOR_AHEAD > 1
        and mode == 1
        and blk.num_k_blocks > 1
        and not (blk.weight_resident or blk.act_resident)
        and not k_head_ramp(blk, mode, geom.epilogue)[0]
        and blk.depth_act == blk.depth_weight >= R1A_PREFETCH_DEPTH  # one ring depth addresses both
    )


def staging_bytes(geom: Geometry, blk: "Blocking"):
    """The split lines' staging buffers: one K-block of each operand."""
    return blk.block_k_tiles * (blk.block_m_tiles * geom.a_tile_bytes + blk.block_n_tiles * geom.b_tile_bytes)


def _r1a_split_shape(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """An R1a walk the split line streams can express (no residency, not the injector
    prefetch, rectangular lines: rotating senders need a rectangle, so not a fold) and pay for
    (R1A_SPLIT_MIN_RATIO), whether or not it was solved with staging."""
    mode = operand_mode(geom, grid, blk)
    if not (
        R1A_SPLIT_LINES
        and mode == 1
        and grid.placement not in FOLDS
        and not (blk.weight_resident or blk.act_resident)
        and not r1a_prefetch(geom, grid, blk)
    ):
        return False
    walk, _, core_read, _ = split_cost_terms(geom, grid, blk)
    # The A line moves to the writer RISC (NoC1), so it must be the lighter line: FLUX proj_out 2048x3072x128 (A line
    # 1.18 MB per line vs 196 KB of B; A injectors ~2x the K-walk at HiFi4, ~4x at HiFi2) measured 69 -> 84 us at
    # HiFi4 on the split lines (at HiFi2 the fixed injectors' prefetch keeps it: >= R1A_PREFETCH_MIN_RATIO).
    a_line = grid.core_m_tiles * geom.tensor_k_tiles * geom.a_tile_bytes
    b_line = grid.core_n_tiles * geom.tensor_k_tiles * geom.b_tile_bytes
    return a_line <= b_line and R1A_SPLIT_MIN_RATIO * walk <= core_read < R1A_PREFETCH_MIN_RATIO * walk


def r1a_split(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """R1A_SPLIT_LINES: the walk runs the split line streams (solved with their staging buffers)."""
    return blk.line_staging and _r1a_split_shape(geom, grid, blk)


def operand_mode(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """The operand source of an R1 walk (reader CT arg): 0 = R1 (per-core reads), 1 = R1a (row / column
    line multicast), 2 = R1b (A broadcast stream on the writer, B per core)."""
    if uses_operand_mcast(geom, grid, blk):
        return 1
    if uses_act_stream(geom, grid, blk):
        return 2
    return 0


def injector_offsets(grid: GridChoice):
    """(act_offset, weight_offset) of the R1a line injectors: the act line of row region i injects
    from column region (act_offset + i) % grid_n, the weight line of column region j from row region
    (weight_offset + j) % grid_m (ttnn.Mcast `Staggered` placement). Offsets minimize the number of
    cores that inject both operands (zero whenever possible)."""
    if not STAGGER_INJECTORS:
        return 0, 0
    best = None
    for sa in range(grid.grid_n):
        for sb in range(grid.grid_m):
            both = sum(1 for i in range(grid.grid_m) if (sb + (sa + i) % grid.grid_n) % grid.grid_m == i)
            if best is None or both < best[0]:
                best = (both, sa, sb)
            if both == 0:
                return sa, sb
    return best[1], best[2]


def grid_work(grid: GridChoice):
    """W: per-core output tiles, the critical path (each costs tensor_k_tiles matmul steps)."""
    return grid.core_m_tiles * grid.core_n_tiles


def read_traffic(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """Aggregate A + B bytes read over the used cores, including the re-reads the block split adds
    (A once per N-block, B once per M-block of each core's region; a resident operand is read once),
    L1-sourced bytes weighted by L1_READ_COST."""
    nb_m = 1 if blk.weight_resident else _cdiv(grid.core_m_tiles, blk.block_m_tiles)  # B re-reads per M-block
    nb_n = 1 if blk.act_resident else _cdiv(grid.core_n_tiles, blk.block_n_tiles)  # A re-reads per N-block
    a_cost = L1_READ_COST if geom.a_in_l1 else 1.0
    b_cost = L1_READ_COST if geom.b_in_l1 else 1.0
    a_per_core = geom.tensor_k_tiles * grid.core_m_tiles * geom.a_tile_bytes * nb_n * a_cost
    b_per_core = geom.tensor_k_tiles * grid.core_n_tiles * geom.b_tile_bytes * nb_m * b_cost
    mode = operand_mode(geom, grid, blk)
    if mode == 1:
        # R1a: one A read per grid row-line, one B read per column-line.
        return a_per_core * grid.grid_m + b_per_core * grid.grid_n
    if mode == 2 and grid.placement == "bank":
        # R1b bank-local: B exactly once (no nominal padding), A through the one-rectangle injector.
        b_total = geom.tensor_k_tiles * geom.tensor_n_tiles * geom.b_tile_bytes
        return max(a_per_core + b_total, a_per_core * BANK_LOCAL_INJECTOR_COST)
    if mode == 2:
        # R1b: A read once (by the injector), B per core; the single injector's throughput caps it.
        return max(a_per_core + b_per_core * grid.grid_n, a_per_core * ACT_STREAM_INJECTOR_COST)
    cores = grid.grid_m * grid.grid_n
    if r1_b_mcast(geom, grid, blk):
        # R1_B_MCAST: B once per B group (about one per grid row the split spans).
        return a_per_core * cores + b_per_core * min(cores, R1_B_MCAST_GROUPS)
    return (a_per_core + b_per_core) * cores


def _unpack_cycles(tile_bytes):
    return tile_bytes / UNPACK_BYTES_PER_CYCLE + UNPACK_TILE_CYCLES


def tile_k_cycles(geom: Geometry, sb_h: int, sb_w: int):
    """Cycles per output tile per K tile: the FPU's fidelity passes, or the subblock's operand unpacks
    (sb_h + sb_w tiles per sb_h * sb_w products) when they bind."""
    fpu = FPU_CYCLES_PER_TILE_K * geom.fidelity_phases
    if SUBBLOCK_UNPACK_AWARE:
        return max(fpu, _unpack_cycles(geom.a_tile_bytes) / sb_w, _unpack_cycles(geom.b_tile_bytes) / sb_h)
    return max(fpu, UNPACK_CYCLES_PER_TILE * (sb_h + sb_w) / (sb_h * sb_w))


def padded_work(grid: GridChoice, blk: "Blocking"):
    """Output tiles a core's walk computes: every core walks the nominal blocks of the grid-uniform region
    (a ragged last block still runs its full block_m x block_n)."""
    nb_m = _cdiv(grid.core_m_tiles, blk.block_m_tiles)
    nb_n = _cdiv(grid.core_n_tiles, blk.block_n_tiles)
    return nb_m * blk.block_m_tiles * nb_n * blk.block_n_tiles


def split_cost(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """SPLIT_COST_MODEL: estimated cycles of a split (the max of its overlapped streams)."""
    return max(split_cost_terms(geom, grid, blk))


def split_cost_terms(geom: Geometry, grid: GridChoice, blk: "Blocking"):
    """(K-walk, DRAM stream, busiest core's reads, busiest core's writes) in cycles."""
    walk = padded_work(grid, blk) * geom.tensor_k_tiles * tile_k_cycles(geom, blk.sb_h, blk.sb_w)
    out_bytes = geom.tensor_m_tiles * geom.out_n_tiles * geom.o_tile_bytes
    if geom.out_in_l1:
        out_bytes *= L1_READ_COST  # Refinement 19: an L1 output's writes only load the NoC (as L1 operand reads)
    rate = BANK_LOCAL_DRAM_BYTES_PER_CYCLE if grid.placement == "bank" else DRAM_BYTES_PER_CYCLE
    dram = (read_traffic(geom, grid, blk) + out_bytes) / rate
    # The busiest reading core: R1 reads its own A (once per N-block) and B (once per M-block); an R1a line
    # injector reads + multicasts one of them for its line; R1b's injector is priced inside read_traffic.
    nb_m = 1 if blk.weight_resident else _cdiv(grid.core_m_tiles, blk.block_m_tiles)
    nb_n = 1 if blk.act_resident else _cdiv(grid.core_n_tiles, blk.block_n_tiles)
    a_core = grid.core_m_tiles * geom.tensor_k_tiles * geom.a_tile_bytes * nb_n
    b_core = grid.core_n_tiles * geom.tensor_k_tiles * geom.b_tile_bytes * nb_m
    mode = operand_mode(geom, grid, blk)
    core_bytes = max(a_core, b_core) if mode == 1 else (0 if mode == 2 else a_core + b_core)
    # (R1_B_MCAST: the group's injector still reads its own A and all of B -- one core's DRAM rate: 64 cores of
    # ASPP 1x1 2048x2048x256 with a 557 KB B ran 35.5 us against 28.5 on its R1a split.)
    core_cycles = core_bytes / CORE_READ_BYTES_PER_CYCLE
    if grid.placement == "bank":
        # The bank-local split: its busiest core streams its own B run, and its A stream pays a handshake round per
        # K-block of every block (64x16384x256, 16-bit DEST: 64 rounds of 32 KB on 8 working cores, 134 us vs 84 us
        # on its R1 split).
        rounds = _cdiv(grid.core_m_tiles, blk.block_m_tiles) * _cdiv(grid.core_n_tiles, blk.block_n_tiles)
        core_cycles = max(b_core / CORE_READ_BYTES_PER_CYCLE, rounds * blk.num_k_blocks * BANK_LOCAL_ROUND_CYCLES)
    core_out = grid.core_m_tiles * geom.out_block_n(grid.core_n_tiles) * geom.o_tile_bytes
    return walk, dram, core_cycles, core_out / CORE_WRITE_BYTES_PER_CYCLE


def choose_split_among(geom: Geometry, candidates, budget: int):
    """SPLIT_COST_MODEL ranking over `candidates`: (split_cost, (grid, blk)) of the lexicographic min of (split_cost,
    aggregate read traffic, W, used cores), or None when no candidate's blocking fits. Candidates are visited in W
    order and the walk stops once W alone (the unpadded FPU floor) exceeds the best cost."""
    floor = geom.tensor_k_tiles * FPU_CYCLES_PER_TILE_K * geom.fidelity_phases
    best_key, best = None, None
    for grid in sorted(candidates, key=grid_work):
        if best_key is not None and grid_work(grid) * floor > best_key[0]:
            break
        try:
            blk = choose_blocking(geom, grid, budget)
        except RuntimeError:
            continue
        if grid.placement == "bank" and operand_mode(geom, grid, blk) != 2:
            continue  # the bank-local column map exists only on the R1b reader / writer
        key = (
            split_cost(geom, grid, blk),
            read_traffic(geom, grid, blk),
            grid_work(grid),
            grid.grid_m * grid.grid_n,
        )
        if best_key is None or key < best_key:
            best_key, best = key, (grid, blk)
    return None if best is None else (best_key[0], best)


def choose_split(geom: Geometry, gx: int, gy: int, budget: int):
    """Core-assignment knob + extent knobs together. SPLIT_COST_MODEL: solve the blocking of every
    factorization and take the lexicographic min of (split_cost, aggregate read traffic, W, used cores)
    (choose_split_among); a folded candidate (FOLD_SPLIT) only when it beats the best rectangle by FOLD_MIN_GAIN.
    Legacy: among the factorizations whose W is within (1 + GRID_W_SLACK) of the best W, the
    lexicographic min of (aggregate read traffic incl. block re-reads, W, used cores)."""
    candidates = grid_candidates(geom, gx, gy)
    if SPLIT_COST_MODEL:
        best = choose_split_among(geom, [g for g in candidates if g.placement not in FOLDS], budget)
        # FOLD_MIN_GAIN: the best fold only displaces the best rectangle split by a clear margin. Folds of the best
        # rectangle's orientation (rect_t -> fold_t, rect -> fold) are ranked first: the cost model does not separate a
        # fold from its transpose (single-block QKV: 12 x 9 fold_t 1037 us, 9 x 12 fold 1044 us, same split_cost).
        family = {"rect": "fold", "rect_t": "fold_t"}.get(best[1][0].placement) if best is not None else None
        folds = [g for g in candidates if g.placement in FOLDS]
        fold = choose_split_among(geom, [g for g in folds if g.placement == family], budget)
        fold = fold if fold is not None else choose_split_among(geom, folds, budget)
        walk_bound = lambda c: c is not None and (lambda t: t[0] >= FOLD_MIN_WALK_RATIO * max(t[1:]))(
            split_cost_terms(geom, *c[1])
        )
        if best is None or (walk_bound(fold) and walk_bound(best) and fold[0] < (1 - FOLD_MIN_GAIN) * best[0]):
            best = fold
        if best is None:
            raise RuntimeError(
                f"g1_minimal_matmul_split: even the minimum block does not fit the L1 CB budget of {budget} bytes"
            )
        return best[1]
    candidates = [g for g in candidates if g.placement not in FOLDS]
    w_cap = min(grid_work(g) for g in candidates) * (1 + GRID_W_SLACK)
    best_key, best = None, None
    for grid in candidates:
        if grid_work(grid) > w_cap:
            continue
        try:
            blk = choose_blocking(geom, grid, budget)
        except RuntimeError:
            continue
        if grid.placement == "bank" and operand_mode(geom, grid, blk) != 2:
            continue
        key = (read_traffic(geom, grid, blk), grid_work(grid), grid.grid_m * grid.grid_n)
        if best_key is None or key < best_key:
            best_key, best = key, (grid, blk)
    if best is None:
        raise RuntimeError(
            f"g1_minimal_matmul_split: even the minimum block does not fit the L1 CB budget of {budget} bytes"
        )
    return best


def _logical_cores(grid: GridChoice, gx: int):
    """[(i, j, CoreCoord)] for every used logical region, plus the CoreRangeSet covering them."""
    out = []
    for i in range(grid.grid_m):
        for j in range(grid.grid_n):
            if grid.placement == "rect":
                x, y = j, i
            elif grid.placement == "bank":
                x, y = j % gx, j // gx
            elif grid.placement == "rect_t":
                x, y = i, j
            elif grid.placement in FOLDS:
                x, y = fold_core(grid.placement, gx, grid.grid_m, grid.grid_n, i, j)
            else:
                p = i * grid.grid_n + j
                x, y = p % gx, p // gx
            out.append((i, j, ttnn.CoreCoord(x, y)))
    if grid.placement == "rect":
        ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.grid_n - 1, grid.grid_m - 1))]
    elif grid.placement == "bank":
        ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, grid.grid_n // gx - 1))]
    elif grid.placement == "rect_t":
        ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.grid_m - 1, grid.grid_n - 1))]
    elif grid.placement in FOLDS:
        # the main rectangle (gx wide) and the extra rows below it (as wide as the short axis)
        short, extra = (
            (grid.grid_n, grid.grid_m - gx) if grid.placement == "fold_t" else (grid.grid_m, grid.grid_n - gx)
        )
        ranges = [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, short - 1)),
            ttnn.CoreRange(ttnn.CoreCoord(0, short), ttnn.CoreCoord(short - 1, short + extra - 1)),
        ]
    else:
        n = len(out)
        full_rows, rem = n // gx, n % gx
        ranges = []
        if full_rows:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
        if rem:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return out, ttnn.CoreRangeSet(ranges)


# ---------------------------------------------------------------------------
# Blocking (extent knobs, L1 solve)
# ---------------------------------------------------------------------------


def choose_subblock(block_m, block_n, dest_limit, geom=None):
    """Largest sb_h*sb_w <= dest_limit with sb_h | block_m, sb_w | block_n. Ties: SUBBLOCK_MIN_UNPACK
    prefers the smallest operand-unpack count per subblock (sb_h + sb_w per K step), then larger sb_w;
    otherwise larger sb_w. `geom` (the R1 family, SUBBLOCK_UNPACK_AWARE): the cheapest tile_k_cycles first, then
    the larger area, then the larger sb_w -- so an 8 x 15 block takes 1 x 3 over 4 x 1 at LoFi."""

    def key(h, w):
        if geom is not None and SUBBLOCK_UNPACK_AWARE:
            return (-tile_k_cycles(geom, h, w), h * w, w)
        return (h * w, -(h + w) if SUBBLOCK_MIN_UNPACK else 0, w)

    best = (1, 1)
    for h in _divisors(block_m):
        for w in _divisors(block_n):
            if h * w <= dest_limit and key(h, w) > key(*best):
                best = (h, w)
    return best


def _footprint(geom, bm, bn, bk, partials, depth_weight=None, depth_act=None):
    """F(block_m, block_n, block_k) of l1_ledger.md, epilogue terms included (E_bias, E_xchg).
    An epilogue always needs cb_partials (the matmul's last K-block lands there)."""
    depth_act = DEPTH_ACT if depth_act is None else depth_act
    depth_weight = DEPTH_WEIGHT if depth_weight is None else depth_weight
    sb_h = choose_subblock(bm, bn, geom.dest_limit, geom)[0]  # the output row group's height
    partials = partials or geom.epilogue != "none"
    return (
        depth_act * bm * bk * geom.a_tile_bytes
        + depth_weight * bk * bn * geom.b_tile_bytes
        + (bm * bn * geom.p_tile_bytes if partials else 0)
        + DEPTH_OUT * sb_h * geom.out_block_n(bn) * geom.o_tile_bytes
        + bn * geom.row_tile_bytes  # cb_bias_row: one N-block row
        + (bm * bn * geom.p_tile_bytes + XCHG_TOKEN_BYTES if geom.xchg else 0)  # cb_xchg + cb_xchg_token
    )


def _block_k_max(geom, bm, bn, budget, depths=None):
    """Largest block_k with F(bm, bn, block_k, partials=True) <= budget (F is affine in block_k)."""
    da, dw = depths or (DEPTH_ACT, DEPTH_WEIGHT)
    fixed = _footprint(geom, bm, bn, 0, partials=True)
    per_k = da * bm * geom.a_tile_bytes + dw * bn * geom.b_tile_bytes
    if budget < fixed:
        return 0
    return (budget - fixed) // per_k


def _k_split(tk, bk_max):
    """Balanced K split: (block_k_tiles, num_k_blocks, last_block_k_tiles)."""
    bk_max = max(1, min(bk_max, tk))
    num_k_blocks = _cdiv(tk, bk_max)
    block_k = _cdiv(tk, num_k_blocks)
    num_k_blocks = _cdiv(tk, block_k)
    last = tk - (num_k_blocks - 1) * block_k
    assert 0 < last <= block_k
    return block_k, num_k_blocks, last


def _make_blocking(geom, bm, bn, bk_max, depths=None):
    block_k, nkb, last = _k_split(geom.tensor_k_tiles, min(bk_max, geom.block_k_cap))
    sb_h, sb_w = choose_subblock(bm, bn, geom.dest_limit, geom)
    da, dw = depths or (DEPTH_ACT, DEPTH_WEIGHT)
    return Blocking(bm, bn, block_k, nkb, last, sb_h, sb_w, geom.epilogue, depth_act=da, depth_weight=dw)


def _resident_split(geom: Geometry, grid: GridChoice):
    """RESIDENT_SPLIT_BLOCKS: the one-block, one-K-block walk of S1 split along one axis with the smaller
    per-core operand resident (it fits: every CB term shrinks with the split extent). None when off or
    the axis is too short to split. B resident: M-blocks, multiples of the whole region's subblock height
    (the subblock, i.e. SRC operand reuse, holds). A resident: N-blocks, multiples of the N quantum."""
    cm, cn, tk = grid.core_m_tiles, grid.core_n_tiles, geom.tensor_k_tiles
    if RESIDENT_SPLIT_BLOCKS <= 1:
        return None
    if cm * geom.a_tile_bytes <= cn * geom.b_tile_bytes:
        bn = min(cn, _round_up(_cdiv(cn, RESIDENT_SPLIT_BLOCKS), grid.q_n))
        if bn < cn:
            return replace(_make_blocking(geom, cm, bn, tk), act_resident=True)
    else:
        sb_h, _ = choose_subblock(cm, cn, geom.dest_limit, geom)
        bm = min(cm, _round_up(_cdiv(cm, RESIDENT_SPLIT_BLOCKS), sb_h))
        if bm < cm:
            return replace(_make_blocking(geom, bm, cn, tk), weight_resident=True)
    return None


def _stream_depths(geom: Geometry, grid: GridChoice):
    """ACT_STREAM_DEPTH for both operand rings when the split can run R1b (its K-walk), else None."""
    probe = Blocking(grid.core_m_tiles, 1, geom.tensor_k_tiles, 1, geom.tensor_k_tiles, 1, 1)
    if ACT_STREAM_DEPTH and uses_act_stream(geom, grid, replace(probe, block_k_tiles=geom.tensor_k_tiles)):
        return (ACT_STREAM_DEPTH, ACT_STREAM_DEPTH)
    return None


def choose_blocking(geom: Geometry, grid: GridChoice, budget: int) -> Blocking:
    return _out_block(geom, grid, _choose_blocking_base(geom, grid, budget), budget)


def _blk_bytes(geom, blk, bk=None, depth_out=None):
    """The solve's footprint of `blk` (optionally at K-block `bk` and an output CB of `depth_out` write batches)."""
    bk = blk.block_k_tiles if bk is None else bk
    depth_out = blk.depth_out if depth_out is None else depth_out
    rg_bytes = blk.sb_h * geom.out_block_n(blk.block_n_tiles) * geom.o_tile_bytes
    probe = replace(blk, block_k_tiles=bk)
    return (
        _footprint(geom, blk.block_m_tiles, blk.block_n_tiles, bk, blk.use_partials, blk.depth_weight, blk.depth_act)
        + (depth_out * blk.write_batch - DEPTH_OUT) * rg_bytes
        + (staging_bytes(geom, probe) if blk.line_staging else 0)
    )


def _out_block(geom, grid, blk, budget):
    """Perf 1 (perf_experiments/block_out_buffer): cb_output_tiles holds the whole block (block_m / sb_h row groups).

    A block's output is final only in its last K-delivery, so with DEPTH_OUT row groups the compute's streamed copy
    waited on the writer's drain of the whole block at every block boundary (the next block's K-walk could not start).
    A whole-block output CB lets compute copy the block out at full speed and walk the next block while the writer
    drains. Paid for by a smaller block_k (down to the solve's floor, same block and operand mode) when the free L1
    does not cover it; else the largest output depth the free L1 holds. PERF FOCUS (2304x6144x9216 chunks 3, HiFi2):
    block_k 11 -> 9, 1037.0 -> 982.5 us (block_k 9 with 2 row groups alone: 1020.8; 4 / 5 of 6 row groups at
    block_k 10: 1011 / 1010); QKV img 2048 939.4 -> 888.6; 4096x1536x5120 (12 row groups, free L1) 366.7 -> 310.9.
    Carve-outs, by meaning: a one-block core or a one-K-block walk has no block boundary to decouple (its block_k is
    never cut); the R1b stream (operand mode 2) is DRAM-bound and its block_k / ring depth set its stream rate
    (Refinement 4: depth 3 / 5 / 8 = 293.7 / 285.7 / 276-279 us), so there it only takes free L1.
    """
    whole = (blk.block_m_tiles // blk.sb_h) // blk.write_batch  # write batches in one block
    if whole <= blk.depth_out:
        return blk
    mode = operand_mode(geom, grid, blk)
    multi_block = _cdiv(grid.core_m_tiles, blk.block_m_tiles) * _cdiv(grid.core_n_tiles, blk.block_n_tiles) > 1
    if multi_block and blk.num_k_blocks > 1 and mode != 2:
        floor = min(geom.tensor_k_tiles, BLOCK_K_FLOOR)
        for bk in range(blk.block_k_tiles, floor - 1, -1):
            if _blk_bytes(geom, blk, bk, whole) <= budget:
                k, nkb, last = _k_split(geom.tensor_k_tiles, bk)
                cand = replace(blk, block_k_tiles=k, num_k_blocks=nkb, last_block_k_tiles=last, depth_out=whole)
                if operand_mode(geom, grid, cand) == mode:
                    return cand
                break
    for d in range(whole, blk.depth_out, -1):  # free L1 only
        if _blk_bytes(geom, blk, None, d) <= budget:
            return replace(blk, depth_out=d)
    return blk


def _choose_blocking_base(geom: Geometry, grid: GridChoice, budget: int) -> Blocking:
    depths = _stream_depths(geom, grid)
    blk = _choose_blocking(geom, grid, budget, depths)
    if depths is not None and operand_mode(geom, grid, blk) != 2:
        blk = _choose_blocking(geom, grid, budget)  # the solved K-block missed the R1b gate: plain depths
    elif depths is not None and blk.block_m_tiles < grid.core_m_tiles:
        # ACT_STREAM_MIN_DEPTH (Refinement 16): the deep rings made the solve split the core's rows into M-blocks,
        # so every core streams its B columns once per M-block -- the R1b walk's dominant traffic. A shallower ring
        # (down to ACT_STREAM_MIN_DEPTH) that keeps all rows in one block streams B once: text-encoder gate
        # 512x5120x16384 (bfp8, 89 MB of B) two 8-row M-blocks at depth 4 477 us -> one 16-row block at depth 3 405 us.
        for d in range(depths[0] - 1, ACT_STREAM_MIN_DEPTH - 1, -1):
            shallow = _choose_blocking(geom, grid, budget, (d, d))
            if operand_mode(geom, grid, shallow) == 2 and shallow.block_m_tiles == grid.core_m_tiles:
                blk = shallow
                break
    # R1A_SPLIT_LINES: re-solve with one more K-block of each operand (the line streams' staging buffers; the rings
    # keep their depth); kept only while the walk stays a split-lines R1a walk, the staging fits, and it costs only
    # K-block width: a staged solve that shrinks the output block re-reads operands per block (Qwen3.8 out_proj
    # 4096x1536x5120: 13x15 -> two 7x16 M-blocks, 226 -> 268 us).
    if _r1a_split_shape(geom, grid, blk):
        staged = _choose_blocking(geom, grid, budget, (blk.depth_act + 1, blk.depth_weight + 1))
        staged = replace(staged, depth_act=blk.depth_act, depth_weight=blk.depth_weight, line_staging=True)
        fits = (
            _footprint(
                geom,
                staged.block_m_tiles,
                staged.block_n_tiles,
                staged.block_k_tiles,
                staged.use_partials,
                depth_weight=staged.depth_weight,
                depth_act=staged.depth_act,
            )
            + staging_bytes(geom, staged)
            <= budget
        )
        same_block = (staged.block_m_tiles, staged.block_n_tiles) == (blk.block_m_tiles, blk.block_n_tiles)
        if fits and same_block and _r1a_split_shape(geom, grid, staged):
            blk = staged
    # MIN_K_BLOCKS: an R1a walk without the head ramp (the ramp already shortens the fill on the raw walk:
    # 384x1536x1024 bias +5% re-split under it).
    mode = operand_mode(geom, grid, blk)
    if 1 < blk.num_k_blocks < MIN_K_BLOCKS and mode == 1 and not k_head_ramp(blk, mode, geom.epilogue)[0]:
        bk, nkb, last = _k_split(geom.tensor_k_tiles, max(BLOCK_K_FLOOR, _cdiv(geom.tensor_k_tiles, MIN_K_BLOCKS)))
        finer = replace(blk, block_k_tiles=bk, num_k_blocks=nkb, last_block_k_tiles=last)
        if bk < blk.block_k_tiles and operand_mode(geom, grid, finer) == 1:
            blk = finer
    # R1A_INJECTOR_AHEAD: deepen the operand rings of a plain R1a helper walk (shrinking block_k when they do
    # not fit), as long as the walk stays R1a.
    d = R1A_PREFETCH_DEPTH
    deeper = replace(blk, depth_act=max(d, blk.depth_act), depth_weight=max(d, blk.depth_weight))
    walk, _, core_read, _ = split_cost_terms(geom, grid, blk)
    if (
        R1A_INJECTOR_AHEAD > 1
        and not blk.line_staging
        and core_read >= R1A_PREFETCH_MIN_RATIO * walk
        and r1a_prefetch(geom, grid, deeper)
    ):
        bm, bn = blk.block_m_tiles, blk.block_n_tiles
        depths = (deeper.depth_act, deeper.depth_weight)
        bk_max = min(blk.block_k_tiles, _block_k_max(geom, bm, bn, budget, depths))
        if bk_max >= min(geom.tensor_k_tiles, BLOCK_K_FLOOR):
            bk, nkb, last = _k_split(geom.tensor_k_tiles, bk_max)
            deeper = replace(deeper, block_k_tiles=bk, num_k_blocks=nkb, last_block_k_tiles=last)
            if r1a_prefetch(geom, grid, deeper):
                blk = deeper
    # Write batching: grows only the output CB term of F (DEPTH_OUT * batch row groups).
    groups = blk.block_m_tiles // blk.sb_h
    row_group_bytes = blk.sb_h * geom.out_block_n(blk.block_n_tiles) * geom.o_tile_bytes
    base = _footprint(
        geom,
        blk.block_m_tiles,
        blk.block_n_tiles,
        blk.block_k_tiles,
        blk.use_partials,
        depth_weight=blk.depth_weight,
        depth_act=blk.depth_act,
    ) + (staging_bytes(geom, blk) if blk.line_staging else 0)
    for batch in sorted((d for d in _divisors(groups) if d <= OUT_WRITE_BATCH_ROW_GROUPS), reverse=True):
        if base + DEPTH_OUT * (batch - 1) * row_group_bytes <= budget:
            return replace(blk, write_batch=batch)
    return blk


def _choose_blocking(geom: Geometry, grid: GridChoice, budget: int, depths=None) -> Blocking:
    """`depths`: (depth_act, depth_weight) of a K-walk (S2 / S3), default (DEPTH_ACT, DEPTH_WEIGHT). The
    one-K-block S1 walk keeps the defaults (its depth-2 rings already hold its whole walk)."""
    da, dw = depths or (DEPTH_ACT, DEPTH_WEIGHT)
    tk = geom.tensor_k_tiles
    cm, cn = grid.core_m_tiles, grid.core_n_tiles
    k_floor = min(tk, BLOCK_K_FLOOR, geom.block_k_cap)
    one_k_block = geom.block_k_cap >= tk  # the precision cap allows K in a single DEST chain

    # S1: whole per-core region, one resident K-block, no accumulator.
    if one_k_block and _footprint(geom, cm, cn, tk, partials=False) <= budget:
        # R1_B_MCAST (Refinement 19): an M-only split keeps B resident (its one delivery is multicast) and streams
        # its rows in M-blocks, ahead of the K split below (which would read B per K-block on every core).
        if r1_b_mcast_split(geom, grid):
            sb_h, _ = choose_subblock(cm, cn, geom.dest_limit, geom)
            bm = min(cm, _round_up(_cdiv(cm, RESIDENT_SPLIT_BLOCKS), sb_h))
            resident = replace(_make_blocking(geom, bm, cn, tk), weight_resident=True)
            if operand_mode(geom, grid, resident) == 0:
                return resident
        # A core whose whole walk is this single K-block can neither use the second slot of the
        # depth-2 operand CBs nor overlap its read with compute. Split K so compute starts on the
        # first half while the second lands (the two halves fill exactly the old one-slot footprint).
        if SINGLE_WALK_K_BLOCKS > 1 and tk >= SINGLE_WALK_K_BLOCKS * BLOCK_K_FLOOR:
            bk = _cdiv(tk, SINGLE_WALK_K_BLOCKS)
            if _footprint(geom, cm, cn, bk, partials=True) <= budget:
                return _make_blocking(geom, cm, cn, bk)
        whole = _make_blocking(geom, cm, cn, tk)
        resident = None if grid.placement == "bank" else _resident_split(geom, grid)
        # The split must not cost the R1a / R1b operand multicast: a smaller K-block can drop under
        # MCAST_MIN_KBLOCK_BYTES (2048x256x512 bf8b, 16-bit DEST: 52 -> 26 KB A rounds, +11% as plain R1).
        if resident is not None and operand_mode(geom, grid, resident) == operand_mode(geom, grid, whole):
            return resident
        return whole

    # S2: whole region, K-walk with the accumulator.
    bk_max = _block_k_max(geom, cm, cn, budget, depths)
    if bk_max >= k_floor:
        return _make_blocking(geom, cm, cn, bk_max, depths)

    # S3: shrink the output block; minimize A/B re-reads, ties to the larger block. SPLIT_COST_MODEL
    # (Refinement 11): minimize the block's split_cost instead -- it prices the padded work of a block that
    # does not divide the region (every core walks nominal blocks: FLUX single out's 7x20 region in 12-wide
    # blocks computed 7x24, 1760 us; 10-wide blocks, 1x2 subblock, 1544 us) against the re-reads -- and let
    # block_n step by the epilogue's own quantum (q_n_min) as well as the split's subblock quantum q_n.
    def solved(bm, bn):
        if one_k_block and _footprint(geom, bm, bn, tk, partials=False) <= budget:
            return _make_blocking(geom, bm, bn, tk)
        return _make_blocking(geom, bm, bn, _block_k_max(geom, bm, bn, budget, depths), depths)

    quanta = sorted({grid.q_n, geom.q_n_min}) if SPLIT_COST_MODEL else [grid.q_n]
    best_key, best = None, None
    seen = set()
    for nb_m in range(1, cm + 1):
        bm = _cdiv(cm, nb_m)
        for q in quanta:
            for nb_n in range(1, _cdiv(cn, q) + 1):
                bn = _round_up(_cdiv(cn, nb_n), q)
                if (bm, bn) in seen:
                    continue
                seen.add((bm, bn))
                if _footprint(geom, bm, bn, k_floor, partials=True, depth_weight=dw, depth_act=da) > budget:
                    continue
                eff_nb_m, eff_nb_n = _cdiv(cm, bm), _cdiv(cn, bn)
                reread = tk * (cm * geom.a_tile_bytes * (eff_nb_n - 1) + cn * geom.b_tile_bytes * (eff_nb_m - 1))
                key = (reread, -(bm * bn))
                if SPLIT_COST_MODEL:
                    key = (split_cost(geom, grid, solved(bm, bn)),) + key
                if best_key is None or key < best_key:
                    best_key, best = key, (bm, bn)
    if best is not None:
        return solved(*best)

    # S4
    raise RuntimeError(
        f"g1_minimal_matmul_split: even the minimum block does not fit the L1 CB budget of {budget} bytes"
    )


def _l1_tensor_bytes_per_core(tensors, num_cores):
    total = 0
    for t in tensors:
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.L1:
            continue
        if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
            total += _cdiv(t.buffer_num_pages(), num_cores) * t.buffer_aligned_page_size()
        else:
            shape = mc.shard_spec.shape
            total += _cdiv(shape[0], TILE) * _cdiv(shape[1], TILE) * t.buffer_aligned_page_size()
    return total


def _lowest_allocated_l1_offset(view):
    """Offset (from the bank base, where the CB region starts) of the lowest allocated L1 block, or
    the bank size when nothing is allocated. L1 tensors are placed top-down but freed blocks leave
    holes, so this -- not `total - allocated` -- is where the CB region must end (program.cpp throws
    "circular buffers ... clash with L1 buffers" otherwise)."""
    allocated = [int(b["address"]) for b in view.block_table if b["allocated"] == "yes"]
    return min(allocated) if allocated else view.total_bytes_per_bank


def l1_cb_budget(device, op_tensors):
    """Bytes per core the CBs may use: the worker-L1 region from l1_unreserved_base (where CBs start
    and where program.cpp bounds them) up to the lowest allocated L1 block, never more than the bank
    minus this op's own L1-resident tensors per core, minus the reserve knob. Note:
    ttnn.get_max_worker_l1_unreserved_size() counts from the kernel-config ring buffer, below the CB
    base, and over-states the budget."""
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    room = min(
        _lowest_allocated_l1_offset(view),
        view.total_bytes_per_bank - _l1_tensor_bytes_per_core(op_tensors, view.num_banks),
    )
    return room - L1_RESERVE_BYTES


def plan(a, b, out, fp32_dest_acc_en, device, epilogue="none", row=None, math_fidelity=None):
    """The full blocking decision (geometry, grid, blocking, (gx, gy)). Exposed for tests / perf tooling.
    `out` is the list of chunk tensors, `row` the bias tensor (or None); `math_fidelity` feeds the split cost
    model (None = HiFi4)."""
    geom = _geometry(a, b, out, fp32_dest_acc_en, epilogue, row, math_fidelity)
    grid_size = device.compute_with_storage_grid_size()
    gx, gy = grid_size.x, grid_size.y
    budget = l1_cb_budget(device, [t for t in (a, b, *_out_list(out), row) if t is not None])
    grid, blocking = choose_split(geom, gx, gy, budget)
    if BANK_LOCAL_SWIGLU_XCHG and geom.swiglu and xchg_applies(geom, grid, blocking):
        xchg = xchg_plan(replace(geom, xchg=True), gx, gy, budget)
        if xchg is not None:
            return (*xchg, (gx, gy))
    return geom, grid, blocking, (gx, gy)


def regime(geom: Geometry, grid: GridChoice, blk: Blocking):
    """The regime name of a plan (op_design.md, Regimes): R1a / R1b-bank / R1b / R1e / R1."""
    mode = operand_mode(geom, grid, blk)
    if mode == 1:
        return "R1a"
    if mode == 2:
        return "R1b-bank" if grid.placement == "bank" else "R1b"
    if r1_b_mcast(geom, grid, blk):
        return "R1e"
    return "R1"


def xchg_applies(geom: Geometry, grid: GridChoice, blk: Blocking):
    """BANK_LOCAL_SWIGLU_XCHG_SCOPE: "r1b" = the cells whose chosen split is an R1b walk (the flat 1-D N split the
    exchange replaces); "all" = every cell the bank split can express."""
    return BANK_LOCAL_SWIGLU_XCHG_SCOPE == "all" or operand_mode(geom, grid, blk) == 2


def xchg_plan(geom: Geometry, gx: int, gy: int, budget: int):
    """BANK_LOCAL_SWIGLU_XCHG: (geom, grid, blocking) of the one-column bank split of a swiglu cell, or None when it
    cannot be expressed: no bank candidate (bank_eligible: interleaved DRAM B of bank runs, one output; every class
    local: N % banks == 0), the walk misses R1b, or a core's columns span more than one N-block (the exchange
    pairs whole blocks)."""
    if not bank_eligible(geom) or geom.b_banks % 2 or geom.tensor_n_tiles % geom.b_banks:
        return None
    for grid in bank_candidates(geom, gx, gy):
        try:
            blk = choose_blocking(geom, grid, budget)
        except RuntimeError:
            continue
        if operand_mode(geom, grid, blk) == 2 and blk.block_n_tiles == grid.core_n_tiles:
            return geom, grid, blk
    return None


def xchg_partners(geom: Geometry, grid: GridChoice, gx: int):
    """{(x, y): (role, parts)} of the exchange: role 0 = gate core, 1 = up core; parts = (x, y, my_c0, peer_c0, cols):
    the partner core whose block columns [peer_c0, peer_c0 + cols) hold the same class units as this core's
    [my_c0, my_c0 + cols). Gate class 2s and up class 2s + 1 hold the same class units t (output column s + (U / 2) t),
    each cut into its own runs; idle cores (no columns) are role 2: no parts, no epilogue, no output."""
    layout = bank_layout(geom, gx, grid.grid_n // gx)
    gates = {}
    for xy, (u, t0, w) in layout.items():
        if w and u % 2 == 0:
            gates.setdefault(u, []).append((xy, t0, w))
    out = {xy: ((u % 2) if w else 2, []) for xy, (u, t0, w) in layout.items()}
    for xy, (u, t0, w) in layout.items():
        if not w or u % 2 == 0:
            continue
        for gxy, g0, gw in gates.get(u - 1, []):
            lo, hi = max(t0, g0), min(t0 + w, g0 + gw)
            if lo < hi:
                out[xy][1].append((gxy[0], gxy[1], lo - t0, lo - g0, hi - lo))
                out[gxy][1].append((xy[0], xy[1], lo - g0, lo - t0, hi - lo))
    return out


# ---------------------------------------------------------------------------
# Program descriptor
# ---------------------------------------------------------------------------


def _cb(index, dtype, page_size, num_pages, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def _reader_ct(geom, blk, a, b, epilogue_ct, row_t, mode, a_sends, b_sends):
    """Reader CT args [0, 21): CB ids, block knobs, page sizes, epilogue row, operand residency, operand source."""
    return [
        CB_ACT_TILES,
        CB_WEIGHT_TILES,
        blk.block_m_tiles,
        blk.block_n_tiles,
        blk.block_k_tiles,
        blk.num_k_blocks,
        blk.last_block_k_tiles,
        geom.a_tile_bytes,
        geom.b_tile_bytes,
        a.buffer_aligned_page_size(),
        b.buffer_aligned_page_size(),
        epilogue_ct,
        CB_BIAS_ROW,
        blk.sb_h,
        ttnn.tile_size(row_t.dtype),
        row_t.buffer_aligned_page_size(),
        int(blk.weight_resident),
        int(blk.act_resident),
        mode,
        a_sends,
        b_sends,
    ]


def _writer_ct(blk, out_block_n_tiles, geom, out, act_stream_a=None, act_mode=2):
    """`act_stream_a`: A, when this writer runs R1b's A stream (`act_mode` 2) or R1a's A row line (3, split lines);
    A's accessor follows the output's (the output stands in when there is no A role: never dereferenced)."""
    act_mode = act_mode if act_stream_a is not None else 0
    a_t = act_stream_a if act_stream_a is not None else out
    return [
        CB_OUTPUT_TILES,
        blk.block_m_tiles,
        out_block_n_tiles,
        blk.sb_h,
        geom.o_tile_bytes,
        out.buffer_aligned_page_size(),
        act_mode,  # 0 none, 2 R1b A stream, 3 R1a split A row line
        CB_ACT_TILES,
        blk.block_k_tiles,
        blk.num_k_blocks,
        geom.a_tile_bytes,
        blk.depth_act,  # cb_act_tiles depth in K-blocks
        blk.write_batch,  # row groups per writer wait / flush / pop
        blk.last_block_k_tiles,
        a_t.buffer_aligned_page_size(),
        int(blk.act_resident),
        max(1, min(ACT_STREAM_AHEAD, blk.depth_act)) if act_mode == 2 else 1,  # R1b injector stall-shadow
        *ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(a_t).get_compile_time_args(),
    ]


def _compute_ct(blk, epilogue_ct, out, gelu=False):
    return [
        CB_ACT_TILES,
        CB_WEIGHT_TILES,
        CB_OUTPUT_TILES,
        CB_PARTIALS,
        blk.block_m_tiles // blk.sb_h,  # in0_num_subblocks
        blk.block_n_tiles // blk.sb_w,  # in1_num_subblocks
        blk.sb_h,
        blk.sb_w,
        blk.block_k_tiles,
        blk.num_k_blocks,
        blk.last_block_k_tiles,
        blk.block_n_tiles,
        epilogue_ct,
        CB_BIAS_ROW,
        blk.block_m_tiles,
        EPILOGUE_BLOCK_TILES,
        0 if (SWIGLU_FAST_SILU and out.dtype != ttnn.float32) else 1,  # silu_fp32_precision
        int(blk.weight_resident),  # B fronted once, retained across the core's blocks, popped after them
        int(blk.act_resident),  # A fronted once per M-block, retained across its N-blocks
        int(gelu),  # exact GELU on the final pack (Refinement 1): matmul / bias Activation slot, raw-walk copy
    ]


def create_program_descriptor(a, b, out, compute_config, epilogue="none", row=None, gelu=False):
    """One program for chunk(epilogue(A @ B (+ bias))): `out` is the list of `chunks` output tensors, `row` the
    bias tensor (epilogue "bias", or swiglu with a bias) or None; `gelu` the exact GELU on the final pack (epilogue
    none / bias). Regime selection: plan() (R1 / R1a / R1b / R1b-bank / R1e)."""
    assert not (gelu and epilogue == "swiglu"), "fuse_swiglu takes no fused_activation"
    device = a.device()
    geom, grid, blk, (gx, gy) = plan(
        a,
        b,
        out,
        bool(compute_config.fp32_dest_acc_en),
        device,
        epilogue=epilogue,
        row=row,
        math_fidelity=compute_config.math_fidelity,
    )
    cores, core_ranges = _logical_cores(grid, gx)
    # The chunks share one memory config / dtype / shape, so chunk 0 stands in for every per-tensor property; the
    # writer (and the reader's tail share) route each output tile column to its chunk through the address table
    # appended to their runtime args (kernels/out_chunks.hpp).
    outs = _out_list(out)
    out = outs[0]
    out_row_tiles = geom.out_n_tiles // len(outs)  # tiles per tile row of ONE output tensor
    chunk_addrs = [o.buffer_address() for o in outs[1:]]
    out_block_n_tiles = geom.out_block_n(blk.block_n_tiles)  # swiglu (pair units) halves the output width
    # R1_B_MCAST (R1e): B's one delivery needs one slot (B is resident), plus the bias row's tail pages.
    b_mcast = r1_b_mcast(geom, grid, blk)
    row_tail = _cdiv(blk.block_n_tiles * geom.row_tile_bytes, geom.b_tile_bytes) if b_mcast and row is not None else 0

    # ---- CBs: every page count derives from the block / depth knobs ----
    cbs = [
        _cb(
            CB_ACT_TILES, a.dtype, geom.a_tile_bytes, blk.depth_act * blk.block_m_tiles * blk.block_k_tiles, core_ranges
        ),
        _cb(
            CB_WEIGHT_TILES,
            b.dtype,
            geom.b_tile_bytes,
            (1 if b_mcast else blk.depth_weight) * blk.block_k_tiles * blk.block_n_tiles + row_tail,
            core_ranges,
        ),
        _cb(
            CB_OUTPUT_TILES,
            out.dtype,
            geom.o_tile_bytes,
            blk.depth_out * blk.write_batch * blk.sb_h * out_block_n_tiles,
            core_ranges,
        ),
    ]
    if blk.use_partials:
        # Exactly one block (mechanism cap: in-place packer L1 accumulation).
        cbs.append(
            _cb(CB_PARTIALS, geom.p_dtype, geom.p_tile_bytes, blk.block_m_tiles * blk.block_n_tiles, core_ranges)
        )
    if row is not None:
        # One N-block row of the bias, refreshed once per block.
        cbs.append(_cb(CB_BIAS_ROW, row.dtype, geom.row_tile_bytes, blk.block_n_tiles, core_ranges))
    if geom.xchg:
        # The partner's accumulated block (exactly one block, written over the NoC, partials format) and the
        # compute -> writer "block packed" token (op_design.md, Inter-Tensix contracts).
        cbs.append(_cb(CB_XCHG, geom.p_dtype, geom.p_tile_bytes, blk.block_m_tiles * blk.block_n_tiles, core_ranges))
        cbs.append(_cb(CB_XCHG_TOKEN, ttnn.float32, XCHG_TOKEN_BYTES, 1, core_ranges))

    # Absent bias: B stands in for the accessor CT args (never dereferenced).
    row_t = row if row is not None else b

    # ---- Kernels ----
    mode = operand_mode(geom, grid, blk)
    operand_mcast = mode == 1  # R1a
    act_stream = mode == 2  # R1b
    split = r1a_split(geom, grid, blk)  # R1a split lines: A row lines on the writer, both lines rotating
    if split:
        # The line streams' staging buffers (one K-block each; raw scratch of the writer / the reader).
        cbs.append(_cb(CB_ACT_STAGE, a.dtype, geom.a_tile_bytes, blk.block_m_tiles * blk.block_k_tiles, core_ranges))
        cbs.append(_cb(CB_WEIGHT_STAGE, b.dtype, geom.b_tile_bytes, blk.block_k_tiles * blk.block_n_tiles, core_ranges))
    act_offset, weight_offset = injector_offsets(grid)
    # Folded R1a (FOLD_SPLIT): the lines as ttnn.Mcast objects (core -> (act object, weight object) indices).
    fold_lines = (
        fold_line_objects(grid, gx, act_offset, weight_offset) if operand_mcast and grid.placement in FOLDS else None
    )
    writer_ct = _writer_ct(
        blk,
        out_block_n_tiles,
        geom,
        out,
        act_stream_a=a if (act_stream or split) else None,
        act_mode=3 if split else 2,
    )
    # xchg: the reader streams one-column bank units (no gate / up permutation): its walk is the epilogue-none one,
    # plus the bias row of its own columns when there is one (each partner biases its own columns before the export).
    reader_epilogue_ct = (
        epilogue_code("bias" if row is not None else "none", row) if geom.xchg else epilogue_code(epilogue, row)
    )
    reader_tail_ct = [
        *ttnn.TensorAccessorArgs(a).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(b).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(row_t).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(out).get_compile_time_args(),  # tail write split: the output
    ]
    compute_ct = _compute_ct(blk, epilogue_code(epilogue, row), out, gelu)

    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    a_addr, b_addr, out_addr = a.buffer_address(), b.buffer_address(), out.buffer_address()
    row_addr = row.buffer_address() if row is not None else 0
    # B columns per output column; under the exchange a gate column 2s + U t (unit 1) is output column s + (U / 2) t.
    out_div = 2 if geom.swiglu else 1
    xchg = xchg_partners(geom, grid, gx) if geom.xchg else None
    virt = lambda x, y: (lambda v: (v.x, v.y))(device.worker_core_from_logical_core(ttnn.CoreCoord(x, y)))
    reader_roles = {}  # core -> (a_sends, b_sends)
    reader_args = {}  # core -> reader runtime args (placed per role group below)
    bank_cols = bank_core_columns(geom, grid, gx) if grid.placement == "bank" else None
    tail_pol = bank_tail_policy(geom, grid, bank_cols, out)  # TAIL_POLICY: per-core tail reader share
    for i, j, core in cores:
        row0 = i * grid.core_m_tiles
        rows_valid = min(grid.core_m_tiles, geom.tensor_m_tiles - row0)
        if bank_cols is not None:
            col0, cols_valid = bank_cols[(core.x, core.y)]  # bank-local: units S columns apart from col0
        else:
            col0 = j * grid.core_n_tiles
            cols_valid = min(grid.core_n_tiles, geom.tensor_n_tiles - col0)
        if operand_mcast or act_stream:
            # Every core of a line (R1b: of the split) walks the same nominal block sequence (CB pointers in lockstep,
            # one multicast per K-block); blocks in a ragged edge's padded tail run with 0 valid tiles.
            nb_m = _cdiv(grid.core_m_tiles, blk.block_m_tiles)
            nb_n = _cdiv(grid.core_n_tiles, blk.block_n_tiles)
            reader_roles[(core.x, core.y)] = (
                (int(j == (act_offset + i) % grid.grid_n), int(i == (weight_offset + j) % grid.grid_m))
                if operand_mcast and not split
                else (0, 0)
            )
            if fold_lines is not None:  # its own injectors; one reader kernel per (roles, act object, weight object)
                reader_roles[(core.x, core.y)] = fold_lines[2][(core.x, core.y)]
        else:
            nb_m = _cdiv(rows_valid, blk.block_m_tiles)
            nb_n = _cdiv(cols_valid, blk.block_n_tiles)
            reader_roles[(core.x, core.y)] = (0, 0)
        reader_args[(core.x, core.y)] = [
            a_addr,
            b_addr,
            row0,
            rows_valid,
            col0,
            cols_valid,
            nb_m,
            nb_n,
            geom.tensor_m_tiles,
            geom.tensor_k_tiles,
            geom.tensor_n_tiles,
            row_addr,
        ]
        # The writer walks output columns: swiglu halves col0 / cols_valid (pair units: both even, q_n >= 2).
        out_region = [row0, rows_valid, col0 // out_div, cols_valid // out_div, nb_m, nb_n]
        xchg_rt = []
        if xchg is not None:
            # A gate core writes its gate columns' outputs (gate column 2s + 2Ut <-> output s + Ut); an up core the
            # rows it keeps.
            role, parts = xchg[(core.x, core.y)]
            keep = (xchg_rows(blk), blk.block_m_tiles - xchg_rows(blk), 0)[role]  # output rows of each block
            out_region[3] = cols_valid if keep else 0
            expect = keep * cols_valid  # partner tiles per block (the kept rows of this core's columns)
            xchg_rt = [role, expect, len(parts)]
            for px, py, s0, d0, n in parts:
                xchg_rt += [*virt(px, py), s0, d0, n]
        # R1b / R1a split lines: the writer reads A.
        a_stream_rt = [a_addr, geom.tensor_k_tiles] if (act_stream or split) else []
        wrt = [out_addr, *out_region, geom.tensor_m_tiles, out_row_tiles, *a_stream_rt, *chunk_addrs]
        # Tail write split: the reader serves part of the last block's writes on NoC0.
        reader_args[(core.x, core.y)] += [out_addr, *out_region, geom.tensor_m_tiles, out_row_tiles, *chunk_addrs]
        if tail_pol is not None:  # GM_TAIL_POLICY: right after the chunk table on both RISCs
            wrt += list(tail_pol[(core.x, core.y)])
            reader_args[(core.x, core.y)] += list(tail_pol[(core.x, core.y)])
        if xchg is not None:
            wrt += xchg_rt
            reader_args[(core.x, core.y)] += xchg_rt[:1]
        writer_rt[core.x][core.y] = wrt
        # [blocks, N-blocks, the region's valid columns (CLIP_PADDED_COLUMNS), swiglu-exchange role]
        compute_rt[core.x][core.y] = [nb_m * nb_n, nb_n, cols_valid] + xchg_rt[:1]

    # One reader kernel per (a_sends, b_sends) role group: under R1a the line injectors are CT-specialized, so every
    # core hosts exactly one reader. Plain R1 is a single group (0, 0); under R1_B_MCAST one per B group (a rectangle
    # of the split's cores, each its own channel), keyed (0, 0, group).
    groups = {}
    if b_mcast:
        for gi, g in enumerate(rect_groups([core for _, _, core in cores])):
            groups[(0, 0, gi)] = [ttnn.CoreRange(c, c) for c in g]
    else:
        for (x, y), role in reader_roles.items():
            groups.setdefault(role, []).append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)))
    readers = []
    for (a_sends, b_sends, *_), ranges in sorted(groups.items()):
        group_cores = ttnn.CoreRangeSet(ranges)
        rt = ttnn.RuntimeArgs()
        for r in ranges:
            rt[r.start.x][r.start.y] = reader_args[(r.start.x, r.start.y)]
        readers.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g1_minimal_matmul_split_reader.cpp"),
                core_ranges=group_cores,
                compile_time_args=[
                    *_reader_ct(geom, blk, a, b, reader_epilogue_ct, row_t, mode, a_sends, b_sends),
                    *reader_tail_ct,
                ],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),  # NCRISC / NoC0
            )
        )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g1_minimal_matmul_split_writer.cpp"),
        core_ranges=core_ranges,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),  # BRISC / NoC1
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g1_minimal_matmul_split_compute.cpp"),
        core_ranges=core_ranges,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=compute_config,
    )
    descriptor = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=cbs)
    # The line-stream pacing knobs reach every reader / writer (the stream is instantiated, inactive, on every regime):
    # the host constants are their only source (the kernels #error without them).
    line_defs = [("GM_LINE_WINDOW", str(R1A_LINE_WINDOW)), ("GM_LINE_STARTUP", str(R1A_LINE_STARTUP_SHARE))]
    for k in (*readers, writer):
        k.defines = list(k.defines) + line_defs
    if split:
        _attach_split_lines(descriptor, readers, writer, grid, core_ranges, device)
        for k in readers:
            k.defines = list(k.defines) + [
                ("GM_R1A_SPLIT", "1"),
                ("GM_R1A_DEPTH", str(blk.depth_weight)),
                ("GM_LINE_STAGE_CB", str(CB_WEIGHT_STAGE)),
            ]
        writer.defines = list(writer.defines) + [("GM_LINE_STAGE_CB", str(CB_ACT_STAGE))]
    elif b_mcast:
        _attach_r1_b_mcast(descriptor, readers, device)
    elif fold_lines is not None:
        _attach_fold_channels(descriptor, readers, device, fold_lines)
    else:
        _attach_operand_channels(
            descriptor, readers, grid, core_ranges, device, operand_mcast, act_offset, weight_offset
        )
    if r1_a_inflight(geom, grid, blk):
        for k in readers:
            k.defines = list(k.defines) + [("GM_A_INFLIGHT", str(r1_a_inflight(geom, grid, blk)))]
            if R1_A_STAGGER:
                k.defines = list(k.defines) + [("GM_A_STAGGER", "1")]
    if act_stream:
        rounds = _cdiv(grid.core_m_tiles, blk.block_m_tiles) * _cdiv(grid.core_n_tiles, blk.block_n_tiles)
        # Rotating injectors on the bank-local split only (one rectangle, as the helper's rotating senders need):
        # on a small flat split of thin K-blocks the turn hand-over costs more than the parallel reads save.
        bank = grid.placement == "bank"
        injectors = act_stream_injectors(blk, rounds * blk.num_k_blocks) if bank else 1
        _attach_act_stream(descriptor, writer, core_ranges, device, injectors)
        b_ahead = act_stream_b_ahead(blk)
        if b_ahead > 1:
            for k in readers:
                k.defines = list(k.defines) + [("GM_B_AHEAD", str(b_ahead)), ("GM_B_DEPTH", str(blk.depth_weight))]
    elif not split:  # (split: the writer's `act` channel is the A row line, attached above)
        ttnn.attach_absent_mcast(writer, "act")  # the writer's A role (R1b stream / R1a A line) is absent
    # Perf 2: the dynamic NoC split of the last block (tail_dyn.hpp) wherever output rows are contiguous; the R1b
    # bank-local stride (bank placement, GM_OUT_STRIDE != 1) keeps the static split (inexpressible there).
    _attach_tail_split(
        descriptor, readers, writer, core_ranges, blk, out_block_n_tiles, geom, out, dyn=grid.placement != "bank"
    )
    if tail_pol is not None:
        for k in (*readers, writer):
            k.defines = list(k.defines) + [("GM_TAIL_POLICY", "1")]
    if len(outs) > 1:
        for k in (*readers, writer):
            k.defines = list(k.defines) + [("GM_OUT_CHUNKS", str(len(outs)))]
    # Perf 1: the bank-staggered row walk of out_chunks::write_row (rows covering every bank of the outputs' buffer).
    rot_min = _out_rot_banks(outs[0])
    if rot_min:
        for k in (*readers, writer):
            k.defines = list(k.defines) + [("GM_OUT_ROT_MIN", str(rot_min))]
    if grid.placement == "bank":
        unit, U, _ = bank_classes(geom)
        out_stride = U // 2 if geom.xchg else U  # xchg: output columns of a gate class are U / 2 apart
        for k in readers:
            k.defines = list(k.defines) + [
                ("GM_BANK_STRIDE", str(unit * U)),
                ("GM_BANK_RUNS", "1"),
                ("GM_OUT_STRIDE", str(out_stride)),
            ]
        writer.defines = list(writer.defines) + [("GM_OUT_STRIDE", str(out_stride))]
    if geom.xchg:
        _attach_xchg(descriptor, readers, writer, compute, core_ranges, blk, geom)
    raw_none = none_raw_walk(geom, grid, blk)
    # The injector prefetch walks the legacy deliveries (the reader asserts it): no ramp there.
    ramp_none = raw_none and NONE_RAW_WALK_RAMP and not r1a_prefetch(geom, grid, blk)
    _attach_k_head_ramp(readers, compute, blk, mode, epilogue, writer if split else None, none_raw=ramp_none)
    if raw_none:
        compute.defines = list(compute.defines) + [("GM_NONE_RAW_WALK", "1")]
        if CLIP_PADDED_COLUMNS:
            compute.defines = list(compute.defines) + [("GM_CLIP_COLS", "1")]
    if r1a_prefetch(geom, grid, blk):
        defs = [("GM_R1A_AHEAD", str(R1A_INJECTOR_AHEAD)), ("GM_R1A_DEPTH", str(min(blk.depth_act, blk.depth_weight)))]
        for k in readers:
            k.defines = list(k.defines) + defs
    for k in (*readers, writer, compute):
        k.defines = list(k.defines) + [
            ((d + ":1").split(":")[0], (d + ":1").split(":")[1]) for d in ABLATE_DEFINES.split("+") if d
        ]
    descriptor.kernels = [*readers, writer, compute]
    return descriptor


def xchg_rows(blk: Blocking):
    """The gate core's output rows of each block (GM_SWX_ROWS): half under BANK_LOCAL_SWIGLU_XCHG_SPLIT (even
    block_m), else all."""
    m = blk.block_m_tiles
    return m // 2 if BANK_LOCAL_SWIGLU_XCHG_SPLIT and m % 2 == 0 else m


def _attach_xchg(descriptor, readers, writer, compute, core_ranges, blk, geom):
    """BANK_LOCAL_SWIGLU_XCHG: two semaphores (READY: a partner's CB_XCHG is free; DATA: the partner tiles landed) and
    the GM_SWX defines (role = the last RT arg of the reader / compute, the writer's xchg
    table after its tail policy)."""
    sems = list(descriptor.semaphores)
    base = max([sm.id for sm in sems], default=-1) + 1
    for i in range(2):
        sems.append(ttnn.SemaphoreDescriptor(id=base + i, core_ranges=core_ranges, initial_value=0))
    descriptor.semaphores = sems
    defs = [
        ("GM_SWX", "1"),
        ("GM_SWX_CB", str(CB_XCHG)),
        ("GM_SWX_PARTIALS_CB", str(CB_PARTIALS)),
        ("GM_SWX_TOKEN_CB", str(CB_XCHG_TOKEN)),
        ("GM_SWX_TILE_BYTES", str(geom.p_tile_bytes)),
        ("GM_SWX_SEM_READY", str(base)),
        ("GM_SWX_SEM_DATA", str(base + 1)),
        ("GM_SWX_ROWS", str(xchg_rows(blk))),
    ]
    for k in (*readers, writer, compute):
        k.defines = list(k.defines) + defs


def bank_tail_policy(geom: Geometry, grid: GridChoice, bank_cols, out):
    """TAIL_POLICY: {(x, y): (reader tiles of every tail row,)} for a bank-local split whose cores each write ONE DRAM
    bank (no swiglu, output rows a whole number of bank rounds, DRAM interleaved output), on an arch with a known NoC
    torus; None otherwise (TAIL_NC_PCT everywhere).

    Hops in virtual NoC coordinates: a bank's NoC0 / NoC1 endpoint is the DRAM column just west of its optimal NoC0 /
    NoC1 worker, in that worker's row. NoC0 (the reader) runs east then south to the NoC0 endpoint, NoC1 (the writer)
    north then west to the NoC1 endpoint. All the core's tail tiles go on the NoC with fewer hops; ties keep the
    TAIL_NC_PCT split."""
    if not TAIL_POLICY or grid.placement != "bank" or geom.swiglu or bank_cols is None:
        return None
    mc = out.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return None
    banks = geom.b_banks
    # A core's output columns stay in one bank when every chunk's tile row is a whole number of bank rounds (an
    # output page is chunk-local: tile row r, column c of a chunk is page r * row_tiles + c).
    if not banks or (geom.out_n_tiles // geom.out_chunks) % banks:
        return None
    dev = out.device()
    torus = TAIL_POLICY_TORUS.get(str(dev.arch()).split(".")[-1])
    if torus is None:
        return None
    nx, ny = torus
    virt = lambda c: (lambda v: (v.x, v.y))(dev.worker_core_from_logical_core(c))
    w0 = [virt(c) for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(dev, ttnn.NOC.NOC_0)]
    w1 = [virt(c) for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(dev, ttnn.NOC.NOC_1)]
    if len(w0) != banks or len(w1) != banks:
        return None

    def hops1(c, wk):  # NoC1: -y, then -x to the DRAM column west of the worker
        return (c[1] - wk[1]) % ny + (c[0] - wk[0]) % nx + 0.5

    def hops0(c, wk):  # NoC0: +x to the DRAM column west of the worker, then +y
        return ((wk[0] - c[0]) % nx - 0.5) % nx + (wk[1] - c[1]) % ny

    pol = {}
    for (x, y), (col0, w) in bank_cols.items():
        if not w:
            pol[(x, y)] = (0,)
            continue
        c, u = virt(ttnn.CoreCoord(x, y)), col0 % banks
        h1, h0 = hops1(c, w1[u]), hops0(c, w0[u])
        pol[(x, y)] = (w if h0 < h1 else 0 if h1 < h0 else (w * TAIL_NC_PCT) // 100,)
    return pol


def _attach_tail_split(descriptor, readers, writer, core_ranges, blk, out_block_n_tiles, geom, out, dyn=False):
    """Tail write split: the core's LAST block is written by both data-movement RISCs (the reader on NoC0, the writer
    on NoC1); the writer stays the output CB's only consumer. dyn (Perf 2, tail_dyn.hpp): the writer hands
    TAIL_DYN_UNIT-tile units to whichever NoC is free, the reader through a TAIL_DYN_Q-entry queue of local words
    (2 per entry). Else the static cut: the reader writes TAIL_NC_PCT % of every row (a post / done handshake on
    three local semaphores)."""
    sems = list(descriptor.semaphores)
    base = max([sm.id for sm in sems], default=-1) + 1
    n_sems = 3 + (2 * TAIL_DYN_QUEUE if dyn else 0)  # mailbox (L1 address), post seq, done seq (+ the dyn queue)
    for i in range(n_sems):
        sems.append(ttnn.SemaphoreDescriptor(id=base + i, core_ranges=core_ranges, initial_value=0))
    descriptor.semaphores = sems
    common = [
        ("TAIL_SPLIT_MODE", "1"),
        ("TAIL_NC_PCT", str(TAIL_NC_PCT)),
        ("TAIL_SEM_MBOX", str(base)),
        ("TAIL_SEM_POST", str(base + 1)),
        ("TAIL_SEM_DONE", str(base + 2)),
    ]
    if dyn:
        common += [
            ("TAIL_SEM_Q0", str(base + 3)),
            ("TAIL_DYN_UNIT", str(TAIL_DYN_UNIT)),
            ("TAIL_DYN_Q", str(TAIL_DYN_QUEUE)),
        ]
    rd = common + [
        ("TAIL_OUT_BLOCK_N", str(out_block_n_tiles)),
        ("TAIL_WRITE_BATCH", str(blk.write_batch)),
        ("TAIL_O_TILE_BYTES", str(geom.o_tile_bytes)),
        ("TAIL_O_PAGE_BYTES", str(out.buffer_aligned_page_size())),
    ]
    for r in readers:
        r.defines = list(r.defines) + rd
    writer.defines = list(writer.defines) + common


def act_stream_b_ahead(blk: "Blocking"):
    """ACT_STREAM_B_AHEAD clamped to the B ring (an R1b K-walk reserves every in-flight K-block's slot)."""
    return max(1, min(ACT_STREAM_B_AHEAD, blk.depth_weight))


def act_stream_injectors(blk: "Blocking", rounds: int):
    """R1b injector count: ACT_STREAM_INJECTORS, below the act ring depth and at most the A rounds."""
    return max(1, min(ACT_STREAM_INJECTORS, blk.depth_act - 1, rounds))


def _attach_act_stream(descriptor, writer, core_ranges, device, injectors=1):
    """R1b: one channel over the whole split (one group: every core needs every A K-block) on the writer RISC's
    NoC: a fixed in-group injector (ACT_STREAM_INJECTOR in row-wise order), or `injectors` rotating senders evenly
    spaced in row-wise order. A flat split's core set (full rows + a partial row) is an irregular receiver set:
    one hardware multicast per rectangle."""
    config = ttnn.McastConfig(noc=ACT_STREAM_NOC, handshake=True)
    if injectors > 1:
        cores = ttnn.corerange_to_cores(core_ranges, None, True)
        picks = [cores[i * len(cores) // injectors] for i in range(injectors)]
        sender = ttnn.McastRotatingSenderConfig(
            sender_cores=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in picks]),
            sender_order=ttnn.McastCoreOrder.RowMajor,
        )
        writer.defines = list(writer.defines) + [("GM_ACT_INJECTORS", str(injectors))]
    else:
        sender = ttnn.McastFixedSenderConfig(sender_index=ACT_STREAM_INJECTOR)
    mc = ttnn.Mcast(device, config, core_ranges, core_ranges.num_cores(), sender, ttnn.McastCoreOrder.RowMajor)
    mc.attach(descriptor, "act", [writer], 0)  # the only channel of an R1b program (R1a's are absent)


def _attach_split_lines(descriptor, readers, writer, grid, core_ranges, device):
    """R1a split lines: `act` (A row lines: the cores sharing a row region) on the writer RISC's NoC, `weight` (B
    column lines) on the readers', both with rotating senders over the whole line (round r from its core r % length,
    in line order). The readers carry no `act` channel."""
    row_major, col_major = ttnn.McastCoreOrder.RowMajor, ttnn.McastCoreOrder.ColumnMajor
    act_order, weight_order = (row_major, col_major) if grid.placement == "rect" else (col_major, row_major)
    mc_act = ttnn.Mcast(
        device,
        ttnn.McastConfig(noc=R1A_SPLIT_ACT_NOC, handshake=True),
        core_ranges,
        grid.grid_n,
        ttnn.McastRotatingSenderConfig(),
        act_order,
    )
    mc_weight = ttnn.Mcast(
        device,
        ttnn.McastConfig(handshake=True),
        core_ranges,
        grid.grid_m,
        ttnn.McastRotatingSenderConfig(),
        weight_order,
    )
    mc_act.attach(descriptor, "act", [writer], 0)
    for reader in readers:
        ttnn.attach_absent_mcast(reader, "act")
    mc_weight.attach(descriptor, "weight", readers, mc_act.next_semaphore_id())


def _attach_r1_b_mcast(descriptor, readers, device):
    """R1_B_MCAST: one handshake-free weight channel per B group (its reader kernel's cores, a rectangle) from its
    R1_B_INJECTOR-th core; a single-core group reads its own B (channel absent). The act channel is absent."""
    sem = max([sm.id for sm in descriptor.semaphores], default=-1) + 1
    if R1_B_DISTRIBUTED:
        # K-row slices from several senders; a Counter data-ready signal counts the slices (handshake-free).
        sender = ttnn.McastRotatingSenderConfig()
        config = ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=False, data_ready=ttnn.McastDataReady.Counter)
    else:
        sender = ttnn.McastFixedSenderConfig(sender_index=R1_B_INJECTOR, placement=ttnn.McastSenderPlacement.Staggered)
        config = ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=False)
    for k in readers:
        ttnn.attach_absent_mcast(k, "act")
        size = k.core_ranges.num_cores()
        if size < 2:
            ttnn.attach_absent_mcast(k, "weight")
            continue
        mc = ttnn.Mcast(device, config, k.core_ranges, size, sender, ttnn.McastCoreOrder.RowMajor)
        mc.attach(descriptor, "weight", [k], sem)
        sem = mc.next_semaphore_id()
        k.defines = list(k.defines) + [("GM_R1_B_MCAST", "2" if R1_B_DISTRIBUTED else "1")]


def _attach_operand_channels(
    descriptor, readers, grid, core_ranges, device, operand_mcast, act_offset=0, weight_offset=0
):
    """R1a: two line channels on the split rectangle at disjoint semaphore ids -- `act` along the lines
    of cores sharing a row region (logical i), `weight` along those sharing a column region (logical
    j). Groups are enumerated in line order and a line's cores in logical order, so the `Staggered`
    fixed sender (offset + group index, wrapped) is exactly the injector `injector_offsets` picked.
    Under "rect" (x = j, y = i) act lines are physical rows; under "rect_t" (x = i, y = j) columns.
    Plain R1: both channels attach as absent."""
    if not operand_mcast:
        for reader in readers:
            ttnn.attach_absent_mcast(reader, "act")
            ttnn.attach_absent_mcast(reader, "weight")
        return
    row_major, col_major = ttnn.McastCoreOrder.RowMajor, ttnn.McastCoreOrder.ColumnMajor
    act_order, weight_order = (row_major, col_major) if grid.placement == "rect" else (col_major, row_major)
    config = ttnn.McastConfig(handshake=True)
    staggered = ttnn.McastSenderPlacement.Staggered
    act_sender = ttnn.McastFixedSenderConfig(sender_index=act_offset, placement=staggered)
    weight_sender = ttnn.McastFixedSenderConfig(sender_index=weight_offset, placement=staggered)
    mc_act = ttnn.Mcast(device, config, core_ranges, grid.grid_n, act_sender, act_order)
    mc_weight = ttnn.Mcast(device, config, core_ranges, grid.grid_m, weight_sender, weight_order)
    mc_act.attach(descriptor, "act", readers, 0)
    mc_weight.attach(descriptor, "weight", readers, mc_act.next_semaphore_id())


def rect_groups(core_list, max_rows=None):
    """A core list split into multicastable rectangles: runs of grid rows with the same contiguous column span, at
    most `max_rows` rows each (None: unbounded). Each group is its cores in row-major order."""
    by_row = {}
    for c in core_list:
        by_row.setdefault(c.y, []).append(c.x)
    spans = []  # (y, x0, x1) contiguous column runs per grid row
    for y in sorted(by_row):
        xs = sorted(by_row[y])
        x0 = xs[0]
        for i in range(1, len(xs) + 1):
            if i == len(xs) or xs[i] != xs[i - 1] + 1:
                spans.append((y, x0, xs[i - 1]))
                if i < len(xs):
                    x0 = xs[i]
    groups = []  # [y0, y1, x0, x1]
    cap = max_rows or len(by_row)
    for y, x0, x1 in spans:
        g = next((g for g in groups if g[1] == y - 1 and g[2] == x0 and g[3] == x1 and g[1] - g[0] + 1 < cap), None)
        if g is None:
            groups.append([y, y, x0, x1])
        else:
            g[1] = y
    return [[ttnn.CoreCoord(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)] for y0, y1, x0, x1 in groups]


def _line_object(groups):
    """The ttnn.Mcast receiver order under which `groups` (equal-size core lists) are exactly the consecutive
    receiver groups of their union -> (order, group indices in group order), or None."""
    size = len(groups[0])
    if any(len(g) != size for g in groups):
        return None
    cores = [c for g in groups for c in g]
    index = {frozenset(g): n for n, g in enumerate(groups)}
    for order, key in (
        (ttnn.McastCoreOrder.RowMajor, lambda c: (c[1], c[0])),
        (ttnn.McastCoreOrder.ColumnMajor, lambda c: (c[0], c[1])),
    ):
        seq = sorted(cores, key=key)
        chunks = [frozenset(seq[k : k + size]) for k in range(0, len(seq), size)]
        if all(c in index for c in chunks):
            return order, [index[c] for c in chunks]
    return None


def _line_objects(groups):
    """Greedy partition of a channel's lines into as few ttnn.Mcast objects as the helper's receiver order allows
    (each object's lines are its consecutive equal groups) -> [(order, [line index in group order])]."""
    objects = []  # [[line indices], (order, chunk order)]
    for n in range(len(groups)):
        for obj in objects:
            fit = _line_object([groups[m] for m in obj[0] + [n]])
            if fit is not None:
                obj[0].append(n)
                obj[1] = fit
                break
        else:
            objects.append([[n], _line_object([groups[n]])])
    return [(order, [lines[k] for k in chunk]) for lines, (order, chunk) in objects]


def fold_line_objects(grid: GridChoice, gx: int, act_offset: int, weight_offset: int):
    """FOLD_SPLIT: the R1a line channels of a folded split. A line = the cores of one M-band (act) or N-band (weight),
    its injector the same logical choice as a rectangle split (injector_offsets), except on the irregular lines under
    FOLD_EXTRA_CELL: "inject" moves their injector to the extra cell; "self_read" takes the extra cells out of the
    line (each its own self-only line, its own injector) and injects from a main-rectangle core. Lines the helper's receiver order can group share one ttnn.Mcast object (e.g. the main
    rectangle's columns). -> (act objects, weight objects, {(x, y): (a_sends, b_sends, act object, weight object)}),
    an object being (order, [line cores], [injector]) in group order."""
    gm, gn = grid.grid_m, grid.grid_n
    xy = lambda i, j: fold_core(grid.placement, gx, gm, gn, i, j)
    act = [[xy(i, j) for j in range(gn)] for i in range(gm)]
    act_inj = [xy(i, (act_offset + i) % gn) for i in range(gm)]
    weight = [[xy(i, j) for i in range(gm)] for j in range(gn)]
    weight_inj = [xy((weight_offset + j) % gm, j) for j in range(gn)]
    if FOLD_EXTRA_CELL == "inject":
        # the irregular channel's lines inject from their first extra cell (index gx on the long axis)
        if grid.placement == "fold_t":
            weight_inj[:] = [xy(gx, j) for j in range(gn)]
        else:
            act_inj[:] = [xy(i, gx) for i in range(gm)]
    if FOLD_EXTRA_CELL == "self_read":
        # The irregular channel: weight lines of fold_t (index i >= gx is extra), act lines of fold (j >= gx).
        lines, inj, off = (
            (weight, weight_inj, weight_offset) if grid.placement == "fold_t" else (act, act_inj, act_offset)
        )
        others = {c for c in (act_inj if lines is weight else weight_inj)}
        main = [line[:gx] for line in lines]
        extra = [[c] for line in lines for c in line[gx:]]
        # the main part's injector: staggered over the main rectangle, avoiding the other channel's injectors
        pick = []
        for n, line in enumerate(main):
            order = [line[(off + n + k) % gx] for k in range(gx)]
            pick.append(next((c for c in order if c not in others), order[0]))
        lines[:] = main + extra
        inj[:] = pick + [c[0] for c in extra]
    member = {}
    channels = []
    for slot, (lines, inj) in enumerate(((act, act_inj), (weight, weight_inj))):
        objs = []
        for k, (order, ids) in enumerate(_line_objects(lines)):
            objs.append((order, [lines[n] for n in ids], [inj[n] for n in ids]))
            for n in ids:
                for c in lines[n]:
                    member.setdefault(c, [0, 0, 0, 0])[2 + slot] = k
                member.setdefault(inj[n], [0, 0, 0, 0])[slot] = 1
        channels.append(objs)
    return channels[0], channels[1], {c: tuple(v) for c, v in member.items()}


def _attach_fold_channels(descriptor, readers, device, fold_lines):
    """FOLD_SPLIT: the `act` / `weight` line channels as one ttnn.Mcast per line object, each on the reader kernels
    of its cores (the reader groups are keyed by object). The objects of a channel are core-disjoint, so they share
    its semaphore ids (as the groups of one object do)."""
    first = 0
    for prefix, objs in (("act", fold_lines[0]), ("weight", fold_lines[1])):
        nxt = first
        for order, lines, injectors in objs:
            cores = {c for line in lines for c in line}
            mc = ttnn.Mcast(
                device,
                ttnn.McastConfig(handshake=True),
                ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in sorted(cores)]),
                len(lines[0]),
                ttnn.McastExplicitFixedSenderConfig([ttnn.CoreCoord(*c) for c in injectors]),
                order,
            )
            mine = [
                k for k in readers if (k.core_ranges.ranges()[0].start.x, k.core_ranges.ranges()[0].start.y) in cores
            ]
            mc.attach(descriptor, prefix, mine, first)
            nxt = mc.next_semaphore_id()
        first = nxt

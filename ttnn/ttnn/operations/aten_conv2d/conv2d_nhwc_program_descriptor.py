# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""conv2d_nhwc — ProgramDescriptor builder.

Implements op_design.md §Blocking Model on the host:
  * regime selection R1 (window cache) / R2 (direct gather), with the
    TT_CONV2D_NHWC_FORCE_REGIME=direct test hook read on every call;
  * the closed-form extent solve (occupancy / R10 n-split, coarsest fit
    against the l1_ledger.md total, spatial M-block shape);
  * the flat unit list (m_block, band, n_block) split across the grid.

Every block knob (block_h_out / block_w_out / block_n_tiles / block_k_tiles
and the buffer depths) is defined once here and handed to the kernels as a
named compile-time arg; every CB size and trip count derives from them.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import ttnn

from ttnn.operations._op_contract import SupportRefusal

from .conv2d_nhwc import window_dtype

KERNEL_DIR = Path(__file__).parent / "kernels"

# --- CB slots (semantic names) ---------------------------------------------
CB_WINDOW_CACHE = 0  # reader-private: m-block input footprint (R1)
CB_FILL_CONSTANTS = 1  # reader-private: zero row + bias ones-panel
CB_IM2COL_ROWS = 2  # reader -> compute: RM panels (32 pixels x chunk)
CB_IM2COL_TILES = 3  # compute -> compute: tilized A K-block
CB_WEIGHT_TILES = 4  # reader -> compute: W K-block x n-block
CB_MATMUL_PARTIALS = 5  # compute: spill/reload + final block (SubblockMajor)
CB_OUTPUT_ROWS = 6  # compute -> writer: untilized tile-rows
CB_WINDOW_STAGING = 7  # reader-private: bank-run DRAM staging for the window fill (R1, interleaved)
CB_INPUT_SHARD = 8  # zero-copy over this core's own activation shard (BLOCK / WIDTH sharded input)
CB_INPUT_TILES = 9  # reader -> compute: TILE-input band tiles of one window row x 32 columns (R12)
CB_SPLIT_TOKEN = 12  # reader -> writer: first-fill split batch tokens (TILE-input window, per-step weight mcast)
CB_WL_TOKEN = 14  # writer -> reader on the multicast injector: one token per weight step its writer read
CB_INPUT_ROWS = 10  # compute -> reader: those tiles untilized (window format), placed into the window
# aten_conv2d NCHW entry (Refinement 1, ConvGeometry.nchw): conversion phases A (NCHW x -> NHWC scratch) and C (NHWC
# scratch output -> NCHW output) around the core (phase B), kernels/conv2d_nhwc_common.hpp.
CB_PHASE_SCRATCH = 11  # raw L1: the grid-barrier poll words of the reader (+0) and the writer (+32)
CB_PHASE_IN = 13  # reader -> compute: phase A a unit's 32 channel tiles, phase C its output rows' scratch tiles
CB_PHASE_OUT = 15  # compute -> writer: phase A NHWC scratch tiles, phase C NCHW output tiles
CB_PHASE_RM = 17  # compute (pack) -> compute (unpack): a unit's 32-tile-wide row-major block (Refinement 5)
CB_PHASE_G = 18  # compute (pack) -> compute (unpack): phase A channel x pixel tiles, tilize -> transpose
CB_PHASE_TOK_C = 19  # reader -> compute: the index of each conversion unit the reader took (Refinement 5)
CB_PHASE_TOK_W = 20  # reader -> writer: the same tokens
CB_WINDOW_STAGE = 16  # compute (pack) -> compute (unpack): progressive-fill stage tokens (UIW_PROGRESSIVE)
CB_PHASE_GO = 21  # writer -> reader (l1_alias): one token once the A -> B grid barrier passed (phase CBs dead)

# l1_alias (perf tournament T3): the NCHW phase CBs (live in phases A and C only, separated from phase B by the grid
# barriers) live inside cb_weight_tiles' allocation (written only in phase B) instead of their own: the host attaches
# them as extra indices of the weight CB descriptor (one allocation, address = the weight CB's), and every RISC that
# touches one re-points its CB interface at kernel start to [weight base + offset, + its HEAD size) (l1_alias.hpp), so
# each keeps its HEAD ring exactly. Members are taken greedily in this order while they fit the weight CB's bytes;
# the rest keep their own allocation. Hazard fence: the reader writes the weight CB (its own DRAM reads, multicast
# acks / receives, the resident broadcast) only after the writer's A -> B grid barrier (CB_PHASE_GO), i.e. after every
# core's phase A drained; phase C's first phase-CB write follows the B -> C barrier and the reader's last weight step.
PHASE_ALIAS = 1
ALIAS_IN_SOLVE = 1  # 1: the extent solve budgets the aliased layout (re-spends the freed L1); 0: HEAD plan, aliased
PHASE_ARENA_CBS = (CB_PHASE_IN, CB_PHASE_OUT, CB_PHASE_RM, CB_PHASE_G)
ALIAS_NONE = 0xFFFFFFFF


def _alias_phase(layout):
    """In place on an NCHW-entry layout: the phase CBs that fit cb_weight_tiles' bytes (greedy, PHASE_ARENA_CBS order)
    become (page, 0) entries — aliased, no bytes of their own — plus the 16 B go-token CB. Returns the layout."""
    w_page, w_pages = layout[CB_WEIGHT_TILES]
    arena, used, any_alias = w_page * w_pages, 0, False
    for cb in PHASE_ARENA_CBS:
        page, n = layout[cb]
        if n and used + page * n <= arena:
            layout[cb] = (page, 0)
            used += page * n
            any_alias = True
    if any_alias:
        layout[CB_PHASE_GO] = (16, 1)
    return layout


def _alias_offsets(layout):
    """{phase CB: byte offset inside cb_weight_tiles} of the aliased members (layout order = _alias_phase's)."""
    off, out = 0, {}
    for cb in PHASE_ARENA_CBS:
        page, n = layout[cb]
        if n == 0:
            out[cb] = off
            off += page * _ALIAS_RING_PAGES[cb]
    return out


NCHW_SEM_ID = 0  # grid-barrier counter (on the first core); the weight multicast's semaphores follow it
# Conversion unit dispensers (Refinement 5, on the grid-barrier core): phase A / phase C counters a reader atomically
# increments to take its next unit (the top ids: the weight multicast's semaphores start at NCHW_SEM_ID + 1).
NCHW_TAKE_A_SEM_ID = 14
NCHW_TAKE_C_SEM_ID = 15
# Shared window fill (Perf 1, kernels/conv2d_nhwc_writer.cpp fill_share): the writer's READY / DATA all-gather
# counters (every core; ids clear of the weight multicast's, which start at NCHW_SEM_ID + 1).
FILL_SHARE_READY_SEM_ID = 12
FILL_SHARE_DATA_SEM_ID = 13
WRITER_SHARE_RT_BASE = 9  # the writer's per-core RT args before the shared-fill group list (create_program_descriptor)
NUM_CIRCULAR_BUFFERS = 64  # length of ComputeConfigDescriptor.unpack_to_dest_mode (one entry per CB index)

# --- Block-schedule constants (op_design.md §Axes / §Buffer-depth knobs) -----
BLOCK_IMAGES = 1
BLOCK_BANDS = 1
IM2COL_ROWS_DEPTH = 2
WEIGHT_DEPTH = 2  # per-core weight reads; also the shallowest multicast depth
# R4 multicast: weight_depth is a solved knob over these depths (Plan.weight_depth). A third slot lets
# the injector's DRAM read + multicast of step s+1 run while compute works through steps s-1 and s
# instead of one step (measured conv-002 at bm=2: 740 -> 695 us; conv-006 at bm=5: 426 -> 407 us).
WEIGHT_MCAST_DEPTHS = (2, 3)
OUTPUT_ROWS_DEPTH = 2
# Perf 1: cb_output_rows is deepened to a whole unit's output (block_m_tiles x block_n_tiles) after the
# solve whenever that fits the budget, so compute never stalls on the writer's output writes. Measured
# on conv2d-009: unit-0 writes of the cores whose NoC1 path meets the other cores' fill-read traffic take
# 15-24 us instead of 10 us; with a 2-deep CB compute waited them out (the whole kernel tail), with a
# unit-deep CB they drain under the next unit's compute (126.9 -> 119.0 us, max/p50 1.15 -> 1.08).
WINDOW_CACHE_DEPTH = 1
# TILE input (R12) fill: the reader hands compute the window's input tile-blocks (in_ct_block tiles
# each) FILL_BATCH_TILES at a time (one barrier per batch instead of a reader <-> compute round trip
# per block; conv-009 8 / 16 / 32 / 64 tiles: 156 / 147 / 139 / 135 us with two-batch rings).
# cb_input_tiles holds a whole fill (capped at FILL_TILES_RING_MAX_BYTES) so all of a fill's reads are
# issued while compute still runs the previous unit; cb_input_rows holds FILL_RING_BATCHES batches.
FILL_BATCH_TILES = 16
SPLIT_TOKEN_PAGES = 32  # >= the reader's batches per split fill (<= ring / 2 / batch + 1, measured <= 8)
FILL_RING_BATCHES = 2
FILL_TILES_RING_MAX_BYTES = 256 * 1024
# n-grouped plans (WEIGHT_MCAST_N_GROUPS): cb_input_tiles cap (0 = one fill batch). Their window fill runs once per
# unit at one unit per core, while the K-block and the weight slots are what decide the step count: the L1 goes to
# those. Measured (trace, chip 2; FILL_TILES_RING_MAX_BYTES 80 / 160 KB for all plans): unet_up0_cat1920_3x3 2343 ->
# 1301 us (the freed L1 fits bm 3 / bn 8 / 5 groups: one unit per core), unet_l2_3x3 878 -> 843 (bk 3 -> 5); one and
# two ring blocks measured the same.
NGROUP_FILL_RING_MAX_BYTES = 0
# n-grouped plans (one unit per core: the first window fill is the whole fill and sits before the first K-block):
# untilize it progressively, each tap row's new window rows right before the first K-block reading that tap row
# (kernels: compute uiw_progressive), so only the rows tap row 0 needs precede the matmul. 0 = the whole fill first.
UIW_PROGRESSIVE = 1
# Lamp L1: accumulate K-blocks in L1 with the packer instead of software spill/reload (lossless:
# fp32 partials accumulate in fp32). The compute kernel disarms the packer's L1 acc before every
# non-matmul pack (the helper leaves it armed after a spill, which corrupted the next K-block's
# tilize when this was first tried). 0 = software spill/reload (UnpackToDestFp32 reload).
PACKER_L1_ACC = 1
# Design regime R4: one injector core reads each weight K-block from DRAM and multicasts it to the
# whole grid whenever every unit streams the same weight sequence (see _weight_mcast_applies).
# 0 = every core re-reads its weights from DRAM per unit (the R4 stepping stone).
WEIGHT_MCAST = 1
# Injector placement: True = every grid core takes turns (step s is injected by core s mod cores), so
# the per-step DRAM read is spread over the grid and the next step's read overlaps this step's
# multicast; False = one fixed injector reads every step.
WEIGHT_MCAST_ROTATE = False
# Fixed-injector multicast groups: the grid is split row-major into this many equal groups (each a
# band of whole grid rows), each with its own injector (the group's first core) reading the same
# K-block from DRAM. Every group runs its own lockstep. Measured on conv-002 (bm=2, depth 3): 1 group
# 685 us, 2 groups 685 us, 5 groups 950 us — one injector already pushes a whole K-block per step, so
# splitting the receiver set does not shorten a step. Kept as a live knob at 1.
WEIGHT_MCAST_GROUPS = 1
# Refinement 7: multicast also when there are fewer units than grid cores (small-M cells such as the
# Panoptic BLOCK 1x1 / 3x3 profile, where every core re-read the whole weight matrix from DRAM). The
# receiver set is then the cores that hold a unit (split_work_to_cores gives each one unit: at most
# two row-major rectangles). 0 = per-core weight reads below one unit per core.
WEIGHT_MCAST_PARTIAL_GRID = 1
MCAST_PARTIAL_MAX_STREAM_BYTES = 8 * 1024 * 1024
# A resident weight (read once per core) at most this large never takes the multicast: conv-012's
# 8.7 KB weight measured 20.3 us per-core vs 26.1 us multicast.
MCAST_MIN_RESIDENT_WEIGHT_BYTES = 64 * 1024
# Resident-weight broadcast: with resident weights (every core holds the same whole weight for the
# kernel) one injector reads it from DRAM and multicasts it once, instead of every core reading it.
# Measured (perf_experiments/weight_bcast_startup, bit-identical on all 47 LOOSE_CASES): conv2d-009
# 114.5 -> 109.5 us, -012 -23%, -032 -22%, -003 -10%, -027 -10%. One multicast round before the unit
# loop. Carve-out (measured regression): a single-tile resident weight — conv2d-011's 2 KB weight
# measured 8.2 -> 9.1 us (+11%): the multicast handshake costs more than one tile read per core.
WEIGHT_BCAST_RESIDENT = 1
# Injector prefetch (reader CT weight_prefetch): issue step s+1's DRAM read before multicasting step s.
WEIGHT_MCAST_PREFETCH = 0
# aten_conv2d Refinement 2: n-grouped weight multicast (a 2-D split: M within a group x N across groups). With more
# than one n-block the grid is cut into num_n_blocks bands of whole grid rows; every core of band g owns n-block g of
# its m-blocks (kernels: unit stride num_n_blocks), and band g's first core reads n-block g's weight K-blocks once
# per step and multicasts them along the band (its own lockstep). The weight then crosses DRAM once per unit-step
# round instead of once per (m-block, n-block) unit; each band re-reads the activation windows it needs (nnb x).
# The 32x32 large-K SDXL cells (C >= 1280, N = 40 tiles, M = 64 tiles) re-read 1.9 - 3.8 GB of weights per call
# without it. 0 = multicast only with one n-block (every core walks the same weight stream).
WEIGHT_MCAST_N_GROUPS = 1
# Injector placement inside an n-group: every core of the group takes turns (step s injected by group core s mod P),
# so a step's DRAM read runs on another core than the previous step's multicast. Measured (trace, chip 2):
# unet_up0_cat2560_3x3 2393 -> 2187 us, unet_l2_3x3 878 -> 878 (compute-bound there). 0 = the group's first core.
WEIGHT_MCAST_N_GROUPS_ROTATE = 1
# Rotating n-groups: group g starts its injector ring at phase g * stagger (kernels: weight_mcast_stagger), so the
# groups' concurrent injectors sit in different grid columns (unstaggered, every group's step-s injector is in one
# column and their DRAM weight responses share that column's NoC0 links). Measured (perf_experiments/weight_delivery,
# chip 2, medians of 3): unet_l2_3x3 587 -> 520 us, unet_l1_3x3 947 -> 907, unet_up1_cat960_3x3 1523 -> 1468,
# unet_up0_shortcut_1x1 378 -> 360, unet_up0_cat1920_3x3 791 -> 781, unet_up0_cat2560_3x3 flat. Offset 11 (same
# column, the band's other row) measured no gain: the column is the mechanism; offset 4 measured the same as 2 on
# unet_l2_3x3. 0 = no stagger.
WEIGHT_MCAST_N_GROUP_STAGGER = 2


def _ngroup_stagger(grid_x):
    """Ring-phase step between consecutive n-groups: WEIGHT_MCAST_N_GROUP_STAGGER, bumped to the next value coprime with
    grid_x so the first grid_x groups land in distinct columns (a group's ring is its cores in row-major order: phase
    i sits in column i % grid_x). 0 = no stagger."""
    k = WEIGHT_MCAST_N_GROUP_STAGGER
    while k and math.gcd(k, grid_x) != 1:
        k += 1
    return k


# Refinement 5: a whole-N multicast plan with block_m_tiles <= this also prices the n-grouped candidates (the lower
# modeled cost wins); 0 = grouped plans only where no whole-N multicast plan fits L1 (Refinement 2's gate). A one-row
# block multiplies each delivered weight tile once, so one injector's ~30 GB/s binds it (at HiFi2 a tile-row's matmul
# is shorter than the tile's delivery). Measured (trace, chip 2): unet_l1_3x3 1221 -> 939 us (bm 1 bn 20 -> bm 3 bn 4,
# 5 groups), unet_up1_cat960_3x3 1950 -> 1519-1695, unet_up0_shortcut_1x1 430 -> 385. Pricing every plan this way
# (the model alone) picked grouped plans that measured slower: unet_l0 798 -> 960, unet_down0_s2 445 -> 512,
# unet_shortcut_1x1 189 -> 245, vae_512_128 1048 -> 1130, vae_512_256 3544 -> 4351 (all bm >= 2).
NGROUP_MAX_WHOLE_N_BM = 1
WINDOW_STAGING_DEPTH = 2  # alternating halves: DRAM bank runs into one while the other drains
WINDOW_STAGING_TARGET_BYTES = 16 * 1024  # per half; sets window_staging_px (bank-run length)
WINDOW_STAGING_MAX_RUN = 8  # pages per bank run cap
# Refinement 6: bank-run pointwise gather + write (kernels/conv2d_nhwc_common.hpp bank_group). For a
# 1x1 / stride-1 / unpadded conv on DRAM-interleaved RM tensors, an m-block's matmul rows are ordered
# bank-major so the reader fetches each DRAM bank's pages of the block with ONE read (instead of one
# 512 B read per pixel) and the writer stores them with one write per bank group and tile-row.
# 0 = per-pixel gather / per-stick writes.
BANK_RUN_GATHER = 1
# Writer twin of the bank-run gather: tile-rows of cb_output_rows the writer stores per flush (one
# wait / flush / pop per batch, so up to batch x block_n tiles of output writes are in flight). The
# effective batch is the largest divisor of block_m_tiles <= this (a batch never straddles the CB end);
# cb_output_rows holds OUTPUT_ROWS_DEPTH batches. Pointwise direct geometries only; 1 = per tile-row.
# Bank-run read piece: each bank's run is issued in pieces of this many bytes, round-robin over the
# banks, so a core's in-flight reads cover every bank at once (reader-only conv-005: one read per bank
# 941 us, 8 KB pieces 866 us). >= the run length = one read per bank group.
BANK_RUN_PIECE_BYTES = 8 * 1024
OUTPUT_WRITE_BATCH = 4
# Resident weights: when every unit streams the identical weight K-block sequence (one band, one
# n-block, no multicast) and the weight CB depth is a multiple of num_k_blocks, each weight slot keeps
# its K-block across units, so the reader reads every block once per core instead of once per unit.
# 0 = re-read per unit.
WEIGHT_RESIDENT = 1
# Refinement 7 regime "tiles" (_tile_direct_applies): pointwise TILE-input convs read the input tiles
# straight into the matmul's A CB instead of untilize -> window -> gather -> tilize. 0 = window path.
TILE_DIRECT = 1
# NCHW entry conversion (Refinement 1; reorganized in compute since Refinement 5, kernels/conv2d_nhwc_compute.cpp
# nchw_phase_a / nchw_phase_c). A unit is a 32-channel cube of 16 * k image rows x 32 columns. Phase A: the reader
# lands the unit's 32 channel slices (one half-tile / tile read each) in one cb_phase_in page per channel; compute
# untilizes the 32-tile row into cb_phase_rm (row h = the channel x pixel block of image row h), tilizes each row
# into cb_phase_g and transposes it into cb_phase_out; the writer writes the NHWC scratch tiles. Phase C: the reader
# lands the unit's 16 * k output-row scratch tiles; compute transposes each into DEST and pack-untilizes it as one
# column block of cb_phase_rm (page o = output channel o's rows), then tilizes the output tiles; the writer writes them.
# Unit height knob: 32 rows (whole tiles: the most efficient DRAM transfers) when the phase has at least
# NCHW_WHOLE_TILE_MIN_UNITS_PER_CORE whole-tile units per core, else 16 (half tiles: twice the units). Measured
# (Refinement 1, chip 2, ATen probe, one run each): whole tiles vae_128_1024 10.1-10.3 ms vs 11.7, vae_conv_out
# 6.2-6.5 vs 7.3 (>= 9 units per core); half tiles unet_shortcut_1x1 251 us vs 278-299, unet_up0_shortcut_1x1 546
# vs 589-612 (0.7-1.5 units per core).
NCHW_WHOLE_TILE_MIN_UNITS_PER_CORE = 4
NCHW_IN_PAGES = 32  # cb_phase_in: one unit (a page per channel / output row of the unit)
NCHW_RING_TILES = 32  # cb_phase_out: one unit's output tiles
NCHW_RM_PAGES = 32  # cb_phase_rm: one unit's 32-tile-wide row-major block (32 rows)
NCHW_G_TILES = 8  # cb_phase_g: phase A tilizes / transposes this many image rows per batch
NCHW_OUT_GROUP = 32  # the writer pops cb_phase_out per this many tiles (32 = per unit; 8 measured flat)
NCHW_POLL_BYTES = 64  # cb_phase_scratch: the reader's and the writer's grid-barrier poll words
NCHW_TOKEN_PAGES = 8  # cb_phase_tok_c / cb_phase_tok_w: 16-byte unit-index pages
# l1_alias: each aliased phase CB's HEAD ring (pages), re-applied on device (l1_alias.hpp).
_ALIAS_RING_PAGES = {
    CB_PHASE_IN: NCHW_IN_PAGES,
    CB_PHASE_OUT: NCHW_RING_TILES,
    CB_PHASE_RM: NCHW_RM_PAGES,
    CB_PHASE_G: NCHW_G_TILES,
}
# Units are taken dynamically (NCHW_TAKE_*_SEM_ID): with static round-robin (equal unit counts) the per-core phase-A
# time spread 1.4-4x with the core's grid position (DRAM / NoC service), so the slowest core set the phase.


def _nchw_halves(n_units_whole, num_cores):
    """k of a phase: 2 (32-row whole-tile units) with enough of them per core, else 1 (16-row half-tile units)."""
    return 2 if n_units_whole >= NCHW_WHOLE_TILE_MIN_UNITS_PER_CORE * num_cores else 1


def _nchw_ks(g, num_cores):
    """(k_in, k_out): the phase-A / phase-C unit heights for the cores the conversion is dealt over."""
    k_in = _nchw_halves(g.N * _cdiv(g.H, 32) * _cdiv(g.W, 32) * _cdiv(g.C_in, 32), num_cores)
    return k_in, _nchw_halves(g.N * _cdiv(g.H_out, 32) * _cdiv(g.W_out, 32) * _cdiv(g.C_out, 32), num_cores)


# Share of the allocatable worker L1 the CB set may use (headroom for anything
# else resident in L1 alongside the program).
L1_BUDGET_FRACTION = 0.85

FORCE_REGIME_ENV = "TT_CONV2D_NHWC_FORCE_REGIME"
KB_ZONES_ENV = "TT_CONV2D_NHWC_KB_ZONES"  # perf: enable the per-K-block device-profiler zones
LOG_PLAN_ENV = "TT_CONV2D_NHWC_LOG_PLAN"  # debug: print the solved plan per call
# perf ablation: extra kernel defines "NAME=VAL NAME=VAL" on all three core kernels (e.g. SKIP_COMPUTE=1, the matmul
# helper's built-in switch). Output is wrong by design under any ablation define; unset = nothing added.
# Cumulative-peel ablation switches kept in the kernels for this (Perf 1; compiled out unless defined): ABL_NO_W_DRAM
# (the injector's weight DRAM reads), ABL_NO_W_MCAST_DATA (64 B multicast payload, handshake kept), ABL_NO_TILIZE (the
# A tilize from the window), ABL_NO_FILL_READS (the writer's window-fill DRAM reads); driver:
# tests/ttnn/unit_tests/operations/aten_conv2d/perf_experiments/test_ablation.py.
DEFINES_ENV = "TT_CONV2D_NHWC_DEFINES"
# aten_conv2d float32 precision mode (Refinement 4): "1" = exact float32, the K-block matmul on the SFPU (every element
# within 2^-20 T, the low bits kept: _sfpu_applies, kernels/conv2d_nhwc_sfpu_matmul.h). Unset (the default since the
# 2026-12-04 accuracy policy, op_requirements.md "Accuracy bar"): float32 takes the matrix unit with float32
# accumulation (TF32-grade operands: relative RMS ~1.5e-3 against the 0.01 bar, 25-35x faster than the SFPU path).
FP32_SFPU_ENV = "TT_CONV2D_FP32_SFPU"
# The environment knobs that change the built program (LOG_PLAN_ENV only prints): part of a cached plan's key.
# Refinement 7 (tests / measurement): take a fallback window mode even where the dense plan fits (NCHW entry, one band;
# see _solve_dilated_fallback): "sparse" (sparse window rows), "chunk" (sparse rows + the best channel chunk) or
# "chunk=N" (chunk N tiles). Unset: the fallbacks run only when nothing else fits L1.
WIN_FALLBACK_ENV = "TT_CONV2D_NHWC_WIN_FALLBACK"
PLAN_ENVS = (FORCE_REGIME_ENV, KB_ZONES_ENV, DEFINES_ENV, FP32_SFPU_ENV, WIN_FALLBACK_ENV)


def plan_env():
    """The values of PLAN_ENVS right now (aten_conv2d's host plan cache keys on them)."""
    get = os.environ.get
    return tuple(get(name) for name in PLAN_ENVS)


def _cdiv(a, b):
    return -(-a // b)


NO_SHARD = 0xFFFFFFFF  # reader RT-arg sentinel: this core holds no activation shard


@dataclass
class ShardMap:
    """Address map of a sharded (HEIGHT / BLOCK / WIDTH) activation, from input_tensor.shard_spec.

    The sharded RM buffer's page is one pixel's channel slice (shard_ch channels); pages are
    numbered pixel-major, page = pixel * num_slices + slice. `own` maps a logical core to the
    (pixel-row shard, channel slice) it holds, so the reader can take its own slice from the
    shard-backed CB instead of a NoC read through the accessor."""

    shard_px: int = 1
    shard_ch: int = 1
    num_slices: int = 1
    page_bytes: int = 0
    own: dict = None


def _shard_map(g, input_tensor):
    """For a TILE shard, shard_px / shard_ch / num_slices are in tiles (tile rows of the
    [N*H*W_tiles*32, C] view / channel tiles) and the page is one tile."""
    if not g.sharded:
        return ShardMap(own={})
    spec = input_tensor.memory_config().shard_spec
    shard_px, shard_ch = int(spec.shape[0]), int(spec.shape[1])
    if g.tiled:
        shard_px, shard_ch = shard_px // 32, shard_ch // 32
        num_slices = _cdiv(_cdiv(g.C_in, 32), shard_ch)
        num_rows = _cdiv(g.N * g.H * _cdiv(g.W, 32), shard_px)
    else:
        num_slices = _cdiv(g.C_in, shard_ch)
        num_rows = _cdiv(g.N * g.H * g.W, shard_px)
    own = {}
    ml = input_tensor.memory_config().memory_layout
    if ml == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        start = spec.grid.bounding_box().start
        for core in ttnn.corerange_to_cores(spec.grid, None, True):
            row, sl = core.y - start.y, core.x - start.x
            if row < num_rows and sl < num_slices:
                own[(core.x, core.y)] = (row, sl)
    elif ml == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        # HEIGHT_SHARDED (R7) = the one-column instance: one channel slice holding every channel,
        # pixel-row shards over the grid cores in row-major order.
        assert num_slices == 1
        for row, core in enumerate(ttnn.corerange_to_cores(spec.grid, None, True)):
            if row < num_rows:
                own[(core.x, core.y)] = (row, 0)
    else:  # WIDTH_SHARDED: one pixel-row shard, slices over the grid cores in row-major order
        assert num_rows == 1
        for sl, core in enumerate(ttnn.corerange_to_cores(spec.grid, None, True)):
            if sl < num_slices:
                own[(core.x, core.y)] = (0, sl)
    return ShardMap(
        shard_px=shard_px,
        shard_ch=shard_ch,
        num_slices=num_slices,
        page_bytes=input_tensor.buffer_aligned_page_size(),
        own=own,
    )


@dataclass
class Plan:
    regime: str  # "window" (R1) or "direct" (R2)
    block_h_out: int
    block_w_out: int
    block_m_tiles: int
    block_n_tiles: int
    k_block_taps: int
    k_block_chunk_tiles: int
    block_k_tiles: int
    cache_rows: int
    cache_cols: int
    l1_bytes: int
    weight_mcast: bool = False  # R4: weights read once + multicast (plan solved by the mcast cost model)
    weight_depth: int = WEIGHT_DEPTH  # cb_weight_tiles depth in K-blocks (solved for multicast plans)
    n_grouped: bool = False  # WEIGHT_MCAST_N_GROUPS: one multicast group (a band of grid rows) per n-block
    nchw_k: int = 2  # its Formats.nchw_k (the exact phase unit height for its core count; 2 = the bound)
    fill_ring_cap: Optional[int] = None  # its Formats.fill_ring_cap
    # Refinement 7 (aten_conv2d: dilated windows that do not fit L1). Only the fallback solves set them
    # (_solve_dilated_fallback); every plan that solved before keeps the defaults, i.e. its program is unchanged.
    win_sparse: bool = False  # its Formats.win_sparse: the window holds only the rows the taps read
    win_chunk: int = 0  # its Formats.win_chunk: channel-chunked window (K order (chunk, tap)), 0 = whole tap slot
    cost: float = 0.0  # the solve's modelled cost (compares the fallback's chunk candidates)


@dataclass(frozen=True)
class Formats:
    """Per-call tile byte sizes + layout facts every CB size depends on (one bundle so the extent
    solve and the CB allocation can never disagree)."""

    t_act: int  # window / panel / im2col tile (window format)
    t_w: int  # weight / bias tile
    t_p: int  # partials tile
    t_out: int  # output tile
    t_in: int  # TILE-input tile (input dtype); 0 for RM input
    in_tiled: bool
    out_tiled: bool
    fp32_dest: bool
    in_ct_block: int  # TILE input: channel tiles fetched / untilized per window row x 32 columns
    nchw: bool = False  # aten_conv2d's NCHW entry (ConvGeometry.nchw)
    # Per-plan L1 profile (n-grouped plans, Plan.nchw_k / Plan.fill_ring_cap): the NCHW phases' larger unit height
    # (sizes the phase scratch) and the cb_input_tiles cap (None = FILL_TILES_RING_MAX_BYTES).
    nchw_k: int = 2
    fill_ring_cap: Optional[int] = None
    # aten_conv2d float32 (Refinement 4): the K-block matmul runs on the SFPU (fp32_sfpu, kernels/
    # conv2d_nhwc_sfpu_matmul.h): A is read from the window by the MATH RISC (no tilize, no A block), the weights are
    # unpacked straight into DEST.
    sfpu: bool = False
    # Refinement 7 (aten_conv2d, dilated convs whose window does not fit L1; fallback solves only, see
    # _solve_dilated_fallback):
    # - win_sparse: sparse window rows. Tap row i of output row r reads window row r * s_h + i * win_d_h with
    #   win_d_h = min(d_h, (block_h_out - 1) * s_h + 1) (_win_d_h): the window holds the k_h runs of rows the taps read
    #   (rows h, h + d, h + 2d for a one-row block) instead of every row between them. Window row rho is image row
    #   ih_base + (rho // win_d_h) * d_h + rho % win_d_h (conv2d_nhwc_common.hpp win_row_off).
    # - win_chunk: channel-chunked window. A window slot holds win_chunk channel tiles (not the whole tap slot); the
    #   K order is (chunk, tap): K-block (chunk c, tap group t) is block c * num_tap_groups + t, and the window is
    #   refilled (the chunk's channel tiles) before each chunk. in_ct_block = win_chunk.
    win_sparse: bool = False
    win_chunk: int = 0


def _plan_formats(fm, plan):
    """The Formats every CB size of `plan` is computed with (its per-plan L1 profile applied)."""
    return replace(
        fm,
        nchw_k=plan.nchw_k,
        fill_ring_cap=plan.fill_ring_cap,
        win_sparse=plan.win_sparse,
        win_chunk=plan.win_chunk,
        in_ct_block=plan.win_chunk or fm.in_ct_block,
    )


def _win_d_h(g, bh, sparse):
    """Window-row distance between consecutive tap rows (Formats.win_sparse): d_h, or the rows one tap row of a
    block_h_out-row block reads ((bh - 1) * s_h + 1) when that is smaller."""
    return min(g.d_h, (bh - 1) * g.s_h + 1) if sparse else g.d_h


def _win_slot(g, fm):
    """Channels (elements) of one window slot: the whole tap slot, or the plan's channel chunk (Formats.win_chunk)."""
    return fm.win_chunk * 32 if fm.win_chunk else g.tap_stride


def _block_m(bh, bw, out_tiled):
    """M tiles of a (bh x bw) output block. TILE output uses the row-pitch map: every block row
    starts a fresh matmul tile-row so each matmul tile-row is one output tile-row."""
    return bh * _cdiv(bw, 32) if out_tiled else _cdiv(bh * bw, 32)


def _in_ct_block(g):
    """TILE input: input channel tiles covering one band (max over bands, a single fixed width)."""
    best = 1
    for b in range(g.num_bands):
        c_lo = b * g.band_cin
        vcin = min(g.band_cin, g.C_in - c_lo)
        best = max(best, (c_lo + vcin - 1) // 32 - c_lo // 32 + 1)
    return best


def _k_split(g, block_k, win_chunk=0):
    """block_k_tiles -> (k_block_taps, k_block_chunk_tiles). A channel-chunked window (win_chunk) fixes the chunk:
    a K-block is block_k / win_chunk taps of one chunk."""
    if win_chunk:
        return min(g.num_taps, max(1, block_k // win_chunk)), win_chunk
    if g.tap_tiles <= block_k:
        return min(g.num_taps, block_k // g.tap_tiles), g.tap_tiles
    return 1, block_k


def _cache_extent(g, bh, bw, sparse=False):
    rows = (bh - 1) * g.s_h + (g.kH - 1) * _win_d_h(g, bh, sparse) + 1
    cols = (bw - 1) * g.s_w + (g.kW - 1) * g.d_w + 1
    return rows, cols


def _spatial_shape(g, regime, block_m, sparse=False):
    """Step 3 of the extent selection: (block_h_out, block_w_out) for a target block_m."""
    px = 32 * block_m
    if regime == "tiles":  # whole input tile-rows: bw is a multiple of 32 (W_out % 32 == 0)
        bw = min(g.W_out, px)
        return max(1, min(g.H_out, px // bw)), bw
    if regime == "direct":
        bw = min(g.W_out, px)
        bh = max(1, min(g.H_out, px // bw))
        return bh, bw
    cands = []
    if g.W_out <= px:
        cands.append(g.W_out)
    c = 1
    while 32 * c < g.W_out and c <= block_m:
        cands.append(32 * c)
        c += 1
    if not cands:
        cands.append(min(g.W_out, 32))
    best = None
    for bw in cands:
        bh = max(1, min(g.H_out, px // bw))
        rows, cols = _cache_extent(g, bh, bw, sparse)
        npx = bh * bw
        key = (rows * cols / npx, -npx)
        if best is None or key < best[0]:
            best = (key, bh, bw)
    return best[1], best[2]


def _fill_batch(fm):
    """TILE-input fill: in_ct_block-tile blocks per reader / compute hand-off (FILL_BATCH_TILES)."""
    return max(1, FILL_BATCH_TILES // fm.in_ct_block)


def _fill_rows_ring(fm):
    return FILL_RING_BATCHES * _fill_batch(fm)


def _fill_tiles_ring(fm, cache_rows, cache_cols):
    """cb_input_tiles blocks: a whole fill (window rows x input tile-columns its columns can span),
    capped at fm.fill_ring_cap bytes (FILL_TILES_RING_MAX_BYTES unless the plan overrides it), never below one batch."""
    whole = cache_rows * (_cdiv(cache_cols - 1, 32) + 1)
    ring_cap = FILL_TILES_RING_MAX_BYTES if fm.fill_ring_cap is None else fm.fill_ring_cap
    cap = max(1, ring_cap // (fm.in_ct_block * fm.t_in))
    return max(_fill_batch(fm), min(whole, cap))


def _pointwise_direct(g, regime, fm):
    """Geometry half of the bank-run gate (_bank_run_applies): 1x1 / stride-1 / unpadded, one band,
    RM interleaved input gathered directly, RM output."""
    return (
        BANK_RUN_GATHER
        and regime == "direct"
        and not g.sharded
        and not g.tiled
        and not fm.out_tiled
        and (g.kH, g.kW, g.s_h, g.s_w) == (1, 1, 1, 1)
        and (g.pt, g.pb, g.pl, g.pr) == (0, 0, 0, 0)
        and g.num_bands == 1
    )


def _out_write_batch(g, regime, bm, fm):
    """Writer flush batch in tile-rows (OUTPUT_WRITE_BATCH): largest divisor of bm <= the knob."""
    if not _pointwise_direct(g, regime, fm):
        return 1
    return max(d for d in range(1, min(OUTPUT_WRITE_BATCH, bm) + 1) if bm % d == 0)


def _in_page_bytes(g):
    """Aligned DRAM page (one pixel stick) of the activation."""
    return _cdiv(g.C_in * g.e_act, g.gather_align) * g.gather_align


def _staging_px(g, num_banks):
    """window_staging_px: sticks per staging half = num_banks bank runs of equal length."""
    run = max(1, min(WINDOW_STAGING_MAX_RUN, WINDOW_STAGING_TARGET_BYTES // (_in_page_bytes(g) * num_banks)))
    return num_banks * run


# Perf 1 tilize_from_window: compute tilizes every A panel straight out of the R1 window (no reader
# gather, no cb_im2col_rows). Two whole-window pages when they fit the solved footprint, else one.
TFW_WINDOW_DEPTH = 2


def _tfw_applies(g, plan, out_tiled, chunks_per_tap):
    """Every A panel (32 matmul rows x one chunk of a tap slot) is 32 window slots at a uniform stride
    (s_w slots) that is a whole number of tiles wide: window regime, tile-multiple slots, and every
    M-tile inside one output row (TILE-output row pitch, or 32-aligned flat rows). The one carve-out
    (inexpressible, not measured): RM output whose 32-row M-tile spans two output rows — its panel rows
    are not at one uniform stride, so a single strided tilize cannot read them; those keep the gather."""
    rows_aligned = out_tiled or (plan.block_w_out % 32 == 0 and g.W_out % 32 == 0)
    return bool(plan.regime == "window" and g.tap_stride % 32 == 0 and rows_aligned)


# Perf 1 whole-K on tilize_from_window (measured conv2d-009 128.1 -> 115.2 us, conv2d-013 24.0 -> 21.9 us):
# every unit is one K-block (block_k = K_band_tiles: all taps x all channel tiles), so the matmul
# accumulates the whole K sum in DEST and packs only the final output — no fp32 partial spill / packer
# L1-acc round trips. With tfw there is no cb_im2col_rows, so the A block (bm x K tiles) is the only
# K-proportional buffer. Taken over the solved extents whenever the whole-K footprint fits the budget.
FULLK_ON_TFW = 1
BF8_TILE_BYTES = 1088


def _a_bf8(g, fm, in_dtype):
    """Tilize the A block to bfloat8_b. Lossless only for bfloat8_b TILE input on one band: an A tile row
    is one pixel x 32 channels of a 32-aligned channel tile (tap_stride % 32 == 0), so its two 16-value
    exponent groups are exactly the input tile's face-row groups (untilize to bf16 and back is exact;
    padding pixels are zero and cannot raise a shared exponent)."""
    return bool(fm.in_tiled and in_dtype == ttnn.bfloat8_b and g.num_bands == 1 and g.tap_stride % 32 == 0)


def _fullk_layout_adjust(layout, nkb, fm, a_bf8):
    """bf8 A block; a single whole-K block with TILE output never spills: partials keep one page (the
    helper's CB binding / pack-format placeholder only)."""
    if a_bf8:
        layout[CB_IM2COL_TILES] = (BF8_TILE_BYTES, layout[CB_IM2COL_TILES][1])
    if nkb == 1 and fm.out_tiled:
        layout[CB_MATMUL_PARTIALS] = (layout[CB_MATMUL_PARTIALS][0], 1)
    return layout


def _fullk_plan(g, plan, has_bias, fm, num_banks, budget, out_tiled, in_dtype, padding_mode):
    """The solved plan with block_k = K when tfw applies on fp32 DEST, the whole-K footprint fits and the
    tfw window keeps its depth; else plan."""
    if not FULLK_ON_TFW or not _tfw_applies(g, plan, out_tiled, 0) or plan.block_k_tiles >= g.K_band_tiles:
        return plan
    if plan.win_sparse or plan.win_chunk:
        return plan  # Refinement 7 fallback plans: nothing larger fits (a whole-K block needs every channel resident)
    if not fm.fp32_dest:
        # 16-bit DEST: the K-block split is a two-level sum (each block's DEST sum rounds separately,
        # then one packer add), so one whole-K DEST chain is less accurate: conv2d-026 rel-RMS
        # 0.0143 -> 0.0225 (in contract, 0.13) for a flat device time. fp32 DEST: same sum, no change.
        return plan
    taps, chunk = _k_split(g, g.K_band_tiles)
    nkb = _cdiv(g.num_taps, taps) * _cdiv(g.tap_tiles, chunk) + has_bias
    nnb = _cdiv(g.N_band_tiles, plan.block_n_tiles)
    depth = plan.weight_depth
    if not plan.weight_mcast and g.num_bands == 1 and nnb == 1 and WEIGHT_RESIDENT:
        # Resident: one slot per K-block. A single slot needs the reader's fill_before_weight order
        # (weight-first reserves unit u+1's slot before placing its fill, which compute untilizes
        # before unit u's matmul pops the slot: measured hang with nkb = depth = 1).
        depth = nkb
    elif not plan.weight_mcast:
        depth = WEIGHT_DEPTH
    bk = taps * chunk
    l1 = _l1_total(
        g, plan.regime, plan.block_h_out, plan.block_w_out, plan.block_n_tiles, bk, has_bias, fm, num_banks, depth
    )
    cand = replace(
        plan, k_block_taps=taps, k_block_chunk_tiles=chunk, block_k_tiles=bk, weight_depth=depth, l1_bytes=l1
    )
    # Keep the tfw window depth the solved plan gets (a second window lets fill N+1 land while compute
    # tilizes from fill N; conv2d-029 measured 1542 -> 1884 us when whole K cost it). The window CBs come
    # from _tfw_window_cbs, the descriptor's own function (untilize_into_window's larger page included).
    base_layout = _cb_layout(
        g,
        plan.regime,
        plan.block_h_out,
        plan.block_w_out,
        plan.block_n_tiles,
        plan.block_k_tiles,
        has_bias,
        fm,
        num_banks,
        plan.weight_depth,
    )
    win_depth = _tfw_window_cbs(g, plan, padding_mode, base_layout, budget).depth
    layout = _cb_layout(
        g, plan.regime, plan.block_h_out, plan.block_w_out, plan.block_n_tiles, bk, has_bias, fm, num_banks, depth
    )
    _tfw_window_cbs(g, plan, padding_mode, layout, budget, depth=win_depth)
    _fullk_layout_adjust(layout, nkb, fm, _a_bf8(g, fm, in_dtype))
    if sum(p * n for p, n in layout.values()) > budget:
        return plan
    return cand


# rowstream (Perf tournament 2): whole K accumulated in DEST per output subblock, every output tile packed
# once; resident whole-K weights (one slot, broadcast once); the unit's UNIQUE window panels tilized once
# into the A block (vertically overlapping taps share a panel), the matmul indexing into that panel set.
# Measured conv2d-008 154.0 -> ~124 us (bit-identical). Applies to fp32-DEST, one-band tfw cells that fit
# the budget (16-bit DEST stays K-blocked: Perf 1 measured the whole-K DEST chain less accurate there).
@dataclass(frozen=True)
class RsPlan:
    plan: Plan
    a_pages: int  # A pages per unit: the unique panel set (+ the bias ones panel)


def _rs_a_pages(g, plan, has_bias):
    bias = has_bias * g.tap_tiles
    nwl = _cdiv(plan.block_w_out, 32)
    return plan.cache_rows * nwl * g.kW * g.tap_tiles + bias


def _rs_layout_adjust(g, layout, rs, fm, a_bf8, has_bias):
    bn = rs.plan.block_n_tiles
    layout[CB_IM2COL_TILES] = (BF8_TILE_BYTES if a_bf8 else layout[CB_IM2COL_TILES][0], rs.a_pages)
    layout[CB_WEIGHT_TILES] = (layout[CB_WEIGHT_TILES][0], (g.K_band_tiles + has_bias) * bn)
    layout[CB_MATMUL_PARTIALS] = (layout[CB_MATMUL_PARTIALS][0], 1 if fm.out_tiled else bn)
    return layout


def _rowstream_carved_out(g, kblocked, has_bias, num_cores):
    """Measured-regression carve-outs of rowstream (the K-blocked plan `kblocked` is kept). Both were
    measured on the graduated code against the K-blocked path, one profiled run per cell, chip 0:
    (1) No panel is shared (block_h_out == 1, or no vertical tap overlap) AND one unit per core: no
        tilize is saved, and the one-shot resident-weight broadcast sits fully on the critical path where
        the K-blocked plan streams the weights under compute. 011 8.3 -> 10.9 us, 015 41.5 -> 43.8,
        018 84.2 -> 98.3, 044 9.7 -> 11.7. (With >= 2 units it wins: 045 57.2 -> 40.1, 010 30.4 -> 29.1.)
    (2) The K-blocked plan already keeps its weights resident (no per-step stream) on a >= 3-unit-per-core
        pipeline: no weight stream to remove, and the window-fill reads (NoC-contended on the slowest cores)
        bound the tail. 009 108.3 -> 115.5 / 123.0 (compute p50 83.7 -> 77.9 but writer_fill_reads max
        56.8 -> 73.1), 029 1460.9 -> 1539.6; 003 (same class) 804 -> 783, flat."""
    units = g.N * _cdiv(g.H_out, kblocked.block_h_out) * _cdiv(g.W_out, kblocked.block_w_out)
    shares_panels = kblocked.block_h_out > 1 and (g.kH - 1) * g.d_h >= g.s_h
    if not shares_panels and units <= num_cores:
        return True
    nnb = _cdiv(g.N_band_tiles, kblocked.block_n_tiles)
    nkb = _cdiv(g.num_taps, kblocked.k_block_taps) * _cdiv(g.tap_tiles, kblocked.k_block_chunk_tiles) + has_bias
    upc = _cdiv(units * g.num_bands * nnb, num_cores)
    return _weight_resident(g, nnb, nkb, kblocked.weight_depth, kblocked.weight_mcast) and upc >= 3


def _rowstream_plan(g, plan, kblocked, has_bias, fm, num_banks, budget, out_tiled, in_dtype, padding_mode, num_cores):
    """RsPlan when rowstream applies and fits the budget, else None (the K-blocked plan is kept). Never on the SFPU
    path (its compute is the FPU matmul over a tilized panel set)."""
    if fm.sfpu or not _tfw_applies(g, plan, out_tiled, 0) or not fm.fp32_dest or g.num_bands != 1:
        return None
    if plan.win_sparse or plan.win_chunk:
        return None  # Refinement 7 fallback plans: its panel set indexes dense window rows of whole tap slots
    if _rowstream_carved_out(g, kblocked, has_bias, num_cores):
        return None
    K, bn = g.K_band_tiles, g.N_band_tiles
    cand = replace(
        plan,
        block_n_tiles=bn,
        block_m_tiles=_block_m(plan.block_h_out, plan.block_w_out, out_tiled),
        k_block_taps=g.num_taps,
        k_block_chunk_tiles=g.tap_tiles,
        block_k_tiles=K,
        weight_mcast=False,
        weight_depth=1,
        n_grouped=False,
        nchw_k=2,
        fill_ring_cap=None,
    )
    layout = _cb_layout(g, cand.regime, cand.block_h_out, cand.block_w_out, bn, K, has_bias, fm, num_banks, 1)
    cand = replace(cand, l1_bytes=sum(p * n for p, n in layout.values()))
    rs = RsPlan(cand, _rs_a_pages(g, cand, has_bias))
    _rs_layout_adjust(g, layout, rs, fm, _a_bf8(g, fm, in_dtype), has_bias)
    _tfw_window_cbs(g, cand, padding_mode, layout, budget)
    if sum(p * n for p, n in layout.values()) > budget:
        if os.environ.get(LOG_PLAN_ENV):
            print(f"conv2d_nhwc rowstream: inexpressible (L1 {sum(p * n for p, n in layout.values())} > {budget})")
        return None
    return rs


# untilize_into_window: with TILE input the compute kernel's untilize packs each input tile-block (one
# 32-pixel tile-row x the whole tap slot) straight into the window page, so the reader runs no placement
# copies, cb_input_rows is a 1-page compute -> reader token and the compute <-> reader ping-pong is gone.
# An untilized tile-row is 32 consecutive slots starting at window column 32*wt - iw_base, which is not
# aligned to the window: the first / last tile-columns of a row are partial and their other rows land up to
# 31 slots left / right of the row. Window rows therefore sit at pitch cache_cols + 31 with the row
# origin 31 slots into the page: those spills only ever hit the inter-row gap, never a real slot
# (L1: window page grows from rows*cols to rows*(cols+31)+31 slots, cb_input_rows shrinks to one page;
# measured conv2d-043 124.7 -> 94.8 us, conv2d-009 115.4 -> 108.9 us, footprint 640 -> 703 KB, same plan).
UIW_ORIGIN = 31


def _uiw_mapped_cols_in_window(g, plan, reflect):
    """reflect / replicate: every out-of-image window column's mapped pixel lies among the same window's
    in-image columns, on every w-block (the reader copies it slot-to-slot after compute's untilize, and
    the fill's tile range — hence every packed tile's spill — is the zeros-mode one)."""
    for w_blk in range(_cdiv(g.W_out, plan.block_w_out)):
        w0 = w_blk * plan.block_w_out
        valid_w = min(g.W_out - w0, plan.block_w_out)
        iw_base = w0 * g.s_w - g.pl
        need_cols = (valid_w - 1) * g.s_w + (g.kW - 1) * g.d_w + 1
        lo, hi = max(0, iw_base), min(g.W, iw_base + need_cols)  # in-image columns [lo, hi)
        if lo >= hi:
            return False
        for iw in range(iw_base, iw_base + need_cols):
            if 0 <= iw < g.W:
                continue
            m = (-iw if iw < 0 else 2 * (g.W - 1) - iw) if reflect else (0 if iw < 0 else g.W - 1)
            if not (lo <= m < hi):
                return False
    return True


def _uiw_applies(g, plan, padding_mode):
    """Untilized tile-row == 32 whole window slots (one channel band covering the tap slot) and the
    window is tilized in place by compute (tfw). zeros, reflect and replicate (mapped columns inside the
    window, _uiw_mapped_cols_in_window); circular maps a window edge to the far image edge, whose tile
    would pack outside the window row (inexpressible: kept on the HEAD path)."""
    in_ct_block = plan.win_chunk or _in_ct_block(g)  # a channel-chunked window: the fill reads the chunk's tiles
    if not (g.tiled and g.num_bands == 1 and in_ct_block * 32 == (plan.win_chunk * 32 or g.tap_stride)):
        return False
    if padding_mode == "zeros":
        return True
    if padding_mode not in ("reflect", "replicate"):
        return False
    return _uiw_mapped_cols_in_window(g, plan, padding_mode == "reflect")


def _nchw_spill(g, bw):
    """NCHW entry: window slots an untilized channel x pixel tile writes outside its window row, (left, right), max
    over the w-blocks. Tile column wt lands at window column 32 * wt - iw_base and covers 32 slots; only the first /
    last tile column of a row can stick out (e.g. 0 / 0 for a 32-wide image with padding 1, 31 / 31 for interior
    32-wide blocks of a wide image)."""
    left = right = 0
    for w_blk in range(_cdiv(g.W_out, bw)):
        w0 = w_blk * bw
        valid_w = min(g.W_out - w0, bw)
        iw_base = w0 * g.s_w - g.pl
        need = (valid_w - 1) * g.s_w + (g.kW - 1) * g.d_w + 1
        c_a, c_b = max(0, -iw_base), min(need, max(0, g.W - iw_base))
        if c_a >= c_b:
            continue
        wt_lo, wt_hi = (iw_base + c_a) // 32, (iw_base + c_b - 1) // 32
        left = max(left, iw_base - 32 * wt_lo)
        right = max(right, 32 * (wt_hi + 1) - iw_base - need)
    return left, right


def _nchw_window_geom(g, bw, cache_cols):
    """(pitch, origin) of an untilize_into_window window on the NCHW entry: rows at cache_cols + max spill slots, row
    0 after the left spill (the core's default is a 31-slot margin both sides; this is exact for the plan)."""
    left, right = _nchw_spill(g, bw)
    return cache_cols + max(left, right), left


def _nchw_bias_bytes(g, has_bias):
    """cb_fill_constants tail on the NCHW entry with a bias: the caller bias tiles' row 0 (128 B per tile: face 0 and
    face 1 at the DRAM-read congruence) and the core's bias row per (band, N-tile), built once per call."""
    return has_bias * (_cdiv(g.C_out, 32) * 128 + g.num_bands * g.N_band_tiles * 32 * g.e_act)


@dataclass(frozen=True)
class TfwWindow:
    depth: int
    uiw: bool
    pitch: int  # window row pitch, slots
    origin: int  # window row origin, slots


def _tfw_window_cbs(g, plan, padding_mode, layout, budget, depth=None):
    """tilize_from_window's CBs, in place on a _cb_layout: cb_im2col_rows out, whole-window pages in
    (untilize_into_window: rows at pitch cache_cols + 31 from slot 31, cb_input_rows a one-page token).
    Two pages when they fit the budget (depth=None), else one; or the given depth. Shared by the
    descriptor and _fullk_plan, so both budget the same window."""
    layout.pop(CB_IM2COL_ROWS, None)
    uiw = _uiw_applies(g, plan, padding_mode)
    pitch, origin = (plan.cache_cols + UIW_ORIGIN, UIW_ORIGIN) if uiw else (plan.cache_cols, 0)
    if g.nchw and uiw:
        pitch, origin = _nchw_window_geom(g, plan.block_w_out, plan.cache_cols)
    window_bytes = (plan.cache_rows * pitch + origin) * (plan.win_chunk * 32 or g.tap_stride) * g.e_act
    if uiw:
        layout[CB_INPUT_ROWS] = (layout[CB_INPUT_ROWS][0], 1)  # compute (pack) -> reader token per fill
    rest = sum(p * n for k, (p, n) in layout.items() if k != CB_WINDOW_CACHE)
    if depth is None:
        depth = TFW_WINDOW_DEPTH if rest + TFW_WINDOW_DEPTH * window_bytes <= budget else 1
    layout[CB_WINDOW_CACHE] = (window_bytes, depth)
    return TfwWindow(depth, uiw, pitch, origin)


def _cb_layout(g, regime, bh, bw, block_n, block_k, has_bias, fm, num_banks, weight_depth=WEIGHT_DEPTH):
    """Single source of truth for every CB's (page_size, num_pages), keyed by CB index.

    Both the extent solve (via `_l1_total`, the l1_ledger.md closed-form total) and the
    program descriptor's CB allocation read this one function, so a knob change (block
    extent, buffer depth, staging size) lands in exactly one place.
    """
    t_act, t_w, t_p, t_out = fm.t_act, fm.t_w, fm.t_p, fm.t_out
    taps, chunk = _k_split(g, block_k, fm.win_chunk)
    bk = taps * chunk
    bm = _block_m(bh, bw, fm.out_tiled)
    slot = _win_slot(g, fm) * g.e_act  # one window slot (= the zero row)
    # RM output: reblock_and_untilize pushes one tile-row (block_n tiles) at a time. TILE output: the
    # TileRowMajor matmul pushes one subblock row group (out_subblock_h tile-rows) at a time.
    out_group = _subblock(bm, block_n, fm.fp32_dest)[0] if fm.out_tiled else _out_write_batch(g, regime, bm, fm)
    if g.nchw:
        # NCHW entry: the core's TILE-input window path on the NHWC scratch (always the window regime with
        # tilize_from_window), in its final form so the solve budgets exactly what the program allocates (no im2col
        # row ring; the window at its pitch, untilize_into_window's one-page token), plus the bias row tail and the
        # conversion phases' CBs.
        rows, cols = _cache_extent(g, bh, bw, fm.win_sparse)
        uiw = g.num_bands == 1 and fm.in_ct_block * 32 == _win_slot(g, fm)
        pitch, origin = _nchw_window_geom(g, bw, cols) if uiw else (cols, 0)
        layout = {
            CB_FILL_CONSTANTS: (slot + has_bias * chunk * t_act + _nchw_bias_bytes(g, has_bias), 1),
            # SFPU path: nothing is tilized (A is read from the window); one page keeps the CB the compute kernel's
            # hardware startup names.
            CB_IM2COL_TILES: (t_act, 1 if fm.sfpu else bm * bk),
            CB_WEIGHT_TILES: (t_w, weight_depth * bk * block_n),
            CB_MATMUL_PARTIALS: (t_p, bm * block_n),
            CB_OUTPUT_ROWS: (t_out, OUTPUT_ROWS_DEPTH * out_group * block_n),
            CB_WINDOW_CACHE: ((rows * pitch + origin) * slot, WINDOW_CACHE_DEPTH),
            CB_INPUT_TILES: (fm.t_in, _fill_tiles_ring(fm, rows, cols) * fm.in_ct_block),
            CB_INPUT_ROWS: (t_act, 1 if uiw else _fill_rows_ring(fm) * fm.in_ct_block),
            CB_PHASE_SCRATCH: (NCHW_POLL_BYTES, 1),
            CB_PHASE_IN: (fm.t_in, NCHW_IN_PAGES),
            CB_PHASE_OUT: (fm.t_in, NCHW_RING_TILES),
            CB_PHASE_RM: (fm.t_in, NCHW_RM_PAGES),
            CB_PHASE_G: (fm.t_in, NCHW_G_TILES),
            CB_PHASE_TOK_C: (16, NCHW_TOKEN_PAGES),
            CB_PHASE_TOK_W: (16, NCHW_TOKEN_PAGES),
        }
        if PHASE_ALIAS and ALIAS_IN_SOLVE:
            _alias_phase(layout)
        return layout
    if regime == "tiles":
        # Tile-direct: the reader delivers the A tiles (input format) double-buffered per K-block.
        return {
            CB_FILL_CONSTANTS: (slot, 1),
            CB_IM2COL_TILES: (fm.t_in, IM2COL_ROWS_DEPTH * bm * bk),
            CB_WEIGHT_TILES: (t_w, weight_depth * bk * block_n),
            CB_MATMUL_PARTIALS: (t_p, bm * block_n),
            CB_OUTPUT_ROWS: (t_out, OUTPUT_ROWS_DEPTH * out_group * block_n),
        }
    layout = {
        CB_FILL_CONSTANTS: (slot + has_bias * chunk * t_act, 1),  # zero row + bias ones-panel
        CB_IM2COL_ROWS: (t_act, IM2COL_ROWS_DEPTH * bm * bk),
        CB_IM2COL_TILES: (t_act, bm * bk),
        CB_WEIGHT_TILES: (t_w, weight_depth * bk * block_n),
        CB_MATMUL_PARTIALS: (t_p, bm * block_n),
        CB_OUTPUT_ROWS: (t_out, OUTPUT_ROWS_DEPTH * out_group * block_n),
    }
    if regime == "window":
        rows, cols = _cache_extent(g, bh, bw, fm.win_sparse)
        layout[CB_WINDOW_CACHE] = (slot, WINDOW_CACHE_DEPTH * rows * cols)
        if fm.in_tiled:
            layout[CB_INPUT_TILES] = (fm.t_in, _fill_tiles_ring(fm, rows, cols) * fm.in_ct_block)
            layout[CB_INPUT_ROWS] = (t_act, _fill_rows_ring(fm) * fm.in_ct_block)
            if (fm.win_sparse or fm.win_chunk) and g.tap_stride % 32 == 0:
                # Refinement 7 fallback plans on the NHWC entry: the layout _tfw_window_cbs gives the program (no
                # cb_im2col_rows; untilize_into_window: a window of rows x (cols + UIW_ORIGIN) + UIW_ORIGIN slots and
                # a one-page cb_input_rows), so that the solve's L1 check is the program's (other plans keep theirs)
                uiw = g.num_bands == 1 and fm.in_ct_block * 32 == _win_slot(g, fm)
                pitch, origin = (cols + UIW_ORIGIN, UIW_ORIGIN) if uiw else (cols, 0)
                layout.pop(CB_IM2COL_ROWS, None)
                layout[CB_WINDOW_CACHE] = ((rows * pitch + origin) * slot, 1)
                if uiw:
                    layout[CB_INPUT_ROWS] = (t_act, 1)
        elif not g.sharded:  # sharded: slots are filled straight from the L1 shards, no DRAM staging
            layout[CB_WINDOW_STAGING] = (_in_page_bytes(g), WINDOW_STAGING_DEPTH * _staging_px(g, num_banks))
    return layout


def _l1_total(g, regime, bh, bw, block_n, block_k, has_bias, fm, num_banks, weight_depth=WEIGHT_DEPTH):
    """The l1_ledger.md closed-form per-core footprint (sum over `_cb_layout`)."""
    layout = _cb_layout(g, regime, bh, bw, block_n, block_k, has_bias, fm, num_banks, weight_depth)
    return sum(page * pages for page, pages in layout.values())


# --- Extent-solve cost model (relative units: one LoFi 32x32x32 tile-matmul) ------
# The design's step-2 shrink order (k, then n, then m) collapses block_n to 1 on wide-N
# shapes, which multiplies the A re-gather + re-tilize by N_band_tiles and forces 1-wide
# subblocks (measured 5x off the roofline). The solve instead searches the same three knobs
# (block_m, block_n, block_k) over every L1-feasible combination and keeps the one with the
# smallest modelled per-core time: compute (matmul + tilize + spill/reload + untilize) vs the
# chip-wide DRAM time of the per-m-block weight re-read (the term a larger block_m amortizes).
TILIZE_COST = 2.0  # per A tile tilized
SPILL_COST = 1.0  # per partial tile packed+reloaded (x FP32_SPILL_FACTOR for fp32 partials)
FP32_SPILL_FACTOR = 2.0  # fp32 partials: 2x bytes (4.0 was measured: no plan change, no device-ns change)
UNTILIZE_COST = 1.0  # per output tile
DRAM_BYTES_PER_UNIT = 4096.0  # chip-wide DRAM bytes moved per cost unit
# Mcast-aware solve only (R4): with the weight re-read gone, block_m no longer pays for itself through
# the weight term, so this model also prices what a small block costs — the activation DRAM traffic
# (window halo per fill / direct re-gather per unit) and a fixed per-unit pipeline fill + drain, and
# the per-K-block lockstep round of the multicast.
UNIT_OVERHEAD_COST = 200.0  # per unit (window/gather fill + untilize/write drain not overlapped)
MCAST_STEP_COST = 50.0  # per weight step (semaphore round + slowest-core skew)
# Refinement 5 (lockstep model). One injector pushes each K-block to the whole grid, so a weight step
# takes at least its delivery time: MCAST_STEP_LATENCY + K-block bytes / MCAST_BYTES_PER_UNIT. Fitted
# on conv-002 (bm=2, depth 3) with the matmul stubbed: 256 / 128 / 64 KB steps took 11.6 / 7.4 / 4.8 us
# (DRAM read + multicast + handshake: ~3.2 us + ~30 GB/s). A step costs max(its compute, its delivery). With only two weight slots the delivery of
# step s+1 overlaps one compute step, adding MCAST_SHALLOW_STALL per step (measured ~1 us/step).
# All cores finish their last unit together (lockstep), so that unit's output write is a drain that
# nothing overlaps: OUT_TAIL_BYTES_PER_UNIT (conv-002 bm=5: 17.6 MB in ~73 us, writer-stub ablation).
MCAST_STEP_LATENCY = 160.0
MCAST_BYTES_PER_UNIT = 280.0
MCAST_SHALLOW_STALL = 100.0
# n-grouped plans (rotating injectors, WEIGHT_MCAST_N_GROUPS_ROTATE): no shallow-slot stall term. Measured (trace,
# chip 2) with it off for them: unet_up0_cat1920_3x3 1302 -> 1216 us (bk 2 depth 3 -> bk 4 depth 2), unet_l2_3x3
# 845 -> 832 (bk 5 depth 3 -> bk 10 depth 2), unet_up0_cat2560_3x3 2185 -> 2200 (depth 3 -> 2, noise).
NGROUP_MCAST_SHALLOW_STALL = 0.0
OUT_TAIL_BYTES_PER_UNIT = 2048.0
# Refinement 7: a channel-chunked window (Formats.win_chunk) refills the window once per chunk (a reader zero pass +
# token round trip + untilize init; the same DRAM bytes as one whole-slot fill), priced per extra fill per unit.
# Calibrated to 0: forced chunks measured (device us, chip 0) pdl_aspp_d6 c1 461 / c2 297 / c4 269 / c8 299 / c16 301 /
# c32 310 and pdl_aspp_d12 458 / 302 / 295 / 321 / 333 / 302 -- 16 fills per unit (c4) are the fastest, so the extra
# fills cost nothing measurable; at 50 the solve picked c32 / c8 (312 / 321 us), at 0 c4 for both (and d18).
CHUNK_FILL_COST = 0.0


def _candidates_m(m_cap):
    out, v = [], 1
    while v <= m_cap:
        out.append(v)
        v = v + 1 if v < 16 else int(v * 1.15) + 1
    if m_cap not in out:
        out.append(m_cap)
    return out


def _candidates_k(g, win_chunk=0):
    if win_chunk:  # channel-chunked window: a K-block is 1..num_taps taps of one chunk
        return [t * win_chunk for t in range(1, g.num_taps + 1)]
    ks = {g.K_band_tiles}
    ks.update(t * g.tap_tiles for t in range(1, g.num_taps + 1))
    c = g.tap_tiles
    while c > 1:
        c = -(-c // 2)
        ks.add(c)
    return sorted(k for k in ks if 1 <= k <= g.K_band_tiles)


def _weight_mcast_applies(g, num_units, num_n_blocks, num_cores, stream_bytes):
    """R4 weight multicast: every unit must stream the identical weight K-block sequence (one band,
    one n-block). With every grid core holding a unit the receiver set is the whole grid (cores with
    fewer units run receive-only padding steps); with fewer units than cores (WEIGHT_MCAST_PARTIAL_GRID)
    it is the cores holding one unit each — at least two of them, and only while one injector's whole
    weight stream (`stream_bytes` = units per core x K-blocks x block bytes) stays small enough that
    the injector is not the bound (conv-021: 24.8 MB to 16 cores measured 1304 us vs 1112 us)."""
    if not (WEIGHT_MCAST and g.num_bands == 1 and num_n_blocks == 1):
        return False
    if num_units >= num_cores:
        return True
    return bool(WEIGHT_MCAST_PARTIAL_GRID) and num_units >= 2 and stream_bytes <= MCAST_PARTIAL_MAX_STREAM_BYTES


def _n_group_rows(g, num_n_blocks, num_cores, grid_x):
    """WEIGHT_MCAST_N_GROUPS: grid rows per n-group (a band of whole rows: one multicast rectangle per group), or 0
    when the n-grouped multicast does not apply (one n-block, several bands, a sharded input whose unit order is the
    shard order, or fewer grid rows than n-blocks)."""
    if not (WEIGHT_MCAST and WEIGHT_MCAST_N_GROUPS and grid_x) or num_n_blocks < 2 or g.num_bands != 1 or g.sharded:
        return 0
    return (num_cores // grid_x) // num_n_blocks


def _n_group_split(m_groups, group_cores):
    """Units (m-blocks) per core of one n-group, split_work_to_cores style: the first cores take one more."""
    return [m_groups // group_cores + (1 if i < m_groups % group_cores else 0) for i in range(group_cores)]


def _weight_resident(g, num_n_blocks, num_k_blocks, weight_depth, weight_mcast=False):
    """WEIGHT_RESIDENT gate: one identical weight K-block sequence per unit whose blocks map to fixed
    slots of the per-core weight CB."""
    return bool(
        WEIGHT_RESIDENT
        and not weight_mcast
        and g.num_bands == 1
        and num_n_blocks == 1
        and weight_depth % num_k_blocks == 0
    )


def _act_bytes(g, regime, bh, bw, bm, m_blocks, units, t_in=0, sparse=False):
    """Activation bytes the gather pulls: one window fill per (m_block, band) (R1, reused across the
    m-block's n-block units), or the full K-wide gather of every unit's pixels (R2). A channel-chunked window
    reads the same bytes (one chunk per fill)."""
    if regime == "window":
        rows, cols = _cache_extent(g, bh, bw, sparse)
        return m_blocks * g.num_bands * rows * cols * g.band_cin * g.e_act
    if regime == "tiles":
        # Input tiles of every unit (re-read per n-block); an L1-sharded input moves no DRAM bytes.
        return 0 if g.sharded else units * bm * g.K_band_tiles * t_in
    return units * bm * 32 * g.num_taps * g.band_cin * g.e_act


def _plan_nkb(g, plan, has_bias):
    return _cdiv(g.num_taps, plan.k_block_taps) * _cdiv(g.tap_tiles, plan.k_block_chunk_tiles) + has_bias


def _with_resident_weights(g, plan, has_bias, fm, num_banks, budget):
    """Refinement 7: the same plan with resident weights (weight_depth = num_k_blocks) when it streams
    one identical K-block sequence per unit and the whole sequence fits the L1 budget — each core
    then reads every weight K-block once instead of once per unit (conv-009: 26 MB of per-unit
    re-reads of a 78 KB weight). Block extents are unchanged, so it can only remove DRAM reads."""
    nkb = _plan_nkb(g, plan, has_bias)
    nnb = _cdiv(g.N_band_tiles, plan.block_n_tiles)
    if (
        not WEIGHT_RESIDENT
        or plan.weight_mcast
        or g.num_bands != 1
        or nnb != 1
        or _weight_resident(g, nnb, nkb, plan.weight_depth)
    ):
        return plan
    depth = nkb  # > WEIGHT_DEPTH here (depth 2 already covers nkb in {1, 2})
    l1 = _l1_total(
        g,
        plan.regime,
        plan.block_h_out,
        plan.block_w_out,
        plan.block_n_tiles,
        plan.block_k_tiles,
        has_bias,
        fm,
        num_banks,
        depth,
    )
    if l1 > budget:
        return plan
    return replace(plan, weight_depth=depth, l1_bytes=l1)


def _weight_dominated(g, plan, has_bias, fm, num_cores):
    """R4 gate: the per-unit weight re-read of `plan` moves more DRAM bytes than the activation it
    gathers plus the output it writes — only then does removing it outweigh the multicast lockstep.
    Resident weights are read once per core, not once per unit."""
    m_blocks = g.N * _cdiv(g.H_out, plan.block_h_out) * _cdiv(g.W_out, plan.block_w_out)
    units = m_blocks * g.num_bands * _cdiv(g.N_band_tiles, plan.block_n_tiles)
    nkb = _plan_nkb(g, plan, has_bias)
    if _weight_resident(g, _cdiv(g.N_band_tiles, plan.block_n_tiles), nkb, plan.weight_depth):
        if _pointwise_direct(g, plan.regime, fm):
            return False  # nothing is re-read per unit (solve-side pricing is scoped to pointwise plans)
        if nkb * plan.block_k_tiles * plan.block_n_tiles * fm.t_w <= MCAST_MIN_RESIDENT_WEIGHT_BYTES:
            return False  # one small read per core: the multicast lockstep would cost more (conv-012)
        units = min(units, num_cores)
    w_bytes = units * nkb * plan.block_k_tiles * plan.block_n_tiles * fm.t_w
    act = _act_bytes(
        g, plan.regime, plan.block_h_out, plan.block_w_out, plan.block_m_tiles, m_blocks, units, fm.t_in, fm.win_sparse
    )
    out_bytes = g.N * g.H_out * g.W_out * g.num_bands * g.band_cout * fm.t_out // 1024
    return w_bytes > act + out_bytes


def _solve(
    g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, mcast=False, k_cands=None, grid_x=None
):
    """op_design.md §Extent selection: coarsest L1-feasible (block_m, block_n, block_k) by cost.

    mcast=False: the per-core weight re-read model (every plan). mcast=True: only plans the R4 weight
    multicast applies to, priced with the multicast's own terms (see UNIT_OVERHEAD_COST)."""
    fp32_dest = fm.fp32_dest
    m_tiles_total = g.N * _cdiv(g.H_out * g.W_out, 32)
    m_cap = max(1, _cdiv(m_tiles_total * g.num_bands, num_cores))  # one unit per core at most
    base_m = set(_candidates_m(m_cap))
    # n-grouped candidates (mcast solve): one unit per core of the smallest group (one grid row) at most.
    grouped_m = set(_candidates_m(_cdiv(m_tiles_total, grid_x))) if (mcast and grid_x) else set()
    k_real = g.K_band_tiles + has_bias
    bn_cands = sorted({_cdiv(g.N_band_tiles, d) for d in range(1, g.N_band_tiles + 1)})
    shapes = {bm: _spatial_shape(g, regime, bm, fm.win_sparse) for bm in sorted(base_m | grouped_m)}
    # Channel-chunked window (fm.win_chunk): nwc window fills per unit, and every unit refills (the window ends a unit
    # holding the last chunk), so consecutive n-blocks of one m-block re-read their window.
    nwc = _cdiv(g.tap_tiles, fm.win_chunk) if fm.win_chunk else 1

    def search(shapes):
        best = None
        for bm_target, (bh, bw) in shapes.items():
            bm = _block_m(bh, bw, fm.out_tiled)
            m_blocks = g.N * _cdiv(g.H_out, bh) * _cdiv(g.W_out, bw)
            for bn in bn_cands:
                nnb = _cdiv(g.N_band_tiles, bn)
                units = m_blocks * g.num_bands * nnb
                upc = _cdiv(units, num_cores)
                # n-grouped multicast (mcast solve only): nnb bands of group_cores cores, each walking its m-blocks.
                group_rows = _n_group_rows(g, nnb, num_cores, grid_x) if mcast else 0
                group_cores = group_rows * (grid_x or 0)
                fm_c = fm
                if group_rows:
                    upc = _cdiv(m_blocks, group_cores)
                    # Its L1 profile: the phase scratch at the exact unit height for its cores, the small fill ring.
                    k_nchw = max(_nchw_ks(g, nnb * group_cores)) if g.nchw else 2
                    fm_c = replace(fm, nchw_k=k_nchw, fill_ring_cap=NGROUP_FILL_RING_MAX_BYTES)
                elif bm_target not in base_m:
                    continue  # beyond the one-unit-per-core cap: only an n-group's smaller core set justifies it
                sb_h, sb_w = _subblock(bm, bn, fp32_dest)
                for bk in k_cands or _candidates_k(g, fm.win_chunk):
                    for depth in WEIGHT_MCAST_DEPTHS if mcast else (WEIGHT_DEPTH,):
                        l1 = _l1_total(g, regime, bh, bw, bn, bk, has_bias, fm_c, num_banks, depth)
                        if l1 > budget:
                            continue
                        taps, chunk = _k_split(g, bk, fm.win_chunk)
                        bk_eff = taps * chunk
                        nkb = _cdiv(g.num_taps, taps) * _cdiv(g.tap_tiles, chunk) + has_bias
                        if fm.sfpu:
                            mm = bm * _sfpu_n_cost(bn) * k_real * fidelity_phases
                        else:
                            mm = bm * bn * k_real * fidelity_phases * (1.0 + 1.0 / (sb_h * sb_w))
                        tz = 0.0 if regime == "tiles" else nkb * bm * bk_eff * TILIZE_COST
                        spill = (nkb - 1) * bm * bn * SPILL_COST * (FP32_SPILL_FACTOR if fp32_dest else 1.0)
                        unt = bm * bn * UNTILIZE_COST + (nwc - 1) * CHUNK_FILL_COST
                        if mcast:
                            if not group_rows and not _weight_mcast_applies(
                                g, units, nnb, num_cores, upc * nkb * bk_eff * bn * fm.t_w
                            ):
                                continue
                            groups = nnb if group_rows else 1  # injectors, each streaming its own n-block
                            # Lockstep: every weight step costs max(compute, delivery) (see MCAST_BYTES_PER_UNIT).
                            step_compute = (mm + tz + spill) / nkb + MCAST_STEP_COST
                            shallow = NGROUP_MCAST_SHALLOW_STALL if group_rows else MCAST_SHALLOW_STALL
                            step_compute += shallow if depth <= WEIGHT_DEPTH else 0.0
                            step_delivery = MCAST_STEP_LATENCY + bk_eff * bn * fm.t_w / MCAST_BYTES_PER_UNIT
                            compute = upc * (nkb * max(step_compute, step_delivery) + unt + UNIT_OVERHEAD_COST)
                            # Every n-group fills its own windows (the activation crosses DRAM once per group).
                            act = _act_bytes(g, regime, bh, bw, bm, m_blocks, units, fm.t_in, fm.win_sparse)
                            act *= groups if group_rows else (nnb if fm.win_chunk else 1)
                            w_dram = groups * upc * nkb * bk_eff * bn * fm.t_w  # once per unit-step round per group
                            dram = (act + w_dram) / DRAM_BYTES_PER_UNIT
                            busy = groups * group_cores if group_rows else num_cores
                            tail = busy * bm * bn * fm.t_out / OUT_TAIL_BYTES_PER_UNIT
                        else:
                            compute = upc * (mm + tz + spill + unt)
                            w_blocks = units * nkb
                            if _pointwise_direct(g, regime, fm) and _weight_resident(g, nnb, nkb, WEIGHT_DEPTH):
                                # Each slot is read once per core; with the per-unit weight re-read gone,
                                # price what a small block costs instead (fill + drain per unit).
                                w_blocks = min(w_blocks, num_cores * WEIGHT_DEPTH)
                                compute += upc * UNIT_OVERHEAD_COST
                            dram = w_blocks * bk_eff * bn * fm.t_w / DRAM_BYTES_PER_UNIT
                            tail = 0.0
                        cost = max(compute, dram) + 0.25 * min(compute, dram) + tail
                        key = (cost, -bm * bn * bk_eff, depth)
                        if best is None or key < best[0]:
                            best = (key, bh, bw, bn, bk_eff, depth, bool(group_rows), fm_c)
        return best

    best = search(shapes)
    if best is None and regime == "window" and (1, min(g.W_out, 32)) not in shapes.values():
        # Fallback, only when no candidate fits: one output row of at most 32 pixels, the smallest window
        # ((kH - 1) * d_h + 1 rows). The candidates above start at 32 pixels, i.e. 32 // W_out rows of a narrow image
        # (aten_conv2d float32 (1, 1280, 16, 16) 3x3: a 4-row window of 1280 float32 channels overflows L1; the 3-row
        # one fits). Plans that solve above are unchanged.
        best = search({1: (1, min(g.W_out, 32))})
    if best is None:
        return None
    key, bh, bw, block_n, block_k, depth, n_grouped, fm_c = best
    taps, chunk = _k_split(g, block_k, fm.win_chunk)
    rows, cols = _cache_extent(g, bh, bw, fm.win_sparse)
    return Plan(
        regime=regime,
        block_h_out=bh,
        block_w_out=bw,
        block_m_tiles=_block_m(bh, bw, fm.out_tiled),
        block_n_tiles=block_n,
        k_block_taps=taps,
        k_block_chunk_tiles=chunk,
        block_k_tiles=taps * chunk,
        cache_rows=rows,
        cache_cols=cols,
        l1_bytes=_l1_total(g, regime, bh, bw, block_n, block_k, has_bias, fm_c, num_banks, depth),
        weight_mcast=mcast,
        weight_depth=depth,
        n_grouped=n_grouped,
        nchw_k=fm_c.nchw_k,
        fill_ring_cap=fm_c.fill_ring_cap,
        win_sparse=fm.win_sparse,
        win_chunk=fm.win_chunk,
        cost=key[0],
    )


def _solve_with_mcast(g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, grid_x=None):
    """Per-core-read plan, replaced by the mcast-aware plan when its weight re-read dominates.

    Pointwise direct geometries first try whole-pixel K-blocks (block_k = tap_tiles), the shape the
    bank-run gather needs (one panel row per input page); other K-blocks only if none fits L1."""
    plan = None
    if _pointwise_direct(g, regime, fm):
        plan = _solve(g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, k_cands=[g.tap_tiles])
    if plan is None:
        plan = _solve(g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks)
    if plan is not None:
        plan = _with_resident_weights(g, plan, has_bias, fm, num_banks, budget)
    # SFPU path (float32): compute-bound by ~50x the matrix unit's time, so the multicast's DRAM saving buys nothing,
    # while its one-n-block constraint caps the units (f32_k2880: 32 units on 110 cores). Keep the per-core-read plan.
    if plan is not None and WEIGHT_MCAST and not fm.sfpu and _weight_dominated(g, plan, has_bias, fm, num_cores):
        mplan = _solve(g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, mcast=True)
        if grid_x and mplan is not None and mplan.block_m_tiles <= NGROUP_MAX_WHOLE_N_BM:
            # A one-tile-row whole-N plan reuses each multicast weight tile for one matmul tile-row only: the single
            # injector's delivery binds it. Price the n-grouped candidates (nnb injectors) against it.
            mplan = _solve(
                g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, mcast=True, grid_x=grid_x
            )
        if mplan is None and grid_x:
            # n-grouped multicast only when no whole-N weight stream fits L1 (the 32x32 large-K SDXL cells: their
            # per-core plans re-read the weight per m-block). Where a whole-N multicast plan fits, the grouped one
            # re-reads the activation once per group and measured slower (trace, chip 2): unet_down0_s2 666 -> 721
            # us, unet_shortcut_1x1 252 -> 323, unet_up1_cat960_3x3 2228 -> 2461, vae_512_128 1569 -> 1658,
            # vae_512_256 5449 -> 6214 (unet_l1_3x3 flat; unet_up0_shortcut_1x1 546 -> 503 is the one loss of this
            # gate).
            mplan = _solve(
                g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, mcast=True, grid_x=grid_x
            )
        if mplan is not None:
            return mplan
    return plan


def _tile_direct_applies(g, has_bias, fm):
    """Refinement 7 regime "tiles": a 1x1 / stride-1 / unpadded conv on TILE input with TILE output,
    32-aligned W and C_in, one band, no bias — every output tile-row's A tiles are input tiles."""
    return bool(
        TILE_DIRECT
        and g.tiled
        and not g.nchw
        and fm.out_tiled
        and (g.kH, g.kW, g.s_h, g.s_w) == (1, 1, 1, 1)
        and (g.pt, g.pb, g.pl, g.pr) == (0, 0, 0, 0)
        and g.num_bands == 1
        and not has_bias
        and g.C_in % 32 == 0
        and g.W % 32 == 0
    )


# Refinement 7 (aten_conv2d): dilated convs whose window does not fit L1 (Panoptic-DeepLab's ASPP: (1, 2048, 32, 64)
# 3x3 dilation 6 / 12 / 18; res5: (1, 512, 32, 64) 3x3 dilation 8). A dense window holds (bh - 1) * s_h + 2d + 1 rows of
# every input channel, which at these dilations overflows L1 for the smallest block. Two fallback solves, tried only
# when the solve above returns nothing (every plan that solved before keeps its program):
#   1. sparse window rows (Formats.win_sparse): the k_h runs of rows the taps read (3 x bh rows instead of bh + 2d);
#   2. sparse rows + a channel-chunked window (Formats.win_chunk, K order (chunk, tap)): a slot holds win_chunk of the
#      tap's channel tiles, the window is refilled per chunk; the lowest modelled cost over the chunks dividing
#      tap_tiles wins (a divisor: every chunk is whole, so a multi-tap K-block's panels are uniform).
# Both only on the NCHW entry's one-band untilize_into_window path (the window fill the three kernels share).
WIN_SPARSE_FALLBACK = 1
WIN_CHUNK_FALLBACK = 1


def _win_fallback_forced():
    """WIN_FALLBACK_ENV: None (unset), or (sparse_only, chunk) with chunk 0 = the best one."""
    v = os.environ.get(WIN_FALLBACK_ENV, "").strip().lower()
    if not v:
        return None
    if v == "sparse":
        return True, 0
    if v == "chunk":
        return False, 0
    if v.startswith("chunk="):
        return False, int(v.split("=", 1)[1])
    raise ValueError(f"{WIN_FALLBACK_ENV}={v!r}: expected sparse, chunk or chunk=N")


def _win_fallback_applies(g, fm):
    # a one-band TILE-input window on either entry (the NHWC entry's DRAM-interleaved input fills it through the same
    # untilize_into_window walk as the NCHW entry's NHWC scratch)
    return bool(g.tiled and (g.nchw or not g.sharded) and g.num_bands == 1 and not fm.sfpu)


def _solve_dilated_fallback(g, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, grid_x, forced=None):
    """forced: _win_fallback_forced() (None: sparse rows first, then the best chunk)."""
    if not _win_fallback_applies(g, fm):
        return None
    lean = NGROUP_FILL_RING_MAX_BYTES

    def solve(f):
        p = _solve_with_mcast(g, "window", num_cores, budget, has_bias, f, fidelity_phases, num_banks, grid_x)
        if p is None and f.fill_ring_cap != lean:
            f = replace(f, fill_ring_cap=lean)
            p = _solve_with_mcast(g, "window", num_cores, budget, has_bias, f, fidelity_phases, num_banks, grid_x)
        return p

    sparse_only, forced_chunk = forced if forced is not None else (False, 0)
    best = None
    if WIN_SPARSE_FALLBACK and (forced is None or sparse_only):
        plan = solve(replace(fm, win_sparse=True))
        # The NCHW entry takes the whole-channel sparse window where one fits; the NHWC entry weighs it against the
        # channel-chunked windows below (a whole-channel window of a wide input fits only small blocks that every
        # n-block refills: 2048 -> 256 d6 at 32x64, 640 us against 238 chunked)
        if plan is not None and not g.nchw and not sparse_only:
            best = plan
        elif plan is not None or sparse_only:
            return plan
    if not WIN_CHUNK_FALLBACK:
        return best
    chunks = [c for c in range(g.tap_tiles - 1, 0, -1) if g.tap_tiles % c == 0]
    if forced_chunk:
        chunks = [c for c in chunks if c == forced_chunk]
    for c in chunks:
        p = solve(replace(fm, win_sparse=bool(WIN_SPARSE_FALLBACK), win_chunk=c, in_ct_block=c))
        if p is not None and (best is None or p.cost < best.cost):
            best = p
    return best


def select_plan(g, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, grid_x=None):
    """Regime-selection function (op_design.md §Regimes) + extent solve. grid_x (the grid width) enables the
    n-grouped weight multicast (WEIGHT_MCAST_N_GROUPS), whose groups are bands of whole grid rows."""
    overlap = (g.kH - 1) * g.d_h >= g.s_h or (g.kW - 1) * g.d_w >= g.s_w
    forced = os.environ.get(FORCE_REGIME_ENV, "").strip().lower()
    if _tile_direct_applies(g, has_bias, fm):
        plan = _solve_with_mcast(g, "tiles", num_cores, budget, has_bias, fm, fidelity_phases, num_banks, grid_x)
        if plan is not None:
            return plan
    forced_win = _win_fallback_forced()
    if forced_win is not None and _win_fallback_applies(g, fm):
        plan = _solve_dilated_fallback(
            g, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, grid_x, forced=forced_win
        )
        if plan is not None:
            return plan
    if g.sharded or g.tiled:
        # Channel-sliced shards: the window fill is the one place that assembles a pixel's full C_in
        # from its per-core channel slices (the row gather), so the sharded path is always R1.
        # TILE input (R12): pixels exist only after the on-device untilize, which feeds the window.
        plan = _solve_with_mcast(g, "window", num_cores, budget, has_bias, fm, fidelity_phases, num_banks, grid_x)
        if plan is None and g.tiled and fm.fill_ring_cap != NGROUP_FILL_RING_MAX_BYTES:
            # Fallback, only when nothing fits: the lean L1 profile (a one-batch fill ring, as the n-grouped and SFPU
            # plans run), its L1 to the window. Reached by float32 on wide channels with a wide window (aten_conv2d
            # float32 (1, 640, 64, 64) 3x3 stride 2: a 65-column window of 640 float32 channels next to the 256 KB
            # ring). Plans that solve above are unchanged.
            lean = replace(fm, fill_ring_cap=NGROUP_FILL_RING_MAX_BYTES)
            plan = _solve_with_mcast(g, "window", num_cores, budget, has_bias, lean, fidelity_phases, num_banks, grid_x)
        if plan is None:
            plan = _solve_dilated_fallback(g, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, grid_x)
        if plan is None:
            # A support refusal (NotImplementedError: torch-tt keeps its composite), not a crash: the smallest window
            # does not fit L1. Reached by aten_conv2d float32 with a wide C and a tall kernel (the float32 window is
            # twice the bfloat16 one: (1, 2560, 8, 8) 3x3, the SDXL 1920 / 2560-channel 32x32 3x3 cells in float32).
            # Lever: channel-chunked windows (K order (chunk, tap)), op_design.md.
            raise SupportRefusal(
                f"conv2d_nhwc: no window block extents fit the L1 budget (TILE input, C_in={g.C_in}, "
                f"{g.e_act}-byte elements, kernel {g.kH}x{g.kW}): refinement candidate"
            )
        return plan
    if overlap and forced != "direct":
        min_bw = min(g.W_out, 32)
        min_fp = _l1_total(g, "window", 1, min_bw, 1, min(g.K_band_tiles, 4), has_bias, fm, num_banks)
        if min_fp <= budget:
            plan = _solve_with_mcast(g, "window", num_cores, budget, has_bias, fm, fidelity_phases, num_banks, grid_x)
            if plan is not None:
                return plan
    plan = _solve_with_mcast(g, "direct", num_cores, budget, has_bias, fm, fidelity_phases, num_banks, grid_x)
    if plan is None:
        raise SupportRefusal(f"conv2d_nhwc: no block extents fit the L1 budget (C_in={g.C_in}): refinement candidate")
    return plan


def _bank_run_applies(g, plan, fm, in_tensor, out_tensor, num_n_blocks):
    """BANK_RUN_GATHER gate: pointwise direct gather whose block pixels are consecutive DRAM pages and
    one panel row per whole input page."""
    dram = ttnn.BufferType.DRAM
    return bool(
        _pointwise_direct(g, plan.regime, fm)
        and plan.k_block_chunk_tiles == g.tap_tiles
        and (plan.block_h_out == 1 or plan.block_w_out == g.W_out)
        and in_tensor.memory_config().buffer_type == dram
        and in_tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and out_tensor.memory_config().buffer_type == dram
        and out_tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and in_tensor.buffer_aligned_page_size() == g.tap_tiles * 32 * g.e_act
    )


def _bank_run_coalesced_write(plan, out_tensor, num_n_blocks):
    """Bank-run writer: one write per group segment when a block row is exactly one output page
    (one full-width n-block); otherwise one write per pixel at its permuted page."""
    return num_n_blocks == 1 and out_tensor.buffer_aligned_page_size() == (
        plan.block_n_tiles * 32 * out_tensor.element_size()
    )


def _subblock(block_m, block_n, fp32_dest):
    """Host port of the matmul subblock rule: largest h*w <= DEST limit, h | block_m, w | block_n."""
    limit = 4 if fp32_dest else 8
    best = (1, 1)
    for h in range(1, limit + 1):
        for w in range(1, limit + 1):
            if h * w > limit or block_m % h or block_n % w:
                continue
            if (h * w, w) > (best[0] * best[1], best[1]):
                best = (h, w)
    return best


_FIDELITY_PHASES = {
    ttnn.MathFidelity.LoFi: 1,
    ttnn.MathFidelity.HiFi2: 2,
    ttnn.MathFidelity.HiFi3: 3,
    ttnn.MathFidelity.HiFi4: 4,
}


# The fidelity the extent solve prices the matmul at (None: the compute config's own). aten_conv2d Refinement 5 runs
# bfloat16 at HiFi2 but keeps the solve at HiFi4's price: the plans (and Refinement 2's n-grouped plans) stay the
# measured ones. Pricing at HiFi2 moved several plans and measured mixed (trace, chip 2): unet_up2_cat640_3x3 2466 ->
# 2286 us and vae_256_512 5467 -> 5215, but vae_512_128 1474 -> 1747, vae_512_256 5119 -> 5376, vae_conv_out
# 6361 -> 6785.
PLAN_MATH_FIDELITY = ttnn.MathFidelity.HiFi4


def _partials_dtype(fp32_dest):
    return ttnn.float32 if fp32_dest else ttnn.bfloat16


# aten_conv2d float32 (Refinement 4): the matrix unit's SrcA / SrcB hold 19 bits, so float32 runs its matmul on the SFPU
# (kernels/conv2d_nhwc_sfpu_matmul.h). The cost of one 32x32x32 tile-matmul there, in the solve's units (a LoFi FPU
# tile-matmul): ~32 MACs per SFPMAD at ~2.5 SFPU instructions each, against the FPU's ~2048 MACs / cycle at LoFi.
SFPU_MAC_COST = 256
# Output-channel tiles per SFPU subblock (CT sfpu_max_q): q C tiles + q weight tiles in a full-sync float32 DEST (8).
SFPU_MAX_Q = 4
# Relative cost of one output tile's K-tile on the SFPU by subblock width q (the math RISC's instructions per SFPMAD:
# a splat, two dynamic SFPLOADI words, feeds q MADs x the step's pixel rows; kernels/conv2d_nhwc_sfpu_matmul.h).
SFPU_Q_COST = {1: 2.25, 2: 1.31, 3: 1.17, 4: 1.0}


def _sfpu_n_cost(block_n):
    """SFPU cost of a block_n-tile output row, in output-tile K-steps at q = SFPU_MAX_Q: block_n is cut into
    subblocks of SFPU_MAX_Q tiles (the last ragged)."""
    full, rest = divmod(block_n, SFPU_MAX_Q)
    return full * SFPU_MAX_Q * SFPU_Q_COST[SFPU_MAX_Q] + (rest * SFPU_Q_COST[rest] if rest else 0.0)


# SFPU path cb_input_tiles cap (0 = one fill batch, as NGROUP_FILL_RING_MAX_BYTES).
SFPU_FILL_RING_MAX_BYTES = 0
# The CBs the SFPU path's compute unpacks (besides cb_matmul_partials): all UnpackToDestFp32.
SFPU_UNPACK_TO_DEST_CBS = (CB_WEIGHT_TILES, CB_INPUT_TILES, CB_PHASE_IN, CB_PHASE_RM, CB_PHASE_G)


def _sfpu_applies(g, in_dtype, w_dtype, out_dtype, fp32_dest):
    """The exact-float32 SFPU matmul (FP32_SFPU_ENV=1): aten_conv2d's NCHW entry (always the window regime with
    tilize_from_window, TILE output), float32 activations / weights / output, 32-bit DEST. Otherwise (the default, and
    the internal NHWC entry) float32 runs the FPU path."""
    f32 = ttnn.float32
    if not (g.nchw and in_dtype == f32 and os.environ.get(FP32_SFPU_ENV, "") == "1"):
        return False
    if w_dtype != f32 or out_dtype != f32 or not fp32_dest:
        raise ValueError("aten_conv2d float32: weight, output and a 32-bit DEST (fp32_dest_acc_en) must be float32")
    return True


# padding_mode -> kernel pad_mode code (kernels/conv2d_nhwc_common.hpp PAD_*)
PAD_MODE_CODE = {"zeros": 0, "reflect": 1, "replicate": 2, "circular": 3}


WP_TARGET_STEPS = 4  # weight pipeline: steps a single big per-core weight step is split into
# Chunk only a big single-step weight: 017 (278 KB) / 014 (348 KB) won; 044 (whole-weight step split into
# 4 K-chunks) 9.8 -> 11.2 us and 033 7.4 -> 8.5 us regressed.
WP_MIN_CHUNKED_BYTES = 256 * 1024
WP_MIN_N_CHUNK = 8  # narrower N-chunks measured slower (017 bn=4 18.2 us vs bn=8 14.5; 014 bn=4 20.6 / bn=2 28.9)


def _weight_pipeline(g, plan, rs, has_bias, fm, num_banks, budget, num_cores):
    """Perf 1 (tournament 3) weight pipeline for a per-step-multicast K-blocked plan.

    Returns (block_n, block_k, depth, wl) overrides, or None when the plan has no per-step multicast.
    - A single big weight step (>= WP_MIN_CHUNKED_BYTES, one unit per core) is split into
      WP_TARGET_STEPS N-chunks (each >= WP_MIN_N_CHUNK wide) or else K-chunks, so the matmul, pack and
      output write of chunk s run while chunk s+1 is multicast (017 23.2 -> 14.5 us, 014 24.0 -> 16.9).
    - With one unit per core (or fewer) and every step fitting its own slot, the injector's writer
      (BRISC, NoC1) reads every step from DRAM into its slot and the reader only multicasts (wl).
    Units are then assigned n-block-aligned (see create_program_descriptor)."""
    if not plan.weight_mcast or rs is not None or plan.win_sparse or plan.win_chunk:
        return None  # (Refinement 7 fallback plans keep the solved K split: a chunk is not a K-block size)
    bn, bk = plan.block_n_tiles, plan.block_k_tiles
    m_blocks = g.N * _cdiv(g.H_out, plan.block_h_out) * _cdiv(g.W_out, plan.block_w_out) * g.num_bands
    nnb = _cdiv(g.N_band_tiles, plan.block_n_tiles)
    nkb = _plan_nkb(g, plan, has_bias)
    if nnb != 1 or m_blocks * nnb > num_cores or has_bias:
        return (
            bn,
            bk,
            plan.weight_depth,
            False,
        )  # several units per core: steps reuse slots (no all-steps-resident pipeline)
    if nkb == 1 and bk * bn * fm.t_w >= WP_MIN_CHUNKED_BYTES:
        if bn // WP_TARGET_STEPS >= WP_MIN_N_CHUNK:
            bn = bn // WP_TARGET_STEPS  # N-chunk: each chunk's output is written while the next arrives
        elif bn >= 2 * WP_MIN_N_CHUNK:
            bn = WP_MIN_N_CHUNK
        else:
            bk = _cdiv(g.K_band_tiles, WP_TARGET_STEPS)  # K-chunk (narrow N)
    taps, chunk = _k_split(g, bk)
    steps = _cdiv(g.N_band_tiles, bn) * _cdiv(g.num_taps, taps) * _cdiv(g.tap_tiles, chunk)
    depth = max(steps, plan.weight_depth)
    l1 = _l1_total(g, plan.regime, plan.block_h_out, plan.block_w_out, bn, taps * chunk, has_bias, fm, num_banks, depth)
    if l1 > budget:
        return plan.block_n_tiles, plan.block_k_tiles, plan.weight_depth, False
    return bn, taps * chunk, depth, True


# --- block2d regime (Perf 1, tournament 3) -----------------------------------------------------------
# Tile-direct convs on a BLOCK_SHARDED input use the 2D split of the shard grid (tt-metal's 2D block-sharded
# matmul): core (r, c) computes M-tiles of shard row r x an N-slice over the full K in one block, gathering the
# row's K-slices from the row peers' shards and receiving its weight slice from its column's injector. Measured
# vs the 1D tile-direct plan (weight pipeline already in): conv2d-017 14.4 -> 11.9 us, 014 16.7 -> 15.4, 016
# 20.6 -> 15.3. Kernels: kernels/conv2d_nhwc_b2d_{reader,writer,compute}.cpp.
B2D_CB_A, B2D_CB_W, B2D_CB_OUT, B2D_CB_TOK = 0, 1, 2, 3
B2D_SEM_W = 0


@dataclass(frozen=True)
class Block2dPlan:
    start: object  # shard-grid bounding-box start (logical)
    nx: int  # grid columns (K-slices)
    ny: int  # grid rows (M shard rows)
    sm: int  # M-tiles per shard row
    sk: int  # K-tiles per shard column
    n_parts: int  # a shard row's nx cores = m_parts x n_parts
    l1_bytes: int


def _block2d_plan(g, input_tensor, fm, budget):
    """The block2d split, or None where it cannot apply (then the 1D tile-direct plan runs):
    a non-BLOCK input, a column-major shard orientation or a non-rectangular shard grid (the (row, K-slice)
    <-> (y, x) map below needs both), or a footprint over the L1 budget."""
    mc = input_tensor.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.BLOCK_SHARDED or not mc.is_sharded():
        return None
    spec = mc.shard_spec
    if spec.orientation != ttnn.ShardOrientation.ROW_MAJOR:
        return None
    bb = spec.grid.bounding_box()
    nx, ny = bb.end.x - bb.start.x + 1, bb.end.y - bb.start.y + 1
    if spec.grid.num_cores() != nx * ny:
        return None
    sm, sk = int(spec.shape[0]) // 32, int(spec.shape[1]) // 32
    kt, n_tiles = g.K_band_tiles, g.N_band_tiles
    m_tiles = g.N * g.H * (g.W // 32)
    if sk * nx < kt or sm * ny < m_tiles:
        return None

    # Row-group split: the nx cores of a shard row = m_parts x n_parts; n_parts minimizes the tiles one core
    # receives (A rows x K + K x N-slice), ties to fewer parts. 017 picks n_parts = nx (the pure N split);
    # 014 / 016 pick 2 (pure N split measured 016 34.2 vs 15.3 us).
    def recv(np_):
        return _cdiv(sm, nx // np_) * kt + kt * _cdiv(n_tiles, np_)

    n_parts = min(range(1, nx + 1), key=lambda np_: (recv(np_), np_))
    nbp = _cdiv(n_tiles, n_parts)
    l1 = sm * sk * nx * fm.t_in + kt * nbp * fm.t_w + sm * nbp * fm.t_out + 32
    if l1 > budget:
        return None
    return Block2dPlan(start=bb.start, nx=nx, ny=ny, sm=sm, sk=sk, n_parts=n_parts, l1_bytes=l1)


def _block2d_program(g, bp, input_tensor, weight_tensor, output_tensor, compute_cfg, fuse_relu):
    device = input_tensor.device()
    nx, ny, sm, sk, st = bp.nx, bp.ny, bp.sm, bp.sk, bp.start
    kt, n_tiles = g.K_band_tiles, g.N_band_tiles
    m_tiles = g.N * g.H * (g.W // 32)
    n_parts = bp.n_parts
    m_parts = nx // n_parts
    nbp = _cdiv(n_tiles, n_parts)
    fp32_dest = bool(compute_cfg.fp32_dest_acc_en)
    in_dtype, w_dtype, out_dtype = input_tensor.dtype, weight_tensor.dtype, output_tensor.dtype
    t_in, t_w, t_o = (ttnn.tile_size(d) for d in (in_dtype, w_dtype, out_dtype))
    if os.environ.get(LOG_PLAN_ENV):
        print(f"conv2d_nhwc plan: block2d grid {nx}x{ny} sm={sm} sk={sk} kt={kt} N={n_tiles} n_parts={n_parts}")

    cores = ttnn.CoreRangeSet([ttnn.CoreRange(st, ttnn.CoreCoord(st.x + nx - 1, st.y + ny - 1))])

    def cb(index, dtype, pages, page):
        return ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [
        cb(B2D_CB_A, in_dtype, sm * sk * nx, t_in),
        cb(B2D_CB_W, w_dtype, kt * nbp, t_w),
        cb(B2D_CB_OUT, out_dtype, sm * nbp, t_o),
        cb(B2D_CB_TOK, ttnn.bfloat16, 1, 32),
    ]
    named = [
        ("cb_a", B2D_CB_A),
        ("cb_w", B2D_CB_W),
        ("cb_out", B2D_CB_OUT),
        ("cb_tok", B2D_CB_TOK),
        ("kt", kt),
        ("sk", sk),
        ("sm", sm),
        ("nx", nx),
        ("in_tile_bytes", t_in),
        ("w_tile_bytes", t_w),
        ("out_tile_bytes", t_o),
        ("w_n_tiles", n_tiles),
        ("out_ct", _cdiv(g.C_out, 32)),
        ("sem_w", B2D_SEM_W),
        ("fuse_relu", int(bool(fuse_relu))),
    ]
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    in_addr, w_addr, o_addr = (
        input_tensor.buffer_address(),
        weight_tensor.buffer_address(),
        output_tensor.buffer_address(),
    )

    def v(x, y):
        return device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))

    for r in range(ny):
        mr_row = max(0, min(sm, m_tiles - r * sm))
        mchunk = _cdiv(mr_row, m_parts) if mr_row else 0
        peers = []
        for cc in range(nx):
            pv = v(st.x + cc, st.y + r)
            peers += [pv.x, pv.y]
        for c in range(nx):
            x, y = st.x + c, st.y + r
            n_part, m_part = c % n_parts, c // n_parts
            active = m_part < m_parts
            m_lo = m_part * mchunk
            mr = max(0, min(mchunk, mr_row - m_lo)) if active else 0
            n0 = n_part * nbp
            nbc_w = max(0, min(nbp, n_tiles - n0)) if active else 0  # the column's weight slice
            nbc = nbc_w if mr > 0 else 0
            sb_w = _subblock(1, nbc, fp32_dest)[1] if nbc else 1
            # Column injector = the top row; NoC0 multicasts +y to rows 1 .. ny-1 (never wraps).
            cv0, cv1 = v(x, st.y + 1), v(x, st.y + ny - 1)
            reader_rt[x][y] = [in_addr, o_addr, r, c, mr, m_lo, n0, nbc] + peers
            writer_rt[x][y] = [
                w_addr,
                in_addr,
                c,
                mr,
                m_lo,
                n0,
                nbc_w,
                int(r == 0),
                ny - 1,
                cv0.x,
                cv0.y,
                cv1.x,
                cv1.y,
            ] + peers
            compute_rt[x][y] = [mr, nbc, sb_w]

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = compute_cfg.math_fidelity
    cfg.fp32_dest_acc_en = fp32_dest
    cfg.math_approx_mode = bool(compute_cfg.math_approx_mode)
    if hasattr(compute_cfg, "dst_full_sync_en"):
        cfg.dst_full_sync_en = bool(compute_cfg.dst_full_sync_en)

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "conv2d_nhwc_b2d_reader.cpp"),
        core_ranges=cores,
        compile_time_args=list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()),
        named_compile_time_args=named,
        runtime_args=reader_rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "conv2d_nhwc_b2d_writer.cpp"),
        core_ranges=cores,
        compile_time_args=list(ttnn.TensorAccessorArgs(weight_tensor).get_compile_time_args()),
        named_compile_time_args=named,
        runtime_args=writer_rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "conv2d_nhwc_b2d_compute.cpp"),
        core_ranges=cores,
        compile_time_args=[],
        named_compile_time_args=named,
        runtime_args=compute_rt,
        config=cfg,
    )
    sems = [ttnn.SemaphoreDescriptor(id=B2D_SEM_W, core_ranges=cores, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)


def create_program_descriptor(
    g,
    input_tensor,
    weight_tensor,
    bias_tensor,
    output_tensor,
    compute_cfg,
    fuse_relu=False,
    padding_mode="zeros",
    nchw_tensors=None,
):
    """nchw_tensors (g.nchw, aten_conv2d's NCHW entry): (x, out) — torch's NCHW TILE input and output; input_tensor /
    output_tensor are then the NHWC TILE scratch the core runs on (phases A / C convert, op_design.md)."""
    device = input_tensor.device()
    has_bias = 1 if bias_tensor is not None else 0
    fp32_dest = bool(compute_cfg.fp32_dest_acc_en)
    in_dtype, w_dtype, out_dtype = input_tensor.dtype, weight_tensor.dtype, output_tensor.dtype
    act_dtype = window_dtype(in_dtype)  # window / panels / im2col tiles (block-float -> bf16)
    p_dtype = _partials_dtype(fp32_dest)
    out_tiled = output_tensor.layout == ttnn.TILE_LAYOUT
    t_act, t_w, t_p, t_out = (ttnn.tile_size(d) for d in (act_dtype, w_dtype, p_dtype, out_dtype))
    e_out = 0 if out_tiled else output_tensor.element_size()
    sfpu = _sfpu_applies(g, in_dtype, w_dtype, out_dtype, fp32_dest)
    fm = Formats(
        t_act=t_act,
        t_w=t_w,
        t_p=t_p,
        t_out=t_out,
        t_in=ttnn.tile_size(in_dtype) if g.tiled else 0,
        in_tiled=g.tiled,
        out_tiled=out_tiled,
        fp32_dest=fp32_dest,
        in_ct_block=_in_ct_block(g) if g.tiled else 1,
        nchw=g.nchw,
        sfpu=sfpu,
        # SFPU path: a unit's matmul runs milliseconds, so the window fill never binds: the n-grouped plans' one-batch
        # fill ring (SFPU_FILL_RING_MAX_BYTES), its L1 to the weight / output blocks (vae_512_128: block_n 1 -> 8).
        fill_ring_cap=SFPU_FILL_RING_MAX_BYTES if sfpu else None,
    )

    grid = device.compute_with_storage_grid_size()
    num_cores_avail = grid.x * grid.y
    budget = int(ttnn.get_max_worker_l1_unreserved_size() * L1_BUDGET_FRACTION)
    if _tile_direct_applies(g, has_bias, fm):
        bp = _block2d_plan(g, input_tensor, fm, budget)
        if bp is not None:
            return _block2d_program(g, bp, input_tensor, weight_tensor, output_tensor, compute_cfg, fuse_relu)
    dram_grid = device.dram_grid_size()
    num_banks = dram_grid.x * dram_grid.y  # interleaved DRAM banks (checked against NUM_DRAM_BANKS on device)

    def solve(grid_x):
        fidelity = compute_cfg.math_fidelity if PLAN_MATH_FIDELITY is None else PLAN_MATH_FIDELITY
        mac_cost = SFPU_MAC_COST if sfpu else _FIDELITY_PHASES[fidelity]
        p = select_plan(g, num_cores_avail, budget, has_bias, fm, mac_cost, num_banks, grid_x)
        pfm = _plan_formats(fm, p)
        kb = _fullk_plan(g, p, has_bias, pfm, num_banks, budget, out_tiled, in_dtype, padding_mode)
        rs = _rowstream_plan(
            g, p, kb, has_bias, pfm, num_banks, budget, out_tiled, in_dtype, padding_mode, num_cores_avail
        )
        return p, kb, rs

    plan, kblocked, rs = solve(grid.x)
    if rs is not None and plan.n_grouped:
        # rowstream replaces the K-blocked plan wholesale (whole-K resident weights, no multicast) and keeps only its
        # spatial block: derive it from the ungrouped solve, as before the n-grouped multicast existed.
        plan, kblocked, rs = solve(None)
    plan = rs.plan if rs is not None else kblocked
    fm = _plan_formats(fm, plan)  # the plan's L1 profile: every CB size below uses it
    # Weight pipeline (_weight_pipeline): finer weight steps + every step its own slot. Units are then
    # assigned m-block-aligned (nnb units per core), so every core walks the identical n-block weight
    # sequence 0..nnb-1 in lockstep.
    wp = _weight_pipeline(g, plan, rs, has_bias, fm, num_banks, budget, num_cores_avail)
    wp_wl = False
    if wp is not None:
        _bn, _bk, _d, wp_wl = wp
        _taps, _chunk = _k_split(g, _bk)
        plan = replace(
            plan,
            k_block_taps=_taps,
            k_block_chunk_tiles=_chunk,
            block_k_tiles=_taps * _chunk,
            block_n_tiles=_bn,
            weight_depth=_d,
            l1_bytes=_l1_total(
                g, plan.regime, plan.block_h_out, plan.block_w_out, _bn, _taps * _chunk, has_bias, fm, num_banks, _d
            ),
        )
    staging_px = _staging_px(g, num_banks)
    shard = _shard_map(g, input_tensor)
    if g.tiled:
        in_page_bytes = fm.t_in
    else:
        in_page_bytes = shard.page_bytes if g.sharded else _in_page_bytes(g)
    assert in_page_bytes == input_tensor.buffer_aligned_page_size()

    # --- derived (§Extent selection step 4) ---------------------------------
    num_h_blks = _cdiv(g.H_out, plan.block_h_out)
    num_w_blks = _cdiv(g.W_out, plan.block_w_out)
    num_m_blocks = g.N * num_h_blks * num_w_blks
    num_n_blocks = _cdiv(g.N_band_tiles, plan.block_n_tiles)
    num_units = num_m_blocks * g.num_bands * num_n_blocks
    num_tap_groups = _cdiv(g.num_taps, plan.k_block_taps)
    chunks_per_tap = _cdiv(g.tap_tiles, plan.k_block_chunk_tiles)
    num_k_blocks = num_tap_groups * chunks_per_tap + has_bias
    sb_h, sb_w = _subblock(plan.block_m_tiles, plan.block_n_tiles, fp32_dest)
    if rs is not None:
        num_k_blocks = 1  # bias folded into the whole-K weight slot / A block
        sb_h, sb_w = _subblock(1, plan.block_n_tiles, fp32_dest)

    # n-grouped weight multicast (WEIGHT_MCAST_N_GROUPS): num_n_blocks bands of group_rows whole grid rows; core i
    # of band g owns n-block g of a contiguous range of (m_block, band) pairs, its units strided by num_n_blocks.
    n_grouped = bool(plan.weight_mcast and plan.n_grouped)
    group_rows = _n_group_rows(g, num_n_blocks, num_cores_avail, grid.x) if n_grouped else 0
    assert not n_grouped or group_rows > 0, "n-grouped plan without a feasible group geometry"
    unit_stride = num_n_blocks if n_grouped else 1
    # n-block-aligned assignment (weight pipeline): split the (m_block, band) groups over cores and give each
    # core all num_n_blocks units of its groups, so the weight stream (n-block, K-block) is identical per core.
    nb_align = num_n_blocks if (plan.weight_mcast and num_n_blocks > 1 and not n_grouped) else 1
    work_grid = grid
    n_groups = num_units // nb_align
    if plan.weight_mcast and not n_grouped and n_groups < grid.x * grid.y and n_groups % grid.x != 0:
        # Rectangular receiver set: a ragged row-major prefix of the grid is two multicast rectangles,
        # i.e. the injector multicasts the whole block twice (017: 55 + 9 cores, +3.6 us).
        # HEIGHT-sharded input: the row-major unit order follows the row-major shard order, so moving units
        # onto a rectangle sends their window fills remote -- measured 018 84 -> 104-108 us. Not applied there.
        height = input_tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        if not height:
            for gx in range(min(grid.x, n_groups), 0, -1):
                if n_groups % gx == 0 and n_groups // gx <= grid.y:
                    work_grid = ttnn.CoreCoord(gx, n_groups // gx)
                    break
        if os.environ.get(LOG_PLAN_ENV):
            print(f"conv2d_nhwc wp work_grid {work_grid}")
    assignment = []
    if n_grouped:
        group_cores = group_rows * grid.x
        m_groups = num_units // num_n_blocks
        all_cores = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, num_n_blocks * group_rows - 1))]
        )
        per = _n_group_split(m_groups, group_cores)
        for nbk in range(num_n_blocks):
            start = 0
            for i, count in enumerate(per):
                core = ttnn.CoreCoord(i % grid.x, nbk * group_rows + i // grid.x)
                # A core without units still walks the group's lockstep (receive-only steps); its first unit only
                # names the group's n-block.
                assignment.append((core, start * num_n_blocks + nbk, count))
                start += count
            assert start == m_groups
    else:
        (_, all_cores, core_group_1, core_group_2, units_g1, units_g2) = ttnn.split_work_to_cores(
            work_grid, n_groups, row_wise=True
        )
        start = 0
        for group, per_core in ((core_group_1, units_g1), (core_group_2, units_g2)):
            if per_core == 0:
                continue
            for core in ttnn.corerange_to_cores(group, None, True):
                assignment.append((core, start * nb_align, per_core * nb_align))
                start += per_core
        assert start * nb_align == num_units
    weight_mcast = plan.weight_mcast
    mcast_units = max(per_core for _, _, per_core in assignment)
    bk_w_bytes = plan.block_k_tiles * plan.block_n_tiles * t_w  # one weight K-block
    assert (
        not weight_mcast
        or nb_align > 1
        or n_grouped
        or _weight_mcast_applies(g, num_units, num_n_blocks, num_cores_avail, mcast_units * num_k_blocks * bk_w_bytes)
    )
    if os.environ.get(LOG_PLAN_ENV):
        print(
            f"conv2d_nhwc plan: {plan} units={num_units} cores={len(assignment)} upc={mcast_units} nkb={num_k_blocks}"
        )

    # --- CBs (sizes from _cb_layout: the same function the extent solve budgets) ---
    bm, bn, bk = plan.block_m_tiles, plan.block_n_tiles, plan.block_k_tiles
    chunk = plan.k_block_chunk_tiles
    tfw = _tfw_applies(g, plan, out_tiled, chunks_per_tap)
    assert tfw or not sfpu, "the SFPU path reads A from the tilize_from_window window"
    a_bf8 = tfw and _a_bf8(g, fm, in_dtype)
    cb_dtype = {
        CB_WINDOW_CACHE: act_dtype,
        CB_FILL_CONSTANTS: act_dtype,
        CB_IM2COL_ROWS: act_dtype,
        CB_IM2COL_TILES: in_dtype if plan.regime == "tiles" else (ttnn.bfloat8_b if a_bf8 else act_dtype),
        CB_WEIGHT_TILES: w_dtype,
        CB_MATMUL_PARTIALS: p_dtype,
        CB_OUTPUT_ROWS: out_dtype,
        CB_WINDOW_STAGING: act_dtype,
        CB_INPUT_TILES: in_dtype,
        CB_INPUT_ROWS: act_dtype,
        CB_PHASE_SCRATCH: in_dtype,
        CB_PHASE_IN: in_dtype,
        CB_PHASE_OUT: in_dtype,
        CB_PHASE_RM: in_dtype,
        CB_PHASE_G: in_dtype,
        CB_PHASE_TOK_C: ttnn.float32,
        CB_PHASE_TOK_W: ttnn.float32,
        CB_PHASE_GO: ttnn.float32,
    }
    layout = _cb_layout(
        g, plan.regime, plan.block_h_out, plan.block_w_out, bn, bk, has_bias, fm, num_banks, plan.weight_depth
    )
    assert sum(p * n for p, n in layout.values()) == plan.l1_bytes
    if g.nchw and PHASE_ALIAS and not ALIAS_IN_SOLVE:
        _alias_phase(layout)  # the HEAD plan, its phase CBs aliased (the freed L1 only feeds the upgrades below)
    if tfw:
        _fullk_layout_adjust(layout, num_k_blocks, fm, a_bf8)
    if rs is not None:
        _rs_layout_adjust(g, layout, rs, fm, a_bf8, has_bias)
    # tilize_from_window: compute tilizes the A panels straight out of the R1 window (no reader gather,
    # no cb_im2col_rows). The window becomes whole-window pages (fill N+1 lands while compute still
    # tilizes from fill N when two fit). Same plan as the gather path: the footprint only shrinks
    # (cb_im2col_rows out, at most one extra window in, checked against the budget), and the freed L1
    # is not re-spent by the solve.
    tfw_window_depth, uiw = 1, False
    win_pitch, win_origin = plan.cache_cols, 0
    if tfw:
        win = _tfw_window_cbs(g, plan, padding_mode, layout, budget)
        tfw_window_depth, uiw, win_pitch, win_origin = win.depth, win.uiw, win.pitch, win.origin
    uiw_progressive = bool(
        UIW_PROGRESSIVE
        and n_grouped
        and uiw
        and padding_mode == "zeros"
        and g.W % 32 == 0
        and g.kH > 1
        and not plan.win_chunk  # chunk-major: every chunk is a whole fill
    )
    # Refinement 7 fallback plans run only on the one-band untilize_into_window path (all three kernels' fill walk).
    assert not (plan.win_sparse or plan.win_chunk) or (uiw and tfw and not sfpu and rs is None)
    if os.environ.get(LOG_PLAN_ENV):
        print(
            f"conv2d_nhwc rowstream={int(rs is not None)} a_pages={rs.a_pages if rs else 0} "
            f"tilize_from_window={int(tfw)} window_depth={tfw_window_depth} a_bf8={int(a_bf8)} "
            f"untilize_into_window={int(uiw)} win_pitch={win_pitch} nkb={num_k_blocks} "
            f"l1={sum(p * n for p, n in layout.values())} budget={budget}"
        )
    # Whole-unit output CB (see OUTPUT_ROWS_DEPTH): grows the footprint only by this, against the same budget.
    out_page, out_pages = layout[CB_OUTPUT_ROWS]
    if bm * bn > out_pages and sum(p * n for p, n in layout.values()) + (bm * bn - out_pages) * out_page <= budget:
        layout[CB_OUTPUT_ROWS] = (out_page, bm * bn)
    # l1_alias: the aliased phase CBs (0 pages in the layout) become extra indices of the weight CB's allocation.
    alias_off = _alias_offsets(layout) if g.nchw else {}
    assert sum(layout[cb][0] * _ALIAS_RING_PAGES[cb] for cb in alias_off) <= (
        layout[CB_WEIGHT_TILES][0] * layout[CB_WEIGHT_TILES][1]
    ), "aliased phase CBs exceed cb_weight_tiles"

    def formats(index, page_size):
        fds = [ttnn.CBFormatDescriptor(buffer_index=index, data_format=cb_dtype[index], page_size=page_size)]
        if index == CB_WEIGHT_TILES:
            fds += [
                ttnn.CBFormatDescriptor(buffer_index=cb, data_format=cb_dtype[cb], page_size=layout[cb][0])
                for cb in sorted(alias_off)
            ]
        return fds

    cbs = [
        ttnn.CBDescriptor(
            total_size=page_size * num_pages,
            core_ranges=all_cores,
            format_descriptors=formats(index, page_size),
        )
        for index, (page_size, num_pages) in sorted(layout.items())
        if num_pages > 0
    ]
    if os.environ.get(LOG_PLAN_ENV):
        print(
            f"l1_alias: aliased {sorted(alias_off.items())} into weight CB of "
            f"{layout[CB_WEIGHT_TILES][0] * layout[CB_WEIGHT_TILES][1]} B; final l1={sum(p * n for p, n in layout.values())}"
            f" out_rows={layout[CB_OUTPUT_ROWS]}"
        )

    nchw_k_in, nchw_k_out = _nchw_ks(g, len(assignment))
    assert max(nchw_k_in, nchw_k_out) <= fm.nchw_k, "the phase scratch is sized for a smaller unit height"
    weight_resident = _weight_resident(g, num_n_blocks, num_k_blocks, plan.weight_depth, weight_mcast)
    single_tile_weight = num_k_blocks * bk * bn == 1
    weight_bcast = bool(WEIGHT_BCAST_RESIDENT and weight_resident and len(assignment) >= 2 and not single_tile_weight)
    bank_run = _bank_run_applies(g, plan, fm, input_tensor, output_tensor, num_n_blocks)
    bank_run_coalesced = bank_run and _bank_run_coalesced_write(plan, output_tensor, num_n_blocks)
    # --- shared named CT args (single source of truth for every knob) --------
    # First-fill split (kernels/conv2d_nhwc_common.hpp c_fill_split): a core's first TILE-input window fill
    # is read by the writer AND the reader (idle until compute untilizes that fill), one half each on its own
    # NoC. Measured (perf_experiments/fill_reads, bit-identical): conv2d-008 154.7 -> 143.1 us (first fill
    # max 29.6 -> 13.8 us), -043 -7.5%, -047 -8.6%; 013 / 015 / 045 flat. Only with the per-step weight
    # multicast, whose handshake makes every core's first K-block wait on the slowest core's first fill.
    # Carve-out (measured regression): no per-step multicast (resident-weight broadcast / own reads) --
    # conv2d-009 measured 109 -> 111-118 us (cores run free; the earlier second fills collide with the
    # tail cores' output writes).
    fill_split = bool(weight_mcast and g.tiled and plan.regime == "window" and not g.nchw)
    # Shared window fill (Perf 1, kernels/conv2d_nhwc_writer.cpp fill_share): in an n-grouped plan the num_n_blocks cores
    # at one within-band index hold the same m-blocks, so they read each TILE-input window-fill block from DRAM once
    # (1/num_n_blocks of its channel tiles each) and all-gather it over the NoC. Measured (perf_experiments/fill_share,
    # chip 2, same session, bit-identical): unet_l2_3x3 593.2 -> 452.9 us, unet_up0_cat1920_3x3 781.8 -> 654.0,
    # unet_up0_cat2560_3x3 1697.0 -> 1325.5, unet_l1_3x3 1016.6 -> 769.0, unet_up1_cat960_3x3 1502.7 -> 1272.6,
    # unet_up0_shortcut_1x1 378.5 -> 306.2. Every n-grouped TILE-input window plan; elsewhere no two cores read one
    # window (nothing to share). Replaces the first-fill split there (both would re-divide the same reads).
    fill_share = bool(n_grouped and g.tiled and plan.regime == "window" and num_n_blocks > 1)
    fill_split = fill_split and not fill_share
    # Weight pipeline: writer-side injector DRAM reads (every step its own slot, one fixed injector).
    weight_wl = bool(weight_mcast and wp_wl and not has_bias and mcast_units * num_k_blocks <= plan.weight_depth)
    common = dict(
        weight_wl=1 if weight_wl else 0,
        cb_wl_token=CB_WL_TOKEN,
        cb_window_cache=CB_WINDOW_CACHE,
        cb_fill_constants=CB_FILL_CONSTANTS,
        cb_im2col_rows=CB_IM2COL_ROWS,
        cb_im2col_tiles=CB_IM2COL_TILES,
        cb_weight_tiles=CB_WEIGHT_TILES,
        cb_matmul_partials=CB_MATMUL_PARTIALS,
        cb_output_rows=CB_OUTPUT_ROWS,
        cb_window_staging=CB_WINDOW_STAGING,
        cb_input_shard=CB_INPUT_SHARD,
        is_sharded=1 if g.sharded else 0,
        shard_px=shard.shard_px,
        shard_ch=shard.shard_ch,
        num_slices=shard.num_slices,
        in_page_bytes=in_page_bytes,
        window_staging_px=staging_px,
        window_staging_depth=WINDOW_STAGING_DEPTH,
        num_dram_banks=num_banks,
        im2col_rows_depth=IM2COL_ROWS_DEPTH,
        is_window=1 if plan.regime == "window" else 0,
        tile_direct=1 if plan.regime == "tiles" else 0,
        img_n=g.N,
        img_h=g.H,
        img_w=g.W,
        out_h=g.H_out,
        out_w=g.W_out,
        k_h=g.kH,
        k_w=g.kW,
        s_h=g.s_h,
        s_w=g.s_w,
        pad_t=g.pt,
        pad_l=g.pl,
        d_h=g.d_h,
        d_w=g.d_w,
        # Refinement 7: window-row distance of consecutive tap rows (d_h unless the window rows are sparse), the
        # channel-chunked window's K order and slot width (elements; tap_stride for a whole-tap-slot window).
        win_d_h=_win_d_h(g, plan.block_h_out, plan.win_sparse),
        chunk_major=int(bool(plan.win_chunk)),
        win_slot=_win_slot(g, fm),
        c_in=g.C_in,
        c_out=g.C_out,
        band_cin=g.band_cin,
        band_cout=g.band_cout,
        e_act=g.e_act,
        e_out=e_out,
        gather_align=g.gather_align,
        tap_stride=g.tap_stride,
        tap_tiles=g.tap_tiles,
        num_taps=g.num_taps,
        block_h_out=plan.block_h_out,
        block_w_out=plan.block_w_out,
        block_m_tiles=bm,
        block_n_tiles=bn,
        block_k_tiles=bk,
        k_block_taps=plan.k_block_taps,
        k_block_chunk_tiles=chunk,
        num_h_blks=num_h_blks,
        num_w_blks=num_w_blks,
        num_bands=g.num_bands,
        num_n_blocks=num_n_blocks,
        unit_stride=unit_stride,
        num_tap_groups=num_tap_groups,
        chunks_per_tap=chunks_per_tap,
        num_k_blocks=num_k_blocks,
        has_bias=has_bias,
        cache_rows=plan.cache_rows,
        cache_cols=plan.cache_cols,
        k_band_tiles=g.K_band_tiles,
        n_band_tiles=g.N_band_tiles,
        act_tile_bytes=t_act,
        w_tile_bytes=t_w,
        weight_mcast=1 if weight_mcast else 0,
        mcast_units=mcast_units,
        weight_depth=plan.weight_depth,
        weight_prefetch=WEIGHT_MCAST_PREFETCH,
        weight_mcast_stagger=_ngroup_stagger(grid.x) if (n_grouped and WEIGHT_MCAST_N_GROUPS_ROTATE) else 0,
        out_tile_bytes=t_out,
        packer_l1_acc=0 if sfpu else PACKER_L1_ACC,  # the SFPU path spills / reloads its partials itself
        out_subblock_h=sb_h,
        out_subblock_w=sb_w,
        # R2 layout / dtype / activation surface
        cb_input_tiles=CB_INPUT_TILES,
        cb_input_rows=CB_INPUT_ROWS,
        in_tiled=1 if g.tiled else 0,
        in_wt=_cdiv(g.W, 32),
        in_ct=_cdiv(g.C_in, 32),
        in_ct_block=fm.in_ct_block,
        fill_batch=_fill_batch(fm),
        fill_split=int(fill_split),
        cb_split_token=CB_SPLIT_TOKEN,
        fill_share=int(fill_share),
        share_n=num_n_blocks if fill_share else 0,
        share_ready_sem=FILL_SHARE_READY_SEM_ID,
        share_data_sem=FILL_SHARE_DATA_SEM_ID,
        share_rt_base=WRITER_SHARE_RT_BASE,
        fill_tiles_ring=_fill_tiles_ring(fm, plan.cache_rows, plan.cache_cols) if g.tiled else 1,
        fill_rows_ring=_fill_rows_ring(fm),
        in_tile_bytes=fm.t_in,
        out_tiled=1 if out_tiled else 0,
        row_pitch=_cdiv(plan.block_w_out, 32) * 32 if out_tiled else 0,
        out_wt=_cdiv(g.W_out, 32),
        out_ct=_cdiv(g.C_out, 32),
        fuse_relu=1 if fuse_relu else 0,
        pad_mode=PAD_MODE_CODE[padding_mode],
        bank_run=1 if bank_run else 0,
        bank_run_coalesced=1 if bank_run_coalesced else 0,
        weight_resident=int(weight_resident),
        weight_bcast=int(weight_bcast),
        bank_run_piece=max(1, BANK_RUN_PIECE_BYTES // in_page_bytes),
        out_write_batch=_out_write_batch(g, plan.regime, bm, fm) if bank_run else 1,
        tilize_from_window=int(tfw),
        # Required (and only taken) with a single weight slot: see the reader's issue_weight. Elsewhere
        # measured mixed (conv2d-030 +7%, -015 +5%, -047 +4%, -029 +3%, -040 -13%), so the order stays.
        fill_before_weight=int(tfw and plan.weight_depth == 1),
        tfw_window_depth=tfw_window_depth,
        untilize_into_window=int(uiw),
        uiw_progressive=int(uiw_progressive),
        cb_window_stage=CB_WINDOW_STAGE,
        win_pitch=win_pitch,
        win_origin=win_origin,
        rowstream=int(rs is not None),
        rs_a_pages=rs.a_pages if rs is not None else 1,
        zero_im2col_ring=int(plan.regime == "direct" or (out_tiled and g.W_out % 32 != 0)),
        # aten_conv2d NCHW entry (Refinement 1)
        nchw=int(g.nchw),
        cb_phase_scratch=CB_PHASE_SCRATCH,
        cb_phase_in=CB_PHASE_IN,
        cb_phase_out=CB_PHASE_OUT,
        cb_phase_rm=CB_PHASE_RM,
        cb_phase_g=CB_PHASE_G,
        cb_phase_tok_c=CB_PHASE_TOK_C,
        cb_phase_tok_w=CB_PHASE_TOK_W,
        # l1_alias: byte offset of each phase CB inside cb_weight_tiles (ALIAS_NONE: its own allocation), the go token
        phase_alias=int(bool(alias_off)),
        cb_phase_go=CB_PHASE_GO,
        alias_off_in=alias_off.get(CB_PHASE_IN, ALIAS_NONE),
        alias_off_out=alias_off.get(CB_PHASE_OUT, ALIAS_NONE),
        alias_off_rm=alias_off.get(CB_PHASE_RM, ALIAS_NONE),
        alias_off_g=alias_off.get(CB_PHASE_G, ALIAS_NONE),
        nchw_rm_pages=NCHW_RM_PAGES,
        nchw_take_a_sem=NCHW_TAKE_A_SEM_ID,
        nchw_take_c_sem=NCHW_TAKE_C_SEM_ID,
        nchw_in_ring=NCHW_IN_PAGES,
        nchw_out_ring=NCHW_RING_TILES,
        nchw_out_group=NCHW_OUT_GROUP,
        nchw_g_tiles=NCHW_G_TILES,
        nchw_k_in=nchw_k_in,
        nchw_k_out=nchw_k_out,
        nchw_scratch_bytes=0,  # the poll words sit at the start of cb_phase_scratch
        nchw_sem=NCHW_SEM_ID,
        in_ht=_cdiv(g.H, 32),
        out_ht=_cdiv(g.H_out, 32),
        bias_tiles=_cdiv(g.C_out, 32),
        # aten_conv2d float32 (Refinement 4): the SFPU matmul, and the used channel positions of a tap slot
        fp32_sfpu=int(sfpu),
        sfpu_tap_used=max(g.lead) + g.band_cin,
        sfpu_max_q=SFPU_MAX_Q,
    )
    named = list(common.items())

    reader_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct += ttnn.TensorAccessorArgs(weight_tensor).get_compile_time_args()
    reader_ct += (
        ttnn.TensorAccessorArgs(bias_tensor).get_compile_time_args()
        if bias_tensor is not None
        else ttnn.TensorAccessorArgs().get_compile_time_args()
    )
    writer_ct = list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    # TILE-input window fill: the writer reads the fill tiles (input accessor after the output's).
    writer_ct += ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
    writer_ct += ttnn.TensorAccessorArgs(weight_tensor).get_compile_time_args()
    # NCHW entry: the reader reads x (phase A) and the output scratch (phase C), the writer writes the NCHW output.
    nchw_x, nchw_out = nchw_tensors if g.nchw else (None, None)
    reader_ct += (ttnn.TensorAccessorArgs(nchw_x) if g.nchw else ttnn.TensorAccessorArgs()).get_compile_time_args()
    reader_ct += (
        ttnn.TensorAccessorArgs(output_tensor) if g.nchw else ttnn.TensorAccessorArgs()
    ).get_compile_time_args()
    writer_ct += (ttnn.TensorAccessorArgs(nchw_out) if g.nchw else ttnn.TensorAccessorArgs()).get_compile_time_args()
    master = device.worker_core_from_logical_core(assignment[0][0])

    # Per-core runtime args carry only plan-derived values; every buffer address is a common runtime arg of the reader
    # and the writer (buffer_addresses), so a cached descriptor is re-dispatched by patching that one list.
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    wl_cores = [(c.x, c.y) for c in ttnn.corerange_to_cores(all_cores, None, True)]
    for core_idx, (core, first, count) in enumerate(assignment):
        own_row, own_slice = shard.own.get((core.x, core.y), (NO_SHARD, NO_SHARD))
        # reader RT 4..7 (NCHW entry): core index / count (unused since the conversion units are taken dynamically), the
        # grid-barrier core.
        reader_rt[core.x][core.y] = [first, count, own_row, own_slice, core_idx, len(assignment), master.x, master.y]
        # writer RT 4: 1 on the multicast injector (the first core) when it reads the weights.
        wl_injector = 1 if (weight_wl and (core.x, core.y) == wl_cores[0]) else 0
        # writer RT 5..8 (NCHW entry): this core's index / the core count (the split of the output's padding rows), the
        # grid-barrier core.
        wargs = [first, count, own_row, own_slice, wl_injector, core_idx, len(assignment), master.x, master.y]
        assert len(wargs) == WRITER_SHARE_RT_BASE
        if fill_share:
            # writer RT 9..: its band (= n-block, its index in the group), then the virtual NoC (x, y) of every member
            # of its group: the core at the same within-band position in each band.
            band = core.y // group_rows
            assert first % num_n_blocks == band, "a core's first unit names its band's n-block"
            wargs.append(band)
            for b in range(num_n_blocks):
                v = device.worker_core_from_logical_core(ttnn.CoreCoord(core.x, b * group_rows + core.y % group_rows))
                wargs += [v.x, v.y]
        writer_rt[core.x][core.y] = wargs
        compute_rt[core.x][core.y] = [count, first, core_idx, len(assignment)]
    addresses = buffer_addresses(input_tensor, weight_tensor, bias_tensor, output_tensor, nchw_tensors)

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = compute_cfg.math_fidelity
    cfg.fp32_dest_acc_en = fp32_dest
    cfg.math_approx_mode = bool(compute_cfg.math_approx_mode)
    if hasattr(compute_cfg, "dst_full_sync_en"):
        cfg.dst_full_sync_en = bool(compute_cfg.dst_full_sync_en)
    if sfpu:
        # The SFPU matmul's subblock holds q output tiles + q weight tiles in DEST: full sync (8 float32 tiles) gives
        # q = 4, one splat per 4 SFPMADs. Packing is ~1 % of this path, so losing the math / pack overlap costs nothing.
        cfg.dst_full_sync_en = True
    if fp32_dest:
        # cb_matmul_partials is only ever read by copy_tile (the matmul helper's K-block reload and
        # reblock_and_untilize), never by an FPU srcA/srcB consumer, so it may be unpacked straight
        # into fp32 DEST. Without the tag every spill/reload truncates the running K-sum to TF32
        # (measured: fp32 rel-RMS 3-4x stock ttnn.matmul, with a downward ratio bias growing with
        # the number of K-blocks).
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
        modes[CB_MATMUL_PARTIALS] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if sfpu:
            # float32 end to end: every CB compute unpacks goes straight to DEST (no 19-bit SrcA / SrcB). None of them
            # has an FPU consumer on this path: the weight K-tiles (copy_tile -> the SFPU matmul), the TILE-input fill
            # tiles (untilize into the window) and the NCHW phases' tiles (transpose_tile's DEST transpose).
            for cb in SFPU_UNPACK_TO_DEST_CBS:
                modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    # Opt-in per-K-block stage zones (kernels/conv2d_nhwc_common.hpp ConvKBlockZone).
    zone_defines = [("CONV2D_NHWC_KB_ZONES", "1")] if os.environ.get(KB_ZONES_ENV) else []
    zone_defines += [tuple(kv.split("=", 1)) for kv in os.environ.get(DEFINES_ENV, "").split()]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "conv2d_nhwc_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        named_compile_time_args=named,
        runtime_args=reader_rt,
        common_runtime_args=addresses,
        config=ttnn.ReaderConfigDescriptor(),
        defines=zone_defines,
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "conv2d_nhwc_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        named_compile_time_args=named,
        runtime_args=writer_rt,
        common_runtime_args=addresses,
        config=ttnn.WriterConfigDescriptor(),
        defines=zone_defines,
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "conv2d_nhwc_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[],
        named_compile_time_args=named,
        runtime_args=compute_rt,
        config=cfg,
        defines=zone_defines,
    )
    if g.sharded:
        # Zero-copy: the own shard is consumed in place (globally allocated over the input buffer).
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_INPUT_SHARD, input_tensor))
    if weight_wl:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=32 * 16,
                core_ranges=all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_WL_TOKEN, data_format=ttnn.bfloat16, page_size=16)
                ],
            )
        )
    if uiw_progressive:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=2 * 16,
                core_ranges=all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_WINDOW_STAGE, data_format=ttnn.bfloat16, page_size=16)
                ],
            )
        )
    if fill_split:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=SPLIT_TOKEN_PAGES * 16,
                core_ranges=all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_SPLIT_TOKEN, data_format=ttnn.bfloat16, page_size=16)
                ],
            )
        )
    descriptor = ttnn.ProgramDescriptor(cbs=cbs)
    if weight_mcast:
        # Receiver groups = WEIGHT_MCAST_GROUPS row-major bands of the grid (every core holds a unit).
        # Fixed injector = each group's first (top-left) core: NoC0 multicast runs +x/+y, so from the
        # rectangle's origin it fans straight into its group (from the bottom-right corner it wraps the
        # torus through the other rows: conv-002 bm=2 depth 3 measured 711 us vs 685 us).
        # n-grouped: one group (and injector) per n-block, the band of grid rows that owns it.
        cores = ttnn.corerange_to_cores(all_cores, None, True)
        if n_grouped:
            groups = num_n_blocks
        else:
            groups = WEIGHT_MCAST_GROUPS if len(cores) % WEIGHT_MCAST_GROUPS == 0 else 1
        group_size = len(cores) // groups
        if WEIGHT_MCAST_N_GROUPS_ROTATE if n_grouped else WEIGHT_MCAST_ROTATE:
            sender_cfg = ttnn.McastRotatingSenderConfig()
        else:
            sender_cfg = ttnn.McastExplicitFixedSenderConfig([cores[k * group_size] for k in range(groups)])
        w_mcast = ttnn.Mcast(device, ttnn.McastConfig(handshake=True), all_cores, group_size, sender_cfg)
        w_mcast.attach(descriptor, "weight_mcast", [reader], NCHW_SEM_ID + 1 if g.nchw else 0)
    elif weight_bcast:
        # Resident-weight broadcast: one fixed injector (the first core) for the whole receiver set.
        cores = ttnn.corerange_to_cores(all_cores, None, True)
        sender_cfg = ttnn.McastExplicitFixedSenderConfig([cores[0]])
        w_mcast = ttnn.Mcast(device, ttnn.McastConfig(handshake=True), all_cores, len(cores), sender_cfg)
        w_mcast.attach(descriptor, "weight_mcast", [reader], NCHW_SEM_ID + 1 if g.nchw else 0)
    else:
        ttnn.attach_absent_mcast(reader, "weight_mcast")
    if g.nchw:
        sems = list(descriptor.semaphores)
        nchw_ids = (NCHW_SEM_ID, NCHW_TAKE_A_SEM_ID, NCHW_TAKE_C_SEM_ID)
        assert not {s.id for s in sems} & set(nchw_ids), "a weight-multicast semaphore collides with the NCHW ones"
        sems += [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in nchw_ids]
        descriptor.semaphores = sems
    if fill_share:
        sems = list(descriptor.semaphores)
        share_ids = (FILL_SHARE_READY_SEM_ID, FILL_SHARE_DATA_SEM_ID)
        assert not {s.id for s in sems} & set(share_ids), "a semaphore collides with the shared-fill ones"
        sems += [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in share_ids]
        descriptor.semaphores = sems
    descriptor.kernels = [reader, writer, compute]  # ADDRESS_KERNELS indexes this order
    return descriptor


# The main path's kernels that read the buffer addresses (descriptor.kernels order above: reader, writer, compute).
ADDRESS_KERNELS = (0, 1)


def buffer_addresses(input_tensor, weight_tensor, bias_tensor, output_tensor, nchw_tensors=None):
    """The reader's and the writer's common runtime args (kernels/conv2d_nhwc_common.hpp ADDR_*): every buffer address
    of the main-path program, in that order. nchw_tensors: aten_conv2d's (x, out) (NCHW entry) or None."""
    nchw_x, nchw_out = nchw_tensors if nchw_tensors is not None else (None, None)
    return [
        input_tensor.buffer_address(),
        weight_tensor.buffer_address(),
        bias_tensor.buffer_address() if bias_tensor is not None else 0,
        output_tensor.buffer_address(),
        nchw_x.buffer_address() if nchw_x is not None else 0,
        nchw_out.buffer_address() if nchw_out is not None else 0,
    ]


def set_buffer_addresses(descriptor, addresses):
    """Re-point a main-path descriptor (create_program_descriptor, not the block2d one) at new buffers: the program's
    only per-call values. `descriptor.kernels` yields references into the descriptor's own kernels, so this patches it
    in place (two short lists) instead of rebuilding a per-core argument table."""
    kernels = descriptor.kernels
    for k in ADDRESS_KERNELS:
        kernels[k].common_runtime_args = addresses

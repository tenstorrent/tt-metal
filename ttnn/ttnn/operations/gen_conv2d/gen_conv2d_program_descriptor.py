# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_conv2d — ProgramDescriptor builder.

Implements op_design.md §Blocking Model on the host:
  * regime selection R1 (window cache) / R2 (direct gather), with the
    TT_GEN_CONV2D_FORCE_REGIME=direct test hook read on every call;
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

import ttnn

from .gen_conv2d import window_dtype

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
# Lamp L1: accumulate K-blocks in L1 with the packer instead of software spill/reload (lossless:
# fp32 partials accumulate in fp32). The compute kernel disarms the packer's L1 acc before every
# non-matmul pack (the helper leaves it armed after a spill, which corrupted the next K-block's
# tilize when this was first tried). 0 = software spill/reload (UnpackToDestFp32 reload).
PACKER_L1_ACC = 1
# Fused activation -> kernel code (kernels/gen_conv2d_activation.hpp SfpuAct); relu is the packer ReLU (0 here).
SFPU_ACTIVATIONS = {
    None: 0,
    "relu": 0,
    "silu": 1,
    "gelu": 2,
    "sigmoid": 3,
    "tanh": 4,
    "sqrt": 5,
    "relu6": 6,
    "hardsigmoid": 7,
    "exp": 8,
    "log": 9,
    "abs": 10,
    "sign": 11,
    "recip": 12,
    "rsqrt": 13,
    "gelu_tanh": 14,
}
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
WINDOW_STAGING_DEPTH = 2  # alternating halves: DRAM bank runs into one while the other drains
WINDOW_STAGING_TARGET_BYTES = 16 * 1024  # per half; sets window_staging_px (bank-run length)
WINDOW_STAGING_MAX_RUN = 8  # pages per bank run cap
# Refinement 6: bank-run pointwise gather + write (kernels/gen_conv2d_common.hpp bank_group). For a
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
# Share of the allocatable worker L1 the CB set may use (headroom for anything
# else resident in L1 alongside the program). Capped by the L1 the device really leaves free
# (free_cb_l1_bytes, Refinement 9); every plan the op was tuned on fits under this share.
L1_BUDGET_FRACTION = 0.85


class L1PlanError(RuntimeError):
    """No block extents fit the L1 budget (raised on the host, before any dispatch)."""


FORCE_REGIME_ENV = "TT_GEN_CONV2D_FORCE_REGIME"
KB_ZONES_ENV = "TT_GEN_CONV2D_KB_ZONES"  # perf: enable the per-K-block device-profiler zones
LOG_PLAN_ENV = "TT_GEN_CONV2D_LOG_PLAN"  # debug: print the solved plan per call
FORCE_NARROW_ENV = "TT_GEN_CONV2D_FORCE_NARROW"  # debug: plan with the narrow-block fallback only
FORCE_COMPACT_ENV = "TT_GEN_CONV2D_FORCE_COMPACT"  # debug: plan with the dilation-compact window only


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
    [N*H*W_tiles*32, C] view, or of the flat [N*H*W, C] view for g.in_flat / channel tiles) and the
    page is one tile."""
    if not g.sharded:
        return ShardMap(own={})
    spec = input_tensor.memory_config().shard_spec
    shard_px, shard_ch = int(spec.shape[0]), int(spec.shape[1])
    if g.tiled:
        shard_px, shard_ch = shard_px // 32, shard_ch // 32
        num_slices = _cdiv(_cdiv(g.C_in, 32), shard_ch)
        tile_rows = _cdiv(g.N * g.H * g.W, 32) if g.in_flat else g.N * g.H * _cdiv(g.W, 32)
        num_rows = _cdiv(tile_rows, shard_px)
    else:
        num_slices = _cdiv(g.C_in, shard_ch)
        num_rows = _cdiv(g.N * g.H * g.W, shard_px)
    own = {}
    ml = input_tensor.memory_config().memory_layout
    # COL_MAJOR orientation: the grid's roles of rows and columns swap (BLOCK: pixel-row shards along x,
    # channel slices along y; HEIGHT / WIDTH: shards over the cores in column-major order).
    row_wise = spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
    if ml == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        start = spec.grid.bounding_box().start
        for core in ttnn.corerange_to_cores(spec.grid, None, True):
            row, sl = core.y - start.y, core.x - start.x
            if not row_wise:
                row, sl = sl, row
            if row < num_rows and sl < num_slices:
                own[(core.x, core.y)] = (row, sl)
    elif ml == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        # HEIGHT_SHARDED (R7) = the one-column instance: one channel slice holding every channel,
        # pixel-row shards over the grid cores in row-major order.
        assert num_slices == 1
        for row, core in enumerate(ttnn.corerange_to_cores(spec.grid, None, row_wise)):
            if row < num_rows:
                own[(core.x, core.y)] = (row, 0)
    else:  # WIDTH_SHARDED: one pixel-row shard, slices over the grid cores in row-major order
        assert num_rows == 1
        for sl, core in enumerate(ttnn.corerange_to_cores(spec.grid, None, row_wise)):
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
    shallow_fill: bool = False  # L1 fallback (Refinement 9): TILE-fill rings of one batch each


def _block_m(g, bh, bw, out_tiled):
    """M tiles of a (bh x bw) output block. TILE output uses the row-pitch map: every block row
    starts a fresh matmul tile-row so each matmul tile-row is one output tile-row. Flat TILE output
    (g.out_flat) uses the flat map over whole output rows; where blocks start mid-tile (_out_lead) their
    matmul rows begin at the start's row in its output tile (lead < 32), so a block spans up to 31 rows more."""
    if out_tiled and not g.out_flat:
        return bh * _cdiv(bw, 32)
    return _cdiv(bh * bw + (31 if _out_lead(g) else 0), 32)


def _flat_tiles(tiled, shape, n, h, w):
    """The native flattened [1, 1, n*h*w, C] TILE form whose tiles pack pixels of different image rows
    (w % 32 != 0, n*h > 1); otherwise its pages are the 4-D [n, h, w, C] tensor's."""
    return bool(tiled and [int(d) for d in shape][:3] != [n, h, w] and w % 32 != 0 and n * h > 1)


def flat_output_alignable(g):
    """Flat TILE output: every image starts at a 32-aligned flat pixel, so blocks of whole output rows
    (bh a multiple of _flat_rows, or the whole image) never share an output tile."""
    return g.N == 1 or (g.H_out * g.W_out) % 32 == 0


def _out_lead(g):
    """Flat TILE output whose images start mid-tile (Refinement 8b): matmul row = lead + local pixel, lead =
    the block's flat start % 32; the writer stores a block's first / last output tile by its own row range."""
    return g.out_flat and (g.out_lead or not flat_output_alignable(g))


def _flat_rows(g):
    """Output rows per 32-aligned run of flat pixels (1 with the lead map: any whole-row start)."""
    return 1 if _out_lead(g) else 32 // math.gcd(g.W_out, 32)


def _in_ct_block(g):
    """TILE input: input channel tiles covering one band (max over bands, a single fixed width)."""
    best = 1
    for b in range(g.num_bands):
        c_lo = b * g.band_cin
        vcin = min(g.band_cin, g.C_in - c_lo)
        best = max(best, (c_lo + vcin - 1) // 32 - c_lo // 32 + 1)
    return best


def _k_split(g, block_k):
    """block_k_tiles -> (k_block_taps, k_block_chunk_tiles)."""
    if g.tap_tiles <= block_k:
        return min(g.num_taps, block_k // g.tap_tiles), g.tap_tiles
    return 1, block_k


def _tap_span(b, s):
    """Window rows / columns one kernel tap reads for a block of b output pixels at stride s."""
    return (b - 1) * s + 1


def _cache_extent(g, bh, bw):
    """Window rows x columns of a (bh x bw) block: the dilated footprint, or (g.compact) the kH x kW tap
    spans of the dilation-compact window (gen_conv2d_common.hpp c_win_compact)."""
    if g.compact:
        return g.kH * _tap_span(bh, g.s_h), g.kW * _tap_span(bw, g.s_w)
    rows = (bh - 1) * g.s_h + (g.kH - 1) * g.d_h + 1
    cols = (bw - 1) * g.s_w + (g.kW - 1) * g.d_w + 1
    return rows, cols


def _fill_image_cols(g, cols):
    """Image columns a window row of `cols` window columns spans (compact: the taps' dilated spread)."""
    return (g.kW - 1) * g.d_w + cols // g.kW if g.compact else cols


def compact_applies(g):
    """Dilation-compact window (Refinement 10a): a dilated kernel, so one-pixel blocks' taps share no pixels."""
    return g.d_h > 1 or g.d_w > 1


def _tile_fill(g):
    """The window fill reads whole input tiles (4-D TILE input, plain window): its cost is tile-granular."""
    return bool(g.tiled and not g.in_flat and not g.compact)


def _fill_tiles_total(g, bh, bw):
    """TILE-input window fill: input tiles every (m_block, band) fill reads, summed over the whole output.
    A fill reads each in-image window row's whole input tiles: the 32-column tile-columns its columns
    span (x the band's channel tiles); padding rows / columns are not read."""
    rows = 0
    for h0 in range(0, g.H_out, bh):
        vh = min(bh, g.H_out - h0)
        ih = h0 * g.s_h - g.pt
        rows += max(0, min(g.H, ih + (vh - 1) * g.s_h + (g.kH - 1) * g.d_h + 1) - max(0, ih))
    tcols = 0
    for w0 in range(0, g.W_out, bw):
        vw = min(bw, g.W_out - w0)
        iw = w0 * g.s_w - g.pl
        lo, hi = max(0, iw), min(g.W, iw + (vw - 1) * g.s_w + (g.kW - 1) * g.d_w + 1)
        tcols += (hi - 1) // 32 - lo // 32 + 1 if hi > lo else 0
    return g.N * rows * tcols * g.num_bands * _in_ct_block(g)


def _spatial_shapes(g, regime, block_m):
    """Step 3 of the extent selection: candidate (block_h_out, block_w_out) for a target block_m: the
    fewest window pixels per output pixel, plus (TILE-input fill) the fewest input tiles the fills read."""
    px = 32 * block_m
    if g.out_flat:  # whole output rows, a block start every _flat_rows rows (or the whole image)
        rr = _flat_rows(g)
        bh = max(rr, px // g.W_out // rr * rr)
        return [(min(bh, g.H_out), g.W_out)]
    if regime == "tiles":  # whole input tile-rows: bw is a multiple of 32 (W_out % 32 == 0)
        bw = min(g.W_out, px)
        return [(max(1, min(g.H_out, px // bw)), bw)]
    if regime == "direct":
        bw = min(g.W_out, px)
        bh = max(1, min(g.H_out, px // bw))
        return [(bh, bw)]
    cands = []
    if g.W_out <= px:
        cands.append(g.W_out)
    c = 1
    while 32 * c < g.W_out and c <= block_m:
        cands.append(32 * c)
        c += 1
    if not cands:
        cands.append(min(g.W_out, 32))
    best, best_tile = None, None
    for bw in cands:
        bh = max(1, min(g.H_out, px // bw))
        rows, cols = _cache_extent(g, bh, bw)
        npx = bh * bw
        key = (rows * cols / npx, -npx)
        if best is None or key < best[0]:
            best = (key, bh, bw)
        if _tile_fill(g):  # whole input tiles per fill: the tile-columns a block's window spans, not its pixels
            tkey = (_fill_tiles_total(g, bh, bw), -npx)
            if best_tile is None or tkey < best_tile[0]:
                best_tile = (tkey, bh, bw)
    shapes = [(best[1], best[2])]
    if best_tile is not None and (best_tile[1], best_tile[2]) != shapes[0]:
        shapes.append((best_tile[1], best_tile[2]))
    return shapes


def _narrow_widths(g, out_tiled):
    """Narrow-block fallback (Refinement 10): output blocks of ONE output row and bw <= W_out pixels, so the
    window holds (kH-1)*d_h+1 rows x (bw-1)*s_w+(kW-1)*d_w+1 columns instead of whole image rows (patchify
    kernels, wide images, wide channels). One output row of a flat TILE output is a contiguous flat range:
    the lead map stores it (its first / last tile by row range). Widths: whole tile multiples, then halving;
    a 4-D TILE output with W_out % 32 != 0 (per-row tiles, no flat map) only takes tile multiples."""
    ws = {g.W_out}
    ws.update(32 * c for c in range(1, _cdiv(g.W_out, 32)))
    b = 16 if (not out_tiled or g.out_flat) else 0
    while b >= 1:
        ws.add(b)
        b //= 2
    if g.compact:  # a tap's span of block columns stays within one dilation step (taps share no pixels)
        ws = {w for w in ws if _tap_span(w, g.s_w) <= g.d_w}
    return sorted((w for w in ws if w <= g.W_out), reverse=True)


def _weight_mcast_cfg(swap):
    """Weight multicast config on the reader's NoC (the adapter requires it to match the kernel's NoC)."""
    c = ttnn.McastConfig(handshake=True)
    if swap:
        c.noc = ttnn.NOC.NOC_1
    return c


def _fill_batch(fm):
    """TILE-input fill: in_ct_block-tile blocks per reader / compute hand-off (FILL_BATCH_TILES)."""
    return max(1, FILL_BATCH_TILES // fm.in_ct_block)


def _fill_rows_ring(fm):
    return (1 if fm.shallow_fill else FILL_RING_BATCHES) * _fill_batch(fm)


def _fill_tiles_ring(g, fm, cache_rows, cache_cols):
    """cb_input_tiles blocks: a whole fill (window rows x input tile-columns its columns can span),
    capped at FILL_TILES_RING_MAX_BYTES, never below one batch."""
    if fm.shallow_fill:
        return _fill_batch(fm)
    whole = cache_rows * (_cdiv(_fill_image_cols(g, cache_cols) - 1, 32) + 1)
    cap = max(1, FILL_TILES_RING_MAX_BYTES // (fm.in_ct_block * fm.t_in))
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
    rows_aligned = (out_tiled and not g.out_flat) or (plan.block_w_out % 32 == 0 and g.W_out % 32 == 0)
    return bool(plan.regime == "window" and not g.compact and g.tap_stride % 32 == 0 and rows_aligned)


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
    """RsPlan when rowstream applies and fits the budget, else None (the K-blocked plan is kept)."""
    if not _tfw_applies(g, plan, out_tiled, 0) or not fm.fp32_dest or g.num_bands != 1:
        return None
    if _rowstream_carved_out(g, kblocked, has_bias, num_cores):
        return None
    K, bn = g.K_band_tiles, g.N_band_tiles
    cand = replace(
        plan,
        block_n_tiles=bn,
        block_m_tiles=_block_m(g, plan.block_h_out, plan.block_w_out, out_tiled),
        k_block_taps=g.num_taps,
        k_block_chunk_tiles=g.tap_tiles,
        block_k_tiles=K,
        weight_mcast=False,
        weight_depth=1,
    )
    layout = _cb_layout(g, cand.regime, cand.block_h_out, cand.block_w_out, bn, K, has_bias, fm, num_banks, 1)
    cand = replace(cand, l1_bytes=sum(p * n for p, n in layout.values()))
    rs = RsPlan(cand, _rs_a_pages(g, cand, has_bias))
    _rs_layout_adjust(g, layout, rs, fm, _a_bf8(g, fm, in_dtype), has_bias)
    _tfw_window_cbs(g, cand, padding_mode, layout, budget)
    if sum(p * n for p, n in layout.values()) > budget:
        if os.environ.get(LOG_PLAN_ENV):
            print(f"gen_conv2d rowstream: inexpressible (L1 {sum(p * n for p, n in layout.values())} > {budget})")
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
    if not (g.tiled and not g.in_flat and g.num_bands == 1 and _in_ct_block(g) * 32 == g.tap_stride):
        return False
    if padding_mode == "zeros":
        return True
    if padding_mode not in ("reflect", "replicate"):
        return False
    return _uiw_mapped_cols_in_window(g, plan, padding_mode == "reflect")


@dataclass(frozen=True)
class TfwWindow:
    depth: int
    uiw: bool
    pitch: int  # window row pitch, slots
    origin: int  # window row origin, slots


def _tfw_window_cbs(g, plan, padding_mode, layout, budget, depth=None, uiw_limit=None):
    """tilize_from_window's CBs, in place on a _cb_layout: cb_im2col_rows out, whole-window pages in
    (untilize_into_window: rows at pitch cache_cols + 31 from slot 31, cb_input_rows a one-page token).
    Two pages when they fit the budget (depth=None), else one; or the given depth. Shared by the
    descriptor and _fullk_plan, so both budget the same window.
    uiw_limit (Refinement 9): untilize_into_window only while its one-page CB set fits this many bytes;
    else the plain window (pitch cache_cols, the cb_input_rows ring), whose footprint is the solved one
    minus cb_im2col_rows. None = whenever it applies (the plan probes of _fullk_plan / _rowstream_plan)."""
    layout.pop(CB_IM2COL_ROWS)
    uiw = _uiw_applies(g, plan, padding_mode)
    if uiw and uiw_limit is not None:
        uiw_layout = dict(layout)
        uiw_layout[CB_INPUT_ROWS] = (layout[CB_INPUT_ROWS][0], 1)
        uiw_layout[CB_WINDOW_CACHE] = (_tfw_window_bytes(g, plan, True), 1)
        uiw = sum(p * n for p, n in uiw_layout.values()) <= uiw_limit
    pitch, origin = (plan.cache_cols + UIW_ORIGIN, UIW_ORIGIN) if uiw else (plan.cache_cols, 0)
    window_bytes = _tfw_window_bytes(g, plan, uiw)
    if uiw:
        layout[CB_INPUT_ROWS] = (layout[CB_INPUT_ROWS][0], 1)  # compute (pack) -> reader token per fill
    rest = sum(p * n for k, (p, n) in layout.items() if k != CB_WINDOW_CACHE)
    if depth is None:
        depth = TFW_WINDOW_DEPTH if rest + TFW_WINDOW_DEPTH * window_bytes <= budget else 1
    layout[CB_WINDOW_CACHE] = (window_bytes, depth)
    return TfwWindow(depth, uiw, pitch, origin)


def _tfw_window_bytes(g, plan, uiw):
    """One whole-window page: cache_rows rows at the window pitch (+ the untilize_into_window origin)."""
    pitch, origin = (plan.cache_cols + UIW_ORIGIN, UIW_ORIGIN) if uiw else (plan.cache_cols, 0)
    return (plan.cache_rows * pitch + origin) * g.tap_stride * g.e_act


def _cb_layout(g, regime, bh, bw, block_n, block_k, has_bias, fm, num_banks, weight_depth=WEIGHT_DEPTH):
    """Single source of truth for every CB's (page_size, num_pages), keyed by CB index.

    Both the extent solve (via `_l1_total`, the l1_ledger.md closed-form total) and the
    program descriptor's CB allocation read this one function, so a knob change (block
    extent, buffer depth, staging size) lands in exactly one place.
    """
    t_act, t_w, t_p, t_out = fm.t_act, fm.t_w, fm.t_p, fm.t_out
    taps, chunk = _k_split(g, block_k)
    bk = taps * chunk
    bm = _block_m(g, bh, bw, fm.out_tiled)
    slot = g.tap_stride * g.e_act
    # RM output: reblock_and_untilize pushes one tile-row (block_n tiles) at a time. TILE output: the
    # TileRowMajor matmul pushes one subblock row group (out_subblock_h tile-rows) at a time.
    out_group = _subblock(bm, block_n, fm.fp32_dest)[0] if fm.out_tiled else _out_write_batch(g, regime, bm, fm)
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
        rows, cols = _cache_extent(g, bh, bw)
        layout[CB_WINDOW_CACHE] = (slot, WINDOW_CACHE_DEPTH * rows * cols)
        if fm.in_tiled:
            layout[CB_INPUT_TILES] = (fm.t_in, _fill_tiles_ring(g, fm, rows, cols) * fm.in_ct_block)
            layout[CB_INPUT_ROWS] = (t_act, _fill_rows_ring(fm) * fm.in_ct_block)
        elif not g.sharded and not g.in_l1_interleaved:  # sharded / L1: slots are filled straight from L1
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
FILL_TILE_COST = (
    8.0  # per TILE-input fill tile: NoC read + untilize (zones: ~85 ns / fill tile vs 12.6 ns / tile-matmul)
)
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
OUT_TAIL_BYTES_PER_UNIT = 2048.0


def _candidates_m(m_cap):
    out, v = [], 1
    while v <= m_cap:
        out.append(v)
        v = v + 1 if v < 16 else int(v * 1.15) + 1
    if m_cap not in out:
        out.append(m_cap)
    return out


def _candidates_k(g):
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


def _act_bytes(g, regime, bh, bw, bm, m_blocks, units, t_in=0):
    """Activation bytes the gather pulls: one window fill per (m_block, band) (R1, reused across the
    m-block's n-block units), or the full K-wide gather of every unit's pixels (R2)."""
    if regime == "window":
        rows, cols = _cache_extent(g, bh, bw)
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
    act = _act_bytes(g, plan.regime, plan.block_h_out, plan.block_w_out, plan.block_m_tiles, m_blocks, units, fm.t_in)
    out_bytes = g.N * g.H_out * g.W_out * g.num_bands * g.band_cout * fm.t_out // 1024
    return w_bytes > act + out_bytes


def _solve(g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, mcast=False, k_cands=None):
    """op_design.md §Extent selection: coarsest L1-feasible (block_m, block_n, block_k) by cost.

    mcast=False: the per-core weight re-read model (every plan). mcast=True: only plans the R4 weight
    multicast applies to, priced with the multicast's own terms (see UNIT_OVERHEAD_COST)."""
    fp32_dest = fm.fp32_dest
    m_tiles_total = g.N * _cdiv(g.H_out * g.W_out, 32)
    m_cap = max(1, _cdiv(m_tiles_total * g.num_bands, num_cores))  # one unit per core at most
    k_real = g.K_band_tiles + has_bias
    bn_cands = sorted({_cdiv(g.N_band_tiles, d) for d in range(1, g.N_band_tiles + 1)})
    if g.narrow:
        shapes = [(1, bw) for bw in _narrow_widths(g, fm.out_tiled)]
    else:
        shapes = list(dict.fromkeys(sh for bm in _candidates_m(m_cap) for sh in _spatial_shapes(g, regime, bm)))
    best = None
    for bh, bw in shapes:
        bm = _block_m(g, bh, bw, fm.out_tiled)
        m_blocks = g.N * _cdiv(g.H_out, bh) * _cdiv(g.W_out, bw)
        per_fill = (
            _fill_tiles_total(g, bh, bw) / (m_blocks * g.num_bands) if regime == "window" and _tile_fill(g) else 0
        )

        def fill_cost(upc, nnb):
            # TILE-input fill: each (m_block, band) fill's whole input tiles are read (NoC) and untilized
            # (compute), shared by its n-block units (a core's units are n-block fastest).
            return (_cdiv(upc, nnb) + (nnb > 1)) * per_fill * FILL_TILE_COST

        for bn in bn_cands:
            nnb = _cdiv(g.N_band_tiles, bn)
            units = m_blocks * g.num_bands * nnb
            upc = _cdiv(units, num_cores)
            sb_h, sb_w = _subblock(bm, bn, fp32_dest)
            for bk in k_cands or _candidates_k(g):
                for depth in WEIGHT_MCAST_DEPTHS if mcast else (WEIGHT_DEPTH,):
                    l1 = _l1_total(g, regime, bh, bw, bn, bk, has_bias, fm, num_banks, depth)
                    if l1 > budget:
                        continue
                    taps, chunk = _k_split(g, bk)
                    bk_eff = taps * chunk
                    nkb = _cdiv(g.num_taps, taps) * _cdiv(g.tap_tiles, chunk) + has_bias
                    mm = bm * bn * k_real * fidelity_phases * (1.0 + 1.0 / (sb_h * sb_w))
                    tz = 0.0 if regime == "tiles" else nkb * bm * bk_eff * TILIZE_COST
                    spill = (nkb - 1) * bm * bn * SPILL_COST * (FP32_SPILL_FACTOR if fp32_dest else 1.0)
                    unt = bm * bn * UNTILIZE_COST
                    if mcast:
                        if not _weight_mcast_applies(g, units, nnb, num_cores, upc * nkb * bk_eff * bn * fm.t_w):
                            continue
                        # Lockstep: every weight step costs max(compute, delivery) (see MCAST_BYTES_PER_UNIT).
                        step_compute = (mm + tz + spill) / nkb + MCAST_STEP_COST
                        step_compute += MCAST_SHALLOW_STALL if depth <= WEIGHT_DEPTH else 0.0
                        step_delivery = MCAST_STEP_LATENCY + bk_eff * bn * fm.t_w / MCAST_BYTES_PER_UNIT
                        compute = upc * (nkb * max(step_compute, step_delivery) + unt + UNIT_OVERHEAD_COST)
                        act = _act_bytes(g, regime, bh, bw, bm, m_blocks, units, fm.t_in)
                        dram = (act + upc * nkb * bk_eff * bn * fm.t_w) / DRAM_BYTES_PER_UNIT  # weights read once
                        tail = num_cores * bm * bn * fm.t_out / OUT_TAIL_BYTES_PER_UNIT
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
                    compute += fill_cost(upc, nnb)
                    if per_fill and not mcast:
                        # The per-unit pipeline fill + drain the mcast model already prices (UNIT_OVERHEAD_COST):
                        # a TILE-input fill is a fill + untilize per unit, not overlapped with its own compute.
                        compute += upc * UNIT_OVERHEAD_COST
                    cost = max(compute, dram) + 0.25 * min(compute, dram) + tail
                    key = (cost, -bm * bn * bk_eff, depth)
                    if best is None or key < best[0]:
                        best = (key, bh, bw, bn, bk_eff, depth)
    if best is None:
        if os.environ.get(LOG_PLAN_ENV) and shapes:
            bh, bw = min(shapes, key=lambda sh: sh[0] * sh[1])
            lay = _cb_layout(g, regime, bh, bw, 1, min(_candidates_k(g)), has_bias, fm, num_banks)
            print(f"gen_conv2d solve: no {regime} plan <= {budget} B; smallest {bh}x{bw} block: {lay}")
        return None
    _, bh, bw, block_n, block_k, depth = best
    taps, chunk = _k_split(g, block_k)
    rows, cols = _cache_extent(g, bh, bw)
    return Plan(
        regime=regime,
        block_h_out=bh,
        block_w_out=bw,
        block_m_tiles=_block_m(g, bh, bw, fm.out_tiled),
        block_n_tiles=block_n,
        k_block_taps=taps,
        k_block_chunk_tiles=chunk,
        block_k_tiles=taps * chunk,
        cache_rows=rows,
        cache_cols=cols,
        l1_bytes=_l1_total(g, regime, bh, bw, block_n, block_k, has_bias, fm, num_banks, depth),
        weight_mcast=mcast,
        weight_depth=depth,
    )


def _solve_with_mcast(g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks):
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
    if plan is not None and WEIGHT_MCAST and _weight_dominated(g, plan, has_bias, fm, num_cores):
        mplan = _solve(g, regime, num_cores, budget, has_bias, fm, fidelity_phases, num_banks, mcast=True)
        if mplan is not None:
            return mplan
    return plan


def _tile_direct_applies(g, has_bias, fm):
    """Refinement 7 regime "tiles": a 1x1 / stride-1 / unpadded conv on TILE input with TILE output,
    32-aligned W and C_in, one band, no bias — every output tile-row's A tiles are input tiles."""
    return bool(
        TILE_DIRECT
        and g.tiled
        and fm.out_tiled
        and (g.kH, g.kW, g.s_h, g.s_w) == (1, 1, 1, 1)
        and (g.pt, g.pb, g.pl, g.pr) == (0, 0, 0, 0)
        and g.num_bands == 1
        and not has_bias
        and g.C_in % 32 == 0
        and g.W % 32 == 0
    )


def select_plan(g, num_cores, budget, has_bias, fm, fidelity_phases, num_banks):
    """Regime-selection function (op_design.md §Regimes) + extent solve."""
    overlap = (g.kH - 1) * g.d_h >= g.s_h or (g.kW - 1) * g.d_w >= g.s_w
    forced = os.environ.get(FORCE_REGIME_ENV, "").strip().lower()
    if _tile_direct_applies(g, has_bias, fm):
        plan = _solve_with_mcast(g, "tiles", num_cores, budget, has_bias, fm, fidelity_phases, num_banks)
        if plan is not None:
            return plan
    if g.sharded or g.tiled:
        # Channel-sliced shards: the window fill is the one place that assembles a pixel's full C_in
        # from its per-core channel slices (the row gather), so the sharded path is always R1.
        # TILE input (R12): pixels exist only after the on-device untilize, which feeds the window.
        plan = _solve_with_mcast(g, "window", num_cores, budget, has_bias, fm, fidelity_phases, num_banks)
        if plan is None:
            raise L1PlanError("gen_conv2d: no window block extents fit the L1 budget (sharded / TILE input)")
        return plan
    if overlap and forced != "direct":
        min_bw = min(g.W_out, 32)
        min_fp = _l1_total(g, "window", 1, min_bw, 1, min(g.K_band_tiles, 4), has_bias, fm, num_banks)
        if min_fp <= budget:
            plan = _solve_with_mcast(g, "window", num_cores, budget, has_bias, fm, fidelity_phases, num_banks)
            if plan is not None:
                return plan
    plan = _solve_with_mcast(g, "direct", num_cores, budget, has_bias, fm, fidelity_phases, num_banks)
    if plan is None:
        raise L1PlanError("gen_conv2d: no block extents fit the L1 budget")
    return plan


def _out_page_ch(g, out_tensor):
    """Channels per ROW_MAJOR output page: a shard's width when the output is sharded along channels
    (BLOCK / WIDTH: a row of C_out spans several pages on different cores), else the whole row."""
    mc = out_tensor.memory_config()
    if (
        out_tensor.layout == ttnn.ROW_MAJOR_LAYOUT
        and mc.is_sharded()
        and mc.memory_layout != (ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
    ):
        return min(int(mc.shard_spec.shape[1]), g.C_out)
    return g.C_out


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


def _partials_dtype(fp32_dest):
    return ttnn.float32 if fp32_dest else ttnn.bfloat16


# padding_mode -> kernel pad_mode code (kernels/gen_conv2d_common.hpp PAD_*)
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
    if not plan.weight_mcast or rs is not None:
        return None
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
# 20.6 -> 15.3. Kernels: kernels/gen_conv2d_b2d_{reader,writer,compute}.cpp.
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


def _block2d_program(g, bp, input_tensor, weight_tensor, output_tensor, compute_cfg, activation):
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
        print(f"gen_conv2d plan: block2d grid {nx}x{ny} sm={sm} sk={sk} kt={kt} N={n_tiles} n_parts={n_parts}")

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
        ("fuse_relu", int(activation == "relu")),
        ("sfpu_act", SFPU_ACTIVATIONS[activation]),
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
        kernel_source=str(KERNEL_DIR / "gen_conv2d_b2d_reader.cpp"),
        core_ranges=cores,
        compile_time_args=list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()),
        named_compile_time_args=named,
        runtime_args=reader_rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_conv2d_b2d_writer.cpp"),
        core_ranges=cores,
        compile_time_args=list(ttnn.TensorAccessorArgs(weight_tensor).get_compile_time_args()),
        named_compile_time_args=named,
        runtime_args=writer_rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_conv2d_b2d_compute.cpp"),
        core_ranges=cores,
        compile_time_args=[],
        named_compile_time_args=named,
        runtime_args=compute_rt,
        config=cfg,
    )
    sems = [ttnn.SemaphoreDescriptor(id=B2D_SEM_W, core_ranges=cores, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)


def free_cb_l1_bytes(device):
    """L1 bytes the device leaves free for this program's CBs right now: the CB region starts at the L1
    allocator base and must end below the lowest L1 buffer allocated (lock-step L1 banks: sharded inputs /
    outputs and any other L1 tensor; the allocator places them top-down), within the L1 bank (which
    excludes the L1_SMALL region)."""
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    lowest = int(view.total_bytes_per_bank)
    for block in view.block_table:
        if block["allocated"] == "yes":
            lowest = min(lowest, int(block["address"]))
    return lowest


def cb_l1_bytes(cbs):
    """Bytes of the static CB region a descriptor's CB set takes (each CB at its aligned address; CBs over a
    tensor's own buffer, e.g. the zero-copy input shard, take none)."""
    return sum(_cdiv(cb.total_size, CB_ADDR_ALIGN) * CB_ADDR_ALIGN for cb in cbs if not cb.has_buffer())


CB_ADDR_ALIGN = 32  # >= the L1 alignment the program's CB allocator rounds each CB address to
# Re-plan step when a plan's CB set does not fit the free L1: the budget drops by the overshoot and by at
# least this share of itself, so the fallback walk (fewer resident weight blocks, shallower buffers, smaller
# blocks: whatever the solve picks under the smaller budget) takes a bounded number of host-only re-plans.
L1_REPLAN_MIN_STEP = 1 / 16


def create_program_descriptor(
    g, input_tensor, weight_tensor, bias_tensor, output_tensor, compute_cfg, activation=None, padding_mode="zeros"
):
    """The program for the L1 the device leaves free (Refinement 9). The budget is the fixed share of the
    worker L1 every plan was tuned on, capped by `free_cb_l1_bytes`; the descriptor's whole CB set
    (`cb_l1_bytes`: every CB it creates, with its real page size and depth) is checked against the free L1,
    and a plan that does not fit is re-solved under a smaller budget until one fits. All host-side: when
    none fits, a clear error is raised before anything is dispatched."""
    free = free_cb_l1_bytes(input_tensor.device())
    used = None
    # Fallback order: the regular plan under ever smaller budgets; then the TILE-input fill rings at one
    # batch each (only an input the window fill untilizes has them); then, for a flat TILE output, the lead
    # map (blocks of one output row instead of 32-pixel-aligned row groups); last, narrow blocks (one output
    # row, part of its width: the window then spans a few kernel widths, not the whole image row; Refinement
    # 10); each under the same walk.
    out_flat = _flat_tiles(output_tensor.layout == ttnn.TILE_LAYOUT, output_tensor.shape, g.N, g.H_out, g.W_out)
    fallbacks = [(False, False, False)]
    if g.tiled:
        fallbacks.append((True, False, False))
    if out_flat and flat_output_alignable(g):
        fallbacks += [(False, True, False), (True, True, False)] if g.tiled else [(False, True, False)]
    narrow_lead = out_flat or (output_tensor.layout == ttnn.TILE_LAYOUT and g.W_out % 32 == 0)
    fallbacks = [f + (False,) for f in fallbacks]
    fallbacks += [(False, narrow_lead, True, False)] + ([(True, narrow_lead, True, False)] if g.tiled else [])
    # Refinement 10a: narrow blocks over the dilation-compact window (a dilated window that exceeds L1 even
    # for one output pixel: it then holds kH x kW tap spans, not the (kH-1)d_h+1 x (kW-1)d_w+1 footprint).
    if compact_applies(g):
        fallbacks += [(False, narrow_lead, True, True)] + ([(True, narrow_lead, True, True)] if g.tiled else [])
    if os.environ.get(FORCE_NARROW_ENV):
        fallbacks = [f for f in fallbacks if f[2]]
    if os.environ.get(FORCE_COMPACT_ENV):
        fallbacks = [f for f in fallbacks if f[3]]
    for shallow_fill, out_lead, narrow, compact in fallbacks:
        budget = min(int(ttnn.get_max_worker_l1_unreserved_size() * L1_BUDGET_FRACTION), free)
        while budget > 0:
            try:
                desc = _program_descriptor(
                    replace(g, out_lead=out_lead, narrow=narrow, compact=compact),
                    input_tensor,
                    weight_tensor,
                    bias_tensor,
                    output_tensor,
                    compute_cfg,
                    activation,
                    padding_mode,
                    budget,
                    free,
                    shallow_fill,
                )
            except L1PlanError:
                break
            used = cb_l1_bytes(desc.cbs)
            if used <= free:
                return desc
            if os.environ.get(LOG_PLAN_ENV):
                sizes = {c.format_descriptors[0].buffer_index: c.total_size for c in desc.cbs if not c.has_buffer()}
                print(f"gen_conv2d L1 re-plan: CBs {used} B > free {free} B at budget {budget}: {sizes}")
            budget = min(budget - (used - free), budget - max(1, int(budget * L1_REPLAN_MIN_STEP)))
    raise L1PlanError(
        f"gen_conv2d: no L1 plan fits the {free} B of L1 the device leaves free for circular buffers"
        + (f" (smallest plan tried needs {used} B)" if used is not None else "")
        + "; free L1 (deallocate L1 tensors, a smaller l1_small_size) or place the tensors in DRAM"
    )


def _program_descriptor(
    g,
    input_tensor,
    weight_tensor,
    bias_tensor,
    output_tensor,
    compute_cfg,
    activation,
    padding_mode,
    budget,
    free,
    shallow_fill=False,
):
    device = input_tensor.device()
    fuse_relu = activation == "relu"
    sfpu_act = SFPU_ACTIVATIONS[activation]
    has_bias = 1 if bias_tensor is not None else 0
    fp32_dest = bool(compute_cfg.fp32_dest_acc_en)
    in_dtype, w_dtype, out_dtype = input_tensor.dtype, weight_tensor.dtype, output_tensor.dtype
    act_dtype = window_dtype(in_dtype)  # window / panels / im2col tiles (block-float -> bf16)
    p_dtype = _partials_dtype(fp32_dest)
    out_tiled = output_tensor.layout == ttnn.TILE_LAYOUT
    # Native flattened TILE tensors whose tiles span image rows (Refinement 8a): the flat tile maps.
    g = replace(
        g,
        in_flat=_flat_tiles(g.tiled, input_tensor.shape, g.N, g.H, g.W),
        # Narrow blocks on a TILE output with W_out % 32 == 0: its 4-D tile map IS the flat map, through which
        # the lead map stores a block's rows of a tile it shares with its neighbours.
        out_flat=_flat_tiles(out_tiled, output_tensor.shape, g.N, g.H_out, g.W_out)
        or (g.narrow and out_tiled and g.W_out % 32 == 0),
    )
    t_act, t_w, t_p, t_out = (ttnn.tile_size(d) for d in (act_dtype, w_dtype, p_dtype, out_dtype))
    e_out = 0 if out_tiled else output_tensor.element_size()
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
        shallow_fill=shallow_fill,
    )

    grid = device.compute_with_storage_grid_size()
    num_cores_avail = grid.x * grid.y
    if _tile_direct_applies(g, has_bias, fm):
        bp = _block2d_plan(g, input_tensor, fm, budget)
        if bp is not None:
            return _block2d_program(g, bp, input_tensor, weight_tensor, output_tensor, compute_cfg, activation)
    dram_grid = device.dram_grid_size()
    num_banks = dram_grid.x * dram_grid.y  # interleaved DRAM banks (checked against NUM_DRAM_BANKS on device)
    plan = select_plan(
        g,
        num_cores_avail,
        budget,
        has_bias,
        fm,
        _FIDELITY_PHASES[compute_cfg.math_fidelity],
        num_banks,
    )
    kblocked = _fullk_plan(g, plan, has_bias, fm, num_banks, budget, out_tiled, in_dtype, padding_mode)
    rs = _rowstream_plan(
        g, plan, kblocked, has_bias, fm, num_banks, budget, out_tiled, in_dtype, padding_mode, num_cores_avail
    )
    plan = rs.plan if rs is not None else kblocked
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

    # n-block-aligned assignment (weight pipeline): split the (m_block, band) groups over cores and give each
    # core all num_n_blocks units of its groups, so the weight stream (n-block, K-block) is identical per core.
    nb_align = num_n_blocks if (plan.weight_mcast and num_n_blocks > 1) else 1
    work_grid = grid
    n_groups = num_units // nb_align
    if plan.weight_mcast and n_groups < grid.x * grid.y and n_groups % grid.x != 0:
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
            print(f"gen_conv2d wp work_grid {work_grid}")
    (_, all_cores, core_group_1, core_group_2, units_g1, units_g2) = ttnn.split_work_to_cores(
        work_grid, n_groups, row_wise=True
    )
    assignment = []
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
        or _weight_mcast_applies(g, num_units, num_n_blocks, num_cores_avail, mcast_units * num_k_blocks * bk_w_bytes)
    )
    if os.environ.get(LOG_PLAN_ENV):
        print(f"gen_conv2d plan: {plan} units={num_units} cores={len(assignment)} upc={mcast_units} nkb={num_k_blocks}")

    # --- CBs (sizes from _cb_layout: the same function the extent solve budgets) ---
    bm, bn, bk = plan.block_m_tiles, plan.block_n_tiles, plan.block_k_tiles
    chunk = plan.k_block_chunk_tiles
    tfw = _tfw_applies(g, plan, out_tiled, chunks_per_tap)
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
    }
    layout = _cb_layout(
        g, plan.regime, plan.block_h_out, plan.block_w_out, bn, bk, has_bias, fm, num_banks, plan.weight_depth
    )
    assert sum(p * n for p, n in layout.values()) == plan.l1_bytes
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
        win = _tfw_window_cbs(g, plan, padding_mode, layout, budget, uiw_limit=free)
        tfw_window_depth, uiw, win_pitch, win_origin = win.depth, win.uiw, win.pitch, win.origin
    if os.environ.get(LOG_PLAN_ENV):
        print(
            f"gen_conv2d rowstream={int(rs is not None)} a_pages={rs.a_pages if rs else 0} "
            f"tilize_from_window={int(tfw)} window_depth={tfw_window_depth} a_bf8={int(a_bf8)} "
            f"untilize_into_window={int(uiw)} win_pitch={win_pitch} nkb={num_k_blocks} "
            f"l1={sum(p * n for p, n in layout.values())} budget={budget}"
        )
    # Whole-unit output CB (see OUTPUT_ROWS_DEPTH): grows the footprint only by this, against the same budget.
    out_page, out_pages = layout[CB_OUTPUT_ROWS]
    if bm * bn > out_pages and sum(p * n for p, n in layout.values()) + (bm * bn - out_pages) * out_page <= budget:
        layout[CB_OUTPUT_ROWS] = (out_page, bm * bn)
    # Output drain placement (Perf tournament 4, out_drain). When the writer reads TILE-input window fills,
    # the reader drains cb_output_rows and the two data-movement RISCs swap NoCs: fill reads on NoC0 (writer),
    # output writes stay on NoC1 (reader). Measured conv2d-009 107 -> 92.5 us, 043 -15%, 047 -16%; the drain on
    # NoC0 measured 152 us. drain_on_reader: 0 = writer drain; 1 = reader drains each unit after its K-blocks
    # (untilize_into_window plans); 2 = reader drains unit u-1 after unit u's first K-block (whole-unit output
    # CB): without untilize_into_window the streamed order deadlocks (conv2d-047: the reader, blocked on unit u's
    # output, no longer places the next fill's rows compute untilizes first). Plans without fill reads keep the
    # writer drain (moving it there measured 003 +45%, 005 +50%, 002 +18%). Carve-out (measured regression):
    # plans whose reader re-reads non-resident weights from DRAM every unit (no multicast) keep the writer
    # drain: the drain then sits on the reader's weight stream (conv2d-041, depthwise: 18.8 -> 28.0 us).
    weight_resident = _weight_resident(g, num_n_blocks, num_k_blocks, plan.weight_depth, weight_mcast)
    reader_reads_weights = not weight_resident and not weight_mcast
    od_fill = bool(g.tiled and plan.regime == "window") and not reader_reads_weights
    if od_fill and uiw:
        od_variant = 1
    elif od_fill and layout[CB_OUTPUT_ROWS][1] >= bm * bn:
        od_variant = 2
    else:
        od_variant = 0
    od_swap = od_variant != 0
    if os.environ.get(LOG_PLAN_ENV):
        print(f"gen_conv2d drain_on_reader={od_variant} noc_swap={int(od_swap)}")
    cbs = [
        ttnn.CBDescriptor(
            total_size=page_size * num_pages,
            core_ranges=all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=cb_dtype[index], page_size=page_size)
            ],
        )
        for index, (page_size, num_pages) in sorted(layout.items())
    ]

    single_tile_weight = num_k_blocks * bk * bn == 1
    weight_bcast = bool(WEIGHT_BCAST_RESIDENT and weight_resident and len(assignment) >= 2 and not single_tile_weight)
    bank_run = _bank_run_applies(g, plan, fm, input_tensor, output_tensor, num_n_blocks)
    bank_run_coalesced = bank_run and _bank_run_coalesced_write(plan, output_tensor, num_n_blocks)
    # --- shared named CT args (single source of truth for every knob) --------
    # First-fill split (kernels/gen_conv2d_common.hpp c_fill_split): a core's first TILE-input window fill
    # is read by the writer AND the reader (idle until compute untilizes that fill), one half each on its own
    # NoC. Measured (perf_experiments/fill_reads, bit-identical): conv2d-008 154.7 -> 143.1 us (first fill
    # max 29.6 -> 13.8 us), -043 -7.5%, -047 -8.6%; 013 / 015 / 045 flat. Only with the per-step weight
    # multicast, whose handshake makes every core's first K-block wait on the slowest core's first fill.
    # Carve-out (measured regression): no per-step multicast (resident-weight broadcast / own reads) --
    # conv2d-009 measured 109 -> 111-118 us (cores run free; the earlier second fills collide with the
    # tail cores' output writes).
    fill_split = bool(weight_mcast and g.tiled and plan.regime == "window")
    # Weight pipeline: writer-side injector DRAM reads (every step its own slot, one fixed injector).
    weight_wl = bool(weight_mcast and wp_wl and not has_bias and mcast_units * num_k_blocks <= plan.weight_depth)
    common = dict(
        weight_wl=1 if weight_wl else 0,
        drain_on_reader=od_variant,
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
        stick_fill=1 if g.in_l1_interleaved else 0,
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
        c_in=g.C_in,
        c_out=g.C_out,
        band_cin=g.band_cin,
        band_cout=g.band_cout,
        e_act=g.e_act,
        e_out=e_out,
        out_page_ch=_out_page_ch(g, output_tensor),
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
        out_tile_bytes=t_out,
        # RM out with an SFPU activation: L1 acc would leave only the last K-block in DEST (the activation
        # must see the whole K): spill / reload instead.
        packer_l1_acc=0 if (sfpu_act and not out_tiled) else PACKER_L1_ACC,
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
        fill_tiles_ring=_fill_tiles_ring(g, fm, plan.cache_rows, plan.cache_cols) if g.tiled else 1,
        fill_rows_ring=_fill_rows_ring(fm),
        in_tile_bytes=fm.t_in,
        out_tiled=1 if out_tiled else 0,
        row_pitch=_cdiv(plan.block_w_out, 32) * 32 if (out_tiled and not g.out_flat) else 0,
        in_flat=int(g.in_flat),
        win_compact=int(g.compact),
        out_flat=int(g.out_flat),
        out_lead=int(_out_lead(g)),
        out_total_px=g.N * g.H_out * g.W_out,
        out_wt=_cdiv(g.W_out, 32),
        out_ct=_cdiv(g.C_out, 32),
        fuse_relu=1 if fuse_relu else 0,
        sfpu_act=sfpu_act,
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
        win_pitch=win_pitch,
        win_origin=win_origin,
        rowstream=int(rs is not None),
        rs_a_pages=rs.a_pages if rs is not None else 1,
        zero_im2col_ring=int(plan.regime == "direct" or (out_tiled and g.W_out % 32 != 0)),
    )
    named = list(common.items())

    reader_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct += ttnn.TensorAccessorArgs(weight_tensor).get_compile_time_args()
    reader_ct += (
        ttnn.TensorAccessorArgs(bias_tensor).get_compile_time_args()
        if bias_tensor is not None
        else ttnn.TensorAccessorArgs().get_compile_time_args()
    )
    reader_ct += ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()  # reader-side output drain
    writer_ct = list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    # TILE-input window fill: the writer reads the fill tiles (input accessor after the output's).
    writer_ct += ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
    writer_ct += ttnn.TensorAccessorArgs(weight_tensor).get_compile_time_args()

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    in_addr = input_tensor.buffer_address()
    w_addr = weight_tensor.buffer_address()
    b_addr = bias_tensor.buffer_address() if bias_tensor is not None else 0
    out_addr = output_tensor.buffer_address()
    wl_cores = [(c.x, c.y) for c in ttnn.corerange_to_cores(all_cores, None, True)]
    for core, first, count in assignment:
        own_row, own_slice = shard.own.get((core.x, core.y), (NO_SHARD, NO_SHARD))
        reader_rt[core.x][core.y] = [in_addr, w_addr, b_addr, first, count, own_row, own_slice, out_addr]
        # writer RT 6/7: weight address; 1 on the multicast injector (the first core) when it reads the weights.
        wl_injector = 1 if (weight_wl and (core.x, core.y) == wl_cores[0]) else 0
        writer_rt[core.x][core.y] = [out_addr, first, count, in_addr, own_row, own_slice, w_addr, wl_injector]
        compute_rt[core.x][core.y] = [count, first]

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = compute_cfg.math_fidelity
    cfg.fp32_dest_acc_en = fp32_dest
    cfg.math_approx_mode = bool(compute_cfg.math_approx_mode)
    if hasattr(compute_cfg, "dst_full_sync_en"):
        cfg.dst_full_sync_en = bool(compute_cfg.dst_full_sync_en)
    if fp32_dest:
        # cb_matmul_partials is only ever read by copy_tile (the matmul helper's K-block reload and
        # reblock_and_untilize), never by an FPU srcA/srcB consumer, so it may be unpacked straight
        # into fp32 DEST. Without the tag every spill/reload truncates the running K-sum to TF32
        # (measured: fp32 rel-RMS 3-4x stock ttnn.matmul, with a downward ratio bias growing with
        # the number of K-blocks).
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
        modes[CB_MATMUL_PARTIALS] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    # Opt-in per-K-block stage zones (kernels/gen_conv2d_common.hpp ConvKBlockZone).
    zone_defines = [("GEN_CONV2D_KB_ZONES", "1")] if os.environ.get(KB_ZONES_ENV) else []
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_conv2d_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        named_compile_time_args=named,
        runtime_args=reader_rt,
        config=(
            ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
            if od_swap
            else ttnn.ReaderConfigDescriptor()
        ),
        defines=zone_defines,
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_conv2d_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        named_compile_time_args=named,
        runtime_args=writer_rt,
        config=(
            ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
            if od_swap
            else ttnn.WriterConfigDescriptor()
        ),
        defines=zone_defines,
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_conv2d_compute.cpp"),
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
        cores = ttnn.corerange_to_cores(all_cores, None, True)
        groups = WEIGHT_MCAST_GROUPS if len(cores) % WEIGHT_MCAST_GROUPS == 0 else 1
        group_size = len(cores) // groups
        if WEIGHT_MCAST_ROTATE:
            sender_cfg = ttnn.McastRotatingSenderConfig()
        else:
            sender_cfg = ttnn.McastExplicitFixedSenderConfig([cores[k * group_size] for k in range(groups)])
        w_mcast = ttnn.Mcast(device, _weight_mcast_cfg(od_swap), all_cores, group_size, sender_cfg)
        w_mcast.attach(descriptor, "weight_mcast", [reader], 0)
    elif weight_bcast:
        # Resident-weight broadcast: one fixed injector (the first core) for the whole receiver set.
        cores = ttnn.corerange_to_cores(all_cores, None, True)
        sender_cfg = ttnn.McastExplicitFixedSenderConfig([cores[0]])
        w_mcast = ttnn.Mcast(device, _weight_mcast_cfg(od_swap), all_cores, len(cores), sender_cfg)
        w_mcast.attach(descriptor, "weight_mcast", [reader], 0)
    else:
        ttnn.attach_absent_mcast(reader, "weight_mcast")
    descriptor.kernels = [reader, writer, compute]
    return descriptor

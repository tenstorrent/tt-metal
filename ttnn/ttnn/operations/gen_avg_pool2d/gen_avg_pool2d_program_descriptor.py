# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_avg_pool2d — ProgramDescriptor: host solve (blocking knobs, L1 budget, work split), CBs, kernels.

Blocking knobs (op_design.md -> Blocking Model), each defined once here:
  C_t           channel tiles per channel block          (R1/R2; host solve + grid fill)
  cblk_w        channels per channel block (C_t*32; pinned to a WIDTH / BLOCK shard width, may be sub-tile)
  block_wo      output sticks per W block                (R1; host solve + grid fill)
  max_run_rows  longest run of output rows one core folds (R1; L1 cap solve)
  G_blk / T_blk position chunk (groups / tile-rows)       (R2; chunk solve)
  ring_rows, wslab_depth, y_depth, out_depth, in_depth, group_depth  buffer depths (module constants)
L1_CB_BUDGET is the single source every CB size is checked against; it is read at call time.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# Per-core L1 budget for this op's circular buffers (bytes). Read at call time by the solve.
L1_CB_BUDGET = 768 * 1024

# Buffer-depth knobs (op_design.md "Buffer-depth knobs").
RING_ROWS = 2  # measured: 3 / 4 no faster on 002 / 005 (DRAM-bound, not bytes-in-flight bound)
# cb_wslabs capacity target (pages) and the reader's chunks per barrier (double-buffered): a capacity of one 2x2 row
# segment's R*kW chunks decouples the gather from compute (measured 002 65 -> 62 us, 005 248 -> 238 us vs 2 / 2).
WSLAB_DEPTH = 10
WSLAB_BATCH = 5
Y_DEPTH = 2
OUT_DEPTH = 2
IN_DEPTH = 2
GROUP_DEPTH = 2
GACC_DEPTH = 2  # cb_gacc: C_t running sum + C_t so Accumulate's reload-then-push never waits on a pop
STREAM_DEPTH = 2  # TILE output: cb_tile_stream / cb_out_tiles depth in 32-stick groups (C_t tiles each)

# Bank-run row reads (R1, interleaved DRAM RM input, whole-stick channel block): one NoC read per DRAM bank run of a
# row instead of one per stick. DRAM-side request rate, not bytes, bounds per-stick reads of small sticks.
ROW_RUNS = True
# Direct landing for disjoint W windows (no staging, no scatter; the writer undoes the output permutation).
ROW_DIRECT = True
# Direct landing for any RM-output window (Refinement 6): overlapping windows, padding / ceil overhang and ragged W
# blocks land bank runs straight in the permuted ring too (each W-slab is two contiguous ring pieces; dummy slots pad
# the last run). False = Refinement 3 gate (these cells stage + scatter, ROW_READ_RUNS).
ROW_DIRECT_ANY = True
# Bank-run output writes (Refinement 6, the reader's bank-run twin): R1 RM output in interleaved DRAM, whole-stick
# channel block. The writer gathers each finished row (L1 -> L1) into cb_out_stage in output-bank order and writes one
# NoC write per DRAM bank run instead of one per stick. False = one write per stick.
OUT_RUNS = True

# Bank stagger (catalog `bank_stagger`): core i starts each interleaved RM row read at stick i*BANK_STAGGER
# (mod the row span), so the grid's simultaneous stick requests land on different DRAM banks. 0 = off.
BANK_STAGGER = 1

# Grid-fill threshold: refine blocks while ceil(units/cores)*cores/units exceeds it.
GRID_FILL_SLACK = 1.125
# Disjoint W windows (kW <= sW): halving block_wo reads no extra input (no W halo), so the fill keeps refining W blocks
# down to this tighter slack (measured: 005 255 -> 240 us at 512 -> 2048 units on 110 cores).
GRID_FILL_SLACK_FREE_W = 1.03
# A W split is also "free" when its halo (kW - sW extra input columns per block) is at most this fraction of the halved
# block's input span (Refinement 6: 010's 3x3 s2 rows, 513 -> 257 outputs: halo 0.2%; 879 -> 430 us with the bank-run
# reads / writes, from 1.072 to 1.018 balance and half the per-core pipeline fill / drain). 0 = disjoint windows only.
FREE_W_HALO_FRAC = 0.01

# R2_split (Refinement 5): split one image's positions over `P` cores per (n, c_blk) group when the plain R2 units
# under-fill the grid; contributors unicast a partial row to the group's combiner (+ one semaphore increment).
R2_SPLIT = True
R2_SPLIT_MIN_ITEMS = 2  # minimum items (RM 32-stick groups / TILE tile-rows) per part
R2_SPLIT_CT = None  # channel-block override for the split regime (None = cost-model choice); measurement knob
R2_MIN_CHUNKS = 1  # R2 / R2_split: minimum chunks per unit or part (read / compute overlap); 1 = coarsest that fits
# Per-core cost model the split solve ranks candidates with (ns; Blackhole, fitted to 001 at C_t = 2 / 3 / 4 / 8:
# 23.6 / 18.2 / 16.1 / 26.6 us): per tile of chunk work, per NoC read request, per combine tile (the combiner's serial
# fold of (P - 1) x C_t DEST-width partial tiles), and the combine round trip.
SPLIT_COST_TILE_NS = 70
SPLIT_COST_READ_NS = 22
SPLIT_COST_ADD_NS = 190
SPLIT_COST_FIXED_NS = 2000
SEM_R2_COMBINE = 0
# R2 bank-affine channel blocks: TILE input in interleaved DRAM with Ct_total % nb == 0 -> block b = channel tiles
# b, b + nb, ... (C_t = Ct_total / nb), so each chunk of tile-rows is one contiguous bank-run read.
R2_BANK_AFFINE = False  # measured: 008 27.2 us plain vs 32.0 us bank-affine (trimmed reads); parked

FLAT_TILE_BYTES = 2048  # one bf16 "flat tile" (1024 consecutive elements)
ZERO_SRC_BYTES = 2048

# CB indices (semantic names; index values are arbitrary distinct slots)
CB_RING_SCRATCH = 0
CB_ZERO_SRC = 1
CB_IN_TILES = 2
CB_IN_STICKS = 3
CB_WSLABS = 4
CB_Y_ROWS = 5
CB_H_ACC = 6
CB_WSCALE = 7
CB_OUT_STICKS = 8
CB_Z = 9  # TILE output: finalized rows, DEST width
CB_TILE_STREAM = 10  # TILE output (stream mode): 32-stick groups repacked by the writer, DEST width
CB_OUT_TILES = 11  # TILE output: tilized output tiles, output dtype (packed once)
CB_GROUPS = 12
CB_GACC = 13
CB_GTILES = 14
CB_SHARD = 15  # sharded input: zero-copy CB on the core's resident shard (no allocation)
CB_ROW_STAGE = 16  # R1 bank-run row reads: RING_ROWS staging slots of W_span aligned input pages
CB_PARTIALS = 17  # R2_split combiner: (P - 1) x C_t contributor partial tiles (DEST width)
CB_PSEND = 18  # R2_split contributor: its partial row (C_t tiles, DEST width), compute -> writer
CB_OUT_STAGE = 19  # R1 bank-run output writes: one row segment in output-bank order (writer-private scratch)

REGIME_R1_WINDOW = 0
REGIME_R2_GLOBAL = 1

SCALE_OVERRIDE = 0
SCALE_UNIFORM_W = 1
SCALE_SEPARABLE = 2

# Output modes (CT `out_mode`). TILE output units never split an output tile-row across cores.
OUT_RM = 0  # row-major sticks
OUT_TILE_DIRECT = 1  # R1 with Wo % 32 == 0 (block_wo % 32 == 0): each row segment is whole tile-rows ->
#                      compute tilizes cb_z directly. R2: one tile-row per unit (global layout / N == 1).
OUT_TILE_STREAM = 2  # R1 with Wo % 32 != 0: block_wo = Wo, the writer repacks rows into 32-stick groups
#                      (cb_tile_stream), compute tilizes them; core boundaries on 32/gcd(Wo,32)-row groups.


@dataclass
class PoolGeometry:
    N: int
    H: int
    W: int
    C: int
    kH: int
    kW: int
    sH: int
    sW: int
    pT: int
    pB: int
    pL: int
    pR: int
    Ho: int
    Wo: int
    count_include_pad: bool
    divisor_override: Optional[int]
    input_form: str
    global_out: bool = False  # output [N,1,1,C] (global entry): one tile-row per image


def _cdiv(a, b):
    return -(-a // b)


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def select_regime(g: PoolGeometry, out_tile=False):
    if g.kH == g.H and g.kW == g.W and g.pT == g.pB == g.pL == g.pR == 0:
        return REGIME_R2_GLOBAL
    return REGIME_R1_WINDOW


def r2_out_mode(g: PoolGeometry, out_tile):
    """R2 emits one collapsed row per image. A flat [1,1,N,C] TILE output packs 32 images per tile-row: the row is
    untilized into cb_z as one output stick and repacked exactly like R1's stream mode (Ho = Wo = 1)."""
    if not out_tile:
        return OUT_RM
    return OUT_TILE_DIRECT if (g.global_out or g.N == 1) else OUT_TILE_STREAM


def r1_out_mode(g: PoolGeometry, out_tile):
    if not out_tile:
        return OUT_RM
    return OUT_TILE_DIRECT if g.Wo % 32 == 0 else OUT_TILE_STREAM


def row_group_of(g: PoolGeometry, out_mode):
    """Output rows per indivisible work group: stream mode cuts cores only where r*Wo % 32 == 0."""
    if out_mode == OUT_TILE_STREAM:
        return 32 // math.gcd(g.Wo, 32)
    return 1


def window_divisor_axis(i, s, p_lo, p_hi, k, size, count_include_pad):
    """D along one axis for output i (Dh / Dw)."""
    a0 = i * s - p_lo
    a1 = a0 + k
    if count_include_pad:
        return min(a1, size + p_hi) - a0
    return min(a1, size) - max(a0, 0)


def scale_mode_of(g: PoolGeometry):
    if g.divisor_override is not None:
        return SCALE_OVERRIDE
    dws = {window_divisor_axis(j, g.sW, g.pL, g.pR, g.kW, g.W, g.count_include_pad) for j in range(g.Wo)}
    return SCALE_UNIFORM_W if len(dws) == 1 else SCALE_SEPARABLE


# CB plans — the single source of every CB's capacity. The L1 solve (`_r1_footprint` / `_r2_footprint`) and
# the CB descriptors (`create_program_descriptor`) are both derived from these, so a knob change lands once.
# Each entry: (cb_index, total_bytes, page_bytes, format_kind) with format_kind in {"bf16", "y", "in"}
# ("y" = DEST width: fp32 iff fp32_dest_acc_en; "in" = the input tensor's dtype).


def _r1_block_dims(g, C_t, block_wo, run_P=1):
    """Derived R1 block extents (one definition): R flat tiles per row segment, W_span input positions it
    reads, L ring slots per phase, and the ring row size (sW phases x L slots x the S_in = 64*C_t stick slot).
    run_P > 1 (permuted ROW_READ_DIRECT): a phase holds run_P bank runs of K = ceil(positions / run_P) slots, and the
    row segment carries the same run_P*K slots (dummies included, kernels dir_K / n_slots)."""
    W_span = (block_wo - 1) * g.sW + g.kW
    L = _cdiv(W_span, g.sW)
    slots = block_wo
    if run_P > 1:
        L = run_P * _cdiv(L, run_P)
        slots = L
    R = _cdiv(slots * C_t, 32)
    ring_row_bytes = g.sW * L * 64 * C_t
    return R, W_span, L, ring_row_bytes


ROW_READ_STICKS, ROW_READ_RUNS, ROW_READ_DIRECT = 0, 1, 2


def _row_read_mode(g, C_t, block_wo, out_mode, row_src):
    """R1 row read mode for one candidate block (kernels/gen_avg_pool2d_common.hpp). row_src = (aligned input page
    bytes, DRAM banks) when the input is RM interleaved DRAM, else None. Returns (mode, run_P).
      RUNS   : the channel block is the whole stick (every staged page is wanted in full).
      DIRECT : additionally the page is the ring's stick slot and banks = run_P * sW. Any window with RM output
               (ROW_DIRECT_ANY: dummy slots / overhang zeroing handled in-kernel); TILE direct output only for
               disjoint W windows inside the image (kW <= sW, pL = 0, last window ends by W) whose W blocks split into
               run_P equal runs (the writer's un-permute copy has no dummy slots).
    """
    if row_src is None or not ROW_RUNS or C_t != _cdiv(g.C, 32):
        return ROW_READ_STICKS, 1
    page_bytes, nb = row_src
    if (
        ROW_DIRECT
        and g.kW <= g.sW
        and g.pL == 0
        and (g.Wo - 1) * g.sW + g.kW <= g.W
        and page_bytes == 64 * C_t
        and nb % g.sW == 0
    ):
        P = nb // g.sW
        effs = {min(block_wo, g.Wo - w0) for w0 in range(0, g.Wo, block_wo)}
        if all(e % P == 0 for e in effs) and (P == 1 or out_mode in (OUT_RM, OUT_TILE_DIRECT)):
            return ROW_READ_DIRECT, P
    if ROW_DIRECT and ROW_DIRECT_ANY and out_mode == OUT_RM and page_bytes == 64 * C_t and nb % g.sW == 0:
        return ROW_READ_DIRECT, nb // g.sW
    return ROW_READ_RUNS, 1


def _out_runs(g, C_t, out_mode, row_read, run_P, out_src):
    """Bank-run output writes for one candidate block. out_src = (aligned output page bytes, DRAM banks) when the
    output is RM interleaved DRAM, else None. Needs the whole-stick channel block with the page = the stick slot, and
    (permuted DIRECT rows) a bank count that is a multiple of run_P, so each output bank run is a strided slot walk."""
    if not OUT_RUNS or out_src is None or out_mode != OUT_RM or C_t != _cdiv(g.C, 32):
        return False
    page_bytes, nb = out_src
    permuted = row_read == ROW_READ_DIRECT and run_P > 1
    return page_bytes == 64 * C_t and (not permuted or nb % run_P == 0)


def _r1_cb_plan(
    g,
    C_t,
    block_wo,
    n_open,
    tile_y,
    separable,
    tile_in_bytes,
    in_tile,
    out_mode=OUT_RM,
    tile_out_bytes=0,
    row_src=None,
    out_src=None,
):
    mode, P = _row_read_mode(g, C_t, block_wo, out_mode, row_src)
    R, W_span, _, ring_row_bytes = _r1_block_dims(g, C_t, block_wo, P if mode == ROW_READ_DIRECT else 1)
    ring_total = RING_ROWS * ring_row_bytes
    plan = [
        (CB_ZERO_SRC, ZERO_SRC_BYTES, ZERO_SRC_BYTES, "bf16"),
        (CB_RING_SCRATCH, ring_total, ring_total, "bf16"),
    ]
    if mode == ROW_READ_RUNS:
        stage_total = RING_ROWS * W_span * row_src[0]
        plan.append((CB_ROW_STAGE, stage_total, stage_total, "bf16"))
    if in_tile:
        plan.append((CB_IN_TILES, IN_DEPTH * C_t * tile_in_bytes, tile_in_bytes, "in"))
        plan.append((CB_IN_STICKS, _in_sticks_pages(W_span, C_t) * FLAT_TILE_BYTES, FLAT_TILE_BYTES, "bf16"))
    plan.append((CB_WSLABS, _wslab_pages(g.kW) * FLAT_TILE_BYTES, FLAT_TILE_BYTES, "bf16"))
    plan.append((CB_Y_ROWS, Y_DEPTH * R * tile_y, tile_y, "y"))
    plan.append((CB_H_ACC, (n_open * R + 1) * tile_y, tile_y, "y"))
    if separable:
        plan.append((CB_WSCALE, R * FLAT_TILE_BYTES, FLAT_TILE_BYTES, "bf16"))
    if out_mode == OUT_RM:
        plan.append((CB_OUT_STICKS, OUT_DEPTH * R * FLAT_TILE_BYTES, FLAT_TILE_BYTES, "bf16"))
        if _out_runs(g, C_t, out_mode, mode, P, out_src):
            # the row segment's block_wo real sticks (dummy slots are not staged)
            stage_bytes = block_wo * 64 * C_t
            plan.append((CB_OUT_STAGE, stage_bytes, stage_bytes, "bf16"))
    else:
        # finalized rows stay DEST width; only cb_out_tiles is in the (possibly block-float) output dtype
        plan.append((CB_Z, OUT_DEPTH * R * tile_y, tile_y, "y"))
        if out_mode == OUT_TILE_STREAM:
            plan.append((CB_TILE_STREAM, STREAM_DEPTH * C_t * tile_y, tile_y, "y"))
        elif mode == ROW_READ_DIRECT and P > 1:
            # TILE direct, permuted rows: the writer's un-permuted copy of each row segment, tilized by compute
            plan.append((CB_TILE_STREAM, OUT_DEPTH * R * tile_y, tile_y, "y"))
        plan.append((CB_OUT_TILES, STREAM_DEPTH * C_t * tile_out_bytes, tile_out_bytes, "out"))
    return plan


def _r2_cb_plan(C_t, chunk, tile_y, tile_in_bytes, in_tile, out_tile=False, tile_out_bytes=0, out_mode=None, parts=1):
    plan = [(CB_ZERO_SRC, ZERO_SRC_BYTES, ZERO_SRC_BYTES, "bf16")]
    if parts > 1:
        # every core allocates the combiner's gather slots: a contributor's local write pointer is the combiner's
        plan.append((CB_PARTIALS, (parts - 1) * C_t * tile_y, tile_y, "y"))
        plan.append((CB_PSEND, C_t * tile_y, tile_y, "y"))
    if in_tile:
        plan.append((CB_IN_TILES, IN_DEPTH * chunk * C_t * tile_in_bytes, tile_in_bytes, "in"))
    else:
        plan.append((CB_GROUPS, GROUP_DEPTH * chunk * C_t * FLAT_TILE_BYTES, FLAT_TILE_BYTES, "bf16"))
        plan.append((CB_GTILES, C_t * tile_y, tile_y, "y"))
    plan.append((CB_GACC, GACC_DEPTH * C_t * tile_y, tile_y, "y"))
    if out_mode == OUT_TILE_STREAM:
        # one untilized collapsed row (stick 0 of C_t pages) per image -> writer repack -> tilize
        plan.append((CB_Z, OUT_DEPTH * C_t * tile_y, tile_y, "y"))
        plan.append((CB_TILE_STREAM, STREAM_DEPTH * C_t * tile_y, tile_y, "y"))
        plan.append((CB_OUT_TILES, STREAM_DEPTH * C_t * tile_out_bytes, tile_out_bytes, "out"))
    elif out_tile:
        plan.append((CB_OUT_TILES, OUT_DEPTH * C_t * tile_out_bytes, tile_out_bytes, "out"))
    else:
        plan.append((CB_OUT_STICKS, OUT_DEPTH * C_t * FLAT_TILE_BYTES, FLAT_TILE_BYTES, "bf16"))
    return plan


def _plan_bytes(plan):
    return sum(total for _, total, _, _ in plan)


def _r1_footprint(
    g,
    C_t,
    block_wo,
    n_open,
    tile_y,
    separable,
    tile_in_bytes,
    in_tile,
    out_mode,
    tile_out_bytes,
    row_src=None,
    out_src=None,
):
    return _plan_bytes(
        _r1_cb_plan(
            g,
            C_t,
            block_wo,
            n_open,
            tile_y,
            separable,
            tile_in_bytes,
            in_tile,
            out_mode,
            tile_out_bytes,
            row_src,
            out_src,
        )
    )


def _wslab_pages(kW):
    """cb_wslabs capacity. The streaming W-sum consumes each output's kW addends as [1 +] pairs with indexed
    (0, 1) access, which must not straddle the CB ring end: even kW -> any even capacity; odd kW -> a multiple
    of kW (every output's run then starts on a multiple of kW and stays contiguous)."""
    if kW % 2 == 0 or kW == 1:
        return WSLAB_DEPTH + (WSLAB_DEPTH % 2)
    return kW * _cdiv(WSLAB_DEPTH, kW)


def _in_sticks_pages(W_span, C_t):
    return (_cdiv(W_span, 32) + 2) * C_t


def _r2_footprint(C_t, chunk, tile_y, tile_in_bytes, in_tile, out_tile=False, tile_out_bytes=0, out_mode=None, parts=1):
    return _plan_bytes(
        _r2_cb_plan(C_t, chunk, tile_y, tile_in_bytes, in_tile, out_tile, tile_out_bytes, out_mode, parts)
    )


def _halve_wo(bwo, out_mode, floor=1):
    """block_wo halved, or None. TILE direct keeps it a multiple of 32; stream mode pins it to Wo."""
    if out_mode == OUT_TILE_STREAM:
        return None
    if out_mode == OUT_TILE_DIRECT:
        new = _cdiv(_cdiv(bwo, 2), 32) * 32
    else:
        new = _cdiv(bwo, 2)
    return new if floor <= new < bwo else None


def _solve_r1(
    g,
    num_cores,
    tile_y,
    separable,
    tile_in_bytes,
    in_tile,
    budget,
    out_mode=OUT_RM,
    tile_out_bytes=0,
    ct_pin=None,
    row_src=None,
    out_src=None,
):
    """ct_pin: channel block pinned to the input shard width (BLOCK / WIDTH sharding) — the grid fill then refines
    only block_wo; the L1 fit may still halve it (locality lost, correctness kept)."""
    Ct_total = _cdiv(g.C, 32)
    n_open_full = min(_cdiv(g.kH, g.sH), g.Ho)
    C_t, block_wo = (Ct_total if ct_pin is None else min(ct_pin, Ct_total)), g.Wo
    rgroup = row_group_of(g, out_mode)

    def fits(ct, bwo, nop):
        fp = _r1_footprint(
            g, ct, bwo, nop, tile_y, separable, tile_in_bytes, in_tile, out_mode, tile_out_bytes, row_src, out_src
        )
        return fp <= budget

    # 1. coarsest that fits: shrink C first, then block_wo. Bank-run row reads need the whole-stick channel block,
    #    so with them available block_wo shrinks first (down to one tile-row of output sticks).
    while not fits(C_t, block_wo, n_open_full):
        if (
            _row_read_mode(g, C_t, block_wo, out_mode, row_src)[0] != ROW_READ_STICKS
            and _halve_wo(block_wo, out_mode, floor=32) is not None
        ):
            block_wo = _halve_wo(block_wo, out_mode, floor=32)
        elif C_t > 1:
            C_t = _cdiv(C_t, 2)
        elif _halve_wo(block_wo, out_mode) is not None:
            block_wo = _halve_wo(block_wo, out_mode)
        else:
            break
    # cap the run length (open-accumulator set) when even the minimum blocks do not fit uncapped
    max_run_rows = g.Ho
    if not fits(C_t, block_wo, n_open_full):
        m = n_open_full
        while m > 1 and not fits(C_t, block_wo, m):
            m -= 1
        if not fits(C_t, block_wo, m):
            raise RuntimeError("gen_avg_pool2d: per-core L1 budget too small for the minimum block")
        max_run_rows = m

    # 2. grid fill: refine while the grid is under-filled
    def units_of(ct, bwo):
        return _cdiv(Ct_total, ct) * _cdiv(g.Wo, bwo) * _cdiv(g.N * g.Ho, rgroup)

    while True:
        units = units_of(C_t, block_wo)
        half = _halve_wo(block_wo, out_mode, floor=32)
        free_w = (
            half is not None and block_wo >= 64 and max(g.kW - g.sW, 0) <= FREE_W_HALO_FRAC * ((half - 1) * g.sW + g.kW)
        )
        if _cdiv(units, num_cores) * num_cores / units <= (GRID_FILL_SLACK_FREE_W if free_w else GRID_FILL_SLACK):
            break
        # a channel split ends bank-run row reads (8x the DRAM requests): keep the whole stick while every core
        # already has work
        keep_stick = units >= num_cores and _row_read_mode(g, C_t, block_wo, out_mode, row_src)[0] != ROW_READ_STICKS
        if free_w:
            block_wo = _halve_wo(block_wo, out_mode, floor=32)
        elif C_t >= 2 and ct_pin is None and not keep_stick:
            C_t = _cdiv(C_t, 2)
        elif _halve_wo(block_wo, out_mode) is not None:
            block_wo = _halve_wo(block_wo, out_mode)
        else:
            break

    n_open = min(n_open_full, max_run_rows)
    return C_t, block_wo, max_run_rows, n_open


def _r2_chunk(C_t, max_items, fp, budget, min_chunks=1):
    """Position chunk (items per chunk) for a part of max_items items: coarsest that fits, balanced so the
    zero-filled short last chunk carries less than one item of fill; at least min_chunks chunks per part."""
    fixed = fp(C_t, 0)
    per_chunk_unit = fp(C_t, 1) - fixed  # chunk CB bytes per item
    # the chunk CBs get what the fixed CBs leave (Refinement 7: a budget // 2 floor over-ran the budget once the fixed
    # CBs passed half of it — a 2-core HEIGHT shard's 32-tile channel block)
    chunk_fit = max(1, min(max_items, (budget - fixed) // per_chunk_unit, _cdiv(max_items, min_chunks)))
    # balanced chunks: every chunk pushes the same page count (indexed reduce never crosses the CB end),
    # so the short last chunk is zero-filled; balancing keeps that fill below one group/tile-row per chunk.
    n_chunks = _cdiv(max_items, chunk_fit)
    return _cdiv(max_items, n_chunks)


def _solve_r2(
    g,
    num_cores,
    tile_y,
    tile_in_bytes,
    in_tile,
    budget,
    tile_rows_per_image,
    out_tile=False,
    tile_out_bytes=0,
    ct_pin=None,
    out_mode=None,
):
    """ct_pin: channel block pinned to the input shard width (WIDTH sharding); only the chunk is solved.
    Stream output: a core's work item per c_blk is a 32-image group (one output tile-row), not an image."""
    Ct_total = _cdiv(g.C, 32)
    items_per_cblk = _cdiv(g.N, 32) if out_mode == OUT_TILE_STREAM else g.N
    n_cblk = min(Ct_total, _cdiv(num_cores, items_per_cblk))
    C_t = _cdiv(Ct_total, n_cblk) if ct_pin is None else min(ct_pin, Ct_total)

    def fp(ct, ch):
        return _r2_footprint(ct, ch, tile_y, tile_in_bytes, in_tile, out_tile, tile_out_bytes, out_mode)

    while ct_pin is None and C_t > 1 and fp(C_t, 1) > budget:
        C_t = _cdiv(C_t, 2)
    max_items = tile_rows_per_image if in_tile else _cdiv(g.H * g.W, 32)
    chunk = _r2_chunk(C_t, max_items, fp, budget, R2_MIN_CHUNKS)
    if fp(C_t, chunk) > budget:
        raise RuntimeError("gen_avg_pool2d: per-core L1 budget too small for the minimum global block")
    return C_t, chunk


def _r2_cost_ns(C_t, units_per_core, items, parts, in_tile, bank_affine=False):
    """Per-core time estimate of one R2 / R2_split candidate (SPLIT_COST_* model): chunk work and NoC read
    requests of the core's items (RM: one read per stick, TILE: one per tile, bank-affine: ~one per chunk),
    plus the combiner's fold."""
    ipp = _cdiv(items, parts)
    tiles = ipp * C_t
    reads = (1 if bank_affine else tiles) if in_tile else ipp * 32
    work = units_per_core * (tiles * SPLIT_COST_TILE_NS + reads * SPLIT_COST_READ_NS)
    if parts > 1:
        work += (parts - 1) * C_t * SPLIT_COST_ADD_NS + SPLIT_COST_FIXED_NS
    return work


def _solve_r2_split(
    g, num_cores, tile_y, tile_in_bytes, in_tile, budget, items_min, items_max, C_t0, bank_affine=False, **fpkw
):
    """R2_split plan (C_t, P, chunk), or None when plain R2 (C_t0, one (n, c_blk) unit per core-slot) is estimated
    faster. Each (n, c_blk) group gets P cores, one part of the image each; G * P <= num_cores. Candidate channel
    blocks are every distinct n_cblk; P is bounded by the grid, by items_min / R2_SPLIT_MIN_ITEMS (every part
    non-empty) and by L1 (the combiner's (P - 1) x C_t gather slots)."""
    Ct_total = _cdiv(g.C, 32)
    units0 = g.N * _cdiv(Ct_total, C_t0)
    best_cost = _r2_cost_ns(C_t0, _cdiv(units0, num_cores), items_max, 1, in_tile, bank_affine)
    best = None
    # bank-affine blocks pin C_t = Ct_total / nb (the block is the bank's channel set). Otherwise every distinct
    # n_cblk whose block is DEST-friendly: C_t divides one DEST half (4 fp32 / 8 bf16 tiles) or is a multiple of
    # it — a ragged column pass costs more than it saves (001: C_t 3 / 5 / 6 measured 18.2 / 29.8 / 37.3 us vs 16.1
    # at C_t 4).
    dest_tiles = 4 if tile_y == 4096 else 8
    candidates = (
        [C_t0]
        if bank_affine
        else sorted(
            ct
            for ct in {_cdiv(Ct_total, k) for k in range(1, Ct_total + 1)}
            if dest_tiles % ct == 0 or ct % dest_tiles == 0
        )
    )
    for C_t in candidates:
        if R2_SPLIT_CT is not None and not bank_affine and C_t != min(R2_SPLIT_CT, Ct_total):
            continue
        G = g.N * _cdiv(Ct_total, C_t)
        P = min(num_cores // G, items_min // R2_SPLIT_MIN_ITEMS)

        def fp(ct, ch, parts):
            return _r2_footprint(ct, ch, tile_y, tile_in_bytes, in_tile, parts=parts, **fpkw)

        while P >= 2 and fp(C_t, 1, P) > budget:
            P -= 1
        # more parts shorten each core's share but lengthen the combiner's serial fold: P is solved, not maxed
        # (015: P 110 -> the fold of 109 partials dominates)
        for parts in range(2, P + 1):
            cost = _r2_cost_ns(C_t, 1, items_max, parts, in_tile, bank_affine)
            if cost < best_cost or (R2_SPLIT_CT is not None and best is None):
                part_items = _cdiv(items_max, parts)
                chunk = _r2_chunk(C_t, part_items, lambda ct, ch, q=parts: fp(ct, ch, q), budget, R2_MIN_CHUNKS)
                best_cost, best = cost, (C_t, parts, chunk)
    return best


@dataclass
class ShardPlan:
    """A sharded input (Refinements 2 / 4): the input page grid is [page rows, pages_per_row]
    (RM: rows = sticks; TILE: rows = tile-rows). Each shard core owns a page rectangle and runs the kernels;
    `columns[j]` lists the cores of shard column j in band order (HEIGHT: one column; WIDTH: one core per
    column, whose band is every row)."""

    cores: list  # every shard core, shard order
    columns: list
    rect: dict  # (x, y) -> (r0, r1, k0, k1)
    pages_per_row: int
    page_elems: int
    shard_cols: int
    page_bytes: int
    shard_w_elems: int
    block: bool  # BLOCK or WIDTH: channel slices along the shard columns
    width: bool  # WIDTH: every core holds all positions of its channel slice (pooling is core-local)
    cblk_pin: Optional[int]  # channel block pinned to the shard width (channels), or None


def _shard_plan(input_tensor, in_tile, Ct_total, out_rm):
    mc = input_tensor.memory_config()
    ss = mc.shard_spec
    sh, sw = int(ss.shape[0]), int(ss.shape[1])
    shape = [int(d) for d in input_tensor.padded_shape]
    C = shape[-1]
    if in_tile:
        total_rows = math.prod(shape[:-1]) // 32
        rows_per_shard, cols_per_shard = sh // 32, sw // 32
        pages_per_row, page_elems = Ct_total, 32
    else:
        total_rows = math.prod(shape[:-1])
        rows_per_shard, cols_per_shard = sh, 1
        pages_per_row, page_elems = _cdiv(C, sw), sw
    width = mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    block = width or mc.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
    cores = ttnn.corerange_to_cores(ss.grid, None, True)
    origin = ss.grid.bounding_box().start
    rect, cols = {}, {}
    for i, core in enumerate(cores):
        if width:
            r_idx, c_idx = 0, i  # shard order = channel-slice order (ROW_MAJOR orientation)
        elif block:
            r_idx, c_idx = core.y - origin.y, core.x - origin.x
        else:
            r_idx, c_idx = i, 0
        r0 = min(r_idx * rows_per_shard, total_rows)
        r1 = min(r0 + rows_per_shard, total_rows)
        k0 = c_idx * cols_per_shard if block else 0
        k1 = min(k0 + cols_per_shard, pages_per_row) if block else pages_per_row
        rect[(core.x, core.y)] = (r0, r1, k0, k1)
        cols.setdefault(c_idx, []).append((r_idx, core))
    columns = [[core for _, core in sorted(cols[j], key=lambda rc: rc[0])] for j in sorted(cols)]
    # Channel block pinned to the shard width, so each column's channels are one c_blk read from its own shard:
    # whole tiles, or (RM in / RM out) a sub-tile slice — the 32-lane stick slot then carries pad lanes, but no
    # channel crosses cores. TILE output needs whole-tile channel blocks (one writer per output tile).
    cblk_pin = sw if block and (sw % 32 == 0 or (not in_tile and out_rm)) else None
    return ShardPlan(
        cores=list(cores),
        columns=columns,
        rect=rect,
        pages_per_row=pages_per_row,
        page_elems=page_elems,
        shard_cols=cols_per_shard,
        page_bytes=int(input_tensor.buffer_aligned_page_size()),
        shard_w_elems=sw,
        block=block,
        width=width,
        cblk_pin=cblk_pin,
    )


def _rm_row_pitch(input_tensor, g: PoolGeometry, in_tile, form_nhwc):
    """Pages per (n, h) row of an RM [.., H, W, C] input: its padded W. A legacy pad_to_tile row-major tensor pads
    W (and C) to 32, so a row holds padded-W pages of which the first W are logical. Flat inputs are contiguous."""
    shape = input_tensor.padded_shape
    if in_tile or not form_nhwc or len(shape) < 3:
        return g.W
    return int(shape[-2])


def _even_counts(n, k):
    """n indivisible items over k workers in order: the first n % k get one more (split_work_to_cores rule)."""
    q, r = divmod(n, k)
    return [q + (1 if i < r else 0) for i in range(k)]


def _cb(index, total_size, page_size, data_format, core_grid):
    return ttnn.CBDescriptor(
        total_size=total_size,
        core_ranges=core_grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=data_format, page_size=page_size)],
    )


def _compute_config(compute_kernel_config, window_elems):
    if compute_kernel_config is not None:
        fidelity = compute_kernel_config.math_fidelity
        fp32 = bool(compute_kernel_config.fp32_dest_acc_en)
        approx = bool(compute_kernel_config.math_approx_mode)
    else:
        fidelity = ttnn.MathFidelity.HiFi4
        fp32 = window_elems > 32
        approx = False
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fidelity
    cfg.fp32_dest_acc_en = fp32
    cfg.math_approx_mode = approx
    return cfg, fp32


def create_program_descriptor(input_tensor, output_tensor, g: PoolGeometry, compute_kernel_config=None):
    import ttnn.operations.gen_avg_pool2d.gen_avg_pool2d_program_descriptor as _self

    budget = _self.L1_CB_BUDGET  # read at call time (tests monkeypatch it)

    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y

    out_tile = output_tensor.layout == ttnn.TILE_LAYOUT
    regime = select_regime(g, out_tile)
    in_tile = input_tensor.layout == ttnn.TILE_LAYOUT
    tile_out_bytes = ttnn.tile_size(output_tensor.dtype) if out_tile else 0
    form_nhwc = 1 if g.input_form in ("nhwc", "hwc") else 0  # hwc = nhwc with N = 1
    window_elems = g.kH * g.kW
    compute_cfg, fp32_dest = _compute_config(compute_kernel_config, window_elems)
    tile_y = 4096 if fp32_dest else 2048
    y_format = ttnn.float32 if fp32_dest else ttnn.bfloat16
    tile_in_bytes = ttnn.tile_size(input_tensor.dtype) if in_tile else 0
    Ct_total = _cdiv(g.C, 32)
    Wtr = _cdiv(g.W, 32)  # nhwc TILE: tile-rows per (n, h) plane
    r2_parts = 1  # R2_split: cores per (n, c_blk) group (1 = plain R2)

    # Sharded input: the kernels run on the shard cores; each consumes its own shard zero-copy.
    shard = _shard_plan(input_tensor, in_tile, Ct_total, not out_tile) if input_tensor.is_sharded() else None
    cblk_pin = shard.cblk_pin if shard is not None else None
    if shard is not None:
        num_cores = len(shard.cores)

    # Bank-run row reads (R1): interleaved DRAM RM input, where a bank holds every nb-th page back to back.
    row_src = (
        (
            int(input_tensor.buffer_aligned_page_size()),
            int(ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks),
        )
        if not in_tile and shard is None and input_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM
        else None
    )
    # Bank-run output writes (R1): RM output, interleaved DRAM, channel block not pinned to a (sub-stick) shard width
    # (whole output pages are written, so one block must own every channel of the stick).
    out_src = (
        (
            int(output_tensor.buffer_aligned_page_size()),
            int(ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks),
        )
        if not out_tile
        and cblk_pin is None
        and not output_tensor.is_sharded()
        and output_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM
        else None
    )

    scale_mode = scale_mode_of(g)
    separable = scale_mode == SCALE_SEPARABLE
    Dw_uniform = window_divisor_axis(0, g.sW, g.pL, g.pR, g.kW, g.W, g.count_include_pad)
    override_d = g.divisor_override if g.divisor_override is not None else 1

    # ---------------- host solve ----------------
    if regime == REGIME_R1_WINDOW:
        out_mode = r1_out_mode(g, out_tile)
        ct_pin = _cdiv(cblk_pin, 32) if cblk_pin is not None else None
        # BLOCK + pinned channel block: each shard column runs its own c_blk chain(s) -> fill one column
        fill_cores = len(shard.columns[0]) if ct_pin is not None else num_cores
        C_t, block_wo, max_run_rows, n_open = _solve_r1(
            g,
            fill_cores,
            tile_y,
            separable,
            tile_in_bytes,
            in_tile,
            budget,
            out_mode,
            tile_out_bytes,
            ct_pin,
            row_src,
            out_src,
        )
        cblk_w = min(cblk_pin, C_t * 32) if cblk_pin is not None else C_t * 32  # the L1 fit may halve C_t
        n_cblk = _cdiv(g.C, cblk_w)
        n_woblk = _cdiv(g.Wo, block_wo)
        row_read, run_P = _row_read_mode(g, C_t, block_wo, out_mode, row_src)
        R, W_span, L, ring_row_bytes = _r1_block_dims(g, C_t, block_wo, run_P if row_read == ROW_READ_DIRECT else 1)
        out_runs = _out_runs(g, C_t, out_mode, row_read, run_P, out_src)
        chunk = 1  # R2-only knob; kept >= 1 so kernel constexpr division stays defined
        rows_per_chain = g.N * g.Ho  # units (output rows) per (c_blk, wo_blk) chain
        num_chains = n_cblk * n_woblk
        inv_D_bits = 0
        r2_cblk_major = False
        bank_affine, nb_dram = False, 0
    else:
        if in_tile:
            tile_rows_per_image = g.H * Wtr if form_nhwc else _cdiv(g.H * g.W, 32) + 1
        else:
            tile_rows_per_image = 0
        out_mode = r2_out_mode(g, out_tile)
        # WIDTH: the channel block is the shard width (each core reduces its own slice of every image)
        r2_pin = _cdiv(cblk_pin, 32) if shard is not None and shard.width and cblk_pin is not None else None
        C_t, chunk = _solve_r2(
            g,
            num_cores,
            tile_y,
            tile_in_bytes,
            in_tile,
            budget,
            tile_rows_per_image,
            out_tile,
            tile_out_bytes,
            r2_pin,
            out_mode,
        )
        # bank-affine channel blocks (TILE input, interleaved DRAM, Ct_total a multiple of the bank count)
        nb_dram = int(ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks)
        bank_affine = (
            R2_BANK_AFFINE
            and in_tile
            and shard is None
            and out_mode != OUT_TILE_STREAM
            and input_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM
            and int(input_tensor.buffer_aligned_page_size()) == tile_in_bytes
            and Ct_total % nb_dram == 0
        )
        if bank_affine:
            C_t, chunk = _solve_r2(
                g,
                num_cores,
                tile_y,
                tile_in_bytes,
                in_tile,
                budget,
                tile_rows_per_image,
                out_tile,
                tile_out_bytes,
                Ct_total // nb_dram,
                out_mode,
            )
            bank_affine = C_t == Ct_total // nb_dram  # the L1 fit kept the bank's whole channel set
        # R2_split: interleaved input, one emitted row per unit (not the 32-image stream repack)
        if R2_SPLIT and shard is None and out_mode != OUT_TILE_STREAM and g.N < num_cores:
            HW = g.H * g.W
            if not in_tile:
                items = [_cdiv(HW, 32)]
            elif form_nhwc:
                items = [g.H * Wtr]
            else:
                items = [((n + 1) * HW - 1) // 32 - (n * HW) // 32 + 1 for n in range(g.N)]
            split = _solve_r2_split(
                g,
                num_cores,
                tile_y,
                tile_in_bytes,
                in_tile,
                budget,
                min(items),
                max(items),
                C_t,
                bank_affine,
                out_tile=out_tile,
                tile_out_bytes=tile_out_bytes,
                out_mode=out_mode,
            )
            if split is not None:
                C_t, r2_parts, chunk = split
        cblk_w = cblk_pin if r2_pin is not None else C_t * 32
        n_cblk = _cdiv(g.C, cblk_w)
        n_woblk, block_wo, R, W_span, L, max_run_rows, n_open = 1, 1, 1, 1, 1, 1, 1
        ring_row_bytes = 0  # no ring in R2
        row_read, run_P = ROW_READ_STICKS, 1
        out_runs = False
        # unit = (n, c_blk). c_blk-major (WIDTH shard / stream output): one chain of N images per c_blk, which is R1's
        # unit order at Ho = Wo = 1 (the stream repack and the shard-column split then apply unchanged).
        r2_cblk_major = (shard is not None and shard.width and r2_pin is not None) or out_mode == OUT_TILE_STREAM
        rows_per_chain, num_chains = (g.N, n_cblk) if r2_cblk_major else (g.N * n_cblk, 1)
        D = g.divisor_override if g.divisor_override is not None else g.H * g.W
        inv_D_bits = _f32_bits(1.0 / D)

    in_sticks_pages = _in_sticks_pages(W_span, C_t)
    core_part = {}  # R2_split: core -> (part, combiner core)

    # ---------------- work split ----------------
    # Split indivisible row groups (rgroup output rows; 1 unless TILE stream mode), then map each core's
    # group range back to its contiguous unit range. A group never crosses a chain end.
    rgroup = row_group_of(g, out_mode) if (regime == REGIME_R1_WINDOW or r2_cblk_major) else 1
    groups_per_chain = _cdiv(rows_per_chain, rgroup)
    num_groups = num_chains * groups_per_chain
    num_units = num_chains * rows_per_chain

    def unit_of_group(s):
        return (s // groups_per_chain) * rows_per_chain + min((s % groups_per_chain) * rgroup, rows_per_chain)

    core_assign = []
    if r2_parts > 1:
        # R2_split: group u = (n, c_blk) on P consecutive row-wise cores; part 0 is the group's combiner
        grid_cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][: num_units * r2_parts]
        for ci, core in enumerate(grid_cores):
            u, part = divmod(ci, r2_parts)
            core_assign.append((core, u, 1))
            core_part[(core.x, core.y)] = (part, grid_cores[u * r2_parts])
        all_cores = ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(min(grid.x, len(grid_cores) - y * grid.x) - 1, y))
                for y in range(_cdiv(len(grid_cores), grid.x))
            ]
        )
    elif shard is None:
        _, all_cores, core_group_1, core_group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(
            grid, num_groups, row_wise=True
        )
        start = 0
        for group, per_core in ((core_group_1, per_core_1), (core_group_2, per_core_2)):
            for core in ttnn.corerange_to_cores(group, None, True):
                u0, u1 = unit_of_group(start), unit_of_group(start + per_core)
                core_assign.append((core, u0, u1 - u0))
                start += per_core
        assert start == num_groups and unit_of_group(num_groups) == num_units
    else:
        # The split follows the shard: units are ordered by input position within a chain, and each column's
        # cores are in band order, so core i's output rows read mostly its own band (the rest is halo).
        # R1 + BLOCK: chain (c_blk, wo_blk) -> the shard column holding c_blk's channels; else one column.
        all_cores = input_tensor.memory_config().shard_spec.grid
        if shard.block and (regime == REGIME_R1_WINDOW or r2_cblk_major):
            col_chains = [[] for _ in shard.columns]
            for ch in range(num_chains):
                col = min((ch // n_woblk) * cblk_w // shard.shard_w_elems, len(shard.columns) - 1)
                col_chains[col].append(ch)
            col_plan = list(zip(shard.columns, col_chains))
        else:
            col_plan = [(shard.cores, list(range(num_chains)))]
        for col_cores, chains in col_plan:
            start = chains[0] * groups_per_chain if chains else 0  # a column's chains are contiguous
            for core, cnt in zip(col_cores, _even_counts(len(chains) * groups_per_chain, len(col_cores))):
                u0, u1 = unit_of_group(start), unit_of_group(start + cnt)
                core_assign.append((core, u0, u1 - u0))
                start += cnt
        assert sum(c for _, _, c in core_assign) == num_units

    # ---------------- CBs ----------------
    if regime == REGIME_R1_WINDOW:
        plan = _r1_cb_plan(
            g,
            C_t,
            block_wo,
            n_open,
            tile_y,
            separable,
            tile_in_bytes,
            in_tile,
            out_mode,
            tile_out_bytes,
            row_src,
            out_src,
        )
    else:
        plan = _r2_cb_plan(C_t, chunk, tile_y, tile_in_bytes, in_tile, out_tile, tile_out_bytes, out_mode, r2_parts)
        if _plan_bytes(plan) > budget:
            raise RuntimeError("gen_avg_pool2d: per-core L1 budget too small for the global block")
    formats = {"bf16": ttnn.bfloat16, "y": y_format, "in": input_tensor.dtype, "out": output_tensor.dtype}
    cbs = [_cb(index, total, page, formats[kind], all_cores) for index, total, page, kind in plan]
    if shard is not None:
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_SHARD, input_tensor))  # zero-copy, not in the budget

    # ---------------- compile-time args (shared by all three kernels; order = kernels/gen_avg_pool2d_common.hpp)
    common_ct = [
        regime,  # 0
        1 if in_tile else 0,  # 1
        form_nhwc,  # 2
        g.N,  # 3
        g.H,  # 4
        g.W,  # 5
        g.C,  # 6
        g.kH,  # 7
        g.kW,  # 8
        g.sH,  # 9
        g.sW,  # 10
        g.pT,  # 11
        g.pB,  # 12
        g.pL,  # 13
        g.pR,  # 14
        g.Ho,  # 15
        g.Wo,  # 16
        1 if g.count_include_pad else 0,  # 17
        scale_mode,  # 18
        override_d,  # 19
        C_t,  # 20
        n_cblk,  # 21
        block_wo,  # 22
        n_woblk,  # 23
        R,  # 24
        L,  # 25
        max_run_rows,  # 26
        n_open,  # 27
        Ct_total,  # 28
        chunk,  # 29  (R2: G_blk groups (RM) or T_blk tile-rows (TILE))
        inv_D_bits,  # 30
        Wtr,  # 31
        in_sticks_pages,  # 32
        ring_row_bytes,  # 33
        RING_ROWS,  # 34
        Dw_uniform,  # 35
        1 if fp32_dest else 0,  # 36
        tile_in_bytes,  # 37
        WSLAB_BATCH,  # 38  reader batch (chunks per barrier)
        _wslab_pages(g.kW),  # 39  cb_wslabs capacity (pages)
        out_mode,  # 40  OUT_RM / OUT_TILE_DIRECT / OUT_TILE_STREAM
        tile_out_bytes,  # 41  output tile bytes (TILE output)
        STREAM_DEPTH,  # 42  cb_tile_stream / cb_out_tiles depth (groups); writer write lag = depth - 1
        GROUP_DEPTH,  # 43  cb_groups depth (chunks)
        1 if shard is not None else 0,  # 44  in_sharded
        shard.pages_per_row if shard is not None else (Ct_total if in_tile else 1),  # 45  pages_per_row
        shard.page_elems if shard is not None else max(g.C, 1),  # 46  page_elems (RM channels per page)
        shard.shard_cols if shard is not None else 1,  # 47  shard width in pages
        shard.page_bytes if shard is not None else 0,  # 48  shard page stride (bytes)
        row_read,  # 49  R1 row read mode (STICKS / RUNS / DIRECT)
        W_span * row_src[0] if row_read == ROW_READ_RUNS else 0,  # 50  stage_slot_bytes
        run_P,  # 51  DIRECT: bank runs per ring phase (output permutation stride)
        cblk_w,  # 52  channels per channel block (C_t * 32, or a sub-tile shard width pinned on RM shards)
        1 if r2_cblk_major else 0,  # 53  R2 unit order: c_blk-major (WIDTH shards) instead of n-major
        r2_parts,  # 54  R2_split: cores per (n, c_blk) group (1 = plain R2)
        SEM_R2_COMBINE,  # 55  R2_split: combiner semaphore id
        nb_dram if regime == REGIME_R2_GLOBAL and bank_affine else 0,  # 56  R2 bank-affine channel-tile stride
        1 if out_runs else 0,  # 57  R1 RM output: bank-run writes from cb_out_stage
        _rm_row_pitch(input_tensor, g, in_tile, form_nhwc),  # 58  RM input: pages per (n, h) image row
    ]

    reader_ct = list(common_ct) + list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    writer_ct = list(common_ct) + list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    compute_ct = list(common_ct)

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    in_addr = input_tensor.buffer_address()
    out_addr = output_tensor.buffer_address()
    for ci, (core, unit_start, unit_count) in enumerate(core_assign):
        rect = shard.rect[(core.x, core.y)] if shard is not None else None
        read_rot = (ci * BANK_STAGGER) if shard is None else 0
        part, comb = core_part.get((core.x, core.y), (0, core))
        comb_noc = device.worker_core_from_logical_core(comb)
        reader_rt[core.x][core.y] = (
            [in_addr, unit_start, unit_count] + ([1, *rect] if rect else [0, 0, 0, 0, 0]) + [read_rot, part]
        )
        writer_rt[core.x][core.y] = [out_addr, unit_start, unit_count, part, comb_noc.x, comb_noc.y]
        compute_rt[core.x][core.y] = [unit_start, unit_count, part]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_avg_pool2d_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_avg_pool2d_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_avg_pool2d_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=compute_cfg,
    )
    semaphores = (
        [ttnn.SemaphoreDescriptor(id=SEM_R2_COMBINE, core_ranges=all_cores, initial_value=0)] if r2_parts > 1 else []
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=semaphores, cbs=cbs)

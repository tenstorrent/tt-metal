# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — planner and MeshProgramDescriptor (op_design.md is the spec).

One chip runs a 2D multicast matmul per *piece* (owner block -> ring-direction half -> chunk) in the order the ring
consumes the pieces, finishes each piece (fp32 add of the arrived partial), and hands it to a port core that sends it
over the fabric into the same logical core's landing slot on the next chip. Every chip runs the same geometry; only
the schedule tables (owner of each piece, arrivals, sends) differ per chip.

Core roles (per chip):
  matmul cores  the used rectangle of each grid half (one half per ring direction): reader (NCRISC, NoC0) feeds the
                streamed operand and credits landed arrivals, writer (BRISC, NoC1) feeds the shared operand and hands
                finished pieces to the ports (or stores owner pieces), compute runs matmul_block + the finish.
  ports         2 x L strip cells, one per (direction, link): the matmul cores PUSH finished spans into the port's
                staging ring (perf_experiments/port_push_s1), the port sender sends them as
                packets; each core's last packet carries a fused increment of that destination core's own arrival
                counter for the stream (cut-through arrivals: a core finishes as soon as its own block landed).

Every block-model knob (C = chunks_m x chunks_n, kb, res_kt, landing, the buffer depths, the strip) is a parameter
computed once here; CB page counts, loop trip counts and tables derive from it.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE = 32
BF16_TILE_BYTES = 2048
FP32_TILE_BYTES = 4096

# ---------------------------------------------------------------- circular buffers (semantic names)
CB_PORT_STAGE = 0  # port cores: gathered packets waiting for the fabric sender. Index 0 = allocated first: on a port
# core it then sits BELOW cb_land / cb_finished (whose address the larger matmul-core CBs set), not stacked on them
CB_SHARED_RES = 1  # shared operand K-prefix, resident for the whole call (A on sd -1, W on sd -2)
CB_SHARED_STR = 2  # shared operand K-suffix windows, streamed every piece (only when res_kt < Kt)
CB_STREAM = 3  # streamed operand windows (W on sd -1, A on sd -2)
CB_PARTIAL = 4  # fp32 matmul partial of one piece (L1-accumulated over K-blocks)
CB_LAND = 5  # arrived bf16 partials (L1 landing: land-all region on the matmul + port cores)
CB_FINISHED = 6  # finished bf16 pieces (on the matmul + port cores: ports read remote slots at their own address)

# ---------------------------------------------------------------- program-local semaphores on the matmul cores
SEM_FIN_ACK0 = 0  # + direction: port acks of a gathered finished slot

# ---------------------------------------------------------------- blocking-model knobs (design defaults)
D_STREAM = 2  # streamed-operand windows in flight (the floor; the L1 solve never trades residency for more)
STAGGER_MIN_CHUNKS = 2  # chunks per half below which the stream senders stay on the top row (measured)
# serial feed of one stream window by its column sender, measured (zones, deepseek_v3_o_proj: 13.5 us of DRAM reads and
# 7.5 us of multicast per piece of four 104 KB windows): the stagger is for windows the feed paces (_stagger)
FEED_READ_BPS = 30e9
FEED_MCAST_BPS = 55e9
D_STREAM_MAX = 3  # a 3rd window when it fits at the solved (C, kb, res_kt): the column sender's look-ahead slot
# packed4_feed policy (plan key "p4f", default on): where the default solve leaves the shared operand partly resident
# (scatter -1, 0 < res_kt < Kt) its re-read K-suffix and the streamed operand both feed every K-block and pace the
# matmul. There the plan spreads the resident K-blocks over the K loop (res_spread), buys window depth with the
# slots that matter least on such long pieces (DRAM landing d_land 2 -> 1, finished slots d_fin 2 -> 1), gives both
# feeds P4F_DEPTH windows with a look-ahead of P4F_AHEAD, and re-solves res_kt for the rest.
P4F_POLICY = 1
P4F_DEPTH = 3
# look-ahead of both feeds in that regime (windows past the one being sent whose DRAM reads may be in flight; the
# depth above stays: the owner tail holds up to d_stream / d_shared windows). With the A reads on NoC 0 (A_FEED_NOC)
# a deeper look-ahead only queues more reads on the links and DRAM channels the next window needs (the start-up burst
# of every sender's look-ahead starved piece 0). Measured (kimi_k3_dense_ffn_down_packed4_ring, same lease a04u24-lb1,
# fastest / slowest chip in cycles at 1350 MHz, with A_FEED_NOC, the owner tail and the raw hand-off): stream / shared
# look-ahead 3 / 2 (P4F_DEPTH - 1, and one more with the 4th stream window) 1075.2 / 1080.6, 1075.3 / 1079.6 ->
# 1 / 1 1067.5 / 1072.6, 1067.4 / 1072.6; 2 / 2 1073.5 / 1079.5; 3 / 1 1076.7 / 1080.4; 1 / 0 1067.3 / 1071.8;
# 1 / 1 with 3 stream windows 1068.6 / 1072.5. Bit-identical (only the read issue order changes).
P4F_AHEAD = 1
# re-read traffic policy (plan key "reread", default on; Perf 1, bucket dyn-all): where the default solve leaves the
# shared operand partly resident (scatter -1, 0 < res_kt < Kt) every piece re-reads the shared K-suffix from DRAM, so
# the DRAM bytes grow with the pieces per half. The plan re-solves every chunk count from the chunk rule's down to 1
# and both landings at the default solve's kb, and keeps the blocking with the fewest modelled DRAM bytes per chip
# (_dram_bytes). Measured (kimi_k3_dense_ffn_down_packed4_ring, same lease, fastest / slowest chip): C 2 + DRAM
# landing 1435.1 / 1566.5 us (416 MB modelled) -> C 1 + L1 landing 1273.2 / 1377.6 (278 MB); C 1 + DRAM landing
# 1297.0 / 1394.7 (332 MB); C 2 + L1 landing 1366.5 / 1509.6 (386 MB). The kb stays: C 1 at its own kb_min (kb 3 for
# P 48) ran 1352.9 / 1638.9 (the shorter K step costs the matmul more than the bytes save).
REREAD_POLICY = 1
# remainder fold (plan key "fold", default on; perf_experiments/remainder_split): on scatter -1 a piece's nc columns
# over n_col grid columns are cut into q = nc // n_col main columns per core (never q + 1) plus e = nc % n_col remainder
# columns, each computed by the grid columns of its group for their own A rows (fold_block). The remainder column rides
# in the W window's column q (the old split's padding / (q+1)-th column), so the window, the slot P, the transport and
# the landing are unchanged; only the tiles a core computes and stores change. On where it lowers the busiest core's
# tile count (fold_gain), e.g. kimi_k3_dense_ffn_down_packed4_ring: 4 x 12 = 48 -> 4 x 11 + 1 = 45 per core.
# Measured (same lease b08u08-row6, fastest / slowest chip, vs the re-read policy alone): 1273.4 / 1320.7 ->
# 1186.2 / 1210.2 us, bit-identical; compute alone (feed + exchange stubbed) 1268.5 -> 1179.2 us. Inexpressible on
# scatter -2 (its remainder would be rows of the streamed A window; not built): the planner keeps the fold off there.
FOLD_POLICY = 1
# halves stack (plan key "stack": "x" / "y" forces it; perf_experiments/ystack_halves): the two ring-direction halves sit
# side by side along x (each half the rectangle's full height x half its width) or stacked along y (full width x half
# the height). The default (make_plan -> stack_rule) solves both and takes y only where it lowers the busiest core's
# computed tiles per owner step (with the remainder fold where it applies) without a material re-read or a shorter K
# step: not where x shares one shared-operand line per grid row across both halves, not where y loses x's full
# residency of the shared operand, not where y's kb or output subblock is smaller. Tie: x.
STACK_POLICY = 1
# Measured (kimi_k3_dense_ffn_down_packed4_ring, 12 x 10 grid: x = 5 + 6 columns, 4 x 11 + 1 = 45 tiles busiest; y =
# 11 x 5 halves, 8 x 5 + 1 = 41, res_kt 48 -> 18): same lease b08u08-row1, two alternating pairs, fastest / slowest
# chip 1188.4 / 1352.9, 1187.8 / 1349.4 us -> 1131.0 / 1291.7, 1130.7 / 1318.6 (perf_experiments/integration/
# results_p5/ab_p5a); perf_experiments/ystack_halves, a04u32-lb1: 1188.7 / 1238.2 -> 1136.1 / 1266.1, compute alone
# 1178.8 -> 1109.5 us. Bit-identical (each output tile's K order is unchanged). Measured and not taken (inside the
# noise band): staggered shared-operand senders when stacked (-5..-10 us), two rotating senders per grid row (null),
# balanced 1 x w widths (sb_w 3), column subblocks (perf_experiments/ystack_mmloop: -1.2 % on the isolated loop).
# remainder DRAM spread (plan keys "rem_alt" / "rem_skip", default on with the fold; mrs::block_of): W tile column c sits
# in DRAM bank c mod 8 when Nt is a multiple of 8, and every grid column of a group re-reads its remainder column, so
# one bank serves all those re-reads (stacked: 22 grid columns re-read block column 55, bank 7: feed alone 973.3 us vs
# 718.4 side by side). rem_skip drops the re-read on a grid column none of whose cores computes a remainder tile;
# rem_alt puts the second half's remainder columns first (another bank). Measured (same lease a04u32-lb1): feed alone
# stacked 973.3 -> 737.0 us; side by side (stack x) flat, 1188.7 / 1238.2 -> 1190.1 / 1291.8 (slowest within noise).
REM_SPREAD_POLICY = 1
# column line subblocks (plan key "sb_col", default 1; perf_experiments/ystack_mmloop, ystack_loop_ends): with the fold
# in half sync (row MOP) each core runs, per piece, the single-line orientation with fewer subblocks per K-block: 1 x w
# rows (w <= sb_w) or h x 1 columns (h <= DEST_HALF_FP32 = 4); ties keep the rows (kernels/matmul_reduce_scatter_compute
# .cpp decides per piece from its core block). Each subblock hand-off costs the same ~19 cycles per K-block whatever its
# shape, so the count is the lever: the stacked 8 x 5 + 1 block takes 11 column subblocks instead of 16 row ones; the
# side-by-side 4 x 11 + 1 block ties (12 / 12) and keeps its rows. Bit-identical. Full sync (no row MOP): rows only.
LINE_COL_POLICY = 1
DEST_HALF_FP32 = 4
# K-block rule of the packed4_feed regime (plan key "kb_rule", default 1; perf_experiments/ystack_loop_ends, mm_kloop):
# every subblock is packed (L1-accumulated) once per K-block and each hand-off drains the FPU, so where the shared
# operand is partly resident (scatter -1, 0 < res_kt < Kt) the K-block grows toward HANDOFF_MIN_CYC FPU cycles per
# subblock: the largest divisor of Kt up to that target whose solve keeps the chunking, the landing and the shared
# window depth and some resident K-prefix (focus case: kb 6 -> 8, res_kt 18 -> 8). It never trades window depth for kb:
# kb 12 needed d_shared / d_stream 2 / 2 and ran 1091.4 vs 1074.2 us at kb 8 (b08u08-row4). An explicit "kb" wins.
# Measured with the column subblocks (kimi_k3_dense_ffn_down_packed4_ring, same lease a04u32-lb1, fastest / slowest
# chip in cycles at 1350 MHz, two alternating pairs): kb 6 rows 1135.1 / 1147.6, 1135.0 / 1147.5 -> kb 8 columns
# 1090.7 / 1106.3, 1090.3 / 1105.4 (-3.9 %); Galaxy b08u08-row4 ladder: columns -27.5 us, kb rule -18.9 us. kb 8 vs
# kb 6: max abs 0.03125 (one bf16 ulp at |x| < 8), golden pass.
KB_RULE = 1
# raw MATH-side DEST hand-off of the row-MOP K loop (plan key "fast_handoff", default 1; perf_experiments/mm_loop_p6,
# first built in mm_kloop / ystack_loop_ends): the kernel's subblock hand-off without the helper's per-call
# ADDR_MOD_6 program / restore and the commit's DEST-offset flip (kernels/matmul_reduce_scatter_compute.cpp header).
# Half sync (row MOP) with one reuse line per subblock (the fold's 1 x w rows and h x 1 columns, or a 1-wide full
# subblock) only; bit-identical.
FAST_HANDOFF = 1
# A feed (plan keys "a_noc" / "a_stag" / "a_dyn", perf_experiments/a_feed_noc), scatter -1 only: the shared operand's
# (A) row senders sit on the rectangle's diagonal (grid row r's at grid column r mod w: Mcast Staggered) and read their
# K-suffix windows from DRAM on NoC 0 (dynamic NoC mode on the matmul cores' reader + writer; trids 5..8 / 10..11 so
# they never alias the reader's 1..4 / 9 on NoC 0), except on a row whose sender is a stream (W) column sender: its
# reader multicasts linked on NoC 0 (sanitize.h NIU rule), so that row keeps NoC 1. From the first core of each row on
# NoC 1 (the default before) the responses of every row funnel through the NoC 1 links next to the DRAM column; on
# NoC 0 from the first core they funnel down that core's grid column (a_noc 0 without the diagonal: 1086.3 -> 1508.6 us
# fastest chip, b08u08-row0).
# Only where A has a K-suffix (scatter -1, 0 < res_kt < Kt: the packed4_feed regime), which it re-reads every piece.
# Carve-out, measured (a04u24-lb1, fastest chip in cycles): where A is fully resident its only reads are the fill, and
# moving them (diagonal + NoC 0) lost: deepseek_v3_o_proj 177.1 -> 180.3 us, kimi_k3_dense_ffn_down_ring 364.8 ->
# 375.5, kimi_k3_kda_o_proj_ring 180.7 -> 182.0 (kimi_k27_dflash_fc -0.5, glm53_dense_ffn_down_packed4 -1.6,
# deepseek_v3_q_a_proj -0.4). Focus case kimi_k3_dense_ffn_down_packed4_ring (fastest / slowest): 1091.2 / 1106.9 ->
# 1091.1 / 1094.0; with the owner store stubbed 1081.9 / 1099.6 -> 1076.1 / 1081.4 (the balanced rows expose the
# owner-store tail). Bit-identical.
A_FEED_NOC = 0  # 1: every A read on NoC 1 (before), 0: NoC 0, 2: alternate tiles
A_FEED_STAG = 1
HANDOFF_MIN_CYC = 1536  # FPU cycles per subblock per K-block the K-block rule aims for (mm_kloop)
# owner tail (plan keys "ot_d" / "ot_rows", default on where it applies; perf_experiments/owner_tail): the call's last
# piece is an owner piece and each of its tiles completes only at its last K-block, so the whole owner-block store
# (every core at once, DRAM-write bound) followed the last matmul. Its last ot_d K-blocks run row-outer instead (each
# core-block row runs all ot_d K-blocks, row subblocks, one L1-accumulated pack per K-block: bit-identical) and each
# row group (halving: half the rows left, down to ot_rows) is finished and stored while the next rows compute. The ot_d windows are held at once, so ot_d is the
# deepest up to OT_D_MAX whose windows the feed already holds: ot_d <= d_stream and its streamed shared-operand windows
# <= d_shared (no L1, no DRAM bytes). Scatter -1 with the remainder fold (row subblocks) only; a line owner with two
# arrivals keeps the whole-piece finish (kernel test). The kernel runs the tail work-conserving (the lowest unfinished
# row whose next tail window has landed), so a feed-paced end degrades to K-outer instead of idling on the last window.
# Measured (kimi_k3_dense_ffn_down_packed4_ring, cycles at 1350 MHz, fastest / slowest chip, same lease each, three
# leases a06u28-lb1 / a04u32-lb1 / a04u32-lb0; bit-identical, golden pass): whole op 1091.5 / 1107.5 -> 1088.5 /
# 1107.8, 1089.6 / 1102.4 -> 1085.1 / 1103.7, 1090.8 / 1105.3 -> 1084.6 / 1101.7 (median -4.5 / +0.3 us); feed
# stubbed (MRS_ABLATE=dram,mcast: the store tail exposed) 1078.5 / 1080.0 -> 1061.5 / 1063.2, 1078.4 / 1080.7 ->
# 1061.5 / 1063.8, 1078.5 / 1080.6 -> 1061.6 / 1063.8 (-16.9 / -16.8 us). Zones: op end - last compute end 20-22 us
# -> 0.6-3.2 us (feed stubbed), ~3 -> 0.6-0.7 us (whole op). Measured and not taken: the static row-outer order
# (waits for all ot_d windows: up to 23 us, whole op +2.2 / +7.5 us), one-row finish groups (feed stubbed +0.8 us vs
# halving), a later K-block between a group's push and its finish (ot_defer, feed stubbed +1.0 us).
OT_POLICY = 1
OT_D_MAX = 4
OT_ROWS = 1
OT_HALVE = 1  # finish groups halve (vm / 2, then half the rest, ...) down to ot_rows: fewer finishes, same last group
OT_DEFER = 0  # 1: a completed group is pushed, one landed K-block of a later row runs, then it is finished (+1.0 us)
D_SHARED = 2  # shared-operand K-suffix windows in flight
D_FIN = 2  # finished slots (compute packs piece i+1 while a port gathers piece i)
D_LAND = 2  # DRAM landing: arrivals read ahead
FEED_AHEAD = 0  # feed look-ahead (plan knob "feed_ahead"): 0 none, 1 next window before / 2 after the barrier
FINISH_LAG = 2  # most pieces whose finish may trail the matmuls (cb_partial depth - 1); plan knob "finish_lag"
FINISH_LAG_MIN_CHUNKS = 2  # lag only with >= 2 chunks per half: at C = 1 a deferred send has no slack downstream
FINISH_LAG_MIN_KBLOCKS = 3  # lag only with >= 3 K-blocks per piece: a deferred finish runs at a K-block boundary
# half-sync matmul subblock: unpacked tiles per tile-matmul, scaled to HiFi2 math, above which the unpacker (not the
# FPU) bounds the raw K-block loop (half_sync_ok)
HALF_SYNC_MAX_UNPACK = 1.3
PUSH_ORDER = (
    2  # port sends a unit's spans 0: in core-list order / 1: as their pushes land / 2: lowest landed core first
)
PUSH_ASYNC = 1  # 1: the writer's push writes carry a transaction id and are polled, not barriered ("push_async")
PUSH_DEPTH = 0  # staging entries per port (plan knob "push_depth"): 0 = every entry that fits (push_entries)
PORT_BATCH = 4  # packets per port batch (cb_port_stage holds 2 batches); plan knob "port_batch", <= 8 (header pool)
LAND_BUDGET = 256 * 1024  # L1 landing when every arrival of the call fits in this many bytes per core
L1_HEADROOM = 64 * 1024
MAX_MATMUL_CORES = 110  # di/dt limit
MAILBOX_STRIDE = 16  # bytes per source core in a port's mailbox
MAX_PORT_CORES = 64  # mailbox slots per port
KB_MAX = 32
CHUNK_CANDIDATES = (1, 2, 3, 4, 7)
AICLK_HZ = 1.35e9
FEED_STEP_S = 1.4e-6
FIXED_HOP_S = 2e-6
LINK_PEAK_BPS = 48.5e9
PACKET_OVERHEAD_S = 117.8e-9  # router, per packet (blackhole-fabric.md)
PORT_PACKET_OVERHEAD_S = 165e-9  # gather + send per packet, measured: dflash C=3, 225 x 4-tile packets / port ~75 us
STREAM_DRAM_BPS = 300e9  # streamed-operand reads by the column senders (dm_estimates.json dflash pass: 337 GB/s)
TWO_LINK_EFFICIENCY = 0.85

PLAN_KEYS = (
    "chunks",
    "landing",
    "res_kt",
    "strip",
    "kb",
    "port_batch",
    "feed_ahead",
    "d_stream",
    "stagger",
    "finish_lag",
    "half_sync",
    "push_depth",
    "push_order",
    "push_async",
    # packed4_feed knobs (perf_experiments/packed4_feed): resident K-blocks spread over the K loop, shared K-suffix
    # look-ahead + non-waiting send (1 after the push, 2 before the send), stream look-ahead with 2 slots, and the
    # buffer depths the L1 solve trades against res_kt (d_stream / d_shared / d_land forced -> res_kt re-solved)
    "res_spread",
    "sh_ahead",
    "st_ahead",
    "d_shared",
    "d_land",
    "d_fin",
    "sh_last",
    "p4f",
    "reread",  # re-read traffic policy on / off (measurement switch, REREAD_POLICY)
    "fold",  # remainder fold on / off (FOLD_POLICY; perf_experiments/remainder_split)
    "stack",  # halves side by side ("x") or stacked ("y"); default stack_rule (STACK_POLICY)
    "rem_alt",  # fold: the second half's remainder columns first (another DRAM bank than the first half's)
    "rem_skip",  # fold: no remainder-column read on a grid column that computes no remainder tile
    "sb_col",  # column line subblocks on the fold: 0 rows only, 1 fewer subblocks (LINE_COL_POLICY), 2 columns always
    "kb_rule",  # packed4_feed K-block rule on / off (KB_RULE)
    "ot_d",  # owner tail: K-blocks of the last piece run row-outer (0 off; default the deepest held, OT_POLICY)
    "ot_rows",  # owner tail: rows per finish group (OT_ROWS), the last group's with ot_halve
    "ot_halve",  # owner tail: finish groups halve down to ot_rows (OT_HALVE)
    "ot_defer",  # owner tail: one later K-block between a group's push and its finish (OT_DEFER)
    "fast_handoff",  # raw MATH hand-off of the row-MOP K loop on / off (FAST_HANDOFF)
    # a_feed_noc (perf_experiments/a_feed_noc), scatter -1 only: the shared operand's (A) row-sender DRAM reads.
    # a_noc: 1 every read on the writer's NoC 1 (today), 0 every read on NoC 0, 2 alternate tiles (split); not 1 needs
    # dynamic NoC mode on the matmul cores. a_stag: 1 the row senders on the diagonal (grid row r's at grid column r mod
    # w) instead of the first core of each row. a_dyn: 1 dynamic NoC mode with every read on NoC 1 (control).
    "a_noc",
    "a_stag",
    "a_dyn",
)


def _cycles_per_tile(fidelity):
    MF = ttnn.MathFidelity
    return {MF.LoFi: 16, MF.HiFi2: 32, MF.HiFi3: 48, MF.HiFi4: 64}.get(fidelity, 64)


def split(n, k, i):
    """(offset, size) of part i of n tiles cut into k balanced parts (sizes differ by <= 1)."""
    base, rem = divmod(n, k)
    return i * base + min(i, rem), base + (1 if i < rem else 0)


def build_groups(mesh_shape, cluster_axis):
    rows, cols = mesh_shape
    if cluster_axis == 0:
        return [[(r, c) for r in range(rows)] for c in range(cols)]
    return [[(r, c) for c in range(cols)] for r in range(rows)]


# ====================================================================================================================
# Geometry: halves, chunks, used rectangles, per-core block
# ====================================================================================================================


@dataclass
class Half:
    r0: int
    nr: int
    c0: int
    nc: int
    rows: list = field(default_factory=list)  # chunk rows: [(block-relative r0, nr)] * chunks_m
    cols: list = field(default_factory=list)  # chunk cols: [(block-relative c0, nc)] * chunks_n
    n_row: int = 0  # cores along the piece-row axis
    n_col: int = 0  # cores along the piece-col axis
    x0: int = 0  # used rectangle origin (logical) and size
    y0: int = 0
    w: int = 0
    h: int = 0

    @property
    def empty(self):
        return self.nr == 0 or self.nc == 0

    def cores(self):
        return [(x, y) for y in range(self.y0, self.y0 + self.h) for x in range(self.x0, self.x0 + self.w)]

    def index(self, x, y, sd):
        """(i_r, i_c) of a core: piece rows run along y on scatter -1, along x on scatter -2."""
        dx, dy = x - self.x0, y - self.y0
        return (dy, dx) if sd == -1 else (dx, dy)


def block_halves(blk_rows, blk_cols):
    """The owner block cut in two along its longer side (columns on a tie); half 0 takes the larger part."""
    if blk_cols >= blk_rows:
        a = (blk_cols + 1) // 2
        return [Half(0, blk_rows, 0, a), Half(0, blk_rows, a, blk_cols - a)]
    a = (blk_rows + 1) // 2
    return [Half(0, a, 0, blk_cols), Half(a, blk_rows - a, 0, blk_cols)]


def matmul_rect(gx, gy, strip):
    """(x0, y0, w, h) of the matmul rectangle and the transport strip cells (logical)."""
    if strip == "row":
        x0, y0, w, h = 0, 1, gx, gy - 1
        cells = [(x, 0) for x in range(gx)]
    else:
        x0, y0, w, h = 0, 0, gx - 1, gy
        cells = [(gx - 1, y) for y in range(gy)]
    while w * h > MAX_MATMUL_CORES and w > 2:
        w -= 1
    while w * h > MAX_MATMUL_CORES and h > 1:
        h -= 1
    return (x0, y0, w, h), cells


def _stack_geometry(Mt, Nt, G, sd, chunks_m, chunks_n, rect, stack):
    """make_geometry for one halves stack: "x" = side by side (each half the rectangle's full height x half its width),
    "y" = stacked (full width x half the height)."""
    blk_rows, blk_cols = (Mt, Nt // G) if sd == -1 else (Mt // G, Nt)
    halves = block_halves(blk_rows, blk_cols)
    live = [h for h in halves if not h.empty]
    cm = max(1, min([chunks_m] + [h.nr for h in live]))
    cn = max(1, min([chunks_n] + [h.nc for h in live]))
    rx0, ry0, rw, rh = rect
    if stack == "y":
        avail = [(rw, rh // 2), (rw, rh - rh // 2)]
    else:
        avail = [(rw // 2, rh), (rw - rw // 2, rh)]
    for h in halves:
        if h.empty:
            continue
        h.rows = [(h.r0 + off, sz) for off, sz in (split(h.nr, cm, i) for i in range(cm))]
        h.cols = [(h.c0 + off, sz) for off, sz in (split(h.nc, cn, i) for i in range(cn))]
    for idx, h in enumerate(halves):
        if h.empty:
            continue
        avail_x, avail_y = avail[idx]
        min_nr = min(sz for _, sz in h.rows)
        min_nc = min(sz for _, sz in h.cols)
        if sd == -1:  # rows on y, cols on x
            h.n_row, h.n_col = min(avail_y, min_nr), min(avail_x, min_nc)
            h.w, h.h = h.n_col, h.n_row
        else:  # rows on x, cols on y
            h.n_row, h.n_col = min(avail_x, min_nr), min(avail_y, min_nc)
            h.w, h.h = h.n_row, h.n_col
    # half 0 at the rectangle's origin, half 1 right after it: along x (side by side) or along y (stacked)
    halves[0].x0, halves[0].y0 = rx0, ry0
    if stack == "y":
        halves[1].x0, halves[1].y0 = rx0, ry0 + (avail[0][1] if not halves[0].empty else 0)
    else:
        halves[1].x0, halves[1].y0 = rx0 + (halves[0].w if not halves[0].empty else 0), ry0
    CM = max([-(-sz // h.n_row) for h in live for _, sz in h.rows] or [1])
    CN = max([-(-sz // h.n_col) for h in live for _, sz in h.cols] or [1])
    return dict(
        blk_rows=blk_rows,
        blk_cols=blk_cols,
        halves=halves,
        chunks_m=cm,
        chunks_n=cn,
        CM=CM,
        CN=CN,
        P=CM * CN,
        stack=stack,
    )


def make_geometry(Mt, Nt, G, sd, chunks_m, chunks_n, rect, stack="x"):
    """Halves, chunk tables, used rectangles and the nominal per-core block (CM x CN) for one chunk grid and halves
    stack ("x" side by side, "y" stacked; make_plan's stack_rule picks it)."""
    return _stack_geometry(Mt, Nt, G, sd, chunks_m, chunks_n, rect, "y" if stack == "y" else "x")


def step_tiles(geo, sd, fold):
    """Tiles the busiest core computes per owner step (the pieces of one owner block: chunks_m x chunks_n): the
    nominal P per piece, or with the remainder fold (scatter -1) its own fold block (fold_block)."""
    most = 0
    for h in geo["halves"]:
        if h.empty:
            continue
        for i_r in range(h.n_row):
            for i_c in range(h.n_col):
                t = 0
                for _, nr in h.rows:
                    for _, nc in h.cols:
                        if fold and sd == -1:
                            _, vm, _, vn, _, _, rn = fold_block(nr, nc, h.n_row, h.n_col, i_r, i_c)
                            t += vm * vn + rn
                        else:
                            t += geo["P"]
                most = max(most, t)
    return most


def stack_rule(px, py):
    """The halves stack (STACK_POLICY; perf_experiments/ystack_halves): of the plans solved side by side (px) and
    stacked (py), y only where it lowers the busiest core's computed tiles per owner step (with the fold where each
    plan folds) and adds no material re-read or K-loop cost: x does not share one shared-operand line per grid row
    across both halves (stacked, each half would read and multicast the same slices), y keeps x's full residency of
    the shared operand (else every piece re-reads all of it), x's K block (a shorter K step costs the matmul more
    than it saves) and x's output subblock size (a smaller one unpacks more tiles per tile-matmul). Tie: x."""
    if _shared_lines_match(px):
        return px
    if px.res_kt == px.Kt and py.res_kt < py.Kt:
        return px
    if (py.kb_solve or py.kb) < (px.kb_solve or px.kb) or py.sb_h * py.sb_w < px.sb_h * px.sb_w:
        return px
    ty, tx = step_tiles(py.geo, py.sd, py.fold), step_tiles(px.geo, px.sd, px.fold)
    return py if ty < tx else px


def _packet_rate(pkt_tiles):
    b = BF16_TILE_BYTES * pkt_tiles
    return b / (PORT_PACKET_OVERHEAD_S + b / LINK_PEAK_BPS) * TWO_LINK_EFFICIENCY


def fold_block(nr, nc, n_row, n_col, i_r, i_c):
    """Host mirror of mrs::block_of<true> (kernels/matmul_reduce_scatter_common.hpp), chunk-relative: (row0, vm, col0,
    vn, rem_col or None, rem_r0, rem_nr)."""
    r0, vm = split(nr, n_row, i_r)
    q, e = divmod(nc, n_col)
    if e == 0:
        return r0, vm, i_c * q, q, None, 0, 0
    j = 0
    while True:
        g0, gn = split(n_col, e, j)
        if i_c < g0 + gn:
            break
        j += 1
    rr0, rn = split(vm, gn, i_c - g0)
    return r0, vm, i_c * q, q, n_col * q + j, rr0, rn


def fold_gain(geo, sd):
    """(busiest core's computed tiles without the fold = the nominal P, with the fold): scatter -1 only."""
    if sd != -1:
        return geo["P"], geo["P"]
    most = 0
    for h in geo["halves"]:
        if h.empty:
            continue
        for _, nr in h.rows:
            for _, nc in h.cols:
                for i_r in range(h.n_row):
                    for i_c in range(h.n_col):
                        _, vm, _, vn, _, _, rn = fold_block(nr, nc, h.n_row, h.n_col, i_r, i_c)
                        most = max(most, vm * vn + rn)
    return geo["P"], most


def chunk_rule(Mt, Kt, Nt, G, sd, rect, L, fidelity, max_pkt, t_stream=1088, stack="x"):
    """Chunk count C along the halves' longer side (op_design.md, Work Distribution: chunk rule), with two measured
    corrections: the per-packet cost of the port path (gather + send) and the streamed operand's DRAM time per chunk
    (chunks cut along the shared operand's axis re-read the streamed operand once per chunk)."""
    blk_rows, blk_cols = (Mt, Nt // G) if sd == -1 else (Mt // G, Nt)
    h0 = block_halves(blk_rows, blk_cols)[0]
    along_rows = h0.nr > h0.nc
    cyc = _cycles_per_tile(fidelity)
    nkb = Kt // largest_kb(Kt)
    # chunks along the shared operand's axis (rows on scatter -1, columns on scatter -2) re-stream the other operand
    # once per chunk; measured (glm53 packed2, C=1 vs 2: slowest chip 290 vs 305 us) they do not pay: keep C = 1 there
    # (the L1 solve still cuts further when a block does not fit)
    along_shared = along_rows if sd == -1 else not along_rows
    cands = []
    for C in (1,) if along_shared else CHUNK_CANDIDATES:
        if C > (h0.nr if along_rows else h0.nc):
            continue
        geo = make_geometry(Mt, Nt, G, sd, C if along_rows else 1, 1 if along_rows else C, rect, stack)
        pieces = [(nr, nc) for _, nr in geo["halves"][0].rows for _, nc in geo["halves"][0].cols]
        h = geo["halves"][0]
        p_core = [-(-nr // h.n_row) * -(-nc // h.n_col) for nr, nc in pieces]
        p_min = min((nr // h.n_row) * (nc // h.n_col) for nr, nc in pieces)
        pkt = max(1, min(max_pkt, geo["P"]))
        rate = L * _packet_rate(pkt)
        # streamed operand of one piece, both halves: W columns (sd -1) / A rows (sd -2), all of K
        stream_tiles = [2 * Kt * (nc if sd == -1 else nr) for nr, nc in pieces]
        step = sum(
            max(p * Kt * cyc / AICLK_HZ, nkb * FEED_STEP_S, st * t_stream / STREAM_DRAM_BPS)
            for p, st in zip(p_core, stream_tiles)
        )
        piece_bytes = h.nr * h.nc * BF16_TILE_BYTES / len(pieces)
        hop = piece_bytes / rate + FIXED_HOP_S
        block_bytes = blk_rows * blk_cols * BF16_TILE_BYTES
        est = max(G * step + (G - 1) * max(0.0, hop - step) + hop, (G - 1) * block_bytes / 2 / rate)
        cands.append((C, est, p_min))
    keep = [c for c in cands if c[2] >= 2] or cands
    best = min(e for _, e, _ in keep)
    two = [c for c in keep if c[0] == 2 and c[1] <= best * 1.03]
    C = two[0][0] if two else min(keep, key=lambda c: c[1])[0]
    return (C, 1) if along_rows else (1, C)


def l1_bank_bytes(mesh_device):
    """Bytes of a worker L1 bank the allocator hands out (circular buffers start at the allocator's L1 base, which
    can sit well above the unreserved base: 112576 vs 41888 B on one LoudBox region). Static per device, so the plan
    and the program hash do not depend on what else is allocated."""
    try:
        return int(ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).total_bytes_per_bank)
    except Exception:
        return ttnn.get_max_worker_l1_unreserved_size()


def l1_out_share(mesh_device, out_shapes):
    """Bytes per L1 bank the L1-interleaved outputs take (op_design.md, L1 budget; l1_ledger.md, out_L1_share): each
    output's bf16 tile pages dealt round-robin over the L1 banks, ceil(pages / banks) x 2048 per output. Interleaved
    L1 buffers grow down from the top of every bank, so the circular buffers must stay below them."""
    if not out_shapes:
        return 0
    try:
        banks = int(ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).num_banks)
    except Exception:
        grid = mesh_device.compute_with_storage_grid_size()
        banks = grid.x * grid.y
    share = 0
    for shape in out_shapes:
        pages = math.prod(shape[:-2]) * (shape[-2] // TILE) * (shape[-1] // TILE)
        share += -(-pages // max(1, banks)) * BF16_TILE_BYTES
    return share


def largest_kb(Kt, cap=KB_MAX):
    divs = [d for d in range(1, min(Kt, cap) + 1) if Kt % d == 0]
    return divs[-1]


# ====================================================================================================================
# L1 solve (l1_ledger.md: F_mm)
# ====================================================================================================================


def packet_tiles(max_pkt, P):
    """Transport unit (mechanism cap): one packet lands in one core's slot, at most the fabric's max payload."""
    return max(1, min(max_pkt, P))


def l1_footprint(
    geo,
    sd,
    Kt,
    kb,
    res_kt,
    t_a,
    t_w,
    land_pages,
    max_pkt,
    port_batch=PORT_BATCH,
    finish_lag=0,
    d_stream=D_STREAM,
    d_shared=D_SHARED,
    d_fin=D_FIN,
):
    CM, CN, P = geo["CM"], geo["CN"], geo["P"]
    shared_win, stream_win = (CM * kb, CN * kb) if sd == -1 else (CN * kb, CM * kb)
    t_sh, t_st = (t_a, t_w) if sd == -1 else (t_w, t_a)
    chunks_shared = geo["chunks_m"] if sd == -1 else geo["chunks_n"]
    shared_cross = CM if sd == -1 else CN
    f = chunks_shared * shared_cross * res_kt * t_sh
    f += (d_shared * shared_win * t_sh) if res_kt < Kt else 0
    f += d_stream * stream_win * t_st
    f += (finish_lag + 1) * P * FP32_TILE_BYTES
    # cb_port_stage is allocated first (port cores only); cb_land and cb_finished span the matmul and port cores, so
    # they start above the larger of the two bottoms
    f = max(f, 2 * port_batch * packet_tiles(max_pkt, P) * BF16_TILE_BYTES)  # cb_port_stage, as allocated
    f += land_pages * BF16_TILE_BYTES
    f += d_fin * P * BF16_TILE_BYTES
    return f


@dataclass
class Plan:
    G: int
    sd: int
    ring: bool
    L: int
    Mt: int
    Kt: int
    Nt: int
    geo: dict
    kb: int
    nkb: int
    res_kt: int
    land_dram: bool
    n_land_slots: int
    pkt_tiles: int
    port_batch: int
    feed_ahead: int
    d_stream: int
    stagger: bool
    half_sync: bool
    sb_h: int
    sb_w: int
    rect: tuple
    strip_cells: list
    groups: list
    chips: dict  # coord -> per-chip schedule
    budget: int
    footprint: int
    finish_lag: int = 0
    push_depth: int = PUSH_DEPTH
    push_order: int = PUSH_ORDER
    push_async: int = PUSH_ASYNC
    res_spread: bool = False
    sh_ahead: int = 0
    st_ahead: int = 0
    # shared-operand row sender at the row's last (highest x) core instead of its first: the NoC 1 multicast runs
    # west, so from the first core it travels the whole torus row (through the other half and the port column)
    # before it reaches the far end of its own rectangle; from the last core it sweeps its own cores only
    sh_last: bool = False
    d_shared: int = D_SHARED
    d_land: int = D_LAND
    d_fin: int = D_FIN
    fold: bool = False  # remainder fold (FOLD_POLICY)
    line_col: int = 0  # column line subblocks on the fold (LINE_COL_POLICY): 0 off, 1 per piece by count, 2 always
    kb_solve: int = 0  # the solve's K-block before the packed4_feed K-block rule (stack_rule compares these)
    rem_alt: bool = False  # fold: half 1's remainder columns first (plan key "rem_alt")
    rem_skip: bool = False  # fold: skip unused remainder-column reads (plan key "rem_skip")
    ot_d: int = 0  # owner tail depth (K-blocks of the last piece run row-outer; OT_POLICY)
    ot_rows: int = OT_ROWS  # owner tail rows per finish group
    ot_halve: int = OT_HALVE  # owner tail finish groups halve down to ot_rows
    ot_defer: int = OT_DEFER  # owner tail: one later K-block between a group's push and its finish
    fast_handoff: bool = True  # raw MATH hand-off (FAST_HANDOFF)
    a_noc: int = 1  # a_feed_noc: NoC of the shared A reads (1 NoC 1, 0 NoC 0, 2 alternate tiles); scatter -1 only
    a_stag: bool = False  # a_feed_noc: shared-operand row senders on the diagonal; scatter -1 only
    a_dyn: bool = False  # a_feed_noc: dynamic NoC mode with every shared read on NoC 1 (control)


def owner_tail_depth(sd, fold, nkb, nkb_res, res_spread, d_stream, d_shared, want):
    """The deepest owner tail <= want whose K-blocks' windows the feed already holds at once: every one of them in the
    stream ring (<= d_stream) and its streamed shared-operand windows in the K-suffix ring (<= d_shared); a K-prefix
    before it (<= nkb - 1). 0 where it does not apply (scatter -2, no remainder fold: no row subblocks)."""
    if sd != -1 or not fold or nkb < 2:
        return 0
    prefix_suffix = 0 < nkb_res < nkb

    def streamed(b):
        if not prefix_suffix:
            return nkb_res == 0
        resident = ((b + 1) * nkb_res // nkb != b * nkb_res // nkb) if res_spread else b < nkb_res
        return not resident

    best = 0
    for d in range(1, min(want, nkb - 1) + 1):
        n_str = sum(1 for b in range(nkb - d, nkb) if streamed(b))
        if d <= d_stream and n_str <= d_shared:
            best = d
    return best


def _land_slots(G, ring, C):
    """Land-all slots per core = the most arrivals any core consumes in one call (from the schedule itself): (G-1) C on
    a ring; on a line an interior chip takes (G+1) C (East relays, West relays, and two arrivals per owner chunk)."""
    order = [(0, c) for c in range(C)]
    if ring:
        return (G - 1) * C
    return max(sum(len(pc["arr"]) for pc in line_schedule(p, G, order)) for p in range(G))


def solve_plan(
    Mt,
    Kt,
    Nt,
    G,
    sd,
    ring,
    L,
    rect,
    fidelity,
    max_pkt,
    t_a,
    t_w,
    budget,
    overrides,
    mesh_shape,
    cluster_axis,
    groups,
    finish_lag=0,
):
    # halves stack ("x" / "y"): make_plan solves each and picks one (stack_rule)
    stack = overrides.get("stack") or "x"
    chunks = overrides.get("chunks")
    if chunks is not None:
        blk_rows, blk_cols = (Mt, Nt // G) if sd == -1 else (Mt // G, Nt)
        h0 = block_halves(blk_rows, blk_cols)[0]
        cm, cn = (int(chunks), 1) if h0.nr > h0.nc else (1, int(chunks))
    else:
        cm, cn = chunk_rule(Mt, Kt, Nt, G, sd, rect, L, fidelity, max_pkt, t_w if sd == -1 else t_a, stack)
    while True:
        geo = make_geometry(Mt, Nt, G, sd, cm, cn, rect, stack)
        C = geo["chunks_m"] * geo["chunks_n"]
        P = geo["P"]
        n_slots = _land_slots(G, ring, C)
        land = overrides.get("landing") or ("l1" if n_slots * P * BF16_TILE_BYTES <= LAND_BUDGET else "dram")
        land_dram = land == "dram"
        d_land = int(overrides.get("d_land") or D_LAND)
        d_stream_f = int(overrides.get("d_stream") or D_STREAM)
        d_shared = int(overrides.get("d_shared") or D_SHARED)
        d_fin = int(overrides.get("d_fin") or D_FIN)
        land_pages = d_land * P if land_dram else n_slots * P
        kb_forced = overrides.get("kb")
        divisors = [d for d in range(1, min(Kt, KB_MAX) + 1) if Kt % d == 0][::-1]
        if kb_forced is not None:
            divisors = [int(kb_forced)]
        cyc = _cycles_per_tile(fidelity)
        kb_min_bound = math.ceil(2 * FEED_STEP_S * AICLK_HZ / max(1, P * cyc))
        kb_min = next((d for d in divisors[::-1] if d >= kb_min_bound), divisors[0])
        res_forced = overrides.get("res_kt")
        chosen = None
        port_batch = int(overrides.get("port_batch") or PORT_BATCH)
        fp = lambda kb, res: l1_footprint(
            geo, sd, Kt, kb, res, t_a, t_w, land_pages, max_pkt, port_batch, finish_lag, d_stream_f, d_shared, d_fin
        )
        if res_forced is None:
            for kb in divisors:
                if kb < kb_min and kb != divisors[0]:
                    break
                if fp(kb, Kt) <= budget:
                    chosen = (kb, Kt)
                    break
            if chosen is None:
                kb = kb_min
                if sd == -1:
                    res = (Kt // kb) * kb
                    while res > 0 and fp(kb, res) > budget:
                        res -= kb
                else:
                    res = 0
                if fp(kb, res) <= budget:
                    chosen = (kb, res)
        else:
            kb = divisors[0]
            res = min(Kt, (int(res_forced) // kb) * kb)
            if sd == -2 and res not in (0, Kt):
                res = 0
            while res > 0 and fp(kb, res) > budget:
                res -= kb
            chosen = (kb, res)
        if chosen is not None and fp(*chosen) <= budget:
            break
        # P too large for L1: cut the halves further along the side with the larger per-core extent
        h0 = geo["halves"][0]
        if geo["CM"] >= geo["CN"] and geo["chunks_m"] < h0.nr:
            cm = geo["chunks_m"] + 1
        elif geo["chunks_n"] < h0.nc:
            cn = geo["chunks_n"] + 1
        elif geo["chunks_m"] < h0.nr:
            cm = geo["chunks_m"] + 1
        else:
            raise RuntimeError("matmul_reduce_scatter: no blocking fits L1")
    kb, res_kt = chosen
    CM, CN = geo["CM"], geo["CN"]
    sb_h, sb_w = subblock(CM, CN, 8)  # full-sync subblock; make_plan picks the final one (half_sync_ok)
    pkt = packet_tiles(max_pkt, P)
    return dict(
        geo=geo,
        kb=kb,
        nkb=Kt // kb,
        res_kt=res_kt,
        land_dram=land_dram,
        n_land_slots=n_slots,
        pkt_tiles=pkt,
        sb_h=sb_h,
        sb_w=sb_w,
        port_batch=port_batch,
        footprint=fp(kb, res_kt),
        d_land=d_land,
        d_shared=d_shared,
        d_fin=d_fin,
        d_stream_forced=d_stream_f if overrides.get("d_stream") is not None else None,
    )


def _dram_bytes(sol, G, Kt, sd, t_a, t_w):
    """Modelled DRAM bytes per chip of one solved blocking (the re-read traffic policy's ranking): the shared operand's
    resident K-prefix once plus its K-suffix once per piece that covers a row (sd -1: A, re-read chunks_n x G times per
    row), the streamed operand once per piece that covers a column (W, chunks_m x G times), and with DRAM landing every
    arrival written by the router and read back by its core (2 x the land slots of a core x P x the used cores)."""
    geo, res = sol["geo"], sol["res_kt"]
    live = [h for h in geo["halves"] if not h.empty]
    t_sh, t_st = (t_a, t_w) if sd == -1 else (t_w, t_a)
    cm, cn = geo["chunks_m"], geo["chunks_n"]
    rows, cols = (lambda h: h.nr, lambda h: h.nc) if sd == -1 else (lambda h: h.nc, lambda h: h.nr)
    per_shared, per_stream = (cn, cm) if sd == -1 else (cm, cn)
    shared = sum(rows(h) * (res + (Kt - res) * G * per_shared) for h in live) * t_sh
    stream = sum(cols(h) * Kt * G * per_stream for h in live) * t_st
    cores = sum(h.n_row * h.n_col for h in live)
    land = 2 * sol["n_land_slots"] * geo["P"] * cores * BF16_TILE_BYTES if sol["land_dram"] else 0
    return shared + stream + land


def half_sync_ok(CM, CN, fidelity):
    """Whether the half-sync output subblock (<= 4 fp32 tiles) keeps the raw K-block loop FPU-bound: the loop unpacks
    sb_h + sb_w tiles per K step for sb_h * sb_w tile-matmuls, so a thin subblock at a cheap fidelity turns it
    unpack-bound. Measured (Perf 1, integration, same lease): 2x1 at HiFi2 (1.5) ran +2.4 % / +3.5 %
    (glm53_dense_ffn_down) in half sync and level with the round start in full sync with the per-tile MOP; 1x3 at
    HiFi2 (1.33) won on one machine type (kimi_k3_dense_ffn_down_ring -7 %) and lost on the other (+3.5 %, full sync
    -1.9 %): full sync; 4x1 / 1x4 / 2x2 at HiFi2 (1.25 / 1.25 / 1.0), 1x3 at HiFi3 (0.89), 1x1 at HiFi4 (1.0) won in
    half sync on both."""
    h, w = subblock(CM, CN, 4)
    return (h + w) / (h * w) * 32 / _cycles_per_tile(fidelity) <= HALF_SYNC_MAX_UNPACK


def subblock(CM, CN, limit):
    """Largest h x w <= limit with h | CM and w | CN (ties: wider)."""
    best = (1, 1)
    for h in range(1, CM + 1):
        if CM % h:
            continue
        for w in range(1, CN + 1):
            if CN % w or h * w > limit:
                continue
            if h * w > best[0] * best[1] or (h * w == best[0] * best[1] and w > best[1]):
                best = (h, w)
    return best


# ====================================================================================================================
# Schedules (transport order)
# ====================================================================================================================

EAST, WEST = 0, 1
ACT_STORE = 2


def chunk_order(geo, sd):
    """Pieces of one owner step: outer = streamed-axis chunk, inner = shared-axis chunk (the resident ring of the
    shared operand then cycles through its regions exactly once per inner loop)."""
    cm, cn = geo["chunks_m"], geo["chunks_n"]
    if sd == -1:  # shared = A, its axis is m
        return [(m, n) for n in range(cn) for m in range(cm)]
    return [(m, n) for m in range(cm) for n in range(cn)]


def ring_schedule(p, G, d, order):
    sign = 1 if d == EAST else -1
    out = []
    for t in range(G):
        o = (p - sign * (1 + t)) % G
        for cm, cn in order:
            out.append(dict(o=o, cm=cm, cn=cn, arr=[] if t == 0 else [d], act=d if t < G - 1 else ACT_STORE))
    return out


def line_schedule(p, G, order):
    east = [dict(o=o, arr=[EAST] if p > 0 else [], act=EAST) for o in range(G - 1, p, -1)]
    west = [dict(o=o, arr=[WEST] if p < G - 1 else [], act=WEST) for o in range(0, p)]
    owner = [dict(o=p, arr=([EAST] if p > 0 else []) + ([WEST] if p < G - 1 else []), act=ACT_STORE)]
    blocks = (east + west if p <= G - 1 - p else west + east) + owner
    return [dict(b, cm=cm, cn=cn) for b in blocks for cm, cn in order]


def schedules(G, ring, order):
    """{position: [half 0 pieces, half 1 pieces]} with thresholds, landing slots and region fills filled in."""
    out = {}
    for p in range(G):
        if ring:
            out[p] = [ring_schedule(p, G, EAST, order), ring_schedule(p, G, WEST, order)]
        else:
            s = line_schedule(p, G, order)
            out[p] = [s, [dict(x, arr=list(x["arr"])) for x in s]]
    for p in range(G):
        for h in range(2):
            seen_regions = set()
            k = [0, 0]
            slot = 0
            for pc in out[p][h]:
                arrs = []
                for d in pc["arr"]:
                    k[d] += 1
                    arrs.append(dict(d=d, thr=k[d], slot=slot))
                    slot += 1
                pc["arrs"] = arrs
                region = (pc["cm"], pc["cn"])
                pc["fill_key"] = region
    return out


def send_units(sched_p, ring, d):
    """Pieces chip p sends in direction d, in send order: [(piece index, half mask)]."""
    halves = [d] if ring else [0, 1]
    units = []
    for i, pc in enumerate(sched_p[halves[0]]):
        if pc["act"] == d:
            units.append(i)
    return units, halves


# ====================================================================================================================
# The plan
# ====================================================================================================================


def make_plan(mesh_device, a_shape, w_shape, a_dtype, w_dtype, *, overrides, **kw):
    """The plan: the halves stack forced (plan key "stack") or, by default, stack_rule over the plans solved with the
    halves side by side and stacked."""
    if overrides.get("stack") is not None or not STACK_POLICY:
        return _make_plan(mesh_device, a_shape, w_shape, a_dtype, w_dtype, overrides=overrides, **kw)
    px = _make_plan(mesh_device, a_shape, w_shape, a_dtype, w_dtype, overrides={**overrides, "stack": "x"}, **kw)
    try:
        py = _make_plan(mesh_device, a_shape, w_shape, a_dtype, w_dtype, overrides={**overrides, "stack": "y"}, **kw)
    except (RuntimeError, AssertionError, ValueError):  # no stacked blocking fits
        return px
    return stack_rule(px, py)


def _make_plan(
    mesh_device,
    a_shape,
    w_shape,
    a_dtype,
    w_dtype,
    *,
    cluster_axis,
    scatter_dim,
    ring,
    num_links,
    fidelity,
    overrides,
    l1_out_bytes,
    half_ok=False,
):
    mesh_shape = tuple(mesh_device.shape)
    groups = build_groups(mesh_shape, cluster_axis)
    G = len(groups[0])
    Mt, Kt, Nt = a_shape[-2] // TILE, a_shape[-1] // TILE, w_shape[-1] // TILE
    grid = mesh_device.compute_with_storage_grid_size()
    strip = overrides.get("strip") or "col"
    rect, cells = matmul_rect(grid.x, grid.y, strip)
    L = num_links
    if len(cells) < 2 * L:
        raise ValueError(f"matmul_reduce_scatter: the transport strip has {len(cells)} cells, {2 * L} needed")
    max_pkt = max(1, ttnn.get_tt_fabric_max_payload_size_bytes() // BF16_TILE_BYTES)
    t_a, t_w = ttnn.tile_size(a_dtype), ttnn.tile_size(w_dtype)
    budget = l1_bank_bytes(mesh_device) - L1_HEADROOM - l1_out_bytes
    solve = lambda lag: solve_plan(
        Mt,
        Kt,
        Nt,
        G,
        scatter_dim,
        ring,
        L,
        rect,
        fidelity,
        max_pkt,
        t_a,
        t_w,
        budget,
        overrides,
        mesh_shape,
        cluster_axis,
        groups,
        finish_lag=lag,
    )
    kb_explicit = overrides.get("kb")  # the caller's (the re-read policy below pins its solve's kb)
    sol = solve(0)
    # re-read traffic policy (REREAD_POLICY): partial residency re-reads the shared K-suffix per piece; re-solve with
    # fewer chunks and either landing at the default kb, keep the fewest modelled DRAM bytes (ties: the default)
    if int(overrides.get("reread", REREAD_POLICY)) and scatter_dim == -1 and 0 < sol["res_kt"] < Kt:
        geo0 = sol["geo"]
        c0 = max(geo0["chunks_m"], geo0["chunks_n"])  # the "chunks" override cuts along the halves' longer side
        if geo0["chunks_m"] == 1 or geo0["chunks_n"] == 1:  # 1D chunking (a 2D cut is the solve's L1 fallback)
            fixed = {k: overrides[k] for k in ("chunks", "kb", "landing") if overrides.get(k) is not None}
            best = (_dram_bytes(sol, G, Kt, scatter_dim, t_a, t_w), {})
            for C in range(c0, 0, -1):
                for land in ("dram", "l1"):
                    trial = {**dict(chunks=C, kb=sol["kb"], landing=land), **fixed}
                    base_overrides, overrides = overrides, {**overrides, **trial}
                    try:
                        s = solve(0)
                    except RuntimeError:  # does not fit L1 at this kb
                        s = None
                    overrides = base_overrides
                    if s is None:
                        continue
                    b = _dram_bytes(s, G, Kt, scatter_dim, t_a, t_w)
                    if b < best[0] * 0.99:
                        best = (b, trial)
            if best[1]:
                overrides = {**overrides, **best[1]}
                sol = solve(0)
    if int(overrides.get("p4f", P4F_POLICY)) and scatter_dim == -1 and 0 < sol["res_kt"] < Kt:
        pol = dict(
            res_spread=1,
            d_fin=1,
            d_stream=P4F_DEPTH,
            d_shared=P4F_DEPTH,
            sh_ahead=P4F_AHEAD,
            st_ahead=P4F_AHEAD,
        )
        if sol["land_dram"]:
            pol["d_land"] = 1
        base_overrides = overrides
        overrides = {**pol, **base_overrides}  # explicit overrides win
        sol = solve(0)
        # one more stream window where it fits without lowering res_kt
        if "d_stream" not in base_overrides:
            pol.update(d_stream=P4F_DEPTH + 1)
            trial = {**pol, **base_overrides}
            overrides, sol_x = trial, None
            sol_x = solve(0)
            if sol_x["res_kt"] == sol["res_kt"]:
                sol = sol_x
            else:
                overrides = {**dict(pol, d_stream=P4F_DEPTH), **base_overrides}
    # packed4_feed K-block rule (KB_RULE): grow kb toward HANDOFF_MIN_CYC FPU cycles per subblock per K-block where the
    # solve keeps the chunking, the landing, the shared window depth and some resident K-prefix
    kb_solve = sol["kb"]
    if (
        int(overrides.get("kb_rule", KB_RULE))
        and kb_explicit is None
        and int(overrides.get("p4f", P4F_POLICY))
        and scatter_dim == -1
        and 0 < sol["res_kt"] < Kt
    ):
        g0 = sol["geo"]
        half = half_ok and half_sync_ok(g0["CM"], g0["CN"], fidelity)
        sh, sw = subblock(g0["CM"], g0["CN"], 4 if half else 8)
        kb_h = math.ceil(HANDOFF_MIN_CYC / (sh * sw * _cycles_per_tile(fidelity)))
        ups = [d for d in range(1, min(Kt, KB_MAX) + 1) if Kt % d == 0 and kb_solve < d <= kb_h]
        keep = lambda x: (x["geo"]["chunks_m"], x["geo"]["chunks_n"], x["land_dram"], x["d_shared"])
        for kb_up in ups[::-1]:
            base_overrides, overrides = overrides, {**overrides, "kb": kb_up}
            try:
                s_up = solve(0)
            except RuntimeError:
                s_up = None
            if s_up is not None and keep(s_up) == keep(sol) and s_up["res_kt"] > 0:
                sol = s_up
                break
            overrides = base_overrides
    # finish_lag: the largest lag <= FINISH_LAG whose extra fp32 cb_partial slots leave the plan (C, kb, res_kt,
    # landing) unchanged. Carve-outs, measured (perf_experiments/finish_lag_overlap, integration): a deferred finish
    # and its send run at the next K-block boundary, so at C = 1 (no downstream slack: glm53_o_proj +4.8 us,
    # mimo_v26_flash_o_proj +4.8 us fastest chip) and below 3 K-blocks per piece (the send slips by half a piece:
    # kimi_k27_dflash_fc, nkb 2, +7 %) there is no lag; a lag that costs residency loses more than it hides
    # (kimi_k3_dense_ffn_down_packed4_ring, res_kt 108 -> 96: +7.7 us). The override forces a lag.
    finish_lag = 0
    key = lambda s: (s["geo"]["chunks_m"], s["geo"]["chunks_n"], s["kb"], s["res_kt"], s["land_dram"])
    if overrides.get("finish_lag") is not None:
        finish_lag = int(overrides["finish_lag"])
        sol = solve(finish_lag) if finish_lag > 0 else sol
    elif (
        sol["geo"]["chunks_m"] * sol["geo"]["chunks_n"] >= FINISH_LAG_MIN_CHUNKS
        and sol["nkb"] >= FINISH_LAG_MIN_KBLOCKS
    ):
        for lag in range(FINISH_LAG, 0, -1):
            sol_lag = solve(lag)
            if key(sol_lag) == key(sol):
                sol, finish_lag = sol_lag, lag
                break
    geo = sol["geo"]
    # DEST sync and the output subblock: the caller's half sync unless its subblock would be unpack-bound
    half_sync = half_ok and half_sync_ok(geo["CM"], geo["CN"], fidelity)
    if overrides.get("half_sync") is not None:  # measurement override (never half sync on a full-sync caller)
        half_sync = half_ok and bool(overrides["half_sync"])
    sb_h, sb_w = subblock(geo["CM"], geo["CN"], 4 if half_sync else 8)
    # remainder fold: where it lowers the busiest core's tiles (scatter -1); 1 x w subblocks, w <= the DEST half
    p_nom, p_fold = fold_gain(geo, scatter_dim)
    if overrides.get("fold") is not None:
        fold = bool(int(overrides["fold"])) and scatter_dim == -1
    else:
        fold = bool(FOLD_POLICY) and p_fold < p_nom
    if fold:
        sb_h, sb_w = 1, min(4 if half_sync else 8, geo["CN"])
    # column line subblocks: the fold in half sync (the row MOP) only
    line_col = 0
    if fold and half_sync:
        line_col = int(overrides["sb_col"]) if overrides.get("sb_col") is not None else LINE_COL_POLICY
    # column senders of the stream multicast: staggered where the feed paces the matmul (_stagger)
    t_st = t_w if scatter_dim == -1 else t_a
    stream_win_bytes = (geo["CN"] if scatter_dim == -1 else geo["CM"]) * sol["kb"] * t_st
    t_mm = geo["P"] * sol["kb"] * _cycles_per_tile(fidelity) / AICLK_HZ
    t_feed = stream_win_bytes / FEED_READ_BPS + stream_win_bytes / FEED_MCAST_BPS
    C = geo["chunks_m"] * geo["chunks_n"]
    stagger = bool(overrides["stagger"]) if overrides.get("stagger") is not None else _stagger(C, t_mm, t_feed)
    # streamed-operand windows: D_STREAM, plus one more (up to D_STREAM_MAX) for each that still fits the budget at the
    # solved (C, kb, res_kt). The extra window is the column sender's look-ahead slot (reader kernel); it pays where the
    # feed paces the matmul, the same test as the stagger. Carve-out, measured: elsewhere a 3rd window lost
    # (deepseek_v3_q_a_proj, d_stream 3 vs 2: +4.9 % / +4.7 % fastest / slowest chip on one machine type)
    d_stream = D_STREAM
    while (
        sol["d_stream_forced"] is None
        and stagger
        and d_stream < D_STREAM_MAX
        and sol["footprint"] + (d_stream + 1 - D_STREAM) * stream_win_bytes <= budget
    ):
        d_stream += 1
    if sol["d_stream_forced"] is not None:  # forced: already in the solve's footprint (res_kt re-solved to fit)
        d_stream = sol["d_stream_forced"]
    prefix_suffix = scatter_dim == -1 and 0 < sol["res_kt"] < Kt
    res_spread = bool(int(overrides.get("res_spread", 0))) and prefix_suffix
    # look-ahead depths (windows in flight past the one being sent): each needs a free slot and a read trid
    sh_ahead = min(int(overrides.get("sh_ahead", 0)), sol["d_shared"] - 1, 3) if prefix_suffix else 0
    st_ahead = min(int(overrides.get("st_ahead", 0)), d_stream - 1, 3)
    order = chunk_order(geo, scatter_dim)
    sched = schedules(G, ring, order)
    most = max(sum(len(pc["arrs"]) for pc in sched[p][h]) for p in sched for h in range(2))
    # owner tail: the deepest the held windows allow, up to OT_D_MAX (or the "ot_d" override, clamped the same way)
    ot_want = int(overrides["ot_d"]) if overrides.get("ot_d") is not None else (OT_D_MAX if OT_POLICY else 0)
    ot_d = owner_tail_depth(
        scatter_dim,
        fold,
        sol["nkb"],
        sol["res_kt"] // sol["kb"],
        res_spread,
        d_stream,
        sol["d_shared"],
        ot_want,
    )
    assert most <= sol["n_land_slots"], f"a core receives {most} arrivals, {sol['n_land_slots']} landing slots"
    return Plan(
        G=G,
        sd=scatter_dim,
        ring=ring,
        L=L,
        Mt=Mt,
        Kt=Kt,
        Nt=Nt,
        geo=geo,
        kb=sol["kb"],
        nkb=sol["nkb"],
        res_kt=sol["res_kt"],
        land_dram=sol["land_dram"],
        n_land_slots=sol["n_land_slots"],
        pkt_tiles=sol["pkt_tiles"],
        port_batch=sol["port_batch"],
        feed_ahead=int(overrides.get("feed_ahead", FEED_AHEAD)),
        d_stream=d_stream,
        stagger=stagger,
        sb_h=sb_h,
        sb_w=sb_w,
        half_sync=half_sync,
        rect=rect,
        strip_cells=cells,
        groups=groups,
        chips=sched,
        budget=budget,
        footprint=sol["footprint"]
        + (0 if sol["d_stream_forced"] is not None else (d_stream - D_STREAM) * stream_win_bytes),
        finish_lag=finish_lag,
        push_depth=int(overrides.get("push_depth") or PUSH_DEPTH),
        push_order=int(overrides["push_order"]) if overrides.get("push_order") is not None else PUSH_ORDER,
        push_async=int(overrides["push_async"]) if overrides.get("push_async") is not None else PUSH_ASYNC,
        res_spread=res_spread,
        sh_ahead=sh_ahead,
        st_ahead=st_ahead,
        # shared-operand row sender at the row's far (last) core: the NoC 1 multicast runs west, so from the first
        # core it wraps the whole torus row (the other half, the port column) before reaching its own rectangle's far
        # end. Measured (perf_experiments/packed4_feed, same lease vs the round start): all six scatter_dim -2 cases
        # faster (mimo_v26_flash_o_proj -4.0 / -6.8 %, kimi_k31_q_a_proj_rows -4.1 / -6.8 %, glm53_q_a_proj_rows
        # -3.6 / -7.0 %). Carve-out, measured: scatter_dim -1 keeps the first core (kimi_k3_dense_ffn_down_ring
        # +7.6 / +8.0 %, deepseek_v3_q_a_proj +2.6 / +1.7 %). Override "sh_last": 0 / 1 forces it.
        sh_last=bool(int(overrides["sh_last"])) if overrides.get("sh_last") is not None else scatter_dim != -1,
        d_shared=sol["d_shared"],
        d_land=sol["d_land"],
        d_fin=sol["d_fin"],
        fold=fold,
        line_col=line_col,
        kb_solve=kb_solve,
        rem_alt=bool(int(overrides.get("rem_alt", REM_SPREAD_POLICY))) and fold,
        rem_skip=bool(int(overrides.get("rem_skip", REM_SPREAD_POLICY))) and fold,
        ot_d=ot_d,
        ot_rows=max(1, int(overrides.get("ot_rows") or OT_ROWS)),
        ot_halve=int(overrides["ot_halve"]) if overrides.get("ot_halve") is not None else OT_HALVE,
        ot_defer=int(overrides["ot_defer"]) if overrides.get("ot_defer") is not None else OT_DEFER,
        fast_handoff=bool(int(overrides.get("fast_handoff", FAST_HANDOFF))),
        # A feed: by default only where A has a K-suffix (re-read every piece); an override forces it on scatter -1
        a_noc=int(overrides.get("a_noc", A_FEED_NOC if prefix_suffix else 1)) if scatter_dim == -1 else 1,
        a_stag=bool(int(overrides.get("a_stag", A_FEED_STAG if prefix_suffix else 0))) and scatter_dim == -1,
        a_dyn=bool(int(overrides.get("a_dyn", 0))) and scatter_dim == -1,
    )


def port_cells(plan):
    """{(d, l): logical cell} on the transport strip (nearest the Ethernet row first: the strip's top cells are the
    closest to the Ethernet cores)."""
    L = plan.L
    return {(d, l): plan.strip_cells[d * L + l] for d in range(2) for l in range(L)}


# ====================================================================================================================
# Per-chip tables
# ====================================================================================================================


def _core_lists(plan):
    """Per half: [(x, y, i_r, i_c, link, k_global)] and per (d, l) the port's core list [(half, idx in half list)]."""
    geo, sd, L = plan.geo, plan.sd, plan.L
    per_half = []
    k_global = 0
    for h in geo["halves"]:
        cores = []
        if not h.empty:
            for idx, (x, y) in enumerate(h.cores()):
                i_r, i_c = h.index(x, y, sd)
                cores.append(dict(x=x, y=y, i_r=i_r, i_c=i_c, link=idx % L, k=k_global))
                k_global += 1
        per_half.append(cores)
    return per_half, k_global


def _port_core_list(per_half, halves, l):
    return [(h, c) for h in halves for c in per_half[h] if c["link"] == l]


def piece_table(pieces):
    words = []
    for pc in pieces:
        w0 = pc["o"] | (pc["cm"] << 8) | (pc["cn"] << 16) | (pc["act"] << 24) | (pc.get("fill", 0) << 26)
        arrs = pc["arrs"]
        w1 = len(arrs)
        for i, a in enumerate(arrs):
            w1 |= a["d"] << (2 + i)
            w1 |= a["thr"] << (8 + 12 * i)
        words += [w0, w1]
    return words


def chunk_table(half):
    if half.empty:
        return []
    return [r0 | (nr << 16) for r0, nr in half.rows] + [c0 | (nc << 16) for c0, nc in half.cols]


def mark_fills(pieces, sd):
    """fill = 1 on the first piece of each shared-operand region (sd -1: chunk m; sd -2: chunk n)."""
    seen = set()
    for pc in pieces:
        region = pc["cm"] if sd == -1 else pc["cn"]
        pc["fill"] = 0 if region in seen else 1
        seen.add(region)


# ====================================================================================================================
# Descriptor
# ====================================================================================================================


def _crs(cells):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cells])


def _rect_crs(x0, y0, w, h):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0 + w - 1, y0 + h - 1))])


def _dm(risc, noc, dynamic=False):
    cfg = ttnn.DataMovementConfigDescriptor(
        processor=getattr(ttnn.DataMovementProcessor, risc), noc=getattr(ttnn.NOC, noc)
    )
    if dynamic:  # both RISCs of a core may issue on either NoC (separate command buffers, shared barrier counters)
        cfg.noc_mode = ttnn.NOC_MODE.DM_DYNAMIC_NOC
    return cfg


def _stagger(chunks, t_mm, t_feed):
    """Column senders of the stream multicast staggered down the column (False: all on the half's top row).

    With every column sender on the top row their DRAM reads and multicasts contend (measured, perf_experiments/
    stream_feed_split: deepseek_v3_o_proj -7 % fastest / -10 % slowest chip), which costs only where that serial feed
    paces the matmul: t_feed (one window's reads + multicast) above t_mm (the core block's matmul of one window).
    Carve-outs, measured: where the matmul paces (t_mm >= t_feed) the stagger's longer multicast path is a pure cost
    (glm53_dense_ffn_down_packed4 slowest chip +1.4 %, kimi_k3_kda_o_proj_ring (HiFi3) slowest +1.9 %); at one chunk
    per half (each ring step one piece, no slack in the first step) it lost even when feed-paced (glm53_o_proj
    +2.3 %, deepseek_v3_q_a_proj +3.9 us, glm53_qkv_a_rows +0.4 us fastest chip)."""
    return chunks >= STAGGER_MIN_CHUNKS and t_feed > t_mm


def _is_stream_sender(c, half, stagger):
    """Whether core c of `half` is its column's stream multicast sender (ColumnMajor groups, one per column of the
    half; Staggered puts column i's sender on row i mod h)."""
    dy = c["y"] - half.y0
    return dy == ((c["x"] - half.x0) % half.h if stagger else 0)


def _cb(index, pages, page_size, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=pages * page_size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def create_mesh_program_descriptor(
    mesh_device, plan, a, w, out, res, *, compute_config, cluster_axis, out_hi=None, split_cols=None
):
    """res: the op's persistent resources (mailbox tensor, DRAM landing scratch, global semaphore addresses).

    out / out_hi: the owner block's output tensors. Without a split out_hi is None and every column goes to out; with
    one, the per-device output's tile columns [0, split_cols) go to out (row stride split_cols) and the rest to out_hi
    (row stride out_cols - split_cols), both written by the writer's store_block."""
    geo, sd, L, G = plan.geo, plan.sd, plan.L, plan.G
    halves = geo["halves"]
    CM, CN, P = geo["CM"], geo["CN"], geo["P"]
    kb, nkb, Kt = plan.kb, plan.nkb, plan.Kt
    res_kt = plan.res_kt
    nkb_res = res_kt // kb
    chunks_m, chunks_n = geo["chunks_m"], geo["chunks_n"]
    chunks_shared = chunks_m if sd == -1 else chunks_n
    a_t, w_t = ttnn.tile_size(a.dtype), ttnn.tile_size(w.dtype)
    shared_t, stream_t = (a, w) if sd == -1 else (w, a)
    shared_tb, stream_tb = (a_t, w_t) if sd == -1 else (w_t, a_t)
    shared_win = CM * kb if sd == -1 else kb * CN
    stream_win = kb * CN if sd == -1 else CM * kb
    per_half, n_cores_total = _core_lists(plan)
    ports = port_cells(plan)
    virt = lambda x, y: mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    live = [h for h in range(2) if not halves[h].empty]
    used_cells = [(c["x"], c["y"]) for h in live for c in per_half[h]]
    rx0, ry0, rw, rh = plan.rect
    rect_crs = _rect_crs(rx0, ry0, rw, rh)
    port_crs = _crs(sorted(ports.values()))
    half_crs = {h: _rect_crs(halves[h].x0, halves[h].y0, halves[h].w, halves[h].h) for h in live}
    used_crs = ttnn.CoreRangeSet([r for h in live for r in half_crs[h].ranges()])
    used_port_crs = ttnn.CoreRangeSet(list(used_crs.ranges()) + list(port_crs.ranges()))

    mailbox_addr = int(res["mailbox"].buffer_address())
    scratch = res.get("scratch")
    scratch_addr = int(scratch.buffer_address()) if scratch is not None else 0
    ready_addr = res["ready_addr"]
    arrived_addr = res["arrived_addr"]  # [stream]: each matmul core's own arrival counter (global semaphores)
    scratch_ct = list(
        (ttnn.TensorAccessorArgs(scratch) if scratch is not None else ttnn.TensorAccessorArgs()).get_compile_time_args()
    )
    a_addr, w_addr, out_addr = int(a.buffer_address()), int(w.buffer_address()), int(out.buffer_address())
    shared_addr, stream_addr = (a_addr, w_addr) if sd == -1 else (w_addr, a_addr)
    out_cols = geo["blk_cols"]
    # output split: tile columns < split_cols to out, the rest to out_hi (no split: split_cols = out_cols, out_hi
    # aliases out and is never addressed)
    if out_hi is None:
        out_hi, split_cols = out, out_cols
    assert 0 < split_cols <= out_cols, f"split at tile column {split_cols} of {out_cols}"
    out_hi_addr = int(out_hi.buffer_address())

    # the shared operand's line spans both halves when their pieces read the same shared-operand slices
    span_shared = len(live) == 2 and _shared_lines_match(plan)
    # split shared reads: on scatter_dim -2 the shared operand (W) is the call's dominant DRAM read (its resident fill
    # sets piece 0), so the row senders read every other tile on NoC 0 beside the NoC 1 multicast; this needs dynamic
    # NoC mode on the matmul cores' reader and writer (one mode per core). Carve-out, measured
    # (perf_experiments/shared_feed_split): on scatter_dim -1 (A shared) the NoC 0 reads compete with the binding NoC 0
    # W stream and dynamic mode itself measured slower (deepseek_v3_o_proj +19 us, kimi_k27_dflash_fc +7 us fastest
    # chip): dedicated mode, every shared read on NoC 1, as before.
    split_rd = sd == -2
    # a_feed_noc: scatter -1 A reads off NoC 1 (a_noc 0: all on NoC 0, 2: alternate tiles) or the dynamic-mode control
    split_rd = split_rd or plan.a_noc != 1 or plan.a_dyn
    # writer read mode: 0 every read on its own NoC (1), 1 alternate tiles, 2 every read on the other NoC (0)
    rd_mode = 1 if sd == -2 else {1: 0, 0: 2, 2: 1}[plan.a_noc]

    # perf ablation (measurement only, MRS_ABLATE=compute,dram,mcast,land,fabric,gather,store): stub one payload, keep
    # every synchronization
    ablate = {x for x in os.environ.get("MRS_ABLATE", "").split(",") if x}
    # per-stage device zones (kernels/matmul_reduce_scatter_zones.hpp), measurement only: MRS_ZONES=1
    zone_defines = [("MRS_ZONES", "1")] if os.environ.get("MRS_ZONES", "") not in ("", "0") else []
    dm_defines = [("MRS_ABLATE_DRAM", "1")] if "dram" in ablate else []
    dm_defines += [("MRS_ABLATE_MCAST", "1")] if "mcast" in ablate else []
    dm_defines += [("MRS_ABLATE_LAND", "1")] if "land" in ablate else []
    dm_defines += [("MRS_ABLATE_STORE", "1")] if "store" in ablate else []
    dm_defines += [("MRS_ABLATE_GATHER", "1")] if "gather" in ablate else []  # push: one tile per push
    dm_defines += zone_defines
    # a_feed_noc attribution ablations: "sdram" stubs the shared operand's DRAM reads only (the writer's: A on
    # scatter -1), "tdram" the streamed operand's only (the reader's: W on scatter -1)
    rd_defines = dm_defines + ([("MRS_ABLATE_DRAM", "1")] if "tdram" in ablate and "dram" not in ablate else [])
    wr_defines = dm_defines + ([("MRS_ABLATE_DRAM", "1")] if "sdram" in ablate and "dram" not in ablate else [])
    compute_defines = [("SKIP_COMPUTE", "1")] if "compute" in ablate else []
    compute_defines += zone_defines
    port_defines = [("MRS_ABLATE_FABRIC", "1")] if "fabric" in ablate else []
    port_defines += zone_defines

    mesh_desc = ttnn.MeshProgramDescriptor()
    for grp in plan.groups:
        for pos, coord in enumerate(grp):
            sched = plan.chips[pos]
            for h in range(2):
                mark_fills(sched[h], sd)
            program = ttnn.ProgramDescriptor()
            # ---- semaphores (before any multicast / fabric attachment allocates its own)
            sems = [
                ttnn.SemaphoreDescriptor(id=SEM_FIN_ACK0 + d, core_ranges=used_crs, initial_value=0) for d in range(2)
            ]
            program.semaphores = sems
            first_mcast_sem = SEM_FIN_ACK0 + 2
            # ---- circular buffers
            # PUSH (perf_experiments/port_push, port_push_s1): no cb_port_stage. The matmul cores push their finished spans into the
            # port's staging ring at [fin_end - R x P tiles, fin_end), fin_end = the end of cb_finished: on a port core
            # that range holds no live CB (the matmul CBs are not defined there; cb_land / cb_finished are defined only
            # for their address), so the ring costs no L1 anywhere and leaves the plan unchanged.
            cbs = []
            if res_kt > 0:
                cbs.append(
                    _cb(CB_SHARED_RES, chunks_shared * nkb_res * shared_win, shared_tb, shared_t.dtype, used_crs)
                )
            if res_kt < Kt:
                cbs.append(_cb(CB_SHARED_STR, plan.d_shared * shared_win, shared_tb, shared_t.dtype, used_crs))
            cbs.append(_cb(CB_STREAM, plan.d_stream * stream_win, stream_tb, stream_t.dtype, used_crs))
            cbs.append(_cb(CB_PARTIAL, (plan.finish_lag + 1) * P, FP32_TILE_BYTES, ttnn.float32, used_crs))
            # cb_land (L1 landing) and cb_finished are also defined on the port cores: one CB has one L1 address on
            # every core of its range and on every chip (identical descriptors), so a port computes the remote slot
            # addresses from its own get_write_ptr.
            if plan.land_dram:
                cbs.append(_cb(CB_LAND, plan.d_land * P, BF16_TILE_BYTES, ttnn.bfloat16, used_crs))
            else:
                cbs.append(_cb(CB_LAND, plan.n_land_slots * P, BF16_TILE_BYTES, ttnn.bfloat16, used_port_crs))
            cbs.append(_cb(CB_FINISHED, plan.d_fin * P, BF16_TILE_BYTES, ttnn.bfloat16, used_port_crs))
            program.cbs = cbs
            # the ring's bound: every matmul-core CB is allocated contiguously from the CB base, so fin_end - CB base is
            # at least their summed sizes
            n_entries = push_entries(sum(int(cb.total_size) for cb in cbs), P, plan.push_depth)

            kernels = []
            readers, writers = {}, {}
            for h in live:
                half = halves[h]
                table = piece_table(sched[h]) + chunk_table(half)
                n_arr_total = sum(len(pc["arrs"]) for pc in sched[h])
                common_geo = dict(
                    sd_m2=1 if sd == -2 else 0,
                    CM=CM,
                    CN=CN,
                    P=P,
                    kb=kb,
                    nkb=nkb,
                    nkb_res=nkb_res,
                    fold=int(plan.fold),
                    Kt=Kt,
                    Nt=plan.Nt,
                    blk_rows=geo["blk_rows"],
                    blk_cols=geo["blk_cols"],
                    NP=len(sched[h]),
                    chunks_m=chunks_m,
                    chunks_n=chunks_n,
                    n_row=half.n_row,
                    n_col=half.n_col,
                    L=L,
                )
                named = lambda extra: [(k, int(v)) for k, v in {**common_geo, **extra}.items()]
                # reader: streamed operand + landing
                rd_rt = ttnn.RuntimeArgs()
                for c in per_half[h]:
                    rd_rt[c["x"]][c["y"]] = [c["i_r"], c["i_c"], c["link"], c["k"]] + list(arrived_addr)
                reader = ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
                    core_ranges=half_crs[h],
                    compile_time_args=list(ttnn.TensorAccessorArgs(stream_t).get_compile_time_args()) + scratch_ct,
                    named_compile_time_args=named(
                        dict(
                            cb_stream=CB_STREAM,
                            cb_land=CB_LAND,
                            t_stream=stream_tb,
                            land_dram=int(plan.land_dram),
                            d_stream=plan.d_stream,
                            feed_ahead=plan.feed_ahead,
                            st_ahead=plan.st_ahead,
                            n_land_slots=plan.n_land_slots,
                            dyn_noc=int(split_rd),
                            rem_first=int(plan.rem_alt and h == 1),
                            rem_skip=int(plan.rem_skip),
                            n_arr_total=n_arr_total,
                            tile_bytes=BF16_TILE_BYTES,
                        )
                    ),
                    runtime_args=rd_rt,
                    defines=rd_defines,
                    common_runtime_args=[stream_addr, scratch_addr] + table,
                    config=_dm("RISCV_1", "NOC_0", split_rd),
                )
                # writer: shared operand + hand-off / store
                wr_rt = ttnn.RuntimeArgs()
                for c in per_half[h]:
                    slots = []
                    for d in range(2):
                        hs = [d] if plan.ring else live
                        lst = _port_core_list(per_half, hs, c["link"])
                        k = next((i for i, (hh, cc) in enumerate(lst) if hh == h and cc is c), 0)
                        pv = virt(*ports[(d, c["link"])])
                        # push word: this core's index in the port's list | list length << 8 | ring entries << 16
                        slots += [k * MAILBOX_STRIDE, pv.x | (pv.y << 16), k | (len(lst) << 8) | (n_entries << 16)]
                    # other_ok: this core's writer may issue on NoC 0. Not on a stream sender, whose reader
                    # multicasts linked on NoC 0: a unicast issued there while a linked transaction is pending on
                    # that NoC deadlocks the NIU (sanitize.h)
                    other_ok = 0 if _is_stream_sender(c, half, plan.stagger) else 1
                    wr_rt[c["x"]][c["y"]] = [c["i_r"], c["i_c"]] + slots + [other_ok]
                writer = ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
                    core_ranges=half_crs[h],
                    compile_time_args=list(ttnn.TensorAccessorArgs(shared_t).get_compile_time_args())
                    + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
                    + list(ttnn.TensorAccessorArgs(out_hi).get_compile_time_args()),
                    named_compile_time_args=named(
                        dict(
                            cb_shared_res=CB_SHARED_RES,
                            cb_shared_str=CB_SHARED_STR,
                            cb_finished=CB_FINISHED,
                            t_shared=shared_tb,
                            d_fin=plan.d_fin,
                            out_cols=out_cols,
                            split_cols=split_cols,
                            sem_ack0=SEM_FIN_ACK0,
                            push_r=n_entries,
                            push_async=plan.push_async,
                            chunks_shared=chunks_shared,
                            d_shared=plan.d_shared,
                            feed_ahead=plan.feed_ahead,
                            res_spread=int(plan.res_spread),
                            sh_ahead=plan.sh_ahead,
                            rem_first=int(plan.rem_alt and h == 1),
                            rd_split=int(split_rd),
                            rd_mode=rd_mode,
                            tile_bytes=BF16_TILE_BYTES,
                            ot_d=plan.ot_d,
                        )
                    ),
                    runtime_args=wr_rt,
                    defines=wr_defines,
                    common_runtime_args=[shared_addr, out_addr, mailbox_addr, out_hi_addr] + table,
                    config=_dm("RISCV_0", "NOC_1", split_rd),
                )
                cp_rt = ttnn.RuntimeArgs()
                for c in per_half[h]:
                    cp_rt[c["x"]][c["y"]] = [c["i_r"], c["i_c"]]
                compute = ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
                    core_ranges=half_crs[h],
                    compile_time_args=[],
                    named_compile_time_args=named(
                        dict(
                            cb_shared_res=CB_SHARED_RES,
                            cb_shared_str=CB_SHARED_STR,
                            cb_stream=CB_STREAM,
                            cb_partial=CB_PARTIAL,
                            cb_land=CB_LAND,
                            cb_finished=CB_FINISHED,
                            sb_h=plan.sb_h,
                            sb_w=plan.sb_w,
                            finish_lag=plan.finish_lag,
                            res_spread=int(plan.res_spread),
                            # Blackhole row MOP in half sync only: in full sync (1x5 subblocks) it measured +2.3 %
                            # (glm53_dense_ffn_down) against the per-tile MOP
                            row_mop=int(plan.half_sync),
                            line_col=plan.line_col,
                            col_h=DEST_HALF_FP32,
                            ot_d=plan.ot_d,
                            ot_rows=plan.ot_rows,
                            ot_halve=plan.ot_halve,
                            ot_defer=plan.ot_defer,
                            d_stream=plan.d_stream,
                            d_shared=max(1, plan.d_shared),
                            chunks_shared=chunks_shared,
                            fast_handoff=int(plan.fast_handoff),
                        )
                    ),
                    runtime_args=cp_rt,
                    common_runtime_args=table,  # the chunk table too: the fold decodes the core block
                    defines=compute_defines,
                    config=compute_config,
                )
                readers[h], writers[h] = reader, writer
                kernels += [reader, writer, compute]

            # ---- multicast channels: streamed operand down each grid column of a half (reader, NoC0); shared
            # operand along each grid row (writer, NoC1), spanning both halves when their slices match. The column
            # senders are staggered (column i's at row i mod h) from 2 chunks per half (_stagger)
            sem_id = first_mcast_sem
            for h in live:
                mc = ttnn.Mcast(
                    mesh_device,
                    ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True),
                    half_crs[h],
                    halves[h].h,
                    # staggered or top row: _stagger()
                    (
                        ttnn.McastFixedSenderConfig(sender_index=0, placement=ttnn.McastSenderPlacement.Staggered)
                        if plan.stagger
                        else ttnn.McastFixedSenderConfig()
                    ),
                    ttnn.McastCoreOrder.ColumnMajor,
                )
                mc.attach(program, "stream", [readers[h]], sem_id)
                sem_id = mc.next_semaphore_id()
            if span_shared:
                mc = ttnn.Mcast(
                    mesh_device,
                    ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True),
                    used_crs,
                    halves[0].w + halves[1].w,
                    (
                        ttnn.McastFixedSenderConfig(sender_index=0, placement=ttnn.McastSenderPlacement.Staggered)
                        if plan.a_stag
                        else ttnn.McastFixedSenderConfig(
                            sender_index=(halves[0].w + halves[1].w - 1) if plan.sh_last else 0
                        )
                    ),
                    ttnn.McastCoreOrder.RowMajor,
                )
                mc.attach(program, "shared", [writers[h] for h in live], sem_id)
                sem_id = mc.next_semaphore_id()
            else:
                for h in live:
                    mc = ttnn.Mcast(
                        mesh_device,
                        ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True),
                        half_crs[h],
                        halves[h].w,
                        (
                            # a_feed_noc a_stag: grid row r's sender at grid column r mod w (diagonal over the
                            # rectangle: the half's first row starts at column y0 - rect y0)
                            ttnn.McastFixedSenderConfig(
                                sender_index=(halves[h].y0 - halves[live[0]].y0) % halves[h].w,
                                placement=ttnn.McastSenderPlacement.Staggered,
                            )
                            if plan.a_stag
                            else ttnn.McastFixedSenderConfig(sender_index=(halves[h].w - 1) if plan.sh_last else 0)
                        ),
                        ttnn.McastCoreOrder.RowMajor,
                    )
                    mc.attach(program, "shared", [writers[h]], sem_id)
                    sem_id = mc.next_semaphore_id()

            # ---- ports
            me = node(coord)
            nbr = {}
            for d in range(2):
                q = pos + (1 if d == EAST else -1)
                if plan.ring:
                    q %= G
                nbr[d] = grp[q] if 0 <= q < G else None

            def units_of(p_pos, d):
                """Units port (d, *) of the chip at group position p_pos sends: ([piece idx], [halves])."""
                if p_pos is None:
                    return [], []
                hs = [h for h in ([d] if plan.ring else [0, 1]) if h in live]
                if not hs:
                    return [], []
                return [i for i, pc in enumerate(plan.chips[p_pos][hs[0]]) if pc["act"] == d], hs

            def pos_of(c):
                return grp.index(c) if c is not None else None

            ps_rt = ttnn.RuntimeArgs()
            half_words = [
                (halves[hh].n_row | (halves[hh].n_col << 8) | (len(per_half[hh]) << 16)) if hh in live else 0
                for hh in range(2)
            ]
            for d in range(2):
                for l in range(L):
                    pcell = ports[(d, l)]
                    units, hs = units_of(pos, d)
                    clist = _port_core_list(per_half, hs, l) if units else []
                    # mailbox slots per port and the port reader's per-core counters are sized MAX_PORT_CORES
                    assert len(clist) <= MAX_PORT_CORES, f"port ({d}, {l}) serves {len(clist)} cores > {MAX_PORT_CORES}"
                    if not clist:
                        units = []
                    down = nbr[d]
                    slots_words, unit_words = [], []
                    if units:
                        dsched = plan.chips[pos_of(down)]
                        for k, p_idx in enumerate(units):
                            slot, nrnc = [0, 0], [0, 0]
                            for hh in hs:
                                arr = [a for pc in dsched[hh] for a in pc["arrs"] if a["d"] == d]
                                assert len(arr) == len(units), "send / arrival counts differ"
                                slot[hh] = arr[k]["slot"]
                                pc = sched[hh][p_idx]
                                nrnc[hh] = halves[hh].rows[pc["cm"]][1] | (halves[hh].cols[pc["cn"]][1] << 16)
                            mask = sum(1 << hh for hh in hs)
                            unit_words += [p_idx | (mask << 16), nrnc[0], nrnc[1]]
                            slots_words.append(slot[0] | (slot[1] << 16))
                    core_words = []
                    for hh, c in clist:
                        vc = virt(c["x"], c["y"])
                        core_words += [vc.x | (vc.y << 8) | (hh << 16) | (c["i_r"] << 17) | (c["i_c"] << 22), c["k"]]
                    # sender: ready fence (to the neighbour's port that writes into this chip), destination, fabric
                    peer = nbr[d]
                    peer_units, peer_hs = units_of(pos_of(peer), 1 - d)
                    peer_clist = _port_core_list(per_half, peer_hs, l) if peer_units else []
                    send_ready = 1 if (peer is not None and peer_clist) else 0
                    rv = virt(*ports[(1 - d, l)])
                    pn = node(peer) if peer is not None else None
                    args = [
                        send_ready,
                        rv.x,
                        rv.y,
                        int(pn.mesh_id) if pn else 0,
                        int(pn.chip_id) if pn else 0,
                    ]
                    # arrived_addr[d]: the downstream cores' stream-d arrival counter (same address on every chip)
                    args += [len(clist), len(units)] + half_words + [arrived_addr[d]] + core_words + unit_words
                    args += slots_words
                    args += [d | (n_entries << 8)]  # push: the port's direction and staging ring entries
                    if peer is not None and (units or send_ready):
                        links = ttnn.get_forwarding_link_indices(mesh_device, me, pn)
                        args += list(
                            ttnn.setup_fabric_connection(mesh_device, me, pn, links[l], program, ttnn.CoreCoord(*pcell))
                        )
                    ps_rt[pcell[0]][pcell[1]] = args
            kernels += [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_sender.cpp"),
                    core_ranges=port_crs,
                    compile_time_args=scratch_ct,
                    named_compile_time_args=[
                        ("cb_finished", CB_FINISHED),
                        ("d_fin", plan.d_fin),
                        ("mailbox_stride", MAILBOX_STRIDE),
                        ("sem_ack0", SEM_FIN_ACK0),
                        ("push_r", n_entries),
                        ("cb_land", CB_LAND),
                        ("P", P),
                        ("CN", CN),
                        ("pkt_tiles", plan.pkt_tiles),
                        ("group", plan.port_batch),
                        ("tile_bytes", BF16_TILE_BYTES),
                        ("land_dram", int(plan.land_dram)),
                        ("n_land_slots", plan.n_land_slots),
                        ("max_cores", MAX_PORT_CORES),
                        ("any_order", plan.push_order),
                        ("fold", int(plan.fold)),
                    ],
                    runtime_args=ps_rt,
                    defines=port_defines,
                    common_runtime_args=[scratch_addr, ready_addr, mailbox_addr],
                    config=_dm("RISCV_0", "NOC_1"),
                ),
            ]
            program.kernels = kernels
            r, c = coord
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc


def push_entries(cb_bytes, P, depth=PUSH_DEPTH):
    """Staging ring entries per port (one matmul core's finished span each, P bf16 tiles): every entry that fits below
    the end of cb_finished in the matmul CBs' byte range (cb_bytes), capped by the plan knob push_depth (0: no cap)."""
    n = cb_bytes // (P * BF16_TILE_BYTES)
    if depth:
        n = min(n, int(depth))
    assert 1 <= n < (1 << 16), f"push staging: {n} entries"
    return n


def _shared_lines_match(plan):
    return _shared_lines_match_geo(plan.geo, plan.sd)


def _shared_lines_match_geo(geo, sd):
    """Both halves' pieces read the same shared-operand slices at every piece index (sd -1: same rows; sd -2:
    same columns) and have the same per-core split across the line, so one sender per grid row feeds both. Only side
    by side (stack x): stacked halves share no grid row."""
    h0, h1 = geo["halves"]
    if h0.empty or h1.empty or geo.get("stack", "x") != "x":
        return False
    if sd == -1:
        return h0.rows == h1.rows and h0.n_row == h1.n_row and h0.h == h1.h
    return h0.cols == h1.cols and h0.n_col == h1.n_col and h0.h == h1.h

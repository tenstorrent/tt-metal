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
CB_SPILL = 7  # dest_resident_k: the running fp32 DEST partial saved around a mid-piece finish (UnpackToDestFp32)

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
# feeds P4F_DEPTH windows with a look-ahead of P4F_DEPTH - 1, and re-solves res_kt for the rest.
P4F_POLICY = 1
# s1fix (ported from one-bucket all): re-read traffic policy (plan key "reread") and the packed4_feed K-block rule
# (plan key "kb_rule"); the measurements are in one-bucket all's REREAD_POLICY / KB_RULE comments.
REREAD_POLICY = 1
BAL_CUT_ANY = int(__import__('os').environ.get('MRS_BAL_CUT_ANY', '0'))  # s1fix experiment
KB_RULE = 1
HANDOFF_MIN_CYC = 1536
# s1fix: K-block-outer column subblocks (plan key "col_sb", default 1): on the K-block-outer path (P > DEST_RES_MAX_P,
# half sync, no split) h x 1 column subblocks, h the largest divisor of CM <= 4. Measured on
# kimi_k3_dense_ffn_down_packed4_ring (one process per variant): 2x2 1281.0 us -> 4x1 1241.0 us.
COL_SB = 1
# s1fix: the K-block rule may give up the resident K-prefix (plan key "kb_res0", default 1): kb 12 / res_kt 0
# 1199.4 us vs kb 8 / res_kt 32 1216.3 us vs kb 6 / res_kt 48 1241.6 us (4x1 subblocks, same case).
KB_RES0 = 1
# s1fix: remainder fold (plan key "fold", ported from one-bucket all; default 0 until measured): scatter -1, K-block-
# outer valid-width path with h x 1 column subblocks; clears the rotation (bal), narrow windows and extra stream senders
FOLD = 0
# s1fix fold rule (plan key "fold_rule", default 1): on scatter -1, the plan with the fold and the halves stacked
# along y is taken where its busiest core's tiles PER PIECE drop by >= FOLD_GAIN against the plan without it. Per
# piece, not per call: the cores run each piece's K loop in lockstep on the shared / streamed windows, so the rotated
# remainder (bal) never lowers a piece's busiest core. Measured (kimi_k3_dense_ffn_down_packed4_ring, one process per
# variant): no fold 1198.8 us (48 tiles per piece) -> fold, stacked, kb 8: 1142.9 / 1141.1 us (41 tiles), kb 11
# 1136.9 / 1136.9, kb 12 1175.4 / 1176.2; fold side by side (45 tiles) 1187.4 us.
FOLD_RULE = 1
# s1fix line owner order (env MRS_LINE_ORDER for measurement): "dir" = every block of one direction first (all_s1),
# "arrival" = the A handoff kernel's arrival order (_line_owner_order)
LINE_ORDER = __import__("os").environ.get("MRS_LINE_ORDER", "dir")
FOLD_GAIN = 0.95
# s1fix full-packet rule (env MRS_FULLPKT, default on): on a Linear scatter -1 call whose core block P is not a whole
# number of max-payload packets, take one chunk on the widest rectangle (2 x ncol core columns) whose block is, if its
# busiest core does at most FULLPKT_GAIN x the plan's tiles. The line's end chips are bound by their L port cores'
# packets (3 of 4 shards leave through one neighbour): full packets cut the packet count ~25 % (kimi_k3_dspark_fc
# P 6 -> 14 (2 x 7): 151.9 -> 137.8 us; main 148.4).
FULLPKT_GAIN = float(os.environ.get("MRS_FULLPKT_GAIN", "1.3"))
P4F_DEPTH = 3
D_SHARED = 2  # shared-operand K-suffix windows in flight
D_FIN = 2  # finished slots (compute packs piece i+1 while a port gathers piece i)
D_LAND = 2  # DRAM landing: arrivals read ahead
# stream_multi_sender (perf_experiments/stream_multi_sender): MS_SENDERS stream senders per line of a half (channel
# s's sender at in-line index s * len // MS_SENDERS, staggered like the single sender). Every window is cut into
# MS_SENDERS contiguous parts; sender s reads part s from DRAM and multicasts it on its own channel ("stream",
# "stream1", ...). The column sender's reads are issue-bound on its RISC (~48 cycles per tile read), so the window's
# reads spread over MS_SENDERS RISCs in the same slots. Plan key "ms" (1 = the single sender). Carve-outs: make_plan.
MS_SENDERS = 2
MS_MAX = 3
FEED_AHEAD = 0  # feed look-ahead (plan knob "feed_ahead"): 0 none, 1 next window before / 2 after the barrier
FINISH_LAG = 2  # most pieces whose finish may trail the matmuls (cb_partial depth - 1); plan knob "finish_lag"
FINISH_LAG_MIN_CHUNKS = 2  # lag only with >= 2 chunks per half: at C = 1 a deferred send has no slack downstream
FINISH_LAG_MIN_KBLOCKS = 3  # lag only with >= 3 K-blocks per piece: a deferred finish runs at a K-block boundary
# DEST-resident K accumulation (perf_experiments/dest_resident_k, plan key "dest_res"): where the core block fits the
# full-sync fp32 DEST (P <= DEST_RES_MAX_P) the piece's whole K is accumulated in DEST (one acquire, one subblock =
# the core block, Blackhole row MOP, matmul_block_k per K-block) and packed once per piece instead of once per K-block
# and subblock.
#   0: off (K-block outer, subblock inner, one fp32 L1-accumulated pack per K-block and subblock)
#   1: resident, one fp32 pack per piece into cb_partial, finish unchanged
#   2: resident + fused finish: the arrival is added in DEST (dest-reuse ELWADD) and the piece packed bf16 straight
#      into cb_finished. Lag 0: blocking (waits for the arrival). Lag > 0: fused when the arrival has landed and nothing
#      is pending, else mode 1's fp32 pack and a pending finish, run at the next K-block boundary with the running DEST
#      partial saved / restored exactly (cb_spill, UnpackToDestFp32). Bit-identical either way.
DEST_RES = 2
DEST_RES_MAX_P = 8  # fp32 tiles in a full-sync DEST
# resident finish lag only where a piece has exactly FINISH_LAG_MIN_KBLOCKS K-blocks. Measured (dest_resident_k, same
# lease, fused finish + row MOP vs base_r3): deepseek_v3_o_proj (nkb 4) blocking -9.2 % / -9.2 %, deferring -7.4 /
# -7.4 %; kimi_k31_o_proj (nkb 3) blocking -4.0 / +4.7 % (one chip per call ~12 us late), deferring -4.9 / +0.2 %;
# kimi_k3_kda_o_proj_ring (nkb 3) level (-0.5 % both ways)
FINISH_LAG_MAX_KBLOCKS_RES = 3
# half-sync matmul subblock: unpacked tiles per tile-matmul, scaled to HiFi2 math, above which the unpacker (not the
# FPU) bounds the raw K-block loop (half_sync_ok)
HALF_SYNC_MAX_UNPACK = 1.3
# split half-sync subblocks (perf_experiments/kblock_outer_compute, plan key "sb_split"): where no uniform half-sync
# subblock keeps the K-block loop FPU-bound (half_sync_ok), main h0 x w0 subblocks over the first CN - rw columns and
# rh x rw ones over the last rw (2x5: 1x4, 1x4, 2x1) can, and every fp32 pack then overlaps the next subblock's math.
# Measured (same lease vs full-sync 1x5, LoudBox, fastest / slowest chip): glm53_o_proj -8.7 / -8.6 %,
# glm53_dense_ffn_down -6.3 / -6.4 %, bit-identical; Galaxy row: -7.8 / -4.9 %, -0.8 / -2.7 %
SB_SPLIT = 1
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
PAIR_WORD_BYTES = 16  # packed port packets: one counter-word chunk per core (pack_packets)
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
# port path per packet with every payload stubbed, measured (Perf 1 bucket all breakdown: ~0.39-0.41 us x packets per
# port on q_a, deepseek, glm53 packed2 / packed4, kimi packed4): the half-stacking choice's hop cost (stack_estimate)
PORT_PKT_FLOOR_S = 0.4e-6

# balanced_blocks (perf_experiments/balanced_blocks, plan key "bal"): the scatter_dim -1 core blocks balanced over the
# call instead of per piece. 0 off; 1 the column remainder of every piece rotated over the half's core columns (piece q
# of the canonical (owner, chunk) order gives its +1 columns to the cores after the ones piece q - 1 gave them to, so
# every core's total over the call is within one column of the average); 2 = 1 + the owner block cut into halves
# proportional to the halves' core columns (5 / 6 on an 11-column rectangle) where that lowers the busiest core's total.
# Only where the compute runs the valid block (vw): DEST-resident plans (P <= DEST_RES_MAX_P) and K-block-outer plans
# with uniform subblocks. Inexpressible on scatter_dim -2 (the rotated columns are the resident shared operand's W).
# make_plan: bal 2 where bal_estimate keeps it compute-bound, else bal 1 (kimi_k27_dflash_fc); a P > 8 plan with
# split subblocks takes twice the chunks where that makes it DEST-resident with fewer busiest-core tiles (glm53_o_proj,
# glm53_dense_ffn_down: C 1 -> 2, 40 -> 36 tiles).
BAL = 2
# valid-width compute (plan key "vw"): the matmul / pack / finish / hand-off of the core's VALID vm x vn tiles of each
# piece (not the nominal CM x CN). DEST-resident plans: finished slots compact (row stride vn, plan.compact);
# K-block-outer plans with uniform subblocks: the subblocks covering the valid block, slots at row stride CN
VW = 1
# narrow W windows (plan key "narrow", scatter -1 with vw): the streamed W window of a piece holds the column's valid vn
# columns at row stride vn, so its multicast bytes (not only its DRAM reads) scale with the valid width
NARROW = 1
# region_outer (perf_experiments/region_outer, plan key "ro"): scatter_dim -1, an owner block cut into halves along its
# COLUMNS (proportional to the halves' core columns, as balanced_blocks does for wide blocks) and each half into
# RO_REGIONS row regions (chunks along m, one chunk along n), the pieces walked region-outer (for region: for owner
# step: for column chunk) with ONE resident shared-operand region per core (cb_shared_res = one region's K-prefix): the
# first piece of region r + 1 refills the slots region r's last piece frees, its multicast paced by the receivers'
# reserve / readiness handshake. Both halves then read the same A rows, so one A sender per full grid row feeds them.
# RO_REGIONS = 2 = the number of halves the plain geometry cuts along m, so W is streamed the same number of times per
# owner (W crossings unchanged). make_plan takes it on scatter_dim -1 with proportional halves (bal 2) where the plain
# plan holds the whole K of A resident and the region-outer plan also does (same per-core A rows), fits L1, and
# lowers BOTH the busiest core's matmul tiles over the call (geo_busiest) and the compute-vs-link estimate
# (bal_estimate). Override "ro": 0 off, 1 the rule (default), 2 forced wherever expressible (test coverage).
REGION_OUTER = 1
RO_REGIONS = 2
PLAN_KEYS = (
    "fold",
    "fold_rule",
    "reread",
    "kb_rule",
    "col_sb",
    "kb_res0",
    "ro",
    "bal",
    "vw",
    "narrow",
    "chunks",
    "ncol",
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
    "sd2_stack",
    "sh_stagger",
    "ms",  # stream_multi_sender: stream senders per line
    "dest_res",  # dest_resident_k: 0..2 (DEST_RES)
    "dr_half",  # dest_resident_k: 1 = resident in half sync where P <= 4 (pack overlaps the next piece)
    "row_mop",  # dest_resident_k: force the Blackhole row MOP on / off
    "dr_spill",  # dest_resident_k: 0 = pending finishes at piece boundaries only, 2 = save / restore at every K-block
    "sb_split",  # kblock_outer_compute: "h0,w0,rh,rw" forces split subblocks (main h0 x w0, last rw columns rh x rw),
    # "auto" the split wherever it has a remainder (coverage), 0 off
    "fs",  # fill_split_sd1: scatter_dim -1 shared-read split mode (FS below; unset = the plan rule)
    "fs_r",  # fill_split_sd1: "n/d" = n of every d shared tiles on NoC 0 (FS_R, 1/3)
    "ff",  # fill_granularity: sub-windows per resident fill window (1 off; unset = the plan rule FF)
    "ff_ahead",  # fill_granularity: 1 = the next fill sub-window's DRAM reads issued before this one's multicast
    "fpm",  # first_pass_merge: 0 off, 1 the rule (FPM), 2 forced wherever expressible
)
# fill_split_sd1 (perf_experiments/fill_split_sd1, graduated Perf 1 all_s1 stage 4): the scatter_dim -1 shared operand's (A) DRAM reads on
# the row senders split over both NoCs. 0: every shared read on NoC 1 (dedicated NoC mode, the round start);
# 1: rd_split as on scatter_dim -2 (dynamic NoC mode on every matmul core's reader + writer, n of every d tiles of a
# window on NoC 0 where other_ok); 2: dynamic NoC mode only on the cores whose reader is not a stream sender (the
# stream senders keep dedicated mode and their per-read issue cost; their writer reads on NoC 1 only).
# Default (plan key "fs" unset): 2 with 1 of every 3 tiles on NoC 0 where fill_split_on() (the A fill outweighs the
# first piece's W stream), else 0. Measured (same lease vs base_s4, fastest / slowest chip, median of 3):
# glm53_dense_ffn_down_packed4 408.80/415.27 -> 390.62/402.24 (fill reads 56-62 -> 34 us per row sender, piece 0 on the
# busiest core 85.1 -> 62.3 us), deepseek_v3_q_a_proj -3.4 / -5.6 %, kimi_k3_kda_o_proj_ring -0.6 / -0.8 %,
# kimi_k27_dflash_fc -0.4 / -0.7 %, glm53_dense_ffn_down +0.1 / -1.2 %, packed2 flat, kimi_k3_dense_ffn_down_ring
# +0.4 / -0.1 %; bit-identical. Ratio 1/2 regresses every span-shared case +2..4 % (the NoC 0 share takes DRAM / NoC 0
# from the piece-0 W stream), 1/4 gives packed4 only -2.3 %; mode 1 (stream senders in dynamic mode too) costs
# glm53_dense_ffn_down +2.4 us more than mode 2 (the stream sender is issue-bound); dynamic mode alone on the
# non-stream-sender cores (fs_r 0/2) measured flat.
FS = 2
FS_R = (1, 3)
# fill_granularity (perf_experiments/fill_granularity): the resident shared operand's fill windows (the first piece of
# each shared-operand region) are read and multicast in ff sub-windows of kb / ff K-tiles, each its own multicast round,
# and the compute of that piece runs each K-block in ff K-steps, each as soon as its sub-window landed (cumulative CB
# waits; the K order in DEST is unchanged: bit-identical), with the reads of up to ff_ahead sub-windows past the one
# being multicast in flight. Where the fill paces piece 0, piece 0 then ends one sub-window (not one window) of matmul
# after the fill, and its first K-step starts after one sub-window. Expressible where a K sub-range of the shared
# window is one contiguous byte range (W windows on scatter_dim -2: K-rows; A windows with one row per core on
# scatter_dim -1) on the DEST-resident path. Plan rule ff_rule (FF 1 = on); plan keys "ff" / "ff_ahead" force them.
FF = 1
# a fill multicast round costs the fill more when the shared lines are grid rows (side-by-side scatter_dim -2 halves:
# the 2 x 10 senders sit in two grid columns) than down grid columns (stacked halves): measured per extra round on the
# fill's end, zones: glm53_q_a_proj_rows 0.6-0.85 us, mimo_v26_flash_mlp_down 0.03 us (ff 8, 3 ahead). Sub-windows are
# cut only as fine as these fill times (estimated: the sub-window's bytes over all fill senders / STREAM_DRAM_BPS)
FF_ROUND_ROW_S = 2 * FEED_STEP_S
FF_ROUND_COL_S = 1.25 * FEED_STEP_S
FF_INFLIGHT_B = 104 * 1024  # fill read bytes in flight per sender (more starves the streamed operand's reads)
FF_ON_SD1 = 0  # scatter_dim -1 (A fill, CM == 1): measured carve-out (ff_rule); the "ff" override still forces it
# first_pass_merge (perf_experiments/first_pass_merge, plan key "fpm"): pieces 0 and 1 of each half computed in ONE
# K-interleaved first pass (resident window k feeds piece 0's K-block k, then piece 1's; two fp32 cb_partial slots,
# L1-accumulated per K-block), so each window the resident fill delivers feeds twice the compute. 0 off; 1 where
# expressible (merge_expressible), its fp32 slots leave the plan unchanged, and the plan rule merge_rule holds; 2 forced
# wherever expressible (measurement / test coverage).
FPM = 1
# merge_rule's first-pass rates, measured (zones, base_s5 vs the forced merge, LoudBox): the resident fill's DRAM read +
# multicast by its line senders (scatter_dim -1 A fill: kimi_k3_dense_ffn_down_ring 10.8 MB by 56-61 us,
# glm53_dense_ffn_down 3.9 MB by 23 us, kimi_k31_o_proj 2.1 MB by 13-14 us; scatter_dim -2 W fill: mimo 17.8 MB by
# 69-71 us, 8.9 MB by 37 us) and the first window (both operands' first K-block: 4.8 MB in 19.8 us on mimo, 1.7 MB in
# 6.5-6.8 us on kimi dense)
FPM_FILL_BPS = {-1: 185e9, -2: 255e9}
FPM_FIRST_BPS = 245e9
FPM_PACK_S = 0.06e-6  # per fp32 tile of the merged pass's per-K-block L1-accumulated packs (mimo: 2.7 us / 8 x 6 tiles)


def merge_expressible(sched, geo, sd, dest_res, res_kt, Kt):
    """first_pass_merge: whether pieces 0 and 1 of every half on every chip can run as one K-interleaved pass. The pass
    keeps the core block as one DEST subblock (the DEST-resident path, dest_res), reuses each resident shared-operand
    window for both pieces (the whole K resident: res_kt == Kt, and both pieces in the same resident region), and
    finishes piece 0 at once (a start piece: no arrival, so no chip's pass waits on a neighbour) while piece 1 has at
    most one arrival (finished pending, lag machinery). On a ring every chip's first two pieces are its first owner
    step's chunks (scatter_dim -1, C = 2: two start pieces) or its first two owner steps (C = 1: start + relay); on a
    line the interior chips' first piece is a relay (an arrival), so a line never merges."""
    if not dest_res or res_kt != Kt:
        return False
    region = (lambda pc: pc["cm"]) if sd == -1 else (lambda pc: pc["cn"])
    for p in sched:
        for h, hh in enumerate(geo["halves"]):
            if hh.empty:
                continue
            pcs = sched[p][h]
            if len(pcs) < 2:
                return False
            a, b = pcs[0], pcs[1]
            if a["arr"] or a["act"] == ACT_STORE or len(b["arr"]) > 1 or region(a) != region(b):
                return False
    return True


def merge_rule(sol, G, sd, bal, Kt, fidelity, L, max_pkt, t_a, t_w, sched):
    """first_pass_merge plan rule: (take it, terms). Two conditions, both from the plan's own quantities.

    1. The first pass is fill-bound: the resident shared operand's fill (one region, both halves: A rows on
       scatter_dim -1, W columns on scatter_dim -2) carries at least as many DRAM bytes as one piece's streamed operand.
       Then each fill window feeds idle FPU time, which the second piece's K-blocks fill. Where the stream is the larger
       read (the bf8-A o_proj family: W 1.2-1.4x the fill) the merged pass doubles the stream demand the first pass is
       already bound by, and gains nothing (measured, forced: deepseek_v3_o_proj +0.3 %, kimi_k31_o_proj +1.7 %).
    2. The ports absorb the later first send: the merged pass finishes piece 0 later than the plain first piece, by
       delay = max(first window + two pieces + the pass's packs, fill) - max(first window + one piece, fill)
       (FPM_* rates), and every later send moves with it unless the ports have that much slack, i.e. the compute after
       piece 0, (NP - 1) busiest-core pieces, exceeds the ports' sends, (NP - C) units of piece_bytes / (L x the chunk
       rule's packet rate), by at least the delay. Transport- and latency-bound plans have no such slack (measured,
       forced: kimi_k27_dflash_fc +7.9 %, deepseek_v3_q_a_proj +15 %, the scatter_dim -2 rows / qkv cases +4.6..8.5 %).
    Measured (forced merge, same lease vs base_s5, fastest chip): taken on mimo_v26_flash_mlp_down -9.7 %,
    mimo_v26_flash_o_proj -4.3 %, glm53_dense_ffn_down -3.8 %, kimi_k3_dense_ffn_down_ring -2.5 %,
    kimi_k3_kda_o_proj_ring -0.6 %; not taken on the rest (glm53_o_proj -0.1 %: condition 1)."""
    geo, nkb = sol["geo"], sol["nkb"]
    live = [hh for hh in geo["halves"] if not hh.empty]
    NP = len(sched[0][0])
    C = geo["chunks_m"] * geo["chunks_n"]
    t_p = geo_busiest(geo, G, sd, bal) / NP * Kt * _cycles_per_tile(fidelity) / AICLK_HZ
    t_kb = t_p / nkb
    if sd == -1:
        span = len(live) == 2 and live[0].rows == live[1].rows and live[0].n_row == live[1].n_row
        fill = sum(hh.rows[0][1] for hh in (live[:1] if span else live)) * Kt * t_a
        stream = sum(hh.cols[0][1] for hh in live) * Kt * t_w
    else:
        span = len(live) == 2 and live[0].cols == live[1].cols and live[0].n_col == live[1].n_col
        fill = sum(hh.cols[0][1] for hh in (live[:1] if span else live)) * Kt * t_w
        stream = sum(hh.rows[0][1] for hh in live) * Kt * t_a
    w0 = (fill + stream) / nkb / FPM_FIRST_BPS
    t_fill = fill / FPM_FILL_BPS[sd] + t_kb
    delay = max(w0 + 2 * t_p + 2 * nkb * geo["P"] * FPM_PACK_S, t_fill) - max(w0 + t_p, t_fill)
    unit = max(hh.nr * hh.nc for hh in live) * BF16_TILE_BYTES / C / (L * _packet_rate(packet_tiles(max_pkt, geo["P"])))
    slack = (NP - 1) * t_p - (NP - C) * unit
    terms = dict(fill=fill, stream=stream, t_p=t_p, unit=unit, delay=delay, slack=slack)
    return fill >= stream and slack >= delay, terms


def fill_split_on(geo, res_kt, Kt, t_a, t_w):
    """fill_split_sd1 plan rule (scatter_dim -1): split the resident A fill over both NoCs where its DRAM bytes are at
    least the first piece's streamed W bytes. The NoC 0 share of the fill shares the DRAM channels' NoC 0 ports and
    the column links with the W stream, which owns NoC 0; where the W stream is the larger piece-0 read (the bf8-A
    o_proj family: W 1.2-1.4x the fill) it paces piece 0, the fill is hidden behind it, and the split only slows the
    stream. Measured (same lease vs base_s4, fs 2 at 1/3): deepseek_v3_o_proj +2.9 / +2.7 %, kimi_k31_o_proj
    +3.0 / +3.1 %, glm53_o_proj +2.9 / +2.1 %; every case with the fill >= the W stream flat or faster."""
    h0, h1 = geo["halves"]
    live = [hh for hh in (h0, h1) if not hh.empty]
    span = len(live) == 2 and h0.rows == h1.rows and h0.n_row == h1.n_row and h0.h == h1.h
    fill = sum(hh.rows[0][1] for hh in (live[:1] if span else live)) * res_kt * t_a
    stream = sum(hh.cols[0][1] for hh in live) * Kt * t_w
    return fill >= stream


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
    # piece rows along grid y (scatter -1, and scatter -2 with the halves stacked along y), else along grid x
    rows_on_y: bool = True

    @property
    def empty(self):
        return self.nr == 0 or self.nc == 0

    def cores(self):
        return [(x, y) for y in range(self.y0, self.y0 + self.h) for x in range(self.x0, self.x0 + self.w)]

    def index(self, x, y, sd):
        """(i_r, i_c) of a core: piece rows run along y on scatter -1 and on scatter -2 with the halves stacked along
        y (sd2_geometry), along x on scatter -2 with the halves side by side."""
        dx, dy = x - self.x0, y - self.y0
        return (dy, dx) if self.rows_on_y else (dx, dy)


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


def make_geometry(Mt, Nt, G, sd, chunks_m, chunks_n, rect, stack="x", bal=0, ro=0):
    """Halves, chunk tables, used rectangles and the nominal per-core block (CM x CN) for one chunk grid.

    stack: how the two halves share the matmul rectangle. "x" = side by side along x (scatter -1 always: piece rows on
    y; scatter -2: piece rows on x, columns on y). "y" (scatter -2 only, perf_experiments/sd2_geometry) = stacked
    along y, piece rows on y and columns on x (the scatter -1 orientation): a 5-row owner block then fills each
    half's 5 grid rows and its columns split over all rw grid columns (11 on a 12 x 10 grid) instead of the 10 grid
    rows, so all 110 cores work. The plan picks it per call (choose_stack).

    ro (region_outer, scatter -1 only): the halves cut along the block's columns whatever its aspect, chunks_m row
    regions walked region-outer, one resident region per core (geo res_regions = 1)."""
    stack = "y" if stack == "y" else "x"  # s1fix: y on scatter -1 too (ystack_halves, from all)
    if sd == -1 and stack == "y":
        # only halves cut along the block's rows: halves cut along its columns read the same A rows, and the shared-
        # operand line that spans both halves runs along a grid row, which stacked halves do not share
        # (glm53_dense_ffn_down_packed2 stacked: pcc 0.50)
        blk_rows, blk_cols = Mt, Nt // G
        hv = [h for h in block_halves(blk_rows, blk_cols) if not h.empty]
        if len(hv) == 2 and hv[0].r0 == hv[1].r0:
            stack = "x"
    return _make_geometry(Mt, Nt, G, sd, chunks_m, chunks_n, rect, stack, bal, ro if sd == -1 else 0)


def balanced_cut(blk_cols, widths, chunks_n, G):
    """balanced_blocks: half 0's columns of an owner block cut along its columns into two side-by-side halves of
    widths[0] / widths[1] core columns, chosen to minimize the busiest core's column-tiles over the call with the
    remainder rotated (ceil(G n / n_col) per half), then the nominal per-core width, then the link imbalance |a - b|.
    Only cuts that keep every core column of both halves in use (n_col = the half's width) count; None if none does."""
    best = None
    for a in range(1, blk_cols):
        b = blk_cols - a
        key = None
        for n, w in ((a, widths[0]), (b, widths[1])):
            chunks = [sz for _, sz in (split(n, chunks_n, i) for i in range(chunks_n))]
            if min(chunks) < w:
                key = None
                break
            busiest = -(-G * n // w)
            cn = max(-(-sz // w) for sz in chunks)
            key = (max(busiest, key[0]), max(cn, key[1])) if key else (busiest, cn)
        if key is None:
            continue
        cand = (key[0], key[1], abs(a - b), -a, a)
        if best is None or cand < best:
            best = cand
    return None if best is None else best[-1]


def _make_geometry(Mt, Nt, G, sd, chunks_m, chunks_n, rect, stack, bal=0, ro=0):
    blk_rows, blk_cols = (Mt, Nt // G) if sd == -1 else (Mt // G, Nt)
    halves = block_halves(blk_rows, blk_cols)
    if ro:
        # region_outer: the halves side by side along the block's columns (both halves read the same A rows)
        a = (blk_cols + 1) // 2
        halves = [Half(0, blk_rows, 0, a), Half(0, blk_rows, a, blk_cols - a)]
    if bal >= 2 and sd == -1 and stack == "x" and (blk_cols >= blk_rows or ro or BAL_CUT_ANY):
        # balanced_blocks: halves proportional to the halves' core columns (side by side along x); region_outer: the
        # rotation runs over every region's pieces too (G x chunks_m pieces of the full half width per call)
        rw = rect[2]
        a = balanced_cut(blk_cols, [rw // 2, rw - rw // 2], max(1, chunks_n), G * (max(1, chunks_m) if ro else 1))
        if a is not None:
            halves = [Half(0, blk_rows, 0, a), Half(0, blk_rows, a, blk_cols - a)]
    live = [h for h in halves if not h.empty]
    cm = max(1, min([chunks_m] + [h.nr for h in live]))
    cn = max(1, min([chunks_n] + [h.nc for h in live]))
    rx0, ry0, rw, rh = rect
    half_w = [rw // 2, rw - rw // 2]
    half_h = [rh // 2, rh - rh // 2]
    rows_on_y = sd == -1 or stack == "y"
    for h in halves:
        h.rows_on_y = rows_on_y
        if h.empty:
            continue
        h.rows = [(h.r0 + off, sz) for off, sz in (split(h.nr, cm, i) for i in range(cm))]
        h.cols = [(h.c0 + off, sz) for off, sz in (split(h.nc, cn, i) for i in range(cn))]
    for idx, h in enumerate(halves):
        if h.empty:
            continue
        avail_x, avail_y = (rw, half_h[idx]) if stack == "y" else (half_w[idx], rh)
        min_nr = min(sz for _, sz in h.rows)
        min_nc = min(sz for _, sz in h.cols)
        if rows_on_y:  # rows on y, cols on x
            h.n_row, h.n_col = min(avail_y, min_nr), min(avail_x, min_nc)
            h.w, h.h = h.n_col, h.n_row
        else:  # rows on x, cols on y
            h.n_row, h.n_col = min(avail_x, min_nr), min(avail_y, min_nc)
            h.w, h.h = h.n_row, h.n_col
    # half 0 at the rectangle's origin, half 1 right after it (the used rectangles are contiguous along x, or along y
    # when stacked)
    halves[0].x0, halves[0].y0 = rx0, ry0
    if stack == "y":
        halves[1].x0, halves[1].y0 = rx0, ry0 + (halves[0].h if not halves[0].empty else 0)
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
        # the streamed operand's multicast runs along grid rows (scatter -2 stacked along y: A rows are shared across
        # a grid row's columns), else down grid columns; the shared operand's multicast runs the other way
        stream_rows=sd == -2 and stack == "y",
        # region_outer: pieces walked region-outer, one resident shared-operand region per core
        region_outer=int(bool(ro)),
        # shared-operand regions resident at once per core (cb_shared_res = res_regions x nkb_res windows)
        res_regions=1 if ro else (cm if sd == -1 else cn),
    )


def _packet_rate(pkt_tiles):
    b = BF16_TILE_BYTES * pkt_tiles
    return b / (PORT_PACKET_OVERHEAD_S + b / LINK_PEAK_BPS) * TWO_LINK_EFFICIENCY


def chunk_rule(Mt, Kt, Nt, G, sd, rect, L, fidelity, max_pkt, t_stream=1088, stack="x", bal=0):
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
        geo = make_geometry(Mt, Nt, G, sd, C if along_rows else 1, 1 if along_rows else C, rect, stack, bal)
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


def stack_estimate(Mt, Kt, Nt, G, sd, rect, L, fidelity, max_pkt, ring, stack, cm, cn):
    """(est seconds, P) of one half stacking: the chunk rule's ring estimate with the hop costed per packet at the
    port path's measured floor (PORT_PKT_FLOOR_S): every core of a port's half is one more packet per unit, so the
    y-stack's extra cores (110 vs 100) cost transport time where the step is short."""
    geo = make_geometry(Mt, Nt, G, sd, cm, cn, rect, stack)
    cyc = _cycles_per_tile(fidelity)
    nkb = Kt // largest_kb(Kt)
    pkt = packet_tiles(max_pkt, geo["P"])
    live = [h for h in geo["halves"] if not h.empty]
    step, hop = 0.0, 0.0
    for ci in range(len(live[0].rows)):
        for cj in range(len(live[0].cols)):
            p_core = max(-(-h.rows[ci][1] // h.n_row) * -(-h.cols[cj][1] // h.n_col) for h in live)
            step += max(p_core * Kt * cyc / AICLK_HZ, nkb * FEED_STEP_S)
            n_core = max(h.n_row * h.n_col for h in live) * (1 if ring else len(live))
            hop = max(hop, -(-n_core // L) * -(-p_core // pkt) * PORT_PKT_FLOOR_S + FIXED_HOP_S)
    return G * step + (G - 1) * max(0.0, hop - step) + hop, geo["P"]


def choose_stack(Mt, Kt, Nt, G, sd, rect, L, fidelity, max_pkt, ring, chunks):
    """scatter -2 half stacking (perf_experiments/sd2_geometry): "y" where it lowers the busiest core's tiles AND the
    per-packet ring estimate (stack_estimate) at each stacking's own chunk count, else "x" (ties: "x", so a 10 x 10
    rectangle keeps the side-by-side geometry). Measured (12 x 10 grid, same lease vs base_r3): the compute-paced
    mimo cases win (mlp_down P 7 -> 6: 205.8 -> 192.1 us fastest chip), the transport-paced latency cases lose with
    the lower P (glm53_qkv_a_rows P 5 -> 4 +4.7 %, kimi_k31_qkv_a_rows 4 -> 3 +5.0 %, glm53_q_a_proj_rows 4 -> 3
    +2.3 %) and at equal P (kimi_k31_q_a_proj_rows forced: +11 %): there 28 instead of 25 cores per link means 3 more
    port packets per unit on the critical path."""
    if sd != -2:
        return "x"
    est = {}
    for st in ("x", "y"):
        cm, cn = chunks(st)
        est[st] = stack_estimate(Mt, Kt, Nt, G, sd, rect, L, fidelity, max_pkt, ring, st, cm, cn)
    return "y" if est["y"][1] < est["x"][1] and est["y"][0] < est["x"][0] else "x"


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
    chunks_shared = geo["res_regions"]  # region_outer: 1 (one resident region, refilled per region)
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
    # sd2_geometry measurement knob: the shared-operand line senders staggered along their line (line i's sender at
    # (s + i) mod length, s = the sh_last / first index) instead of all at one end
    sh_stagger: bool = False
    d_shared: int = D_SHARED
    d_land: int = D_LAND
    d_fin: int = D_FIN
    dest_res: int = 0
    row_mop: bool = False
    rem_h: int = 1  # split subblocks (kblock_outer_compute): rem_h x rem_w over the last rem_w columns, 0 = none
    rem_w: int = 0
    ms: int = 1  # stream_multi_sender: stream senders per line
    dr_spill: int = 0  # 0 off, 1 on a ready pending finish, 2 at every K-block boundary (test: forces the restore)
    bal: int = 0  # balanced_blocks: 0 off, 1 rotated remainder, 2 + proportional halves (BAL)
    vw: int = 0  # balanced_blocks: valid-width compute + compact finished slots (VW)
    narrow: int = 0  # balanced_blocks: scatter -1 W windows at the valid width (NARROW)
    compact: int = 0  # balanced_blocks: finished slots / spans at row stride vn (vw on the DEST-resident path)
    fs: int = 0  # fill_split_sd1: scatter_dim -1 shared-read split mode (FS)
    fs_n: int = 1  # fill_split_sd1: fs_n of every fs_d shared tiles on NoC 0
    fs_d: int = 2
    ff: int = 1  # fill_granularity: sub-windows per resident fill window
    ff_ahead: int = 0  # fill_granularity: next fill sub-window's reads issued before this one's multicast
    fold: int = 0  # s1fix remainder fold
    merge: int = 0  # first_pass_merge: pieces 0 and 1 in one K-interleaved pass (FPM)

    @property
    def partial_slots(self):
        """fp32 cb_partial slots: one per piece whose finish may trail its matmul, two for the merged first pass."""
        return max(self.finish_lag + 1, 2 if self.merge else 1)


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
    bal=0,
    ro=0,
):
    """ro (region_outer): ro row regions x 1 column chunk, halves along the columns, one resident region; the blocking is
    fixed (no further cut when it does not fit L1: None, the caller keeps the plain plan)."""
    chunks = overrides.get("chunks")
    t_stream = t_w if sd == -1 else t_a

    def chunks_of(stack):
        if chunks is not None:
            blk_rows, blk_cols = (Mt, Nt // G) if sd == -1 else (Mt // G, Nt)
            h0 = block_halves(blk_rows, blk_cols)[0]
            return (int(chunks), 1) if h0.nr > h0.nc else (1, int(chunks))
        return chunk_rule(Mt, Kt, Nt, G, sd, rect, L, fidelity, max_pkt, t_stream, stack, bal)

    # sd2_geometry: the scatter -2 half stacking ("x" / "y"; plan override "sd2_stack" forces it)
    if ro:
        stack, (cm, cn) = "x", (ro, 1)
    else:
        stack = overrides.get("sd2_stack") or choose_stack(
            Mt, Kt, Nt, G, sd, rect, L, fidelity, max_pkt, ring, chunks_of
        )
        cm, cn = chunks_of(stack)
    while True:
        geo = make_geometry(Mt, Nt, G, sd, cm, cn, rect, stack, bal, ro)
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
        if ro:
            return None  # region_outer: fixed blocking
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


def _fold_rows_fit(geo, sb_h):
    """fold: every core's remainder rows fit one sb_h x 1 subblock (max over halves / chunks of ceil(vm / group))."""
    for h in geo["halves"]:
        if h.empty:
            continue
        for _, nr in h.rows:
            for _, nc in h.cols:
                e = nc % h.n_col
                if e == 0:
                    continue
                vm = -(-nr // h.n_row)
                g = h.n_col // e
                if -(-vm // g) > sb_h:
                    return False
    return True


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


def _unpacks(h, w):
    """Unpacked tiles per K step of an h x w matmul subblock (llk_unpack_AB_matmul: the wider side reuses the other
    operand's tile, the narrower side's tiles are unpacked once per reuse row)."""
    return h * (1 + w) if w >= h else w * (1 + h)


def split_subblocks(CM, CN, limit=4):
    """Main h0 x w0 subblocks over the first CN - rw columns and rh x rw ones over the last rw (rw < w0), each <= limit
    tiles: the split with the fewest unpacked tiles per tile-matmul (ties: fewer subblocks). (ratio, h0, w0, rh, rw)."""
    best = None
    for h0 in (h for h in range(1, CM + 1) if CM % h == 0):
        for w0 in range(1, min(CN, limit // h0) + 1):
            main_w = CN // w0 * w0
            rw = CN - main_w
            n_sb = CM // h0 * (main_w // w0)
            unp = n_sb * _unpacks(h0, w0)
            rh = 1
            if rw:
                rh = max(h for h in range(1, CM + 1) if CM % h == 0 and h * rw <= limit)
                n_sb += CM // rh
                unp += CM // rh * _unpacks(rh, rw)
            cand = (unp / (CM * CN), n_sb, h0, w0, rh, rw)
            if best is None or cand[:2] < best[:2]:
                best = cand
    return (best[0],) + best[2:]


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


def _line_owner_order(G, p):
    """s1fix (from Dragica's A handoff kernel, LINE_ORDER "arrival", Refinement 3 OVERLAP): chip p's other owners by
    estimated arrival (hops travelled + rank in the upstream sender's farthest-first stream; 0 = no arrival, an end
    chip), ties to the owner whose outgoing link carries less, then farthest first. Within a direction it stays
    farthest first, so every receiver's arrival ordinals follow its sender's order."""
    others = [b for b in range(G) if b != p]

    def arrival(b):
        if b > p:
            return 0 if p == 0 else p + (G - 1 - b)
        return 0 if p == G - 1 else (G - 1 - p) + b

    def out_load(b):
        return G - 1 - p if b > p else p

    return sorted(others, key=lambda b: (arrival(b), out_load(b), -abs(b - p)))


def line_schedule(p, G, order):
    east = [dict(o=o, arr=[EAST] if p > 0 else [], act=EAST) for o in range(G - 1, p, -1)]
    west = [dict(o=o, arr=[WEST] if p < G - 1 else [], act=WEST) for o in range(0, p)]
    owner = [dict(o=p, arr=([EAST] if p > 0 else []) + ([WEST] if p < G - 1 else []), act=ACT_STORE)]
    if LINE_ORDER == "arrival":
        by_o = {b["o"]: b for b in east + west}
        blocks = [by_o[b] for b in _line_owner_order(G, p)] + owner
    else:
        blocks = (east + west if p <= G - 1 - p else west + east) + owner
    return [dict(b, cm=cm, cn=cn) for b in blocks for cm, cn in order]


def schedules(G, ring, order, region_outer=False):
    """{position: [half 0 pieces, half 1 pieces]} with thresholds, landing slots and region fills filled in.

    region_outer (scatter -1): the ring / line schedule of each row region (chunk m) in turn, region 0 first: every
    region's pieces form the plain schedule of a one-region call, so each link stream's sends and arrivals stay in
    the same order on both ends (regions back to back), and a dependency never crosses a region."""
    out = {}
    if region_outer:
        regions = sorted({cm for cm, _ in order})
        parts = [[(cm, cn) for cm, cn in order if cm == r] for r in regions]
    else:
        parts = [order]
    for p in range(G):
        if ring:
            out[p] = [[pc for part in parts for pc in ring_schedule(p, G, d, part)] for d in (EAST, WEST)]
        else:
            s = [pc for part in parts for pc in line_schedule(p, G, part)]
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


def piece_busiest(plan):
    """The busiest core's valid tiles in one piece (max over the pieces' chunks): the fold's vm * q + its remainder
    rows, else vm * the widest valid column count (a rotated remainder still lands on some core of every piece)."""
    out = 0
    for h in plan.geo["halves"]:
        if h.empty:
            continue
        for _, nr in h.rows:
            for _, nc in h.cols:
                q, e = divmod(nc, h.n_col)
                for i_r in range(h.n_row):
                    vm = split(nr, h.n_row, i_r)[1]
                    for i_c in range(h.n_col):
                        if plan.fold and plan.sd == -1:
                            t = vm * q
                            if e:
                                j = 0
                                while True:
                                    g0, gn = split(h.n_col, e, j)
                                    if i_c < g0 + gn:
                                        break
                                    j += 1
                                t += split(vm, gn, i_c - g0)[1]
                        else:
                            t = vm * -(-nc // h.n_col)
                        out = max(out, t)
    return out


def make_plan(mesh_device, a_shape, w_shape, a_dtype, w_dtype, *, overrides, **kw):
    """s1fix: the plan, or the folded / stacked plan where the fold rule takes it (FOLD_RULE)."""
    plan = _make_plan_s1(mesh_device, a_shape, w_shape, a_dtype, w_dtype, overrides=overrides, **kw)
    if (
        int(overrides.get("fold_rule", FOLD_RULE))
        and overrides.get("fold") is None
        and overrides.get("sd2_stack") is None
        and kw.get("scatter_dim") == -1
        and not plan.fold
    ):
        try:
            alt = _make_plan_s1(
                mesh_device, a_shape, w_shape, a_dtype, w_dtype, overrides={**overrides, "fold": 1, "sd2_stack": "y"}, **kw
            )
        except (RuntimeError, ValueError):
            alt = None
        # the stacked fold only (glm53_dense_ffn_down_packed2, side by side: 18 vs 20 tiles per piece, but 204.0 vs
        # 187.4 us without the fold)
        if alt is not None and alt.fold and alt.geo["stack"] == "y" and piece_busiest(alt) <= FOLD_GAIN * piece_busiest(plan):
            plan = alt
    return _full_packets(plan, mesh_device, a_shape, w_shape, a_dtype, w_dtype, overrides, kw)


def call_busiest(plan):
    """Tiles of the busiest core over the whole call (every piece)."""
    return geo_busiest(plan.geo, plan.G, plan.sd, getattr(plan, "bal", 0) or 0)


def _full_packets(plan, mesh_device, a_shape, w_shape, a_dtype, w_dtype, overrides, kw):
    if os.environ.get("MRS_FULLPKT_DEBUG") == "1":
        print("FULLPKT enter ring", plan.ring, "sd", kw.get("scatter_dim"), "fold", plan.fold, "ov", overrides, flush=True)
    if (
        os.environ.get("MRS_FULLPKT", "1") == "0"
        or plan.ring
        or kw.get("scatter_dim") != -1
        or plan.fold
        or overrides.get("chunks") is not None
        or overrides.get("ncol") is not None
    ):
        return plan
    pk = max(1, ttnn.get_tt_fabric_max_payload_size_bytes() // BF16_TILE_BYTES)
    dbg = os.environ.get("MRS_FULLPKT_DEBUG") == "1"
    if dbg:
        print("FULLPKT P", plan.geo["P"], "pk", pk, "rect", plan.rect, "busiest", call_busiest(plan), flush=True)
    if plan.geo["P"] % pk == 0:
        return plan
    for ncol in range(plan.rect[2] // 2, 1, -1):
        try:
            alt = _make_plan_s1(
                mesh_device, a_shape, w_shape, a_dtype, w_dtype, overrides={**overrides, "chunks": 1, "ncol": ncol}, **kw
            )
        except (RuntimeError, ValueError) as ex:
            if dbg:
                print("FULLPKT ncol", ncol, "error", ex, flush=True)
            continue
        if dbg:
            print("FULLPKT ncol", ncol, "P", alt.geo["P"], "land_dram", alt.land_dram, "busiest", call_busiest(alt), flush=True)
        if alt.land_dram or alt.geo["P"] % pk != 0:
            continue
        if call_busiest(alt) <= FULLPKT_GAIN * call_busiest(plan):
            return alt
        return plan
    return plan


def _make_plan_s1(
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
    if overrides.get("ncol") is not None:  # s1fix: core columns per half (the matmul rectangle narrowed to 2 x ncol)
        rect = (rect[0], rect[1], min(rect[2], 2 * int(overrides["ncol"])), rect[3])
    L = num_links
    if len(cells) < 2 * L:
        raise ValueError(f"matmul_reduce_scatter: the transport strip has {len(cells)} cells, {2 * L} needed")
    max_pkt = max(1, ttnn.get_tt_fabric_max_payload_size_bytes() // BF16_TILE_BYTES)
    t_a, t_w = ttnn.tile_size(a_dtype), ttnn.tile_size(w_dtype)
    budget = l1_bank_bytes(mesh_device) - L1_HEADROOM - l1_out_bytes
    # balanced_blocks: requested on scatter_dim -1 (override "bal"), kept only where the plan is DEST-resident
    # inexpressible on scatter_dim -2: there the rotated axis (columns) is the RESIDENT shared operand's (W), whose
    # slice per core must be the same for every owner of a chunk (filled once, re-credited)
    saved_bal = overrides.get("bal")
    bal = int(saved_bal) if saved_bal is not None else BAL
    bal = bal if scatter_dim == -1 else 0
    fold_req = int(overrides.get("fold", FOLD)) and scatter_dim == -1
    if fold_req:
        bal, saved_bal = 0, 0  # the fold replaces the rotated remainder
    ro = 0  # region_outer: row regions of the region-outer geometry (0: the plain geometry), decided below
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
        bal=bal,
        ro=ro,
    )
    sol = solve(0)
    dr_req = int(overrides["dest_res"]) if overrides.get("dest_res") is not None else DEST_RES
    if bal and dr_req and sol["geo"]["P"] > DEST_RES_MAX_P and overrides.get("chunks") is None:
        # a P > 8 plan (K-block-outer path, nominal blocks) whose halves cut into twice the chunks fit the DEST-resident
        # path: taken where the rotated valid blocks lower the busiest core's tiles over the call (glm53_o_proj /
        # glm53_dense_ffn_down: C 1 -> 2, P 10 -> 6, busiest 40 -> 36 tiles)
        g0 = sol["geo"]
        base_busiest = G * g0["chunks_m"] * g0["chunks_n"] * g0["P"]
        saved = overrides
        overrides = {**overrides, "chunks": 2 * max(g0["chunks_m"], g0["chunks_n"])}
        sol2 = solve(0)
        if sol2["geo"]["P"] <= DEST_RES_MAX_P and geo_busiest(sol2["geo"], G, scatter_dim, bal) < base_busiest:
            sol = sol2
        else:
            overrides = saved
    if (
        bal
        and (not dr_req or sol["geo"]["P"] > DEST_RES_MAX_P)
        and not _uniform_kblock(sol["geo"], fidelity, half_ok, overrides)
    ):
        bal = 0  # valid-width compute needs the resident path or uniform subblocks: elsewhere rotating buys nothing
        sol = solve(0)
    if bal >= 2 and saved_bal is None:
        # proportional halves load one ring direction more than the other (deepseek_v3_o_proj 26 / 30 owner columns):
        # kept where the call stays compute-bound with them (bal_estimate), else the rotation alone (equal halves).
        # Measured (same lease vs base_s2, fastest chip): kimi_k27_dflash_fc bal 2 -2.4 %, bal 1 -3.5 %
        bal = 1
        g1 = solve(0)["geo"]
        e1 = bal_estimate(g1, G, scatter_dim, 1, Kt, fidelity, L, max_pkt)
        e2 = bal_estimate(sol["geo"], G, scatter_dim, 2, Kt, fidelity, L, max_pkt)
        if e2 <= e1:
            bal = 2
        else:
            sol = solve(0)
    # region_outer (REGION_OUTER): halves along the columns, RO_REGIONS row regions walked region-outer, one resident
    # A region per core. Taken where the plain plan holds A whole (res_kt = Kt) and the region-outer one does too, on the
    # valid-width path, and it lowers both the busiest core's tiles and the compute-vs-link estimate. Forced (ro 2):
    # wherever it is expressible with A whole (test coverage of the order, the refill and the line schedule).
    ro_mode = int(overrides["ro"]) if overrides.get("ro") is not None else REGION_OUTER
    if ro_mode and scatter_dim == -1 and overrides.get("chunks") is None and (bal >= 2 or ro_mode == 2):
        ro = RO_REGIONS
        sol_ro = solve(0)
        ok = sol_ro is not None and sol_ro["res_kt"] == Kt and sol_ro["geo"]["chunks_m"] == RO_REGIONS
        if ok and ro_mode != 2:
            g0, g1 = sol["geo"], sol_ro["geo"]
            path_ok = (dr_req and g1["P"] <= DEST_RES_MAX_P) or _uniform_kblock(g1, fidelity, half_ok, overrides)
            ok = (
                sol["res_kt"] == Kt
                and path_ok
                and geo_busiest(g1, G, scatter_dim, bal) < geo_busiest(g0, G, scatter_dim, bal)
                and bal_estimate(g1, G, scatter_dim, bal, Kt, fidelity, L, max_pkt)
                < bal_estimate(g0, G, scatter_dim, bal, Kt, fidelity, L, max_pkt)
            )
        if ok:
            sol = sol_ro
        else:
            ro = 0
    kb_explicit = overrides.get("kb")  # the caller's (before the re-read policy pins its solve's kb)
    # s1fix: re-read traffic policy (from all): partial residency re-reads the shared K-suffix per piece; re-solve with
    # fewer chunks and either landing at the solve's kb, keep the fewest modelled DRAM bytes (ties: the default)
    if int(overrides.get("reread", REREAD_POLICY)) and scatter_dim == -1 and 0 < sol["res_kt"] < Kt and ro == 0:
        geo0 = sol["geo"]
        c0 = max(geo0["chunks_m"], geo0["chunks_n"])
        if geo0["chunks_m"] == 1 or geo0["chunks_n"] == 1:
            fixed = {k: overrides[k] for k in ("chunks", "kb", "landing") if overrides.get(k) is not None}
            best = (_dram_bytes(sol, G, Kt, scatter_dim, t_a, t_w), {})
            # s1fix: never trade an L1 landing for a DRAM one (kimi_k3_dense_ffn_down: L1 res_kt 176 320.4 us -> DRAM
            # res_kt 264 346.0 us; the byte model has no landing-latency term)
            lands = ("dram", "l1") if sol["land_dram"] else ("l1",)
            for C in range(c0, 0, -1):
                for land in lands:
                    trial = {**dict(chunks=C, kb=sol["kb"], landing=land), **fixed}
                    base_overrides, overrides = overrides, {**overrides, **trial}
                    try:
                        s_ = solve(0)
                    except RuntimeError:
                        s_ = None
                    overrides = base_overrides
                    if s_ is None:
                        continue
                    b = _dram_bytes(s_, G, Kt, scatter_dim, t_a, t_w)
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
            sh_ahead=P4F_DEPTH - 1,
            st_ahead=P4F_DEPTH - 1,
        )
        if sol["land_dram"]:
            pol["d_land"] = 1
        base_overrides = overrides
        overrides = {**pol, **base_overrides}  # explicit overrides win
        sol = solve(0)
        # one more stream window (and look-ahead) where it fits without lowering res_kt
        if "d_stream" not in base_overrides:
            pol.update(d_stream=P4F_DEPTH + 1, st_ahead=P4F_DEPTH)
            trial = {**pol, **base_overrides}
            overrides, sol_x = trial, None
            sol_x = solve(0)
            if sol_x["res_kt"] == sol["res_kt"]:
                sol = sol_x
            else:
                overrides = {**dict(pol, d_stream=P4F_DEPTH, st_ahead=P4F_DEPTH - 1), **base_overrides}
    # s1fix: packed4_feed K-block rule (from all): grow kb toward HANDOFF_MIN_CYC FPU cycles per subblock per K-block
    # where the solve keeps the chunking, the landing, the shared window depth and some resident K-prefix
    if (
        int(overrides.get("kb_rule", KB_RULE))
        and kb_explicit is None
        and int(overrides.get("p4f", P4F_POLICY))
        and scatter_dim == -1
        and 0 < sol["res_kt"] < Kt
    ):
        kb_solve = sol["kb"]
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
            if __import__("os").environ.get("MRS_DBG"): print("KBRULE", kb_up, kb_h, keep(sol), s_up and (keep(s_up), s_up["res_kt"]), flush=True)
            if s_up is not None and keep(s_up) == keep(sol) and (s_up["res_kt"] > 0 or int(overrides.get("kb_res0", KB_RES0))):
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
    nkb_dec = sol["nkb"]
    # DEST-resident K (DEST_RES): eligible where the core block fits the full-sync fp32 DEST
    dest_res = int(overrides["dest_res"]) if overrides.get("dest_res") is not None else DEST_RES
    dest_res = dest_res if sol["geo"]["P"] <= DEST_RES_MAX_P else 0
    if overrides.get("finish_lag") is not None:
        finish_lag = int(overrides["finish_lag"])
        sol_f = solve(finish_lag) if finish_lag > 0 else sol
        assert sol_f is not None, "finish_lag override: the region-outer blocking does not fit L1"
        sol = sol_f
    elif (
        sol["geo"]["chunks_m"] * sol["geo"]["chunks_n"] >= FINISH_LAG_MIN_CHUNKS
        and nkb_dec >= FINISH_LAG_MIN_KBLOCKS
        and (not dest_res or nkb_dec <= FINISH_LAG_MAX_KBLOCKS_RES)
    ):
        # resident with a lag: one more fp32 slot (cb_spill) saves the running DEST partial around a mid-piece finish
        spill_slot = 1 if dest_res and int(overrides.get("dr_spill", 1)) else 0
        for lag in range(FINISH_LAG, 0, -1):
            sol_lag = solve(lag + spill_slot)
            if sol_lag is not None and key(sol_lag) == key(sol):  # region_outer: None = does not fit
                sol, finish_lag = sol_lag, lag
                break
    # first_pass_merge (FPM): pieces 0 and 1 in one K-interleaved first pass, where expressible (merge_expressible),
    # where its fp32 slots (2 cb_partial slots, + cb_spill when piece 1 waits for an arrival) leave the plan unchanged,
    # and (FPM 1) where the plan rule holds (merge_rule: a fill-bound first pass, ports with slack for the later first
    # send)
    merge, merge_spill = 0, False
    fpm = int(overrides["fpm"]) if overrides.get("fpm") is not None else FPM
    if fpm:
        sched_m = schedules(G, ring, chunk_order(sol["geo"], scatter_dim), bool(sol["geo"]["region_outer"]))
        if merge_expressible(sched_m, sol["geo"], scatter_dim, dest_res, sol["res_kt"], Kt):
            merge_spill = any(len(sched_m[p][h][1]["arr"]) > 0 for p in sched_m for h in range(2) if sched_m[p][h])
            spill = 1 if dest_res and (finish_lag > 0 or merge_spill) and int(overrides.get("dr_spill", 1)) else 0
            sol_m = solve(max(finish_lag + 1, 2) + spill - 1)
            if sol_m is not None and key(sol_m) == key(sol):
                ok = fpm == 2 or merge_rule(sol_m, G, scatter_dim, bal, Kt, fidelity, L, max_pkt, t_a, t_w, sched_m)[0]
                if ok:
                    sol, merge = sol_m, 1
    geo = sol["geo"]
    # DEST sync and the output subblock: the caller's half sync unless its subblock would be unpack-bound
    half_sync = half_ok and half_sync_ok(geo["CM"], geo["CN"], fidelity)
    if overrides.get("half_sync") is not None:  # measurement override (never half sync on a full-sync caller)
        half_sync = half_ok and bool(overrides["half_sync"])
    sb_h, sb_w = subblock(geo["CM"], geo["CN"], 4 if half_sync else 8)
    if dest_res:
        # resident: one subblock = the core block; full sync (8 fp32 tiles), or half sync where it fits (dr_half)
        half_sync = half_ok and bool(int(overrides.get("dr_half", 0))) and geo["P"] <= DEST_RES_MAX_P // 2
        sb_h, sb_w = geo["CM"], geo["CN"]
    # Blackhole row MOP: half sync, and the resident core block (2x3 full sync: -5.1 % deepseek_v3_o_proj, -4.5 %
    # kimi_k3_dense_ffn_down_ring on the K-block-outer path alone; 1x5 full sync K-block outer measured +2.3 %)
    # split subblocks (SB_SPLIT): half sync where the uniform half-sync subblock is unpack-bound but a split is not
    rem_h, rem_w = 1, 0
    split = str(overrides.get("sb_split", "")).strip()
    if not dest_res and split not in ("", "0", "auto"):  # measurement override: "h0,w0,rh,rw"
        sb_h, sb_w, rem_h, rem_w = (int(x) for x in split.split(","))
        half_sync = half_ok and max(sb_h * sb_w, rem_h * rem_w) <= 4
    elif not dest_res and half_ok and (split == "auto" or (SB_SPLIT and not half_sync and split != "0")):
        # "auto" (test coverage): the split wherever it has a remainder, unpack-bound or not
        ratio, h0, w0, rh, rw = split_subblocks(geo["CM"], geo["CN"], 4)
        if rw and (split == "auto" or ratio * 32 / _cycles_per_tile(fidelity) <= HALF_SYNC_MAX_UNPACK):
            half_sync, sb_h, sb_w, rem_h, rem_w = True, h0, w0, rh, rw
    if (
        int(overrides.get("col_sb", COL_SB))
        and not dest_res
        and half_ok
        and split in ("", "0")
        and geo["P"] > DEST_RES_MAX_P
    ):
        h_c = max(h for h in range(1, min(4, geo["CM"]) + 1) if geo["CM"] % h == 0)
        if h_c > 1:
            half_sync, sb_h, sb_w, rem_h, rem_w = True, h_c, 1, 1, 0
    row_mop = half_sync or bool(dest_res)
    if overrides.get("row_mop") is not None:
        row_mop = bool(int(overrides["row_mop"]))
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
    # stream senders per line (stream_multi_sender): every line of every live half needs >= ms cores
    st_line = min((hh.w if geo.get("stream_rows", False) else hh.h) for hh in geo["halves"] if not hh.empty)
    ms = int(overrides["ms"]) if overrides.get("ms") is not None else MS_SENDERS
    if fold_req:
        ms = 1
    if overrides.get("ms") is None and ms > 1:
        # carve-outs, measured (perf_experiments/stream_multi_sender, same lease vs base_s1, fastest / slowest chip):
        # stacked scatter -2 halves (the stream runs along grid rows; a 2nd sender mid-row multicasts east around the
        # torus row, through the other half and the port column): mimo_v26_flash_mlp_down +3.6 / +3.6 %,
        # mimo_v26_flash_o_proj +0.4 / +0.5 %; >= 2 chunks with <= 2 K-blocks per piece (the 3rd-slot look-ahead
        # already hides the reads, the exchange paces): kimi_k27_dflash_fc +1.1 / +1.3 % and +1.3 / +1.5 % (two leases);
        # the K-block-outer plans (P > DEST_RES_MAX_P: the matmul, not the stream, paces every piece there, the 2nd
        # sender's reads only contend), measured on top of the split subblocks (integration int_a1 -> int_a1ms, same
        # lease): glm53_dense_ffn_down +0.0 / +2.0 %, glm53_o_proj +0.3 / +1.0 %, glm53_dense_ffn_down_packed4
        # +0.3 / +0.4 %, glm53_dense_ffn_down_packed2 flat
        if geo.get("stream_rows", False) or (C >= 2 and nkb_dec <= 2) or geo["P"] > DEST_RES_MAX_P:
            ms = 1
    ms = max(1, min(ms, MS_MAX, st_line))
    prefix_suffix = scatter_dim == -1 and 0 < sol["res_kt"] < Kt
    res_spread = bool(int(overrides.get("res_spread", 0))) and prefix_suffix
    # look-ahead depths (windows in flight past the one being sent): each needs a free slot and a read trid
    sh_ahead = min(int(overrides.get("sh_ahead", 0)), sol["d_shared"] - 1, 3) if prefix_suffix else 0
    st_ahead = min(int(overrides.get("st_ahead", 0)), d_stream - 1, 3)
    if ms > 1:  # a window's parts are whole rows (or K-columns of a one-row A window)
        outer = sol["kb"] if scatter_dim == -1 else geo["CM"]
        if 1 < outer < ms:
            ms = outer
    order = chunk_order(geo, scatter_dim)
    sched = schedules(G, ring, order, bool(geo["region_outer"]))
    # vw: the DEST-resident path, and the K-block-outer path where its subblocks are uniform (rem_w 0: the valid block
    # is the first ceil(vn / sb_w) subblock columns)
    vw = (int(overrides["vw"]) if overrides.get("vw") is not None else VW) if (dest_res or rem_w == 0) else 0
    fold = int(bool(fold_req and vw and not dest_res and rem_w == 0 and sb_w == 1 and _fold_rows_fit(geo, 4)))
    if bal and not vw:
        bal = 0
    rot = rotations(geo, G, order) if bal else {}
    for p in sched:
        for h in range(2):
            for pc in sched[p][h]:
                pc["rot"] = rot.get((h, pc["o"], pc["cm"], pc["cn"]), 0)
    # fill_granularity: fill sub-windows (FF; plan key "ff" forces it where expressible)
    ff, ff_ahead = 1, 0
    ff_ok = (
        dest_res > 0
        and sol["res_kt"] > 0
        and (scatter_dim == -2 or geo["CM"] == 1)
        and sh_ahead == 0
        and int(overrides.get("feed_ahead", FEED_AHEAD)) == 0
    )
    if ff_ok:
        rule_ff, rule_ahead = ff_rule(geo, scatter_dim, sol["kb"], t_a, t_w, fidelity)
        ff_req = int(overrides["ff"]) if overrides.get("ff") is not None else rule_ff
        ff = max(d for d in range(1, sol["kb"] + 1) if sol["kb"] % d == 0 and d <= max(1, ff_req))
        ff_ahead = (
            int(overrides["ff_ahead"])
            if overrides.get("ff_ahead") is not None
            else ff_inflight(geo, scatter_dim, sol["kb"], ff, t_a, t_w)
        )
    most = max(sum(len(pc["arrs"]) for pc in sched[p][h]) for p in sched for h in range(2))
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
        sh_stagger=bool(int(overrides.get("sh_stagger") or 0)),
        d_shared=sol["d_shared"],
        d_land=sol["d_land"],
        d_fin=sol["d_fin"],
        dest_res=dest_res,
        row_mop=row_mop,
        rem_h=rem_h,
        rem_w=rem_w,
        dr_spill=int(overrides.get("dr_spill", 1)) if dest_res and (finish_lag > 0 or (merge and merge_spill)) else 0,
        merge=merge,
        ms=ms,
        bal=bal,
        vw=vw,
        narrow=(int(overrides["narrow"]) if overrides.get("narrow") is not None else NARROW)
        if vw and scatter_dim == -1 and not fold
        else 0,
        fold=fold,
        compact=int(bool(vw and dest_res)),
        # fill_split_sd1: scatter_dim -1 only, never with the K-suffix look-ahead (dedicated NoC mode, sh_ahead)
        fs=(
            int(overrides["fs"])
            if overrides.get("fs") is not None
            else (FS if fill_split_on(geo, sol["res_kt"], Kt, t_a, t_w) else 0)
        )
        if scatter_dim == -1 and sh_ahead == 0 and sol["res_kt"] > 0
        else 0,
        fs_n=int(str(overrides.get("fs_r", f"{FS_R[0]}/{FS_R[1]}")).split("/")[0]),
        fs_d=int(str(overrides.get("fs_r", f"{FS_R[0]}/{FS_R[1]}")).split("/")[1]),
        ff=ff,
        ff_ahead=min(ff_ahead, 3) if ff > 1 else 0,
    )


def _fill_lines(geo, sd):
    """(fill senders, nominal tiles of one fill window per sender) of the resident shared operand: one sender per
    shared line (grid rows of each half; grid columns with stacked scatter_dim -2 halves), one line across both halves
    when their slices match (_shared_lines_match)."""
    h0, h1 = geo["halves"]
    live = [hh for hh in (h0, h1) if not hh.empty]
    col_lines = sd == -2 and geo.get("stack") == "y"
    if sd == -1:
        span = len(live) == 2 and h0.rows == h1.rows and h0.n_row == h1.n_row and h0.h == h1.h
    elif col_lines:
        span = len(live) == 2 and h0.cols == h1.cols and h0.n_col == h1.n_col and h0.w == h1.w and h0.x0 == h1.x0
    else:
        span = len(live) == 2 and h0.cols == h1.cols and h0.n_col == h1.n_col and h0.h == h1.h
    lines = sum((hh.w if col_lines else hh.h) for hh in (live[:1] if span else live))
    return lines, (geo["CM"] if sd == -1 else geo["CN"]), col_lines


def ff_rule(geo, sd, kb, t_a, t_w, fidelity):
    """fill_granularity plan rule: (sub-windows per resident fill window, 1 = off). Where the fill paces piece 0 (one
    fill window over all fill senders takes longer at STREAM_DRAM_BPS than the core block's matmul of that window), the
    window is cut into the most sub-windows (dividing kb) that each still take FF_ROUND_*_S of fill. Measured, the rule
    (same lease vs base_s5, fastest / slowest chip): mimo_v26_flash_o_proj ff 8 -5.6 / -4.1 %, mimo_v26_flash_mlp_down
    ff 8 -3.5 / -3.4 %, glm53_q_a_proj_rows ff 2 -2.8 / -2.9 %, glm53_qkv_a_rows ff 3 -2.6 / -2.9 % (ff 2: -3.3 / -3.0,
    not taken: a threshold that picks it sits within 2 % of dropping kimi_k31_q_a_proj_rows to ff 1),
    kimi_k31_q_a_proj_rows ff 2 -1.7 / -1.9 %, kimi_k31_qkv_a_rows ff 2 -1.1 / -0.6 %; each the case's best of
    ff 1..8 x 1..3 ahead but glm53_qkv. Finer than the rule loses: ff 8 on the side-by-side rows cases +5..9 %, ff 4
    +0..2 %; mimo with side-by-side halves (forced) ff 8 +1.2 % vs ff 4 -1.9 % (mlp) / -6.0 % (o_proj). Carve-out,
    measured: scatter_dim -1 (deepseek_v3_q_a_proj, the only expressible case: its W stream paces piece 0, the first
    K-step does not move, slowest chip +1.6..2.8 % at ff 2 / 4)."""
    if not FF or (sd == -1 and not FF_ON_SD1):
        return 1, 0
    t_sh = t_a if sd == -1 else t_w
    lines, cross, col_lines = _fill_lines(geo, sd)
    t_win = lines * kb * cross * t_sh / STREAM_DRAM_BPS
    t_mm = geo["P"] * kb * _cycles_per_tile(fidelity) / AICLK_HZ
    if t_win <= t_mm:
        return 1, 0  # the matmul paces piece 0: finer fill windows only add rounds
    t_round = FF_ROUND_COL_S if col_lines else FF_ROUND_ROW_S
    return max(d for d in range(1, kb + 1) if kb % d == 0 and (d == 1 or t_win / d >= t_round)), 0


def ff_inflight(geo, sd, kb, ff, t_a, t_w):
    """fill_granularity: sub-windows whose reads are in flight past the one being multicast, FF_INFLIGHT_B per fill
    sender in all. Measured, mimo_v26_flash_mlp_down (busiest core's fill end, zones; base 70.8 us): 104 KB per sender
    (ff 8, 3 ahead) 71.5 us, 52 KB (ff 8, 1 ahead) 79.9 us, 208 KB (ff 4, 3 ahead) 80.7 us with the A stream's piece 0
    starved (62.6 vs 44.2 us); same lease, ff 4 with 104 / 156 / 208 KB in flight -1.1 / +2.6 / +4.0 %."""
    if ff <= 1:
        return 0
    sub = (kb // ff) * (geo["CM"] if sd == -1 else geo["CN"]) * (t_a if sd == -1 else t_w)
    return max(1, min(3, round(FF_INFLIGHT_B / sub) - 1))


def rotations(geo, G, order):
    """balanced_blocks: {(half, owner, chunk_m, chunk_n): rot} — piece (o, cm, cn)'s column remainder (its nc % n_col
    +1 columns) goes to the half's core columns rot, rot + 1, ... (mod n_col), continuing round-robin from the previous
    piece of the canonical order (owners ascending, chunks in transport order), so every core's column total over the
    call is within one of the average. A function of (half, owner, chunk) only: every chip splits a given piece the same
    way, so an arrival lands in the core that computed the same columns upstream."""
    rot = {}
    for hidx, h in enumerate(geo["halves"]):
        if h.empty:
            continue
        acc = 0
        for o in range(G):
            for cm, cn in order:
                rot[(hidx, o, cm, cn)] = acc % h.n_col
                acc += h.cols[cn][1] % h.n_col
    return rot


def _uniform_kblock(geo, fidelity, half_ok, overrides):
    """balanced_blocks: whether make_plan's K-block-outer subblocks of this geometry are uniform (no split subblocks,
    rem_w 0), the case where valid-width compute runs the subblock columns covering the valid block."""
    split = str(overrides.get("sb_split", "")).strip()
    if split not in ("", "0", "auto"):
        return int(split.split(",")[3]) == 0
    half_sync = half_ok and half_sync_ok(geo["CM"], geo["CN"], fidelity)
    if overrides.get("half_sync") is not None:
        half_sync = half_ok and bool(overrides["half_sync"])
    if half_ok and (split == "auto" or (SB_SPLIT and not half_sync and split != "0")):
        ratio, h0, w0, rh, rw = split_subblocks(geo["CM"], geo["CN"], 4)
        if rw and (split == "auto" or ratio * 32 / _cycles_per_tile(fidelity) <= HALF_SYNC_MAX_UNPACK):
            return False
    return True


def geo_busiest(geo, G, sd, bal):
    """balanced_blocks: the busiest core's matmul tiles over the call with valid-width compute (the rotated remainder
    when bal)."""
    order = chunk_order(geo, sd)
    rot = rotations(geo, G, order) if bal else {}
    out = 0
    for hidx, h in enumerate(geo["halves"]):
        if h.empty:
            continue
        for i_r in range(h.n_row):
            for i_c in range(h.n_col):
                t = 0
                for o in range(G):
                    for cm, cn in order:
                        _, vm = split(h.rows[cm][1], h.n_row, i_r)
                        v = (i_c + h.n_col - rot.get((hidx, o, cm, cn), 0)) % h.n_col
                        _, vn = split(h.cols[cn][1], h.n_col, v)
                        t += vm * vn
                out = max(out, t)
    return out


def bal_estimate(geo, G, sd, bal, Kt, fidelity, L, max_pkt):
    """balanced_blocks: seconds of the busiest core's matmul over the call vs the busier ring direction's link time
    (its half's bytes over G - 1 hops at the chunk rule's two-link packet rate), whichever binds."""
    t_mm = geo_busiest(geo, G, sd, bal) * Kt * _cycles_per_tile(fidelity) / AICLK_HZ
    half_bytes = max(h.nr * h.nc for h in geo["halves"] if not h.empty) * BF16_TILE_BYTES
    rate = L * _packet_rate(packet_tiles(max_pkt, geo["P"]))
    return max(t_mm, (G - 1) * half_bytes / rate)


def busiest_tiles(plan):
    """balanced_blocks: (busiest core's matmul tiles over the call, mean) as the compute runs them (nominal CM x CN per
    piece without vw, the rotated valid block with it)."""
    geo = plan.geo
    out, tot, n = 0, 0, 0
    for hidx, h in enumerate(geo["halves"]):
        if h.empty:
            continue
        for i_r in range(h.n_row):
            for i_c in range(h.n_col):
                t = 0
                for pc in plan.chips[0][hidx]:
                    if plan.vw:
                        _, vm = split(h.rows[pc["cm"]][1], h.n_row, i_r)
                        v = (i_c + h.n_col - pc.get("rot", 0)) % h.n_col
                        _, vn = split(h.cols[pc["cn"]][1], h.n_col, v)
                        t += vm * vn
                    else:
                        t += geo["P"]
                out = max(out, t)
                tot += t
                n += 1
    return out, tot / max(1, n)


PSR_PLACES = ("split", "split_all", "top", "mix", "mixr", "bot0", "mix1", "mixr107", "bot107")


def _psr_place():
    """Port layout policy. Measurement-only override MRS_PSR_PLACE (perf_experiments/port_send_rate); the op's path is
    "split"."""
    v = os.environ.get("MRS_PSR_PLACE", "") or "split"
    assert v in PSR_PLACES, v
    return v


def port_layout(plan):
    """{(d, l): (logical cell, NoC name)} of the 2 L port senders on the transport strip.

    split (the op, perf_experiments/port_send_rate): direction 0's L ports on the strip's top cells sending on NoC 1,
      direction 1's on the column strip's cells at physical rows 10 and 7 (strip rows n - 2, n - 5) sending on NoC 0.
      Why: a port's router writes (payload + header + credit into the Ethernet core's slot) follow the sender NoC's
      dimension order. On NoC 1 (north, then west) every strip-column port climbs the strip column to the Ethernet row
      and runs west along it, so all 2 L ports share the column's last link and the row's links: isolated, 4 ports
      on the top cells reach 19-27 GB/s each vs 31-34 for one alone (kimi_k27_dflash_fc packets, router floor
      ~360 ns per 12 KB packet), the payload injection taking 9-22 us of each port's loop vs 3 alone. Half the ports
      on NoC 0 (east along their row, then south through the wrap to the Ethernet row) halve that funnel. Their rows
      are the strip rows whose NoC 0 east links carry no DRAM read responses (the arch's NoC 0 worker DRAM endpoints
      sit at physical rows 2, 3, 5, 6, 8, 9, 11; responses run east along the endpoint's row) and closest to the
      wrap: the bottom rows (11 / 10, 9 / 8) measured kimi_k3_dense_ffn_down_packed4_ring (feed-bound, NoC 0 stream
      reads) +1.0 % fastest chip, rows 10 / 7 less. Carve-out, measured: a DRAM-landing plan keeps "top"
      (kimi_k3_dense_ffn_down_packed4_ring, the only DRAM-landing focus case, slower with "split" on every lease:
      fastest chip +0.5 to +0.9 %, slowest +1.6 to +3.2 %). A row strip (override "strip": "row") keeps "top".
    split_all  "split" without the DRAM-landing carve-out
    top   every port on the strip's top cells, NoC 1 (the round-start op)
    mix / mixr  direction 0 / 1 on the top cells, NoC 1; the other on the bottom cells, NoC 0
    bot0  every port on the bottom cells, NoC 0; mix1: as mix, every port on NoC 1
    mixr107  direction 1 on the top cells, NoC 1; direction 0 at rows 10 / 7, NoC 0
    bot107   every port on NoC 0 at physical rows 10, 7, 4, 11
    """
    L, cells = plan.L, plan.strip_cells
    n = len(cells)
    place = _psr_place()
    column = n >= 2 and cells[0][0] == cells[1][0]
    if place == "split" and plan.land_dram:
        place = "top"  # carve-out, measured: DRAM landing (kimi_k3_dense_ffn_down_packed4_ring) slower with "split"
    if place == "split_all":
        place = "split"
    if place == "top" or not column or n < 2 * L + 4:
        return {(d, l): (cells[d * L + l], "NOC_1") for d in range(2) for l in range(L)}
    if place == "bot0":
        return {(d, l): (cells[n - 1 - (d * L + l)], "NOC_0") for d in range(2) for l in range(L)}
    if place == "bot107":
        rows = [n - 2, n - 5, n - 8, n - 1]
        return {(d, l): (cells[rows[d * L + l]], "NOC_0") for d in range(2) for l in range(L)}
    lo = 0 if place in ("split", "mix", "mix1") else 1  # the direction kept on the top cells, NoC 1
    low = [n - 2, n - 5] if place in ("split", "mixr107") else [n - 1, n - 2]
    out = {}
    for l in range(L):
        out[(lo, l)] = (cells[l], "NOC_1")
        out[(1 - lo, l)] = (cells[low[l]], "NOC_1" if place == "mix1" else "NOC_0")
    return out


def port_cells(plan):
    """{(d, l): logical cell} on the transport strip (port_layout)."""
    return {k: v[0] for k, v in port_layout(plan).items()}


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
        assert pc.get("rot", 0) < 32, "piece rotation: 5 bits"
        w0 = pc["o"] | (pc["cm"] << 8) | (pc["cn"] << 16) | (pc["act"] << 24) | (pc.get("fill", 0) << 26)
        w0 |= pc.get("rot", 0) << 27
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


def _sh_sender(plan, n_line):
    """Shared-operand line sender: the line's last core (sh_last) or first, staggered along the lines (sh_stagger)."""
    idx = (n_line - 1) if plan.sh_last else 0
    if plan.sh_stagger:
        return ttnn.McastFixedSenderConfig(sender_index=idx, placement=ttnn.McastSenderPlacement.Staggered)
    return ttnn.McastFixedSenderConfig(sender_index=idx)


def _ms_index(line_len, ms, s):
    """In-line index of stream channel s's sender (stream_multi_sender): evenly spaced along the line."""
    return (s * line_len) // ms


def _is_stream_sender(c, half, stagger, stream_rows=False, ms=1):
    """Whether core c of `half` is a stream multicast sender of its line: ColumnMajor groups, one per column of the
    half (Staggered puts column i's sender on row i mod h); with stream_rows (scatter -2 stacked along y) RowMajor
    groups, one per row of the half (row i's sender at column i mod w, or the row's first core). With ms senders per
    line (stream_multi_sender) channel s's sender sits _ms_index(len, ms, s) further along the line."""
    dx, dy = c["x"] - half.x0, c["y"] - half.y0
    pos, grp, n = (dx, dy, half.w) if stream_rows else (dy, dx, half.h)
    idx = [_ms_index(n, ms, s) for s in range(ms)]
    return any(pos == ((i + grp) % n if stagger else i) for i in idx)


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
    # resident shared-operand regions per core (region_outer: 1, refilled at each region's first piece)
    chunks_shared = geo["res_regions"]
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
    # NoC mode on the matmul cores' reader and writer (one mode per core). scatter_dim -2: split shared reads
    # (perf_experiments/shared_feed_split). scatter_dim -1 (fill_split_sd1, plan.fs, FS above): split where the plan rule
    # fill_split_on holds, mode 2 (stream senders dedicated, 1 of 3 fill tiles on NoC 0); elsewhere dedicated mode, every
    # shared read on NoC 1. The Phase-0 carve-out of all of scatter_dim -1 (deepseek_v3_o_proj +19 us, kimi_k27_dflash_fc
    # +7 us) was dynamic mode on every core with half the fill on NoC 0; re-measured this round as fill_split_on's
    # exceptions (the bf8-A o_proj family, W stream >= fill: +2.9..3.0 %).
    split_rd = sd == -2
    fs_mode = plan.fs if sd == -1 else 0
    if fs_mode in (1, 2):
        split_rd = True
    fs_n, fs_d = (plan.fs_n, plan.fs_d) if sd == -1 else (1, 2)
    assert 0 <= fs_n <= fs_d and fs_d >= 1, f"fs_r {fs_n}/{fs_d}"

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
    compute_defines = [("SKIP_COMPUTE", "1")] if "compute" in ablate else []
    compute_defines += zone_defines
    port_defines = [("MRS_ABLATE_FABRIC", "1")] if "fabric" in ablate else []
    port_defines += zone_defines
    if zone_defines and os.environ.get("MRS_PP_FINE", "") not in ("", "0"):
        port_defines += [("MRS_PP_FINE", "1")]  # packet_packing: per-packet step accumulators (measurement only)

    pack_bits, pk_tiles, pk_look = pack_packets(plan, P, CN)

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
            cbs.append(_cb(CB_PARTIAL, plan.partial_slots * P, FP32_TILE_BYTES, ttnn.float32, used_crs))
            if plan.dr_spill:
                cbs.append(_cb(CB_SPILL, P, FP32_TILE_BYTES, ttnn.float32, used_crs))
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
                    fold=int(plan.fold),
                )
                named = lambda extra: [(k, int(v)) for k, v in {**common_geo, **extra}.items()]
                # fill_split_sd1 fs 2: the half's cores in two NoC-mode groups (stream senders dedicated, the rest
                # dynamic); otherwise one group, the whole half, in split_rd's mode
                if fs_mode == 2:
                    ss = [
                        c
                        for c in per_half[h]
                        if _is_stream_sender(c, half, plan.stagger, geo.get("stream_rows", False), plan.ms)
                    ]
                    rx_ = [c for c in per_half[h] if c not in ss]
                    mode_groups = [(g, dyn) for g, dyn in ((ss, False), (rx_, True)) if g]
                else:
                    mode_groups = [(per_half[h], split_rd)]
                readers[h], writers[h] = [], []
                for grp_cores, dyn in mode_groups:
                    # a NoC-mode group as rectangles (merged), never one CoreRange per core: per-core ranges make
                    # dispatch write every kernel binary core by core
                    grp_crs = (
                        half_crs[h]
                        if len(mode_groups) == 1
                        else _crs([(c["x"], c["y"]) for c in grp_cores]).merge(ttnn.CoreRangeSet([]))
                    )
                    # reader: streamed operand + landing
                    rd_rt = ttnn.RuntimeArgs()
                    for c in grp_cores:
                        rd_rt[c["x"]][c["y"]] = [c["i_r"], c["i_c"], c["link"], c["k"]] + list(arrived_addr)
                    reader = ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
                        core_ranges=grp_crs,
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
                                dyn_noc=int(dyn),
                                n_arr_total=n_arr_total,
                                tile_bytes=BF16_TILE_BYTES,
                                narrow=int(plan.narrow),
                                merge=int(plan.merge),
                            )
                        ),
                        runtime_args=rd_rt,
                        defines=dm_defines + ([("MRS_MS", str(plan.ms))] if plan.ms > 1 else []),
                        common_runtime_args=[stream_addr, scratch_addr] + table,
                        config=_dm("RISCV_1", "NOC_0", dyn),
                    )
                    # writer: shared operand + hand-off / store
                    wr_rt = ttnn.RuntimeArgs()
                    for c in grp_cores:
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
                        # that NoC deadlocks the NIU (sanitize.h); never in dedicated NoC mode
                        other_ok = (
                            0
                            if not dyn
                            or _is_stream_sender(c, half, plan.stagger, geo.get("stream_rows", False), plan.ms)
                            else 1
                        )
                        wr_rt[c["x"]][c["y"]] = [c["i_r"], c["i_c"]] + slots + [other_ok]
                    writer = ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
                        core_ranges=grp_crs,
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
                                rd_split=int(dyn),
                                fs_n=fs_n,
                                fs_d=fs_d,
                                tile_bytes=BF16_TILE_BYTES,
                                compact=int(plan.compact),
                                ff=plan.ff,
                                ff_ahead=plan.ff_ahead,
                                merge=int(plan.merge),
                            )
                        ),
                        runtime_args=wr_rt,
                        defines=dm_defines,
                        common_runtime_args=[shared_addr, out_addr, mailbox_addr, out_hi_addr] + table,
                        config=_dm("RISCV_0", "NOC_1", dyn),
                    )
                    readers[h].append(reader)
                    writers[h].append(writer)
                    kernels += [reader, writer]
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
                            rem_h=plan.rem_h,
                            rem_w=plan.rem_w,
                            finish_lag=plan.finish_lag,
                            res_spread=int(plan.res_spread),
                            # Blackhole row MOP in half sync only: in full sync (1x5 subblocks) it measured +2.3 %
                            # (glm53_dense_ffn_down) against the per-tile MOP
                            row_mop=int(plan.row_mop),
                            dest_res=plan.dest_res,
                            cb_spill=CB_SPILL,
                            dr_spill=int(plan.dr_spill),
                            vw=int(plan.vw),
                            narrow=int(plan.narrow),
                            ff=plan.ff,
                            merge=int(plan.merge),
                        )
                    ),
                    runtime_args=cp_rt,
                    common_runtime_args=table,
                    defines=compute_defines,
                    config=compute_config,
                )
                kernels += [compute]

            # ---- multicast channels: streamed operand down each grid column of a half (reader, NoC0); shared
            # operand along each grid row (writer, NoC1), spanning both halves when their slices match. The column
            # senders are staggered (column i's at row i mod h) from 2 chunks per half (_stagger)
            # sd2_geometry (scatter -2 stacked along y, geo["stream_rows"]): the streamed operand (A) goes along each
            # grid row of a half from the row's first core (the NoC 0 multicast runs east over its own row only), the
            # shared operand (W) down each grid column of a half from its bottom core with sh_last (the NoC 1
            # multicast runs north over its own column only, the column analogue of the row's far end)
            stream_rows = geo.get("stream_rows", False)
            st_order, sh_order = (
                (ttnn.McastCoreOrder.RowMajor, ttnn.McastCoreOrder.ColumnMajor)
                if stream_rows
                else (ttnn.McastCoreOrder.ColumnMajor, ttnn.McastCoreOrder.RowMajor)
            )
            st_len = (lambda hh: halves[hh].w) if stream_rows else (lambda hh: halves[hh].h)
            sh_len = (lambda hh: halves[hh].h) if stream_rows else (lambda hh: halves[hh].w)
            sem_id = first_mcast_sem
            if plan.ms == 1:
                for h in live:
                    mc = ttnn.Mcast(
                        mesh_device,
                        ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True),
                        half_crs[h],
                        st_len(h),
                        # staggered or first core of the line: _stagger()
                        (
                            ttnn.McastFixedSenderConfig(sender_index=0, placement=ttnn.McastSenderPlacement.Staggered)
                            if plan.stagger
                            else ttnn.McastFixedSenderConfig()
                        ),
                        st_order,
                    )
                    mc.attach(program, "stream", readers[h], sem_id)
                    sem_id = mc.next_semaphore_id()
            else:
                # stream_multi_sender: ms fixed-sender channels per half ("stream", "stream1", ...), channel s's
                # sender _ms_index(len, ms, s) along each line (+ the line index when staggered). The halves' cores
                # are disjoint, so both halves reuse the same semaphore ids (16 per core).
                sem_end = sem_id
                for h in live:
                    sid = sem_id
                    for s in range(plan.ms):
                        mc = ttnn.Mcast(
                            mesh_device,
                            ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True),
                            half_crs[h],
                            st_len(h),
                            ttnn.McastFixedSenderConfig(
                                sender_index=_ms_index(st_len(h), plan.ms, s),
                                placement=(
                                    ttnn.McastSenderPlacement.Staggered
                                    if plan.stagger
                                    else ttnn.McastSenderPlacement.Uniform
                                ),
                            ),
                            st_order,
                        )
                        mc.attach(program, "stream" if s == 0 else f"stream{s}", readers[h], sid)
                        sid = mc.next_semaphore_id()
                    sem_end = max(sem_end, sid)
                sem_id = sem_end
            if span_shared:
                n_line = sum(sh_len(hh) for hh in live)
                mc = ttnn.Mcast(
                    mesh_device,
                    ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True),
                    used_crs,
                    n_line,
                    _sh_sender(plan, n_line),
                    sh_order,
                )
                mc.attach(program, "shared", [wk for h in live for wk in writers[h]], sem_id)
                sem_id = mc.next_semaphore_id()
            else:
                for h in live:
                    mc = ttnn.Mcast(
                        mesh_device,
                        ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True),
                        half_crs[h],
                        sh_len(h),
                        _sh_sender(plan, sh_len(h)),
                        sh_order,
                    )
                    mc.attach(program, "shared", writers[h], sem_id)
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
                                # region_outer check: the k-th arrival downstream is the same piece (owner, chunk)
                                apc = [q for q in dsched[hh] for a in q["arrs"] if a["d"] == d][k]
                                assert (apc["o"], apc["cm"], apc["cn"], apc.get("rot", 0)) == (
                                    pc["o"],
                                    pc["cm"],
                                    pc["cn"],
                                    pc.get("rot", 0),
                                ), "send / arrival pieces differ"
                                assert halves[hh].rows[pc["cm"]][1] < 256
                                nrnc[hh] = (
                                    halves[hh].rows[pc["cm"]][1]
                                    | (pc.get("rot", 0) << 8)
                                    | (halves[hh].cols[pc["cn"]][1] << 16)
                                )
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
            # one port-sender kernel per NoC (port_layout)
            port_groups = {}
            for cell, noc_name in port_layout(plan).values():
                port_groups.setdefault(noc_name, []).append(cell)
            for noc_name, gcells in sorted(port_groups.items()):
                g_rt = ttnn.RuntimeArgs()
                for x, y in gcells:
                    g_rt[x][y] = list(ps_rt[x][y])
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_sender.cpp"),
                        core_ranges=_crs(sorted(gcells)),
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
                            ("pack", pack_bits),
                            ("pk_tiles", pk_tiles),
                            ("pk_look", pk_look),
                            ("pk_seminc", int(os.environ.get("MRS_PP_SEMINC", "1") != "0")),
                            ("compact", int(plan.compact)),
                            ("fold", int(plan.fold)),
                        ],
                        runtime_args=g_rt,
                        defines=port_defines,
                        common_runtime_args=[scratch_addr, ready_addr, mailbox_addr],
                        config=_dm("RISCV_0", noc_name),
                    )
                )
            program.kernels = kernels
            r, c = coord
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc


def port_spans(plan, CN):
    """Every span (tiles a core sends per unit, the port's span_of: rows x cols with compact finished slots, else
    (rows - 1) x CN + cols) over the plan's pieces. A rotated split (balanced_blocks) permutes which cores get the
    remainder, not the sizes, so the set of spans is the plain split's."""
    halves = plan.geo["halves"]
    spans = set()
    for sched in plan.chips.values():
        for hh in range(2):
            h = halves[hh]
            if h.empty:
                continue
            for pc in sched[hh]:
                nr, nc = h.rows[pc["cm"]][1], h.cols[pc["cn"]][1]
                for i_r in range(h.n_row):
                    vm = split(nr, h.n_row, i_r)[1]
                    for i_c in range(h.n_col):
                        vn = split(nc, h.n_col, i_c)[1]
                        if vm > 0 and vn > 0:
                            spans.add(vm * vn if plan.compact else (vm - 1) * CN + vn)
    return spans


def pack_packets(plan, P, CN):
    """Packed port packets (perf_experiments/packet_packing): (bits, PK, look-ahead). PK = data tiles per packet with
    two 16 B counter words within the fabric's max payload. bit 0: two landed cores whose spans fit PK share one
    scatter packet (some pair of spans fits); bit 2: every pair fits (no span test); bit 1: no pair fits, three landed
    cores share two packets [A, B head, A += 1 (SEMINC chunk)] + [B tail, C, C word, B word] (the three smallest spans
    split feasibly). L1 landing only (a DRAM landing needs the router's flush before each arrival signal), every span
    in one packet (P <= PK). Measurement-only overrides: MRS_PUR_PAIR=0 (no packing), MRS_PP_PACK=<bits> (mask),
    MRS_PP_SEMINC=0 (triple packet 1 carries A's counter word instead of the SEMINC chunk)."""
    pk = (ttnn.get_tt_fabric_max_payload_size_bytes() - 2 * PAIR_WORD_BYTES) // BF16_TILE_BYTES
    if os.environ.get("MRS_PUR_PAIR", "") == "0" or plan.land_dram or P > pk or plan.push_order != 2:
        return 0, max(pk, 1), 1
    spans = port_spans(plan, CN)
    if not spans:
        return 0, pk, 1
    lo, hi = min(spans), max(spans)
    bits = 0
    if 2 * lo <= pk:  # pairs (some two spans fit); every two fit: no span test (the round-start pair selection)
        bits |= 1 | (4 if 2 * hi <= pk else 0)
    else:  # no two spans fit: triples, if the three smallest spans split feasibly
        hh = min(lo - 1, pk - lo)
        # s1fix: no triples on a line: the line ends carry 3 of 4 shards through L ports, so the triple search costs
        # the port more than the packets it saves (kimi_k3_dspark_fc -6 us, kimi_k3_o_proj -8 us, kda_o_proj -4 us)
        if hh >= 1 and 2 * lo - hh <= pk and plan.ring:
            bits |= 2
    if not plan.ring and not bits & 4:
        # s1fix: on a line only packing without a search (every pair fits): the line ends carry 3 of 4 shards through
        # L ports, and the partner search costs the port more than the packets it saves (kimi_k3_dspark_fc). Stream
        # (bit 3, MRS_PP_STREAM=1): the spans cut into full PK-tile packets instead (patch12).
        bits = 8 if os.environ.get("MRS_PP_STREAM", "0") == "1" else 0
    bits &= int(os.environ.get("MRS_PP_PACK", "15"))  # measurement-only mask
    if not bits & 1:
        bits &= ~4
    look = 4 if bits & 1 else 2
    return bits, pk, look


def push_entries(cb_bytes, P, depth=PUSH_DEPTH):
    """Staging ring entries per port (one matmul core's finished span each, P bf16 tiles): every entry that fits below
    the end of cb_finished in the matmul CBs' byte range (cb_bytes), capped by the plan knob push_depth (0: no cap)."""
    n = cb_bytes // (P * BF16_TILE_BYTES)
    if depth:
        n = min(n, int(depth))
    assert 1 <= n < (1 << 16), f"push staging: {n} entries"
    return n


def _shared_lines_match(plan):
    """Both halves' pieces read the same shared-operand slices at every piece index (sd -1: same rows; sd -2:
    same columns) and have the same per-core split across the line, so one sender per grid row feeds both."""
    geo, sd = plan.geo, plan.sd
    h0, h1 = geo["halves"]
    if h0.empty or h1.empty:
        return False
    if sd == -1:
        return h0.rows == h1.rows and h0.n_row == h1.n_row and h0.h == h1.h
    if geo.get("stack") == "y":  # shared lines are grid columns: both halves' columns must line up
        return h0.cols == h1.cols and h0.n_col == h1.n_col and h0.w == h1.w and h0.x0 == h1.x0
    return h0.cols == h1.cols and h0.n_col == h1.n_col and h0.h == h1.h

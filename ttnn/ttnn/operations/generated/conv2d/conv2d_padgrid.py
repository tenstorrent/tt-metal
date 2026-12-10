# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime PADGRID (split WS2D+PADGRID+WMC+FUSED2): the product on a zero-padded output grid.

For a window at stride 1 and dilation 1 on whole channel tiles, on a row-major input height-sharded in L1, every cluster
stages its input rows as the PADDED image into one ALL ring (cb_band): images stacked at hp x wp sticks
(hp = pt + H + pb, wp >= pl + W + pr), every padded position a zero stick. The output is computed on the padded grid,
h_out x wp positions an image (h_out * wp a multiple of 32: no tile-row crosses an image), so the 32 rows of tap (a, b)
of a padded tile-row are 32 CONSECUTIVE sticks of the band, a * wp + b after the tile-row's base: every window tile is
unpacked (UNPACR_TILIZE) straight from the band by the one-entry fused two-tile-row unit (FUSED2). No gather, no window
ring, no zeros per window, no mask. Rows with j' >= W_out are garbage; the writer compacts the real rows into the
output (height-sharded, whole tiles, the rows in order) with one NoC write per run of a face's rows.

What a cluster's NoC interface lands (one port for everything entering L1): its padded band once, the weight slice
(WMC's wave, conv2d_weight_reader.cpp unchanged) and the bias; the op's split without PADGRID lands the band AND the
gathered windows (kH x kW times the band's bytes) and the slice. The rule (padgrid_choice, called by planning.plan_of)
takes PADGRID where its limit beats the op's best plan ranked with LAND, only with the wave.

Regime COL (col_regime; kernels/conv2d_col_*.cpp) replaces a cluster's kernels on a head-first STAIR plan of whole
14 x 14-position images under a 3x3 stride-1 window: a NEO takes one channel tile of the cluster's on all seven padded
tile-rows of the image, the three tap rows share their window tiles, and every cluster of an N group injects part of
the weight slice in the order of use.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, fields, replace
from pathlib import Path

import ttnn

from . import conv2d_program_artifacts as art

E = ttnn.experimental
TILE = art.TILE
KERNEL_DIR = Path(__file__).parent / "kernels"

# --- the split's knobs (one source each) ---
PADGRID = True  # the rule may take the split
# Bytes a band read takes at most (whole sticks; one NoC packet, the overlay's 8 KB). The band reader walks the band's
# image rows from a turn of its N group's own (band_turn_of), so the g_n clusters staging one band read different input
# shards at any time and each source serves one reader: the op's short reads (art.BAND_READ_BYTES), which interleave
# the readers of one source, would then only add a read's issue and its latency.
PADGRID_READ_BYTES = 8192
# cb_out_tiles depth, in units (M_b x N_b tiles) a NEO: two let a NEO pack its next unit while the writer stores this
# one.
PADGRID_OUT_DEPTH_UNITS = 2
# The compaction starts under the pack: cb_out_tiles is STRIDED on both sides (NEO t's entries are its column, slot
# (e, t) = e * C + t, and writer thread t consumes that column), the compute pushes each tile as it packs it
# (CONV2D_PADGRID_TILE_PUSH) and the writer starts a tile's writes as soon as that tile is pushed, instead of the whole
# unit's after its last pack; and the writer gives the last unit's entries back as soon as their writes are issued, so
# the compute's exit runs under them. The pieces of a tile-row are worked out once a unit, before its first tile, into
# a table of row_pieces entries a tile-row (the plan's most). What then bounds the end of a call is the number of
# writes its clusters issue, not their length, the busiest hart or the write state.
# The writer harts: one a NEO (thread t takes NEO t's column of cb_out_tiles). R + W <= 6 with the band reader and the
# weight reader.
PADGRID_WRITERS = art.THREAD_PLAN.compute
# The order of the data-movement harts. tt-metal deals a cluster's DM harts (DM2..DM7) to the kernels in the order of
# the nodes each runs on, then its threads, then its unique id (processor_assignment.cpp: ConstraintScore = nodes x 100
# + threads, ties by name; the ProgramSpec has no way to name a kernel's hart). The program is two work units
# (create_padgrid_artifacts), so the writer runs on half the clusters and the two readers on all of them, and the
# weight reader's id sorts before the band reader's: the weight reader takes DM2, the band reader DM3, the writer
# DM4..DM7. (In one work unit the four-thread writer would take DM2..DM5, the band reader DM6 and the weight reader
# DM7.) The weight reader goes first because its start is the start of the wave, which the products follow: a delay
# of its start delays the whole call by as much, a delay of the band reader's by less.
PADGRID_WEIGHT_READER = "a_weight_reader"  # sorts before "band_reader"
# PADGRID_OUT_SPREAD: the output's shards are the fewest whole tiles high that the grid's cores hold, one a core in the
# grid's row-major order (out_shard_rows), instead of one an M group on the M group's cluster of N group 0. The
# compaction is one NoC write per run of a face's rows (padgrid_writer.cpp), and a shard holder's NoC interface lands
# its transfers one after another: with one shard an M group the holder lands the writes of every N group, spread over
# the grid each holder lands fewer.
PADGRID_OUT_SPREAD = True
# PADGRID_OWN_HOLDERS: with PADGRID_OUT_SPREAD, shard h is held by a cluster of the M group that computes most of its
# rows (N group 0's cluster, then the other N groups'; the next M group that computes some of them when those are
# taken), instead of by core h of the grid in row-major order. Every write of the compaction then lands in its writer's
# own L1 or in a cluster of the same M group or the next, so no writer waits on the acknowledgements of writes to
# shards held far from it. Where a shard finds no free cluster of an M group that computes any of its rows (more shards
# than the plan's clusters hold, as 25 shards on 16 clusters), the row-major placement stays.
PADGRID_OWN_HOLDERS = True
# PADGRID_BY_IMAGE: beside the plans whose M groups are whole rounds, choose_padgrid_plan enumerates the plans whose M
# groups are whole IMAGES (i images a group, i x img_out / 32 padded tile-rows: PadPlan.group_rows), where an image is
# not a whole number of rounds. Such a group's band is its own padded images and nothing of a neighbour's (a 3x3 with
# padding 1 on 14 x 14 positions: 258 sticks, 196 of them read, exactly the image's sticks, where a group of one round
# of 8 padded tile-rows straddles two images: 322 sticks, 253 read), and its rounds hold the group's tile-rows with
# slots to spare: a slot past the group's last tile-row recomputes that row and the writer never stores it (as in the
# last round of any call). Ranked with the others by PadPlan.limit. This is the regime IMG (split SPLIT_IMAGES):
# pinned, SPLIT takes the plans of whole rounds only and SPLIT_IMAGES those of whole images only
# (choose_padgrid_plan's by_image).
PADGRID_BY_IMAGE = True
# PADGRID_PLACE_BANDS: which slot of its N group each cluster takes. Every N group keeps the slots the op gives it
# (art.plan_cores: the wave's rectangles, injectors and work units are those of the slots, whichever M group computes
# there); the M groups are dealt to the slots so that the bands' staging loads no NoC link heavily (band_placement),
# where the output's shards follow the clusters (PADGRID_OWN_HOLDERS finds every shard a cluster that computes its
# rows); elsewhere, and with False, M group m in slot m. The band's staging is one hart's reads one after another (each
# lands before the next is issued) with its zero writes and its loop between them; the links add to it only where one
# carries several bands. Where the shards stay row-major the placement gains nothing, so it is not applied there.
PADGRID_PLACE_BANDS = True
# PADGRID_FIXED_TILES: PADGRID's fixed cost beyond the op's split, in the op's tile weights, added to its limit where
# the rule compares the two: the terms rank by work, and on a call with little of it PADGRID's own fixed work (the
# band's ring set-up and wait, the compaction's tail, a program of four kernels on every cluster) decides (as on one
# image of 16 x 16 positions, 32 -> 64 channels, which the terms alone would give to PADGRID).
PADGRID_FIXED_TILES = 47
# The head-first wave (the weight reader's CONV2D_WMC_HEAD and its head comment). PADGRID's first product waits for the
# cluster's band, the group's bias and the wave's first share; with the band out of the way the first share alone
# decides when the products start.
# HEAD_SHARE_TILES: a share of the head-first wave, in tiles (equal shares of whole K tile-rows, at most g_m of them).
# With smaller shares the stream falls behind the products (every share has a fixed cost of its own); with larger ones
# the first share lands later.
HEAD_SHARE_TILES = 32
# HEAD_READERS_PART: the injectors of the part that read their shares from DRAM at a time in the head-first wave, dealt
# over the N groups (at least one a group). A chained injector issues under the wave's own multicasts into its cluster,
# slower than a free hart, so more of them read at a time than the W_DRAM_HART / W_DRAM_PART harts that saturate the
# part's DRAM (art.Plan.wmc_dram_readers).
HEAD_READERS_PART = 6
# The streamed head-first wave (the weight reader's head comment): every share has its own landing word, a semaphore
# (WMC_HEAD_SEMAPHORES), so a group's head-first wave has at most HEAD_MAX_SHARES shares; injector i >= 1 sends once
# the shares before its own have landed at itself (no token). Its first share is half a share (head_rows): the products
# start sooner, and the hand-over is quick enough that the next share follows before the products have eaten it.
HEAD_MAX_SHARES = 9
# The wave has no ready handshake; its semaphores are the landing words.
WMC_HEAD_SEMAPHORES = [f"wmc_w{j}" for j in range(HEAD_MAX_SHARES)]


def head_rows(plan) -> list:
    """The head-first wave's shares in K tile-rows (they sum to K_t): the first of half a share
    (HEAD_SHARE_TILES / 2 tiles), then shares of HEAD_SHARE_TILES tiles, the last one taking the rest; whole K
    tile-rows, at most g_m and HEAD_MAX_SHARES of them."""
    k_t = plan.geo.k_t
    per = max(1, HEAD_SHARE_TILES // plan.n_b)  # K tile-rows a share
    first = max(1, per // 2)
    if k_t <= first or plan.g_m < 2:
        return [k_t]
    rest = k_t - first
    count = max(1, min(rest // per, plan.g_m - 1, HEAD_MAX_SHARES - 1))  # the shares after the first
    return [first] + [per] * (count - 1) + [rest - per * (count - 1)]


# STAIR (regime STAIR layered on PADGRID): a cluster deals its M group's R padded tile-rows x N_b channel tiles to its C
# NEOs as C equal runs of ONE path (strips of two channel tiles walked as a boustrophedon, so consecutive tiles share a
# tile-row or a channel tile, the fresh side alternating), each run in passes of at most DEST tiles, instead of rounds
# of 2 C slots of two tile-rows x N_b (a slot past the group's last tile-row recomputing it). The busiest NEO then has
# ceil(R x N_b / C) tiles where the slots give it rounds x 2 x N_b (7 padded tile-rows x 4 channel tiles on 4 NEOs: 7
# tiles against 8). Layered on the plan the rule chooses by the slots' terms, where the run gives the busiest NEO fewer
# tiles (PadPlan.stair_better). The products and accumulators are the slots' (bias, then K in order): the results are
# the same bit for bit.
STAIR = True


# STAIR_K_BOUNDARY: what a stair pass loses at each K tile beyond its products and loads (the first product of a K
# tile takes both operands afresh), in stair_rate's unit.
STAIR_K_BOUNDARY = 15
# SNAKE_RATE: a product of the slots' snake (2 x 4 accumulators, walks in turn) in stair_rate's unit: the rate
# W_MM_SNAKE stands for in the stair's weight.
SNAKE_RATE = 18.9


def stair_rate(length: int) -> float:
    """The relative cost of a product of a stair pass of `length` tiles (its walk the same every K tile, an odd pass
    from its weight side), in SNAKE_RATE's unit: a K tile is `length` products at 18 each, or the busier unpacker's
    loads, (length + 1) / 2 for an odd pass and length / 2 + 1 for an even one (its walk starts and ends on one kind)
    at 32 a tile, whichever is more, plus STAIR_K_BOUNDARY."""
    loads = (length + 1) // 2 if length % 2 else length // 2 + 1
    return (max(18.0 * length, 32.0 * loads) + STAIR_K_BOUNDARY) / length


def stair_weight(length: int) -> float:
    """A product of a stair pass of `length` tiles in the op's tile weights: W_MM_SNAKE scaled by stair_rate against the
    snake's rate (SNAKE_RATE)."""
    return art.W_MM_SNAKE * stair_rate(length) / SNAKE_RATE


# One NoC transfer of the output's compaction landing at a shard holder, in the op's tile weights (one matmul tile pair
# on one NEO = 1): a cluster's NoC interface lands its transfers one after another, and a short transfer costs this
# much whatever its length.
W_NOC_WRITE = 6.0 / 32
# The rule ranks a PADGRID plan against the op's best plan: PADGRID's limit (PadPlan.limit: the band's phase, then the
# product, then the compaction's tail; and never under LAND) against max(the op's unit_limit, op_land(the op's plan)).
# LAND is what a cluster's NoC interface lands, in the op's tile weights (W_COPY a tile); the op's own rule has no such
# term, although the landing (band + gathered windows + slice, all through that one interface) is what bounds the op's
# split on a large call.


def snake_weight(n_sub: int) -> float:
    """One tile product of the fused unit's snake with 2 x n_sub accumulators, in the op's tile weights: W_MM_SNAKE
    (the weight at n_sub = 4) scaled by what the two unpackers stream a product against the product's arithmetic, in
    relative costs of 18 a product and 32 a tile streamed: a K tile's 2 n_sub products load 2 n_sub + 1 tiles, the two
    unpackers side by side with the walks in turn: 8 (2 n_sub + 1) / n_sub a product; with one channel tile both
    products of a K tile take a fresh window tile on one unpacker: 32."""
    rate = lambda n: 32.0 if n == 1 else max(18.0, 8.0 * (2 * n + 1) / n)
    return art.W_MM_SNAKE * rate(n_sub) / rate(4)


# --- regime COL ------------------------------------------------------------------------------------------------------
COL = True  # the plans the regime fits run it (col_regime)
COL_DRAM_BANKS = 2  # the part's DRAM banks (the COL kernels assert it against NUM_DRAM_BANKS)
# The COL injectors' asks to DRAM (kernels/conv2d_col_weight_reader.cpp): the slice's first COL_HEAD_GROUPS groups at
# once, group g after them not before COL_PACE_FIRST + (g - COL_HEAD_GROUPS) COL_PACE cycles from the injector's start,
# so that no injector asks faster than the clusters' L1 ports land the groups' multicasts.
COL_HEAD_GROUPS = 2
COL_PACE_FIRST = 300
COL_PACE = 380
# The cycles the band reader of a cluster that injects one of the head's groups waits before its first request, so
# that those groups land first (kernels/conv2d_col_band_reader.cpp; at most 15 x 64).
COL_BAND_HOLD = 192
COL_BAND_SEMAPHORE = "col_b"  # the band's flag (kernels/conv2d_col_band_reader.cpp), the program's only semaphore


def col_band_hold(me: int) -> int:
    """The wait, in units of 64 cycles, of injector `me`'s band reader before its first request."""
    return min(15, COL_BAND_HOLD // 64) if me < COL_HEAD_GROUPS else 0


def col_wave_args(plan, device, cores) -> tuple | None:
    """The COL wave's two words a cluster (kernels/conv2d_col_weight_reader.cpp: col_root, col_me). col_root: its
    first channel tile (bits 0-9) and its N group's rectangle in NoC coordinates (sx 11-15, sy 16-20, ex 21-25,
    ey 26-30). col_me: which injector it is. The injectors are numbered from the member with the fewest hops to the
    rectangle's farthest corner (a multicast waits for its reservation's round trip to that corner), so the slice's
    first groups come from the middle. None where a group is not a whole rectangle of the grid of two clusters or
    more (the wave multicasts into one rectangle a group) or a coordinate does not fit its five bits."""
    out, me = {}, {}
    for n in range(plan.g_n):
        group = list(cores[n * plan.g_m : (n + 1) * plan.g_m])
        x0, x1 = min(c.x for c in group), max(c.x for c in group)
        y0, y1 = min(c.y for c in group), max(c.y for c in group)
        if len({(c.x, c.y) for c in group}) != (x1 - x0 + 1) * (y1 - y0 + 1) or len(group) < 2:
            return None
        reach = lambda c: max(abs(c.x - x0), abs(c.x - x1)) + max(abs(c.y - y0), abs(c.y - y1))
        order = [(c.x, c.y) for c in sorted(group, key=lambda c: (reach(c), c.y, c.x))]
        lo = device.worker_core_from_logical_core(ttnn.CoreCoord(x0, y0))
        hi = device.worker_core_from_logical_core(ttnn.CoreCoord(x1, y1))
        if max(lo.x, lo.y, hi.x, hi.y) >= 32 or n * plan.n_b >= 1024:
            return None
        if (hi.x - lo.x, hi.y - lo.y) != (x1 - x0, y1 - y0):  # (the grid's NoC coordinates are a translation)
            return None
        for c in group:
            out[c] = n * plan.n_b | lo.x << 11 | lo.y << 16 | hi.x << 21 | hi.y << 26
            me[c] = order.index((c.x, c.y))
    return out, me


def col_regime(plan, geo, C: int, head: bool, tag_threads: bool, call: dict) -> bool:
    """Whether the plan's clusters run regime COL (kernels/conv2d_col_compute.cpp): a head-first STAIR plan of
    one-image M groups, the image seven padded tile-rows at pitch 16 under a 3 x kW stride-1 window, as many channel
    tiles a cluster as NEOs, and what the COL kernels are written for. `call`: the compute config's fidelity and
    fp32_dest_acc_en, whether there is a bias, whether the input is row-major. Not with the thread-tag test hook."""
    if not COL or tag_threads:
        return False
    terms = {
        "stair": plan.stair,
        "head_wave": bool(head),
        "one_image_groups": plan.group_rows == 7,
        "pitch16": plan.wp == 16,
        "three_tap_rows": geo.kh == 3,
        "unit_stride": (geo.sh, geo.sw, geo.dh, geo.dw) == (1, 1, 1, 1),
        "column_a_neo": plan.n_b == C,
        "seven_rows": plan.group_tile_rows == 7 and plan.img_out == 7 * TILE,
        "one_pass": plan.stair and plan.stair_len == 7 and plan.stair_passes == 1,
        "whole_groups": plan.m_pad_t == plan.g_m * 7,
        "whole_taps": geo.k_t == geo.taps * geo.c_in_t,
        # the COL weight reader: its shares are of 72 K tile-rows, a K tile-row's tiles of a DRAM bank one read
        "k72": geo.k_t == 72,
        "banked": plan.n_b % COL_DRAM_BANKS == 0 and geo.n_t % COL_DRAM_BANKS == 0,
        # the COL band reader: an image row a read from one shard, the image whole in the band's entries; the
        # cluster's bias rows one stick of the band (a NEO's channel tile a window tile of it)
        "row_reads": geo.in_shard_rows % geo.w == 0
        and geo.w * geo.stick_bytes <= PADGRID_READ_BYTES
        and (geo.h * geo.w) % geo.in_shard_rows == 0,
        "one_image_bands": all(plan.band_of(m)[0] == m * plan.hp * plan.wp for m in range(plan.g_m))
        and plan.g_m == geo.n,
        "bias_stick": plan.n_b <= geo.c_in_t,
        # what the COL kernels are written and tested for (conv2d_col_compute.cpp: one MVMULDI pass a product, i.e.
        # LoFi; 16-bit accumulators over the whole DEST register file; the bias as a stick of the band; the band
        # reader's rows of row-major sticks). Any other call of the shape class runs the plan's own regime.
        "lofi": call["fidelity"] == ttnn.MathFidelity.LoFi,
        "dest16": not call["fp32_dest_acc_en"],
        "bias": call["has_bias"],
        "row_major_input": call["row_major"],
    }
    return all(terms.values())


def padded_pitch(geo) -> int:
    """The padded row pitch wp: the least wp >= pl + W + pr with h_out * wp a multiple of 32 (a padded tile-row never
    crosses an image)."""
    need = geo.pl + geo.w + geo.pr
    step = TILE // __import__("math").gcd(geo.h_out, TILE)
    return -(-need // step) * step


def padgrid_reason(geo) -> str | None:
    """Why PADGRID cannot take the call (None: it can). The geometric predicate: stride 1 and dilation 1 (a tap's
    positions are consecutive padded sticks), a window larger than one position, whole channel tiles (the band's row
    pitch is the stick, a whole number of the unpacker's faces and tiles), a row-major input height-sharded in L1 whose
    sticks lie back to back (the band is staged from the shards), and output rows that are an image's padded rows (the
    output grid's images are h_out x wp)."""
    if (geo.sh, geo.sw, geo.dh, geo.dw) != (1, 1, 1, 1):
        return "PADGRID: stride and dilation 1 only"
    if geo.taps < 2:
        return "PADGRID: a 1x1 window has no band"
    if geo.c_in % TILE:
        return "PADGRID: input channels a multiple of 32"
    if geo.tiled or geo.source != "shard" or geo.host_upload:
        return "PADGRID: a row-major input height-sharded in L1"
    if geo.in_pitch != geo.stick_bytes:
        return "PADGRID: the sticks of a shard back to back"
    if geo.h_out != geo.h + geo.pt + geo.pb - geo.kh + 1:
        return "PADGRID: the output keeps the padded image's rows"
    return None


@dataclass(frozen=True)
class PadPlan(art.Plan):
    """A PADGRID plan: the op's Plan (its weight side, WMC, placement) over the padded grid's tile-rows."""

    wp: int = 0  # padded row pitch, sticks
    grid_cores: int = 0  # the grid's cores (PADGRID_OUT_SPREAD: the output's shards over them)
    # PADGRID_BY_IMAGE: the padded tile-rows an M group owns where the groups are whole images (its rounds_per_group
    # rounds hold them; the slots past them recompute the group's last tile-row); 0: whole rounds (rounds_per_group x
    # C x M_b tile-rows a group, the last group the call's rest)
    group_rows: int = 0
    # STAIR: the group's tiles dealt to the NEOs as runs of one staircase path (stair_tiles a NEO, in stair_passes
    # passes of stair_len tiles), instead of rounds of 2 C slots
    stair: bool = False

    # --- the padded grid ---
    @property
    def hp(self) -> int:
        return self.geo.h + self.geo.pt + self.geo.pb

    @property
    def img_out(self) -> int:  # padded output positions an image (whole tiles)
        return self.geo.h_out * self.wp

    @property
    def img_in(self) -> int:  # padded input sticks an image
        return self.hp * self.wp

    @property
    def m_pad_t(self) -> int:  # padded tile-rows of the call
        return self.geo.n * self.img_out // TILE

    @property
    def num_rounds(self) -> int:
        return -(-self.m_pad_t // (self.C * self.m_b))

    @property
    def group_tile_rows(self) -> int:
        """The padded tile-rows an M group owns: whole images (group_rows), else its rounds' slots."""
        return self.group_rows or self.rounds_per_group * self.C * self.m_b

    def group_span(self, m: int):
        """(first padded tile-row, padded tile-rows) of M group m."""
        first = m * self.group_tile_rows
        return first, max(0, min(self.group_tile_rows, self.m_pad_t - first))

    def group_rounds(self, m: int):
        """(first round, rounds) of M group m: the rounds that hold its tile-rows (the kernels take the group's first
        padded tile-row, group_span)."""
        return m * self.rounds_per_group, -(-self.group_span(m)[1] // (self.C * self.m_b))

    @property
    def unit_slots(self) -> int:
        """The padded tile-rows the call computes: every group's rounds, the recomputed slots included."""
        return sum(self.group_rounds(m)[1] for m in range(self.g_m)) * self.C * self.m_b

    # --- regime STAIR ---
    def stair_shape(self, rows: int):
        """(tiles a NEO, passes, tiles a pass) of a group of `rows` padded tile-rows under STAIR: the group's rows x
        N_b tiles in C equal runs (the last runs shorter), each in the fewest passes of at most DEST tiles."""
        per_neo = -(-rows * self.n_b // self.C)
        passes = -(-per_neo // art.dest_tiles(self.geo.fp32_dest_acc_en))
        return per_neo, passes, -(-per_neo // passes)

    @property
    def stair_tiles(self) -> int:  # the busiest NEO's tiles under STAIR (the largest group's)
        return self.stair_shape(self.group_tile_rows)[0]

    @property
    def stair_passes(self) -> int:
        return self.stair_shape(self.group_tile_rows)[1]

    @property
    def stair_len(self) -> int:  # tiles a pass (the kernels' compile-time L: DEST tiles at most)
        return self.stair_shape(self.group_tile_rows)[2]

    def stair_group_passes(self, m: int) -> int:
        """Passes of M group m's NEOs under STAIR (the same on every NEO of the cluster: a pass without a tile of the
        path recomputes one, never stored)."""
        rows = self.group_span(m)[1]
        per_neo = -(-rows * self.n_b // self.C)
        return -(-per_neo // self.stair_len) if rows else 0

    def stair_engine_weight(self) -> float:
        """The busiest NEO's products under STAIR in the op's tile weights: its passes of stair_len tiles (the last
        one the rest) over the whole K at stair_weight."""
        per, passes, length = self.stair_tiles, self.stair_passes, self.stair_len
        last = per - (passes - 1) * length
        return self.geo.k_t * ((passes - 1) * length * stair_weight(length) + last * stair_weight(last))

    def slot_engine_weight(self) -> float:
        """The busiest NEO's products under the slot dealing (rounds of 2 C slots of two tile-rows x N_b)."""
        return self.rounds_per_group * self.m_b * self.geo.k_t * self.n_b * snake_weight(self.n_sub)

    def stair_better(self) -> bool:
        """The rule of STAIR: the run of the staircase gives the plan's busiest NEO fewer tiles than its slots (where a
        group's tile-rows leave slots to spare: an image of 7 padded tile-rows in rounds of 8, 7 tiles a NEO against 8),
        with N_b of 2 channel tiles or more (one channel tile is the slots' own column). Each pass fits DEST by
        construction: with a 32-bit DEST (4 tiles) a run of 7 is two passes, 4 and 3, whose products are slower than
        the slots' (stair_rate) but whose first pass is written while the second is computed (compact_exposed). The
        plans are then ranked by PadPlan.limit with STAIR's terms."""
        return self.n_b >= 2 and self.stair_tiles < self.rounds_per_group * self.m_b * self.n_b

    @property
    def compact_exposed(self) -> float:
        """The share of a NEO's compaction writes left after its last product: STAIR's last pass (a pass's block is
        written while the next pass is computed); the slots' unit is one block after all its passes."""
        if not self.stair:
            return 1.0
        per, passes, length = self.stair_tiles, self.stair_passes, self.stair_len
        return (per - (passes - 1) * length) / per

    @property
    def neo_tiles(self) -> int:
        """The busiest NEO's output tiles (each over the whole K): STAIR's run, or the slots of its rounds."""
        return self.stair_tiles if self.stair else self.rounds_per_group * self.m_b * self.n_b

    @property
    def mb2(self) -> bool:  # the fused two-tile-row unit, always
        return True

    @property
    def reach(self) -> int:  # the last tap's offset from a tile-row's base, sticks
        return (self.geo.kh - 1) * self.wp + self.geo.kw - 1

    def padded_base(self, p: int) -> int:
        """The first padded input stick of padded tile-row p (tap (0, 0) of its row 0)."""
        n = p * TILE // self.img_out
        return p * TILE + n * (self.img_in - self.img_out)

    def band_of(self, m: int):
        """(first padded stick, sticks) of M group m's band: every stick its tile-rows' taps read."""
        first, rows = self.group_span(m)
        if rows == 0:
            return 0, 0
        lo = self.padded_base(first)
        hi = self.padded_base(first + rows - 1) + TILE + self.reach
        return lo, hi - lo

    def real_runs_of(self, m: int) -> list:
        """[(first input stick, sticks)] of M group m's band: the runs its reader reads (the rest are zero sticks)."""
        lo, count = self.band_of(m)
        g, runs = self.geo, []
        for row in range(lo // self.wp, -(-(lo + count) // self.wp)):
            n, prow = divmod(row, self.hp)
            if n >= g.n or not (g.pt <= prow < g.pt + g.h):
                continue
            first = row * self.wp + g.pl
            g0, g1 = max(first, lo), min(first + g.w, lo + count)
            if g0 < g1:
                runs.append((n * g.h * g.w + (prow - g.pt) * g.w + (g0 - first), g1 - g0))
        return runs

    def real_sticks_of(self, m: int) -> int:
        """Input sticks in M group m's band (the rest are zero sticks)."""
        return sum(count for _, count in self.real_runs_of(m))

    def band_sources(self, m: int) -> dict:
        """{(x, y) of an input shard's core: bytes} M group m's band reads from it (empty where the input's shard
        cores are not known)."""
        g, out = self.geo, {}
        if not g.in_shard_cores:
            return out
        for s, count in self.real_runs_of(m):
            end = s + count
            while s < end:
                k = s // g.in_shard_rows
                stop = min((k + 1) * g.in_shard_rows, end)
                at = g.in_shard_cores[min(k, len(g.in_shard_cores) - 1)]
                out[at] = out.get(at, 0) + (stop - s) * g.stick_bytes
                s = stop
        return out

    @property
    def band_sticks(self) -> int:
        return max((self.band_of(m)[1] for m in range(self.g_m)), default=0)

    @property
    def band_entries(self) -> int:  # cb_band entries (tiles' bytes), the plan's largest band
        return -(-self.band_sticks * self.geo.stick_bytes // self.geo.tile_bytes)

    @property
    def band_bytes(self) -> int:
        return self.band_entries * self.geo.tile_bytes

    @property
    def band_staged_bytes(self) -> int:
        return self.g_n * sum(self.band_of(m)[1] for m in range(self.g_m)) * self.geo.stick_bytes

    @property
    def window_depth_blocks(self) -> int:  # no window ring
        return 0

    @property
    def head_shares(self) -> int:
        """The head-first wave's shares (head_rows)."""
        return len(head_rows(self))

    @property
    def head_readers(self) -> int:
        """The injectors of a group that read their shares from DRAM at a time in the head-first wave."""
        return max(1, HEAD_READERS_PART // self.g_n)

    def head_wave(self, rects: int = 1) -> bool:
        """Whether the plan's wave is the head-first one (the weight reader's CONV2D_WMC_HEAD), for N groups placed as
        `rects` rectangles each (the placement's, known with the device): a plan with the wave whose groups are ONE
        rectangle and have a member whose hart is free at the head for the group's bias: one that injects no share
        (fewer shares than members), or a last injector whose turn on DRAM is not the first (more shares than read at a
        time). Every other plan keeps the op's wave (art.Plan's): a group of which every member reads its share at once
        would see its bias only behind a member's own share, and a group in two rectangles would send every share
        twice, one rectangle after the other."""
        return (
            self.wmc
            and rects == 1
            and self.head_shares <= HEAD_MAX_SHARES
            and (self.head_shares < self.g_m or self.head_shares > self.head_readers)
        )

    @property
    def out_block(self) -> int:  # a NEO's unit of cb_out_tiles: a unit's M_b x N_b tiles, or a STAIR pass's stair_len
        return self.stair_len if self.stair else self.m_b * self.n_b

    @property
    def out_entries(self) -> int:  # cb_out_tiles: PADGRID_OUT_DEPTH_UNITS units a NEO (STRIDED: NEO t's column)
        units = self.stair_passes if self.stair else self.rounds_per_group
        return min(PADGRID_OUT_DEPTH_UNITS, units) * self.C * self.out_block

    @property
    def out_in_place(self) -> bool:
        return False

    @property
    def out_shard_rows(self) -> int:
        """Output rows a shard (whole tiles): the real tile-rows dealt evenly to the grid's cores (PADGRID_OUT_SPREAD),
        else to the g_m clusters of N group 0."""
        holders = self.grid_cores if PADGRID_OUT_SPREAD and self.grid_cores else self.g_m
        return -(-self.geo.m_t // holders) * TILE

    @property
    def out_shards(self) -> int:
        return -(-self.geo.m_t * TILE // self.out_shard_rows)

    def ring_bytes(self) -> int:
        g = self.geo
        return self.band_bytes + g.tile_bytes * (
            self.weight_entries + (self.bias_entries if g.has_bias else 0) + self.out_entries
        )

    def footprint_bytes(self) -> int:
        g = self.geo
        return self.ring_bytes() + g.in_shard_bytes + self.out_shard_rows * g.n_t * TILE * g.elem_bytes

    def compact_landing(self) -> int:
        """The compaction's NoC writes landing at the busiest shard holder (every cluster's pieces whose output rows
        lie in the shard), or issued by the busiest cluster, whichever is more."""
        g = self.geo
        shard_rows = self.out_shard_rows
        land = {}
        issued = 0
        for m in range(self.g_m):
            first, rows = self.group_span(m)
            mine = 0
            for p in range(first, first + rows):
                n = p * TILE // self.img_out
                q0 = p * TILE - n * self.img_out
                r = 0
                while r < TILE:
                    row, j = divmod(q0 + r, self.wp)
                    if j >= g.w_out:
                        r += self.wp - j
                        continue
                    length = min(g.w_out - j, TILE - r)
                    o = n * g.h_out * g.w_out + row * g.w_out + j
                    while length:
                        piece = min(length, 16 - r % 16, 16 - o % 16)
                        land[o // shard_rows] = land.get(o // shard_rows, 0) + 2 * self.n_b * self.g_n
                        mine += 2 * self.n_b
                        r, o, length = r + piece, o + piece, length - piece
            issued = max(issued, mine)
        return max(max(land.values(), default=0), issued)

    def limit_terms(self) -> dict:
        """The op's terms as a PADGRID plan incurs them (relative tile weights): the snake's products on the padded
        tile-rows, no gather, the band's landing as the stage, the cluster's slice, the part's DRAM (the weight once
        under WMC), and LAND: everything the cluster's NoC interface lands (band, slice, bias, and at a shard holder
        the compacted output of the M group's N groups)."""
        g = self.geo
        engine = self.stair_engine_weight() if self.stair else self.slot_engine_weight()
        stage = self.band_sticks * g.stick_bytes / g.tile_bytes * art.W_DRAM_CLUSTER
        weight = g.k_t * self.n_b * art.W_DRAM_CLUSTER
        part = (1 if self.wmc else self.g_m) * g.k_t * g.n_t * art.W_DRAM_PART
        out_tiles = self.out_shard_rows // TILE * g.n_t
        land = (stage + weight + (self.n_b if g.has_bias else 0) + out_tiles) * art.W_COPY
        # the compaction's writes landing at the busiest shard holder (its M group's g_n clusters), after the products
        compact = self.compact_landing() * W_NOC_WRITE * self.compact_exposed
        return {
            "engine": engine,
            "gather": 0.0,
            "weight": weight,
            "stage": stage,
            "part": part,
            "land": land,
            "compact": compact,
        }

    def limit(self) -> float:
        """The band lands before the first product (its phase), the products follow the wave (engine, the slice's
        landing and the part's DRAM overlap), and the compaction's writes come after the last product; never under
        LAND. The phases are summed: ranked by the `max` of the terms alone, a slower plan can come before a faster
        one."""
        t = self.limit_terms()
        return max(t["stage"] + max(t["engine"], t["weight"], t["part"]) + t["compact"], t["land"])

    def unit_limit(self) -> float:
        return self.limit()

    def knobs(self) -> dict:
        base = super().knobs()
        base.update(
            {
                "padded_row_pitch": self.wp,
                "padded_tile_rows": self.m_pad_t,
                "band_sticks": self.band_sticks,
                "band_entries": self.band_entries,
                "PADGRID_READ_BYTES": PADGRID_READ_BYTES,
                "PADGRID_OUT_DEPTH_UNITS": PADGRID_OUT_DEPTH_UNITS,
                "writer_threads": PADGRID_WRITERS,
                "out_shard_rows": self.out_shard_rows,
                "WINDOW_DEPTH_BLOCKS": 0,
                "band_chunked": False,
                "window_block_entries": 0,
                "PADGRID_OWN_HOLDERS": PADGRID_OWN_HOLDERS,
                "work_units": 2,
                "group_tile_rows": self.group_tile_rows,
                "PADGRID_BY_IMAGE": PADGRID_BY_IMAGE,
                "PADGRID_PLACE_BANDS": PADGRID_PLACE_BANDS,
                "HEAD_SHARE_TILES": HEAD_SHARE_TILES,
                "HEAD_READERS_PART": HEAD_READERS_PART,
                # where the placement makes every N group one rectangle (known with the device)
                "head_wave": self.head_wave(),
                "head_shares": self.head_shares if self.head_wave() else 0,
                "head_readers": self.head_readers if self.head_wave() else 0,
                # the bias injector reads the bias's rows alone where the bias would hold share 0 back
                "head_bias_rows": bool(self.head_wave() and self.geo.has_bias and head_bias_rows(self)),
                "STAIR": STAIR,
                "stair": self.stair,
                "stair_len": self.stair_len if self.stair else 0,
                "stair_passes": self.stair_passes if self.stair else 0,
            }
        )
        return base


def op_land(plan) -> float:
    """LAND of the op's own plan (in the op's tile weights): its band, its gathered windows, its slice and bias, and at
    a shard holder the M group's output tiles of every N group."""
    g = plan.geo
    gather = plan.rounds_per_group * plan.C * plan.m_b * (g.window_tiles if g.taps_regime else g.k_t)
    band = plan.band_sticks * g.in_pitch / g.tile_bytes if not g.unband else 0
    out = 0 if plan.out_dram else plan.out_shard_rows // TILE * g.n_t
    return (band + gather + g.k_t * plan.n_b + (plan.n_b if g.has_bias else 0) + out) * art.W_COPY


def choose_padgrid_plan(
    geo,
    num_clusters: int,
    budget: int,
    grid_x: int,
    weight_mcast=art.WEIGHT_MCAST,
    threads=art.THREAD_PLAN,
    by_image=None,
    stair=None,
) -> PadPlan:
    """The best PADGRID plan of the call (rounds of C x 2 padded tile-rows on g_m M groups x g_n N groups), by
    (limit, clusters, -N_b), or NotImplementedError naming what failed. `by_image`: None, the rule's choice between
    M groups of whole rounds (split PADGRID) and of whole images (regime IMG, PADGRID_BY_IMAGE); False / True, only
    the plans of the one kind (the split pinned: SPLIT / SPLIT_IMAGES). `stair`: None, the rule's choice of regime
    STAIR on each plan (stair_better); False, the slots only; True, STAIR on every plan of two channel tiles or more
    (the split pinned: SPLIT_STAIR / SPLIT_IMAGES_STAIR)."""
    why = padgrid_reason(geo)
    if why:
        raise NotImplementedError(f"conv2d: {why}")
    wp, C = padded_pitch(geo), threads.compute
    best, refusals = None, []
    probe = PadPlan(geo, threads, 1, 1, 1, 2, False, weight_mcast, grid_x, wp=wp, grid_cores=num_clusters)
    r_m = probe.num_rounds
    for g_n in range(1, geo.n_t + 1):
        if geo.n_t % g_n or g_n > num_clusters:
            continue
        n_b = geo.n_t // g_n
        if geo.k_t * n_b * geo.tile_bytes > art.RING_CAP:
            refusals.append(f"g_n={g_n}: the weight slice {geo.k_t}x{n_b} tiles exceeds a ring")
            continue
        cuts = []  # (g_m, rounds_per_group, group_rows): whole rounds, then whole images (PADGRID_BY_IMAGE)
        for g in range(1, num_clusters // g_n + 1 if by_image is not True else 1):
            rpg = -(-r_m // g)
            if (-(-r_m // rpg), rpg, 0) not in cuts:
                cuts.append((-(-r_m // rpg), rpg, 0))
        img_t = probe.img_out // TILE  # padded tile-rows an image
        images = by_image if by_image is not None else PADGRID_BY_IMAGE
        for i in range(1, geo.n + 1 if images else 1):
            rows, g_m = i * img_t, -(-geo.n // i)
            # (a group of whole rounds that is whole images is the plan above)
            if rows % (C * 2) and g_m * g_n <= num_clusters:
                cuts.append((g_m, -(-rows // (C * 2)), rows))
        for g_m, rpg, rows in cuts:
            plan = PadPlan(
                geo,
                threads,
                g_m,
                g_n,
                rpg,
                2,
                False,
                weight_mcast,
                grid_x,
                wp=wp,
                grid_cores=num_clusters,
                group_rows=rows,
            )
            if not plan.wmc:
                # PADGRID only with the wave: without it every cluster reads its slice itself and the unit waits for
                # all of it, which is slower than the op's own plan.
                refusals.append(f"{plan.g_m}x{g_n}: PADGRID with the weight multicast only (WMC)")
                continue
            if plan.band_bytes > art.RING_CAP:
                refusals.append(f"{plan.g_m}x{g_n}: a band of {plan.band_sticks} sticks exceeds a ring")
                continue
            if plan.footprint_bytes() > budget:
                refusals.append(f"{plan.g_m}x{g_n}: {plan.footprint_bytes()} B > budget {budget} B")
                continue
            if stair is True:  # pinned: every plan of two channel tiles or more as STAIR, ranked with its terms
                if n_b < 2:
                    refusals.append(f"{plan.g_m}x{g_n}: STAIR on two channel tiles or more")
                    continue
                plan = replace(plan, stair=True)
            key = (plan.limit(), plan.clusters, -n_b)
            if best is None or key < best[0]:
                best = (key, plan)
    if best is None:
        if by_image is True and not refusals:
            refusals.append(
                "IMG: no cut of whole images that is not one of whole rounds (an image is a whole number "
                "of rounds, or the groups outnumber the clusters)"
            )
        raise NotImplementedError(f"conv2d: no PADGRID plan fits: {'; '.join(refusals[:4])}")
    # Regime STAIR is layered on the plan the rule chose (by the slots' terms): where it gives the busiest NEO fewer
    # tiles (stair_better), the plan's clusters deal their tiles as runs of the staircase. It changes neither which
    # plan PADGRID takes nor whether it takes one (padgrid_choice compares the slots' form).
    if stair is None and STAIR and best[1].stair_better():
        return replace(best[1], stair=True)
    return best[1]


def padgrid_choice(geo, theirs, num_clusters: int, budget: int, grid_x: int):
    """The rule: a PADGRID plan, or None for the op's own plan `theirs` (None where the op has no plan). PADGRID where
    its predicate holds, a plan with the wave fits, and that plan's limit beats max(the op's unit_limit, op_land(the
    op's plan)) by PADGRID_FIXED_TILES."""
    if not PADGRID or padgrid_reason(geo):
        return None
    try:
        plan = choose_padgrid_plan(geo, num_clusters, budget, grid_x)
    except NotImplementedError:
        return None
    if theirs is None:
        return plan
    slots = replace(plan, stair=False)  # (the rule's decision is the slots' form's: STAIR only makes PADGRID faster)
    return plan if slots.limit() + PADGRID_FIXED_TILES < max(theirs.unit_limit(), op_land(theirs)) else None


# --- the names of the splits a PADGRID plan runs ----------------------------------------------------------------------

SPLIT = "WS2D+PADGRID+WMC+FUSED2"
# Regime IMG layered on PADGRID: the M groups are whole images (PadPlan.group_rows).
SPLIT_IMAGES = "WS2D+PADGRID+IMG+WMC+FUSED2"


# Regime STAIR layered on PADGRID (and on IMG): a cluster's tiles dealt as runs of a staircase.
SPLIT_STAIR = "WS2D+PADGRID+STAIR+WMC+FUSED2"
SPLIT_IMAGES_STAIR = "WS2D+PADGRID+IMG+STAIR+WMC+FUSED2"


def split_name(plan: PadPlan) -> str:
    """The split a PADGRID plan runs: IMG layered on it where its M groups are whole images, STAIR where its tiles are
    dealt as runs of the staircase."""
    if plan.stair:
        return SPLIT_IMAGES_STAIR if plan.group_rows else SPLIT_STAIR
    return SPLIT_IMAGES if plan.group_rows else SPLIT


# --- the program ---------------------------------------------------------------------------------------------------


def group_out_rows(plan: PadPlan, m: int) -> tuple:
    """[first, last + 1) of the output rows M group m computes (the real positions of its padded tile-rows)."""
    g = plan.geo
    first, rows = plan.group_span(m)
    lo, hi = None, None
    for p in range(first, first + rows):
        n = p * TILE // plan.img_out
        for r in range(TILE):
            row, j = divmod(p * TILE - n * plan.img_out + r, plan.wp)
            if j < g.w_out:
                o = n * g.h_out * g.w_out + row * g.w_out + j
                lo = o if lo is None else min(lo, o)
                hi = o + 1 if hi is None else max(hi, o + 1)
    return (lo or 0, hi or 0)


def band_turn_of(plan: PadPlan, m: int, n: int) -> int:
    """The image row of M group m's band (an index into its runs, real_runs_of) at which cluster (m, n)'s band reader
    starts its walk, which wraps: N group n starts n / g_n of the way through, so the g_n readers of one band are on
    different rows, and on a band of whole images on different input shards, at any time (a core that serves several
    readers at once shares its sending among them)."""
    return n * len(plan.real_runs_of(m)) // plan.g_n


def band_route(src, dst) -> list:
    """The directed NoC links the bytes of a read travel from core `src` to its reader `dst` ((x, y) logical): along
    the row of the core that holds them to the reader's column, then along that column. Two readers slow each other
    where their routes share a link under this rule and nowhere else."""
    (sx, sy), (dx, dy) = src, dst
    step = 1 if dx > sx else -1
    links = [(0, sy, x, step) for x in range(sx, dx, step)]
    step = 1 if dy > sy else -1
    return links + [(1, dx, y, step) for y in range(sy, dy, step)]


def band_link_loads(plan: PadPlan, placed) -> dict:
    """{link: bytes} of the bands' staging with cluster (m, n) at placed[n * g_m + m] ((x, y) logical)."""
    load = {}
    for m in range(plan.g_m):
        for src, size in plan.band_sources(m).items():
            for n in range(plan.g_n):
                for link in band_route(src, placed[n * plan.g_m + m]):
                    load[link] = load.get(link, 0) + size
    return load


@functools.lru_cache(maxsize=64)
def band_placement(plan: PadPlan, slots: tuple) -> tuple:
    """PADGRID_PLACE_BANDS: the slot of each cluster, cluster (m, n) at index n * g_m + m of the result, an index
    into `slots` (the plan's clusters as the op places them, N group n's at [n * g_m, (n + 1) * g_m): art.plan_cores).
    Every N group keeps its own slots; its M groups are dealt to them by the least (heaviest link's bytes, sum of
    squared link bytes) of the bands' staging (band_link_loads) over swaps of two M groups of one N group, first
    improvement, from the op's order, until no swap improves: a function of the plan and of the input's shards
    alone, and the op's own placement where no swap helps (or the input's shard cores are unknown)."""
    g_m, g_n = plan.g_m, plan.g_n
    sources = [plan.band_sources(m) for m in range(g_m)]
    order = list(range(g_m * g_n))
    if not any(sources):
        return tuple(order)
    routes = {}  # (m, slot index): {link: bytes}

    def route(m, index):
        if (m, index) not in routes:
            links = {}
            for src, size in sources[m].items():
                for link in band_route(src, slots[index]):
                    links[link] = links.get(link, 0) + size
            routes[m, index] = links
        return routes[m, index]

    load = {}

    def move(m, index, sign):
        for link, size in route(m, index).items():
            load[link] = load.get(link, 0) + sign * size

    for n in range(g_n):
        for m in range(g_m):
            move(m, order[n * g_m + m], 1)
    cost = lambda: (max(load.values(), default=0), sum(v * v for v in load.values()))
    best, improved = cost(), True
    while improved:
        improved = False
        for n in range(g_n):
            for a in range(g_m):
                for b in range(a + 1, g_m):
                    i, j = n * g_m + a, n * g_m + b
                    move(a, order[i], -1), move(b, order[j], -1)
                    order[i], order[j] = order[j], order[i]
                    move(a, order[i], 1), move(b, order[j], 1)
                    now = cost()
                    if now < best:
                        best, improved = now, True
                    else:
                        move(a, order[i], -1), move(b, order[j], -1)
                        order[i], order[j] = order[j], order[i]
                        move(a, order[i], 1), move(b, order[j], 1)
    return tuple(order)


def padgrid_slots(plan: PadPlan, grid_size) -> list:
    """The plan's slots, N group n's at [n * g_m, (n + 1) * g_m): where the wave's members sit and the program's work
    units are cut. The op's placement of its clusters (art.plan_cores: each N group on grid rows of its own), or, where
    the N groups fill column blocks of the grid exactly (grid_x / g_n columns by g_m / that rows), those blocks: the
    wave then feeds the squarer rectangle, of less reach (a group of 16 as 4 x 4 is 6 hops from a corner, as 8 x 2 it
    is 8)."""
    width = grid_size.x // plan.g_n
    blocks = width and plan.g_m % width == 0 and plan.g_m // width <= grid_size.y
    if blocks and art.compact_placement(plan, grid_size):
        return [ttnn.CoreCoord(n * width + m % width, m // width) for n in range(plan.g_n) for m in range(plan.g_m)]
    return art.plan_cores(plan, grid_size)


def padgrid_cores(plan: PadPlan, grid_size) -> list:
    """The logical cores of the plan's clusters, cluster (m, n) at index n * g_m + m: its N group's slots, dealt to
    the M groups by band_placement (PADGRID_PLACE_BANDS)."""
    slots = padgrid_slots(plan, grid_size)
    if not PADGRID_PLACE_BANDS:
        return slots
    # Only where the output's shards follow the clusters (PADGRID_OWN_HOLDERS finds every shard a cluster of an M group
    # that computes its rows): with the shards on the grid's cores in row-major order, a cluster moved for its band
    # moves away from the shards it stores into (the note of PADGRID_PLACE_BANDS).
    if not (PADGRID_OUT_SPREAD and PADGRID_OWN_HOLDERS and holders_of(plan, slots)):
        return slots
    order = band_placement(plan, tuple((c.x, c.y) for c in slots))
    return [slots[i] for i in order]


def own_holders(plan: PadPlan, grid_size):
    """PADGRID_OWN_HOLDERS: the logical core of each output shard, shard h on a free cluster of the M group that
    computes most of its rows (N group 0's first), else of the next M group by rows; None where a shard finds no free
    cluster of an M group that computes any of its rows (the caller keeps the row-major placement)."""
    return holders_of(plan, padgrid_cores(plan, grid_size))


def holders_of(plan: PadPlan, cores):
    """own_holders for the plan's clusters at `cores` (cluster (m, n) at n * g_m + m; cores with .x and .y)."""
    rows = [group_out_rows(plan, m) for m in range(plan.g_m)]
    used, out = set(), []
    for h in range(plan.out_shards):
        lo, hi = h * plan.out_shard_rows, (h + 1) * plan.out_shard_rows
        overlap = [max(0, min(hi, rows[m][1]) - max(lo, rows[m][0])) for m in range(plan.g_m)]
        free = [
            cores[n * plan.g_m + m]
            for m in sorted(range(plan.g_m), key=lambda m: -overlap[m])
            if overlap[m]
            for n in range(plan.g_n)
            if (cores[n * plan.g_m + m].x, cores[n * plan.g_m + m].y) not in used
        ]
        if not free:
            return None
        used.add((free[0].x, free[0].y))
        out.append(free[0])
    return out


@dataclass(frozen=True)
class HeadWavePlan(PadPlan):
    """A PADGRID plan as the head-first wave reads it (art.wmc_runtime_args): its own shares and readers. The plan
    rule, its limits and the knobs read the PadPlan itself."""

    @property
    def wmc_shares(self) -> int:
        return self.head_shares

    @property
    def wmc_dram_readers(self) -> int:
        return self.head_readers

    @property
    def wmc_pipe(self) -> bool:
        return True

    @property
    def wmc_bias_inject(self) -> bool:
        return self.geo.has_bias


HEAD_WAVE_ARGS = ["wmc_head", "wmc_rc0", "wmc_rc1", "wmc_rc2"]

# The bias of a head-first wave read by its ROWS (the weight reader's CONV2D_WMC_BIAS_ROWS). Of a prepared bias tile
# only row 0 is real and the NEOs' preload uses that row alone, so the group's bias injector can read, of each tile, the
# bytes from its start through row 0 of its second face (544 B of 2,048) on the stateful read path, which is quicker
# than a whole page (HEAD_BIAS_ISSUE). Injector 0 sends share 0 once the bias has landed at itself, so the quicker read
# shows where the bias holds share 0 back: where the bias read whole (a page per HEAD_BIAS_ISSUE from DRAM, then one
# multicast: HEAD_BIAS_FIXED and HEAD_BIAS_STREAM a tile) is delivered after share 0 has been read (a page per
# HEAD_BIAS_ISSUE). Elsewhere the bias holds nothing back and the plan keeps the read of whole pages.
HEAD_BIAS_ISSUE, HEAD_BIAS_STREAM, HEAD_BIAS_FIXED = 49, 25, 400  # (conv2d_neon's NEON_HEAD_* weights: the same wave)


def head_bias_rows(plan, rows=None, unit=None) -> bool:
    """Whether the head-first wave's bias injector reads the bias's rows alone (HEAD_BIAS_ISSUE's note): the group's
    bias (N_b tiles), read whole, would be delivered after share 0 has been read (`rows` and `unit` as
    head_wave_args: the shares in rows, a row's slots)."""
    first = (rows or head_rows(plan))[0] * (unit or plan.n_b)
    return plan.n_b * (HEAD_BIAS_ISSUE + HEAD_BIAS_STREAM) + HEAD_BIAS_FIXED > first * HEAD_BIAS_ISSUE


def head_wave_args(plan, values: dict, has_bias: bool, rows=None, unit=None) -> dict:
    """The head-first wave's packed words a member (the weight reader's CONV2D_WMC_HEAD section), from the
    wave's per-core values (art.wmc_runtime_args): wmc_head, its share's tiles [begin, end) (bits 0-9, 10-19; the
    injectors' shares are whole K tile-rows, share i = head_rows(plan)[i] of them), bit 20 its turn on DRAM
    is the first, bit 21 the group's bias injector, bits 22-26 its rank, bit 27 the last injector; wmc_rc<r>,
    rectangle r (sx, sy, ex, ey: six bits each) and its destinations (24-29)."""
    out = {name: {} for name in HEAD_WAVE_ARGS}
    # (`rows`: the shares in K tile-rows of a plan with a rule of its own for them, regime PLANES; else head_rows)
    # (`unit`: the slots of a row where it is not a K tile-row of N_b tiles, regime NEON: one K tile of a pass group)
    n_b, rows = unit or plan.n_b, rows or head_rows(plan)
    for core, begin in values["wmc_share_begin"].items():
        inj = begin < values["wmc_share_end"][core]
        rank, count = values["wmc_rank"][core], values["wmc_num_inj"][core]
        assert count == len(rows), (count, rows)
        begin, end = (sum(rows[:rank]) * n_b, sum(rows[: rank + 1]) * n_b) if inj else (0, 0)
        rects = values["wmc_num_rects"][core]
        assert end < 1024 and count <= 32 and rects <= art.WMC_MAX_RECTS, (end, count, rects)
        out["wmc_head"][core] = (
            begin
            | end << 10
            | int(inj and rank < values["wmc_dram_readers"][core]) << 20
            | int(has_bias and values["wmc_bias_inj"][core]) << 21
            | (rank if inj else 0) << 22
            | int(inj and rank == count - 1) << 27
        )
        for r in range(art.WMC_MAX_RECTS):
            sx, sy, ex, ey, dests = (values[f"wmc_r{r}_{f}"][core] for f in ("sx", "sy", "ex", "ey", "dests"))
            assert max(sx, sy, ex, ey, dests) < 64, (sx, sy, ex, ey, dests)
            out[f"wmc_rc{r}"][core] = sx | sy << 6 | ex << 12 | ey << 18 | dests << 24
    return out


@functools.lru_cache(maxsize=64)
def row_pieces(plan: PadPlan) -> int:
    """The most pieces of the compaction a padded tile-row of the plan has (padgrid_writer.cpp's runs of a face's real
    rows, cut at the faces): the writer's piece table has that many entries a tile-row."""
    g = plan.geo
    most = 1
    for p in range(plan.m_pad_t):
        n = p * TILE // plan.img_out
        q0 = p * TILE - n * plan.img_out
        r, count = 0, 0
        while r < TILE:
            row, j = divmod(q0 + r, plan.wp)
            if j >= g.w_out:
                r += plan.wp - j
                continue
            length = min(g.w_out - j, TILE - r)
            o = n * g.h_out * g.w_out + row * g.w_out + j
            while length:
                piece = min(length, 16 - r % 16, 16 - o % 16)
                count += 1
                r, o, length = r + piece, o + piece, length - piece
        most = max(most, count)
    return most


def padgrid_output_memory_config(plan: PadPlan, grid_size):
    held = own_holders(plan, grid_size) if PADGRID_OUT_SPREAD and PADGRID_OWN_HOLDERS else None
    if held is not None:
        shard = ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in held]),
            [plan.out_shard_rows, plan.geo.n_t * TILE],
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
    if PADGRID_OUT_SPREAD:
        shard_set = ttnn.num_cores_to_corerangeset(plan.out_shards, grid_size, True)
    else:
        _, _, shard_set = art.cluster_cores(plan, grid_size)
    cores = ttnn.corerange_to_cores(shard_set, None, True)[: plan.out_shards]
    shard = ttnn.ShardSpec(
        art.cores_to_set(cores), [plan.out_shard_rows, plan.geo.n_t * TILE], ttnn.ShardOrientation.ROW_MAJOR
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)


def create_padgrid_artifacts(
    input_tensor, weight, bias, output, compute_config, plan: PadPlan, *, activation=None, tag_threads=False
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of one PADGRID call. `tag_threads` is a test hook (as the op's):
    NEO t adds every product t + 1 times, so a test reads which NEO computed which padded tile-row."""
    geo, threads = plan.geo, plan.threads
    C, W = threads.compute, PADGRID_WRITERS
    has_bias = bias is not None
    if int(weight.shape[2]) != geo.k_t * TILE:
        raise ValueError(
            f"conv2d: the prepared weight has {int(weight.shape[2])} rows, the plan's window {geo.k_t * TILE}"
        )
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    # The slots (the op's placement: the wave's members and the work units, in the slots' order) and the clusters,
    # cluster (m, n) at cores[n * g_m + m] (PADGRID_PLACE_BANDS: the M groups dealt to their N group's slots).
    slots = padgrid_slots(plan, grid)
    cores = padgrid_cores(plan, grid)
    core_set = art.cores_to_set(sorted(slots, key=lambda c: (c.y, c.x)))

    def ring(name, entries, dtype):
        return E.DataflowBufferSpec(
            unique_id=name, entry_size=ttnn.tile_size(dtype), num_entries=entries, data_format_metadata=dtype
        )

    # The clusters in two work units (PADGRID_WEIGHT_READER: the writer on fewer nodes than the readers), each with its
    # own compute kernel, writer and output ring (a ring's endpoints on one set of nodes; one output ring for both units
    # would bind the two writers to it as one kernel group on every cluster). A plan with the wave has two clusters at
    # least.
    units = {"a": slots[: len(slots) // 2], "b": slots[len(slots) // 2 :]}
    assert all(units.values()), "PADGRID: two work units of clusters (a plan with the wave)"
    dfbs = [
        ring("cb_band", plan.band_entries, input_tensor.dtype),
        ring("cb_weight", plan.weight_entries, weight.dtype),
    ]
    if has_bias:
        dfbs.append(ring("cb_bias", plan.bias_entries, bias.dtype))
    dfbs += [ring(f"cb_out_{u}", plan.out_entries, output.dtype) for u in units]
    # The head-first wave (PadPlan.head_wave): its shares, its readers and a bias injector for every group.
    rects = max(art.wmc_runtime_args(plan, device, slots, grid.x, {})["wmc_num_rects"].values()) if plan.wmc else 1
    head = plan.head_wave(rects)
    wave_plan = HeadWavePlan(**{f.name: getattr(plan, f.name) for f in fields(plan)}) if head else plan
    wmc_bias = wave_plan.wmc_bias_inject
    semaphores = []
    wave_semaphores = WMC_HEAD_SEMAPHORES if head else art.WMC_SEMAPHORES  # the streamed wave's landing words
    if plan.wmc:
        semaphores += [
            E.SemaphoreSpec(unique_id=s, target_nodes=core_set)
            for s in wave_semaphores + (art.WMC_BIAS_SEMAPHORES if wmc_bias else [])
        ]
    named = (
        [("input", input_tensor), ("weight", weight)] + ([("bias", bias)] if has_bias else []) + [("output", output)]
    )
    tensor_parameters = [E.TensorParameter(unique_id=n, spec=t.spec) for n, t in named]
    tensor_indices = {n: i for i, (n, _) in enumerate(named)}
    defines = {"CONV2D_HAS_BIAS": "1"} if has_bias else {}
    channel_ct = {"n_tiles": geo.n_t, "n_block_tiles": plan.n_b, "n_subblock_tiles": plan.n_sub}
    # STAIR: the compute kernel and the writer walk the group's staircase in passes of stair_len tiles
    stair_defs = {"CONV2D_PADGRID_STAIR": "1"} if plan.stair else {}
    # Regime COL (col_regime): its own band reader, weight reader and compute kernel, the writer's path column-major.
    # Only where its weight wave can run (an N group a rectangle of two clusters or more).
    col = col_regime(
        plan,
        geo,
        C,
        head,
        tag_threads,
        {
            "fidelity": compute_config.math_fidelity,
            "fp32_dest_acc_en": bool(compute_config.fp32_dest_acc_en),
            "has_bias": has_bias,
            "row_major": input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT,
        },
    )
    col_words, col_me = (col_wave_args(plan, device, cores) or (None, None)) if col else (None, None)
    col = col and col_words is not None
    col_defs = {"CONV2D_PADGRID_COL": "1"} if col else {}
    tile_bytes_in = ttnn.tile_size(input_tensor.dtype)  # a band entry
    col_bias_entries = -(-TILE * geo.stick_bytes // tile_bytes_in) if col and has_bias else 0
    if col:
        # the band ring: the band, then the bias's stick and the 31 a window tile spans behind it (no bias ring); the
        # weight ring: an entry behind the slice for the wave's landing flags, a word a group
        dfbs = [
            ring("cb_band", plan.band_entries + col_bias_entries, input_tensor.dtype),
            ring("cb_weight", plan.weight_entries + 1, weight.dtype),
        ]
        dfbs += [ring(f"cb_out_{u}", plan.out_entries, output.dtype) for u in units]
        # The pack stores a NEO's image column in the output's layout and the writers send whole tiles
        # (conv2d_col_compute.cpp, col::pack_compact): written for 14 x 14 outputs.
        if geo.h_out == 14 and geo.w_out == 14 and plan.out_entries >= 28:
            col_defs["CONV2D_COL_COMPACT"] = "1"
    stair_ct = {"stair_len": plan.stair_len} if plan.stair else {}
    grid_ct = {"row_pitch": plan.wp, "img_out": plan.img_out, "m_pad_tiles": plan.m_pad_t}
    # The kernels take an M group as its first padded tile-row (row_start) and its tile-rows (group_tile_rows): whole
    # rounds, or whole images in rounds with slots to spare (regime IMG). One path for both.
    image_ct = {"group_tile_rows": plan.group_tile_rows}

    band_hw = E.create_reader_datamovement_config()
    band_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(disable_dfb_implicit_sync_for=["cb_band"])
    band_reader = E.KernelSpec(
        unique_id="band_reader",
        source=str(KERNEL_DIR / "conv2d_padgrid_band_reader.cpp"),
        hw_config=band_hw,
        num_threads=1,
        dfb_bindings=[E.producer_of("cb_band", "cb_band")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="input")],
        compile_time_args={
            "batch": geo.n,
            "in_h": geo.h,
            "in_w": geo.w,
            "pad_top": geo.pt,
            "pad_left": geo.pl,
            "row_pitch": plan.wp,
            "padded_rows": plan.hp,
            "stick_bytes": geo.stick_bytes,
            "page_pitch": int(input_tensor.buffer_aligned_page_size()),
            "in_shard_rows": geo.in_shard_rows,
            "read_bytes": PADGRID_READ_BYTES,
            "band_entries": plan.band_entries,
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["band_lo", "band_count", "band_turn"]),
    )
    if col:  # COL's band reader: the cluster's image by its rows, and the bias's stick behind the band
        band_reader = E.KernelSpec(
            unique_id="band_reader",
            source=str(KERNEL_DIR / "conv2d_col_band_reader.cpp"),
            hw_config=band_hw,
            num_threads=1,
            compiler_options=E.KernelSpec.CompilerOptions(defines=defines),
            dfb_bindings=[E.producer_of("cb_band", "cb_band")],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="input")]
            + ([E.TensorBinding(tensor_parameter_name="bias", accessor_name="bias")] if has_bias else []),
            semaphore_bindings=[
                E.KernelSpec.SemaphoreBinding(semaphore_spec_name=COL_BAND_SEMAPHORE, accessor_name=COL_BAND_SEMAPHORE)
            ],
            compile_time_args={
                "col_b_id": 0,  # the band flag's id: its place in the program's semaphores
                "in_h": geo.h,
                "in_w": geo.w,
                "pad_top": geo.pt,
                "pad_left": geo.pl,
                "row_pitch": plan.wp,
                "stick_bytes": geo.stick_bytes,
                "page_pitch": int(input_tensor.buffer_aligned_page_size()),
                "in_shard_rows": geo.in_shard_rows,
                "band_entries": plan.band_entries,
                "entry_bytes": tile_bytes_in,
                **(
                    {
                        "bias_entries": col_bias_entries,
                        "n_block_tiles": plan.n_b,
                        "dram_banks": COL_DRAM_BANKS,
                        "tile_bytes": ttnn.tile_size(bias.dtype),
                    }
                    if has_bias
                    else {}
                ),
            },
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["band_arg"]),
        )

    # The weight reader: the op's kernel and its arguments, as the op builds them (conv2d_program_artifacts).
    weight_bindings = [E.producer_of("cb_weight", "cb_weight")]
    weight_tensors = [E.TensorBinding(tensor_parameter_name="weight", accessor_name="weight")]
    if has_bias:
        weight_bindings.append(E.producer_of("cb_bias", "cb_bias"))
        weight_tensors.append(E.TensorBinding(tensor_parameter_name="bias", accessor_name="bias"))
    weight_hw = E.create_reader_datamovement_config()
    wmc_values = art.wmc_runtime_args(wave_plan, device, slots, grid.x, {}) if plan.wmc else {}
    wmc_self = any(wmc_values.get("wmc_self", {}).values())
    assert not wmc_self, "PADGRID: no member pulls its slice (the slice in one ring)"
    head_values = head_wave_args(plan, wmc_values, has_bias) if head else {}
    wmc_values.pop("wmc_self", None)
    for name in art.WMC_PULL_ARGS:
        wmc_values.pop(name, None)
    wmc_dchain = any(wmc_values.get("wmc_dnext", {}).values())
    if wmc_dchain:
        semaphores += [E.SemaphoreSpec(unique_id=s, target_nodes=core_set) for s in art.WMC_DCHAIN_SEMAPHORES]
    else:
        for name in art.WMC_DCHAIN_ARGS:
            wmc_values.pop(name, None)
    if not wmc_bias:
        for name in art.WMC_BIAS_ARGS:
            wmc_values.pop(name, None)
    if head:  # the wave's arguments are its packed words (and the turn on DRAM, where the group's reads are chained)
        wmc_values = {**head_values, **({"wmc_dnext": wmc_values["wmc_dnext"]} if wmc_dchain else {})}
    if plan.wmc:
        weight_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
            disable_dfb_implicit_sync_for=["cb_weight"] + (["cb_bias"] if has_bias else [])
        )
    weight_reader = E.KernelSpec(
        unique_id=PADGRID_WEIGHT_READER,
        hw_config=weight_hw,
        source=str(KERNEL_DIR / "conv2d_weight_reader.cpp"),
        num_threads=1,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={
                **defines,
                **({"CONV2D_WMC": "1"} if plan.wmc else {}),
                **({"CONV2D_WMC_DCHAIN": "1"} if wmc_dchain else {}),
                **({"CONV2D_WMC_BIAS": "1"} if wmc_bias else {}),
                **({"CONV2D_WMC_BIAS_ROWS": "1"} if head and has_bias and head_bias_rows(plan) else {}),
                **({"CONV2D_WMC_HEAD": "1"} if head else {"CONV2D_WMC_PIPE": "1"} if plan.wmc_pipe else {}),
            }
        ),
        dfb_bindings=weight_bindings,
        tensor_bindings=weight_tensors,
        compile_time_args={**channel_ct, "k_lo_tiles": geo.k_t, "kw_lo_tiles": geo.k_t, "k_tiles": geo.k_t},
        semaphore_bindings=[
            E.KernelSpec.SemaphoreBinding(semaphore_spec_name=s, accessor_name=s)
            for s in wave_semaphores
            + (art.WMC_DCHAIN_SEMAPHORES if wmc_dchain else [])
            + (art.WMC_BIAS_SEMAPHORES if wmc_bias else [])
        ]
        if plan.wmc
        else [],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["col_start"]
            + (
                HEAD_WAVE_ARGS + (["wmc_dnext"] if wmc_dchain else [])
                if head
                else (art.WMC_RUNTIME_ARGS if plan.wmc else [])
                + (art.WMC_DCHAIN_ARGS if wmc_dchain else [])
                + (art.WMC_BIAS_ARGS if wmc_bias else [])
            )
        ),
    )

    if col:  # COL's weight reader: every cluster of an N group injects part of the slice, in the order of use
        semaphores = [E.SemaphoreSpec(unique_id=COL_BAND_SEMAPHORE, target_nodes=core_set)]
        weight_hw = E.create_reader_datamovement_config()
        weight_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
            disable_dfb_implicit_sync_for=["cb_weight"]
        )
        weight_reader = E.KernelSpec(
            unique_id=PADGRID_WEIGHT_READER,
            hw_config=weight_hw,
            source=str(KERNEL_DIR / "conv2d_col_weight_reader.cpp"),
            num_threads=1,
            dfb_bindings=[E.producer_of("cb_weight", "cb_weight")],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="weight", accessor_name="weight")],
            compile_time_args={
                **channel_ct,
                "k_tiles": geo.k_t,
                "kperm_kw": geo.kw,
                "kperm_c": geo.c_in_t,
                "dram_banks": COL_DRAM_BANKS,
                "tile_bytes": ttnn.tile_size(weight.dtype),
                "injectors": plan.g_m,
                "head_groups": COL_HEAD_GROUPS,
                "pace_first": COL_PACE_FIRST,
                "pace": COL_PACE,
            },
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["col_root", "col_me"]),
        )

    def unit_compute(u):  # work unit u's compute kernel: its output ring cb_out_<u> (the kernels' name cb_out_tiles)
        # cb_out_<u> STRIDED: NEO t's column of the ring, a tile pushed as it is packed (CONV2D_PADGRID_TILE_PUSH)
        compute_bindings = [
            E.all_consumer_of("cb_band", "cb_band"),
            E.all_consumer_of("cb_weight", "cb_weight"),
            E.producer_of(f"cb_out_{u}", "cb_out_tiles"),
        ]
        if has_bias and not col:
            compute_bindings.append(E.all_consumer_of("cb_bias", "cb_bias"))
        return E.KernelSpec(
            unique_id=f"compute_{u}",
            source=str(KERNEL_DIR / ("conv2d_col_compute.cpp" if col else "conv2d_padgrid_compute.cpp")),
            hw_config=E.ComputeHardwareConfig(
                fpu_math_fidelity=compute_config.math_fidelity,
                sfpu_precision_mode=E.Precision.Approximate if compute_config.math_approx_mode else E.Precision.Precise,
                enable_32_bit_dest=bool(compute_config.fp32_dest_acc_en),
                double_buffer_dest=True,
            ),
            num_threads=C,
            # the head-first wave's plans wait for the slice K tile-row by K tile-row (CONV2D_PADGRID_ROWWAIT)
            compiler_options=E.KernelSpec.CompilerOptions(
                defines={
                    **defines,
                    "CONV2D_PADGRID_TILE_PUSH": "1",
                    **({"CONV2D_PADGRID_ROWWAIT": "1"} if head else {}),
                    **stair_defs,
                    **col_defs,
                }
            ),
            dfb_bindings=compute_bindings,
            compile_time_args={
                **channel_ct,
                **grid_ct,
                **image_ct,
                "compute_threads": C,
                "unit_tile_rows": plan.m_b,
                "k_tiles": geo.k_t,
                "in_c_tiles": geo.c_in_t,
                "kernel_w": geo.kw,
                "taps": geo.taps,
                "img_skip": plan.img_in - plan.img_out,
                "band_entries": plan.band_entries,
                "activation": art.ACTIVATIONS[activation],
                "tag_threads": int(bool(tag_threads)),
                **stair_ct,
                **({"bias_entries": col_bias_entries, "col_b_id": 0, "dram_banks": COL_DRAM_BANKS} if col else {}),
            },
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
                runtime_arg_names=["num_rounds", "row_start", "band_lo"] + ([] if head else ["wmc_shares"])
            ),
        )

    def unit_writer(u):  # work unit u's writer: the consumer of cb_out_<u>
        writer_hw = E.create_writer_datamovement_config()
        writer_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
            disable_dfb_implicit_sync_for=[f"cb_out_{u}"]
        )
        return E.KernelSpec(
            unique_id=f"writer_{u}",
            source=str(KERNEL_DIR / "conv2d_padgrid_writer.cpp"),
            hw_config=writer_hw,
            num_threads=W,
            compiler_options=E.KernelSpec.CompilerOptions(defines={**stair_defs, **col_defs}),
            dfb_bindings=[E.consumer_of(f"cb_out_{u}", "cb_out_tiles")],  # writer thread t: NEO t's column
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
            compile_time_args={
                **channel_ct,
                **grid_ct,
                **image_ct,
                "compute_threads": C,
                "writer_threads": W,
                "unit_tile_rows": plan.m_b,
                "out_h": geo.h_out,
                "out_w": geo.w_out,
                "shard_pages": plan.out_shard_rows // TILE * geo.n_t,
                "tile_bytes": ttnn.tile_size(output.dtype),
                "row_pieces": row_pieces(plan),
                **stair_ct,
            },
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
                runtime_arg_names=["num_rounds", "row_start", "col_start"]
            ),
        )

    kernels = [band_reader, weight_reader] + [k for u in units for k in (unit_compute(u), unit_writer(u))]
    spec = E.ProgramSpec(
        name="conv2d_padgrid",
        kernels=kernels,
        dataflow_buffers=dfbs,
        scratchpads=[],
        semaphores=semaphores,
        tensor_parameters=tensor_parameters,
        work_units=[
            E.WorkUnitSpec(
                name=f"unit_{u}",
                kernels=["band_reader", PADGRID_WEIGHT_READER, f"compute_{u}", f"writer_{u}"],
                target_nodes=art.cores_to_set(nodes),
            )
            for u, nodes in units.items()
        ],
    )
    num_rounds, row_start, col_start, band_lo, band_count, band_turn = {}, {}, {}, {}, {}, {}
    for n in range(plan.g_n):
        for m in range(plan.g_m):
            core = cores[n * plan.g_m + m]
            # the NEOs' units: the slots' rounds, or STAIR's passes
            num_rounds[core] = plan.stair_group_passes(m) if plan.stair else plan.group_rounds(m)[1]
            row_start[core] = plan.group_span(m)[0]  # the M group's first padded tile-row
            col_start[core] = n * plan.n_b
            band_lo[core], band_count[core] = plan.band_of(m)
            band_turn[core] = band_turn_of(plan, m, n)
    # without the head-first wave the compute waits for the slice share by share (with it, K tile-row by K tile-row)
    shares = {} if head else (wmc_values["wmc_num_inj"] if plan.wmc else {c: 1 for c in num_rounds})

    if col:
        # the COL band reader's word: the cluster's image (bits 0-15), its first channel tile (16-25), the shard of its
        # image it starts with, its N group's turn (26-27), and the wait before its first request (28-31)
        shard_turns = min(4, max(1, -(-geo.h * geo.w // geo.in_shard_rows)))
        band_values = {
            "band_arg": {
                c: band_lo[c] // (plan.hp * plan.wp)
                | col_start[c] << 16
                | (col_start[c] // plan.n_b % shard_turns) << 26
                | col_band_hold(col_me[c]) << 28
                for c in band_lo
            }
        }
        weight_values = {"col_root": col_words, "col_me": col_me}
    else:
        band_values = {"band_lo": band_lo, "band_count": band_count, "band_turn": band_turn}
        weight_values = {"col_start": col_start, **wmc_values}

    def on(values, nodes):  # a runtime argument's values on one work unit's clusters
        keys = {(c.x, c.y) for c in nodes}
        return {c: v for c, v in values.items() if (c.x, c.y) in keys}

    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="band_reader", runtime_arg_values=band_values),
            E.KernelRunArgs(kernel=PADGRID_WEIGHT_READER, runtime_arg_values=weight_values),
        ]
        + [
            a
            for u, nodes in units.items()
            for a in (
                E.KernelRunArgs(
                    kernel=f"compute_{u}",
                    runtime_arg_values={
                        "num_rounds": on(num_rounds, nodes),
                        "row_start": on(row_start, nodes),
                        "band_lo": on(band_lo, nodes),
                        **({} if head else {"wmc_shares": on(shares, nodes)}),
                    },
                ),
                E.KernelRunArgs(
                    kernel=f"writer_{u}",
                    runtime_arg_values={
                        "num_rounds": on(num_rounds, nodes),
                        "row_start": on(row_start, nodes),
                        "col_start": on(col_start, nodes),
                    },
                ),
            )
        ]
    )
    return spec, run_args, tensor_indices

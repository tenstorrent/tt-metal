# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime NEON (split WS2D+NEON+WMC+FUSED2): a cluster's NEOs dealt over N.

For a 1x1 window at stride 1 without padding on whole channel tiles (output position p reads input stick p), on a
row-major input height-sharded in L1 (or from the host and put there), with the output in L1:

  cluster  whole ROW-PAIRS (units of two output tile-rows) and ALL of the output's channel tiles (g_n = 1). Its C NEOs
           all work on the same row-pairs, NEO t on its own N_neo = N_t / C channel tiles, so ONE row-pair engages a
           whole cluster: the M groups are quantized by 2 tile-rows where the M-dealt fused unit (FUSED2) needs rounds
           of 2 C, and a call of few tile-rows fills the grid with the snake product.
  band     the cluster's input sticks, the 32 of each of its tile-rows back to back, staged ONCE into one ALL ring
           (cb_band) every NEO consumes; every window tile is unpacked in place from it (UNPACR_TILIZE, row pitch one
           stick), as PADGRID does. No gather, no tilize, no window ring a NEO. The cluster sits on the core that holds
           most of its band (art.shard_local_cores: a device input's shard; a host input's shards are the clusters'
           bands already), and the band is handed over ROW-PAIR by ROW-PAIR, in order (NEON_BAND_AHEAD row-pairs'
           reads in flight): a NEO's first pass group waits for the sticks of the tile-rows it is about to start, not
           for the whole band.
  pass     R x N_sub accumulators in DEST over the whole K (the snake, walks in turn). R is a row-pair and N_sub up to
           DEST / 2 channel tiles (the op's one-entry fused two-tile-row unit), or, where ALL of the cluster's tile-rows
           fit DEST two channel tiles wide (NEON_WIDE_PASS: two row-pairs a cluster under a 16-bit accumulator, an
           even N_neo), R is all of them and N_sub is 2: the same snake turned, eight products a K tile, and every
           product of a K tile runs as soon as the tile has landed. A NEO runs P = N_neo / N_sub passes on each R
           tile-rows, PASS-MAJOR: pass p of every R tile-rows of the cluster, then pass p + 1.
  weight   the slice (K_t x N_t tiles, one ring, ALL) with its slots PASS-MAJOR (the prepared tensor in DRAM is
           unchanged; conv2d_weight_reader.cpp, CONV2D_WSLOT): slot (p K_t + k) C N_sub + t N_sub + d is weight
           tile (k, column t N_neo + p N_sub + d). The first 1 / P of the slice is everything pass 0 needs on every NEO,
           so the passes become runnable as the wave lands: pass 0 of row-pair 0 follows the shares k-outer, pass 0 of
           the other row-pairs runs under the later shares, and what is left after the last share is the rest of the
           last pass group. (K-major, the M-dealt unit's first pass needs the LAST share.)
  output   packed in place into the cluster's own output shard (cb_out_tiles borrowed from it): BLOCKED, a block = a
           NEO's N_neo columns of one tile-row, block b from NEO b mod C. The op's writer returns the credits
           (CONV2D_OUT_DIRECT).

Always with the weight multicast (the op's wave; a plan of one M group, or of a slice under the wave's gate, is the
op's own). The rule (neon_choice, called by planning.plan_of): NEON where its predicate holds and its best plan ranks
under the op's own (NeonPlan.rank against op_rank). The split pinned (planning: split= / PINNED, a test hook) plans by
choose_neon_plan alone.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, fields
from pathlib import Path

import ttnn

from . import conv2d_program_artifacts as art
from .conv2d_padgrid import (
    HEAD_MAX_SHARES,
    HEAD_WAVE_ARGS,
    WMC_HEAD_SEMAPHORES,
    head_bias_rows,
    head_wave_args,
    snake_weight,
)

E = ttnn.experimental
TILE = art.TILE
KERNEL_DIR = Path(__file__).parent / "kernels"

# --- the split's knobs ---
NEON = True  # the rule may take the split
# Bytes a band read takes at most (whole sticks): the same knob as the op's BAND_READ_BYTES.
NEON_READ_BYTES = art.BAND_READ_BYTES
# The dealing's unit, a ROW-PAIR: two output tile-rows (a cluster takes whole ones; the snake needs a side of two).
NEON_UNIT_TILE_ROWS = 2
# NEON_WIDE_PASS: a pass covers ALL of the cluster's tile-rows where they fit DEST two channel tiles wide (rows x 2 <=
# DEST tiles, N_neo even): R = the cluster's two row-pairs, N_sub = 2, under a 16-bit accumulator; the same products
# then take fewer and larger passes. Elsewhere the pass is a row-pair x N_sub (a 32-bit accumulator: 2 x 2 is all that
# fits; a cluster of one row-pair, or of three and more: its tile-rows do not fit one pass, and 4 x 2 passes over a
# part of them are slower than a row-pair's 2 x 4), or two row-pairs x 2 where the row-pair's pass would leave half of
# DEST empty (NeonPlan.pass_rows).
NEON_WIDE_PASS = True
# Harts: one band reader, the op's one weight reader, one writer that returns the credits of the borrowed output.
NEON_BAND_READERS = 1
NEON_WRITERS = 1
# NEON_WEIGHT_READER: the weight reader's id sorts before "band_reader", so tt-metal's hart dealing (nodes x 100 +
# threads, then the id: every kernel of this program is one thread on the same nodes) gives it the first data-movement
# hart, whose kernel starts first: the wave starts with the weight reader, and a call the wave binds ends earlier by as
# much (as PADGRID's weight reader does). The band reader starts later by as much.
NEON_WEIGHT_READER = "a_weight_reader"
# NEON_BAND_AHEAD: the row-pairs of a band whose reads are in flight at once (each on a NoC transaction id of its own,
# 1 .. 7: at most 7). The reader hands a row-pair to the NEOs when its own reads have landed, in order. One: what the
# cluster's NoC interface lands in a given time does not grow with the reads in flight, so reads ahead only delay the
# row-pair the NEOs wait for.
NEON_BAND_AHEAD = 1
# The wave of a NEON plan. NEON_WAVE "head": the op's streamed head-first wave (the weight reader's CONV2D_WMC_HEAD: the
# group's bias first, a landing word a share, no token, no ready handshake), the NEOs waiting for the slice K tile by
# K tile (the compute's CONV2D_NEON_ROWWAIT); "pipe": the op's wave in equal shares whose DRAM reads go under its
# multicasts (CONV2D_WMC_PIPE; what a group placed as several rectangles keeps). A NEON pass takes a slice tile faster
# than the wave delivers one, so the products never outrun the wave: the call ends a fixed tail after the wave's END,
# and that tail holds the products of the wave's last share. The head-first wave ends earlier than "pipe".
NEON_WAVE = "head"
# The shares (NeonPlan.head_rows) follow a timeline of three weights, all in one unit of time (head_ramp uses only
# their ratios): a hart issues a tile page from DRAM per NEON_HEAD_ISSUE; a multicast into the group's rectangle
# delivers a tile per NEON_HEAD_STREAM (faster than a hart supplies it) and costs NEON_HEAD_FIXED whatever its size.
# So every share is read from DRAM at once (NEON_HEAD_READERS at most: the part's DRAM serves four harts at that rate,
# and a chained injector's issue under the wave's multicasts is far slower), each share the largest that has landed
# when the stream reaches it, and as few shares as that allows.
NEON_HEAD_ISSUE = 49
NEON_HEAD_STREAM = 25
NEON_HEAD_FIXED = 400
NEON_HEAD_READERS = 4
# NEON_HEAD_TAIL_TILES: a last share of more tiles is cut in two where the ramp left a reader free: its products are
# the call's tail.
NEON_HEAD_TAIL_TILES = 96
# NEON_HEAD_FIRST_HALVES: where the slice is cut at its pass groups (head_snap: one share a group), the FIRST group
# goes out in two halves where a member is free to inject one more share: the first pass starts on half a group, and
# the later groups still arrive whole. Equal halves, and of the first group only: uneven halves, or a later group
# halved as well, are slower.
NEON_HEAD_FIRST_HALVES = True


@functools.lru_cache(maxsize=256)
def head_ramp(total: int, row_tiles: int, bias_tiles: int, most: int) -> tuple:
    """The head-first wave's shares of a slice of `total` rows of `row_tiles` slots, in rows, at most `most` shares
    (NEON_HEAD_ISSUE's note). The stream's first item is the group's bias; share j + 1 is the largest that has landed
    from DRAM when the multicast of share j is delivered (every share is issued from the start). The fewest shares
    whose ramp covers the slice: each the largest whole rows that land in time, the last one the rest. Where `most`
    shares do not cover it, the first share is as much larger as makes the ramp cover it exactly (every later share
    still lands as the stream reaches it). A last share over NEON_HEAD_TAIL_TILES is halved (a reader to spare)."""
    issue, stream, fixed = NEON_HEAD_ISSUE, NEON_HEAD_STREAM, NEON_HEAD_FIXED
    tiles = total * row_tiles
    bias_done = bias_tiles * (issue + stream) + fixed if bias_tiles else 0.0  # the bias delivered

    def ramp(first: float, count: int) -> list:  # the shares' tiles, each landing as the stream reaches it
        sizes, t, n = [], bias_done, first
        for _ in range(count):
            sizes.append(n)
            t = max(t, issue * n) + stream * n + fixed
            n = t / issue
        return sizes

    least = max(float(row_tiles), bias_done / issue)  # the first share: what lands under the bias, a row at least
    count = next((c for c in range(1, most + 1) if sum(ramp(least, c)) >= tiles), most)
    if sum(ramp(least, count)) >= tiles:
        rows, t, left = [], bias_done, total
        for j in range(count - 1):
            r = max(1, min(int(t / issue / row_tiles), left - (count - 1 - j)))
            rows.append(r)
            left -= r
            t = max(t, issue * r * row_tiles) + stream * r * row_tiles + fixed
        rows.append(left)
    else:
        lo, hi = least, float(tiles)
        for _ in range(40):  # the first share that makes the ramp of `most` shares cover the slice
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if sum(ramp(mid, count)) < tiles else (lo, mid)
        sizes, ends = ramp(hi, count), []
        for j in range(count):
            end = total if j == count - 1 else round(sum(sizes[: j + 1]) / row_tiles)
            ends.append(max((ends[-1] if ends else 0) + 1, min(end, total - (count - 1 - j))))
        rows = [end - begin for begin, end in zip([0] + ends, ends)]
    if len(rows) < most and rows[-1] >= 2 and rows[-1] * row_tiles > NEON_HEAD_TAIL_TILES:
        last = rows.pop()
        rows += [last - last // 2, last // 2]
    return tuple(rows)


def head_snap(rows, group: int) -> list:
    """The shares `rows` of a slice of pass groups of `group` rows, as whole pass groups where the slice has at least
    as many groups as shares: every share's end moves to the group end nearest to it. A NEO runs pass p of every
    row-pair before pass p + 1, and every pass of a group but its first waits for the group's LAST row, so a share
    that holds the end of one group and the start of the next delivers the first no earlier than the second; with
    that many groups the passes are short and their chain binds from the first group's landing, so shares that end
    with the groups finish the call earlier than the ramp's own. With fewer groups than shares the ramp stands: there
    the last share's landing binds, and an end moved to a group's makes a share larger (which is slower)."""
    total, ends = sum(rows), []
    for r in rows[:-1]:
        ends.append((ends[-1] if ends else 0) + r)
    marks = list(range(group, total, group))  # the pass groups' ends inside the slice
    if not ends or len(marks) < len(ends):
        return list(rows)
    snapped, last = [], 0
    for j, e in enumerate(ends):
        free = [m for m in marks if m > last and len([x for x in marks if x > m]) >= len(ends) - 1 - j]
        last = min(free, key=lambda m: (abs(m - e), m))
        snapped.append(last)
    return [end - begin for begin, end in zip([0] + snapped, snapped + [total])]


# W_FUSED_PASS: the fixed work of one pass of a fused two-tile-row unit beyond its products (the bias preload, the
# pass's unpack and math inits, pack and release), in the rule's unit (one matmul tile pair on one NEO = 1). The rule
# counts it on both sides: a NEO's passes are N_sub channel tiles wide, N_sub bound by the NEO's own N_neo = N_t / C
# columns, so a narrow output takes NEON more and smaller passes than the M-dealt unit (ResNet-50 layer1's 1x1 to 256
# channels on a batch of 16, 56 x 56 positions: 25 passes of 8 pairs a NEO against 14 of 16), and such a call is the
# faster on the op's own plan.
W_FUSED_PASS = 290 / 32

SPLIT = "WS2D+NEON+WMC+FUSED2"


def neon_reason(geo, C: int = art.THREAD_PLAN.compute) -> str | None:
    """Why NEON cannot take the call (None: it can). The geometric predicate: a 1x1 window at stride 1 without padding
    (output position p reads input stick p: a tile-row's window is 32 consecutive sticks), whole channel tiles (the
    band's row pitch is the stick, a whole number of tiles), a row-major input height-sharded in L1 whose sticks lie
    back to back (the band is staged from the shards), the output's channel tiles dealt evenly to the C NEOs, and the
    whole slice in one ring (g_n = 1: the cluster packs the output in place into its own shard)."""
    if geo.taps != 1 or (geo.sh, geo.sw) != (1, 1) or (geo.pt, geo.pb, geo.pl, geo.pr) != (0, 0, 0, 0):
        return "NEON: a 1x1 window at stride 1 without padding"
    if geo.c_in % TILE:
        return "NEON: input channels a multiple of 32"
    if geo.tiled or geo.source != "shard":
        return "NEON: a row-major input height-sharded in L1 (or from the host and put there)"
    if geo.in_pitch != geo.stick_bytes:
        return "NEON: the sticks of a shard back to back"
    if geo.n_t % C:
        return f"NEON: the output's channel tiles ({geo.n_t}) dealt evenly to the cluster's {C} NEOs"
    if geo.k_t * geo.n_t * geo.tile_bytes > art.RING_CAP:
        return f"NEON: the whole weight slice ({geo.k_t} x {geo.n_t} tiles) in one ring"
    return None


@dataclass(frozen=True)
class NeonPlan(art.Plan):
    """A NEON plan: the op's Plan (its weight side, WMC, placement, g_n = 1) with `rounds_per_group` ROW-PAIRS a
    cluster, every one of them worked by all C NEOs."""

    # --- the dealing ---
    @property
    def num_rounds(self) -> int:  # the call's row-pairs (a cluster's unit)
        return -(-self.geo.m_t // self.m_b)

    @property
    def mb2(self) -> bool:  # the fused two-tile-row unit, always
        return True

    @property
    def n_neo(self) -> int:  # `n_neo_tiles`: a NEO's channel tiles
        return self.n_b // self.C

    @property
    def pass_rows(self) -> int:  # `pass_tile_rows`: a pass's tile-rows R (R x N_sub accumulators in DEST)
        rows = self.rounds_per_group * self.m_b  # the cluster's tile-rows
        dest = art.dest_tiles(self.geo.fp32_dest_acc_en)
        if not NEON_WIDE_PASS or rows <= self.m_b or self.n_neo % 2:
            return self.m_b
        if rows * 2 <= dest:  # every tile-row of the cluster in one pass
            return rows
        # The row-pair pass's N_sub: where it leaves half of DEST empty (2 x N_sub <= DEST / 2: N_neo = 2 under a 16-bit
        # accumulator), two row-pairs a pass fill it (4 x 2: a longer snake, each of its products cheaper than the
        # 2 x 2 snake's, and half the passes' fixed work).
        pair_sub = max(d for d in range(1, self.n_neo + 1) if self.n_neo % d == 0 and d <= dest // self.m_b)
        return 2 * self.m_b if 2 * self.m_b * 2 <= dest and self.m_b * pair_sub * 2 <= dest else self.m_b

    @property
    def n_sub(self) -> int:  # a pass's channel tiles: R x N_sub accumulators in DEST
        if self.pass_rows > self.m_b:  # the wide pass: the snake alternates between its two channel tiles
            return 2
        cap = art.dest_tiles(self.geo.fp32_dest_acc_en) // self.m_b
        return max(d for d in range(1, self.n_neo + 1) if self.n_neo % d == 0 and d <= cap)

    @property
    def passes(self) -> int:  # the passes (fills of DEST) a NEO runs on a pass's tile-rows: the slice's pass groups
        return self.n_neo // self.n_sub

    @property
    def pass_units(self) -> int:  # the busiest cluster's tile-rows in passes' worth (its last may be one row-pair)
        return -(-self.rounds_per_group * self.m_b // self.pass_rows)

    # --- the weight ring's order (conv2d_weight_reader.cpp, CONV2D_WSLOT) ---
    @property
    def wslot_group_tiles(self) -> int:  # channel tiles a K tile of one pass group: every NEO's N_sub
        return self.C * self.n_sub

    @property
    def wslot_run_tiles(self) -> int:  # consecutive channel tiles of a run: one NEO's N_sub of the pass
        return self.n_sub

    @property
    def wslot_run_pitch(self) -> int:  # columns from one run of a group to the next: a NEO's channel tiles
        return self.n_neo

    @property
    def wslot(self) -> bool:  # the slice is not K-major (one pass a row-pair is)
        return self.passes > 1

    # --- the wave (NEON_WAVE) ---
    @property
    def head_rows(self) -> list:
        """The head-first wave's shares in ROWS of the slice's slot order (a row is one K tile of a pass group, G =
        wslot_group_tiles slots; they sum to passes x K_t): head_ramp, at most NEON_HEAD_READERS shares (all read from
        DRAM at once) and one a member but the group's bias injector (a member that injects no share). A slice of
        as many pass groups as shares, or more, is cut at its groups' ends (head_snap), the first group then in two
        halves (NEON_HEAD_FIRST_HALVES)."""
        total = self.passes * self.geo.k_t
        most = max(1, min(NEON_HEAD_READERS, HEAD_MAX_SHARES, total, self.g_m - int(self.geo.has_bias)))
        rows = head_ramp(total, self.wslot_group_tiles, self.n_b if self.geo.has_bias else 0, most)
        rows = head_snap(rows, self.geo.k_t)
        members = min(HEAD_MAX_SHARES, self.g_m - int(self.geo.has_bias))  # one share a member at most
        if NEON_HEAD_FIRST_HALVES and self.passes >= len(rows) > 1 and rows[0] >= 2 and len(rows) < members:
            rows = [rows[0] - rows[0] // 2, rows[0] // 2] + rows[1:]  # cut at the groups: the first one in two halves
        return rows

    def head_wave(self, rects: int = 1) -> bool:
        """Whether the plan's wave is the head-first one, for a group placed as `rects` rectangles (the placement's,
        known with the device): NEON_WAVE says so, the group is ONE rectangle (the head-first wave sends a share
        once) and the slice's tiles fit the wave's packed words and the NEOs' wait (ten bits)."""
        return NEON_WAVE == "head" and self.wmc and rects == 1 and self.geo.k_t * self.n_b < 1024

    @property
    def placed_shares(self) -> int:
        """The shares of the wave a shard-local placement is made for (art.shard_local_cores keeps that many cores of
        least reach free for the injectors): such a placement closes the group into one rectangle, so the head-first
        wave's where the plan takes it, else the "pipe" wave's."""
        return len(self.head_rows) if self.head_wave(1) else art.Plan.wmc_shares.fget(self)

    # --- the band ---
    @property
    def band_from_shards(self) -> bool:  # art.shard_local_cores: the plan stages its clusters' bands from the shards
        return True

    @property
    def band_unit_entries(self) -> int:  # cb_band entries of one row-pair: what a push hands the NEOs
        return self.m_b * TILE * self.geo.stick_bytes // self.geo.tile_bytes

    def band_of(self, m: int):
        """(first stick, sticks) of M group m's band: the 32 sticks of each of its tile-rows (the positions past M of
        a last tile-row or row-pair are zeros the reader writes)."""
        first, units = self.group_rounds(m)
        return first * self.m_b * TILE, units * self.m_b * TILE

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
        return sum(self.band_of(m)[1] for m in range(self.g_m)) * self.geo.stick_bytes

    # --- rings ---
    @property
    def window_depth_blocks(self) -> int:  # no window ring
        return 0

    @property
    def out_shard_rows(self) -> int:
        return self.rounds_per_group * self.m_b * TILE

    @property
    def out_entries(self) -> int:  # cb_out_tiles: the cluster's whole output shard (borrowed)
        return self.out_shard_rows // TILE * self.geo.n_t

    @property
    def out_in_place(self) -> bool:
        return True

    @property
    def out_shadow(self) -> bool:
        return False

    def ring_bytes(self) -> int:
        """The rings of the op's own (the output ring is the output's shard, counted in footprint_bytes)."""
        g = self.geo
        return self.band_bytes + g.tile_bytes * (self.weight_entries + (self.bias_entries if g.has_bias else 0))

    def footprint_bytes(self) -> int:
        g = self.geo
        return self.ring_bytes() + g.in_shard_bytes + self.out_shard_rows * g.n_t * TILE * g.elem_bytes

    # --- the rule's terms ---
    def limit_terms(self) -> dict:
        """The op's terms as a NEON plan incurs them (relative tile weights): the snake's products of the busiest NEO
        (its N_neo columns of the cluster's row-pairs), no gather, the band's landing as the stage, the cluster's
        slice, the part's DRAM (the weight once under WMC)."""
        g = self.geo
        # (a K tile's products of a pass are R x N_sub, its tile loads one more: the rate of the 2 x (R N_sub / 2)
        # snake)
        engine = self.rounds_per_group * self.m_b * g.k_t * self.n_neo * snake_weight(self.pass_rows * self.n_sub // 2)
        stage = self.band_sticks * g.stick_bytes / g.tile_bytes * art.W_DRAM_CLUSTER
        weight = g.k_t * self.n_b * art.W_DRAM_CLUSTER
        part = (1 if self.wmc else self.g_m) * g.k_t * g.n_t * art.W_DRAM_PART  # (a plan the rule keeps has the wave)
        return {"engine": engine, "gather": 0.0, "weight": weight, "stage": stage, "part": part}

    def land(self) -> float:
        """What the cluster's NoC interface lands on the call's chain (the op's W_COPY a tile): its band, and the whole
        slice and the bias. The output never crosses it (packed in place). The band is the cluster's own reads and the
        wave is writes into it, and the two land side by side without slowing each other. What is in a row is the part
        of the band the first pass waits for (its own tile-rows: the band comes row-pair by row-pair) and then the
        slice, which that pass follows; so the landing is the longer of the whole band and (the first pass's tile-rows
        + the slice and bias). A plan whose pass holds all of the cluster's tile-rows (one row-pair a cluster, or the
        wide pass over two) comes to band + slice + bias.
        Exception: a NEO of one channel tile (N_neo = 1: each of its products takes a fresh window on one unpacker)
        keeps the sum band + slice + bias. With the longer of the two the rule would take NEON on calls the op's own
        plan runs faster (1x1 windows to 128 channels: YOLOv8l's 768 -> 128 at 80 x 80, 320 -> 128 at 160 x 160)."""
        g = self.geo
        band = self.band_sticks * g.stick_bytes / g.tile_bytes
        first = min(band, self.pass_rows * TILE * g.stick_bytes / g.tile_bytes)  # the first pass's tile-rows
        wave = g.k_t * self.n_b + (self.n_b if g.has_bias else 0)
        return (max(band, first + wave) if self.n_neo >= 2 else band + wave) * art.W_COPY

    def chain(self) -> float:
        """The busiest NEO's chain: its products and its passes' fixed work."""
        return self.limit_terms()["engine"] + self.pass_units * self.passes * W_FUSED_PASS

    def rank(self) -> tuple:
        """The rule's reading of a NEON plan (neon_choice): its passes follow the wave (the band is staged under the
        wave's head; a device input's band is mostly the cluster's own L1 and comes row-pair by row-pair), so the call
        takes the longer of the NEO's chain and the landing; never under the part's DRAM."""
        return max(self.chain(), self.land(), self.limit_terms()["part"]), self.chain()

    def knobs(self) -> dict:
        base = super().knobs()
        base.update(
            {
                "n_neo_tiles": self.n_neo,
                "pass_tile_rows": self.pass_rows,
                "passes_per_unit": self.passes,
                "band_sticks": self.band_sticks,
                "band_entries": self.band_entries,
                "NEON_READ_BYTES": NEON_READ_BYTES,
                "wslot_group_tiles": self.wslot_group_tiles,
                "wslot_run_tiles": self.wslot_run_tiles,
                "wslot_run_pitch": self.wslot_run_pitch,
                "WINDOW_DEPTH_BLOCKS": 0,
                "window_block_entries": 0,
                "band_chunked": False,
                "band_local": art.shard_local_cores(self) is not None,
                "band_unit_entries": self.band_unit_entries,
                "NEON_BAND_AHEAD": NEON_BAND_AHEAD,
                "NEON_WAVE": NEON_WAVE,
                "head_wave": self.head_wave(),
                "head_rows": self.head_rows if self.head_wave() else [],
                # the bias injector reads the bias's rows alone where the bias would hold share 0 back
                "head_bias_rows": bool(
                    self.head_wave()
                    and self.geo.has_bias
                    and head_bias_rows(self, self.head_rows, self.wslot_group_tiles)
                ),
                "thread_plan": [NEON_BAND_READERS, self.C, NEON_WRITERS, self.threads.weight_readers],
            }
        )
        return base


@dataclass(frozen=True)
class NeonHeadPlan(NeonPlan):
    """A NEON plan as the head-first wave reads it (art.wmc_runtime_args): its own shares, every one of them read
    from DRAM at once, and the group's bias by a bias injector. The plan rule, its terms (limit_terms, rank) and
    knobs() read the NeonPlan itself."""

    @property
    def wmc_shares(self) -> int:
        return len(self.head_rows)

    @property
    def wmc_dram_readers(self) -> int:
        return len(self.head_rows)

    @property
    def wmc_pipe(self) -> bool:
        return True

    @property
    def wmc_bias_inject(self) -> bool:
        return self.geo.has_bias


def choose_neon_plan(
    geo, num_clusters: int, budget: int, grid_x: int, weight_mcast=art.WEIGHT_MCAST, threads=art.THREAD_PLAN
) -> NeonPlan:
    """The best NEON plan of the call (g_m M groups of whole row-pairs, each on one cluster), by (NeonPlan.rank,
    clusters), or NotImplementedError naming what failed. A host input headed for L1 is sharded by the M groups of the
    plan being tried (host_shards_for)."""
    why = neon_reason(geo, threads.compute)
    if why:
        raise NotImplementedError(f"conv2d: {why}")
    m_b = NEON_UNIT_TILE_ROWS
    units = -(-geo.m_t // m_b)
    best, refusals, seen = None, [], set()
    for g in range(1, num_clusters + 1):
        rpg = -(-units // g)
        if rpg in seen:
            continue
        seen.add(rpg)
        g_m = -(-units // rpg)
        plan = NeonPlan(
            art.host_shards_for(geo, rpg * m_b * TILE, 1), threads, g_m, 1, rpg, m_b, False, weight_mcast, grid_x
        )
        if not plan.wmc:
            # NEON is not run without the wave: every cluster would read the whole slice itself and its first passes
            # would wait for all of it, which is slower than the op's own plan (WS2D, which cuts the slice over its N
            # groups, a part of it a cluster).
            refusals.append(
                f"{g_m}x1: NEON with the weight multicast only (WMC: several M groups and a slice of "
                f"{art.WMC_MIN_SLICE_TILES} tiles or more)"
            )
            continue
        if plan.band_bytes > art.RING_CAP:
            refusals.append(f"{g_m}x1: a band of {plan.band_sticks} sticks exceeds a ring")
            continue
        if plan.out_entries * geo.tile_bytes > art.RING_CAP:
            refusals.append(f"{g_m}x1: an output shard of {plan.out_entries} tiles exceeds a ring")
            continue
        if plan.footprint_bytes() > budget:
            refusals.append(f"{g_m}x1: {plan.footprint_bytes()} B > budget {budget} B")
            continue
        key = (*plan.rank(), plan.clusters)
        if best is None or key < best[0]:
            best = (key, plan)
    if best is None:
        raise NotImplementedError(f"conv2d: no NEON plan fits: {'; '.join(refusals[:4])}")
    return best[1]


def op_land(plan) -> float:
    """What a cluster's NoC interface lands under the op's own plan of a 1x1 window (no band), in the op's tile
    weights: its gathered windows, its slice and bias, and at a shard holder the output columns of the M group's other
    N groups (g_n = 1 packs in place)."""
    g = plan.geo
    gather = plan.rounds_per_group * plan.C * plan.m_b * (g.window_tiles if g.taps_regime else g.k_t)
    out = 0 if plan.out_dram else plan.out_shard_rows // TILE * g.n_t * (plan.g_n - 1) / plan.g_n
    return (gather + g.k_t * plan.n_b + (plan.n_b if g.has_bias else 0) + out) * art.W_COPY


def op_rank(plan) -> tuple:
    """The rule's reading of the op's own plan, beside NeonPlan.rank. A fused plan (FUSED2: its passes follow the
    wave too): the longest of its unit_limit terms, its NEO's chain with the passes' fixed work, and its landing. A
    plan whose unit tilizes its window (one tile-row a NEO, matmul_tiles): its products come after its landing, the
    two in a row (the slice lands, then the products)."""
    terms = plan.limit_terms()
    if plan.mb2:
        chain = terms["engine"] + plan.rounds_per_group * (plan.n_b // plan.n_sub) * W_FUSED_PASS
        return max(plan.unit_limit(), chain, op_land(plan)), chain
    return op_land(plan) + terms["engine"], terms["engine"]


def neon_choice(geo, theirs, num_clusters: int, budget: int, grid_x: int):
    """The rule: a NEON plan, or None for the op's own plan `theirs` (None where the op has no plan). NEON where its
    predicate holds, a plan fits, and it ranks under the op's plan: NeonPlan.rank against op_rank, each (what the call
    takes, the busiest NEO's chain), in the op's tile weights. What decides: NEON lands the WHOLE slice on every
    cluster (g_n = 1) where the op may cut it over N groups; its NEOs' chains are the snake's on N_t / C columns in
    passes of N_sub of them; a row-pair fills a cluster where the op needs a round."""
    if not NEON or neon_reason(geo):
        return None
    try:
        plan = choose_neon_plan(geo, num_clusters, budget, grid_x)
    except NotImplementedError:
        return None
    if theirs is None:
        return plan
    return plan if plan.rank() < op_rank(theirs) else None


# --- the program ---------------------------------------------------------------------------------------------------


def create_neon_artifacts(
    input_tensor, weight, bias, output, compute_config, plan: NeonPlan, *, activation=None, tag_threads=False
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of one NEON call. `tag_threads` is a test hook (as the op's):
    NEO t adds every product t + 1 times, so a test reads which NEO computed which columns."""
    geo, threads = plan.geo, plan.threads
    C = threads.compute
    has_bias = bias is not None
    if has_bias != geo.has_bias:
        raise ValueError("conv2d: the plan was sized for another bias setting")
    if int(weight.shape[2]) != geo.k_t * TILE:
        raise ValueError(
            f"conv2d: the prepared weight has {int(weight.shape[2])} rows, the plan's window {geo.k_t * TILE}"
        )
    if not plan.wmc:
        raise ValueError("conv2d: a NEON plan multicasts its weight slice (WMC)")
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    core_set, cores, _ = art.cluster_cores(plan, grid)
    # As the op does: the idle cores that close the group into one rectangle join the program: no row-pairs, the same
    # rings, receivers of the wave.
    pads = {n: [ttnn.CoreCoord(x, y) for x, y in xys] for n, xys in art.wmc_pad_groups(plan, cores).items()}
    pad_cores = [c for n in pads for c in pads[n]]
    if pads:
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in list(cores) + pad_cores])

    def ring(name, entries, dtype, borrowed_from=None):
        return E.DataflowBufferSpec(
            unique_id=name,
            entry_size=ttnn.tile_size(dtype),
            num_entries=entries,
            data_format_metadata=dtype,
            borrowed_from=borrowed_from,
        )

    dfbs = [
        ring("cb_band", plan.band_entries, input_tensor.dtype),
        ring("cb_weight", plan.weight_entries, weight.dtype),
        ring("cb_out_tiles", plan.out_entries, output.dtype, borrowed_from="output"),
    ]
    if has_bias:
        dfbs.append(ring("cb_bias", plan.bias_entries, bias.dtype))
    # The head-first wave (NeonPlan.head_wave): its shares, its readers and a bias injector for the group.
    rects = max(art.wmc_runtime_args(plan, device, cores, grid.x, pads)["wmc_num_rects"].values())
    head = plan.head_wave(rects)
    wave_plan = NeonHeadPlan(**{f.name: getattr(plan, f.name) for f in fields(plan)}) if head else plan
    wmc_bias = wave_plan.wmc_bias_inject
    wave_semaphores = WMC_HEAD_SEMAPHORES if head else art.WMC_SEMAPHORES  # the streamed wave's landing words
    semaphores = [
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

    band_hw = E.create_reader_datamovement_config()
    band_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(disable_dfb_implicit_sync_for=["cb_band"])
    assert plan.band_entries % plan.band_unit_entries == 0, "a band is whole row-pairs"
    band_reader = E.KernelSpec(
        unique_id="band_reader",
        source=str(KERNEL_DIR / "conv2d_neon_band_reader.cpp"),
        hw_config=band_hw,
        num_threads=NEON_BAND_READERS,
        dfb_bindings=[E.producer_of("cb_band", "cb_band")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="input")],
        compile_time_args={
            "in_sticks": geo.source_sticks,
            "stick_bytes": geo.stick_bytes,
            "page_pitch": int(input_tensor.buffer_aligned_page_size()),
            "in_shard_rows": geo.in_shard_rows,
            "read_bytes": NEON_READ_BYTES,
            "band_entries": plan.band_entries,
            "unit_sticks": plan.m_b * TILE,
            "unit_entries": plan.band_unit_entries,
            "units_ahead": min(NEON_BAND_AHEAD, 7),
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["band_lo", "band_count"]),
    )

    # The weight reader: the op's kernel and its arguments, as the op builds them (conv2d_program_artifacts), with
    # the slice's slots pass-major (CONV2D_WSLOT) where a row-pair is several passes.
    weight_bindings = [E.producer_of("cb_weight", "cb_weight")]
    weight_tensors = [E.TensorBinding(tensor_parameter_name="weight", accessor_name="weight")]
    if has_bias:
        weight_bindings.append(E.producer_of("cb_bias", "cb_bias"))
        weight_tensors.append(E.TensorBinding(tensor_parameter_name="bias", accessor_name="bias"))
    weight_hw = E.create_reader_datamovement_config()
    wmc_values = art.wmc_runtime_args(wave_plan, device, cores, grid.x, pads)
    assert not any(wmc_values.get("wmc_self", {}).values()), "NEON: no member pulls its slice (the slice in one ring)"
    shares = wmc_values["wmc_num_inj"]
    # the head-first wave's shares are whole rows of the slot order (one K tile of a pass group)
    head_values = (
        head_wave_args(wave_plan, wmc_values, has_bias, rows=plan.head_rows, unit=plan.wslot_group_tiles)
        if head
        else {}
    )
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
    weight_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
        disable_dfb_implicit_sync_for=["cb_weight"] + (["cb_bias"] if has_bias else [])
    )
    wslot_ct = (
        {
            "wslot_group_tiles": plan.wslot_group_tiles,
            "wslot_run_tiles": plan.wslot_run_tiles,
            "wslot_run_pitch": plan.wslot_run_pitch,
        }
        if plan.wslot
        else {}
    )
    weight_reader = E.KernelSpec(
        unique_id=NEON_WEIGHT_READER,
        hw_config=weight_hw,
        source=str(KERNEL_DIR / "conv2d_weight_reader.cpp"),
        num_threads=threads.weight_readers,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={
                **defines,
                "CONV2D_WMC": "1",
                **({"CONV2D_WMC_DCHAIN": "1"} if wmc_dchain else {}),
                **({"CONV2D_WMC_BIAS": "1"} if wmc_bias else {}),
                # (the bias injector reads the rows alone where the bias holds share 0)
                **(
                    {"CONV2D_WMC_BIAS_ROWS": "1"}
                    if head and has_bias and head_bias_rows(plan, plan.head_rows, plan.wslot_group_tiles)
                    else {}
                ),
                **({"CONV2D_WMC_HEAD": "1"} if head else {"CONV2D_WMC_PIPE": "1"} if plan.wmc_pipe else {}),
                **({"CONV2D_WSLOT": "1"} if plan.wslot else {}),
            }
        ),
        dfb_bindings=weight_bindings,
        tensor_bindings=weight_tensors,
        compile_time_args={**channel_ct, "k_lo_tiles": geo.k_t, "kw_lo_tiles": geo.k_t, "k_tiles": geo.k_t, **wslot_ct},
        semaphore_bindings=[
            E.KernelSpec.SemaphoreBinding(semaphore_spec_name=s, accessor_name=s)
            for s in wave_semaphores
            + (art.WMC_DCHAIN_SEMAPHORES if wmc_dchain else [])
            + (art.WMC_BIAS_SEMAPHORES if wmc_bias else [])
        ],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["col_start"]
            + (
                HEAD_WAVE_ARGS + (["wmc_dnext"] if wmc_dchain else [])
                if head
                else art.WMC_RUNTIME_ARGS
                + (art.WMC_DCHAIN_ARGS if wmc_dchain else [])
                + (art.WMC_BIAS_ARGS if wmc_bias else [])
            )
        ),
    )

    compute_bindings = [
        E.all_consumer_of("cb_band", "cb_band"),
        E.all_consumer_of("cb_weight", "cb_weight"),
        E.blocked_producer_of("cb_out_tiles", "cb_out_tiles", plan.n_neo),
    ]
    if has_bias:
        compute_bindings.append(E.all_consumer_of("cb_bias", "cb_bias"))
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "conv2d_neon_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(
            fpu_math_fidelity=compute_config.math_fidelity,
            sfpu_precision_mode=E.Precision.Approximate if compute_config.math_approx_mode else E.Precision.Precise,
            enable_32_bit_dest=bool(compute_config.fp32_dest_acc_en),
            double_buffer_dest=True,
        ),
        num_threads=C,
        # the head-first wave's plans wait for the slice K tile by K tile (CONV2D_NEON_ROWWAIT)
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={**defines, **({"CONV2D_NEON_ROWWAIT": "1"} if head else {})}
        ),
        dfb_bindings=compute_bindings,
        compile_time_args={
            **channel_ct,
            "compute_threads": C,
            "unit_tile_rows": plan.m_b,
            "pass_tile_rows": plan.pass_rows,
            "k_tiles": geo.k_t,
            "in_c_tiles": geo.c_in_t,
            "n_neo_tiles": plan.n_neo,
            "band_entries": plan.band_entries,
            "activation": art.ACTIVATIONS[activation],
            "tag_threads": int(bool(tag_threads)),
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units", "wmc_shares"]),
    )
    # The writer: the op's kernel on its borrowed-shard path (CONV2D_OUT_DIRECT): it waits for and pops the ring's
    # blocks in order, one a NEO and tile-row (its unit is one tile-row of N_neo tiles), and moves no byte.
    writer_hw = E.create_writer_datamovement_config()
    writer_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
        disable_dfb_implicit_sync_for=["cb_out_tiles"]
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "conv2d_writer.cpp"),
        hw_config=writer_hw,
        num_threads=NEON_WRITERS,
        compiler_options=E.KernelSpec.CompilerOptions(defines={"CONV2D_OUT_BLOCKED": "1", "CONV2D_OUT_DIRECT": "1"}),
        dfb_bindings=[E.blocked_consumer_of("cb_out_tiles", "cb_out_tiles", plan.n_neo)],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
        compile_time_args={
            "reader_threads": NEON_BAND_READERS,
            "compute_threads": C,
            "writer_threads": NEON_WRITERS,
            "unit_tile_rows": 1,
            "m_tiles": geo.m_t,
            "n_tiles": geo.n_t,
            "n_block_tiles": plan.n_neo,
            "n_subblock_tiles": plan.n_sub,
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_rounds", "round_start", "col_start"]),
    )
    kernels = [band_reader, weight_reader, compute, writer]
    spec = E.ProgramSpec(
        name="conv2d_neon",
        kernels=kernels,
        dataflow_buffers=dfbs,
        scratchpads=[],
        semaphores=semaphores,
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=[k.unique_id for k in kernels], target_nodes=core_set)],
    )
    num_units, tile_rows, row_start, col_start, band_lo, band_count = {}, {}, {}, {}, {}, {}
    for m in range(plan.g_m):
        core = cores[m]
        first, units = plan.group_rounds(m)
        num_units[core], tile_rows[core], row_start[core], col_start[core] = (
            units,
            units * plan.m_b,
            first * plan.m_b,
            0,
        )
        band_lo[core], band_count[core] = plan.band_of(m)
    for core in pad_cores:  # a pad has no row-pairs and no band
        num_units[core], tile_rows[core], row_start[core], col_start[core] = 0, 0, 0, 0
        band_lo[core], band_count[core] = 0, 0
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="band_reader", runtime_arg_values={"band_lo": band_lo, "band_count": band_count}),
            E.KernelRunArgs(kernel=NEON_WEIGHT_READER, runtime_arg_values={"col_start": col_start, **wmc_values}),
            E.KernelRunArgs(kernel="compute", runtime_arg_values={"num_units": num_units, "wmc_shares": shares}),
            E.KernelRunArgs(
                kernel="writer",
                runtime_arg_values={"num_rounds": tile_rows, "round_start": row_start, "col_start": col_start},
            ),
        ]
    )
    return spec, run_args, tensor_indices

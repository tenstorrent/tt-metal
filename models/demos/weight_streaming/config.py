# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The weight-streaming layer's configuration: the layer's shape (LayerConfig), the routed experts' 5 x 5 groups on a
chip (GroupConfig) and the expert stream (StreamConfig), with the presets the layer runs as - the Galaxy torus and the
QuietBox ring. The defaults are the Galaxy's (ws_expert's 5 x 5 lane in the layer: WSY_L5=1, L5Cfg hmc 2, row-major
result rows, muxes on NOC0).

Short field names follow the kernels' compile-time args: KT / HT the K / H dims in tiles, PAIRS the routed expert's
gate/up tile pairs (I / 32), RMAX an expert's most row tiles."""

from dataclasses import dataclass, replace

import ttnn
from models.demos.weight_streaming.common import torus_cycles


@dataclass
class LayerConfig:
    """The layer: each chip's T tokens through the router, nexp routed experts (top K) and one shared expert."""

    T: int = 31250  # tokens a chip
    H: int = 3840  # hidden size
    I: int = 640  # routed expert inner dim (= the stream kernels' slice width)
    nexp: int = 640  # routed experts
    K: int = 12  # routed experts a token
    IS: int = 2944  # shared expert inner dim
    G: int = 4  # expert groups a chip (= lanes of the stream)
    score: str = "softmax"  # or "sigmoid"
    w_dt: object = ttnn.bfloat4_b  # the routed experts' weights: bfp4, or bfp8 (with bfp8_stream's stream)
    fidelity: object = None  # the stream's math fidelity (None: GroupConfig.math_fidelity's default)
    side_rows: bool = False  # the head puts each expert's result rows on DRAM banks of the chip half its lane runs on

    TX = property(lambda s: -(-(s.T + 1) // 32) * 32)  # x rows: the tokens, then zero rows (row T: the lists' pad)
    RS = property(lambda s: -(-s.T // 32) * 32)  # an expert's token-list width (GroupConfig.RMAX row tiles)
    S = property(lambda s: s.K)  # result rows a token (the routed experts': the shared expert is folded into y)


# The fabric routers' packet payload the layer runs with (tests: FabricRouterConfig): a stream packet's CHT weight tiles
# fit in it
PAYLOAD = 15232

# Spare rows past the result buffer's T S: the stream's posted row writes are fenced by an acknowledged write into
# each DRAM bank's spare row (one a bank)
FENCE_ROWS = 16


# A group is 5 columns x 5 rows of cores, core j = 5 c + r (column c, row r). The gate/up's K (120 tiles) is split over
# the rows - rows 0-3 25 tiles each, row 4 the last 20 - and its 20 pairs over the columns (column c: pairs 4 c .. 4 c +
# 3). Row r < 4 of column c owns pair 4 c + r: it folds the column's 5 partials of that pair into its h tile and runs 4
# down columns; row 4 owns no pair and runs 8 down columns, so every core does about the same tile products a row.
NR, NCOL = 5, 5  # rows, columns of a group
OWN_ROWS = 4  # the rows that own a pair
NW = 8  # partial tiles a core and row (its column's 4 pairs x gate / up)
# Full K (GroupConfig.fk): owner (c, r < 4) computes pair 4 c + r over the whole K (240 gate/up tiles a row), applies
# SwiGLU itself and runs FK_DC_OWN down columns; row 4 runs FK_DC_ROW4 down columns only. x: core (c, r) gathers,
# tilizes and multicasts to the group K block r (FK_BK tiles) of the rows q with q % 5 == c.
FK_BK = 24
FK_DC_OWN, FK_DC_ROW4 = 3, 15  # (row 4: columns 0-3; core 24, the x hub, runs no downs)


@dataclass
class GroupConfig:
    """The routed experts on a chip: G groups of GC = 25 cores, each group computing its lane's experts on the chip's T
    tokens (an expert's M <= MMAX rows)."""

    H: int = 3840
    I: int = 640
    nexp: int = 640
    G: int = 4
    GC: int = NR * NCOL
    MMAX: int = 31250
    T: int = 31250
    XRM: int = 2  # row-major x staging (rows of the gather)
    dn_lag: int = 3  # the down of row q runs once row q + dn_lag is folded
    NS: int = 5  # h ring slots
    x_dt: object = ttnn.bfloat8_b
    w_dt: object = ttnn.bfloat4_b
    h_dt: object = ttnn.bfloat8_b
    out_dt: object = ttnn.bfloat16
    fidelity: object = None  # the stream's matmuls (None: LoFi for bfp4 weights, HiFi2 for bfp8 - the weights are
    # srcA, whose low mantissa bits LoFi drops: bfp4's 3 bits fit, bfp8's 7 do not)
    fk: bool = False  # full K (FK_*): no partials / fold; x blocks multicast to the group

    KT = property(lambda s: s.H // 32)
    PAIRS = property(lambda s: s.I // 32)
    HT = property(lambda s: s.H // 32)
    DCOLS = property(lambda s: s.HT // s.GC)  # an owner's down columns (row 4: twice as many)
    RMAX = property(lambda s: (s.MMAX + 31) // 32)

    @property
    def math_fidelity(self):
        if self.fidelity is not None:
            return self.fidelity
        return ttnn.MathFidelity.LoFi if self.w_dt == ttnn.bfloat4_b else ttnn.MathFidelity.HiFi2

    def row_geom(self, r):
        """(K offset, K tiles, down columns) of row r."""
        if self.fk:
            return (0, self.KT, FK_DC_OWN) if r < OWN_ROWS else (0, 0, FK_DC_ROW4)
        big = 25
        return (big * r, big, 4) if r < OWN_ROWS else (OWN_ROWS * big, self.KT - OWN_ROWS * big, 8)

    def core_geom(self, j):
        """(c, r, K offset, K tiles, first down column, down columns, owner) of core j = 5 c + r."""
        c, r = j // NR, j % NR
        k0, ksl, dc = self.row_geom(r)
        if self.fk:
            if r == OWN_ROWS and c == NCOL - 1:
                dc = 0
            ds = (OWN_ROWS * c + r) * dc if r < OWN_ROWS else OWN_ROWS * NCOL * FK_DC_OWN + FK_DC_ROW4 * c
            return c, r, k0, ksl, ds, dc, r < OWN_ROWS
        ds = (self.PAIRS // NCOL * c + r) * dc if r < OWN_ROWS else OWN_ROWS * 4 * NCOL + dc * c
        return c, r, k0, ksl, ds, dc, r < OWN_ROWS

    def gu_cols(self, j):
        """(first interleaved gate/up column tile, columns) of core j's gate/up slice: K split its column's 4 pairs,
        full K its own pair (row 4 none)."""
        c, r = j // NR, j % NR
        if self.fk:
            return (2 * (OWN_ROWS * c + r), 2) if r < OWN_ROWS else (0, 0)
        return NW * c, NW


def group_config(nexp, G, T, w_dt=ttnn.bfloat4_b, fidelity=None, fk=None):
    """The layer's group geometry: G groups computing nexp experts on T tokens a chip (an expert takes up to all T)."""
    import json
    import os

    gc = json.loads(os.environ.get("WS_GC", "{}"))  # (scratch sweeps: GroupConfig fields, e.g. WS_GC='{"dn_lag":5}')
    if fk is None:
        fk = os.environ.get("WS_FK") == "1"  # (full K: GroupConfig.fk)
    gc.setdefault("fk", fk)
    return GroupConfig(nexp=nexp, G=G, T=T, MMAX=T, w_dt=w_dt, fidelity=fidelity, **gc)


@dataclass
class StreamConfig:
    """The expert stream (stream.py): lanes, weight slots, the groups' rings and the core layout."""

    CHT: int = 20  # tiles a packet (20 x 576 B bfp4 = 11.5 KB): an owner's slice 10 gate/up + 4 down, row 4's 8 + 8
    NL: int = 2  # links a cycle edge (lanes = cycles x links, x 2 with one-way lanes)
    cycles: tuple = None  # Hamiltonian cycles (mesh coordinates in order)
    # cycles are sub-cycles that together cover the mesh once (e.g. one a mesh column): each lane runs on all of
    # them at once, every sub-cycle holding the lane's experts (schedule.lanes)
    subcycles: bool = False
    # result rows in EP-4's O layout (kernels STREAM_OSIDE): 0 page = row, 1 / 2 the row on its core's chip half's
    # DRAM banks (4 / 3 of them)
    oside: int = 0
    nbuf: int = 2  # mux buffers a channel
    slots: str = "d0,d1,d0d1,any"  # weight slots a core and the experts each takes (schedule.slot_types)
    keep: int = 2  # schedule: slots an owner leaves free when it injects
    sched_c: int = 7  # the schedule model's compute time per expert (packet times) the static order is planned with
    # one-way lanes: each (cycle, link) gives two lanes, one a direction (the second on the reversed cycle), every expert
    # all the way round its lane's direction; a lane's credits go back on the other direction's connection, its partner
    # lane's (g ^ 1): header-only channels on the partner's mux
    oneway: bool = False
    own_reads: int = 4  # own-expert chunk reads in flight (DRAM -> weight slot)
    # x gather reads in flight a core (0: a row tile's 32 token rows at once). Unbounded DRAM reads congest NOC1: on the
    # QuietBox 3 took the stream from 28.4 to 26.5 ms, and own_reads 2 a further ~0.2 (ring_stream's defaults)
    x_reads: int = 0
    x_ring: int = 6  # x ring rows (each row's K slice goes to the row's 5 cores)
    land_slots: int = 3  # landing slots an owner (rows of the column's 5 partials)
    part_ring: int = 2  # partial ring rows (CB 18)
    fold_lag: int = 2  # rows a fold runs behind its gate/up
    tilize_ahead: int = 9  # x rows tilized ahead (a core's own rows are 1 in 5)
    y_ring: int = 1  # result-row ring (CB 17) in down row tiles of 8 tiles (owners hold 2 a ring row, row 4 one)
    # the matmul blocks (STREAM_MM): 0 one matmul_block a K step, 1 matmul_block_k (an output block's K steps in one
    # call), 2 matmul_block_k with the row MOP (one DEST offset write for the steps, one MOP a step)
    matmul: int = 0
    # the next expert's gate/up beside this expert's folds and downs, when the two sit in different weight slots
    # (STREAM_OVERLAP); the slot then frees a few rows later
    overlap: bool = False
    # lanes onto the group rectangles a chip by the chip's ethernet cores (stream.place_lanes), so the muxes' paths to
    # their routers share as few ethernet-row links as the chip allows; False: lane g on rectangle g everywhere
    place: bool = True
    # group rectangle q: top-left logical core, its muxes' column (west of it) and rows (direction 0, direction 1); a
    # Galaxy chip (12 x 10: logical columns 0-6 and 7-11 NoC contiguous) holds all four
    # full K (GroupConfig.fk): x ring rows (each row's 5 blocks multicast to the group), tilize look-ahead (rows),
    # tilized x blocks a core may hold unsent (CB 8), row-major gather blocks (CB 7)
    fk_x_ring: int = 2
    fk_tl: int = 3
    fk_xst: int = 4
    fk_xrm: int = 2
    # full K: x gather reads in flight a core (x_reads is the K split's), and the rows r < fk_x_rows_top of the top
    # rectangles (origin row 0) one more - their reads are slower (NoC paths to the DRAM ports), the bottom groups
    # finished ~2.6 ms ahead at an even split; DRAM is shared, so this moves bandwidth to them (21.8 -> 21.5 ms)
    fk_x_reads: int = 2
    fk_x_rows_top: int = 3
    # full K: row 4 tilizes (core (c, 4) gathers / tilizes block c of every row; the owners none), so the funnel into
    # the x hub runs east along row 4 only; fk_t4_reads their gather reads in flight
    fk_t4: bool = False
    fk_t4_reads: object = 8  # (an int, or one a rectangle in `origins` order)
    # full K with a feeder (kernels/fk_feed.cpp): a core of the mux column on the group's top row gathers / tilizes x
    # blocks fk_feed_xa .. of every row and multicasts them and the h rows on NOC0 (the x hub keeps blocks 0 ..
    # fk_feed_xa - 1 on NOC1); fk_feed_xst its tilized rows ahead, fk_feed_reads its gather reads in flight
    fk_feed: bool = False
    fk_feed_xa: int = 3
    fk_feed_xst: int = 4
    fk_feed_reads: int = 12  # (one chip: 6 starved the tilize - 20.0 ms; 12-28 17.40 vs row 4 alone 17.95)
    origins: tuple = ((1, 0), (1, 5), (7, 0), (7, 5))
    mux_cols: tuple = (0, 0, 6, 6)
    mux_rows: tuple = ((1, 3), (6, 8), (1, 3), (6, 8))
    # the muxes vs the DRAM NOC1 endpoint rows (stream.fit_mux_rows): "move" a used mux on such a row to the nearest
    # free row of its rectangle's band, "warn" (log only), "off"
    mux_rows_fit: str = "warn"
    # Omit the last writer argument when every row-four tilizer has the same read depth.
    fk_fixed_reads: bool = False

    def fixed_gather_depth(self):
        """Depth shared by all full-K writers, or None for the per-core runtime ABI."""
        if not self.fk_fixed_reads:
            return None
        if not self.fk_t4 or self.fk_feed:
            raise ValueError("fixed reads require row-four tilizers without a feeder")
        if type(self.fk_t4_reads) is not int or self.fk_t4_reads <= 0:
            raise ValueError("fixed reads require one positive fk_t4_reads value")
        return self.fk_t4_reads


def torus_stream(shape, oneway=False, **kw):
    """The Galaxy (an R x C torus, both >= 3): two edge-disjoint Hamiltonian cycles x 2 links = 4 lanes. oneway (bfp8
    weights, bfp8_stream): the first cycle only, each (cycle, link) one lane a direction - still 4 lanes, but each
    enters a chip on one link direction, so half the two-way lanes' link bandwidth into a chip."""
    if oneway:
        kw.setdefault("slots", "d0,d0,any,any")
        return StreamConfig(cycles=torus_cycles(*shape)[:1], oneway=True, **kw)
    return StreamConfig(cycles=torus_cycles(*shape), **kw)


def ring_stream(n, oneway=True, **kw):
    """A 1 x n ring (the QuietBox: n = 4): one cycle x 2 links; one-way lanes give 4 (G 4: a lane takes direction 0
    only, so its slots are d0 / any), bidirectional 2 (G 2)."""
    if oneway:
        kw.setdefault("slots", "d0,d0,any,any")
    kw.setdefault("x_reads", 3)
    kw.setdefault("own_reads", 2)
    kw.setdefault("y_ring", 3)  # (the row writes drain behind the pack: 3 deep took 0.3-0.8 ms off at 200G)
    # full K on the ring (GroupConfig.fk): row 4 tilizes, x ring 3, 8 tilized rows ahead, 3 mux buffers a channel -
    # QB 640 experts M 586: 23.9-24.1 ms vs the K split's 27.0 (2026-12-10); one chip keeps the 25-core tilize (DRAM-bound
    # there: 21.5 vs 23.7 with row 4's)
    kw.setdefault("fk_t4", True)
    kw.setdefault("fk_t4_reads", 6)  # (400G: 6 in flight 22.1-22.3 ms, 8 22.2-22.5, 4 23.8; more congests)
    kw.setdefault("fk_x_ring", 3)
    kw.setdefault("fk_xst", 8)
    kw.setdefault("fk_tl", 8)
    kw.setdefault("nbuf", 3)
    # (the data muxes on a DRAM NOC1 endpoint row: 22.2 -> 32-37 ms at 400G; stream.fit_mux_rows)
    kw.setdefault("mux_rows_fit", "move")
    return StreamConfig(cycles=[[(0, c) for c in range(n)]], oneway=oneway, **kw)


def chip_stream(**kw):
    """One chip, no fabric: each group's lane is a cycle of the chip alone, so every expert is the chip's own, read from
    DRAM into a weight slot by the group's cores and forwarded nowhere (stream.py builds no muxes; the reader's
    STREAM_NOFAB). The single-chip measure of the 4 x 25 groups with weights from DRAM; any slot takes an own expert,
    and keep 0 lets all K slots read ahead."""
    kw.setdefault("slots", "any,any,any,any")
    kw.setdefault("keep", 0)
    kw.setdefault("x_reads", 3)
    kw.setdefault("own_reads", 2)
    kw.setdefault("y_ring", 3)
    return StreamConfig(cycles=[[(0, 0)]], oneway=True, place=False, **kw)


def stationary_stream(shape, **kw):
    """Independent local experts on each chip. Routes select the rows, weights stay on the owner."""
    rows, cols = shape
    if rows <= 0 or cols <= 0:
        raise ValueError("stationary_stream requires a non-empty mesh")
    cycles = [[(r, c)] for r in range(rows) for c in range(cols)]
    return replace(chip_stream(**kw), cycles=cycles, subcycles=True, mux_rows_fit="off")


def bfp8_stream(sc: StreamConfig):
    """sc for bfp8 weights (1088 B a tile, 1.89 x bfp4's): 10-tile packets (20 would pass the router's payload; 10 is
    the largest that fits and divides every core's slice) and 2 weight slots (4 x 320 bfp8 tiles do not fit a core's
    L1; 2 take 680 KB, about bfp4's 4). With 2 slots a bidirectional lane's schedule deadlocks: two-way lanes take
    "d0,d1,any", 3 slots, which fit only with a smaller x ring and tilized-x CB (full K: fk_x_ring 2, fk_xst 4)."""
    if sc.oneway:
        return replace(sc, CHT=10, slots="d0,any", keep=0, sched_c=2 * sc.sched_c)
    return replace(sc, CHT=10, slots="d0,d1,any", keep=1, sched_c=2 * sc.sched_c, fk_x_ring=2, fk_xst=4)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, replace

import ttnn

from .common import torus_cycles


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


PAYLOAD = 15232

FENCE_ROWS = 16


NR, NCOL = 5, 5  # rows, columns of a group
OWN_ROWS = 4  # the rows that own a pair
NW = 8  # partial tiles a core and row (its column's 4 pairs x gate / up)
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
    fk: bool = True  # full K (FK_*): no partials / fold; x blocks multicast to the group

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
        return (0, self.KT, FK_DC_OWN) if r < OWN_ROWS else (0, 0, FK_DC_ROW4)

    def core_geom(self, j):
        """(c, r, K offset, K tiles, first down column, down columns, owner) of core j = 5 c + r."""
        c, r = j // NR, j % NR
        k0, ksl, dc = self.row_geom(r)
        if r == OWN_ROWS and c == NCOL - 1:
            dc = 0
        ds = (OWN_ROWS * c + r) * dc if r < OWN_ROWS else OWN_ROWS * NCOL * FK_DC_OWN + FK_DC_ROW4 * c
        return c, r, k0, ksl, ds, dc, r < OWN_ROWS

    def gu_cols(self, j):
        """(first interleaved gate/up column tile, columns) of core j's gate/up slice: K split its column's 4 pairs,
        full K its own pair (row 4 none)."""
        c, r = j // NR, j % NR
        return (2 * (OWN_ROWS * c + r), 2) if r < OWN_ROWS else (0, 0)


@dataclass
class StreamConfig:
    """The expert stream (stream.py): lanes, weight slots, the groups' rings and the core layout."""

    CHT: int = 20  # tiles a packet (20 x 576 B bfp4 = 11.5 KB): an owner's slice 10 gate/up + 4 down, row 4's 8 + 8
    NL: int = 2  # links a cycle edge (lanes = cycles x links, x 2 with one-way lanes)
    cycles: tuple = None  # Hamiltonian cycles (mesh coordinates in order)
    subcycles: bool = False
    oside: int = 0
    nbuf: int = 2  # mux buffers a channel
    slots: str = "d0,d1,d0d1,any"  # weight slots a core and the experts each takes (schedule.slot_types)
    keep: int = 2  # schedule: slots an owner leaves free when it injects
    sched_c: int = 7  # the schedule model's compute time per expert (packet times) the static order is planned with
    oneway: bool = False
    own_reads: int = 4  # own-expert chunk reads in flight (DRAM -> weight slot)
    x_reads: int = 0
    x_ring: int = 6  # x ring rows (each row's K slice goes to the row's 5 cores)
    land_slots: int = 3  # landing slots an owner (rows of the column's 5 partials)
    part_ring: int = 2  # partial ring rows (CB 18)
    fold_lag: int = 2  # rows a fold runs behind its gate/up
    tilize_ahead: int = 9  # x rows tilized ahead (a core's own rows are 1 in 5)
    y_ring: int = 1  # result-row ring (CB 17) in down row tiles of 8 tiles (owners hold 2 a ring row, row 4 one)
    matmul: int = 0
    overlap: bool = False
    place: bool = True
    fk_x_ring: int = 2
    fk_tl: int = 3
    fk_xst: int = 4
    fk_xrm: int = 2
    fk_x_reads: int = 2
    fk_x_rows_top: int = 3
    fk_t4: bool = True
    fk_t4_reads: object = 8  # (an int, or one a rectangle in `origins` order)
    fk_feed: bool = False
    fk_feed_xa: int = 3
    fk_feed_xst: int = 4
    fk_feed_reads: int = 12  # (one chip: 6 starved the tilize - 20.0 ms; 12-28 17.40 vs row 4 alone 17.95)
    origins: tuple = ((1, 0), (1, 5), (7, 0), (7, 5))
    mux_cols: tuple = (0, 0, 6, 6)
    mux_rows: tuple = ((1, 3), (6, 8), (1, 3), (6, 8))
    mux_rows_fit: str = "warn"
    hub_x: bool = False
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

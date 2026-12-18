# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, replace

import ttnn

from .common import torus_cycles
from .kernel_args import DRAM_EAST_X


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

    TX = property(lambda s: -(-(s.T + 1) // 32) * 32)  # x rows: the tokens, then zero rows (row T: the lists' pad)
    RS = property(lambda s: -(-s.T // 32) * 32)  # an expert's token-list width (GroupConfig.RMAX row tiles)
    S = property(lambda s: s.K)  # result rows a token (the routed experts': the shared expert is folded into y)


PAYLOAD = 15232


# The Blackhole chip as the stream lays it out (logical worker coordinates, x right, y down; see GroupConfig).
# Four 5 x 5 groups: two in the west half (x 1-5) and two in the east half (x 7-11), top (y 0-4) and bottom
# (y 5-9). Column 0 and column 6 hold each half's fabric muxes. The DRAM banks sit on two sides: a core at
# logical x >= DRAM_EAST_X reads its nearest banks on the east side (fk_reader's STREAM_EAST_X).
GROUP_ORIGINS = ((1, 0), (1, 5), (7, 0), (7, 5))  # each group's top-left core, in group-rectangle order
GROUP_MUX_COLS = (0, 0, 6, 6)  # the column of each group's muxes
GROUP_MUX_ROWS = ((1, 3), (6, 8), (1, 3), (6, 8))  # the rows of each group's two muxes (one a direction)
WS_MUX_ROWS = ((1, 3), (6, 7), (1, 3), (6, 7))  # pure WS: the bottom groups' second mux one row up


def east_half(origin):
    """Whether a group whose top-left core is origin sits in the chip's east half."""
    return origin[0] >= DRAM_EAST_X


NR, NCOL = 5, 5  # rows, columns of a group
OWN_ROWS = 4  # the rows that own a pair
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
    dn_lag: int = 3  # the down of row q runs once row q + dn_lag is folded
    NS: int = 5  # h ring slots
    x_dt: object = ttnn.bfloat8_b
    w_dt: object = ttnn.bfloat4_b
    h_dt: object = ttnn.bfloat8_b
    out_dt: object = ttnn.bfloat16
    fidelity: object = None  # None selects LoFi for BFP4 and HiFi2 for BFP8

    KT = property(lambda s: s.H // 32)
    PAIRS = property(lambda s: s.I // 32)
    HT = property(lambda s: s.H // 32)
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
    NL: int = 2  # Logical lanes per cycle edge and direction. A striped lane uses both physical links.
    cycles: tuple = None  # Hamiltonian cycles (mesh coordinates in order)
    subcycles: bool = False
    oside: int = 0
    nbuf: int = 2  # mux buffers a channel
    slots: str = "d0,d1,d0d1,any"  # weight slots a core and the experts each takes (schedule.slot_types)
    keep: int = 2  # schedule: slots an owner leaves free when it injects
    sched_c: int = 7  # the schedule model's compute time per expert (packet times) the static order is planned with
    oneway: bool = False
    own_reads: int = 4  # own-expert chunk reads in flight (DRAM -> weight slot)
    y_ring: int = 1  # result-row ring (CB 17) in down row tiles of 8 tiles (owners hold 2 a ring row, row 4 one)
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
    origins: tuple = GROUP_ORIGINS
    mux_cols: tuple = GROUP_MUX_COLS
    mux_rows: tuple = GROUP_MUX_ROWS
    mux_rows_fit: str = "warn"
    hub_x: bool = False
    fk_fixed_reads: bool = False

    striped: bool = False  # Two parallel links carry disjoint worker slices of one lane.

    @property
    def mux_count(self):
        return 2 if self.striped or not self.oneway else 1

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
    """Build four WS lanes. Bidirectional uses both cycles with one lane per link.
    Plain one-way uses both links of cycle A with separate lanes per direction.
    Striped one-way uses both cycles, one lane per direction across both links.
    """
    if kw.get("striped"):
        # One logical link per edge. Each cycle and its reverse serve a pair of groups.
        kw.setdefault("slots", "d0,d0,any,any")
        return StreamConfig(cycles=torus_cycles(*shape), NL=1, oneway=True, **kw)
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

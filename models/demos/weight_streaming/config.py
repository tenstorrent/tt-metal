# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The weight-streaming layer's configuration: the layer's shape (LayerConfig), the routed experts' 5 x 5 groups on a
chip (GroupConfig) and the expert stream (StreamConfig), with the presets the layer runs as - the Galaxy torus and the
QuietBox ring. The defaults are the Galaxy's (ws_expert's 5 x 5 lane in the layer: WSY_L5=1, L5Cfg hmc 2, row-major
result rows, muxes on NOC0).

Short field names follow the kernels' compile-time args: KT / HT the K / H dims in tiles, PAIRS the routed expert's
gate/up tile pairs (I / 32), RMAX an expert's most row tiles."""

from dataclasses import dataclass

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

    TX = property(lambda s: -(-(s.T + 1) // 32) * 32)  # x rows: the tokens, then zero rows (row T: the lists' pad)
    RS = property(lambda s: -(-s.T // 32) * 32)  # an expert's token-list width (GroupConfig.RMAX row tiles)
    S = property(lambda s: s.K)  # result rows a token (the routed experts': the shared expert is folded into y)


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

    KT = property(lambda s: s.H // 32)
    PAIRS = property(lambda s: s.I // 32)
    HT = property(lambda s: s.H // 32)
    DCOLS = property(lambda s: s.HT // s.GC)  # an owner's down columns (row 4: twice as many)
    RMAX = property(lambda s: (s.MMAX + 31) // 32)

    def row_geom(self, r):
        """(K offset, K tiles, down columns) of row r."""
        big = 25
        return (big * r, big, 4) if r < OWN_ROWS else (OWN_ROWS * big, self.KT - OWN_ROWS * big, 8)

    def core_geom(self, j):
        """(c, r, K offset, K tiles, first down column, down columns, owner) of core j = 5 c + r."""
        c, r = j // NR, j % NR
        k0, ksl, dc = self.row_geom(r)
        ds = (self.PAIRS // NCOL * c + r) * dc if r < OWN_ROWS else OWN_ROWS * 4 * NCOL + dc * c
        return c, r, k0, ksl, ds, dc, r < OWN_ROWS


def group_config(nexp, G, T):
    """The layer's group geometry: G groups computing nexp experts on T tokens a chip (an expert takes up to all T)."""
    return GroupConfig(nexp=nexp, G=G, T=T, MMAX=T)


@dataclass
class StreamConfig:
    """The expert stream (stream.py): lanes, weight slots, the groups' rings and the core layout."""

    CHT: int = 20  # tiles a packet (20 x 576 B bfp4 = 11.5 KB): an owner's slice 10 gate/up + 4 down, row 4's 8 + 8
    NL: int = 2  # links a cycle edge (lanes = cycles x links, x 2 with one-way lanes)
    cycles: tuple = None  # Hamiltonian cycles (mesh coordinates in order)
    nbuf: int = 2  # mux buffers a channel
    slots: str = "d0,d1,d0d1,any"  # weight slots a core and the experts each takes (schedule.slot_types)
    keep: int = 2  # schedule: slots an owner leaves free when it injects
    sched_c: int = 7  # the schedule model's compute time per expert (packet times) the static order is planned with
    # one-way lanes: each (cycle, link) gives two lanes, one a direction (the second on the reversed cycle), every expert
    # all the way round its lane's direction; a lane's credits go back on the other direction's connection, its partner
    # lane's (g ^ 1): header-only channels on the partner's mux
    oneway: bool = False
    own_reads: int = 4  # own-expert chunk reads in flight (DRAM -> weight slot)
    x_ring: int = 6  # x ring rows (each row's K slice goes to the row's 5 cores)
    land_slots: int = 3  # landing slots an owner (rows of the column's 5 partials)
    part_ring: int = 2  # partial ring rows (CB 18)
    fold_lag: int = 2  # rows a fold runs behind its gate/up
    tilize_ahead: int = 9  # x rows tilized ahead (a core's own rows are 1 in 5)
    # lanes onto the group rectangles a chip by the chip's ethernet cores (stream.place_lanes), so the muxes' paths to
    # their routers share as few ethernet-row links as the chip allows; False: lane g on rectangle g everywhere
    place: bool = True
    # group rectangle q: top-left logical core, its muxes' column (west of it) and rows (direction 0, direction 1); a
    # Galaxy chip (12 x 10: logical columns 0-6 and 7-11 NoC contiguous) holds all four
    origins: tuple = ((1, 0), (1, 5), (7, 0), (7, 5))
    mux_cols: tuple = (0, 0, 6, 6)
    mux_rows: tuple = ((1, 3), (6, 8), (1, 3), (6, 8))


def torus_stream(shape, **kw):
    """The Galaxy (an R x C torus, both >= 3): two edge-disjoint Hamiltonian cycles x 2 links = 4 lanes."""
    return StreamConfig(cycles=torus_cycles(*shape), **kw)


def ring_stream(n, oneway=True, **kw):
    """A 1 x n ring (the QuietBox: n = 4): one cycle x 2 links; one-way lanes give 4 (G 4: a lane takes direction 0
    only, so its slots are d0 / any), bidirectional 2 (G 2)."""
    if oneway:
        kw.setdefault("slots", "d0,d0,any,any")
    return StreamConfig(cycles=[[(0, c) for c in range(n)]], oneway=oneway, **kw)

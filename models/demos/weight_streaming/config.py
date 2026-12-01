# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The weight-streaming layer's configuration: the layer's shape (LayerConfig), the routed experts' group geometry on a
chip (GroupConfig) and the expert stream (StreamConfig), with the presets the layer runs as - the Galaxy torus, the
QuietBox ring, the one-chip proxy. The defaults are the Galaxy's tuned values (ws_expert/WORKLOG.md stage 19).

Short field names follow the kernels' compile-time args: KT / HT the K / H dims in tiles, PAIRS the routed expert's
gate/up tile pairs (I / 32), DCOLS a group core's down columns (tiles), RMAX an expert's most row tiles."""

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


@dataclass
class GroupConfig:
    """The routed experts on a chip: G groups of GC cores, each group computing its lane's experts on the chip's T
    tokens (an expert's M <= MMAX rows)."""

    H: int = 3840
    I: int = 640
    nexp: int = 640
    G: int = 4
    GC: int = 20  # cores a group: 2 columns x 10 rows
    MMAX: int = 31250
    T: int = 31250
    XRM: int = 4  # row-major x staging (rows of the gather)
    dn_lag: int = 3  # the down of row q runs once row q + dn_lag is folded
    NS: int = 4  # h ring slots
    x_dt: object = ttnn.bfloat8_b
    w_dt: object = ttnn.bfloat4_b
    h_dt: object = ttnn.bfloat8_b
    out_dt: object = ttnn.bfloat16

    KT = property(lambda s: s.H // 32)
    PAIRS = property(lambda s: s.I // 32)
    HT = property(lambda s: s.H // 32)
    DCOLS = property(lambda s: s.HT // s.GC)
    RMAX = property(lambda s: (s.MMAX + 31) // 32)


def group_config(nexp, G, T):
    """The layer's group geometry: G groups computing nexp experts on T tokens a chip (an expert takes up to all T)."""
    return GroupConfig(nexp=nexp, G=G, T=T, MMAX=T)


@dataclass
class StreamConfig:
    """The expert stream (stream.py): lanes, weight slots and the K-split groups' rings."""

    CHT: int = 24  # tiles a packet (24 x 576 B bfp4 = 13.8 KB): 15 packets a slice, the first 10 gate / up
    NL: int = 2  # links a cycle edge (lanes = cycles x links, x 2 with one-way lanes)
    cycles: tuple = None  # Hamiltonian cycles (mesh coordinates in order)
    nbuf: int = 2  # mux buffers a channel
    D: int = 4  # own-expert chunk reads in flight
    slots: str = "d0,d1,d0d1,any"  # weight slots a core and the experts each takes (schedule.slot_types)
    keep: int = 2  # schedule: slots an owner leaves free when it injects
    sched_c: int = 7  # the schedule model's compute time per expert (packet times) the static order is planned with
    wpoll: int = 1  # the reader serves its weight queues every wpoll turns of its loop
    # one chip, no fabric (STREAM_NO_FABRIC): no mux kernels, every expert the chip's own and read from DRAM, nothing
    # forwarded - the per-chip load of the stream without its fabric traffic. On a mesh every chip runs the same
    # one-chip program on its own inputs.
    nofab: bool = False
    # one-way lanes: each (cycle, link) gives two lanes, one a direction (the second on the reversed cycle), every expert
    # all the way round its lane's direction; a lane's credits go back on the other direction's connection, its partner
    # lane's (g ^ 1): header-only channels on the partner's mux
    oneway: bool = False
    # the K-split groups: core (c, r) holds W_gu[K tiles KSL r .., pairs 10 c ..] and computes partials of its column's
    # pairs; x rows go partner to partner, partials are reduce-scattered down the column to each pair's owner
    ks_nxr: int = 8  # x ring rows
    ks_d: int = 4  # landing slots (rows of 10 contributions)
    ks_pd: int = 1  # partial ring rows
    ks_fl: int = 2  # fold lag (rows)
    ks_tl: int = 7  # tilize look-ahead (rows)
    ks_bal: int = 5  # partials by distance: the BRISC to itself + the next ks_bal - 1 rows down, the NCRISC the rest
    ydep: int = 1  # down output staging (CB 17), rows


def proxy_stream(G, **kw):
    """The one-chip proxy: no fabric, every expert the chip's own, slots of any kind."""
    return StreamConfig(cycles=[[(0, 0)]] * ((G + 1) // 2), nofab=True, slots="any,any,any,any", keep=0, **kw)


def torus_stream(shape, **kw):
    """The Galaxy (an R x C torus, both >= 3): two edge-disjoint Hamiltonian cycles x 2 links = 4 lanes."""
    return StreamConfig(cycles=torus_cycles(*shape), **kw)


def ring_stream(n, oneway=True, **kw):
    """A 1 x n ring (the QuietBox: n = 4): one cycle x 2 links; one-way lanes give 4 (G 4), bidirectional 2 (G 2)."""
    return StreamConfig(cycles=[[(0, c) for c in range(n)]], oneway=oneway, **kw)

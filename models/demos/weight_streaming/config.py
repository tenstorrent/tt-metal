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
from models.demos.weight_streaming.common import TILE_BYTES, torus_cycles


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
    lingbot_groups: bool = False
    matched: bool = False  # Match shared weights and fidelity. Use BF16 X and H at BFP8.
    score: str = "softmax"  # or "sigmoid"
    route_scale: float = 1.0  # the gate weights' factor after normalizing over the K picks (LingBot / DeepSeek: 2.5)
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
# Full K (GroupConfig.fk): owner (c, r < 4, pair p = 4 c + r < PAIRS) computes pair p over the whole K and applies
# SwiGLU itself; the down columns go to every core but the x hub (core 24) by GroupConfig.fk_downs, which balances each
# core's weight tiles (= its tile products a row: 2 KT a pair's gate/up, PAIRS a down column). x: 5 K blocks a row,
# fk_bk = ceil(KT / 5) tiles each but the last (fk_bkl = KT - 4 fk_bk): the x ring keeps fk_bk-tile slots, the last
# partly used. H 3840, I 640: blocks 24, owners 3 down columns, row 4 15.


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

    # ---- full K (fk): any KT, HT, PAIRS <= 24 on the 5 x 5 group
    @property
    def fk_nown(self):
        """owner rows: 4 (pair 4 c + r), or 5 when PAIRS > 20 (pair 5 c + r: every core but the x hub can own one)."""
        assert (
            self.PAIRS <= NR * NCOL - 1
        ), f"full K: {self.PAIRS} pairs past the group's 24 owners (a K split / bigger group)"
        return OWN_ROWS if self.PAIRS <= OWN_ROWS * NCOL else NR

    @property
    def fk_bk(self):
        """x block tiles (the x ring's slot a block)."""
        return -(-self.KT // NR)

    @property
    def fk_bkl(self):
        """the last x block's tiles."""
        return self.KT - (NR - 1) * self.fk_bk

    def fk_owner(self, j):
        """core j owns pair fk_nown c + r (rows 0 .. fk_nown - 1, the pairs in order)."""
        c, r, n = j // NR, j % NR, self.fk_nown
        return r < n and n * c + r < self.PAIRS

    def fk_downs(self):
        """[down columns of core j]: HT columns over every core but the x hub (core GC - 1), each column to the core
        whose weight tiles (2 KT an owner's gate/up + PAIRS a down column) stay the lowest (ties: the lower j)."""
        key = (self.KT, self.HT, self.PAIRS)
        if getattr(self, "_fk_downs_key", None) != key:
            load = [2 * self.KT if self.fk_owner(j) else 0 for j in range(self.GC)]
            dc = [0] * self.GC
            for _ in range(self.HT):
                j = min(range(self.GC - 1), key=lambda i: (load[i], i))
                dc[j] += 1
                load[j] += self.PAIRS
            self._fk_downs, self._fk_downs_key = dc, key
        return self._fk_downs

    def slice_tiles(self, j, CHT):
        """(gate/up tiles, padded, down tiles, padded) of core j's slice: each part padded to whole CHT-tile packets
        (zero tiles past the real ones)."""
        _, _, _, ksl, _, dc, _ = self.core_geom(j)
        gu, dn = ksl * self.gu_cols(j)[1], self.PAIRS * dc
        pad = lambda n: -(-n // CHT) * CHT
        return gu, pad(gu), dn, pad(dn)

    def row_geom(self, r):
        """(K offset, K tiles, down columns) of row r (the K split's)."""
        assert not self.fk, "full K: core_geom / fk_downs (per core)"
        big = 25
        return (big * r, big, 4) if r < OWN_ROWS else (OWN_ROWS * big, self.KT - OWN_ROWS * big, 8)

    def core_geom(self, j):
        """(c, r, K offset, K tiles, first down column, down columns, owner) of core j = 5 c + r."""
        c, r = j // NR, j % NR
        if self.fk:
            dcs = self.fk_downs()
            own = self.fk_owner(j)
            return c, r, 0, self.KT if own else 0, sum(dcs[:j]), dcs[j], own
        k0, ksl, dc = self.row_geom(r)
        ds = (self.PAIRS // NCOL * c + r) * dc if r < OWN_ROWS else OWN_ROWS * 4 * NCOL + dc * c
        return c, r, k0, ksl, ds, dc, r < OWN_ROWS

    def gu_cols(self, j):
        """(first interleaved gate/up column tile, columns) of core j's gate/up slice: K split its column's 4 pairs,
        full K its own pair (row 4 none)."""
        c, r = j // NR, j % NR
        if self.fk:
            return (2 * (self.fk_nown * c + r), 2) if self.fk_owner(j) else (0, 0)
        return NW * c, NW


def group_config(nexp, G, T, w_dt=ttnn.bfloat4_b, fidelity=None, fk=None, H=3840, I=640):
    """The layer's group geometry: G groups computing nexp experts (H x I) on T tokens a chip (an expert takes up to
    all T)."""
    import json
    import os

    gc = json.loads(os.environ.get("WS_GC", "{}"))  # (scratch sweeps: GroupConfig fields, e.g. WS_GC='{"dn_lag":5}')
    if fk is None:
        fk = os.environ.get("WS_FK") == "1"  # (full K: GroupConfig.fk)
    gc.setdefault("fk", fk)
    return GroupConfig(H=H, I=I, nexp=nexp, G=G, T=T, MMAX=T, w_dt=w_dt, fidelity=fidelity, **gc)


@dataclass
class StreamConfig:
    """The expert stream (stream.py): lanes, weight slots, the groups' rings and the core layout."""

    CHT: int = 20  # tiles a packet (20 x 576 B bfp4 = 11.5 KB): an owner's slice 10 gate/up + 4 down, row 4's 8 + 8
    replicas: str = ""  # "chip" holds all experts locally, "row" repeats the ring on each mesh row.
    striped: bool = False  # Partner lanes share the two physical links in each direction.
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
    # x gather reads in flight a core (0: a row tile's 32 token rows at once). Unbounded DRAM reads congest NOC1: on the
    # QuietBox 3 took the stream from 28.4 to 26.5 ms, and own_reads 2 a further ~0.2 (ring_stream's defaults)
    x_reads: int = 0
    x_ring: int = 6  # x ring rows (each row's K slice goes to the row's 5 cores)
    land_slots: int = 3  # landing slots an owner (rows of the column's 5 partials)
    part_ring: int = 2  # partial ring rows (CB 18)
    fold_lag: int = 2  # rows a fold runs behind its gate/up
    tilize_ahead: int = 9  # x rows tilized ahead (a core's own rows are 1 in 5)
    y_ring: int = 1  # result-row ring (CB 17) in down row tiles of 8 tiles (owners hold 2 a ring row, row 4 one)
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


def torus_stream(shape, **kw):
    """The Galaxy (an R x C torus, both >= 3): two edge-disjoint Hamiltonian cycles x 2 links = 4 lanes."""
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


L1_BANK = 1460288  # a Blackhole worker's L1 past the allocator base (B)
L1_SPARE = 48 * 1024  # (the stream's small buffers, words and alignment)


def fk_l1(cfg: GroupConfig, sc: StreamConfig):
    """A full-K group core's stream L1 (B): weight slots, x ring, h ring, CB 17, the static CBs."""
    from models.demos.weight_streaming.schedule import slot_types

    tb = lambda dt: TILE_BYTES[dt]
    slot = max(sum(cfg.slice_tiles(j, sc.CHT)[1::2]) for j in range(25))
    YDT = 15 * max(2, -(-8 * sc.y_ring // 15))
    yd = max(d * max(2, -(-YDT // d)) for d in cfg.fk_downs() if d)
    n = len(slot_types(sc.slots)) * slot * tb(cfg.w_dt) + sc.fk_x_ring * 5 * cfg.fk_bk * tb(cfg.x_dt)
    n += cfg.NS * cfg.PAIRS * tb(cfg.h_dt) + yd * tb(cfg.out_dt) + 2 * tb(cfg.h_dt)
    if not sc.fk_t4 or cfg.fk_nown == NR:  # (CB 7 / 8 static; fk_t4 aliases them into the rings unless row 4 owns)
        n += cfg.fk_bk * (sc.fk_xrm * tb(ttnn.bfloat16) + sc.fk_xst * tb(cfg.x_dt))
    return n + L1_SPARE


def fit_l1(cfg: GroupConfig, sc: StreamConfig):
    """sc for cfg's shape: the tilize on every core when row 4 owns pairs; then fitting a core's L1 (bigger H / I than
    3840 x 640): the x ring down to 2 rows, then the weight slots down to 2 (dropping "any" slots first), then the x
    staging; unchanged if it already fits."""
    if not cfg.fk:
        return sc
    if cfg.fk_nown == NR and sc.fk_t4:  # (row 4 owns pairs: it cannot also tilize for the group - LingBot QB 400G:
        sc = replace(sc, fk_t4=False)  # every core tilizing its share 8.82 ms, row 4 tilizing 10.85)
    while fk_l1(cfg, sc) > L1_BANK:
        sl = sc.slots.split(",")
        if sc.fk_x_ring > 2:
            sc = replace(sc, fk_x_ring=sc.fk_x_ring - 1)
        elif len(sl) > 2:
            i = max(i for i, t in enumerate(sl) if t == "any") if "any" in sl[1:] else len(sl) - 1
            sc = replace(sc, slots=",".join(sl[:i] + sl[i + 1 :]), keep=min(sc.keep, len(sl) - 2))
        elif (not sc.fk_t4 or cfg.fk_nown == NR) and sc.fk_xst > 2:
            sc = replace(sc, fk_xst=sc.fk_xst // 2)
        else:
            raise AssertionError(f"H {cfg.H}, I {cfg.I}: the group's L1 {fk_l1(cfg, sc)} B past {L1_BANK}")
    if (
        sc.fk_t4 and cfg.fk_nown < NR
    ):  # (row 4's CB 7 / 8 live in its x ring: tilized rows ahead as many as the ring leaves room for)
        xt, rm = TILE_BYTES[cfg.x_dt], TILE_BYTES[ttnn.bfloat16]
        xst = (sc.fk_x_ring * 5 * xt - sc.fk_xrm * rm) // xt
        assert xst >= 2, f"H {cfg.H}: row 4's x staging in a {sc.fk_x_ring}-row x ring"
        sc = replace(sc, fk_xst=min(sc.fk_xst, xst))
    return sc


def bfp8_stream(sc: StreamConfig):
    """sc for bfp8 weights (1088 B a tile, 1.89 x bfp4's): 10-tile packets (20 would pass the router's payload; 10 is
    the largest that fits and divides every core's slice) and 2 weight slots (4 x 320 bfp8 tiles do not fit a core's
    L1; 2 take 680 KB, about bfp4's 4). One-way lanes only: with 2 slots a bidirectional lane's schedule deadlocks
    (its smallest working spec is "d0,d1,any", 3 slots, about 180 KB more than a core has)."""
    assert sc.oneway, "bfp8 weights: one-way lanes only (2 slots)"
    return replace(sc, CHT=10, slots="d0,any", keep=0, sched_c=2 * sc.sched_c)

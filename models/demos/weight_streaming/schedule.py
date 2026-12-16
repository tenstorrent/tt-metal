# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The expert stream's static schedule, and the tables the stream kernels follow.

Lanes (lanes()): lane g is one Hamiltonian cycle of the mesh on one link. A bidirectional lane carries each of its
experts part of the way round in each direction; one-way lanes come in pairs on a (cycle, link), one a direction, every
expert all the way round. An expert is owned (held in DRAM) by one chip of its lane and forwarded cut-through, packet
by packet, by the group cores themselves into a weight slot of the next chip's same core. Every group core has K typed
weight slots (the same index on all 25 cores of a group; the layer runs 4: one for experts arriving on direction 0,
one on direction 1, one either, one any including the chip's own experts). A slot frees once its expert is computed
and forwarded on.

The schedule (lane_sched()) comes from a lock-step model of one lane (packet steps: the 25 cores move one packet each
over the link a step; P packets a slice, compute C steps, starting after the first GU packets) with a greedy policy -
passing experts take any allowed free slot of the next chip, an owner injects its next expert only while `keep` slots
stay free after it and no passing expert waits for its slots - and records per chip and slot the experts it holds in
order, and per chip the compute order. The device follows only these orders: a core sends occupant k of a slot into
the next chip's slot s' once that slot has freed its previous occupant (a credit), computes in the recorded order, and
frees a slot after its compute and forwarding. Every such wait is on an event earlier in the model's time, so no cycle
of waits can form (replay() checks it with random step costs).

make_tables() turns the schedule into the per-chip, per-group tables kernels/stream_reader.cpp follows."""

import random
from collections import deque

import torch

import ttnn
from models.demos.weight_streaming.common import snake
from models.demos.weight_streaming.config import GroupConfig, StreamConfig

ANY = frozenset({"d0", "d1", "own"})


TYPES = (frozenset({"d0"}), frozenset({"d1"}), ANY)


def slot_types(spec):
    """Slot types from a spec such as "d0,d1,d0d1,any": per slot the experts it takes (arriving on direction 0 /
    direction 1 / either, or any including the chip's own)."""
    names = {"d0": frozenset({"d0"}), "d1": frozenset({"d1"}), "d0d1": frozenset({"d0", "d1"}), "any": ANY}
    return tuple(names[x] for x in spec.split(","))


def lane_plan(N, E, spread=7, oneway=False):
    """Owner position on the cycle and hops on direction 0 (kf) for lane-local expert i; direction 1 covers the rest.
    oneway: every expert all N - 1 hops on direction 0 (direction 1 carries only credits)."""
    owners = [(i * spread + i // N) % N for i in range(E)]
    kf = [N - 1] * E if oneway else [N // 2 if i % 2 else (N - 1) // 2 for i in range(E)]
    return owners, kf


class Lane:
    def __init__(
        self, N, E, P=15, C=9, GU=10, keep=1, sched=None, prob=1.0, seed=0, types=TYPES, oneway=False, ovl=None
    ):
        self.N, self.E, self.P, self.C, self.GU, self.keep = N, E, P, C, GU, keep
        # cross-expert overlap (make_tables' bit 24): {(position, k)}: the k-th computed expert's slot frees only once
        # the (k + 1)-th has started - on the device its last downs run inside the next expert's first rows
        self.ovl = ovl or set()
        self.arr_t = {}  # (position, i) -> the step its gate / up packets were all in (overlap_plan)
        self.end_t = {}  # (position, i) -> the step its compute ended
        self.K = len(types)
        self.types = types
        self.owners, self.kf = lane_plan(N, E, oneway=oneway)
        self.sched, self.prob, self.rng = sched, prob, random.Random(seed)
        self.nxt = lambda x, d: (x + 1) % N if d == 0 else (x - 1) % N
        self.route = {}  # (i, position) -> (direction it arrives on, hops left after it)
        for i in range(E):
            o = self.owners[i]
            for d, n in ((0, self.kf[i]), (1, N - 1 - self.kf[i])):
                for h in range(1, n + 1):
                    self.route[(i, (o + (h if d == 0 else -h)) % N)] = (d, n - h)
        self.own_q = [deque(i for i in range(E) if self.owners[i] == x) for x in range(N)]
        self.slot = {(x, s): None for x in range(N) for s in range(self.K)}
        self.held = {(x, s): [] for x in range(N) for s in range(self.K)}
        self.order = {x: [] for x in range(N)}
        self.comp = {x: dict(end=-1, cur=None, tail=None) for x in range(N)}
        self.total, self.done, self.t, self.busy = N * E, 0, 0, 0

    def go(self):
        return self.prob >= 1.0 or self.rng.random() < self.prob

    def nexp_for(self, x, s):
        q = self.sched["held"][(x, s)]
        k = len(self.held[(x, s)])
        return q[k] if k < len(q) else None

    def fwd_dirs(self, i, x):
        if self.owners[i] == x:
            return [d for d, n in ((0, self.kf[i]), (1, self.N - 1 - self.kf[i])) if n > 0]
        d, rest = self.route[(i, x)]
        return [d] if rest > 0 else []

    def new(self, x, s, i):
        self.held[(x, s)].append(i)
        sl = dict(i=i, arr=0, fwd={d: 0 for d in self.fwd_dirs(i, x)}, computed=False, started=False, since=self.t)
        self.slot[(x, s)] = sl
        return sl

    def find(self, x, i):
        for s in range(self.K):
            sl = self.slot[(x, s)]
            if sl is not None and sl["i"] == i:
                return sl
        return None

    def step(self):
        N, K, P = self.N, self.K, self.P
        moved, wanting = False, set()
        for x in range(N):
            for d in (0, 1):
                y = self.nxt(x, d)
                cand = [
                    self.slot[(x, s)]
                    for s in range(K)
                    if self.slot[(x, s)] and d in self.slot[(x, s)]["fwd"] and self.slot[(x, s)]["fwd"][d] < P
                ]
                if not cand:
                    continue
                if self.sched is not None:
                    exp = {self.nexp_for(y, s) for s in range(K) if self.slot[(y, s)] is None}
                    exp |= {
                        self.slot[(y, s)]["i"] for s in range(K) if self.slot[(y, s)] and self.slot[(y, s)]["arr"] < P
                    }
                    cand = [c for c in cand if c["i"] in exp]
                    if not cand:
                        continue
                sl = min(cand, key=lambda c: c["since"])
                i = sl["i"]
                tgt = self.find(y, i)
                if tgt is None:
                    if self.sched is not None:
                        st = [s for s in range(K) if self.slot[(y, s)] is None and self.nexp_for(y, s) == i]
                    else:
                        st = [s for s in range(K) if self.slot[(y, s)] is None and f"d{d}" in self.types[s]]
                        wanting.add(y)
                    if not st or not self.go():
                        continue
                    tgt = self.new(y, st[0], i)
                u = sl["fwd"][d]
                if u < sl["arr"] and tgt["arr"] == u and self.go():
                    sl["fwd"][d] += 1
                    tgt["arr"] += 1
                    moved = True
                    self.busy += 1
        for x in range(N):
            if not self.own_q[x]:
                continue
            i = self.own_q[x][0]
            if self.sched is not None:
                st = [s for s in range(K) if self.slot[(x, s)] is None and self.nexp_for(x, s) == i]
            else:
                fr = [s for s in range(K) if self.slot[(x, s)] is None]
                st = [s for s in fr if "own" in self.types[s]] if (len(fr) > self.keep and x not in wanting) else []
            if not st or not self.go():
                continue
            self.own_q[x].popleft()
            self.new(x, st[0], i)["arr"] = P
            moved = True
        for (x, s), sl in self.slot.items():
            if sl and sl["arr"] >= self.GU and (x, sl["i"]) not in self.arr_t:
                self.arr_t[(x, sl["i"])] = self.t
        for x in range(N):
            c = self.comp[x]
            if self.t < c["end"]:
                continue
            if c["cur"] is not None:
                self.end_t[(x, c["cur"]["i"])] = self.t
                k = len(self.order[x]) - 1
                if (x, k) in self.ovl and k + 1 < self.E:
                    c["tail"] = c["cur"]  # (its slot frees when the next expert starts)
                else:
                    c["cur"]["computed"] = True
                    self.done += 1
                c["cur"] = None
                moved = True
            cands = [self.slot[(x, s)] for s in range(K) if self.slot[(x, s)]]
            if self.sched is not None:
                k = len(self.order[x])
                if k >= len(self.sched["order"][x]):
                    continue
                cands = [c_ for c_ in cands if c_["i"] == self.sched["order"][x][k]]
            cands = [c_ for c_ in cands if not c_["started"] and c_["arr"] >= self.GU]
            if not cands or not self.go():
                continue
            if self.sched is None:
                key = lambda c_: (any(v < P for v in c_["fwd"].values()), c_["since"])
            else:
                key = lambda c_: c_["since"]
            sl = min(cands, key=key)
            if c["tail"] is not None:
                c["tail"]["computed"] = True
                c["tail"] = None
                self.done += 1
            sl["started"] = True
            self.order[x].append(sl["i"])
            c["cur"], c["end"] = sl, self.t + self.C
            moved = True
        for key_, sl in self.slot.items():
            if sl and sl["computed"] and sl["arr"] == P and all(v == P for v in sl["fwd"].values()):
                self.slot[key_] = None
                moved = True
        self.t += 1
        return moved

    def run(self, limit=10**7, stall=50000):
        idle = 0
        while self.done < self.total and self.t < limit:
            if self.step():
                idle = 0
            else:
                idle += 1
                if idle > stall:
                    return False
        return self.done >= self.total


def lane_sched(N, E, **kw):
    """The static schedule of one lane: dict(held={(position, slot): [i, ...]}, order={position: [i, ...]}, owners,
    kf, steps, util (compute share of the model's time))."""
    m = Lane(N, E, **kw)
    assert m.run(stall=5000), "lane model stuck"
    return dict(
        held={k: list(v) for k, v in m.held.items()},
        order={k: list(v) for k, v in m.order.items()},
        owners=m.owners,
        kf=m.kf,
        steps=m.t,
        util=E * 7 / m.t,
    )


def replay(N, E, sch, seed=0, prob=0.6, **kw):
    """Run a schedule with random step costs (and its cross-expert overlap, sch["ovl"]); True if it completes (no
    deadlock)."""
    kw.setdefault("ovl", sch.get("ovl"))
    r = Lane(N, E, sched=sch, prob=prob, seed=seed, **kw)
    return r.run(stall=200000), E * 7 / (r.t * prob)


KIND_OWN, KIND_D0, KIND_D1 = 1, 2, 3  # (an occupant's kind in the slot tables: own expert, from direction 0 / 1)


def lanes(shape, sc: StreamConfig):
    """Lane g: (cycle as a list of mesh coordinates, link index); direction 0 follows the list, 1 goes back. One-way
    lanes: each (cycle, link) twice, the second on the reversed cycle. sc.subcycles: (the list of sub-cycles, link
    index) - every sub-cycle carries the lane, lane_cycles() lists them."""
    R, Cn = shape
    every = sorted((r, c) for r in range(R) for c in range(Cn))
    rev = lambda c: [c[0]] + c[1:][::-1]  # (the same cycle the other way round)
    if sc.subcycles:
        subs = [list(c) for c in sc.cycles]
        assert sorted(x for c in subs for x in c) == every, "the sub-cycles cover every chip once"
        assert len({len(c) for c in subs}) == 1, "sub-cycles of one length"
        if sc.oneway:
            return [(s, link) for link in range(sc.NL) for s in (subs, [rev(c) for c in subs])]
        return [(subs, link) for link in range(sc.NL)]
    cycles = [list(c) for c in (sc.cycles or [snake(shape)])]
    out = []
    for cyc in cycles:
        assert sorted(cyc) == every, "a cycle visits every chip once"
        for link in range(sc.NL):
            out += [(cyc, link), (rev(cyc), link)] if sc.oneway else [(cyc, link)]
    return out


def lane_cycles(lane):
    """The cycles of a lane: one, or its sub-cycles."""
    return lane[0] if isinstance(lane[0][0], list) else [lane[0]]


def local_weights(ln):
    """A singleton cycle needs neither forwarding nor fabric muxes, even on a multi-chip mesh."""
    size = len(lane_cycles(ln[0])[0])
    if size == 2:
        raise ValueError("weight forwarding needs cycles of at least three chips")
    return size == 1


def slot_packets(cfg: GroupConfig, sc: StreamConfig):
    """(gate / up packets, packets) a slot as the schedule model times it: 2 KT gate/up tiles and an owner's PAIRS x
    DCOLS down tiles (5 x 5 groups: 12 / 16 packets; the cores' slices are 10 + 4 (owners) and 8 + 8 (row 4) packets,
    the model's 16 is the larger one's)."""
    WGU, WDN = 2 * cfg.KT, cfg.PAIRS * (cfg.row_geom(0)[2] if cfg.fk else cfg.DCOLS)  # (full K: an owner's 12 + 3)
    assert WGU % sc.CHT == 0 and WDN % sc.CHT == 0
    return WGU // sc.CHT, (WGU + WDN) // sc.CHT


def overlap_plan(N, E, sch, seeds=8, **kw):
    """The boundaries a core may run across without draining (cross-expert overlap: the next expert's gate / up starts
    while the last downs of this one are still to run, so this one's slot frees only once the next has started).
    Candidates: the next expert in another slot. Kept only if the deterministic model and `seeds` random replays all
    complete with them; else the stricter rule (the next expert's gate / up already in, in the model, when this one's
    compute ended), else none. WS_XOVL=0: none."""
    import os

    if os.environ.get("WS_XOVL", "1") == "0":
        return set()
    where = {(x, i): s for (x, s), lst in sch["held"].items() for i in lst}
    order = sch["order"]
    cand = {(x, k) for x in range(N) for k in range(E - 1) if where[(x, order[x][k + 1])] != where[(x, order[x][k])]}

    def ok(ov):
        m = Lane(N, E, sched=sch, ovl=ov, **kw)
        if not m.run(stall=200000):
            return False, m
        return all(replay(N, E, sch, seed=sd, ovl=ov, **kw)[0] for sd in range(seeds)), m

    good, m = ok(cand)
    if good:
        return cand
    base = Lane(N, E, sched=sch, **kw)
    assert base.run(stall=200000)
    strict = {
        (x, k)
        for (x, k) in cand
        if base.arr_t.get((x, order[x][k + 1]), 10**9) <= base.end_t.get((x, order[x][k]), -1)
    }
    return strict if ok(strict)[0] else set()


def schedule(N, E, cfg: GroupConfig, sc: StreamConfig):
    GU, P = slot_packets(cfg, sc)
    kw = dict(P=P, GU=GU, C=sc.sched_c, keep=sc.keep, types=slot_types(sc.slots), oneway=sc.oneway)
    sch = lane_sched(N, E, **kw)
    sch["ovl"] = overlap_plan(N, E, sch, **kw)
    return sch


def make_tables(shape, cfg: GroupConfig, sc: StreamConfig):
    """Per chip and group the table of kernels/stream_reader.cpp, and per chip its own experts (global ids, in the order
    of their local index in the chip's slices tensor). Lane g holds the experts e = i G + g (lane-local i)."""
    R, Cn = shape
    G = cfg.G
    ln = lanes(shape, sc)
    assert len(ln) >= G, f"{len(ln)} lanes for {G} groups"
    assert cfg.nexp % G == 0
    E = cfg.nexp // G
    N = len(lane_cycles(ln[0])[0])  # (positions on a cycle; R Cn, or a sub-cycle's length)
    sch = schedule(N, E, cfg, sc)
    K = len(slot_types(sc.slots))
    assert K <= 7 and 1 + 2 * K <= 16, "3-bit slot fields, header below word 16"
    owners, kf = sch["owners"], sch["kf"]
    TLW = -(-(16 + 5 * E) // 16) * 16  # words a table (64 B multiple)
    NX = R * Cn
    tabs = torch.zeros(NX, G, TLW, dtype=torch.int64)
    own = [[] for _ in range(NX)]  # chip -> [(g, i)]
    meta = {}
    for g in range(G):
        for cyc in lane_cycles(ln[g]):
            chip_at = [r * Cn + c for r, c in cyc]
            for pos in range(N):
                for i in range(E):
                    if owners[i] == pos:
                        own[chip_at[pos]].append((g, i))
    own = [sorted(o) for o in own]
    own_idx = {(X, g, i): k for X in range(NX) for k, (g, i) in enumerate(own[X])}

    def arrives(i, pos):
        """(kind, directions it goes on from pos) of lane-local expert i at position pos."""
        o = owners[i]
        if o == pos:
            return KIND_OWN, [d for d, n in ((0, kf[i]), (1, N - 1 - kf[i])) if n > 0]
        h0 = (pos - o) % N  # hops on direction 0
        if 1 <= h0 <= kf[i]:
            return KIND_D0, [0] if h0 < kf[i] else []
        h1 = (o - pos) % N
        assert 1 <= h1 <= N - 1 - kf[i]
        return KIND_D1, [1] if h1 < N - 1 - kf[i] else []

    where = {}  # (pos, i) -> (slot, occupant index)
    for (pos, s), lst in sch["held"].items():
        for k, i in enumerate(lst):
            assert (pos, i) not in where, "an expert is held once a chip"
            where[(pos, i)] = (s, k)
    for g, cyc in [(g, cyc) for g in range(G) for cyc in lane_cycles(ln[g])]:
        chip_at = [r * Cn + c for r, c in cyc]
        for pos in range(N):
            X = chip_at[pos]
            t = tabs[X, g]
            t[0] = E
            off = 16 + E
            for s in range(K):
                lst = sch["held"][(pos, s)]
                t[1 + s] = len(lst)
                t[1 + K + s] = off
                for k, i in enumerate(lst):
                    kind, dirs = arrives(i, pos)
                    nxt = 0
                    if k + 1 < len(lst):
                        nkind = arrives(lst[k + 1], pos)[0]
                        nxt = 1 if nkind == KIND_OWN else (2 if nkind == KIND_D0 else 3)
                    w0 = (i * G + g) | kind << 16 | sum(1 << d for d in dirs) << 18 | nxt << 20
                    w = [w0, 0, 0, own_idx.get((X, g, i), 0) if kind == KIND_OWN else 0]
                    for d in dirs:
                        y = (pos + 1) % N if d == 0 else (pos - 1) % N
                        s2, k2 = where[(y, i)]
                        assert arrives(i, y)[0] == (KIND_D0 if d == 0 else KIND_D1)
                        w[1 + d] = s2 | k2 << 3
                    t[off + 4 * k : off + 4 * k + 4] = torch.tensor(w)
                off += 4 * len(lst)
            assert off <= TLW
            order = sch["order"][pos]
            assert sorted(order) == list(range(E)), "every expert computed once a chip"
            for n, i in enumerate(order):
                ov = n > 0 and (pos, n - 1) in sch["ovl"]  # (stream_compute.cpp: no drain before expert n)
                t[16 + n] = (i * G + g) | where[(pos, i)][0] << 16 | int(ov) << 24
            meta[(X, g)] = dict(pos=pos, order=[i * G + g for i in order])
    return dict(tabs=tabs, TLW=TLW, own=[[i * G + g for g, i in o] for o in own], meta=meta, sch=sch, E=E, K=K)


def tables_tensor(mesh, tabs):
    N, G, TLW = tabs.shape
    return ttnn.from_torch(
        tabs.reshape(N * G, TLW).to(torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )

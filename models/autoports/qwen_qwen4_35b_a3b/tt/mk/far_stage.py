# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""qmk stage "fabric_ar" inside an MkBuilder program (tt/mk/builder.py): the in-program all-reduce (sum over the 4
chips of the 1x4 mesh) of a [B, 2048] bf16 partial, as a builder Stage. Kernels: kernels/stages/fabric_ar.hpp (shared
helpers) + kernels/stages/far_mk.hpp (lane BRISC / NCRISC / TRISC, builder mode) + kernels/stages/far_mv.hpp (the
producing matvec's output mover, a test sink). Contract: doc/MK_DESIGN.md "Fabric all-reduce stage". The standalone
harness (its own program, no builder) is tt/mk/fabric_ar.py.

    ar = FabricAllReduceStage("ar_o", ArOut([consumer_core], result_buf, sem_key="res"))
    b.add(FarMatvec("o_proj", w_per_chip, xfeed, ar))   # its readers write the partial straight into the lanes
    b.add(ar)                                          # consumers: sem_wait_ge(sem("res"), ar.out.targets[core])
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

import ttnn

from .builder import Call, Stage
from .fabric_ar import TB, WORD, l1_shards

MK_SYNC_WORDS = 64  # far_mk.hpp
from .matvec import Matvec, OutL1

DEFAULT_LANES = ((10, 8), (10, 9))  # outside the reader rectangles, at the end of the free-core order
_SYNC: dict = {}


def far_sync(mesh, lanes):
    """the persistent sync block of these lane cores (1 KB per lane, zeroed once, shared by EVERY program that runs
    an all-reduce stage on them: its counters are monotonic across programs, launches and trace replays)"""
    key = (id(mesh), tuple(lanes))
    if key not in _SYNC:
        _SYNC[key] = l1_shards(mesh, lanes, MK_SYNC_WORDS * WORD)
    return _SYNC[key]


class Geometry:
    """packed layout of the [B, 2048] partial for `lanes` lanes and schedule sched (0 mcast, 1 rs)"""

    def __init__(self, batch: int, lanes: int, sched: int):
        self.brows = batch if batch <= 16 else 32
        self.v = TB if self.brows >= 32 else 64 * self.brows  # packed bytes per column tile
        self.g = 4 if sched == 1 else 1  # segments
        self.s = 64 // self.g  # tiles per segment
        self.qt = self.s // lanes  # tiles per lane per segment
        self.qp = self.qt * self.v // TB  # pages per lane per segment
        self.pt = self.g * self.qp  # pages per lane
        if self.qp * TB != self.qt * self.v or self.qp == 0:
            raise ValueError(f"batch {batch}, {lanes} lanes, schedule {sched}: segments are not whole pages")


@dataclass
class ArOut:
    """where the all-reduce result goes: the full packed result [64 tiles x V bytes] (tile n at n * V; B <= 16: its B
    face-0 rows then its B face-1 rows, V = 64 B; B > 16: the whole [32, 32] bf16 tile) lands at `addr` on every
    core, then semaphore `sem_key` += 1 per lane (cumulative target per core in .targets after setup). mcast: one
    multicast per lane to the cores' bounding rectangle (they must fill it), else one unicast per core."""

    cores: list
    addr: object  # int or a tensor (its buffer address)
    sem_key: object = "far_res"
    mcast: bool = False
    targets: dict = field(default_factory=dict)


class _CoreProducer:
    """FabricAllReduceStage(producers=...): the producer side's targets (no stage of its own)"""

    def __init__(self):
        self.out = ArOut([], 0)


class FabricAllReduceStage(Stage):
    """One all-reduce of a [B, 2048] bf16 partial produced by a FarMatvec, result to `out` (ArOut).

    sched: "mcast" (one fabric round, every chip reduces everything), "rs" (reduce-scatter + all-gather: two rounds,
    1/4 of the reduction, less link traffic), "auto" (rs for B >= 8). Every all-reduce stage of every program must use
    the same lanes (shared persistent counters). The mesh must be opened with tt/mk/mesh.py (FABRIC_2D_TORUS_X + the
    1x4 descriptor)."""

    headers = ("stages/fabric_ar.hpp", "stages/far_mk.hpp")

    def __init__(self, name, out: ArOut, *, lanes=DEFAULT_LANES, sched="auto", nbuf: int | None = None,
                 pkt_tiles: int = 2, grp: int = 4, producers=None):  # fmt: skip
        self.name, self.out = name, out
        self.lanes = [tuple(l) for l in lanes]
        self.L = len(self.lanes)
        assert self.L in (1, 2)
        self.sched_req, self.nbuf_req, self.pkt_tiles, self.grp = sched, nbuf, pkt_tiles, grp
        self.src = None  # the producing FarMatvec
        # producers (optional): the partial is written by these cores' own kernels instead of a FarMatvec (e.g. the
        # branch-sharded GR glue): each writes the packed rows of its column tiles into the lanes' CB_OWN (address in
        # its "far_addr" semaphore once per launch; offsets as far_mv_io: producer_consts()), then adds 1 to "far_own"
        # on every lane (target: len(producers) per all-reduce)
        self.producers = [tuple(c) for c in producers] if producers is not None else None

    def setup(self, b):
        st = b.state.setdefault("far", dict(stages=[], lanes=self.lanes))
        if st["lanes"] != self.lanes:
            raise ValueError("every all-reduce stage of a program uses the same lanes")
        for l in self.lanes:
            if l in b.rect_cores:
                raise ValueError(f"{self.name}: lane {l} inside the reader rectangles")
        if "far_lanes" not in b.roles:
            b.role("far_lanes", self.lanes)
        sched = self.sched_req
        if sched == "auto":
            sched = "rs" if b.batch >= 8 else "mcast"
        self.sched = {"mcast": 0, "rs": 1}[sched]
        self.geom = gm = Geometry(b.batch, self.L, self.sched)
        # full tiles (16 rows for B <= 16, 32 above) or tiny [TR, 32] tiles with TR >= B (faces [TR, 16])
        if not (b.tr == (16 if gm.brows <= 16 else 32) or gm.brows <= b.tr <= 16):
            raise ValueError(f"tile rows {b.tr} vs batch {b.batch}")
        self.nbuf = self.nbuf_req or (1 if self.sched == 1 or gm.pt > 16 else 2)
        self.pkt = min(self.pkt_tiles, gm.qp)
        lanes = self.lanes
        self.cb_l = [b.cb(("far_land", q), lanes, "bf16", self.nbuf * gm.qp) for q in range(4)]
        # rs: the 2-hop round-1 landing per source (far_mk.hpp MkCbs::cb)
        self.cb_x = (
            [b.cb(("far_x", q), lanes, "bf16", self.nbuf * gm.qp) for q in range(4)] if self.sched == 1 else self.cb_l
        )
        self.cb_own = b.cb("far_own", lanes, "bf16", gm.pt)
        self.cb_red = b.cb("far_red", lanes, "bf16", gm.qp)
        self.cb_res = b.cb("far_res", lanes, "bf16", gm.pt if self.sched == 1 else 1)
        for key, n in ((("far_land", 0), self.nbuf * gm.qp), ("far_own", gm.pt), ("far_red", gm.qp)):
            if b.cb_reqs[key]["pages"] != n:
                raise ValueError("all-reduce stages of one program need the same batch / schedule")
        self.own_sem = b.sem("far_own", lanes)
        self.fab_sems = [[b.sem(("far_fab", d, k), lanes) for k in range(2)] for d in range(2)]
        self.addr_sem = b.sem("far_addr", b.rect_cores)
        o = self.out
        self.csem = b.sem(o.sem_key, o.cores)
        o.targets = {tuple(c): b.sem_add(o.sem_key, c, self.L) for c in o.cores}
        self.sync = far_sync(b.mesh, lanes)
        st["stages"].append(self)
        if self.producers is not None:
            if self.src is not None:
                raise ValueError(f"{self.name}: producers and a FarMatvec")
            self.addr_sem_p = b.sem(("far_addr_p", self.name), self.producers)
            src = _CoreProducer()
            for l in lanes:
                src.out.targets[l] = b.sem_add("far_own", l, len(self.producers))
            self.src = src

    def producer_consts(self, b) -> dict:
        """the packing constants a producer core needs (far_mv_io's): tile n of the partial goes to lane h = (n % S) //
        QT at CB_OWN + ((n // S) QT + n % S % QT) V: BROWS valid rows (32: the whole tile), V bytes per tile"""
        gm = self.geom
        return dict(FAR_LANES=self.L, FAR_BROWS=gm.brows, FAR_V=gm.v, FAR_S=gm.s, FAR_QT=gm.qt,
                    FAR_ADDR_SEM=self.addr_sem_p, FAR_OWN_SEM=self.own_sem)  # fmt: skip

    def lane_xy(self, b) -> list:
        return [u for l in self.lanes for u in b.noc_xy(l)]

    def finalize(self, b):
        if self.src is None:
            raise ValueError(f"{self.name}: no producer (FarMatvec(..., ar=this))")
        st = b.state["far"]["stages"]
        k, K = st.index(self), len(st)
        self.first, self.last, self.defer = k == 0, k == K - 1, k + self.nbuf >= K
        self.own_target = self.src.out.targets[self.lanes[0]]

    def tensors(self):
        out = [self.sync]
        if hasattr(self.out.addr, "buffer_address"):
            out.append(self.out.addr)
        return out

    # ---- runtime args ---------------------------------------------------------------------------------------------
    @staticmethod
    def topology(b):
        return b.state.get("far_topology", "torus")

    def _route(self, b, chip):
        mesh = b.mesh
        W = int(mesh.shape[1])
        node = lambda c: mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, c % W))  # noqa: E731
        me, east, west = node(chip), node(chip + 1), node(chip - 1)
        rng_e, rng_w = (2, 1) if self.topology(b) == "torus" else (W - 1 - chip, chip)
        route = [rng_e, east.chip_id, int(east.mesh_id), 0, rng_w, west.chip_id, int(west.mesh_id), 1]
        return me, east, west, rng_e, rng_w, route, node(chip + 2).chip_id

    def _conn_args(self, b, me, nb, h, core, d):
        """fabric connection args of (core, direction d), its 2 semaphores pinned to the ids this stage reserved"""
        ids = self.fab_sems[d]
        pd = ttnn.ProgramDescriptor()
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*core), ttnn.CoreCoord(*core))])
        pd.semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cr, initial_value=0) for i in range(16)
                         if i not in ids]  # fmt: skip
        args = list(ttnn.setup_fabric_connection(b.mesh, me, nb, h, pd, ttnn.CoreCoord(*core)))
        got = sorted(int(s.id) for s in list(pd.semaphores)[-2:])
        if got != sorted(ids):
            raise RuntimeError(f"fabric connection semaphores {got} != reserved {ids}")
        return args

    def calls(self, b):
        gm = self.geom
        sync = self.sync.buffer_address()
        # the producers' rectangles (CB_OWN address publish): the reader rectangles (FarMatvec) or one per producer core
        prects = b.readers.rects if self.producers is None else [(x, y, x, y) for x, y in self.producers]
        consts = dict(SCHED=self.sched, QP=gm.qp, PT=gm.pt, G=gm.g, S=gm.s, QT=gm.qt, V=gm.v, NBUF=self.nbuf,
                      PKT_T=self.pkt, GRP=self.grp, CB_OWN=self.cb_own, CB_L0=self.cb_l[0], CB_L1=self.cb_l[1],
                      CB_L2=self.cb_l[2], CB_L3=self.cb_l[3], CB_X0=self.cb_x[0], CB_X1=self.cb_x[1],
                      CB_X2=self.cb_x[2], CB_X3=self.cb_x[3], CB_RED=self.cb_red, CB_RES=self.cb_res,
                      OWN_SEM=self.own_sem, OWN_TARGET=self.own_target, FIRST=int(self.first), LAST=int(self.last),
                      DEFER=int(self.defer), CSEM=self.csem, NRECT=len(prects),
                      ADDR_SEM=self.addr_sem if self.producers is None else self.addr_sem_p,
                      PUB=int(self.first or self.producers is not None),
                      HW_A=self.cb_own, HW_B=self.cb_l[0], HW_OUT=self.cb_red)  # fmt: skip
        if self.sched == 1 and self.topology(b) != "torus":
            raise ValueError("the rs schedule needs the torus fabric")

        def rt_b(chip, core):
            h = self.lanes.index(core)
            me, east, west, rng_e, rng_w, route, dev2 = self._route(b, chip)
            args = [sync, chip] + route + [*b.noc_xy(core), dev2]
            if self.first:
                if rng_e:
                    args += self._conn_args(b, me, east, h, core, 0)
                if rng_w:
                    args += self._conn_args(b, me, west, h, core, 1)
            return args

        rects = []
        for x0, y0, x1, y1 in prects:
            a, c = b.noc_xy((x0, y0)), b.noc_xy((x1, y1))
            rects += [a[0], a[1], c[0], c[1], (x1 - x0 + 1) * (y1 - y0 + 1)]
        o = self.out
        addr = o.addr.buffer_address() if hasattr(o.addr, "buffer_address") else int(o.addr)
        if o.mcast:
            xs = [x for x, _ in o.cores]
            ys = [y for _, y in o.cores]
            lo, hi = b.noc_xy((min(xs), min(ys))), b.noc_xy((max(xs), max(ys)))
            n = (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)
            if n != len(set(o.cores)):
                raise ValueError(f"{self.name}: multicast consumers must fill their rectangle")
            ents, n_cons = [lo[0], lo[1], hi[0], hi[1], n, addr], 1
        else:
            ents = []
            for c in o.cores:
                xy = b.noc_xy(c)
                ents += [xy[0], xy[1], xy[0], xy[1], 0, addr]
            n_cons = len(o.cores)

        def rt_n(chip, core):
            return [sync, chip, self.lanes.index(core)] + rects + [n_cons] + ents

        return [
            Call("far_lanes", "br", "far_send", consts, rt=rt_b),
            Call("far_lanes", "nc", "far_recv", consts, rt=rt_n),
            Call("far_lanes", "tr", "far_reduce", consts, rt=lambda chip, core: [sync, chip]),
        ]

    # ---- host side -------------------------------------------------------------------------------------------------
    def unpack(self, words: torch.Tensor, batch: int) -> torch.Tensor:
        """the packed result (int32 words, 64 * V bytes) -> [B, 2048] float"""
        gm = self.geom
        u16 = words.reshape(-1).to(torch.int32).contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        f = (u16 << 16).view(torch.float32).reshape(64, gm.v // 2)
        out = torch.zeros(batch, 2048)
        for n in range(64):
            t = f[n]
            if gm.brows >= 32:
                fc = t.reshape(4, 16, 16)
                full = torch.cat([torch.cat([fc[0], fc[1]], 1), torch.cat([fc[2], fc[3]], 1)], 0)
                out[:, n * 32 : n * 32 + 32] = full[:batch]
            else:
                rows = t.reshape(2, gm.brows, 16)
                out[:, n * 32 : n * 32 + 16] = rows[0, :batch]
                out[:, n * 32 + 16 : n * 32 + 32] = rows[1, :batch]
        return out


class FarMatvec(Matvec):
    """A matvec whose output is the partial of all-reduce `ar` (N = 2048, bf16): each reader writes the packed rows of
    its output tiles straight into the lanes' CB_OWN (kernels/stages/far_mv.hpp far_mv_io) and signals the lanes."""

    def __init__(self, name, w, xfeed, ar: FabricAllReduceStage, **kw):
        if "out" in kw or kw.get("out_dtype", "bf16") != "bf16":
            raise ValueError("FarMatvec: the output is the all-reduce (bf16)")
        kw.pop("out_dtype", None)
        super().__init__(name, w, xfeed, out=OutL1(list(ar.lanes), 0, "far_own"), out_dtype="bf16", **kw)
        if ar.src is not None:
            raise ValueError(f"{ar.name} already has a producer")
        self.ar = ar
        ar.src = self
        self.headers = ("stages/matvec.hpp", "stages/far_mv.hpp")

    def setup(self, b):
        super().setup(b)
        if self.N != 2048:
            raise ValueError(f"{self.name}: N = {self.N}, the all-reduce takes [B, 2048]")
        self.addr_sem = b.sem("far_addr", b.rect_cores)

    def calls(self, b):
        out = []
        lane_xy = [u for l in self.ar.lanes for u in b.noc_xy(l)]
        for c in super().calls(b):
            if c.risc != "nc":
                out.append(c)
                continue
            gm = self.ar.geom
            consts = dict(c.consts, LANES=self.ar.L, BROWS=gm.brows, V=gm.v, S=gm.s, QT=gm.qt, ADDR_SEM=self.addr_sem,
                          FACE1=32 * min(b.tr, 16))  # fmt: skip

            def rt(chip, core, base=c.rt):
                return list(base(chip, core))[:7] + lane_xy

            out.append(Call(c.role, "nc", "far_mv_io", consts, rt=rt, ct=[]))
        return out


class FarSink(Stage):
    """test consumer: waits for the all-reduce result on `core` (NCRISC), marks the time"""

    headers = ("stages/far_mv.hpp",)

    def __init__(self, name, ar: FabricAllReduceStage, core):
        self.name, self.ar, self.core = name, ar, tuple(core)

    def setup(self, b):
        self.role = f"sink_{self.core[0]}_{self.core[1]}"
        if self.role not in b.roles:
            b.role(self.role, [self.core])
        self.sem = b.sem(self.ar.out.sem_key, self.ar.out.cores)

    def calls(self, b):
        return [Call(self.role, "nc", "far_sink", dict(SEM=self.sem, TARGET=self.ar.out.targets[self.core]))]

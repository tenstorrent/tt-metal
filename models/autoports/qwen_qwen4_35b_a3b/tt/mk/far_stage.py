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

import os
from dataclasses import dataclass, field

import torch

import ttnn

from .builder import DEFAULT_RPB, Call, Stage
from .fabric_ar import TB, WORD, l1_shards

MK_SYNC_WORDS = 64  # far_mk.hpp
I32_BIAS = 0x4B000000  # far_mk.hpp sum4_i32: dtype "i32" word = value + I32_BIAS (value < 2^23)
I32_RES = (4 * I32_BIAS) & 0xFFFFFFFF  # result word = I32_RES + sum
from .matvec import Matvec, OutL1

DEFAULT_LANES = ((10, 8), (10, 9))  # outside the reader rectangles, at the end of the free-core order
if DEFAULT_RPB >= 4:  # rpb 4 reader rectangles cover column 10 (QMK_RPB, builder.DEFAULT_RPB)
    DEFAULT_LANES = ((6, 8), (6, 9))
_SYNC: dict = {}


def far_sync(mesh, lanes):
    """the persistent sync block of these lane cores (1 KB per lane, zeroed once, shared by EVERY program that runs
    an all-reduce stage on them: its counters are monotonic across programs, launches and trace replays)"""
    key = (id(mesh), tuple(lanes))
    t = _SYNC.get(key)
    if t is not None and not t.is_allocated():
        # freed under the dict (decode buckets: a block freed by a park or a program's L1 release): a fresh zeroed
        # block, never the freed address another tensor may own now
        print(f"[far_sync] lanes {tuple(lanes)[:2]}..: cached sync block was freed, new block", flush=True)
        t = None
    if t is None:
        _SYNC[key] = l1_shards(mesh, lanes, MK_SYNC_WORDS * WORD)
    return _SYNC[key]


def auto_sched(batch: int) -> str:
    """the all-reduce schedule of a batch: rs from B 8, else mcast; QMK_AR_SCHED=rs / mcast forces it (decode buckets:
    a smaller stack summing in the same order as the B 8 stack)"""
    env = os.environ.get("QMK_AR_SCHED")
    if env in ("rs", "mcast"):
        return env
    return "rs" if batch >= 8 else "mcast"


class Geometry:
    """packed layout of the [B, 2048] partial for `lanes` lanes and schedule sched (0 mcast, 1 rs).
    Optional (additive): ntiles column tiles instead of 64, rows packed rows per tile instead of B (e.g. the consumer's
    tiny tile rows: the packed tile is then that [rows, 32] tile's image), dtype "fp32" (fp32 pages of 4096 B; the last
    page of a lane may be padding)"""

    def __init__(self, batch: int, lanes: int, sched: int, ntiles: int = 64, rows: int | None = None,
                 dtype: str = "bf16"):  # fmt: skip
        self.brows = rows if rows is not None else (batch if batch <= 16 else 32)
        self.f32 = dtype == "fp32"
        self.pb = 2 * TB if self.f32 else TB  # CB page bytes
        if self.f32:
            self.v = 128 * self.brows  # an fp32 [brows, 32] tile image
        else:
            self.v = TB if self.brows >= 32 else 64 * self.brows  # packed bytes per column tile
        self.g = 4 if sched == 1 else 1  # segments
        self.s = ntiles // self.g  # tiles per segment
        self.qt = self.s // lanes  # tiles per lane per segment
        if self.qt * lanes * self.g != ntiles:
            raise ValueError(f"{ntiles} tiles over {lanes} lanes x {self.g} segments")
        self.resb = self.qt * self.v  # result bytes per lane per segment
        self.qp = -(-self.resb // self.pb) if self.f32 else self.qt * self.v // TB  # pages per lane per segment
        self.pt = self.g * self.qp  # pages per lane
        if not self.f32 and (self.qp * TB != self.qt * self.v or self.qp == 0):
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
    # additive: nodata = the cores get only the semaphore; rects (logical (x0, y0, x1, y1)) get only the data, at
    # rect_addr, one multicast per rectangle (e.g. the readers' x landing; a core in `cores` then sets their epoch)
    nodata: bool = False
    rects: list = field(default_factory=list)
    rect_addr: object = 0
    # additive: slice_t > 0 = core k of `cores` gets only result tiles [k slice_t, (k + 1) slice_t) (at their usual
    # offsets; e.g. the GR glue cores, which read only their own T tiles): 1/len(cores) of the NoC writes (bf16 only)
    slice_t: int = 0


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
                 pkt_tiles: int = 2, grp: int = 4, producers=None, dtype: str = "bf16", ntiles: int = 64,
                 rows: int | None = None, skippable: bool = False):  # fmt: skip
        self.name, self.out = name, out
        # skippable (core producers, the program's leading all-reduces only; the QSA split's exchanges): every launch
        # one producer adds 1 (run) / 2 (skip all of them) to the lanes' "far_xskip" semaphore (far_mk.hpp C::SKIP)
        self.skippable = skippable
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
        # dtype "fp32" (core producers only): an fp32 all-reduce (fp32 sum, no rounding) of ntiles column tiles of
        # `rows` packed rows each (its own CBs, nbuf 1 for every all-reduce of the program); ntiles / rows: Geometry
        # dtype "i32" (core producers only): as "fp32" (same CBs / geometry / packets) but the lane sums the 4 words as
        # uint32 (mod 2^32, exact, order-free): producers send v + I32_BIAS (a normal fp32 bit pattern, so no unpack /
        # pack path can flush it), the result is sum + 4 I32_BIAS (mod 2^32) = 0x2C000000 + sum (normal for sum < 2^23).
        # A gather: one chip sends BIAS + v in its own words, the others BIAS + 0.
        self.i32 = dtype == "i32"
        if self.i32:
            dtype = "fp32"
        self.dtype, self.ntiles, self.rows = dtype, ntiles, rows
        if dtype == "fp32" and producers is None:
            raise ValueError("the fp32 all-reduce takes core producers")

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
            sched = auto_sched(b.batch)
        self.sched = {"mcast": 0, "rs": 1}[sched]
        self.geom = gm = Geometry(b.batch, self.L, self.sched, self.ntiles, self.rows, self.dtype)
        # full tiles (16 rows for B <= 16, 32 above) or tiny [TR, 32] tiles with TR >= B (faces [TR, 16])
        if self.dtype == "bf16" and not (b.tr == (16 if gm.brows <= 16 else 32) or gm.brows <= b.tr <= 16):
            raise ValueError(f"tile rows {b.tr} vs batch {b.batch}")
        self.nbuf = self.nbuf_req or (1 if self.sched == 1 or gm.pt > 16 or self.dtype == "fp32" else 2)
        # fabric packets <= 2 bf16 pages (4 KB): an fp32 page is 4 KB
        self.pkt = min(self.pkt_tiles if not gm.f32 else 1, gm.qp)
        lanes = self.lanes
        # CB keys / formats per mode (fp32: its own CBs, [32, 32] fp32 pages unpacked straight to DST)
        pre, dt, f32 = ("far", "bf16", False) if self.dtype == "bf16" else ("far32", "fp32", True)
        self.cb_l = [b.cb((f"{pre}_land", q), lanes, dt, self.nbuf * gm.qp, fp32_dest=f32) for q in range(4)]
        # rs: the 2-hop round-1 landing per source (far_mk.hpp MkCbs::cb)
        self.cb_x = (
            [b.cb((f"{pre}_x", q), lanes, dt, self.nbuf * gm.qp, fp32_dest=f32) for q in range(4)]
            if self.sched == 1
            else self.cb_l
        )
        self.cb_own = b.cb(f"{pre}_own", lanes, dt, gm.pt, fp32_dest=f32)
        self.cb_red = b.cb(f"{pre}_red", lanes, dt, gm.qp)
        self.cb_res = b.cb(f"{pre}_res", lanes, dt, gm.pt if self.sched == 1 else 1)
        for key, n in (((f"{pre}_land", 0), self.nbuf * gm.qp), (f"{pre}_own", gm.pt), (f"{pre}_red", gm.qp)):
            if b.cb_reqs[key]["pages"] != n:
                raise ValueError("all-reduce stages of one program need the same batch / schedule")
        self.own_sem = b.sem("far_own", lanes)
        self.skip_sem = b.sem("far_xskip", lanes) if self.skippable else 0
        if self.skippable and self.producers is None:
            raise ValueError(f"{self.name}: skippable needs core producers")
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
            # one key per mode: the all-reduces of a mode publish the same CB_OWN address (a producer reading the
            # previous one's value before this one's publish reads the right address)
            self.addr_sem_p = b.sem(("far_addr_p", self.dtype), self.producers)
            src = _CoreProducer()
            for l in lanes:
                src.out.targets[l] = b.sem_add("far_own", l, len(self.producers))
            self.src = src

    def producer_consts(self, b, prefix: str = "FAR_") -> dict:
        """the packing constants a producer core needs (far_mv_io's): tile n of the partial goes to lane h = (n % S) //
        QT at CB_OWN + ((n // S) QT + n % S % QT) V: BROWS valid rows (32: the whole tile), V bytes per tile"""
        gm = self.geom
        # SEG: bytes per segment in a lane's CB_OWN (QP pages: QT V, or more with fp32 page padding)
        c = dict(LANES=self.L, BROWS=gm.brows, V=gm.v, S=gm.s, QT=gm.qt, SEG=gm.qp * gm.pb, ADDR_SEM=self.addr_sem_p,
                 OWN_SEM=self.own_sem)  # fmt: skip
        return {prefix + k: v for k, v in c.items()}

    def lane_xy(self, b) -> list:
        return [u for l in self.lanes for u in b.noc_xy(l)]

    def finalize(self, b):
        if self.src is None:
            raise ValueError(f"{self.name}: no producer (FarMatvec(..., ar=this))")
        st = b.state["far"]["stages"]
        if any(x.sched != self.sched for x in st):  # far_mk.hpp: the FIRST all-reduce sets the routes up
            raise ValueError("every all-reduce of a program needs the same schedule")
        # landing slots follow the lanes' iteration count over every all-reduce: one NBUF per program when an fp32
        # all-reduce (own CBs, NBUF 1) is in it
        if self.nbuf > 1 and (any(x.dtype == "fp32" for x in st) or os.environ.get("QMK_FAR_FORCE_NBUF1") == "1"):
            if self.nbuf_req:
                raise ValueError(f"{self.name}: nbuf {self.nbuf_req} next to an fp32 all-reduce")
            self.nbuf = 1
            for q in range(4):
                b.cb_reqs[("far_land", q)]["pages"] = self.geom.qp
        k, K = st.index(self), len(st)
        if self.skippable and not all(x.skippable for x in st[:k]):
            raise ValueError(f"{self.name}: skippable all-reduces must be the program's leading ones")
        self.first, self.last, self.defer = k == 0, k == K - 1, k + self.nbuf >= K
        # CB_OWN address publish: every core-producer all-reduce (its producers' own ADDR_SEM), and the FIRST FarMatvec
        # one (the readers' far_addr, one CB_OWN for all of them; not necessarily the program's first all-reduce: e.g. the
        # QSA split's i32 exchanges run before out_proj's)
        self.pub = self.producers is not None or self is next(x for x in st if x.producers is None)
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
                      PUB=int(self.pub), PB=gm.pb, SKIP=int(self.skippable), XSKIP_SEM=self.skip_sem,
                      NPROD=len(self.producers) if self.producers is not None else 0,
                      RESB=gm.resb if gm.f32 else gm.qp * TB, F32=2 if self.i32 else int(gm.f32),
                      HW_A=self.cb_own, HW_B=self.cb_l[0], HW_OUT=self.cb_red, SLICE_T=self.out.slice_t,
                      SLICE_IDX=int(os.environ.get("QMK_AR_SLICE_IDX", "1") == "1"))  # fmt: skip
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
        if o.slice_t and (o.mcast or o.nodata or gm.f32 or o.slice_t * len(o.cores) != self.ntiles):
            raise ValueError(f"{self.name}: slice_t needs bf16 unicast data, slice_t x cores = {self.ntiles}")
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
                ents += [xy[0], xy[1], xy[0], xy[1], (1 << 17) if o.nodata else 0, addr]
            n_cons = len(o.cores)
        if o.rects:  # data-only multicasts (far_mk.hpp: n bit 16)
            if o.mcast:
                raise ValueError(f"{self.name}: ArOut rects with mcast")
            ra = o.rect_addr() if callable(o.rect_addr) else o.rect_addr
            ra = ra.buffer_address() if hasattr(ra, "buffer_address") else int(ra)
            for x0, y0, x1, y1 in o.rects:
                lo, hi = b.noc_xy((x0, y0)), b.noc_xy((x1, y1))
                ents += [lo[0], lo[1], hi[0], hi[1], (x1 - x0 + 1) * (y1 - y0 + 1) | (1 << 16), ra]
                n_cons += 1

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

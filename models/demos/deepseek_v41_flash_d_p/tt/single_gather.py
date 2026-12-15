# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SINGLE_GATHER_ENGINE=on (GS.1, OWNER 2026-12-01): a single request's KV-source history gathers on GE.1's gather
engine (ttnn.bringup.ds41.gather_engine, tt/gather_engine.py), beside the attention phases, instead of serially at the
chunk's first engram wait.

Off (P.75 / P.77, ``TtDS41Model.prefetch_history``): at layer 1's engram wait every history source s (2, 8, 14 under
DECODER_SKIP=decode) packs its served rows [0, h) to 4-bit records (the shared local record buffer) and gathers them
over the whole mesh with one high_bw_all_gather each, serially on the device's critical path (C12.1: 0.95 ms at 139k,
4.89 ms at 1M, 8192 chunk). At s's layer ``history_gather.gather`` then moves only the chunk's own periods (the tail).

On (this file), per single chunk whose history (its start, runtime data) reaches SINGLE_GATHER_ENGINE_MIN_HIST, on a
mesh with a free gather column (tt/gather_hide.Split.of: the Galaxy):

- ``begin`` (the chunk's first executed layer, before its block): one piece a source in reader order into GE.1's table
  (the source's history buffer, owner slot rows R, the whole-mesh group (axis 0; a column for a TP-replicated cache),
  page 320 B, ONE entry: the source's own record buffer rows [0, h), every chip a destination of entry 0; deadline
  slot k, ready bit 1 + k), written once. The first source is packed now (full grid); the others as trailing steps of
  the first region (the engine walks the first source beside them). The prefetch markers are set as
  ``history_gather.prefetch`` sets them, so the source layer's ``gather`` moves only the tail, as off.
- ``phase`` (every executed layer's attention phase: wq_b + rope, sparse_sdpa, rope + wo_a + wo_b, no fabric op): a
  region (gather_hide.Split's sub-devices: compute 11 x 10, the engine on column 11): the engine launched, the steps on
  the compute grid (cores.nonmm_on_mm_grid), the pending packs, the STOP word; the sub-device clear joins both. Every
  other step (the MoE's full grid and fabric, the indexer's ring score with its column-11 workers, the window / CCL
  steps) runs with the engine stopped (paused across them). GATHER_ENGINE_SKIP=est: a phase launches the engine only
  while a host estimate of the walk has work left (GE.1's rule); no back-off step is needed (no region here is a
  DRAM-bound decode or top-k).
- ``drain_for`` (s's first reader: ``history_gather.gather`` of s, before its tail): every slot up to s's drained (the
  remainder sent at once, the arrivals awaited): s's rows are in every chip's buffer before the tail and sdpa.
- ``finish`` (the next chunk's begin, any path): every slot not drained yet (a chunk that ran only some layers)
  drained, so the arrival counters are back at 0 before another table is written (the engine is shared with the
  packed path's gather_hide.Hide).

Data movement only: the same records (``history_gather._pack``: a function of each served row alone) at the same rows
(owner q at q R + [0, h), the high_bw_all_gather's fixed slots) as off; the region's compute ops on 110 cores are
row-local (the packed path's phases, GE.1: 0 layer outputs differ). Single requests stay bit-identical.

GATHER_ENGINE_HOST=v2 (GE.2): the same table bytes written in place into one staged host buffer (every chip's shard
shares it) and copied in one call; the region path without per-call imports or logs (``_phase_v2``). The same launches
in the same order as v1, so the same programs and gathers.

Per-chunk values (rule 20): the table (GATHER_TABLE_SOURCE=device, DT.1: a device template a plan shape, made once,
and the chunk's h derived on the device from the start, a launch value of the op's DERIVE kind; host: built at the
chunk's start from runtime data: the buffers, h, slots) and every launch's values are runtime args of GE.1's one program a plan; which phases launch the engine is a host
decision (est) on runtime data; both region and plain phase programs are warmed at startup
(runners/adapter.compile under ``force_all``)."""

from __future__ import annotations

import time

import ttnn
from models.demos.common.bringup.testing import profiler

from . import gather_engine, history_gather
from .settings import settings

STATS = {"chunks": 0, "regions": 0, "skipped": 0, "drains": 0, "finish_drains": 0}  # since load (diagnostic, tests)
LAST_PLAN: dict = {}  # (diagnostic) the last engine chunk's plan
_LOC: dict = {}  # (id(mesh), R, k) -> (mesh, HistoryBuffer): the k-th source's record buffer (the walk reads it)
_ACTIVE: list = [None]  # the running chunk's SingleEngine (None: off / no engine this chunk)
_FORCE: list = [None]  # (warm-up) "all": every phase a region (est off, MIN_HIST 0); False: the engine off


_STALL: list = []  # (GE.2: the compute sub-device's stall group, built once)


def host_v2() -> bool:
    """GATHER_ENGINE_HOST=v2 (GE.2, call-time, read per single chunk): the engine's host work cut (the table staged
    in place, the region's host calls without per-call imports / logs); v1 = GS.1's."""
    return settings.get("GATHER_ENGINE_HOST") == "v2"


def at() -> str:
    """SINGLE_GATHER_AT: where a single chunk's engine begins (engram, its only value since CU.1, GS.1)."""
    return "engram"


def on() -> bool:
    """SINGLE_GATHER_ENGINE=on (call-time, read per single chunk)."""
    if _FORCE[0] is False:
        return False
    return _FORCE[0] == "all" or settings.get("SINGLE_GATHER_ENGINE") == "on"


def use(start: int, chunk: int) -> bool:
    """The engine for a single chunk at ``start`` (its history; runtime data) of the load's ``chunk`` tokens: on,
    chunk >= SINGLE_GATHER_MIN_CHUNK and (GATHER_ENGINE_ALWAYS=on or gather_engine.pick([start],
    SINGLE_GATHER_ENGINE_MIN_HIST), CP.3: start >= SINGLE_GATHER_ENGINE_MIN_HIST)."""
    if not on():
        return False
    if _FORCE[0] == "all":
        return True
    if int(chunk) < int(settings.get("SINGLE_GATHER_MIN_CHUNK")):
        return False
    if gather_engine.always():  # EA.1 (GATHER_ENGINE_ALWAYS=on): every history (begin skips a chunk without one)
        return True
    # CP.3: the packed chunk's rule (gather_engine.pick) on the one history, with this path's cutoff (one segment: the
    # count term fires only with GATHER_ENGINE_LONG_COUNT <= 1; CP.2 measured the single engine within the noise below 1M)
    return gather_engine.pick((start,), int(settings.get("SINGLE_GATHER_ENGINE_MIN_HIST")))


class force:
    """``with force("all"):`` every attention phase of a chunk with a history is an engine region (warm-up: the region
    programs of every phase kind built at startup); ``force(False)``: the engine off whatever the settings say."""

    def __init__(self, value):
        self.value, self.prev = value, None

    def __enter__(self):
        self.prev, _FORCE[0] = _FORCE[0], self.value
        return self

    def __exit__(self, *exc):
        _FORCE[0] = self.prev
        return False


def _nonmm_on_mm_grid():
    """tt/cores.nonmm_on_mm_grid (bound once: GE.2's region path imports nothing a call)."""
    f = _NONMM[0]
    if f is None:
        from .cores import nonmm_on_mm_grid as f

        _NONMM[0] = f
    return f()


_NONMM: list = [None]


def _as_sends(fn):
    """``fn()`` booked to the profile's history_gather section, then the section before it again."""
    prev = getattr(profiler, "_P", {}).get("current")
    profiler.signpost("history_gather")
    try:
        return fn()
    finally:
        if prev:
            profiler.signpost(prev)


def _loc(mesh, R: int, k: int):
    hit = _LOC.get((id(mesh), R, k))
    if hit is None or hit[0] is not mesh or not hit[1].tensor.is_allocated():
        hit = _LOC[(id(mesh), R, k)] = (mesh, history_gather.HistoryBuffer(mesh, R, None, True))
    return hit[1]


class SingleEngine:
    """One single chunk's history sends on the gather engine (module docstring)."""

    def __init__(self, model, start: int, srcs: list):
        from .gather_hide import ENGINE_BYTES_MS, Split

        self.mesh, self.chunk, self.start = model.mesh, int(model.chunk), int(start)
        self.split = Split.of(self.mesh)
        eng = self.eng = gather_engine.engine(self.mesh)
        q_us = float(settings.get("GATHER_ENGINE_QUANTUM_US"))
        want_mc = settings.get("SINGLE_GATHER_MCAST") == "on"
        self.srcs, self.slot, self.bit, self.end, self.plans = [], {}, {}, {}, {}
        self.sim = []  # [est ms left, ready bit] a piece, table order (GATHER_ENGINE_SKIP=est)
        pieces, dps = [], []
        dev = gather_engine.table_on_device()  # DT.1 (GATHER_TABLE_SOURCE=device): the table derived on the device
        host = not dev or gather_engine.CHECK is not None  # (CHECK: the host-built table too, to compare)
        est = 0.0
        for k, (s, ckv) in enumerate(srcs):
            buf = history_gather._buffer(ckv.mesh, ckv.history_key)
            assert buf is not None and buf.bfp4, ("GS.1: the source's record buffer", ckv.history_key)
            h = (self.start // self.chunk) * (ckv.stripe // ckv.ratio)
            assert 0 < h <= ckv.slab.rows, (h, ckv.slab.rows)
            R, axis = int(ckv.slab.rows), history_gather._owned_axis(ckv)
            loc = _loc(self.mesh, R, k)
            page = int(buf.tensor.shape[-1])
            bit = 1 + k
            dest = [0] * eng.n
            mc = want_mc and eng.mcast_ok(axis, dest)
            S = history_gather.stride(buf, R)  # (PF.2: the owner slots' stride of this call; R: the local records')
            if host:
                pieces.append(eng.piece(buf.tensor, S, axis, page, [(loc.tensor, 0, h)], dest, bit, k, q_us, mcast=mc))
            if dev:  # DT.1: rows [0, (start // chunk) M) from the launch's start value (M = stripe // ratio)
                M = ckv.stripe // ckv.ratio
                ent = [(loc.tensor, gather_engine.D_RANGE, gather_engine.SEG_VALUE, self.chunk, M, 0, 1)]
                dps.append(eng.dpiece(buf.tensor, S, axis, page, ent, dest, bit, k, q_us, mcast=mc))
            G = eng.n if axis == 0 else eng.R_mesh
            ms = (G - 1) * h * page / (gather_engine.MCAST_BYTES_US * 1e3 if mc else ENGINE_BYTES_MS)
            est += ms
            self.sim.append([ms, bit])
            self.srcs.append(s)
            self.slot[s], self.bit[s], self.end[s] = k, bit, k + 1
            self.plans[s] = (ckv, buf, loc, h)
        assert len(srcs) <= gather_engine.NSLOT and 1 + len(srcs) <= 32, len(srcs)
        self.v2 = host_v2()
        if dev:  # DT.1: the template of this shape (made once) + the start -> the table, on the device
            eng.write_table_derived(dps, None, self.start, check=pieces if host else None, kind="single")
        elif self.v2:  # GE.2: the same bytes, staged in place and copied in one call
            eng.write_table_staged(pieces)
        else:
            eng.write_table(pieces)
        self.ready = 1  # (bit 0: always; 1 + k: source k packed)
        self.packs = list(self.srcs)  # (reader order: not packed yet)
        self.drained: set = set()
        self.all = _FORCE[0] == "all"
        self.skip = not self.all  # (GATHER_ENGINE_SKIP=est)
        self.cover = float(settings.get("SINGLE_GATHER_COVER_MS")) * self.chunk / 8192.0
        self.idle_on = True  # (SINGLE_GATHER_IDLE=on, its only value since CU.1)
        self.stall = True  # (GATHER_ENGINE_STALL=compute)
        self._pack(self.srcs[0])  # (the first source before the first region: its pieces walk from the start)
        LAST_PLAN.clear()
        LAST_PLAN.update(
            start=self.start,
            sources=[(int(s), self.plans[s][3]) for s in self.srcs],
            est_ms=round(est, 3),
            mcast=bool(want_mc and eng.mcast_ok(0, [0] * eng.n)),
            cover_ms=round(self.cover, 3),
            quantum_us=q_us,
        )
        STATS["chunks"] += 1

    # ------------------------------------------------------------------ packs / estimate
    def _pack(self, s: int) -> None:
        """Source s's history [0, h) to its own record buffer, its prefetch marker set (as history_gather.prefetch),
        its ready bit on from the next launch."""
        if s not in self.packs:
            return
        ckv, buf, loc, h = self.plans[s]
        with history_gather._Traced("pack", ckv):
            history_gather._pack(ckv, 0, h, loc)
        buf.owner = None  # (rows [0, h) only until ``gather`` completes it)
        buf.pre = (id(ckv), self.start, ckv.version, h)
        history_gather.STATS["prefetch"] += 1
        self.ready |= 1 << self.bit[s]
        self.packs.remove(s)

    def _sim_left(self) -> float:
        tot = 0.0
        for left, bit in self.sim:
            if left <= 0.0:
                continue
            if not (self.ready >> bit) & 1:
                break
            tot += left
        return tot

    def _sim_take(self, cover: float) -> None:
        for p in self.sim:
            if cover <= 0.0:
                return
            if p[0] <= 0.0:
                continue
            if not (self.ready >> p[1]) & 1:
                return
            t = min(p[0], cover)
            p[0] -= t
            cover -= t

    def live(self) -> bool:
        return len(self.drained) < len(self.srcs)

    # ------------------------------------------------------------------ a region
    def phase(self, steps: list, key=None, host=None):
        """``steps`` (fn(previous result) each; no fabric op, every op inside the compute grid) as a region beside
        the engine's walk; returns the last step's result. ``host`` (``idle``): a host wait run inside the region after
        the steps and the packs, before the STOP word (the engine walks while the device idles for the host)."""
        if self.v2 and history_gather.TRACE is None:
            return self._phase_v2(steps, host)
        from .cores import nonmm_on_mm_grid
        from .gather_hide import LOG, stamps

        packs = list(self.packs[:2])
        if not self.live() or (self.skip and not packs and self._sim_left() <= 0.0):
            out = None
            for step in steps:
                out = step(out)
            for s in packs if host is not None else ():
                self._pack(s)
            if host is not None:
                host()
            STATS["skipped"] += 1
            return out
        self._sim_take(self.cover)
        mesh, eng = self.mesh, self.eng
        st = stamps(mesh) if history_gather.TRACE is not None else None
        log = []
        t_load = time.perf_counter()
        mesh.load_sub_device_manager(self.split.mgr)
        if self.stall:  # (GE.1, DS41-440: a host write inside the region waits for the compute sub-device only)
            mesh.set_sub_device_stall_group([ttnn.SubDeviceId(0)])
        gather_engine._host("load", t_load)
        try:
            if st is not None:
                log.append(("key", str(key), None))
                log.append(("start", None, st("compute")))
            gen = _as_sends(lambda: eng.region(self.ready))
            out = None
            with nonmm_on_mm_grid():
                for step in steps:
                    out = step(out)
                if st is not None and packs:
                    log.append(("end_own", None, st("compute")))
                for s in packs:  # (the next sources' packs: the engine walks beside them; their bits next launch)
                    self._pack(s)
                if host is not None:  # (the device idles for the host here: no compute to stamp past)
                    host()
                if st is not None:
                    log.append(("end_compute", None, st("compute")))
                _as_sends(lambda: eng.signal(gather_engine.ST_STOP, gen))
            if st is not None:
                log.append(("end_gather", -1, st("gather")))
                LOG.append(log)
            return out
        finally:
            t_clear = time.perf_counter()
            mesh.clear_loaded_sub_device_manager()  # (joins both sub-devices)
            gather_engine._host("clear", t_clear)
            STATS["regions"] += 1

    def _phase_v2(self, steps: list, host=None):
        """GE.2 (GATHER_ENGINE_HOST=v2): ``phase`` with the same launches in the same order (sub-device load + the
        compute stall group, the engine's region launch, the steps, the packs, the host wait, STOP, the clear) and
        less host work around them: no per-call imports, no stamp log (the stamped path, history_gather.TRACE, takes
        ``phase``), the stall group's id list built once."""
        packs = self.packs[:2]
        if not self.live() or (self.skip and not packs and self._sim_left() <= 0.0):
            out = None
            for step in steps:
                out = step(out)
            if host is not None:
                for s in packs:
                    self._pack(s)
                host()
            STATS["skipped"] += 1
            return out
        self._sim_take(self.cover)
        mesh, eng = self.mesh, self.eng
        if not _STALL:
            _STALL.append([ttnn.SubDeviceId(0)])
        t0 = time.perf_counter()
        mesh.load_sub_device_manager(self.split.mgr)
        if self.stall:  # (GE.1, DS41-440: a host write inside the region waits for the compute sub-device only)
            mesh.set_sub_device_stall_group(_STALL[0])
        gather_engine._host("load", t0)
        try:
            gen = _as_sends(lambda: eng.region(self.ready))
            out = None
            with _nonmm_on_mm_grid():
                for step in steps:
                    out = step(out)
                for s in packs:  # (the next sources' packs: the engine walks beside them; their bits next launch)
                    self._pack(s)
                if host is not None:  # (the device idles for the host here)
                    host()
                _as_sends(lambda: eng.signal(gather_engine.ST_STOP, gen))
            return out
        finally:
            t1 = time.perf_counter()
            mesh.clear_loaded_sub_device_manager()  # (joins both sub-devices)
            gather_engine._host("clear", t1)
            STATS["regions"] += 1

    # ------------------------------------------------------------------ deadlines
    def drain_for(self, s: int) -> None:
        """Source s's deadline: every slot up to s's drained in table order (each packed first if no region did)."""
        if s not in self.slot or s in self.drained:
            return
        from .gather_hide import DRAIN_LOG, stamps

        st = stamps(self.mesh) if history_gather.TRACE is not None else None
        for s2 in self.srcs:
            if s2 in self.drained:
                continue
            self._pack(s2)
            a = st("compute") if st is not None else None
            _as_sends(lambda: self.eng.drain(self.end[s2], 1 << self.slot[s2]))
            if st is not None:
                DRAIN_LOG.append((s2, a, st("compute")))
            self.drained.add(s2)
            STATS["drains"] += 1
            if s2 == s:
                break

    def close(self) -> int:
        n = len(self.drained)
        if self.srcs:
            self.drain_for(self.srcs[-1])
        return len(self.drained) - n


# ---------------------------------------------------------------------------------------------- the model's hooks
def finish() -> None:
    """Before any chunk starts (TtDS41Model.begin_chunk, single and packed): the previous single chunk's slots not
    drained yet drained (the engine's arrival counters back at 0), and no engine active."""
    e, _ACTIVE[0] = _ACTIVE[0], None
    if e is not None:
        STATS["finish_drains"] += e.close()


def begin(model, start: int) -> bool:
    """The single chunk's first executed layer (TtDS41Model._layer, before its block, in place of P.75's prefetch at
    the engram wait): True when the engine takes this chunk's history sends (the caller then skips prefetch_history)."""
    from .gather_hide import Split

    finish()
    if not use(start, model.chunk) or not history_gather.bfp4_on():
        return False
    mesh = model.mesh
    if Split.of(mesh) is None:  # (GATHER_ENGINE_PLACE=col11, its only value since CU.1)
        return False  # (no free gather column on this box: the serial path)
    st = model.state
    if st is None or model.tail_of is not None:
        return False
    h0 = int(start) // int(model.chunk)
    if h0 <= 0:
        return False
    srcs = []
    for i in sorted(model.history_sources()):
        c = st.compress.get(i)
        if c is None or i in st.shared_compress:
            continue
        if not isinstance(getattr(c.ckv, "history_key", None), tuple):
            continue
        srcs.append((i, c.ckv))
    if not srcs or len(srcs) > gather_engine.NSLOT:
        return False
    t0 = time.perf_counter()
    _ACTIVE[0] = SingleEngine(model, start, srcs)
    gather_engine._host("init", t0)
    return True


def phase(steps: list, key=None):
    """An attention phase (tt/attention.py, tt/sparse_attention.py ``__call__``): a region beside the engine when a
    single chunk's engine is active, else the steps as they are."""
    e = _ACTIVE[0]
    if e is None:
        out = None
        for step in steps:
            out = step(out)
        return out
    return e.phase(steps, key)


def idle(wait) -> None:
    """The first engram layer's wait for its host rows (TtDS41Model.take_engram_rows): with a single chunk's engine
    live (and SINGLE_GATHER_IDLE=on) a region around it: the pending packs, then ``wait()`` on the host while the
    engine walks, then the STOP word; else ``wait()`` as it is."""
    e = _ACTIVE[0]
    if e is None or not e.idle_on or not e.live():
        wait()
        return
    e.phase([], key="idle", host=wait)


def before_read(ckv_cache) -> None:
    """``history_gather.gather`` of a cache (its source's first reader): the engine's deadline of that source."""
    e = _ACTIVE[0]
    if e is None:
        return
    for s, p in e.plans.items():
        if p[0] is ckv_cache:
            e.drain_for(s)
            return


def active():
    return _ACTIVE[0]

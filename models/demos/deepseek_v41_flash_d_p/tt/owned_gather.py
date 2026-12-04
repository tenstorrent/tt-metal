# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PACKED_HIST_OWNED=on (PB.HG, OWNER 2026-11-21): a chip-aligned packed chunk's per-segment compressed history goes
ONLY to the chips that segment owns, every chip receiving exactly one history (its own segment's) into ONE buffer a
KV source.

Today (off) every (source, segment) history is all-gathered over the whole mesh into the segment's own lane buffer on
every chip (ttnn.experimental.high_bw_all_gather): N segments = N histories into every chip and N buffers.

This program (one prepared program a geometry, every layout a set of runtime values):

    home core   (the first core): waits until every OTHER destination chip of its group said "started" (a global
                semaphore; a chip writes into another chip's buffer only once that chip runs this program, so no
                reader of the buffer is still running there), releases its port cores (program semaphore 0), copies
                its own segment's own rows (a destination: local DRAM runs), then waits for the arrivals of every
                other chip of its group (one increment a source and link) and takes them back.
    port cores  (one per fabric direction and link that has a neighbour; its own fabric connection): the root
                direction of a unicast route to its neighbour = its own direction bits (decoded from the packet
                header the fabric's own route tables filled, tt_fabric_api.h: the Y map's byte at this chip's row,
                else the X map's at its column). Link 0 ports of a destination chip send "started" to every chip of
                its group whose route starts in their direction. After the release, for every destination chip d of
                the group (d != this chip) whose route starts in its direction: segment k = map(d); this chip's
                records rows [lo_k, hi_k) of record buffer k -> rows owner(me) R + [lo_k, hi_k) of d's buffer, in
                runs of up to K rows of one DRAM bank (a fabric packet each; the runs of link l: chunk c with
                c % L == l), the last packet of each link with an arrival increment on d (fused), a bare increment
                when the link has no run.

Runtime values (prepared common value slots, the same program for every layout, rule 20): the record buffers'
addresses, the row ranges and the destination map (4 bits a chip: the segment, 0xF = not a destination). Group: the
whole mesh (a TP-dedup cache: owner q = chip-linear r TP + c) or a column (TP-replicated: owner q = r, SP).
Every wait is bounded (SPIN polls, then the core goes on: a hang guard, not a result; the bit-identity tests see it).

Data movement only: every destination chip's rows are the bytes the all-gather put at the same rows of the segment's
lane buffer (records are a function of each served row alone, tt/history_gather._pack).

NC.7 (OWNER 2026-11-27, native C++ port series): the program runs as the native C++ op ttnn.chunk_program (kind owned
send: the home and port kernels moved verbatim to ttnn/cpp/ttnn/operations/chunk_program/device/kernels; the ports and
cores of this module, made once a geometry into a plan). P1.8 (OWNER 2026-12-01): the Python prepared route is gone
with ttnn.bringup.prepare_program / run_prepared. CU.1 (OWNER 2026-12-02) removed the Python kernel strings and the
descriptor builder (``_COMMON`` / ``_HOME`` / ``_PORT``, ``OwnedSend._build`` / ``_node``; bringup/REMOVED.md)."""

from __future__ import annotations

import ttnn

from .packed import GLUED_MAX
from .settings import fabric_mesh, settings

NS = GLUED_MAX  # segment slots a call (tt/packed.GLUED_MAX, PK8.1: PACKED_SEGS_MAX)
NONE = 0xF  # map value: not a destination
BATCH = 4  # chunks a port reads before sending them (one header each)
SPIN = 1 << 28  # polls of a bounded wait (seconds)


def _geom(t: ttnn.Tensor) -> tuple:
    return (tuple(t.shape), str(t.dtype), str(t.layout), str(t.memory_config()))


_GEOM: dict = {}  # RS.1 (PACKED_REGION_PREP=ahead): (id(t), buffer address) -> (shape, dtype, layout, _geom(t))
_GEOM_MAX = 512


def prep_ahead() -> bool:
    """PACKED_REGION_PREP=ahead (RS.1; call-time, bringup/hooks.py batch_call_settings)."""
    return settings.get("PACKED_REGION_PREP") == "ahead"


def _geom_fast(t: ttnn.Tensor) -> tuple:
    """``_geom(t)`` read once per held buffer (OV-121, KT.1: str(memory_config()) of the out, the first and every entry
    buffer was ~30-45 us of host a send): keyed by the tensor object and its buffer address, re-read when the shape,
    dtype or layout differ (a buffer the key outlived)."""
    shp, dt, lay = tuple(t.shape), t.dtype, t.layout
    k = (id(t), int(t.buffer_address()))
    hit = _GEOM.get(k)
    if hit is not None and hit[0] == shp and hit[1] == dt and hit[2] == lay:
        return hit[3]
    g = _geom(t)
    if len(_GEOM) >= _GEOM_MAX:
        _GEOM.clear()
    _GEOM[k] = (shp, dt, lay, g)
    return g


def links() -> int:
    return int(settings.get("HIST_OWNED_LINKS"))


class OwnedSend:
    """The owned history send of one mesh (module docstring). ``__call__(out, R, axis, entries, dest)``."""

    def __init__(self, mesh, nlinks: int):
        from .mesh_plan import mesh_plan
        from .window_send import _torus

        self.mesh = mesh
        self.R_mesh, self.C = tuple(mesh.shape)
        self.n = self.R_mesh * self.C
        assert 1 < self.n <= 8 * 8, self.n
        self.L = int(nlinks)
        self.chips, _, _ = mesh_plan(mesh, self.L, _torus(mesh))
        payload = min(int(ttnn.get_tt_fabric_max_payload_size_bytes()), 6208)  # (owner: fabric payloads <= 6208 B)
        self.payload = payload
        g = mesh.compute_with_storage_grid_size()
        nports = max(len(p) for p in self.chips.values()) * self.L
        need = 1 + nports
        x = int(g.x) - 1  # (the gather column: tt/gather_hide.Split's sub-device 1 on the Galaxy)
        assert need <= int(g.y), f"owned send: {need} cores, the column has {g.y}"
        self.cores = [ttnn.CoreCoord(x, y) for y in range(need)]
        hc = self.cores[0]
        hcrs = ttnn.CoreRangeSet([ttnn.CoreRange(hc, hc)])
        # (load time: the started / arrived counters on the home core, left at 0 after every call)
        self.sems = [ttnn.create_global_semaphore(mesh, hcrs, 0, ttnn.BufferType.L1_SMALL) for _ in range(2)]
        self.sem_addr = [int(ttnn.get_global_semaphore_address(s)) for s in self.sems]
        v = mesh.worker_core_from_logical_core(hc)
        self.home_xy = (int(v.x), int(v.y))
        self.port_xy = []
        for c in self.cores[1:]:
            w = mesh.worker_core_from_logical_core(c)
            self.port_xy.append((int(w.x), int(w.y)))
        self.nw = -(-self.n // 8)
        self._nplans = {}  # NC.7: geometry -> the native plan

    def _native_plan(self, R: int, axis: int, page: int, k: int):
        """NC.7: the ttnn.chunk_program plan of one geometry (its ports, cores and constants)."""
        from .page_copy import K_OWNED, native_plan

        hc = self.cores[0]
        ports = []
        for r in range(self.R_mesh):
            for c in range(self.C):
                g = []
                for d in sorted(self.chips[(r, c)]):
                    p = self.chips[(r, c)][d]
                    for li in range(self.L):
                        g += [int(p["peer"][0]), int(p["peer"][1]), int(p["links"][li]), li]
                ports.append(g)
        ct = [page, k, self.n, self.C, axis, self.L, NS, self.nw, R, BATCH, SPIN, int(hc.x), int(hc.y)]
        ct += [len(self.cores) - 1]
        for pc in self.cores[1:]:
            ct += [int(pc.x), int(pc.y)]
        return native_plan(self.mesh, K_OWNED, ct, ports, self.sem_addr)

    def __call__(self, out: ttnn.Tensor, R: int, axis: int, entries: list, dest: list, page: int | None = None) -> None:
        """``out`` [1, 1, >= owners R, page] uint8 ROW_MAJOR DRAM interleaved (the source's history buffer; R: its owner
        slots' stride, tt/history_gather.stride);
        ``entries`` [(record buffer [1, 1, R, page], lo, hi)] (<= NS; rows [lo, hi) of every owner); ``dest`` per chip
        (chip-linear): the entry index it receives, or None. ``axis`` 0: the group is the whole mesh, 1: a column.
        PB.KR ``page`` (bytes): the buffers' DRAM page instead of a ROW_MAJOR row (a TILE tensor: one tile a page;
        R, lo and hi count pages; every buffer interleaved with that page size)."""
        assert 0 < len(entries) <= NS and len(dest) == self.n, (len(entries), len(dest))
        loc0 = next(t for t, _, _ in entries if t is not None)
        if page is None:
            page = int(out.shape[-1])
            # (PF.2: R is the owner slots' stride, R + OWNER_SKEW under SDPA_HIST_READ=history: >= the record rows)
            assert page % 64 == 0 and int(loc0.shape[-1]) == page and int(loc0.shape[-2]) <= R, (out.shape, loc0.shape)
        else:
            page = int(page)
            assert page % 64 == 0, page
        k = max(1, self.payload // page)
        fast = prep_ahead()  # RS.1: the geometry strings once per held buffer, the entries by shape / dtype / layout
        geom = _geom_fast if fast else _geom
        key = (geom(out), geom(loc0), int(R), int(axis), page)  # (PB.KR: a page of another size, another program)
        g0 = (tuple(loc0.shape), loc0.dtype, loc0.layout) if fast else None
        if getattr(self, "_nplans", None) is None:  # (DS41-353: a held instance from before a reload)
            self._nplans = {}
        pp = self._nplans.get(key)
        if pp is None:
            pp = self._nplans[key] = self._native_plan(int(R), int(axis), page, k)
        locs, los, his = [0] * NS, [0] * NS, [0] * NS
        for j, (t, lo, hi) in enumerate(entries):
            if t is None:
                continue
            if fast:  # (the record buffers are held buffers of one geometry a call: shape, dtype, layout suffice)
                assert t is loc0 or (tuple(t.shape), t.dtype, t.layout) == g0, ("owned send: one geometry", t.shape)
            else:
                assert _geom(t) == key[1], ("owned send: one record-buffer geometry a call", _geom(t), key[1])
            assert 0 <= int(lo) <= int(hi) <= R, (lo, hi, R)
            locs[j], los[j], his[j] = int(t.buffer_address()), int(lo), int(hi)
        words = [0] * self.nw
        for q, e in enumerate(dest):
            v = NONE if e is None else int(e)
            assert v == NONE or 0 <= v < len(entries), (q, e)
            words[q // 8] |= v << (4 * (q % 8))
        vals = locs + los + his + words
        ttnn.bringup.ds41.chunk_program([out, loc0], pp, vals, mesh_program=fabric_mesh())  # (OP.1)


_SEND: dict = {}


def sender(mesh) -> OwnedSend:
    nl = links()
    hit = _SEND.get(id(mesh))
    if hit is None or hit[0] is not mesh or hit[1].L != nl:
        hit = _SEND[id(mesh)] = (mesh, OwnedSend(mesh, nl))
    return hit[1]

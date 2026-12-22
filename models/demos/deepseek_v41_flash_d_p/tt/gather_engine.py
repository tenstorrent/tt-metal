# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PACKED_GATHER_ENGINE=on (GE.1, OWNER 2026-12-01): a packed chunk's history / index-key sends as a device-side
"download manager" instead of host-planned, host-launched pieces.

The op (ttnn.bringup.ds41.gather_engine, native C++: ttnn/ttnn/bringup/ds41/gather_engine) has two programs:

    engine  a home core and one port core a fabric direction and link (the owned send's cores, tt/owned_gather.py), on
            the gather sub-device's cores (``PLACES``). One launch a gather-hide region walks the chunk's piece table
            (a DRAM buffer the host writes once at the chunk's start: ``Engine.write_table``), each core from its own
            cursor (an L1 word that survives the launches, tagged with the chunk), a quantum (``W_Q`` pages of every
            entry) at a time. Before every quantum it reads its control word: STOP (this launch's) ends the walk, a
            BACK-OFF waits; a started quantum always completes. It stops too at the first piece whose ready-event bit
            is not in the launch's mask (its pack has not run). A drain (at a deadline's first reader, no sub-device
            split) sends every piece before ``upto`` whatever the word says, then the home core waits until the
            drained deadline slots' arrivals (a mask; pages, from every other chip of each piece's group) are in, and
            takes them back.
    signal  one core of the compute side writes the control word (gen << 2 | state) into every engine core of its chip,
            in queue order after the compute step before it (``Engine.signal``).

A quantum's send is the owned send's (tt/owned_gather.py: every chip sends its rows of entry seg(d) to every chip d of
the piece's group whose route starts in a port's direction, the runs of link l the chunks c % L == l, DRAM-bank runs of
<= K pages a packet, payload <= 6208 B); its last packet a (quantum, destination, link) carries the pages it sent as a
fused increment of d's slot counter, so a receiver counts pages and a sender may stop between any two quanta. Every
chip walks the same table in the same order; no cross-chip handshake a launch (the destination buffers' previous
readers are a chunk behind: every reader of a history / key buffer runs before its layer's MoE, whose all-to-all
every chip passes before it starts the next chunk's first region).

Every wait is bounded (SPIN polls: a hang guard, not a result; the bit-identity tests see it). Data movement only:
every destination row holds the bytes the owned send put there.

Per-chunk values (rule 20): the table. GATHER_TABLE_SOURCE=device (DT.1, OWNER 2026-12-04): its static rows (the
pieces' buffers, strides, pages, quanta, destination maps, ready events and deadline slots) are a device template
written once a plan shape (``template``), and every per-chunk word (each entry's row range from its segment's
actual_start in the chunk header on the device, or a single request's start as a launch value) is derived on the
device by the op's DERIVE kind (``write_table_derived``); host = built in Python at the chunk's start and written in
one host-to-device copy (``write_table`` / ``write_table_staged``). The launch values (mode, generation, ready mask, upto, slot, tag, piece count, out-of-band piece) are runtime args of one
program a geometry; no program key holds a per-chunk value."""

from __future__ import annotations

import time

import ttnn

from .packed import GLUED_MAX
from .settings import fabric_mesh, settings

NS = GLUED_MAX  # entry slots a piece (tt/owned_gather.NS; PK8.1: tt/packed.GLUED_MAX)
NW = 8  # destination-map words (8 chips a word: 64 chips)
TW = 64  # words a piece (a table page: 256 B)
NSLOT = 12  # deadline slots (arrival counters on the home core; GZ.1: 3 a source, its keys / history / tails)
MAXP = 16  # pieces a table (a chunk: <= 3 a deadline source; the kernel's walk holds <= 32)
PROGP = 16  # GZ.1: progress pages after the pieces, one an engine core (home 0, port i 1 + i), zeroed a chunk
BATCH = 4  # packets a half batch (tt/owned_gather.BATCH)
SPIN = 1 << 28  # polls of a bounded wait
MODE_REGION, MODE_DRAIN = 0, 1
ST_RUN, ST_BACKOFF, ST_STOP = 0, 1, 2
NONE = 0xF
NO_PIECE = 0xFFFFFFFF
# a piece's words (ds41/gather_engine/device/kernels/engine_common.hpp)
W_OUT, W_R, W_AXIS, W_PAGE, W_K, W_Q, W_A, W_B, W_READY, W_SLOT, W_FLAGS, W_SRC = range(12)
W_LO, W_HI = W_SRC + NS, W_SRC + 2 * NS
W_MAP = W_SRC + 3 * NS
F_OOB = 1
F_MCAST = 2  # GS.1: a whole-mesh piece, every chip the same entry: each port's runs as its 2D multicast branch (torus)
# the planning rate a chip sends at (bytes a us), for the quantum's size (PB.HG's owned send: ~24 MB/ms a chip received)
SEND_BYTES_US = 24e3
# GS.1: the multicast piece's planning rate (bytes a chip RECEIVES a us; the ring all-gather's link load, ~3x the
# unicasts' on the 8x4 torus); a quantum's pages from it
MCAST_BYTES_US = 72e3
# DT.1: a derived entry's kinds (ds41/gather_engine/device/kernels/engine_derive.cpp): c = start // C;
# D_RANGE: [0, ((c M) >> sh) mul) (a history, the index keys); D_TAIL: [c M, (c + 1 + (start % C > 0)) M) (the tails);
# D_TAIL_END (OT.1 / KC.1): the tails to the segment's end, [c M, ceil(e / C) M) with e = min(start + C, the header's
# actual_end // mul x mul) (mul = KV_BLOCK_SIZE: e = SegRun.run_end under PREFILL_END=cap); SEG_VALUE as D_TAIL
D_RANGE, D_TAIL, D_TAIL_END = 1, 2, 3
SEG_VALUE = 0xFF  # an entry whose start is the launch's value (a single request), not a header segment's
TEMPLATES_MAX = 64  # DT.1: device templates kept (plan shapes; least recently used freed past this)
CHECK: list | None = None  # (diagnostic, tests) DT.1: when a list, every derived table is read back from every chip and
# compared with the host-built one; one (kind, equal, chips, pieces) record a table
HOST_S: dict = {}  # (diagnostic) host seconds and calls by kind since load: table / region / signal / drain


def _host(kind: str, t0: float) -> None:
    v = HOST_S.setdefault(kind, [0.0, 0])
    v[0] += time.perf_counter() - t0
    v[1] += 1


_FORCE: list = [None]  # (warm-up: runners/adapter.compile forces the engine off to build GH.1's programs too)


def on() -> bool:
    """PACKED_GATHER_ENGINE=on (call-time, read per packed chunk)."""
    return settings.get("PACKED_GATHER_ENGINE") == "on" and _FORCE[0] is not False


def pick(hists, min_hist: int) -> bool:
    """CP.3 (OWNER 2026-12-15: two modes, the basic plan or the engine): the history rule on a chunk's segment
    histories ``hists`` (tokens; runtime data, the chunk header's starts): the longest >= ``min_hist``, or
    (GATHER_ENGINE_RULE=count) at least GATHER_ENGINE_LONG_COUNT of them >= GATHER_ENGINE_LONG_HIST (results/
    CP.2_report.md: the count of long requests decides between 229376 and 393216; the sum predicts worst). A host
    decision on runtime data: both plans' programs are warmed at startup, none is built on the request path."""
    hs = [int(h) for h in hists]
    if not hs:
        return False
    if max(hs) >= int(min_hist):
        return True
    if settings.get("GATHER_ENGINE_RULE") != "count":
        return False
    long_h = int(settings.get("GATHER_ENGINE_LONG_HIST"))
    return sum(h >= long_h for h in hs) >= int(settings.get("GATHER_ENGINE_LONG_COUNT"))


def use(hists) -> bool:
    """The engine for a packed chunk whose segment histories are ``hists`` (tokens, the chunk header's starts):
    PACKED_GATHER_ENGINE=on and ``pick`` with GATHER_ENGINE_MIN_HIST (shorter chunks keep GH.1's basic plan, where the
    engine's host calls cost more than its hiding gains); GATHER_ENGINE_ALWAYS=on (EA.1): every history."""
    return on() and (always() or pick(hists, int(settings.get("GATHER_ENGINE_MIN_HIST"))))


def always() -> bool:
    """GATHER_ENGINE_ALWAYS=on (EA.1, call-time, read per chunk): the engine at every history on both paths (no
    history threshold: GATHER_ENGINE_MIN_HIST / SINGLE_GATHER_ENGINE_MIN_HIST ignored)."""
    return settings.get("GATHER_ENGINE_ALWAYS") == "on"


def table_on_device() -> bool:
    """GATHER_TABLE_SOURCE=device (DT.1, call-time, read per engine chunk)."""
    return settings.get("GATHER_TABLE_SOURCE") == "device"


class force:
    """``with force(False):`` the engine off whatever the settings say (warm-up of GH.1's plan at the histories the
    engine takes when on: both paths' programs built at startup, rule 20)."""

    def __init__(self, value):
        self.value, self.prev = value, None

    def __enter__(self):
        self.prev, _FORCE[0] = _FORCE[0], self.value
        return self

    def __exit__(self, *exc):
        _FORCE[0] = self.prev
        return False


def _addr(t) -> int:
    return int(t if isinstance(t, int) else t.buffer_address())


def _dram_interleaved(t) -> bool:
    if isinstance(t, int):
        return True
    mc = t.memory_config()
    return mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def place_cores(mesh, place: str, need: int) -> list:
    """The engine's cores (logical): ``col11`` the grid's last column from row 0 (tt/gather_hide.Split's gather
    sub-device on the Galaxy), ``row0`` the grid's first row from column 0 (under the Ethernet row). The home first."""
    g = mesh.compute_with_storage_grid_size()
    if place == "row0":
        assert need <= int(g.x), f"gather engine: {need} cores, row 0 has {g.x}"
        return [ttnn.CoreCoord(x, 0) for x in range(need)]
    assert place == "col11", place
    assert need <= int(g.y), f"gather engine: {need} cores, the column has {g.y}"
    return [ttnn.CoreCoord(int(g.x) - 1, y) for y in range(need)]


class Engine:
    """The gather engine of one mesh and placement (made once; module docstring)."""

    def __init__(self, mesh, nlinks: int, place: str = "col11", signal_core=None):
        from .mesh_plan import mesh_plan
        from .window_send import _torus

        self.mesh, self.place = mesh, place
        self.R_mesh, self.C = tuple(mesh.shape)
        self.n = self.R_mesh * self.C
        assert 1 < self.n <= 8 * NW, self.n
        self.L = int(nlinks)
        self.torus = tuple(_torus(mesh))
        self.chips, _, _ = mesh_plan(mesh, self.L, self.torus)
        self.payload = min(int(ttnn.get_tt_fabric_max_payload_size_bytes()), 6208) // 64 * 64  # (owner: <= 6208 B)
        nports = max(len(p) for p in self.chips.values()) * self.L
        self.cores = place_cores(mesh, place, 1 + nports)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        hc = self.cores[0]
        hcrs = ttnn.CoreRangeSet([ttnn.CoreRange(hc, hc)])
        # (load time: the control word and the cursor on every engine core, the slot counters on the home core)
        self.sems = [ttnn.create_global_semaphore(mesh, crs, 0, ttnn.BufferType.L1_SMALL) for _ in range(2)]
        self.sems += [ttnn.create_global_semaphore(mesh, hcrs, 0, ttnn.BufferType.L1_SMALL) for _ in range(NSLOT)]
        self.sem_addr = [int(ttnn.get_global_semaphore_address(s)) for s in self.sems]
        assert len(self.cores) <= PROGP, len(self.cores)
        self.table = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, MAXP + PROGP, TW]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        groups = []
        for r in range(self.R_mesh):
            for c in range(self.C):
                gq = []
                for d in sorted(self.chips[(r, c)]):
                    p = self.chips[(r, c)][d]
                    for li in range(self.L):
                        gq += [int(p["peer"][0]), int(p["peer"][1]), int(p["links"][li]), li]
                groups.append(gq)
        consts = [self.n, self.C, self.L, NS, NW, BATCH, SPIN, TW, self.payload, NSLOT, int(hc.x), int(hc.y)]
        consts += [len(self.cores) - 1]
        for pc in self.cores[1:]:
            consts += [int(pc.x), int(pc.y)]
        self.plan = ttnn.bringup.ds41.gather_engine_plan(0, self.R_mesh, self.C, consts, groups, self.sem_addr)
        g = mesh.compute_with_storage_grid_size()
        if signal_core is None:  # (a core of the compute side: (0, 0), or (0, 1) when the engine holds row 0)
            signal_core = (0, 1) if place == "row0" else (0, 0)
        self.signal_core = tuple(signal_core)
        assert self.signal_core not in {(int(c.x), int(c.y)) for c in self.cores}, self.signal_core
        assert 0 <= self.signal_core[0] < g.x and 0 <= self.signal_core[1] < g.y
        sc = [self.signal_core[0], self.signal_core[1], len(self.cores)]
        for c in self.cores:
            sc += [int(c.x), int(c.y)]
        self.splan = ttnn.bringup.ds41.gather_engine_plan(1, self.R_mesh, self.C, sc, [], [self.sem_addr[0]])
        # GZ.1: the device ready word (GE.1's cursor semaphore): the same signal program on its address
        self.rplan = ttnn.bringup.ds41.gather_engine_plan(1, self.R_mesh, self.C, sc, [], [self.sem_addr[1]])
        # DT.1: the table derive (one core a chip, the signal core: outside the regions, on the full grid)
        from .glued_derive import HDR_WORDS

        self.hdr_bytes = 4 * HDR_WORDS
        dc = [self.signal_core[0], self.signal_core[1], TW, MAXP + PROGP, MAXP, NS, W_SRC, W_A, W_B, self.hdr_bytes]
        self.dplan = ttnn.bringup.ds41.gather_engine_plan(2, self.R_mesh, self.C, dc, [], [])
        self._tpl: dict = {}  # DT.1: plan shape -> device template (insertion order = recency)
        self.gen, self.tag, self.np = 0, 0, 0
        self._stage = None  # (GE.2: write_table_staged's host buffer, made on first use)
        self.launches = 0  # (diagnostic, tests)

    # ------------------------------------------------------------------ the table
    def piece(
        self,
        out,
        R: int,
        axis: int,
        page: int,
        entries: list,
        dest: list,
        ready: int,
        slot: int,
        quantum_us: float,
        oob: bool = False,
        mcast: bool = False,
    ) -> list:
        """One piece's words: ``entries`` [(record buffer, lo, hi)] (<= NS; pages [lo, hi) of every owner; a None
        buffer: an entry no chip receives), ``dest`` per chip (chip-linear) its entry index or None, ``ready`` its
        ready-event bit, ``slot`` its deadline slot. The quantum: the pages a chip sends in ~``quantum_us`` (every
        destination of a group of G chips: G - 1 copies of a page), at least one packet a link. ``mcast`` (GS.1): a
        whole-mesh piece whose every chip receives the same entry, sent as 2D multicast branches (a torus fabric only;
        ``mcast_ok``)."""
        assert 0 < len(entries) <= NS and len(dest) == self.n, (len(entries), len(dest))
        assert page % 64 == 0 and 0 < page <= self.payload, (page, self.payload)
        assert 0 <= ready < 32 and 0 <= slot < NSLOT, (ready, slot)
        assert _dram_interleaved(out), "gather engine: every buffer DRAM interleaved"
        k = max(1, self.payload // page)
        G = self.n if axis == 0 else self.R_mesh
        if mcast:
            assert self.mcast_ok(axis, dest), ("GS.1: a multicast piece: the whole mesh, every chip one entry", dest)
        rate = MCAST_BYTES_US if mcast else SEND_BYTES_US
        q = max(k * self.L, int(quantum_us * rate / (page * max(1, G - 1))))
        w = [0] * TW
        w[W_OUT], w[W_R], w[W_AXIS], w[W_PAGE], w[W_K], w[W_Q] = _addr(out), int(R), int(axis), int(page), k, q
        w[W_READY], w[W_SLOT], w[W_FLAGS] = int(ready), int(slot), (F_OOB if oob else 0) | (F_MCAST if mcast else 0)
        a, b = None, 0
        for j, (t, lo, hi) in enumerate(entries):
            if t is None or int(hi) <= int(lo):
                continue
            assert _dram_interleaved(t), "gather engine: every buffer DRAM interleaved"
            assert 0 <= int(lo) <= int(hi) <= int(R), (lo, hi, R)
            w[W_SRC + j], w[W_LO + j], w[W_HI + j] = _addr(t), int(lo), int(hi)
            a = int(lo) if a is None else min(a, int(lo))
            b = max(b, int(hi))
        w[W_A], w[W_B] = (a or 0), b
        assert -(-(w[W_B] - w[W_A]) // q) < (1 << 16), "gather engine: a piece's quanta fit the cursor's 16 bits"
        for qd, e in enumerate(dest):
            v = NONE if e is None else int(e)
            assert v == NONE or 0 <= v < len(entries), (qd, e)
            w[W_MAP + qd // 8] |= v << (4 * (qd % 8))
        return w

    def mcast_ok(self, axis: int, dest: list) -> bool:
        """GS.1: a piece can be multicast: the whole mesh (axis 0), every chip a destination of one entry, on a 2D torus
        (the branches wrap both rings: the port kernel's N / S / E / W half-rings)."""
        return axis == 0 and all(self.torus) and len(set(dest)) == 1 and dest[0] is not None

    def write_table(self, pieces: list) -> None:
        """A chunk's table (every chip the same) with every core's progress page zeroed (GZ.1: each core's quanta sent
        a piece; every walk from the start) and a new tag."""
        import torch

        t0 = time.perf_counter()
        assert len(pieces) <= min(MAXP, 255), len(pieces)
        t = torch.zeros(1, 1, MAXP + PROGP, TW, dtype=torch.int64)
        for i, w in enumerate(pieces):
            t[0, 0, i] = torch.tensor(w, dtype=torch.int64)
        host = ttnn.from_torch(
            t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
        )
        ttnn.copy_host_to_device_tensor(host, self.table)
        self.np = len(pieces)
        self.tag = self.tag % 255 + 1
        _host("table", t0)

    def _staged_table(self):
        """GE.2 (GATHER_ENGINE_HOST=v2): the table's mesh host tensor, made once: every chip's shard is the SAME host
        bytes (one shard repeated, as tt/engram.py's staging), written in place through a uint32 view."""
        st = self._stage
        if st is None:
            import numpy as np
            import torch

            one = ttnn.from_torch(
                torch.zeros(1, 1, MAXP + PROGP, TW, dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            host = ttnn.from_host_shards([one] * self.n, self.mesh.shape)
            dist = host.host_buffer()
            views = [
                torch.from_dlpack(dist.get_shard(ttnn.MeshCoordinate(r, c)))
                for r in range(self.R_mesh)
                for c in range(self.C)
            ]
            words = []
            for v in views:  # (one view a distinct host buffer: every chip's shard shares one in practice)
                if all(v.data_ptr() != w[0].data_ptr() for w in words):
                    words.append((v, v.numpy().view(np.uint32).reshape(MAXP + PROGP, TW)))
            st = self._stage = (host, [w for _, w in words], views)
        return st

    def write_table_staged(self, pieces: list) -> None:
        """GE.2 (GATHER_ENGINE_HOST=v2): ``write_table``'s bytes (the pieces, every other row and every progress page
        zero) written into the staged host buffer in place and copied to the device in one call (it releases the GIL
        and has copied the bytes into the command queue when it returns, so the buffer is reused next chunk); no torch
        rows and no from_torch a chunk."""
        t0 = time.perf_counter()
        n = len(pieces)
        assert n <= min(MAXP, 255), n
        host, words, _ = self._staged_table()
        for w in words:
            if n:
                w[:n] = pieces
            w[n:] = 0
        ttnn.copy_host_to_device_tensor(host, self.table)
        self.np = n
        self.tag = self.tag % 255 + 1
        _host("table", t0)

    # ------------------------------------------------------------------ DT.1: the table derived on the device
    def dpiece(
        self,
        out,
        R: int,
        axis: int,
        page: int,
        entries: list,
        dest: list,
        ready: int,
        slot: int,
        quantum_us: float,
        oob: bool = False,
        mcast: bool = False,
    ) -> tuple:
        """``piece``'s arguments with DERIVED entries: ``entries`` [(record buffer, kind, seg, C, M, sh, mul)]
        (kind D_RANGE / D_TAIL; seg: the header segment whose actual_start the entry reads, SEG_VALUE: the launch's
        start). Returns (the static key: buffer addresses and every static word's input, the arguments): no words are
        built here; ``write_table_derived`` makes a template on a new key only."""
        ek = tuple(
            (_addr(t), int(k), int(sg), int(C), int(M), int(sh), int(mul)) for t, k, sg, C, M, sh, mul in entries
        )
        key = (_addr(out), int(R), int(axis), int(page), ek, tuple(dest), int(ready), int(slot), float(quantum_us))
        return key + (bool(oob), bool(mcast)), (out, entries, dest)

    def template(self, dpieces: list):
        """The device template of a plan shape (made once: the static rows by ``piece``, with every derived entry's
        range a placeholder, then one descriptor page a piece; ``TEMPLATES_MAX`` kept, least recently used freed)."""
        key = tuple(k for k, _ in dpieces)
        t = self._tpl.pop(key, None)
        if t is None or not t.is_allocated():
            import torch

            assert len(dpieces) <= min(MAXP, 255), len(dpieces)
            rows = torch.zeros(1, 1, MAXP + PROGP + MAXP, TW, dtype=torch.int64)
            for i, (k, (out, entries, dest)) in enumerate(dpieces):
                R, axis, page, _, _, ready, slot, q_us, oob, mcast = k[1:]
                ph = [(t_, 0, 1) for t_, *_ in entries]  # (placeholders: every entry's words but its range)
                w = self.piece(out, R, axis, page, ph, list(dest), ready, slot, q_us, oob=oob, mcast=mcast)
                d = [0] * TW
                d[0] = 1
                for j, (_, kind, sg, C, M, sh, mul) in enumerate(entries):
                    assert kind in (D_RANGE, D_TAIL, D_TAIL_END) and 0 <= sg <= SEG_VALUE and 0 <= sh < 32, (
                        kind,
                        sg,
                        sh,
                    )
                    assert 0 < C and 0 <= M and 0 < mul, (C, M, mul)
                    d[1 + 4 * j : 5 + 4 * j] = [kind | (sg << 8) | (sh << 16), C, M, mul]
                rows[0, 0, i] = torch.tensor(w, dtype=torch.int64)
                rows[0, 0, MAXP + PROGP + i] = torch.tensor(d, dtype=torch.int64)
            t = ttnn.from_torch(
                rows,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            while len(self._tpl) >= TEMPLATES_MAX:
                old = self._tpl.pop(next(iter(self._tpl)))
                if old.is_allocated():
                    ttnn.deallocate(old)
            HOST_S.setdefault("templates", [0.0, 0])[1] += 1
        self._tpl[key] = t
        return t

    def write_table_derived(self, dpieces: list, hdr=None, start: int = 0, check: list | None = None, kind="") -> None:
        """DT.1 (GATHER_TABLE_SOURCE=device): the chunk's table derived on the device: the plan shape's template
        (``template``) and the chunk header ``hdr`` ((tensor, byte offset): tt/glued_derive.Derive.hdr) or, with no
        header, ``start`` (a single request's) -> the table, every progress page zeroed, by one DERIVE launch (runtime
        args only: the header's offset, the start); a new tag. ``check`` (diagnostic, CHECK): the host-built pieces of
        the same chunk, compared with the table read back from every chip."""
        t0 = time.perf_counter()
        n = len(dpieces)
        tpl = self.template(dpieces)
        io = [self.table, tpl]
        vals = [0, int(start) & 0xFFFFFFFF]
        if hdr is not None:
            io.append(hdr[0])
            vals[0] = int(hdr[1])
        ttnn.bringup.ds41.gather_engine(io, self.dplan, vals)
        self.np = n
        self.tag = self.tag % 255 + 1
        _host("table", t0)
        if check is not None and CHECK is not None:
            CHECK.append(self._check(check, kind))

    def _check(self, pieces: list, kind: str) -> dict:
        """(diagnostic) the derived table on every chip vs ``write_table``'s bytes of ``pieces``."""
        import torch

        want = torch.zeros(MAXP + PROGP, TW, dtype=torch.int64)
        for i, w in enumerate(pieces):
            want[i] = torch.tensor(w, dtype=torch.int64)
        bad = []
        for i, sh in enumerate(ttnn.get_device_tensors(self.table)):
            got = ttnn.to_torch(sh).reshape(MAXP + PROGP, TW).to(torch.int64) & 0xFFFFFFFF
            if not torch.equal(got, want & 0xFFFFFFFF):
                bad.append(i)
        return dict(kind=kind, equal=not bad, bad_chips=bad, chips=self.n, pieces=len(pieces))

    # ------------------------------------------------------------------ launches
    def region(self, ready: int, oob: int | None = None, look: bool = False, dyn: bool = False) -> int:
        """Launch the walk beside a region's compute (its cores' sub-device); returns the launch's generation (the
        control words ``signal`` writes for it). ``look`` (GZ.1, OV-108): a not-ready piece is passed over for the next
        ready one in table order (off: the walk stops there, GE.1). ``dyn`` (GZ.1): the ready word's bits (``ready_bits``,
        written in queue order during the region) count too, and a walk with nothing ready waits for them or STOP."""
        t0 = time.perf_counter()
        self.gen = (self.gen + 1) & 0x3FFFFFFF
        vals = [MODE_REGION, self.gen, int(ready) & 0xFFFFFFFF, 0, 0, self.tag, self.np]
        vals += [NO_PIECE if oob is None else int(oob), int(bool(look)) | (2 if dyn else 0), MAXP]
        ttnn.bringup.ds41.gather_engine([self.table], self.plan, vals, mesh_program=fabric_mesh())  # (OP.1)
        self.launches += 1
        _host("region", t0)
        return self.gen

    def signal(self, state: int, gen: int | None = None) -> None:
        """The control word of launch ``gen`` (default: the last): ST_RUN / ST_BACKOFF / ST_STOP, from the signal core
        (in queue order on its sub-device: after the compute step before it)."""
        t0 = time.perf_counter()
        g = self.gen if gen is None else gen
        ttnn.bringup.ds41.gather_engine([self.table], self.splan, [((g << 2) | int(state)) & 0xFFFFFFFF])
        _host("signal", t0)

    def ready_bits(self, bits: int, gen: int | None = None) -> None:
        """GZ.1: ready bits 0-7 for launch ``gen`` (default: the last) from the compute side, in queue order after the
        step before it (the launch must be ``dyn``)."""
        t0 = time.perf_counter()
        g = self.gen if gen is None else gen
        assert 0 <= int(bits) < 256, bits
        ttnn.bringup.ds41.gather_engine([self.table], self.rplan, [(((g & 0xFFFFFF) << 8) | int(bits)) & 0xFFFFFFFF])
        _host("ready", t0)

    def drain(self, upto: int, slots: int, oob: int | None = None) -> None:
        """Every piece before ``upto`` sent (the out-of-band piece ``oob`` whole first), then the arrivals of the
        deadline slots in the bit mask ``slots`` awaited on every chip and taken back."""
        assert 0 <= int(slots) < (1 << NSLOT), slots
        t0 = time.perf_counter()
        vals = [MODE_DRAIN, self.gen, 0, int(upto), int(slots), self.tag, self.np]
        vals += [NO_PIECE if oob is None else int(oob), 0, MAXP]
        ttnn.bringup.ds41.gather_engine([self.table], self.plan, vals, mesh_program=fabric_mesh())  # (OP.1)
        self.launches += 1
        _host("drain", t0)


_ENG: dict = {}


def engine(mesh, place: str | None = None) -> Engine:
    """The mesh's engine for ``place`` (default: the setting GATHER_ENGINE_PLACE), made once."""
    from .owned_gather import links

    place = place or "col11"  # (GATHER_ENGINE_PLACE=col11, its only value since CU.1; row0 removed)
    key = (id(mesh), place)
    hit = _ENG.get(key)
    if hit is None or hit[0] is not mesh or hit[1].L != links():
        hit = _ENG[key] = (mesh, Engine(mesh, links(), place))
    return hit[1]

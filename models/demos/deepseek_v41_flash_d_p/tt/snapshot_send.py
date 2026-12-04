# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CHEAP_CCL=on (P.65, OV-45): the served window snapshot of one layer as ONE prepared program a call.

WINDOW_KV_KEEP=snapshot128 (P.42) writes, after each layer's window write, the 128-row served snapshot into every
chip's (slot, layer) slab: snapshot rows [32 b, 32 b + 32) (block b = 0..3) hold the positions of one 32-row ring
block, read from

    zero    no position < cap (cap < 128, or rows the ring does not hold): zeros
    local   a ring block every chip holds (WindowRing.own None): each chip copies its own ring rows
    owned   a ring block only chip o holds (write_own): chip o's ring rows, on every chip

The legacy path (CHEAP_CCL=legacy, tt/attention._snapshot_rows) gathers every chip's whole 192-row ring over the
mesh (two high_bw_all_gathers, TP then SP: ~6 MB into each chip), slices the owner's rows, concatenates them and
writes them with update_padded_kv_cache: 4-6 launches a layer. This program moves only the owner's rows, once per
chip, over a broadcast tree of 1-hop fabric unicasts:

    tree(o)    the parent of chip (r, c) != o = (r0, c0) is its neighbour one step toward o along X (its row) while
               c != c0, else along Y (o's column): o sends down its column and along its row, each chip of o's
               column along its row (torus wraps where the open fabric has them; ties as tt-metal's routing tables)
    home core  (logical (0, 0)): zero / local / own blocks into its slab; for every block it receives, waits for the
               block's arrival counter (a global semaphore, one a block), tells its port cores that relay the block
               (a program semaphore a block), then takes the arrivals back (an atomic add of -1: a sender one call
               ahead keeps its increment)
    port core  (one per direction this chip sends in: logical (1 + d, 0), its own fabric connection to that
               neighbour): per block it sends, the 32 rows (from its ring when it owns the block, else from its slab
               after the home core's signal) into the child's slab rows, packets of whole rows (consecutive slab rows
               in one DRAM page run in one packet), the block's last packet carrying the child's arrival increment
               (fused, after its write)

Programs are built per block pattern (the (kind, owner) of the 4 blocks; one pattern in steady state: the last chip
owns all 4) and io geometry (FIX.32, DS41-277: the ring's and the slab's shape, dtype, layout and memory config, what
the TensorAccessor compile-time args hold; an ND-sharded accessor takes the outermost page coordinate modulo the
tensor's first dim, so a program built for a ladder cache's 1-batch slab wrote every engine slab's (slot, layer) into
batch 0) and dispatched prepared (ttnn.bringup.prepare_program / run_prepared, OV-23): io [ring, slab], per-call
values the slab's first page (its (slot, layer) batch) and the 4 ring rows. Data movement only: the slab's bytes equal
the legacy path's (tests/test_snapshot_send.py).

NC.3 (OWNER 2026-11-27, native C++ port series): every form (static, dynamic, multi) runs as the native C++ op
ttnn.layer_send (ttnn/cpp/ttnn/operations/layer_send: the same kernels moved verbatim, the static pattern's plan
ported to C++; this module's routes made once into a ttnn.layer_send_plan). P1.8 (OWNER 2026-12-01): the Python
prepared route is gone with ttnn.bringup.prepare_program / run_prepared. CU.1 (OWNER 2026-12-02) removed the Python
kernel strings and descriptor builders (``_build`` / ``_build_dyn`` / ``_multi_build``; bringup/REMOVED.md); the native
op carries the kernels. ``_TREE_CODE`` stays (tests/packed/test_snapshot_dyn_host.py runs it on the host)."""

from __future__ import annotations

import ttnn

from .packed import GLUED_MAX
from .settings import fabric_mesh, settings

HOME = (0, 0)  # the home core (logical); port core of direction d at (1 + d, 0)
DIRS = ("Y+", "Y-", "X+", "X-")
BLOCKS = 4  # snapshot blocks of 32 rows (SNAP = 128)
BROWS = 32
CODE_ZERO, CODE_LOCAL = 0xFFFFFFFF, 0xFFFFFFFE  # PB.7C dynamic: a block's code (else its owner's chip-linear index)
ZERO, LOCAL, RECV = 0, 1, 2  # home core's kind of a block (LOCAL: a copy of its own ring rows: local or owned)
NONE, FROM_RING, FROM_SLAB = 0, 1, 2  # port core's role for a block


# POS_DYNAMIC=on (MB.2; the batching branch's PB.7C, PACKED_GLUED_DYNAMIC): the same transport with the block pattern
# as per-run VALUES (each block's code: CODE_ZERO, CODE_LOCAL or its owner's chip-linear index): every chip derives its
# home kinds, relay masks and port roles from the codes and its own place (tree(): X toward the owner's column, then Y;
# wraps as the fabric's tables), so ONE program a geometry serves every pattern (no program a last chunk's cap). Every
# chip runs a port core for each of its fabric neighbours (a port without a block this call opens and closes its
# connection only).
_TREE_CODE = r"""
constexpr uint32_t CODE_ZERO = 0xFFFFFFFFu;
constexpr uint32_t CODE_LOCAL = 0xFFFFFFFEu;
// block b's code from the packed word (8 bits a block: 0xFF zero, 0xFE local, else the owner's chip-linear index)
inline uint32_t snap_code(uint32_t cp, uint32_t b) {
    const uint32_t c = (cp >> (8 * b)) & 0xFFu;
    return c == 0xFFu ? CODE_ZERO : c == 0xFEu ? CODE_LOCAL : c;
}
inline int32_t snap_step(uint32_t n, uint32_t a, uint32_t b, uint32_t wrap) {
    if (wrap) {
        const uint32_t f = (b + n - a) % n;
        return f * 2 <= n ? 1 : -1;
    }
    return b > a ? 1 : -1;
}
// the parent of chip (r, c) in the broadcast tree from (r0, c0) (snapshot_send.tree)
inline void snap_parent(uint32_t r, uint32_t c, uint32_t r0, uint32_t c0, uint32_t R, uint32_t C, uint32_t wx,
                        uint32_t wy, uint32_t& pr, uint32_t& pc) {
    if (c != c0) {
        pr = r;
        pc = (c + C + snap_step(C, c, c0, wx)) % C;
    } else {
        pr = (r + R + snap_step(R, r, r0, wy)) % R;
        pc = c;
    }
}
// chip (nr, nc) is my child in the tree of owner code o
inline bool snap_child(uint32_t o, uint32_t mr, uint32_t mc, uint32_t nr, uint32_t nc, uint32_t R, uint32_t C,
                       uint32_t wx, uint32_t wy) {
    const uint32_t r0 = o / C, c0 = o % C;
    if (nr == r0 && nc == c0) {
        return false;
    }
    uint32_t pr = 0, pc = 0;
    snap_parent(nr, nc, r0, c0, R, C, wx, wy, pr, pc);
    return pr == mr && pc == mc;
}
"""


def _geom(t: ttnn.Tensor) -> tuple:
    """FIX.32 (DS41-277): what a program's TensorAccessor compile-time args of ``t`` depend on (only the address is
    patched per call): shape, dtype, layout, memory config (ND shard spec included)."""
    return (tuple(t.shape), t.dtype, t.layout, t.memory_config())


def _step(n: int, a: int, b: int, wrap: bool) -> int:
    """+1 / -1: the step from a toward b on an axis of n (ring: the shorter way, a tie +1, as the fabric's tables)."""
    if wrap:
        f = (b - a) % n
        return 1 if f * 2 <= n else -1
    return 1 if b > a else -1


def tree(R: int, C: int, owner: tuple, wrap_x: bool, wrap_y: bool) -> dict:
    """{chip: parent} of the broadcast tree from ``owner`` (module docstring): X toward the owner's column first, then
    Y toward its row (so the owner's column is reached first, then every row from it)."""
    r0, c0 = owner
    par = {}
    for r in range(R):
        for c in range(C):
            if (r, c) == owner:
                continue
            if c != c0:
                par[(r, c)] = (r, (c + _step(C, c, c0, wrap_x)) % C)
            else:
                par[(r, c)] = ((r + _step(R, r, r0, wrap_y)) % R, c)
    return par


def _pack_blocks(n: int, blocks) -> tuple[int, int]:
    """(the 4 ring rows, the 4 block codes) packed 8 bits a block (PB.7C dynamic / PB.9G multi)."""
    rrp, cp = 0, 0
    for b, (k, rr) in enumerate(blocks):
        c = 0xFF if k == "zero" else 0xFE if k == "local" else int(k)
        assert 0 <= c <= 0xFF and (c >= 0xFE or c < n) and 0 <= int(rr) < 256, (k, rr)
        rrp |= int(rr) << (8 * b)
        cp |= c << (8 * b)
    return rrp, cp


class SnapshotSend:
    """The window snapshot write of every layer on one mesh (module docstring). ``__call__(ring, slab, page0,
    blocks)``: ring [1, 1, 192, 512] bf16 ROW_MAJOR (the layer's ring; each chip its own), slab the served snapshot
    tensor [batches, 1, 128, 512] bf16 ROW_MAJOR (ND-sharded or interleaved), page0 = batch x 128 (its (slot, layer)
    first row), blocks = 4 x (kind, ring row): kind 'zero', 'local' or the owner's chip-linear index."""

    def __init__(self, mesh):
        from .mesh_plan import mesh_plan
        from .window_send import _torus

        self.mesh = mesh
        self.R, self.C = tuple(mesh.shape)
        self.n = self.R * self.C
        assert self.n > 1, "the snapshot send needs at least two chips"
        self.chips, self.nb, (self.wrap_x, self.wrap_y) = mesh_plan(mesh, 1, _torus(mesh))
        payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        self.page = 1024
        k = max(1, min(BROWS, payload // self.page))
        while BROWS % k:
            k -= 1
        self.k = k  # rows a packet (a divisor of 32)
        hc = ttnn.CoreCoord(*HOME)
        hcrs = ttnn.CoreRangeSet([ttnn.CoreRange(hc, hc)])
        # (load time: one arrival counter a block on the home core, left at 0 after every call)
        self.sems = [ttnn.create_global_semaphore(mesh, hcrs, 0, ttnn.BufferType.L1_SMALL) for _ in range(BLOCKS)]
        self.sem_addr = [int(ttnn.get_global_semaphore_address(s)) for s in self.sems]
        v = mesh.worker_core_from_logical_core(hc)
        self.home_xy = (int(v.x), int(v.y))
        self.port_xy = []
        for d in range(len(DIRS)):
            w = mesh.worker_core_from_logical_core(ttnn.CoreCoord(HOME[0] + 1 + d, HOME[1]))
            self.port_xy.append((int(w.x), int(w.y)))
        self.trees = {}
        # NC.3: every chip's fabric neighbours in mesh_plan's order (dir, peer row, peer col, link) and the native plans
        self._hops = []
        for r in range(self.R):
            for c in range(self.C):
                hs = []
                for d, port in self.chips[(r, c)].items():
                    pr = tuple(port["peer"])
                    hs.append((DIRS.index(d), int(pr[0]), int(pr[1]), int(port["links"][0]), 0, 0))
                self._hops.append(hs)
        self._nplans = {}

    def _nplan(self, kind: int, pattern=()):
        """NC.3: the ttnn.layer_send plan of one form (static: one a block pattern), made once."""
        key = (kind, tuple(pattern))
        plan = self._nplans.get(key)
        if plan is None:
            from .window_send import K_SNAP_MULTI, native_plan

            consts = [self.page, self.k] + ([WAIT_LIMIT] if kind == K_SNAP_MULTI else [])
            sems = self.msem_addr if kind == K_SNAP_MULTI else self.sem_addr
            wraps = (self.wrap_x, self.wrap_y)
            plan = self._nplans[key] = native_plan(self.mesh, kind, self._hops, consts, sems, pattern, wraps)
        return plan

    def _tree(self, o: int) -> dict:
        if o not in self.trees:
            self.trees[o] = tree(self.R, self.C, divmod(o, self.C), self.wrap_x, self.wrap_y)
        return self.trees[o]

    def _dir(self, a: tuple, b: tuple) -> int:
        """Index in DIRS of the port of chip a whose neighbour is b."""
        for d, p in self.chips[a].items():
            if tuple(p["peer"]) == tuple(b):
                return DIRS.index(d)
        raise AssertionError(f"snapshot send: {a} -> {b} is not a fabric neighbour")

    def plan(self, pattern: tuple) -> dict:
        """Per chip (r, c): home kinds [4], {port d: roles [4]}, the relay masks [4] (bit k: the k-th used port)."""
        out = {}
        for r in range(self.R):
            for c in range(self.C):
                out[(r, c)] = dict(kinds=[ZERO] * BLOCKS, ports={}, masks=[0] * BLOCKS)
        for b, kind in enumerate(pattern):
            if kind in ("zero", "local"):
                for ch in out.values():
                    ch["kinds"][b] = ZERO if kind == "zero" else LOCAL
                continue
            o = divmod(int(kind), self.C)
            par = self._tree(int(kind))
            for ch, v in out.items():
                v["kinds"][b] = LOCAL if ch == o else RECV
            for child, parent in par.items():
                d = self._dir(parent, child)
                roles = out[parent]["ports"].setdefault(d, [NONE] * BLOCKS)
                roles[b] = FROM_RING if parent == o else FROM_SLAB
        for v in out.values():
            ds = sorted(v["ports"])
            for b in range(BLOCKS):
                for k, d in enumerate(ds):
                    if v["ports"][d][b] == FROM_SLAB:
                        v["masks"][b] |= 1 << k
        return out

    def _call_dyn(self, ring: ttnn.Tensor, slab: ttnn.Tensor, page0: int, blocks) -> None:
        io = [ring, slab]
        from .window_send import K_SNAP_DYN

        rrp, cp = _pack_blocks(self.n, blocks)
        ttnn.bringup.ds41.layer_send(io, self._nplan(K_SNAP_DYN), [int(page0), rrp, cp])

    def __call__(self, ring: ttnn.Tensor, slab: ttnn.Tensor, page0: int, blocks) -> None:
        assert len(blocks) == BLOCKS, blocks
        if once_on():  # SN.1 (PACKED_SNAPSHOT_SEND=once): the owners' multicast, one item
            return self.once([(ring, slab, page0, blocks)])
        from .page_copy import dyn

        if dyn("snap"):  # PB.7C (glued layouts) / MB.2 (a last chunk's cap): one program for every pattern
            assert int(ring.shape[-1]) == 512 and ring.dtype == ttnn.bfloat16, (ring.shape, ring.dtype)
            assert int(slab.shape[-1]) == 512 and int(slab.shape[-2]) == BLOCKS * BROWS, slab.shape
            return self._call_dyn(ring, slab, page0, blocks)
        assert int(ring.shape[-1]) == 512 and ring.dtype == ttnn.bfloat16, (ring.shape, ring.dtype)
        assert int(slab.shape[-1]) == 512 and int(slab.shape[-2]) == BLOCKS * BROWS, slab.shape
        pattern = tuple(k if k in ("zero", "local") else int(k) for k, _ in blocks)
        io = [ring, slab]
        from .window_send import K_SNAP_STATIC

        codes = [0xFF if k == "zero" else 0xFE if k == "local" else int(k) for k in pattern]
        plan = self._nplan(K_SNAP_STATIC, codes)
        ttnn.bringup.ds41.layer_send(io, plan, [int(page0)] + [int(rr) for _, rr in blocks])


# appended to tt/snapshot_send.py (PB.9G)

# ---------------------------------------------------------------------------------------------- PB.9G: every segment
MAX_SEGS = GLUED_MAX  # (tt/packed.GLUED_MAX, PK8.1 PACKED_SEGS_MAX: segments a chunk; arrival counters 4 a segment)
WAIT_LIMIT = 1 << 30  # (bounded waits: spins before a wait gives up, PACKED_RULES)


def multi_ok(self, items: list) -> bool:
    """``multi`` can take these snapshots in one program: 2..MAX_SEGS of them, every ring and every slab of one
    geometry (one accessor kind each; FIX.32)."""
    if not 1 < len(items) <= MAX_SEGS:
        return False
    r0, s0 = _geom(items[0][0]), _geom(items[0][1])
    return all(_geom(r) == r0 and _geom(s) == s0 for r, s, _, _ in items[1:])


def multi(self, items: list) -> None:
    """PB.9G (chip-aligned packed lanes): every segment's snapshot of a layer in ONE prepared program (``items``
    [(ring, slab, page0, blocks)] as ``__call__``'s; one arrival counter a (segment, block)): the same bytes as one
    ``__call__`` a segment, 1 mesh program launch a layer instead of one a segment."""
    if getattr(self, "msems", None) is None:
        hc = ttnn.CoreCoord(*HOME)
        hcrs = ttnn.CoreRangeSet([ttnn.CoreRange(hc, hc)])
        self.msems = [
            ttnn.create_global_semaphore(self.mesh, hcrs, 0, ttnn.BufferType.L1_SMALL) for _ in range(4 * MAX_SEGS)
        ]
        self.msem_addr = [int(ttnn.get_global_semaphore_address(s)) for s in self.msems]
    from .window_send import K_SNAP_MULTI

    vals = []
    for _, _, page0, blocks in items:
        assert len(blocks) == BLOCKS, blocks
        vals += [int(page0), *_pack_blocks(self.n, blocks)]
    io = [it[0] for it in items] + [it[1] for it in items]
    ttnn.bringup.ds41.layer_send(io, self._nplan(K_SNAP_MULTI), vals)


SnapshotSend.multi = multi
SnapshotSend.multi_ok = multi_ok


# ------------------------------------------------------------------------------------- SN.1: once (owners' multicast)
K_SNAP_ONCE = 8  # (ttnn.bringup.ds41.layer_send kind SNAP_ONCE)
ONCE_LINKS = 4  # links a direction at most (port cores (1 + dir, link) of rows 0..3)
ONCE_GROUPS = 4  # row groups a half batch of a port core (its reads of the next half overlap the sends)
_ONCE_FORCE = [None]  # (force_snapshot_send: runtime.compile warms both PACKED_SNAPSHOT_SEND values)


class force_snapshot_send:
    """Context: PACKED_SNAPSHOT_SEND = ``value`` for the snapshot sends inside, whatever the setting (runtime.compile
    warms both values' programs)."""

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.prev = _ONCE_FORCE[0]
        _ONCE_FORCE[0] = self.value

    def __exit__(self, *a):
        _ONCE_FORCE[0] = self.prev


def mode() -> str:
    """PACKED_SNAPSHOT_SEND for this call (once / per_segment; force_snapshot_send first). Read per call."""
    return _ONCE_FORCE[0] or settings.get("PACKED_SNAPSHOT_SEND")


def once_on() -> bool:
    return mode() == "once"


def _once_hops(self) -> list:
    """Every chip's (dir, peer row, peer col, link, 0, 0) for each of its fabric neighbours and each of the first
    ONCE_LINKS forwarding links to it (one port core a (neighbour, link)); made once."""
    if getattr(self, "_ohops", None) is None:
        node = lambda rc: self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(*rc))
        out = []
        for r in range(self.R):
            for c in range(self.C):
                hs = []
                for d, port in self.chips[(r, c)].items():
                    pr = tuple(port["peer"])
                    links = list(ttnn.get_forwarding_link_indices(self.mesh, node((r, c)), node(pr)))[:ONCE_LINKS]
                    assert links, f"snapshot once: {(r, c)} -> {pr} has no forwarding link"
                    for lk in links:
                        hs.append((DIRS.index(d), int(pr[0]), int(pr[1]), int(lk), 0, 0))
                out.append(hs)
        self._ohops = out
    return self._ohops


def once_ok(self, items: list) -> bool:
    """``once`` can take these snapshots in one call: 1..MAX_SEGS of them, every ring and every slab of one geometry
    (one accessor config each; FIX.32)."""
    if not 1 <= len(items) <= MAX_SEGS:
        return False
    r0, s0 = _geom(items[0][0]), _geom(items[0][1])
    return all(_geom(r) == r0 and _geom(s) == s0 for r, s, _, _ in items[1:])


def once(self, items: list) -> None:
    """SN.1 (PACKED_SNAPSHOT_SEND=once): every given segment's snapshot of a layer in ONE call of the layer_send kind
    SNAP_ONCE (``items`` [(ring, slab, page0, blocks)] as ``__call__``'s): each block's owner multicasts its 32 rows
    once over the 2D fabric (4 branches x every link), straight into every chip's slab rows; the zero / local / own
    blocks are copied on each chip. One program for any count up to MAX_SEGS (the count and the blocks are values; io
    padded to MAX_SEGS by repeating the last item's tensors, never read). The same slab bytes as ``multi`` / one
    ``__call__`` a segment."""
    assert 1 <= len(items) <= MAX_SEGS, len(items)
    plan = getattr(self, "_oplan", None)
    if plan is None:
        from .window_send import native_plan

        hc = ttnn.CoreCoord(*HOME)
        hcrs = ttnn.CoreRangeSet([ttnn.CoreRange(hc, hc)])
        # (load time: the instance's first call is in runtime.compile's warm-up; the counter is left at 0 by every call)
        self.osem = ttnn.create_global_semaphore(self.mesh, hcrs, 0, ttnn.BufferType.L1_SMALL)
        consts = [self.page, self.k, MAX_SEGS, WAIT_LIMIT, ONCE_GROUPS]
        sems = [int(ttnn.get_global_semaphore_address(self.osem))]
        wraps = (self.wrap_x, self.wrap_y)
        plan = self._oplan = native_plan(self.mesh, K_SNAP_ONCE, _once_hops(self), consts, sems, (), wraps)
    vals = [len(items)]
    for _, _, page0, blocks in items:
        assert len(blocks) == BLOCKS, blocks
        vals += [int(page0), *_pack_blocks(self.n, blocks)]
    pad = MAX_SEGS - len(items)
    vals += [0, 0, 0xFFFFFFFF] * pad
    last = items[-1]
    io = [it[0] for it in items] + [last[0]] * pad + [it[1] for it in items] + [last[1]] * pad
    ttnn.bringup.ds41.layer_send(io, plan, vals, mesh_program=fabric_mesh())  # (OP.1)


def send_batch(batch: list) -> None:
    """A layer's collected snapshots (``batch`` [(instance, ring, slab, page0, blocks)], TtWindowCache.write_snapshot's
    batch) sent: PACKED_SNAPSHOT_SEND=once one ``once`` call a geometry group (each group its first item's instance:
    own arrival counter), per_segment one ``multi`` (PB.9G) or one call a segment."""
    items = [b[1:] for b in batch]
    if once_on():
        groups: dict = {}
        for snd, *it in batch:
            groups.setdefault((_geom(it[0]), _geom(it[1])), []).append((snd, tuple(it)))
        for its in groups.values():
            for i in range(0, len(its), MAX_SEGS):  # (each call its first item's instance: distinct counters)
                part = its[i : i + MAX_SEGS]
                part[0][0].once([it for _, it in part])
        return
    if batch[0][0].multi_ok(items):
        batch[0][0].multi(items)
    else:  # (one snapshot, or slabs / rings of different geometries: one program each)
        for snd, *it in batch:
            snd(*it)


SnapshotSend.once = once
SnapshotSend.once_ok = once_ok

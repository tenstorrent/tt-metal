# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone Ph1 (relpf/pone/PLAN.md, track "store"): P's store protocol. STORE (DS41_STORE) picks where P's per-request
state goes. slab (the default): P's own served slabs, nothing here runs (bit-identical to before). paged: the
compressed-KV rows and index keys a chunk writes ALSO go to the installed store (rel7's tt/p_store.PagedPStore: the
user's pages of rel7's paged pool, rel7's decode key slabs ``k_cache`` / ``k_head``), on the device, through the page
table, with no host read-back and no sync. ST-1 is the write path only: P still reads its own slab (ST-2 moves the
reads to ``kv_view`` / ``key_view`` / ``carry``, TODO(D1-D3)), so in ST-1 the paged store is a second writer.

Protocol (one request at a time; ST-5 makes the binding per user):

    bind(user, row, write_from, total, in_zone)   before the request's first chunk: user = rel7's global decode user,
                                                  row = its mesh row, write_from = the first position P writes (an APC
                                                  hit h, else 0), total = the prompt length the store must hold,
                                                  in_zone = P also writes rel7's replay zone (TODO(D4))
    chunk(lo, hi, chunk_size)                     before each chunk runs (host only): the chunk's id tables (h2d)
    write_latents(layer, rows_dev, lo, hi)        the chunk's compressed-KV rows of KV source ``layer``
    write_keys(layer, keys_dev, lo, hi)           the chunk's index keys of KV source ``layer``
    put_carry(layer, rows, end, order)            a layer's window rows of positions [end - 128, end) (the hand-off);
                                                  order "natural" (row i = position end - 128 + i) or "snapshot" (row k =
                                                  the position p with p % 128 == k: ``snapshot_carry``'s rows)
    kv_view / key_view / carry                    ST-2 / ST-3 reads: TODO(D1-D3), not built
    finish()                                      after the request's last chunk; -> stats dict

``rows_dev`` / ``keys_dev``: [1, 1, S / r, width] bf16 ROW_MAJOR on every chip, the chunk's compressed rows in natural
order from position ``lo`` (row i = compressed entry lo / r + i), rows of groups not complete by ``hi`` zero (the
compressor's gathered rows, tt/compressor.TtServedRows.write). A store never frees or keeps them (the caller frees
them after the store's ops are enqueued: one queue, in order) and never takes a view of them it frees itself.

Nothing here imports ttnn: the store objects are built by the process that owns the device (rel7's side)."""

from __future__ import annotations

import contextlib

from .settings import settings

ROLES = ("latents", "keys")


def mode() -> str:
    """STORE: "slab" (P's own slabs only) or "paged" (also rel7's store)."""
    return settings.get("STORE")


class Binding:
    """The request a store writes for (host only)."""

    def __init__(self, user: int, row: int, write_from: int, total: int, in_zone: bool, tag=None):
        self.user, self.row = int(user), int(row)
        self.write_from, self.total, self.in_zone = int(write_from), int(total), bool(in_zone)
        self.tag = tag  # (the request's identity, e.g. its id: a switch halo saved for it loads only for it again)

    def __repr__(self) -> str:
        return (
            f"Binding(user={self.user}, row={self.row}, write_from={self.write_from}, total={self.total}, "
            f"in_zone={self.in_zone}, tag={self.tag!r})"
        )


class Store:
    """The protocol, with the bookkeeping every backend shares. Backends override the write / read methods."""

    name = "base"

    def __init__(self):
        self.binding = None
        self.stats = {"chunks": 0, "latent_writes": 0, "key_writes": 0, "carries": 0}

    # ---- binding
    def bind(self, user: int, row: int, write_from: int, total: int, in_zone: bool = False, tag=None) -> Binding:
        """``tag``: the request's identity (wire: its request id). Switch halos (PONE_STORE_SWITCH_HALO) are saved under it and load only
        for a bind with the same tag (coordinator 12-03: a halo serves the request suspended mid-prompt that saved it, nothing else).
        """
        assert self.binding is None, f"{self.name}: already bound to {self.binding}"
        assert 0 <= int(write_from) <= int(total), (write_from, total)
        self.binding = Binding(user, row, write_from, total, in_zone, tag)
        return self.binding

    def _bound(self) -> Binding:
        assert self.binding is not None, f"{self.name}: not bound (bind() before the request's first chunk)"
        return self.binding

    def chunk(self, lo: int, hi: int, chunk_size: int) -> None:
        b = self._bound()
        assert 0 <= lo < hi <= lo + int(chunk_size) and hi <= b.total, (lo, hi, chunk_size, b)
        self.stats["chunks"] += 1

    def finish(self) -> dict:
        """-> this request's stats (the counters restart at the next bind)."""
        b = self._bound()
        out = dict(self.stats, user=b.user, total=b.total)
        for k, v in self.stats.items():
            self.stats[k] = type(v)(0)
        self.binding = None
        return out

    def trace_plan(self, start=None):
        """The current chunk's write plan (after ``chunk``) as a hashable signature for P's chunk trace keys (no replay
        crosses a plan change), or None: the writes take host values a capture would bake (the chunk runs eager).
        Backends that are trace-ready override it; the base is not."""
        return None

    # ---- writes
    def write_latents(self, layer: int, rows_dev, lo: int, hi: int) -> None:
        raise NotImplementedError(self.name)

    def write_keys(self, layer: int, keys_dev, lo: int, hi: int) -> None:
        raise NotImplementedError(self.name)

    def put_carry(self, layer: int, rows, end: int, order: str = "natural") -> None:
        raise NotImplementedError(self.name)

    # ---- reads (ST-2 / ST-3)
    def resume_ok(self) -> bool:
        """Can P start a request at write_from = h > 0 with [0, h) read from this store (an APC hit)? False until ST-2 /
        ST-3 (P still reads its own slab and window caches): the APC publishes but plans no hits."""
        return False

    def kv_view(self, layer: int, lo: int, hi: int):
        raise NotImplementedError(f"{self.name}.kv_view: TODO(D1/D2) (spread or row-local; bfp4 records or fp8 rows)")

    def key_view(self, layer: int, lo: int, hi: int):
        raise NotImplementedError(f"{self.name}.key_view: TODO(D1/D3) (spread or row-local; fixed block or no ring)")

    def carry(self, layer: int, start: int):
        raise NotImplementedError(f"{self.name}.carry: TODO(D1) (window carry from the store's halos / rings)")


class SlabStore(Store):
    """P's own slabs (the ladder, STORE=slab): the served caches ARE the store. tt/compressor.TtServedRows writes them
    as it always did, so the writes here have nothing left to do; the reads are P's own paths (the history gather,
    tt/index_keys, the window caches) until ST-2 moves them behind ``kv_view`` / ``key_view`` / ``carry``. ST-4 moves
    the slab write itself in here when the slab stops being P's read store."""

    name = "slab"

    def write_latents(self, layer: int, rows_dev, lo: int, hi: int) -> None:
        self._bound()
        self.stats["latent_writes"] += 1

    def write_keys(self, layer: int, keys_dev, lo: int, hi: int) -> None:
        self._bound()
        self.stats["key_writes"] += 1

    def put_carry(self, layer: int, rows, end: int, order: str = "natural") -> None:
        self._bound()
        self.stats["carries"] += 1


# ---- the process's store (one: P runs one request at a time; ST-5 binds per user)
_ACTIVE = [None]
_PAUSED = [0]


@contextlib.contextmanager
def paused():
    """P chunks that are no request (the runtime's warm-up compile, adapter.compile: junk rows into slot 0) publish nothing."""
    _PAUSED[0] += 1
    try:
        yield
    finally:
        _PAUSED[0] -= 1


def install(store: Store | None) -> Store | None:
    """Make ``store`` the one the compressor publishes to (None: none). -> the previous one."""
    prev = _ACTIVE[0]
    _ACTIVE[0] = store
    return prev


def active() -> Store | None:
    return _ACTIVE[0]


def chunk_plan(start=None):
    """pone perf-trace: what P's chunk trace key carries for the store's writes of the chunk about to run. () = no store
    writes (STORE=slab); ("paused",) = the chunk publishes nothing (``paused``: a trace captured there has no store ops);
    the installed store's ``trace_plan(start)`` otherwise; None = not traceable (no store installed, host-baked writes, or
    the store's tables are not for the chunk at ``start``: ``Store.chunk`` must run before P's chunk)."""
    if mode() != "paged":
        return ()
    if _PAUSED[0]:
        return ("paused",)
    st = _ACTIVE[0]
    return None if st is None else st.trace_plan(start)


def publish(role: tuple, rows_dev, lo: int, hi: int) -> bool:
    """tt/compressor.TtServedRows.write's hook: under STORE=paged the chunk's rows of ``role`` = ("latents" | "keys",
    KV source layer) go to the installed store too. -> True when a store took them. STORE=slab: nothing (the default
    path is bit-identical: no op is enqueued)."""
    if mode() != "paged" or _PAUSED[0]:
        return False
    st = _ACTIVE[0]
    if st is None:
        raise RuntimeError("DS41_STORE=paged but no store is installed (tt/store_api.install)")
    kind, layer = role
    assert kind in ROLES, role
    if kind == "latents":
        st.write_latents(int(layer), rows_dev, int(lo), int(hi))
    else:
        st.write_keys(int(layer), rows_dev, int(lo), int(hi))
    return True


# ---- the carry hand-off's source (P side)
CARRY_SOURCES = ("ring", "snapshot", "select", "auto", "snapshot_n")  # (snapshot_n: pone wire's hunk below)


def carry_source() -> str:
    """PONE_STORE_CARRY_SRC (env, read per call): where the request's end-of-prefill window carry handed to
    ``put_carry`` comes from.
      auto      (the default whenever the store is active, STORE=paged): ``snapshot`` when the served snapshot holds
                exactly [n - 128, n) (n a KV block multiple), else ``select``. Exact for every n (audit_wire F-W1: the
                snapshot holds [cap - 128, cap), cap = n // 64 x 64, so it cannot serve n % 64 != 0).
      snapshot  ``snapshot_carry`` only (g1_t4 [M .32]: bit-equal, trace-clean); refuses an n it cannot serve.
      select    ``select_carry``: the ring gathered over the mesh + one embedding select (wire's F-W1 path), any n.
      ring      (the default without the store, and selectable): ``wc.carry(n)``, the ring path (slices with the cap's ring
                slot and owner chip as compile-time values: programs per cap pattern, built on the request path; a program
                built after rel7's trace capture leaves a buffer alive across the replays, g1_t3 / F-S10)."""
    import os

    v = os.environ.get("PONE_STORE_CARRY_SRC") or ("auto" if mode() == "paged" else "ring")
    assert v in CARRY_SOURCES, v
    return v


def snapshot_carry(wc, cap: int, out, warm: bool = False, d0: int = 0):
    """pone D7: window cache ``wc``'s rows of positions [cap - 128, cap) in SNAPSHOT order (row k = the position p
    with p % 128 == k), copied into ``out`` ([1, 1, 128, 512] bf16 ROW_MAJOR on every chip: the store's persistent
    carry buffer) from the cache's served snapshot (WINDOW_KV_KEEP=snapshot128, P.42: written after every chunk by
    write_snapshot; CHEAP_CCL's one prepared program for every cap) by one page copy (tt/page_copy: offsets are runtime
    values, one program per geometry). Nothing is allocated and no program depends on the cap: safe after rel7's
    captures once warmed. The rows equal ``wc.carry(cap)``'s, reordered (the snapshot is read from the same ring).
    ``warm``: copy whatever the snapshot holds (build the program before any capture). ``d0``: the first row of ``out`` written
    (final_carries: the layer's block of the store's carry_all). -> ``out``."""
    from .attention import WINDOW, snapshot_cap
    from .page_copy import page_copy

    snap = wc.snap
    if snap is None:
        raise ValueError("snapshot_carry: the window cache keeps no served snapshot (WINDOW_KV_KEEP=snapshot128)")
    if not warm:
        cap = int(cap)
        if snapshot_cap(cap) != cap or wc.snap_cap != cap:
            raise ValueError(
                f"snapshot_carry: the snapshot holds cap {wc.snap_cap}, not {cap} (cap must be a KV block)"
            )
        if wc.snap_missing is not None:
            raise ValueError(f"snapshot_carry: the snapshot misses positions {wc.snap_missing} (truncated window)")
    page_copy(snap.tensor, out, snap.batch * snap.rows, int(d0), WINDOW)
    return out


def snapshot_serves(wc, n: int) -> bool:
    """Does window cache ``wc``'s served snapshot hold exactly the carry [n - 128, n) (host bookkeeping only)?"""
    from .attention import snapshot_cap

    n = int(n)
    return wc.snap is not None and snapshot_cap(n) == n and wc.snap_cap == n and wc.snap_missing is None


def ring_select_ids(ring, n: int, chips: int):
    """int64 [128] (host): for carry row i (position p = n - 128 + i) the row of the mesh-gathered ring ([chips x 192, 512],
    chip-linear) holding p: owner x 192 + p % 192 (a block every chip holds: chip 0's copy); 0 for p < 0 (put_carry skips those
    rows). ``ring``: P's WindowRing bookkeeping (pos / vend / own a 32-row block). Raises when the ring does not hold
    [max(0, n - 128), n) (from wire's pone_wire.ring_select_ids, audit_wire F-W1)."""
    import torch

    from .attention import RING, WINDOW

    n = int(n)
    a = max(0, n - WINDOW) // 32 * 32
    if n > 0 and not ring.holds(a, n):
        blocks = [(j, ring.pos[j], ring.vend[j], ring.own[j]) for j in range(len(ring.pos))]
        raise ValueError(f"select_carry: the ring does not hold positions [{a}, {n}) (blocks {blocks})")
    from .pf2_flags import on as pf2_on

    if pf2_on("DSV41_PF2_CARRY_IDS"):
        from .attention import _carry_rows_vec

        return _carry_rows_vec(ring, n, 0, chips, 0)
    out = torch.zeros(WINDOW, dtype=torch.long)
    nb = len(ring.pos)
    for i in range(WINDOW):
        p = n - WINDOW + i
        if p < 0:
            continue
        o = ring.own[(p // 32) % nb]
        c = 0 if o is None else int(o)
        assert 0 <= c < chips, (c, chips)
        out[i] = c * RING + p % RING
    return out


def select_carry(wc, n: int, store, warm: bool = False):
    """Window cache ``wc``'s rows of positions [n - 128, n) for ANY n, natural order: [1, 1, 128, 512] bf16 ROW_MAJOR on every
    chip (a new tensor: the caller frees it after put_carry). The layer's 192-row ring tilized, gathered over the mesh (P's
    _gather_all, TP then SP), untilized, and the 128 rows selected from their owner chips' copies by ONE embedding through the
    store's persistent id table (``store.select_ids``: h2d only when the owners / positions change). Every op has a fixed shape
    (the ring's, the mesh's, 128 ids): one program set, warmed before rel7's capture (F-S10). ``warm``: whatever the ring holds
    (ids 0: builds the programs before any capture, the output junk)."""
    import ttnn

    from .attention import RING, WINDOW
    from .cores import max_grid, sub_cores, to_rm

    ring = wc.ring
    if ring is None:
        raise ValueError("select_carry: the window cache keeps no ring (WINDOW_KV_KEEP=full)")
    g = wc.geo
    chips = int(g.tp) * int(g.sp)
    import torch

    ids = store.select_ids(torch.zeros(WINDOW, dtype=torch.long) if warm else ring_select_ids(ring, n, chips))
    width = int(ring.t.shape[-1])
    dram = ttnn.DRAM_MEMORY_CONFIG
    tl = ttnn.to_layout(ring.t, ttnn.TILE_LAYOUT, memory_config=dram, sub_core_grids=sub_cores(ring.t))
    gat = wc._gather_all(tl)  # [1, 1, chips x 192, 512] TILE, chip-linear
    rm = to_rm(gat, memory_config=dram)
    table = ttnn.reshape(rm, [chips * RING, width], sub_core_grids=sub_cores(rm))
    rows = ttnn.bringup.embedding(
        ids, table, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=dram, max_grid=max_grid()
    )  # [1, 128, 512]
    out = ttnn.reshape(rows, [1, 1, WINDOW, width], sub_core_grids=sub_cores(rows))
    seen = {out.buffer_address(), ring.t.buffer_address()}
    for t in (tl, gat, rm):  # (each distinct buffer once; a reshape / layout no-op may alias)
        if t.is_allocated() and t.buffer_address() not in seen:
            seen.add(t.buffer_address())
            ttnn.deallocate(t)
    return out


# ==== BEGIN pone wire hunk (wire 2026-12-03, coordinator-approved; for store's review at int3, state/pone_wire_to_store.md) ====
# PONE ONLY (PONE_STORE_SNAP_AT=n, composed by pone_wire.compose_env under DSV41_PONE=1): the final carry for ANY n from P's served
# snapshot at cap = n // 64 x 64 (the snapshot P writes on the request's last chunk) plus the rows [cap, n) from their owner chips: one
# owner-only snapshot send (CHEAP_CCL's dynamic program) of the ring blocks at cap and cap + 32 into a persistent 128-row scratch, one page
# copy of their first n - cap rows into carry rows [cap % 128, cap % 128 + n - cap). tt-d-gen's 2-node path keeps cap = n // 64 x 64.
def snapshot_at_n() -> bool:
    import os

    return os.environ.get("PONE_STORE_SNAP_AT", "cap") == "n"


def snapshot_n_serves(wc, n: int) -> bool:
    """Can ``snapshot_n_carry`` serve [n - 128, n)? P's snapshot at cap = n // 64 x 64 is current and whole, and the owner-only send
    exists (CHEAP_CCL=on, POS_DYNAMIC=on: one program for every block pattern). Host bookkeeping only."""
    from .attention import snapshot_cap
    from .page_copy import on as pos_dynamic

    return (
        wc.snap is not None
        and wc.snap_cap == snapshot_cap(int(n))
        and wc.snap_missing is None
        and wc.tables.snapshot_send() is not None
        and pos_dynamic()
    )


def snapshot_n_carry(wc, n: int, out, scratch, warm: bool = False, batch: int = 0):
    """Window cache ``wc``'s rows [n - 128, n) in snapshot order (row k = the position p with p % 128 == k) into ``out`` (the store's
    carry_buf) for any n. In that order the rows of [cap, n) sit at [cap % 128, cap % 128 + n - cap) (cap % 128 is 0 or 64, n - cap < 64)
    and every other row is the snapshot's ([cap - 128, cap) at rows p % 128, the positions [n - 128, cap)). ``scratch``: a persistent
    [B, 1, 128, 512] bf16 ROW_MAJOR tensor on every chip (P's served-slab geometry, allocated at boot), ``batch`` its 128-row batch for this
    layer: one batch a layer, because an owner chip runs ahead of the receivers (a sender one call ahead keeps its increment) and a shared
    batch was overwritten by later layers' rows before the receiver's page copy (g3d [M]: every wrong row = a later layer's row at the
    same position). Nothing is allocated; the programs (the snapshot page copy,
    the dynamic send into the scratch's geometry, the scratch page copy) depend on no position: ``warm`` builds them (junk rows).
    -> ``out``."""
    from .attention import RING, WINDOW, snapshot_cap
    from .page_copy import page_copy

    n = int(n)
    cap = snapshot_cap(n)
    d = n - cap
    snapshot_carry(wc, cap, out, warm=warm)
    if d <= 0 and not warm:
        return out
    ring = wc.ring
    if not warm and not ring.holds(cap, n):
        raise ValueError(f"snapshot_n_carry: the ring does not hold positions [{cap}, {n})")
    send = wc.tables.snapshot_send()
    if send is None:
        raise ValueError("snapshot_n_carry: needs the owner-only snapshot send (CHEAP_CCL=on, a mesh)")
    blocks = []
    for b in range(4):
        p = cap + 32 * b
        if b < 2 and (warm or p < n):
            o = ring.own[(p // 32) % len(ring.own)]
            blocks.append(("local" if o is None else int(o), p % RING))
        else:
            blocks.append(("zero", 0))
    page0 = int(batch) * WINDOW
    send(ring.t, scratch, page0, blocks)
    page_copy(scratch, out, page0, cap % WINDOW, 32 if warm else d)
    return out


# ==== END pone wire hunk ====


def final_carry(wc, n: int, store, src: str | None = None, scratch=None, batch: int = 0):
    """The request's final carry of window cache ``wc`` at n for ``store.put_carry``: -> (rows, order, owned). ``owned``: True
    when the caller frees ``rows`` after put_carry (select / ring), False for the store's persistent buffer (snapshot).
    (pone wire hunk: ``scratch`` + PONE_STORE_SNAP_AT=n -> auto takes ``snapshot_n_carry`` where the snapshot cannot serve n.)
    """
    src = carry_source() if src is None else src
    if src == "auto":
        src = "snapshot" if snapshot_serves(wc, n) else "select"
        if src == "select" and scratch is not None and snapshot_at_n() and snapshot_n_serves(wc, n):  # (pone wire hunk)
            src = "snapshot_n"
    if src == "snapshot_n":  # (pone wire hunk)
        return snapshot_n_carry(wc, n, store.carry_buf, scratch, batch=batch), "snapshot", False
    if src == "snapshot":
        return snapshot_carry(wc, n, store.carry_buf), "snapshot", False
    if src == "select":
        return select_carry(wc, n, store), "natural", True
    return wc.carry(int(n)), "natural", True


def carry_batch_on() -> bool:
    """PONE_STORE_CARRY_BATCH=1 (default off): a request's final carries go through ``final_carries`` (one store.put_carries)."""
    import os

    return os.environ.get("PONE_STORE_CARRY_BATCH", "0") == "1"


def free_carry_rows(wc, rows) -> None:
    """Free a final carry the caller owns unless it is (or aliases) the window cache's own buffers (its shared zero carry, its ring,
    a full-range slice of its kept tail: p7_inproc._free_carry's rule)."""
    import ttnn

    if rows is None or not rows.is_allocated():
        return
    own = [getattr(getattr(wc, "tables", None), "zero_carry", None), getattr(getattr(wc, "ring", None), "t", None)]
    tail = getattr(wc, "_tail", None)
    if tail is not None:
        own.append(tail[1])
    if any(x is not None and x.is_allocated() and x.buffer_address() == rows.buffer_address() for x in own):
        return
    ttnn.deallocate(rows)


def final_carries(windows, layers, n: int, store, src: str | None = None, fc=None, fc_kw=None, free=None) -> dict:
    """PONE_STORE_CARRY_BATCH=1: the request's final carries at n of ``layers`` (``windows[L]``: P's window cache of layer L) into the
    store's ``carry_all`` (layer L at block store.carry_index(L)), then ONE ``store.put_carries`` (one scatter + one zero fill + one
    switch save for every layer, instead of 2-3 dispatches a layer). The served snapshot is page-copied straight into the block; any
    other source (select, ring, or the caller's ``fc`` with ``fc_kw(k)`` extra arguments, e.g. wire's snapshot_n) is copied there by
    one page copy (the same geometry every layer: one prepared program) and freed when owned (``free``, default free_carry_rows).
    Every program has a fixed shape: warmed by the warm requests like final_carry. -> {layer: order}."""
    from .attention import WINDOW
    from .page_copy import page_copy

    src = carry_source() if src is None else src
    out = store.carry_all
    assert out is not None, "final_carries: the store has no carry batch (attach_carry_batch)"
    free = free_carry_rows if free is None else free
    orders = {}
    for L in layers:
        L = int(L)
        wc = windows[L]
        k = store.carry_index(L)
        s = src
        if fc is None and s == "auto":
            s = "snapshot" if snapshot_serves(wc, n) else "select"
        if fc is None and s == "snapshot":
            snapshot_carry(wc, n, out, d0=k * WINDOW)
            orders[L] = "snapshot"
            continue
        rows, order, owned = (fc or final_carry)(wc, n, store, s, **(fc_kw(k) if fc_kw is not None else {}))
        page_copy(rows, out, 0, k * WINDOW, WINDOW)
        if owned:
            free(wc, rows)
        orders[L] = order
    store.put_carries(int(n), orders)
    return orders


# ---- the read side (ST-2, D1 (a)): P's sparse attention reads the store's replicated view
def view_on() -> bool:
    """HISTORY_SRC=view (STORE=paged): P's compressed layers read their KV source's history from the store's view."""
    return settings.get("HISTORY_SRC") == "view"


def kv_view(role: tuple):
    """The installed store's view of KV source ``role`` = ("latents", layer) (tt/compressor.TtServedRows.store_role): [1, 1, E,
    512] fp8_e4m3 ROW_MAJOR on every chip, row e = compressed entry e (natural order), current through the chunk's complete
    groups (the chunk's latent write appended them before the attention)."""
    if mode() != "paged":
        raise RuntimeError("HISTORY_SRC=view needs DS41_STORE=paged")
    st = _ACTIVE[0]
    if st is None:
        raise RuntimeError("HISTORY_SRC=view but no store is installed (tt/store_api.install)")
    kind, layer = role
    assert kind == "latents", role
    return st.kv_view(int(layer))


def key_block_on() -> bool:
    """INDEX_K_SOURCE=store (ST2-P3): P's ring score reads the store's block-cyclic key cache."""
    return settings.get("INDEX_K_SOURCE") == "store"


def p_slabs_off() -> bool:
    """pone Z1 (PONE_P_SLABS_OFF=1, default off; wire composes it in Phase B): P keeps NO slot slab of its compressed KV / index keys (the
    engine's 1_compress_kv_* / 2,4_index_k_* served rows, the P.76 decoded-key buffer, the P.74 / P.75 history-gather buffers) when it reads
    its history from the store's view (HISTORY_SRC=view) and its index keys from the store (INDEX_K_SOURCE=store) of a paged store: no
    reader of them is left on that path (G0 test_p_slabs_off_cpu); P's compressor then only publishes its rows to the store. Read per call:
    the caches built (or released, release_p_slabs) under it stay slab-less."""
    import os

    if os.environ.get("PONE_P_SLABS_OFF", "0") != "1":
        return False
    # (STATIC_TABLES=on reads its attention tables, no view: excluded)
    return mode() == "paged" and view_on() and key_block_on() and settings.get("STATIC_TABLES") == "off"


def release_p_slabs(states, kv=None, log=None) -> dict:
    """pone Z1 for a P built on its slabs and switched to the store's views afterwards (wire's Phase B: P compiles on its slabs, then
    HISTORY_SRC=view / INDEX_K_SOURCE=store): every compressed cache of ``states`` (P's slot states; the decoder tail's shared caches
    belong to their slot state) releases its slabs (TtServedRows.release_slab: own tensors, history-gather and decoded-key buffers),
    then the engine's served tensors of those configs in ``kv`` (DS41KvCaches: by_config) are freed; 0_window_kv (the served snapshot,
    the final carry's source) stays. Call it after the switch, before rel7's first capture; it requires p_slabs_off(). -> counts.
    """
    import ttnn

    assert (
        p_slabs_off()
    ), "release_p_slabs: PONE_P_SLABS_OFF=1 with HISTORY_SRC=view, INDEX_K_SOURCE=store, STORE=paged first"
    caches = 0
    for st in states:
        shared = getattr(st, "shared_compress", ()) or ()
        for i, c in st.compress.items():
            if i in shared:
                continue
            for cache in (c.ckv, c.index_k):
                if not getattr(cache, "off", False):
                    cache.release_slab()
                    caches += 1
    tensors = 0
    by = getattr(kv, "by_config", None) or {}
    for name, t in list(by.items()):
        if (
            name[:2] in ("1_", "2_", "3_", "4_") and t is not None and t.is_allocated()
        ):  # (compress_kv / index_k configs)
            ttnn.deallocate(t)
            tensors += 1
    out = dict(caches=caches, engine_tensors=tensors)
    if log is not None:
        log(f"pone Z1: P's slot slabs released {out}")
    return out


def key_block_view(role: tuple):
    """The installed store's block-cyclic key cache of index source ``role`` = ("keys", layer) (tt/compressor.TtServedRows.
    store_role): [1, 1, crows, 128] bfloat8_b TILE a chip, P's served-key layout, rel7's key values (persistent: never freed).
    """
    if mode() != "paged":
        raise RuntimeError("INDEX_K_SOURCE=store needs DS41_STORE=paged")
    st = _ACTIVE[0]
    if st is None:
        raise RuntimeError("INDEX_K_SOURCE=store but no store is installed (tt/store_api.install)")
    kind, layer = role
    assert kind == "keys", role
    return st.key_block_view(int(layer))


# ---- ST-3: the window carry at a resume point h, from the store's rings (device)
class ContiguousRows:
    """An APC hit's restored bf16 halo records of several layers in ONE tensor (coordinator 12-04, apc's carry_restored): ``tensor``
    [1, 1, nl x 128, 512] bf16 ROW_MAJOR, layer ``layers[j]`` at rows j x 128 (positions [h - 128, h)), valid on the user's mesh row;
    nl = the store's load batch (store.load_nl, the warmed shape). load_window_carry loads them with one mesh gather + one copy
    (PONE_STORE_LOAD_BATCH=1 + attach_load_batch; required)."""

    def __init__(self, tensor, layers):
        self.tensor, self.layers = tensor, [int(L) for L in layers]

    def __contains__(self, layer):
        return int(layer) in self.layers


def load_window_carry(windows, layers, h: int, store, rows=None) -> int:
    """At a resume at h (after the rings hold [h - 128, h): the APC's halo restore, or put_carry at a user switch): every listed
    layer's P window cache loads its carry from the store's rings on the device (``store.ring_loader``: rel7's p_views.RingCarryLoader)
    with load_host's bookkeeping (TtWindowCache.load_ring_device), so the chunk at h reads it (carry_ready) instead of truncating.
    ``windows``: {layer: TtWindowCache} (P's slot state's window caches).
      ``rows`` given (an APC resume): {layer: [1, 1, 128, 512] bf16 tensor} (the APC's restored bf16 halo records, valid on the user's mesh
          row), the EXACT carry; EVERY listed layer must be in it (coordinator 12-03: a missing layer raises, never a fallback). Or a
          ContiguousRows (all layers in one tensor): one batched load (needs PONE_STORE_LOAD_BATCH=1 + attach_load_batch).
      ``rows`` None (a request suspended mid-prompt resuming): the store's switch halo of the layer when it holds [h - 128, h) under the
          bound request's tag (exact bf16), else the fp8 rings; a halo held at h under ANOTHER tag raises (another request's rows).
    -> layers loaded."""
    ld = getattr(store, "ring_loader", None)
    if ld is None:
        raise RuntimeError(
            "load_window_carry: the store has no ring_loader (rel7 p_views.RingCarryLoader, attach_ring_loader)"
        )
    if rows is not None:
        missing = [int(L) for L in layers if int(L) not in rows]
        if missing:
            raise ValueError(f"load_window_carry: an APC resume at {h} without halo rows for layers {missing}")
    # (PONE_STORE_LOAD_BATCH=1 + store.attach_load_batch: P's bookkeeping a layer as before, the device writes deferred and issued as
    # one batched load of the ring layers + one of the switch layers (load_ring_device's write is its only device op))
    batch = load_batch_on() and getattr(store, "load_nl", None) is not None
    if isinstance(rows, ContiguousRows) and not batch:
        raise ValueError("load_window_carry: ContiguousRows need PONE_STORE_LOAD_BATCH=1 and store.attach_load_batch")
    ring_pairs, sw_pairs, row_pairs = [], [], []
    n = 0
    sh = getattr(store, "switch_halos", None)
    b = store.binding
    user = b.user if b is not None else None
    tag = getattr(b, "tag", None)
    for L in layers:
        wc = windows[int(L)]
        if isinstance(
            rows, ContiguousRows
        ):  # (an APC hit, every layer's records in one tensor: one batched load below)
            wc.load_ring_device(int(h), lambda ring_t, L=int(L): row_pairs.append((L, ring_t)))
        elif rows is not None:  # (an APC hit: the restored bf16 halo records, exact)
            wc.load_ring_device(int(h), lambda ring_t, L=int(L): ld.load_rows(rows[L], int(h), ring_t))
        elif sh is not None and user is not None and sh.holds(user, int(L), int(h), tag):
            # (a suspended request resuming: its own bf16 switch halo, exact)
            if batch:
                wc.load_ring_device(int(h), lambda ring_t, L=int(L): sw_pairs.append((L, ring_t)))
            else:
                wc.load_ring_device(int(h), lambda ring_t, L=int(L): sh.load(user, L, int(h), ring_t, tag))
        else:
            if sh is not None and user is not None and sh.held_at(user, int(L)) == int(h):
                raise ValueError(
                    f"load_window_carry: user {user} layer {int(L)}: the switch halo at {h} was saved for request "
                    f"{sh.tag_of(user, int(L))!r}, not {tag!r} (another request's rows; its rings too)"
                )
            if batch:
                wc.load_ring_device(int(h), lambda ring_t, L=int(L): ring_pairs.append((L, ring_t)))
            else:
                wc.load_ring_device(int(h), lambda ring_t, L=int(L): ld.load(L, int(h), ring_t))
        n += 1
    if row_pairs:
        ld.load_rows_all(rows, row_pairs, int(h))
    if ring_pairs:
        ld.load_all(ring_pairs, int(h))
    if sw_pairs:
        sh.load_all(user, sw_pairs, int(h), tag)
    return n


def load_batch_on() -> bool:
    """PONE_STORE_LOAD_BATCH=1 (default off): load_window_carry batches its ring / switch loads (the store's attach_load_batch)."""
    import os

    return os.environ.get("PONE_STORE_LOAD_BATCH", "0") == "1"

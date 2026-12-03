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

    def __init__(self, user: int, row: int, write_from: int, total: int, in_zone: bool):
        self.user, self.row = int(user), int(row)
        self.write_from, self.total, self.in_zone = int(write_from), int(total), bool(in_zone)

    def __repr__(self) -> str:
        return (
            f"Binding(user={self.user}, row={self.row}, write_from={self.write_from}, total={self.total}, "
            f"in_zone={self.in_zone})"
        )


class Store:
    """The protocol, with the bookkeeping every backend shares. Backends override the write / read methods."""

    name = "base"

    def __init__(self):
        self.binding = None
        self.stats = {"chunks": 0, "latent_writes": 0, "key_writes": 0, "carries": 0}

    # ---- binding
    def bind(self, user: int, row: int, write_from: int, total: int, in_zone: bool = False) -> Binding:
        assert self.binding is None, f"{self.name}: already bound to {self.binding}"
        assert 0 <= int(write_from) <= int(total), (write_from, total)
        self.binding = Binding(user, row, write_from, total, in_zone)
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
CARRY_SOURCES = ("ring", "snapshot")


def carry_source() -> str:
    """PONE_STORE_CARRY_SRC (env, read per call; default ring = TtWindowCache.carry as before): where the request's
    end-of-prefill window carry handed to ``put_carry`` comes from. ring: ``wc.carry(cap)``, the ring path (a slice /
    tilize / gather / slice / untilize chain whose slices take the cap's ring slot and owner chip as compile-time
    values: new programs per cap pattern, built on the request path; a program built after rel7's trace capture leaves
    its binary buffer alive across the replays, g1_t3 [M .32]). snapshot: ``snapshot_carry``."""
    import os

    v = os.environ.get("PONE_STORE_CARRY_SRC", "ring")
    assert v in CARRY_SOURCES, v
    return v


def snapshot_carry(wc, cap: int, out, warm: bool = False):
    """pone D7: window cache ``wc``'s rows of positions [cap - 128, cap) in SNAPSHOT order (row k = the position p
    with p % 128 == k), copied into ``out`` ([1, 1, 128, 512] bf16 ROW_MAJOR on every chip: the store's persistent
    carry buffer) from the cache's served snapshot (WINDOW_KV_KEEP=snapshot128, P.42: written after every chunk by
    write_snapshot; CHEAP_CCL's one prepared program for every cap) by one page copy (tt/page_copy: offsets are runtime
    values, one program per geometry). Nothing is allocated and no program depends on the cap: safe after rel7's
    captures once warmed. The rows equal ``wc.carry(cap)``'s, reordered (the snapshot is read from the same ring).
    ``warm``: copy whatever the snapshot holds (build the program before any capture). -> ``out``."""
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
    page_copy(snap.tensor, out, snap.batch * snap.rows, 0, WINDOW)
    return out

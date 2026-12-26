# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU block index of the device-resident, block-paged prefix cache (APC_PAGED_DESIGN.md, milestone M1a). Pure Python + numpy: no ttnn, no torch.

What it owns (per mesh row): a refcounted pool of 128-token pages, the key-slot, halo-A and halo-B slot free lists, a hash index of 512-token chunk-blocks (chained sha256 over the KEY tokens of the
prefix), the LRU / leaf-first eviction, the reservation of a free user on the row that holds a hit, and the accounting of who holds what. The device side (kernels, stores) only ever sees the ids
it hands out (``INTERFACE_INDEX`` in ``APC_PAGED_INDEX_INTERFACE.md``).

Request life: ``plan_hit`` (scheduler thread: pins the hit path, reserves a user) -> ``bind`` (model thread, start of ``prefill_forward``) -> ``page_table`` -> ``begin_chunk`` / ``finish_chunk`` per 512 chunk
-> ``release``. Everything is guarded by one RLock (the scheduler thread and the model thread both call in); listeners are called after the lock is released.
"""

import hashlib
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from models.demos.blackhole.deepseek_v41_flash.tt import srv292 as SRV

CHUNK = 512
PAGE = 128


class OutOfPages(RuntimeError):
    """No free page on the row and nothing evictable."""


def _as_i64(tokens):
    a = np.asarray(tokens)
    return np.ascontiguousarray(a.reshape(-1).astype(np.int64, copy=False))


class Chain:
    """Incremental chained sha256 over a token array at every multiple of ``chunk``: ``digests[i]`` is the key of the prefix ``[0, chunk * (i + 1))``. Without a salt the digests equal
    ``PrefixStore._chain`` (hexdigest of one sha256 fed with the int64 bytes of every chunk). ``salt`` (mm_cache_salt / cache_salt bytes) is fed first.
    """

    def __init__(self, chunk=CHUNK, salt=b""):
        self.chunk, self.salt = int(chunk), bytes(salt or b"")
        self.h = hashlib.sha256()
        if self.salt:
            self.h.update(b"salt\x00" + self.salt)
        self.digests = []
        self.states = None  # (pfrate 11-30: optional per-chunk hash states, see ``keep_states`` / ``prefix``)

    def keep_states(self):
        """keep the hash state after every chunk from now on (an empty chain only): ``prefix(k)`` can then cut the chain at any chunk without re-hashing"""
        assert not self.digests
        self.states = []
        return self

    def prefix(self, k):
        """-> a NEW chain equal to this one cut after ``k`` chunks (needs ``keep_states``); it extends exactly like a chain hashed to k chunks"""
        k = int(k)
        c = Chain(self.chunk, self.salt)
        if k:
            c.h = self.states[k - 1].copy()
            c.digests = self.digests[:k]
        return c

    def extend(self, tokens, top):
        """feed the chunks of ``tokens`` (1-D, int64-convertible) up to ``top`` tokens (a multiple of chunk is used); -> self"""
        t = (
            tokens
            if isinstance(tokens, np.ndarray) and tokens.dtype == np.int64 and tokens.ndim == 1
            else _as_i64(tokens)
        )
        c = self.chunk
        top = min(int(top), t.shape[0]) // c * c
        while (len(self.digests) + 1) * c <= top:
            n = len(self.digests)
            self.h.update(np.ascontiguousarray(t[n * c : (n + 1) * c]).tobytes())
            if self.states is not None:
                st = self.h.copy()
                self.states.append(st)
                self.digests.append(st.copy().hexdigest())
            else:
                self.digests.append(self.h.copy().hexdigest())
        return self


def chain_digests(tokens, top=None, chunk=CHUNK, salt=b""):
    t = _as_i64(tokens)
    return Chain(chunk, salt).extend(t, t.shape[0] if top is None else top).digests


def zone_start(prompt_len, zone, chunk=CHUNK):
    """p0: first chunk start of a prompt of ``prompt_len`` tokens that runs layers 21-39 (bounded replay ``zone`` = DSV41_PF_REPLAY)."""
    return max(0, (int(prompt_len) - int(zone)) // chunk * chunk)


@dataclass
class HitPlan:
    """A reservation (``plan_hit``) or a binding (``bind``). ``user`` is the GLOBAL physical user id (row * users_per_row + in-row index)."""

    hit_tokens: int = 0
    row: int = -1
    user: int = -1
    block_ids: tuple = ()
    page_ids: tuple = ()
    key_slots: tuple = ()
    halo_a: int = -1
    halo_b: int = -1
    xrow_src: int = (
        -1
    )  # cross-row hit (DSV41_APC_PAGED_XROW): the mesh row that HOLDS the blocks (block_ids / key_slots / halo_* name slots of THAT row, page_ids are fresh private pages of ``row``)
    # pone (``BlockIndex.track_src``, PONE_STORE_VIEW_PREFIX; None when off = rel7 unchanged): set at ``bind`` of a local hit to the request id whose
    # page table holds this hit's [0, hit_tokens) pages (the request that committed the deepest block, every block above its own resume point
    # its own, and that request's binding still the latest of its id); None when not provable (cross-row copy, a dup block in between, a re-bound id)
    src_rid: object = None
    # tiered cache (DSV41_TIER, default off): True on a plan whose blocks [device path .. hit) are NOT all on the device: the model restores them from the host / SSD tier (``PagedApc.tier_restore``,
    # the cross-row copy with host bytes as the donor) and ``BlockIndex.tier_finish`` rewrites the plan into a normal local one. ``page_ids`` = the shared pages of the device path + fresh private pages
    tier: bool = False

    @property
    def src_row(
        self,
    ):  # row-local cache (M1): the data lives on the row that runs the request; cross-row (M3): on ``xrow_src``
        return self.row if self.xrow_src < 0 else self.xrow_src


@dataclass
class ChunkPlan:
    req_id: object
    row: int
    block_idx: int
    key_slot: int = -1
    halo_a: int = -1
    halo_b: int = -1
    full: bool = False
    dup: bool = False  # the block exists already: this call can only add halo slots
    _blk: object = field(default=None, repr=False)
    _done: bool = field(default=False, repr=False)
    zone: int = 0  # p0 of the prompt this chunk belongs to (recorded with halo B)
    tip: bool = False  # the last full block of its prompt (its commit ends the prompt's prefill)


class _Block:
    __slots__ = (
        "id",
        "row",
        "idx",
        "key",
        "parent",
        "pages",
        "key_slot",
        "halo_a",
        "halo_b",
        "b_zone",
        "refs",
        "children",
        "halo_pins",
        "state",
        "infl",
        "tipb",
        "src",
        "pin",
        "tpin",
    )

    def __init__(self, bid, row, idx, key, parent, pages, key_slot):
        self.id, self.row, self.idx, self.key, self.parent = bid, row, idx, key, parent
        self.pages, self.key_slot = pages, key_slot
        self.src = None  # (track_src: (req id, binding gen) when the block and all its ancestors are pages of that binding's page table)
        self.halo_a = self.halo_b = -1
        self.b_zone = (
            1 << 60
        )  # zone start (p0) of the prompt whose replay wrote halo B: B is only valid for a new prompt with p0_new >= b_zone
        self.refs = self.children = self.halo_pins = 0
        self.tipb = False  # the last full block of a prompt (the boundary its next turn resumes at)
        self.infl = False  # created by a prompt whose prefill is still running (DSV41_PROTECT_PARTIAL): its halo records are the last to be evicted
        self.pin = 0.0  # tier: pinned until this ``clock()`` time (inf = for good); a pinned block is never a victim of the block picker
        self.tpin = 0  # tier: 1 = queued for the write-through read-back (evicted only when nothing else is left), 2 = being read (never evicted)
        self.state = "pending"  # pending -> live -> gone


class _Row:
    def __init__(self, pages, keys, ha, hb):
        self.free_pages = list(range(pages - 1, -1, -1))
        self.free_key = list(range(keys - 1, -1, -1))
        self.free_a = list(range(ha - 1, -1, -1))
        self.free_b = list(range(hb - 1, -1, -1))
        self.blocks = {}  # digest -> live block
        self.pending = {}  # digest -> block being computed
        self.lru = OrderedDict()  # block id -> block, live blocks, oldest first
        self.a_lru = OrderedDict()
        self.b_lru = OrderedDict()
        self.n_pages = pages
        self.pins = set()  # tier: the blocks of this row that were pinned (pruned lazily)


class _Req:
    def __init__(self, req_id, state, row, user, deadline):
        self.id, self.state, self.row, self.user, self.deadline = req_id, state, row, user, deadline
        self.plan = None
        self.held = []  # blocks this request holds a ref on
        self.halo_pins = []
        self.pages = []
        self.priv = set()
        self.cps = []
        self.chain = None
        self.prompt_len = 0
        self.xsrc = None  # cross-row hit: the donor blocks (also in ``held`` until ``xrow_finish``)
        # (track_src) gen: this binding's number (0 = untracked); cdep: its leading blocks whose index pages ARE its page table's; tip: the planned
        # hit's deepest block
        self.gen, self.cdep, self.tip = 0, 0, None
        self.pin = None  # tier: (tokens, ttl_s) of the request's pin hint (blocks it commits / hits up to ``tokens`` are pinned)
        self.tsrc = (
            None  # tier hit: the TierSource (the plan's restore plan + the blocks to fetch) until ``tier_finish``
        )
        self.notier = False  # tier: its blocks are never written to the tier (image prompts)


# ---- tiered cache (DSV41_TIER; tiercache/DESIGN.md, lane T5): what the index hands to the device side. Nothing below runs unless a TierStore is attached (``BlockIndex.attach_tier``) ----------------
@dataclass
class TierLoc:
    """where one tier record lives on the device (a mesh row's slots): the 4 pool pages of a block (chain order), its key slot, its halo A / B slot (-1: none)"""

    row: int
    pages: tuple = ()
    key_slot: int = -1
    halo_a: int = -1
    halo_b: int = -1


@dataclass
class TierDemand:
    """one block of the write-through queue, taken by ``BlockIndex.tier_take``: what the device holds for ``digest`` and the tier may still lack"""

    digest: str
    parent: object
    idx: int
    tip: bool
    b_zone: int
    loc: TierLoc
    pin_ttl: object = None  # seconds of pin left (None: not pinned; inf: for good)
    blk: object = field(default=None, repr=False)


@dataclass
class TierSource:
    """the tier part of a plan (``BlockIndex.tier_source``): the restore plan of the tier store, the chain, the blocks to create on the device and the tip's halo records to restore"""

    plan: object  # tier_store.RestorePlan
    digests: list  # chain digests of blocks 1..hit/chunk
    s_b: int  # blocks 1..s_b are device resident (shared pages, held)
    want_a: bool = False  # the tip's halo A / B come from the tier
    want_b: bool = False
    b_zone: int = 1 << 60
    source: str = "host"  # 'ssd' when any fetched record is on SSD only


class LocatedIO:
    """Mixin of a ``tier_store.DeviceTierIO``: the model sets the device location of every digest it is about to read or write (``set_locs``) before it calls ``TierStore.demote_*`` / ``restore``; the
    abstract methods then find the slots with ``loc(digest)``. The real implementation (T4) is a subclass, tests use a dict-backed fake.
    """

    locs = None

    def set_locs(self, locs):
        self.locs = dict(locs)

    def loc(self, digest):
        return self.locs[digest]


def _locked(fn):
    """hold the index lock for the call; listeners get the events after the lock is released."""

    def run(self, *a, **k):
        out = [None]
        err = [None]
        with self._lock:
            try:
                out[0] = fn(self, *a, **k)
            except BaseException as e:  # noqa: BLE001 - re-raised after the events are flushed
                err[0] = e
            ev, self._events = self._events, []
        for e in ev:
            for cb in list(self._listeners):
                try:
                    cb(e)
                except Exception:  # a broken listener must not break the cache
                    pass
        if err[0] is not None:
            raise err[0]
        return out[0]

    run.__name__ = fn.__name__
    run.__doc__ = fn.__doc__
    return run


class BlockIndex:
    def __init__(
        self,
        rows=4,
        users_per_row=2,
        pages_per_row=16386,
        chunk=CHUNK,
        page=PAGE,
        halo_a=128,
        halo_b=48,
        key_slots=2048,
        zone=2560,
        margin=128,
        signature="",
        ttl_s=60.0,
        clock=time.monotonic,
        free_users=None,
        halo_thin=1,
        halo_budget=0,
        strict_spans=False,
        strict_zone_equal=False,
        xrow=False,
        xrow_min=2048,
        xrow_max=65536,
        loss_log=None,
        halo_spacing=0,
        halo_spacing_min=100000,
        halo_spacing_max=64,
        protect_fn=None,
        halo_tip=False,
        protect_live=False,
    ):
        if chunk % page:
            raise ValueError(f"chunk {chunk} is not a multiple of the page {page}")
        self.rows, self.U, self.chunk, self.page = int(rows), int(users_per_row), int(chunk), int(page)
        self.ppc = self.chunk // self.page  # pages per chunk-block
        self.zone, self.margin, self.signature = int(zone), int(margin), signature
        self.ttl, self.clock, self._free_users_fn = float(ttl_s), clock, free_users
        self.halo_thin, self.strict_spans = max(1, int(halo_thin)), bool(strict_spans)
        self.halo_budget = int(
            halo_budget
        )  # > 0: at most about this many halo A records per prompt (thin = ceil(blocks / budget), the tip always): a long cold prompt must not wipe the halo store of its row
        # adaptive record schedule (DSV41_APC_PAGED_HALO_SPACING, default 0 = off): a prompt of at least ``halo_spacing_min`` tokens records a halo A every ``halo_spacing`` tokens (at most
        # ``halo_spacing_max`` per prompt) when that is denser than the per-prompt budget; ``protect_fn()`` (DSV41_PROTECT_PARTIAL): the records of prompts still prefilling are evicted last
        self.halo_spacing, self.halo_spacing_min, self.halo_spacing_max = (
            int(halo_spacing),
            int(halo_spacing_min),
            max(1, int(halo_spacing_max)),
        )
        self.protect_fn = protect_fn
        # protect_live (pone, PONE_APC_PROTECT_LIVE; default off = rel7 unchanged): the records of every block a live binding holds (refs > 0:
        # its plan path, its committed blocks, shared blocks it re-committed) are evicted last, after every unreferenced record (tips last
        # among those), oldest first; a record pinned by a pending hit is never evicted (no victim -> the new block goes without a record)
        self.protect_live = bool(protect_live)
        # touch_path (pone, PONE_APC_TOUCH_PATH; default off = rel7 unchanged): a hit refreshes the halo records of EVERY block of its path, not only
        # the tip's (a shared prefix's records are passed by every hit through them; keeps them ahead of the LRU)
        self.touch_path = False
        # track_src (pone, PONE_STORE_VIEW_PREFIX; default off = rel7 unchanged): ``bind`` of a local hit sets ``HitPlan.src_rid``, the request id whose
        # page table holds the hit's [0, h) pages, so the store keeps a read view of that request instead of rebuilding it (``_src_of``)
        self.track_src = False
        # hit_fits (pone: PoneApc sets pone_driver.resume_fits; None = rel7 unchanged): callable(hit, num_tokens, image) -> bool; a resident hit
        # is planned only where it returns True (P pads every chunk to its size, and a resume near the slot end can need rows past P's slot)
        self.hit_fits = None
        self._gen = 0
        self._rid_gen = OrderedDict()  # req id -> gen of its latest binding (bounded; a forgotten id gives no src)
        # DSV41_APC_PAGED_HALO_TIP=1 (default off): the halo records of a prompt's TIP block (the boundary the next turn of the conversation resumes at) are evicted last as long as no deeper block extends
        # the chain (a leaf): a short session's records can no longer push out the tip record of a finished giant (T24, .40 B=16 log: 30 halo losses = 5.6 M tokens at 80 / 32 slots)
        self.halo_tip = bool(halo_tip)
        self.counters_tip = 0
        self.strict_zone_equal = bool(
            strict_zone_equal
        )  # halo B valid only if b_zone == p0_new (exact), instead of b_zone <= p0_new
        self.caps = dict(pages=int(pages_per_row), key=int(key_slots), a=int(halo_a), b=int(halo_b))
        # cross-row hits (M3): a request whose best hit sits on a row without a free user is planned on a row that has one and the blocks are COPIED there (``xrow_*``); only when the copy gains at
        # least ``xrow_min`` tokens over the best local hit
        self.xrow, self.xrow_min, self.xrow_max = (
            bool(xrow),
            int(xrow_min),
            int(xrow_max),
        )  # (xrow_max: the host-staged copy is not worth it, and reads too many slots, beyond this many tokens)
        self._lock = threading.RLock()
        self._events = []
        self._listeners = []
        self._rows = [_Row(pages_per_row, key_slots, halo_a, halo_b) for _ in range(self.rows)]
        self._reqs = {}
        self._reserved = {}  # global user -> req id (planned)
        self._busy = {}  # global user -> req id (bound)
        self._lost = OrderedDict()
        # per-event loss log (DSV41_APC_LOSS_LOG=1, diagnostics only, no behaviour change): ``loss_log(line)`` is called once per plan_hit call whose deepest resident hit is lost or shortened
        # (busy row / halo / evicted blocks) and once per request bound without ever being looked up (no_lookup). The bookkeeping below is kept only when it is set; the counters are untouched.
        self.loss_log = loss_log
        # ``diag`` (pone: PONE_APC_DIAG, default off here = rel7 unchanged): plan_hit leaves ``last_diag`` (the tiers of the lookup: chain ever
        # published / resident / with halo A / valid hit any row / planned) for a per-lookup miss-reason line; also keeps the evicted digests
        self.diag = False
        self.last_diag = None
        self._evicted = OrderedDict()  # digest of an evicted block (bounded)
        self._planned = OrderedDict()  # req id -> number of plan_hit calls (bounded)
        self._bid = 0
        self.counters = dict(
            lookups=0, hits=0, hit_tokens=0, lost=0, binds=0, misses_bound=0, commits=0, dup_commits=0, upgrades=0,
            ev_block=0, ev_halo_a=0, ev_halo_b=0, out_of_pages=0, resets=0, expired=0, busy_loss=0, busy_loss_tokens=0, halo_loss=0, halo_loss_tokens=0,
            xrow_plans=0, xrow_tokens=0, xrow_done=0, xrow_failed=0, xrow_nopages=0, slot_cap=0, slot_cap_tokens=0,
        )  # fmt: skip
        # tiered cache (``attach_tier``; None = off: every tier branch below is one ``is not None`` test and the index behaves as before)
        self.tier = None
        self.tier_io = None

    # ---- listeners ---------------------------------------------------------------------------------------------------------------------------------------
    def add_listener(self, fn):
        self._listeners.append(fn)

    def _emit(self, kind, row, ids, why):
        self._events.append(dict(kind=kind, row=row, ids=list(ids), why=why))

    # ---- helpers (lock held) ----------------------------------------------------------------------------------------------------------------------------
    def _row_of(self, user):
        return int(user) // self.U

    def set_signature(self, sig):
        with self._lock:
            if sig == self.signature:
                return
            first = (
                not self.signature
            )  # (the first signature is the boot: nothing to drop, and the tier's entries on SSD are of this boot's own signature)
            self.signature = sig
        self.reset(tiers=not first)

    def _free_users(self, row, fin_users=()):
        """free users of ``row``. ``fin_users``: users whose request the scheduler already finished but the model has not released yet (the release rides on the next step's SchedulerOutput, which carries
        the new request too): they are free for a new reservation (the model releases them before it prefills the new request)
        """
        base = (
            list(self._free_users_fn(row))
            if self._free_users_fn is not None
            else list(range(row * self.U, (row + 1) * self.U))
        )
        base += [u for u in fin_users if u not in base]
        return [
            u
            for u in base
            if u not in self._reserved and (u not in self._busy or u in fin_users) and self._row_of(u) == row
        ]

    def _expire(self):
        now = self.clock()
        for rid in [r.id for r in self._reqs.values() if r.state == "planned" and r.deadline < now]:
            self._drop(rid)
            self._mark_lost(rid)
            self.counters["expired"] += 1

    def _mark_lost(self, rid):
        self._lost[rid] = True
        while len(self._lost) > 4096:
            self._lost.popitem(last=False)

    def _touch(self, row, blk, halos=True):
        """most recently used: the block, and (``halos``) its halo slots (only the boundary a hit resumes from is touched, as in the simulation)"""
        row.lru.move_to_end(blk.id)
        if halos and blk.halo_a >= 0:
            row.a_lru.move_to_end(blk.id)
        if halos and blk.halo_b >= 0:
            row.b_lru.move_to_end(blk.id)

    def _evict_block(self, ri, blk, why="lru"):
        row = self._rows[ri]
        row.blocks.pop(blk.key, None)
        row.lru.pop(blk.id, None)
        row.a_lru.pop(blk.id, None)
        row.b_lru.pop(blk.id, None)
        if blk.parent is not None:
            blk.parent.children -= 1
        row.free_key.append(blk.key_slot)
        if blk.halo_a >= 0:
            row.free_a.append(blk.halo_a)
        if blk.halo_b >= 0:
            row.free_b.append(blk.halo_b)
        blk.halo_a = blk.halo_b = -1
        row.free_pages.extend(reversed(blk.pages))
        blk.state = "gone"
        if self.loss_log is not None or self.diag:
            self._evicted[blk.key] = True
            while len(self._evicted) > 1 << 19:
                self._evicted.popitem(last=False)
        self.counters["ev_block"] += 1
        self._emit("block", ri, [blk.id], why)

    def _evict_lru_block(self, ri):
        if self.tier is not None and not self.tier.disabled:
            return self._evict_tier_victim(ri)
        row = self._rows[ri]
        for blk in row.lru.values():  # oldest first: the first leaf nobody holds
            if blk.refs == 0 and blk.children == 0:
                self._evict_block(ri, blk)
                return True
        return False

    def _alloc_pages(self, ri, n):
        row = self._rows[ri]
        while len(row.free_pages) < n:
            if not self._evict_lru_block(ri):
                self.counters["out_of_pages"] += 1
                raise OutOfPages(f"row {ri}: {n} pages wanted, {len(row.free_pages)} free, nothing evictable")
        return [row.free_pages.pop() for _ in range(n)]

    def _alloc_key(self, ri):
        row = self._rows[ri]
        while not row.free_key:
            if not self._evict_lru_block(ri):
                return -1
        return row.free_key.pop()

    def _drop_halo_b(self, ri, blk, why="lru"):
        row = self._rows[ri]
        row.b_lru.pop(blk.id, None)
        row.free_b.append(blk.halo_b)
        if why == "lru" and self.tier is not None and not self.tier.disabled and not self.tier.has("b", blk.key):
            self.counters[
                "tier_halo_evict_unp_b"
            ] += 1  # (a record dropped before the write-through read it: a resume point the tier will never have)
        blk.halo_b = -1
        self.counters["ev_halo_b"] += 1
        self._emit("halo_b", ri, [blk.id], why)

    def _drop_halo_a(self, ri, blk, why="lru"):
        row = self._rows[ri]
        if blk.halo_b >= 0:
            self._drop_halo_b(ri, blk, why)
        row.a_lru.pop(blk.id, None)
        row.free_a.append(blk.halo_a)
        if why == "lru" and self.tier is not None and not self.tier.disabled and not self.tier.has("a", blk.key):
            self.counters["tier_halo_evict_unp_a"] += 1
        blk.halo_a = -1
        self.counters["ev_halo_a"] += 1
        self._emit("halo_a", ri, [blk.id], why)

    def _protect(self):
        return self.protect_fn is not None and bool(self.protect_fn())

    def _halo_victim(self, lru, kind=None):
        """oldest block with a droppable halo record: not pinned by a pending hit; with the protection on, the records of prompts that are still prefilling (``protect_live``: of every
        block a live binding references) are skipped unless nothing else is left. Tier on (``kind`` 'a' / 'b' names the list): the records of pinned blocks go last, and a record the tier
        already holds (its eviction is a free demotion) is preferred over one it lacks (scan bounded by ``tier_sample``)
        """
        first = second = None
        prot = self._protect()
        tier = self.tier if (self.tier is not None and not self.tier.disabled) else None
        if tier is not None:
            now, third, plain, seen = self.clock(), None, None, 0
        for blk in lru.values():
            if blk.halo_pins == 0:
                if tier is not None and blk.pin > now:
                    if third is None:
                        third = blk
                    continue
                if (prot and blk.infl) or (self.protect_live and blk.refs > 0):
                    if second is None:
                        second = blk
                    continue
                if self.halo_tip and blk.tipb and blk.children == 0:  # (a leaf tip: the resume point of the next turn)
                    if (
                        first is None or blk.idx < first.idx
                    ):  # (only tips left: the shallowest one is the cheapest to recompute)
                        first = blk
                    continue
                if tier is not None:
                    if kind is not None and tier.has(kind, blk.key):
                        self.counters["tier_halo_free"] += 1
                        return blk
                    if plain is None:
                        plain = blk
                    seen += 1
                    if seen >= self.tier_sample:
                        break
                    continue
                return blk
        if tier is not None and plain is not None:
            return plain
        out = first if first is not None else second
        return out if out is not None or tier is None else third

    def _alloc_halo_a(self, ri):
        row = self._rows[ri]
        if not row.free_a:
            blk = self._halo_victim(row.a_lru, "a")
            if blk is not None:
                self._drop_halo_a(ri, blk)
        return row.free_a.pop() if row.free_a else -1

    def _alloc_halo_b(self, ri):
        row = self._rows[ri]
        if not row.free_b:
            blk = self._halo_victim(row.b_lru, "b")
            if blk is not None:
                self._drop_halo_b(ri, blk)
        return row.free_b.pop() if row.free_b else -1

    def _lookup_row(self, ri, digests, num_tokens, max_hit, spans=None, fits=None):
        """-> (hit tokens, [blocks 1..hit/chunk]) on row ``ri`` (no pins): the deepest valid block end that ``fits`` (default ``hit_fits``;
        None: any) accepts; ``_fit_cut``: the deepest valid one it refused (0: none)."""
        row = self._rows[ri]
        top = min(int(num_tokens) - self.margin, int(max_hit) if max_hit is not None else 1 << 60)
        top = max(top, 0) // self.chunk * self.chunk
        p0 = zone_start(num_tokens, self.zone, self.chunk)
        valid, cur = [], []
        self._depth = self._a_depth = self._fit_cut = 0
        for i in range(1, top // self.chunk + 1):
            blk = row.blocks.get(digests[i - 1])
            if blk is None:
                break
            cur.append(blk)
            self._depth = len(cur)
            s = i * self.chunk
            if blk.halo_a >= 0:
                self._a_depth = s
            if (
                blk.halo_a >= 0
                and (s <= p0 or (blk.halo_b >= 0 and self._b_ok(blk, p0)))
                and self._boundary_ok(s, spans)
            ):
                valid.append(i)
        fits = self.hit_fits if fits is None else fits
        for i in reversed(valid):
            s = i * self.chunk
            if fits is None or fits(s, int(num_tokens), bool(spans)):
                return s, cur[:i]
            self._fit_cut = self._fit_cut or s
        return 0, []

    def _b_ok(self, blk, p0):
        return blk.b_zone == p0 if self.strict_zone_equal else blk.b_zone <= p0

    def _boundary_ok(self, b, spans):
        if not (self.strict_spans and spans):
            return True
        return not any(st < b < st + n for st, n, *_ in spans)

    def _digests(self, key_tokens, top, salt, spans):
        t = _as_i64(key_tokens)
        return Chain(self.chunk, salt).extend(t, top).digests

    # ---- tiered cache (DSV41_TIER; tiercache/DESIGN.md sections 2 and 4, lane T5). Every method below is reached only with a TierStore attached; with none the index is the 0.30.0 one -------------------
    def attach_tier(
        self,
        tier,
        io=None,
        min_gain=2048,
        pin_frac=0.02,
        pin_ttl_s=7200.0,
        sample=32,
        pin_max_tokens=65536,
        halo_first=True,
    ):
        """Attach a ``tier_store.TierStore`` (and the ``LocatedIO`` that moves bytes between it and the device). ``min_gain``: a tier hit must beat the best device hit by this many tokens;
        ``pin_frac``: the most pages of a row that pins may hold (2 % = about 42K tokens a row at B=8); ``pin_ttl_s``: the pin of a request hint (``plan_hit(pin=)``) lasts this long from its last
        use (<= 0: for good); ``sample``: how many victims the block picker offers the tier's policy; ``halo_first``: queued blocks that carry a halo record the tier lacks are read back before the others (DSV41_TIER_HALO_FIRST, default on); ``pin_max_tokens``: a pin hint (plugin contract: SECONDS, ``plan_hit(pin=)`` / worker
        ``mm_pin``) pins the block-aligned prefix of the request up to this many tokens (and as far as the row's pin cap allows). None detaches (the index is then exactly the 0.30.0 one).
        """
        with self._lock:
            if tier is None:
                self.tier = self.tier_io = None
                return
            from models.demos.blackhole.deepseek_v41_flash.tt import tier_store as TS

            self._ts = TS
            self.tier, self.tier_io = tier, io
            self.tier_min_gain = int(min_gain)
            self.tier_sample = max(1, int(sample))
            self.pin_cap_blocks = max(1, int(float(pin_frac) * self.caps["pages"] / self.ppc))
            self.pin_ttl_s = float(pin_ttl_s) if float(pin_ttl_s) > 0 else float("inf")
            self.pin_max_tokens = int(pin_max_tokens)
            self.halo_first = bool(halo_first)
            self._tne = (-1e18, False)  # (time, answer) of ``tier_nonempty``
            self.tier_gen = 0  # bumped by every wipe: a read-back that started before it must not repopulate the tier
            self._tier_q = OrderedDict()  # (row, digest) -> block: write-through queue (commit order, parents first)
            self._tier_hq = (
                OrderedDict()
            )  # (row, digest) hints: queued blocks that carry a halo record the tier lacks, read back FIRST (``halo_first``); ``_tier_q`` stays the authority, stale hints are dropped lazily
            self._tier_hw = (
                OrderedDict()
            )  # (row, digest) -> [TierDemand, halo kinds still to read, in flight]: blocks whose halo records the persist worker is still reading (pinned until the last one landed)
            self._pin_hint = OrderedDict()  # req id -> (tokens, ttl_s) of a ``plan_hit(pin=)``, taken at ``bind``
            for k in (
                "tier_plans", "tier_plan_tokens", "tier_nopages", "tier_done", "tier_failed", "tier_partial", "tier_halo_rescue", "tier_restored_tokens", "tier_forced", "tier_evict_unpersisted",
                "tier_halo_free", "tier_queued", "tier_demoted", "tier_demote_halos", "tier_demote_fail", "tier_prefetch_fail", "tier_requeued", "tier_flush_wiped", "tier_wipes", "tier_plans_dropped", "tier_pins",
                "tier_pin_refused", "tier_hits_host", "tier_hits_ssd", "tier_queue_overflow", "tier_halo_prio", "tier_halo_evict_unp_a", "tier_halo_evict_unp_b",
                "tier_worker_jobs", "tier_worker_halo_jobs", "tier_worker_aborted", "tier_worker_refused", "tier_worker_busy", "tier_worker_enq_blocks", "tier_worker_enq_halos",
            ):  # fmt: skip
                self.counters.setdefault(k, 0)

    def _tier_on_peek(self):
        return self.tier_nonempty()

    def _tier_on(self):
        return self.tier is not None and not self.tier.disabled

    # -- device victim: leaf first, pinned never, free demotion first
    def _evict_tier_victim(self, ri):
        """``_evict_lru_block`` with a tier: the candidates are the oldest unreferenced LEAVES (a block with a live descendant is never offered, so a chain is evicted deepest first), minus pinned
        blocks and blocks whose read-back is running; the tier's device policy picks among ``tier_sample`` of them and prefers blocks it already holds (the eviction is then a free demotion). A block
        still waiting in the write-through queue is taken only when nothing else is left (counted ``tier_forced``: that block is lost to the tier), never one that is being read.
        """
        row = self._rows[ri]
        now = self.clock()
        cands, waiting = [], None
        for blk in row.lru.values():  # oldest first
            if blk.refs or blk.children or blk.pin > now or blk.tpin == 2:
                continue
            if blk.tpin == 1:
                if waiting is None:
                    waiting = blk
                continue
            cands.append(blk)
            if len(cands) >= self.tier_sample:
                break
        victim = None
        if cands:
            TS = self._ts
            j = self.tier.pick_device_victim(
                [
                    TS.VictimInfo(key=b.key, tier="device", depth_tokens=b.idx * self.chunk, size=len(b.pages))
                    for b in cands
                ]
            )
            victim = cands[j if j >= 0 else 0]
        elif waiting is not None:
            victim = waiting
            self._tier_q.pop((ri, victim.key), None)
            victim.tpin = 0
            self.counters["tier_forced"] += 1
        if victim is None:
            return False
        if cands and not self.tier.persisted(victim.key):
            self.counters["tier_evict_unpersisted"] += 1
        self._evict_block(ri, victim)
        return True

    # -- pins
    def _row_pins(self, ri, now):
        row = self._rows[ri]
        for b in [b for b in row.pins if b.pin <= now or b.state != "live"]:
            row.pins.discard(b)
        return len(row.pins)

    def _pin_blocks(self, ri, blks, until, now, partial=False):
        """lock held. Pin ``blks`` of row ``ri`` until ``until`` (``clock()`` time). All or nothing: when the NEW pins would pass the row's cap nothing is pinned (``tier_pin_refused``).
        ``partial``: pin the leading blocks that fit under the cap (a hint on a long prompt pins its first part). -> blocks pinned (0: refused)
        """
        room = self.pin_cap_blocks - self._row_pins(ri, now)
        new = [b for b in blks if b.pin <= now]
        if len(new) > room:
            if not partial:
                self.counters["tier_pin_refused"] += 1
                return 0
            keep, k = [], 0
            for b in blks:
                if b.pin <= now:
                    if k >= room:
                        break
                    k += 1
                keep.append(b)
            self.counters["tier_pin_refused"] += 1
            blks, new = keep, [b for b in keep if b.pin <= now]
            if not blks:
                return 0
        row = self._rows[ri]
        for b in blks:
            b.pin = max(b.pin if b.pin > now else 0.0, until)
            row.pins.add(b)
        self.counters["tier_pins"] += len(new)
        return len(blks)

    @_locked
    def pin(self, digests, ttl_s=None, rows=None):
        """Pin the prefix chain ``digests`` (root first): in every row (or ``rows``) where its blocks are resident, and in the tier (the deepest block the tier holds, with its ancestors; deeper blocks
        are pinned when their write-through lands). A pinned block is never a victim of the block picker and its halo records are the last to go; ``ttl_s`` None = for good. The cap is per row (see
        ``attach_tier``). -> dict(rows={row: blocks pinned}, refused=[rows], tier=blocks pinned in the tier)"""
        out = dict(rows={}, refused=[], tier=0)
        if self.tier is None:
            return out
        now = self.clock()
        until = float("inf") if ttl_s is None else now + float(ttl_s)
        for ri in range(self.rows) if rows is None else rows:
            row = self._rows[ri]
            blks = []
            for d in digests:
                b = row.blocks.get(d)
                if b is None:
                    break
                blks.append(b)
            if not blks:
                continue
            if self._pin_blocks(ri, blks, until, now):
                out["rows"][ri] = len(blks)
            else:
                out["refused"].append(ri)
        for d in reversed(list(digests)):
            if self.tier.persisted(d):
                out["tier"] = self.tier.pin(d, ttl_s=ttl_s)
                break
        return out

    @_locked
    def unpin(self, digests):
        n = 0
        for row in self._rows:
            for d in digests:
                b = row.blocks.get(d)
                if b is not None and b.pin:
                    b.pin = 0.0
                    row.pins.discard(b)
                    n += 1
        if self.tier is not None:
            self.tier.unpin(list(digests))
        return n

    @_locked
    def pinned_blocks(self):
        now = self.clock()
        return [self._row_pins(ri, now) for ri in range(self.rows)]

    def _hint_ttl(self, pin):
        """(tokens, ttl_s) of a pin hint. Plugin contract: ``pin`` is a number of SECONDS (the request's ``tt_pin``, validated by the plugin); the prefix pinned is the block-aligned prompt up to
        ``pin_max_tokens``. A pair (tokens, ttl_s) names both (tests / the boot config). None: not a pin"""
        try:
            if isinstance(pin, (tuple, list)):
                tokens, ttl = int(pin[0]), float(pin[1])
            else:
                tokens, ttl = self.pin_max_tokens, float(pin)
        except (TypeError, ValueError):
            return None
        return (tokens, ttl) if tokens > 0 and ttl > 0 else None

    @_locked
    def set_pin_hint(self, req_id, pin):
        """the pin hint of a request that reaches the model through the worker (``mm_pin``) and not through ``plan_hit`` (the scheduler asks the model only when its tier is non-empty): taken at
        ``bind``, or at once when the request is bound already"""
        if self.tier is None or req_id is None:
            return False
        hint = self._hint_ttl(pin)
        if hint is None:
            return False
        req = self._reqs.get(req_id)
        if req is not None and req.state == "bound":
            if req.pin is None:
                req.pin = hint
                self._pin_hit_path(req.row, [b for b in req.held if b.state == "live"], hint)
            return True
        self._pin_hint[req_id] = hint
        while len(self._pin_hint) > 4096:
            self._pin_hint.popitem(last=False)
        return True

    def _pin_hit_path(self, ri, path, hint):
        """lock held: a hit with a pin hint pins (and refreshes) its path up to the hint's tokens (as far as the row's cap allows), in the device row and in the tier"""
        tokens, ttl = hint
        now = self.clock()
        blks = sorted((b for b in path if b.idx * self.chunk <= tokens), key=lambda b: b.idx)
        n = self._pin_blocks(ri, blks, now + ttl, now, partial=True) if blks else 0
        if n and self.tier.persisted(blks[n - 1].key):
            self.tier.pin(blks[n - 1].key, ttl_s=None if ttl == float("inf") else ttl)

    # -- write-through queue (commit -> tier), drained by the MODEL thread between replays
    def _tier_commit(self, ri, blk, req, cp):
        """lock held: a block / halo record just published by ``finish_chunk``: pin it when its request carries a pin hint, queue its write-through"""
        if req.pin is not None and blk.idx * self.chunk <= req.pin[0]:
            now = self.clock()
            if not self._pin_blocks(ri, [blk], now + req.pin[1], now):
                req.pin = None  # (the row's cap: the deeper blocks of the prompt are not pinned either)
        if req.notier or not self._tier_on():
            return
        key = (ri, blk.key)
        if (
            self.halo_first
            and (blk.halo_a >= 0 or blk.halo_b >= 0)
            and not (
                (blk.halo_a < 0 or self.tier.has("a", blk.key)) and (blk.halo_b < 0 or self.tier.has("b", blk.key))
            )
        ):
            self._tier_hq[key] = True
            self._tier_hq.move_to_end(key)
        if key in self._tier_q:
            return
        tier = self.tier
        if (
            tier.has("k", blk.key)
            and (blk.halo_a < 0 or tier.has("a", blk.key))
            and (blk.halo_b < 0 or tier.has("b", blk.key))
        ):
            return
        if blk.tpin == 0:
            blk.tpin = 1
        self._tier_q[key] = blk
        self.counters["tier_queued"] += 1
        while (
            len(self._tier_q) > 1 << 16
        ):  # (a model thread that never flushes: the oldest give up their claim, they stay evictable)
            _, old = self._tier_q.popitem(last=False)
            if old.tpin == 1:
                old.tpin = 0
            self.counters["tier_queue_overflow"] += 1

    def tier_nonempty(self, salt=None):
        """cheap gate of the plugin (``prefix_hooks.model_tier_nonempty``): may the model hold a prefix vLLM does not? False without a tier, with a disabled one, or while the tier is empty and nothing is pinned on the device. The answer is cached for 0.5 s (the
        scheduler asks per waiting request per pass). ``salt``: a digest embeds it, a per-salt answer would need the keys; the whole tier answers
        """
        if self.tier is None or self.tier.disabled:
            return False
        now = time.monotonic()
        t, v = self._tne
        if now - t > 0.5:
            # (entries in a tier, or a pinned block on the device: vLLM's own pool may have dropped its hash of a pinned prefix while the model still holds it, and that hit must be asked for)
            v = self.tier.stats().get("entries", 0) > 0 or sum(self.pinned_blocks()) > 0
            self._tne = (now, v)
        return v

    @_locked
    def tier_skip(self, req_id):
        """the request's blocks are never written to the tier (image prompts: text only in v1)"""
        req = self._reqs.get(req_id)
        if req is not None:
            req.notier = True

    @_locked
    def tier_pending(self):
        return (len(self._tier_q) + len(self._tier_hw)) if self.tier is not None else 0

    @_locked
    def tier_take(self, n=None):
        """-> [TierDemand] (at most ``n``, queue order): the blocks the model thread reads back now. Taken blocks cannot be evicted and their halo slots are held until ``tier_done``."""
        out = []
        if self.tier is None:
            return out
        now = self.clock()
        while self._tier_q and (n is None or len(out) < n):
            hk = None
            if (
                self.halo_first and self._tier_hq
            ):  # a queued block whose halo record the tier lacks goes first (the record is the scarce state: 240 A / 64 B slots a row at B=16)
                while self._tier_hq:
                    k0, _ = self._tier_hq.popitem(last=False)
                    if k0 in self._tier_q and (self._tier_q[k0].halo_a >= 0 or self._tier_q[k0].halo_b >= 0):
                        hk = k0
                        break
            if hk is not None:
                (ri, d), blk = hk, self._tier_q.pop(hk)
                self.counters["tier_halo_prio"] += 1
            else:
                (ri, d), blk = self._tier_q.popitem(last=False)
            if blk.state != "live" or blk.tpin != 1:
                if blk.tpin == 1:
                    blk.tpin = 0
                continue
            blk.tpin = 2
            blk.halo_pins += 1
            ttl = None if blk.pin <= now else (blk.pin - now if blk.pin != float("inf") else float("inf"))
            out.append(
                TierDemand(
                    d,
                    blk.parent.key if blk.parent is not None else None,
                    blk.idx - 1,  # (the tier counts blocks from 0, the index from 1)
                    blk.tipb,
                    blk.b_zone,
                    TierLoc(ri, tuple(blk.pages), blk.key_slot, blk.halo_a, blk.halo_b),
                    ttl,
                    blk,
                )
            )
        return out

    @_locked
    def tier_done(self, items):
        for d in items:
            blk = d.blk
            if blk.tpin == 2:
                blk.tpin = 0
            if blk.halo_pins > 0:
                blk.halo_pins -= 1

    @_locked
    def _tier_requeue(self, items):
        for d in reversed(items):
            blk = d.blk
            if blk.tpin == 2:
                blk.tpin = 1 if blk.state == "live" else 0
            if blk.halo_pins > 0:
                blk.halo_pins -= 1
            if blk.state == "live":
                self._tier_q[(d.loc.row, d.digest)] = blk
                self._tier_q.move_to_end((d.loc.row, d.digest), last=False)
                self.counters["tier_requeued"] += 1

    # -- persist worker (DSV41_TIER_WORKER=1): the model thread enqueues the device reads, tt/tier_worker.PersistWorker waits and commits (tt/tier_jobs.py)
    tier_requeue = _tier_requeue

    @_locked
    def tier_halo_defer(self, d, kinds):
        """worker thread: block ``d`` is in the tier; its halo records ``kinds`` are read next (the block stays pinned until the last one landed)"""
        self._tier_hw[(d.loc.row, d.digest)] = [d, list(kinds), 0]

    @_locked
    def tier_halo_next(self):
        """model thread: -> (TierDemand, kind) of a halo record to read now (one at a time per staging), or None"""
        for ent in self._tier_hw.values():
            if ent[1]:
                ent[2] += 1
                return ent[0], ent[1].pop(0)
        return None

    @_locked
    def tier_halo_unpop(self, d, kind):
        ent = self._tier_hw.get((d.loc.row, d.digest))
        if ent is not None:
            ent[1].insert(0, kind)
            ent[2] -= 1

    def tier_halo_landed(self, d, kind):
        """worker thread: the read of (d, kind) ended (landed, failed or given up). The last one finishes the block"""
        fin = False
        with self._lock:
            ent = self._tier_hw.get((d.loc.row, d.digest))
            if ent is not None:
                ent[2] -= 1
                if not ent[1] and ent[2] <= 0:
                    del self._tier_hw[(d.loc.row, d.digest)]
                    fin = True
        if fin:
            self.tier_item_done(d, True)

    def tier_item_done(self, d, ok):
        """worker thread: the block ``d`` is finished (pin of its request hint, then the index pins are released)"""
        try:
            if ok and d.pin_ttl is not None and self.tier is not None:
                self.tier.pin(d.digest, ttl_s=None if d.pin_ttl == float("inf") else d.pin_ttl)
        finally:
            self.tier_done([d])

    def tier_halo_inline(self, io, limit=None):
        """MODEL THREAD (worker off / tripped / closed): read the halo records the persist worker left waiting (in-line, blocking) and finish their blocks. -> records read"""
        tier, n = self.tier, 0
        while self._tier_hw and (limit is None or n < limit):
            w = self.tier_halo_next()
            if w is None:
                break
            d, kind = w
            ok = False
            try:
                io.set_locs({d.digest: d.loc})
                ok = tier.demote_halo(io, kind, d.digest, b_zone=d.b_zone)
            except Exception:  # noqa: BLE001
                ok = False
            self.counters["tier_demote_halos" if ok else "tier_demote_fail"] += 1
            n += ok
            self.tier_halo_landed(d, kind)
        return n

    def tier_flush_async(self, worker, max_blocks=None, io=None):
        """MODEL THREAD, between replays: the ENQUEUE half of the write-through. At most one halo record read (first: the record is the scarce state) and one block-set read are enqueued (ids uploads,
        gathers, events, CQ1 reads: non-blocking); the worker thread waits for the landing and commits (``tier_jobs``). Nothing is taken when the worker has no room or the staging is still owned by a
        read in flight (counted ``tier_worker_busy``); a refused job leaves its blocks queued. -> blocks enqueued"""
        from models.demos.blackhole.deepseek_v41_flash.tt import tier_jobs as TJ

        tier, io = self.tier, io or self.tier_io
        if tier is None or io is None or tier.disabled or worker is None:
            return 0
        c_ = self.counters
        t0 = time.perf_counter()
        n_enq = 0
        gen = self.tier_gen
        want = None
        if worker.has_room() and io.async_free("halo"):
            want = (
                self.tier_halo_next()
            )  # (the record is the scarce state: it goes first, in the set's ids upload when a set is read too)
        if not (worker.has_room() and io.async_free("sets")):
            c_["tier_worker_busy"] += 1
        elif self._tier_q:
            items = self.tier_take(min(int(max_blocks or io.async_blocks()), io.async_blocks()))
            if items:
                row = items[0].loc.row
                other = [d for d in items if d.loc.row != row]
                if other:  # (a set is one mesh row: the rest goes back to the front of the queue)
                    self._tier_requeue(other)
                    items = [d for d in items if d.loc.row == row]
                dup = {d.digest for d in items if tier.has("k", d.digest)}
                c_["tier_dup_skipped"] = c_.get("tier_dup_skipped", 0) + len(dup)
                need = [d for d in items if d.digest not in dup]
                ar = None
                try:
                    if need:
                        ar = io.read_set_async([d.loc for d in need], halo=(want[1], want[0].loc) if want else None)
                except Exception:  # noqa: BLE001 - the blocks go back to the queue, the next tick tries again
                    c_["tier_prefetch_fail"] += 1
                    self._tier_requeue(items)
                    items = []
                if items:
                    folded = want if (want is not None and ar is not None) else None
                    if worker.submit(TJ.BlockJob(self, tier, items, dup, need, ar, gen, hwant=folded)):
                        n_enq += len(items)
                        c_["tier_worker_enq_blocks"] += len(items)
                        if folded is not None:
                            c_["tier_worker_enq_halos"] += 1
                            want = None
                    else:
                        if ar is not None:
                            ar.abort()
                        self._tier_requeue(items)
                        c_["tier_worker_refused"] += 1
        if want is not None:  # (no set to carry it: a halo-only read)
            d, kind = want
            ar = None
            try:
                ar = io.read_halo_async(kind, d.digest, loc=d.loc)
            except Exception:  # noqa: BLE001
                c_["tier_demote_fail"] += 1
            if ar is None:
                self.tier_halo_landed(d, kind)
            elif worker.submit(TJ.HaloJob(self, tier, d, kind, ar, gen)):
                c_["tier_worker_enq_halos"] += 1
            else:
                ar.abort()
                self.tier_halo_unpop(d, kind)
                c_["tier_worker_refused"] += 1
        c_["tier_us_enqueue"] = c_.get("tier_us_enqueue", 0) + int(1e6 * (time.perf_counter() - t0))
        return n_enq

    def tier_flush(self, max_blocks=None, budget_s=None, io=None):
        """MODEL THREAD, between replays: read the queued blocks (and the halo records they carry that the tier lacks) back from the device into the tier (``TierStore.demote_block`` /
        ``demote_halo`` through ``io``). ``budget_s``: stop after that many seconds (the rest stays queued). A wipe (``reset_tiers`` / ``reset``) while the reads run wipes the tier again at the
        end, so a block that was read before the reset is never published after it. -> blocks written"""
        tier, io = self.tier, io or self.tier_io
        if tier is None or io is None or tier.disabled:
            return 0
        if self._tier_hw:  # (halo records the persist worker did not get to: the in-line path finishes them)
            self.tier_halo_inline(io, max_blocks)
        tt0 = time.perf_counter()
        items = self.tier_take(max_blocks)
        c_ = self.counters
        c_["tier_us_take"] = c_.get("tier_us_take", 0) + int(1e6 * (time.perf_counter() - tt0))
        if not items:
            return 0
        t0 = time.perf_counter()
        gen, n, done = self.tier_gen, 0, []
        pf = getattr(io, "prefetch", None)
        # (a block the tier already holds -- the same digest queued by another mesh row, a re-queue for a late halo -- is not read from the device again: t7j measured 60 % of the prefetched blocks never used)
        dup = {d.digest for d in items if tier.has("k", d.digest)}
        c_["tier_dup_skipped"] = c_.get("tier_dup_skipped", 0) + len(dup)
        need = [d for d in items if d.digest not in dup]
        if (
            pf is not None and len(need) > 1
        ):  # (the device IO reads the queued blocks ahead in batches; ``read_block`` below is then served from that copy)
            tp0 = time.perf_counter()
            try:
                pf({d.digest: d.loc for d in need})
            except Exception:  # noqa: BLE001 - the per-block reads below read them one by one
                self.counters["tier_prefetch_fail"] += 1
            c_["tier_us_prefetch"] = c_.get("tier_us_prefetch", 0) + int(1e6 * (time.perf_counter() - tp0))
        try:
            for d in items:
                if budget_s is not None and done and time.perf_counter() - t0 > budget_s:
                    break
                try:
                    io.set_locs({d.digest: d.loc})
                    tb0 = time.perf_counter()
                    ok = d.digest in dup or tier.demote_block(
                        io, d.digest, parent=d.parent, idx=d.idx, tip=d.tip, b_zone=d.b_zone
                    )
                    c_["tier_us_blocks"] = c_.get("tier_us_blocks", 0) + int(1e6 * (time.perf_counter() - tb0))
                    if not ok:
                        self.counters["tier_demote_fail"] += 1
                    else:
                        n += 1
                        for kind, slot in (("a", d.loc.halo_a), ("b", d.loc.halo_b)):
                            if slot >= 0 and not tier.has(kind, d.digest):
                                th0 = time.perf_counter()
                                ok_h = tier.demote_halo(io, kind, d.digest, b_zone=d.b_zone)
                                c_["tier_us_halos"] = c_.get("tier_us_halos", 0) + int(
                                    1e6 * (time.perf_counter() - th0)
                                )
                                if ok_h:
                                    self.counters["tier_demote_halos"] += 1
                                else:
                                    self.counters["tier_demote_fail"] += 1
                        if d.pin_ttl is not None:
                            tier.pin(d.digest, ttl_s=None if d.pin_ttl == float("inf") else d.pin_ttl)
                except (
                    Exception
                ):  # noqa: BLE001 - a failed read-back is a block the tier lacks (a miss later), never an error here
                    self.counters["tier_demote_fail"] += 1
                done.append(d)
        finally:
            td0 = time.perf_counter()
            self.tier_done(done)
            c_["tier_us_done"] = c_.get("tier_us_done", 0) + int(1e6 * (time.perf_counter() - td0))
            if len(done) < len(items):
                self._tier_requeue(items[len(done) :])
        self.counters["tier_demoted"] += n
        if self.tier_gen != gen:
            tier.wipe()
            self.counters["tier_flush_wiped"] += 1
        return n

    # -- the tier walk of plan_hit
    def _tier_candidate(self, digests, num_tokens, max_hit, rowd, hit, fits):
        """pure lookup (no state change): the deepest tier hit that beats the device hit ``hit`` by ``tier_min_gain`` on a row with a free user. -> ((row, RestorePlan, device depth) or None, depth in
        tokens of the deepest resident chain of the tier). The tier is asked once per candidate row with that row's device depth and halo records (partial restore: only the blocks beyond it are fetched)
        """
        tier, chunk = self.tier, self.chunk
        tb = tier.lookup_chain(digests, 0).depth
        best = None
        for ri, (dep, rhit, nfree) in enumerate(rowd):
            if not nfree or max(tb, dep) * chunk < hit + self.tier_min_gain:
                continue
            row = self._rows[ri]
            dh = {}
            for i in range(1, dep + 1):
                b = row.blocks[digests[i - 1]]
                dh[i] = (b.halo_a >= 0, b.halo_b >= 0, b.b_zone)
            mh = max_hit
            f = self.hit_fits if fits is None else fits
            rp = None
            for _ in range(4):  # (the deepest hit the resume rule of P accepts)
                rp = tier.plan_restore(
                    digests, num_tokens, max_hit=mh, device_depth=dep, device_hit_tokens=hit, device_halos=dh,
                    margin=self.margin, zone=self.zone, chunk=chunk, strict_zone_equal=self.strict_zone_equal, min_gain=self.tier_min_gain,
                )  # fmt: skip
                if rp is None or f is None or f(rp.hit_tokens, int(num_tokens), False):
                    break
                mh = rp.hit_tokens - chunk
                rp = None
            if rp is not None and (best is None or (rp.hit_tokens, dep) > (best[1].hit_tokens, best[2])):
                best = (ri, rp, dep)
        return best, tb * chunk

    def _tier_make(self, req_id, chain, num_tokens, cand, fin_users):
        """lock held: reserve the plan of a tier hit on row ``cand[0]``: hold the device-resident part of the chain (shared pages), allocate fresh private pages for the rest and a user. The model
        restores the rest (``PagedApc.tier_restore``) and ``tier_finish`` makes the plan a local one. -> HitPlan or None (no free user / no pages)
        """
        ri, rp, dep = cand
        row = self._rows[ri]
        free = self._free_users(ri, fin_users)
        if not free:
            return None
        digests, chunk = chain.digests, self.chunk
        hb = rp.hit_tokens // chunk
        s_b = min(dep, hb)
        path = [row.blocks[digests[i]] for i in range(s_b)]
        for blk in path:
            blk.refs += 1
        try:
            pages = self._alloc_pages(ri, (hb - s_b) * self.ppc)
        except OutOfPages:
            for blk in path:
                blk.refs -= 1
            self.counters["tier_nopages"] += 1
            return None
        user = min(free)
        req = _Req(req_id, "planned", ri, user, self.clock() + self.ttl)
        req.chain, req.prompt_len = chain, int(num_tokens)
        req.priv.update(pages)
        for blk in path:
            req.held.append(blk)
            self._touch(row, blk, halos=blk is path[-1])
        tip_d = digests[hb - 1]
        TS = self._ts
        ts = TierSource(
            rp, list(digests[:hb]), s_b,
            want_a=(TS.KIND_HALO_A, tip_d) in rp.tiers, want_b=(TS.KIND_HALO_B, tip_d) in rp.tiers,
            source="ssd" if rp.ssd_keys else "host",
        )  # fmt: skip
        if ts.want_b:
            ts.b_zone = int(self.tier.halo_status(tip_d)["b_zone"])
        req.tsrc = ts
        if (
            s_b == hb and path[-1].halo_a >= 0
        ):  # (halo-only rescue of a resident tip: its present records stay until restored)
            path[-1].halo_pins += 1
            req.halo_pins.append(path[-1])
        req.plan = HitPlan(
            hit_tokens=rp.hit_tokens,
            row=ri,
            user=user,
            block_ids=tuple(b.id for b in path),
            page_ids=tuple(p for b in path for p in b.pages) + tuple(pages),
            key_slots=tuple(b.key_slot for b in path),
            tier=True,
        )
        self._reserved[user] = req_id
        self._reqs[req_id] = req
        self.counters["tier_plans"] += 1
        self.counters["tier_plan_tokens"] += rp.hit_tokens - s_b * chunk
        if s_b == hb:
            self.counters["tier_halo_rescue"] += 1
        if rp.ssd_keys:
            self.tier.prefetch(rp.fetch, epoch=rp.epoch)
        return req.plan

    @_locked
    def tier_source(self, req_id):
        """the TierSource of a tier plan (None: not a tier plan)"""
        req = self._reqs.get(req_id)
        return None if req is None else req.tsrc

    @_locked
    def tier_finish(self, req_id, fits=None):
        """After the model restored what it could (landed blocks published with ``finish_chunk``, the rest ``abort_chunk``ed): rewrite a tier plan into a normal LOCAL plan at the deepest block of
        the chain that now has a valid halo (``_lookup_row``, so the halo rules are exactly the device's). It can be shorter than planned (a restore that stopped early, a record that did not land,
        a wipe): the blocks past it are released and its page list is cut there (the request computes into fresh pages from the new hit on). -> the HitPlan, or None when nothing is left (the caller
        releases the request: it computes from 0)."""
        req = self._reqs.get(req_id)
        if req is None or req.tsrc is None:
            return None
        old, ts = req.plan, req.tsrc
        req.tsrc = None
        for blk in req.halo_pins:
            blk.halo_pins -= 1
        req.halo_pins = []
        row = self._rows[req.row]
        hit, path = self._lookup_row(req.row, req.chain.digests, req.prompt_len, old.hit_tokens, None, fits)
        if not hit:
            self.counters["tier_failed"] += 1
            return None
        n = hit // self.chunk
        keep = set(id(b) for b in path)
        for blk in list(req.held):
            if id(blk) not in keep:
                blk.refs -= 1
                req.held.remove(blk)
                if blk.state == "dead" and blk.refs == 0:
                    row.free_pages.extend(reversed(blk.pages))
                    blk.state = "gone"
        for blk in path:
            if blk not in req.held:
                blk.refs += 1
                req.held.append(blk)
        pages = list(old.page_ids)
        if (
            n < old.hit_tokens // self.chunk
        ):  # shorter hit: the pages past it must be this request's own to compute into
            cut = n * self.ppc
            for p in pages[cut:]:
                if p in req.priv:
                    req.priv.discard(p)
                    row.free_pages.append(p)
            pages = pages[:cut]
            req.pages = list(pages)
            self.counters["tier_partial"] += 1
        for blk in path:
            self._touch(row, blk, halos=blk is path[-1])
        tip = path[-1]
        tip.halo_pins += 1
        req.halo_pins.append(tip)
        req.tip = tip
        req.plan = HitPlan(
            hit_tokens=hit,
            row=req.row,
            user=req.user,
            block_ids=tuple(b.id for b in path),
            page_ids=tuple(pages),
            key_slots=tuple(b.key_slot for b in path),
            halo_a=tip.halo_a,
            halo_b=tip.halo_b if hit > zone_start(req.prompt_len, self.zone, self.chunk) else -1,
        )
        landed = max(0, hit - ts.s_b * self.chunk)
        self.counters["tier_done"] += 1
        self.counters["tier_restored_tokens"] += landed
        self.counters["tier_hits_" + ts.source] += 1 if landed or ts.s_b * self.chunk == old.hit_tokens else 0
        return req.plan

    # -- reset
    @_locked
    def reset_tiers(self):
        """``reset_prefix_cache`` on the SCHEDULER thread: wipe every tier NOW (``TierStore.wipe``: the index is empty and in-flight reads / writes are invalidated when this returns), forget the
        write-through queue and drop the tier plans that are only reserved. The device index itself is reset later by the model thread (``reset``). -> tier entries dropped
        """
        if self.tier is None:
            return 0
        self.tier_gen += 1
        for blk in self._tier_q.values():
            if blk.tpin == 1:
                blk.tpin = 0
        self._tier_q.clear()
        for (
            ent
        ) in (
            self._tier_hw.values()
        ):  # (blocks waiting for halo reads of the persist worker: give their pins back; a record still in flight lands in the wiped tier and is wiped again)
            blk = ent[0].blk
            if blk.tpin == 2:
                blk.tpin = 0
            if blk.halo_pins > 0:
                blk.halo_pins -= 1
        self._tier_hw.clear()
        if self.tier is not None:
            self._tier_hq.clear()
        for rid in [r.id for r in self._reqs.values() if r.state == "planned" and r.tsrc is not None]:
            self._drop(rid)
            self._mark_lost(rid)
            self.counters["tier_plans_dropped"] += 1
        self.counters["tier_wipes"] += 1
        return self.tier.wipe()

    # ---- reservation ----------------------------------------------------------------------------------------------------------------------------------
    def _drop(self, rid):
        """forget a request completely (planned or bound): holds, pins, pages, user, pending chunks."""
        req = self._reqs.pop(rid, None)
        if req is None:
            return None
        for cp in req.cps:
            self._abort_cp(req, cp)
        for blk in req.halo_pins:
            blk.halo_pins -= 1
        for blk in req.held:
            blk.refs -= 1
            if blk.refs <= 0:
                blk.infl = False
            if blk.state == "dead" and blk.refs == 0:
                self._rows[blk.row].free_pages.extend(reversed(blk.pages))
                blk.state = "gone"
        row = self._rows[req.row] if req.row >= 0 else None
        if row is not None:
            row.free_pages.extend(sorted(req.priv, reverse=True))
        self._reserved.pop(req.user, None) if self._reserved.get(req.user) == rid else None
        self._busy.pop(req.user, None) if self._busy.get(req.user) == rid else None
        return req

    def _chain_for(self, req_id, key_tokens, num_tokens, salt, top):
        """the chain of ``key_tokens`` cut at ``top`` (lock held). pfrate 11-30 (host gaps, B=16 ZC arm): the scheduler re-plans every WAITING request on every step it runs a
        prefill pass; converting the prompt list to int64 + re-hashing it cost 3.1 ms per 100k tokens per request per step (25-50 ms per decode round with >= 16 waiting). The
        hashed chain of a request (id, length, salt) is cached with its per-chunk states (bounded LRU, DSV41_APC_CHAIN_CACHE entries); a cut is a copy of one state.
        """
        cap_n = int(os.environ.get("DSV41_APC_CHAIN_CACHE", "128"))
        if req_id is None or cap_n <= 0:
            return Chain(self.chunk, salt).extend(_as_i64(key_tokens), top)
        cache = self.__dict__.setdefault("_chain_cache", OrderedDict())
        key = (req_id, int(num_tokens), bytes(salt or b""))
        ent = cache.get(key)
        k = int(top) // self.chunk
        if ent is None or len(ent.digests) < min(k, int(num_tokens) // self.chunk):
            ent = Chain(self.chunk, salt).keep_states()
            ent.extend(_as_i64(key_tokens), max(int(top), int(num_tokens) - self.margin))
            cache[key] = ent
            self.counters["chain_hashed"] = self.counters.get("chain_hashed", 0) + 1
        else:
            self.counters["chain_cached"] = self.counters.get("chain_cached", 0) + 1
        cache.move_to_end(key)
        while len(cache) > cap_n:
            cache.popitem(last=False)
        return ent.prefix(min(k, len(ent.digests)))

    @_locked
    def prehash(self, req_id, key_tokens, num_tokens, salt=b""):
        """DSV41_ADMIT_PREHASH: hash the chain ``plan_hit`` / ``peek_home(req_id=)`` of this request will cut (``_chain_for``'s cache, the
        same entry their own miss would build). No index state changes. -> the number of chunk digests cached (0: nothing to hash).
        """
        top = max(int(num_tokens) - self.margin, 0) // self.chunk * self.chunk
        if req_id is None or top <= 0 or not self.rows:
            return 0
        return len(self._chain_for(req_id, key_tokens, num_tokens, salt, top).digests)

    @_locked
    def peek_home(self, key_tokens, num_tokens, max_hit=None, salt=b"", finished_ids=(), touch=False, req_id=None):
        """READ-ONLY look for the bounded home-row hold of the scheduler: -> (deepest resident hit of any row, that row (-1 = none), free users per row). Nothing is planned, pinned, reserved, dropped or
        counted (``plan_hit`` does all of that), so it can be asked on every scheduler step. ``finished_ids`` as in ``plan_hit``.
        ``touch``: refresh the LRU position of the block (and its halo slots) the hit resumes from, so that a request held for a busy home row does not lose its resume point to the halo / block
        eviction of the commits that run meanwhile (measured: a 511 k hit gone after 31 s of hold, the halo A store being full). Only the recency order changes.
        """
        fin_users = {r.user for r in (self._reqs.get(i) for i in finished_ids) if r is not None and r.state == "bound"}
        num_tokens = int(num_tokens)
        top = (
            max(min(num_tokens - self.margin, int(max_hit) if max_hit is not None else 1 << 60), 0)
            // self.chunk
            * self.chunk
        )
        free = [len(self._free_users(ri, fin_users)) for ri in range(self.rows)]
        if top <= 0 or not self.rows:
            return 0, -1, free
        if req_id is not None:  # (DSV41_ADMIT_PEEK_CACHE: the request's cached chain, the digests a fresh hash gives)
            digests = self._chain_for(req_id, key_tokens, num_tokens, salt, top).digests
        else:
            digests = Chain(self.chunk, salt).extend(_as_i64(key_tokens), top).digests
        best, home, bpath = 0, -1, None
        rowd = []
        for ri in range(self.rows):
            hit, path = self._lookup_row(ri, digests, num_tokens, max_hit)
            if self.tier is not None:
                rowd.append((self._depth, hit, free[ri]))
            if hit > best:
                best, home, bpath = hit, ri, path
        if touch and best > 0:
            self._touch(self._rows[home], bpath[-1], halos=True)
        if self.tier is not None and not self.tier.disabled and self._tier_on_peek():
            tc, _ = self._tier_candidate(digests, num_tokens, max_hit, rowd, best, None)
            if (
                tc is not None
            ):  # (the resident depth stays the DEVICE's: a tier hit has no home row, the caller must not hold for it; the 4th element is the tier's hit)
                return best, home, free, int(tc[1].hit_tokens)
        return best, home, free

    def _log_loss(self, req_id, num_tokens, top, digests, hit, ri, any_hit, depth, home, row_info):
        """one line for a plan whose deepest resident hit is lost (busy row), shortened by a missing halo, or whose chain was evicted (blocks that were resident earlier); lock held"""
        ev = 0
        for i in range(1, top // self.chunk + 1):
            d = digests[i - 1]
            if d in self._evicted or any(d in r.blocks for r in self._rows):
                ev = i
            else:
                break
        ev = ev * self.chunk
        lost_busy = max(any_hit - hit, 0)
        lost_halo = max(depth - any_hit, 0)
        lost_ev = max(ev - max(depth, any_hit), 0)
        if not (lost_busy or lost_halo or lost_ev):
            return
        reason = "busy_row" if lost_busy else ("halo" if lost_halo else "evicted")
        self.loss_log(
            f"APC loss: req={req_id} n={num_tokens} attempt={self._planned.get(req_id, 1)} reason={reason} "
            f"resident_hit={any_hit} used_hit={hit} home_row={home if any_hit else -1} free_row={ri} "
            f"row_hits={[h for h, _ in row_info]} free_users={[f for _, f in row_info]} "
            f"lost_busy={lost_busy} lost_halo={lost_halo} lost_evicted={lost_ev} recompute={num_tokens - hit}"
        )

    @_locked
    def plan_hit(
        self, req_id, key_tokens, num_tokens, max_hit=None, salt=b"", spans=None, finished_ids=(), fits=None, pin=None
    ):
        """``finished_ids``: request ids the scheduler finished since the model was last told (their users count as free, see ``_free_users``).
        ``fits``: callable(hit, num_tokens, image) in place of ``hit_fits`` for this lookup. ``pin`` (tier only, ignored without one): the request's pin hint, SECONDS (plugin ``tt_pin``; or a pair (tokens, ttl_s)): at
        ``bind`` the blocks of this prompt (hit path, then every block the request commits) are pinned for that long, up to ``pin_max_tokens`` and the row's pin cap. With a tier the lookup also asks it for a deeper hit than the
        device holds (``tier_*``; the plan's ``tier`` flag): see ``tier_finish``"""
        self._expire()
        fin_users = {r.user for r in (self._reqs.get(i) for i in finished_ids) if r is not None and r.state == "bound"}
        self._drop(req_id)
        self._lost.pop(req_id, None)
        self.counters["lookups"] += 1
        self.last_diag = None
        hint = None
        if self.tier is not None:
            hint = None if pin is None else self._hint_ttl(pin)
            if hint is None:
                self._pin_hint.pop(req_id, None)
            else:
                self._pin_hint[req_id] = hint
                while len(self._pin_hint) > 4096:
                    self._pin_hint.popitem(last=False)
        if self.loss_log is not None:
            self._planned[req_id] = self._planned.get(req_id, 0) + 1
            while len(self._planned) > 8192:
                self._planned.popitem(last=False)
        num_tokens = int(num_tokens)
        top = (
            max(min(num_tokens - self.margin, int(max_hit) if max_hit is not None else 1 << 60), 0)
            // self.chunk
            * self.chunk
        )
        if top <= 0 or not self.rows:
            return HitPlan()
        chain = self._chain_for(req_id, key_tokens, num_tokens, salt, top)
        digests = chain.digests
        best = (0, -1, None, None)  # hit, row, path, free users
        deep = (0, -1, None)  # the deepest hit of any row, free user or not (cross-row copy source)
        any_hit = (
            depth
        ) = 0  # diagnostics: the deepest hit of any row (ignoring free users) and the deepest block chain (ignoring halos)
        row_info = []
        a_depth = cut = 0
        rowd = []  # (tier on) per row: (resident depth in blocks, its hit, number of free users)
        for ri in range(self.rows):
            free = self._free_users(ri, fin_users)
            hit, path = self._lookup_row(ri, digests, num_tokens, max_hit, spans, fits)
            cut = max(cut, self._fit_cut)
            if self.tier is not None:
                rowd.append((self._depth, hit, len(free)))
            row_info.append((hit, len(free)))
            any_hit = max(any_hit, hit)
            if hit > deep[0]:
                deep = (hit, ri, path)
            depth = max(depth, self._depth * self.chunk)
            a_depth = max(a_depth, self._a_depth)
            if not free:
                continue
            if hit > best[0] or (hit == best[0] and hit > 0 and len(free) > len(best[3])):
                best = (hit, ri, path, free)
        hit, ri, path, free = best
        tc = None
        thit = 0  # (tier on) the tier's hit, when it beats the device's; the halo-loss rule below then counts what neither could serve
        if self.tier is not None and not self.tier.disabled and not spans:
            tc, tdepth = self._tier_candidate(digests, num_tokens, max_hit, rowd, hit, fits)
            depth = max(depth, tdepth)
            thit = tc[1].hit_tokens if tc is not None else 0
        if any_hit > hit:
            self.counters["busy_loss"] += 1
            self.counters["busy_loss_tokens"] += any_hit - hit
        if cut > any_hit:
            self.counters["slot_cap"] += 1
            self.counters["slot_cap_tokens"] += cut - any_hit
        if depth > max(any_hit, cut, thit):
            self.counters["halo_loss"] += 1
            self.counters["halo_loss_tokens"] += depth - max(any_hit, cut, thit)
        if self.loss_log is not None:
            self._log_loss(req_id, num_tokens, top, digests, hit, ri, any_hit, depth, deep[1], row_info)
        if self.diag:
            ev = 0
            for i in range(1, top // self.chunk + 1):
                d = digests[i - 1]
                if d in self._evicted or any(d in r.blocks for r in self._rows):
                    ev = i
                else:
                    break
            self.last_diag = dict(
                req=req_id, n=num_tokens, top=top, ever=ev * self.chunk, depth=depth, a_depth=a_depth, any_hit=any_hit,
                hit=hit, row=ri, home=deep[1], row_hits=[h for h, _ in row_info], free=[f for _, f in row_info], xrow=0,
                p0=zone_start(num_tokens, self.zone, self.chunk), slot_cap=cut,
            )  # fmt: skip
        xhit = deep[0] if (self._xrow_on() and deep[0] - hit >= self.xrow_min and deep[0] <= self.xrow_max) else 0
        if tc is not None and thit >= xhit + (self.tier_min_gain if xhit else 0):
            tp = self._tier_make(req_id, chain, num_tokens, tc, fin_users)
            if tp is not None:
                if self.diag and self.last_diag is not None:
                    self.last_diag.update(tier=int(tp.hit_tokens), row=int(tp.row))
                return tp
        if xhit:
            xp = self._plan_xrow(req_id, chain, num_tokens, deep, ri, fin_users)
            if xp is not None:
                if self.diag and self.last_diag is not None:
                    self.last_diag.update(xrow=int(xp.hit_tokens), row=int(xp.row))
                return xp
        if not hit:
            return HitPlan()
        row = self._rows[ri]
        user = min(free)
        req = _Req(req_id, "planned", ri, user, self.clock() + self.ttl)
        req.chain = chain
        req.prompt_len = num_tokens
        for blk in path:
            blk.refs += 1
            req.held.append(blk)
            self._touch(row, blk, halos=blk is path[-1] or self.touch_path)
        tip = path[-1]
        tip.halo_pins += 1
        req.halo_pins.append(tip)
        req.tip = tip
        req.plan = HitPlan(
            hit_tokens=hit,
            row=ri,
            user=user,
            block_ids=tuple(b.id for b in path),
            page_ids=tuple(p for b in path for p in b.pages),
            key_slots=tuple(b.key_slot for b in path),
            halo_a=tip.halo_a,
            halo_b=(
                tip.halo_b if hit > zone_start(num_tokens, self.zone, self.chunk) else -1
            ),  # (lookup guarantees b_zone <= p0 then)
        )
        self._reserved[user] = req_id
        self._reqs[req_id] = req
        self.counters["hits"] += 1
        self.counters["hit_tokens"] += hit
        return req.plan

    def _xrow_on(self):
        """``xrow`` and, when ``DSV41_APC_PAGED_XROW_FILE`` names a file that contains 0, a live off switch for A/B runs in one boot (a missing / unreadable file leaves the flag as set)"""
        if not self.xrow:
            return False
        f = os.environ.get("DSV41_APC_PAGED_XROW_FILE")
        if f:
            try:
                with open(f) as fh:
                    return fh.read().strip() != "0"
            except OSError:
                pass
        return True

    def _plan_xrow(self, req_id, chain, num_tokens, deep, best_row, fin_users):
        """cross-row hit: the deepest hit (``deep``) is on row ``sri`` that has no free user (or a shallower one is local). Reserve a user on another row, allocate fresh private pages there for the whole hit
        and pin the donor blocks; the model copies the data (pages, key slots, tip halos) and calls ``xrow_finish``. -> HitPlan or None (no receiving row / no pages).
        """
        dhit, sri, spath = deep
        dst = best_row if best_row >= 0 and best_row != sri else -1
        if dst < 0:
            cands = [(len(self._free_users(r, fin_users)), r) for r in range(self.rows) if r != sri]
            cands = [c for c in cands if c[0] > 0]
            if not cands:
                return None
            dst = max(cands)[1]
        free = self._free_users(dst, fin_users)
        if not free:
            return None
        try:
            pages = self._alloc_pages(dst, dhit // self.page)
        except OutOfPages:
            self.counters["xrow_nopages"] += 1
            return None
        user = min(free)
        req = _Req(req_id, "planned", dst, user, self.clock() + self.ttl)
        req.chain, req.prompt_len = chain, num_tokens
        req.priv.update(pages)
        srow = self._rows[sri]
        for blk in spath:
            blk.refs += 1
            req.held.append(blk)
            self._touch(srow, blk, halos=blk is spath[-1])
        tip = spath[-1]
        tip.halo_pins += 1
        req.halo_pins.append(tip)
        req.xsrc = list(spath)
        req.plan = HitPlan(
            hit_tokens=dhit,
            row=dst,
            user=user,
            block_ids=tuple(b.id for b in spath),
            page_ids=tuple(pages),
            key_slots=tuple(b.key_slot for b in spath),
            halo_a=tip.halo_a,
            halo_b=tip.halo_b if dhit > zone_start(num_tokens, self.zone, self.chunk) else -1,
            xrow_src=sri,
        )
        self._reserved[user] = req_id
        self._reqs[req_id] = req
        self.counters["xrow_plans"] += 1
        self.counters["xrow_tokens"] += dhit
        return req.plan

    @_locked
    def xrow_source(self, req_id):
        """the donor blocks of a cross-row plan: [(block id, page ids, key slot, halo A slot, halo B slot, b_zone)] in chain order, or None"""
        req = self._reqs.get(req_id)
        if req is None or req.xsrc is None:
            return None
        return [(b.id, tuple(b.pages), b.key_slot, b.halo_a, b.halo_b, b.b_zone) for b in req.xsrc]

    @_locked
    def xrow_finish(self, req_id):
        """after the model copied the data and published every receiving block (``begin_chunk(copy=...)`` + ``finish_chunk``): unpin the donor, hold the receiving blocks and rewrite the plan to the
        receiving row's own slots (a normal local hit). -> that HitPlan, or None when a receiving block is missing (the caller drops the request: recompute from 0).
        """
        req = self._reqs.get(req_id)
        if req is None or req.xsrc is None:
            return None
        for blk in req.xsrc:
            blk.refs -= 1
            if blk in req.held:
                req.held.remove(blk)
            if blk.state == "dead" and blk.refs == 0:
                self._rows[blk.row].free_pages.extend(reversed(blk.pages))
                blk.state = "gone"
        for blk in req.halo_pins:
            blk.halo_pins -= 1
        req.halo_pins = []
        req.xsrc = None
        old = req.plan
        n = old.hit_tokens // self.chunk
        row = self._rows[req.row]
        path = [row.blocks.get(d) for d in req.chain.digests[:n]]
        if not path or any(b is None or b.state != "live" for b in path) or path[-1].halo_a < 0:
            self.counters["xrow_failed"] += 1
            return None
        for blk in path:
            if blk not in req.held:
                blk.refs += 1
                req.held.append(blk)
        self._touch(row, path[-1])
        for blk in path:
            self._touch(row, blk, halos=blk is path[-1])
        tip = path[-1]
        tip.halo_pins += 1
        req.halo_pins.append(tip)
        req.plan = HitPlan(
            hit_tokens=old.hit_tokens,
            row=req.row,
            user=req.user,
            block_ids=tuple(b.id for b in path),
            page_ids=old.page_ids,
            key_slots=tuple(b.key_slot for b in path),
            halo_a=tip.halo_a,
            halo_b=tip.halo_b if old.halo_b >= 0 else -1,
        )
        self.counters["xrow_done"] += 1
        return req.plan

    @_locked
    def cancel(self, req_id):
        req = self._reqs.get(req_id)
        if req is not None and req.state == "planned":
            self._drop(req_id)

    @_locked
    def cancel_user(self, user):
        """drop the UNBOUND reservation that holds ``user`` (a model-level caller needs the user for another request); the reserving request is counted as lost"""
        rid = self._reserved.get(int(user))
        if rid is not None:
            self._drop(rid)
            self._mark_lost(rid)

    @_locked
    def bind(self, req_id, start_pos, user=None, prompt_len=None):
        self._expire()
        start_pos = int(start_pos)
        req = self._reqs.get(req_id)
        if req is not None and req.state == "bound":
            return None  # a continuation (the model's tracker owns it) or a duplicate call
        if req is not None:  # planned
            plan = req.plan
            if start_pos == plan.hit_tokens and (user is None or int(user) == plan.user):
                if self.tier is not None:
                    req.pin = self._pin_hint.pop(req_id, None)
                    if req.pin is not None and req.held:
                        self._pin_hit_path(
                            req.row, list(req.held), req.pin
                        )  # (the hit path; the blocks it commits are pinned as they publish)
                req.state = "bound"
                self._reserved.pop(plan.user, None)
                self._busy[plan.user] = req_id
                req.pages = list(plan.page_ids)
                req.deadline = float("inf")
                if prompt_len is not None:
                    req.prompt_len = int(prompt_len)
                self.counters["binds"] += 1
                if self.track_src:
                    local = plan.xrow_src < 0 and not plan.tier
                    plan.src_rid = (
                        self._src_of(req.tip) if local else None
                    )  # (before this binding's gen: a re-bind of the same id resumes from its previous binding's pages)
                    # (a local hit's page table starts with its path's pages)
                    req.cdep = len(plan.block_ids) if local else 0
                    self._new_gen(req)
                return plan
            self._drop(req_id)
            self._mark_lost(req_id)
            self.counters["lost"] += 1
            req = None
            if start_pos > 0:
                return None
        elif req_id in self._lost:
            self._lost.pop(req_id)
            self.counters["lost"] += 1
            if start_pos > 0:
                return None
        if start_pos != 0 or user is None:
            return None
        user = int(user)
        if user in self._reserved or user in self._busy or not 0 <= self._row_of(user) < self.rows:
            raise ValueError(f"user {user} is reserved, busy or outside the rows")
        if self.loss_log is not None and req_id not in self._planned:
            self.loss_log(
                f"APC loss: req={req_id} n={int(prompt_len or 0)} reason=no_lookup resident_hit=unknown used_hit=0 "
                f"home_row=-1 free_row={self._row_of(user)} recompute={int(prompt_len or 0)}"
            )
        req = _Req(req_id, "bound", self._row_of(user), user, float("inf"))
        req.plan = HitPlan(row=req.row, user=user)
        req.prompt_len = int(prompt_len or 0)
        if self.tier is not None:
            req.pin = self._pin_hint.pop(req_id, None)
        self._reqs[req_id] = req
        self._busy[user] = req_id
        self.counters["binds"] += 1
        self.counters["misses_bound"] += 1
        if self.track_src:
            self._new_gen(req)
        return req.plan

    def _new_gen(self, req):
        """(track_src, lock held) number a new binding of ``req.id``: blocks stamped by an older binding of the same id give no src"""
        self._gen += 1
        req.gen = self._gen
        self._rid_gen[req.id] = req.gen
        self._rid_gen.move_to_end(req.id)
        while len(self._rid_gen) > 65536:
            self._rid_gen.popitem(last=False)

    def _src_of(self, tip):
        """(track_src, lock held) the request id whose page table holds the pages of ``tip``'s chain [0, tip end), or None. A block is stamped
        (id, gen) at its publish only when every block below it is a page of that binding's page table (its resume path, then its own
        publishes with no dup in between: a dup's index pages are another computation's). The ancestors cannot change while the block
        lives (leaf-first eviction; a reset kills the block). The id must still name that binding (no re-bind since): the store's views
        are tagged by id."""
        s = None if tip is None else tip.src
        if s is None or tip.state != "live":
            return None
        rid, gen = s
        return rid if self._rid_gen.get(rid) == gen else None

    @_locked
    def restored(self, req_id):
        req = self._reqs.get(req_id)
        if req is not None:
            for blk in req.halo_pins:
                blk.halo_pins -= 1
            req.halo_pins = []

    # ---- pages ----------------------------------------------------------------------------------------------------------------------------------------
    @_locked
    def page_table(self, req_id, total_tokens):
        req = self._reqs.get(req_id)
        if req is None or req.state != "bound":
            raise KeyError(f"request {req_id!r} is not bound")
        n = -(-int(total_tokens) // self.page)
        if n > len(req.pages):
            new = self._alloc_pages(req.row, n - len(req.pages))
            req.pages.extend(new)
            req.priv.update(new)
        return list(req.pages)

    @_locked
    def rollback(self, req_id, total_tokens):
        req = self._reqs.get(req_id)
        if req is None:
            return
        n = -(-int(total_tokens) // self.page)
        while len(req.pages) > n and req.pages[-1] in req.priv:
            p = req.pages.pop()
            req.priv.discard(p)
            self._rows[req.row].free_pages.append(p)

    # ---- chunk commit ---------------------------------------------------------------------------------------------------------------------------------
    @_locked
    def begin_chunk(
        self,
        req_id,
        start,
        end,
        key_tokens,
        prompt_len,
        salt=b"",
        spans=None,
        copy=None,
        force_halo=False,
        halo=None,
        halo_b=None,
    ):
        """``copy`` (cross-row copy of a donor block, see ``_plan_xrow``): (want halo A, want halo B, b_zone of the donor's halo B); the halo policy is replaced by it, an existing block is left alone.
        ``halo`` (pone, tt/p_apc.py; None = the policy below): True / False replaces the halo policy (P's chunks end at multiples of 1024, so a halo record exists only at a chunk end or a tap:
        the caller decides; False publishes the block with its keys only). ``halo_b`` False (pone, until P runs layers 21-39): no halo B slot, whatever the zone says.
        ``key_tokens`` None (pone's cross-row copy, which runs at the bind with no tokens): the request's own chain (hashed by ``plan_hit``) gives the key; None when it is too short.
        """
        req = self._reqs.get(req_id)
        if req is None or req.state != "bound":
            raise KeyError(f"request {req_id!r} is not bound")
        start, end, c = int(start), int(end), self.chunk
        if end % c or start != end - c or end > int(prompt_len) or not self._boundary_ok(end, spans):
            return None
        i = end // c
        if len(req.pages) < i * self.ppc:
            raise ValueError(
                f"page table of {req_id!r} has {len(req.pages)} pages, the chunk ending at {end} needs {i * self.ppc}"
            )
        if key_tokens is not None:
            if req.chain is None or req.chain.salt != bytes(salt or b""):
                req.chain = Chain(c, salt)
            req.chain.extend(_as_i64(key_tokens), end)
        elif (
            req.chain is None or len(req.chain.digests) < i
        ):  # (pone cross-row copy: the request's own chain, hashed by plan_hit)
            return None
        key = req.chain.digests[i - 1]
        ri = req.row
        row = self._rows[ri]
        z_new = zone_start(prompt_len, self.zone, c)
        full = start >= z_new
        if halo_b is False and copy is None:
            full = False
        tip = end == int(prompt_len) // c * c
        thin = self.halo_thin
        if self.halo_budget > 0:
            thin = max(thin, -(-(int(prompt_len) // c) // self.halo_budget))
            if self.halo_spacing > 0 and int(prompt_len) >= self.halo_spacing_min:
                nb = int(prompt_len) // c
                thin = min(thin, max(self.halo_thin, -(-self.halo_spacing // c), -(-nb // self.halo_spacing_max)))
        want_halo = (
            tip or (i % thin == 0) or bool(force_halo)
        )  # (force_halo: a snapshot of a prompt whose carried state is about to be evicted)
        if copy is not None:
            want_halo = bool(copy[0])
        elif halo is not None:
            want_halo = bool(halo)
        blk = row.blocks.get(key)
        if blk is not None and copy is not None:
            self._touch(row, blk, halos=False)
            # the receiving row already holds this block (e.g. the shared system prompt published by another request) but possibly WITHOUT the halo the donor's tip carries: add it
            # (the halo-only path below), else ``xrow_finish`` finds the tip without a halo and the request recomputes from 0
            if not (want_halo and (blk.halo_a < 0 or (copy[1] and blk.halo_b < 0))):
                return None
        if blk is not None:  # dup: only halos can be added
            self._touch(row, blk, halos=want_halo)
            self.counters["dup_commits"] += 1
            if not want_halo:
                return None
            ha = hb = -1
            if blk.halo_a < 0:
                ha = self._alloc_halo_a(ri)
                if ha < 0:
                    return None
            if copy is None and full and blk.halo_b >= 0 and blk.b_zone > z_new and blk.halo_pins == 0:
                self._drop_halo_b(
                    ri, blk, "zone"
                )  # B written by a prompt whose zone started later is valid for fewer prompts: replace it
            if (full if copy is None else bool(copy[1])) and blk.halo_b < 0 and (blk.halo_a >= 0 or ha >= 0):
                hb = self._alloc_halo_b(ri)
            if ha < 0 and hb < 0:
                return None
            blk.refs += 1  # (protects the block until finish/abort)
            req.held.append(blk)
            cp = ChunkPlan(req_id, ri, i, -1, ha, hb, full, True, blk, zone=z_new if copy is None else int(copy[2]))
            cp.tip = tip
            req.cps.append(cp)
            return cp
        if key in row.pending:
            return None
        parent = row.blocks.get(req.chain.digests[i - 2]) if i > 1 else None
        if i > 1 and parent is None:
            parent = row.pending.get(req.chain.digests[i - 2])
            if parent is None:
                return None
        ks = self._alloc_key(ri)
        if ks < 0:
            return None
        if parent is not None and parent.state not in ("live", "pending"):  # (the key allocation evicted it)
            row.free_key.append(ks)
            return None
        ha = self._alloc_halo_a(ri) if want_halo else -1
        if copy is None:
            hb = self._alloc_halo_b(ri) if (full and ha >= 0) else -1
        else:
            hb = self._alloc_halo_b(ri) if (copy[1] and ha >= 0) else -1
        self._bid += 1
        blk = _Block(self._bid, ri, i, key, parent, list(req.pages[(i - 1) * self.ppc : i * self.ppc]), ks)
        blk.refs = 1  # the creator
        blk.halo_a, blk.halo_b = ha, hb
        row.pending[key] = blk
        blk.b_zone = z_new if copy is None else int(copy[2])
        cp = ChunkPlan(req_id, ri, i, ks, ha, hb, full, False, blk, zone=z_new if copy is None else int(copy[2]))
        cp.tip = tip
        blk.infl = (
            self._protect() and not tip
        )  # (the tip ends the prefill: nothing in flight any more once it is published)
        req.cps.append(cp)
        return cp

    def _abort_cp(self, req, cp):
        if cp._done:
            return
        cp._done = True
        row = self._rows[cp.row]
        blk = cp._blk
        if cp.dup:
            blk.refs -= 1
            if blk in req.held:
                req.held.remove(blk)
            if cp.halo_a >= 0:
                row.free_a.append(cp.halo_a)
            if cp.halo_b >= 0:
                row.free_b.append(cp.halo_b)
            return
        if row.pending.get(blk.key) is blk:
            del row.pending[blk.key]
        if blk.state == "pending":
            row.free_key.append(blk.key_slot)
            if blk.halo_a >= 0:
                row.free_a.append(blk.halo_a)
            if blk.halo_b >= 0:
                row.free_b.append(blk.halo_b)
            blk.halo_a = blk.halo_b = -1
            blk.state = "gone"

    @_locked
    def drop_halo(self, cp, a=True, b=True):
        """(pone) the caller could not write the halo record(s) a chunk plan reserved (P's carry is not kept there): give the slots back
        BEFORE ``finish_chunk``; the block then publishes with its keys only. ``a`` drops B too (B needs A)."""
        if cp._done:
            return
        row, blk = self._rows[cp.row], cp._blk
        for want, attr, free in ((a, "halo_a", row.free_a), (a or b, "halo_b", row.free_b)):
            slot = getattr(cp, attr)
            if not want or slot < 0:
                continue
            free.append(slot)
            setattr(cp, attr, -1)
            if not cp.dup and getattr(blk, attr) == slot:
                setattr(blk, attr, -1)

    @_locked
    def abort_chunk(self, cp):
        req = self._reqs.get(cp.req_id)
        if req is not None and cp in req.cps:
            req.cps.remove(cp)
            self._abort_cp(req, cp)

    @_locked
    def finish_chunk(self, cp):
        """publish the chunk. -> True when it is now visible to lookups (False: dropped: the same key was published first, the parent is gone, or the cache was reset)."""
        req = self._reqs.get(cp.req_id)
        if req is None or cp._done:
            return False
        req.cps.remove(cp)
        cp._done = True
        ri = cp.row
        row = self._rows[ri]
        blk = cp._blk
        if cp.dup:
            blk.refs -= 1
            req.held.remove(blk)
            if blk.state != "live":
                row.free_a.extend([cp.halo_a] if cp.halo_a >= 0 else [])
                row.free_b.extend([cp.halo_b] if cp.halo_b >= 0 else [])
                return False
            # (two requests may have planned a record for the same block while it had none: the first to finish attaches its slot, the other gives its slot back instead of overwriting,
            # which leaked the first one; a record a pending hit pinned is never replaced)
            if cp.halo_a >= 0:
                if blk.halo_a >= 0:
                    row.free_a.append(cp.halo_a)
                else:
                    blk.halo_a = cp.halo_a
                    row.a_lru[blk.id] = blk
            if cp.halo_b >= 0:
                if blk.halo_a < 0:  # (the block lost its A record meanwhile: B needs A)
                    row.free_b.append(cp.halo_b)
                elif blk.halo_b >= 0 and (blk.b_zone <= cp.zone or blk.halo_pins > 0):
                    row.free_b.append(cp.halo_b)  # (the attached record is at least as widely valid / is pinned)
                else:
                    if blk.halo_b >= 0:  # (replace a record written by a prompt whose zone started later)
                        row.b_lru.pop(blk.id, None)
                        row.free_b.append(blk.halo_b)
                    blk.halo_b = cp.halo_b
                    blk.b_zone = cp.zone
                    row.b_lru[blk.id] = blk
            self._touch(row, blk)
            if cp.tip:
                blk.tipb = True
            self.counters["upgrades"] += 1
            if self.tier is not None:
                self._tier_commit(ri, blk, req, cp)
            return True
        ok = (
            blk.state == "pending"
            and row.blocks.get(blk.key) is None
            and (blk.parent is None or blk.parent.state == "live")
        )
        if row.pending.get(blk.key) is blk:
            del row.pending[blk.key]
        if not ok:
            if blk.state == "pending":
                row.free_key.append(blk.key_slot)
                if blk.halo_a >= 0:
                    row.free_a.append(blk.halo_a)
                if blk.halo_b >= 0:
                    row.free_b.append(blk.halo_b)
                blk.halo_a = blk.halo_b = -1
                blk.state = "gone"
            return False
        blk.state = "live"
        row.blocks[blk.key] = blk
        row.lru[blk.id] = blk
        if blk.parent is not None:
            blk.parent.children += 1
        if blk.halo_a >= 0:
            row.a_lru[blk.id] = blk
        if blk.halo_b >= 0:
            row.b_lru[blk.id] = blk
        for p in blk.pages:
            req.priv.discard(p)
        req.held.append(blk)  # (its ref was taken at begin_chunk)
        if self.track_src and req.gen and req.cdep == cp.block_idx - 1:
            blk.src = (req.id, req.gen)  # (its pages are req's page table slice: begin_chunk took them from req.pages)
            req.cdep = cp.block_idx
        self.counters["commits"] += 1
        if cp.tip:
            blk.tipb = True
        if cp.tip:  # the prompt's prefill is over: its records are not "in flight" any more
            for b_ in req.held:
                b_.infl = False
        if self.tier is not None:
            self._tier_commit(ri, blk, req, cp)
        return True

    # ---- release / reset ------------------------------------------------------------------------------------------------------------------------------
    @_locked
    def release(self, req_id):
        self._drop(req_id)

    @_locked
    def release_user(self, user):
        rid = self._busy.get(int(user))
        if rid is not None:
            self._drop(rid)

    @_locked
    def reset(self, tiers=True):
        self.counters["resets"] += 1
        for rid in [r.id for r in self._reqs.values() if r.state == "planned"]:
            self._drop(rid)
            self._mark_lost(rid)
        for ri, row in enumerate(self._rows):
            gone = []
            for blk in list(row.lru.values()) + list(row.pending.values()):
                row.free_key.append(blk.key_slot)
                if blk.halo_a >= 0:
                    row.free_a.append(blk.halo_a)
                if blk.halo_b >= 0:
                    row.free_b.append(blk.halo_b)
                blk.halo_a = blk.halo_b = -1
                if blk.refs == 0 and blk.state == "live":
                    row.free_pages.extend(reversed(blk.pages))
                    blk.state = "gone"
                else:
                    blk.state = (
                        "dead" if blk.state == "live" else "gone"
                    )  # (pending: its pages are still the creator's private pages)
                gone.append(blk.id)
            row.blocks.clear()
            row.pending.clear()
            row.lru.clear()
            row.a_lru.clear()
            row.b_lru.clear()
            row.pins.clear()
            if gone:
                self._emit("block", ri, gone, "reset")
        if self.tier is not None:
            self.tier_gen += 1
            self._tier_q.clear()
            self._tier_hq.clear()
            if tiers:
                self.tier.wipe()
                self.counters["tier_wipes"] += 1

    # ---- introspection --------------------------------------------------------------------------------------------------------------------------------
    @_locked
    def peek(self, key_tokens, num_tokens, max_hit=None, salt=b""):
        """lookup without pins or user constraints -> (hit tokens, row) of the deepest hit (lowest row on a tie)"""
        num_tokens = int(num_tokens)
        top = max(min(num_tokens - self.margin, int(max_hit) if max_hit is not None else 1 << 60), 0)
        digests = Chain(self.chunk, salt).extend(_as_i64(key_tokens), top).digests
        best = (0, -1)
        for ri in range(self.rows):
            hit, _ = self._lookup_row(ri, digests, num_tokens, max_hit)
            if hit > best[0]:
                best = (hit, ri)
        return best

    @_locked
    def reserved_users(self, row):
        return sorted(u for u in self._reserved if self._row_of(u) == row)

    @_locked
    def reservation(self, req_id):
        """the HitPlan of an UNBOUND reservation of ``req_id`` (None: none / bound / lost)"""
        req = self._reqs.get(req_id)
        return req.plan if req is not None and req.state == "planned" else None

    @_locked
    def record_at(self, req_id, end):
        """the halo record of the block ending at ``end`` that request ``req_id`` holds (its own commit or its plan path): -> (halo_a, halo_b,
        b_zone) or None (no such block / not held). Read-only (pone's park / unpark: PoneApc.snapshot / park_plan)"""
        req = self._reqs.get(req_id)
        if req is None or int(end) % self.chunk:
            return None
        i = int(end) // self.chunk
        for blk in req.held:
            if blk.idx == i and blk.state == "live":
                return blk.halo_a, blk.halo_b, blk.b_zone
        return None

    @_locked
    def reserved_all(self):
        """set of the global users reserved for a hit (planned, not bound yet): a model that places other requests must not claim them"""
        return set(self._reserved)

    @_locked
    def free_users(self, row):
        return sorted(self._free_users(row))

    @_locked
    def stats(self):
        out = dict(self.counters)
        out["rows"] = [
            dict(
                pages_free=len(r.free_pages), key_free=len(r.free_key), halo_a_free=len(r.free_a), halo_b_free=len(r.free_b),
                blocks=len(r.blocks), pending=len(r.pending),
            )
            for r in self._rows
        ]  # fmt: skip
        out["requests"] = len(self._reqs)
        if self.tier is not None:
            out["tier_queue"] = len(self._tier_q)
        return out

    @_locked
    def check(self):
        """invariants (tests): every page / slot is in exactly one place, refcounts match the holders."""
        holders = {}
        for r in self._reqs.values():
            for b in r.held:
                holders[b.id] = holders.get(b.id, 0) + 1
        for ri, row in enumerate(self._rows):
            pages = list(row.free_pages)
            keys, a, b = list(row.free_key), list(row.free_a), list(row.free_b)
            seen_blocks = list(row.lru.values()) + list(row.pending.values())
            seen_ids = {x.id for x in seen_blocks}
            dead = {bl.id: bl for r in self._reqs.values() for bl in r.held if bl.row == ri and bl.state == "dead"}
            for blk in seen_blocks:
                if blk.state == "live":  # (a pending block's pages are still its creator's private pages)
                    pages += blk.pages
                keys.append(blk.key_slot)
                if blk.halo_a >= 0:
                    a.append(blk.halo_a)
                if blk.halo_b >= 0:
                    b.append(blk.halo_b)
                    assert blk.halo_a >= 0, "halo B without halo A"
            for blk in dead.values():
                pages += blk.pages
            for r in self._reqs.values():
                if r.row == ri:
                    pages += list(r.priv)
                for cp in r.cps:
                    if cp.row == ri and cp.dup:
                        if cp.halo_a >= 0:
                            a.append(cp.halo_a)
                        if cp.halo_b >= 0:
                            b.append(cp.halo_b)
            assert len(pages) == len(set(pages)), f"row {ri}: a page is double booked"
            assert len(pages) == row.n_pages, f"row {ri}: {len(pages)} pages accounted of {row.n_pages}"
            for name, ids, cap in (
                ("key", keys, self.caps["key"]),
                ("halo_a", a, self.caps["a"]),
                ("halo_b", b, self.caps["b"]),
            ):
                assert (
                    len(ids) == len(set(ids)) == cap
                ), f"row {ri}: {name} slots {len(ids)} unique {len(set(ids))} of {cap}"
            for blk in row.lru.values():
                assert blk.refs == holders.get(
                    blk.id, 0
                ), f"block {blk.id}: refs {blk.refs} vs holders {holders.get(blk.id, 0)}"
                kids = sum(1 for x in row.lru.values() if x.parent is blk)
                assert blk.children == kids, f"block {blk.id}: children {blk.children} vs {kids}"
            assert set(row.a_lru) <= seen_ids and set(row.b_lru) <= seen_ids
        if self.tier is not None:
            for (ri, d), blk in self._tier_q.items():
                assert (
                    blk.tpin == 1 and blk.state == "live" and blk.row == ri
                ), f"queued block {blk.id}: tpin {blk.tpin} {blk.state}"
            now = self.clock()
            for ri in range(self.rows):
                assert self._row_pins(ri, now) <= self.pin_cap_blocks, f"row {ri}: pins past the cap"
        return True


def _salt_of(salt):
    """the scheduler hands vLLM's ``cache_salt`` (str / None) or bytes"""
    return b"" if not salt else (salt if isinstance(salt, bytes) else str(salt).encode())


def _spans_of(mm):
    """[(offset, length)] of the image spans of ``mm`` ([(offset, length, identifier)]) for the hit lookup, None without images"""
    return [(int(e[0]), int(e[1])) for e in mm] if mm else None


class ApcPagedHook:
    """The object the model registers with the plugin (``vllm_tt_plugin.prefix_hooks.set_prefix_hook``): the scheduler asks it for the hit of a new request (scheduler thread)."""

    def __init__(self, index, key_tokens_fn=None):
        self.index, self.key_tokens_fn = index, key_tokens_fn

    def plan_hit(self, request_id, tokens, num_tokens, max_hit=None, mm=None, salt=b"", finished_ids=(), pin=None):
        """-> (hit_tokens, row). ``tokens``: the prompt token ids; ``mm``: opaque multimodal info for ``key_tokens_fn`` (``[(offset, length, identifier)]`` of the request's images (DSV41_APC_IMG_KEYS) or None).
        ``pin`` (tier): the request's pin hint, forwarded only when given (an int of tokens or (tokens, ttl_s))."""
        if request_id is not None and (os.environ.get("DSV41_PFINT_PREHASH_DROP", "0") == "1" or SRV.prehash_on()):
            # (the plan is made now: its queued prehash would only run later for nothing, and every shadow pass walks the queue)
            from models.demos.blackhole.deepseek_v41_flash.tt import admit_shadow as AS

            if AS.Q is not None:
                AS.Q.drop(("prehash", request_id, int(num_tokens)))
        kt = self._key_tokens_cached(request_id, tokens, num_tokens, mm, salt)
        if kt is None:
            return 0, -1
        plan = self.index.plan_hit(
            request_id,
            kt,
            num_tokens,
            max_hit=max_hit,
            salt=_salt_of(salt),
            spans=_spans_of(mm),
            finished_ids=finished_ids,
            **({} if pin is None else {"pin": pin}),
        )
        return plan.hit_tokens, plan.row

    def reset_tiers(self):
        """``reset_prefix_cache`` on the scheduler thread: wipe the tiers synchronously (see ``BlockIndex.reset_tiers``); 0 without a tier"""
        return self.index.reset_tiers()

    def tier_nonempty(self, salt=None):
        """plugin gate: False without a tier / while it is empty (the scheduler then does not ask the model beyond vLLM's own hit)"""
        return self.index.tier_nonempty(salt)

    def _key_tokens_cached(self, request_id, tokens, num_tokens, mm, salt):
        """key tokens of a request (``key_tokens_fn``), cached per (request id, length, images, salt). pfrate 11-30 (host gaps): the scheduler re-plans every waiting request on every
        prefill pass; ``np.asarray`` of vLLM's token list + the image-id scan cost ~2.5 ms per 100k tokens each time. Bounded LRU (DSV41_APC_KT_CACHE entries, 0 = off).
        """
        if self.key_tokens_fn is None:
            return tokens
        cap_n = int(os.environ.get("DSV41_APC_KT_CACHE", "64"))
        if request_id is None or cap_n <= 0:
            return self.key_tokens_fn(tokens, mm)
        cache = self.__dict__.setdefault("_kt_cache", OrderedDict())
        key = (request_id, int(num_tokens), repr(mm), _salt_of(salt))
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        kt = self.key_tokens_fn(tokens, mm)
        if kt is not None:
            kt = _as_i64(kt)
        cache[key] = kt
        while len(cache) > cap_n:
            cache.popitem(last=False)
        return kt

    def prepare(self, request_id, tokens, num_tokens, mm=None, salt=b"", queue=None):
        """DSV41_ADMIT_PREHASH (the plugin's prefix_hooks.prepare_model_hit, for a waiting request): the key tokens and hashed chain of
        this request's coming ``plan_hit`` are computed in a decode round's device wait (tt/admit_shadow.py) instead of inside the
        prefill admission. Only the two caches plan_hit already reads are filled; plan_hit's result does not change. -> True when queued.
        """
        if os.environ.get("DSV41_PH_L4", "0") == "1" and request_id is not None and mm is None:
            # (lane rf-phost L4: the waiting requests the scheduler handed over, oldest first: the candidates whose host rebuild tables a
            #  final's wait prepares, tt/ph_l4.py; a record only, nothing reads it otherwise)
            h = self.__dict__.setdefault("_ph_handed", OrderedDict())
            h[request_id] = (time.monotonic(), int(num_tokens), tokens, salt)
            while len(h) > 64:
                h.popitem(last=False)
        if queue is None:
            if os.environ.get("DSV41_ADMIT_PREHASH", "0") != "1":
                return False
            from models.demos.blackhole.deepseek_v41_flash.tt import admit_shadow as AS

            queue = AS.Q
        if queue is None or request_id is None or int(num_tokens) <= 0:
            return False
        key = ("prehash", request_id, int(num_tokens))

        def work():
            kt = self._key_tokens_cached(request_id, tokens, num_tokens, mm, salt)
            if kt is not None:
                self.index.prehash(request_id, kt, num_tokens, salt=_salt_of(salt))

        return queue.add(key, "prehash", work)

    def peek_home(self, request_id, tokens, num_tokens, max_hit=None, mm=None, salt=b"", finished_ids=(), touch=False):
        """-> (resident hit tokens, home row, free users per row); read-only (the plugin's bounded home-row hold). Images never hold. The resident depth is the DEVICE's; with a tier that
        would serve a deeper hit a 4th element carries that tier hit (tokens), the plugin then neither holds nor pre-binds the request for a home row.
        """
        if os.environ.get("DSV41_ADMIT_PEEK_CACHE", "0") == "1" and request_id is not None:
            # (the key tokens and chain from the request's caches: the same values the uncached path below computes every call)
            kt = self._key_tokens_cached(request_id, tokens, num_tokens, mm, salt)
            if kt is None:
                return 0, -1, []
            return self.index.peek_home(
                kt,
                num_tokens,
                max_hit=max_hit,
                salt=_salt_of(salt),
                finished_ids=finished_ids,
                touch=touch,
                req_id=request_id,
            )
        if self.key_tokens_fn is not None:
            kt = self.key_tokens_fn(tokens, mm)
            if kt is None:
                return 0, -1, []
        else:
            kt = tokens
        return self.index.peek_home(
            kt, num_tokens, max_hit=max_hit, salt=_salt_of(salt), finished_ids=finished_ids, touch=touch
        )

    def cancel(self, request_id):
        self.index.cancel(request_id)

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The paged prefix cache of the server (P3h; host side, no ttnn beyond ``PagedKV``'s own import, no vllm): one ``PrefixIndex`` per DP pair + ONE ``RecordArena`` + the loss ledger.

What a hit IS: the request's lane maps the cached page ids of the longest resident chain whose END has a tail record (GDN / PLE state), the record is restored into the lane's carries, and the prefill resumes at that
position (a multiple of 128, on the 4096 grid unless a tip record is on).  ``begin`` returns the position the model REALLY skips; ``confirm`` is the pure scheduler-side lookup and is only a prediction (the plugin's
confirm has no request id and no abort notice): ``begin`` serves ``min(start_pos, its own lookup)``, counts the difference as ``phantom`` and logs it loudly (a run must show 0).

Request life:   ``begin`` (lookup, map shared pages + fresh ones, pin the record) -> ``on_chunk`` after every chunk (snapshot into a reserved slot at the positions of ``record_positions``) -> ``commit``
(index the full pages below the highest record, bind the records to their nodes, move the stream's protection to the new tip, unpin) | ``abort`` (give every slot back, unpin).  Nothing is visible to other requests
before ``commit``; a failed prefill leaves the cache as it was.  The lane's pages are released by the caller (``PagedKV.release``) as before.

Loss ledger (one cause per non-resumed token, b7's identity ``n = hit + unseen + cap + evict + stride + rec`` + ``wrong_pair``): ``unseen`` = beyond the leading pages ever seen (unavoidable), ``cap`` = page
granularity and "never the last token", ``wrong_pair`` = resident on the other DP pair, ``evict`` = pages evicted since, ``stride`` = between the record grid points the design keeps, ``rec`` = the deepest record
was evicted (the next lower one is used).  Seen / ever-recorded keys live in bounded ghost sets (an aged-out key counts as unseen: stated, not hidden).
"""

from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, pages_needed
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_index import Node, PrefixIndex, page_keys
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.record_arena import LADDER, RecordArena, record_positions

log = logging.getLogger("vllm.qwen4.prefix")


@dataclass
class Hit:
    pair: int
    resume: int  # tokens the prefill skips (0 = miss)
    nodes: list  # index nodes of pages [0, resume / PAGE)
    rkey: tuple | None  # arena key of the record to restore (None when resume == 0)
    resident: int  # pages of the request's chain resident on this pair (before the record is chosen)


@dataclass
class Pin:
    """What an admission hold keeps resident for its request (ADM-2): the hit chain's pages (an extra reference) and its record (pinned)."""

    pair: int
    resume: int
    pages: list
    rkey: tuple | None
    live: bool = (
        True  # False once given back: ``unpin`` is idempotent (begin(pin=) and the hold's release may both do it)
    )


@dataclass
class Handle:
    req: str
    lane: int
    pair: int
    user: int
    n: int
    keys: list
    hit: Hit
    start: int  # = hit.resume: where the prefill resumes
    positions: list  # chunk ends that get a record
    ledger: dict
    cache_slot: int | None = None  # arena slot of the record to restore (pinned until commit / abort)
    pending: dict = field(default_factory=dict)  # chunk end -> arena slot reserved for it
    state: str = "open"


class PrefixCache:
    def __init__(
        self,
        kv,
        salt: bytes,
        arena_slots: int = 197,
        store=None,
        grid: int = 4096,
        ladder=LADDER,
        tip: bool = False,
        ghost_cap: int = 1 << 19,
        slab_guard: bool = False,
    ):
        """``kv`` = ``PagedKV`` built with ``pool_cls=SharedPairPool``; ``store`` = ``snapshot(binding, slot)`` / ``restore(binding, slot)`` of the carries (``prefill/records.py``), None = bookkeeping only.
        ``slab_guard`` (the lane-bound form only: ``QWEN4_PREFIX_CACHE_LANE_BOUND_IDX=1``, no paged index): the index keys are a per-lane SLAB that a cache hit does not carry, so a hit is valid only on a lane whose slab still
        holds the chain's keys: ``slab[lane]`` = the page keys of the blocks the lane's slab is known to hold (REQ_A8_LANE_SLAB_GENERATION.md A).  A hit is capped at the common prefix of the request's chain with that
        record (a capped hit is the ledger's ``slab``); ``begin`` of a miss empties the record, a hit truncates it to its resume, ``commit`` sets it to the request's chain, ``slab_invalidate`` empties it for a prefill the cache
        did not open (every prefill passes the adapter's one funnel).  Known limits of the stopgap: ``confirm`` / ``route_info`` are lane-blind (the scheduler may count a hit the lane cannot serve: ``phantom``, and ``fits``
        assumes the uncapped hit), and the admission gate's page promise assumes the pinned chain is served (the adapter refuses the combination at boot).  Off (the default) nothing here runs.
        """
        self.kv, self.salt, self.store, self.grid, self.ladder, self.tip = kv, bytes(salt), store, grid, ladder, tip
        self.arena = RecordArena(arena_slots, on_drop=self._record_dropped)
        self.idx = [PrefixIndex(pool, on_evict=self._node_evicted(p)) for p, pool in enumerate(kv.pools)]
        self.seen: OrderedDict = OrderedDict()  # page keys ever begun (bounded)
        self.recd: OrderedDict = OrderedDict()  # page keys that ever had a record (bounded)
        self.ghost_cap = int(ghost_cap)
        self.slab: dict[int, tuple] | None = {} if slab_guard else None
        self.S = dict(
            requests=0,
            prompt=0,
            hit=0,
            unseen=0,
            cap=0,
            evict=0,
            stride=0,
            rec=0,
            wrong_pair=0,
            phantom=0,
            phantom_requests=0,
            records_written=0,
            records_skipped=0,
            aborted=0,
        )
        if slab_guard:
            self.S["slab"] = 0

    # ------------------------------------------------------------------------------------------------------------------ owner callbacks
    def _node_evicted(self, pair: int):
        def cb(node: Node) -> None:
            if node.record is not None:
                self.arena.drop((pair, node.key))  # a record whose page is gone is gone (its slot is free again)

        return cb

    def _record_dropped(self, key) -> None:
        node = self.idx[key[0]].nodes.get(key[1])
        if node is not None:
            node.record = None

    # ------------------------------------------------------------------------------------------------------------------ lookup (pure)
    def _lookup(self, pair: int, keys, n: int, cap: int | None) -> Hit:
        """The deepest resident chain end with a record, at most ``min(n - 1, cap)`` tokens deep (never the last token, never past what the scheduler counted), floored to a page."""
        m = self.idx[pair].match(keys)
        j = min(len(m), (n - 1) // PAGE, (n if cap is None else int(cap)) // PAGE)
        while j > 0 and m[j - 1].record is None:
            j -= 1
        return Hit(pair, j * PAGE, m[:j], (pair, m[j - 1].key) if j else None, len(m))

    def _slab_cap(self, lane: int, hit: Hit, keys) -> Hit:
        """``hit`` capped at what ``lane``'s slab still holds (the common prefix of ``keys`` with ``slab[lane]``), walked back to a node with a record.  No-op when the guard is off."""
        if self.slab is None:
            return hit
        owner, d = self.slab.get(int(lane), ()), 0
        while d < min(len(owner), len(keys)) and owner[d] == keys[d]:
            d += 1
        j = min(hit.resume // PAGE, d)
        while j > 0 and hit.nodes[j - 1].record is None:
            j -= 1
        if j * PAGE == hit.resume:
            return hit
        return Hit(hit.pair, j * PAGE, hit.nodes[:j], (hit.pair, hit.nodes[j - 1].key) if j else None, hit.resident)

    def slab_invalidate(self, lane: int) -> None:
        """A prefill the cache did not open (an image row, a warmup, a bypass) is about to rewrite ``lane``'s slab: it holds no known chain any more."""
        if self.slab is not None:
            with self.kv._lock:
                self.slab[int(lane)] = ()

    def confirm(self, tokens, cap=None) -> int:
        """The scheduler-side prediction (``confirm_prefix_cache_hit``): the best resume over the pairs, at most ``cap`` (vLLM's own hit count) deep and floored to a record, i.e. what ``begin(start_pos=cap)`` would serve (A-1).
        Pure: no pin, no LRU touch, no counter."""
        keys, n = page_keys(tokens, self.salt), len(tokens)
        return max(self._lookup(p, keys, n, cap).resume for p in range(len(self.idx)))

    def route_info(self, tokens, cap, reserve_tokens: int, promised=None) -> list:
        """Per DP pair ``(resume, fits)`` for the router (``server/routing.py``): the resume ``begin`` would serve there (capped at ``cap``, the scheduler's ``start_pos``) and whether a reservation of ``reserve_tokens`` would
        succeed (free pages + evictable ones, the hit chain's own unreferenced pages not counted as evictable: ``reserve_shared`` references them first, minus ``promised[p]`` pages already promised to admission holds of the pair).  Pure: no pin, no LRU touch, no counter.  ``evictable`` is exact
        (``PrefixIndex.evictable_keys``: unreferenced with no referenced descendant), so a reservation that ``fits`` here binds unless another request takes the pages first (the gate's ``promised``).
        """
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import EXTRA

        keys, n = page_keys(tokens, self.salt), len(tokens)
        total, out = pages_needed(min(int(reserve_tokens) + EXTRA, self.kv.ctx)), []
        with self.kv._lock:
            for p, pool in enumerate(self.kv.pools):
                hit = self._lookup(p, keys, n, cap)
                with pool.lock:
                    free_keys = self.idx[p].evictable_keys()
                    unref = sum(
                        1 for nd in hit.nodes if nd.key in free_keys
                    )  # the chain's own pages leave the evictable set when this request maps them
                    avail = len(pool.free) + max(0, len(free_keys) - unref) - (0 if promised is None else promised[p])
                out.append((hit.resume, total - len(hit.nodes) <= avail))
        return out

    # ------------------------------------------------------------------------------------------------------------------ request life
    def pin(self, pair: int, tokens, cap=None) -> Pin:
        """ADM-2: keep ``pair``'s resident hit for ``tokens`` (at most ``cap`` deep) alive for an admitted request: its pages get a reference no lane owns (not evictable) and its record is pinned, until ``unpin``."""
        keys, n = page_keys(tokens, self.salt), len(tokens)
        with self.kv._lock:
            hit = self._lookup(pair, keys, n, cap)
            pages = [nd.page for nd in hit.nodes]
            self.kv.pools[pair].pin(pages)
            if hit.rkey is not None:
                self.arena.pin(hit.rkey)
        return Pin(pair, hit.resume, pages, hit.rkey)

    def unpin(self, pin: Pin) -> None:
        with self.kv._lock:
            if not pin.live:
                return
            pin.live = False
            self.kv.pools[pin.pair].unpin(pin.pages)
            if pin.rkey is not None:
                self.arena.unpin(pin.rkey)

    def begin(
        self, lane: int, tokens, start_pos: int, reserve_tokens: int, req: str = "?", pin: Pin | None = None
    ) -> Handle:
        """Open a prefill on ``lane``: serve ``min(start_pos, own lookup)``, map the cached pages + fresh pages for ``reserve_tokens`` (``PoolFull`` = nothing changed), pin the record.  The lane must be unmapped.
        ``pin`` (an admission hold's chain, B-3): the hold promised pages for a request that maps the pinned chain, so the request serves at least what it pinned whatever the scheduler's ``start_pos`` (vLLM stage A:
        always 0): the pinned pages and record cannot have been evicted, and the model skipping more than the scheduler counted costs nothing (no phantom).
        """
        pair, user = self.kv.where(lane)
        n, keys = len(tokens), page_keys(tokens, self.salt)
        with self.kv._lock:  # PagedKV's lock first, the pool's second: the order every PagedKV method takes
            hit = self._lookup(pair, keys, n, start_pos if pin is None else max(int(start_pos), pin.resume))
            led = self._ledger(pair, keys, n, hit)
            if (
                self.slab is not None
            ):  # lane-bound form: serve only what this lane's slab holds; the rest is the ledger's ``slab``
                capped = self._slab_cap(lane, hit, keys)
                led["slab"], led["hit"], hit = hit.resume - capped.resume, capped.resume, capped
            self.kv.reserve_shared(lane, [nd.page for nd in hit.nodes], reserve_tokens)
            if (
                self.slab is not None
            ):  # the prefill that follows rewrites the slab from the resume position up (blocks below it stay the chain's)
                self.slab[int(lane)] = tuple(keys[: hit.resume // PAGE])
            # the lane owns its references now: the hold's pin is given back (a refused reservation keeps it: the caller releases the hold)
            if pin is not None:
                self.unpin(pin)
            if hit.rkey is not None:
                self.arena.pin(hit.rkey)
            for k in keys:  # seen from now on (the ledger above looked at the state BEFORE this request)
                self.seen[k] = None
                self.seen.move_to_end(k)
            while len(self.seen) > self.ghost_cap:
                self.seen.popitem(last=False)
        phantom = max(0, int(start_pos) - hit.resume)
        if phantom:
            self.S["phantom"] += phantom
            self.S["phantom_requests"] += 1
            log.warning("APC phantom: req=%s confirmed=%d served=%d n=%d lane=%d", req, start_pos, hit.resume, n, lane)
        h = Handle(
            req,
            lane,
            pair,
            user,
            n,
            keys,
            hit,
            hit.resume,
            record_positions(n, hit.resume, self.grid, self.ladder, self.tip),
            led,
        )
        h.cache_slot = None if hit.rkey is None else self.arena.slot_of(hit.rkey)
        return h

    def restore(self, h: Handle, binding) -> None:
        """Copy the pinned record into the lane's carries (the driver calls it right after ``backend.begin``)."""
        if h.hit.rkey is not None and self.store is not None:
            self.store.restore(binding, h.cache_slot)

    def on_chunk(self, h: Handle, end_pos: int, binding) -> None:
        """After the chunk that ends at ``end_pos``: snapshot the carries into a reserved slot when it is a record position (a full arena of pinned records skips the record: not an error)."""
        if h.state != "open" or end_pos not in h.positions or end_pos in h.pending:
            return
        cur = {(h.pair, k) for k in h.keys}  # the lineage being written
        slot = self.arena.reserve(cur)
        if slot is None:
            self.S["records_skipped"] += 1
            return
        if self.store is not None:
            try:
                self.store.snapshot(binding, slot)
            except BaseException:
                self.arena.cancel(slot)
                raise
        h.pending[end_pos] = slot

    def commit(self, h: Handle) -> None:
        """The prefill succeeded: publish what it computed."""
        if h.state != "open":
            raise RuntimeError(f"request {h.req} is {h.state}")
        pair, pool, idx = h.pair, self.kv.pools[h.pair], self.idx[h.pair]
        with self.kv._lock, pool.lock:
            top = max([h.start] + list(h.pending)) // PAGE  # pages above the highest record can never be resumed from
            if top:
                idx.insert(h.keys, pool.table[h.user, : pool.mapped[h.user]].tolist(), 0, top)
            deepest = None
            for pos, slot in sorted(h.pending.items()):
                node = idx.nodes[h.keys[pos // PAGE - 1]]
                node.record = self.arena.bind(slot, (pair, node.key))
                deepest = (pair, node.key)
                self.recd[node.key] = None
                self.recd.move_to_end(node.key)
                self.S["records_written"] += node.record == slot  # a key that already had its record keeps it
            while len(self.recd) > self.ghost_cap:
                self.recd.popitem(last=False)
            h.pending.clear()
            if self.slab is not None:  # the lane's slab now holds this request's complete blocks
                self.slab[int(h.lane)] = tuple(h.keys)
            tip = (
                deepest if deepest is not None else h.hit.rkey
            )  # the stream's newest record; the one it resumed from is superseded by a deeper one
            if tip is not None:
                self.arena.protect(tip, replacing=h.hit.rkey if deepest is not None else None)
            if h.hit.rkey is not None:
                self.arena.unpin(h.hit.rkey)
            h.state = "committed"
        self._account(h)

    def abort(self, h: Handle) -> None:
        """The prefill failed / was cancelled: slots back, pin released.  (The lane's pages: ``PagedKV.release``.)"""
        if h.state != "open":
            return
        with self.kv._lock, self.kv.pools[h.pair].lock:
            for slot in h.pending.values():
                self.arena.cancel(slot)
            h.pending.clear()
            if h.hit.rkey is not None:
                self.arena.unpin(h.hit.rkey)
            h.state = "aborted"
        self.S["aborted"] += 1

    # ------------------------------------------------------------------------------------------------------------------ loss ledger
    def _ledger(self, pair: int, keys, n: int, hit: Hit) -> dict:
        c = 0
        while c < len(keys) and keys[c] in self.seen:
            c += 1
        c = max(c, hit.resident)  # resident pages were seen, whatever the (bounded) ghost set has forgotten
        t1 = min(
            c * PAGE, ((n - 1) // PAGE) * PAGE
        )  # what the page grain and "never the last token" leave of the seen prefix
        t2 = min(hit.resident * PAGE, t1)  # of which resident on this pair
        other = max((len(self.idx[p].match(keys)) for p in range(len(self.idx)) if p != pair), default=0)
        wrong = max(0, min(other * PAGE, t1) - t2)
        j = t2 // PAGE
        while j > 0 and keys[j - 1] not in self.recd:
            j -= 1
        ginf = max(
            j * PAGE, hit.resume
        )  # the deepest record the design ever wrote below the resident run (never below what was used: a key aged out of the ghost set must not break the identity)
        return dict(
            n=n,
            hit=hit.resume,
            unseen=n - c * PAGE,
            cap=c * PAGE - t1,
            evict=t1 - t2 - wrong,
            wrong_pair=wrong,
            stride=t2 - ginf,
            rec=ginf - hit.resume,
            resident_hit=t2,
        )

    def _account(self, h: Handle) -> None:
        led, S = h.ledger, self.S
        kinds = ("hit", "unseen", "cap", "evict", "wrong_pair", "stride", "rec") + (("slab",) if "slab" in led else ())
        parts = [led[k] for k in kinds]
        assert sum(parts) == led["n"] and min(parts) >= 0, led
        S["requests"] += 1
        S["prompt"] += led["n"]
        for k in kinds:
            S[k] += led[k]
        # PROBE (D-627): ONE machine-readable line per request: where the prompt's tokens went (hit / unseen / cap / evict / wrong_pair / stride / rec / slab),
        # plus a cumulative line every 16 requests; tools/apc_probe_report.py aggregates them (hit rate, loss by reason, per request).
        log.info(
            "APC req %s",
            json.dumps(
                dict(
                    t=round(time.time(), 3),
                    req=h.req,
                    pair=h.pair,
                    lane=h.lane,
                    resume=h.start,
                    state=h.state,
                    resident_hit=led["resident_hit"],
                    **{k: led[k] for k in ("n",) + kinds},
                ),
                separators=(",", ":"),
            ),
        )
        if S["requests"] % 16 == 0:
            log.info("APC totals %s", json.dumps(dict(S), separators=(",", ":")))
        for why, key in (
            ("evicted", "evict"),
            ("wrong_pair", "wrong_pair"),
            ("tail_record", "rec"),
            ("stride", "stride"),
            ("page_cap", "cap"),
            ("lane_slab", "slab"),
        ):
            if key not in led:
                continue
            if led[key]:
                log.info(
                    "APC loss: req=%s n=%d reason=%s resident_hit=%d used_hit=%d recompute=%d",
                    h.req,
                    led["n"],
                    why,
                    led["resident_hit"],
                    led["hit"],
                    led[key],
                )

    # ------------------------------------------------------------------------------------------------------------------ audit
    def check(self) -> None:
        """Index, pool and arena books from scratch + their links (tests / debug); raises AssertionError."""
        for idx in self.idx:
            idx.check()
        self.arena.check()
        bound = {}
        for p, idx in enumerate(self.idx):
            for node in idx.nodes.values():
                if node.record is not None:
                    bound[(p, node.key)] = node.record
        assert bound == dict(self.arena.bound), "node records != arena records"

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Reference-counted page pool of one DP pair for the paged prefix cache (P3h; pure Python + numpy, no ttnn / vllm).

``PairPool`` (P1) hands a page to exactly one lane and takes it back at ``release``.  The prefix cache needs a page to outlive the request that wrote it and to be mapped by several lanes at once, so a page is now free
iff NO lane maps it AND the prefix index does not hold it:

    lane_refs[p]   lanes whose table maps p (a hit maps the cached ids into the new lane's table, nothing is copied)
    held[p]        the prefix index holds p (it is a node of the chain index; an unreferenced held page is EVICTABLE, leaf first)

Everything of ``PairPool`` that is not about ownership is inherited unchanged (``table``, ``mapped``, ``rows``, ``block_map``, ``lock``, ``dirty``, the reserved pages), so a ``PagedKV`` built with this class and no sharing
behaves like the P1 pool bit for bit (a differential test pins it).  ``reclaim(k)`` is the index's eviction: called under the pool lock when a reservation is short of free pages and ``evictable()`` covers the shortfall (a refused reservation evicts nothing); it must free pages through ``drop``.
``on_ref`` / ``on_unref`` tell the index when a held page goes 0 -> 1 / 1 -> 0 lane references (evictable set bookkeeping).

Conservation law (``check``): every data page is in the free list XOR referenced XOR held-or-both; ``lane_refs`` equals the number of lanes mapping the page.
"""

from __future__ import annotations

import os

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import SCRATCH, PairPool, PoolFull, pages_needed

ENV = "QWEN4_PREFIX_CACHE"  # 1: serve with the paged prefix cache (P3h; needs QWEN4_PAGED_KV=1); default 0 = the P1 pool and the position-0 prefill, bit for bit as before


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


class SharedPairPool(PairPool):
    def __init__(self, n_pages: int, lanes: int, max_pages: int, reserved: int = 1):
        super().__init__(n_pages, lanes, max_pages, reserved)
        self.lane_refs = np.zeros(self.n_pages, dtype=np.int32)
        self.pins = np.zeros(
            self.n_pages, dtype=np.int32
        )  # the part of lane_refs that no lane owns: an admission hold keeps its hit chain resident until the request binds its lane (ADM-2)
        self.held = np.zeros(self.n_pages, dtype=bool)
        self.reclaim = None  # callable(k) -> pages freed: the index's leaf-first LRU eviction
        self.evictable = (
            lambda: 0
        )  # callable() -> held pages that no lane maps (the index's count): a reservation that cannot be met even with all of them evicts nothing
        self.on_ref = None  # callable(page): a HELD page went 0 -> 1 lane references
        self.on_unref = None  # callable(page): a HELD page went 1 -> 0 lane references

    @classmethod
    def from_table(cls, table, n_pages: int, reserved: int = 1) -> "SharedPairPool":
        p = super().from_table(table, n_pages, reserved)
        np.add.at(p.lane_refs, p.table.reshape(-1), 1)
        p.lane_refs[: p.reserved] = 0
        return p

    # ------------------------------------------------------------------------------------------------------------------ lane side
    def _ref(self, pages) -> None:
        for p in pages:
            if self.lane_refs[p] == 0 and self.held[p] and self.on_ref is not None:
                self.on_ref(p)
            self.lane_refs[p] += 1

    def _unref(self, pages) -> None:
        """Drop one lane reference of each page (in the given order); an unreferenced unheld page goes back to the free list."""
        for p in pages:
            if self.lane_refs[p] <= 0:
                raise RuntimeError(f"page {p} has no lane reference to drop")
            self.lane_refs[p] -= 1
            if self.lane_refs[p] == 0:
                if self.held[p]:
                    if self.on_unref is not None:
                        self.on_unref(p)
                else:
                    self.free.append(p)

    def _make_room(self, add: int) -> None:
        short = add - len(self.free)
        if 0 < short <= self.evictable() and self.reclaim is not None:
            self.reclaim(short)
        if add > len(self.free):
            raise PoolFull(f"{add} more pages needed, {len(self.free)} free")

    def reserve(self, lane: int, n_tokens: int) -> list[int]:
        """``PairPool.reserve`` + lane references + eviction of unreferenced cached pages when the free list is short (all or nothing)."""
        need = pages_needed(n_tokens)
        if need > self.max_pages:
            raise PoolFull(f"{n_tokens} tokens need {need} pages, a lane holds at most {self.max_pages}")
        with self.lock:
            add = need - self.mapped[lane]
            if add <= 0:
                return []
            self._make_room(add)
            new = [self.free.pop() for _ in range(add)]
            self.table[lane, self.mapped[lane] : need] = new
            self._ref(new)
            self.mapped[lane], self.dirty = need, True
            return new

    def reserve_shared(self, lane: int, shared, n_tokens: int) -> list[int]:
        """Map logical pages [0, len(shared)) of an UNMAPPED lane to the cached pages ``shared`` (lane reference each, no copy) and allocate the rest of the ``pages_needed(n_tokens)`` fresh.  All or nothing: on PoolFull
        nothing is mapped and nothing evicted that a lane needs.  The shared pages are referenced BEFORE the eviction runs, so the hit chain cannot be evicted to make room for its own request.  Returns the new pages.
        """
        shared = [int(p) for p in shared]
        need = pages_needed(n_tokens)
        if need > self.max_pages:
            raise PoolFull(f"{n_tokens} tokens need {need} pages, a lane holds at most {self.max_pages}")
        if len(shared) > need or len(set(shared)) != len(shared):
            raise ValueError(f"{len(shared)} shared pages (distinct: {len(set(shared))}) for a request of {need} pages")
        with self.lock:
            if self.mapped[lane]:
                raise ValueError(f"lane {lane} already maps {self.mapped[lane]} pages: shared pages go in at the start")
            bad = [p for p in shared if not self.reserved <= p < self.n_pages or not self.held[p]]
            if bad:
                raise ValueError(f"pages {bad[:4]} are not cached data pages")
            self._ref(shared)
            try:
                self._make_room(need - len(shared))
            except PoolFull:
                self._unref(shared)
                raise
            new = [self.free.pop() for _ in range(need - len(shared))]
            self.table[lane, :need] = shared + new
            self._ref(new)
            self.mapped[lane], self.dirty = need, True
            return new

    def release(self, lane: int) -> list[int]:
        """Back to the pool: lane references dropped; a page is freed only when no other lane maps it and the index does not hold it.  Returns the lane's page list (as ``PairPool``)."""
        with self.lock:
            got = self.table[lane, : self.mapped[lane]].tolist()
            self._unref(reversed(got))
            self.table[lane], self.mapped[lane], self.dirty = SCRATCH, 0, self.dirty or bool(got)
            return got

    def pin(self, pages) -> None:
        """ADM-2: an admitted request's hit chain stays resident (a reference no lane owns, so it is not evictable) until it binds its lane and takes its own references.  Cached data pages only."""
        pages = [int(p) for p in pages]
        with self.lock:
            bad = [p for p in pages if not self.reserved <= p < self.n_pages or not self.held[p]]
            if bad or len(set(pages)) != len(pages):
                raise ValueError(f"pages {bad[:4] or pages[:4]} are not distinct cached data pages")
            self._ref(pages)
            self.pins[pages] += 1

    def unpin(self, pages) -> None:
        """Give back the references of ``pin`` (a page that nobody maps and the index still holds becomes evictable again)."""
        pages = [int(p) for p in pages]
        with self.lock:
            if any(self.pins[p] <= 0 for p in pages):
                raise RuntimeError("unpin of a page that is not pinned")
            self.pins[pages] -= 1
            self._unref(pages)

    # ------------------------------------------------------------------------------------------------------------------ index side
    def hold(self, page: int) -> None:
        """The index takes the page: a lane must own it (it holds the bytes the index will serve)."""
        page = int(page)
        with self.lock:
            if not self.reserved <= page < self.n_pages:
                raise ValueError(f"page {page} is not a data page")
            if self.held[page]:
                raise ValueError(f"page {page} is already held")
            if self.lane_refs[page] <= 0:
                raise ValueError(f"page {page} is mapped by no lane: nothing to cache")
            self.held[page] = True

    def drop(self, page: int) -> bool:
        """The index lets go; True if the page went back to the free list (no lane maps it)."""
        page = int(page)
        with self.lock:
            if not self.held[page]:
                raise ValueError(f"page {page} is not held")
            self.held[page] = False
            if self.lane_refs[page] == 0:
                self.free.append(page)
                return True
            return False

    # ------------------------------------------------------------------------------------------------------------------ audit
    def check(self) -> None:
        """The conservation law and the reference counts, from scratch (tests / debug); raises AssertionError."""
        with self.lock:
            refs = np.zeros(self.n_pages, dtype=np.int64)
            for lane in range(self.lanes):
                for p in self.table[lane, : self.mapped[lane]]:
                    refs[int(p)] += 1
            assert (
                refs[self.reserved :] + self.pins[self.reserved :] == self.lane_refs[self.reserved :]
            ).all(), "lane_refs != the tables + the pins"
            assert len(set(self.free)) == len(self.free), "a page is in the free list twice"
            free = np.zeros(self.n_pages, dtype=bool)
            free[self.free] = True
            used = (self.lane_refs > 0) | self.held
            assert not (free & used).any(), "a referenced / held page is in the free list"
            assert not free[: self.reserved].any() and not used[: self.reserved].any(), "a reserved page was handed out"
            assert (
                free[self.reserved :].sum() + used[self.reserved :].sum() == self.n_pages - self.reserved
            ), "a page is lost"

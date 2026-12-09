# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Slot bookkeeping of the GDN / PLE tail-record arena (P3h; pure Python, no ttnn / vllm): which record lives in which of the ``slots`` device slots, who may be evicted next, which records are in use.

A record is the state a resumed prefill needs at a chunk end (GDN fp32 state + conv history of all linear layers + the PLE window; no ring record, PREFIX_CACHE_PLAN decision 3).  It hangs on the index node of the page that
ends at its position; the arena is ONE pool for both DP pairs (records are replicated on all 4 chips), so keys are ``(pair, chain_key)``.  The arena knows nothing about bytes: ``DeviceRecordStore`` / ``HostRecordStore`` (``prefill/records.py``)
copy a lane's carries to / from a slot; this class only says WHICH slot.

Slot life:  free -> ``reserve`` (pending: a running prefill is about to snapshot into it; never a victim) -> ``bind(slot, key)`` at the prefill's commit (resident; LRU order) or ``cancel`` (abort) ; resident -> ``drop`` (the node was
evicted, or the arena needed the slot).  Victim order = ``tip-first`` of b7's sim (``agentx_pagesim_v1.rec_victim``, policy tip): a record that is not pinned and not protected and not of the current lineage, oldest first; then any
unpinned unprotected one; then any unpinned one.  ``protect`` = the newest record of a lineage (a stream's tip: the one its next request resumes from); ``pin`` = a record an admitted request restores from, until its prefill ends.
``record_positions`` = which chunk ends of a prefill get a record: the 4096 grid points above the resume point (thinned for long prompts by the ladder, the deepest always kept) + the optional tip at the last full page.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Callable, Iterable, Sequence

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE

LADDER = (
    (65536, 4),
    (262144, 16),
)  # [(prompt tokens above which, keep every k-th grid point)]: PREFIX_CACHE_PLAN length-adaptive ladder, b7's --ladder


def record_positions(
    n: int, start: int = 0, grid: int = 4096, ladder: Sequence = LADDER, tip: bool = False
) -> list[int]:
    """Chunk-end positions (ascending, all in (start, n]) after which a prefill of ``n`` tokens resumed at ``start`` snapshots a record: the grid points m * grid with m > start // grid and m * grid <= the last full page,
    keeping every ``k``-th one (k from the ladder by prompt length) and always the deepest, + the tip ``P * PAGE`` when it is off the grid.
    """
    P = n // PAGE
    m0, m1 = start // grid + 1, (P * PAGE) // grid
    kk = 1
    for th, k in sorted(ladder):
        if n > th:
            kk = k
    out = [m * grid for m in range(m0, m1 + 1) if m % kk == 0 or m == m1]
    if tip and P > 0 and (P * PAGE) % grid and P * PAGE > start:
        out.append(P * PAGE)
    return out


class RecordArena:
    def __init__(self, slots: int, on_drop: Callable | None = None):
        """``on_drop(key)`` is called when a resident record leaves (the owner clears the node's record)."""
        self.slots, self.on_drop = int(slots), on_drop
        self.free = list(range(self.slots - 1, -1, -1))  # pop() gives slot 0 first
        self.bound: OrderedDict = OrderedDict()  # key -> slot, least recently used first
        self.pending: set[int] = set()  # reserved by a running prefill, not bound yet
        self.pins: Counter = Counter()  # key -> requests restoring from it
        self.prot: set = set()  # keys that are the newest record of a lineage
        self.evicted = self.skipped = 0

    def __len__(self) -> int:
        return len(self.bound)

    def slot_of(self, key) -> int | None:
        return self.bound.get(key)

    # ------------------------------------------------------------------------------------------------------------------ write path
    def reserve(self, cur: Iterable = ()) -> int | None:
        """A slot for a record the running prefill is about to snapshot: a free one, else the victim.  None = every resident record is pinned (the record is skipped, never an error).  ``cur`` = the keys of the
        lineage being written (its older records are evicted last among the unprotected ones)."""
        if not self.free:
            v = self._victim(set(cur))
            if v is None:
                self.skipped += 1
                return None
            self.drop(v)
            self.evicted += 1
        slot = self.free.pop()
        self.pending.add(slot)
        return slot

    def bind(self, slot: int, key) -> int:
        """The prefill committed: the pending slot holds the record of ``key``.  A key that already has a record keeps it (one copy, refreshed); the new slot goes back.  Returns the slot that serves ``key``."""
        self.pending.remove(slot)
        if key in self.bound:
            self.free.append(slot)
            self.bound.move_to_end(key)
            return self.bound[key]
        self.bound[key] = slot
        return slot

    def cancel(self, slot: int) -> None:
        self.pending.remove(slot)
        self.free.append(slot)

    def drop(self, key) -> None:
        """The record leaves (its node was evicted, or the arena took the slot).  A pinned record cannot leave: its request still restores from it."""
        if self.pins.get(key):
            raise RuntimeError(f"record {key!r} is pinned")
        self.free.append(self.bound.pop(key))
        self.prot.discard(key)
        if self.on_drop is not None:
            self.on_drop(key)

    # ------------------------------------------------------------------------------------------------------------------ use
    def touch(self, key) -> None:
        if key in self.bound:
            self.bound.move_to_end(key)

    def pin(self, key) -> None:
        if key not in self.bound:
            raise KeyError(key)
        self.pins[key] += 1
        self.bound.move_to_end(key)

    def unpin(self, key) -> None:
        if self.pins[key] <= 0:
            raise RuntimeError(f"record {key!r} is not pinned")
        self.pins[key] -= 1
        if not self.pins[key]:
            del self.pins[key]

    def protect(self, key, replacing=None) -> None:
        """``key`` is now the newest record of its lineage; the record it superseded (the one the request resumed from) loses its protection."""
        if key not in self.bound:
            raise KeyError(key)
        self.prot.discard(replacing)
        self.prot.add(key)

    # ------------------------------------------------------------------------------------------------------------------ eviction order
    def _victim(self, cur: set):
        for pred in (
            lambda k: k not in cur and k not in self.prot,
            lambda k: k not in self.prot,
            lambda k: True,
        ):
            for k in self.bound:
                if k not in self.pins and pred(k):
                    return k
        return None

    # ------------------------------------------------------------------------------------------------------------------ audit
    def check(self) -> None:
        resident = list(self.bound.values())
        assert len(set(resident)) == len(resident), "two records share a slot"
        every = resident + list(self.pending) + self.free
        assert sorted(every) == list(range(self.slots)), "a slot is lost or twice in use"
        assert set(self.pins) <= set(self.bound) and self.prot <= set(
            self.bound
        ), "a pin / protection outlived its record"

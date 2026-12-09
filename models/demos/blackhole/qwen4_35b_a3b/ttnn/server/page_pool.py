# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Paged KV pool bookkeeping (pure Python + numpy, no ttnn / vllm): one pool and one free list per DP pair, a page table per lane, page 0 of every pair = the scratch / park page.

P1 of LONG_CONTEXT_PLAN.md 4.3.  A page = 128 tokens = 32 compressed blocks = one index tile = ``ALIGN`` = ``DECODE_WINDOW``; KV page id == index page id, so the physical KV row of logical position
``pos`` of a lane is ``table[lane][pos // 128] * 128 + pos % 128`` and the physical compressed block of logical block ``b`` is ``table[lane][b >> 5] * 32 + (b & 31)``.  Page ids are pair-local (both chips
of a pair hold the same pool).  An unmapped logical page (idle / parked lane, the padded tail of a prefill chunk, a position past the table) maps to page 0: whatever an idle lane's dummy round (PARK_POS) or a
padded row writes lands in the scratch page, never in a page that a request (or, later, the prefix cache) owns.  No padded-end term: a request needs ``pages_needed(n_prompt + max_new)`` pages.
The adapter turns ``PoolFull`` into its 4xx.  The device block maps (one per device) are rewritten when ``PagedKV.version`` moved past what each table saw (any number of consumers); ``take_dirty`` is a CONSUME-ONCE flag, so a second reader would lose the change: the model wiring does not use it.
"""

from __future__ import annotations

import threading

import numpy as np

PAGE = 128
BLOCKS = PAGE // 4  # compressed blocks (ratio 4) per page
SCRATCH = 0  # park page: every idle / parked lane and padded row writes here (rows are never read as KV)
ZERO = 1  # the all-zero dead-lane key row lives here; nothing ever writes it (the scratch page is written by parked lanes, so it cannot hold it)


def draft_page(lane: int) -> int:
    """MTP draft scratch page of a pair-local lane (``kv_rows.PagedRows``): the draft passes' own KV entries, distinct per lane so two lanes never share a scratch row."""
    return 2 + lane


def reserved_pages(lanes: int) -> int:
    """Pages [0, 2 + lanes) of a paged-decode pair: scratch, zero, one draft page per lane; data pages start after them."""
    return 2 + lanes


class PoolFull(ValueError):
    """The pair has fewer free pages than the request needs (nothing was allocated)."""


def pages_needed(n_tokens: int) -> int:
    return -(-int(n_tokens) // PAGE)


class PairPool:
    def __init__(self, n_pages: int, lanes: int, max_pages: int, reserved: int = 1):
        """``reserved`` = pages [0, reserved) are never handed out: 1 = the scratch page only (the bookkeeping gates), ``reserved_pages(lanes)`` = what ``kv_rows.PagedRows`` needs."""
        if reserved < 1 or n_pages < reserved + 1:
            raise ValueError(f"a pool needs the {reserved} reserved pages and at least one data page, got {n_pages}")
        self.n_pages, self.lanes, self.max_pages, self.reserved = (
            int(n_pages),
            int(lanes),
            int(max_pages),
            int(reserved),
        )
        self.free = list(range(self.n_pages - 1, self.reserved - 1, -1))  # pop() gives the first data page first
        self.table = np.full((self.lanes, self.max_pages), SCRATCH, dtype=np.int32)
        self.mapped = [0] * self.lanes  # logical pages [0, mapped) of the lane hold real pages
        self.dirty = True
        self.lock = threading.RLock()  # host feeds are built on a worker thread while the adapter reserves / releases

    @classmethod
    def from_table(cls, table, n_pages: int, reserved: int = 1) -> "PairPool":
        """A pool with an explicit table (identity = the static slab, or a permutation of it), for the bit-equality gates; no allocator state beyond the table.  ``reserved_pages(lanes)`` for ``kv_rows.PagedRows``."""
        table = np.asarray(table, dtype=np.int32)
        p = cls(n_pages, *table.shape, reserved=reserved)
        p.table, p.mapped, p.free = table.copy(), [table.shape[1]] * table.shape[0], []
        return p

    @property
    def free_pages(self) -> int:
        return len(self.free)

    def reserve(self, lane: int, n_tokens: int) -> list[int]:
        """Map logical pages [0, pages_needed(n_tokens)) of the lane (idempotent grow); all or nothing.  Returns the newly allocated page ids."""
        need = pages_needed(n_tokens)
        if need > self.max_pages:
            raise PoolFull(f"{n_tokens} tokens need {need} pages, a lane holds at most {self.max_pages}")
        with self.lock:
            add = need - self.mapped[lane]
            if add <= 0:
                return []
            if add > len(self.free):
                raise PoolFull(f"{n_tokens} tokens need {add} more pages, {len(self.free)} free")
            new = [self.free.pop() for _ in range(add)]
            self.table[lane, self.mapped[lane] : need] = new
            self.mapped[lane], self.dirty = need, True
            return new

    def release(self, lane: int) -> list[int]:
        """Back to the free list; the lane's row points at the scratch page again (park)."""
        with self.lock:
            got = self.table[lane, : self.mapped[lane]].tolist()
            self.free.extend(reversed(got))
            self.table[lane], self.mapped[lane], self.dirty = SCRATCH, 0, self.dirty or bool(got)
            return got

    def rows(self, lane: int, pos):
        """Physical KV row(s) of logical position(s) ``pos``; a position past the table maps into the scratch page."""
        pos = np.asarray(pos, dtype=np.int64)
        pg = pos // PAGE
        phys = self.table[lane][np.minimum(pg, self.max_pages - 1)].astype(np.int64) * PAGE + pos % PAGE
        return np.where(pg < self.max_pages, phys, SCRATCH * PAGE + pos % PAGE)

    def block_map(self, lane: int, width: int | None = None) -> np.ndarray:
        """int32 [max_pages * 32] (padded with scratch-page blocks to ``width``): physical compressed block of every logical block = the row of the persistent table that the per-layer ``ttnn.gather``
        turns top-k logical ids into physical ids with (ids of the never-written window tile past the table, masked by ``keep_bits``, read the scratch page).
        """
        bm = (
            (self.table[lane][:, None].astype(np.int64) * BLOCKS + np.arange(BLOCKS)[None, :])
            .reshape(-1)
            .astype(np.int32)
        )
        if width is not None:
            if width < len(bm):
                raise ValueError(f"block map width {width} < {len(bm)} logical blocks")
            bm = np.concatenate([bm, np.arange(width - len(bm), dtype=np.int32) % BLOCKS + SCRATCH * BLOCKS])
        return bm

    def page_row(self, lane: int, pages: int) -> np.ndarray:
        """int32 [pages]: the lane's page table row padded with the scratch page: what the P5 fold (``QSA_PT`` in the selection kernels) reads, row = ``table[lane]`` (a logical page past ``max_pages`` = the scratch page, as in ``block_map``)."""
        if pages < self.max_pages:
            raise ValueError(f"page row width {pages} < {self.max_pages} logical pages")
        return np.concatenate([self.table[lane], np.full(pages - self.max_pages, SCRATCH, dtype=np.int32)])

    def take_dirty(self) -> bool:
        d, self.dirty = self.dirty, False
        return d


def fold_pages(width: int) -> int:
    """Entries of the fold's device page table row for an index row of ``width`` blocks: one page per 32 blocks, padded to a multiple of 16 (the kernel reads 64 B groups of 16 entries): 16000 tier 4064 -> 128, 1M tier 262,208 -> 8,208."""
    return -(-(-(-int(width) // BLOCKS)) // 16) * 16


def fold_map(table, ids) -> np.ndarray:
    """Host reference of the ``QSA_PT`` lookup in ``selection_row_pipe.cpp`` / ``selection_row_ks.cpp``: ``table`` [R, pages] (the lanes' page table rows, scratch page padded) and ``ids`` [R, n] logical blocks (uint32 values,
    ``0xFFFFFFFF`` = a -inf pick) -> physical blocks ``(table[r, min(id >> 5, pages - 1)] << 5) | (id & 31)``.  An id past the table reads the LAST entry (a masked / dead pick: its columns are dropped by ``keep``);
    for every id below ``pages * 32`` it equals ``PagedRows.remap_ids`` (the P1 gather form)."""
    t, i = np.asarray(table, dtype=np.int64), np.asarray(ids, dtype=np.int64) & 0xFFFFFFFF
    return (np.take_along_axis(t, np.minimum(i >> 5, t.shape[-1] - 1), axis=-1) << 5) | (i & (BLOCKS - 1))


class PagePools:
    """The two DP pairs of the mesh: lane l belongs to pair ``l // lanes_per_pair`` (``bconfig.pair_users``: B // 2), pool and table are per pair."""

    def __init__(self, lanes: int, pages_per_pair: int, max_pages: int, pairs: int = 2, reserved: int = 1):
        self.lanes, self.pairs = int(lanes), int(pairs)
        self.lpp = self.lanes // self.pairs
        self.pool = [PairPool(pages_per_pair, self.lpp, max_pages, reserved) for _ in range(self.pairs)]

    def pair_of(self, lane: int) -> int:
        return lane // self.lpp

    def reserve(self, lane: int, n_tokens: int) -> list[int]:
        return self.pool[self.pair_of(lane)].reserve(lane % self.lpp, n_tokens)

    def release(self, lane: int) -> list[int]:
        return self.pool[self.pair_of(lane)].release(lane % self.lpp)

    def rows(self, lane: int, pos):
        return self.pool[self.pair_of(lane)].rows(lane % self.lpp, pos)

    def block_map(self, lane: int, width: int | None = None) -> np.ndarray:
        return self.pool[self.pair_of(lane)].block_map(lane % self.lpp, width)

    def free_pages(self, pair: int) -> int:
        return self.pool[pair].free_pages

    def table(self) -> np.ndarray:
        """int32 [lanes, max_pages], rows in lane order (pair-local page ids): the host copy of the persistent device table."""
        return np.concatenate([p.table for p in self.pool])

    def take_dirty(self) -> bool:
        return any([p.take_dirty() for p in self.pool])  # a list: every pool's flag is consumed

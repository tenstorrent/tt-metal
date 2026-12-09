# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""KV row addressing of the QSA decode host feeds (numpy only, P1 of LONG_CONTEXT_PLAN.md 4.3).

Every ``user * ctx + pos`` of ``qsa_stock.StepInputs`` / ``host_feed.LaneTables`` / ``ksplit`` is one of these questions; ``QsaShape.rm`` answers them:

* ``rows(users, pos)``        the KV row of logical position ``pos`` of pair-local lane ``users`` (``fill`` tail tokens, ``mt_row`` / ``mt_start`` of a LIVE lane); strict: a position on an unmapped page is an error.
* ``read_rows(users, pos)``    the rows a prefill chunk reads the history from (``pos`` may run past the mapped pages: the padded tail of the chunk): static = ``rows``; paged: unmapped positions read the ZERO row.
* ``segments(user, p0, t)``   [(j, n, row)]: the page-aligned pieces of the chunk rows [p0, p0 + t) a prefill writes with one ``slice_write`` each: rows [j, j + n) of the chunk go to physical rows [row, row + n).
* ``write_rows(users, pos, live)``  the row a pool lane writes its decode KV entry to: ``rows`` for live lanes; an idle / parked / dead pool lane writes a private PARK row (static: its own slot, paged: scratch page row
  ``lane``), never through the table: a parked lane may still own pages (and, with the prefix cache, shared ones).
* ``active(users)``           REQUEST liveness: True for a lane whose request is decoding (static: always).  The server's idle lanes run rounds at PARK_POS inside the static lane count, with no pages, released pages
  or pages reserved for a request that is not decoding yet: the feeds treat an inactive lane as a dead row (selection = the zero row, KV write = its park row, never ``rows()`` / the lane's own pages).
* ``idx_tile(users, pos, live)`` IDX: the index-pool tile row of a decode write (static slab tile / paged physical page; idle lane -> scratch page).
* ``scratch(users, rel)``     MTP draft scratch row, ``rel`` in [ctx - 128, ctx - 2] (``qsa_stock.scratch_row``): static = the top rows of the lane's own region; paged = the lane's own draft page, so no two lanes share one.
* ``zero``                    the one all-zero KV row that dead lanes select (static: ctx - 1 of lane 0; paged: last row of the zero page, which nothing writes).
* ``slab_park``               start of the 32-row slab (``mt_start``) a dead row writes (legacy chain only).
* ``block_base(users)``       row base added to ``ids * 4 + (0..3)`` by the selection chain: static ``users * ctx`` (ids are lane-local logical blocks); paged 0 (the ids are remapped to physical blocks first).

``StaticRows`` is today's slab layout (``QsaShape`` default, bit-identical to the formulas it replaces); ``PagedRows`` reads a ``server.page_pool.PairPool`` (the pair's page table) live, at call time.
"""

from __future__ import annotations

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, SCRATCH, ZERO, draft_page, reserved_pages

SLAB = 32  # rows of an ``mt_start`` slab


class StaticRows:
    """Lane u owns rows [u * ctx, (u + 1) * ctx) of the flat KV."""

    paged = False

    def __init__(self, ctx: int):
        self.ctx = int(ctx)
        self.zero = self.ctx - 1
        self.slab_park = self.ctx - SLAB

    def rows(self, users, pos):
        return np.asarray(users, dtype=np.int64) * self.ctx + np.asarray(pos, dtype=np.int64)

    def read_rows(self, users, pos):
        return self.rows(users, pos)

    def active(self, users):
        return np.ones(np.shape(users), dtype=bool)

    def segments(self, user, p0, t):
        return [(0, int(t), int(self.rows(user, p0)))] if t else []  # the slab is contiguous: one write

    def write_rows(self, users, pos, live):
        return self.rows(users, pos)  # a dead pool lane writes its own private slot

    def scratch(self, users, rel):
        return self.rows(users, rel)

    def idx_tile(self, users, pos, live):
        """Tile row of the index slab a decode writer of lane ``users`` writes at ``pos``: ``users * (ctx // 128 + 1) + pos // 128`` (a dead lane writes its own slot)."""
        return np.asarray(users, dtype=np.int64) * (self.ctx // PAGE + 1) + np.asarray(pos, dtype=np.int64) // PAGE

    def block_base(self, users):
        return np.asarray(users, dtype=np.int64) * self.ctx


class PagedRows:
    """Rows of a paged pair pool: ``table[lane][pos // 128] * 128 + pos % 128``."""

    paged = True

    def __init__(self, pool, ctx: int):
        if ctx % PAGE or pool.max_pages * PAGE < ctx:
            raise ValueError(f"ctx {ctx} must be a multiple of {PAGE} and fit the table ({pool.max_pages} pages)")
        if pool.reserved < reserved_pages(pool.lanes):
            raise ValueError(
                f"a paged pool reserves {reserved_pages(pool.lanes)} pages (scratch, zero, {pool.lanes} draft pages), got {pool.reserved}"
            )
        self.pool, self.ctx = pool, int(ctx)
        self.live = np.ones(
            pool.lanes, dtype=bool
        )  # request liveness per pair-local user, set per round by the driver (``PagedKV.set_live``)
        self.zero = ZERO * PAGE + PAGE - 1
        self.slab_park = SCRATCH * PAGE + PAGE - SLAB

    def set_live(self, live):
        live = np.asarray(live, dtype=bool)
        if live.shape != self.live.shape:
            raise ValueError(f"liveness of {self.live.shape[0]} users, got {live.shape}")
        self.live = live.copy()

    def active(self, users):
        """live AND holding pages: a released lane (mapped = 0) is never active, whatever the flag says."""
        users = np.asarray(users, dtype=np.int64)
        with self.pool.lock:
            return self.live[users] & (np.asarray(self.pool.mapped, dtype=np.int64)[users] > 0)

    def rows(self, users, pos):
        users, pos = np.broadcast_arrays(np.asarray(users, dtype=np.int64), np.asarray(pos, dtype=np.int64))
        pg = pos // PAGE
        with self.pool.lock:
            mapped = np.asarray(self.pool.mapped, dtype=np.int64)
            bad = (pos < 0) | (pg >= mapped[users])
            if bad.any():
                i = np.flatnonzero(bad.reshape(-1))[0]
                raise ValueError(f"lane {users.reshape(-1)[i]} position {pos.reshape(-1)[i]} is on an unmapped page")
            return self.pool.table[users, pg].astype(np.int64) * PAGE + pos % PAGE

    def read_rows(self, users, pos):
        users, pos = np.broadcast_arrays(np.asarray(users, dtype=np.int64), np.asarray(pos, dtype=np.int64))
        ok = (pos >= 0) & (pos // PAGE < np.asarray(self.pool.mapped, dtype=np.int64)[users])
        out = np.full(users.shape, self.zero, dtype=np.int64)
        if ok.any():
            out[ok] = self.rows(users[ok], pos[ok])
        return out

    def segments(self, user, p0, t):
        out, j = [], 0
        while j < t:
            n = min(PAGE - (p0 + j) % PAGE, t - j)
            out.append((j, n, int(self.rows(user, p0 + j))))
            j += n
        return out

    def write_rows(self, users, pos, live):
        users, pos, live = np.broadcast_arrays(
            np.asarray(users, dtype=np.int64), np.asarray(pos, dtype=np.int64), np.asarray(live, dtype=bool)
        )
        out = np.broadcast_to(SCRATCH * PAGE + users, users.shape).copy()  # park: one distinct scratch row per lane
        if live.any():
            out[live] = self.rows(users[live], pos[live])
        return out

    def idx_tile(self, users, pos, live):
        """Tile row of the PAGED index pool (IDX) a decode writer writes: the physical page id (KV page id == index page id); an idle / parked / dead lane writes the scratch page."""
        users, pos, live = np.broadcast_arrays(
            np.asarray(users, dtype=np.int64), np.asarray(pos, dtype=np.int64), np.asarray(live, dtype=bool)
        )
        out = np.full(users.shape, SCRATCH, dtype=np.int64)
        if live.any():
            out[live] = self.rows(users[live], pos[live]) // PAGE
        return out

    def scratch(self, users, rel):
        users, rel = np.asarray(users, dtype=np.int64), np.asarray(rel, dtype=np.int64)
        if ((rel < self.ctx - PAGE) | (rel > self.ctx - 2)).any():
            raise ValueError(
                f"draft scratch rows live in [ctx - {PAGE}, ctx - 2] = [{self.ctx - PAGE}, {self.ctx - 2}]"
            )
        return (users + 2) * PAGE + (rel - (self.ctx - PAGE))  # == draft_page(users) * PAGE + offset

    def block_base(self, users):
        return np.zeros_like(np.asarray(users, dtype=np.int64))

    def remap_ids(self, ids, users, width: int):
        """Host reference of the per-layer ``ttnn.gather`` (``paged_kv.BlockMapTable``): ``ids`` [R, n] lane-local logical block ids -> physical blocks; ``users[r]`` < 0 (a row outside the pool) -> the scratch page's block
        ``id & 31``."""
        ids = np.asarray(ids, dtype=np.int64)
        out = ids % (PAGE // 4) + SCRATCH * (PAGE // 4)
        for r, u in enumerate(users):
            if u >= 0:
                out[r] = self.pool.block_map(int(u), width)[ids[r]]
        return out


assert draft_page(3) == 5  # ``PagedRows.scratch`` inlines draft_page(users)

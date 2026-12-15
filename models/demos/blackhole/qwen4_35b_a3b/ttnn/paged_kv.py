# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Device side of paged KV for the QSA decode (P1 of LONG_CONTEXT_PLAN.md 4.3): the persistent block map and the per-layer id remap.

The indexer scores the lane-local logical blocks (the index cache stays a per-lane slab in P1), so ``topk_large_indices`` returns LOGICAL block ids.  The KV rows live in pages: the physical compressed block of logical block
``b`` of lane ``u`` is ``table[u][b >> 5] * 32 + (b & 31)`` and ``physical block * 4 + t`` is the physical KV row of its token t.  ``BlockMapTable.remap`` turns the ids into physical blocks with ONE ``ttnn.gather`` on a
persistent FLOAT32 ROW_MAJOR table (fp32 holds every id below 2^24 exactly; the page ids of a pair stay below 2^15 x 32) followed by a typecast to UINT32 (``ttnn.embedding`` takes bf16 weights only; gather on UINT32
needs TILE tensors for both operands, fp32 / bf16 values support ROW_MAJOR, the index may be UINT32 ROW_MAJOR as ``topk_large_indices`` returns it); the selection chain then adds the base-0 offsets (``kv_rows``).

One table per DEVICE (the pair of a device holds its own pages: ``PerDevice.upload`` of one host table per device), shared by every QSA layer: all layers use the same page ids.  Row ``row0 + k`` (tile row of pool lane k)
holds the block map of user ``k // rpu`` of the device's pair (its ``rpu`` rows share it); every other row is the scratch page's blocks (their selections are masked / dead).  The table is a persistent device tensor (constant
address, trace safe) allocated BEFORE the first trace capture; ``PagedKV.version`` (bumped by every reserve / release) tells ``refresh`` when to rewrite it in place, so any number of consumers may look at it.

``PagedKV`` is the model-level state: one ``PairPool`` + ``kv_rows.PagedRows`` per DP pair (the feeds of pair p use ``rowmaps[p]``), the per-user request liveness, the version / epoch counters, and the rule that ``chain.paged`` is
attached once, before ``freeze()`` (the first round / capture), and never changes afterwards.
"""

from __future__ import annotations

import os
import threading

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, fold_pages, reserved_pages
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import enabled as prefix_enabled

ENV = "QWEN4_PAGED_KV"  # 1: serve with the paged KV pool (P1); default 0 = the static slab, bit for bit as before
FOLD_ENV = "QWEN4_PAGED_FOLD"  # 1 (needs QWEN4_PAGED_KV=1): the selection kernels map the logical ids through the device u32 PAGE table (P5 fold, LONG_CONTEXT_PLAN 4.2): no per-layer gather, no block map mirrored per core; default 0 = P1's gather
PAGES_ENV = "QWEN4_PAGED_KV_PAGES"  # pages per DP pair (default = the static slab's capacity + the reserved pages)
SHUFFLE_ENV = "QWEN4_PAGED_KV_SHUFFLE"  # "s0,s1": a seeded random free-list order per DP pair (gates: the pairs then hold DIFFERENT permutations); unset = pages in allocation order
MASK_ENV = "QWEN4_PF_QSA_MASK"  # the prefill owner-flag blend (prefill/sp4_dev.py): 0 = every device writes, which a paged pool of ONE pair cannot take
TILE = 32
EXTRA = wide_plan.paged_extra(
    2
)  # rows past a request's last token the decode may write: MTP row 1 at position + 1 = 2; the W rows of the wide round (K-F need 1: the flag is read at import, like every pool size)


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def fold_enabled() -> bool:
    if os.environ.get(FOLD_ENV, "0") != "1":
        return False
    if not enabled():
        raise ValueError(f"{FOLD_ENV}=1 needs {ENV}=1 (the fold maps through the paged KV's page table)")
    return True


def from_options(o) -> "PagedKV":
    """The pool of a ``ModelOptions`` (MTP k = 1 lanes on a mesh that spans both QSA pairs, the serving layout): every refusal of what paging does not cover is here, at option time, before anything is built."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import pair_users

    if not o.mtp_lanes or (o.mtp_k != 1 and not (wide_plan.active() and o.mtp_k == wide_plan.width_from_env() - 1)):
        raise ValueError(
            f"{ENV}=1 needs the MTP k=1 lanes layout (mtp_lanes=True, mtp_k=1), got mtp_lanes={o.mtp_lanes} mtp_k={o.mtp_k}"
        )
    if not o.mesh_chips or len({int(c) // 2 for c in o.mesh_chips}) < 2:
        raise ValueError(
            f"{ENV}=1 needs a mesh that spans both QSA pairs (mesh_chips), got {o.mesh_chips}: the single-pair feeds are not paged"
        )
    if os.environ.get(MASK_ENV, "auto") == "0":
        raise ValueError(
            f"{ENV}=1 needs the prefill owner-flag blend: {MASK_ENV}=0 would write a lane's rows through the other pair's pages"
        )
    if o.users % 4:
        raise ValueError(f"users {o.users} is not a multiple of 4")
    pages, shuffle = os.environ.get(PAGES_ENV), os.environ.get(SHUFFLE_ENV)
    seeds = None if not shuffle else [int(x) for x in shuffle.split(",")]
    if seeds is not None and len(seeds) != 2:
        raise ValueError(f"{SHUFFLE_ENV} is 's0,s1' (one seed per DP pair), got {shuffle!r}")
    h = pair_users(o.live, o.mtp_pair_users)
    # P3h: QWEN4_PREFIX_CACHE=1 shares pages by id (refcounts); off = the P1 pool
    return PagedKV(
        h,
        chain_pool_users(o.users // 4, h),
        o.context + 128,
        pages_per_pair=int(pages) if pages else None,
        shuffle_seeds=seeds,
        pool_cls=SharedPairPool if prefix_enabled() else PairPool,
        extra=wide_extra(o.mtp_k),
    )


def wide_extra(k: int) -> int:
    """Rows kept past a request's last token for a round of W = k + 1 rows (``qsa_wide.extra_rows``; = EXTRA for k = 1, ``paged_kv.EXTRA`` >= 1 + k is what a K-row draft needs)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_wide

    return max(EXTRA, qsa_wide.extra_rows(int(k) + 1))


def chain_pool_users(users: int, h: int) -> int:
    """Pool lanes of the QSA chain of a pair: ``layer.QsaShard.chain_users`` for the serving call (``live_users`` = h): with the live-lanes lever (``QWEN4_QSA_LIVE_LANES=1``, implied by the K-split) the chain's pool is the h live users
    of the pair, else the constructor's ``users``.  ``QsaShard`` refuses a PagedKV whose ``pool_users`` differs (a test pins this copy of the rule to ``chain_users``).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag

    return h if qsa_flag.live_lanes_on() and 0 < h < users else users


class PagedKV:
    def __init__(
        self,
        h: int,
        pool_users: int,
        ctx: int,
        pages_per_pair: int | None = None,
        pairs: int = 2,
        shuffle_seeds=None,
        pool_cls=PairPool,
        extra: int = EXTRA,
    ):
        """``h`` = live users per pair (adapter lane l = pair l // h, user l % h); ``pool_users`` = users of a pair's pool (QsaShape.users); ``ctx`` = QsaShape.ctx.  Default pool = the static slab's capacity
        (every user can hold ``ctx`` rows) + the reserved pages; ``shuffle_seeds`` (tests / gates): a different free-list order per pair, so the tables of the pairs differ.
        """
        self.h, self.pool_users, self.ctx, self.pairs = int(h), int(pool_users), int(ctx), int(pairs)
        self.extra = int(
            extra
        )  # rows kept past a request's last token: ``qsa_wide.extra_rows(W)`` for a W-row round (K-D)
        n_pages = pages_per_pair or reserved_pages(pool_users) + pool_users * (ctx // PAGE)
        self.pools = [
            pool_cls(n_pages, pool_users, ctx // PAGE, reserved_pages(pool_users)) for _ in range(pairs)
        ]  # P3h: ``server.shared_pool.SharedPairPool`` under the prefix cache
        for p, pool in enumerate(self.pools):
            if shuffle_seeds is not None:
                np.random.default_rng(shuffle_seeds[p]).shuffle(pool.free)
        self.rowmaps = [PagedRows(pool, ctx) for pool in self.pools]
        self.live = np.zeros((pairs, pool_users), dtype=bool)
        for rm in self.rowmaps:
            rm.set_live(np.zeros(pool_users, dtype=bool))
        self.version = 0  # bumped by every reserve / release: the device block map is stale when it differs from ``BlockMapTable.seen``
        self.epoch = 0  # version + liveness changes: host tables built under an older epoch are stale
        self.table = None
        self.frozen = False
        self.manual = False  # False (harness): a reserved lane is live until released; True (the adapter calls ``set_live`` before every round): the caller owns liveness
        self.chains: list = []
        self.fresh: dict[
            int, tuple[int, int]
        ] = (
            {}
        )  # lane -> [lo, hi) LOGICAL pages taken from the free list since the last ``take_fresh`` (A12: the device-side draft zero of exactly these pages)
        self._lock = threading.RLock()

    @property
    def n_pages(self) -> int:
        return self.pools[0].n_pages

    def where(self, lane: int) -> tuple[int, int]:
        pair, user = divmod(int(lane), self.h)
        if pair >= self.pairs:
            raise ValueError(f"lane {lane} outside {self.pairs} pairs x {self.h} users")
        return pair, user

    def reserve(self, lane: int, n_tokens: int):
        """Map the pages of a request of ``n_tokens`` (prompt + everything it may decode; ``EXTRA`` rows more for the MTP rows); ``PoolFull`` when the pair has too few."""
        pair, user = self.where(lane)
        with self._lock:
            before = int(self.pools[pair].mapped[user])
            new = self.pools[pair].reserve(user, min(int(n_tokens) + self.extra, self.ctx))
            self._note_fresh(lane, before, before + len(new))
            if not self.manual and not self.live[pair, user]:
                self.live[pair, user] = True
                self.rowmaps[pair].set_live(self.live[pair])
                self.epoch += 1
            if new:
                self.version += 1
                self.epoch += 1
            return new

    def reserve_shared(self, lane: int, pages, n_tokens: int):
        """``reserve`` for a request that resumes from the prefix cache: the first ``len(pages)`` logical pages of the (unmapped) lane are the cached page ids ``pages`` of this lane's pair (``SharedPairPool.reserve_shared``)."""
        pair, user = self.where(lane)
        with self._lock:
            new = self.pools[pair].reserve_shared(user, pages, min(int(n_tokens) + self.extra, self.ctx))
            self._note_fresh(
                lane, len(pages), len(pages) + len(new)
            )  # the shared pages are logical pages [0, len(pages)): never fresh
            if not self.manual and not self.live[pair, user]:
                self.live[pair, user] = True
                self.rowmaps[pair].set_live(self.live[pair])
            self.version += 1  # the table changed even when no fresh page was needed
            self.epoch += 1
            return new

    def _note_fresh(self, lane: int, lo: int, hi: int) -> None:
        """Record the logical pages [lo, hi) a reserve just took (the pages ``reserve`` returns are always the lane's tail: one contiguous range; an adjacent range merges)."""
        if hi > lo:
            old = self.fresh.get(int(lane))
            self.fresh[int(lane)] = (old[0], hi) if old is not None and old[1] == lo else (lo, hi)

    def take_fresh(self, lane: int):
        """``(lo, hi)`` = the logical pages of ``lane`` that are new since the last call (None = no new page: a fully shared hit, or nothing reserved) and forget them.  The pages themselves are
        ``pools[pair].table[user, lo:hi]``; the shared prefix pages of a hit are never in the range, and ``release`` forgets an undrained range (a released page is zeroed by its NEXT admission).
        """
        with self._lock:
            return self.fresh.pop(int(lane), None)

    def release(self, lane: int):
        pair, user = self.where(lane)
        with self._lock:
            self.fresh.pop(int(lane), None)
            got = self.pools[pair].release(user)
            was_live = bool(self.live[pair, user])
            self.live[pair, user] = False
            self.rowmaps[pair].set_live(self.live[pair])
            if got:
                self.version += 1
            if got or was_live:
                self.epoch += 1
            return got

    def set_live(self, lane_live):
        """Request liveness of the adapter lanes for the NEXT round (False: idle / parked / not decoding yet)."""
        lane_live = np.asarray(lane_live, dtype=bool)
        if lane_live.shape != (self.pairs * self.h,):
            raise ValueError(f"liveness of {self.pairs * self.h} lanes, got {lane_live.shape}")
        with self._lock:
            self.manual = True
            new = np.zeros_like(self.live)
            new[:, : self.h] = lane_live.reshape(self.pairs, self.h)
            if not np.array_equal(new, self.live):
                self.live, self.epoch = new, self.epoch + 1
                for p, rm in enumerate(self.rowmaps):
                    rm.set_live(self.live[p])

    def snapshot(self) -> int:
        """The epoch, read between mutations: host tables built after this call are valid until ``epoch`` differs (the feed worker thread builds them; ``mtp_v2`` compares at consumption)."""
        with self._lock:
            return self.epoch

    def attach(self, chain):
        """Give a QSA chain the block table (before ``freeze``)."""
        if self.frozen:
            raise RuntimeError("paged KV: chain.paged is fixed after the first round / trace capture")
        if self.table is None:
            raise RuntimeError("paged KV: the block table must be allocated before a chain is attached")
        chain.paged = self.table
        self.chains.append(chain)

    def freeze(self):
        """First round: the table exists, every attached chain holds it, nothing changes from here on (a Python-level remap that appears after a capture would silently be missing from the replays)."""
        if self.frozen:
            return
        if self.table is None or not self.chains or any(c.paged is not self.table for c in self.chains):
            raise RuntimeError("paged KV: freeze needs the block table attached to every QSA chain")
        self.frozen = True
        for c in self.chains:
            c.freeze_paged()


class BlockMapTable:
    fold = False  # class defaults: host-test fakes built with ``object.__new__`` never ran ``__init__``

    @property
    def pages(self) -> int:  # fold: entries of one page table row
        return fold_pages(self.width)

    @property
    def dtype(self):
        return ttnn.uint32 if self.fold else ttnn.float32

    def __init__(
        self,
        dev,
        paged: PagedKV,
        row0: int,
        rpu: int,
        width: int,
        pd=None,
        pairs=None,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        fold=False,
    ):
        """``paged`` = the model's ``PagedKV``; ``width`` = the index row width the top-k ranges over (``QsaShape.block_rows``).  ``pd`` (``mesh_slices.PerDevice``) + ``pairs`` (the DP pair of every device): one host
        table per device; without them one replicated table of pair 0 (single chip).  ``fold`` (P5): the device table is the UINT32 PAGE table ``[1, 1, 32, fold_pages(width)]`` (one entry per 128 tokens, same row
        convention) that ``selection_row_pipe`` / ``selection_row_ks`` read (``QSA_PT``), 32 x smaller than the fp32 block map: 1 MB per mirrored row at 1M becomes 32 KB; ``remap`` is then not used.
        """
        pool = paged.pools[0]
        if row0 + pool.lanes * rpu > TILE:
            raise ValueError(f"{pool.lanes} lanes x {rpu} rows from row {row0} do not fit one tile of {TILE} rows")
        if width < pool.max_pages * 32:
            raise ValueError(f"width {width} < {pool.max_pages * 32} logical blocks")
        if (pd is None) != (pairs is None):
            raise ValueError("pd and pairs go together")
        self.dev, self.paged, self.row0, self.rpu, self.width, self.mc = dev, paged, row0, rpu, width, memory_config
        self.fold = bool(fold)
        self.pd, self.pairs = pd, None if pairs is None else [int(p) for p in pairs]
        if self.pairs is not None and not set(self.pairs) <= set(range(paged.pairs)):
            raise ValueError(f"pairs {self.pairs} outside the {paged.pairs} pools")
        self.seen = paged.version
        hosts = self.host_tables()
        if pd is None:
            self.table = ttnn.from_torch(
                hosts[0], dtype=self.dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=memory_config
            )
        else:
            self.table = pd.upload(hosts, self.dtype, ttnn.ROW_MAJOR_LAYOUT, memory_config)
        self.uploads = 1
        paged.table = self

    def host_table(self, pair: int) -> torch.Tensor:
        """float32 [1, 1, 32, width] of the pair: the rows described in the module docstring (fold: int32 [1, 1, 32, fold_pages(width)], the page table rows, scratch page everywhere else)."""
        pool = self.paged.pools[pair]
        if self.fold:
            t = np.zeros(
                (TILE, self.pages), dtype=np.int32
            )  # every row = the scratch page (page 0) unless a pool lane owns it
            with pool.lock:
                for k in range(pool.lanes * self.rpu):
                    t[self.row0 + k] = pool.page_row(k // self.rpu, self.pages)
            return torch.from_numpy(t).reshape(1, 1, TILE, self.pages)
        t = np.tile((np.arange(self.width) % 32).astype(np.float32), (TILE, 1))  # scratch page 0: blocks 0..31
        with pool.lock:
            for k in range(pool.lanes * self.rpu):
                t[self.row0 + k] = pool.block_map(k // self.rpu, self.width)
        return torch.from_numpy(t).reshape(1, 1, TILE, self.width)

    def host_tables(self) -> list:
        """One torch tensor per device (devices of one pair share the object), or [pair 0's] without a mesh."""
        if self.pairs is None:
            return [self.host_table(0)]
        made = {p: self.host_table(p) for p in sorted(set(self.pairs))}
        return [made[p] for p in self.pairs]

    def refresh(self) -> bool:
        """Rewrite the device table in place (host copy, no allocation) when a page was reserved / released since the last call; True if it did.  Call before every round."""
        v = self.paged.version
        if v == self.seen:
            return False
        hosts = self.host_tables()
        if self.pd is None:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(hosts[0], dtype=self.dtype, layout=ttnn.ROW_MAJOR_LAYOUT), self.table
            )
        else:
            self.pd.feed(self.pd.hosts(hosts, self.dtype, ttnn.ROW_MAJOR_LAYOUT), self.table)
        self.seen = v
        self.uploads += 1
        return True

    def remap(self, ids):
        """ids UINT32 ROW_MAJOR [1, 1, 32, n] (logical blocks) -> UINT32 ROW_MAJOR [1, 1, 32, n] (physical blocks); ``ids`` is NOT freed."""
        if self.fold:
            raise RuntimeError(
                "paged fold: the selection kernels map the ids through the page table, there is no remap op"
            )
        g = ttnn.gather(self.table, 3, ids, memory_config=self.mc)
        out = ttnn.typecast(g, ttnn.uint32, memory_config=self.mc)
        ttnn.deallocate(g)
        return out

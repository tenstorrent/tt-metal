# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The paged INDEX pool of the QSA decode / prefill (IDX model wiring, ``QWEN4_PAGED_IDX``; agent C; ``ttnn/PAGED_IDX_INTERFACE.md`` is the frozen interface).

One index pool per QSA layer and device, ``idx_pool [pages, 1, 32, 128]`` bf16 TILE (page p = 128 tokens = 32 compressed blocks = one tile row of ``Dt`` = 4 tiles, 8,192 B), addressed by the KV PAGE ID of
``kv_rows.PagedRows`` / ``server.page_pool`` (page 0 scratch / park, page 1 zero, 2 + u the draft pages).  The index pool has NO allocator of its own: ``PairPool`` / ``SharedPairPool`` reserve / release /
refcounts own the page, so a prefix-cache page shared by id shares its index page by id and a freed KV page frees its index page by construction.  ``PagedIdx`` is the model-level object (one per model, like
``paged_kv.PagedKV``): the host half (page rows, chunk / stage tables, snapshot read) is numpy / torch only and works on a bare ``PagedKV`` (host tests, A's contract tests, B's prefill tests); the device half
(``alloc_pool``, ``IdxTable``) needs the mesh.

Flag off (the default) nothing in this module runs: ``ModelOptions.pidx`` is None and every hook is ``if chain.pidx is None``.
"""

from __future__ import annotations

import os

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import BLOCKS, PAGE, SCRATCH

ENV = "QWEN4_PAGED_IDX"  # 1: the index cache is the paged pool (needs QWEN4_PAGED_KV=1); default 0 = the static per-lane slab, bit for bit as before
V2_ENV = "QWEN4_PAGED_IDX_V2"  # 1: the S1.v2 scorer (per-lane chunk bound); REFUSED until its audit lands
TILE = 32
DIM = 128  # index key width
LAYERS = 11  # 10 trunk QSA layers + the MTP draft layer (``mtp_v2._wire_paged`` logs layers=len(qsa)); the budget constant of ``server/dram_budget.py``
LAYER_PAGE_BYTES = BLOCKS * DIM * 2  # 8,192: one page of one layer
S1_COLS = (
    256  # score columns of one S1 chunk (IDX_SCORE_KC = 8 key tiles x 32); the scorer's row width is a multiple of it
)
MIN_BOUND = 512  # qsa_q4.IDX_SCORE_MIN_COLS: the floor of the live bound
INDEX_RATIO = 4


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def v2_enabled() -> bool:
    return os.environ.get(V2_ENV, "0") == "1"


def page_bytes(layers: int = LAYERS) -> int:
    """Bytes of ONE page over all layers (90,112 B at 11 layers) on each chip."""
    return layers * LAYER_PAGE_BYTES


def pool_bytes(pages: int, layers: int = LAYERS) -> int:
    return pages * page_bytes(layers)


def s1_width(block_rows: int) -> int:
    """The scorer's row width: ``block_rows`` rounded up to whole S1 chunks (the extra columns are masked to NEG by the scorer; the block map covers them with scratch blocks)."""
    return -(-int(block_rows) // S1_COLS) * S1_COLS


def table_width(block_rows: int) -> int:
    """Entries per row of the S1 page table: one per key tile of ``s1_width``, a multiple of 16 (the reader's 64 B groups)."""
    return -(-(s1_width(block_rows) // TILE) // 16) * 16


def stage_bytes(block_rows: int) -> int:
    """The prefill staging slab (``idx_page_gather`` output, one layer / one lane at a time): ``[1,1,W,128]`` bf16."""
    return s1_width(block_rows) * DIM * 2


def table_bytes(block_rows: int) -> int:
    """The persistent S1 table of a device: uint32 [32, table_width]."""
    return TILE * table_width(block_rows) * 4


def check_options(o) -> None:
    """Every refusal of what the paged index does not cover, at option time (before the multi-minute boot).  ``o`` = ``ModelOptions`` after ``paged`` was built."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv, qsa_flag

    if v2_enabled() and not enabled():
        raise ValueError(f"{V2_ENV}=1 needs {ENV}=1")
    # PROVISIONAL (D-629, user order "the round times are huge"): {V2_ENV}=1 = the S1.v2 lane-bound scorer + the TK2 two-stage top-k, wired UNAUDITED (c-idx/AUDIT_IDX_S1V2.md and the TK2 / K3 audits are not done)
    if not enabled():
        return
    if getattr(o, "paged", None) is None:
        raise ValueError(f"{ENV}=1 needs the paged KV pool ({paged_kv.ENV}=1): the index page is the KV page")
    if os.environ.get(qsa_flag.ENV, "1") != "1":
        raise ValueError(
            f"{ENV}=1 needs the fast QSA chain ({qsa_flag.ENV}=1): the slow chain's writer is the stock paged_update_cache oracle, not wired"
        )
    if qsa_flag.tailfuse_on() or qsa_flag.one_index_on():
        raise ValueError(
            f"{ENV}=1: {qsa_flag.ENV_TAILFUSE} / {qsa_flag.ENV_ONE_INDEX} are not wired to the paged index writer (tile_ids) yet: run with QWEN4_QSA_TAILFUSE=0 (apply_lever_defaults skips that default under the flag; an explicit =1 is refused)"
        )
    if o.mtp_k != 1 and not (wide_plan.active() and o.mtp_k == wide_plan.width_from_env() - 1):
        raise ValueError(f"{ENV}=1 needs MTP k = 1, got {o.mtp_k}")


def topk(sc, k: int, *, valid_length=None, tier=None, tk2=None, valid=None):
    """THE top-k seam: every index top-k of the model (decode, cold prefill, prefix-hit restore) goes through here, so one tier runs one selection op.  ``sc`` = the score tensor as the stock op takes it
    (decode: bf16 RM ``[1,1,32,W]``, W = ``s1_width``; prefill: ``[1,1,Sq,block_rows]``); returns uint32 RM ids ``[..., k]`` (masked picks may be 0xFFFFFFFF or any masked column: callers drop them with
    ``keep_bits`` / ``valid_length``).  ``valid_length`` (an int, prefill) is forwarded only when given.  ``tier`` is reserved for the two-stage top-k (TK2, D's flag): None = the stock op.
    """
    if (
        tier == "tk2"
    ):  # decode with S1.v2: sc = the shared score buffer [lanes, 1, 1, W]; tk2 = (TopkTwoStage, out [lanes, 1, 1, 512]); valid = [lanes, 1] u32 (the scorer's valid_rows)
        obj, out = tk2
        return obj(sc, valid, out)
    if tier not in (None, "stock"):
        raise ValueError(f"top-k tier {tier!r}: only the stock op and 'tk2' are wired")
    kw = {} if valid_length is None else dict(valid_length=valid_length)
    return ttnn.experimental.topk_large_indices(sc, k=k, **kw)


class PagedIdx:
    def __init__(self, paged, layers: int = LAYERS):
        """``paged`` = the model's ``paged_kv.PagedKV`` (host only, no device needed): the pools, the version counter, the per-pair row maps."""
        self.paged, self.layers = paged, int(layers)
        self.pools: list = []  # the device pools in chain order (one per QSA layer; ``alloc_pool``)
        self.chains: list = []
        self.table = None  # ``IdxTable`` (device), built by ``mtp_v2._wire_paged``
        self._score = None  # the ONE shared S1 score buffer [lanes, 1, 1, W] bf16 RM (layers run in sequence; consumed by the next op)
        self._replay: dict = (
            {}
        )  # pass -> the allocation events of that pass of ``mesh_slices.built_unit`` (``_event``; compared by ``check_replay``)
        self.frozen = False

    # ---- geometry -------------------------------------------------------------------------------------------------------------------
    @property
    def n_pages(self) -> int:
        return self.paged.n_pages

    @property
    def max_pages(self) -> int:
        return self.paged.pools[0].max_pages

    def pair_pool(self, pair: int):
        return self.paged.pools[pair]

    # ---- host half: page rows (numpy; the pool's own lock is taken) ---------------------------------------------------------------------
    def lane_pages(self, pair: int, user: int) -> np.ndarray:
        """int64 page ids of the lane's MAPPED logical pages, in logical order (empty for an unreserved lane)."""
        pool = self.pair_pool(pair)
        with pool.lock:
            return pool.table[user, : pool.mapped[user]].astype(np.int64)

    def page_row(self, pair: int, user: int, n_pages: int | None = None) -> np.ndarray:
        """int64 ``[n_pages]`` logical page row of the lane (default ``max_pages``), unmapped entries = the scratch page."""
        pool = self.pair_pool(pair)
        n = pool.max_pages if n_pages is None else int(n_pages)
        with pool.lock:
            row = pool.table[user].astype(np.int64)
        return np.concatenate([row, np.full(max(0, n - len(row)), SCRATCH, dtype=np.int64)])[:n]

    def chunk_pages(
        self, owner_pair: int, user: int, p0: int, n_blocks: int, *, device_pair: int | None = None
    ) -> np.ndarray:
        """int32 page ids of the chunk of ``n_blocks`` compressed blocks starting at token ``p0`` (a multiple of 128) for a device of pair ``device_pair`` (default: the owner): the owner pair's pages, or the
        scratch page for a device of the other pair (a non-owner pair writes nothing real; replaces the ``blend_rows`` mask for the index).
        """
        n = -(-int(n_blocks) // BLOCKS)
        owner = device_pair is None or int(device_pair) == int(owner_pair)
        row = self.page_row(owner_pair, user)
        # the text of idx_pool.chunk_pages: this check runs first, so a misaligned start is refused with the same message whatever the chunk length
        if int(p0) % PAGE:
            raise ValueError(f"a chunk starts on a page boundary, got {p0}")
        if p0 // PAGE + n > len(row):
            raise ValueError(f"chunk of {n_blocks} blocks at token {p0} runs past the lane's {len(row)} logical pages")
        out = idx_pool.chunk_pages(row, int(p0), int(n_blocks), owner=owner)
        if owner:
            self._refuse_shared(owner_pair, out, p0)
        return out.astype(np.int32)

    def _refuse_shared(self, pair: int, pages, p0: int) -> None:
        """No copy-on-write exists: a page the prefix index holds, or that another lane maps, is shared BY ID with every mapper and the cache, so a write to it would corrupt all of them silently.  A hit lane's
        writers start at ``resume`` (page aligned) and a cold lane's pages are indexed only at ``commit`` (after its last chunk), so a chunk write never meets one; this makes a violation loud (host side, before the upload).
        """
        pool = self.pair_pool(pair)
        held, refs = getattr(pool, "held", None), getattr(pool, "lane_refs", None)
        if held is None or refs is None:
            return  # the P1 ``PairPool`` (no prefix cache): a page has one owner
        ids = np.asarray(pages, dtype=np.int64)
        ids = ids[ids >= pool.reserved]
        with pool.lock:
            bad = ids[held[ids] | (refs[ids] > 1)]
        if len(bad):
            raise ValueError(
                f"paged index write at token {p0} targets page(s) {bad[:4].tolist()} shared with the prefix cache or another lane (a hit lane writes from its resume position on)"
            )

    def chunk_tables(self, owner_pair: int, user: int, p0: int, n_blocks: int, device_pairs) -> list:
        """One torch int32 ``[1, n]`` page table per device (``device_pairs[d]`` = the DP pair of device d): the ``page_table`` argument of ``paged_fill_cache`` (``batch_idx=0``)."""
        return [
            torch.from_numpy(self.chunk_pages(owner_pair, user, p0, n_blocks, device_pair=p)).reshape(1, -1)
            for p in device_pairs
        ]

    def stage_tables(self, owner_pair: int, user: int, kv_blocks: int, device_pairs) -> list:
        """One torch uint32 ``[1,1,1,N]`` table per device for ``qsa_q4.idx_page_gather``: the lane's pages 0 .. ceil(kv_blocks / 32), the rest scratch, N a multiple of 16 (>= the pages gathered);
        a device of the other pair gets all-scratch (it gathers the scratch page: never scored for a real lane)."""
        n = -(-int(kv_blocks) // BLOCKS)
        width = max(16, -(-n // 16) * 16)
        out = []
        for p in device_pairs:
            row = np.full(width, SCRATCH, dtype=np.int64)
            if int(p) == int(owner_pair):
                lane = self.page_row(owner_pair, user, width)
                row[:n] = lane[:n]
            out.append(torch.from_numpy(row.astype(np.uint32)).reshape(1, 1, 1, width))
        return out

    def read_keys(self, pool, pair: int, user: int, n_blocks: int) -> torch.Tensor:
        """Host read of the lane's first ``n_blocks`` compressed index keys through its page row: ``pool`` = the layer pool as a host tensor / array ``[pages, 1, 32, 128]`` (or ``[pages, 32, 128]``),
        returns float32 ``[n_blocks, 128]`` in logical order (the ``contract.snapshot`` ``qsa_index_keys`` item).  A block on an unmapped page raises (strict).
        """
        pages = self.lane_pages(pair, user)
        need = -(-int(n_blocks) // BLOCKS)
        if need > len(pages):
            raise ValueError(f"{n_blocks} blocks need {need} pages, the lane maps {len(pages)}")
        p = torch.as_tensor(np.asarray(pool) if not torch.is_tensor(pool) else pool).float().reshape(-1, BLOCKS, DIM)
        return p[torch.from_numpy(pages[:need])].reshape(-1, DIM)[: int(n_blocks)].clone()

    def host_pools(self) -> list:
        """Fresh host reference pools (``idx_pool.IdxPool``, one per layer): the fake pool of host tests; same page ids as the device pools."""
        return [idx_pool.IdxPool(self.n_pages) for _ in range(self.layers)]

    def table_rows(self, pair: int, *, rpu: int, width: int, row0: int = 0) -> np.ndarray:
        """The S1 table of ``pair`` as int64 ``[32, width]``: row ``row0 + k`` = the page row of pool lane k's user ``k // rpu`` (its ``rpu`` rows share it); every other row scratch (S1 audit A-2)."""
        pool = self.pair_pool(pair)
        lanes = [self.page_row(pair, k // rpu, width) for k in range(pool.lanes * rpu)]
        return idx_pool.stage_table(lanes, row0=row0, n=width)

    # ---- device half --------------------------------------------------------------------------------------------------------------------
    # ---- the 4-slice build (``mesh_slices.MeshSlices.built_unit``): every layer unit is built once per slice (K - 1 throw-away COLLECT passes, then the REAL pass) and this object is SHARED by all of them.
    # The device uploads must be the same call for call in every pass (``UploadMismatch`` otherwise), so a collect pass uploads exactly what the real pass does but never registers a pool / memoizes the score
    # buffer; the real pass keeps the registry and the memo, so a collect pass sees the memo as the real pass of the same unit will (a unit's collect passes run after the real pass of every earlier unit).
    @staticmethod
    def _pass():
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices

        return mesh_slices.current_pass()

    def _event(self, *ev) -> None:
        p = self._pass()
        if p is not None:
            self._replay.setdefault(p, []).append(ev)

    def check_replay(self) -> None:
        """End of the build: every collect pass must have issued the same allocations as the real pass, call for call (a no-op without a replay: one device, host tests)."""
        real = self._replay.get(("build",))
        if real is None:
            return
        for p, log in sorted(self._replay.items()):
            if p == ("build",) or log == real:
                continue
            i = next((i for i, (a, b) in enumerate(zip(log, real)) if a != b), min(len(log), len(real)))
            layer = max(0, sum(1 for e in real[: i + 1] if e[0] == "pool") - 1)
            raise RuntimeError(
                f"paged index: replay pass {p} made {len(log)} allocations, the real pass {len(real)}; first difference at allocation #{i} (QSA layer {layer}): "
                f"{log[i] if i < len(log) else None} vs {real[i] if i < len(real) else None}; a shared PagedIdx must issue the same allocations in every pass of mesh_slices.built_unit"
            )

    def alloc_pool(self, dev, *, memory_config=None):
        """One layer's pool ``[n_pages, 1, 32, 128]`` bf16 TILE, zero filled (the pool starts finite: a NaN under a scorer mask must not exist), constant address.  Called once per QSA chain at build
        (before any trace capture); the chain keeps it as ``chain.idx`` (``chain.idx_flat`` is None).  A collect pass of the 4-slice build uploads the same pool but registers nothing.
        """
        collect = (self._pass() or ("",))[0] == "collect"
        if not collect and len(self.pools) >= self.layers:
            raise RuntimeError(
                f"paged index: {len(self.pools) + 1} pools requested, the model has {self.layers} QSA layers"
            )
        self._event("pool", int(self.n_pages))
        t = ttnn.from_torch(
            torch.zeros(self.n_pages, 1, TILE, DIM).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        )
        if not collect:
            self.pools.append(t)
        return t

    def score_buf(self, dev, lanes: int, width: int):
        """The shared persistent S1 output ``[lanes, 1, 1, width]`` bf16 RM (zero filled: finite), allocated by the first chain at build (before any capture) and reused by every layer.  A collect pass of the
        4-slice build uploads it when the real pass has not yet (and then drops it), reuses the memo otherwise: the same upload sequence as the real pass of that unit.
        """
        key = (int(lanes), int(width))
        collect = (self._pass() or ("",))[0] == "collect"
        self._event("score", key, "memo" if self._score is not None else "upload")
        if self._score is None:
            t = ttnn.from_torch(
                torch.zeros(key[0], 1, 1, key[1]).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if collect:
                return t
            self._score = (key, t)
        if self._score[0] != key:
            raise RuntimeError(f"paged index: score buffer is {self._score[0]}, a chain asked for {key}")
        return self._score[1]

    def tk2(self, dev, lanes: int, width: int):
        """The shared persistent two-stage top-k ``(TopkTwoStage, out [lanes, 1, 1, 512] u32)`` of the S1.v2 decode (``V2_ENV``): created by the first chain at build (before any capture), memoized like ``score_buf``."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.topk_two_stage import TopkTwoStage

        key = (int(lanes), int(width))
        collect = (self._pass() or ("",))[0] == "collect"
        self._event("tk2", key, "memo" if getattr(self, "_tk2", None) is not None else "upload")
        if getattr(self, "_tk2", None) is None:
            obj = TopkTwoStage(dev, width=key[1], users=key[0])
            out = ttnn.from_torch(
                torch.zeros(key[0], 1, 1, 512, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if collect:
                return obj, out
            self._tk2 = (key, obj, out)
        if self._tk2[0] != key:
            raise RuntimeError(f"paged index: TK2 is {self._tk2[0]}, a chain asked for {key}")
        return self._tk2[1], self._tk2[2]

    def attach(self, chain) -> None:
        """Before ``freeze``: the chain's pool must be one of ours (the chain built it through ``alloc_pool``), and it gets the table."""
        if self.frozen:
            raise RuntimeError("paged index: the wiring is fixed after the first round / trace capture")
        if self.table is None:
            raise RuntimeError("paged index: the S1 table must be allocated before a chain is attached")
        if not any(chain.idx is p for p in self.pools):
            raise RuntimeError("paged index: chain.idx is not a pool of this PagedIdx (build the chain with pidx=)")
        chain.pidx = self
        self.chains.append(chain)

    def freeze(self) -> None:
        if self.frozen:
            return
        self.check_replay()  # the 4-slice build: every pass issued the same allocations (raises with the layer / index)
        if self.table is None or len(self.chains) != self.layers or len(self.pools) != self.layers:
            raise RuntimeError(
                f"paged index: freeze needs {self.layers} chains with a pool and the table, got {len(self.chains)} chains / {len(self.pools)} pools"
            )
        self.frozen = True

    def refresh(self) -> bool:
        """Call before every round, OUTSIDE a trace (next to ``BlockMapTable.refresh``): rewrite the device S1 table in place when ``PagedKV.version`` moved."""
        return self.table.refresh() if self.table is not None else False


class IdxTable:
    def __init__(
        self, dev, pidx: PagedIdx, row0: int, rpu: int, block_rows: int, pd=None, pairs=None, memory_config=None
    ):
        """The persistent S1 page table (uint32 ROW_MAJOR ``[1,1,32,table_width]``), one per DEVICE (the pair of a device holds its own pages; ``pd`` / ``pairs`` as ``paged_kv.BlockMapTable``), shared by every
        layer: row ``row0 + k`` = the page row of pool lane k's user ``k // rpu``.  Allocated BEFORE the first trace capture, rewritten in place by ``refresh`` when ``PagedKV.version`` changes.
        """
        paged = pidx.paged
        self.pidx, self.dev, self.row0, self.rpu = pidx, dev, int(row0), int(rpu)
        self.width = table_width(block_rows)
        if self.width < pidx.max_pages:
            raise ValueError(f"table width {self.width} < {pidx.max_pages} logical pages")
        if row0 + paged.pools[0].lanes * rpu > TILE:
            raise ValueError(
                f"{paged.pools[0].lanes} lanes x {rpu} rows from row {row0} do not fit one tile of {TILE} rows"
            )
        if (pd is None) != (pairs is None):
            raise ValueError("pd and pairs go together")
        self.pd, self.pairs, self.mc = (
            pd,
            None if pairs is None else [int(p) for p in pairs],
            memory_config or ttnn.DRAM_MEMORY_CONFIG,
        )
        self.seen = paged.version
        hosts = self.host_tables()
        if pd is None:
            self.table = ttnn.from_torch(
                hosts[0], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=self.mc
            )
        else:
            self.table = pd.upload(hosts, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mc)
        self.uploads = 1
        pidx.table = self

    def host_table(self, pair: int) -> torch.Tensor:
        t = self.pidx.table_rows(pair, rpu=self.rpu, width=self.width, row0=self.row0)
        return torch.from_numpy(t.astype(np.uint32)).reshape(1, 1, TILE, self.width)

    def host_tables(self) -> list:
        if self.pairs is None:
            return [self.host_table(0)]
        made = {p: self.host_table(p) for p in sorted(set(self.pairs))}
        return [made[p] for p in self.pairs]

    def refresh(self) -> bool:
        v = self.pidx.paged.version
        if v == self.seen:
            return False
        hosts = self.host_tables()
        if self.pd is None:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(hosts[0], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.table
            )
        else:
            self.pd.feed(self.pd.hosts(hosts, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), self.table)
        self.seen = v
        self.uploads += 1
        return True

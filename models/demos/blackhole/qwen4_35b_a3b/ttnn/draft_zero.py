# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A12 (D-551), bf16 pool: zero the MTP draft layer's KV pages of a lane at request admission, DEVICE side, through P1's own chunk writer with a zero source (no new kernel).

What is zeroed (``PagedKV.reserve``'s return value + the lane's draft scratch page; static slab: the lane's slot): the pages a request is newly given, so the draft layer (chain 10) starts from the cold-pool state the acceptance
numbers were measured in, not from another request's rows or idle-round garbage.  Shared pages, the scratch / zero pages, other lanes' pages and the devices of the non-owner pair are not touched (the owner-flag blend of
``QsaPrefill._write_kv``: a device with own = 0 reads its rows back and writes them again).  Nothing is zeroed at release.  The zero source is the COLD pool row: zeros, except that the K-split row ``[V | ones | K]`` keeps
its constant-1.0 ones block (``qsa_stock``: ``kv0[..., head_dim:K_COL] = 1.0``).

Program keys: only the two chunk shapes ``CHUNK`` (4096, the serving chunk) and ``PAGE`` (128) are ever used, whatever the request length or the page ids: a range of ``n >= CHUNK`` rows is full chunks plus ONE final chunk that overlaps
the previous one but stays inside the range; a shorter range is one 128-row call per page.  The gather, blend and per-page ``slice_write`` programs are the ones a prompt chunk of the same shape creates (``kv_cols`` and the pool
of chain 10 are those of the trunk chains: ``model_build`` builds all of them with one ``QsaShard`` call).  The source tensor is allocated and freed inside each call (never persistent: nothing to alias a trace); the
owner-flag rows are the persistent ``MeshIO._const`` rows ``LayerPF`` already created at attach (same keys).  Default OFF (``QWEN4_DRAFT_ZERO``).  Not inside a trace: the adapter calls it from ``_bind_and_prefill``, on the
command queue of the prefill and the decode rounds, so it completes before the lane's first round.

Known limit (the same as P1's prefill write, ``blend_rows``): ``new * own + old * keep`` is exact only for FINITE old rows; a stale NaN / inf on an OWNER device survives as NaN (0 * NaN).
"""

from __future__ import annotations

import logging
import os

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.sp4_dev import QSA_MASK_ENV, qsa_own_flags
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import QsaPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, draft_page

ENV = "QWEN4_DRAFT_ZERO"  # 1: zero the draft chain's pages of a lane at admission; default 0 = nothing changes, bit for bit
CHUNK = 4096  # the serving prefill chunk (``entry.attach(chunk=4096)``)
LOG = logging.getLogger("qwen4.draft_zero")


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def plan(first: int, last: int, chunk: int | None = None) -> list[tuple[int, int]]:
    """``[(p0, t)]`` zero calls that cover the rows [first, last) (page multiples) with ``t`` in {chunk, PAGE} only: ``n >= chunk``: full chunks from ``first`` plus, when ``n % chunk``, one final chunk [last - chunk, last)
    (it overlaps the previous chunk and stays inside the range); ``n < chunk``: one PAGE call per page."""
    chunk = CHUNK if chunk is None else chunk
    if first < 0 or last < first or first % PAGE or last % PAGE:
        raise ValueError(f"zero range [{first}, {last}) is not a whole number of {PAGE}-row pages")
    n = last - first
    if n >= chunk:
        out = [(first + i * chunk, chunk) for i in range(n // chunk)]
        if n % chunk:
            out.append((last - chunk, chunk))
        return out
    return [(first + i * PAGE, PAGE) for i in range(n // PAGE)]


class DraftPageRows:
    """The row map of the draft scratch pages as ``QsaPrefill._write_kv`` wants it: pair-local user u, logical positions [0, PAGE) -> page ``draft_page(u)`` (== ``PagedRows.scratch``)."""

    paged = True

    def __init__(self, lanes: int):
        self.lanes = int(lanes)

    def _user(self, user) -> int:
        u = int(user)
        if not 0 <= u < self.lanes:
            raise ValueError(f"draft scratch page of user {u} outside 0..{self.lanes - 1}")
        return u

    def rows(self, user, pos):
        pos = np.asarray(pos, dtype=np.int64)
        if ((pos < 0) | (pos >= PAGE)).any():
            raise ValueError(f"draft scratch page rows are positions [0, {PAGE}), got {pos.min()}..{pos.max()}")
        return draft_page(self._user(user)) * PAGE + pos

    def segments(self, user, p0, t):
        if p0 != 0 or t != PAGE:
            raise ValueError(f"the draft scratch page is written whole: (p0, t) = (0, {PAGE}), got ({p0}, {t})")
        return [(0, PAGE, draft_page(self._user(user)) * PAGE)]


class _Writer:
    """What ``QsaPrefill._write_kv`` reads of its ``self`` (the borrowed methods are the P1 ones, byte for byte): the mesh, the chain's pool layout (``s``), the row map and the owner-flag mask."""

    _check_rm = QsaPrefill._check_rm
    _gather_rows = QsaPrefill._gather_rows
    _write_kv = QsaPrefill._write_kv

    def __init__(self, dev, chain, rm, write_mask):
        self.dev, self.s, self.rm, self.write_mask = dev, chain.s, rm, write_mask


def draft_chain(model):
    """The MTP draft layer's QSA chain = the last QSA mixer (``g1_dev_v2.qsa_chains``)."""
    return [layer.mix for layer in [*model.layers, model.draft.layer] if layer.kind == "qsa"][-1].chain


class DraftZero:
    def __new__(cls, model, io, lanes_per_pair: int | None = None):
        """The pool format of the draft chain picks the writer (D-621, the shipped pool is raw fp8 e4m3): bf16 = this class (P1's chunk writer); e4m3 = ``draft_zero_e4m3.DraftZeroE4M3`` (W2 ``kv_quant_rows`` with a zero
        source), same interface.  A chain without a ``layout`` predates P2: bf16."""
        if cls is DraftZero and getattr(getattr(draft_chain(model), "layout", None), "fmt", "bf16") == "e4m3":
            from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero_e4m3

            cls = draft_zero_e4m3.DraftZeroE4M3
        return super().__new__(cls)

    def __init__(self, model, io, lanes_per_pair: int | None = None):
        """``model`` = the ``MtpV2Model`` (its draft layer's QSA chain is the pool zeroed), ``io`` = the prefill's ``MeshIO`` (mesh, chips, the persistent owner-flag rows).  ``lanes_per_pair``: pair-local users of the
        static slab layout (the paged layout takes them from ``PagedKV.where``); default = the SlotTable's ``lanes / 2``.
        """
        self.io, self.dev, self.chips = io, io.mesh, tuple(io.chips)
        self.chain = draft_chain(model)
        self.paged = getattr(model, "paged", None)
        self.wd, self.hd = int(self.chain.kv_cols), int(self.chain.s.head_dim)
        if self.wd != 2 * self.hd and self.wd != ksp.KV_WIDTH:
            raise ValueError(
                f"draft chain row is {self.wd} wide: neither [V | K] ({2 * self.hd}) nor K-split ({ksp.KV_WIDTH})"
            )
        self.lpp = int(lanes_per_pair) if lanes_per_pair else None
        self.calls = self.rows_zeroed = 0
        self._host: dict[int, torch.Tensor] = {}

    # ---------------------------------------------------------------------------------------------------------- owner flags
    def _mask(self, pair: int):
        """``{width: (own, keep)}`` of the users of ``pair``, the persistent rows ``LayerPF._flag_rows`` keys (same keys: width == the trunk's ``kv_cols`` finds them already created at attach); None = every device is an owner."""
        flags = qsa_own_flags(os.environ.get(QSA_MASK_ENV, "auto"), self.chips, pair)
        if flags is None:
            if self.paged is not None or len({c // 2 for c in self.chips}) > 1:
                raise ValueError(
                    f"draft zero needs the QSA owner-flag blend (write mask): {QSA_MASK_ENV}={os.environ.get(QSA_MASK_ENV, 'auto')!r} gave none (0, or a mesh of one pair), and the pool of a lane lives on ONE pair"
                )
            return None
        key = tuple(flags)
        return {
            self.wd: (
                self.io.scalar_row(flags, ("own", key), self.wd),
                self.io.scalar_row([1.0 - f for f in flags], ("keep", key), self.wd),
            )
        }

    def warm(self, pairs=(0, 1)) -> int:
        """Create the owner-flag rows of both pairs NOW (``MeshIO._const`` is persistent: before any trace capture).  -> the number of rows this call added (0 when the draft chain's width is the trunk's: they exist from ``warm_consts``)."""
        before = len(self.io._const)
        for pair in pairs:
            self._mask(pair)
        added = len(self.io._const) - before
        LOG.info("draft zero: %d new persistent flag rows (width %d)", added, self.wd)
        return added

    # ---------------------------------------------------------------------------------------------------------- the zero
    def _source(self, t: int):
        """[1, 1, t, wd] bf16 RM on the mesh = ``t`` cold pool rows (zeros; the K-split ones block 1.0).  A fresh device tensor per call: ``_write_kv`` frees it (blend path), nothing persistent."""
        h = self._host.get(t)
        if h is None:
            h = torch.zeros(1, 1, t, self.wd, dtype=torch.bfloat16)
            if self.wd != 2 * self.hd:  # K-split row [V | ones | K]
                h[..., self.hd : ksp.K_COL] = 1.0
            self._host[t] = h
        return ttnn.from_torch(
            h, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def _zero_range(self, rm, mask, user: int, first: int, last: int) -> int:
        w = _Writer(self.dev, self.chain, rm, mask)
        for p0, t in plan(first, last):
            r = w._write_kv(self._source(t), self.chain, user, p0, t, self.wd)
            ttnn.deallocate(r)
            self.calls += 1
        return last - first

    def zero_lane(self, lane: int, new) -> int:
        """Zero the draft chain's pages of the request admitted on ``lane``.  Paged: ``new`` = the page ids ``PagedKV.reserve`` just returned (their logical range is the end of the lane's mapped pages) + the lane's draft scratch page.
        Static slab (``self.paged`` None; ``new`` ignored): the lane's whole slot.  -> rows zeroed."""
        pg = self.paged
        if pg is None:
            if not self.lpp:
                raise ValueError("static layout: lanes_per_pair is needed")
            pair, user = divmod(int(lane), self.lpp)
            n = self._zero_range(None, self._mask(pair), user, 0, int(self.chain.s.ctx))
        else:
            pair, user = pg.where(lane)
            pool, mask, n = pg.pools[pair], self._mask(pair), 0
            new = [int(p) for p in new]
            if new:
                m1 = int(pool.mapped[user])
                m0 = m1 - len(new)
                if m0 < 0 or [int(p) for p in pool.table[user, m0:m1]] != new:
                    raise RuntimeError(
                        f"draft zero: pages {new} are not the end of lane {lane}'s mapped pages {pool.table[user, : pool.mapped[user]].tolist()}"
                    )
                n += self._zero_range(pg.rowmaps[pair], mask, user, m0 * PAGE, m1 * PAGE)
            n += self._zero_range(DraftPageRows(pool.lanes), mask, user, 0, PAGE)
        self.rows_zeroed += n
        return n

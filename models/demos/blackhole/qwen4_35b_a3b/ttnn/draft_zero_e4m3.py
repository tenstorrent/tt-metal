# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A12 (D-551), raw fp8_e4m3 pool (D-621: the shipped pool): zero the MTP draft layer's KV pages of a lane at request admission with the e4m3 PREFILL row writer W2 ``kv_quant_rows`` and a ZERO source (no new kernel).

Selected by ``draft_zero.DraftZero.__new__`` from the draft chain's ``layout.fmt`` (no env var of its own: ``QWEN4_DRAFT_ZERO`` stays the only switch, default off); same interface (``warm``, ``zero_lane``), the paged ``zero_lane`` of
``DraftZero`` is inherited unchanged: the zero set is the pages ``PagedKV.reserve`` returned (checked to be the end of the lane's mapped pages) + the lane's draft scratch page ``draft_page(user)``, nothing at release.

How, per call (``tp = CHUNK = 4096``, the serving prefill chunk and the largest W2 chunk): ``kv_quant_rows(zero_src, ids, pool, t_real=t, lane=user)`` with ``zero_src`` = ONE persistent ``[1, 1, 4096, 512]`` bf16 ROW_MAJOR DRAM tensor of
zeros (allocated here at attach, never inside a trace; quantizing bf16 0.0 gives 0x00; the K-split ones block 0x38 and its pad are written by the kernel) and ``ids`` = ``kv_ids.write_ids`` per device, uploaded for the call and freed
after it: the OWNER pair's devices carry the real pool rows of positions ``[p0, p0 + t)`` (the pad rows ``[t, 4096)`` on page 0), the NON-owner pair's devices every id on page 0 (the scratch page: nobody reads it as KV).  So the only
bytes that change are the zero set on the owner pair and cold-row bytes on page 0; the zero page (page 1), shared pages and other lanes' pages are never in an id vector.  Calls per admission: ``ceil(rows / 4096)`` + 1 (the draft page).

Program key: W2's program hashes on (core set = ``cores_for(tp)``, pool row width C, flag build, tensor layouts); ``t_real`` / ``lane`` / the ids / every buffer address are runtime.  Only ``tp = 4096``, no flag: ONE program per pool
width, the one a full prefill chunk of that pool uses; never a key on n or a page id.

e4m3 has NO static form here: W2 sends the padded rows and the non-owner devices to page 0, which is the scratch page only in the paged layout (in the static slab it is lane 0's first rows).  The refusals: a model without ``paged``,
a pool the W2 gate does not allow (``kv_pool.READY['prefill']``), no owner flags.  The NaN flag build is not used (``flag=None``).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_gather_plan as gp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_ids, kv_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows as kqr
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows_plan as wp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft_zero import CHUNK, DraftPageRows, DraftZero, draft_chain
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.sp4_dev import QSA_MASK_ENV, qsa_own_flags
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import SCRATCH


class _DraftRows(DraftPageRows):
    """``DraftPageRows`` as ``kv_ids.write_ids`` sees it.  Its check (i) forbids a W2 id on a draft page (only the decode writer writes one); this zero is the one other legitimate writer, so the pool it reports reserves the
    scratch page alone.  Every other check stays: owner ids are exactly ``rows()``, pad rows page 0, distinct, below the pool rows, non-owner ids page 0.
    """

    pool = SimpleNamespace(reserved=SCRATCH + 1)


class DraftZeroE4M3(DraftZero):
    def __init__(self, model, io, lanes_per_pair: int | None = None):
        """Not ``DraftZero.__init__`` (its row-width check is the bf16 one).  ``lanes_per_pair`` is the static slab's (unused: there is no static form)."""
        self.io, self.dev, self.chips = io, io.mesh, tuple(io.chips)
        self.chain = draft_chain(model)
        self.layout = self.chain.layout
        if self.layout.fmt != "e4m3":
            raise ValueError(f"draft zero (e4m3) on a {self.layout.fmt} pool")
        kv_pool.check_ready(
            self.layout, "prefill"
        )  # the W2 gate of the pool: the prefill writer of this pool must be allowed
        self.paged = getattr(model, "paged", None)
        if self.paged is None:
            raise ValueError(
                "draft zero (e4m3) needs the paged pool: W2 sends padded rows and non-owner devices to page 0, the scratch page only in the paged layout (static slab: lane 0's first rows)"
            )
        self.wd, self.hd = int(self.chain.kv_cols), int(self.layout.head_dim)
        if self.wd != wp.check_pool_row_bytes(self.layout.row_bytes) or 2 * self.hd != wp.SRC_COLS:
            raise ValueError(f"draft chain row {self.wd} wide, head_dim {self.hd}: not a W2 pool row")
        self.lpp = int(lanes_per_pair) if lanes_per_pair else None
        self.calls = self.rows_zeroed = 0
        if io.captured():
            persist_guard.late("DraftZeroE4M3.zero_src", (CHUNK, wp.SRC_COLS))
        self.zero_src = io.rep(  # persistent: allocated at attach, before any trace capture; never written, never freed
            torch.zeros(1, 1, CHUNK, wp.SRC_COLS, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT
        )

    def _mask(self, pair: int) -> list[bool]:
        """Per-device 'owns this lane's pool' flags of ``pair`` (as the P1 prefill's blend): they become the id vectors (``kv_ids``), no flag rows."""
        flags = qsa_own_flags(os.environ.get(QSA_MASK_ENV, "auto"), self.chips, pair)
        if flags is None:
            raise ValueError(
                f"draft zero needs the owner flags: {QSA_MASK_ENV}={os.environ.get(QSA_MASK_ENV, 'auto')!r} gave none (0, or a mesh of one pair), and the pool of a lane lives on ONE pair"
            )
        return [bool(f) for f in flags]

    def warm(self, pairs=(0, 1)) -> int:
        """Nothing to create (the zero source exists since ``__init__``, ownership is in the ids); checks the owner flags of both pairs now.  -> 0 new persistent rows."""
        for pair in pairs:
            self._mask(pair)
        return 0

    def _zero_range(self, rm, own, user: int, first: int, last: int) -> int:
        if isinstance(rm, DraftPageRows):
            rm = _DraftRows(rm.lanes)
        n_rows = int(self.chain.kv.shape[2])
        for p0 in range(first, last, CHUNK):
            t = min(CHUNK, last - p0)
            ids = kv_ids.write_ids(rm, own, user, p0, t, CHUNK, n_rows)
            host = []
            for v in ids:  # [1, 1, ceil(tp / 256), 256] u32: the tail of the last ids page stays row 0, a VALID id
                pages = np.zeros(gp.id_pages(CHUNK) * gp.ID_PAGE, dtype=np.int64)
                pages[:CHUNK] = v
                host.append(torch.from_numpy(pages).reshape(1, 1, -1, gp.ID_PAGE))
            dev_ids = self.io.shards(host, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            try:
                kqr.kv_quant_rows(self.zero_src, dev_ids, self.chain.kv, t_real=t, lane=user)
            finally:
                ttnn.deallocate(dev_ids)
            self.calls += 1
        return last - first

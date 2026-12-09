# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Work split, L1 budget, argument guards and the barrier protocol of the e4m3 PREFILL row writer W2 (``kv_quant_rows``, P2 M3; design: b5-model ``p2/P2_M3_R1_DESIGN_v3.md`` s2b, s3, s4; v2 + the audit-v2 changes) as a numpy MODEL of the kernel's loops.  numpy only.

W2 writes ``tp`` source rows (``[tp, 512]`` bf16 ROW_MAJOR, page = one 1,024 B row ``[V 256 | K 256]``) as e4m3 pool rows (512 B plain / 576 B K-split) to the pool pages named by the per-device ids ``[tp]``
(``kv_ids.write_ids``: owner devices the page-table rows, padded rows ``[t_real, tp)`` and non-owner devices page 0).  Cores take contiguous row ranges (``kv_gather_plan.core_ranges``); a core works in batches of 8 rows
(``slots``) over a double-buffered SOURCE ring, quantizes each batch in program order into ONE staging slot (``kv_quant.h`` ``write_row_rm``, the header audited in M3-1) and writes it to the pool.  ``core_trace`` is the
per-core op list WITH its NoC barriers, checked by ``tests/noc_event_sim.py`` (static hazards + random completion order).  The flag page (word 0 = a non-zero NaN count, words 1..15 = 0) is one whole 64 B write to page ``lane``, issued only by a core whose first row id is NOT on the scratch page 0: ``lane`` is ONE mesh-wide runtime
argument (the pair-local lane of the owner pair), so on the other pair's chips (ids all on page 0) it would address another live request's flag page (audit F-11); the per-device ids already tell the two apart.
"""

from __future__ import annotations

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_gather_plan import (
    ALIGN,
    BATCH,
    ID_BUFFERS,
    ID_PAGE,
    blocks,
    check_ids_shape,
    check_row_bytes,
    core_ranges,
    cores_for,
    slots,
)

SRC_COLS = 512  # bf16 [V 256 | K 256]
SRC_BYTES = (
    SRC_COLS * 2
)  # one source page: 1,024 B (a multiple of 64: the DRAM read and the L1 slot stay on the 64 B grid)
SRC_SLOTS = 2  # source ring slots (the next batch is read while the current one is quantized)
MAX_TP = 4096  # the largest chunk (a tile / SDPA chunk width, ``_pad_rows``)
N_LANES = 32  # flag pages
FLAG_PAGE_BYTES = 64  # one lane's flag page (word 0 = count)
POOL_ROW_BYTES = (512, 576)  # e4m3 plain [V|K] / K-split [V | ones 0x38 | K | pad 0]
L1_SLACK = 4 * ALIGN  # one 64 B alignment slack per circular buffer (ids, source ring, staging, flag page)

__all__ = ["core_ranges", "cores_for", "blocks", "slots", "check_ids_shape"]


def check_pool_row_bytes(row_bytes) -> int:
    """The e4m3 pool row width: 512 (plain) or 576 (K-split), and a multiple of 64 (the staging row is 16 B-aligned at least, its DRAM page 64 B-aligned)."""
    c = check_row_bytes(row_bytes)
    if c not in POOL_ROW_BYTES:
        raise ValueError(f"row_bytes {c}: W2 writes e4m3 pool rows of {POOL_ROW_BYTES} bytes")
    return c


def check_args(tp, t_real, lane) -> tuple[int, int, int]:
    """Runtime-arg guards (host AND kernel): ``1 <= t_real <= tp <= MAX_TP`` and ``0 <= lane < 32``; the lane is the pair-local lane AFTER the admission relabel."""
    for name, v in (("tp", tp), ("t_real", t_real), ("lane", lane)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} {v!r}: not an integer")
    if not 1 <= t_real <= tp <= MAX_TP:
        raise ValueError(f"t_real {t_real}, tp {tp}: need 1 <= t_real <= tp <= {MAX_TP}")
    if not 0 <= lane < N_LANES:
        raise ValueError(f"lane {lane}: need 0 <= lane < {N_LANES}")
    return int(tp), int(t_real), int(lane)


def l1_bytes(row_bytes: int) -> int:
    """L1 of one core: source ring + ONE staging slot + the ids pages + the flag page + the four 64 B alignment slacks (independent of ``tp``)."""
    return (
        SRC_SLOTS * BATCH * SRC_BYTES
        + BATCH * check_pool_row_bytes(row_bytes)
        + ID_BUFFERS * ID_PAGE * 4
        + FLAG_PAGE_BYTES
        + L1_SLACK
    )


def scratch_bytes(row_bytes: int) -> int:
    """The bytes the kernel carves out of its ONE scratch region (source ring | staging | ids buffers | flag page, every base a multiple of 64); ``l1_bytes`` adds the alignment slack on top."""
    return (
        SRC_SLOTS * BATCH * SRC_BYTES
        + BATCH * check_pool_row_bytes(row_bytes)
        + ID_BUFFERS * ID_PAGE * 4
        + FLAG_PAGE_BYTES
    )


def scratch_pages(row_bytes: int) -> int:
    """Pages of 64 B of the scratch circular buffer the host allocates: the region plus ONE page of slack for the 64 B-aligned base (the kernel's ``KQ_SCRATCH_PAGES``)."""
    return scratch_bytes(row_bytes) // ALIGN + 1


def core_trace(lo: int, hi: int, n_id_pages: int, *, flag: bool = False, lane: int = 0) -> list[tuple]:
    """The op list of ONE core for the source rows ``[lo, hi)`` with its NoC barriers: design v2 s2b verbatim (ops: see ``tests/noc_event_sim.py``).  An empty range is an empty trace (no flag, no barrier).
    Per batch ``k``: ``rbar`` (S(k) landed; k >= 1), S(k+1), ``wbar`` (W(k-1) acked so the staging slot is free; k >= 1), quant(k), W(k) with the ids dereferenced AT ISSUE, and, after the FIRST write of a block, the ids
    prefetch of the next block into the other buffer (landed by the next ``rbar``; the buffer it overwrites was last dereferenced by the previous block's last write, issued in an earlier iteration).  After the loop the
    flag page write (flag build only, only if the core is an OWNER core (its first row id is not on the scratch page 0) and counted a NaN) and the final ``wbar`` that acks every row and flag write.
    """
    if lo >= hi:
        return []
    bl = blocks(lo, hi)
    for p, _, _ in bl:
        if p >= n_id_pages:
            raise ValueError(f"ids page {p} >= n_id_pages {n_id_pages}")
    sl = [(bi, a, b) for bi, (_, r0, r1) in enumerate(bl) for a, b in slots(r0, r1)]
    first = {}
    for k, (bi, _, _) in enumerate(sl):
        first.setdefault(bi, k)

    def src_reads(k):
        _, a, b = sl[k]
        return [("read_src", k & 1, j, a + j) for j in range(b - a)]

    tr = [("ids_read", 0, bl[0][0])] + src_reads(0) + [("rbar",)]
    if (
        flag
    ):  # per-device gate (design v3 s4, audit F-11): the first row id of the core, read once ids block 0 has landed
        tr.append(("own_latch", 0, lo - bl[0][0] * ID_PAGE))
    for k, (bi, a, b) in enumerate(sl):
        if k >= 1:
            tr.append(("rbar",))
        if k + 1 < len(sl):
            tr += src_reads(k + 1)
        if k >= 1:
            tr.append(("wbar",))
        tr.append(("quant", k & 1, a, b - a))
        tr += [("write_pool", j, bi & 1, a + j - bl[bi][0] * ID_PAGE) for j in range(b - a)]
        if first[bi] == k and bi + 1 < len(bl):
            tr.append(("ids_read", (bi + 1) & 1, bl[bi + 1][0]))
    if flag:
        tr.append(("flag_write_if_nan", lane))
    tr.append(("wbar",))
    return tr

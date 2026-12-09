# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Work split, id-page layout and L1 budget of the history reader R1 (``kv_gather_rows``, P2 M3; design: b5-model ``p2/P2_M3_R1_DESIGN_v1.md``) as a numpy MODEL of the kernel's loops.  numpy only.

R1 is a byte copy: ``out[i] = pool[ids[i]]`` for i in [0, lk), FP8 row-major pool rows of 512 / 576 B (one page each) into a fresh ``[1, 1, lk, cols]`` FP8 tensor.  The ids are a uint32 row-major tensor
``[1, 1, n_id_pages, ID_PAGE]`` (1 KB pages, ``kv_ids.read_ids`` zero-padded at the end to a whole page).  Cores get contiguous row ranges (``core_ranges``); a core walks its range one ids page at a time
(``blocks``: one NoC read of 1 KB, never a read past the ids of its range) and moves the rows of that page in ring slots of ``BATCH`` rows (``slots``): read the slot's pool rows (page ``ids[i]``), barrier, write the slot to
out rows ``i`` ; the two slots alternate so the next slot's reads overlap the previous slot's writes.  ``gather_model`` runs exactly these loops, so the kernel's coverage (every out row written exactly once, no id
read outside the range, the partial last slot and the last partial ids page, empty cores) is tested at L1 without a device; the device kernel must reproduce ``gather_model`` and the ttsim rungs R1-R4 check it.
"""

from __future__ import annotations

import numpy as np

ID_PAGE = 256  # ids per page of the ids tensor (uint32: 1 KB, a multiple of the 64 B NoC / DRAM alignment)
BATCH = 8  # rows per ring slot
SLOTS = 2  # ring slots (double buffering)
ID_BUFFERS = 2  # ids pages in L1 (the next page is read while the current one is worked on)


def id_pages(lk: int) -> int:
    return -(-lk // ID_PAGE)


def core_ranges(lk: int, cores: int) -> list[tuple[int, int]]:
    """Contiguous ``[lo, hi)`` row ranges of the cores: the first ``lk % cores`` cores take one row more; with more cores than rows the last cores get empty ranges (they still run, and do nothing)."""
    if lk <= 0 or cores <= 0:
        raise ValueError(f"core_ranges({lk}, {cores})")
    base, extra = divmod(lk, cores)
    out, lo = [], 0
    for c in range(cores):
        hi = lo + base + (1 if c < extra else 0)
        out.append((lo, hi))
        lo = hi
    return out


def blocks(lo: int, hi: int) -> list[tuple[int, int, int]]:
    """``(ids_page, r0, r1)``: the rows ``[r0, r1)`` of ``[lo, hi)`` whose ids live in page ``ids_page`` (a block never crosses an ids page)."""
    out, r = [], lo
    while r < hi:
        p = r // ID_PAGE
        end = min(hi, (p + 1) * ID_PAGE)
        out.append((p, r, end))
        r = end
    return out


def slots(r0: int, r1: int) -> list[tuple[int, int]]:
    """``[a, b)`` batches of at most ``BATCH`` rows covering ``[r0, r1)`` (the last one is partial)."""
    return [(a, min(a + BATCH, r1)) for a in range(r0, r1, BATCH)]


def l1_bytes(row_bytes: int) -> int:
    """L1 of one core: the ids pages + the row ring (independent of ``lk``)."""
    return ID_BUFFERS * ID_PAGE * 4 + SLOTS * BATCH * row_bytes


def ids_tensor_bytes(lk: int) -> int:
    return id_pages(lk) * ID_PAGE * 4


def out_bytes(lk: int, row_bytes: int) -> int:
    return lk * row_bytes


def gather_model(pool: np.ndarray, ids: np.ndarray, cores: int, pad_id: int = 2**32 - 1):
    """The kernel's loops on numpy: returns ``(out [lk, cols], writes [lk])``; ``ids`` is the uint32 ``[lk]`` vector, padded to whole ids pages with ``pad_id`` (an id nobody may dereference: the model
    indexes the pool with it only if a loop reads past its range, which raises)."""
    lk = len(ids)
    pages = np.full(id_pages(lk) * ID_PAGE, pad_id, dtype=np.uint64)
    pages[:lk] = ids
    pages = pages.reshape(-1, ID_PAGE)
    out = np.full((lk, pool.shape[1]), 0xEE, dtype=pool.dtype)  # poison: a row nobody wrote stays 0xEE
    writes = np.zeros(lk, dtype=np.int64)
    for lo, hi in core_ranges(lk, cores):
        for p, r0, r1 in blocks(lo, hi):
            page = pages[p]
            for a, b in slots(r0, r1):
                got = [
                    pool[int(page[i - p * ID_PAGE])] for i in range(a, b)
                ]  # reads of the slot (a pad id raises IndexError)
                for i, row in zip(range(a, b), got):  # writes of the slot
                    out[i] = row
                    writes[i] += 1
    return out, writes

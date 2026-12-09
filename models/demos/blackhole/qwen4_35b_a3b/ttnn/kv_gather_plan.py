# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Work split, id-page layout, L1 budget and the barrier protocol of the history reader R1 (``kv_gather_rows``, P2 M3; design: b5-model ``p2/P2_M3_R1_DESIGN_v2.md`` s2 (v1 s3 for the data flow); R1 is CONDITIONAL on the
coordinator's decision (a)) as a numpy MODEL of the kernel's loops.  ``gather_model`` is the untimed data flow; ``core_trace`` is the per-core op list WITH its NoC barriers (design v2 s2), checked by
``tests/noc_event_sim.py`` (static hazards + random completion order).  numpy only.

**This file is kept whatever happens to R1 (audit F-16)**: ``core_ranges`` / ``blocks`` / ``slots`` / ``cores_for`` / ``check_row_bytes`` / ``check_ids_shape`` and the ``ID_PAGE`` / ``BATCH`` / ``ID_BUFFERS`` constants are the shared
primitives of the unconditional W2 plan (``kv_quant_rows_plan.py`` imports them); only ``gather_model``, ``core_trace``, ``l1_bytes``, ``out_bytes``, ``check_lk``, ``MAX_LK`` and ``SLOTS`` are R1's.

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
MAX_LK = 16_384  # the dense composite's ceiling at the 16K tier (BLK_COLS 4096 x 4 tokens): the only consumer of R1 (``p2/P2_R1_SCOPE_RECONCILIATION_v1.md``); the model sweeps go beyond it, the host wrapper must not
ALIGN = 64  # BH DRAM reads are 64 B aligned (NOC_DRAM_READ_ALIGNMENT_BYTES) and a page stride is ``align(page_size, 64)``: a row must be a whole number of 64 B units
L1_SLACK = (
    2 * ALIGN
)  # one 64 B alignment slack per circular buffer (ids, ring): CB bases are only 16 B aligned, the kernel aligns the base UP to 64 B


def check_row_bytes(row_bytes) -> int:
    """The row width ``C`` of the pool: a positive multiple of 64 (512 / 576 shipped, 320 / 384 the bfp4 family); anything else would put ring rows or DRAM pages off the 64 B grid (audit F-2)."""
    if (
        isinstance(row_bytes, bool)
        or not isinstance(row_bytes, (int, np.integer))
        or row_bytes <= 0
        or row_bytes % ALIGN
    ):
        raise ValueError(
            f"row_bytes {row_bytes!r}: must be a positive multiple of {ALIGN} (a 64 B-aligned DRAM page per row)"
        )
    return int(row_bytes)


GRID = 110  # [E] worker cores of one Blackhole chip used by the data-movement programs (design v2 s2: ``cores = min(GRID, ceil(rows / 32))``, every core >= 4 slots)


def cores_for(rows: int, grid: int = GRID) -> int:
    """How many cores a ``rows``-row gather / scatter uses: enough work (>= 32 rows) per core to amortize the prologue, never more than the grid."""
    if rows <= 0 or grid <= 0:
        raise ValueError(f"cores_for({rows}, {grid})")
    return min(grid, -(-rows // 32))


def check_lk(lk) -> int:
    """The HOST wrapper's bound: ``1 <= lk <= MAX_LK`` (the plan sweeps call the model with larger ``lk`` on purpose)."""
    if isinstance(lk, bool) or not isinstance(lk, (int, np.integer)) or not 1 <= lk <= MAX_LK:
        raise ValueError(f"lk {lk!r}: R1 serves 1 .. {MAX_LK} history rows")
    return int(lk)


def id_pages(lk: int) -> int:
    return -(-lk // ID_PAGE)


def check_ids_shape(shape, rows: int) -> tuple:
    """Layout guard of the per-device ids tensor of BOTH kernels (audit F-15c): uint32 ROW_MAJOR ``[1, 1, ceil(rows / ID_PAGE), ID_PAGE]``, i.e. one 1 KB page per 256 ids, the tail of the last page filled with a VALID id (row 0).
    The kernels read whole 1 KB pages; a row-major ``[rows]`` tensor is ONE page of ``4 * rows`` bytes and would be read as garbage.
    """
    want = (1, 1, id_pages(rows), ID_PAGE)
    if tuple(shape) != want:
        raise ValueError(
            f"ids tensor shape {tuple(shape)}: want {want} (1 KB pages of {ID_PAGE} uint32 ids for {rows} rows)"
        )
    return want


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
        if len(out) > hi - lo:  # a loop that does not advance must fail, not hang (audit N-6)
            raise RuntimeError(f"blocks({lo}, {hi}) does not advance")
        p = r // ID_PAGE
        end = min(hi, (p + 1) * ID_PAGE)
        out.append((p, r, end))
        r = end
    return out


def slots(r0: int, r1: int) -> list[tuple[int, int]]:
    """``[a, b)`` batches of at most ``BATCH`` rows covering ``[r0, r1)`` (the last one is partial)."""
    return [(a, min(a + BATCH, r1)) for a in range(r0, r1, BATCH)]


def l1_bytes(row_bytes: int) -> int:
    """L1 of one core: the ids pages + the row ring + the two 64 B alignment slacks (independent of ``lk``)."""
    return ID_BUFFERS * ID_PAGE * 4 + SLOTS * BATCH * check_row_bytes(row_bytes) + L1_SLACK


def ids_tensor_bytes(lk: int) -> int:
    return id_pages(lk) * ID_PAGE * 4


def out_bytes(lk: int, row_bytes: int) -> int:
    return lk * check_row_bytes(row_bytes)


def gather_model(pool: np.ndarray, ids: np.ndarray, cores: int, pad_id: int = 2**32 - 1):
    """The kernel's loops on numpy: returns ``(out [lk, cols], writes [lk])``; ``ids`` is the uint32 ``[lk]`` vector, padded to whole ids pages with ``pad_id`` (an id nobody may dereference: the model
    indexes the pool with it only if a loop reads past its range, which raises)."""
    lk = len(ids)
    check_row_bytes(pool.shape[1])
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


def core_trace(lo: int, hi: int, n_id_pages: int) -> list[tuple]:
    """The op list of ONE core for the rows ``[lo, hi)`` with its NoC barriers: design v2 s2 verbatim (ops: see ``tests/noc_event_sim.py``).  An empty range is an empty trace.
    Order per slot ``k``: ``rbar`` (R(k) and any ids prefetch landed), ``wbar`` (W(k-1) acked, so slot ``(k+1) & 1`` is free; k >= 1), W(k), R(k+1); the ids page of block ``c + 1`` is read right after the
    FIRST read of block ``c`` into the other ids buffer (landed by the next ``rbar``, and the buffer it overwrites was last dereferenced by block ``c - 1``'s reads); the last op is ``wbar``.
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

    def reads(k):
        bi, a, b = sl[k]
        return [("read_pool", k & 1, j, bi & 1, a + j - bl[bi][0] * ID_PAGE) for j in range(b - a)]

    tr = [("ids_read", 0, bl[0][0]), ("rbar",)] + reads(0)
    if len(bl) > 1:
        tr.append(("ids_read", 1, bl[1][0]))
    for k, (_, a, b) in enumerate(sl):
        tr.append(("rbar",))
        if k >= 1:
            tr.append(("wbar",))
        tr += [("write_out", k & 1, j, a + j) for j in range(b - a)]
        if k + 1 < len(sl):
            tr += reads(k + 1)
            nbi = sl[k + 1][0]
            if first[nbi] == k + 1 and nbi + 1 < len(bl):
                tr.append(("ids_read", (nbi + 1) & 1, bl[nbi + 1][0]))
    tr.append(("wbar",))
    return tr

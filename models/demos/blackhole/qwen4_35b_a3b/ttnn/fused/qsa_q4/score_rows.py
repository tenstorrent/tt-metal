# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-759 / K-D D-713 lever 3, DFLASH2_PLAN section 9): the MULTI-ROW paged index scorer, default off (``QWEN4_QSA_SCORE_ROWS=1`` is read by the caller, ``score_rows_enabled``).

``index_score_rows_paged`` = ``qsa_q4.index_score_paged(lane_bound=True)`` (S1.v2) with the work item (USER, band) instead of (lane, band): the ``rows`` consecutive lanes ``u * rows + r`` of user u (the W query rows of one
verify round, lane = user * rows + row) are scored by ONE pass over the user's pooled keys.  The query tile holds ``rows * heads`` live rows (row r * heads + h = index head h of lane (u, r)), the w tile is block diagonal
(row r, column r * heads + h = head weight h), so the unchanged S1.v2 compute kernel gives ``out`` row r = the head-weighted scores of lane (u, r).  The key stream is read ``users`` times, not ``users * rows`` times: the
shareable part (1.4 of 2.4 us per Ktok per lane-row, K-D D-713) of the depth term, m = 1.96 instead of 4.0 at W = 8 with the unshared TK2 selection.  Every row is masked with its OWN ``valid_rows`` (rows of one user differ by
< rows tokens: one block at most): the item scores the MAX of the rows' live chunks, a row's columns at or beyond its own bound are the finite NEG, so the consumer sees exactly what S1.v2 gives it (columns beyond a SHORT
row's own last live chunk but inside the user's max are NEG instead of untouched: every consumer bounds by valid_rows).  All lanes of a user must map the SAME pool pages (the page table row of the user's first lane is read).

Shapes as ``index_score_paged`` with ``lanes = users * rows``: iqr [1, H, 32, 128] bf16 TILE (rows ``row0 .. row0 + lanes``), gate [1, 1, 32, H], pool [P, 1, 32, 128], table uint32 RM [1, 1, >= row0 + lanes, N],
valid_rows [lanes, 1] uint32 RM, out [lanes * segments, 1, 1, W / segments] bf16 RM.  ``rows * H <= 32`` (the query tile), ``rows <= 16``.
"""
from __future__ import annotations

import os

from .. import program as fp
from .. import qsa_block as qb
from . import IDX_SCORE_FIDELITY, IDX_SCORE_KC, IDX_SCORE_LANE_COMPUTE, s1_plan

ENV = "QWEN4_QSA_SCORE_ROWS"
IDX_SCORE_ROWS_READER = fp.kernel_source("qsa_q4", "idx_score_rows_reader.cpp")
IDX_SCORE_ROWS_WRITER = fp.kernel_source("qsa_q4", "idx_score_rows_writer.cpp")


def score_rows_enabled(env=None) -> bool:
    """``QWEN4_QSA_SCORE_ROWS`` 0 | 1 (default 0)."""
    raw = str((os.environ if env is None else env).get(ENV, "")).strip().lower()
    mode = {"": False, "0": False, "off": False, "1": True, "on": True}.get(raw)
    if mode is None:
        raise ValueError(f"{ENV} must be 0 or 1, got {raw!r}")
    return mode


def rows_plan(users: int, rows: int, total_chunks: int, cores: int, valid=None, kc: int = IDX_SCORE_KC) -> dict:
    """The work of ``index_score_rows_paged`` (pure python, mirrors the kernels): item (user u, band) = ``u * n_bands + band`` goes to core ``item % n_cores``; user u scores ``live_u = max over its rows of ceil(valid / (32 kc))``
    chunks (at least one, capped), split over the static ``n_bands = cores // users`` bands.  ``streamed`` = key chunks read in total, ``unshared`` = what S1.v2 streams for the same lanes (every row its own live chunks).
    """
    plan = s1_plan(users, total_chunks, cores)
    n_bands, items, n_cores = plan["n_bands"], plan["items"], plan["n_cores"]
    out = dict(n_bands=n_bands, items=items, n_cores=n_cores)
    if valid is not None:
        chunk = 32 * kc
        lane_live = [min(max(1, -(-int(v) // chunk)), total_chunks) for v in valid]
        live = [max(lane_live[u * rows : (u + 1) * rows]) for u in range(users)]
        work = [0] * n_cores
        for it in range(items):
            u, band = divmod(it, n_bands)
            per = -(-live[u] // n_bands)
            work[it % n_cores] += max(0, min(band * per + per, live[u]) - band * per)
        out.update(
            live_chunks=live,
            streamed=sum(work),
            unshared=sum(lane_live),
            max_work=max(work),
            balance=(sum(work) / n_cores) / max(work),
        )
    return out


def index_score_rows_paged(
    iqr,
    gate,
    pool,
    table,
    valid_rows,
    out,
    *,
    users: int,
    rows: int,
    row0: int = 0,
    segments: int = 1,
    kc: int = IDX_SCORE_KC,
    fidelity=None,
    _max_cores: int = 0,
):
    ttnn = qb.ttnn
    lanes = users * rows
    qs, gs, ps, ts, vs, os_ = (tuple(x.shape) for x in (iqr, gate, pool, table, valid_rows, out))
    d = qb.INDEX_HEAD_DIM
    if (
        len(qs) != 4
        or qs[0] != 1
        or qs[2] != fp.TILE
        or qs[3] != d
        or iqr.dtype != qb.BF16
        or iqr.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"iqr must be bf16 TILE [1, H, 32, {d}], got {qs} {iqr.dtype}")
    heads = qs[1]
    if not 1 <= rows <= 16 or rows * heads > fp.TILE:
        raise ValueError(f"rows {rows} x heads {heads} must fit the 32 rows of the query tile (rows <= 16)")
    if users < 1:
        raise ValueError(f"users {users} must be >= 1")
    if gs != (1, 1, fp.TILE, heads) or gate.dtype != qb.BF16 or gate.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"gate must be bf16 TILE [1, 1, 32, {heads}], got {gs} {gate.dtype}")
    if len(ps) != 4 or ps[1:] != (1, fp.TILE, d) or pool.dtype != qb.BF16 or pool.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"pool must be bf16 TILE [P, 1, 32, {d}], got {ps} {pool.dtype}")
    if not 1 <= kc <= 8:
        raise ValueError(f"kc must be 1..8 (bf16 DEST half-sync), got {kc}")
    if heads > 16:
        raise ValueError(f"heads must be 1..16 (the w tile reads one face row), got {heads}")
    for name, t in (
        ("iqr", iqr),
        ("gate", gate),
        ("pool", pool),
        ("table", table),
        ("valid_rows", valid_rows),
        ("out", out),
    ):
        if t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"{name} must be DRAM / L1 interleaved, got {t.memory_config()}")
    if row0 < 0 or row0 + lanes > fp.TILE:
        raise ValueError(f"lanes {lanes} from tile row {row0} exceed the 32 rows of iqr")
    if (
        len(os_) != 4
        or os_[0] != lanes * segments
        or os_[1:3] != (1, 1)
        or out.dtype != qb.BF16
        or out.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"out must be bf16 ROW_MAJOR [{lanes * segments}, 1, 1, W / {segments}], got {os_} {out.dtype}"
        )
    seg_cols = os_[3]
    chunk_cols = fp.TILE * kc
    if seg_cols % chunk_cols:
        raise ValueError(f"the segment width {seg_cols} must be a multiple of {chunk_cols} (one scorer chunk)")
    width = seg_cols * segments
    tt = width // fp.TILE
    total_chunks = tt // kc
    if (
        len(ts) != 4
        or ts[:2] != (1, 1)
        or ts[2] < row0 + lanes
        or ts[3] % 16
        or ts[3] < tt
        or table.dtype != ttnn.uint32
        or table.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"table must be uint32 ROW_MAJOR [1, 1, >= {row0 + lanes}, N], N % 16 == 0, N >= {tt}; got {ts} {table.dtype}"
        )
    if vs != (lanes, 1) or valid_rows.dtype != ttnn.uint32 or valid_rows.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"valid_rows must be uint32 ROW_MAJOR [{lanes}, 1], got {vs} {valid_rows.dtype}")
    valid_rt = [valid_rows.buffer_address(), valid_rows.buffer_aligned_page_size()]
    if valid_rt[1] > 64:
        raise ValueError(f"valid_rows page {valid_rt[1]} B exceeds the 64 B scratch page of the scorer kernels")
    mesh = pool.device()
    grid = mesh.compute_with_storage_grid_size()
    n_grid = min(grid.x * grid.y, _max_cores) if _max_cores > 0 else grid.x * grid.y
    plan = s1_plan(users, total_chunks, n_grid)
    n_bands, band_chunks, items, n_cores = plan["n_bands"], plan["band_chunks"], plan["items"], plan["n_cores"]
    cores = [ttnn.CoreCoord(c // grid.y, c % grid.y) for c in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    tab_bytes = -(-(band_chunks * kc + 32) * 4 // 64) * 64
    out_row_bytes = out.buffer_page_size()
    if out_row_bytes != seg_cols * 2:
        raise ValueError(f"out page {out_row_bytes} B != {seg_cols * 2} B")
    tile, cb, dt = qb.TILE_BF16, fp.cb_descriptor, qb.INDEX_TILES
    cbs = [
        cb(0, qb.BF16, tile, dt, core_set),  # query block
        cb(1, qb.BF16, tile, 2 * kc * dt, core_set),  # key chunks, double-buffered
        cb(2, qb.BF16, tile, 1, core_set),  # block-diagonal w tile
        cb(3, qb.BF16, tile, kc, core_set),  # S tiles
        cb(4, qb.BF16, tile, 2 * kc, core_set),  # out tiles (rows 0 .. rows - 1 valid), double-buffered
        cb(5, qb.BF16, 64 * kc, 2 * rows, core_set),  # writer lines: 2 chunk parities x rows
        cb(
            6, qb.BF16, 1024, 2 * dt * heads + 1, core_set
        ),  # query face pairs (<= 2 row groups) + the w pair (reader scratch)
        cb(7, ttnn.uint32, 64, rows, core_set),  # the rows' bound pages (writer scratch)
        cb(8, ttnn.uint32, 64, 1, core_set),  # the item's live-chunk mailbox page (reader -> compute)
        cb(9, ttnn.uint32, tab_bytes, 1, core_set),  # the band's page-table span (reader scratch)
    ]
    acc = fp.accessor_args
    reader_ct = [dt, kc, tt, tile, heads, rows, ps[0]] + acc(iqr) + acc(pool) + acc(gate) + acc(table) + acc(valid_rows)
    compute_ct = [dt, kc, 1]
    writer_ct = [kc, rows] + acc(out) + [seg_cols, segments] + acc(valid_rows)
    reader_rt, compute_rt, writer_rt = [], [], []
    for c, core in enumerate(cores):
        n_items = (items - c + n_cores - 1) // n_cores
        reader_rt.append(
            (
                core,
                [
                    c,
                    n_items,
                    n_cores,
                    iqr.buffer_address(),
                    pool.buffer_address(),
                    gate.buffer_address(),
                    n_bands,
                    band_chunks,
                    total_chunks,
                ]
                + valid_rt
                + [table.buffer_address(), table.buffer_page_size(), row0],
            )
        )
        compute_rt.append((core, [c, n_items, n_cores, n_bands, band_chunks, total_chunks]))
        writer_rt.append(
            (
                core,
                [c, n_items, n_cores, out.buffer_address(), out_row_bytes, n_bands, band_chunks, total_chunks]
                + valid_rt,
            )
        )
    kernels = [
        fp.reader_kernel(IDX_SCORE_ROWS_READER, core_set, reader_ct, reader_rt),
        fp.compute_kernel(
            IDX_SCORE_LANE_COMPUTE, core_set, compute_ct, compute_rt, fidelity=fidelity or IDX_SCORE_FIDELITY
        ),
        fp.writer_kernel(IDX_SCORE_ROWS_WRITER, core_set, writer_ct, writer_rt),
    ]
    return fp.run_program([iqr, gate, pool, table, valid_rows, out], fp.program_descriptor(kernels, cbs=cbs))

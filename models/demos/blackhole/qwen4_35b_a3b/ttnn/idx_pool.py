# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host reference of the PAGED INDEX POOL (IDX, agent C; ``c-idx/IDX_DESIGN.md``): numpy only, one layer.

``IdxPool.k [pages, 32, 128]`` is the device pool ``idx_pool [pages, 1, 32, 128]`` bf16 TILE: page ``p`` = 128 tokens = 32 compressed blocks = one tile row; the page id is the KV page id (``page_pool``).
Each function models ONE device piece (the kernel / stock op it names) so the tests pin the contract the kernels must meet:

* ``write_decode``  the fused index writers (``index_tail_writer_*.cpp``) with the tile row taken from the host-staged ``it_tile`` (``kv_rows.idx_tile``); an idle lane's tile is the scratch page.
* ``write_prefill`` stock ``paged_fill_cache`` (raw tile copy; the chunk is whole pages, the tail of the last partial page is zero padded; a non-owner pair gets an all-scratch page table).
* ``gather_stage``  the prefill staging gather ``idx_page_gather`` (the lane's live pages -> a dense slab the stock ``indexer_score_dsa`` reads).
* ``score_paged``   the decode scorer ``index_score_paged`` (S1): per-lane, key tiles through the table, whole chunks of ``KC`` pages up to the live bound (>= ``min_cols`` columns), the masked columns OVERWRITTEN
  with the finite NEG, columns past the bound never written (``STALE``).
* ``topk_ref`` / ``topk_two_stage``  the single-stage top-k and the segmented two-stage form (TK2): rank key = (score desc, GLOBAL column asc), a total order, so the two agree exactly.  The device's tie rule is
  [?] until the silicon planted-ids rung; any total order that stage 2 applies to the GLOBAL column gives the same equality.
"""

from __future__ import annotations

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import BLOCKS, PAGE, SCRATCH

NEG = -3.3895313892515355e38  # most negative finite bf16 (qsa_stock.NEG)
KC = 8  # key tiles (= pages) per scorer chunk (GLM ``index_score_decode``)
STALE = np.nan  # a score column the bounded scorer never wrote
SENT = 0xFFFFFFFF


def bf16(x):
    """Round to bf16 (nearest even), as a float32 array."""
    b = np.array(x, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)


class IdxPool:
    def __init__(self, pages: int, dim: int = 128):
        self.k = np.zeros((pages, BLOCKS, dim), dtype=np.float32)  # I1: starts finite
        self.writes: list[int] = []  # page id of every tile write (the audit trail of the tests)


def write_decode(pool: IdxPool, tiles, pos, keys):
    """Lane l writes block row ``(pos >> 2) & 31`` of tile ``tiles[l]`` (the writer's ``row & 31``)."""
    for t, p, key in zip(np.asarray(tiles), np.asarray(pos), keys):
        pool.k[int(t), (int(p) >> 2) & (BLOCKS - 1)] = bf16(key)
        pool.writes.append(int(t))


def chunk_pages(table_row, p0: int, nb: int, owner: bool = True):
    """The INT32 page-table row of ``paged_fill_cache`` for a chunk starting at token ``p0`` (page aligned) with ``nb`` blocks; a non-owner pair writes the scratch page."""
    if p0 % PAGE:
        raise ValueError(f"a chunk starts on a page boundary, got {p0}")
    n = -(-nb // BLOCKS)
    if not owner:
        return np.full(n, SCRATCH, dtype=np.int64)
    return np.asarray(table_row, dtype=np.int64)[p0 // PAGE : p0 // PAGE + n].copy()


def write_prefill(pool: IdxPool, pages, blocks):
    n = len(pages)
    if len(blocks) > n * BLOCKS:
        raise ValueError(f"{len(blocks)} blocks need {-(-len(blocks) // BLOCKS)} pages, got {n}")
    pad = np.zeros((n * BLOCKS, pool.k.shape[2]), dtype=np.float32)
    pad[: len(blocks)] = bf16(blocks)
    for j, p in enumerate(pages):
        pool.k[int(p)] = pad[j * BLOCKS : (j + 1) * BLOCKS]
        pool.writes.append(int(p))


def gather_stage(pool: IdxPool, table_row, kvl_blocks: int):
    """Dense ``[ceil(kvl / 32) * 32, 128]`` slab of the lane's first pages (the staging tensor of the prefill scorer)."""
    n = -(-int(kvl_blocks) // BLOCKS)
    return pool.k[np.asarray(table_row, dtype=np.int64)[:n]].reshape(n * BLOCKS, -1)


def page_scores(q, gate, tile):
    """score[n] = sum_h gate[h] * relu(q[h] . tile[n]) for one 32-key tile, bf16; deterministic per column (einsum, no BLAS blocking)."""
    s = np.maximum(np.einsum("hd,nd->hn", np.asarray(q, np.float64), np.asarray(tile, np.float64)), 0.0)
    return bf16((np.asarray(gate, np.float64)[:, None] * s).sum(axis=0))


def score_paged(pool: IdxPool, table_row, q, gate, live: int, width: int, *, min_cols: int = 512, bounded: bool = True):
    """Scores of ONE lane over logical columns [0, width): ``live`` complete blocks.  Bounded: whole chunks of KC pages covering max(live, min_cols) columns are scored (pages past the table read the scratch
    page), columns >= live inside them are overwritten with NEG, the rest stay STALE."""
    wp = -(-width // BLOCKS)
    cols = max(int(live), int(min_cols))
    live_pages = max(1, -(-cols // BLOCKS))  # the kernel scores at least ONE chunk (audit A-3: bound 0)
    np_ = min(wp, -(-live_pages // KC) * KC) if bounded else wp
    out = np.full(wp * BLOCKS, STALE, dtype=np.float32)
    tr = np.asarray(table_row, dtype=np.int64)
    for j in range(np_):
        out[j * BLOCKS : (j + 1) * BLOCKS] = page_scores(q, gate, pool.k[int(tr[j]) if j < len(tr) else SCRATCH])
    c = np.arange(wp * BLOCKS)
    out[(c < np_ * BLOCKS) & (c >= live)] = NEG  # overwrite, never add: a NaN under the mask must not survive
    return out[:width]


def stage_table(lane_pages, *, row0: int, n: int, rows: int = BLOCKS):
    """The host-staged S1 table ``[rows, n]`` int64 (uploaded as uint32): lane ``b`` of the launch (iqr tile row ``row0 + b``) has ITS page list in ``table[row0 + b]``, every other row is scratch.
    S1 reads ``table[row0 + lane]`` (IDX S1 audit A-2): a pair-local table (row ``b``, e.g. a pool's ``page_row(b)``) used with ``row0 > 0`` silently reads scratch pages.
    """
    if row0 < 0 or row0 + len(lane_pages) > rows:
        raise ValueError(f"lanes {len(lane_pages)} from tile row {row0} exceed the {rows} table rows")
    t = np.full((rows, n), SCRATCH, dtype=np.int64)
    for b, pages in enumerate(lane_pages):
        if len(pages) > n:
            raise ValueError(f"lane {b} has {len(pages)} pages, the table row holds {n}")
        t[row0 + b, : len(pages)] = np.asarray(pages, dtype=np.int64)
    return t


def check_table_rows(table, lane_pages, *, row0: int):
    """The S1 wiring contract: ``table[row0 + b][: len(pages_b)] == pages_b`` for every lane (audit A-2); raises ValueError, naming the pair-local mistake when the pages sit at row ``b`` instead."""
    t = np.asarray(table, dtype=np.int64)
    for b, pages in enumerate(lane_pages):
        want = np.asarray(pages, dtype=np.int64)
        if not np.array_equal(t[row0 + b, : len(want)], want):
            hint = (
                " (the lane's pages are at row b: a pair-local table with row0 > 0)"
                if row0 and np.array_equal(t[b, : len(want)], want)
                else ""
            )
            raise ValueError(f"lane {b}: table row {row0 + b} does not hold its pages{hint}")


def score_paged_lanes(pool: IdxPool, table, q, gate, valid, width: int, *, row0: int = 0):
    """S1.v2 reference (``index_score_paged(lane_bound=True)``): lane l = ``score_paged`` over ITS OWN live chunks (``live = valid[l]``, no scalar bound, no 512-column floor): rows ``[lanes, width]``;
    ``table`` rows ``row0 + l`` (the global-row table of S1), ``q`` [lanes, H, d] (the lane's H heads), ``gate`` [H]."""
    return np.stack(
        [
            score_paged(pool, np.asarray(table)[row0 + lane], q[lane], gate, int(v), width, min_cols=0, bounded=True)
            for lane, v in enumerate(valid)
        ]
    )


def topk_ref(row, valid: int, k: int):
    v = min(max(int(valid), k), len(row))
    cols = np.arange(v)
    return np.lexsort((cols, -np.asarray(row[:v], dtype=np.float64)))[:k]


def topk_two_stage(row, valid: int, k: int, seg: int):
    """Stage 1: every ``seg``-column segment (ragged last one) ranked on its own up to its live columns; empty segments give k (-inf, SENT) candidates.  Stage 2: the S * k candidates ranked by the same
    (score desc, global column asc) key; ids are global columns (local + s * seg)."""
    w = len(row)
    v = min(max(int(valid), k), w)
    vals, ids = [], []
    for s in range(-(-w // seg)):
        live = int(np.clip(v - s * seg, 0, min(seg, w - s * seg)))
        sv = np.full(k, -np.inf)
        si = np.full(k, SENT, dtype=np.int64)
        if live:
            part = np.asarray(row[s * seg : s * seg + live], dtype=np.float64)
            o = np.lexsort((np.arange(live), -part))[:k]
            sv[: len(o)], si[: len(o)] = part[o], o + s * seg
        vals.append(sv)
        ids.append(si)
    vals, ids = np.concatenate(vals), np.concatenate(ids)
    return ids[np.lexsort((ids, -vals))[:k]]

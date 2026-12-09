# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P4 (LONG_CONTEXT_PLAN 4.4, CRITICAL_PATH WP P4): host side of the QSA prefill ROWS path (pure python / numpy / torch, NO ttnn import: file-loadable in CPU tests).

The composite (``qsa_prefill.block_mask``: scatter of the top-512 block ids into a [tp, 4096] mask, x4 expansion, + a [tp, lk] causal term, then a MASKED dense SDPA over all lk keys) is bounded
by 12-bit block ids and grows with lk (tables ~ tp x lk, SDPA cost ~ tp x lk).  The rows path hands the SAME top-512 block ids to ``sparse_sdpa`` as index ROWS instead: row p = 2048 token
rows of its 512 blocks + the 0..3 tail tokens of its open block + sentinels (width ``ROW_W`` = 2112, the decode chain's selection width), so a query attends to ~2051 keys whatever the context.

Semantics, per query position p (``qsa_selected_token_mask`` = the oracle, the composite = the shipped code): complete = (p + 1) // 4 blocks are visible; the top-512 by score are selected
(all of them while complete <= 512); every token of a selected block, plus the tail tokens 4 * complete .. p, is attended.  Softmax runs over exactly that set (the model has NO attention
sink: ``sparse_sdpa``'s sink argument is only the decode K-split merge trick, the prefill passes none).  Order inside a row is irrelevant (softmax over a set).  Contract of the op: sentinels are a
contiguous tail and every row holds >= 1 valid key.  A row with complete >= 512 has 512 valid top-k picks, so its 2048 body entries are all valid and the tail (<= 3) + sentinels follow it; a row with
p < ``DENSE_ROWS`` (= 2048: complete <= 512, everything visible is selected) has no top-k at all: its row is the host table [0 .. p, sentinels] (``dense_ids``).

Row ids are PHYSICAL KV rows of the flat pool: static slab ``user * ctx + position``; paged ``table[lane][pos // 128] * 128 + pos % 128`` (kv_rows.PagedRows).  The device sequence per sub-block of ``n`` rows
(``body_device_math`` below is its numpy twin, op by op; every op is an INTEGER op of the decode chain's ``select_row`` except the paged gather, whose f32 table holds page ids < 2**24, exact):
  top-k ids u32 [n, 512] -> (static) << 2, + (user * ctx + 0..3)   |   (paged) page = id >> 5, phys = typecast_u32(gather(PT [n, NPg] f32, page)), row = (phys << 7) + ((id & 31) << 2)
  -> repeat_interleave x4 -> + (0, 1, 2, 3) -> concat [body | tail_ids(3) + sentinels(61)] -> sparse_sdpa.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import BLOCKS, PAGE

TILE = 32
RATIO = 4
TOPK = ksp.TOPK  # 512 blocks
BODY = ksp.BODY  # 2048 token rows of the selected blocks
TAIL = ksp.TAIL  # 64 columns: the (<= ratio - 1) tail tokens + sentinels
ROW_W = BODY + TAIL  # 2112 = QsaShape.pad_to of the fast decode chain
SENT = ksp.SENT
# the largest max_model_len the rows path serves (``adapter.max_servable_context``).  LIFTED to the program's full 1M on the user's order (2026-12-09, D-627: "1M support is first") BEFORE the rows path has a silicon window above 16K
# (P5.0: the score / top-k ops ran to 1M; the rows path itself is silicon-proven at 16K only; the W4 tier windows 256K / 512K / 1M are the evidence still owed).  A tier that fails its window is lowered here again.
PROBED_CONTEXT = 1 << 20
DENSE_CTX = 2051  # qsa_prefill.DENSE_CTX: p + 1 <= 2051 -> dense regime (no indexer)
DENSE_ROWS = BODY  # positions below it: every visible token selected, the row is a host table
SUB_ROWS_MAX = (
    1024  # default cap on the rows of one score / top-k / sparse_sdpa call (persistent per-n constants stay <= 8 MB)
)
SCORE_BUDGET = (
    300_000_000  # bytes of the score block [n, block_rows] bf16 one sub-block may allocate (n = 512 at 1M: 268 MB)
)
F32_EXACT = 1 << 24


def k_chunk(width: int = ROW_W) -> int:
    """sparse_sdpa ``k_chunk_size``: a multiple of 32 dividing the row width (96 = the measured best of the decode chain at 2112)."""
    return 96 if width % 96 == 0 else 32


def is_rows_chunk(p0: int, t: int) -> bool:
    """Chunk (positions p0 .. p0 + t - 1) takes the rows path iff it leaves the dense regime (the same test as ``QsaPrefill.prepare``'s ``sparse_mode``)."""
    return p0 + t > DENSE_CTX


def rows_violation(p0: int, t: int, ctx: int, pool_rows: int | None = None) -> str | None:
    """Host replay of what the rows path needs (None = fine).  ``pool_rows`` = rows of the flat pool (static: users * ctx, paged: n_pages * 128): the f32 page table must represent their page ids."""
    if p0 + t > ctx - 1:
        return f"chunk positions {p0}..{p0 + t - 1} exceed the pool (ctx {ctx})"
    if not is_rows_chunk(p0, t):
        return None
    if p0 % TILE:
        return (
            f"rows path: chunk start {p0} must be {TILE}-aligned (indexer_score_dsa chunk_start, whole-tile sub-blocks)"
        )
    if (
        pool_rows is not None and -(-pool_rows // PAGE) > F32_EXACT
    ):  # u32 row ids then hold too (2**24 pages x 128 = 2**31 rows)
        return (
            f"rows path: {pool_rows} pool rows are not representable (the f32 page table holds page ids < {F32_EXACT})"
        )
    return None


class Block(NamedTuple):
    a: int  # first chunk row of the sub-block
    n: int  # rows (multiple of 32)
    dense: bool  # True: positions < DENSE_ROWS, the index rows come from the host table (no score / top-k)


def dense_row_count(p0: int, tp: int) -> int:
    """Rows of the padded chunk (tp, a multiple of 32) that sit below DENSE_ROWS."""
    return max(0, min(tp, DENSE_ROWS - p0))


def plan_blocks(p0: int, tp: int, sub_rows: int) -> list[Block]:
    """Sub-blocks of the padded chunk: the dense rows first (they never see the indexer), then the sparse rows, each at most ``sub_rows`` rows; a block never straddles DENSE_ROWS."""
    if tp % TILE or sub_rows % TILE or sub_rows < TILE:
        raise ValueError(f"tp {tp} and sub_rows {sub_rows} must be multiples of {TILE}")
    nd = dense_row_count(p0, tp)
    out = []
    for lo, hi, dense in ((0, nd, True), (nd, tp, False)):
        a = lo
        while a < hi:
            n = min(sub_rows, hi - a)
            out.append(Block(a, n, dense))
            a += n
    return out


def kv_len(s: int, n: int, ratio: int = RATIO) -> int:
    """Compressed rows ``indexer_score_dsa`` / ``topk_large_indices`` run over for rows s .. s + n - 1 (== ``qsa_prefill.sparse_kvl``): complete blocks through the last row, tile rounded, and at least one
    row past the tile-aligned chunk start (D-348)."""
    return -(-max((s + n) // ratio, (s - s % TILE) // ratio + 1) // TILE) * TILE


def score_rows(start: int, n: int, ctx: int) -> int:
    """Compressed rows scored for the sub-block at position ``start`` (n rows): ``kv_len`` capped at the lane's own blocks (ctx // 4), so no selected block, even for a padded row, lies past the lane's slab."""
    return min(kv_len(start, n), ctx // RATIO)


def plan_violation(p0: int, tp: int, sub_rows: int, ctx: int) -> str | None:
    """Host replay of ``indexer_score_dsa`` / ``topk_large_indices`` preconditions for every sparse sub-block of the chunk (a TT_FATAL kills the engine): chunk_start < kv_len * ratio, kv_len >= topk."""
    for b in plan_blocks(p0, tp, sub_rows):
        if b.dense:
            continue
        start, kvl = p0 + b.a, score_rows(p0 + b.a, b.n, ctx)
        if (
            kvl % TILE
        ):  # ``score_rows`` caps at ctx // 4, which is tile-aligned only for ctx % 128 == 0 (indexer_score_dsa validate_runtime_values)
            return f"rows path: sub-block at position {start} scores {kvl} compressed rows: kv_len must be a multiple of {TILE} (pool ctx {ctx} is not a multiple of {TILE * RATIO})"
        if kvl < TOPK or start >= kvl * RATIO:
            return f"rows path: sub-block at position {start} ({b.n} rows) scores {kvl} compressed rows (need >= {TOPK} and start < kv_len * {RATIO}): the padded chunk runs past the pool (ctx {ctx})"
    return None


def row_set_violation(p: int, positions) -> str | None:
    """CPU reference check of ONE query row's attended token set, independent of any other pass (None = consistent with the documented semantics, ``qsa_selected_token_mask``): causal and duplicate-free; below
    ``DENSE_ROWS`` exactly the tokens 0..p; above it the tail tokens ``4 * ((p + 1) // 4) .. p`` all present and the rest exactly ``TOPK`` WHOLE blocks of complete blocks (so ``BODY + (p + 1) % 4`` keys).
    """
    pos = np.asarray(positions, dtype=np.int64).reshape(-1)
    if np.unique(pos).size != pos.size:
        return "a key appears twice"
    if pos.size and (pos.min() < 0 or pos.max() > p):
        return f"key {int(pos.max())} is not causal for the query at {p}"
    if p < DENSE_ROWS:
        return None if pos.size == p + 1 else f"dense row {p} attends {pos.size} keys, expected {p + 1}"
    complete = (p + 1) // RATIO
    tail = np.arange(RATIO * complete, p + 1)
    if not np.isin(tail, pos).all():
        return f"tail tokens {tail[~np.isin(tail, pos)].tolist()} of the query at {p} are missing"
    body = pos[pos < RATIO * complete]
    blocks = np.unique(
        body // RATIO
    ).size  # distinct keys, at most RATIO per block: BODY keys in TOPK blocks = TOPK whole blocks
    if body.size != BODY or blocks != TOPK:
        return f"the body of the query at {p} is {body.size} keys in {blocks} blocks, expected {TOPK} whole blocks of {RATIO}"
    return None


def choose_sub_rows(tp: int, score_cols: int, budget: int = SCORE_BUDGET, cap: int = SUB_ROWS_MAX) -> int:
    """Rows per sub-block: the largest multiple of 32 (halving from min(cap, tp)) whose score block [n, score_cols] bf16 fits ``budget``.  ``score_cols`` = the allocated index row width
    (``QsaShape.block_rows``: the op allocates the whole width, only [0, kv_len) is written)."""
    n = max(TILE, min(cap, tp) // TILE * TILE)
    while n > TILE and n * score_cols * 2 > budget:
        n = max(TILE, n // 2 // TILE * TILE)
    return n


# ---------------------------------------------------------------------------------------------------------------------------- row addressing
def static_row_of(user: int, ctx: int) -> Callable:
    """position -> physical row of the static slab (the flat pool is [users * ctx, kv_cols])."""
    return lambda pos: np.minimum(np.asarray(pos, dtype=np.int64), int(ctx) - 1) + int(user) * int(
        ctx
    )  # the padded rows of the last chunk may run past the slab: they read its zero row ctx - 1


def paged_row_of(rm, user: int) -> Callable:
    """position -> physical row through a ``kv_rows.PagedRows``; a position on an unmapped page reads the zero row (the padded rows of the last chunk)."""
    return lambda pos: rm.read_rows(int(user), np.asarray(pos, dtype=np.int64))


def tail_ids(pos, row_of: Callable) -> np.ndarray:
    """uint32 [n, TAIL]: for the query at position p, the physical rows of the tail tokens 4 * ((p + 1) // 4) .. p (0..3 of them), then sentinels."""
    pos = np.asarray(pos, dtype=np.int64).reshape(-1)
    out = np.full((len(pos), TAIL), SENT, dtype=np.uint32)
    start = ((pos + 1) // RATIO) * RATIO
    count = pos + 1 - start  # = (p + 1) % 4
    for j in range(RATIO - 1):
        sel = count > j
        if sel.any():
            out[sel, j] = row_of(start[sel] + j).astype(np.uint32)
    return out


def dense_ids(p0: int, nd: int, row_of: Callable) -> np.ndarray:
    """uint32 [nd, ROW_W]: row i (position p = p0 + i < DENSE_ROWS) = the physical rows of positions 0 .. p, then sentinels (everything visible is selected)."""
    if p0 + nd > DENSE_ROWS:
        raise ValueError(f"dense rows run to position {p0 + nd - 1} >= {DENSE_ROWS}")
    out = np.full((nd, ROW_W), SENT, dtype=np.uint32)
    for i in range(nd):
        out[i, : p0 + i + 1] = row_of(np.arange(p0 + i + 1)).astype(np.uint32)
    return out


# ---------------------------------------------------------------------------------------------------------------------------- body rows
def body_reference(ids, phys_block: Callable) -> np.ndarray:
    """Integer reference: logical block ids [n, 512] -> physical token rows [n, 2048] = 4 * physical block + j."""
    ids = np.asarray(ids, dtype=np.int64)
    pb = np.asarray(phys_block(ids), dtype=np.int64)
    return (pb[:, :, None] * RATIO + np.arange(RATIO)[None, None, :]).reshape(len(ids), TOPK * RATIO)


def static_phys_block(user: int, ctx: int) -> Callable:
    return lambda ids: np.asarray(ids, dtype=np.int64) + int(user) * int(ctx) // RATIO


def paged_phys_block(pool, lane: int, width: int) -> Callable:
    """logical block -> physical block through ``PairPool.block_map`` (blocks past the mapped pages = scratch-page blocks)."""
    bm = pool.block_map(lane, width).astype(np.int64)
    return lambda ids: bm[np.asarray(ids, dtype=np.int64)]


def page_table_row(pool, lane: int, width: int) -> np.ndarray:
    """float32 [width] page-level table the device gathers from: physical page of logical page g (unmapped pages -> the scratch page 0, as ``block_map`` does)."""
    t = np.zeros(width, dtype=np.float32)
    g = min(width, pool.max_pages)
    t[:g] = pool.table[lane][:g]
    return t


def page_table_width(kvl: int) -> int:
    """Width of the broadcast page table [n, NPg] for ids < kvl: pages g = id >> 5 < ceil(kvl / 32), rounded to a tile."""
    return -(-(-(-kvl // BLOCKS)) // TILE) * TILE


def body_device_math(ids, *, base: int = 0, pt_row=None) -> np.ndarray:
    """The device op sequence on integers: ids [n, 512] u32 -> token rows [n, 2048].
    static (``pt_row`` None): row = (id << 2) + base (base = user * ctx);  paged: page = id >> 5, phys = pt_row[page] (the f32 gather + u32 typecast), row = (phys << 7) + ((id & 31) << 2).
    """
    ids = np.asarray(ids).astype(np.int64)
    if pt_row is None:
        b = (ids << 2) + int(base)
    else:
        phys = np.asarray(pt_row, dtype=np.float32)[ids >> 5].astype(np.int64)
        b = (phys << 7) + ((ids & (BLOCKS - 1)) << 2)
    return np.repeat(b, RATIO, axis=1) + np.tile(np.arange(RATIO), TOPK)


def rows_reference(ids, pos, phys_block: Callable, row_of: Callable) -> np.ndarray:
    """uint32 [n, ROW_W] index rows of the sparse queries at positions ``pos`` with top-k block ids ``ids`` [n, 512] (valid, no sentinel): the integer reference of the whole device sequence."""
    body = body_reference(ids, phys_block).astype(np.uint32)
    return np.concatenate([body, tail_ids(pos, row_of)], axis=1)


def selected_positions(row, row_of_inverse: Callable) -> set:
    """Token positions an index row attends to (tests): ``row_of_inverse`` maps physical rows back to positions."""
    row = np.asarray(row)
    valid = row[row != SENT]
    return {int(p) for p in row_of_inverse(valid.astype(np.int64))}


def composite_positions(p: int, chosen_blocks) -> set:
    """What the shipped composite (and the oracle) lets the query at position p attend to: the tokens of the selected complete blocks + the tail tokens 4 * ((p + 1) // 4) .. p."""
    cb = (p + 1) // RATIO
    chosen = set(int(b) for b in chosen_blocks)
    return {j for j in range(p + 1) if j // RATIO in chosen or j >= RATIO * cb}


# ---------------------------------------------------------------------------------------------------------------------------- byte model
def rows_transient_bytes(n: int, *, kv_cols: int, score_cols: int, npg: int = 0, heads: int = 8) -> dict:
    """Peak bytes per chip of the tensors ONE sub-block of ``n`` rows holds at its widest point, by name (tile-padded bf16 2 B / f32, u32 4 B; replicated mesh tensors counted once per chip):
    the score block, the top-k ids, the u32 chain of the row builder, the index rows, the padded sparse query and the 32-head output.  ``npg`` > 0: the paged broadcast page table [n, npg] f32.
    """
    return {
        "score": n * score_cols * 2,
        "ids_u32": n * TOPK * 4,
        "page_u32": n * TOPK * 4,  # paged only
        "phys_f32": n * TOPK * 4,  # paged only: the gather output
        "row_u32": n * TOPK * 4,
        "rep_u32": n * BODY * 4,
        "tok_u32": n * BODY * 4,
        "rows_u32": n * ROW_W * 4,
        "q_cat": heads * n * kv_cols * 2,
        "q_rm": 32 * n * kv_cols * 2,
        "att": 32 * n * 256 * 2,
        "pt": n * npg * 4,
    }


def rows_const_bytes(n: int, *, kv_cols: int, heads: int = 8) -> dict:
    """Per-n constants of one chunk (built once per distinct sub-block height, freed with the chunk): the (base + 0..3) offset rows, the indexer gate, the zero half of the sparse query."""
    return {"offs": n * BODY * 4, "gate": n * TILE * 2, "q_zero": heads * n * (kv_cols - 256) * 2}


def rows_chunk_tables_bytes(p0: int, t: int, *, pad_rows) -> dict:
    """Per-chunk position / request tables of the rows path (built once per chunk, shared by the layers, freed with the chunk): the tail table of the sparse rows and the dense-row table."""
    tp = pad_rows(t)
    nd = dense_row_count(p0, tp)
    return {"tail": (tp - nd) * TAIL * 4, "dense": nd * ROW_W * 4}

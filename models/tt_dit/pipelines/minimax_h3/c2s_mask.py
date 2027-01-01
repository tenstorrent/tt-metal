# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Coarse-to-Sparse (C2S) window attention: the block mask of one attention window, made on the host.

No ttnn. :func:`build_window_block_mask` and :func:`window_token_pairs` need numpy. The window rule, the
predictor, the quantiser and the command line are standard library only, so they also run where numpy is
missing (``python3 -I c2s_mask.py --help``).

Layout
------
The packed H3 sequence is ``[prefix (text, audio) | video (frame, row, column)]``. It is padded at the tail to
``padded_rows`` and cut into ``sp_factor`` equal shards, one per chip of the sequence-parallel ring.
``ttnn.transformer.sparse_ring_sdpa`` works on blocks of 64 rows counted from the start of each shard (the last
block of a shard may be shorter). For the local Q block ``qb`` of the chip that holds shard ``s_q`` it reads the
mask entry ``[s_q, qb, s_k * nb_pad + b]``: non-zero means "attend K block ``b`` of shard ``s_k``". ``nb_pad`` is the
padded block count per shard; on the dynamic-length path it is the one of the capacity (256 for 120,320 rows on
8 chips), whatever the request's length. With ``block_size`` 128 or 256 one entry stands for 2 x 2 or 4 x 4 blocks
and the mask is ``[sp_factor, nqb_pad / F, sp_factor * nb_pad / F]``, ``F = block_size / 64``.

Window rule (tokens)
--------------------
A window is ``(wt, wh, ww)`` in tokens of the grid ``(frames, h_tok, w_tok)``. A video token at ``(t, h, w)``
attends to the video tokens of the box ``[t0, t0 + wt) x [h0, h0 + wh) x [w0, w0 + ww)`` with
``t0 = clamp(t - wt // 2, 0, frames - wt)`` and the same for ``h`` and ``w``: at a border the box is shifted, so
its size stays the same. An axis window that is at least the axis is the whole axis. Every video token also
attends to all prefix rows, and a prefix row attends to everything. ``border="clip"`` cuts the box at the border
instead of shifting it (kept for comparisons with earlier numbers; the pipeline uses ``"shift"``).

Block rule
----------
A (Q block, K block) pair is kept when any token pair inside it is allowed (a superset of the token rule). So:
every K block that holds a prefix row is kept for every Q block with a real row; a Q block that holds a prefix
row keeps every K block with a real row; blocks with no real row keep nothing and are never kept. With
``force_block_per_shard`` every Q block with a real row also keeps, in every shard where the rules above keep
nothing, that shard's first block with a real row. Reason: a query block that computes nothing in a ring
iteration may deadlock the ring op (``models/transformers/minimax_h3/sol_prepass.py``, the ``force_first_block``
comment); both sparse paths of the tree avoid the case.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # the predictor, the quantiser and the command line are standard library only
    np = None

Grid = Tuple[int, int, int]
Window = Tuple[int, int, int]

COMPUTE_BLOCK_ROWS = 64  # the sparse op computes in blocks of 64 rows
TILE_ROWS = 32
BLOCK_SIZES = (64, 128, 256)  # rows per mask entry the op accepts
BORDERS = ("shift", "clip")
# The token-level reference is quadratic in the rows: it is for small layouts only.
TOKEN_REFERENCE_MAX_ROWS = 8192
# Pair cells one chunk of the block builder holds at a time (one byte each, a few temporaries).
_CHUNK_CELLS = 4_000_000


# ------------------------------------------------------------------------------------------------------ The window rule


def axis_window(x: int, n: int, a: int, border: str = "shift") -> Tuple[int, int]:
    """First and last coordinate (both inclusive) a query at ``x`` attends on an axis of ``n`` tokens with a
    window of ``a`` tokens."""
    if border not in BORDERS:
        raise ValueError(f"border must be one of {BORDERS}, got {border!r}")
    if not 0 <= x < n:
        raise ValueError(f"coordinate {x} is outside an axis of {n}")
    if a < 1:
        raise ValueError(f"a window axis must be at least 1, got {a}")
    if a >= n:
        return 0, n - 1
    lo = x - a // 2
    if border == "shift":
        lo = min(max(lo, 0), n - a)
        return lo, lo + a - 1
    return max(lo, 0), min(lo + a - 1, n - 1)


def clip_window(window: Optional[Sequence[int]], grid: Sequence[int]) -> Window:
    """``window`` with every axis cut to the grid; ``None`` is the whole grid."""
    grid = _check_grid(grid)
    if window is None:
        return grid
    if len(window) != 3:
        raise ValueError(f"a window is (wt, wh, ww), got {window!r}")
    out = []
    for a, n in zip(window, grid):
        a = int(a)
        if a < 1:
            raise ValueError(f"a window axis must be at least 1, got {tuple(window)}")
        out.append(min(a, n))
    return (out[0], out[1], out[2])


def normalise_window(window: Optional[Sequence[int]], grid: Sequence[int]) -> Optional[Window]:
    """``window`` cut to the grid, or ``None`` when it covers the whole grid (dense attention)."""
    clipped = clip_window(window, grid)
    return None if clipped == _check_grid(grid) else clipped


def nb_pad_for_rows(rows_per_shard: int) -> int:
    """The op's padded count of 64-row blocks per shard: ``round_up(ceil(rows / 64), 32)``."""
    blocks = -(-int(rows_per_shard) // COMPUTE_BLOCK_ROWS)
    return -(-blocks // TILE_ROWS) * TILE_ROWS


def capacity_nb_pad(max_sequence_length: int, sp_factor: int, block_size: int = COMPUTE_BLOCK_ROWS) -> int:
    """``nb_pad`` of a mask on the dynamic-length path: from the capacity ``max_sequence_length`` (what the K/V gather
    buffers are sized at, so every request length shares one mask shape), rounded up so the mask's
    ``nb_pad / (block_size / 64)`` entries per shard are whole tiles."""
    step = TILE_ROWS * (int(block_size) // COMPUTE_BLOCK_ROWS)
    return -(-nb_pad_for_rows(int(max_sequence_length) // int(sp_factor)) // step) * step


def _check_grid(grid: Sequence[int]) -> Grid:
    if len(grid) != 3:
        raise ValueError(f"a grid is (frames, h_tok, w_tok), got {grid!r}")
    frames, h_tok, w_tok = (int(v) for v in grid)
    if min(frames, h_tok, w_tok) < 1:
        raise ValueError(f"every grid axis must be at least 1, got {tuple(grid)}")
    return (frames, h_tok, w_tok)


def packed_prefix_rows(sequence_length: int, num_condition_video_rows: int, video_indices, grid: Sequence[int]) -> int:
    """Rows ahead of the target video rows of a packed H3 layout: the text, every condition block and the target
    audio, the prefix of a window mask (dense both ways). ``video_indices`` lists the condition video rows first and
    then the target rows, which must be the tail of the sequence (where every H3 layout puts them)."""
    grid = _check_grid(grid)
    video = grid[0] * grid[1] * grid[2]
    n_prefix_rows = int(sequence_length) - video
    if n_prefix_rows < 0:
        raise ValueError(f"grid {tuple(grid)} holds more rows than the packed sequence ({sequence_length})")
    num_cond = int(num_condition_video_rows)
    if num_cond:
        if video_indices is None:
            raise ValueError("a layout with condition video rows needs its video_indices to place the target rows")
        count = len(video_indices)
        target_start = int(video_indices[num_cond]) if count > num_cond else None
        if count != num_cond + video or target_start != n_prefix_rows:
            raise ValueError(
                "a C2S window mask needs the condition video rows ahead of the target video rows, which must be the "
                f"tail of the sequence ({num_cond} condition rows, target start {target_start}, prefix {n_prefix_rows})"
            )
    return n_prefix_rows


def mask_bytes_per_chip(
    max_sequence_length: int, sp_factor: int, heads: int, block_size: int = COMPUTE_BLOCK_ROWS
) -> int:
    """Bytes of one window mask on one chip on the dynamic-length path: uint32 ``[1, heads, nb_pad / F, sp_factor x
    nb_pad / F]`` with ``nb_pad`` from the capacity ``max_sequence_length``. 29.4 MB at 14 heads, block 64 and the
    t2va capacity 120,320 rows on 8 chips; 183.5 MB at the ref2va capacity 326,656."""
    factor = int(block_size) // COMPUTE_BLOCK_ROWS
    nb_pad = capacity_nb_pad(max_sequence_length, sp_factor, block_size)
    return int(heads) * (nb_pad // factor) * (int(sp_factor) * nb_pad // factor) * 4


def mask_cache_entries(bytes_per_chip: int, budget_bytes: int, ceiling: int) -> int:
    """How many masks of ``bytes_per_chip`` a per-chip DRAM budget holds: at least 1, at most ``ceiling``."""
    return max(1, min(int(ceiling), int(budget_bytes) // max(1, int(bytes_per_chip))))


# ----------------------------------------------------------------------------------------------- Geometry of the blocks


@dataclass(frozen=True)
class _Geometry:
    """One layout: rows, shards and mask entries. An "entry" is ``block_size`` rows from the start of a shard."""

    prefix: int  # prefix rows (text + audio)
    grid: Grid
    padded_rows: int
    sp_factor: int
    nb_pad: int  # 64-row blocks per shard in the mask (columns per shard at block_size 64)
    nqb_pad: int  # 64-row Q blocks per chip in the mask (rows at block_size 64)
    block_size: int

    @property
    def per_frame(self) -> int:
        return self.grid[1] * self.grid[2]

    @property
    def video(self) -> int:
        return self.grid[0] * self.per_frame

    @property
    def logical(self) -> int:
        return self.prefix + self.video

    @property
    def rows(self) -> int:
        return self.padded_rows // self.sp_factor

    @property
    def factor(self) -> int:
        return self.block_size // COMPUTE_BLOCK_ROWS

    @property
    def entries(self) -> int:
        """Entries per shard that hold rows."""
        return -(-self.rows // self.block_size)

    @property
    def entries_pad(self) -> int:
        """Mask columns per shard."""
        return self.nb_pad // self.factor

    @property
    def q_rows(self) -> int:
        """Mask rows per chip."""
        return self.nqb_pad // self.factor

    def entry_id(self, row: int) -> int:
        """Running number of the entry that holds the packed row ``row`` (shard-major)."""
        return (row // self.rows) * self.entries + (row % self.rows) // self.block_size

    @property
    def real_entries(self) -> int:
        """Entries that hold at least one real row. Their running numbers are 0 .. real_entries - 1."""
        return self.entry_id(self.logical - 1) + 1

    @property
    def prefix_entries(self) -> int:
        return self.entry_id(self.prefix - 1) + 1 if self.prefix else 0

    @property
    def real_shards(self) -> int:
        return (self.logical - 1) // self.rows + 1

    def entry_rows(self, entry: int) -> Tuple[int, int]:
        """Packed rows ``[start, end)`` of a real entry, cut at the shard end and at the logical length."""
        shard, local = divmod(entry, self.entries)
        start = shard * self.rows + local * self.block_size
        return start, min(start + self.block_size, (shard + 1) * self.rows, self.logical)


def _geometry(
    n_prefix_rows: int,
    frames: int,
    h_tok: int,
    w_tok: int,
    padded_rows: int,
    *,
    sp_factor: int,
    nb_pad: int,
    block_size: int,
    nqb_pad: Optional[int],
) -> _Geometry:
    grid = _check_grid((frames, h_tok, w_tok))
    prefix, padded_rows, sp_factor, nb_pad, block_size = (
        int(n_prefix_rows),
        int(padded_rows),
        int(sp_factor),
        int(nb_pad),
        int(block_size),
    )
    nqb_pad = nb_pad if nqb_pad is None else int(nqb_pad)
    if prefix < 0:
        raise ValueError(f"n_prefix_rows must not be negative, got {prefix}")
    if block_size not in BLOCK_SIZES:
        raise ValueError(f"block_size must be one of {BLOCK_SIZES}, got {block_size}")
    if sp_factor < 1 or padded_rows < 1 or padded_rows % sp_factor:
        raise ValueError(f"padded_rows {padded_rows} must be a positive multiple of sp_factor {sp_factor}")
    rows = padded_rows // sp_factor
    if rows % TILE_ROWS:
        raise ValueError(f"rows per shard must be a multiple of {TILE_ROWS}, got {rows} ({padded_rows} / {sp_factor})")
    logical = prefix + grid[0] * grid[1] * grid[2]
    if logical > padded_rows:
        raise ValueError(f"the layout has {logical} rows, more than padded_rows {padded_rows}")
    factor = block_size // COMPUTE_BLOCK_ROWS
    blocks = -(-rows // COMPUTE_BLOCK_ROWS)
    if nb_pad % (TILE_ROWS * factor):
        raise ValueError(f"nb_pad {nb_pad} must be a multiple of {TILE_ROWS * factor} at block_size {block_size}")
    if nb_pad < blocks:
        raise ValueError(f"nb_pad {nb_pad} is less than the {blocks} blocks of a {rows}-row shard")
    if nqb_pad % factor or nqb_pad < blocks:
        raise ValueError(f"nqb_pad {nqb_pad} must be a multiple of {factor} and at least {blocks}")
    return _Geometry(prefix, grid, padded_rows, sp_factor, nb_pad, nqb_pad, block_size)


# -------------------------------------------------------------------------------------------------- Numbers of one mask


@dataclass(frozen=True)
class WindowMaskStats:
    """Counts of one window mask. "Block" = one mask entry (``block_size`` rows) with at least one real row;
    a "pair" is (Q block, K block)."""

    window: Window  # the window as used: every axis cut to the grid
    border: str
    forced: bool  # force_block_per_shard
    grid: Grid
    prefix_rows: int
    logical_rows: int
    padded_rows: int
    sp_factor: int
    rows_per_shard: int
    block_size: int
    nb_pad: int
    nqb_pad: int
    real_blocks: int
    prefix_blocks: int  # blocks that hold a prefix row
    real_pairs: int  # real_blocks ** 2
    kept_pairs: int  # every kept pair (window, prefix and forced)
    forced_pairs: int  # pairs kept only because of force_block_per_shard
    prefix_pairs: int  # pairs the prefix rules alone keep
    blocks_per_query_min: int
    blocks_per_query_mean: float
    blocks_per_query_max: int
    empty_shards: int  # shards with no real row: nothing can be forced there
    # kept pairs by (shard of the Q block, shard of the K block); None from the predictor
    kept_by_shard: Optional[Tuple[Tuple[int, ...], ...]] = None

    @property
    def kept_fraction(self) -> float:
        return self.kept_pairs / self.real_pairs

    @property
    def forced_fraction(self) -> float:
        return self.forced_pairs / self.real_pairs

    @property
    def prefix_only_fraction(self) -> float:
        return self.prefix_pairs / self.real_pairs

    @property
    def kept_per_query_shard(self) -> Optional[Tuple[int, ...]]:
        """Kept pairs of the Q blocks of each chip: the work each chip does."""
        return None if self.kept_by_shard is None else tuple(sum(row) for row in self.kept_by_shard)

    @property
    def kept_per_key_shard(self) -> Optional[Tuple[int, ...]]:
        """Kept pairs whose K block sits in each shard: the work of each ring iteration."""
        return None if self.kept_by_shard is None else tuple(sum(col) for col in zip(*self.kept_by_shard))

    def same_counts(self, other: "WindowMaskStats") -> bool:
        """Whether two stats agree on the layout and on every count. Left out: the per-shard table (the
        predictor has none) and the mask's padding (``nb_pad``, ``nqb_pad``), which changes no count."""
        mine, theirs = asdict(self), asdict(other)
        for name in ("kept_by_shard", "nb_pad", "nqb_pad"):
            mine.pop(name)
            theirs.pop(name)
        return mine == theirs

    def to_dict(self) -> dict:
        out = asdict(self)
        out["kept_fraction"] = self.kept_fraction
        out["forced_fraction"] = self.forced_fraction
        out["prefix_only_fraction"] = self.prefix_only_fraction
        out["kept_per_query_shard"] = self.kept_per_query_shard
        out["kept_per_key_shard"] = self.kept_per_key_shard
        return out


def _stats(
    geo: _Geometry,
    window: Window,
    border: str,
    forced: bool,
    *,
    kept_pairs: int,
    forced_pairs: int,
    per_query: Tuple[int, float, int],
    kept_by_shard: Optional[Tuple[Tuple[int, ...], ...]],
) -> WindowMaskStats:
    n, p = geo.real_entries, geo.prefix_entries
    return WindowMaskStats(
        window=window,
        border=border,
        forced=forced,
        grid=geo.grid,
        prefix_rows=geo.prefix,
        logical_rows=geo.logical,
        padded_rows=geo.padded_rows,
        sp_factor=geo.sp_factor,
        rows_per_shard=geo.rows,
        block_size=geo.block_size,
        nb_pad=geo.nb_pad,
        nqb_pad=geo.nqb_pad,
        real_blocks=n,
        prefix_blocks=p,
        real_pairs=n * n,
        kept_pairs=kept_pairs,
        forced_pairs=forced_pairs,
        prefix_pairs=p * n + (n - p) * p,
        blocks_per_query_min=per_query[0],
        blocks_per_query_mean=per_query[1],
        blocks_per_query_max=per_query[2],
        empty_shards=geo.sp_factor - geo.real_shards,
        kept_by_shard=kept_by_shard,
    )


# -------------------------------------------------------------------------------- Token-level reference (small layouts)


def _need_numpy() -> None:
    if np is None:
        raise RuntimeError("this function needs numpy; the predictor and the quantiser do not")


def _axis_bounds(n: int, a: int, border: str):
    """``lo[x]``, ``hi[x]`` (inclusive) of :func:`axis_window` for every ``x`` of an axis."""
    bounds = [axis_window(x, n, a, border) for x in range(n)]
    return (
        np.array([b[0] for b in bounds], dtype=np.int32),
        np.array([b[1] for b in bounds], dtype=np.int32),
    )


def window_token_pairs(
    n_prefix_rows: int,
    frames: int,
    h_tok: int,
    w_tok: int,
    window: Optional[Sequence[int]],
    *,
    border: str = "shift",
    max_rows: int = TOKEN_REFERENCE_MAX_ROWS,
):
    """Which token pairs the window allows: a bool array ``[rows, rows]`` over the unpadded packed sequence,
    ``[q, k]`` true when row ``q`` attends row ``k``. Written straight from the token rule, one comparison per
    axis and pair; quadratic, so for small layouts only (``max_rows``)."""
    _need_numpy()
    grid = _check_grid((frames, h_tok, w_tok))
    prefix = int(n_prefix_rows)
    if prefix < 0:
        raise ValueError(f"n_prefix_rows must not be negative, got {prefix}")
    video = grid[0] * grid[1] * grid[2]
    rows = prefix + video
    if rows > max_rows:
        raise ValueError(f"the token-level reference is for small layouts: {rows} rows > {max_rows}")
    win = clip_window(window, grid)
    allowed = np.zeros((rows, rows), dtype=bool)
    allowed[:prefix, :] = True
    allowed[:, :prefix] = True
    coords = np.unravel_index(np.arange(video), grid)
    pairs = np.ones((video, video), dtype=bool)
    for axis in range(3):
        lo, hi = _axis_bounds(grid[axis], win[axis], border)
        x = coords[axis]
        pairs &= (x[None, :] >= lo[x][:, None]) & (x[None, :] <= hi[x][:, None])
    allowed[prefix:, prefix:] = pairs
    return allowed


# ------------------------------------------------------------------------------------------------------- The block mask


def _video_block_pairs(va, vb, geo: _Geometry, window: Window, border: str):
    """``[n, n]`` bool: block ``i`` (video tokens ``[va[i], vb[i])`` in raster order) holds a token that attends
    a token of block ``j``.

    Each block is cut into runs inside one token row, ``(frame, row, first column, last column)``. Along an axis
    the keys a run of queries attends form one interval (the bounds of :func:`axis_window` never fall as the
    query moves up, and the intervals of neighbours touch), so two runs hold an allowed pair exactly when the
    key run's frame and row lie in the query run's frame and row intervals and its columns meet the query
    run's column interval.
    """
    frames, h_tok, w_tok = geo.grid
    lo_t, hi_t = _axis_bounds(frames, window[0], border)
    lo_h, hi_h = _axis_bounds(h_tok, window[1], border)
    lo_w, hi_w = _axis_bounds(w_tok, window[2], border)

    n = int(va.shape[0])
    first_row = va // w_tok  # raster row = frame * h_tok + row
    last_row = (vb - 1) // w_tok
    counts = last_row - first_row + 1
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    total = int(counts.sum())
    owner = np.repeat(np.arange(n), counts)
    raster = first_row[owner] + (np.arange(total) - starts[owner])
    seg_t = (raster // h_tok).astype(np.int32)
    seg_h = (raster % h_tok).astype(np.int32)
    seg_a = np.where(raster == first_row[owner], va[owner] - raster * w_tok, 0).astype(np.int32)
    seg_b = np.where(raster == last_row[owner], vb[owner] - 1 - raster * w_tok, w_tok - 1).astype(np.int32)
    q_t0, q_t1 = lo_t[seg_t], hi_t[seg_t]
    q_h0, q_h1 = lo_h[seg_h], hi_h[seg_h]
    q_c0, q_c1 = lo_w[seg_a], hi_w[seg_b]

    out = np.zeros((n, n), dtype=bool)
    ends = starts + counts
    i = 0
    while i < n:
        # as many whole blocks as fit the cell budget, at least one
        limit = starts[i] + max(int(counts[i]), _CHUNK_CELLS // max(total, 1))
        j = max(i + 1, int(np.searchsorted(ends, limit, side="right")))
        a0, a1 = int(starts[i]), int(ends[j - 1])
        cells = (seg_t[None, :] >= q_t0[a0:a1, None]) & (seg_t[None, :] <= q_t1[a0:a1, None])
        cells &= (seg_h[None, :] >= q_h0[a0:a1, None]) & (seg_h[None, :] <= q_h1[a0:a1, None])
        cells &= (seg_a[None, :] <= q_c1[a0:a1, None]) & (seg_b[None, :] >= q_c0[a0:a1, None])
        by_key_block = np.logical_or.reduceat(cells, starts, axis=1)
        out[i:j] = np.logical_or.reduceat(by_key_block, starts[i:j] - a0, axis=0)
        i = j
    return out


def build_window_block_mask(
    n_prefix_rows: int,
    frames: int,
    h_tok: int,
    w_tok: int,
    padded_rows: int,
    window: Optional[Sequence[int]],
    *,
    sp_factor: int = 8,
    nb_pad: int = 256,
    block_size: int = 64,
    force_block_per_shard: bool = True,
    nqb_pad: Optional[int] = None,
    border: str = "shift",
):
    """The block mask of one window, in the layout ``sparse_ring_sdpa`` reads, and its counts.

    Returns ``(mask, stats)``. ``mask`` is a bool array in the layout of the module docstring (``nqb_pad``
    defaults to ``nb_pad``), built by the rules given there. ``window=None`` is the whole grid: every pair of
    blocks with a real row is kept.

    ``n_prefix_rows`` = rows in front of the video rows (text + audio); ``padded_rows`` = the padded packed
    length (``sp_factor`` x rows per chip); ``nb_pad`` = the padded count of 64-row blocks per shard, the
    capacity's on the dynamic-length path (:func:`nb_pad_for_rows`).
    """
    _need_numpy()
    if border not in BORDERS:
        raise ValueError(f"border must be one of {BORDERS}, got {border!r}")
    geo = _geometry(
        n_prefix_rows,
        frames,
        h_tok,
        w_tok,
        padded_rows,
        sp_factor=sp_factor,
        nb_pad=nb_pad,
        block_size=block_size,
        nqb_pad=nqb_pad,
    )
    win = clip_window(window, geo.grid)
    n = geo.real_entries
    ids = np.arange(n)
    shard, local = ids // geo.entries, ids % geo.entries
    start = shard * geo.rows + local * geo.block_size
    end = np.minimum(np.minimum(start + geo.block_size, (shard + 1) * geo.rows), geo.logical)
    has_prefix = start < geo.prefix
    va = np.maximum(start, geo.prefix) - geo.prefix
    vb = end - geo.prefix
    with_video = np.flatnonzero(vb > va)

    keep = np.zeros((n, n), dtype=bool)
    if with_video.size:
        keep[np.ix_(with_video, with_video)] = _video_block_pairs(va[with_video], vb[with_video], geo, win, border)
    keep[:, has_prefix] = True
    keep[has_prefix, :] = True

    shard_starts = np.arange(geo.real_shards) * geo.entries
    forced_pairs = 0
    if force_block_per_shard:
        kept_in_shard = np.logical_or.reduceat(keep, shard_starts, axis=1)  # [n, real shards]
        for s_k in range(geo.real_shards):
            nothing = ~kept_in_shard[:, s_k]
            keep[nothing, shard_starts[s_k]] = True
            forced_pairs += int(nothing.sum())

    per_query = keep.sum(axis=1)
    by_shard = np.add.reduceat(np.add.reduceat(keep.astype(np.int64), shard_starts, axis=0), shard_starts, axis=1)
    kept_by_shard = [[0] * geo.sp_factor for _ in range(geo.sp_factor)]
    for s_q in range(geo.real_shards):
        for s_k in range(geo.real_shards):
            kept_by_shard[s_q][s_k] = int(by_shard[s_q, s_k])

    mask = np.zeros((geo.sp_factor, geo.q_rows, geo.sp_factor * geo.entries_pad), dtype=bool)
    flat = mask.reshape(geo.sp_factor * geo.q_rows, geo.sp_factor * geo.entries_pad)
    flat[np.ix_(shard * geo.q_rows + local, shard * geo.entries_pad + local)] = keep

    stats = _stats(
        geo,
        win,
        border,
        bool(force_block_per_shard),
        kept_pairs=int(per_query.sum()),
        forced_pairs=forced_pairs,
        per_query=(int(per_query.min()), float(per_query.sum()) / n, int(per_query.max())),
        kept_by_shard=tuple(tuple(row) for row in kept_by_shard),
    )
    return mask, stats


# ------------------------------------------------------------- The same counts without the mask (standard library only)


def predict_window_kept(
    n_prefix_rows: int,
    frames: int,
    h_tok: int,
    w_tok: int,
    padded_rows: int,
    window: Optional[Sequence[int]],
    *,
    sp_factor: int = 8,
    nb_pad: Optional[int] = None,
    block_size: int = 64,
    force_block_per_shard: bool = True,
    nqb_pad: Optional[int] = None,
    border: str = "shift",
) -> WindowMaskStats:
    """The counts :func:`build_window_block_mask` would report, without building the mask and without numpy.

    Not an estimate: for each Q block the allowed keys are written as sorted runs of packed rows and the blocks
    and shards those runs touch are counted, so every count equals the built mask's (the tests compare them;
    stated error 0). Only ``kept_by_shard`` is missing. Cost: one step per Q block for a window that takes whole
    frames, one per Q block and frame of the window otherwise.
    """
    if border not in BORDERS:
        raise ValueError(f"border must be one of {BORDERS}, got {border!r}")
    if nb_pad is None:
        # no mask is built, so its padding is free: the smallest one that is valid at this block size
        rows_per_shard = int(padded_rows) // max(int(sp_factor), 1)
        nb_pad = nb_pad_for_rows(rows_per_shard) * max(int(block_size) // COMPUTE_BLOCK_ROWS, 1)
    geo = _geometry(
        n_prefix_rows,
        frames,
        h_tok,
        w_tok,
        padded_rows,
        sp_factor=sp_factor,
        nb_pad=nb_pad,
        block_size=block_size,
        nqb_pad=nqb_pad,
    )
    win = clip_window(window, geo.grid)
    frames, h_tok, w_tok = geo.grid
    per_frame, prefix, rows = geo.per_frame, geo.prefix, geo.rows
    n, real_shards = geo.real_entries, geo.real_shards
    whole_frame = ((0, per_frame - 1),)
    frame_runs: Dict[tuple, tuple] = {}

    def box(h_first: int, h_last: int, c_first: int, c_last: int) -> Tuple[int, int, int, int]:
        """Rows and columns the queries of token rows ``h_first..h_last``, columns ``c_first..c_last`` attend."""
        return (
            axis_window(h_first, h_tok, win[1], border)[0],
            axis_window(h_last, h_tok, win[1], border)[1],
            axis_window(c_first, w_tok, win[2], border)[0],
            axis_window(c_last, w_tok, win[2], border)[1],
        )

    def runs_in_frame(parts: tuple) -> tuple:
        """Sorted, separate runs ``(first, last)`` of in-frame token indices the query runs ``parts`` (each
        ``(first, last)`` in-frame token index) attend in one frame of their time window."""
        cached = frame_runs.get(parts)
        if cached is not None:
            return cached
        boxes = []
        for u0, u1 in parts:
            h1, a = divmod(u0, w_tok)
            h2, b = divmod(u1, w_tok)
            if h1 == h2:
                boxes.append(box(h1, h1, a, b))
            else:
                boxes.append(box(h1, h1, a, w_tok - 1))
                if h2 - h1 >= 2:
                    boxes.append(box(h1 + 1, h2 - 1, 0, w_tok - 1))
                boxes.append(box(h2, h2, 0, b))
        whole_rows = sorted((r0, r1) for r0, r1, c0, c1 in boxes if c0 == 0 and c1 == w_tok - 1)
        runs = [(r0 * w_tok, r1 * w_tok + w_tok - 1) for r0, r1 in whole_rows]
        for r0, r1, c0, c1 in boxes:
            if c0 == 0 and c1 == w_tok - 1:
                continue
            for r in range(r0, r1 + 1):
                if not any(f0 <= r <= f1 for f0, f1 in whole_rows):
                    runs.append((r * w_tok + c0, r * w_tok + c1))
        runs.sort()
        merged: List[Tuple[int, int]] = []
        for first, last in runs:
            if merged and first <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], last))
            else:
                merged.append((first, last))
        result = tuple(merged)
        frame_runs[parts] = result
        return result

    def key_runs(qa: int, qb: int) -> Iterator[Tuple[int, int]]:
        """Sorted, separate runs of packed rows the video tokens ``qa..qb`` (raster order) attend."""
        if prefix:
            yield 0, prefix - 1
        t_first, t_last = qa // per_frame, qb // per_frame
        if t_first == t_last:
            f0, f1 = axis_window(t_first, frames, win[0], border)
            base = t_first * per_frame
            runs = runs_in_frame(((qa - base, qb - base),))
            if runs == whole_frame:
                yield prefix + f0 * per_frame, prefix + (f1 + 1) * per_frame - 1
                return
            for f in range(f0, f1 + 1):
                offset = prefix + f * per_frame
                for first, last in runs:
                    yield offset + first, offset + last
            return
        parts = []
        for t in range(t_first, t_last + 1):
            base = t * per_frame
            u0 = qa - base if t == t_first else 0
            u1 = qb - base if t == t_last else per_frame - 1
            parts.append(((u0, u1), axis_window(t, frames, win[0], border)))
        for f in range(parts[0][1][0], parts[-1][1][1] + 1):
            here = tuple(part for part, (f0, f1) in parts if f0 <= f <= f1)
            if not here:
                continue
            offset = prefix + f * per_frame
            for first, last in runs_in_frame(here):
                yield offset + first, offset + last

    kept_pairs = forced_pairs = 0
    lowest, highest = n, 0
    entries, block = geo.entries, geo.block_size
    for entry in range(n):
        start, end = geo.entry_rows(entry)
        if start < prefix:
            kept = n
        else:
            blocks = shards = 0
            last_block = last_shard = -1
            for first, last in key_runs(start - prefix, end - 1 - prefix):
                # runs are sorted and separate: a block or shard shared with the run before is counted once
                s0, local0 = divmod(first, rows)
                s1, local1 = divmod(last, rows)
                b0, b1 = s0 * entries + local0 // block, s1 * entries + local1 // block
                blocks += b1 - b0 + (0 if b0 == last_block else 1)
                last_block = b1
                shards += s1 - s0 + (0 if s0 == last_shard else 1)
                last_shard = s1
            forced = real_shards - shards if force_block_per_shard else 0
            forced_pairs += forced
            kept = blocks + forced
        kept_pairs += kept
        lowest, highest = min(lowest, kept), max(highest, kept)
    return _stats(
        geo,
        win,
        border,
        bool(force_block_per_shard),
        kept_pairs=kept_pairs,
        forced_pairs=forced_pairs,
        per_query=(lowest, kept_pairs / n, highest),
        kept_by_shard=None,
    )


def predict_window_kept_fraction(
    n_prefix_rows: int,
    frames: int,
    h_tok: int,
    w_tok: int,
    padded_rows: int,
    window: Optional[Sequence[int]],
    **kwargs,
) -> float:
    """Kept fraction (kept pairs over pairs of blocks with a real row) of a window: :func:`predict_window_kept`."""
    return predict_window_kept(n_prefix_rows, frames, h_tok, w_tok, padded_rows, window, **kwargs).kept_fraction


def padded_rows_for(logical_rows: int, sp_factor: int = 8) -> int:
    """The pipeline's padded packed length: the rows rounded up to ``sp_factor`` x 32."""
    align = int(sp_factor) * TILE_ROWS
    return -(-int(logical_rows) // align) * align


def plan_kept_fractions(
    forwards: Sequence[Tuple[Sequence[int], Optional[Sequence[int]]]],
    n_prefix_rows: int,
    *,
    sp_factor: int = 8,
    **kwargs,
) -> List[Optional[float]]:
    """Block-level kept fraction of every forward of a plan, in the form ``C2SPlan.predict(kept_fractions=...)``
    of ``c2s_schedule`` takes: ``forwards`` holds one ``(grid, window)`` per forward, the result one number per
    forward, ``None`` for a dense one (window ``None`` or the whole grid). Each grid is padded as the pipeline
    pads it; the other keywords go to :func:`predict_window_kept` (``block_size``, ``force_block_per_shard``,
    ``border``)."""
    seen: Dict[tuple, float] = {}
    out: List[Optional[float]] = []
    for grid, window in forwards:
        grid = _check_grid(grid)
        window = normalise_window(window, grid)
        if window is None:
            out.append(None)
            continue
        if (grid, window) not in seen:
            padded = padded_rows_for(int(n_prefix_rows) + grid[0] * grid[1] * grid[2], sp_factor)
            seen[(grid, window)] = predict_window_kept_fraction(
                n_prefix_rows, grid[0], grid[1], grid[2], padded, window, sp_factor=sp_factor, **kwargs
            )
        out.append(seen[(grid, window)])
    return out


# ------------------------------------------------------------------------------- Few distinct windows for many forwards


def _window_volume(window: Window) -> float:
    return float(window[0] * window[1] * window[2])


def quantise_windows(
    windows: Sequence[Optional[Sequence[int]]],
    grid: Sequence[int],
    max_distinct: int,
    *,
    ladders: Optional[Sequence[Sequence[int]]] = None,
    cost: Optional[Callable[[Window], float]] = None,
) -> List[Optional[Window]]:
    """Per-forward windows rounded UP, axis by axis, to a ladder of sizes, so that at most ``max_distinct``
    different sparse windows remain (each one is a mask on the device). The result has one entry per input
    entry; every entry attends at least what its input attends. ``None`` (dense) stays ``None``, and a window
    that reaches the whole grid becomes ``None``; dense forwards are not counted.

    ``ladders`` = three ascending lists of allowed sizes ``(time, height, width)``; the axis size is always
    allowed. Default: the sizes that occur in ``windows``. While more than ``max_distinct`` windows remain, the
    rung whose removal adds the least total ``cost`` is dropped (its windows move up to the next rung).
    ``cost(window)`` defaults to the window's token count; pass the kept fraction of a layout
    (:func:`predict_window_kept_fraction`) to weigh by what the attention really computes.
    """
    grid = _check_grid(grid)
    if max_distinct < 0:
        raise ValueError(f"max_distinct must not be negative, got {max_distinct}")
    clipped = [None if w is None else clip_window(w, grid) for w in windows]
    if ladders is None:
        rungs = [sorted({w[axis] for w in clipped if w is not None} | {grid[axis]}) for axis in range(3)]
    else:
        if len(ladders) != 3:
            raise ValueError("ladders must hold three lists: time, height, width")
        rungs = []
        for axis in range(3):
            sizes = {min(int(v), grid[axis]) for v in ladders[axis]}
            if any(v < 1 for v in sizes):
                raise ValueError(f"ladder sizes must be at least 1, got {list(ladders[axis])}")
            rungs.append(sorted(sizes | {grid[axis]}))
    cost_of = _window_volume if cost is None else cost
    costs: Dict[Window, float] = {}

    def round_up(window: Window, ladder: Sequence[Sequence[int]]) -> Window:
        return tuple(next(r for r in ladder[axis] if r >= window[axis]) for axis in range(3))  # type: ignore

    def quantised(ladder: Sequence[Sequence[int]]) -> List[Optional[Window]]:
        out: List[Optional[Window]] = []
        for w in clipped:
            q = None if w is None else round_up(w, ladder)
            out.append(None if q is None or q == grid else q)
        return out

    def total_cost(result: Sequence[Optional[Window]]) -> float:
        total = 0.0
        for w in result:
            w = grid if w is None else w
            if w not in costs:
                costs[w] = float(cost_of(w))
            total += costs[w]
        return total

    result = quantised(rungs)
    while len({w for w in result if w is not None}) > max_distinct:
        best = None
        for axis in range(3):
            for index in range(len(rungs[axis]) - 1):  # the top rung (the axis) stays
                trial = [list(r) for r in rungs]
                del trial[axis][index]
                candidate = quantised(trial)
                score = (total_cost(candidate), len({w for w in candidate if w is not None}), axis, index)
                if best is None or score < best[0]:
                    best = (score, trial, candidate)
        assert best is not None, "a ladder with only its top rung has no sparse window left"
        rungs, result = best[1], best[2]
    return result


# --------------------------------------------------------------------------------------------------------- Command line


def _parse_dims(text: str, count: int) -> Tuple[int, ...]:
    parts = text.lower().replace(",", "x").split("x")
    if len(parts) != count:
        raise argparse.ArgumentTypeError(f"expected {count} numbers like 107x24x42, got {text!r}")
    return tuple(int(p) for p in parts)


def _parse_list(text: str) -> List[int]:
    return [int(p) for p in text.split(",") if p.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Kept fractions of windows for one layout. The defaults are the 15 s 1344x768 clip with a 39-token prompt."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--prefix-rows", type=int, default=1245, help="text + audio rows (39 + 1206)")
    parser.add_argument("--grid", type=lambda t: _parse_dims(t, 3), default=(107, 24, 42), help="frames x h x w")
    parser.add_argument("--padded-rows", type=int, default=None, help="default: rows rounded up to sp x 32")
    parser.add_argument("--sp", type=int, default=8)
    parser.add_argument("--nb-pad", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--border", choices=BORDERS, default="shift")
    parser.add_argument("--no-force", action="store_true", help="no forced block per shard")
    parser.add_argument("--window", action="append", type=lambda t: _parse_dims(t, 3), help="wt x wh x ww; repeat")
    parser.add_argument("--times", type=_parse_list, default=None, help="table: time windows, e.g. 107,64,32,8")
    parser.add_argument("--heights", type=_parse_list, default=None, help="table: row windows, e.g. 24,16,12,8")
    parser.add_argument("--build", action="store_true", help="also build each mask (numpy) and compare the counts")
    parser.add_argument("--json", action="store_true", help="one JSON line per window instead of text")
    args = parser.parse_args(argv)

    frames, h_tok, w_tok = args.grid
    logical = args.prefix_rows + frames * h_tok * w_tok
    padded = args.padded_rows if args.padded_rows is not None else padded_rows_for(logical, args.sp)
    windows: List[Window] = [tuple(w) for w in (args.window or [])]  # type: ignore
    table = args.times is not None or args.heights is not None
    if table:
        times = args.times or [frames]
        heights = args.heights or [h_tok]
        windows = [(wt, wh, w_tok) for wt in times for wh in heights]
    if not windows:
        parser.error("give --window (repeatable) or --times / --heights")
    common = dict(
        sp_factor=args.sp,
        nb_pad=args.nb_pad,
        block_size=args.block_size,
        force_block_per_shard=not args.no_force,
        border=args.border,
    )
    layout = (args.prefix_rows, frames, h_tok, w_tok, padded)
    results = {}
    for window in windows:
        t0 = time.perf_counter()
        stats = predict_window_kept(*layout, window, **common)
        predict_s = time.perf_counter() - t0
        built = None
        if args.build:
            t0 = time.perf_counter()
            _, built = build_window_block_mask(*layout, window, **common)
            build_s = time.perf_counter() - t0
            if not built.same_counts(stats):
                print(f"MISMATCH for {window}: predicted {stats} built {built}", file=sys.stderr)
                return 1
        results[window] = stats
        if args.json:
            row = stats.to_dict()
            row["predict_s"] = round(predict_s, 4)
            if built is not None:
                row["build_s"] = round(build_s, 4)
                row["kept_by_shard"] = built.kept_by_shard
                row["kept_per_query_shard"] = built.kept_per_query_shard
                row["kept_per_key_shard"] = built.kept_per_key_shard
            print(json.dumps(row))
    if args.json:
        return 0
    first = next(iter(results.values()))
    print(
        f"layout: prefix {first.prefix_rows} + video {frames}x{h_tok}x{w_tok} = {first.logical_rows} rows, padded "
        f"{first.padded_rows} = {first.sp_factor} x {first.rows_per_shard}; block {first.block_size}: "
        f"{first.real_blocks} blocks with a real row, {first.prefix_blocks} with a prefix row; border {args.border}, "
        f"forced block per shard {'off' if args.no_force else 'on'}; prefix rules alone keep "
        f"{100 * first.prefix_only_fraction:.2f} %"
    )
    if args.build:
        print("every row below: predicted counts equal the built mask's")
    if table:
        print("kept % of block pairs (forced % in brackets); rows = time window, columns = row window, full width")
        print("wt \\ wh | " + " | ".join(f"{wh:>14d}" for wh in heights))
        for wt in times:
            cells = [results[(wt, wh, w_tok)] for wh in heights]
            print(
                f"{wt:7d} | "
                + " | ".join(f"{100 * s.kept_fraction:6.2f} ({100 * s.forced_fraction:4.2f})" for s in cells)
            )
        return 0
    for stats in results.values():
        window = stats.window  # as used: cut to the grid
        print(
            f"window {window[0]}x{window[1]}x{window[2]}: kept {100 * stats.kept_fraction:.2f} % "
            f"({stats.kept_pairs} of {stats.real_pairs} pairs), forced {stats.forced_pairs} "
            f"({100 * stats.forced_fraction:.2f} %), blocks per query min {stats.blocks_per_query_min} mean "
            f"{stats.blocks_per_query_mean:.1f} max {stats.blocks_per_query_max}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

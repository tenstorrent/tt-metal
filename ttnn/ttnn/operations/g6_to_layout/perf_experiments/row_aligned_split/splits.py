# row_aligned_split: candidate interleaved work splits for g6_to_layout (R1/R3/R5/R6).
#
# Every rule is a host function (grid_x, grid_y, geometry) -> (num_cores, all_cores, core_args,
# core_tiles_max), the signature of the program descriptor's `_tile_split`, so the bench swaps it in
# with no kernel change: the kernels' BlockWalk already cuts any contiguous flattened tile range
# (tile_begin, num_tiles) into a partial head tile-row block, full-row blocks and a partial tail.
#
#   tile        the op's split_work_to_cores flattened tile range (baseline; the op's own function)
#   rows        whole tile-rows per core, split_work_to_cores over the R tile-rows (min(G, R) cores)
#   rowsceil    ceil(R / G) whole tile-rows per core on as few cores as that needs
#   pieces      rows when R >= G; R < G: each tile-row cut into min(C, floor(G / R)) column pieces,
#               one piece per core (no core crosses a tile-row)
#   opt<k>      the contiguous partition that minimizes max over cores of tiles + k * touched tile-rows
#               (k: per-tile-row cost in tile units); boundaries may cut tile-rows when that lowers the
#               max; cores are then balanced (the greedy's spare capacity spread back over the cores)
#   pick<k>     tile or rows, whichever has the smaller max of tiles + k * touched tile-rows (tile on a tie)
#   auto        THE RECOMMENDATION (graduation.patch): R5 row_major_to_tile only; see split_auto
#   auto35      auto applied to R3 packer_untilize as well (loses on NaN-dense bfp8 inputs)
from __future__ import annotations

import ttnn


def _div_up(a, b):
    return -(-a // b)


def _cores(gx, n):
    return [(k % gx, k // gx) for k in range(n)]


def _even(total, parts):
    """near-equal sizes of `parts` pieces of `total`, larger first (as split_work_to_cores)."""
    q, r = divmod(total, parts)
    return [q + 1 if i < r else q for i in range(parts)]


def _result(gx, gy, ranges):
    """ranges: [(tile_begin, num_tiles)] in core order (row-wise prefix of the grid)."""
    ranges = [r for r in ranges if r[1] > 0]
    n = len(ranges)
    all_cores = ttnn.num_cores_to_corerangeset(n, ttnn.CoreCoord(gx, gy), True)
    args = [(core, rng) for core, rng in zip(_cores(gx, n), ranges)]
    return n, all_cores, args, max(c for _, c in ranges)


def touched_rows(begin, count, cols):
    return (begin + count - 1) // cols - begin // cols + 1


def max_cost(core_args, cols, kappa):
    return max(c + kappa * touched_rows(b, c, cols) for _, (b, c) in core_args)


ORIG_TILE_SPLIT = None  # set by the bench to the descriptor's own _tile_split


def split_tile(gx, gy, geometry):
    return ORIG_TILE_SPLIT(gx, gy, geometry)


def split_rows(gx, gy, geometry):
    rows, cols = geometry.tensor_rows_tiles, geometry.tensor_cols_tiles
    n = min(gx * gy, rows)
    ranges, g = [], 0
    for size in _even(rows, n):
        ranges.append((g * cols, size * cols))
        g += size
    return _result(gx, gy, ranges)


def split_rows_ceil(gx, gy, geometry):
    rows, cols = geometry.tensor_rows_tiles, geometry.tensor_cols_tiles
    per = _div_up(rows, gx * gy)
    ranges = [(g * cols, min(per, rows - g) * cols) for g in range(0, rows, per)]
    return _result(gx, gy, ranges)


def split_row_pieces(gx, gy, geometry):
    """Row-aligned for any R: R >= G -> whole tile-rows (split_rows); R < G -> every tile-row cut into
    k = min(C, floor(G / R)) near-equal column pieces, one piece per core (R * k cores): no core's
    range crosses a tile-row boundary."""
    rows, cols = geometry.tensor_rows_tiles, geometry.tensor_cols_tiles
    G = gx * gy
    if rows >= G:
        return split_rows(gx, gy, geometry)
    k = min(cols, G // rows)
    ranges = []
    for g in range(rows):
        c = 0
        for size in _even(cols, k):
            ranges.append((g * cols + c, size))
            c += size
    return _result(gx, gy, ranges)


def _greedy_end(t, x, total, cols, kappa):
    """Largest e with cost(t, e) <= x for a core starting at tile t (cost = tiles + kappa * rows)."""
    c0 = t % cols
    head = min(cols - c0, total - t)
    if x < kappa + 1:
        return t
    if x < kappa + head:
        return t + int(x - kappa)
    e = t + head
    rem = x - kappa - head
    if e >= total:
        return total
    k = int(rem // (cols + kappa))
    e = min(total, e + k * cols)
    rem -= k * (cols + kappa)
    if e < total and rem - kappa >= 1:
        e = min(total, e + min(cols - 1, int(rem - kappa)))
    return e


def _greedy(x, total, cols, kappa, limit):
    ends, t = [], 0
    while t < total:
        e = _greedy_end(t, x, total, cols, kappa)
        if e == t or len(ends) >= limit:
            return None
        ends.append(e)
        t = e
    return ends


def split_opt(kappa):
    def f(gx, gy, geometry):
        total, cols = geometry.tensor_tiles, geometry.tensor_cols_tiles
        G = gx * gy
        lo, hi = 0.0, float(total + kappa * geometry.tensor_rows_tiles)
        for _ in range(80):
            mid = (lo + hi) / 2
            if _greedy(mid, total, cols, kappa, G) is None:
                lo = mid
            else:
                hi = mid
        # Smallest feasible max cost is hi. Re-cut with every core allowed hi, but walk from both
        # ends is not needed: the greedy keeps each core <= hi, which is the model's optimum.
        ends = _greedy(hi + 1e-9, total, cols, kappa, G)
        ranges, t = [], 0
        for e in ends:
            ranges.append((t, e - t))
            t = e
        return _result(gx, gy, ranges)

    return f


def split_pick(kappa):
    def f(gx, gy, geometry):
        a = split_tile(gx, gy, geometry)
        b = split_rows(gx, gy, geometry)
        cols = geometry.tensor_cols_tiles
        return b if max_cost(b[2], cols, kappa) < max_cost(a[2], cols, kappa) else a

    return f


def lookup(name):
    if name == "tile":
        return split_tile
    if name == "rows":
        return split_rows
    if name == "rowsceil":
        return split_rows_ceil
    if name == "pieces":
        return split_row_pieces
    if name == "auto":
        return split_auto
    if name == "auto35":
        return lambda gx, gy, g: split_auto(gx, gy, g, ("R3", "R5"))
    if name.startswith("opt"):
        return split_opt(float(name[3:]))
    if name.startswith("pick"):
        return split_pick(float(name[4:]))
    raise KeyError(name)


# --- the candidate rule ------------------------------------------------------------------------
# CONTEXT is set by the caller before planning: {"regime": "R1" | "R3" | "R5" | "R6", "source_dram": bool}.
CONTEXT = {"regime": "R1", "source_dram": True}
# Regimes the rule re-splits. R1 (bf16 TILE -> RM) measured flat to worse on every row-aligned split
# (c271 +25%, x11 +15%, c295 +3.6%); R6 (RM -> bfp8 TILE) is bound by its reader's per-byte bfp8
# conditioning, so the busiest core's bytes rule it (x8 +40%, x10 +34% with whole rows); R3 wins on
# finite inputs (c29 -6%, x9 -4%, x14 -4%) but loses on NaN-dense ones (x17 +35%, x19 +49% at 1% NaN):
# variant "auto35" adds it, "auto" (the recommendation) is R5 only.
AUTO_REGIMES = ("R5",)
# Per-core cost of a split in tile units: tiles + READ_WEIGHT * row transactions, one per live row of
# every touched tile-row (min(32, H - 32 * ht) of them).
READ_WEIGHT = 0.25


def _row_reads(begin, count, geometry):
    cols = geometry.tensor_cols_tiles
    first, last = begin // cols, (begin + count - 1) // cols
    reads = 0
    for g in range(first, last + 1):
        ht = g % geometry.image_rows_tiles
        reads += min(32, geometry.height - 32 * ht)
    return reads


def core_cost(core_args, geometry, weight=READ_WEIGHT):
    return max(c + weight * _row_reads(b, c, geometry) for _, (b, c) in core_args)


def segments(core_args, cols):
    return sum(touched_rows(b, c, cols) for _, (b, c) in core_args)


def split_auto(gx, gy, geometry, regimes=None):
    """AUTO_REGIMES (R5 row_major_to_tile; "auto35" adds R3 packer_untilize); the others keep the tile split.
    The row-aligned split is whole tile-rows (R >= G) or column pieces of one tile-row (R < G).
    1. DRAM source, R >= G, full 32-row tile-rows (H >= 32), and the tile split cuts at least G / 2
       tile-rows at core boundaries: whole tile-rows. The time then follows the grid-wide count of
       tile-row segments (each one 32 DRAM row transactions, plus one NaN-marks page in R3), not the
       busiest core's bytes (y128: +60% bytes on 18 cores, -16% time).
    2. Otherwise the row-aligned split when its busiest core costs no more than the tile split's
       (tiles + row transactions / 4)."""
    tile = split_tile(gx, gy, geometry)
    if CONTEXT["regime"] not in (regimes or AUTO_REGIMES):
        return tile
    G = gx * gy
    cols = geometry.tensor_cols_tiles
    aligned = split_row_pieces(gx, gy, geometry)
    if (
        CONTEXT["source_dram"]
        and geometry.tensor_rows_tiles >= G
        and geometry.height >= 32
        and 2 * (segments(tile[2], cols) - segments(aligned[2], cols)) >= G
    ):
        return aligned
    return aligned if core_cost(aligned[2], geometry) <= core_cost(tile[2], geometry) else tile


def regime_of(to_tile, in_bf8b, out_bf8b):
    if to_tile:
        return "R6" if out_bf8b else "R5"
    return "R3" if in_bf8b else "R1"

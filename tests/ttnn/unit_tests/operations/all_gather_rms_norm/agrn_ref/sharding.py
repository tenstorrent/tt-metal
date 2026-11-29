# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for building **legal** sharded MemoryConfigs in golden tests.

Two entry points:

- ``shard_config`` — explicit geometry: assembles a ShardSpec + MemoryConfig from
  given pieces (shard shape + grid + memory layout), does the bookkeeping and then
  **asserts the result is legal** against the gates the real data-movement ops
  enforce. Use when the geometry itself is what a caller needs to pin.

- ``auto_shard_config`` — derived geometry: given a tensor shape, dtype, page layout and a
  shard strategy, it **auto-decides** a legal shard spec: rounds extents to the
  layout/dtype granule, splits across the grid using only clean divisors, and
  returns a config that abides by the rules by construction (then asserts it).
  Pass ``grid=`` to bound the core grid; if omitted it is read from ``device``.

Why a dedicated module: ``ttnn.from_torch(memory_config=...)``,
``ttnn.to_memory_config(...)`` and ``ttnn.allocate_tensor_on_device(...)`` all
**silently accept** sharded configs that a real op rejects — a from_torch
round-trip is NOT a legality test. The constraints these functions enforce
(HW-verified via ``ttnn.interleaved_to_sharded``):

- TILE layout: both shard axes must be multiples of the 32x32 tile
  (``tensor_layout.cpp`` ``get_shard_align_error``).
- ROW_MAJOR layout: the shard *page* (shard_width * element_size) must be a
  multiple of the L1 alignment (``interleaved_to_sharded_op.cpp:83-87``;
  ``"Shard page size must currently have L1 aligned page size"``). Holds for
  HEIGHT sharding too (shard width == full width), so non-aligned widths are
  padded up to the granule.
- Shard grid must fit the live device compute grid (harvested parts are < 8x8).

The L1 alignment is read from the nanobind (``ttnn._ttnn.device.get_l1_alignment``),
never hardcoded — it is arch-specific.
"""

from __future__ import annotations

import enum
import math

import ttnn

_TILE = 32


class Split(enum.Enum):
    """How ``auto_shard_config`` distributes a granule-count across the grid.

    PAD  — ceil-split: ``per_core = ceil(count / cap)`` over the fewest cores that
           cover it; the last shard is padded. Uses the requested parallelism even
           for awkward counts (17 tiles / 8 cores -> 6 cores x 3 tiles). Default.
    EVEN — largest divisor of the count that is <= cap: every shard is identical
           with no padding, but a count coprime to the grid uses fewer cores
           (17 tiles / 8 cores -> 1 core x 17 tiles). Never errors.
    """

    PAD = "pad"
    EVEN = "even"

# Row-major element footprint per ttnn dtype (drives the width granule + the
# page-alignment assertion). Mirrors interleaved_to_sharded's element_size().
# Block floats (bf8b/bf4b) are tile-only in practice, so their RM byte size is
# only nominal; the RM page check is skipped for TILE layout anyway.
_DTYPE_BYTES = {
    ttnn.float32:   4,
    ttnn.bfloat16:  2,
    ttnn.bfloat8_b: 1,
    ttnn.uint32:    4,
    ttnn.int32:     4,
    ttnn.uint16:    2,
    ttnn.uint8:     1,
}

# A ttnn.ShardStrategy -> sharded ttnn.TensorMemoryLayout. ShardSpec/MemoryConfig
# only need the layout, so the layout is the canonical form used everywhere here.
_ST_TO_ML = {
    ttnn.ShardStrategy.HEIGHT: ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.ShardStrategy.WIDTH:  ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.ShardStrategy.BLOCK:  ttnn.TensorMemoryLayout.BLOCK_SHARDED,
}
_SHARDED_ML = frozenset(_ST_TO_ML.values())


def l1_alignment_bytes() -> int:
    """L1 page alignment in bytes for the active architecture (from the
    nanobind, not hardcoded). 16 on Wormhole/Blackhole."""
    return int(ttnn._ttnn.device.get_l1_alignment())


def _dtype_bytes(dtype) -> int:
    try:
        return _DTYPE_BYTES[dtype]
    except KeyError as e:
        raise ValueError(
            f"unknown element size for dtype {dtype}; add it to _DTYPE_BYTES"
        ) from e


def _ceildiv(n, m):
    return -(-n // m)


def _largest_divisor_leq(n, cap):
    """Largest d that divides n with 1 <= d <= cap. Always returns >= 1."""
    for d in range(min(n, cap), 0, -1):
        if n % d == 0:
            return d
    return 1


def _split(count, cap, split):
    """Split `count` granules across at most `cap` cores into UNIFORM shards,
    returning (ncores, granules_per_core). See `Split` for the two policies.

    PAD : per_core = ceil(count / cap) (smallest shard that fits in `cap` cores),
          ncores = ceil(count / per_core) (fewest cores covering it, so no core is
          all padding). 17/8 -> (6, 3), last shard one granule padded.
    EVEN: ncores = largest divisor of count that is <= cap; per_core = count /
          ncores (exact, no padding). 17/8 -> (1, 17).
    """
    if split is Split.EVEN:
        ncores = _largest_divisor_leq(count, cap)
        return ncores, count // ncores
    per_core = _ceildiv(count, cap)
    return _ceildiv(count, per_core), per_core


def _corerangeset_for_ncores(ncores, gx, gy):
    """Row-major CoreRangeSet covering exactly `ncores` cores of a `gx`-wide grid.

    Fills complete rows first, then a partial last row (e.g. 47 cores on an 8-wide
    grid -> a 8x5 block + a 7-core row). This is the 2D generalization of the old
    one-column / one-row grids: it lets HEIGHT sharding use the whole grid instead
    of a single line of `gy` cores. Assumes ncores <= gx*gy.
    """
    full_rows, rem = divmod(ncores, gx)
    ranges = []
    if full_rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return ttnn.CoreRangeSet(set(ranges))


def _to_memory_layout(strategy):
    """Normalize a ttnn.ShardStrategy or a sharded ttnn.TensorMemoryLayout to the
    TensorMemoryLayout enum (the canonical form)."""
    if isinstance(strategy, ttnn.ShardStrategy):
        return _ST_TO_ML[strategy]
    if strategy in _SHARDED_ML:
        return strategy
    raise ValueError(
        f"strategy must be a sharded ShardStrategy/TensorMemoryLayout, got {strategy!r}"
    )


def _to_core_range_set(grid):
    """Normalize a grid descriptor to a CoreRangeSet (a rectangle from (0,0)).
    Accepts CoreRangeSet (passed through), CoreGrid, CoreCoord, or an (x, y)."""
    if isinstance(grid, ttnn.CoreRangeSet):
        return grid
    if isinstance(grid, (ttnn.CoreGrid, ttnn.CoreCoord)):
        x, y = grid.x, grid.y
    elif isinstance(grid, (tuple, list)) and len(grid) == 2:
        x, y = int(grid[0]), int(grid[1])
    else:
        raise TypeError(f"unsupported grid type: {type(grid)!r}")
    return ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))}
    )


def _grid_xy(grid, device):
    """(x, y) extent to distribute over: from `grid` if given, else the live
    device compute grid."""
    if grid is None:
        if device is None:
            raise ValueError("auto_shard_config needs either grid= or device=")
        grid = device.compute_with_storage_grid_size()
        return grid.x, grid.y
    gs = _to_core_range_set(grid).bounding_box().grid_size()
    return gs.x, gs.y


def _shard_granule(layout, dtype):
    """(height, width) granule in elements a shard edge must align to.
    TILE -> (32, 32). ROW_MAJOR -> (1, L1_align / gcd(elem_bytes, L1_align))
    (width 8 for bf16, 4 for fp32 at 16B alignment)."""
    if layout == ttnn.TILE_LAYOUT:
        return _TILE, _TILE
    al = l1_alignment_bytes()
    return 1, al // math.gcd(_dtype_bytes(dtype), al)


def assert_legal_shard(memory_config, *, layout, dtype, device=None):
    """Refuse a *degenerate* sharded config — one that from_torch /
    allocate_tensor_on_device / to_memory_config silently accept but a real
    data-movement op rejects. Mirrors the HW-verified gates:

    - shard grid fits the live device compute grid (checked only if `device`
      is given — the others are device-free),
    - TILE shards are 32x32,
    - RM shard page (width * element_size) is L1-aligned (from the nanobind).

    Interleaved configs are a no-op.
    """
    ss = memory_config.shard_spec
    if ss is None:
        return
    sh, sw = int(ss.shape[0]), int(ss.shape[1])
    if device is not None:
        g = device.compute_with_storage_grid_size()
        gs = ss.grid.bounding_box().grid_size()
        assert gs.x <= g.x and gs.y <= g.y, (
            f"shard grid {gs.x}x{gs.y} exceeds live compute grid {g.x}x{g.y}"
        )
    if layout == ttnn.TILE_LAYOUT:
        assert sh % _TILE == 0 and sw % _TILE == 0, (
            f"TILE shard {sh}x{sw} must be a multiple of {_TILE}x{_TILE}"
        )
    else:
        al, nb = l1_alignment_bytes(), _dtype_bytes(dtype)
        assert (sw * nb) % al == 0, (
            f"RM shard page {sw * nb}B (width {sw} x {nb}B) is not {al}B L1-aligned"
        )


def shard_config(
    shard_shape,
    grid,
    tensor_memory_layout,
    *,
    layout,
    dtype,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
    buffer_type=ttnn.BufferType.L1,
    device=None,
):
    """Assemble a sharded MemoryConfig from an explicit ShardSpec, then assert
    it is legal.

    Args:
        shard_shape: per-core [height, width] (elements).
        grid: ttnn.CoreRangeSet / CoreGrid / CoreCoord / (x, y) — the cores.
        tensor_memory_layout: ttnn.TensorMemoryLayout.{HEIGHT,WIDTH,BLOCK}_SHARDED.
        layout, dtype: needed only for the legality assertion (TILE vs RM, page).
        orientation, buffer_type: shard orientation / L1|DRAM (default L1).
        device: if given, the grid-bounds assertion is checked against it.
    """
    spec = ttnn.ShardSpec(
        _to_core_range_set(grid),
        [int(shard_shape[0]), int(shard_shape[1])],
        orientation,
    )
    cfg = ttnn.MemoryConfig(tensor_memory_layout, buffer_type, spec)
    assert_legal_shard(cfg, layout=layout, dtype=dtype, device=device)
    return cfg


def auto_shard_config(
    shape,
    strategy,
    *,
    layout,
    dtype,
    device=None,
    grid=None,
    split=Split.PAD,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
    buffer_type=ttnn.BufferType.L1,
):
    """Derive a legal shard config for `shape`/`dtype`/`layout`.

    Rounds extents up to the layout/dtype granule (so non-aligned shapes work via
    padding), then splits each sharded axis across the grid per `split` (capped to
    the grid). Never errors, never skips. The result is asserted legal before
    return.

    Args:
        shape: full logical tensor shape (any rank; reduced to rows x cols).
        strategy: ttnn.ShardStrategy.{HEIGHT,WIDTH,BLOCK} or the matching
            ttnn.TensorMemoryLayout.*_SHARDED.
        layout: ttnn.TILE_LAYOUT or ttnn.ROW_MAJOR_LAYOUT.
        dtype: ttnn dtype (sets element size for the RM page granule).
        device: live device — required if `grid` is omitted (grid read from it).
        grid: ttnn.CoreGrid / CoreCoord / CoreRangeSet / (x, y) bound to split
            over. If None, taken from device.compute_with_storage_grid_size().
        split: Split.PAD (default; ceil-split, pad last shard, use the cores) or
            Split.EVEN (largest divisor <= grid; equal shards, no padding, may use
            fewer cores). See `Split`.
        orientation: shard orientation (auto layout assumes ROW_MAJOR grid map).
        buffer_type: L1 (default) or DRAM.
    """
    ML = ttnn.TensorMemoryLayout
    ml = _to_memory_layout(strategy)
    gx, gy = _grid_xy(grid, device)

    h_gran, w_gran = _shard_granule(layout, dtype)
    # Tile-padding is applied PER-DIMENSION: the inner height (shape[-2]) is padded
    # to the granule within each outer (batch/channel) slab, so the true granule-row
    # count is prod(outer) * ceildiv(H, h_gran). Collapsing all leading dims and
    # ceildiv-ing once — ceildiv(prod(shape[:-1]), h_gran) — undercounts whenever H is
    # not granule-aligned (e.g. 4x8x47x256: 47 collapses to 47 granule-rows, but the
    # real tile-padded tensor is 4*8*ceil(47/32)=64), yielding a shard spec that fails
    # tensor_spec.cpp shard_grid_fit. The width axis (shape[-1]) is already per-dim.
    if len(shape) >= 2:
        hg = math.prod(shape[:-2]) * _ceildiv(shape[-2], h_gran)  # padded extents in granule units
    else:
        hg = _ceildiv(math.prod(shape[:-1]), h_gran)
    wg = _ceildiv(shape[-1], w_gran)

    if ml == ML.HEIGHT_SHARDED:
        # HEIGHT sharding is embarrassingly parallel — each core owns full-W rows and
        # reduces locally — so spread the tile-rows over the WHOLE 2D grid, not a
        # single column. `_split` over gx*gy picks the fewest cores that cover hg,
        # laid out row-major (full rows + a partial last row) by _corerangeset_for_ncores.
        ncores, per_h = _split(hg, gx * gy, split)
        core_grid = _corerangeset_for_ncores(ncores, gx, gy)
        shard_shape = [per_h * h_gran, wg * w_gran]
    elif ml == ML.WIDTH_SHARDED:
        # WIDTH sharding splits the reduced dim into `ncores` slices, each core holding
        # a W-slice of the full-height rows. Spread those slices over the WHOLE 2D grid
        # (row-major, full rows + a partial last row) — a width tensor with more than gx
        # slices legitimately spans multiple grid rows (e.g. 13 slices = 8+5). A
        # consuming op must derive its slice→core map from the shard spec, not assume a
        # single-row group; if it can't, that is an op defect this config should expose.
        ncores, per_w = _split(wg, gx * gy, split)
        core_grid = _corerangeset_for_ncores(ncores, gx, gy)
        shard_shape = [hg * h_gran, per_w * w_gran]
    else:  # BLOCK -> 2D rectangle (rows->y, cols->x)
        ny, per_h = _split(hg, gy, split)
        nx, per_w = _split(wg, gx, split)
        core_grid = ttnn.CoreGrid(y=ny, x=nx)
        shard_shape = [per_h * h_gran, per_w * w_gran]

    return shard_config(
        shard_shape, core_grid, ml,
        layout=layout, dtype=dtype, orientation=orientation,
        buffer_type=buffer_type, device=device,
    )

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""VSA tile geometry for MiniMax-H3.

Host-side and pure torch. Lays a packed sequence out as VSA tiles inside a ladder rung. The sequence is given as
ordered segments, as FastVideo's ``_h3_segment_tile_geometry`` takes it: an ``int`` is a dense run (text, audio, an
image or a dense reference), a ``(t, h, w)`` token grid is a video region, the last one the generated video and every
earlier one a reference video.

- Each video region is partitioned cube-major into tiles of one shared shape (``VSA_TILE_SHAPES``: 64, 128 or 256
  tokens), ragged edges allowed (partial tiles at each dimension's tail).
- Every dense segment is chopped into tile-sized chunks that never cross a segment boundary.
- Tile order is ``[dense chunks][region 0 tiles][region 1 tiles]...[target tiles]``; ``region_spans`` holds each
  region's ``[start, end)`` range in it.
- Each SP shard holds ``rung / sp`` rows as tile slots of ``tile_size`` rows, every slot ``blocks_per_tile``
  consecutive 64-row blocks (the fine op's block), and an equal share (within one) of the real tiles: dense tiles are
  dealt round-robin to the front of the shards, then the video tiles, in tile order, are cut into one contiguous run
  per shard, so each region is at most ``sp`` contiguous runs. A tile's real rows sit at its head. Every other slot
  is pad (count 0), as is the 32-row block that ends a shard when ``rung / sp`` is an odd multiple of 32.

The rung comes from the bucket ladder (``vsa_min_padded_len`` is what it must hold), so the tile layout never changes
the rung a request runs at.

The video partition and valid-count math is a port of FastVideo's geometry builders (``get_tile_partition_indices`` /
``construct_variable_block_sizes``, vendored under ``models/tt_dit/tests/models/minimax_h3/vsa_reference/``) and is
cross-checked against them by ``test_vsa_geometry_minimax_h3.py``.

Unlike FastVideo, which scatters into a padded tile buffer inside each attention call, this layout IS the
device-resident sequence: the reorder happens once on host at model input, RoPE tables and AdaLN row indices follow
the same permutation, and the output is unpacked once at the end. Pad rows therefore carry garbage activations
through the model; correctness never depends on their values -- the fine stage masks them via per-block valid
counts, the coarse stage pools through per-tile valid counts (pad columns weigh zero), and pad-row outputs are
dropped at unpacking.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ...utils.torch_threads import cap_torch_threads_to_half_the_cpus
from .packing import MiniMaxH3PackedSequence

# A packed-order segment: a dense run's row count, or a video region's (t, h, w) token grid.
Segment = int | tuple[int, int, int]

# Tile cubes by token count, FastVideo's ``VSA_H3_TILE_SHAPES``: the only shapes a student is trained on.
VSA_TILE_SHAPES: dict[int, tuple[int, int, int]] = {64: (4, 4, 4), 128: (4, 4, 8), 256: (4, 8, 8)}
# The op's 64-row compute block: a tile is ``tile_size / VSA_BLOCK_ROWS`` consecutive blocks; ``block_size`` passed to
# the op is the tile size.
VSA_BLOCK_ROWS = 64
# The default tile size, one block.
VSA_TILE_TOKENS = 64


def vsa_tile_shape(tile_size: int) -> tuple[int, int, int]:
    """The cube of a ``tile_size``-token tile."""
    if tile_size not in VSA_TILE_SHAPES:
        raise ValueError(f"VSA tile size must be one of {sorted(VSA_TILE_SHAPES)} tokens, got {tile_size!r}")
    return VSA_TILE_SHAPES[tile_size]


def chop_prefix_segments(prefix_segments: tuple[int, ...], tile_tokens: int) -> list[int]:
    """Chunk sizes for 1D dense segments, segment-pure (a chunk never crosses a boundary).

    Mirrors the dense loop of FastVideo's ``_h3_segment_tile_geometry``: each segment contributes
    ``segment // tile_tokens`` full chunks plus one ragged tail chunk. Zero-length segments are skipped, as upstream's
    builder does.
    """
    sizes: list[int] = []
    for segment in prefix_segments:
        if segment < 0:
            raise ValueError(f"prefix segments must be non-negative, got {prefix_segments}")
        full, rem = divmod(segment, tile_tokens)
        sizes.extend([tile_tokens] * full)
        if rem:
            sizes.append(rem)
    return sizes


def video_tile_partition_indices(video_grid: tuple[int, int, int], tile_shape: tuple[int, int, int]) -> torch.Tensor:
    """Video-row order after cube-major ``tile_shape`` tiling; ragged tails allowed.

    Port of FastVideo's ``get_tile_partition_indices``: rows of the ``(t, h, w)`` token grid, concatenated tile by
    tile in (t-tile, h-tile, w-tile) order, row-major within each tile. Values index into the frame-major packed video
    rows (row of ``(t, h, w)`` = ``t*H*W + h*W + w``).
    """
    t, h, w = video_grid
    ts, hs, ws = tile_shape
    indices = torch.arange(t * h * w, dtype=torch.long).reshape(t, h, w)
    tiles = []
    for tt in range(math.ceil(t / ts)):
        for hh in range(math.ceil(h / hs)):
            for ww in range(math.ceil(w / ws)):
                tiles.append(indices[tt * ts : tt * ts + ts, hh * hs : hh * hs + hs, ww * ws : ww * ws + ws].flatten())
    return torch.cat(tiles)


def video_tile_valid_counts(video_grid: tuple[int, int, int], tile_shape: tuple[int, int, int]) -> torch.Tensor:
    """Valid (non-pad) tokens per cube-major video tile.

    Port of FastVideo's ``construct_variable_block_sizes``: the per-dimension tail sizes broadcast-multiplied,
    flattened (t-tile, h-tile, w-tile)-major.
    """

    def _sizes(dim_len: int, tile: int) -> torch.Tensor:
        n = math.ceil(dim_len / tile)
        sizes = torch.full((n,), tile, dtype=torch.long)
        remainder = dim_len - (n - 1) * tile
        sizes[-1] = remainder if remainder > 0 else tile
        return sizes

    t_sizes, h_sizes, w_sizes = (_sizes(n, tile) for n, tile in zip(video_grid, tile_shape))
    return (t_sizes[:, None, None] * h_sizes[None, :, None] * w_sizes[None, None, :]).reshape(-1)


def _normalize_segments(segments) -> tuple[Segment, ...]:
    out: list[Segment] = []
    for segment in segments:
        if isinstance(segment, (tuple, list)):
            grid = tuple(int(d) for d in segment)
            if len(grid) != 3 or any(d < 1 for d in grid):
                raise ValueError(f"a video region must be a positive (t, h, w) grid, got {segment}")
            out.append(grid)
        else:
            if int(segment) < 0:
                raise ValueError(f"dense segments must be non-negative, got {segment}")
            out.append(int(segment))
    if not any(isinstance(segment, tuple) for segment in out):
        raise ValueError(f"the segments hold no video region: {tuple(segments)}")
    return tuple(out)


def _num_tiles(segments: tuple[Segment, ...], tile_size: int) -> int:
    tile_shape = vsa_tile_shape(tile_size)
    n = 0
    for segment in segments:
        if isinstance(segment, tuple):
            n += math.prod(math.ceil(d / s) for d, s in zip(segment, tile_shape))
        else:
            n += len(chop_prefix_segments((segment,), tile_size))
    return n


@dataclass
class MiniMaxH3VSAGeometry:
    """One packed sequence's tiles laid out in a ``padded_len``-row rung, in device row order.

    Per-tile tensors are indexed by tile slot ``s * tiles_per_shard + j``, slot ``j`` of shard ``s``, which starts at
    row ``s * rows_per_shard + tile_size * j``; per-block tensors by global block ``s * blocks_per_shard + b``, block
    ``b`` of shard ``s``, which starts at row ``s * rows_per_shard + 64 * b``. Slot ``j`` covers blocks
    ``[j * blocks_per_tile, (j + 1) * blocks_per_tile)`` of its shard. Each shard holds its dense tiles first, then
    one contiguous run of video tiles, then its pad slots, so slot order is not tile order.
    """

    sp_factor: int
    padded_len: int
    tile_size: int
    segments: tuple[Segment, ...]
    # Packed rows before the layout.
    seq_len: int
    n_prefix_tiles: int
    n_video_tiles: int
    # One [start, end) range per video region in tile order (dense tiles first), the generated video last.
    region_spans: tuple[tuple[int, int], ...]

    # Real tokens per tile slot; 0 for a pad slot.
    tile_counts: torch.Tensor
    # Real tokens per 64-row block, ``clamp(tile_count - 64 i, 0, 64)`` for block ``i`` of a slot.
    valid_counts: torch.Tensor
    # Dense tiles: always-attended keys, dense queries.
    is_exempt: torch.Tensor
    # Video tiles: compete in their region's top-k.
    is_candidate: torch.Tensor
    # Region index of each tile slot, -1 for dense and pad slots.
    region_of_tile: torch.Tensor

    # Packed source row of each device row, -1 for a pad row.
    gather_index: torch.Tensor
    # Device row of each packed row (inverse of the above).
    untile_index: torch.Tensor
    # gather_index with pad rows pointing at a real row of their tile (row 0 in a pad slot), for permuting per-row
    # metadata (RoPE tables, AdaLN indices) whose pad values are don't-cares but must keep runs compressed.
    row_source: torch.Tensor

    @property
    def tile_shape(self) -> tuple[int, int, int]:
        return VSA_TILE_SHAPES[self.tile_size]

    @property
    def blocks_per_tile(self) -> int:
        return self.tile_size // VSA_BLOCK_ROWS

    @property
    def n_regions(self) -> int:
        return len(self.region_spans)

    @property
    def video_grid(self) -> tuple[int, int, int]:
        """The generated video's token grid: the last region."""
        return [segment for segment in self.segments if isinstance(segment, tuple)][-1]

    @property
    def rows_per_shard(self) -> int:
        return self.padded_len // self.sp_factor

    @property
    def blocks_per_shard(self) -> int:
        return -(-self.rows_per_shard // VSA_BLOCK_ROWS)

    @property
    def n_blocks(self) -> int:
        return self.sp_factor * self.blocks_per_shard

    @property
    def tiles_per_shard(self) -> int:
        return -(-self.blocks_per_shard // self.blocks_per_tile)

    @property
    def n_tiles(self) -> int:
        return self.sp_factor * self.tiles_per_shard

    @property
    def n_real_tiles(self) -> int:
        return self.n_prefix_tiles + self.n_video_tiles

    @property
    def block_starts(self) -> torch.Tensor:
        block = torch.arange(self.n_blocks)
        shard, slot = block // self.blocks_per_shard, block % self.blocks_per_shard
        return shard * self.rows_per_shard + slot * VSA_BLOCK_ROWS

    @property
    def block_of_row(self) -> torch.Tensor:
        row = torch.arange(self.padded_len)
        return (row // self.rows_per_shard) * self.blocks_per_shard + (row % self.rows_per_shard) // VSA_BLOCK_ROWS

    @property
    def tile_starts(self) -> torch.Tensor:
        tile = torch.arange(self.n_tiles)
        shard, slot = tile // self.tiles_per_shard, tile % self.tiles_per_shard
        return shard * self.rows_per_shard + slot * self.tile_size

    @property
    def tile_of_row(self) -> torch.Tensor:
        row = torch.arange(self.padded_len)
        return (row // self.rows_per_shard) * self.tiles_per_shard + (row % self.rows_per_shard) // self.tile_size

    @property
    def logical_n(self) -> int:
        """Row just past the last real block in global order; the ring op masks the tail beyond it."""
        last = int(torch.nonzero(self.valid_counts).max())
        return int(self.block_starts[last]) + VSA_BLOCK_ROWS

    def pack_rows(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """Reorder packed rows into device row order along ``dim``, zero at pad rows."""
        x = x.movedim(dim, 0)
        out = torch.zeros((self.padded_len, *x.shape[1:]), dtype=x.dtype, device=x.device)
        out[self.gather_index >= 0] = x[self.gather_index[self.gather_index >= 0]]
        return out.movedim(0, dim)

    def unpack_rows(self, y: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """Inverse of :meth:`pack_rows`: recover original packed order, dropping pads."""
        y = y.movedim(dim, 0)
        return y[self.untile_index].movedim(0, dim)

    def permute_metadata(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """Reorder per-row metadata into device row order; pad rows replicate a valid row of their tile."""
        return x.movedim(dim, 0)[self.row_source].movedim(0, dim)

    def averaging_matrix(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """[n_tiles, padded_len] masked-mean matrix.

        Row ``i`` holds ``1 / tile_counts[i]`` on tile slot ``i``'s real rows and zero elsewhere (entire row zero for
        pad slots), so ``A @ X`` is the masked mean of each tile's rows regardless of pad-row values.
        """
        tile = self.tile_of_row
        valid = torch.arange(self.padded_len) - self.tile_starts[tile] < self.tile_counts[tile]
        rows = torch.nonzero(valid, as_tuple=False).reshape(-1)
        weights = torch.zeros(self.n_tiles, self.padded_len, dtype=torch.float64)
        weights[tile[rows], rows] = 1.0 / self.tile_counts[tile[rows]].to(torch.float64)
        return weights.to(dtype)


def segments_from_layout(
    layout: MiniMaxH3PackedSequence,
    condition_spec: Sequence[tuple[str, int, tuple[int, int, int] | None]],
    video_grid: tuple[int, int, int],
) -> tuple[Segment, ...]:
    """The packed sequence as segments: one per run of a single modality in ``layout.token_tags``, except that each
    ``condition_spec`` block with a grid (a reference video) is that grid, and the generated video, last.

    ``condition_spec`` lists the conditioning blocks ``(modality, rows, grid | None)`` in packed order from the row
    after the text. The generated video must be the trailing ``t*h*w`` rows of the layout.
    """
    video_rows = math.prod(video_grid)
    video_start = layout.sequence_length - video_rows
    target = layout.video_indices[layout.num_condition_video_rows :]
    if video_start < 0 or not torch.equal(target, torch.arange(video_start, layout.sequence_length)):
        raise ValueError(f"the generated video {video_grid} is not the trailing {video_rows} rows")

    def runs(start: int, end: int) -> list[int]:
        _, counts = torch.unique_consecutive(layout.token_tags[start:end], return_counts=True)
        return [int(run) for run in counts]

    segments: list[Segment] = []
    position = 0
    cursor = int(layout.text_indices.shape[0])
    for modality, rows, grid in condition_spec:
        if grid is not None:
            if modality != "video" or math.prod(grid) != rows or cursor + rows > video_start:
                raise ValueError(f"condition block ({modality}, {rows}) at row {cursor} cannot be the region {grid}")
            segments += runs(position, cursor)
            segments.append(tuple(grid))
            position = cursor + rows
        cursor += rows
    segments += runs(position, video_start)
    return (*segments, tuple(video_grid))


def vsa_min_padded_len(segments: Sequence[Segment], sp_factor: int, tile_size: int = VSA_TILE_TOKENS) -> int:
    """The shortest padded length whose whole tile slots hold every tile: the length to select a rung with."""
    n_tiles = _num_tiles(_normalize_segments(segments), tile_size)
    return tile_size * sp_factor * math.ceil(n_tiles / sp_factor)


@cap_torch_threads_to_half_the_cpus()
def build_vsa_geometry(
    segments: Sequence[Segment],
    *,
    sp_factor: int,
    padded_len: int,
    tile_size: int = VSA_TILE_TOKENS,
) -> MiniMaxH3VSAGeometry:
    """Lay one packed sequence of ``segments`` out in a ``padded_len``-row rung.

    ``segments`` lists the packed sequence in order: ``int`` dense runs and ``(t, h, w)`` video token grids, the last
    grid the generated video -- ``(n_text, n_cond, n_audio, grid)`` for the standard t2va/fl2va layout, matching
    FastVideo's ``packed_segments``.

    Placement balances the shards: shard ``s`` holds ``n // sp + (s < n % sp)`` of the ``n`` real tiles. Dense tile
    ``i`` goes to shard ``i % sp``, slot ``i // sp``; each shard's remaining slots up to its share take the next
    contiguous run of video tiles in tile order.

    Every dense tile is 1D and exempt; every video tile is 3D and a top-k candidate of its region; pad slots are
    neither.
    """
    segments = _normalize_segments(segments)
    tile_shape = vsa_tile_shape(tile_size)
    if sp_factor < 1:
        raise ValueError(f"sp_factor must be positive, got {sp_factor}")
    if padded_len % (sp_factor * 32):
        raise ValueError(f"padded_len {padded_len} is not a multiple of sp_factor * 32 = {sp_factor * 32}")
    min_len = vsa_min_padded_len(segments, sp_factor, tile_size)
    if padded_len < min_len:
        raise ValueError(f"padded_len {padded_len} holds fewer whole tile slots than the tiles need ({min_len} rows)")

    # Tiles in tile order: their real-token counts and packed source rows.
    prefix_sizes: list[int] = []
    prefix_rows: list[torch.Tensor] = []
    region_counts: list[torch.Tensor] = []
    region_rows: list[torch.Tensor] = []
    cursor = 0
    for segment in segments:
        if isinstance(segment, tuple):
            region_counts.append(video_tile_valid_counts(segment, tile_shape))
            region_rows.append(video_tile_partition_indices(segment, tile_shape) + cursor)
            cursor += math.prod(segment)
        else:
            prefix_sizes += chop_prefix_segments((segment,), tile_size)
            prefix_rows.append(torch.arange(cursor, cursor + segment, dtype=torch.long))
            cursor += segment
    seq_len = cursor
    n_prefix_tiles = len(prefix_sizes)
    counts = torch.cat([torch.tensor(prefix_sizes, dtype=torch.long), *region_counts])
    tile_rows = list(torch.cat(prefix_rows).split(prefix_sizes)) if prefix_sizes else []
    for rows, region in zip(region_rows, region_counts):
        tile_rows += list(rows.split(region.tolist()))
    region_spans = []
    for region in region_counts:
        start = region_spans[-1][1] if region_spans else n_prefix_tiles
        region_spans.append((start, start + int(region.numel())))
    n_video_tiles = int(counts.numel()) - n_prefix_tiles
    n_real_tiles = int(counts.numel())

    rows_per_shard = padded_len // sp_factor
    blocks_per_tile = tile_size // VSA_BLOCK_ROWS
    blocks_per_shard = -(-rows_per_shard // VSA_BLOCK_ROWS)
    tiles_per_shard = -(-blocks_per_shard // blocks_per_tile)
    n_tiles = sp_factor * tiles_per_shard
    shards = torch.arange(sp_factor)
    target = n_real_tiles // sp_factor + (shards < n_real_tiles % sp_factor).long()
    prefix_per_shard = n_prefix_tiles // sp_factor + (shards < n_prefix_tiles % sp_factor).long()
    video_per_shard = target - prefix_per_shard
    prefix_tile = torch.arange(n_prefix_tiles)
    video_shard = torch.repeat_interleave(shards, video_per_shard)
    video_first = torch.cumsum(video_per_shard, 0) - video_per_shard
    video_slot = prefix_per_shard[video_shard] + torch.arange(n_video_tiles) - video_first[video_shard]
    shard = torch.cat([prefix_tile % sp_factor, video_shard])
    slot = torch.cat([prefix_tile // sp_factor, video_slot])
    tile_slot = shard * tiles_per_shard + slot
    tile_start = shard * rows_per_shard + slot * tile_size

    tile_counts = torch.zeros(n_tiles, dtype=torch.long)
    tile_counts[tile_slot] = counts
    is_exempt = torch.zeros(n_tiles, dtype=torch.bool)
    is_exempt[tile_slot[:n_prefix_tiles]] = True
    is_candidate = torch.zeros(n_tiles, dtype=torch.bool)
    is_candidate[tile_slot[n_prefix_tiles:]] = True
    region_of_tile = torch.full((n_tiles,), -1, dtype=torch.long)
    for region, (start, end) in enumerate(region_spans):
        region_of_tile[tile_slot[start:end]] = region
    block_in_tile = VSA_BLOCK_ROWS * torch.arange(blocks_per_tile)
    valid_counts = (tile_counts.reshape(sp_factor, tiles_per_shard, 1) - block_in_tile).clamp(0, VSA_BLOCK_ROWS)
    valid_counts = valid_counts.reshape(sp_factor, -1)[:, :blocks_per_shard].reshape(-1)

    gather_index = torch.full((padded_len,), -1, dtype=torch.long)
    row_source = torch.zeros(padded_len, dtype=torch.long)
    for start, rows in zip(tile_start.tolist(), tile_rows):
        gather_index[start : start + rows.numel()] = rows
        row_source[start : start + tile_size] = rows[0]
        row_source[start : start + rows.numel()] = rows

    untile_index = torch.empty(seq_len, dtype=torch.long)
    valid_rows = torch.nonzero(gather_index >= 0, as_tuple=False).reshape(-1)
    untile_index[gather_index[valid_rows]] = valid_rows

    return MiniMaxH3VSAGeometry(
        sp_factor=sp_factor,
        padded_len=padded_len,
        tile_size=tile_size,
        segments=segments,
        seq_len=seq_len,
        n_prefix_tiles=n_prefix_tiles,
        n_video_tiles=n_video_tiles,
        region_spans=tuple(region_spans),
        tile_counts=tile_counts,
        valid_counts=valid_counts,
        is_exempt=is_exempt,
        is_candidate=is_candidate,
        region_of_tile=region_of_tile,
        gather_index=gather_index,
        untile_index=untile_index,
        row_source=row_source,
    )

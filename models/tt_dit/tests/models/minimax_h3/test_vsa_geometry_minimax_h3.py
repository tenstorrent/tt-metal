# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The VSA tile geometry against genuine upstream FastVideo code.

CPU-only. The oracle is the vendored, untouched upstream
``_h3_segment_tile_geometry`` (see ``vsa_reference/loader.py``); the
hand-computed fixtures mirror upstream's own ``test_vsa_h3_metadata.py`` so
both suites pin the same numbers.
"""

import pytest
import torch

from ....pipelines.minimax_h3.packing import MiniMaxH3PackedSequence
from ....pipelines.minimax_h3.vsa_geometry import (
    VSA_BLOCK_ROWS,
    VSA_TILE_SHAPES,
    VSA_TILE_TOKENS,
    build_vsa_geometry,
    chop_prefix_segments,
    segments_from_layout,
    video_tile_valid_counts,
    vsa_min_padded_len,
)
from .vsa_reference.loader import load_upstream

_CPU = torch.device("cpu")

# Packed-order segments: ints are dense runs, triples video token grids (the last
# one the generated video). _TINY64 and _PROD mirror the upstream fixtures
# (upstream states them as raw latents over patch (1,2,2); these are the
# resulting token grids). _RAGGED9 covers ragged tails in all three dims;
# _15S768P is our production 15 s / 768p target: canvas 768x1344, 362 frames
# -> 107 latent frames, token grid (107, 24, 42), audio 600 latents x 2 ch.
# The region fixtures add reference videos: _REF1 a ragged one, _REF2 two
# around dense runs, _REF15S the 15 s served request's reference video.
_TINY64 = (70, 5, 130, (9, 10, 13))
_PROD = (300, 0, 414, (37, 24, 42))
_RAGGED9 = (3, 64, 129, (5, 6, 7))
_15S768P = (512, 1008, 1200, (107, 24, 42))
_REF1 = (7, (5, 6, 7), 9, (9, 10, 13))
_REF2 = (40, 3, (5, 6, 7), 30, (6, 8, 9), 50, (9, 10, 13))
_REF15S = (512, 1224, (102, 24, 42), 1200, (107, 24, 42))

_FIXTURES = {
    "tiny64": _TINY64,
    "prod": _PROD,
    "ragged9": _RAGGED9,
    "15s768p": _15S768P,
    "ref1": _REF1,
    "ref2": _REF2,
    "ref15s": _REF15S,
}
_TILE_SIZES = (64, 128)


def _geometry(segments, sp_factor=1, extra_rows_per_shard=0, tile_size=VSA_TILE_TOKENS):
    padded_len = vsa_min_padded_len(segments, sp_factor, tile_size) + sp_factor * extra_rows_per_shard
    return build_vsa_geometry(segments, sp_factor=sp_factor, padded_len=padded_len, tile_size=tile_size)


def _ints(segments):
    return tuple(s for s in segments if not isinstance(s, tuple))


@pytest.fixture(scope="module")
def upstream():
    return load_upstream()


@pytest.mark.parametrize("tile_size", _TILE_SIZES)
@pytest.mark.parametrize("fixture", list(_FIXTURES), ids=list(_FIXTURES))
def test_matches_upstream_geometry(upstream, fixture, tile_size):
    """Tile order, valid counts, region spans and the packed-row map equal upstream's, bit for bit."""
    _, h3 = upstream
    segments = _FIXTURES[fixture]
    upstream_segments = tuple(s for s in segments if isinstance(s, tuple) or s > 0)

    (
        tile_partition_indices,
        variable_block_sizes,
        untile_combined_index,
        num_prefix_tiles,
        num_video_tiles,
        video_tile_spans,
    ) = h3._h3_segment_tile_geometry(upstream_segments, _CPU, VSA_TILE_SHAPES[tile_size])

    geometry = _geometry(segments, tile_size=tile_size)
    assert geometry.n_prefix_tiles == num_prefix_tiles
    assert geometry.n_video_tiles == num_video_tiles
    assert geometry.region_spans == video_tile_spans
    assert geometry.n_tiles == geometry.n_real_tiles
    assert torch.equal(geometry.tile_counts, variable_block_sizes)
    # Upstream pads every tile to tile_size rows; at SP 1 so does this layout.
    assert torch.equal(geometry.untile_index, untile_combined_index)
    # gather_index is the inverse map: valid slots pull exactly the rows
    # upstream's tile partition lists, in the same order.
    valid = geometry.gather_index >= 0
    assert torch.equal(geometry.gather_index[valid], tile_partition_indices)
    expected_region = torch.full((geometry.n_tiles,), -1, dtype=torch.long)
    for region, (start, end) in enumerate(video_tile_spans):
        expected_region[start:end] = region
    assert torch.equal(geometry.region_of_tile, expected_region)


@pytest.mark.parametrize("tile_size", _TILE_SIZES)
def test_block_counts_split_tiles(tile_size):
    """Each tile slot's blocks carry clamp(count - 64 i, 0, 64) real rows, in slot order."""
    for segments in _FIXTURES.values():
        geometry = _geometry(segments, sp_factor=8, extra_rows_per_shard=96, tile_size=tile_size)
        f = geometry.blocks_per_tile
        per_slot = geometry.tile_counts.reshape(geometry.sp_factor, geometry.tiles_per_shard, 1)
        expected = (
            (per_slot - VSA_BLOCK_ROWS * torch.arange(f)).clamp(0, VSA_BLOCK_ROWS).reshape(geometry.sp_factor, -1)
        )
        assert torch.equal(
            geometry.valid_counts.reshape(geometry.sp_factor, -1), expected[:, : geometry.blocks_per_shard]
        )
        assert int(geometry.valid_counts.sum()) == geometry.seq_len


def test_tiny64_hand_computed_counts():
    """The hand-computed numbers from upstream's test_geometry_tile64_ragged_tails."""
    prefix_segments, grid = _TINY64[:-1], _TINY64[-1]
    assert chop_prefix_segments(prefix_segments, 64) == [64, 6, 5, 64, 64, 2]
    t, h, w = grid
    counts = video_tile_valid_counts(grid, (4, 4, 4))
    expected = torch.tensor(
        [
            min(4, t - 4 * tt) * min(4, h - 4 * hh) * min(4, w - 4 * ww)
            for tt in range(3)
            for hh in range(3)
            for ww in range(4)
        ],
        dtype=torch.long,
    )
    assert torch.equal(counts, expected)
    # The (t, h, w) ragged corner.
    assert int(counts.min()) == 1 * 2 * 1

    geometry = _geometry(_TINY64)
    assert geometry.n_prefix_tiles == 6
    assert geometry.n_video_tiles == 3 * 3 * 4
    assert int(geometry.valid_counts.sum()) == geometry.seq_len

    # every packed video row lands in the 3D tile its (t, h, w) coordinate says
    prefix_len = sum(prefix_segments)
    idx = geometry.untile_index
    row = torch.arange(t * h * w)
    row_t, row_h, row_w = row // (h * w), (row // w) % h, row % w
    expected_tile = geometry.n_prefix_tiles + ((row_t // 4) * 3 + row_h // 4) * 4 + row_w // 4
    assert torch.equal(idx[prefix_len:] // VSA_TILE_TOKENS, expected_tile)
    assert bool((idx % VSA_TILE_TOKENS < geometry.valid_counts[idx // VSA_TILE_TOKENS]).all())


@pytest.mark.parametrize("tile_size", _TILE_SIZES)
def test_segment_purity(tile_size):
    """No dense tile straddles a segment boundary (upstream test_geometry_720p's check)."""
    for segments in _FIXTURES.values():
        geometry = _geometry(segments, tile_size=tile_size)
        starts = [0]
        for segment in segments:
            starts.append(
                starts[-1] + (segment[0] * segment[1] * segment[2] if isinstance(segment, tuple) else segment)
            )
        for slot in range(geometry.n_prefix_tiles):
            rows = geometry.gather_index[geometry.tile_starts[slot] :][: int(geometry.tile_counts[slot])]
            lo, hi = int(rows.min()), int(rows.max()) + 1
            assert all(not (lo < b < hi) for b in starts), (lo, hi)
            assert hi - lo == rows.numel()


@pytest.mark.parametrize("tile_size", _TILE_SIZES)
@pytest.mark.parametrize("sp_factor", [1, 8])
@pytest.mark.parametrize("extra_rows_per_shard", [0, 32, 160])
def test_roundtrip_identity(sp_factor, extra_rows_per_shard, tile_size):
    """unpack(pack(x)) == x for every fixture, SP factor and rung padding, stragglers included."""
    for segments in _FIXTURES.values():
        geometry = _geometry(segments, sp_factor, extra_rows_per_shard, tile_size)
        x = torch.randn(geometry.seq_len, 3)
        packed = geometry.pack_rows(x)
        assert packed.shape[0] == geometry.padded_len
        assert torch.equal(geometry.unpack_rows(packed), x)
        pad_rows = geometry.gather_index < 0
        assert torch.equal(packed[pad_rows], torch.zeros_like(packed[pad_rows]))


def test_pad_blocks_in_the_rung(expect_error):
    """15 s / 768p at SP 8 with a straggler per shard: tiles fill whole blocks, the rest is inert."""
    segments = _15S768P
    sp_factor = 8
    min_len = vsa_min_padded_len(segments, sp_factor)
    with expect_error(ValueError, "fewer whole tile slots"):
        build_vsa_geometry(segments, sp_factor=sp_factor, padded_len=min_len - sp_factor * 32)
    # 15200 rows per shard: 237 whole blocks and a 32-row straggler.
    geometry = build_vsa_geometry(segments, sp_factor=sp_factor, padded_len=121600)
    assert geometry.rows_per_shard % VSA_TILE_TOKENS == 32

    real = geometry.valid_counts > 0
    assert int(real.sum()) == geometry.n_real_tiles
    pad = ~(geometry.tile_counts > 0)
    assert not geometry.is_exempt[pad].any()
    assert not geometry.is_candidate[pad].any()
    straggler = torch.arange(geometry.n_blocks) % geometry.blocks_per_shard == geometry.blocks_per_shard - 1
    assert bool((~real)[straggler].all())

    last_real = int(torch.nonzero(real).max())
    assert geometry.logical_n == int(geometry.block_starts[last_real]) + VSA_TILE_TOKENS

    # Production scale sanity: k = ceil(0.1 * candidates) at 0.9 sparsity.
    assert geometry.n_real_tiles == geometry.n_prefix_tiles + 27 * 6 * 11
    assert int(geometry.is_candidate.sum()) == 27 * 6 * 11


def test_tile128_production_counts():
    """The 15 s reference request at 128-token tiles: 27 x 6 x 6 target and 26 x 6 x 6 reference tiles, two blocks
    per slot, the 15200-row shards' straggler blocks pad."""
    geometry = build_vsa_geometry(_REF15S, sp_factor=8, padded_len=vsa_min_padded_len(_REF15S, 8, 128), tile_size=128)
    assert geometry.blocks_per_tile == 2
    assert geometry.region_spans[1][1] - geometry.region_spans[1][0] == 27 * 6 * 6
    assert geometry.region_spans[0][1] - geometry.region_spans[0][0] == 26 * 6 * 6
    assert int(geometry.is_candidate.sum()) == (26 + 27) * 6 * 6
    assert geometry.n_regions == 2 and geometry.video_grid == (107, 24, 42)


@pytest.mark.parametrize("tile_size", _TILE_SIZES)
@pytest.mark.parametrize("extra_rows_per_shard", [0, 32, 160])
@pytest.mark.parametrize("fixture", list(_FIXTURES), ids=list(_FIXTURES))
def test_balanced_shards(fixture, extra_rows_per_shard, tile_size):
    """SP 8: shards split prefix tiles, real tiles and pads within one; each is prefix, one video run, pads."""
    segments = _FIXTURES[fixture]
    geometry = _geometry(segments, sp_factor=8, extra_rows_per_shard=extra_rows_per_shard, tile_size=tile_size)
    sp, tps, n_prefix = geometry.sp_factor, geometry.tiles_per_shard, geometry.n_prefix_tiles

    # Source tile of each slot, read off the SP 1 layout where slot i holds tile i.
    exact = _geometry(segments, tile_size=tile_size)
    real = geometry.tile_counts > 0
    slot_tile = torch.full((geometry.n_tiles,), -1, dtype=torch.long)
    slot_tile[real] = exact.untile_index[geometry.gather_index[geometry.tile_starts[real]]] // tile_size

    per_shard = slot_tile.reshape(sp, tps)
    prefix_counts = ((per_shard >= 0) & (per_shard < n_prefix)).sum(1)
    real_counts = (per_shard >= 0).sum(1)
    pad_counts = tps - real_counts
    for counts in (prefix_counts, real_counts, pad_counts):
        assert int(counts.max() - counts.min()) <= 1, counts

    for s in range(sp):
        tiles = per_shard[s].tolist()
        n_p, n_r = int(prefix_counts[s]), int(real_counts[s])
        assert all(0 <= t < n_prefix for t in tiles[:n_p]), (s, tiles)
        assert all(t == -1 for t in tiles[n_r:]), (s, tiles)
        video = tiles[n_p:n_r]
        assert all(t >= n_prefix for t in video), (s, tiles)
        assert not video or video == list(range(video[0], video[0] + len(video))), (s, tiles)

    order = torch.argsort(slot_tile[real])
    assert torch.equal(slot_tile[real][order], torch.arange(geometry.n_real_tiles))
    assert torch.equal(geometry.tile_counts[real][order], exact.tile_counts)
    expected_exempt = torch.arange(geometry.n_real_tiles) < n_prefix
    assert torch.equal(geometry.is_exempt[real][order], expected_exempt)
    assert torch.equal(geometry.is_candidate[real][order], ~expected_exempt)
    assert torch.equal(geometry.region_of_tile[real][order], exact.region_of_tile)


@pytest.mark.parametrize("tile_size", _TILE_SIZES)
@pytest.mark.parametrize("fixture", ["tiny64", "ref2"])
def test_averaging_matrix_matches_upstream_pooling(upstream, fixture, tile_size):
    """A @ X equals upstream _pool_tiles (masked mean over zero-padded tiles)."""
    base, h3 = upstream
    torch.manual_seed(0)
    geometry = _geometry(_FIXTURES[fixture], tile_size=tile_size)

    heads, dim = 2, 8
    x = torch.randn(geometry.seq_len, heads, dim)
    packed_bshd = geometry.pack_rows(x).unsqueeze(0)

    pooled_upstream = h3._pool_tiles(packed_bshd, geometry.tile_counts, tile_size)
    matrix = geometry.averaging_matrix()
    pooled_ours = torch.einsum("ts,bshd->bhtd", matrix, packed_bshd.to(torch.float32))
    assert torch.allclose(pooled_ours, pooled_upstream, atol=1e-5)


@pytest.mark.parametrize("tile_size", _TILE_SIZES)
def test_row_source_replicates_tile_metadata(tile_size):
    """permute_metadata keeps pad rows on a valid row of their own tile, stragglers included."""
    geometry = _geometry(_REF2, sp_factor=8, extra_rows_per_shard=96, tile_size=tile_size)
    tags = torch.arange(geometry.seq_len)
    permuted = geometry.permute_metadata(tags)
    valid = geometry.gather_index >= 0
    assert torch.equal(permuted[valid], geometry.gather_index[valid])
    # Pad rows inside a ragged tile replicate that tile's first row.
    for slot in range(geometry.n_tiles):
        count = int(geometry.tile_counts[slot])
        rows = permuted[geometry.tile_of_row == slot]
        if count:
            assert torch.equal(rows[count:], rows[0].expand_as(rows[count:]))


def _synthetic_layout(runs, video_grid, trailing_rows=0):
    """`runs` of (tag, rows) before the video; tag 1 rows are condition video. `trailing_rows` follow the video."""
    tags, condition_video, row = [], [], 0
    for tag, rows in runs:
        tags += [tag] * rows
        if tag == 1:
            condition_video += range(row, row + rows)
        row += rows
    video_rows = video_grid[0] * video_grid[1] * video_grid[2]
    tags += [1] * video_rows + [0] * trailing_rows
    sequence_length = row + video_rows + trailing_rows
    empty = torch.empty(0, dtype=torch.long)
    return MiniMaxH3PackedSequence(
        sequence_length=sequence_length,
        position_ids=torch.zeros(sequence_length, 3, dtype=torch.long),
        token_tags=torch.tensor(tags),
        video_indices=torch.tensor(condition_video + list(range(row, row + video_rows))),
        audio_indices=empty,
        text_indices=torch.arange(runs[0][1]) if runs[0][0] == 0 else empty,
        num_condition_video_rows=len(condition_video),
        num_condition_audio_rows=0,
    )


# text | reference 1 (audio, video) | reference 2 (audio, video) | target audio
_PREFIX_RUNS = ((0, 5), (2, 3), (1, 4), (2, 3), (1, 4), (2, 6))


def test_segments_from_layout_without_regions():
    layout = _synthetic_layout(_PREFIX_RUNS, (2, 2, 2))
    assert segments_from_layout(layout, (), (2, 2, 2)) == (5, 3, 4, 3, 4, 6, (2, 2, 2))


def test_segments_from_layout_regions():
    """A reference video block with a grid becomes its region; the other blocks stay dense runs."""
    layout = _synthetic_layout(_PREFIX_RUNS, (2, 2, 2))
    spec = [("audio", 3, None), ("video", 4, (1, 2, 2)), ("audio", 3, None), ("video", 4, None)]
    assert segments_from_layout(layout, spec, (2, 2, 2)) == (5, 3, (1, 2, 2), 3, 4, 6, (2, 2, 2))
    assert segments_from_layout(layout, [(m, r, None) for m, r, _ in spec], (2, 2, 2)) == (
        5, 3, 4, 3, 4, 6, (2, 2, 2),
    )  # fmt: skip


def test_segments_from_layout_rejects_a_mismatched_grid(expect_error):
    layout = _synthetic_layout(_PREFIX_RUNS, (2, 2, 2))
    with expect_error(ValueError, "cannot be the region"):
        segments_from_layout(layout, [("audio", 3, None), ("video", 4, (1, 2, 3))], (2, 2, 2))


def test_segments_from_layout_rejects_non_trailing_video(expect_error):
    layout = _synthetic_layout(_PREFIX_RUNS, (2, 2, 2), trailing_rows=3)
    with expect_error(ValueError, "is not the trailing"):
        segments_from_layout(layout, (), (2, 2, 2))


def test_rejects_unknown_tile_size(expect_error):
    with expect_error(ValueError, "tile size must be one of"):
        vsa_min_padded_len(_TINY64, 1, 96)

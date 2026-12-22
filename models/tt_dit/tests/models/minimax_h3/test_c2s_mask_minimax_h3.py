# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only gate for the C2S window block mask (``pipelines/minimax_h3/c2s_mask.py``), for the host half of its
device helpers (``pipelines/minimax_h3/c2s_sparse_minimax_h3.py``) and for the model hooks that take the mask
(``MiniMaxH3Attention.set_static_block_routing``). No device is opened: the hook tests run the real methods on
stand-in objects.

What is pinned:

* small layouts against the token-level rule: no allowed token pair sits in a dropped block pair (superset),
  and every kept block pair holds an allowed token pair or is a forced pair (tight);
* the invariants the ring op needs: every query block with a real row keeps a real block in every shard, the
  prefix is dense both ways, pad blocks keep nothing, and an entry sits where the op's reader looks for it;
* the 15 s 1344x768 layout against kept fractions from an independent token-level count;
* the quantiser only ever widens a window;
* the predictor (no numpy, no mask) gives the built mask's counts exactly;
* the host maths and the case logic of the device test (``test_c2s_sparse_op_minimax_h3.py``), run here on a
  host stand-in for the mesh, so that file's first device run does not start from untested checks.
"""

import json
import math
import os
import random
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
import torch

import ttnn

from ....models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention
from ....models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from ....pipelines.minimax_h3.c2s_mask import (
    axis_window,
    build_window_block_mask,
    clip_window,
    nb_pad_for_rows,
    normalise_window,
    padded_rows_for,
    plan_kept_fractions,
    predict_window_kept,
    predict_window_kept_fraction,
    quantise_windows,
    window_token_pairs,
)
from ....pipelines.minimax_h3.c2s_sparse_minimax_h3 import (
    C2SSparseLayout,
    C2SWindowMaskCache,
    bind_window,
    expand_block_mask,
    routing_record,
    window_mask_cache,
)
from . import test_c2s_sparse_op_minimax_h3 as device_test


@pytest.fixture(autouse=True, scope="module")
def _few_torch_threads():
    """Keep these tests off the other cores: a device run may be timing on the same host."""
    before = torch.get_num_threads()
    torch.set_num_threads(min(before, 8))
    yield
    torch.set_num_threads(before)


class Layout(NamedTuple):
    prefix: int
    frames: int
    h_tok: int
    w_tok: int
    padded: int
    sp: int
    block: int = 64
    nb_pad: int = 32

    @property
    def grid(self):
        return (self.frames, self.h_tok, self.w_tok)

    @property
    def rows(self):
        return self.padded // self.sp

    @property
    def logical(self):
        return self.prefix + self.frames * self.h_tok * self.w_tok

    @property
    def factor(self):
        return self.block // 64

    def build(self, window, **kwargs):
        return build_window_block_mask(
            self.prefix,
            self.frames,
            self.h_tok,
            self.w_tok,
            self.padded,
            window,
            sp_factor=self.sp,
            nb_pad=self.nb_pad,
            block_size=self.block,
            **kwargs,
        )

    def predict(self, window, **kwargs):
        return predict_window_kept(
            self.prefix,
            self.frames,
            self.h_tok,
            self.w_tok,
            self.padded,
            window,
            sp_factor=self.sp,
            block_size=self.block,
            **kwargs,
        )


# --------------------------------------------------------------- An independent reference, straight from the token rule


def real_blocks(layout: Layout):
    """``(shard, local index, first row, end row)`` of every block with a real row, shard-major."""
    out = []
    for shard in range(layout.sp):
        for local in range(math.ceil(layout.rows / layout.block)):
            start = shard * layout.rows + local * layout.block
            end = min(start + layout.block, (shard + 1) * layout.rows, layout.logical)
            if end > start:
                out.append((shard, local, start, end))
    return out


def reference_pairs(layout: Layout, window, border: str):
    """``[n, n]`` bool over the real blocks: some token of block ``i`` may attend some token of block ``j``."""
    allowed = window_token_pairs(layout.prefix, layout.frames, layout.h_tok, layout.w_tok, window, border=border)
    blocks = real_blocks(layout)
    ref = np.zeros((len(blocks), len(blocks)), dtype=bool)
    for i, (_, _, q0, q1) in enumerate(blocks):
        rows = allowed[q0:q1]
        for j, (_, _, k0, k1) in enumerate(blocks):
            ref[i, j] = rows[:, k0:k1].any()
    return blocks, ref


def reference_forced(blocks, ref, sp: int):
    """Pairs the forcing rule adds to ``ref``: a query block that keeps nothing in a shard gets that shard's
    first block with a real row."""
    forced = np.zeros_like(ref)
    for s_k in range(sp):
        cols = [j for j, block in enumerate(blocks) if block[0] == s_k]
        if not cols:
            continue
        for i in range(len(blocks)):
            if not ref[i, cols].any():
                forced[i, cols[0]] = True
    return forced


def mask_pairs(mask, layout: Layout, blocks):
    """The built mask over the real blocks, ``[n, n]``. Fails if anything outside them is set."""
    q_rows = layout.nb_pad // layout.factor
    cols = layout.nb_pad // layout.factor
    assert mask.shape == (layout.sp, q_rows, layout.sp * cols)
    assert mask.dtype == np.bool_
    row_of = [(shard, local) for shard, local, _, _ in blocks]
    col_of = [shard * cols + local for shard, local, _, _ in blocks]
    pairs = np.zeros((len(blocks), len(blocks)), dtype=bool)
    for i, (shard, local) in enumerate(row_of):
        pairs[i] = mask[shard, local, col_of]
    assert int(mask.sum()) == int(pairs.sum()), "an entry is set outside the blocks with real rows"
    return pairs


def windows_for(grid):
    frames, h_tok, w_tok = grid
    return sorted(
        {
            (1, h_tok, w_tok),
            (2, h_tok, w_tok),
            (3, h_tok, w_tok),
            (4, h_tok, w_tok),
            (frames, h_tok, w_tok),
            (frames + 5, h_tok + 1, w_tok + 2),
            (1, 1, 1),
            (2, 2, 2),
            (3, 3, 3),
            (frames, 2, w_tok),
            (frames, h_tok, 1),
            (2, h_tok, 2),
            (3, 3, w_tok),
            (2, 1, w_tok),
            (5, 2, 3),
        }
    )


SMALL_LAYOUTS = [
    pytest.param(Layout(0, 4, 8, 8, 256, 2), id="hand-2x128"),
    pytest.param(Layout(45, 6, 6, 7, 512, 8), id="one-block-shards-empty-tail"),
    pytest.param(Layout(70, 9, 10, 13, 1280, 8), id="ragged-straggler"),
    pytest.param(Layout(130, 7, 5, 21, 1024, 8), id="narrow-rows"),
    pytest.param(Layout(39, 12, 4, 3, 256, 8), id="frames-smaller-than-a-block"),
    pytest.param(Layout(300, 3, 6, 10, 512, 8), id="prefix-over-shards"),
    pytest.param(Layout(20, 8, 6, 9, 512, 4), id="sp4"),
    pytest.param(Layout(7, 5, 9, 11, 512, 1), id="sp1"),
    pytest.param(Layout(70, 9, 10, 13, 1280, 8, 128, 64), id="block128"),
    pytest.param(Layout(70, 9, 10, 13, 1280, 8, 256, 128), id="block256"),
    pytest.param(Layout(33, 11, 7, 12, 1024, 8, 128, 64), id="block128-one-entry-shards"),
]
# The small shape the device test uses: 8 x 1024 rows, 128 blocks.
DEVICE_SMALL = Layout(109, 10, 24, 33, 8192, 8)
# The 15 s 1344x768 clip with the 39-token prompt, at the dynamic-length capacity's nb_pad.
CLIP_15S = Layout(1245, 107, 24, 42, 109312, 8, 64, 256)


def check_against_token_rule(layout: Layout, window, border: str):
    """The checks of one (layout, window, border), with and without the forced blocks."""
    blocks, ref = reference_pairs(layout, window, border)
    forced_ref = reference_forced(blocks, ref, layout.sp)

    mask, stats = layout.build(window, border=border, force_block_per_shard=False)
    built = mask_pairs(mask, layout, blocks)
    # superset: no allowed token pair in a dropped block pair; tight: every kept pair holds an allowed token pair
    assert not (ref & ~built).any(), "an allowed token pair sits in a dropped block pair"
    assert not (built & ~ref).any(), "a kept block pair holds no allowed token pair"
    assert stats.kept_pairs == int(ref.sum()) and stats.forced_pairs == 0
    assert layout.predict(window, border=border, force_block_per_shard=False).same_counts(stats)

    mask_f, stats_f = layout.build(window, border=border, force_block_per_shard=True)
    built_f = mask_pairs(mask_f, layout, blocks)
    assert not (ref & ~built_f).any(), "an allowed token pair sits in a dropped block pair"
    assert not (built_f & ~(ref | forced_ref)).any(), "a kept pair is neither allowed nor forced"
    assert np.array_equal(built_f, ref | forced_ref)
    assert stats_f.forced_pairs == int(forced_ref.sum()) == stats_f.kept_pairs - stats.kept_pairs
    assert layout.predict(window, border=border, force_block_per_shard=True).same_counts(stats_f)

    per_query = built_f.sum(axis=1)
    assert stats_f.real_blocks == len(blocks) and stats_f.real_pairs == len(blocks) ** 2
    assert stats_f.kept_pairs == int(built_f.sum())
    assert (stats_f.blocks_per_query_min, stats_f.blocks_per_query_max) == (int(per_query.min()), int(per_query.max()))
    assert stats_f.blocks_per_query_mean == pytest.approx(per_query.mean())
    assert stats_f.prefix_blocks == sum(1 for block in blocks if block[2] < layout.prefix)
    by_shard = [[0] * layout.sp for _ in range(layout.sp)]
    for i, q in enumerate(blocks):
        for j, k in enumerate(blocks):
            by_shard[q[0]][k[0]] += int(built_f[i, j])
    assert stats_f.kept_by_shard == tuple(tuple(row) for row in by_shard)
    assert sum(stats_f.kept_per_query_shard) == sum(stats_f.kept_per_key_shard) == stats_f.kept_pairs
    return stats, stats_f


# ------------------------------------------------------------------ (a) small layouts against the token-level reference


def test_axis_window_follows_the_window_rule(expect_error):
    """``t0 = clamp(t - wt // 2, 0, T - wt)``, size kept at the borders; a window of the axis or more is the axis."""
    for n in range(1, 12):
        for a in range(1, n + 4):
            for x in range(n):
                lo, hi = axis_window(x, n, a)
                if a >= n:
                    assert (lo, hi) == (0, n - 1)
                    assert axis_window(x, n, a, "clip") == (0, n - 1)
                    continue
                assert lo == min(max(x - a // 2, 0), n - a) and hi == lo + a - 1
                assert lo <= x <= hi and hi - lo + 1 == a
                c_lo, c_hi = axis_window(x, n, a, "clip")
                assert (c_lo, c_hi) == (max(x - a // 2, 0), min(x - a // 2 + a - 1, n - 1))
                assert lo <= c_lo <= x <= c_hi <= hi  # the cut window never reaches past the shifted one
    assert axis_window(0, 10, 4) == (0, 3) and axis_window(9, 10, 4) == (6, 9) and axis_window(5, 10, 4) == (3, 6)
    assert axis_window(5, 10, 3) == (4, 6) and axis_window(0, 10, 3, "clip") == (0, 1)
    with expect_error(ValueError, None):
        axis_window(0, 4, 0)
    with expect_error(ValueError, None):
        axis_window(4, 4, 2)
    with expect_error(ValueError, None):
        axis_window(0, 4, 2, "wrap")


def test_token_reference_follows_the_rule_on_a_tiny_grid(expect_error):
    """The reference itself, checked pair by pair with plain loops: 3 prefix rows, a 4 x 3 x 5 grid."""
    prefix, grid, window = 3, (4, 3, 5), (2, 3, 3)
    allowed = window_token_pairs(prefix, *grid, window)
    frames, h_tok, w_tok = grid
    rows = prefix + frames * h_tok * w_tok
    assert allowed.shape == (rows, rows)
    for q in range(rows):
        for k in range(rows):
            if q < prefix or k < prefix:
                want = True
            else:
                qt, qh, qw = np.unravel_index(q - prefix, grid)
                kt, kh, kw = np.unravel_index(k - prefix, grid)
                t0 = min(max(qt - window[0] // 2, 0), frames - window[0])
                w0 = min(max(qw - window[2] // 2, 0), w_tok - window[2])
                want = t0 <= kt < t0 + window[0] and w0 <= kw < w0 + window[2]  # the row window is the axis
            assert allowed[q, k] == want, (q, k)
    # every video row attends exactly window-many video rows plus the prefix
    assert (allowed[prefix:, prefix:].sum(axis=1) == 2 * 3 * 3).all()
    with expect_error(ValueError, None):
        window_token_pairs(0, 30, 24, 42, None)


@pytest.mark.parametrize("layout", SMALL_LAYOUTS)
@pytest.mark.parametrize("border", ["shift", "clip"])
def test_small_layouts_against_the_token_rule(layout, border):
    checked = forced_cases = 0
    for window in windows_for(layout.grid):
        _, stats_f = check_against_token_rule(layout, window, border)
        checked += 1
        forced_cases += stats_f.forced_pairs > 0
    assert checked == len(windows_for(layout.grid))
    if layout.sp > 1 and layout.frames > 2:
        assert forced_cases > 0, "no window of this layout needed a forced block: the rule went untested"


def test_random_small_layouts_against_the_token_rule():
    rng = random.Random(20261218)
    done = 0
    while done < 60:
        sp = rng.choice([1, 2, 4, 8])
        rows = rng.choice([32, 64, 96, 128, 160, 192, 256])
        block = rng.choice([64, 64, 64, 128, 256])
        frames, h_tok, w_tok = rng.randint(1, 10), rng.randint(1, 7), rng.randint(1, 12)
        padded = sp * rows
        if frames * h_tok * w_tok > padded:
            continue
        prefix = rng.randint(0, padded - frames * h_tok * w_tok)
        layout = Layout(prefix, frames, h_tok, w_tok, padded, sp, block, 32 * (block // 64))
        window = (rng.randint(1, frames + 1), rng.randint(1, h_tok + 1), rng.randint(1, w_tok + 1))
        check_against_token_rule(layout, window, rng.choice(["shift", "clip"]))
        done += 1


def test_device_small_shape_against_the_token_rule():
    """The layout of the device test's small case (8 x 1024 rows): its windows, the same-frame one included,
    where far shards keep only the forced block."""
    for window in [(1, 24, 33), (3, 24, 33), (3, 8, 33), (2, 24, 12)]:
        _, stats_f = check_against_token_rule(DEVICE_SMALL, window, "shift")
        assert stats_f.forced_pairs > 0
    _, same_frame = DEVICE_SMALL.build((1, 24, 33))
    assert same_frame.real_blocks == 126 and same_frame.empty_shards == 0


# ------------------------------------------------------------------------------------------------------- (b) invariants


def check_invariants(layout: Layout, window, border: str = "shift"):
    mask, stats = layout.build(window, border=border)
    factor = layout.factor
    cols = layout.nb_pad // factor
    entries = math.ceil(layout.rows / layout.block)
    blocks = real_blocks(layout)
    real = np.zeros((layout.sp, cols), dtype=bool)
    with_prefix = np.zeros((layout.sp, cols), dtype=bool)
    for shard, local, start, _ in blocks:
        real[shard, local] = True
        with_prefix[shard, local] = start < layout.prefix
    by_shard = mask.reshape(layout.sp, mask.shape[1], layout.sp, cols)  # [s_q, qb, s_k, b]
    real_shards = [s for s in range(layout.sp) if real[s].any()]

    # pad blocks: a query block with no real row keeps nothing, and no block without a real row is ever kept
    assert not by_shard[~real[:, : mask.shape[1]]].any()
    assert not by_shard[:, :, ~real].any()
    assert mask.shape[1] >= entries and cols >= entries
    # every query block with a real row keeps a block with a real row in every shard that has one
    kept_in_shard = by_shard.any(axis=3)  # [s_q, qb, s_k]
    for shard, local, _, _ in blocks:
        assert kept_in_shard[shard, local, real_shards].all(), (shard, local)
    # prefix: every block with a prefix row is a key of every real query block, and keeps every real block
    for shard, local, _, _ in blocks:
        assert by_shard[shard, local][with_prefix].all()
        if with_prefix[shard, local]:
            assert by_shard[shard, local][real].all()
    assert stats.kept_pairs == int(mask.sum())
    assert stats.empty_shards == layout.sp - len(real_shards)
    return mask, stats


@pytest.mark.parametrize("layout", SMALL_LAYOUTS)
def test_invariants_on_small_layouts(layout):
    for window in windows_for(layout.grid):
        check_invariants(layout, window)
        check_invariants(layout, window, "clip")


def test_entries_land_where_the_op_reads_them():
    """A hand-made case: 4 frames of 64 tokens, no prefix, 2 shards of 2 blocks, so block ``b`` of shard ``s`` is
    frame ``2 s + b``. The op reads ``[s_q, qb, s_k * nb_pad + b]``."""
    layout = Layout(0, 4, 8, 8, 256, 2)

    def entries(mask):
        return sorted((int(a), int(b), int(c)) for a, b, c in zip(*np.nonzero(mask)))

    # same frame only: each block keeps itself
    mask, stats = layout.build((1, 8, 8), force_block_per_shard=False)
    assert entries(mask) == [(0, 0, 0), (0, 1, 1), (1, 0, 32), (1, 1, 33)]
    assert stats.kept_fraction == 4 / 16
    # with the forced block: also block 0 of the other shard (column 32 for shard 1, column 0 for shard 0)
    mask, stats = layout.build((1, 8, 8))
    assert entries(mask) == [(0, 0, 0), (0, 0, 32), (0, 1, 1), (0, 1, 32), (1, 0, 0), (1, 0, 32), (1, 1, 0), (1, 1, 33)]
    assert stats.forced_pairs == 4 and stats.kept_by_shard == ((2, 2), (2, 2))
    # two frames, shifted at the borders: frames 0 and 1 see {0, 1}, frame 2 sees {1, 2}, frame 3 sees {2, 3}
    mask, stats = layout.build((2, 8, 8), force_block_per_shard=False)
    assert entries(mask) == [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 1), (1, 0, 32), (1, 1, 32), (1, 1, 33)]
    # the same window cut at the borders: frame 0 sees only itself (there is no frame -1)
    mask, _ = layout.build((2, 8, 8), force_block_per_shard=False, border="clip")
    assert entries(mask) == [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 0, 1), (1, 0, 32), (1, 1, 32), (1, 1, 33)]
    # the whole clip: all 16 pairs
    mask, stats = layout.build(None)
    assert int(mask.sum()) == 16 and stats.kept_fraction == 1.0 and stats.forced_pairs == 0


def test_uploaded_tensor_read_as_the_reader_kernel_reads_it(expect_error):
    """``sparse_ring_reader.cpp`` reads one mask row per (head, Q block), page ``head * nqb_pad + qb``, and in it
    the slice of shard ``ring_id`` at word ``ring_id * nb_pad``. Read the host tensor that way."""
    layout = Layout(70, 9, 10, 13, 1280, 8)
    mask, _ = layout.build((2, 10, 13))
    heads = 3
    host = expand_block_mask(mask, heads)
    assert host.dtype == torch.int32 and tuple(host.shape) == (8, heads, 32, 8 * 32)
    assert set(host.unique().tolist()) <= {0, 1}
    nqb_pad, nb_pad = 32, 32
    for chip in range(layout.sp):
        pages = host[chip].reshape(heads * nqb_pad, layout.sp * nb_pad)  # one page per (head, Q block)
        for head in range(heads):
            for qb in range(nqb_pad):
                row = pages[head * nqb_pad + qb]
                for ring_id in range(layout.sp):
                    piece = row[ring_id * nb_pad : (ring_id + 1) * nb_pad]
                    assert np.array_equal(piece.numpy() != 0, mask[chip, qb, ring_id * nb_pad : (ring_id + 1) * nb_pad])
    with expect_error(ValueError, None):
        expand_block_mask(mask[0], heads)


def test_block_sizes_128_and_256_are_the_coarser_view_of_the_same_rule():
    """Without forcing, an entry of a 128- or 256-row mask is the OR of the 64-row entries it covers."""
    layout = Layout(70, 9, 10, 13, 1280, 8, 64, 128)
    for window in [(1, 10, 13), (2, 4, 13), (3, 10, 5)]:
        fine, _ = layout.build(window, force_block_per_shard=False)
        for block in (128, 256):
            factor = block // 64
            coarse, stats = layout._replace(block=block).build(window, force_block_per_shard=False)
            assert coarse.shape == (8, 128 // factor, 8 * 128 // factor)
            pooled = fine.reshape(8, 128 // factor, factor, 8, 128 // factor, factor).any(axis=(2, 5))
            assert np.array_equal(coarse, pooled.reshape(coarse.shape))
            assert stats.block_size == block


def test_bad_layouts_are_refused(expect_error):
    good = dict(sp_factor=8, nb_pad=32)
    build_window_block_mask(70, 9, 10, 13, 1280, (2, 10, 13), **good)
    for bad, kwargs in [
        ((70, 9, 10, 13, 1288, (2, 10, 13)), good),  # rows per shard not a multiple of 32
        ((70, 9, 10, 13, 1281, (2, 10, 13)), good),  # not a multiple of the shard count
        ((200, 9, 10, 13, 1280, (2, 10, 13)), good),  # more rows than the padded length
        ((70, 9, 10, 13, 1280, (2, 10, 13)), dict(sp_factor=8, nb_pad=48)),  # nb_pad not a multiple of 32
        ((70, 9, 10, 13, 1280, (2, 10, 13)), dict(sp_factor=8, nb_pad=32, block_size=96)),
        ((70, 9, 10, 13, 1280, (2, 10, 13)), dict(sp_factor=8, nb_pad=32, block_size=128)),  # 128 needs nb_pad % 64
        ((70, 9, 10, 13, 1280, (2, 10, 13)), dict(sp_factor=8, nb_pad=32, border="wrap")),
        ((70, 9, 10, 13, 1280, (0, 10, 13)), good),
        ((70, 9, 10, 13, 1280, (2, 10)), good),
        ((-1, 9, 10, 13, 1280, (2, 10, 13)), good),
        ((70, 0, 10, 13, 1280, (2, 10, 13)), good),
        ((70, 9, 10, 13, 8 * 2112, (2, 10, 13)), good),  # 33 blocks per shard do not fit nb_pad 32
    ]:
        with expect_error(ValueError, None):
            build_window_block_mask(*bad, **kwargs)
        with expect_error(ValueError, None):
            predict_window_kept(*bad, **kwargs)
    assert nb_pad_for_rows(15040) == 256 and nb_pad_for_rows(13664) == 224 and nb_pad_for_rows(32) == 32
    assert clip_window((200, 30, 50), (107, 24, 42)) == (107, 24, 42)
    assert normalise_window((200, 30, 50), (107, 24, 42)) is None and normalise_window(None, (107, 24, 42)) is None
    assert normalise_window((8, 30, 50), (107, 24, 42)) == (8, 24, 42)


# -------------------------------------------------------------------------------------------------- (c) the 15 s layout

# Kept % of block pairs from an independent token-level count: a symmetric window, |frame| <= dt and |row| <= dr,
# CUT at the clip's borders, with NO forced block. Window = 2 d + 1.
REFERENCE_PREFIX_ONLY_PERCENT = 2.33
REFERENCE_KEPT_PERCENT = {
    (1, 24, 42): 3.36,  # same frame only
    (3, 24, 42): 5.16,  # +-1 frame
    (5, 24, 42): 6.95,  # +-2 frames
    (9, 24, 42): 10.48,  # +-4 frames
    (17, 24, 42): 17.34,  # +-8 frames
    (3, 9, 42): 3.59,  # +-1 frame, +-4 rows
    (9, 17, 42): 8.04,  # +-4 frames, +-8 rows
}
# What the pipeline's masks keep for the same windows: the box is SHIFTED at the borders and every query block
# keeps one forced block in each shard where it keeps nothing else. (shift without forced, shift with forced), in %.
OURS_15S = {
    (1, 24, 42): (3.36, 3.70),
    (3, 24, 42): (5.18, 5.52),
    (5, 24, 42): (7.00, 7.34),
    (9, 24, 42): (10.65, 10.97),
    (17, 24, 42): (17.95, 18.24),
    (3, 9, 42): (3.69, 4.04),
    (9, 17, 42): (8.96, 9.28),
}


def test_15s_layout_shape_and_blocks():
    mask, stats = CLIP_15S.build((8, 24, 42))
    assert mask.shape == (8, 256, 2048) and mask.dtype == np.bool_
    assert (stats.logical_rows, stats.rows_per_shard) == (109101, 13664)
    assert (stats.real_blocks, stats.prefix_blocks, stats.real_pairs) == (1709, 20, 1709**2)
    assert round(100 * stats.prefix_only_fraction, 2) == REFERENCE_PREFIX_ONLY_PERCENT
    # shards 0..6 hold 214 blocks, the last one 211 (its blocks 211..213 are padding); columns 214..255 are padding
    by_shard = mask.reshape(8, 256, 8, 256)
    assert [int(by_shard[s].any(axis=(1, 2)).sum()) for s in range(8)] == [214] * 7 + [211]
    assert not by_shard[:, :, :, 214:].any() and not by_shard[:, 214:].any() and not by_shard[7, 211:].any()
    assert not by_shard[:, :, 7, 211:].any()
    check_invariants(CLIP_15S, (8, 24, 42))


def test_15s_kept_fractions_against_the_token_count():
    """Cut windows without forcing reproduce the token-level count to its two decimals. The pipeline's masks keep more, for two
    reasons that this test separates: (1) the box is shifted at the borders, so the first and last frames (and
    rows) keep a full-size window where the cut window loses up to half of it; with a one-frame window nothing
    moves and the two rules keep the same pairs; (2) the forced blocks: a query block keeps blocks in about two
    shards (the prefix in shard 0, its own frames in one or two), so about six of the eight shards get one
    forced block, 0.3 % of the pairs."""
    seen = {}
    for window, reference_percent in REFERENCE_KEPT_PERCENT.items():
        _, cut = CLIP_15S.build(window, border="clip", force_block_per_shard=False)
        _, shifted = CLIP_15S.build(window, force_block_per_shard=False)
        _, ours = CLIP_15S.build(window)
        seen[window] = (round(100 * shifted.kept_fraction, 2), round(100 * ours.kept_fraction, 2))
        assert round(100 * cut.kept_fraction, 2) == reference_percent, (window, cut.kept_fraction)
        assert cut.kept_pairs <= shifted.kept_pairs
        assert ours.kept_pairs == shifted.kept_pairs + ours.forced_pairs
        # between 4 and 7 forced blocks per video query block, none for the 20 dense prefix query blocks
        video_blocks = ours.real_blocks - ours.prefix_blocks
        assert 4 * video_blocks <= ours.forced_pairs <= 7 * video_blocks, (window, ours.forced_pairs)
        if window[0] == 1 and window[1] == 24:
            assert cut.kept_pairs == shifted.kept_pairs  # nothing to shift: the whole difference is forced blocks
        else:
            assert cut.kept_pairs < shifted.kept_pairs
    assert seen == OURS_15S, seen


def test_15s_whole_clip_keeps_every_pair_of_real_blocks():
    for window in [(107, 24, 42), (200, 24, 42), None]:
        mask, stats = CLIP_15S.build(window)
        assert stats.kept_pairs == stats.real_pairs == 1709**2 == int(mask.sum())
        assert stats.forced_pairs == 0 and stats.kept_fraction == 1.0
        assert (stats.blocks_per_query_min, stats.blocks_per_query_max) == (1709, 1709)
        assert stats.kept_by_shard[7] == (214 * 211,) * 7 + (211 * 211,)
    # a full-size window in the cut rule is the whole axis as well
    _, cut = CLIP_15S.build((107, 24, 42), border="clip", force_block_per_shard=False)
    assert cut.kept_pairs == cut.real_pairs


def test_15s_mask_builds_in_seconds():
    t0 = time.perf_counter()
    _, stats = CLIP_15S.build((32, 12, 42))
    seconds = time.perf_counter() - t0
    print(f"15 s layout, window 32x12x42: built in {seconds:.2f} s, kept {100 * stats.kept_fraction:.2f} %")
    assert seconds < 20.0  # a few tenths of a second on an idle host; the bound only catches a quadratic slip


# ---------------------------------------------------------------------------------------------------- (d) the quantiser


def is_superset(wide, narrow, grid) -> bool:
    """Whether ``wide`` attends at least what ``narrow`` attends (None = dense = everything)."""
    if wide is None:
        return True
    if narrow is None:
        return False
    return all(a >= b for a, b in zip(wide, clip_window(narrow, grid)))


def test_quantiser_returns_supersets_and_few_windows():
    grid = (107, 24, 42)
    # the shape of a plan: dense first, then windows that shrink as the noise goes down
    windows = [None] * 20 + [(107, 23, 42), (107, 21, 40), (107, 19, 37), (107, 17, 33), (107, 15, 29)]
    windows += [(107, 13, 25), (96, 12, 23), (80, 12, 21), (61, 12, 21), (44, 12, 21), (30, 12, 21), (19, 12, 21)]
    windows += [(12, 12, 21), (8, 12, 21)]
    for limit in range(0, 16):
        out = quantise_windows(windows, grid, limit)
        assert len(out) == len(windows)
        assert all(is_superset(q, w, grid) for q, w in zip(out, windows)), limit
        assert len({q for q in out if q is not None}) <= limit
        assert all(q is None for q, w in zip(out, windows) if w is None)
        assert all(q is None or (q != grid and len(q) == 3) for q in out)
    # enough room: nothing changes
    assert quantise_windows(windows, grid, 14) == windows
    # no room at all: everything is dense
    assert quantise_windows(windows, grid, 0) == [None] * len(windows)
    # fewer windows never cost less
    volume = lambda ws: sum(math.prod(grid if w is None else w) for w in ws)
    costs = [volume(quantise_windows(windows, grid, limit)) for limit in range(0, 15)]
    assert costs[14] == volume(windows) and costs[0] == len(windows) * math.prod(grid)
    assert all(costs[i] >= costs[14] for i in range(15))


def test_quantiser_ladders_and_edges(expect_error):
    grid = (107, 24, 42)
    ladders = ([8, 16, 32, 64], [12], [42])
    windows = [(5, 3, 10), (8, 12, 42), (9, 12, 42), (33, 13, 42), (64, 12, 1), (65, 12, 42), None, (300, 99, 99)]
    out = quantise_windows(windows, grid, 10, ladders=ladders)
    assert out == [(8, 12, 42), (8, 12, 42), (16, 12, 42), (64, 24, 42), (64, 12, 42), (107, 12, 42), None, None]
    assert all(is_superset(q, w, grid) for q, w in zip(out, windows))
    # the limit still holds with a ladder: rungs are dropped until it does
    for limit in range(0, 5):
        out = quantise_windows(windows, grid, limit, ladders=ladders)
        assert len({q for q in out if q is not None}) <= limit
        assert all(is_superset(q, w, grid) for q, w in zip(out, windows))
    # a ladder value above the axis is the axis; the result is the same list
    assert quantise_windows(windows, grid, 10, ladders=([8, 16, 32, 64, 500], [12, 24], [42, 84])) == quantise_windows(
        windows, grid, 10, ladders=ladders
    )
    assert quantise_windows([], grid, 3) == []
    assert quantise_windows([None, None], grid, 0) == [None, None]
    with expect_error(ValueError, None):
        quantise_windows(windows, grid, -1)
    with expect_error(ValueError, None):
        quantise_windows(windows, grid, 3, ladders=([8], [12]))
    with expect_error(ValueError, None):
        quantise_windows([(0, 1, 1)], grid, 3)


def test_quantiser_random_lists_and_a_kept_fraction_cost():
    rng = random.Random(7)
    layout = Layout(70, 9, 10, 13, 1280, 8)
    cost = lambda w: predict_window_kept_fraction(layout.prefix, *layout.grid, layout.padded, w, sp_factor=layout.sp)
    for _ in range(40):
        grid = (rng.randint(1, 12), rng.randint(1, 10), rng.randint(1, 14))
        windows = [
            (
                None
                if rng.random() < 0.2
                else (rng.randint(1, grid[0] + 2), rng.randint(1, grid[1] + 2), rng.randint(1, grid[2] + 2))
            )
            for _ in range(rng.randint(0, 14))
        ]
        limit = rng.randint(0, 6)
        out = quantise_windows(windows, grid, limit)
        assert len(out) == len(windows)
        assert all(is_superset(q, w, grid) for q, w in zip(out, windows))
        assert len({q for q in out if q is not None}) <= limit
    # with the layout's kept fraction as the cost
    windows = [(1, 10, 13), (2, 10, 13), (3, 5, 13), (4, 10, 13), (5, 3, 13), (6, 10, 13)]
    out = quantise_windows(windows, layout.grid, 2, cost=cost)
    assert all(is_superset(q, w, layout.grid) for q, w in zip(out, windows))
    assert len({q for q in out if q is not None}) <= 2


# ----------------------------------------------------------------------------- (e) the predictor against the built mask

TABLE_TIMES = (107, 64, 48, 32, 24, 16, 8)
TABLE_HEIGHTS = (24, 16, 12, 8)
# Kept % of block pairs on the 15 s layout, forced blocks included: [time window][row window], full width.
TABLE_15S = {
    107: (100.00, 77.31, 63.13, 47.24),
    64: (60.93, 47.31, 38.83, 29.32),
    48: (46.39, 36.16, 29.79, 22.66),
    32: (31.86, 25.01, 20.75, 16.00),
    24: (24.60, 19.43, 16.24, 12.67),
    16: (17.33, 13.86, 11.72, 9.34),
    8: (10.06, 8.28, 7.20, 6.01),
}


def test_predictor_equals_the_built_mask_on_the_15s_table():
    """Stated error of the predictor: none. Every count is the built mask's."""
    predict_s = build_s = 0.0
    for wt in TABLE_TIMES:
        row = []
        for wh in TABLE_HEIGHTS:
            window = (wt, wh, 42)
            t0 = time.perf_counter()
            predicted = CLIP_15S.predict(window)
            t1 = time.perf_counter()
            _, built = CLIP_15S.build(window)
            t2 = time.perf_counter()
            predict_s += t1 - t0
            build_s += t2 - t1
            assert predicted.same_counts(built), (window, predicted, built)
            assert predicted.kept_by_shard is None and built.kept_by_shard is not None
            row.append(round(100 * built.kept_fraction, 2))
        assert tuple(row) == TABLE_15S[wt], (wt, row)
        print(f"wt {wt:3d}: " + "  ".join(f"{value:6.2f}" for value in row))
    print(f"28 windows: predicted in {predict_s:.2f} s, built in {build_s:.2f} s")


def test_predictor_equals_the_built_mask_on_other_15s_windows():
    """Narrow column windows, odd sizes, both border rules, with and without forcing, block sizes, other grids."""
    for window, kwargs in [
        ((8, 12, 21), {}),
        ((8, 12, 8), {}),
        ((3, 5, 3), {}),
        ((1, 1, 1), {}),
        ((16, 24, 10), {}),
        ((9, 17, 42), {"border": "clip"}),
        ((9, 17, 5), {"border": "clip", "force_block_per_shard": False}),
        ((24, 12, 42), {"force_block_per_shard": False}),
    ]:
        _, built = CLIP_15S.build(window, **kwargs)
        assert CLIP_15S.predict(window, **kwargs).same_counts(built), (window, kwargs)
    for block in (128, 256):
        coarse = CLIP_15S._replace(block=block)
        for window in [(8, 12, 42), (24, 24, 42), (3, 5, 9)]:
            _, built = coarse.build(window)
            assert coarse.predict(window).same_counts(built), (block, window)
    # the other exact-aspect grids of the 15 s clip: 20x35, 16x28 and 12x21 tokens
    for h_tok, w_tok, padded in [(20, 35, 76288), (16, 28, 49408), (12, 21, 28416)]:
        layout = Layout(1245, 107, h_tok, w_tok, padded, 8, 64, 256)
        for window in [(8, h_tok, w_tok), (32, h_tok // 2, w_tok), (16, h_tok // 2, w_tok // 2)]:
            _, built = layout.build(window)
            assert layout.predict(window).same_counts(built), (layout, window)
            check_invariants(layout, window)


def test_plan_kept_fractions_feed_the_schedule_library():
    """One block-level kept fraction per forward of a plan: None for a dense forward, each grid padded as the
    pipeline pads it."""
    assert [padded_rows_for(rows) for rows in (109101, 76145, 49181, 28209)] == [109312, 76288, 49408, 28416]
    assert padded_rows_for(1024, 8) == 1024 and padded_rows_for(1025, 8) == 1280 and padded_rows_for(100, 4) == 128
    forwards = [
        ((107, 12, 21), None),
        ((107, 16, 28), (107, 16, 28)),  # the whole grid: dense
        ((107, 16, 28), (16, 8, 28)),
        ((107, 24, 42), (8, 24, 42)),
        ((107, 24, 42), (8, 24, 42)),
        ((107, 24, 42), (8, 99, 99)),  # the same window, written wider than the grid
    ]
    got = plan_kept_fractions(forwards, 1245)
    assert got[:2] == [None, None] and got[3] == got[4] == got[5]
    assert round(100 * got[3], 2) == TABLE_15S[8][0]
    _, built = Layout(1245, 107, 16, 28, 49408, 8, 64, 256).build((16, 8, 28))
    assert got[2] == built.kept_fraction
    # keywords reach the predictor
    without = plan_kept_fractions(forwards, 1245, force_block_per_shard=False, border="clip")
    assert without[3] < got[3] and without[:2] == [None, None]
    assert plan_kept_fractions([], 1245) == []


# -------------------------------------------------------------------------------------- Host half of the device helpers


class _Uploads:
    """Stands in for the device: records what would be uploaded and freed."""

    def __init__(self):
        self.uploaded = []
        self.freed = []

    def upload(self, mask, *, mesh_device, sp_axis, heads, synchronize=False):
        handle = ("tensor", len(self.uploaded))
        self.uploaded.append((handle, mask, mesh_device, sp_axis, heads, synchronize))
        return handle

    def free(self, handle):
        self.freed.append(handle)


class _Transformer:
    mesh_device = "mesh"
    sp_mesh_axis = 1

    def __init__(self):
        self.bound = []

    def set_static_block_routing(self, routing):
        self.bound.append(routing)


def small_sparse_layout(**kwargs) -> C2SSparseLayout:
    fields = dict(n_prefix_rows=70, frames=9, h_tok=10, w_tok=13, padded_rows=1280, sp_factor=8, nb_pad=32, heads=14)
    return C2SSparseLayout(**{**fields, **kwargs})


def test_sparse_layout_takes_nb_pad_from_the_capacity(expect_error):
    layout = C2SSparseLayout.for_request(
        n_prefix_rows=1245, grid=(107, 24, 42), padded_rows=109312, sp_factor=8, max_sequence_length=120320, heads=14
    )
    assert (layout.nb_pad, layout.rows_per_chip, layout.logical_rows) == (256, 13664, 109101)
    assert layout.mask_shape == (1, 14, 256, 2048) and layout.mask_bytes_per_chip == 14 * 256 * 2048 * 4
    assert round(layout.mask_bytes_per_chip / 1e6, 1) == 29.4
    # a shorter request on the same pipeline has the same mask shape: one program for every length
    short = C2SSparseLayout.for_request(
        n_prefix_rows=1245, grid=(107, 12, 21), padded_rows=28416, sp_factor=8, max_sequence_length=120320, heads=14
    )
    assert short.mask_shape == layout.mask_shape and short != layout
    coarse = C2SSparseLayout.for_request(
        n_prefix_rows=1245,
        grid=(107, 24, 42),
        padded_rows=109312,
        sp_factor=8,
        max_sequence_length=120320,
        heads=14,
        block_size=256,
    )
    assert coarse.mask_shape == (1, 14, 64, 512)
    mask, stats = layout.build((8, 24, 42))
    assert mask.shape == (8, 256, 2048) and round(100 * stats.kept_fraction, 2) == TABLE_15S[8][0]

    packed = SimpleNamespace(sequence_length=109101, num_condition_video_rows=0, num_condition_audio_rows=0)
    same = C2SSparseLayout.for_packed_sequence(
        packed, grid=(107, 24, 42), padded_rows=109312, sp_factor=8, max_sequence_length=120320, heads=14
    )
    assert same == layout
    # an fl2va-like layout: one keyframe anchor block (1008 condition video rows at the 24x42 grid) between the 39
    # text rows and the audio rows, the target video rows the tail of the sequence (the order of
    # build_packed_sequence); every row ahead of the target is a prefix row (c2s_mask.packed_prefix_rows)
    fl2va = dict(grid=(107, 24, 42), padded_rows=110336, sp_factor=8, max_sequence_length=120320, heads=14)

    def anchored_like(rows):
        return SimpleNamespace(
            sequence_length=110109, num_condition_video_rows=1008, num_condition_audio_rows=0, video_indices=rows
        )

    anchored = anchored_like(torch.cat([torch.arange(39, 39 + 1008), torch.arange(2253, 110109)]))
    with_anchor = C2SSparseLayout.for_packed_sequence(anchored, **fl2va)
    assert with_anchor.n_prefix_rows == 110109 - 107 * 24 * 42 == 2253
    assert with_anchor == C2SSparseLayout.for_request(n_prefix_rows=2253, **fl2va)
    assert with_anchor.logical_rows == 110109 and with_anchor.mask_shape == layout.mask_shape
    # refused: condition rows without video_indices; a target that is not the tail (its rows one late); condition
    # rows behind the target; a row short of the grid
    no_indices = SimpleNamespace(sequence_length=110109, num_condition_video_rows=1008, num_condition_audio_rows=0)
    with expect_error(ValueError, "video_indices"):
        C2SSparseLayout.for_packed_sequence(no_indices, **fl2va)
    for rows in (
        anchored.video_indices + 1,
        torch.cat([anchored.video_indices[1008:], anchored.video_indices[:1008]]),
        anchored.video_indices[:-1],
    ):
        with expect_error(ValueError, "ahead of the target"):
            C2SSparseLayout.for_packed_sequence(anchored_like(rows), **fl2va)
    with expect_error(ValueError, None):  # more video rows than the sequence holds
        C2SSparseLayout.for_packed_sequence(
            packed, grid=(109, 24, 42), padded_rows=110336, sp_factor=8, max_sequence_length=120320, heads=14
        )


def test_mask_cache_uploads_once_per_layout_and_window(expect_error):
    device = _Uploads()
    cache = C2SWindowMaskCache("mesh", 1, upload=device.upload, free=device.free)
    layout = small_sparse_layout()
    first = cache.routing(layout, (2, 10, 13))
    assert first["block_counts"] is None and first["block_size"] == 64 and first["window"] == (2, 10, 13)
    assert first["block_mask"] == ("tensor", 0) and first["stats"].window == (2, 10, 13)
    handle, mask, mesh, sp_axis, heads, synchronize = device.uploaded[0]
    assert (mesh, sp_axis, heads, synchronize) == ("mesh", 1, 14, True) and mask.shape == (8, 32, 256)
    assert np.array_equal(mask, layout.build((2, 10, 13))[0])
    # the same window again, and the same window written wider than the grid: no new upload
    assert cache.routing(layout, (2, 10, 13)) is first and cache.routing(layout, (2, 99, 99)) is first
    assert len(device.uploaded) == 1 and (cache.hits, cache.misses) == (2, 1)
    # another window, another layout: one upload each
    second = cache.routing(layout, (3, 5, 13))
    other = small_sparse_layout(padded_rows=1536)
    third = cache.routing(other, (2, 10, 13))
    assert len(device.uploaded) == 3 and len(cache) == 3 and third is not first
    assert (layout, (2, 10, 13)) in cache and (layout, (4, 10, 13)) not in cache
    size = cache.size()
    assert size["entries"] == 3 and size["bytes_per_chip"] == 3 * 14 * 32 * 256 * 4
    assert size["windows"] == [[2, 10, 13], [3, 5, 13], [2, 10, 13]] and size["misses"] == 3
    with expect_error(ValueError, None):
        cache.routing(layout, (9, 10, 13))  # the whole grid is dense attention, not a mask
    # release frees the device tensors
    assert cache.release(other) == 1 and device.freed == [third["block_mask"]]
    assert cache.release() == 2 and len(cache) == 0
    assert device.freed == [third["block_mask"], first["block_mask"], second["block_mask"]]


def test_mask_cache_evicts_the_least_recently_used(expect_error):
    device = _Uploads()
    cache = C2SWindowMaskCache("mesh", 1, max_entries=2, upload=device.upload, free=device.free)
    layout = small_sparse_layout()
    a = cache.routing(layout, (1, 10, 13))
    b = cache.routing(layout, (2, 10, 13))
    assert cache.routing(layout, (1, 10, 13)) is a  # a is now the most recently used
    c = cache.routing(layout, (3, 10, 13))
    assert device.freed == [b["block_mask"]] and cache.evictions == 1 and len(cache) == 2
    assert (layout, (1, 10, 13)) in cache and (layout, (3, 10, 13)) in cache and c["block_mask"] not in device.freed
    with expect_error(ValueError, None):
        C2SWindowMaskCache("mesh", 1, max_entries=0)


def test_bind_window_binds_a_mask_or_dense(expect_error):
    device = _Uploads()
    transformer = _Transformer()
    cache = C2SWindowMaskCache("mesh", 1, upload=device.upload, free=device.free)
    layout = small_sparse_layout()
    routing = bind_window(transformer, layout, (2, 10, 13), cache=cache)
    assert transformer.bound == [routing] and routing["block_mask"] == ("tensor", 0)
    assert set(routing) >= {"block_mask", "block_counts", "block_size"}
    record = routing_record(routing)
    assert record["window"] == [2, 10, 13] and record["kept_fraction"] == round(routing["stats"].kept_fraction, 6)
    # dense: None, or a window that covers the grid; nothing is uploaded
    assert bind_window(transformer, layout, None, cache=cache) is None
    assert bind_window(transformer, layout, (9, 10, 13), cache=cache) is None
    assert bind_window(transformer, layout, (50, 50, 50), cache=cache) is None
    assert transformer.bound[1:] == [None, None, None] and len(device.uploaded) == 1
    assert routing_record(None) == {"window": None, "kept_fraction": 1.0}
    # the same window on a later forward: the cached mask
    assert bind_window(transformer, layout, (2, 10, 13), cache=cache) is routing and len(device.uploaded) == 1
    with expect_error(ValueError, None):
        bind_window(transformer, layout, (0, 10, 13), cache=cache)
    # without a cache argument the cache lives on the transformer; its size is set once
    own = window_mask_cache(transformer)
    assert own is window_mask_cache(transformer) and own is not cache
    assert (own.mesh_device, own.sp_axis) == ("mesh", 1)
    assert window_mask_cache(transformer, max_entries=None) is own
    with expect_error(ValueError, "max_entries"):
        window_mask_cache(transformer, max_entries=3)


# -------------------------------------------------------------------- Model hooks: the real methods on stand-in objects


def bare_attention(**attributes) -> MiniMaxH3Attention:
    """A ``MiniMaxH3Attention`` without its constructor (which needs a device), with just the attributes the
    methods under test read."""
    attention = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
    defaults = dict(
        use_ring=True,
        dynamic_length=True,
        vsa_config=None,
        vsa_prepass=None,
        sol_prepass=None,
        static_block_routing=None,
        mesh_device="mesh",
    )
    for name, value in {**defaults, **attributes}.items():
        setattr(attention, name, value)
    return attention


def test_attention_setter_checks_and_binds(expect_error, monkeypatch):
    capturing = []
    monkeypatch.setattr(ttnn, "is_trace_capture_active", lambda mesh_device: bool(capturing))
    attention = bare_attention()
    routing = {"block_mask": "mask", "block_counts": None, "block_size": 64}
    attention.set_static_block_routing(routing)
    assert attention.static_block_routing is routing
    attention.set_static_block_routing(None)
    assert attention.static_block_routing is None
    # the token refiner's attention is local: it cannot take a routing (and None is always fine)
    local = bare_attention(use_ring=False)
    local.set_static_block_routing(None)
    with expect_error(ValueError, "ring"):
        local.set_static_block_routing(routing)
    # off the dynamic-length path the pad tail is not hidden: refused, with or without block_counts
    bucketed = bare_attention(dynamic_length=False)
    for bad in (routing, {**routing, "block_counts": "counts"}):
        with expect_error(ValueError, "dynamic_length"):
            bucketed.set_static_block_routing(bad)
    # a bound VSA or Sol pre-pass would take the forward before the mask: refused
    for busy in ({"vsa_prepass": "vsa prepass"}, {"sol_prepass": "sol prepass"}):
        with expect_error(ValueError, "pre-pass"):
            bare_attention(**busy).set_static_block_routing(routing)
    # under trace capture: refused (the mask's address would be baked into the trace); unbinding is still fine
    capturing.append(True)
    with expect_error(RuntimeError, "eager"):
        attention.set_static_block_routing(routing)
    attention.set_static_block_routing(None)


def test_transformer_setter_reaches_every_block_and_not_the_refiner():
    class _Attention:
        def __init__(self):
            self.calls = []

        def set_static_block_routing(self, routing):
            self.calls.append(routing)

    transformer = MiniMaxH3Transformer3DModel.__new__(MiniMaxH3Transformer3DModel)
    blocks = [SimpleNamespace(attn=_Attention()) for _ in range(5)]
    refiner = SimpleNamespace(attn=_Attention(), blocks=[SimpleNamespace(attn=_Attention())])
    transformer.transformer_blocks = blocks
    transformer.token_refiner = refiner
    routing = {"block_mask": "mask", "block_counts": None, "block_size": 64}
    transformer.set_static_block_routing(routing)
    transformer.set_static_block_routing(None)
    assert all(block.attn.calls == [routing, None] for block in blocks)
    assert refiner.attn.calls == [] and refiner.blocks[0].attn.calls == []


def test_sparse_attention_passes_the_static_routing_to_the_op(monkeypatch):
    """``_sparse_attention`` with a static routing: the op gets the mask, no counts, the given block size, the
    length tensor and the capacity-sized gather buffers. With a VSA config and no ``block_size`` argument the call
    is the one it was."""
    calls = []

    def fake_op(q, k, v, mask, **kwargs):
        calls.append((q, k, v, mask, kwargs))
        return "out"

    monkeypatch.setattr(ttnn.transformer, "sparse_ring_sdpa", fake_op)
    buffers = []

    def gather_buffer(shape, dim, axis, dtype=None, capacity=None):
        buffers.append((tuple(shape), dim, axis, dtype, capacity))
        return f"buffer{len(buffers)}"

    ccl = SimpleNamespace(
        get_ag_ping_pong_buffer=gather_buffer,
        get_ag_ping_pong_semaphore=lambda axis: ("semaphore", axis),
        get_topology=lambda axis: ("topology", axis),
        num_links=2,
        ccl_sub_device_id="sub",
    )
    attention = bare_attention(
        ccl_manager=ccl,
        kv_gather_capacity=120320,
        sp_mesh_axis=1,
        parallel_config=SimpleNamespace(sequence_parallel=SimpleNamespace(factor=8)),
        sdpa_worker_grid=(11, 10),
        sdpa_compute_kernel_config="compute config",
        mesh_device="mesh",
    )
    q = SimpleNamespace(shape=(1, 14, 13664, 128))
    k = SimpleNamespace(shape=(1, 14, 13664, 128), dtype="bf16")
    v = SimpleNamespace(shape=(1, 14, 13664, 128), dtype="bf16")
    routing = {"block_mask": "mask", "block_counts": None, "block_size": 64}

    assert attention._sparse_attention(q, k, v, routing, "length tensor", block_size=64) == "out"
    got_q, got_k, got_v, got_mask, kwargs = calls[-1]
    assert (got_q, got_k, got_v, got_mask) == (q, k, v, "mask")
    assert kwargs["block_size"] == 64 and kwargs["block_counts"] is None
    assert kwargs["logical_n_tensor"] == "length tensor" and kwargs["logical_n"] == 8 * 13664
    assert "pooled_k" not in kwargs and "pooled_v" not in kwargs  # kept blocks only
    assert (kwargs["persistent_output_buffer_k"], kwargs["persistent_output_buffer_v"]) == ("buffer1", "buffer2")
    assert buffers == [((1, 14, 13664, 128), 2, 1, "bf16", 120320)] * 2
    assert kwargs["cluster_axis"] == 1 and kwargs["dim"] == 2 and kwargs["num_links"] == 2
    assert kwargs["ccl_core_grid_offset"] == (11, 0) and kwargs["use_column_major_ccl"] is True
    assert kwargs["compute_kernel_config"] == "compute config" and kwargs["mesh_device"] == "mesh"
    assert kwargs["program_config"].q_chunk_size == 64
    assert "k_chunk_size" not in kwargs and "q_blocks_per_pass" not in kwargs

    # another block size is passed through
    attention._sparse_attention(q, k, v, {**routing, "block_size": 256}, "length tensor", block_size=256)
    assert calls[-1][4]["block_size"] == 256

    # the VSA call (five positional arguments, no block_size) still takes the VSA tile size
    vsa = bare_attention(
        **{name: getattr(attention, name) for name in ("ccl_manager", "kv_gather_capacity", "sp_mesh_axis")},
        parallel_config=attention.parallel_config,
        sdpa_worker_grid=(11, 10),
        sdpa_compute_kernel_config="compute config",
        mesh_device="mesh",
        vsa_config=SimpleNamespace(tile_size=128),
        dynamic_length=False,
    )
    vsa._sparse_attention(q, k, v, {"block_mask": "vsa mask", "block_counts": "vsa counts"}, None)
    kwargs = calls[-1][4]
    assert kwargs["block_size"] == 128 and kwargs["block_counts"] == "vsa counts"
    assert "logical_n_tensor" not in kwargs and calls[-1][3] == "vsa mask"


def test_forward_takes_the_static_branch_only_when_a_routing_is_bound(monkeypatch):
    """The real ``forward`` with stand-ins around it. No routing bound: the dense ring call, exactly the call
    without the hook. A routing bound: the sparse call with that routing, and the mask is not freed. The local
    (refiner) path is untouched."""
    freed = []
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor, *args, **kwargs: freed.append(tensor))
    monkeypatch.setattr(ttnn, "is_trace_capture_active", lambda mesh_device: False)
    monkeypatch.setattr(
        ttnn.experimental, "nlp_create_qkv_heads", lambda tensor, **kwargs: (("heads", tensor), None, None)
    )
    monkeypatch.setattr(ttnn.transformer, "concatenate_heads", lambda tensor, **kwargs: ("concat", tensor))
    monkeypatch.setattr(ttnn, "unsqueeze", lambda tensor, dim: ("unsqueeze", tensor))

    def attention_with(**attributes):
        calls = []
        attention = bare_attention(
            parallel_config=SimpleNamespace(
                tensor_parallel=SimpleNamespace(factor=1), sequence_parallel=SimpleNamespace(factor=8)
            ),
            use_fused_agmm=False,
            use_persistent_ccl_buffers=False,
            ag_row_capacity=None,
            hidden_size=64,
            inner_dim=64,
            head_dim=128,
            n_local_heads=14,
            mm_compute_kernel_config="mm config",
            rope_trans_mat="rope matrix",
            _qkv_pins=None,
            _out_pins=None,
            to_qkv=lambda x, **kwargs: ("q", "k", "v"),
            norm_q=lambda x, **kwargs: ("normed", x),
            norm_k=lambda x, **kwargs: ("normed", x),
            to_out=lambda x, **kwargs: ("out", x),
            **attributes,
        )

        def backend(name, result):
            def call(*args, **kwargs):
                calls.append((name, args, kwargs))
                return result

            return call

        attention._ring_attention = backend("ring", "ring result")
        attention._sparse_attention = backend("sparse", "sparse result")
        attention._vsa_attention = backend("vsa", ("vsa result", None))
        attention._sol_attention = backend("sol", "sol result")
        attention._local_attention = backend("local", "local result")
        return attention, calls

    q, k, v = ("normed", "q"), ("normed", "k"), ("heads", "v")
    routing = {"block_mask": "mask", "block_counts": None, "block_size": 64}

    # nothing bound: the dense ring attention
    attention, calls = attention_with()
    assert attention.forward("x", logical_n="length") == ("out", ("unsqueeze", ("concat", "ring result")))
    assert calls == [("ring", (q, k, v, "length"), {})]

    # a routing bound: the sparse op over it; the mask stays allocated
    attention, calls = attention_with()
    attention.set_static_block_routing(routing)
    freed.clear()
    assert attention.forward("x", logical_n="length") == ("out", ("unsqueeze", ("concat", "sparse result")))
    assert calls == [("sparse", (q, k, v, routing, "length"), {"block_size": 64})]
    assert "mask" not in freed and routing["block_mask"] == "mask"
    # unbound again: dense again
    attention.set_static_block_routing(None)
    calls.clear()
    attention.forward("x", logical_n="length")
    assert [name for name, _, _ in calls] == ["ring"]

    # the refiner's local attention: no ring, no routing, the plain SDPA
    attention, calls = attention_with(use_ring=False)
    attention.forward("x")
    assert [name for name, _, _ in calls] == ["local"]


# ----------------------------------------- The device test's host maths and case logic, on a host stand-in for the mesh


class HostBench:
    """The interface of the device test's ``MeshBench`` without a device: an "op call" returns the torch
    reference, with a fault when asked, so the checks can be seen to pass and to fail."""

    head_dim = 128

    def __init__(self, fault=None, sp=8, heads=2, capacity=8 * 2048):
        self.fault, self.sp, self.heads, self.capacity = fault, sp, heads, capacity
        self.sparse_calls = self.dense_calls = self.masks = self.freed = 0

    def upload_shards(self, x):
        return x

    def upload_same(self, x):
        return x.expand(self.sp, -1, -1, -1)

    def length(self, logical_rows):
        return logical_rows

    def upload_mask(self, mask):
        self.masks += 1
        return np.array(mask, copy=True)

    def sparse(self, q, k, v, routing, length):
        self.sparse_calls += 1
        mask = routing["block_mask"]
        real_cols = mask.any(axis=(0, 1))
        if self.fault == "drops a kept block":
            mask = mask.copy()
            kept = np.argwhere(mask)
            mask[tuple(kept[len(kept) // 2])] = False
        elif self.fault == "attends an extra block":
            mask = mask.copy()
            free = np.argwhere(~mask & mask.any(axis=2, keepdims=True) & real_cols[None, None, :])
            mask[tuple(free[len(free) // 2])] = True
        elif self.fault == "reads the mask of the next shard":
            mask = np.roll(mask, 1, axis=0)
        if self.fault == "attends the pad rows":
            length = q.shape[0] * q.shape[2]
        out, _ = device_test.kept_blocks_reference(q, k, v, mask, logical_rows=length, block_size=routing["block_size"])
        if self.fault == "is noisy":
            out = out + 0.2 * out.std() * torch.randn_like(out)
        if self.fault == "doubles the output":
            out = 2.0 * out
        if self.fault == "returns a nan":
            out = out.clone()
            out[0, 0, 0] = float("nan")
        if self.fault == "differs between calls" and self.sparse_calls % 2 == 0:
            out = out + 1e-3
        return out

    def dense(self, q, k, v, length):
        self.dense_calls += 1
        shards, heads, rows, dim = q.shape
        as_rows = lambda x: x.permute(1, 0, 2, 3).reshape(heads, shards * rows, dim).float()
        return torch.nn.functional.scaled_dot_product_attention(
            as_rows(q), as_rows(k)[:, :length], as_rows(v)[:, :length]
        )

    def read(self, out):
        return out

    def sync(self):
        pass

    def free(self, tensor):
        self.freed += 1

    def programs(self):
        return 0


@pytest.fixture
def small_device_cases(monkeypatch, tmp_path):
    """The device test's knobs at a host-sized shape: 8 shards of 128 rows, 6 frames of 9 x 16 tokens."""
    out = tmp_path / "results.jsonl"
    for name, value in {
        "C2S_SPARSE_OUT": str(out),
        "C2S_SPARSE_SMALL_ROWS": "128",
        "C2S_SPARSE_SMALL_PREFIX": "40",
        "C2S_SPARSE_SMALL_GRID": "6x9x16",
        "C2S_SPARSE_SMALL_WINDOWS": "1x9x16,2x9x16,2x4x16",
        "C2S_SPARSE_TIMING_PREFIX": "40",
        "C2S_SPARSE_TIMING_FRAMES": "6",
        "C2S_SPARSE_TIMING_GRIDS": "9x16,6x8",
        "C2S_SPARSE_TIMING_TIMES": "6,3,1",
        "C2S_SPARSE_TIMING_HEIGHTS": "full,half",
        "C2S_SPARSE_REPEATS": "2",
        "C2S_SPARSE_WARM": "1",
        "C2S_SPARSE_UPLOAD_WINDOW": "2x9x16",
        "C2S_SPARSE_UPLOAD_REPEATS": "2",
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("C2S_SPARSE_CASES", "C2S_SPARSE_CAPACITY", "C2S_SPARSE_BLOCK_SIZE", "C2S_SPARSE_QK_SCALE"):
        monkeypatch.delenv(name, raising=False)
    return out


def read_results(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_kept_blocks_reference_against_plain_loops():
    """The device test's reference, checked row by row: 2 shards of 96 rows (blocks of 64 and 32 rows), 3 heads."""
    torch.manual_seed(3)
    shards, heads, rows, dim, logical = 2, 3, 96, 8, 170
    q, k, v = (torch.randn(shards, heads, rows, dim) for _ in range(3))
    mask = np.zeros((shards, 32, shards * 32), dtype=bool)
    mask[0, 0, [0, 32]] = True  # shard 0 block 0 -> block 0 of both shards
    mask[0, 1, [1]] = True  # shard 0 block 1 (32 rows) -> itself
    mask[1, 0, [0, 1, 33]] = True  # shard 1 block 0 -> all of shard 0 and the short last block of shard 1
    # shard 1 block 1 (rows 160..191, real up to 169) keeps nothing: zeros
    out, allowed = device_test.kept_blocks_reference(q, k, v, mask, logical_rows=logical)
    assert out.shape == (heads, shards * rows, dim) and allowed.shape == (shards * rows, shards * rows)
    block_rows = {(0, 0): range(0, 64), (0, 1): range(64, 96), (1, 0): range(96, 160), (1, 1): range(160, 170)}
    kept = {(0, 0): [(0, 0), (1, 0)], (0, 1): [(0, 1)], (1, 0): [(0, 0), (0, 1), (1, 1)], (1, 1): []}
    flat = lambda x: x.permute(1, 0, 2, 3).reshape(heads, shards * rows, dim).double()
    qf, kf, vf = flat(q), flat(k), flat(v)
    for row in range(shards * rows):
        block = (row // rows, (row % rows) // 64)
        keys = [key for key_block in kept[block] for key in block_rows[key_block]]
        assert sorted(torch.nonzero(allowed[row]).flatten().tolist()) == keys
        for head in range(heads):
            if not keys:
                assert not out[head, row].any()
                continue
            weights = torch.softmax(kf[head, keys] @ qf[head, row] * dim**-0.5, dim=0)
            assert torch.allclose(out[head, row].double(), weights @ vf[head, keys], atol=1e-5)
    # everything kept and no padding: plain attention
    full = np.ones((shards, 32, shards * 32), dtype=bool)
    out, _ = device_test.kept_blocks_reference(q, k, v, full, logical_rows=shards * rows)
    dense = torch.nn.functional.scaled_dot_product_attention(qf.float(), kf.float(), vf.float())
    assert torch.allclose(out, dense, atol=1e-5)


def test_block_indicators_show_the_attended_blocks():
    """With indicator values the output is the softmax mass per key block, so the kept set can be read back."""
    torch.manual_seed(5)
    layout = Layout(40, 6, 9, 16, 1024, 8)
    mask, _ = layout.build((2, 4, 16))
    shape = (8, 2, 128, 128)
    q, k = torch.randn(shape), torch.randn(shape)
    v = device_test.indicator_values(8, 2, 128, 128)
    assert v.shape == shape and float(v.sum()) == 2 * 1024 and (v.sum(dim=-1) == 1).all()
    assert device_test.indicator_values(8, 2, 1024, 128) is not None  # the device test's shape: 128 blocks
    assert device_test.indicator_values(8, 2, 1088, 128) is None  # more blocks than channels
    ref, allowed = device_test.kept_blocks_reference(q, k, v, mask, logical_rows=layout.logical)
    seen, expected = device_test.attended_blocks(ref, ref, layout.logical, 16)
    assert torch.equal(seen, expected)
    # the expected set is the mask row of the query's block, cut to blocks with a real row
    blocks = real_blocks(layout)
    pairs = mask_pairs(mask, layout, blocks)
    for index, (shard, local, start, end) in enumerate(blocks):
        want = torch.zeros(16, dtype=torch.bool)
        want[[b[0] * 2 + b[1] for j, b in enumerate(blocks) if pairs[index, j]]] = True
        assert (expected[:, start:end] == want).all()
    assert torch.allclose(ref[:, : layout.logical].sum(dim=-1), torch.ones(2, layout.logical), atol=1e-5)
    # one block less in the mask is seen
    other = mask.copy()
    kept = np.argwhere(other)
    other[tuple(kept[len(kept) // 3])] = False
    wrong, _ = device_test.kept_blocks_reference(q, k, v, other, logical_rows=layout.logical)
    seen, expected = device_test.attended_blocks(wrong, ref, layout.logical, 16)
    assert not torch.equal(seen, expected) and int((seen != expected).sum()) == 2 * 64


def test_device_cases_pass_on_a_faultless_stand_in(small_device_cases):
    bench = HostBench()
    emit = device_test.make_emitter()
    assert device_test.selected_cases() == list(device_test.ALL_CASES)
    failures = device_test.run_cases(bench, device_test.selected_cases(), emit)
    assert failures == [], failures
    rows = read_results(small_device_cases)
    by_case = lambda name: [r for r in rows if r["case"] == name and "done" not in r]
    assert [r["case"] for r in rows if r.get("done")] == list(device_test.ALL_CASES)
    assert all(r["failures"] == 0 for r in rows if r.get("done"))

    correctness = by_case("correctness")
    assert [r["window"] for r in correctness] == [[1, 9, 16], [2, 9, 16], [2, 4, 16]]
    for r in correctness:
        assert r["pcc"] == 1.0 and r["row_rel_max"] == 0.0 and r["second_call_equal"] is True
        assert r["attended_block_mismatches"] == 0 and r["attended_block_checks"] == 2 * 904 * 16
        assert r["rows_per_chip"] == 128 and r["logical_rows"] == 904 and r["forced_pairs"] > 0
        assert r["kept_fraction"] == round(Layout(40, 6, 9, 16, 1024, 8).build(tuple(r["window"]))[1].kept_fraction, 6)

    (whole,) = by_case("whole_clip")
    assert whole["kept_fraction"] == 1.0 and whole["sparse_vs_dense"]["pcc"] > 0.999999
    assert whole["sparse_vs_torch_pcc"] == 1.0 and whole["dense_vs_torch_pcc"] > 0.999999

    (upload,) = by_case("upload")
    assert upload["mask_shape_per_chip"] == [1, 2, 32, 256] and len(upload["upload_with_sync_s"]) == 2
    assert upload["window"] == [2, 9, 16] and upload["rows_per_chip"] == 128

    timing = by_case("timing")
    # two layouts; per layout one dense line, then the time windows 6, 3, 1 with full and with half the rows
    assert [r["rows_per_chip"] for r in timing if r["op"] == "dense_ring"] == [128, 64]
    first = [r for r in timing if r["rows_per_chip"] == 128 and r["op"] == "sparse_ring"]
    assert [r["window"] for r in first] == [[6, 9, 16], [3, 9, 16], [1, 9, 16], [6, 4, 16], [3, 4, 16], [1, 4, 16]]
    assert first[0]["whole_grid"] is True and first[0]["kept_fraction"] == 1.0 and first[1]["whole_grid"] is False
    second = [r for r in timing if r["rows_per_chip"] == 64 and r["op"] == "sparse_ring"]
    assert [r["window"] for r in second] == [[6, 6, 8], [3, 6, 8], [1, 6, 8], [6, 3, 8], [3, 3, 8], [1, 3, 8]]
    assert all(r["calls"] == 2 and r["median_ms"] >= 0 and r["programs_compiled"] == 0 for r in timing)
    kept = [r["kept_fraction"] for r in first[:3]]
    assert kept == sorted(kept, reverse=True)
    # every uploaded mask and every output was handed back
    assert bench.masks == 3 + 1 + 2 + 12 and bench.freed > bench.masks


@pytest.mark.parametrize(
    ("fault", "expect"),
    [
        ("drops a kept block", "attended differ from the mask"),
        ("attends an extra block", "attended differ from the mask"),
        ("reads the mask of the next shard", "attended differ from the mask"),
        ("attends the pad rows", "PCC over the real rows"),
        ("is noisy", "PCC over the real rows"),
        ("differs between calls", "did not repeat"),
    ],
)
def test_device_correctness_case_catches_a_faulty_op(small_device_cases, fault, expect):
    failures = device_test.run_cases(HostBench(fault), ["correctness"], device_test.make_emitter())
    assert failures and any(expect in failure for failure in failures), failures
    rows = read_results(small_device_cases)
    assert rows[-1] == {**rows[-1], "case": "correctness", "done": True, "failures": len(failures)}


@pytest.mark.parametrize(
    ("fault", "expect"),
    [
        # against the dense ring op, then against torch; per reference the PCC bar, then the worst-row bar
        ("attends the pad rows", [("dense", "PCC"), ("dense", "worst row"), ("torch", "PCC"), ("torch", "worst row")]),
        # the PCC of a scaled output is 1.0: only the worst-row bar sees it
        ("doubles the output", [("dense", "worst row"), ("torch", "worst row")]),
        # a NaN passes every `<`: both bars want a finite number
        ("returns a nan", [("dense", "PCC"), ("dense", "worst row"), ("torch", "PCC"), ("torch", "worst row")]),
    ],
)
def test_device_whole_clip_case_catches_a_faulty_op(small_device_cases, fault, expect):
    failures = device_test.run_cases(HostBench(fault), ["whole_clip"], device_test.make_emitter())
    kinds = [
        ("dense" if "against the dense ring op" in failure else "torch", "PCC" if ": PCC " in failure else "worst row")
        for failure in failures
    ]
    assert kinds == expect, failures
    rows = read_results(small_device_cases)
    assert rows[-1] == {**rows[-1], "case": "whole_clip", "done": True, "failures": len(failures)}


def test_device_cases_stop_after_a_case_raises_unless_told_to_go_on(small_device_cases, monkeypatch, expect_error):
    class Broken(HostBench):
        def dense(self, q, k, v, length):
            raise RuntimeError("TT_FATAL stand-in")

    with expect_error(ValueError, None):
        monkeypatch.setenv("C2S_SPARSE_CASES", "correctness,nonsense")
        device_test.selected_cases()
    monkeypatch.setenv("C2S_SPARSE_CASES", "whole_clip,upload")
    # the default: the cases after the one that raised are skipped and named
    failures = device_test.run_cases(Broken(), device_test.selected_cases(), device_test.make_emitter())
    assert len(failures) == 2 and failures[0].startswith("whole_clip: raised") and "TT_FATAL stand-in" in failures[0]
    assert failures[1] == "not run after the failure of whole_clip: ['upload']"
    rows = read_results(small_device_cases)
    assert [(r["case"], r.get("failures")) for r in rows if r.get("done")] == [("whole_clip", 1)]
    assert rows[-1] == {**rows[-1], "case": "whole_clip", "stopped": True, "skipped_cases": ["upload"]}
    # told to go on: the next case still runs
    failures = device_test.run_cases(
        Broken(), device_test.selected_cases(), device_test.make_emitter(), stop_on_failure=False
    )
    assert len(failures) == 1 and failures[0].startswith("whole_clip: raised")
    rows = read_results(small_device_cases)
    assert [(r["case"], r.get("failures")) for r in rows if r.get("done")][-2:] == [("whole_clip", 1), ("upload", 0)]


def test_device_timing_defaults_without_knobs(monkeypatch):
    """Without knobs: the 15 s layouts of the three grids and 14 windows each."""
    for name in [name for name in os.environ if name.startswith("C2S_SPARSE_")]:
        monkeypatch.delenv(name)
    bench = SimpleNamespace(sp=8, heads=14, capacity=120320)
    layouts = device_test._timing_layouts(bench)
    assert [layout.rows_per_chip for layout in layouts] == [13664, 9536, 6176]
    assert [layout.logical_rows for layout in layouts] == [109101, 76145, 49181]
    assert all(layout.mask_shape == (1, 14, 256, 2048) for layout in layouts)
    windows = device_test.timing_windows(layouts[0])
    assert windows[:7] == [(wt, 24, 42) for wt in (107, 64, 48, 32, 24, 16, 8)]
    assert windows[7:] == [(wt, 12, 42) for wt in (107, 64, 48, 32, 24, 16, 8)]
    assert device_test.timing_windows(layouts[2])[7] == (107, 8, 28)
    small = device_test._small_layout(bench)
    assert (small.rows_per_chip, small.logical_rows, small.grid) == (1024, 8029, (10, 24, 33))
    assert small.mask_shape == (1, 14, 256, 2048)

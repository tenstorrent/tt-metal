# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Pin the VSA torch oracle to upstream FastVideo semantics (CPU-only).

``vsa_oracle`` computes fine attention by gathering each row's listed blocks;
upstream computes it as dense SDPA under an expanded boolean mask. The two are
independent computations of the same contract, so agreement here validates the
oracle the device tests trust.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ....models.transformers.minimax_h3.vsa_prepass import region_sparsities
from ....pipelines.minimax_h3.vsa_geometry import build_vsa_geometry, vsa_min_padded_len
from .vsa_oracle import (
    VSA_INDEX_SENTINEL,
    coarse_output,
    coarse_scores,
    fine_attention,
    select_index_rows,
    vsa_attention,
)
from .vsa_reference.loader import load_upstream

_TINY64 = (70, 5, 130, (9, 10, 13))
# One ragged reference region, then two around dense runs; _REF1_DENSE is _REF1 with its reference as a dense run.
_REF1 = (7, (5, 6, 7), 9, (9, 10, 13))
_REF2 = (40, 3, (5, 6, 7), 30, (6, 8, 9), 50, (9, 10, 13))
_REF1_DENSE = (7, 5 * 6 * 7, 9, (9, 10, 13))
_FIXTURES = {"tiny64": _TINY64, "ref1": _REF1, "ref2": _REF2}


@pytest.fixture(scope="module")
def upstream():
    base, h3 = load_upstream()
    # the vendored upstream test module carries the token-level mask oracle
    spec = importlib.util.spec_from_file_location(
        "vsa_reference_test_vsa_h3_metadata",
        Path(__file__).parent / "vsa_reference/upstream_test_vsa_h3_metadata.py",
    )
    upstream_test = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = upstream_test
    spec.loader.exec_module(upstream_test)
    return base, h3, upstream_test


def _geometry(segments, sp_factor=1, extra_rows_per_shard=0, tile_size=64):
    padded_len = vsa_min_padded_len(segments, sp_factor, tile_size) + sp_factor * extra_rows_per_shard
    return build_vsa_geometry(segments, sp_factor=sp_factor, padded_len=padded_len, tile_size=tile_size)


def _to_device_order(geometry, x):
    """Packed [S, H, D] -> [1, H, padded_len, D] in device row order, zeros at pad rows."""
    return geometry.pack_rows(x).permute(1, 0, 2).unsqueeze(0)


def _tiled_qkv(geometry, heads=2, dim=8, seed=0):
    torch.manual_seed(seed)
    q, k, v = (torch.randn(geometry.seq_len, heads, dim) for _ in range(3))
    return (q, k, v), tuple(_to_device_order(geometry, x) for x in (q, k, v))


_POLICIES = pytest.mark.parametrize(
    "sparsity, ref_keep_rate", [(0.0, 0.1), (0.9, 0.1), (0.9, 1.0), (0.75, 0.1), (0.0, 1.0)]
)
_TILE_SIZES = pytest.mark.parametrize("tile_size", [64, 128])


def _check_index_sets(h3, geometry, scores, sparsity, ref_keep_rate):
    indices, sets = select_index_rows(scores, geometry, sparsity, ref_keep_rate)
    mask = _upstream_mask(h3, scores, geometry, sparsity, ref_keep_rate)
    for h in range(scores.shape[1]):
        for row in range(geometry.n_tiles):
            expected = set(torch.nonzero(mask[0, h, row], as_tuple=False).reshape(-1).tolist())
            assert sets[h][row] == expected, (h, row)
    return indices


@_TILE_SIZES
@_POLICIES
@pytest.mark.parametrize("fixture", list(_FIXTURES), ids=list(_FIXTURES))
def test_index_sets_match_upstream_mask(upstream, fixture, sparsity, ref_keep_rate, tile_size):
    _, h3, _ = upstream
    geometry = _geometry(_FIXTURES[fixture], tile_size=tile_size)
    _, (tq, tk, _) = _tiled_qkv(geometry)

    scores = coarse_scores(tq, tk, geometry)
    indices = _check_index_sets(h3, geometry, scores, sparsity, ref_keep_rate)

    # sentinel tails are contiguous and the tensor is static-width uint32
    assert indices.dtype == torch.uint32
    flat = indices.to(torch.int64).reshape(-1, geometry.n_tiles)
    is_sentinel = flat == VSA_INDEX_SENTINEL
    first = is_sentinel.int().argmax(dim=-1)
    for row, start in enumerate(first.tolist()):
        if bool(is_sentinel[row].any()):
            assert bool(is_sentinel[row, start:].all()), row


@pytest.mark.parametrize("sparsity", [0.0, 0.9])
def test_dense_references_keep_the_single_region_mask(upstream, sparsity):
    """``ref_keep_rate=None``: the reference is a dense run, and the mask is upstream's one-region mask."""
    _, h3, _ = upstream
    geometry = _geometry(_REF1_DENSE)
    assert geometry.n_regions == 1
    _, (tq, tk, _) = _tiled_qkv(geometry)
    _check_index_sets(h3, geometry, coarse_scores(tq, tk, geometry), sparsity, None)


def test_regions_need_a_keep_rate(expect_error):
    geometry = _geometry(_REF1)
    with expect_error(ValueError, "ref_keep_rate"):
        select_index_rows(torch.zeros(1, 1, geometry.n_tiles, geometry.n_tiles), geometry, 0.9, None)


@_TILE_SIZES
@_POLICIES
@pytest.mark.parametrize("fixture", ["tiny64", "ref2"])
def test_fine_attention_matches_upstream_reference(upstream, fixture, sparsity, ref_keep_rate, tile_size):
    _, h3, upstream_test = upstream
    geometry = _geometry(_FIXTURES[fixture], tile_size=tile_size)
    _, (tq, tk, tv) = _tiled_qkv(geometry, seed=1)

    scores = coarse_scores(tq, tk, geometry)
    indices, _ = select_index_rows(scores, geometry, sparsity, ref_keep_rate, with_sets=False)
    ours = fine_attention(tq, tk, tv, indices, geometry)

    mask = _upstream_mask(h3, scores, geometry, sparsity, ref_keep_rate)
    meta = _upstream_meta(geometry)
    theirs_bshd = upstream_test.reference_sparse_attention(
        tq.permute(0, 2, 1, 3), tk.permute(0, 2, 1, 3), tv.permute(0, 2, 1, 3), mask, meta
    )
    theirs = theirs_bshd.permute(0, 2, 1, 3)

    valid = geometry.gather_index >= 0
    assert torch.allclose(ours[:, :, valid], theirs[:, :, valid], atol=1e-5), (ours - theirs)[:, :, valid].abs().max()


def _upstream_mask(h3, scores, geometry, sparsity, ref_keep_rate=None):
    spans = geometry.region_spans
    references = (1.0 - ref_keep_rate,) * (len(spans) - 1) if len(spans) > 1 else ()
    sparsities = (*references, sparsity)
    assert region_sparsities(len(spans), sparsity, ref_keep_rate) == (
        sparsities if sparsity > 0 else (0.0,) * len(spans)
    )
    return h3._build_block_mask(scores, geometry.n_prefix_tiles, sparsity, True, spans, sparsities)


def _upstream_meta(geometry):
    """Duck-typed stand-in for upstream metadata: the reference reads two fields."""

    class _Meta:
        variable_block_sizes = geometry.tile_counts
        tile_elems = geometry.tile_size

    return _Meta()


@_TILE_SIZES
@pytest.mark.parametrize("fixture", ["tiny64", "ref2"])
def test_sparsity_zero_unpacks_to_dense_sdpa(fixture, tile_size):
    geometry = _geometry(_FIXTURES[fixture], tile_size=tile_size)
    (q, k, v), (tq, tk, tv) = _tiled_qkv(geometry, seed=2)

    out_tiled = vsa_attention(tq, tk, tv, geometry, sparsity=0.0, ref_keep_rate=0.1)
    out = geometry.unpack_rows(out_tiled.squeeze(0).permute(1, 0, 2))

    dense = (
        F.scaled_dot_product_attention(
            q.permute(1, 0, 2).unsqueeze(0), k.permute(1, 0, 2).unsqueeze(0), v.permute(1, 0, 2).unsqueeze(0)
        )
        .squeeze(0)
        .permute(1, 0, 2)
    )
    assert torch.allclose(out, dense, atol=1e-5), (out - dense).abs().max()


@_TILE_SIZES
def test_gate_branch_matches_upstream(upstream, tile_size):
    _, h3, _ = upstream
    geometry = _geometry(_REF2, tile_size=tile_size)
    _, (tq, tk, tv) = _tiled_qkv(geometry, seed=3)
    torch.manual_seed(4)
    gate = torch.randn_like(tq)

    scores = coarse_scores(tq, tk, geometry)
    ours = gate * coarse_output(scores, tv, geometry, tq.dtype)

    # upstream gate branch (video_sparse_attn_h3.forward L750-765) on BSHD
    v_pooled = h3._pool_tiles(tv.permute(0, 2, 1, 3), geometry.tile_counts, tile_size)
    out_c = torch.matmul(torch.softmax(scores, dim=-1), v_pooled)
    theirs = gate.permute(0, 2, 1, 3).reshape(
        1, geometry.n_tiles, tile_size, *gate.shape[1:2], gate.shape[-1]
    ) * out_c.permute(0, 2, 1, 3).unsqueeze(2)
    theirs = theirs.reshape(1, geometry.padded_len, gate.shape[1], gate.shape[-1]).permute(0, 2, 1, 3)

    assert torch.allclose(ours, theirs, atol=1e-5), (ours - theirs).abs().max()


@_TILE_SIZES
@pytest.mark.parametrize("fixture", ["tiny64", "ref2"])
def test_rung_padding_same_output_after_unpack(fixture, tile_size):
    """Pad slots change nothing: SP 8 in a rung with stragglers and spare slots unpacks to the exact layout's output."""
    exact = _geometry(_FIXTURES[fixture], tile_size=tile_size)
    padded = _geometry(_FIXTURES[fixture], sp_factor=8, extra_rows_per_shard=96, tile_size=tile_size)
    assert padded.rows_per_shard % 64 == 32
    assert padded.n_tiles > padded.n_real_tiles

    torch.manual_seed(5)
    q, k, v, g = (torch.randn(exact.seq_len, 2, 8) for _ in range(4))
    outs = []
    for geometry in (exact, padded):
        tq, tk, tv, tg = (_to_device_order(geometry, x) for x in (q, k, v, g))
        out = vsa_attention(tq, tk, tv, geometry, sparsity=0.75, gate=tg, ref_keep_rate=0.1)
        outs.append(geometry.unpack_rows(out.squeeze(0).permute(1, 0, 2)))
    assert torch.allclose(outs[0], outs[1], atol=1e-5), (outs[0] - outs[1]).abs().max()

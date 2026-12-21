# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The steering claims at reduced size (CPU only, no ttnn).

    python -m pytest -q --noconftest -c /dev/null --rootdir <this dir> test_indexer_steer_poc.py

Reduced size: a 2x2 stage with 256-token chunks (64-row stripes, as the real stages' 160), a 2048 prefix and top-256,
so a hot chip holds 512 prefix keys, twice the top-k (the real stages: 6400 / 12800 against 2048).
"""

import pytest
import torch

from models.demos.deepseek_v3_d_p.scripts.indexer_inject_poc.layout import StageLayout

from .steer import MESHES, MODELS, IndexerLayer, Steer, bfp8, hot_signs, run_case

SMALL = StageLayout(sp=2, tp=2, chunk=256)
PREFIX, TOPK = 2048, 256


@pytest.fixture(scope="module", params=list(MODELS))
def layer(request):
    torch.set_num_threads(8)
    return IndexerLayer(request.param, PREFIX + SMALL.chunk, device_precision=True)


def test_stage_layouts_hold_enough_hot_keys():
    """Both stages stripe 160 rows per chip per chunk; a 200K prefix gives one chip >= 3x the top-k."""
    for name, lay in MESHES.items():
        assert lay.stripe_rows == 160, name
        assert (200 * 1024 // lay.chunk) * lay.stripe_rows >= 3 * 2048, name
    assert MESHES["4x4"].owner_chip(2560 + 15 * 160) == 15 and MESHES["8x4"].owner_chip(5120 + 31 * 160) == 31


def test_marker_survives_layer_norm_rope_and_bf8(layer):
    """Keys of hot rows point along +u, cold along -u, after wk (bf8), k_norm, RoPE and the bf8 cache."""
    st = Steer(layer)
    signs = torch.tensor([1.0, -1.0] * 64)
    k = layer.keys(st.rows(signs, 1), 1000)
    cos = (k.double() @ st.u) / k.double().norm(dim=1)
    assert bool((cos * signs.double() > 0.8).all()), cos


def test_gates_and_query_lean_positive(layer):
    st = Steer(layer)
    q, w = layer.queries(st.rows(torch.ones(256), 2), 1024)
    assert bool((w > 0).all())
    assert bool((q.double() @ st.u > 0).all())


@pytest.mark.parametrize("pattern", ["hot-0", "hot-3"])
def test_hot_chip_containment(layer, pattern):
    r = run_case(layer, SMALL, pattern, prefix=PREFIX, steer=Steer(layer), topk=TOPK)
    assert r["causal"] and r["sentinel"] == 0
    assert r["containment_pct"] == 100.0


@pytest.mark.parametrize("pattern", ["nat-normal", "nat-rmsnorm", "avg-steered"])
def test_avg_spreads_evenly(layer, pattern):
    r = run_case(layer, SMALL, pattern, prefix=PREFIX, steer=Steer(layer), topk=TOPK)
    assert r["max_over_min"] < 1.4, r


def test_weights_only_kbias_cannot_pick_a_chip(layer):
    """A k_norm bias is one vector added to every key: with random rows the picks stay spread over the chips."""
    r = run_case(layer, SMALL, "wonly-kbias-0", prefix=PREFIX, steer=Steer(layer), topk=TOPK)
    assert r["containment_pct"] < 35.0, r


def test_bfp8_round_trip_is_close():
    x = torch.randn(64, 128)
    for h in (False, True):
        y = bfp8(x, h)
        assert float((y - x).norm() / x.norm()) < 0.02


@pytest.mark.parametrize("model", list(MODELS))
def test_matches_reference_indexer(model):
    """The blockwise scorer here picks what IndexerCPU.forward picks (bf16 path, no device rounding)."""
    torch.set_num_threads(8)
    end = 1024 + SMALL.chunk
    lay = IndexerLayer(model, end, device_precision=False)
    st = Steer(lay)
    pos = torch.arange(end)
    x = st.rows(hot_signs(SMALL, pos, [1]), 5)
    # Reference: one causal forward over every row, top-64 (index_topk lowered so the selection is not trivial).
    idx, mla = lay.idx, lay.mla
    idx.index_topk = 64
    xb = x.bfloat16().unsqueeze(0)
    qr, *_ = mla.latent_projections(xb, lay.freqs[:end])
    mask = torch.full((end, end), float("-inf")).triu_(1)
    ref_top, _ = idx(xb, qr, 0, lay.freqs[:end], mask)
    ref_top = ref_top[0, 1024:]
    # Here.
    keys = lay.keys(x, 0)
    q, w = lay.queries(x[1024:], 1024)
    top = lay.topk_rows(q, w, keys, pos[1024:], k=64)
    overlap = torch.tensor(
        [len(set(a.tolist()) & set(b.tolist())) / 64 for a, b in zip(top, ref_top)], dtype=torch.float64
    )
    assert float(overlap.mean()) > 0.97, float(overlap.mean())
    owner = (ref_top % SMALL.chunk) // SMALL.stripe_rows
    assert bool((owner == 1).all()), "the reference indexer itself keeps every pick on the hot chip"

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-EXPERTS tests.  Host tests always run; the device test needs a claimed chip: run it as
``QWEN4_B2_DEVICE=1 chips.sh run b2-experts -- env PYTHONPATH=<worktree> python -m pytest <this file> -k device --noconftest``."""

import os

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.synthetic import tiny_config
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es

SMALL = es.Geo.from_config(
    tiny_config(), ep=2, chip=1
)  # chip 1 of EP2xTP2 on the tiny config: experts 0..7, inter half 32..63


def test_geometry_from_config():
    e4, h = es.ep4(), es.ep2tp2()
    assert (e4.hidden, e4.top_k, e4.global_experts, e4.full_inter) == (2048, 8, 256, 512)
    assert (e4.local_experts, e4.local_lo, e4.inter, e4.inter_lo) == (64, 64, 512, 0)
    assert (h.local_experts, h.local_lo, h.inter, h.inter_lo) == (128, 0, 256, 0)
    assert es.ep2tp2(chip=3).inter_range == (256, 512) and es.ep2tp2(chip=3).expert_range == (128, 256)
    assert e4.expert_bytes_bfp4 == 1769472  # 1.77 MB per expert
    assert abs(e4.expected_active - 40.8) < 0.1 and e4.expected_rows == 64 and h.expected_rows == 128


def test_route_active_exact_counts():
    g = torch.Generator().manual_seed(0)
    for geo, counts in ((es.ep4(), (8, 20, 41, 64)), (es.ep2tp2(), (20, 82, 128))):
        for a in counts:
            idx, sc = es.route_active(g, geo, a)
            assert idx.shape == (geo.tokens, geo.top_k) and sc.shape == idx.shape
            assert es.active_local(idx, geo) == a
            assert es.routed_rows(idx, geo) == max(geo.expected_rows, a)
            assert all(len(set(r.tolist())) == geo.top_k for r in idx)  # distinct experts per token
            assert int(idx.max()) < geo.global_experts


def test_route_edge_and_random():
    g, geo = torch.Generator().manual_seed(1), es.ep4()
    idx, _ = es.route_all_on(geo, g)
    assert es.active_local(idx, geo) == 8 and es.routed_rows(idx, geo) == 32 * 8
    idx, sc = es.route_random(g, geo)
    assert abs(float(sc.float().sum(-1).mean()) - 1.0) < 1e-2
    assert 30 <= es.active_local(torch.cat([es.route_random(g, geo)[0] for _ in range(8)]), geo) <= 64


def test_oracle_partial_vs_naive_loop():
    """The oracle restricted to a TP half of this chip's experts equals a token-by-token loop over the same slice."""
    g, geo = torch.Generator().manual_seed(2), SMALL
    w0, w1, w2 = es.make_weights(geo)
    idx, sc = es.route_random(g, geo)
    x = torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16)
    a, b = geo.inter_range
    want = torch.zeros(geo.tokens, geo.hidden)
    for t in range(geo.tokens):
        for k in range(geo.top_k):
            e = int(idx[t, k]) - geo.local_lo
            if 0 <= e < geo.local_experts:
                xt = x[t].float()
                h = F.silu(xt @ w0[0, e, :, a:b].float()) * (xt @ w1[0, e, :, a:b].float())
                want[t] += float(sc[t, k]) * (h @ w2[0, e, a:b].float())
    assert es.routed_rows(idx, geo) > 0
    assert torch.allclose(es.reference_partial(x, idx, sc, w0, w1, w2, geo), want, atol=1e-4, rtol=1e-4)


def test_bfp4_roundtrip_host():
    w0, _, _ = es.make_weights(SMALL)
    assert es.pcc(es.quantize_like_device(w0, ttnn.bfloat4_b), w0) > 0.98


@pytest.mark.skipif(not os.environ.get("QWEN4_B2_DEVICE"), reason="needs a claimed chip (chips.sh run)")
@pytest.mark.parametrize("which", ["ep4", "ep2tp2"])
@pytest.mark.parametrize("cfg", ["p0", "p1"])
def test_device_pcc(which, cfg):
    """Kernel PCC vs the oracle on the weights as the device holds them (>= 0.999); vs the original bf16 weights BFP4
    adds its own format noise (random gaussian weights: ~0.98), checked at >= 0.975."""
    geo = es.ep4() if which == "ep4" else es.ep2tp2()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    try:
        # p0 = as main's block; p1 = lean tail (2-D tilize), pinned L1 routing, sharded L1 combine buffer, 8 output height shards
        kw = dict(tail="lean", route="pinned", sharded_out=True, ohsd=8) if cfg == "p1" else {}
        se = es.StockExperts(mesh, geo, **kw)
        for r in es.run_pcc(se, es.routing_cases(geo), repeats=2):
            print(r)
            assert r["finite"] and r["pcc_dev_weights"] >= 0.999 and r["pcc_orig"] >= 0.975, r
    finally:
        ttnn.close_mesh_device(mesh)

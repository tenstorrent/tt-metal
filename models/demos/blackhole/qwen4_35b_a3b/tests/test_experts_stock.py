# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-EXPERTS tests.  Host tests always run; the device test needs a claimed chip: run it as
``chips.sh run b2-experts -- python -m pytest <this file> -k device``  (QWEN4_B2_DEVICE=1 is set by that wrapper line)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es

SMALL = es.Geo(inter=64, local_experts=8, local_lo=8, global_experts=32, hidden=128, tokens=32, top_k=8)


def test_route_active_exact_counts():
    g = torch.Generator().manual_seed(0)
    for geo, counts in ((es.EP4, (8, 20, 41, 64)), (es.EP2TP2, (20, 82, 128))):
        for a in counts:
            idx, sc = es.route_active(g, geo, a)
            assert idx.shape == (geo.tokens, geo.top_k) and sc.shape == idx.shape
            assert es.active_local(idx, geo) == a
            assert es.routed_rows(idx, geo) == max(geo.expected_rows, a)
            assert all(len(set(r.tolist())) == geo.top_k for r in idx)  # distinct experts per token
            assert int(idx.max()) < geo.global_experts


def test_route_edge_and_random():
    g = torch.Generator().manual_seed(1)
    idx, _ = es.route_all_on(es.EP4, g)
    assert es.active_local(idx, es.EP4) == 8 and es.routed_rows(idx, es.EP4) == 32 * 8
    idx, sc = es.route_random(g, es.EP4)
    assert abs(float(sc.float().sum(-1).mean()) - 1.0) < 1e-2
    assert 30 <= es.active_local(torch.cat([es.route_random(g, es.EP4)[0] for _ in range(8)]), es.EP4) <= 64


def test_expected_numbers():
    assert es.EP4.expert_bytes_bfp4 == 1769472  # 1.77 MB per expert
    assert abs(es.EP4.expected_active - 40.8) < 0.1 and es.EP4.expected_rows == 64
    assert es.EP2TP2.expected_rows == 128


def test_reference_vs_naive_loop():
    g = torch.Generator().manual_seed(2)
    w0, w1, w2 = es.make_weights(SMALL)
    idx, sc = es.route_random(g, SMALL)
    x = torch.randn(SMALL.tokens, SMALL.hidden, generator=g).to(torch.bfloat16)
    want = torch.zeros(SMALL.tokens, SMALL.hidden)
    for t in range(SMALL.tokens):
        for k in range(SMALL.top_k):
            e = int(idx[t, k]) - SMALL.local_lo
            if 0 <= e < SMALL.local_experts:
                xt = x[t].float()
                want[t] += float(sc[t, k]) * (
                    (torch.nn.functional.silu(xt @ w0[0, e].float()) * (xt @ w1[0, e].float())) @ w2[0, e].float()
                )
    assert es.routed_rows(idx, SMALL) > 0
    assert torch.allclose(es.reference_partial(x, idx, sc, w0, w1, w2, SMALL), want, atol=1e-4, rtol=1e-4)


def test_bfp4_roundtrip_host():
    w0, _, _ = es.make_weights(SMALL)
    assert es.pcc(es.quantize_like_device(w0, ttnn.bfloat4_b), w0) > 0.98


@pytest.mark.skipif(not os.environ.get("QWEN4_B2_DEVICE"), reason="needs a claimed chip (chips.sh run)")
@pytest.mark.parametrize("geo", [es.EP4, es.EP2TP2], ids=["ep4", "ep2tp2"])
def test_device_pcc(geo):
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    try:
        se = es.StockExperts(mesh, geo)
        rows = es.run_pcc(se, es.routing_cases(geo), repeats=2)
        for r in rows:
            print(r)
            assert r["finite"] and r["pcc_dev_weights"] >= 0.99 and r["pcc_orig"] >= 0.99, r
    finally:
        ttnn.close_mesh_device(mesh)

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


def test_reduce_scores_mask_and_trim():
    geo = es.ep4()
    idx = torch.tensor([[geo.local_lo, geo.local_lo + 63, geo.local_lo - 1, geo.local_lo + 64, 0, 255, 70, 100]])
    sc = torch.full((1, 8), 0.125, dtype=torch.bfloat16)
    keep = torch.tensor([[1, 1, 0, 0, 0, 0, 1, 1]], dtype=torch.bool)
    got = es.reduce_scores(idx, sc, geo, trim=1.0, mask=True)
    assert got.dtype == torch.bfloat16 and torch.equal(got.float() != 0, keep)
    assert torch.equal(es.reduce_scores(idx, sc, geo), sc)  # defaults: untouched
    assert torch.allclose(es.reduce_scores(idx, sc, geo, trim=1.0091).float(), sc.float() * 1.0091, rtol=4e-3)


def _lofi_block(geo, q, x, idx, sc, lofi):
    """Plain-torch model of the moe_compute math on this chip: LoFi truncates the bf16 activation fed to a matmul to 7-1
    mantissa bits (toward zero; bfp4 weights are exact), bf16 round trips between the matmuls, fp32 accumulation."""

    def trunc(t):  # clear the lowest bf16 mantissa bit
        return (t.to(torch.bfloat16).view(torch.int16) & ~1).view(torch.bfloat16).float()

    out = torch.zeros(geo.tokens, geo.hidden)
    xb = x.to(torch.bfloat16).float()
    for e in range(geo.local_experts):
        hit = idx == geo.local_lo + e
        if not hit.any():
            continue
        s = (sc.float() * hit).sum(1)
        xi = trunc(xb) if lofi else xb
        act = (F.silu(xi @ q[0][e]) * (xi @ q[1][e])).to(torch.bfloat16).float()
        o = (trunc(act) if lofi else act) @ q[2][e]
        out += s[:, None] * o.to(torch.bfloat16).float()
    return out


def test_lofi_gain_model():
    """The LoFi gain bias of the stock block (0.991 measured on chip) is the srcB mantissa-LSB truncation, applied to the three
    activations (x for gate, x for up, act for down), -0.27 % each; HiFi4 (all mantissa bits) has none, so a constant score trim
    of 1/0.991 recovers 1.000 at LoFi cost.  Pure host model, no device."""
    geo = SMALL
    w = es.make_weights(geo, seed=0)
    q = [
        es.quantize_like_device(t[0] if t.dim() == 4 else t, ttnn.bfloat4_b).float() for t in es.slice_weights(geo, *w)
    ]
    g = torch.Generator().manual_seed(11)
    gains = {True: [], False: []}
    for _ in range(
        12
    ):  # tiny dims: a few % of per-draw noise, the mean is what the full EP4 block shows (0.9910 +- 0.0002)
        idx, sc = es.route_random(g, geo)
        x = torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16)
        ref = _lofi_block(geo, q, x, idx, sc, lofi=None)  # exact fp32 ... but bf16 round trips: same in both
        for lofi in (True, False):
            got = _lofi_block(geo, q, x, idx, sc, lofi)
            gains[lofi].append(float((got * ref).sum() / (ref * ref).sum()))
    mean = lambda v: sum(v) / len(v)
    assert 0.990 < mean(gains[True]) < 0.992 and all(0.985 < v < 0.996 for v in gains[True]), gains[True]
    assert 0.9995 < mean(gains[False]) < 1.0005 and all(0.998 < v < 1.002 for v in gains[False]), gains[False]
    assert 0.9995 < mean(gains[True]) * 1.0091 < 1.0015  # the trim


def test_tail_score_tiles_host_mirror():
    """The tail reader's score build (mask by idx range, TRIM on the bf16 bits, column 0 of the tile) vs plain torch."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et

    geo = es.ep4()
    g = torch.Generator().manual_seed(4)
    idx, sc = es.route_random(g, geo)
    sc = sc.to(torch.bfloat16)
    keep = (idx >= geo.local_lo) & (idx < geo.local_lo + geo.local_experts)
    t0 = et.emulate_score_tiles(idx, sc, geo.local_lo, geo.local_experts, 0, True)
    assert t0.shape == (9, 32, 32) and torch.equal(t0[:8, :, 0], (sc * keep).t()) and bool((t0[8, :, 0] == 1).all())
    assert bool((t0[:, :, 1:] == 0).all())
    assert et.trim_constant(1.0) == 0 and et.trim_constant(1.0091) == 9542
    # TRIM: within one bf16 ULP of x * 1.0091 and unbiased over the score distribution
    big = torch.softmax(torch.randn(4096, 8, generator=g), -1).to(torch.bfloat16)
    bidx = torch.full((4096, 8), geo.local_lo, dtype=torch.int64)  # all owned
    got = torch.cat(
        [
            et.emulate_score_tiles(bidx[i : i + 32], big[i : i + 32], geo.local_lo, 64, 9542, False)[:8, :, 0].t()
            for i in range(0, 4096, 32)
        ]
    )
    ratio = got.float() / big.float()
    assert 1.0091 - 0.0004 < float(ratio.mean()) < 1.0091 + 0.0004, float(ratio.mean())
    assert float((got.float() - big.float() * 1.0091).abs().div(big.float()).max()) < 0.0095  # <= 1 ULP of 7 bits
    # face layout: (row j, col 0) of a face-ordered 32x32 tile sits at j*16 (rows 0..15) / 512 + (j-16)*16 (rows 16..31)
    for j in range(32):
        face = (j // 16) * 2
        assert face * 256 + (j % 16) * 16 == (j * 16 if j < 16 else 512 + (j - 16) * 16)
    # the whole tail against torch: out = sum_k w_k * stack_k + shared
    stack = torch.randn(8, 32, 64).to(torch.bfloat16).float()
    shared = torch.randn(32, 64).to(torch.bfloat16).float()
    want = (sc * keep).float().t()[:, :, None] * stack
    out = want.sum(0) + shared
    mine = (t0[:8, :, :1].float() * stack).sum(0) + t0[8, :, :1].float() * shared
    assert torch.allclose(out, mine)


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


@pytest.mark.skipif(not os.environ.get("QWEN4_B2_DEVICE"), reason="needs a claimed chip (chips.sh run)")
def test_device_fused_tail():
    """P3 R1 on one chip: LoFi experts + ``RoutedTail`` (mask by idx, trim 1/0.991, + shared) vs the oracle, 6 routings, eager and
    one trace replayed over them with junk in the combine buffer (no fill)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et

    geo = es.ep4()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
    try:
        se = es.StockExperts(
            mesh,
            geo,
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=True,
            tail="lean",
            route="pinned",
            sharded_out=True,
            ohsd=8,
            fill=False,
            mask_scores=True,
        )
        se.mask_scores = False  # raw router outputs: the tail masks and trims itself
        tail = et.RoutedTail(mesh, geo, trim=1.0091, with_shared=True)
        sh_host = (torch.randn(1, 1, geo.tokens, geo.hidden, generator=torch.Generator().manual_seed(9)) * 0.05).to(
            torch.bfloat16
        )
        sh = ttnn.from_torch(
            sh_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        q = [es.quantize_like_device(w, se.wdtype) for w in (se.w0, se.w1, se.w2)]
        se.enable_poison(100.0)
        g = torch.Generator().manual_seed(3)
        for name, idx, sc in es.routing_cases(geo)[:6]:
            x = torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16)
            se.set_inputs(x, idx, sc)
            se.poison()
            out = se.block_fused(tail, sh)
            got = ttnn.to_torch(out).float().reshape(geo.tokens, geo.hidden) - sh_host.float().reshape(
                geo.tokens, geo.hidden
            )
            ref = es.reference_partial(x, idx, sc, *q, geo)
            assert es.pcc(got, ref) > 0.999, name
            assert 0.997 < float((got * ref).sum() / (ref * ref).sum()) < 1.003, name
            assert bool(torch.isfinite(got).all())
    finally:
        ttnn.close_mesh_device(mesh)

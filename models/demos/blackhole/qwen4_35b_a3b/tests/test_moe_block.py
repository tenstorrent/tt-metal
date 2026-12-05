# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-MOEBLOCK tests.  Host tests always run; the device test needs a claimed chip: run it as
``QWEN4_B2_DEVICE=1 chips.sh run b2-moeblock -- env PYTHONPATH=<worktree> python -m pytest <this file> -k device --noconftest``."""

import os

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.reference import router_topk
from models.demos.blackhole.qwen4_35b_a3b.synthetic import tiny_config
from models.demos.blackhole.qwen4_35b_a3b.tt.moe import Moe, MoeRouting, MoeWeights
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb


def test_softmax_of_top8_logits_is_the_oracle_router():
    """The device router never runs the 256-wide softmax: softmax over the 8 selected logits == softmax, top-k, renormalise."""
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(32, 256, generator=g) * 3
    want, idx = router_topk(logits, 8, True)
    top, top_i = torch.topk(logits, 8, dim=-1)
    assert torch.equal(top_i, idx)
    assert torch.allclose(torch.softmax(top, dim=-1), want.float(), atol=2e-3)  # bf16 rounding of the oracle's scores


def test_match_top8_classifies_ties():
    logits = torch.zeros(2, 16)
    logits[0, :8] = 5.0
    logits[0, 8] = 5.0  # token 0: 8th == 9th largest -> a tie at the boundary
    logits[1, :8] = torch.arange(8.0, 0.0, -1) + 3
    ref_idx = torch.topk(logits, 8, dim=-1).indices
    dev = ref_idx.clone()
    dev[0, 7] = 8  # token 0 picks the other tied expert; token 1 identical
    exact, tie, real = mb.match_top8(dev, logits, ref_idx)
    assert (exact, tie, real) == (1, 1, 0)
    dev[1, 0] = 15  # a real mismatch
    assert mb.match_top8(dev, logits, ref_idx) == (0, 1, 1)


def test_oracle_partials_sum_to_the_full_layer():
    """Summing the 4 chips' ``oracle_partial`` (EP4 experts + TP4 shared slice, each with ONLY its resident experts)
    reproduces the full-layer oracle (the block's single all-reduce)."""
    cfg = tiny_config()
    w = mb.BlockWeights.random(cfg, seed=1)
    g = torch.Generator().manual_seed(2)
    e, h, i = cfg.num_experts, cfg.hidden_size, cfg.expert_intermediate_size
    w0 = (torch.randn(1, e, h, i, generator=g) * h**-0.5).bfloat16()
    w1 = (torch.randn(1, e, h, i, generator=g) * h**-0.5).bfloat16()
    w2 = (torch.randn(1, e, i, h, generator=g) * i**-0.5).bfloat16()
    x = torch.randn(32, h, generator=g).bfloat16()
    total = 0
    for chip in range(4):
        geo = es.Geo.from_config(cfg, ep=4, chip=chip)
        lo, hi = geo.expert_range
        part, _ = mb.oracle_partial(x, w, geo, chip, w0[:, lo:hi], w1[:, lo:hi], w2[:, lo:hi])
        total = total + part

    class Full:  # the whole layer in the oracle's HF layout
        def tensor(self, name):
            return mb._Source(w, geo, w0[:, :1], w1[:, :1], w2[:, :1]).tensor(name)

        def tensor_slice(self, name, sel):
            k = sel[0].start
            if name.endswith("gate_up_proj"):
                return torch.cat([w0[0, k].T, w1[0, k].T], dim=0).float()[None]
            return w2[0, k].T.float()[None]

    full, _ = Moe(MoeWeights(Full(), cfg, "oracle"))(x.float())
    assert torch.allclose(total, full, atol=1e-4, rtol=1e-4)


def test_block_weights_slices_the_shared_expert_per_chip():
    cfg = tiny_config()
    w = mb.BlockWeights.random(cfg, seed=3)
    share = cfg.shared_expert_intermediate_size // 4
    x = torch.randn(4, cfg.hidden_size)
    full = F.linear(F.silu(F.linear(x, w.sh_gate.float())) * F.linear(x, w.sh_up.float()), w.sh_down.float())
    parts = sum(
        F.linear(
            F.silu(F.linear(x, w.sh_gate[c * share : (c + 1) * share].float()))
            * F.linear(x, w.sh_up[c * share : (c + 1) * share].float()),
            w.sh_down[:, c * share : (c + 1) * share].float(),
        )
        for c in range(4)
    )
    assert torch.allclose(parts, full, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not os.environ.get("QWEN4_B2_DEVICE"), reason="needs a claimed chip (chips.sh run)")
def test_device_block_pcc():
    """Router + shared + combine + stock experts on one chip: PCC >= 0.999 vs the oracle on the weights as the device holds
    them (bfp4 experts, bf8 shared) and the DEVICE routing (>= 5 calls, varying inputs incl. a skewed one), output gain
    within 1 % (PCC does not see a systematic scale error), top-8 ids >= 90 % exact per call (>= 95 % over 3000 tokens,
    bench ``router_stat``)."""
    geo = es.ep4(chip=1)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
    try:
        se = es.StockExperts(
            mesh,
            geo,
            tail="lean",
            route="pinned",
            sharded_out=True,
            ohsd=8,
            fp32_dest_acc_en=True,
            math_fidelity=ttnn.MathFidelity.HiFi4,
        )
        w = mb.BlockWeights.random(geo.cfg, seed=3)
        blk = mb.MoeBlock(mesh, se, w, chip=1)
        wq = w.device_view()
        q = [es.quantize_like_device(t, ttnn.bfloat4_b) for t in (se.w0, se.w1, se.w2)]
        g = torch.Generator().manual_seed(21)
        rows = w.router.float()
        unit = rows / (rows.norm(dim=1, keepdim=True) ** 2)
        hot = unit[[geo.local_lo + 3, geo.local_lo + 17, geo.local_lo + 40]].sum(0)
        for kind in ("random", "random", "random", "hot3", "random", "random"):
            x = torch.randn(32, 2048, generator=g)
            x = (x + 4.0 * hot if kind == "hot3" else x).bfloat16()
            xt = ttnn.from_torch(
                x.reshape(1, 1, 32, 2048),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            out = blk.block(xt, keep_routing=True)
            got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(32, 2048)
            idx_d, sc_d = blk.last_routing
            ref, _ = mb.oracle_partial(x, wq, geo, 1, *q, routing=MoeRouting(None, sc_d, idx_d))
            assert es.pcc(got, ref) >= 0.999, kind
            assert abs(float((got * ref).sum() / (ref * ref).sum()) - 1.0) < 0.01, kind
            lg, _, i32 = mb.oracle_routing(x, w.router, geo.top_k, False)
            assert mb.match_top8(idx_d, lg, i32)[0] >= 29, kind
    finally:
        ttnn.close_mesh_device(mesh)

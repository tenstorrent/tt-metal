# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the M4 MoE router contract in the golden (M3 test_router_precision / fused_gate analogue). No device.

sigmoid(n @ W_router) scores; selection = top-k of (scores + e_score_correction_bias); weights = the selected
*unbiased* scores renormalized, x routed_scaling_factor. The device runs M3's TopKRouter (fp32 gate on the host,
fp32 bias), so this pins what that router must match, and how often a bf16 gate GEMM would flip a selection.
TODO(release-day): real routers have a biased, narrow bias distribution (M3: ~10-37, spread ~0.05); re-measure the
bf16 flip rate on the checkpoint's router before relaxing the fp32 gate.
"""

from __future__ import annotations

import pytest
import torch

from models.demos.minimax_m4.reference import golden
from models.demos.minimax_m4.reference.weights_source import load_weights


@pytest.fixture(scope="module")
def routed(m4_small_cfg):
    cfg = m4_small_cfg
    w = load_weights(cfg, banked=False)
    h = torch.randn(256, cfg.hidden, generator=torch.Generator().manual_seed(11)).bfloat16()
    out, ids, wts = golden.ffn(cfg, w, 4, h)
    return cfg, w, h, ids, wts


def test_selection_is_biased_topk(routed):
    cfg, w, h, ids, _ = routed
    n = golden.rms(h, cfg.eps) * w.ffn_gamma(4)
    router, bias = w.router(4)
    probs = torch.sigmoid(n @ router.float())
    want = (probs + bias.float()).topk(cfg.topk_experts, dim=-1).indices
    assert torch.equal(ids, want)
    assert ids.shape == (h.shape[0], cfg.topk_experts)
    assert all(len(set(r.tolist())) == cfg.topk_experts for r in ids), "duplicate experts in a row"


def test_weights_renormalized_unbiased(routed):
    cfg, w, h, ids, wts = routed
    assert torch.allclose(wts.sum(-1), torch.full((h.shape[0],), cfg.routed_scale), rtol=1e-5)
    assert (wts > 0).all()


def test_bias_moves_selection_not_weights(routed):
    """A large bias on one expert forces it into every row; its weight still comes from its unbiased score."""
    cfg, w, h, _, _ = routed

    class Biased:
        def __init__(self, base):
            self.base = base

        def __getattr__(self, k):
            return getattr(self.base, k)

        def router(self, layer):
            r, b = self.base.router(layer)
            b = b.clone()
            b[17] = 100.0
            return r, b

    _, ids, wts = golden.ffn(cfg, Biased(w), 4, h)
    assert (ids == 17).any(-1).all()
    assert torch.allclose(wts.sum(-1), torch.full((h.shape[0],), cfg.routed_scale), rtol=1e-5)


def test_bf16_gate_flip_rate_reported(routed):
    """Selection agreement of a bf16 gate GEMM vs fp32 (informational on synthetic weights; gate stays fp32)."""
    cfg, w, h, ids, _ = routed
    n = golden.rms(h, cfg.eps) * w.ffn_gamma(4)
    router, bias = w.router(4)
    p16 = torch.sigmoid((n.bfloat16() @ router.bfloat16()).float())
    ids16 = (p16 + bias.float()).topk(cfg.topk_experts, dim=-1).indices
    same = sum(set(a.tolist()) == set(b.tolist()) for a, b in zip(ids, ids16)) / ids.shape[0]
    print(f"bf16 gate: same expert set on {same:.3f} of rows (synthetic weights)")
    assert same > 0.5

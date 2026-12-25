# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.moe_grouped_topk(score_func="exp"): with n_groups 1 and a zero bias, the top-k of the logits with the
softmax over the chosen logits as weights (a softmax-then-renormalized top-k router)."""

import pytest
import torch

import ttnn


@pytest.mark.parametrize("seq,experts,k", [(640, 512, 10), (64, 384, 8), (32, 256, 6)])
def test_exp_score_softmax_topk(device, seq, experts, k):
    torch.manual_seed(0)
    # distinct logits (no near-ties) at a router's scale
    logits = (torch.randperm(seq * experts).reshape(1, 1, seq, experts).float() / (seq * experts) - 0.5) * 16
    t = lambda x: ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)  # noqa: E731
    w, idx = ttnn.bringup.moe_grouped_topk(
        t(logits), t(torch.zeros_like(logits)), n_groups=1, summed_experts_per_group=1, topk_groups=1,
        n_activated_experts=k, route_scale=1.0, score_func="exp",
    )
    got_w = ttnn.to_torch(w)[0, 0, :seq, :k].float()
    got_i = ttnn.to_torch(idx)[0, 0, :seq, :k].long()
    ref_v, ref_i = torch.topk(logits[0, 0], k, dim=-1)
    ref_w = torch.softmax(ref_v, dim=-1)
    # same experts, in the same (descending) order
    assert torch.equal(got_i, ref_i), (got_i[:2], ref_i[:2])
    # bf16 weights: within bf16 rounding of the fp32 softmax, and unbiased in scale
    rel = (got_w - ref_w).norm() / ref_w.norm()
    assert rel < 4e-3, rel
    assert abs(got_w.sum(-1).mean().item() - 1.0) < 2e-3, got_w.sum(-1).mean()

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F

from tests.fdc.model_tier.steer import Steer, hot_signs

HIDDEN, Q_LORA, H, D, ROPE = 512, 128, 4, 32, 8


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)

    def lin(o, i):
        return (torch.randn(o, i, generator=g) * 0.02).to(torch.bfloat16)

    return {
        "q_a_proj.weight": lin(Q_LORA, HIDDEN),
        "q_a_layernorm.weight": torch.ones(Q_LORA),
        "indexer.wq_b.weight": lin(H * D, Q_LORA),
        "indexer.wk.weight": lin(D, HIDDEN),
        "indexer.weights_proj.weight": torch.randn(H, HIDDEN, generator=g) * 0.02,
    }


def _scores(w, xq, xk):
    """Indexer score without RoPE: the marker sits on the no-RoPE dims, so RoPE cannot move it."""
    k = F.layer_norm(xk @ w["indexer.wk.weight"].float().T, (D,))
    a = xq @ w["q_a_proj.weight"].float().T
    a = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-6)
    q = (a @ w["indexer.wq_b.weight"].float().T).view(-1, H, D)
    gate = xq @ w["indexer.weights_proj.weight"].float().T
    return torch.einsum("th,ths->ts", gate, torch.einsum("thd,sd->ths", q, k).relu())


def test_hot_signs_follow_stripes():
    pos = torch.arange(0, 2 * 5120, 160)
    s = hot_signs(pos, 5120, 32, [0, 5])
    assert s[0] == 1 and s[5] == 1 and s[1] == -1 and s[32] == 1 and s[37] == 1


def test_steered_picks_land_on_hot_keys():
    w = _weights()
    st = Steer(w, H, D, ROPE)
    keys_n = 2048
    signs = torch.where(torch.arange(keys_n) % 8 == 3, 1.0, -1.0)
    xk = st.rows(signs, seed=1)
    xq = st.rows(torch.ones(16), seed=2)
    top = _scores(w, xq, xk).topk(int((signs > 0).sum()), dim=-1).indices
    assert bool((signs[top] > 0).all())


def test_rows_keep_most_energy_random():
    st = Steer(_weights(), H, D, ROPE)
    x = st.rows(torch.ones(64), seed=3).double()
    steered = (x @ st.basis) @ st.basis.T
    assert float(steered.pow(2).sum() / x.pow(2).sum()) < 0.5
    assert torch.allclose(x.pow(2).mean(-1), torch.ones(64, dtype=torch.float64), atol=1e-4)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Hidden rows that steer a full DSA indexer's top-k onto the KV of chosen chips, with no model-code change.

Copied from models/demos/deepseek_v3_d_p/scripts/indexer_steer_poc/steer.py (Steer, hot_signs) @ 75c1b4524a1, which is
not on main; built here from the layer's weight dict instead of the CPU reference module.

The indexer score is sum_h w_h(t) * ReLU(q_h(t) . k(s)), with k(s) = RoPE(LayerNorm(wk x_s)), q_h = RoPE(wq_b_h(RMSNorm(
wq_a x_t))) and w_h = weights_proj_h x_t. No weight has a per-position term, so the content written at a position is
what picks it. A row is random noise with every component the indexer reads removed, plus pinv(C) @ target, where
C = [wk; g_h; weights_proj] and g_h is the linear form whose sign is that of q_h . u for a unit marker u (zero mean,
zero on the RoPE dims). Hot positions get keys near +u, cold ones near -u; every query leans on +u with a positive
gate, so cold keys score ReLU(< 0) = 0. About 90% of a row's energy stays random for MLA and the MoE router.
"""

from dataclasses import dataclass

import torch


@dataclass
class Steer:
    weights: dict  # random_mla_weights() canonical names
    index_heads: int
    index_dim: int
    index_rope_dim: int
    seed: int = 7
    key_amp: float = 1.0  # pre-norm key marker, per element, in units of a random row's wk x std
    key_noise: float = 0.3  # relative spread of the keys around +-u (picks among hot keys follow it)
    q_amp: float = 3.0  # each head's q.u, in units of its natural std
    w_amp: float = 3.0  # each head's gate, in units of its natural std

    def __post_init__(self):
        H, D, rope = self.index_heads, self.index_dim, self.index_rope_dim
        g = torch.Generator().manual_seed(self.seed)
        nope = D - rope
        signs = torch.ones(nope)
        signs[torch.randperm(nope, generator=g)[: nope // 2]] = -1
        u = torch.zeros(D, dtype=torch.float64)
        u[rope:] = signs.double() / nope**0.5
        self.u = u
        w = self.weights
        w_qa = w["q_a_proj.weight"].double()
        qn_w = w["q_a_layernorm.weight"].double()
        w_qb = w["indexer.wq_b.weight"].double().view(H, D, -1)
        w_k = w["indexer.wk.weight"].double()
        w_proj = w["indexer.weights_proj.weight"].double()
        g_rows = (torch.einsum("hdr,d->hr", w_qb, u) * qn_w) @ w_qa  # [H, hidden]
        C = torch.cat([w_k, g_rows, w_proj])  # [D + 2H, hidden]
        self.pinv = torch.linalg.pinv(C)
        self.basis, _ = torch.linalg.qr(C.T)
        self.hidden = C.shape[1]
        self.k_std = float(w_k.norm(dim=1).mean())
        self.q_std = g_rows.norm(dim=1)
        self.w_std = w_proj.norm(dim=1)

    def rows(self, signs: torch.Tensor, seed: int) -> torch.Tensor:
        """Unit-RMS rows (the attention norm's output) whose keys carry ``signs`` (+1 hot, -1 cold)."""
        n, D = signs.shape[0], self.index_dim
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(n, self.hidden, generator=g, dtype=torch.float64)
        noise -= (noise @ self.basis) @ self.basis.T
        z = torch.randn(n, D, generator=g, dtype=torch.float64)
        key = self.key_amp * self.k_std * (signs.double().unsqueeze(1) * D**0.5 * self.u + self.key_noise * z)
        target = torch.cat(
            [key, (self.q_amp * self.q_std).expand(n, -1), (self.w_amp * self.w_std).expand(n, -1)], dim=1
        )
        x = noise + target @ self.pinv.T
        return (x / x.pow(2).mean(-1, keepdim=True).sqrt()).float()


def hot_signs(pos: torch.Tensor, chunk: int, chips: int, hot_stripes: list[int]) -> torch.Tensor:
    """+1 where the KV stripe holding ``pos`` is hot, -1 elsewhere."""
    own = (pos % chunk) // (chunk // chips)
    return torch.where(torch.isin(own, torch.tensor(hot_stripes)), 1.0, -1.0)

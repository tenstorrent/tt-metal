# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Torch reference of Ergo's MoE layer (HF transformers modeling_ergo.py), lab E0.

API (all torch, CPU, no ttnn):

    from models.demos.moe_block.lab_ergo.ergo_ref import ErgoConfig, make_weights, moe_forward

    cfg = ErgoConfig()                      # full Ergo: H 8192, E 256, K 8, I 4096, Is 8192
    cfg = ErgoConfig.small(E=32)            # e.g. Ergo-32 (same H / I, 32 experts), or shrink H / I too
    w = make_weights(cfg, seed=0)           # ErgoWeights (synthetic, realistic scale; see make_weights)
    x = make_input(cfg, T=128, seed=1)      # [T, H] float32, ~N(0, 1) (a post-norm hidden state)
    out, aux = moe_forward(x, w, cfg)       # out [T, H] float32; aux: dict of intermediates (below)

Building blocks (usable separately, e.g. for one chip's share of experts):
    route(x, w, cfg)               -> (idx [T, K] int64, weights [T, K] fp32, scores [T, E] fp32)
    expert_forward(x, up, down)    -> dict(up=x@up, act=relu(up)^2, down=act@down)        (one routed expert)
    route_norm(y, g, eps)          -> rmsnorm(y.float()) * g                               (per-route norm)
    routed_forward(x, idx, wts, w) -> [T, H]: sum_k wts[:, k] * route_norm(expert(x)[k], g[idx_k])
    shared_forward(x, w, cfg)      -> rmsnorm(relu(x @ up_s)^2 @ down_s) * g_s
    pcc(a, b)                      -> Pearson correlation of two tensors (float64)

Weight layout (ErgoWeights fields, float32 unless noted; "x @ W" convention, i.e. W is [in, out]):
    router      [H, E]       router weight (logits = x @ router, in fp32)
    bias        [E]          e_score_correction_bias (selection only)
    up          [E, H, I]    routed up projections
    down        [E, I, H]    routed down projections
    g           [E, H]       per-expert route-norm weight
    up_s        [H, Is]      shared up;   down_s [Is, H] shared down;   g_s [H] shared norm weight

Ergo semantics (from modeling_ergo.py, as given in the lab brief):
    router: logits = x @ Wr (fp32); scores = sigmoid(logits); idx = topk(scores + bias, K);
            weights = scores.gather(idx); weights = weights / (sum + 1e-20) * routed_scaling (sqrt(8))
    routed expert (non-gated, act relu2): y = relu(x @ up_e)^2 @ down_e; y = rms_norm(y.float()) * g[e]; cast back
    routed out = sum_k weights_k * y_k
    shared: relu(x @ up_s)^2 @ down_s, then RMSNorm with g_s.   Output = routed + shared.

Synthetic scale: x ~ N(0, 1); up ~ N(0, 1/H) (std 1/sqrt(H)) so x@up ~ N(0, 1); down ~ N(0, 1/I); g ~ 1 + N(0, 0.05);
router ~ N(0, 1/H) (logits ~ N(0, 1)); bias ~ N(0, 0.02). relu2 then has mean ~0.5, the down output O(1).
Memory: full Ergo's routed weights are 256 x 2 x 8192 x 4096 floats = 64 GB - use small(E=...) or
make_expert_weights(...) for a subset (the per-chip benchmarks only need 8 experts).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

ROUTED_SCALING = 2.8284271247461903  # sqrt(8)


@dataclass(frozen=True)
class ErgoConfig:
    H: int = 8192
    E: int = 256
    K: int = 8
    I: int = 4096
    Is: int = 8192
    eps: float = 1e-6
    routed_scaling: float = ROUTED_SCALING

    @staticmethod
    def small(**kw) -> "ErgoConfig":
        """ErgoConfig with overrides, e.g. small(E=32) (Ergo-32) or small(E=16, H=1024, I=512, Is=1024)."""
        return replace(ErgoConfig(), **kw)


@dataclass
class ErgoWeights:
    router: torch.Tensor
    bias: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    g: torch.Tensor
    up_s: torch.Tensor
    down_s: torch.Tensor
    g_s: torch.Tensor


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def make_expert_weights(n_experts, H, I, seed=0, dtype=torch.float32):
    """(up [n, H, I], down [n, I, H], g [n, H]) for n routed experts, synthetic (scale as make_weights)."""
    gen = _gen(seed)
    up = (torch.randn(n_experts, H, I, generator=gen) * (1.0 / math.sqrt(H))).to(dtype)
    down = (torch.randn(n_experts, I, H, generator=gen) * (1.0 / math.sqrt(I))).to(dtype)
    g = 1.0 + 0.05 * torch.randn(n_experts, H, generator=gen)
    return up, down, g


def make_weights(cfg: ErgoConfig, seed: int = 0) -> ErgoWeights:
    """Synthetic Ergo MoE weights (deterministic in seed). See the module doc for the scales."""
    gen = _gen(seed)
    router = torch.randn(cfg.H, cfg.E, generator=gen) * (1.0 / math.sqrt(cfg.H))
    bias = 0.02 * torch.randn(cfg.E, generator=gen)
    up, down, g = make_expert_weights(cfg.E, cfg.H, cfg.I, seed=seed + 1)
    gen_s = _gen(seed + 2)
    up_s = torch.randn(cfg.H, cfg.Is, generator=gen_s) * (1.0 / math.sqrt(cfg.H))
    down_s = torch.randn(cfg.Is, cfg.H, generator=gen_s) * (1.0 / math.sqrt(cfg.Is))
    g_s = 1.0 + 0.05 * torch.randn(cfg.H, generator=gen_s)
    return ErgoWeights(router, bias, up, down, g, up_s, down_s, g_s)


def make_input(cfg: ErgoConfig, T: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(T, cfg.H, generator=_gen(seed))


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().double().flatten()
    b = b.detach().double().flatten()
    a = a - a.mean()
    b = b - b.mean()
    den = a.norm() * b.norm()
    if den == 0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a @ b) / den)


def rms_norm(y: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    y = y.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return y * weight.float() if weight is not None else y


def route(x: torch.Tensor, w: ErgoWeights, cfg: ErgoConfig):
    """Ergo router: (idx [T, K], weights [T, K] fp32 renormalized x routed_scaling, scores [T, E])."""
    logits = x.float() @ w.router.float()
    scores = torch.sigmoid(logits)
    idx = torch.topk(scores + w.bias.float(), cfg.K, dim=-1).indices
    wts = scores.gather(-1, idx)
    wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * cfg.routed_scaling
    return idx, wts, scores


def expert_forward(x: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> dict:
    """One non-gated relu2 expert in fp32: dict(up, act, down) (the stages, for per-stage PCC)."""
    u = x.float() @ up.float()
    a = torch.relu(u).square()
    d = a @ down.float()
    return {"up": u, "act": a, "down": d}


def route_norm(y: torch.Tensor, g: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The per-route norm: rms_norm(y.float()) * g[e]."""
    return rms_norm(y, g, eps)


def routed_forward(x, idx, wts, w: ErgoWeights, cfg: ErgoConfig) -> torch.Tensor:
    """sum_k wts[:, k] * route_norm(expert_{idx[:, k]}(x), g[idx[:, k]])  -> [T, H] fp32 (loops over used experts)."""
    T = x.shape[0]
    out = torch.zeros(T, cfg.H)
    for e in idx.unique().tolist():
        tok, slot = (idx == e).nonzero(as_tuple=True)
        y = expert_forward(x[tok], w.up[e], w.down[e])["down"]
        y = route_norm(y, w.g[e], cfg.eps)
        out.index_add_(0, tok, y * wts[tok, slot].unsqueeze(-1))
    return out


def shared_forward(x, w: ErgoWeights, cfg: ErgoConfig) -> torch.Tensor:
    y = expert_forward(x, w.up_s, w.down_s)["down"]
    return rms_norm(y, w.g_s, cfg.eps)


def moe_forward(x: torch.Tensor, w: ErgoWeights, cfg: ErgoConfig):
    """Full Ergo MoE layer (fp32). Returns (out [T, H], aux dict: idx, wts, scores, routed, shared)."""
    idx, wts, scores = route(x, w, cfg)
    routed = routed_forward(x, idx, wts, w, cfg)
    shared = shared_forward(x, w, cfg)
    return routed + shared, {"idx": idx, "wts": wts, "scores": scores, "routed": routed, "shared": shared}


# ---------------------------------------------------------------------------------------------------------------
# One chip's share (Galaxy 8x4: 8 local experts, R rows each), synthetic routing.
# ---------------------------------------------------------------------------------------------------------------


def chip_share_routing(n_local: int, R: int, n_tokens: int, K: int = 8, seed: int = 3):
    """Synthetic per-chip routing: each local expert gets R distinct tokens of a pool of n_tokens.
    Returns (tok [n_local, R] int64, wts [n_local, R] fp32 in the range of Ergo's renormalized x sqrt(8) weights)."""
    gen = _gen(seed)
    tok = torch.stack([torch.randperm(n_tokens, generator=gen)[:R] for _ in range(n_local)])
    wts = ROUTED_SCALING / K * (0.6 + 0.8 * torch.rand(n_local, R, generator=gen))  # ~ sqrt(8)/K +- 40%
    return tok, wts


def chip_share_forward(x_tok, tok, wts, up, down, g, eps=1e-6) -> dict:
    """Reference of one chip's share. x_tok [n_tokens, H]; tok/wts [n, R]; up [n, H, I]; down [n, I, H]; g [n, H].
    Returns per-stage tensors stacked over experts [n, R, *] plus 'final' [n_tokens, H] (accumulated into tokens)."""
    n, R = tok.shape
    st = {k: [] for k in ("x", "up", "act", "down", "norm", "weighted")}
    final = torch.zeros(x_tok.shape[0], x_tok.shape[1])
    for e in range(n):
        xe = x_tok[tok[e]].float()
        s = expert_forward(xe, up[e], down[e])
        nrm = route_norm(s["down"], g[e], eps)
        wtd = nrm * wts[e].unsqueeze(-1)
        final.index_add_(0, tok[e], wtd)
        for k, v in (("x", xe), ("up", s["up"]), ("act", s["act"]), ("down", s["down"]), ("norm", nrm), ("weighted", wtd)):
            st[k].append(v)
    out = {k: torch.stack(v) for k, v in st.items()}
    out["final"] = final
    return out


if __name__ == "__main__":
    cfg = ErgoConfig.small(E=16, K=4, H=512, I=256, Is=512)
    w = make_weights(cfg, seed=0)
    x = make_input(cfg, T=64)
    out, aux = moe_forward(x, w, cfg)
    print("out", out.shape, "std", out.std().item(), "routed std", aux["routed"].std().item(),
          "shared std", aux["shared"].std().item(), "wts sum", aux["wts"].sum(-1)[:4])

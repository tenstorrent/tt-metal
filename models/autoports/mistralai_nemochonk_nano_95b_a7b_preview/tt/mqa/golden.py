"""fp32 torch golden of the sparse MQA mixer (ARCH.md §3), the same math as reference/model.py `Reference.mqa`,
split into the stage's parts so device tests can compare each one (projections, indexer scores, top-k set,
attention output, wo output).

Caches are kept per sequence as plain fp32 tensors in logical position order: K [L, 256], V [L, 256], kI [L, 128].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .. import ckpt

A_H, A_D = 16, 256
I_H, I_D, I_TOPK, I_EPS = 4, 128, 2048, 1e-6
W_SCALE = I_D**-0.5 * I_H**-0.5


def layernorm(x, w, b, eps=I_EPS):
    mu = x.mean(-1, keepdim=True)
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + eps) * w + b


def load_weights(block: ckpt.Block, deployed: bool = True) -> dict:
    """fp32 weights of one MQA block, [out, in] orientation (deployed = fp8-rounded where a qscale exists)."""
    assert block.mixer == "mqa"
    A = ckpt.sub(block, "mixer") + "attention."
    I = A + "indexer."
    return dict(
        wq=ckpt.linear(A + "wq", deployed), wk=ckpt.linear(A + "wk", deployed), wv=ckpt.linear(A + "wv", deployed),
        wo=ckpt.linear(A + "wo", deployed),
        i_qn_w=ckpt.vec(I + "q_input_norm.weight"), i_qn_b=ckpt.vec(I + "q_input_norm.bias"),
        i_wq=ckpt.linear(I + "wq_b", deployed), i_wk=ckpt.linear(I + "wk", deployed),
        i_ww=ckpt.linear(I + "weights_proj", deployed),
        i_kn_w=ckpt.vec(I + "k_norm.weight"), i_kn_b=ckpt.vec(I + "k_norm.bias"),
        attn_norm=ckpt.vec(ckpt.sub(block, "mixer") + "attention_norm.weight"),
    )


@dataclass
class Cache:
    K: torch.Tensor = field(default_factory=lambda: torch.zeros(0, A_D))
    V: torch.Tensor = field(default_factory=lambda: torch.zeros(0, A_D))
    kI: torch.Tensor = field(default_factory=lambda: torch.zeros(0, I_D))

    @property
    def len(self):
        return self.K.shape[0]


def projections(W, h):
    """h [T, 3072] -> dict of the stage inputs (what the streamers produce)."""
    T = h.shape[0]
    return dict(
        Q=(h @ W["wq"].T).view(T, A_H, A_D),
        K=h @ W["wk"].T,
        V=h @ W["wv"].T,
        qI=(layernorm(h, W["i_qn_w"], W["i_qn_b"]) @ W["i_wq"].T).view(T, I_H, I_D),
        kI_raw=h @ W["i_wk"].T,
        kI=layernorm(h @ W["i_wk"].T, W["i_kn_w"], W["i_kn_b"]),
        wI=(h @ W["i_ww"].T) * W_SCALE,
    )


def index_scores(qI, wI, kI):
    """qI [T, 4, 128], wI [T, 4], kI [L, 128] -> [T, L] (no causal mask)."""
    return torch.einsum("ths,th->ts", torch.einsum("thd,sd->ths", qI, kI).relu(), wI)


def fp8_indexer(qI, kI):
    """The checkpoint config's deployed indexer inputs (reference/model.py Reference.mqa with act_quant): qI e4m3 with
    a pow2 scale per head (128), kI rounded to bf16 then e4m3 with a pow2 scale per token (128). Everything else of
    the golden stays fp32; this is the selection the per-sublayer bound past I_TOPK keys is scored against (lead)."""
    from ...reference.model import fp8_qdq_groups

    return fp8_qdq_groups(qI, I_D, floor=1e-10), fp8_qdq_groups(kI.bfloat16().float(), I_D, floor=1e-10)


def select(scores, qpos, topk=I_TOPK):
    """Causal top-k mask [T, L]: row r keeps the top-k of positions <= qpos[r] (all of them when qpos[r] < topk)."""
    L = scores.shape[1]
    causal = torch.arange(L).view(1, L) <= qpos.view(-1, 1)
    sc = scores.masked_fill(~causal, float("-inf"))
    if L <= topk:
        return causal
    top = torch.topk(sc, topk, dim=-1).indices
    sel = torch.zeros_like(causal)
    sel.scatter_(1, top, True)
    return sel & causal


def attend(Q, K, V, mask):
    """Q [T, H, 256], K/V [L, 256], mask [T, L] -> [T, H, 256]."""
    att = torch.einsum("thd,sd->ths", Q, K) * (A_D**-0.5)
    att = att.masked_fill(~mask.unsqueeze(1), float("-inf")).softmax(-1)
    return torch.einsum("ths,sd->thd", att, V)


def mqa_forward(W, h, cache: Cache, q_chunk=256, keep=False):
    """One chunk of T tokens at positions cache.len .. cache.len+T-1 (prefill chunk or T=1 decode).

    Appends to `cache` in place. Returns y [T, 3072] and (when keep) the intermediates."""
    T = h.shape[0]
    p0 = cache.len
    P = projections(W, h)
    cache.K = torch.cat([cache.K, P["K"]])
    cache.V = torch.cat([cache.V, P["V"]])
    cache.kI = torch.cat([cache.kI, P["kI"]])
    out = torch.empty(T, A_H, A_D)
    masks, scores = [], []
    for c0 in range(0, T, q_chunk):
        c1 = min(T, c0 + q_chunk)
        qpos = torch.arange(p0 + c0, p0 + c1)
        sc = index_scores(P["qI"][c0:c1], P["wI"][c0:c1], cache.kI)
        m = select(sc, qpos)
        out[c0:c1] = attend(P["Q"][c0:c1], cache.K, cache.V, m)
        if keep:
            masks.append(m)
            scores.append(sc)
    y = out.reshape(T, A_H * A_D) @ W["wo"].T
    if keep:
        P.update(out=out, y=y, mask=torch.cat(masks), scores=torch.cat(scores))
        return y, P
    return y


def synthetic_h(W, T, seed=0):
    """Stand-in for the normed block input: unit-RMS rows times the block's attention_norm weight."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, 3072, generator=g)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    return x * W["attn_norm"]

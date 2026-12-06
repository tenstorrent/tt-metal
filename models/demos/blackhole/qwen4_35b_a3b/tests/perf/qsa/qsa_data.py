# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA host side (CPU only): real layer weights, synthetic-but-realistic decode data, the config-driven oracle, host rows.

Data: hidden states of consecutive tokens are correlated (x_t = a x_0 + b noise); the context (``hist`` tokens per user, one DP
group of ``users``) is random raw index keys / post-RoPE keys / values with ``planted`` blocks per user whose pooled index key
and whose attention keys are built from the step-0 queries on the 64 NON-rotary dims (so the match survives the RoPE angle drift
of the following steps). Top-k is therefore a real selection (512 of 2048 blocks, a few strong blocks and ~500 random ones) and
attention is peaky, so a handful of boundary swaps (bf8 weights, bf16 scores) cannot move the output past the PCC gate.
"""
from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b.reference import apply_partial_rope, rope_cos_sin, zero_centered_rms_norm
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import Qsa, QsaState, QsaWeights

SENTINEL = 0xFFFFFFFF


def load_weights(layer: int = 3):
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import LM, Qwen4Checkpoint
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

    ck = Qwen4Checkpoint(SNAPSHOT)
    return QsaWeights.load(ck, ck.config, f"{LM}.layers.{layer}"), ck.config


def rope_table(cfg, positions: int):
    pos = torch.arange(positions).reshape(1, -1)
    cos, sin = rope_cos_sin(
        pos, cfg.qsa_rope_dim, cfg.rope_theta, mrope_section=cfg.mrope_section, dtype=torch.bfloat16
    )
    return cos[0], sin[0]  # [positions, rope]


def unrope(x, cos, sin):
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos - rot * sin


def pool_blocks(raw, cos, sin, k_norm, eps, ratio=4):
    """Compressed index keys of whole blocks, exactly the oracle's pooling: [B,S,Dk] -> [B,S//ratio,Dk] (post norm, post RoPE)."""
    b, s, dk = raw.shape
    nb = s // ratio
    pooled = zero_centered_rms_norm(
        raw[:, : nb * ratio].reshape(b, nb, ratio, dk).float().mean(2).to(raw.dtype), k_norm, eps
    )
    starts = torch.arange(nb) * ratio
    return apply_partial_rope(pooled, cos[starts].unsqueeze(0), sin[starts].unsqueeze(0))


def step0_queries(w: QsaWeights, x0, cos_p, sin_p):
    """Index queries [U,Hi,Dk] and attention queries [U,Hq,D] of step 0 (post norm/RoPE, as the oracle computes them)."""
    d = w.dims
    iq = F.linear(x0, w.index_qk)[:, : d.index_query_heads * d.index_head_dim].reshape(
        -1, d.index_query_heads, d.index_head_dim
    )
    iq = apply_partial_rope(zero_centered_rms_norm(iq, w.index_q_norm, w.eps), cos_p, sin_p)
    q = F.linear(x0, w.qg).view(-1, d.query_heads, 2 * d.head_dim)[..., : d.head_dim]
    q = apply_partial_rope(zero_centered_rms_norm(q, w.q_norm, w.eps), cos_p, sin_p)
    return iq, q


def make_case(w: QsaWeights, *, users=16, hist=8192, steps=8, seed=0, planted=12, corr=0.9):
    """-> dict(hidden [steps,users,H] bf16, raw [U,hist,Dk], keys [U,kv,hist,D], values [U,kv,hist,D]) for the FULL weights."""
    d = w.dims
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(users, d.hidden_size, generator=g)
    hidden = torch.stack(
        [corr * x0 + math.sqrt(1 - corr * corr) * torch.randn(users, d.hidden_size, generator=g) for _ in range(steps)]
    ).bfloat16()
    hidden[0] = x0.bfloat16()
    xs = x0.bfloat16()
    raw_std = F.linear(xs, w.index_qk)[:, -d.index_head_dim :].float().std().item()
    k_std = F.linear(xs, w.k).float().std().item()
    v_std = F.linear(xs, w.v).float().std().item()
    raw = (torch.randn(users, hist, d.index_head_dim, generator=g) * raw_std).bfloat16()
    keys = (torch.randn(users, d.kv_heads, hist, d.head_dim, generator=g) * k_std).bfloat16()
    values = (torch.randn(users, d.kv_heads, hist, d.head_dim, generator=g) * v_std).bfloat16()
    cos, sin = rope_table_cfg(d, hist + steps + 8)
    p0 = hist  # first decode position
    iq, q = step0_queries(w, xs, cos[p0], sin[p0])
    rd, gain_k = d.rope_dim, 1.0 + w.index_k_norm.float()
    nblocks = hist // 4
    planted_blocks = torch.stack([torch.randperm(nblocks, generator=g)[:planted] for _ in range(users)])  # [U,planted]
    ncast = d.query_heads // d.kv_heads
    for u in range(users):
        y = iq[u].float().sum(0)  # [Dk]
        y[:rd] = 0.0  # non-rotary dims only: the score does not depend on the position
        y = y / y.norm() * math.sqrt(d.index_head_dim)
        pre = y / gain_k  # raw token that the norm maps back onto y
        pre = pre / pre.square().mean().sqrt() * raw_std
        for b in planted_blocks[u].tolist():
            raw[u, 4 * b : 4 * b + 4] = pre.bfloat16()
            for j in range(4):
                t = 4 * b + j
                for gk in range(d.kv_heads):
                    qh = q[u, gk * ncast + (t % ncast)].float().clone()
                    qh[:rd] = 0.0
                    kk = torch.zeros(d.head_dim)
                    kk[rd:] = qh[rd:] * (160.0 / qh[rd:].square().sum())  # q.k / sqrt(D) = 10
                    keys[u, gk, t] = kk.bfloat16()
    return dict(hidden=hidden, raw=raw, keys=keys, values=values, planted=planted_blocks, cos=cos, sin=sin)


def rope_table_cfg(d, positions, theta=10_000_000.0, mrope=(11, 11, 10)):
    pos = torch.arange(positions).reshape(1, -1)
    cos, sin = rope_cos_sin(pos, d.rope_dim, theta, mrope_section=mrope, dtype=torch.bfloat16)
    return cos[0], sin[0]


def shard_case(case, w_full: QsaWeights, users_slice, kv_head):
    """The slice of a case one chip sees: its users and its kv head."""
    return dict(
        raw=case["raw"][users_slice],
        keys=case["keys"][users_slice][:, kv_head : kv_head + 1],
        values=case["values"][users_slice][:, kv_head : kv_head + 1],
    )


class Oracle:
    """Runs the config-driven oracle (tt/qsa.py) step by step for a set of users: full weights or one chip shard."""

    def __init__(self, weights: QsaWeights, case: dict, users: int, hist: int, steps: int):
        self.w, self.users = weights, users
        d = weights.dims
        self.cos, self.sin = rope_table_cfg(d, hist + steps + 8)
        self.state = QsaState(case["raw"], case["keys"], case["values"])
        self.model = Qsa(weights)
        pre_out = replace(weights, out=torch.eye(d.query_width, dtype=weights.out.dtype))
        self.model_pre = Qsa(pre_out) if d.query_width == d.hidden_size else None
        self.length = hist

    def step(self, hidden):
        """hidden [U,H] bf16 -> (out [U,H], pre-out gated attention [U,Hq*D] | None, selected-token mask [U,K] bool, new k row, new v row)."""
        k = self.length + 1
        cos = self.cos[:k].unsqueeze(0).expand(self.users, -1, -1)
        sin = self.sin[:k].unsqueeze(0).expand(self.users, -1, -1)
        mask = torch.ones(self.users, 1, 1, k, dtype=torch.bool)
        hs = hidden.reshape(self.users, 1, -1)
        out, state, sel = self.model.forward(hs, (cos, sin), mask, self.state)
        pre = None
        if self.model_pre is not None:
            pre = self.model_pre.forward(hs, (cos, sin), mask, self.state)[0][:, 0]
        self.state = state
        self.length = k
        return out[:, 0], pre, sel[:, 0, 0], state.keys[:, :, -1], state.values[:, :, -1]


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation; a zero-variance vector (e.g. an all-zero chain output) compares 1.0 only to an EQUAL vector, else 0.0 (audit 2 F2-5: it used to return 1.0)."""
    a, b = a.double().flatten(), b.double().flatten()
    a0, b0 = a, b
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a @ b) / den) if den > 0 else (1.0 if torch.equal(a0, b0) else 0.0)

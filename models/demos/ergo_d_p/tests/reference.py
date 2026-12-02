# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Torch reference for Ergo's prefill pieces, on checkpoint tensor names.

The math follows HF transformers' ``models/ergo/modular_ergo.py`` (5.25), which the prefill environment does
not ship: fp32 RMSNorms, bf16 branch matmuls, an fp32 router, interleaved RoPE from fp64 angles, the 512-token
sliding window on local layers and none on global ones. The trace streams themselves come from HF; this
module only covers the intermediate outputs the traces do not record.
"""

import torch
import torch.nn.functional as F

from models.demos.ergo_d_p.tt.layer import residual_gate
from models.demos.ergo_d_p.tt.rope import ergo_cos_sin


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps)


def relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


def _rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    pairs = x.unflatten(-1, (-1, 2))
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)


def attention(x: torch.Tensor, state: dict, config, layer_idx: int) -> tuple[torch.Tensor, ...]:
    """Attention of normed input ``x`` [T, hidden] -> (o_proj output, K after norm/RoPE [T, kv, d], V [T, kv, d])."""
    t, hd = x.shape[0], config.head_dim
    nq, nkv = config.num_attention_heads, config.num_key_value_heads
    qkv = (x.to(torch.bfloat16) @ state["attention.wqkv.weight"].T).view(t, nq + 2 * nkv, hd)
    q, k, v = qkv.split((nq, nkv, nkv), dim=1)
    q = rms_norm(q, state["attention.q_norm.weight"], config.rms_norm_eps).to(torch.bfloat16)
    k = rms_norm(k, state["attention.k_norm.weight"], config.rms_norm_eps).to(torch.bfloat16)
    if not config.is_global(layer_idx):
        cos, sin = (c.to(torch.bfloat16)[:, None, :] for c in ergo_cos_sin(hd, t, config.rope_theta))
        q = q * cos + _rotate_pairs(q) * sin
        k = k * cos + _rotate_pairs(k) * sin
    pos = torch.arange(t)
    mask = pos[None, :] <= pos[:, None]
    if not config.is_global(layer_idx):
        mask &= pos[:, None] - pos[None, :] < config.sliding_window
    kr = k.repeat_interleave(nq // nkv, dim=1)
    vr = v.repeat_interleave(nq // nkv, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), kr.float()) * hd**-0.5
    probs = scores.masked_fill(~mask, float("-inf")).softmax(-1).to(torch.bfloat16)
    out = torch.einsum("hqk,khd->qhd", probs.float(), vr.float()).to(torch.bfloat16).reshape(t, nq * hd)
    return out @ state["attention.wo.weight"].T, k, v


def router(x: torch.Tensor, state: dict, config) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` [T, hidden] bf16 -> (top-k weights fp32, top-k expert ids)."""
    scores = (x.float() @ state["feed_forward.gate_kernel"].float()).sigmoid()
    ids = (scores + state["feed_forward.router_bias"].float()).topk(config.num_experts_per_tok, sorted=False).indices
    w = scores.gather(1, ids)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * config.moe_routed_scaling_factor
    return w.to(torch.bfloat16).float(), ids


def routed_experts(x: torch.Tensor, state: dict, config) -> torch.Tensor:
    """Weighted sum of each token's per-expert-normed ReLU^2 expert outputs."""
    w, ids = router(x, state, config)
    xb = x.to(torch.bfloat16)
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32)
    for e in ids.unique().tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        y = relu2(xb[tok] @ state["feed_forward.up_proj"][e]) @ state["feed_forward.down_proj"][e]
        y = rms_norm(y, state["feed_forward.expert_output_norm.scale"][e], config.rms_norm_eps).to(torch.bfloat16)
        out.index_add_(0, tok, y.float() * w[tok, slot, None])
    return out.to(torch.bfloat16)


def shared_expert(x: torch.Tensor, state: dict, config) -> torch.Tensor:
    y = relu2(x.to(torch.bfloat16) @ state["feed_forward.shared_up_proj"]) @ state["feed_forward.shared_down_proj"]
    return rms_norm(y, state["feed_forward.shared_expert_output_norm.scale"], config.rms_norm_eps).to(torch.bfloat16)


def moe(x: torch.Tensor, state: dict, config) -> torch.Tensor:
    return routed_experts(x, state, config) + shared_expert(x, state, config)


def dense_mlp(x: torch.Tensor, state: dict) -> torch.Tensor:
    return relu2(x.to(torch.bfloat16) @ state["feed_forward.up.weight"].T) @ state["feed_forward.down.weight"].T


def gate(branch: torch.Tensor, residual: torch.Tensor, norm_weight, gate_weight, eps) -> torch.Tensor:
    """HF ErgoResidualGate over a post-normed branch."""
    s, c = residual_gate(gate_weight)
    return s.float() * rms_norm(branch, norm_weight, eps) + c.float() * residual.float()

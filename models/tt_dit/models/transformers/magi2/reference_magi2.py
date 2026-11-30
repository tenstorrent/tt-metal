# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU references for the MAGI-2 operations that ttnn does not cover directly.

Copied from SandAI-org/MAGI-2-preview @ f68a0f9 (Apache-2.0, Copyright 2025-2026 SandAI), torch paths only:
- `sinkhorn_knopp_affine`: `inference/model/magi2_preview.py::_sinkhorn_knopp_affine` (torch backend)
- `swiglu7`: `inference/model/magi2_preview.py::swiglu7`
- `mh_moe_route`: `inference/flash_mh_moe/route.py::_compute_topk_probs_and_indices_torch_impl` (sigmoid, no groups)
- `mh_moe_experts`: the math of `inference/flash_mh_moe/triton/mh_moe_fwd.py` (gather, gate/up, swiglu7, down,
  prob-weighted scatter-add), written as a loop over experts
- `attention_with_sink`: FA3 with sink, `FA3VarlenFuncWithSink.correct_out_lse_with_sink` (out * sigmoid(lse - sink))
- `RefinerWindowGeometry`: `inference/pipeline/refiner_data_proxy.py::_build_block_order` and `BlockGridLocalAttn`
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- mHC Sinkhorn


def sinkhorn_knopp_affine(
    x: torch.Tensor, alpha: float, bias: torch.Tensor, matmul_scale: float, num_iters: int = 20, eps: float = 1e-12
) -> torch.Tensor:
    """x [T, n, n] -> doubly-stochastic [T, n, n]: exp(h - max), then `num_iters` x (column, row) normalisation."""
    h = alpha * matmul_scale * x.to(torch.float32) + bias.unsqueeze(0).to(torch.float32)
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(num_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    return m


# ---------------------------------------------------------------- activation


def swiglu7_split(gate: torch.Tensor, up: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    """GPT-OSS clamped SwiGLU on separate gate / linear halves (the model interleaves them: gate = x[..., ::2])."""
    g = gate.float().clamp(max=limit)
    u = up.float().clamp(min=-limit, max=limit)
    return g * torch.sigmoid(alpha * g) * (u + 1)


# ---------------------------------------------------------------- multi-head MoE


def mh_moe_route(
    x_heads: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    norm_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x_heads [S, H, d], gate [H, E, d] fp32, expert_bias [H, E] -> (probs [H, S, K], indices [H, S, K],
    biased selection scores [H, S, E])."""
    logits = torch.einsum("shd,hed->hse", x_heads.float(), gate.float())
    scores = torch.sigmoid(logits)
    selection = scores + expert_bias.view(expert_bias.shape[0], 1, -1)
    _, indices = torch.topk(selection, top_k, dim=-1)
    probs = F.normalize(scores.gather(-1, indices), p=1, dim=-1, eps=norm_eps) * route_scale
    return probs, indices, selection


def mh_moe_experts(
    x_heads: torch.Tensor,
    probs: torch.Tensor,
    indices: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """x_heads [S, H, d] bf16; probs / indices [H, S, K]; w_gate / w_up [H*E, d, I], w_down [H*E, I, d] bf16 ->
    [S, H, d] fp32. fp32 accumulation, hidden rounded to the weight dtype, as the Triton kernel."""
    s, h_count, d = x_heads.shape
    e_count = w_gate.shape[0] // h_count
    out = torch.zeros(s, h_count, d, dtype=torch.float32)
    for h in range(h_count):
        x = x_heads[:, h].float()
        for e in torch.unique(indices[h]).tolist():
            tok, slot = torch.nonzero(indices[h] == e, as_tuple=True)
            g = x[tok] @ w_gate[h * e_count + e].float()
            u = x[tok] @ w_up[h * e_count + e].float()
            hidden = swiglu7_split(g, u).to(w_down.dtype).float()
            y = (hidden @ w_down[h * e_count + e].float()) * probs[h, tok, slot].float().unsqueeze(-1)
            out[:, h].index_add_(0, tok, y)
    return out


# ---------------------------------------------------------------- attention sink


def attention_with_sink(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sink: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """q [B, H, Nq, D], k / v [B, H, N, D], sink [H] -> (output [B, H, Nq, D], lse [B, H, Nq]); fp32, non-causal.
    The sink is one extra softmax logit per head with no value."""
    logits = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * scale
    lse = torch.logsumexp(logits, dim=-1)
    out = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(logits, dim=-1), v.float())
    factor = torch.sigmoid(lse - sink.float().view(1, -1, 1))
    return out * factor.unsqueeze(-1), lse


# ---------------------------------------------------------------- refiner 3D block-window attention


@dataclass
class RefinerWindowGeometry:
    """The refiner's token order and window ranges for one video: video tokens reordered into (bt, bh, bw) blocks
    (ragged at the edges), then the tail (text) tokens. A video query attends every block within `radius` blocks
    on each axis, plus the tail; a tail query attends everything."""

    patch_nums: tuple[int, int, int]
    block_sizes: tuple[int, int, int]
    radius: tuple[int, int, int]
    n_tail: int

    def __post_init__(self):
        sizes = []
        for n, b in zip(self.patch_nums, self.block_sizes):
            count = math.ceil(n / b)
            sizes.append([b] * (count - 1) + [n - b * (count - 1)])
        self.grid = tuple(len(s) for s in sizes)
        t_s, h_s, w_s = (torch.tensor(s) for s in sizes)
        self.block_len = (t_s[:, None, None] * h_s[None, :, None] * w_s[None, None, :]).flatten()
        self.block_end = torch.cumsum(self.block_len, 0)
        self.block_start = self.block_end - self.block_len
        self.n_video = int(self.block_end[-1])
        self.n_tokens = self.n_video + self.n_tail

    @property
    def n_windows(self) -> int:
        return int(self.block_len.numel())

    def neighbours(self, window: int) -> list[int]:
        nt, nh, nw = self.grid
        rt, rh, rw = self.radius
        t, h, w = window // (nh * nw), (window // nw) % nh, window % nw
        return [
            kt * nh * nw + kh * nw + kw
            for kt in range(max(0, t - rt), min(nt, t + rt + 1))
            for kh in range(max(0, h - rh), min(nh, h + rh + 1))
            for kw in range(max(0, w - rw), min(nw, w + rw + 1))
        ]

    def video_order(self) -> torch.Tensor:
        """Raster (t, h, w) video index of each token in block order, as `_build_block_order`."""
        nums = self.patch_nums
        padded = tuple(math.ceil(n / b) * b for n, b in zip(nums, self.block_sizes))
        idx = torch.full(padded, -1, dtype=torch.int64)
        idx[: nums[0], : nums[1], : nums[2]] = torch.arange(math.prod(nums)).view(*nums)
        bt, bh, bw = self.block_sizes
        idx = idx.view(padded[0] // bt, bt, padded[1] // bh, bh, padded[2] // bw, bw).permute(0, 2, 4, 1, 3, 5)
        idx = idx.reshape(-1)
        return idx[idx >= 0]

    def window_keys(self, window: int) -> torch.Tensor:
        parts = [torch.arange(int(self.block_start[b]), int(self.block_end[b])) for b in self.neighbours(window)]
        parts.append(torch.arange(self.n_video, self.n_tokens))
        return torch.cat(parts)


def refiner_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    geometry: RefinerWindowGeometry,
    windows: list[int],
    with_tail_queries: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """q [Hq, S, D], k / v [Hkv, S, D] in the refiner's token order (GQA: q head i reads kv head i // (Hq / Hkv)).
    Returns (rows, output [Hq, len(rows), D]) for the given windows' queries and, optionally, the tail queries."""
    group = q.shape[0] // k.shape[0]
    k = k.repeat_interleave(group, dim=0).float()
    v = v.repeat_interleave(group, dim=0).float()
    rows, outs = [], []
    for w in windows:
        qr = torch.arange(int(geometry.block_start[w]), int(geometry.block_end[w]))
        kr = geometry.window_keys(w)
        outs.append(F.scaled_dot_product_attention(q[:, qr].float(), k[:, kr], v[:, kr], scale=scale))
        rows.append(qr)
    if with_tail_queries and geometry.n_tail:
        qr = torch.arange(geometry.n_video, geometry.n_tokens)
        outs.append(F.scaled_dot_product_attention(q[:, qr].float(), k, v, scale=scale))
        rows.append(qr)
    return torch.cat(rows), torch.cat(outs, dim=1)

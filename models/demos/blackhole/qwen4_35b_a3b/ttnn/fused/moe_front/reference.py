# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""moe_front host references: the exact router semantics the kernels implement, and the two output formats.

Router (one definition, matched by ``kernels/mf_topk8.h``):
  logits  bf16 [B, 256]            (the router matmul output, rounded to bf16 BEFORE the top-8)
  top-8   by bf16 value descending, ties -> lower expert id first (stable), -0 < +0
  scores  softmax in fp32 over the 8 selected logits, rounded to bf16
          (== softmax over 256 -> top-8 -> renormalise: the normaliser cancels)
Output formats (``fmt``):
  "stock"  idx uint16 [B, 8], scores bf16 [B, 8]            -> StockExperts routing_l1 shards / fast-reduce inputs
  "ids"    ids uint16 [1, 128] = [A, e_0 .. e_{A-1}] ascending LOCAL ids of the chip's expert slice (A >= 1; none active
           -> A = 1, expert 0 with zero scores) and scores bf16 [E_local, B] (row e = routing weight of each token on
           local expert e)   -> the b2-experts s10.4 streaming-expert format (future kernel, not used by the stock path)
"""

from __future__ import annotations

import torch

TOPK = 8


def bf16_bits(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF


def order_key(x: torch.Tensor) -> torch.Tensor:
    """bf16 -> 16-bit unsigned key in float order (same transform as mf::bf16_key)."""
    b = bf16_bits(x)
    s = torch.where((b & 0x8000) != 0, torch.full_like(b, 0xFFFF), torch.zeros_like(b))
    return (b ^ (s | 0x8000)) & 0xFFFF


def router_top8(logits: torch.Tensor):
    """logits [B, E] -> (ids int64 [B, 8], scores bf16 [B, 8]) sorted value desc, ties lower id."""
    lg = logits.to(torch.bfloat16)
    key = order_key(lg).to(torch.int64)
    e = lg.shape[-1]
    # stable: sort by (key desc, id asc) == descending sort of key*E + (E-1-id)
    comp = key * e + (e - 1 - torch.arange(e))
    ids = torch.topk(comp, TOPK, dim=-1).indices
    vals = torch.gather(lg, -1, ids).float()
    scores = torch.softmax(vals, dim=-1).to(torch.bfloat16)
    return ids, scores


def token_source_rows(live_tokens: int, tokens: int = 32) -> list[int]:
    """The logit row token ``c`` routes by (``src_row`` of ``kernels/mf_worker_weights.cpp``): ``c``, or row 0 for the dead-row fold (``c >= live_tokens``).
    ``idx`` / ``scores`` slot ``c`` is written either way."""
    return [c if (live_tokens >= tokens or c < live_tokens) else 0 for c in range(tokens)]


def stock_format(ids: torch.Tensor, scores: torch.Tensor):
    """-> (idx uint16-as-int32 [B, 8], scores bf16 [B, 8]) exactly what the stock moe_compute routing consumes."""
    return ids.to(torch.int32), scores


def stream_routing(local_lo: int, local_experts: int, idx: torch.Tensor, scores: torch.Tensor):
    """Copy of b2-experts ``experts_stream.stream_routing`` (the consumer's reference): idx [T, k] global expert ids,
    scores [T, k] bf16 -> (ids int32 [1, 128], S bf16 [E_local, T]); ids[0] = A >= 1, ids[1..A] = active local experts
    ascending (none: A = 1, expert 0, zero scores); S[e, t] = routing weight of token t on local expert e (0 if unpicked).
    """
    T = idx.shape[0]
    S = torch.zeros(local_experts, T, dtype=torch.float32)
    for t in range(T):
        for k in range(idx.shape[1]):
            e = int(idx[t, k]) - local_lo
            if 0 <= e < local_experts:
                S[e, t] += float(scores[t, k])
    active = [e for e in range(local_experts) if bool((S[e] != 0).any())] or [0]
    ids = torch.zeros(1, 128, dtype=torch.int32)
    ids[0, 0] = len(active)
    ids[0, 1 : 1 + len(active)] = torch.tensor(active, dtype=torch.int32)
    return ids, S.to(torch.bfloat16)

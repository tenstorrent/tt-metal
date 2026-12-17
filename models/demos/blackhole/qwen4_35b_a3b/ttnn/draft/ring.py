# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: the draft's sliding-window KV ring (DFLASH2_PLAN.md 2.3) as integer arithmetic + a host reference. No ttnn import.

Layout: per (layer, lane, KV head) a ring of ``RS = window + 32 = 2080`` slots x ``hd`` (K and V), slot of absolute position q = ``q mod RS``.
Two writers, one reader:

* D5 (context append, after a verify round): the W = 8 fused-tap rows of lane u (positions p_u .. p_u + 7) are written to slots (p_u + j) mod RS,
  and the lane's length advances by ADV (a + 1 verified rows). Rows j >= ADV are garbage (taps of rejected drafts) and are NEVER visible:
  they sit at positions >= the next anchor and the next round overwrites them before anything can see them (below).
* D6 (draft block of anchor p' = p + ADV): the 8 block rows' own K/V are written IN PLACE at slots (p' + i) mod RS before the layer's attention, so
  ONE attention over the ring (``vis_mask``) replaces "ring keys ++ block keys". Safe because the slot of position p' + i holds position
  p' + i - RS (< p' - 2048: outside every window) or garbage; the next D5 rewrites p' .. p' + 7 with verified rows. Nothing speculative survives a
  round: the only state that "rolls back" is the length counter (= the anchor position, ``p``).

``vis_mask(p, rows)`` is the whole visibility rule: slot s holds absolute position ``pos(s) = p + rows - 1 - ((p + rows - 1 - s) mod RS)`` (the
unique position == s mod RS in (p + rows - 1 - RS, p + rows - 1]); block row i (position p + i) sees it iff ``0 <= p + i - pos(s) < window`` and
``pos(s) >= 0``. This is exactly SGLang's "context keys of positions < p inside the window + causal in-block keys" (``g0/eval_al.Draft._attn``).
"""

from __future__ import annotations

import numpy as np
import torch

NEG = (
    -3.0e4
)  # additive mask: exp(NEG - max) underflows to exactly 0 in bf16 / fp32; a whole masked row is impossible (a row always sees itself)


def slot(pos, rs: int):
    return np.asarray(pos, dtype=np.int64) % rs


def slot_positions(p: int, rows: int, rs: int) -> np.ndarray:
    """[rs] absolute position held by each slot when the anchor is p and the block's ``rows`` rows (positions p .. p + rows - 1) are written."""
    top = p + rows - 1
    s = np.arange(rs, dtype=np.int64)
    return top - ((top - s) % rs)


def vis_mask(p: int, rows: int, rs: int, window: int, lo: int = 0) -> np.ndarray:
    """[rows, rs] bool: block row i (position p + i) sees slot s. ``lo``: the first position the lane's ring holds keys for (0 = a ring filled from the start or restored from a record; P = a COLD lane that
    starts generating at position P with no context window: positions below ``lo`` are invisible, not zero keys)."""
    pos = slot_positions(p, rows, rs)
    d = (p + np.arange(rows, dtype=np.int64))[:, None] - pos[None, :]
    return (d >= 0) & (d < window) & (pos[None, :] >= max(0, int(lo)))


def additive_mask(
    p_lanes, rows: int, rs: int, window: int, heads: int = 1, dtype=torch.bfloat16, lo=None
) -> torch.Tensor:
    """[lanes, heads * rows, rs] additive mask (0 / NEG), rows ordered (head, row): the layout of the per-lane score matrix Q_u [heads * rows, hd] K_u^T. ``lo`` [lanes]: first valid position per lane."""
    out = np.zeros((len(p_lanes), heads * rows, rs), dtype=np.float32)
    for u, p in enumerate(p_lanes):
        m = np.where(vis_mask(int(p), rows, rs, window, 0 if lo is None else int(lo[u])), 0.0, NEG).astype(np.float32)
        out[u] = np.tile(m, (heads, 1))
    return torch.from_numpy(out).to(dtype)


def additive_mask_fast(
    p_lanes, rows: int, rs: int, window: int, heads: int = 1, dtype=torch.bfloat16, lo=None
) -> torch.Tensor:
    """``additive_mask`` for every lane at once, bit-equal (the 0 / NEG bf16 bit patterns are written directly: no float32 [lanes, heads * rows, rs] intermediate, no float -> bf16 conversion; D-749 R-T1 host trim).
    Other dtypes fall back to ``additive_mask``."""
    if dtype != torch.bfloat16:
        return additive_mask(p_lanes, rows, rs, window, heads=heads, dtype=dtype, lo=lo)
    p = np.asarray([int(x) for x in p_lanes], dtype=np.int64)
    lo_ = np.zeros_like(p) if lo is None else np.maximum(np.asarray([int(x) for x in lo], dtype=np.int64), 0)
    top = p + rows - 1
    s = np.arange(rs, dtype=np.int64)
    pos = top[:, None] - ((top[:, None] - s[None, :]) % rs)  # [lanes, rs] absolute position held by each slot
    d = (p[:, None, None] + np.arange(rows, dtype=np.int64)[None, :, None]) - pos[:, None, :]  # [lanes, rows, rs]
    vis = (d >= 0) & (d < window) & (pos[:, None, :] >= lo_[:, None, None])
    neg_bits = int(torch.tensor(NEG).to(torch.bfloat16).view(torch.int16).item())
    bits = np.where(
        vis, np.int16(0), np.int16(neg_bits)
    )  # rows ordered (head, row): the lane's [rows, rs] block tiled over the heads
    return torch.from_numpy(np.ascontiguousarray(np.tile(bits, (1, heads, 1)))).view(torch.bfloat16)


def rope_rows(pos, hd: int, theta: float, dtype=torch.bfloat16):
    """cos, sin [rows, hd] (neox layout: the half-dim table duplicated), fp32 table values rounded to ``dtype``; the host builds them per round
    (positions reach 1M: a device-side sin / cos of an fp32 angle that large is not accurate, a table gather is a phase-2 item).
    """
    pos = torch.as_tensor(np.asarray(pos), dtype=torch.float32)
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    ang = pos[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    return cos.to(dtype), sin.to(dtype)


class HostRing:
    """Reference ring for ONE rank: K, V [layers, lanes, rs, kv_heads, hd] + the per-lane anchor ``p`` (= tokens appended = length counter).

    ``append(lane, p, k, v, adv)`` = D5: writes all ``k.shape[0]`` rows at slots (p + j) mod rs, then ``p = p + adv``.
    ``write_block`` = D6's in-place block K/V write (does not move ``p``)."""

    def __init__(self, layers, lanes, rs, kv_heads, hd, dtype=torch.bfloat16):
        self.rs, self.lanes = rs, lanes
        self.K = torch.zeros(layers, lanes, rs, kv_heads, hd, dtype=dtype)
        self.V = torch.zeros_like(self.K)
        self.p = [0] * lanes

    def write(self, layer, lane, pos, k, v):
        s = torch.as_tensor(slot(pos, self.rs))
        self.K[layer, lane, s], self.V[layer, lane, s] = k.to(self.K.dtype), v.to(self.V.dtype)

    def append(self, lane, p, ks, vs, adv):
        """ks / vs: per layer [rows, kv_heads, hd] for positions p .. p + rows - 1."""
        assert p == self.p[lane], f"lane {lane}: append at {p} but the length counter is {self.p[lane]}"
        for l, (k, v) in enumerate(zip(ks, vs)):
            self.write(l, lane, p + np.arange(k.shape[0]), k, v)
        self.p[lane] = p + adv

    def reset(self, lane=None):
        for u in range(self.lanes) if lane is None else [lane]:
            self.K[:, u] = 0
            self.V[:, u] = 0
            self.p[u] = 0

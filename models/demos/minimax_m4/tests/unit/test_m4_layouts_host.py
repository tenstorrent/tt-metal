# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: prefill's device channel orders (tt/weights.py) are the P/D byte contract. No device.

latent: logical [rope64 split-half | V192] -> device [V192 | rope64 interleaved pairs] (decode reads the same rows).
index keys / queries: logical split-half -> decode's rotary_permutation (rope pairs leading).
These are what the KV migration copies byte-for-byte, so they must stay equal to decode's permutation.
"""

from __future__ import annotations

import torch

from models.demos.minimax_m4.reference import golden
from models.demos.minimax_m4.tt.weights import index_perm, latent_perm


def _is_perm(p, n):
    return sorted(p.tolist()) == list(range(n))


def test_latent_perm_is_v_first_then_decode_pairs():
    cfg = golden.load_config()
    p = latent_perm(cfg.head_dim, cfg.rotary_dim)
    assert _is_perm(p, cfg.head_dim)
    v = cfg.head_dim - cfg.rotary_dim
    assert torch.equal(p[:v], torch.arange(cfg.rotary_dim, cfg.head_dim)), "device latent must lead with V"
    # the rope tail is decode's pair order
    assert torch.equal(p[v:], golden.rotary_permutation(cfg.rotary_dim, cfg.rotary_dim))
    # sparse_sdpa reads V as the leading v_head_dim columns
    assert v == cfg.v_head_dim


def test_index_perm_is_decode_rotary_permutation():
    cfg = golden.load_config()
    p = index_perm(cfg.idx_dim, cfg.idx_rotary_dim)
    assert _is_perm(p, cfg.idx_dim)
    assert torch.equal(p, golden.rotary_permutation(cfg.idx_dim, cfg.idx_rotary_dim))
    x = torch.randn(5, cfg.idx_dim)
    assert torch.equal(x[:, p], golden.device_order(x, cfg.idx_rotary_dim))


def test_pair_rope_equals_split_half_rope():
    """RoPE in pair order on device (x*cos + (x@R)*sin, R the adjacent-pair rotation) == the reference's split-half
    RoPE followed by the permutation: why prefill and decode can use the interleaved layout."""
    cfg = golden.load_config()
    r = cfg.idx_rotary_dim
    x = torch.randn(7, cfg.idx_dim, dtype=torch.float64)
    cos, sin = golden.rope_cos_sin(cfg, r, torch.arange(7))
    ref = golden.rope_split_half(x, cos.double(), sin.double(), r)
    p = golden.rotary_permutation(cfg.idx_dim, r)
    xp = x[:, p]
    c2 = cos.double().repeat_interleave(2, -1)
    s2 = sin.double().repeat_interleave(2, -1)
    rot = torch.zeros_like(xp[:, :r])
    rot[:, 0::2], rot[:, 1::2] = -xp[:, 1:r:2], xp[:, 0:r:2]
    dev = torch.cat((xp[:, :r] * c2 + rot * s2, xp[:, r:]), -1)
    assert torch.allclose(dev, ref[:, p], atol=1e-12)


def test_inverse_round_trip():
    cfg = golden.load_config()
    p = latent_perm(cfg.head_dim, cfg.rotary_dim)
    x = torch.randn(3, cfg.head_dim)
    assert torch.equal(x[:, p][:, torch.argsort(p)], x)

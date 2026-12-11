# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-side weights of the QSA prefill (tt/qsa_prefill.py); no ttnn import (usable without opening the boards)."""

from __future__ import annotations

import os

import torch

NCHIP = 4
# per-chip projection columns: q (4 heads x 256) | gate (4 x 256) | k | v (KV head c // 2) | q_idx (4 x 128) | k_idx
C_Q, C_G, C_K, C_V, C_IQ, C_IK, C_END = 0, 1024, 2048, 2304, 2560, 3072, 3200
from models.autoports.qwen_qwen4_35b_a3b.reference.common import cache_dir as _cache_dir  # noqa: E402

DEFAULT_CACHE = _cache_dir("qsa_prefill", "/home/ubuntu/bringup/cache/qsa_prefill")


def host_weights(L: int, ckpt=None, cache_dir: str = DEFAULT_CACHE) -> dict:
    """per-chip host weights of QSA layer L: proj [4, 2048, 3200] bf16 (x @ proj), o [4, 1024, 2048] bf16, norms fp32
    (cached as cache_dir/layer_LL.pt)"""
    path = os.path.join(cache_dir, f"layer_{L:02d}.pt")
    if os.path.exists(path):
        return torch.load(path)
    if ckpt is None:
        from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint

        ckpt = Checkpoint()
    p = f"layers.{L}.self_attn."
    qp = ckpt.text(p + "q_proj.weight")  # [8192, 2048]: head h rows 512 h: q (256) | gate (256)
    kp = ckpt.text(p + "k_proj.weight")  # [512, 2048]
    vp = ckpt.text(p + "v_proj.weight")
    ip = ckpt.text(p + "indexer.index_qk_proj.weight")  # [640, 2048]
    op = ckpt.text(p + "o_proj.weight")  # [2048, 4096]
    proj, o = [], []
    for c in range(NCHIP):
        hs = range(4 * c, 4 * c + 4)
        kvh = c // 2
        rows = torch.cat(
            [qp[512 * h : 512 * h + 256] for h in hs]
            + [qp[512 * h + 256 : 512 * h + 512] for h in hs]
            + [kp[256 * kvh : 256 * kvh + 256], vp[256 * kvh : 256 * kvh + 256], ip]
        )
        assert rows.shape == (C_END, 2048)
        proj.append(rows.t().contiguous().to(torch.bfloat16))
        o.append(op[:, 1024 * c : 1024 * c + 1024].t().contiguous().to(torch.bfloat16))
    w = dict(
        proj=torch.stack(proj),
        o=torch.stack(o),
        q_norm=ckpt.text(p + "q_norm.weight"),
        k_norm=ckpt.text(p + "k_norm.weight"),
        iq_norm=ckpt.text(p + "indexer.q_layernorm.weight"),
        ik_norm=ckpt.text(p + "indexer.k_layernorm.weight"),
    )
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(w, path + ".tmp")
    os.replace(path + ".tmp", path)
    return w


def random_host_weights(seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc)  # noqa: E731
    proj = r(NCHIP, 2048, C_END, sc=2048**-0.5)
    proj[1:, :, C_IQ:] = proj[0, :, C_IQ:]  # the indexer is replicated (as in the checkpoint): one selection per call
    proj[1::2, :, C_K:C_IQ] = proj[0::2, :, C_K:C_IQ]  # chips 2k, 2k + 1 hold the same KV head (as the checkpoint)
    return dict(
        proj=proj.bfloat16(),
        o=r(NCHIP, 1024, 2048, sc=1024**-0.5).bfloat16(),
        q_norm=r(256, sc=0.3),
        k_norm=r(256, sc=0.3),
        iq_norm=r(128, sc=0.3),
        ik_norm=r(128, sc=0.3),
    )

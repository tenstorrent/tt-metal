# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The routed experts' weights as the stream reads them: each chip's own experts, sliced per group core, in DRAM."""

import torch

from models.demos.weight_streaming.common import interleave_gu
from models.demos.weight_streaming.config import GroupConfig


def slice_layout(cfg: GroupConfig, CHT, wg, wu, wd):
    """A chip's own experts (wg / wu [E, H, I], wd [E, I, H]) as the stream's DRAM copy: per expert e and group core j
    = 10 c + r the core's slice - its K-split gate/up part (K tiles [KSL r, KSL (r + 1)) x interleaved gate / up
    columns [20 c, 20 c + 20), KSL = KT / 10), then its down columns [DCOLS j, DCOLS (j + 1)) - in CHT-tile chunks
    q = (e GC + j) NCH + u, chunk q stored as pages (q // 8) CHT 8 + q % 8 + 8 k (k < CHT): CHT consecutive tiles of
    one DRAM bank (one read a chunk). Returns a [pages * 32, 32] torch tensor (tile layout rows)."""
    E, KT, KTD, DC, P, HT = wg.shape[0], cfg.KT, cfg.PAIRS, cfg.DCOLS, cfg.PAIRS, cfg.HT
    tiles = []
    for e in range(E):
        gu = interleave_gu(wg[e], wu[e]).reshape(KT, 32, 2 * P, 32).permute(0, 2, 1, 3)  # [KT, 2P, 32, 32]
        dn = wd[e].reshape(KTD, 32, HT, 32).permute(0, 2, 1, 3)  # [KTD, HT, 32, 32]
        for j in range(cfg.GC):
            ksl, half = KT // 10, cfg.GC // 2
            c, r = j // half, j % half
            tiles.append(gu[ksl * r : ksl * (r + 1), 2 * half * c : 2 * half * (c + 1)].reshape(-1, 32, 32))
            tiles.append(dn[:, DC * j : DC * (j + 1)].reshape(-1, 32, 32))
    t = torch.cat(tiles, 0)  # slice-major: [E GC WTOT, 32, 32]
    nq = t.shape[0] // CHT
    nq_pad = -(-nq // 8) * 8
    t = torch.cat([t, torch.zeros((nq_pad - nq) * CHT, 32, 32)], 0).reshape(nq_pad, CHT, 32, 32)
    q = torch.arange(nq_pad)
    pages = ((q // 8) * CHT * 8 + q % 8).unsqueeze(1) + 8 * torch.arange(CHT).unsqueeze(0)  # [nq, CHT]
    out = torch.empty(nq_pad * CHT, 32, 32)
    out[pages.flatten()] = t.reshape(-1, 32, 32)
    return out.reshape(-1, 32)

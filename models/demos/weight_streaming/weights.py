# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The routed experts' weights as the stream reads them: each chip's own experts, sliced per group core, in DRAM."""

import torch

from models.demos.weight_streaming.common import interleave_gu
from models.demos.weight_streaming.config import GroupConfig


def slice_packets(cfg: GroupConfig, CHT, j):
    """(gate/up packets, packets) of group core j's slice: its K tiles x its gate/up columns, then PAIRS x its down
    columns, each part padded to whole CHT-tile packets (GroupConfig.slice_tiles)."""
    _, gu, _, dn = cfg.slice_tiles(j, CHT)
    return gu // CHT, (gu + dn) // CHT


def chunk_base(cfg: GroupConfig, CHT):
    """([core j's first chunk within an expert], chunks an expert): an expert's chunks are its cores' slices in order."""
    out, acc = [], 0
    for j in range(cfg.GC):
        out.append(acc)
        acc += slice_packets(cfg, CHT, j)[1]
    return out, acc


def slice_layout(cfg: GroupConfig, CHT, wg, wu, wd):
    """A chip's own experts (wg / wu [E, H, I], wd [E, I, H]) as the stream's DRAM copy: per expert e and group core j
    = 5 c + r the core's slice - its gate/up part (K tiles [K0, K0 + KSL) of its row x the interleaved gate / up columns
    [8 c, 8 c + 8) of its column's 4 pairs), then its down columns [DS, DS + DC) - in CHT-tile chunks q = e PKE + CH0_j +
    u (chunk_base), chunk q stored as pages (q // 8) CHT 8 + q % 8 + 8 k (k < CHT): CHT consecutive tiles of one DRAM
    bank (one read a chunk). Returns a [pages * 32, 32] torch tensor (tile layout rows)."""
    E, KT, KTD, HT, P = wg.shape[0], cfg.KT, cfg.PAIRS, cfg.HT, cfg.PAIRS
    tiles = []
    for e in range(E):
        gu = interleave_gu(wg[e], wu[e]).reshape(KT, 32, 2 * P, 32).permute(0, 2, 1, 3)  # [KT, 2P, 32, 32]
        dn = wd[e].reshape(KTD, 32, HT, 32).permute(0, 2, 1, 3)  # [KTD, HT, 32, 32]
        for j in range(cfg.GC):
            c, _, k0, ksl, ds, dc, _ = cfg.core_geom(j)
            g0, ng = cfg.gu_cols(j)
            ngu, ngu_p, ndn, ndn_p = cfg.slice_tiles(j, CHT)
            tiles.append(gu[k0 : k0 + ksl, g0 : g0 + ng].reshape(-1, 32, 32))
            tiles.append(torch.zeros(ngu_p - ngu, 32, 32))
            tiles.append(dn[:, ds : ds + dc].reshape(-1, 32, 32))
            tiles.append(torch.zeros(ndn_p - ndn, 32, 32))
    t = torch.cat(tiles, 0)
    nq = t.shape[0] // CHT
    assert nq * CHT == t.shape[0]
    nq_pad = -(-nq // 8) * 8
    t = torch.cat([t, torch.zeros((nq_pad - nq) * CHT, 32, 32)], 0).reshape(nq_pad, CHT, 32, 32)
    q = torch.arange(nq_pad)
    pages = ((q // 8) * CHT * 8 + q % 8).unsqueeze(1) + 8 * torch.arange(CHT).unsqueeze(0)  # [nq, CHT]
    out = torch.empty(nq_pad * CHT, 32, 32)
    out[pages.flatten()] = t.reshape(-1, 32, 32)
    return out.reshape(-1, 32)

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host side of the GDN stage's compact layouts (kernels/stages/gdn_common.hpp): conv records, head constants. No ttnn
import (host checks run without the boards)."""

from __future__ import annotations

import torch

from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as R

NH, D = 8, 128
REC_WORDS = 1152
HC_WORDS = 2048
TAB_WORDS = 256  # reader scatter table (uint32 pairs of 16-bit VEC word offsets), appended to each head row


# ---------------------------------------------------------------- compact layouts (gdn_common.hpp)
def plane_off(p, t):
    return (p >> 3) * 256 + (((p & 7) >> 1) * 4 + (t >> 3)) * 16 + 2 * (t & 7) + (p & 1)


def word(p, t):
    """fp32 word of plane p (any number of consecutive tiles), lane t."""
    return (p // 32) * 1024 + plane_off(p % 32, t)


def key_idx(base):
    r = torch.arange(128)
    return torch.tensor([word(base + int(i) // 32, 8 * (int(i) % 4) + (int(i) // 4) % 8) for i in r])


def val_idx(base):
    j = torch.arange(128)
    return torch.tensor(
        [word(base + int(i) // 32, 8 * (2 * ((int(i) // 16) % 2) + int(i) % 2) + (int(i) // 2) % 8) for i in j]
    )


def lanes(p):
    return torch.tensor([word(p, t) for t in range(32)])


def _group_idx(g, base):
    return key_idx(base) if g < 2 else val_idx(base)


def _channels(h, g):
    """local conv channels (0..2047) of group g (q 0, k 1, v 2) used by v-head h."""
    if g == 0:
        return R.Q0 + 128 * (h // 2) + torch.arange(128)
    if g == 1:
        return R.K0 + 128 * (h // 2) + torch.arange(128)
    return R.V0 + 128 * h + torch.arange(128)


def conv_to_records(conv: torch.Tensor) -> torch.Tensor:
    """conv [B, 2048, 3] (oldest first) -> records [B * 8, 1152] fp32."""
    B = conv.shape[0]
    rec = torch.zeros(B, NH, REC_WORDS)
    for h in range(NH):
        for s in range(3):
            for g in range(3):
                rec[:, h, _group_idx(g, 12 * s + 4 * g)] = conv[:, _channels(h, g), s].float()
    return rec.reshape(B * NH, REC_WORDS)


def records_to_conv(rec: torch.Tensor, B: int, check: bool = True) -> torch.Tensor:
    """records [B * 8, 1152] -> conv [B, 2048, 3] (q / k from even heads; check: odd heads agree)."""
    rec = rec.reshape(B, NH, REC_WORDS).float()
    conv = torch.zeros(B, 2048, 3)
    for h in range(NH):
        for s in range(3):
            for g in range(3):
                vals = rec[:, h, _group_idx(g, 12 * s + 4 * g)]
                if g < 2 and h % 2 == 1:
                    if check:
                        assert torch.equal(vals, conv[:, _channels(h, g), s]), ("duplicated q/k record", h, s, g)
                    continue
                conv[:, _channels(h, g), s] = vals
    return conv


def scatter_table() -> torch.Tensor:
    """[256] int64: entry k = off(2k) | off(2k + 1) << 16, off(v) = VEC word of in_proj value v = 128 s + r of segment s
    (q, k: key layout at planes 0 / 4; v, z: u-layout at planes 12 / 16)."""
    offs = torch.cat([key_idx(0), key_idx(4), val_idx(12), val_idx(16)]).to(torch.int64)
    return offs[0::2] | (offs[1::2] << 16)


# in_proj column permutation for the scatter-free reader (IN_PERM = 1): within each 128-column segment (q, k of each
# k-head; v, z of each v-head) chunk j (16 columns) holds VEC row (plane pair base + 2 (j / 4), lane row j % 4) in word
# order, so the reader DMAs fp32 row chunks of 64 B straight into the VEC tile (gdn.hpp)
SEG_BASE = {"q": 0, "k": 4, "v": 12, "z": 16}  # VEC planes (gdn_common.hpp VQ, VK, VV, VGO)


def segment_perm(kind: str) -> torch.Tensor:
    """[128]: position 16 j + w of the permuted segment holds original value perm[16 j + w]."""
    base = SEG_BASE[kind]
    idx = key_idx(base) if kind in ("q", "k") else val_idx(base)
    inv = {int(o): r for r, o in enumerate(idx)}
    out = []
    for j in range(8):
        for w in range(16):
            out.append(inv[plane_off(base + 2 * (j // 4) + (w & 1), 8 * (j % 4) + (w >> 1))])
    return torch.tensor(out)


def in_proj_perm() -> torch.Tensor:
    """[3088] column permutation of the per-chip in_proj output (q 512 | k 512 | v 1024 | z 1024 | a 8 | b 8): new
    column i = old column perm[i] (apply as w_in[:, perm] / x[:, perm]); a | b unchanged."""
    perm = torch.arange(R.WIDTH)
    for kind, c0, n in (("q", 0, 4), ("k", 512, 4), ("v", 1024, 8), ("z", 2048, 8)):
        sp = segment_perm(kind)
        for m in range(n):
            perm[c0 + 128 * m : c0 + 128 * (m + 1)] = c0 + 128 * m + sp
    return perm


def vec_dst_word(seg: int, j: int) -> int:
    """VEC word of chunk j of segment seg (0 q, 1 k, 2 v, 3 z) in the permuted layout (gdn.hpp gdn::perm_dst)."""
    base = (0, 4, 12, 16)[seg]
    return plane_off(base + 2 * (j // 4), 8 * (j % 4))


def head_constants(conv_w, A_log, dt_bias, norm_w) -> torch.Tensor:
    """-> [8, 2048 + 256] fp32 words: per head the 2 constant tiles (planes 64..127 of DST, local planes 0..63), then
    the reader's scatter table (int bits)."""
    hc = torch.zeros(NH, HC_WORDS)
    nega = -torch.exp(A_log.float())
    for h in range(NH):
        hc[h, val_idx(0)] = norm_w.float()
        hc[h, lanes(4)] = nega[h]
        hc[h, lanes(5)] = dt_bias.float()[h]
        for j in range(4):
            for g in range(3):
                hc[h, _group_idx(g, 8 + 12 * j + 4 * g)] = conv_w[_channels(h, g), j].float()
    tab = scatter_table().to(torch.int32).view(torch.float32)
    return torch.cat([hc, tab[None].expand(NH, -1)], dim=1)

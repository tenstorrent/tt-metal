# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Tenstorrent block floating point on CPU, as tt_metal/impl/data_format/blockfloat_common.cpp packs it.

16 consecutive elements of a face row share the largest exponent; magnitudes are rounded half-to-even to ``bits``
bits (7: bfp8, 3: bfp4) below it and clamped at 2^bits - 1 (no carry into the exponent).
"""

import torch


def bfp(w, bits, axis=-1, mse=False, blk=512):
    """axis: the dimension (0 or -1) the blocks of 16 run along. mse: per block, the better by squared error of the
    packer's exponent and one lower (which clips the largest elements)."""
    if w.dim() == 2 and w.shape[0] > blk:  # by rows, to stay in cache
        out = w.new_empty(w.shape)
        for a in range(0, w.shape[0], blk):
            out[a : a + blk] = bfp(w[a : a + blk], bits, axis, mse)
        return out
    if axis == 0 and w.dim() > 1:
        x, d = w.reshape(w.shape[0] // 16, 16, -1), 1
    else:
        x, d = w.reshape(*w.shape[:-1], -1, 16), -1
    top = x.abs().amax(d, keepdim=True)
    step = (top.view(torch.int32) & 0x7F800000).view(torch.float32) * 2.0 ** (1 - bits)  # 2^(shared exp + 1 - bits)
    lim = 2**bits - 1

    def rnd(step):
        inv = torch.where(step > 0, 1 / step, torch.zeros(()))
        return (x * inv).round_().clamp_(-lim, lim).mul_(step)

    y = rnd(step)
    if mse:
        z = rnd(step / 2)
        better = (z - x).pow(2).sum(d, keepdim=True) < (y - x).pow(2).sum(d, keepdim=True)
        y = torch.where(better, z, y)
    return y.reshape(w.shape)


def rel_err(w, q):
    return ((q - w).norm() / w.norm()).item()

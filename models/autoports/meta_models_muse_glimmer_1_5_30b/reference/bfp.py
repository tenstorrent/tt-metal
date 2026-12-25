# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Tenstorrent block floating point on CPU, as tt_metal/impl/data_format/blockfloat_common.cpp packs it.

16 consecutive elements of a face row share the largest exponent; magnitudes are rounded half-to-even to ``bits``
bits (7: bfp8, 3: bfp4) below it and clamped at 2^bits - 1 (no carry into the exponent).
"""

import torch


def bfp(w, bits, axis=-1, drop=0, mse=False):
    """axis: the dimension the blocks of 16 run along. drop: lower the shared exponent by this much (clips).
    mse: per block, the better of drop 0 and 1 by squared error."""
    x = w.float().movedim(axis, -1)
    shape = x.shape
    x = x.reshape(*shape[:-1], -1, 16)
    top = x.abs().amax(-1, keepdim=True)
    _, e = torch.frexp(top)  # top = m * 2^e, m in [0.5, 1): shared exponent e - 1, mantissa step 2^(e - bits)
    lim = 2**bits - 1

    def rnd(d):
        step = torch.ldexp(torch.ones_like(top), e - bits - d)
        return (x / step).round_().clamp_(-lim, lim).mul_(step)

    y = rnd(drop)
    if mse:
        z = rnd(1)
        better = (z - x).pow(2).sum(-1, keepdim=True) < (y - x).pow(2).sum(-1, keepdim=True)
        y = torch.where(better, z, y)
    return y.reshape(shape).movedim(-1, axis)


def rel_err(w, q):
    return ((q - w).norm() / w.norm()).item()

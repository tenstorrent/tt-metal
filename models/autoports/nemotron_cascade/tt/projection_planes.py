# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Split a dense [rank,K,N] checkpoint matrix into two lossless BF16 planes."""

import torch


def planes(weight):
    ranks, k, n = weight.shape
    assert ranks == 4 and k in (1024, 2688) and n % 32 == 0 and weight.dtype == torch.bfloat16
    # Shared exponent along K. The rounded grid aligns all leading
    # significands for each eight-way product group. Keep the signed
    # remainder exactly. Each core loads pairs of consecutive K tiles.
    w = weight.float().reshape(ranks, k // 32, 4, 8, n)
    scale = torch.exp2(torch.frexp(w.abs().amax(dim=3, keepdim=True))[1].float() - 5)
    upper = (w / scale).round() * scale
    pair = torch.stack((upper, w - upper), dim=2).bfloat16()
    assert torch.equal(pair.float().sum(dim=2), w)
    return pair.reshape(ranks, 2 * k, n)

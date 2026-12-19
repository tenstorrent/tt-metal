# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic router formats. Suppress within-group rounding at the cost of redundant reads."""

import torch

from ..packing import column_tiles


def expand(matrix, planes, *, signs=False):
    if matrix.shape != (128, 2304) or planes not in (2, 4, 8):
        raise ValueError("Expected [128,2304] router and 2, 4 or 8 classes")
    packed = column_tiles(matrix)
    if not torch.equal(packed, packed.bfloat16().float()):
        raise ValueError("Expected BF16-exact router checkpoint")
    idx = torch.arange(2304) % planes
    mask = idx[None, :] == torch.arange(planes)[:, None]
    banks = (packed[:, None] * mask[None, :, :, None]).bfloat16()
    if signs:
        if planes != 8:
            raise ValueError("Signed router requires four pairs of K planes")
        banks[:, 2:4].neg_()
        banks[:, 6:8].neg_()
    return banks.flatten(0, 1)


def configure(net, checkpoint, planes, *, signs=False):
    """Replace only the diagnostic model's router banks before building any programs."""
    from ..decoder.weights import put

    if signs and planes != 8:
        raise ValueError("Signed router requires four pairs of K planes")
    if planes == 1:
        return
    for index, w in enumerate(net.weights):
        matrix = checkpoint.tensor(f"layers.{index}.mlp.gate.weight")
        w["router"] = put(net.mesh, expand(matrix, planes, signs=signs), tile=True)
        w["route_signs"] = signs
        w["route_planes"] = planes

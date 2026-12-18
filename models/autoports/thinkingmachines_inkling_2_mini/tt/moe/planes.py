# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic router formats. Suppress within-group rounding at the cost of redundant reads."""

import torch

from ..packing import column_tiles


def expand(matrix, planes):
    if matrix.shape != (128, 2304) or planes not in (2, 4, 8):
        raise ValueError("Expected [128,2304] router and 2, 4 or 8 classes")
    packed = column_tiles(matrix)
    if not torch.equal(packed, packed.bfloat16().float()):
        raise ValueError("Expected BF16-exact router checkpoint")
    idx = torch.arange(2304) % planes
    mask = idx[None, :] == torch.arange(planes)[:, None]
    return (packed[:, None] * mask[None, :, :, None]).bfloat16().flatten(0, 1)


def configure(net, checkpoint, planes):
    """Replace only the diagnostic model's router banks before building any programs."""
    from ..decoder.weights import put

    if planes == 1:
        return
    for index, w in enumerate(net.weights):
        matrix = checkpoint.tensor(f"layers.{index}.mlp.gate.weight")
        w["router"] = put(net.mesh, expand(matrix, planes), tile=True)
        w["route_planes"] = planes

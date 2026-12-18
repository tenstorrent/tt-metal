# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic for precision lost to within-cycle QKV reductions."""

import torch

from ..packing import projection


def expand_projection(packed, planes):
    if planes not in (2, 4, 8) or packed.shape != (70, 2304, 32):
        raise ValueError("Expected seventy 32-column projections and 2, 4 or 8 planes")
    weight = packed.bfloat16()
    if not torch.equal(weight.float(), packed):
        raise ValueError("Expected a BF16 checkpoint")
    result = weight.new_zeros((70, planes, 2304, 32))
    for lane in range(planes):
        result[:, lane, lane::planes] = weight[:, lane::planes]
    return result.flatten(0, 1)


def split_qkv(net, checkpoint, planes):
    """Only the first six visits use these physical weights."""
    if planes == 1:
        return
    import ttnn

    from .weights import put

    for i, w in enumerate(net.weights[:6]):
        params = checkpoint.layer(i, experts=None)
        qkv = [expand_projection(projection(params, r), planes) for r in range(4)]
        w["qkv"] = put(net.mesh, qkv, tile=True)
        w["controllers"] = w["qkv"]
        w["qkv_planes"] = planes
        ttnn.synchronize_device(net.mesh)

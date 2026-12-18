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


def validate_qkv(w, visit, split):
    """Reject partial layouts outside the subset used by their loader."""
    from ..roofline import VISITS

    n = w["qkv_planes"]
    if n not in (2, 4, 8) or not split:
        raise ValueError("Expected paired inputs and 2, 4 or 8 weight classes")
    if visit >= 6 and w.get("deep_qkv") != VISITS[visit]:
        raise ValueError("QKV layer was not prepared for the full-depth schedule")
    if 18 <= visit < 42 and w["controllers"] is w["qkv"]:
        raise ValueError("Refinement requires its own controller weights")
    return n


def split_qkv(net, checkpoint, planes, *, full_depth=False):
    """Expand the first six or all 24 physical matrices, retaining controllers."""
    if planes == 1:
        return
    import ttnn

    from .weights import put

    for i, w in enumerate(net.weights if full_depth else net.weights[:6]):
        params = checkpoint.layer(i, experts=None)
        qkv = [expand_projection(projection(params, r), planes) for r in range(4)]
        w["qkv"] = put(net.mesh, qkv, tile=True)
        if not 6 <= i < 18:
            w["controllers"] = w["qkv"]
        if full_depth:
            w["deep_qkv"] = i
        w["qkv_planes"] = planes
        ttnn.synchronize_device(net.mesh)

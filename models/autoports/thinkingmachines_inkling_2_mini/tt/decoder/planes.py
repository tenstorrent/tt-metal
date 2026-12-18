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


def validate_half(w, variant):
    if w.get("half_qkv", False) != ("INK_HALF_QKV" in variant):
        raise ValueError("The QKV weights and operand formats disagree")
    if "INK_HALF_QKV" in variant and not {"INK_LOCAL_QKV", "INK_LOW_QKV", "INK_STRIPE"}.issubset(variant):
        raise ValueError("Scaled binary16 requires two activation terms and local QKV masks")


def half_weights(packed):
    if not torch.equal(packed.bfloat16().float(), packed):
        raise ValueError("Expected BF16 checkpoint weights")
    scaled = packed * 32768.0
    normal = scaled.masked_fill(scaled.abs() < 2**-14, 0)
    words = normal.half()
    if not torch.equal(normal, words.float()) or not torch.isfinite(words).all():
        raise ValueError("Scaled QKV weights are out of range")
    return words.view(torch.bfloat16)


def split_qkv(net, checkpoint, planes, *, full_depth=False, half=False):
    """Expand the first six or all 24 physical matrices, retaining controllers."""
    if planes == 1 and not half:
        return
    if half and planes != 1:
        raise ValueError("Half weights are unexpanded")
    import ttnn

    from .weights import put

    for i, w in enumerate(net.weights if full_depth or half else net.weights[:6]):
        params = checkpoint.layer(i, experts=None)
        if half:
            qkv = [half_weights(projection(params, r)) for r in range(4)]
        else:
            qkv = [expand_projection(projection(params, r), planes) for r in range(4)]
        w["qkv"] = put(net.mesh, qkv, tile=True)
        if not 6 <= i < 18:
            w["controllers"] = w["qkv"]
        if half:
            w["half_qkv"] = True
            ttnn.synchronize_device(net.mesh)
            continue
        if full_depth:
            w["deep_qkv"] = i
        w["qkv_planes"] = planes
        ttnn.synchronize_device(net.mesh)

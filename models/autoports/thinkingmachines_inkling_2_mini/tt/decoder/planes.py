# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic for precision lost to within-cycle QKV reductions."""

import torch

from ..packing import output, projection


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


def signed_projection(packed):
    """The four accumulators index K modulo four, so odd groups are subtracted."""
    if packed.shape[-2:] != (2304, 32):
        raise ValueError("Expected column-tiled projection")
    # The reference loader returns FP32 even for exactly BF16 weights.
    # Keep the 2048-byte device page contract after changing signs.
    result = packed.to(dtype=torch.bfloat16, copy=True)
    if not torch.equal(result, packed):
        raise ValueError("Expected exactly BF16 projection coefficients")
    result[..., 1::2, :].neg_()
    return result


def validate_half(w, variant):
    if w.get("qkv_signs", False) != ("INK_QKV_SIGNS" in variant):
        raise ValueError("The QKV weights and accumulator signs disagree")
    if "INK_ALTERNATE_X" in variant:
        required = {
            "INK_HALF_QKV",
            "INK_SIX_QKV",
            "INK_LOW_QKV",
            "INK_QKV_SIGNS",
            "INK_STRIPE",
            "INK_RESIDENT",
            "INK_DENSE_POST",
            "INK_LIGHT_POST",
        }
        if not required.issubset(variant) or {"INK_LOCAL_QKV", "INK_LANE_QKV", "INK_HALF_MLP"}.intersection(variant):
            raise ValueError("Alternating inputs require the unmasked signed and scaled QKV product")
        return
    if "INK_QKV_SIGNS" in variant and not {"INK_LOCAL_QKV", "INK_LANE_QKV"}.issubset(variant):
        raise ValueError("Alternating signs require local QKV and four lane groups")
    if w.get("half_qkv", False) != ("INK_HALF_QKV" in variant):
        raise ValueError("The QKV weights and operand formats disagree")
    if "INK_HALF_QKV" in variant and not {"INK_LOCAL_QKV", "INK_LOW_QKV", "INK_STRIPE"}.issubset(variant):
        raise ValueError("Scaled binary16 requires two activation terms and local QKV masks")


def half_weights(packed, shift=15):
    if not torch.equal(packed.bfloat16().float(), packed):
        raise ValueError("Expected BF16 checkpoint weights")
    scaled = packed * (2.0**shift)
    normal = scaled.masked_fill(scaled.abs() < 2**-14, 0)
    words = normal.half()
    if not torch.equal(normal, words.float()) or not torch.isfinite(words).all():
        raise ValueError("Scaled projection weights are out of range")
    return words.view(torch.bfloat16)


def configure_output_layer(mesh, params, w, *, signs):
    from .weights import put

    matrices = []
    for rank in range(4):
        packed = output(params, rank)
        if signs and rank % 2:
            packed.neg_()
        matrices.append(half_weights(packed, shift=16))
    w["o"] = put(mesh, matrices, tile=True)
    w["half_wo"] = True


def configure_output(net, checkpoint):
    import ttnn

    for index, w in enumerate(net.weights):
        configure_output_layer(net.mesh, checkpoint.layer(index, experts=None), w, signs=net.signs)
        ttnn.synchronize_device(net.mesh)


def split_qkv(net, checkpoint, planes, *, full_depth=False, half=False, signs=False, half_wo=False):
    """Expand the first six or all 24 physical matrices, retaining controllers."""
    if half_wo:
        configure_output(net, checkpoint)
    if planes == 1 and not (half or signs):
        return
    if (half or signs) and planes != 1:
        raise ValueError("Signed and binary16 weights use unexpanded storage")
    import ttnn

    from .weights import put

    for i, w in enumerate(net.weights if full_depth or half or signs else net.weights[:6]):
        params = checkpoint.layer(i, experts=None)
        if signs:
            qkv = [signed_projection(projection(params, r)) for r in range(4)]
            w["qkv_signs"] = True
            if half:
                qkv = [half_weights(x) for x in qkv]
        elif half:
            qkv = [half_weights(projection(params, r)) for r in range(4)]
        else:
            qkv = [expand_projection(projection(params, r), planes) for r in range(4)]
        if not all(matrix.dtype == torch.bfloat16 for matrix in qkv):
            raise ValueError("Projection weight payloads must have two-byte elements")
        w["qkv"] = put(net.mesh, qkv, tile=True)
        if not 6 <= i < 18:
            w["controllers"] = w["qkv"]
        if half:
            w["half_qkv"] = True
        if signs or half:
            ttnn.synchronize_device(net.mesh)
            continue
        if full_depth:
            w["deep_qkv"] = i
        w["qkv_planes"] = planes
        ttnn.synchronize_device(net.mesh)

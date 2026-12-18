# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in WO and residual controller diagnostics for within-cycle dot-product rounding."""

import torch

from ..packing import output
from .packing import controller_weights


def _split(packed, planes):
    """Each contraction lane appears in exactly one pass per input vector."""
    if planes not in (2, 4, 8):
        raise ValueError("Expected 2, 4 or 8 planes")
    weight = packed.bfloat16()
    if not torch.equal(weight.float(), packed.float()):
        raise ValueError("Expected BF16-exact projection weights")
    result = weight.new_zeros((weight.shape[0], planes, *weight.shape[1:]))
    for lane in range(planes):
        result[:, lane, lane::planes] = weight[:, lane::planes]
    return result.flatten(0, 1)


def expand_output(packed, planes):
    if packed.shape != (72, 768, 32):
        raise ValueError("Expected the local WO columns")
    return _split(packed, planes)


def expand_controller(packed, planes):
    """Keep one contiguous stream for each down shard or three-column up block."""
    if packed.shape != (4 * 576, 32, 32):
        raise ValueError("Expected the four packed controllers")
    groups = packed.view(4, 576, 32, 32)
    down = _split(groups[:, :288].reshape(4 * 8, 36 * 32, 32), planes)
    # Each of the three columns has two K tiles. Every new column
    # starts at a multiple of eight, so the lane masks repeat exactly.
    up = _split(groups[:, 288:].reshape(4 * 24 * 2, 6 * 32, 32), planes)
    return torch.cat((down.view(4, -1, 32, 32), up.view(4, -1, 32, 32)), dim=1).flatten(0, 1)


def configure_layer(mesh, checkpoint, index, weights, planes):
    if planes == 1:
        return
    import ttnn

    from ..decoder.weights import put

    params = checkpoint.layer(index, experts=None)
    weights["o"] = put(mesh, [expand_output(output(params, rank), planes) for rank in range(4)], tile=True)
    weights["wo_planes"] = planes
    if 6 <= index < 18:
        weights["controllers"] = put(mesh, expand_controller(controller_weights(params), planes), tile=True)
        weights["ctrl_planes"] = planes
    ttnn.synchronize_device(mesh)


def configure(net, checkpoint, planes):
    """Replace only the diagnostic backbone's dense banks before constructing any programs."""
    if planes == 1:
        return
    for index, weights in enumerate(net.weights):
        configure_layer(net.mesh, checkpoint, index, weights, planes)


def controller_flag(weights, variant):
    n = weights["ctrl_planes"]
    if n not in (2, 4, 8) or tuple(weights["controllers"].shape) != (4 * 576 * n, 32, 32):
        raise ValueError("Unexpected controller plane bank")
    if not {"INK_TILED_PAIR", "INK_CORRECT_CTRL"}.issubset(variant):
        raise ValueError("Controller planes require both input terms in tiled order")
    return "INK_CTRL_PLANES", str(n)


def validate_local_output(weight, planes, corrected):
    import ttnn

    if not corrected or planes != 1 or weight.dtype != ttnn.bfloat16 or tuple(weight.shape) != (72, 768, 32):
        raise ValueError("Local WO masks require paired inputs and one dense BF16 rank shard")


def validate_local_controller(weights, variant):
    import ttnn

    weight = weights["controllers"]
    if "ctrl_planes" in weights or weight.dtype != ttnn.bfloat16 or tuple(weight.shape) != (4 * 576, 32, 32):
        raise ValueError("Local controller masks require the original BF16 bank")
    if not {"INK_TILED_PAIR", "INK_CORRECT_CTRL"}.issubset(variant):
        raise ValueError("Local controller masks require both input terms in tiled order")

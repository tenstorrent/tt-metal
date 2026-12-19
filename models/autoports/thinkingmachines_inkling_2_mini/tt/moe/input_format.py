# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exact FP16 encodings for W13 and router matrices, with paired normalized inputs."""

import torch
from safetensors.torch import load_file

from .planes import expand
from .scaled import scaled_artifact


def encode_weight(x, shift):
    """Opaque payload. Never round a coefficient or pass a subnormal to the unpacker."""
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("Expected contiguous BF16 weight tiles")
    out = torch.empty_like(x)
    inputs = x.view(-1).split(8 << 20)
    outputs = out.view(-1).split(8 << 20)
    for src, dst in zip(inputs, outputs, strict=True):
        scaled = src * (2.0**shift) if shift else src
        half = scaled.half()
        if not torch.equal(half.bfloat16(), scaled):
            raise ValueError("Weight does not round-trip through scaled binary16")
        if not torch.isfinite(half).all() or ((half.abs() < 2**-14) & (half != 0)).any():
            raise ValueError("Scaled weight out of normal range")
        dst.copy_(half.view(torch.bfloat16))
    return out


def adjust(factors, shift):
    """Undo the W13 exponent shift at the existing outer-scale multiply."""
    assert factors.dtype == torch.float32 and factors.shape == (32, 32)
    adjusted = factors.clone()
    adjusted[:16, :16:2] *= 2.0 ** (-shift)
    assert torch.equal(adjusted[:16, :16:2] * (2.0**shift), factors[:16, :16:2])
    return adjusted


def configure(net, checkpoint):
    import ttnn

    from ..decoder.weights import put

    if not net.scaled:
        raise ValueError("Scaled inner expert weights required")
    for index, w in enumerate(net.weights):
        if w.get("route_planes") != 8:
            raise ValueError("Expected eight router planes")
        params = load_file(scaled_artifact(checkpoint, index))
        shift = 0 if f"layers.{index}.mlp.experts.w13_weight_amax" in checkpoint.files else 8
        router = expand(checkpoint.tensor(f"layers.{index}.mlp.gate.weight"), 8)
        w["router"] = put(net.mesh, encode_weight(router.contiguous(), 16), tile=True)
        w["factors"] = put(net.mesh, adjust(params["factors"], shift), tile=True)
        w13 = encode_weight(params["w13"], shift)
        w["w13"] = put(net.mesh, list(w13.chunk(4)))
        w["half_mlp"] = True
        ttnn.synchronize_device(net.mesh)
        print("scaled expert bank", index, shift, flush=True)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure full and partial masking with fixed power-of-two scales on real inputs."""

import os
from pathlib import Path

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt import packing
from ..tt.layer import projection_probe
from ..tt.roofline import VISITS
from .products import compare
from .projection import upload


def half(x, shift):
    scaled = x * (2**shift)
    words = scaled.masked_fill(scaled.abs() < 2**-14, 0).half()
    assert torch.isfinite(words).all()
    return words


def measure(mesh, ckpt, visit):
    print("projection", visit, flush=True)
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    d = torch.load(golden / f"layer_{visit:02d}.pt", weights_only=True, map_location="cpu")
    w = ckpt.layer(VISITS[visit], experts=None)
    packed = torch.cat([packing.projection(w, r) for r in range(4)])
    x = torch.stack([d[k + "_input"] for k in "qkv"])
    assert torch.equal(packed.bfloat16().float(), packed)
    owners = torch.tensor([0] * 52 + [1] * 9 + [2] * 9).repeat(4)
    expected = x.double()[owners].bmm(packed.double())
    dst = ttnn.allocate_tensor_on_device(
        ttnn.Shape([70, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    def run(format_half):
        if format_half:
            high = half(x, 6)
            h = high.float() / 64
            low = half(x - h, 16)
            l = low.float() / 65536
            wt = half(packed, 15)
            a, b = 21, 31
            compare("weight", wt.float() / 32768, packed)
        else:
            high = x.bfloat16()
            h = high.float()
            low = (x - h).bfloat16()
            l = low.float()
            wt = packed.bfloat16()
            a = b = 0
        label = "scaled" if format_half else "base"
        compare(label + "_input", h + l, x)
        weight = upload(mesh, wt.view(torch.bfloat16), True)

        def dot(t, count):
            result = []
            for lane in range(count):
                masked = t.masked_fill(torch.arange(2304) % count != lane, 0)
                src = upload(mesh, masked.view(torch.bfloat16))
                desc = projection_probe(src, weight, dst, half=format_half)
                ttnn.generic_op([src, weight, dst], desc)
                result.append(torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(dst)]))
            return torch.stack(result).sum(dim=0)

        y = dot(high, 8) * (2.0**-a)
        for m in (1, 8):
            z = dot(low, m) * (2.0**-b)
            compare(f"{label}_{m}", y + z, expected)

    run(False)
    run(True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    checkpoint = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024)
    try:
        for v in (0, 5, 18, 47):
            measure(mesh, checkpoint, v)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

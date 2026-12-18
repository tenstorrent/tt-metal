# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-program projection diagnostic, 70 simultaneous output stripes per TP rank."""

import os
from pathlib import Path

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..tt import packing
from ..tt.layer import projection_probe
from ..tt.platform_probe import traced_us
from ..tt.roofline import VISITS


def upload(mesh, values, shard=False):
    mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh)
    host = ttnn.from_torch(values.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
    return ttnn.to_device(host, mesh)


def check(mesh, checkpoint, visit, goldens):
    saved = torch.load(goldens / f"layer_{visit:02}.pt", map_location="cpu", weights_only=True)
    w = checkpoint.layer(VISITS[visit], experts=None)
    packed = torch.cat([packing.projection(w, r) for r in range(4)])
    x = torch.stack([saved[p + "_input"] for p in "qkv"])
    weights = upload(mesh, packed, True)
    inputs = upload(mesh, x)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([70, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    desc = projection_probe(inputs, weights, out)
    us = traced_us(mesh, lambda: ttnn.generic_op([inputs, weights, out], desc))
    print("visit", visit, us, "us", "weight floor", packed.numel() * 2 / 4 / 512000, "us")
    device = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
    dense = device.transpose(1, 2).reshape(4, 32, -1)
    for name, lo, hi in (("q", 0, 24), ("k", 52, 60), ("v", 61, 69)):
        y = dense[:, :, lo * 32 : hi * 32].transpose(0, 1).reshape(32, -1)
        ref = saved[name + "_raw"].reshape(32, -1)
        gain = (y * ref).sum() / ref.square().sum()
        err = (y - ref).norm() / ref.norm()
        print(name, "relative", err.item(), "gain", gain.item())
        assert err < 0.01 and (gain - 1).abs() < 0.005
    selected = torch.tensor([0] * 52 + [1] * 9 + [2] * 9)
    ideal = x.bfloat16().float()[selected].repeat(4, 1, 1).bmm(packed)
    err = (device.view_as(ideal) - ideal).norm() / ideal.norm()
    print("all columns relative to bf16 inputs", err.item())
    assert err < 0.001


def main():
    torch.set_num_threads(4)
    root = Path(os.environ["TT_METAL_HOME"])
    checkpoint = Checkpoint(next((root.parent / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        for visit in (0, 5, 18, 23, 47):
            check(mesh, checkpoint, visit, golden)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()

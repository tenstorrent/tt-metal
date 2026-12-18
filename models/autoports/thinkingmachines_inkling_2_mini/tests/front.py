# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure fused residual-to-projection path against the FP32 teacher."""

import os
from pathlib import Path

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..tt import packing
from ..tt.layer import front_probe
from ..tt.platform_probe import traced_us
from ..tt.roofline import VISITS
from .projection import upload


def check(mesh, ckpt, visit, rows, golden):
    index = VISITS[visit]
    saved = torch.load(golden / f"layer_{visit:02}.pt", map_location="cpu", weights_only=True)
    w = ckpt.layer(index, experts=None)
    states = torch.cat([saved["blocks"][:rows], saved["input"][:rows, None]], dim=1).transpose(0, 1)
    n = states.size(0)
    q = ckpt.tensor(f"attn_res.attn_queries.{index-1}").view(-1, 2304) if index else torch.zeros(1, 2304)
    keys = ["attn_norm.weight"] if len(q) == 1 else [f"{s}_input_norm.weight" for s in "qkv"]
    params = torch.stack([v for qi, k in zip(q, keys) for v in (qi, w[k])])

    def row_major(x):
        return ttnn.from_torch(
            x.reshape(-1, 2304).contiguous(),
            dtype=ttnn.float32,
            device=mesh,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    a, b = row_major(states), row_major(params)
    weight = upload(mesh, torch.cat([packing.projection(w, r) for r in range(4)]), True)
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([70, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    desc = front_probe(mesh, a, b, weight, y, rows=rows, blocks=n, groups=len(q))
    print("visit", visit, "rows", rows, "blocks", n, "groups", len(q))
    us = traced_us(mesh, lambda: ttnn.generic_op([a, b, weight, y], desc))
    dense = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(y)]).transpose(1, 2).reshape(4, 32, -1)
    print("us", us)
    for name, lo, hi in (("q", 0, 24), ("k", 52, 60), ("v", 61, 69)):
        actual = dense[:, :rows, lo * 32 : hi * 32].transpose(0, 1).reshape(rows, -1)
        ref = saved[name + "_raw"][:rows].reshape(rows, -1)
        err = (actual - ref).norm() / ref.norm()
        gain = (actual * ref).sum() / ref.square().sum()
        print(name, "relative", err.item(), "gain", gain.item())
        assert err < 0.01 and (gain - 1).abs() < 0.005


if __name__ == "__main__":
    torch.set_num_threads(3)
    ckpt = Checkpoint(
        next(
            (Path(os.environ["TT_METAL_HOME"]).parent / "hf/hub").glob(
                "models--thinkingmachines--Inkling-2-Mini/snapshots/*"
            )
        )
    )
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        for visit in (0, 1, 5, 17, 42, 47):
            for rows in (1, 32):
                check(mesh, ckpt, visit, rows, golden)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

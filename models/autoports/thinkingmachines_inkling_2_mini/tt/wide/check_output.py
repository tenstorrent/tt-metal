# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure the projection and check all repeated rows against actual gated contexts."""

import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.weights import put
from ..packing import output
from ..platform_probe import traced_us
from .output import project


def check(mesh, ckpt, index, rows):
    g = torch.load(
        Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32" / f"layer_{index:02}.pt",
        weights_only=True,
        map_location="cpu",
    )
    w = ckpt.layer(index, experts=None)
    weight = put(mesh, [output(w, r).bfloat16() for r in range(4)], tile=True)
    xs = (g["context"].flatten(1) * g["gate"]).chunk(4, dim=1)
    x = put(mesh, [v.bfloat16().repeat(rows // 32, 1) for v in xs], tile=True)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, 2304]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    print("projection", index, rows)
    us = traced_us(mesh, lambda: project(mesh, x, weight, out), repeats=16)
    errors = []
    for shard, v, dev in zip(w["attn.wo_ud.weight"].chunk(4, dim=1), xs, ttnn.get_device_tensors(out)):
        y = ttnn.to_torch(dev).view(-1, 32, 2304)
        torch.testing.assert_close(y, y[:1].expand_as(y), atol=0, rtol=0)
        ref = v @ shard.T
        errors.append(float((y[0] - ref).norm() / ref.norm()))
    print("output_us", index, rows, round(us, 3), "relative", errors)
    assert max(errors) < 0.01


if __name__ == "__main__":
    torch.set_num_threads(2)
    ckpt = Checkpoint(CHECKPOINT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=33554432
    )
    try:
        for index in (0, 5):
            for rows in (32, 128, 288, 512, 2048):
                check(mesh, ckpt, index, rows)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

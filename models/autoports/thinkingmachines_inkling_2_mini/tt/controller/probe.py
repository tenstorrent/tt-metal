# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ..platform_probe import traced_us
from ..roofline import VISITS
from .packing import controller_weights, residual_params
from .program import probe_descriptor


def check(mesh, ckpt, golden, visit, rows, mlp):
    index = VISITS[visit]
    data = torch.load(golden / f"layer_{visit:02}.pt", weights_only=True, map_location="cpu")
    prior = 17 if visit < 30 else 29
    last = torch.load(golden / f"layer_{prior:02}.pt", weights_only=True, map_location="cpu")
    current = list(data["blocks"].unbind(1))
    if mlp and index % 6 == 0:
        current.append(data["input"])
    current.append(data["residual" if mlp else "input"])
    values = torch.stack([*current, last["blocks"][:, -1], last["output"]])[:, :rows].reshape(-1, 2304)
    w = ckpt.layer(index, experts=None)

    def put(x, tile=False):
        return ttnn.to_device(
            ttnn.from_torch(
                x.contiguous(),
                dtype=ttnn.bfloat16 if tile else ttnn.float32,
                layout=ttnn.TILE_LAYOUT if tile else ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
            mesh,
        )

    states = put(values)
    params = put(residual_params(ckpt, index, w))
    weight = put(controller_weights(w), True)
    ref = data["mlp_input"][None, :rows] if mlp else torch.stack([data[k + "_input"][:rows] for k in "qkv"])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows * len(ref), 2304]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    desc = probe_descriptor(mesh, states, params, weight, out, rows, len(current), mlp)
    print("controller", visit, rows, mlp)
    us = traced_us(mesh, lambda: ttnn.generic_op([states, params, weight, out], desc))
    for rank, dev in enumerate(ttnn.get_device_tensors(out)):
        actual = ttnn.to_torch(dev).view_as(ref)
        err = (actual - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
        gain = (actual * ref).sum((1, 2)) / ref.square().sum((1, 2))
        print("us", us, "rank", rank, "relative", err.tolist(), "gain", gain.tolist())
        assert err.max() < 0.01 and (gain - 1).abs().max() < 0.005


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
        for visit in (18, 23, 29, 30, 41):
            for mlp in (False, True):
                for rows in (1, 16):
                    check(mesh, ckpt, golden, visit, rows, mlp)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

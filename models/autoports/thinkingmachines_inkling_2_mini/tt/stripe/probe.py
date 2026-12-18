# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ..controller.packing import controller_weights, residual_params
from ..platform_probe import traced_us
from ..roofline import VISITS
from .program import probe_descriptor


def check(mesh, ckpt, golden, visit, rows, mlp):
    index = VISITS[visit]
    controlled = 18 <= visit < 42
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
    groups = 1 if mlp or not (controlled or index % 6 == 5) else 3
    if controlled:
        params = put(residual_params(ckpt, index, w))
        weight = put(controller_weights(w), True)
    else:
        if mlp:
            controls = torch.stack((ckpt.tensor(f"attn_res.mlp_queries.{index}").view(2304), w["mlp_norm.weight"]))
        else:
            q = ckpt.tensor(f"attn_res.attn_queries.{index-1}").reshape(-1, 2304) if index else torch.zeros(1, 2304)
            gammas = [w[f"{k}_input_norm.weight"] for k in "qkv"[:groups]] if groups == 3 else [w["attn_norm.weight"]]
            controls = torch.stack([v for pair in zip(q, gammas) for v in pair])
        params = put(controls)
        weight = put(torch.zeros(32, 32), True)
    ref = data["mlp_input"][None, :rows] if mlp else torch.stack([data[k + "_input"][:rows] for k in "qkv"[:groups]])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows * len(ref), 2304]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    profile = os.environ.get("INK_STRIPE_COUNTERS") == "1"
    counters = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([groups * 24, 16]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        if profile
        else None
    )
    desc = probe_descriptor(
        mesh,
        states,
        params,
        weight,
        out,
        groups,
        len(current),
        mlp,
        controlled,
        rows,
        counters=counters,
        variant=os.environ.get("INK_STRIPE_FLAGS", "").split(),
    )
    print("stripe", visit, rows, mlp)
    tensors = [states, params, weight, out]
    if profile:
        tensors.insert(0, counters)
    us = traced_us(mesh, lambda: ttnn.generic_op(tensors, desc))
    if profile:
        data = ttnn.to_torch(ttnn.get_device_tensors(counters)[0]).long().view(groups, 24, 16)
        # Maximal elapsed time at each dependency, omitting inactive cores.
        indices = (
            [0, 1, 2, 3] + ([4, 5] if len(current) > 1 else []) + (list(range(6, 12)) if controlled else []) + [12, 13]
        )
        peak = [
            ((data[:, : 8 if i in (7, 8) else 24, i] - data[0, 0, 0] + 2**31) % 2**32 - 2**31).max().item()
            for i in indices
        ]
        print(
            "stripe timeline",
            visit,
            rows,
            mlp,
            dict(zip(indices[1:], (round((x - y) / 1350, 2) for x, y in zip(peak[1:], peak)))),
        )
    first = []
    for rank, dev in enumerate(ttnn.get_device_tensors(out)):
        actual = ttnn.to_torch(dev).float().view_as(ref)
        first.append(actual[:, 0])
        err = (actual - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
        gain = (actual * ref).sum((1, 2)) / ref.square().sum((1, 2))
        print("us", us, "rank", rank, "relative", err.tolist(), "gain", gain.tolist())
        assert err.max() < 0.01 and (gain - 1).abs().max() < 0.005

    return torch.stack(first)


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
        for visit in (0, 5, 17, 18, 23, 29, 30, 41, 47):
            for mlp in (False, True):
                a = check(mesh, ckpt, golden, visit, 1, mlp)
                b = check(mesh, ckpt, golden, visit, 16, mlp)
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

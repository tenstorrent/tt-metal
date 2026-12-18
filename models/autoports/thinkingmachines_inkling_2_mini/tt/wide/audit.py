# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure expert unions on live activations without adding logging to the timed path."""

import logging
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.graph import Backbone, cache_pages
from ..moe.prefill.program import program
from ..roofline import VISITS
from .bounds import stage_bounds
from .graph import Prompt


def measure(net, cache, ids, rows):
    mesh = net.mesh
    plan = Prompt(net, cache, rows, 65536, variant=("INK_STRIPE_VECTOR", "INK_STRIPE_RATIONAL"))
    plan.update(ids[torch.arange(rows) % len(ids)], 0, torch.arange(rows // 128, dtype=torch.int32).flip(0))
    plan.run(exact=True)
    reference = net.tail.to_host(plan.logits)
    records = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows // 32, 32, 32]), ttnn.uint32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    unions = []
    hist = []

    def observe(visit, residual, out):
        w = net.weights[VISITS[visit]]
        weights = [w[k] for k in ("router", "bias", "w13", "w2", "factors")]
        x = plan.workspace.router
        result = plan.workspace.partial
        desc = program(x, weights, result, rows, exact=True, records=records)
        ttnn.generic_op([x, *weights, records, result], desc)
        data = torch.stack([ttnn.to_torch(t).view(torch.int32) for t in ttnn.get_device_tensors(records)])
        packed = data.reshape(4, -1, 2, 16, 2, 16).transpose(3, 4).reshape(4, -1, 64, 16)[:, :, :32]
        routes = packed.reshape(4, rows, 16)[:, :, :8].long()
        assert torch.equal(routes, routes[0].expand_as(routes))
        assert routes.min() >= 0 and routes.max() < 128 and (routes.sort().values.diff(dim=-1) > 0).all()
        counts = torch.bincount(routes[0].flatten(), minlength=128)
        unions.append(int((counts > 0).sum()))
        hist.append(counts)
        if (visit + 1) % 12 == 0:
            print("route progress", rows, visit + 1, flush=True)

    plan.run(exact=True, observe=observe)
    torch.testing.assert_close(reference, net.tail.to_host(plan.logits), atol=0, rtol=0)
    root = Path(os.environ["INKLING_LOCAL"]) / "timings"
    root.mkdir(exist_ok=True)
    torch.save(torch.stack(hist), root / f"{Path.cwd().name[:10]}_u{rows}.pt")
    print("unions", rows, unions)
    print("blocks", rows, int(((torch.stack(hist) + 31) // 32).sum()))
    print("bounds", rows, stage_bounds(rows, unions=unions))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(3)
    ids = torch.load(Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short/ids.pt", weights_only=True)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=64 << 20
    )
    try:
        net = Backbone(mesh, Checkpoint(CHECKPOINT), scaled=True)
        cache = [cache_pages(mesh, 16) for _ in VISITS]
        for rows in (128, 2048):
            measure(net, cache, ids, rows)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

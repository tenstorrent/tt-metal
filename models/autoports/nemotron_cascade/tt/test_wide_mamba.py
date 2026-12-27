# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Short per-layer recurrence and projection probe including the fused TP sum."""

import argparse

import torch

import ttnn

from .collective import Collective, CollectivePool
from .layer import Weights, check, run, upload
from .model import load_layer
from .sampler import Sampler
from .test_prompt_projection import shards


def probe(mesh, pool, i, steps, batch):
    gold = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)["hidden"]
    x, expected = gold[i : i + 2]
    layer = load_layer(mesh, Weights(), i, "M", batch)
    print("decode layer", i, "batch", batch, "history", layer["aux"][2].dtype, flush=True)
    ring = Collective(mesh, batch, pool)
    output = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
    captures = []
    for pos in range(steps):
        rows = torch.zeros(32, 2688)
        rows[:batch] = x[pos]
        inputs = upload(mesh, rows, dtype=ttnn.float32)
        meta = torch.full((16, 2), -1, dtype=torch.int32)
        meta[:batch, 0] = torch.arange(batch)
        meta[:batch, 1] = pos
        slots = ttnn.from_torch(meta.reshape(1, 32), device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        run(mesh, batch, x=inputs, output=output, metadata=slots, collective=ring, site=pos % 2, **layer)
        y = shards(output)[:, :batch]
        torch.testing.assert_close(y, y[:1, :1].expand_as(y), atol=0, rtol=0)
        captures.append(y[0, 0].clone())
        if pos == 0:
            print("first token max delta", (captures[0] - expected[0]).abs().max().item(), flush=True)
    actual = torch.stack(captures)
    check(actual, expected[:steps])
    check(actual - x[:steps], expected[:steps] - x[:steps])
    return actual


def exercise(mesh, args):
    pool = CollectivePool(mesh, prompt_pairs=True)
    sampler = Sampler(mesh)
    print(
        "L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), "FP32 partials", pool.fp32_partials, flush=True
    )
    for i in args.layer:
        solo = None
        for b in args.batch:
            y = probe(mesh, pool, i, args.steps, b)
            if solo is not None:
                torch.testing.assert_close(y, solo, atol=0, rtol=0)
            solo = y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", nargs="+", type=int, default=[0])
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1243)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        exercise(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)

# SPDX-License-Identifier: Apache-2.0
"""Device-job-only validation of the standalone TP4 sampler."""

import argparse
from types import SimpleNamespace

import torch

import ttnn

from ...tt.probe import traced_us
from .device import Sampler
from .reference import VOCAB, pick


def inputs(batch):
    # Each shard has contenders. Include a cross-shard tie and a signed-zero tie.
    generator = torch.Generator().manual_seed(batch)
    logits = torch.randn((batch, VOCAB), generator=generator)
    for i, row in enumerate(logits):
        row[::1025] = 10
        row[(i % 4) * 65536 + 211] = 12
    if batch > 1:
        logits[1, 131072] = 12
    if batch > 3:
        logits[3].fill_(-10)
        logits[3, 7] = -0.0
        logits[3, -1] = 0.0
    pos = torch.full((32,), -1, dtype=torch.int32)
    pos[:batch] = torch.arange(32767, 32767 + batch)
    if batch == 16:
        pos[9] = -1
    return logits, pos


def upload(mesh, data, dtype, shard=False):
    mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh)
    host = ttnn.from_torch(data, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
    return ttnn.to_device(host, mesh)


def check(name, value, expected):
    for rank, device_tensor in enumerate(ttnn.get_device_tensors(value)):
        actual = ttnn.to_torch(device_tensor).to(torch.int32).flatten()
        if not torch.equal(actual, expected):
            raise AssertionError(f"{name} rank {rank}, got {actual.tolist()} expected {expected.tolist()}")


def validate(mesh, sampler, batch, iterations):
    logits, pos = inputs(batch)
    local = torch.cat(logits.chunk(4, dim=-1)).reshape(4 * batch, 64, 1024)
    scores = upload(mesh, local, ttnn.float32, shard=True)
    token = upload(mesh, torch.zeros((1, 32), dtype=torch.int32), ttnn.uint32)
    position = upload(mesh, pos.view(1, -1), ttnn.int32)
    op = sampler.bind(scores, token, position, batch)
    print("Sampler prepared", batch, flush=True)
    for mode in ("greedy", "card", "mixed", "unbounded"):
        settings = {"greedy": (0.0, 0.0), "card": (1.0, 0.005), "unbounded": (1.0, 0.0)}
        rows = [
            settings[mode] if mode != "mixed" else ((0.0, 0.0), (0.7, 0.005), (1.0, 1.0))[i % 3] for i in range(batch)
        ]
        policy = SimpleNamespace(
            temperature=[x[0] for x in rows],
            min_p=[x[1] for x in rows],
            seed=[(2**62 + i) * (-1) ** i for i in range(batch)],
            top_p=[1.0] * batch,
            top_k=[VOCAB] * batch,
        )
        sampler.configure(policy, reset=True)
        print("Sampler policy", mode, flush=True)
        for i in range(iterations):
            op()
            expected = pick(logits, sampler.host_params, pos)
            check("tokens", token, expected)
            pos += (pos >= 0).int()
            check("position", position, pos)
        if mode in ("greedy", "card"):
            us = traced_us(mesh, op, group=4)
            # Trace capture execution is implementation-dependent. Compare
            # one known submission after replay using actual device counters.
            pos = ttnn.to_torch(ttnn.get_device_tensors(position)[0]).flatten().int().clone()
            expected = pick(logits, sampler.host_params, pos - (pos >= 0).int())
            check("traced tokens", token, expected)
            check("traced position", position, pos)
            print(f"{mode} B={batch} {us:.3f} us DRAM floor {0.512 * batch:.3f} us", flush=True)
        print("Sampler validated", batch, mode, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64_000_000, l1_small_size=24576)
    try:
        sampler = Sampler(mesh)
        for batch in args.batch:
            validate(mesh, sampler, batch, args.iterations)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()

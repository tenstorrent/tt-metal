# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Offline comparison of exact per-stripe results and full sampler traces."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import ttnn

from ..platform_probe import traced_us
from . import EXCHANGE, LOCAL, VOCAB, Sampler

SCREEN = Path(__file__).with_suffix(".cpp")


def probe(mesh, rows, repeats):
    sampler = Sampler(mesh, rows)
    replica = ttnn.ReplicateTensorToMesh(mesh)

    def host(x, mapper=replica):
        return ttnn.from_torch(
            x.contiguous(),
            dtype=ttnn.float32 if x.dtype == torch.float32 else ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mapper,
        )

    def read(x):
        return ttnn.to_torch(x, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).view(torch.int32)

    ids = torch.arange(32, dtype=torch.int32)[None]
    pos = torch.full((1, 16), -1, dtype=torch.int32)
    pos[0, :rows] = torch.arange(rows) + 1201
    tokens = ttnn.to_device(host(ids), mesh)
    positions = ttnn.to_device(host(pos), mesh)
    rng = torch.Generator().manual_seed(420)
    z = torch.randn((rows, 4 * LOCAL), generator=rng) * 1.5
    shard = ttnn.ShardTensorToMesh(mesh, dim=0)
    logits = ttnn.to_device(host(z.reshape(-1, LOCAL), shard), mesh)
    params = SimpleNamespace(
        temperature=[1.0] * rows,
        top_k=[0] * rows,
        top_p=[1.0] * rows,
        seed=[-(1 << 62) + 3195 + i for i in range(rows)],
    )

    def launch():
        return sampler.sample(logits, positions, tokens)

    def check(kind, steps, *, measure=False):
        z[:, VOCAB:] = 999
        rearranged = z.reshape(rows, 4, LOCAL).transpose(0, 1).reshape(-1, LOCAL)
        ttnn.copy_host_to_device_tensor(host(rearranged, shard), logits)
        assert sampler.configure(params) == "full"
        expected = []
        timings = []
        for path in (EXCHANGE, SCREEN):
            ttnn.copy_host_to_device_tensor(host(ids), tokens)
            ttnn.copy_host_to_device_tensor(host(pos), positions)
            # Replace only the descriptor source for this offline call.
            with patch(__package__ + ".EXCHANGE", path):
                for step in range(steps):
                    launch()
                    data = (
                        read(sampler.votes).reshape(4, 288, rows, 32)[..., :2].clone(),
                        read(tokens).clone(),
                        read(positions).clone(),
                    )
                    if path == EXCHANGE:
                        expected.append(data)
                    else:
                        torch.testing.assert_close(data, expected[step], atol=0, rtol=0)
                if measure:
                    timings.append(traced_us(mesh, launch, repeats=repeats))
        print(f"Exact {rows=} {kind=} {steps=} baseline/screen_us={timings}", flush=True)

    check("unrestricted", 8, measure=True)
    params.temperature = [0.0] * rows
    check("greedy", 1, measure=True)
    params.temperature = [1.0] * rows
    z[:, :VOCAB] = 0
    check("tied", 3)
    params.temperature = ([1.0, 0.25, 0.0, 2.0, 0.001, 0.8, 1.0, 1.5] * 2)[:rows]
    params.top_k = ([0, 1, -1, VOCAB] * 4)[:rows]
    if rows > 1:
        pos[0, rows - 1] = -1
    z.normal_(generator=rng)
    z[:, 19] = z[:, 2 * LOCAL + 7] = 12.0
    check("mixed", 3, measure=True)
    params.temperature = [1e-9] * rows
    z[:, :VOCAB] = 17
    check("rounded_ties", 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--repeats", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=67108864)
    try:
        for rows in args.rows:
            probe(mesh, rows, args.repeats)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

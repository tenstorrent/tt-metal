# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for line_all_gather (pure data movement: the expected numbers are PCC 1, 0 abs error, 0 RMS,
0 differing elements), plus the run's acceptance criterion: 0 differing elements versus stock
ttnn.all_gather(x, dim, cluster_axis, Linear) on every chip, on the perf-focus case and two more seeds."""

import pytest
import torch
import ttnn

from ttnn.operations.line_all_gather import line_all_gather


def _input(mesh_device, shape, dtype, seed):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    x = torch.randn((rows * shape[0], cols * shape[1], *shape[2:]), dtype=torch.float32).to(torch.bfloat16)
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=(rows, cols)),
    )


def _differing(a, b):
    return int((a.float().view(torch.int32) != b.float().view(torch.int32)).sum())


@pytest.mark.parametrize("mesh_shape", [(1, 4)])
@pytest.mark.parametrize(
    "shape,dtype,dim",
    [
        ((1, 1, 1408, 1536), ttnn.bfloat8_b, 2),
        ((1, 1, 1408, 512), ttnn.bfloat16, 2),
        ((1, 1, 1792, 1408), ttnn.bfloat8_b, 3),
    ],
    ids=["focus_bf8b_d2", "bf16_d2", "bf8b_d3"],
)
def test_precision_baseline(mesh_shape, shape, dtype, dim, mesh_device):
    tx = _input(mesh_device, shape, dtype, seed=42)
    shards = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tx)]
    want = torch.cat(shards, dim=dim)  # (1, 4) mesh, cluster_axis 1: the whole mesh is one group
    out = line_all_gather(tx, dim=dim, cluster_axis=1, num_links=2)
    for i, t in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(t)
        a, b = want.double().flatten(), got.double().flatten()
        pcc = float(torch.corrcoef(torch.stack([a, b]))[0, 1]) if a.std() > 0 else 1.0
        diff = (got.float() - want.float()).abs()
        rel_rms = float(torch.sqrt((diff**2).mean()) / torch.sqrt((want.float() ** 2).mean()))
        print(
            f"device {i}: pcc={pcc} max_abs={diff.max():.3e} mean_abs={diff.mean():.3e} rel_rms={rel_rms:.3e} "
            f"differing={_differing(got, want)}"
        )
        assert _differing(got, want) == 0


@pytest.mark.parametrize("mesh_shape", [(1, 4)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bit_exact_vs_stock(mesh_shape, seed, mesh_device):
    """The perf-focus case ([1,1,1408,1536] bfloat8_b, dim 2, 4-chip line): 0 differing elements vs stock."""
    tx = _input(mesh_device, (1, 1, 1408, 1536), ttnn.bfloat8_b, seed=seed)
    stock = ttnn.all_gather(
        tx, dim=2, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = line_all_gather(tx, dim=2, cluster_axis=1, num_links=2)
    for i, (a, b) in enumerate(zip(ttnn.get_device_tensors(out), ttnn.get_device_tensors(stock))):
        bad = _differing(ttnn.to_torch(a), ttnn.to_torch(b))
        print(f"seed {seed} device {i}: {bad} differing elements vs stock")
        assert bad == 0

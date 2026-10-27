# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Galaxy (8, 4) collective smoke tests: the exact CCL patterns the Flash-Next TP/EP layout relies on.

- all_reduce / all_gather on cluster_axis=1 (TP group = one mesh row of 4 chips),
- all_to_all_dispatch / combine on cluster_axis=0 with experts spread over all 32 chips (MoE).
Run first on a new system or firmware: if these fail, nothing above them can pass.
"""
import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, per_device


def _per_chip_values(mesh_device, shape, seed):
    """Distinct exact-integer values per chip, uploaded as [rows, cols, *shape] sharded (0, 1)."""
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(seed)
    host = torch.randint(-8, 8, (rows, cols, *shape), generator=g).to(torch.bfloat16)
    tt = ttnn.from_torch(
        host,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, 1)),
    )
    return host, tt


@parametrize_galaxy()
@pytest.mark.parametrize("iteration", range(2))
def test_tp_row_all_reduce_and_all_gather_exact(mesh_device, iteration):
    host, x = _per_chip_values(mesh_device, (32, 256), seed=iteration)
    reduced = per_device(mesh_device, ttnn.all_reduce(x, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    expected = host.float().sum(dim=1, keepdim=True).expand_as(host.float())
    torch.testing.assert_close(reduced, expected, rtol=0, atol=0)

    gathered = per_device(mesh_device, ttnn.all_gather(x, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    row_cat = torch.cat([host[:, c] for c in range(host.shape[1])], dim=-1).float()  # [rows, 32, 256*cols]
    torch.testing.assert_close(gathered, row_cat[:, None].expand_as(gathered), rtol=0, atol=0)


@parametrize_galaxy()
@pytest.mark.parametrize("experts_per_device, k", [(2, 4), (16, 10)])
def test_moe_all_to_all_dispatch_combine_exact(mesh_device, experts_per_device, k):
    """Every token is replicated across its row; each column's 8 chips serve the experts placed on them.
    After dispatch -> identity "experts" -> combine (axis 0) and a sum over k, reducing across columns
    (axis 1) must give token * (number of selected experts) = token * k."""
    rows, cols = mesh_device.shape
    nd = rows * cols
    n_experts = experts_per_device * nd
    tokens, hidden = 32, 256  # tokens per row

    g = torch.Generator().manual_seed(0)
    x = torch.randint(-4, 4, (rows, 1, tokens, hidden), generator=g).to(torch.bfloat16)
    idx = torch.stack([torch.randperm(n_experts, generator=g)[:k] for _ in range(rows * tokens)])
    idx = idx.reshape(rows, 1, tokens, k).to(torch.int32)

    row_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(0, None))
    x_tt = ttnn.from_torch(
        x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=row_mapper
    )
    idx_tt = ttnn.from_torch(
        idx, device=mesh_device, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=row_mapper
    )
    mapping = torch.eye(nd, dtype=torch.int32).repeat_interleave(experts_per_device, dim=0)[None, None]
    map_tt = ttnn.from_torch(
        mapping,
        device=mesh_device,
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )

    disp, meta = ttnn.all_to_all_dispatch(
        x_tt, idx_tt, map_tt, cluster_axis=0, output_concat_dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    # Identity experts: every local expert returns the dispatched token unchanged.
    disp = ttnn.reshape(disp, (1, 1, tokens * rows, hidden))
    disp = ttnn.repeat(disp, ttnn.Shape((experts_per_device, 1, 1, 1)))
    comb = ttnn.all_to_all_combine(
        disp,
        meta,
        map_tt,
        cluster_axis=0,
        output_shard_dim=2,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        fast_metadata_scan=True,
    )  # [k, 1, tokens, H]; slots of experts on other columns are zero
    comb = ttnn.to_layout(comb, ttnn.TILE_LAYOUT)
    summed = ttnn.sum(comb, dim=0, keepdim=True)
    total = per_device(mesh_device, ttnn.all_reduce(summed, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG))

    expected = (x.float() * k)[:, None].expand(rows, cols, 1, tokens, hidden).reshape(total.shape)
    torch.testing.assert_close(total, expected, rtol=0, atol=0)

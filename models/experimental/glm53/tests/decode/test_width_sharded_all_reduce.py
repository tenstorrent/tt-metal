# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``ttnn.experimental.deepseek.width_sharded_all_reduce`` (ported from DeepSeek V4.1) on a Wormhole 1 x 4 stage at
GLM-5.3's decode shape: one ROW_MAJOR [1, 6144] row, WIDTH_SHARDED in L1. Checks the sum against torch, then times
it in a trace against the ``ttnn.all_reduce`` the decode step used (one TILE row, DRAM interleaved)."""

from __future__ import annotations

import time

import pytest
import torch

import ttnn
from models.experimental.glm53.tests.helpers import pcc
from models.experimental.glm53.tt.common import TPContext

D = 6144
REPS = 64


def row_mem(device, cores: int) -> ttnn.MemoryConfig:
    grid = ttnn.num_cores_to_corerangeset(cores, device.compute_with_storage_grid_size(), row_wise=True)
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (1, D // cores), ttnn.ShardOrientation.ROW_MAJOR),
    )


def traced_us(device, fn) -> float:
    fn()  # compile
    ttnn.synchronize_device(device)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    for _ in range(REPS):
        fn()
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    dt = (time.perf_counter() - t0) / REPS * 1e6
    ttnn.release_trace(device, tid)
    return dt


@pytest.mark.parametrize("cores", [24, 48])
def test_width_sharded_all_reduce_glm_row(stage, cores):
    ctx = TPContext(stage)
    tp = ctx.tp
    torch.manual_seed(0)
    parts = torch.randn(tp, 1, 1, D).to(torch.bfloat16)
    want = parts.float().sum(0, keepdim=True)
    mem = row_mem(ctx.device, cores)
    x = ttnn.from_torch(
        parts,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=ctx.device,
        memory_config=mem,
        mesh_mapper=ctx.shard(0),
    )
    ar = lambda: ttnn.experimental.deepseek.width_sharded_all_reduce(
        x, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear
    )
    y = ar()
    got = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(ctx.device, dim=0)).float()
    for c in range(tp):
        assert pcc(got[c : c + 1], want) > 0.9999, f"chip {c}: pcc {pcc(got[c:c+1], want)}"

    xt = ttnn.from_torch(
        torch.cat([parts, torch.zeros(tp, 1, 31, D, dtype=torch.bfloat16)], 2),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=ctx.device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.shard(0),
    )
    old = lambda: ctx.all_reduce(xt)
    print(
        f"\n{cores} cores: width_sharded_all_reduce {traced_us(ctx.device, ar):.1f} us, "
        f"ttnn.all_reduce (TILE row, DRAM) {traced_us(ctx.device, old):.1f} us"
    )

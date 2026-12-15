# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Standalone check of the TP ring reduce_scatter in a replayed trace, without the model.

The ML4 prefill's traced forward differs from eager in a few % of replays unless the device syncs before each
reduce_scatter (TRACE_RS_SYNC). This test takes the model's shapes on an 8x4 Galaxy (1D ring fabric, TP = mesh axis 1):
ML4_RS_LAYERS rounds of all_gather -> matmul -> reduce_scatter (the layer's [1, 1, 640, 1536] -> [1, 1, 640, 6144] ->
[1, 1, 640, 1536] pattern), captured once, replayed ML4_RS_REPLAYS times, each replay compared with the eager output.
ML4_RS_OP = stock (ttnn.reduce_scatter) | cycled4 (reduce_scatter_minimal_async on 4 semaphore sets in turn);
ML4_RS_SYNC=1 syncs before each reduce_scatter at replay. Writes ML4_RS_OUT (json).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.deepseek_v3_d_p.tt.mistral_large_4 import sub_device, tp_reduce

S, H, TP = 640, 6144, 4
LAYERS = int(os.environ.get("ML4_RS_LAYERS", "72"))
REPLAYS = int(os.environ.get("ML4_RS_REPLAYS", "300"))
OUT = Path(os.environ.get("ML4_RS_OUT", "generated/ml4_rs_trace_race.json"))


@pytest.fixture
def mesh_device():
    from models.demos.deepseek_v3_d_p.tt.mistral_large_4 import fabric

    fabric.set_from_env()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4))
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _forward(x, wa, wb, sync):
    """LAYERS rounds of gather -> column-sharded matmul -> row-sharded matmul -> reduce_scatter; x is not freed."""
    first = True
    for _ in range(LAYERS):
        full = ttnn.all_gather(x, dim=3, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring)
        h = ttnn.matmul(full, wa, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(full)
        part = ttnn.matmul(h, wb, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(h)
        if sync and sub_device.capturing():
            sub_device.cut_capture("sync")
        y = tp_reduce.reduce_scatter(part, cluster_axis=1, num_links=2, topology=ttnn.Topology.Ring)
        ttnn.deallocate(part)
        x_next = ttnn.typecast(y, ttnn.bfloat16)
        ttnn.deallocate(y)
        if not first:
            ttnn.deallocate(x)
        x, first = x_next, False
    return x


@pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4")
def test_rs_trace_race(mesh_device, monkeypatch):
    mesh = mesh_device
    op = os.environ.get("ML4_RS_OP", "stock")
    sync = os.environ.get("ML4_RS_SYNC", "0") == "1"
    monkeypatch.setenv("MISTRAL_LARGE_4_TP_REDUCE_SCATTER", op)
    monkeypatch.setenv("MISTRAL_LARGE_4_TRACE_RS_SYNC", "0")  # this test places its own sync
    torch.manual_seed(0)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(8, 4), dims=(None, 3))
    x0 = ttnn.from_torch(
        torch.randn(1, 1, S, H) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper
    )

    # wa column-sharded and wb row-sharded over TP (the MLP's w1 / w2 split): the four wb partials need the reduce
    def weight(shape, dim):
        return ttnn.from_torch(
            torch.randn(1, 1, *shape) / shape[0] ** 0.5,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(8, 4), dims=(None, dim)),
        )

    wa, wb = weight((H, H), 3), weight((H, H), 2)

    def to_host(t):
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(8, 4), dims=(0, 3)))

    ref_t = _forward(x0, wa, wb, False)  # eager: compiles every program and creates the stock op's semaphores
    ref = to_host(ref_t)
    t2 = _forward(x0, wa, wb, False)
    eager_again = to_host(t2)
    ttnn.deallocate(t2)

    tid = sub_device.begin_capture(mesh, segmented=True)
    out = _forward(x0, wa, wb, sync)
    sub_device.end_capture(mesh, tid)

    unequal, min_pcc, t0 = 0, 1.0, time.time()
    for _ in range(REPLAYS):
        sub_device.execute(mesh, tid)
        got = to_host(out)
        if not torch.equal(got, ref):
            unequal += 1
            a, b = got.flatten().double(), ref.flatten().double()
            min_pcc = min(min_pcc, float(torch.corrcoef(torch.stack([a, b]))[0, 1]))
    seconds = time.time() - t0
    sub_device.release(mesh, tid)

    res = {
        "op": op,
        "sync": sync,
        "layers": LAYERS,
        "replays": REPLAYS,
        "unequal": unequal,
        "min_pcc": min_pcc,
        "eager_repeat_equal": bool(torch.equal(eager_again, ref)),
        "segments": sub_device.last_segments,
        "seconds_per_replay_incl_readback": seconds / REPLAYS,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("ML4RS", json.dumps(res), flush=True)

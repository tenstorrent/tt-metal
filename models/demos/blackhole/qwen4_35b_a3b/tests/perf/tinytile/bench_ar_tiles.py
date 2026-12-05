# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-tinytile T1b: collective cost vs WIRE PAYLOAD on a connected PAIR (chips 2,3 via chips.sh, 1x2 mesh, FABRIC_1D, Linear). One case per process.

    chips.sh run b2-tinytile -- timeout -s TERM 120 python bench_ar_tiles.py <case> <out.jsonl>

cases (the stock all_reduce is padded to 32x32 tiles: b0/ccl_probe.py made "flat vs rows" an artifact, audit_F3 finding 3)
  ar_pack   all_reduce of [1,1,32,W] bf16 32x32 tiles, W = 256/512/1024/2048 (8/16/32/64 tiles = 16/32/64/128 KB): the payload scaling of the
            stock AR with NO tiny tile (a [B,2048] partial viewed as [32, 64B] carries the same elements: B=4 -> W=256)
  ag_tiny   all_gather (dim 3) of a [1,1,h,2048/2] shard with Tile((h,32)), h = 32/16/8/4: all-gather half is tiny-tile aware (all_gather_async
            default factory :392-411)
  ar_tiny   all_reduce of [1,1,h,2048] with Tile((h,32)), h = 16/8/4: EXPECTED host-side TT_FATAL in reduce_scatter_minimal_async (shape[-2] % 32);
            nothing is dispatched (never fake a 32-row logical shape on tiny tiles: silent corruption)
"""
import json
import sys
import time

import torch

import ttnn

case, out = sys.argv[1], sys.argv[2]
fo = open(out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def trace_us(mesh, fn, inner=20, replays=20, windows=5):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    keep = [fn() for _ in range(inner)]
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    w = []
    for _ in range(windows):
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        w.append((time.perf_counter() - t0) / (replays * inner) * 1e6)
    ttnn.release_trace(mesh, tid)
    del keep
    w.sort()
    return round(w[len(w) // 2], 2), round(w[0], 2)


ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=96 << 20)
n = mesh.get_num_devices()
rec(ev="mesh", ids=list(mesh.get_device_ids()), case=case)
try:
    if case == "ar_pack":
        for W in (256, 512, 1024, 2048, 4096):
            part = ttnn.from_torch(
                torch.randn(n, 1, 32, W),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            try:
                med, mn = trace_us(mesh, lambda: ttnn.all_reduce(part, cluster_axis=1, topology=ttnn.Topology.Linear))
                rec(ev="time", op="all_reduce_t32", W=W, tiles=W // 32, kb=W * 32 * 2 // 1024, median_us=med, min_us=mn)
            except Exception as e:  # noqa: BLE001
                rec(ev="fail", op="all_reduce_t32", W=W, err=str(e).strip().splitlines()[0][:240])
    elif case == "ar_rows":
        # the model's layout today: a [rows, 2048] partial in 32x32 tiles (rows < 32 is padded to a full tile row): stock all_reduce
        for rows in (4, 8, 16, 32, 64):
            part = ttnn.from_torch(
                torch.randn(n, 1, rows, 2048),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            try:
                med, mn = trace_us(mesh, lambda: ttnn.all_reduce(part, cluster_axis=1, topology=ttnn.Topology.Linear))
                rec(
                    ev="time",
                    op="all_reduce_rows",
                    rows=rows,
                    tiles=part.padded_shape[-2] // 32 * 64,
                    median_us=med,
                    min_us=mn,
                )
            except Exception as e:  # noqa: BLE001
                rec(ev="fail", op="all_reduce_rows", rows=rows, err=str(e).strip().splitlines()[0][:240])
    elif case == "ag_tiny":
        for h in (32, 16, 8, 4):
            shard = ttnn.from_torch(
                torch.randn(1, 1, h, 2048),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile((h, 32)),
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            try:
                med, mn = trace_us(
                    mesh, lambda: ttnn.all_gather(shard, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)
                )
                rec(ev="time", op="all_gather_tiny", h=h, kb_per_chip=h * 1024 * 2 // 1024, median_us=med, min_us=mn)
            except Exception as e:  # noqa: BLE001
                rec(ev="fail", op="all_gather_tiny", h=h, err=str(e).strip().splitlines()[0][:240])
    elif case == "ar_tiny":
        for h in (16, 8, 4):
            try:
                part = ttnn.from_torch(
                    torch.randn(n, 1, h, 2048),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    tile=ttnn.Tile((h, 32)),
                    device=mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                med, mn = trace_us(mesh, lambda: ttnn.all_reduce(part, cluster_axis=1, topology=ttnn.Topology.Linear))
                rec(ev="time", op="all_reduce_tiny_UNEXPECTED", h=h, median_us=med, min_us=mn)
            except Exception as e:  # noqa: BLE001
                rec(ev="fail", op="all_reduce_tiny", h=h, err=str(e).strip().splitlines()[0][:240])
    else:
        raise SystemExit(f"unknown case {case}")
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    rec(ev="done")

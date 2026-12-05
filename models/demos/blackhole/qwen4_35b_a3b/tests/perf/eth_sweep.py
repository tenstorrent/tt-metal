# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B1-PEAKS (e): inter-chip bandwidth / latency of a connected PAIR via ttnn.all_gather payload sweeps (the repo's C++ ethernet
microbenchmarks, tests/tt_metal/tt_metal/perf_microbenchmark/{ethernet,4_p2p_ethernet}, are not built in this tree). Needs a 2-chip claim
that is a connected pair ((0,1), (2,3) or (0,3)); run it through chips.sh with that claim. One JSON line per payload.
Per chip shard = rows x 2048 bf16 (rows 1..16384 = 4 KB..64 MB); all_gather over a 1x2 mesh sends one shard each way:
us = latency + bytes / BW (a straight line fit of the large payloads gives the one-way link BW and the latency intercept)."""
import argparse
import json
import os
import signal
import time

import torch

import ttnn

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--rows", default="1,8,32,128,512,2048,8192,16384")
ap.add_argument("--links", default="0,1,2")  # num_links per run; 0 = op default
ap.add_argument("--secs", type=float, default=1.0)
a = ap.parse_args()
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=96 << 20)
rec(
    ev="open",
    visible=os.environ.get("TT_VISIBLE_DEVICES"),
    ids=list(mesh.get_device_ids()),
    cluster=str(ttnn.cluster.get_cluster_type()),
)
H = 2048


def trace_us(fn, inner=10):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(inner):
        ttnn.deallocate(fn())
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins = []
    t_end = time.time() + a.secs
    while (time.time() < t_end or len(wins) < 5) and not stop:
        t0 = time.perf_counter()
        for _ in range(3):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / (3 * inner) * 1e6)
    ttnn.release_trace(mesh, tid)
    wins.sort()
    return wins[len(wins) // 2], wins[0], len(wins)


try:
    for rows in (int(r) for r in a.rows.split(",")):
        shard = ttnn.from_torch(
            torch.randn(2, 1, rows, H),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        nbytes = rows * H * 2
        for links in (int(v) for v in a.links.split(",")):
            if stop:
                break
            kw = {} if links == 0 else {"num_links": links}
            try:
                med, mn, nw = trace_us(
                    lambda: ttnn.all_gather(shard, dim=2, cluster_axis=1, topology=ttnn.Topology.Linear, **kw)
                )
                rec(
                    ev="all_gather",
                    rows=rows,
                    shard_bytes=nbytes,
                    num_links=links,
                    median_us=round(med, 2),
                    min_us=round(mn, 2),
                    windows=nw,
                    GBps_one_way_median=round(nbytes / med / 1e3, 2),
                )
            except Exception as e:
                rec(
                    ev="all_gather",
                    rows=rows,
                    num_links=links,
                    error=" | ".join(
                        l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---")
                    )[:300],
                )
        ttnn.deallocate(shard)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    rec(ev="done", terminated=stop)

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B6 prefill shootout, ring window: stock collectives at PREFILL payloads on the 1x4 ring (chips 0-3) or a 1x2 pair, trace replay.
Run ONLY inside the coordinator's window, one process per mesh (a fabric config is process-global), SIGTERM-only timeout:
  chips.sh run b6-prefill -- env PYTHONPATH=<worktree> [TT_VISIBLE_DEVICES=0,1] python e1_ring.py --mesh 1 4 --out F.jsonl [--ops ar,rs,ag,a2a,p2p] [--rows 512,..]
First call = lone smoke: --rows 512 --ops <one op>.  Each record: op, M, W, per-chip input bytes, us (median of windows), min us, GB/s of the per-chip input.
  ar   ttnn.all_reduce            partial [M, W] per chip -> [M, W]                      (TP4 sub-block, option A)
  rs   ttnn.reduce_scatter dim 3  partial [M, W] -> [M, W/n]   (rs_tok: dim 2, token-sharded residual, [M/n, W])
  ag   ttnn.all_gather dim 3      [M, W/n] -> [M, W]           (ag_tok: dim 2, [M/n, W] -> [M, W])
  a2a  ttnn.experimental.all_to_all_async (Ring topology only: 1x4 mesh) in_dim 2 -> out_dim 3: [M/n, W] -> [M, W/n]  (Ulysses head re-shard for the GDN scan / QSA pair layout)
  p2p  ttnn.point_to_point of a GDN-state-like tensor [mb*8, 128, 128] fp32 (mb users, 8 heads per chip) from chip 0 to chip 1 (ring neighbour) and chip 2
Payload widths W: 2048 = hidden row; 8192 = q|k|v|g|beta class rows of the GDN a2a.  L1 / unsupported shapes are recorded as errors and skipped."""
import argparse
import json
import os
import signal
import subprocess
import time

import torch

import ttnn

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", type=int, nargs=2, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ops", default="ar,rs,rs_tok,ag,ag_tok,a2a,p2p")
ap.add_argument("--rows", default="512,1024,2048,4096,8192,16384")
ap.add_argument("--widths", default="2048")
ap.add_argument("--a2a-widths", default="2048,8192")
ap.add_argument("--mbs", default="1,4,16")
ap.add_argument("--links", type=int, default=1)
a = ap.parse_args()
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
n = a.mesh[0] * a.mesh[1]
ring = n == 4
fo = open(a.out, "a")
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    cwd=os.path.dirname(os.path.abspath(__file__)),
).stdout.strip()


def rec(**k):
    s = json.dumps({"commit": commit, "vis": os.environ.get("TT_VISIBLE_DEVICES"), "mesh": a.mesh, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def err(e):
    return " | ".join(l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---"))[:300]


topo = ttnn.Topology.Ring if ring else ttnn.Topology.Linear
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if ring else ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(*a.mesh), trace_region_size=256 << 20)
rec(ev="open", ids=list(mesh.get_device_ids()), cluster=str(ttnn.cluster.get_cluster_type()), topo=str(topo))
ax = 1 if a.mesh[0] == 1 else 0
grid = mesh.compute_with_storage_grid_size()
crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})


def trace_us(fn, inner, replays=3, windows=5):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    keep = [fn() for _ in range(inner)]
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins = []
    for _ in range(windows):
        if stop:
            break
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / (replays * inner) * 1e6)
    ttnn.release_trace(mesh, tid)
    del keep
    wins.sort()
    return round(wins[len(wins) // 2], 2), round(wins[0], 2)


def bf16(t, dim, replicate=False):
    return ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh) if replicate else ttnn.ShardTensorToMesh(mesh, dim=dim),
    )


ops = a.ops.split(",")
try:
    sem = ttnn.create_global_semaphore(mesh, crs, 0) if "a2a" in ops else None
    for M in (int(v) for v in a.rows.split(",")):
        if stop:
            break
        inner = 8 if M >= 4096 else 16
        for W in (int(v) for v in a.widths.split(",")):
            part = bf16(torch.randn(n, 1, M, W), 0)  # [1,1,M,W] per chip: a partial sum
            shard3 = bf16(torch.randn(1, 1, M, W), 3)  # [M, W/n] per chip
            shard2 = bf16(torch.randn(1, 1, M, W), 2)  # [M/n, W] per chip
            cases = {
                "ar": lambda: ttnn.all_reduce(part, cluster_axis=ax, topology=topo),
                "rs": lambda: ttnn.reduce_scatter(part, dim=3, cluster_axis=ax, topology=topo),
                "rs_tok": lambda: ttnn.reduce_scatter(part, dim=2, cluster_axis=ax, topology=topo),
                "ag": lambda: ttnn.all_gather(shard3, dim=3, cluster_axis=ax, topology=topo),
                "ag_tok": lambda: ttnn.all_gather(shard2, dim=2, cluster_axis=ax, topology=topo),
            }
            for name, fn in cases.items():
                if name not in ops or stop:
                    continue
                try:
                    med, mn = trace_us(fn, inner)
                    nb = M * W * 2
                    rec(
                        ev="coll",
                        op=name,
                        M=M,
                        W=W,
                        bytes_in_per_chip=nb,
                        us=med,
                        min_us=mn,
                        gbs=round(nb / med / 1e3, 1),
                    )
                except Exception as e:
                    rec(ev="fail", op=name, M=M, W=W, err=err(e))
            for t in (part, shard3, shard2):
                ttnn.deallocate(t)
        if "a2a" in ops:
            for W in (int(v) for v in a.a2a_widths.split(",")):
                if stop:
                    break
                try:
                    x = ttnn.from_torch(
                        torch.randn(1, 1, M, W),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.create_mesh_mapper(
                            mesh,
                            ttnn.MeshMapperConfig(
                                [ttnn.PlacementReplicate(), ttnn.PlacementShard(2)], ttnn.MeshShape(1, n)
                            ),
                        )
                        if a.mesh[0] == 1
                        else ttnn.ShardTensorToMesh(mesh, dim=2),
                    )
                    bufs = [  # the op needs two persistent [1,1,M,W/n] buffers (intermediate, output), replicated: layout of the repo's all_to_all test
                        ttnn.from_torch(
                            torch.zeros(1, 1, M, W // n),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                        )
                        for _ in range(2)
                    ]
                    fn = lambda: ttnn.experimental.all_to_all_async(
                        x,
                        persistent_intermediate_buffer=bufs[0],
                        persistent_output_buffer=bufs[1],
                        in_dim=2,
                        out_dim=3,
                        multi_device_global_semaphore=sem,
                        num_links=a.links,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        topology=topo,
                    )
                    med, mn = trace_us(fn, inner)
                    nb = M * W * 2 // n
                    rec(
                        ev="coll",
                        op="a2a",
                        M=M,
                        W=W,
                        bytes_in_per_chip=nb,
                        us=med,
                        min_us=mn,
                        gbs=round(nb / med / 1e3, 1),
                    )
                    for t in [x] + bufs:
                        ttnn.deallocate(t)
                except Exception as e:
                    rec(ev="fail", op="a2a", M=M, W=W, err=err(e))
    if "p2p" in ops:
        for mb in (int(v) for v in a.mbs.split(",")):
            if stop:
                break
            try:
                st = ttnn.from_torch(
                    torch.randn(n, mb * 8, 128, 128),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                )
                for dst in range(1, n):
                    fn = lambda: ttnn.point_to_point(
                        st, ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, dst), topology=ttnn.Topology.Linear
                    )
                    med, mn = trace_us(fn, 8)
                    nb = mb * 8 * 128 * 128 * 4
                    rec(
                        ev="coll",
                        op=f"p2p_hop{dst}",
                        mb=mb,
                        bytes_in_per_chip=nb,
                        us=med,
                        min_us=mn,
                        gbs=round(nb / med / 1e3, 1),
                    )
                ttnn.deallocate(st)
            except Exception as e:
                rec(ev="fail", op="p2p", mb=mb, err=err(e))
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    rec(ev="done")

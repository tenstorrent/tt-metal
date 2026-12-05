# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-RINGLITE S1a: stock all_reduce of the decode partial [32, 2048] bf16 on the 1x2 pair, per-device DIFFERENT data, in a trace.

Also settles the mesh host-IO semantics the model code relies on (each one printed, none assumed):
  * from_host_shards + to_device = per-device data;  get_device_tensors / ConcatMeshToTensor read-back
  * to_torch(t) with no composer on a mesh tensor (what the model's read_tokens does today)
  * copy_host_to_device_tensor(single host tensor -> mesh tensor): broadcast to both devices?
  * all_reduce numerics vs the host sum; latency (b0 style: 20 ops per trace, per-op us; one op per trace; 80 ops per trace)

One mesh per process (fabric config is process-global).  Run: chips.sh run b5-ringlite -- timeout -s TERM 120 python s1_ar.py --label s1_ar
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-ringlite/logs")

signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", default="s1_ar")
ap.add_argument("--topo", default="linear", choices=["linear", "ring"])
ap.add_argument("--fabric", default="1d", choices=["1d", "1d_ring"])
ap.add_argument("--l1", action="store_true", help="partial in L1 (the model's partials are L1 or DRAM)")
ap.add_argument(
    "--gather", action="store_true", help="also the candidate all_gather: fp32 ROW_MAJOR [1,1,32,16] per device, dim 3"
)
a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
fo = open(OUT / f"{a.label}.jsonl", "w")


def rec(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def pcc(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()))


fab = {"1d": ttnn.FabricConfig.FABRIC_1D, "1d_ring": ttnn.FabricConfig.FABRIC_1D_RING}[a.fabric]
topo = {"linear": ttnn.Topology.Linear, "ring": ttnn.Topology.Ring}[a.topo]
rec(
    ev="env",
    visible=os.environ.get("TT_VISIBLE_DEVICES"),
    cluster=str(ttnn.cluster.get_cluster_type()),
    fabric=a.fabric,
    topo=a.topo,
)
ttnn.set_fabric_config(fab)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=96 << 20)
mc = ttnn.L1_MEMORY_CONFIG if a.l1 else ttnn.DRAM_MEMORY_CONFIG
try:
    rec(ev="mesh", shape=list(mesh.shape), ids=list(mesh.get_device_ids()), grid=str(mesh.compute_with_storage_grid_size()),
        dram_grid=str(mesh.dram_grid_size()))  # fmt: skip
    g = torch.Generator().manual_seed(1)
    parts = [torch.randn(1, 1, 32, 2048, generator=g).bfloat16() for _ in range(2)]
    hosts = [ttnn.from_torch(p, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for p in parts]
    multi = ttnn.from_host_shards(hosts, mesh.shape)
    dev = ttnn.to_device(multi, mesh, memory_config=mc)
    rec(ev="topology_in", topo=str(dev.tensor_topology()))
    shards = ttnn.get_device_tensors(dev)
    back = [ttnn.to_torch(s) for s in shards]
    rec(
        ev="per_device_data",
        n_shards=len(shards),
        equal=[bool(torch.equal(b.reshape(parts[i].shape), parts[i])) for i, b in enumerate(back)],
    )
    try:
        t = ttnn.to_torch(dev)
        rec(ev="to_torch_nocomposer_sharded", ok=True, shape=list(t.shape))
    except Exception as e:  # noqa: BLE001
        rec(ev="to_torch_nocomposer_sharded", ok=False, err=str(e)[:200])

    # numerics
    red = ttnn.all_reduce(dev, cluster_axis=1, topology=topo)
    ttnn.synchronize_device(mesh)
    rec(ev="topology_out", topo=str(red.tensor_topology()))
    ref = parts[0].float() + parts[1].float()
    outs = [ttnn.to_torch(s).float().reshape(ref.shape) for s in ttnn.get_device_tensors(red)]
    rec(ev="all_reduce_numerics", pcc=[round(pcc(o, ref), 7) for o in outs], max_abs_err=[float((o - ref).abs().max()) for o in outs],
        devices_identical=bool(torch.equal(outs[0], outs[1])))  # fmt: skip
    try:
        t = ttnn.to_torch(red)
        rec(ev="to_torch_nocomposer_replicated", ok=True, shape=list(t.shape))
    except Exception as e:  # noqa: BLE001
        rec(ev="to_torch_nocomposer_replicated", ok=False, err=str(e)[:200])

    # copy_host_to_device_tensor: one host tensor into a mesh tensor
    z = ttnn.from_torch(torch.zeros(1, 1, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    one = torch.randn(1, 1, 32, 2048, generator=g).bfloat16()
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(one, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), dev)
    got = [ttnn.to_torch(s).reshape(one.shape) for s in ttnn.get_device_tensors(dev)]
    rec(ev="copy_host_to_device_single", broadcast_to_both=[bool(torch.equal(x, one)) for x in got])
    ttnn.copy_host_to_device_tensor(multi, dev)  # back to the distinct data
    got = [ttnn.to_torch(s).reshape(parts[0].shape) for s in ttnn.get_device_tensors(dev)]
    rec(ev="copy_host_to_device_multi", per_device=[bool(torch.equal(x, parts[i])) for i, x in enumerate(got)])

    def trace_us(fn, inner, replays=20, windows=5):
        fn()
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        keep = [fn() for _ in range(inner)]
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        wins = []
        for _ in range(windows):
            t0 = time.perf_counter()
            for _ in range(replays):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            wins.append((time.perf_counter() - t0) / (replays * inner) * 1e6)
        ttnn.release_trace(mesh, tid)
        wins.sort()
        # numerics after replay (the trace wrote the last op's output)
        try:
            o = [ttnn.to_torch(s).float().reshape(ref.shape) for s in ttnn.get_device_tensors(keep[-1])]
        except RuntimeError:  # a result of another shape (the candidate gather): no numerics here
            o = [ref, ref]
        del keep
        return dict(median_us=round(wins[len(wins) // 2], 2), min_us=round(wins[0], 2), windows=windows, replays=replays, ops_per_trace=inner,
                    replay_pcc=[round(pcc(x, ref), 6) for x in o])  # fmt: skip

    ar = lambda: ttnn.all_reduce(dev, cluster_axis=1, topology=topo)  # noqa: E731
    for inner in (20, 1, 80):
        rec(ev="latency", op="all_reduce", mem="L1" if a.l1 else "DRAM", **trace_us(ar, inner))
    rec(ev="latency", op="add_floor", **trace_us(lambda: ttnn.add(dev, dev), 20))
    if a.gather:  # the candidate seam: packed rows fp32 RM [1,1,32,16] per device -> [1,1,32,32] on both
        cand = [torch.randn(1, 1, 32, 16, generator=g) for _ in range(2)]
        ch = ttnn.from_host_shards(
            [ttnn.from_torch(c, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT) for c in cand], mesh.shape
        )
        cdev = ttnn.to_device(ch, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ag = ttnn.all_gather(cdev, dim=3, cluster_axis=1, topology=topo)
        ttnn.synchronize_device(mesh)
        want = torch.cat(cand, dim=3)
        got = [ttnn.to_torch(s).reshape(want.shape) for s in ttnn.get_device_tensors(ag)]
        rec(ev="all_gather_numerics", shape=list(ag.shape), dtype=str(ag.dtype), layout=str(ag.layout), exact=[bool(torch.equal(x, want)) for x in got],
            topo=str(ag.tensor_topology()))  # fmt: skip
        ag_fn = lambda: ttnn.all_gather(cdev, dim=3, cluster_axis=1, topology=topo)  # noqa: E731
        for inner in (20, 1):
            r = trace_us(ag_fn, inner)
            r.pop("replay_pcc")
            rec(ev="latency", op="all_gather_cand", **r)
    rec(ev="verdict", ok=True)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    rec(ev="done")

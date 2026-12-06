# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC PACK: stock ring all-reduce time vs payload on the REAL 1x4 ring (the [E] behind the -0.49 / -0.27 ms estimate).

Opens the 4-chip mesh (FABRIC_1D_RING), then for the model's all-reduce (``RingHooks``: ``ttnn.all_reduce(cluster_axis=1, topology=Ring)``,
reduce output in DRAM) times, in trace replay (inner = 20 back to back calls, best of 3 windows), the partial ``[1, 1, 32, W]`` bf16 TILE for
W = 64 B (B = 2, 4, 8, 16 = the packed payloads 8 / 16 / 32 / 64 KB per chip) and 2048 (B = 32, the unpacked 128 KB), each with the input in
DRAM and in L1 (the GDN partial is in L1).  One JSON line per case.  A 15 min slot:
  chips.sh acquire <task> 30 0 1 2 3;  chips.sh run <task> -- timeout -s TERM 600 python ring_ar_scaling.py --out X.jsonl
"""
import argparse
import json
import signal
import time

import torch

import ttnn

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument(
    "--widths", default="128,256,512,1024,2048", help="columns of the partial (64 B for B users; 2048 = unpacked)"
)
ap.add_argument("--inner", type=int, default=20)
ap.add_argument("--replays", type=int, default=20)
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
fo = open(args.out, "a") if args.out else None


def emit(**r):
    s = json.dumps(r)
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=96 << 20)
n = mesh.get_num_devices()
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


def trace_us(fn):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    keep = [fn() for _ in range(args.inner)]
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    best, mean = 1e9, 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(args.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        us = (time.perf_counter() - t0) / (args.replays * args.inner) * 1e6
        best, mean = min(best, us), mean + us / 3
    ttnn.release_trace(mesh, tid)
    del keep
    return round(best, 2), round(mean, 2)


try:
    emit(ev="mesh", shape=list(mesh.shape), ids=list(mesh.get_device_ids()), n=n)
    for w in [int(x) for x in args.widths.split(",")]:
        for src_name, src_mc in (("dram", DRAM), ("l1", L1)):
            part = ttnn.from_torch(
                torch.randn(n, 1, 32, w), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), memory_config=src_mc,
            )  # fmt: skip
            for out_name, out_mc in (("dram", DRAM),):
                try:
                    best, mean = trace_us(
                        lambda: ttnn.all_reduce(part, cluster_axis=1, topology=ttnn.Topology.Ring, memory_config=out_mc)
                    )
                    emit(
                        ev="time",
                        op="all_reduce",
                        width=w,
                        users=w // 64 if w != 2048 else 32,
                        kb=32 * w * 2 // 1024,
                        src=src_name,
                        out=out_name,
                        us=best,
                        mean_us=mean,
                    )
                except Exception as e:  # noqa: BLE001
                    emit(ev="fail", width=w, src=src_name, err=str(e)[:300])
            ttnn.deallocate(part)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    emit(ev="done")

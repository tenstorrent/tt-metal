# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-E2 collective half: the 10 all-reduces of one Dflash2 draft round (2 per layer: o_proj and down_proj partials, 5 layers) on the REAL 1x4 ring, [32, 2048] bf16 TILE (B = 4 lanes x 8 rows = 32 rows), DRAM in / out.

Times, in trace replay, ``--inner`` (default 10 = one round) back-to-back ``ttnn.all_reduce(cluster_axis=1)`` per topology (Ring, Linear); prints per-call us and the 10-call round total (best / median of 5 windows) and writes one JSON.
D (G-E2) = max over the 4 ranks of ``draft_ge2.py``'s traced ms + this round total (the serialised model: the partial of layer l waits for its all-reduce; overlap with compute is not credited).
Sequence: the compute between the all-reduces is NOT in this bench (pure collective time, the pessimistic add).

    bin/chips.sh run ke_ge2 -- timeout -s TERM 600 python <this file> --out X.json          (the claim = chips 0 1 2 3; run it AFTER the four single-chip ranks, not alongside)
"""

import argparse
import json
import signal
import time

import torch

import ttnn

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument("--inner", type=int, default=10)
ap.add_argument("--replays", type=int, default=50)
ap.add_argument("--widths", default="2048", help="columns of the partial; 2048 = the draft's hidden")
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=96 << 20)
n = mesh.get_num_devices()
res = dict(mesh=list(mesh.shape), ids=list(mesh.get_device_ids()), cases=[], inner=args.inner)


def trace_us(fn):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    keep = [fn() for _ in range(args.inner)]
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    w = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(args.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        w.append((time.perf_counter() - t0) / (args.replays * args.inner) * 1e6)
    ttnn.release_trace(mesh, tid)
    del keep
    w.sort()
    return round(w[2], 2), round(w[0], 2)


try:
    for width in [int(x) for x in args.widths.split(",")]:
        part = ttnn.from_torch(
            torch.randn(n, 1, 32, width), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )  # fmt: skip
        for name, topo in (("ring", ttnn.Topology.Ring), ("linear", ttnn.Topology.Linear)):
            try:
                med, mn = trace_us(
                    lambda: ttnn.all_reduce(part, cluster_axis=1, topology=topo, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                )
                c = dict(
                    width=width,
                    topology=name,
                    median_us=med,
                    min_us=mn,
                    round_ms_median=round(med * args.inner / 1e3, 4),
                    round_ms_min=round(mn * args.inner / 1e3, 4),
                )
            except Exception as e:  # noqa: BLE001
                c = dict(width=width, topology=name, error=str(e).strip().splitlines()[0][:240])
            res["cases"].append(c)
            print(json.dumps(c), flush=True)
        ttnn.deallocate(part)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
if args.out:
    json.dump(res, open(args.out, "w"))
ok = [c for c in res["cases"] if "round_ms_median" in c]
print(
    "SUMMARY ke_ar "
    + " ".join(f"{c['topology']}_w{c['width']}: {c['median_us']}us/AR = {c['round_ms_median']}ms/round" for c in ok)
    + f" ({len(ok)}/{len(res['cases'])} ok)"
)

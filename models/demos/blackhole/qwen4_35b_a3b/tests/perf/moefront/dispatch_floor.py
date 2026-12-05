# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What does a program SHAPE cost to launch?  Empty kernels, trace replay (us per launch, median / min), for a ladder of shapes up
to the moe_front one.  One chip, one process:  chips.sh run b2-moeblock -- timeout -s TERM 300 python dispatch_floor.py --noc-json N"""

import argparse
import json
import os

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, trace_time
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_front as mf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp

ap = argparse.ArgumentParser()
ap.add_argument("--noc-json", required=True)
ap.add_argument("--only", default="")
ap.add_argument("--out", default="")
a = ap.parse_args()
NOOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "noop.cpp")
noc = {tuple(int(v) for v in k.split(",")): tuple(v) for k, v in json.load(open(a.noc_json)).items()}

mesh = open_dev()
try:
    routing_l1 = mf.routing_l1_config(mesh)
    g0 = routing_l1.shard_spec.grid.ranges()[0].start
    grid = mesh.compute_with_storage_grid_size()
    lay = mf.Layout(noc, (g0.x, g0.y), (grid.x, grid.y))
    t = fp.allocate((1, 1, 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    cs = lambda *cells: mf._cores(*[(c, c) for c in cells])  # noqa: E731
    W, D, G, RG = lay.worker_set, lay.red_set, lay.gather_set, lay.rgather_set
    one = cs((0, 0))
    rect = mf._cores(((0, 0), (6, 9)))

    def cbs(n, cores):
        return [fp.cb_descriptor(i, ttnn.bfloat16, 2048, 1, cores) for i in range(n)]

    def args(cores_list, nwords):
        return [(ttnn.CoreCoord(*c), list(range(nwords))) for c in cores_list]

    def k3(cores, cl=None, nw=(0, 0, 0)):
        cl = cl or []
        return [
            fp.writer_kernel(NOOP, cores, [], args(cl, nw[0])),
            fp.reader_kernel(NOOP, cores, [], args(cl, nw[1])),
            fp.compute_kernel(NOOP, cores, [], args(cl, nw[2])),
        ]

    shapes = {
        "1core_1k": lambda: ([fp.writer_kernel(NOOP, one, [], [])], []),
        "W_1k": lambda: ([fp.writer_kernel(NOOP, W, [], [])], []),
        "W_3k": lambda: (k3(W), []),
        "rect70_3k": lambda: (k3(rect), []),
        "W_3k_cb19": lambda: (k3(W), cbs(19, W)),
        "W_3k_cb4": lambda: (k3(W), cbs(4, W)),
        "W_3k_args": lambda: (k3(W, lay.workers, (16, 15, 2)), []),
        "W_3k_args_common_only": lambda: (k3(W), []),
        "W_D_6k": lambda: (k3(W) + k3(D), []),
        "W_D_G_RG_11k": lambda: (k3(W) + k3(D) + k3(G) + k3(RG)[:2], []),
        "W_D_G_RG_11k_cb19": lambda: (
            k3(W) + k3(D) + k3(G) + k3(RG)[:2],
            cbs(19, mf._cores(*[(c, c) for c in lay.workers + lay.reducers + [lay.gather, lay.rgather]])),
        ),
    }
    res = {}
    for name, mk in shapes.items():
        if a.only and name not in a.only.split(","):
            continue
        ks, cb = mk()
        prog = fp.program_descriptor(ks, cbs=cb)
        r = trace_time(mesh, lambda: (ttnn.generic_op([t, t], prog), None)[1], secs=0.6, min_windows=6)
        res[name] = (r["median_us"], r["min_us"])
        print(f"FLOOR {name:28s} median {r['median_us']:.2f} min {r['min_us']:.2f}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
finally:
    ttnn.close_mesh_device(mesh)

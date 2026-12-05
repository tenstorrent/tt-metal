# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-RINGLITE S3: where does the L1 go when the model's stock all_reduce / all_gather run on the 1x4 ring?  (L1 allocator view after each call.)
Run: chips.sh run b5-ringlite -- timeout -s TERM 300 python s3_l1_probe.py [--l1-small N]"""

import argparse
import json
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--l1-small", type=int, default=0)
ap.add_argument("--n", type=int, default=12)
a = ap.parse_args()
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
kw = dict(l1_small_size=a.l1_small) if a.l1_small else {}
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64 << 20, **kw)


def l1():
    mv = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
    return mv.total_bytes_allocated_per_bank, mv.total_bytes_free_per_bank, mv.largest_contiguous_bytes_free_per_bank


def rec(**k):
    print(json.dumps(k), flush=True)


try:
    rec(ev="start", l1_alloc_free_largest=l1(), l1_small=a.l1_small)
    hosts = [
        ttnn.from_torch(torch.randn(1, 1, 32, 2048).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        for _ in range(4)
    ]
    dev = ttnn.to_device(ttnn.from_host_shards(hosts, mesh.shape), mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    keep = []
    for i in range(a.n):
        r = ttnn.all_reduce(dev, cluster_axis=1, topology=ttnn.Topology.Ring)
        ttnn.synchronize_device(mesh)
        rec(ev="all_reduce", i=i, l1_alloc_free_largest=l1())
        keep.append(r)
    del keep, r
    ttnn.synchronize_device(mesh)
    rec(ev="after_free", l1_alloc_free_largest=l1())
    cand = ttnn.to_device(
        ttnn.from_host_shards([ttnn.from_torch(torch.randn(1, 1, 32, 16), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT) for _ in range(4)], mesh.shape),
        mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )  # fmt: skip
    g = ttnn.all_gather(cand, dim=3, cluster_axis=1, topology=ttnn.Topology.Ring)
    ttnn.synchronize_device(mesh)
    rec(ev="all_gather", l1_alloc_free_largest=l1(), shape=list(g.shape))
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

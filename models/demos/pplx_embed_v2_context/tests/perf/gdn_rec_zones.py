# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device zones of one recurrence program on synthetic inputs (run with TT_METAL_DEVICE_PROFILER=1; the last
program of the profiler's csv is the one to read).

    python gdn_rec_zones.py --heads 16 --chunks 33 [--set NAME=value,...]"""

import argparse

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt import placement
from models.demos.pplx_embed_v2_context.tt.gated_deltanet import gdn_const_tiles
from models.demos.pplx_embed_v2_context.tt.gdn import rec

p = argparse.ArgumentParser()
p.add_argument("--heads", type=int, default=16)
p.add_argument("--chunks", type=int, default=33)
p.add_argument("--set", default="")
a = p.parse_args()
rec.LIGHT_ZONES = 1
for kv in filter(None, a.set.split(",")):
    k, v = kv.split("=")
    old = getattr(rec, k)
    setattr(rec, k, v in ("1", "True") if isinstance(old, bool) else type(old)(v))
dev = ttnn.open_device(device_id=0, trace_region_size=20_000_000)
try:
    b, s = a.heads // 16, a.chunks * 32
    torch.manual_seed(0)
    L1 = ttnn.L1_MEMORY_CONFIG if b == 1 else ttnn.DRAM_MEMORY_CONFIG
    up = lambda t, d: ttnn.from_torch(t, dtype=d, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=L1)
    nrm = lambda t: t / t.norm(dim=-1, keepdim=True)
    q, k = (up(nrm(torch.randn(a.heads, a.chunks, 32, 128)), ttnn.bfloat8_b) for _ in range(2))
    v = up(torch.randn(b, s, 2048), ttnn.bfloat8_b)
    beta, g = up(torch.rand(b, s, 16), ttnn.float32), up(-0.01 * torch.rand(b, s, 16), ttnn.float32)
    dec = up(torch.full((b, s, 128), 0.9), ttnn.float32)
    op = rec.GdnRec(dev)
    with placement.few_rows(b * s, True):
        for _ in range(2):
            o, fs = op(
                q,
                k,
                v,
                g,
                beta,
                *gdn_const_tiles(dev, 32),
                None,
                16,
                o_dtype=ttnn.bfloat8_b,
                reset_chunks=33,
                fid="2",
                dec=dec,
            )
            ttnn.synchronize_device(dev)
    plan = op._plan(a.heads, a.chunks, 4)
    ttnn.ReadDeviceProfiler(dev)
    print(
        "plan",
        {k: plan[k] for k in ("nv", "nbuf", "nph", "nx", "num", "den")},
        "receivers",
        len(plan["rcv"]),
        "producers",
        len(plan["prod"]),
    )
finally:
    ttnn.close_device(dev)

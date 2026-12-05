# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA microbench (ONE chip via chips.sh): trace-replay time of one fused qsa_q4 program on synthetic data (shapes of the Qwen4 chain).
--prog main_tail | post | selection ; --rows lanes (tile rows, <= 32). Prints one JSON line per config."""
import argparse
import json
from types import SimpleNamespace

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, trace_time
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--prog", required=True)
ap.add_argument("--rows", default="32")
ap.add_argument("--variant", default="")
a = ap.parse_args()
dev = open_dev(64)
bf, u32, tile, rm, DRAM = ttnn.bfloat16, ttnn.uint32, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
T = lambda t, dt=bf, lay=tile: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, memory_config=DRAM)
g = torch.Generator().manual_seed(0)
C = 8320
for rows in [int(x) for x in a.rows.split(",")]:
    if a.prog == "main_tail":
        y = T(torch.randn(1, 1, rows, 5248, generator=g).bfloat16())
        gam = T(torch.randn(1, 1, 1, 256, generator=g).bfloat16())
        cs = T(torch.randn(1, 1, rows, 64, generator=g).bfloat16())
        staging = T(torch.zeros(1, rows, 32, 512).bfloat16())
        kv = T(torch.zeros(1, 1, 16 * C, 512).bfloat16(), lay=rm)
        starts = torch.arange(rows) * C + 8192
        pos = SimpleNamespace(
            kv_block_start=T(starts.reshape(1, 1, 1, rows).to(torch.int64).to(torch.uint32), u32, rm),
            kv_row_hit=T(torch.zeros(1, rows, 32, 1).bfloat16()),
        )

        if (
            a.variant == "live16"
        ):  # experiment: staging cores for lanes 0..15 only (pair 0), the other lanes skip the cache write
            orig = qsa_q4.qb._lane_cores
            qsa_q4.qb._lane_cores = lambda rows_, first, stride=1: orig(16, first, stride)

        def fn():
            q = qsa_q4.main_tail(
                y, y, y, pos, gam, gam, cs, cs, staging, kv, lane_rows=0, qg_first=20, k_first=148, v_first=156
            )
            ttnn.deallocate(q)

    elif a.prog == "post":
        y = T(torch.randn(1, 1, rows, 5248, generator=g).bfloat16())
        att = T(torch.randn(1, 32, rows, 256, generator=g).bfloat16(), lay=rm)

        def fn():
            ttnn.deallocate(qsa_q4.post_attention(att, y, qg_first=20))

    elif a.prog == "selection":
        ids = T(torch.randint(0, 2048, (1, 1, rows, 512), generator=g).to(torch.int64).to(torch.uint32), u32, rm)
        pad = T(torch.full((1, 1, 1, 32), 0xFFFFFFFF, dtype=torch.int64).to(torch.uint32), u32, rm)
        offs = T(torch.arange(2048).repeat(1, 1, 32, 1).to(torch.int64).to(torch.uint32), u32, rm)
        keep = T(torch.full((1, 1, 32, 2080), 0xFFFFFFFF, dtype=torch.int64).to(torch.uint32), u32, rm)
        fill = T(torch.zeros(1, 1, 32, 2080, dtype=torch.int64).to(torch.uint32), u32, rm)

        def fn():
            ttnn.deallocate(
                qsa_q4.selection_row(ids, pad, offs, keep, fill, live=(0, 16) if a.variant == "live16" else None)
            )

    fn()
    ttnn.synchronize_device(dev)
    r = trace_time(dev, fn, reps=10, secs=0.6, min_windows=8, replays=5)
    d = dict(prog=a.prog, rows=rows, variant=a.variant, **{k: r[k] for k in ("median_us", "min_us")})
    print(json.dumps(d), flush=True)
    open(a.out, "a").write(json.dumps(d) + "\n")
ttnn.close_mesh_device(dev)

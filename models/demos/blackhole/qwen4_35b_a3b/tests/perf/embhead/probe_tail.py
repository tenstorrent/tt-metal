# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Probe (ONE chip, via chips.sh): stock-op candidates for the per-chip argmax over the bf16 logits [1,1,32,62080].
One JSON line per variant: trace-replay us (median/min) + whether the result equals torch max/argmax (first-max on ties).
"""

import argparse
import json
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, trace_time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--only", default="")
ap.add_argument("--secs", type=float, default=1.0)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


dev = open_dev()
rec(ev="open", visible=os.environ.get("TT_VISIBLE_DEVICES"))
N = 62080
g = torch.Generator().manual_seed(3)
x = (torch.randn(32, N, generator=g) * 3).bfloat16()
ref_max, ref_arg = x.float().max(1)
dram, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
lg_dram = ttnn.from_torch(
    x.reshape(1, 1, 32, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dram
)
lg_l1 = ttnn.from_torch(
    x.reshape(1, 1, 32, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=l1
)
want = set(a.only.split(",")) if a.only else None


def run(name, fn, check=None):
    if want and name not in want:
        return
    try:
        out = fn()
        ok = check(out) if check else None
        t = trace_time(dev, fn, reps=3, secs=a.secs)
        rec(ev="time", variant=name, ok=ok, **t)
    except Exception as e:
        rec(ev="time", variant=name, error=" | ".join(l.strip() for l in str(e).splitlines() if l.strip())[:300])


def host(t):
    return ttnn.to_torch(t).float()


# 1. direct reductions
run(
    "max_tile_dram",
    lambda: ttnn.max(lg_dram, dim=-1, keepdim=True),
    lambda o: torch.equal(host(o).reshape(32), ref_max),
)
run(
    "max_tile_l1",
    lambda: ttnn.max(lg_l1, dim=-1, keepdim=True, memory_config=l1),
    lambda o: torch.equal(host(o).reshape(32), ref_max),
)
rm = lambda: ttnn.to_layout(lg_dram, ttnn.ROW_MAJOR_LAYOUT)
run("to_rm", rm)
lg_rm = ttnn.to_layout(lg_dram, ttnn.ROW_MAJOR_LAYOUT)
run(
    "argmax_rm",
    lambda: ttnn.argmax(lg_rm, dim=-1, keepdim=False),
    lambda o: torch.equal(ttnn.to_torch(o).reshape(32).long(), ref_arg),
)
run(
    "argmax_rm_mc",
    lambda: ttnn.argmax(lg_rm, dim=-1, keepdim=False, use_multicore=True),
    lambda o: torch.equal(ttnn.to_torch(o).reshape(32).long(), ref_arg),
)
run(
    "argmax_tile_mc",
    lambda: ttnn.argmax(lg_dram, dim=-1, keepdim=False, use_multicore=True),
    lambda o: torch.equal(ttnn.to_torch(o).reshape(32).long(), ref_arg),
)
run(
    "topk1_tile",
    lambda: ttnn.topk(lg_dram, 1, dim=-1),
    lambda o: torch.equal(ttnn.to_torch(o[1]).reshape(32).long(), ref_arg),
)
run(
    "topk32_tile",
    lambda: ttnn.topk(lg_dram, 32, dim=-1),
    lambda o: torch.equal(ttnn.to_torch(o[1]).reshape(32, 32)[:, 0].long(), ref_arg),
)
run("sampling_ops_absent", lambda: None)


# 2. transpose + batched reduce-H trick (max of [97,640,32] over dim -2, then over the 97 groups)
def tr_max(src, mc):
    t = ttnn.transpose(src, -2, -1, memory_config=mc)  # [1,1,62080,32]
    b = ttnn.reshape(t, (97, 1, 640, 32))
    m1 = ttnn.max(b, dim=-2, keepdim=True, memory_config=mc)  # [97,1,1,32]
    m1r = ttnn.reshape(m1, (1, 1, 97, 32))
    m2 = ttnn.max(m1r, dim=-2, keepdim=True, memory_config=mc)  # [1,1,1,32]
    return m2


run("tr_max_dram", lambda: tr_max(lg_dram, dram), lambda o: torch.equal(host(o).reshape(32), ref_max))
run("tr_max_l1", lambda: tr_max(lg_l1, l1), lambda o: torch.equal(host(o).reshape(32), ref_max))
run("transpose_only_l1", lambda: ttnn.transpose(lg_l1, -2, -1, memory_config=l1))
rec(ev="done")
ttnn.close_mesh_device(dev)

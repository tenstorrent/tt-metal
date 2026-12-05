# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-EXPERTS P3 R0: the routed-gain trim folded into the block's combine add (stock ``ttnn.add`` with a fused unary
pre-activation on the routed operand: out = TRIM * routed + shared, no extra op).  Checks the numbers against torch and times
plain add vs fused add under trace.  Run ONLY as
  chips.sh run b2-experts -- timeout -s TERM 300 env PYTHONPATH=<wt> python bench_trim.py --out <jsonl>"""

import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--trim", type=float, default=1.0091)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=16 << 20)
try:
    g = torch.Generator().manual_seed(0)
    r = torch.randn(1, 1, 32, 2048, generator=g).to(torch.bfloat16)
    s = torch.randn(1, 1, 32, 2048, generator=g).to(torch.bfloat16)
    DR, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
    tr = ttnn.from_torch(r, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
    ts = ttnn.from_torch(s, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=L1)
    act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, a.trim)]
    fns = {
        "add_plain": lambda: ttnn.add(tr, ts, memory_config=DR, dtype=ttnn.bfloat16),
        "add_trim_fused": lambda: ttnn.add(
            tr, ts, memory_config=DR, dtype=ttnn.bfloat16, input_tensor_a_activations=act
        ),
    }
    want = {"add_plain": r.float() + s.float(), "add_trim_fused": r.float() * a.trim + s.float()}
    for name, fn in fns.items():
        got = ttnn.to_torch(fn()).float()
        err = float((got - want[name]).abs().max())
        rel = float((got - want[name]).norm() / want[name].norm())
        _, med, mn, mx = es.time_trace(mesh, fn, reps=10, windows=8)
        rec(
            ev=name,
            trim=a.trim,
            max_abs_err=err,
            rel_l2=rel,
            median_us=round(med, 2),
            min_us=round(mn, 2),
            max_us=round(mx, 2),
        )
    # effective gain of the fused unary scale: <got, r> / <r, r> with a zero shared operand, for several constants
    z = ttnn.from_torch(
        torch.zeros_like(r), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=L1
    )
    for c in (1.0, 1.0091, 1.0078125, 1.0156, 1.0182, 1.0100):
        got = ttnn.to_torch(
            ttnn.add(
                tr,
                z,
                memory_config=DR,
                dtype=ttnn.bfloat16,
                input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, c)],
            )
        ).float()
        rf = r.float()
        rec(ev="eff_gain", const=c, gain=float((got * rf).sum() / (rf * rf).sum()), want=c)
finally:
    ttnn.close_mesh_device(mesh)

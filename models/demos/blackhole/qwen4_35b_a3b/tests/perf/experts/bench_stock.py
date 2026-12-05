# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-EXPERTS bench: stock moe_compute on ONE chip.  Run ONLY as
  chips.sh run b2-experts -- python bench_stock.py --mode pcc|perf|sweep [--geo ep4|ep2tp2] [--wdtype bfp4|bfp8] ...
One JSON line per record into --out (and stdout).  Env knobs of the op (TT_METAL_MOE_COMPUTE_KERNEL=ring|expert_rows,
TT_METAL_MOE_COMPUTE_ROW_TILES=n) are read from the environment at the first call: one process per setting."""

import argparse
import json
import os
import subprocess
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["pcc", "perf", "sweep"])
ap.add_argument("--geo", default="ep4", choices=["ep4", "ep2tp2"])
ap.add_argument("--wdtype", default="bfp4", choices=["bfp4", "bfp8"])
ap.add_argument("--fidelity", default="LoFi")
ap.add_argument("--fp32acc", action="store_true")
ap.add_argument("--actives", default="")  # sweep: comma list; default per geo
ap.add_argument("--draws", type=int, default=5)  # perf: random routings timed
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--windows", type=int, default=12)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="")
a = ap.parse_args()

geo = es.EP4 if a.geo == "ep4" else es.EP2TP2
wdt = {"bfp4": ttnn.bfloat4_b, "bfp8": ttnn.bfloat8_b}[a.wdtype]
fo = open(a.out, "a")
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)
).stdout.strip()
META = dict(
    commit=commit,
    chips=os.environ.get("TT_VISIBLE_DEVICES"),
    geo=a.geo,
    inter=geo.inter,
    experts=geo.local_experts,
    wdtype=a.wdtype,
    fidelity=a.fidelity,
    fp32acc=a.fp32acc,
    kernel_env=os.environ.get("TT_METAL_MOE_COMPUTE_KERNEL", "auto"),
    row_tiles_env=os.environ.get("TT_METAL_MOE_COMPUTE_ROW_TILES"),
    tag=a.tag,
    tokens=geo.tokens,
    hidden=geo.hidden,
    top_k=geo.top_k,
)


def rec(**k):
    s = json.dumps({**META, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def bound_us(active, gbps):
    return active * geo.expert_bytes_bfp4 * (1.0 if a.wdtype == "bfp4" else 1088 / 576) / (gbps * 1e3)


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rec(ev="open", cluster=str(ttnn.cluster.get_cluster_type()), ring=None)
try:
    t0 = time.time()
    se = es.StockExperts(
        mesh, geo, wdtype=wdt, math_fidelity=getattr(ttnn.MathFidelity, a.fidelity), fp32_dest_acc_en=a.fp32acc
    )
    rec(ev="weights_ready", ring=se.ring, secs=round(time.time() - t0, 1), expert_bytes=geo.expert_bytes_bfp4)

    def timed(label, idx, scores, active):
        se.set_inputs(torch.randn(geo.tokens, geo.hidden).to(torch.bfloat16), idx, scores)
        se.pin_l1_routing()
        res = {}
        for name, fn in (("op", se.op_only), ("block", se.block)):
            first_ms, med, mn, mx = es.time_trace(mesh, fn, reps=a.reps, windows=a.windows)
            res[name] = dict(
                first_ms=round(first_ms, 1), median_us=round(med, 2), min_us=round(mn, 2), max_us=round(mx, 2)
            )
        rec(
            ev="perf",
            label=label,
            active=active,
            rows=es.routed_rows(idx, geo),
            bound_us_455=round(bound_us(active, 455), 1),
            bound_us_360=round(bound_us(active, 360), 1),
            bound_us_490=round(bound_us(active, 490), 1),
            **res,
            pct_of_bound455_op=round(100 * bound_us(active, 455) / res["op"]["median_us"], 1),
            pct_of_bound455_block=round(100 * bound_us(active, 455) / res["block"]["median_us"], 1),
        )

    if a.mode == "pcc":
        cases = es.routing_cases(geo)
        for r in es.run_pcc(se, cases, repeats=2):
            rec(ev="pcc_eager", **r)
        for r in es.run_trace_pcc(se, cases[:3] + cases[-2:]):
            rec(ev="pcc_trace", **r)
    elif a.mode == "perf":
        g = torch.Generator().manual_seed(3)
        for i in range(a.draws):
            idx, sc = es.route_random(g, geo)
            timed(f"random{i}", idx, sc, es.active_local(idx, geo))
        idx, sc = es.route_random(
            g, geo, hot_bias={geo.local_lo + 3: 6.0, geo.local_lo + 17: 6.0, geo.local_lo + 40: 6.0}
        )
        timed("hot3", idx, sc, es.active_local(idx, geo))
        idx, sc = es.route_all_on(geo, g)
        timed("all32_on_8", idx, sc, 8)
    else:
        g = torch.Generator().manual_seed(5)
        acts = (
            [int(v) for v in a.actives.split(",")]
            if a.actives
            else ([8, 20, 41, 64] if a.geo == "ep4" else [20, 41, 82, 128])
        )
        for act in acts:
            idx, sc = es.route_active(g, geo, act)
            timed(f"active{act}", idx, sc, act)
finally:
    rec(ev="closing")
    ttnn.close_mesh_device(mesh)
rec(ev="closed")

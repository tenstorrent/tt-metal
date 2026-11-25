"""b54 (hy4opt2): device plan builder (TP32PF_PLAN_IMPL 2 = stock single core, 3 = multi-core) vs the host plan (hy4_tp32pf_plan.build_plan): bit-exact compare + traced time.
Env: TT (2048), NC (110), SKEWS ("0,1,2,pad"), SEEDS (3). Single chip (open 1x1)."""
import json
import os
import statistics
import time

import torch

import ttnn
from models.demos.blackhole.hy4_preview.tests.dev_tp32pf_pipe import plan_eq, rows_eq
from models.demos.blackhole.hy4_preview.tt.hy4_tp32_prefill import Tp32PlanBuilder
from models.demos.blackhole.hy4_preview.tt.hy4_tp32pf_plan import build_plan

TT = int(os.environ.get("TT", "2048"))
NC = int(os.environ.get("NC", "110"))
NE = 256


def res(**kw):
    print("RES " + json.dumps(kw), flush=True)


def traced_us(md, fn, n=6, rep_=2):
    def body():
        for _ in range(rep_):
            fn()

    body()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    body()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.synchronize_device(md)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ts.append((time.perf_counter() - t0) / rep_ * 1e6)
    ttnn.release_trace(md, tid)
    return round(statistics.median(ts), 1)


def make_routes(kind, seed):
    g = torch.Generator().manual_seed(seed)
    if (
        kind == "pad"
    ):  # 1 real row (512 tokens, skewed) + 3 pad rows of identical tokens (identical routes), like the 4-row chunk with one request
        pop = torch.exp(torch.randn(NE, generator=g) * 0.7)
        ids = torch.stack([torch.multinomial(pop, 8, replacement=False, generator=g) for _ in range(TT)])
        padr = ids[0].clone()
        ids[TT // 4 :] = padr
    else:
        pop = torch.exp(torch.randn(NE, generator=g) * 0.7 * float(kind))
        ids = torch.stack([torch.multinomial(pop, 8, replacement=False, generator=g) for _ in range(TT)])
    sc = torch.rand(TT, 8, generator=g) + 0.1
    return ids, sc / sc.sum(1, keepdim=True)


def main():
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384, trace_region_size=100_000_000)
    try:
        pb = Tp32PlanBuilder(md, nc=NC)
        for kind in os.environ.get("SKEWS", "0,1,2,pad").split(","):
            for seed in range(int(os.environ.get("SEEDS", "3"))):
                ids, sc = make_routes(kind, seed)
                pl = build_plan(ids, sc, nc=NC, xl1=False)
                sbits = sc.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
                route_t = torch.cat([ids.to(torch.int32), sbits], dim=1).reshape(1, 1, TT // 32, 512).to(torch.int32)
                route = ttnn.from_torch(
                    route_t,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=md,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ptd = pb(route, TT)
                ttnn.synchronize_device(md)
                gh = lambda t_, shp: ttnn.to_torch(t_).reshape(shp)
                eq = {
                    "plan": plan_eq(gh(ptd.plan, pl.plan.shape), pl.plan),
                    "gidx": rows_eq(gh(ptd.gidx, pl.gidx.shape), pl.gidx, pl.mt_used),
                    "dest": rows_eq(gh(ptd.dest, pl.dest.shape), pl.dest, pl.mt_used),
                    "sc": rows_eq(gh(ptd.sc, pl.sc.shape).float(), pl.sc.float(), pl.mt_used, per=1024),
                }
                us = traced_us(md, lambda: pb(route, TT, ptd)) if os.environ.get("TIME", "1") == "1" else None
                ttnn.synchronize_device(md)
                eq_after = {
                    "plan": plan_eq(gh(ptd.plan, pl.plan.shape), pl.plan),
                    "gidx": rows_eq(gh(ptd.gidx, pl.gidx.shape), pl.gidx, pl.mt_used),
                    "dest": rows_eq(gh(ptd.dest, pl.dest.shape), pl.dest, pl.mt_used),
                    "sc": rows_eq(gh(ptd.sc, pl.sc.shape).float(), pl.sc.float(), pl.mt_used, per=1024),
                }
                res(
                    event="plan",
                    impl=os.environ.get("TP32PF_PLAN_IMPL", "2"),
                    kind=kind,
                    seed=seed,
                    mt_used=pl.mt_used,
                    maxexp=max(pl.mts),
                    exact=eq,
                    all_exact=all(eq.values()),
                    exact_after_replays=all(eq_after.values()),
                    traced_us=us,
                )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()

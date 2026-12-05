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
ap.add_argument("--mode", required=True, choices=["pcc", "perf", "sweep", "parts", "tilize", "redplace", "soak"])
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
ap.add_argument("--tail", default="legacy", choices=["legacy", "lean"])
ap.add_argument("--route", default="copy", choices=["copy", "pinned"])
ap.add_argument("--sharded-out", action="store_true")
ap.add_argument("--ohsd", type=int, default=1)
ap.add_argument("--no-fill", action="store_true")  # P3 R0: needs --mask-scores
ap.add_argument("--mask-scores", action="store_true")  # zero the reduce scores of non-local slots (router tail's job)
ap.add_argument(
    "--poison", type=float, default=0.0
)  # no-fill stress: junk of this scale over the combine buffer before each call
ap.add_argument(
    "--combine-trim", type=float, default=0.0
)  # pcc: x TRIM fused into a combine add (stock ttnn.add) after the reduce
ap.add_argument("--cases", type=int, default=60)  # soak: number of varied routings replayed from ONE trace
ap.add_argument(
    "--neg-no-mask", action="store_true"
)  # NEGATIVE control: no-fill with the mask switched off after construction (must FAIL)
ap.add_argument(
    "--tile-mem", default="sharded", choices=["sharded", "l1", "dram"]
)  # where the tilized combine stack goes
ap.add_argument("--x-l1", action="store_true")  # moe_compute's activation in L1 interleaved instead of DRAM
ap.add_argument("--trim", type=float, default=1.0)  # scale of the reduce scores (1/0.991 for LoFi)
a = ap.parse_args()

geo = es.ep4() if a.geo == "ep4" else es.ep2tp2()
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
    tail=a.tail,
    route=a.route,
    sharded_out=a.sharded_out,
    ohsd=a.ohsd,
    fidelity=a.fidelity,
    fp32acc=a.fp32acc,
    fill=not a.no_fill,
    mask_scores=a.mask_scores,
    trim=a.trim,
    combine_trim=a.combine_trim,
    neg_no_mask=a.neg_no_mask,
    tile_mem=a.tile_mem,
    poison=a.poison,
    x_l1=a.x_l1,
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
        mesh,
        geo,
        wdtype=wdt,
        math_fidelity=getattr(ttnn.MathFidelity, a.fidelity),
        fp32_dest_acc_en=a.fp32acc,
        tail=a.tail,
        route=a.route,
        sharded_out=a.sharded_out,
        ohsd=a.ohsd,
        fill=not a.no_fill,
        score_trim=a.trim,
        mask_scores=a.mask_scores,
    )
    if a.tile_mem == "l1":
        se.tile_mem = ttnn.L1_MEMORY_CONFIG
    elif a.tile_mem == "dram":
        se.tile_mem = ttnn.DRAM_MEMORY_CONFIG
    if a.neg_no_mask:
        se.mask_scores = False
    if a.poison:
        se.enable_poison(a.poison)
    if a.x_l1:  # the router tail / x_rows op can leave x in L1 for free
        se.x = ttnn.from_torch(
            torch.zeros(1, geo.tokens, geo.hidden),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=se._rep,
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
        post = None
        if a.combine_trim:
            zero = ttnn.from_torch(
                torch.zeros(1, 1, geo.tokens, geo.hidden),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )  # stands for the shared-expert partial
            act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, a.combine_trim)]
            post = lambda red: ttnn.add(
                red, zero, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16, input_tensor_a_activations=act
            )
        for r in es.run_pcc(se, cases, repeats=2, post=post):
            rec(ev="pcc_eager", **r)
        if a.route == "copy":  # pinned shards are re-created per call: not trace-replayable with new routing
            for r in es.run_trace_pcc(se, cases[:3] + cases[-2:]):
                rec(ev="pcc_trace", **r)
    elif a.mode == "parts":
        # the block's pieces timed one by one (natural routing): where the non-expert time of the block goes
        g = torch.Generator().manual_seed(3)
        idx, sc = es.route_random(g, geo)
        se.set_inputs(torch.randn(geo.tokens, geo.hidden).to(torch.bfloat16), idx, sc)
        ttnn.deallocate(se.block())
        stack = ttnn.to_layout(
            ttnn.unsqueeze(se.out, dim=1), ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=0.0
        )
        stack_dram = ttnn.to_layout(
            ttnn.unsqueeze(se.out, dim=1), ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, pad_value=0.0
        )
        ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        reduce = lambda st: ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
            st,
            se.idx,
            se.mapping,
            reduce_dim=0,
            split_size=geo.hidden,
            cluster_axis=0,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            scores_tensor=se.scores,
            num_shared_experts=0,
            shared_expert_scale=1.0,
            compute_kernel_config=ckc,
        )[0]
        t3 = (1, geo.tokens, geo.top_k)
        parts = {
            "fill": lambda: ttnn.fill(se.out, 0.0, output_tensor=se.out),
            "idx_to_l1": lambda: ttnn.to_memory_config(ttnn.reshape(se.idx, t3), se.routing_l1),
            "scores_to_l1": lambda: ttnn.to_memory_config(ttnn.reshape(se.scores, t3), se.routing_l1),
            "to_layout_l1": lambda: ttnn.to_layout(
                ttnn.unsqueeze(se.out, dim=1), ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=0.0
            ),
            "to_layout_dram": lambda: ttnn.to_layout(
                ttnn.unsqueeze(se.out, dim=1), ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, pad_value=0.0
            ),
            "fast_reduce_l1_in": lambda: reduce(stack),
            "fast_reduce_dram_in": lambda: reduce(stack_dram),
        }
        for name, fn in parts.items():
            first_ms, med, mn, mx = es.time_trace(mesh, fn, reps=a.reps, windows=a.windows)
            rec(ev="part", part=name, median_us=round(med, 2), min_us=round(mn, 2), max_us=round(mx, 2))
    elif a.mode == "tilize":
        # RM [k, T, H] combine buffer -> TILE [k,1,T,H] variants (the 94 us of the P0 block)
        rows = geo.top_k * geo.tokens
        L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        flat = ttnn.reshape(se.out, (rows, geo.hidden))
        variants = {
            "to_layout_4d_l1": lambda: ttnn.to_layout(
                ttnn.unsqueeze(se.out, dim=1), ttnn.TILE_LAYOUT, memory_config=L1, pad_value=0.0
            ),
            "to_layout_2d_l1": lambda: ttnn.to_layout(flat, ttnn.TILE_LAYOUT, memory_config=L1, pad_value=0.0),
            "tilize_2d_l1": lambda: ttnn.tilize(flat, memory_config=L1, use_multicore=True),
            "tilize_2d_dram": lambda: ttnn.tilize(flat, memory_config=DR, use_multicore=True),
            "tilize_3d_l1": lambda: ttnn.tilize(se.out, memory_config=L1, use_multicore=True),
        }
        for name, fn in variants.items():
            try:
                first_ms, med, mn, mx = es.time_trace(mesh, fn, reps=a.reps, windows=a.windows)
                rec(ev="part", part=name, median_us=round(med, 2), min_us=round(mn, 2), max_us=round(mx, 2))
            except Exception as e:  # a variant the op refuses is a result, not a crash
                rec(ev="part_error", part=name, error=str(e)[:300])
                break
    elif a.mode == "soak":
        for r in es.run_trace_pcc(se, es.soak_cases(geo, a.cases)):
            rec(ev="pcc_trace", **r)
    elif a.mode == "redplace":
        # P3: stock fast reduce with its small inputs (idx / mapping / scores) and its output in L1 instead of DRAM
        g = torch.Generator().manual_seed(3)
        idx, sc = es.route_active(g, geo, 45)
        se.set_inputs(torch.randn(geo.tokens, geo.hidden).to(torch.bfloat16), idx, sc)
        ttnn.deallocate(se.block())
        flat = ttnn.reshape(se.out, (geo.top_k * geo.tokens, geo.hidden))
        stack = ttnn.experimental.view(
            ttnn.tilize(flat, memory_config=se.tile_mem, use_multicore=True), (geo.top_k, 1, geo.tokens, geo.hidden)
        )
        L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        idx_l1, map_l1, sc_l1 = (ttnn.to_memory_config(t, L1) for t in (se.idx, se.mapping, se.scores))

        def red(i, m, c, out_mc):
            return ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
                stack,
                i,
                m,
                reduce_dim=0,
                split_size=geo.hidden,
                cluster_axis=0,
                output_memory_config=out_mc,
                scores_tensor=c,
                num_shared_experts=0,
                shared_expert_scale=1.0,
                compute_kernel_config=se._reduce_ckc,
            )[0]

        variants = {
            "stock_dram_in_dram_out": lambda: red(se.idx, se.mapping, se.scores, DR),
            "dram_in_l1_out": lambda: red(se.idx, se.mapping, se.scores, L1),
            "l1_in_dram_out": lambda: red(idx_l1, map_l1, sc_l1, DR),
            "l1_in_l1_out": lambda: red(idx_l1, map_l1, sc_l1, L1),
        }
        for name, fn in variants.items():
            try:
                first_ms, med, mn, mx = es.time_trace(mesh, fn, reps=a.reps, windows=a.windows)
                rec(ev="part", part=name, median_us=round(med, 2), min_us=round(mn, 2), max_us=round(mx, 2))
            except Exception as e:  # a variant the op refuses is a result, not a crash
                rec(ev="part_error", part=name, error=str(e)[:300])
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

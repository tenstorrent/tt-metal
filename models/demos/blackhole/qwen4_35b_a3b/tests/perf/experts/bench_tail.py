# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-EXPERTS P3 R1: the fused routed TAIL op (experts_tail.RoutedTail) on ONE chip.  Run ONLY as
  chips.sh run b2-experts -- timeout -s TERM 120 env PYTHONPATH=<wt> python bench_tail.py --mode synthetic|block|soak --out <jsonl>
synthetic: random stack / routing / shared against plain torch (no moe_compute); block: the real block (moe_compute + tilize + tail) against
the oracle, timing vs the stock tail; soak: trace replay over many routings.  One JSON line per record."""

import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["synthetic", "block", "soak"])
ap.add_argument("--trim", type=float, default=1.0091)
ap.add_argument("--shared", type=int, default=1)
ap.add_argument("--fidelity", default="LoFi")
ap.add_argument("--cases", type=int, default=40)
ap.add_argument("--actives", default="41,45")
ap.add_argument("--poison", type=float, default=100.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


geo = es.ep4()
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rec(ev="open", mode=a.mode, trim=a.trim, shared=a.shared)
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)
    L1 = ttnn.L1_MEMORY_CONFIG
    tail = et.RoutedTail(mesh, geo, trim=a.trim, with_shared=bool(a.shared))

    def dev(t, dtype, layout, mc):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=mc, mesh_mapper=rep)

    if a.mode == "synthetic":
        from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

        drain = ttnn.experimental.get_moe_tilize_drain_core(
            mesh, 8, auto_output_width_shard_dim(geo.hidden), geo.hidden
        )
        rl1 = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}),
                [geo.tokens, geo.top_k],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(geo.top_k - 1, 0))])
        smem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [32, geo.hidden], ttnn.ShardOrientation.ROW_MAJOR),
        )
        g = torch.Generator().manual_seed(1)
        for name, (idx, sc) in (
            ("random", es.route_random(g, geo)),
            ("active45", es.route_active(g, geo, 45)),
            ("all_on_8", es.route_all_on(geo, g)),
            ("none_local", (torch.full((32, 8), 5, dtype=torch.int64) + torch.arange(8), torch.full((32, 8), 0.125))),
        ):
            stack = (torch.randn(geo.top_k * 32, geo.hidden, generator=g) * 3).to(torch.bfloat16)
            shared = torch.randn(1, 1, 32, geo.hidden, generator=g).to(torch.bfloat16)
            sc = sc.to(torch.bfloat16)
            t_stack = dev(stack, ttnn.bfloat16, ttnn.TILE_LAYOUT, smem)
            t_idx = dev(idx.reshape(1, 32, 8).to(torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, rl1)
            t_sc = dev(sc.reshape(1, 32, 8), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, rl1)
            t_sh = dev(shared, ttnn.bfloat16, ttnn.TILE_LAYOUT, L1)
            out = tail(t_stack, t_idx, t_sc, t_sh if a.shared else None)
            ttnn.synchronize_device(mesh)
            got = ttnn.to_torch(out).float().reshape(32, geo.hidden)
            tiles = et.emulate_score_tiles(
                idx, sc, geo.local_lo, geo.local_experts, et.trim_constant(a.trim), bool(a.shared)
            )
            w = tiles[: geo.top_k, :, 0].float()  # [K, T]
            want = (w[:, :, None] * stack.float().reshape(geo.top_k, 32, geo.hidden)).sum(0)
            if a.shared:
                want = want + shared.float().reshape(32, geo.hidden)
            err = float((got - want).abs().max())
            rec(
                ev="synthetic",
                case=name,
                pcc=es.pcc(got, want),
                max_abs_err=err,
                rel_l2=float((got - want).norm() / want.norm().clamp_min(1e-30)),
                finite=bool(torch.isfinite(got).all()),
            )
    else:
        geo_se = geo
        se = es.StockExperts(
            mesh,
            geo,
            math_fidelity=getattr(ttnn.MathFidelity, a.fidelity),
            fp32_dest_acc_en=True,
            tail="lean",
            route="pinned",
            sharded_out=True,
            ohsd=8,
            fill=False,
            mask_scores=True,
        )
        se.mask_scores, se.score_trim = False, 1.0  # the tail masks / trims itself: feed the RAW router outputs
        se.enable_poison(a.poison) if a.poison else None
        q = [es.quantize_like_device(w, se.wdtype) for w in (se.w0, se.w1, se.w2)]
        sh_host = (torch.randn(1, 1, 32, geo.hidden, generator=torch.Generator().manual_seed(9)) * 0.05).to(
            torch.bfloat16
        )
        sh = dev(sh_host, ttnn.bfloat16, ttnn.TILE_LAYOUT, L1)

        if (
            a.mode == "soak"
        ):  # trace: the L1 routing shards are made INSIDE the traced block (fixed addresses, new bytes per replay)
            se.route = "copy"

        def tail_block():
            if se.route == "copy":
                idx_l1 = ttnn.to_memory_config(ttnn.reshape(se.idx, (1, geo.tokens, geo.top_k)), se.routing_l1)
                sc_l1 = ttnn.to_memory_config(ttnn.reshape(se.scores, (1, geo.tokens, geo.top_k)), se.routing_l1)
            else:
                idx_l1, sc_l1 = se._idx_l1, se._scores_l1
            combine = se._moe_compute(idx_l1, sc_l1)
            flat = ttnn.reshape(combine, (geo.top_k * geo.tokens, geo.hidden))
            tiled = ttnn.tilize(flat, memory_config=se.tile_mem, use_multicore=True)
            return tail(tiled, idx_l1, sc_l1, sh if a.shared else None)

        def check(x, idx, sc, got_dev):
            got = ttnn.to_torch(got_dev).float().reshape(32, geo.hidden)
            if a.shared:
                got = got - sh_host.float().reshape(32, geo.hidden)
            ref = es.reference_partial(x, idx, sc, *q, geo)
            return dict(
                pcc_dev_weights=es.pcc(got, ref),
                gain=float((got * ref).sum() / (ref * ref).sum().clamp_min(1e-30)),
                finite=bool(torch.isfinite(got).all()),
            )

        if a.mode == "block":
            g = torch.Generator().manual_seed(5)
            for name, idx, sc in es.routing_cases(geo):
                x = torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16)
                se.set_inputs(x, idx, sc)
                for r in range(2):
                    se.poison()
                    out = tail_block()
                    ttnn.synchronize_device(mesh)
                    rec(ev="block_eager", case=name, call=r, active=es.active_local(idx, geo), **check(x, idx, sc, out))
            for act in [int(v) for v in a.actives.split(",")]:
                idx, sc = es.route_active(g, geo, act)
                se.set_inputs(torch.randn(geo.tokens, geo.hidden).to(torch.bfloat16), idx, sc)
                res = {}

                def stock_tail():
                    # the stock tail it replaces, with the same shared add (HiFi4 reduce, fill, masked/trimmed scores in place)
                    se.fill, se.mask_scores = True, False
                    red = se.block()
                    return ttnn.add(red, sh, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)

                def production_tail():
                    # the recipe as it runs today: HiFi4 experts, fill, stock reduce, combine add (restored to LoFi afterwards)
                    se.math_fidelity = ttnn.MathFidelity.HiFi4
                    try:
                        return stock_tail()
                    finally:
                        se.math_fidelity = getattr(ttnn.MathFidelity, a.fidelity)

                for label, fn in (
                    ("new_tail_block", tail_block),
                    ("stock_block_plus_add", stock_tail),
                    ("production_hifi4_plus_add", production_tail),
                ):
                    first_ms, med, mn, mx = es.time_trace(mesh, fn, reps=10, windows=12)
                    res[label] = dict(median_us=round(med, 2), min_us=round(mn, 2), max_us=round(mx, 2))
                rec(ev="perf", active=act, rows=es.routed_rows(idx, geo), **res)
        else:  # soak: ONE trace of the new block, replayed over many routings with junk in the combine buffer
            g = torch.Generator().manual_seed(11)
            cases = es.soak_cases(geo, a.cases)
            se.set_inputs(torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16), cases[0][1], cases[0][2])
            _warm = tail_block()  # NOT deallocate: the op returns its persistent output
            del _warm
            ttnn.synchronize_device(mesh)
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            out = tail_block()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ttnn.synchronize_device(mesh)
            for name, idx, sc in cases:
                x = torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16)
                se.set_inputs(x, idx, sc)
                for r in range(2):
                    se.poison()
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    rec(ev="soak", case=name, replay=r, active=es.active_local(idx, geo), **check(x, idx, sc, out))
            ttnn.release_trace(mesh, tid)
finally:
    rec(ev="closing")
    ttnn.close_mesh_device(mesh)

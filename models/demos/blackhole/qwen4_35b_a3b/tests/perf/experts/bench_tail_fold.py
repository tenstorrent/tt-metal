# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-MOE b-fold (QWEN4_R1_FOLD): the R1 tail whose reader builds its act tiles from the ROW_MAJOR combine rows (no tilize op), ONE chip.  Run ONLY as
  chips.sh run b2-moeblock -- timeout -s TERM 120 env PYTHONPATH=<wt> python bench_tail_fold.py --mode synthetic|block --live 4 --out <jsonl>
synthetic: a random RM combine buffer + routing, the stock path (ttnn.tilize + RoutedTail) against the fold on the SAME buffer: live rows must be BIT equal,
rows >= B of the fold must equal the shared partial's rows (finite, even when the dead rows of the buffer hold NaN).  block: moe_compute once, both tails
on its combine buffer (live rows bit equal), then trace-replay timing of moe_compute + tilize + tail against moe_compute + fold tail.
One JSON line per record; stop at the first anomaly (the caller checks the last line)."""

import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["synthetic", "block", "pieces"])
ap.add_argument("--live", type=int, required=True)
ap.add_argument("--trim", type=float, default=1.0091)
ap.add_argument("--fidelity", default="LoFi")
ap.add_argument("--actives", default="8,20", help="empty: skip the trace timing (the simulator has no trace)")
ap.add_argument("--out", required=True)
ap.add_argument("--save", default="", help="save every case's (stock, fold) output bits to this .pt (a simulator run)")
ap.add_argument(
    "--ref",
    default="",
    help="a .pt saved by --save (the simulator): every case is bit-compared with it (mismatch = finding)",
)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


SAVED, REF = {}, (torch.load(a.ref) if a.ref else {})
MISMATCH = []


def bits(t):
    return t.to(torch.bfloat16).contiguous().view(torch.int16)


geo = es.ep4()
B = a.live
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rec(ev="open", mode=a.mode, live=B, trim=a.trim)
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)
    L1 = ttnn.L1_MEMORY_CONFIG
    stock_tail = et.RoutedTail(mesh, geo, trim=a.trim, with_shared=True)
    fold_tail = et.RoutedTail(mesh, geo, trim=a.trim, with_shared=True, fold_live=B)

    def dev(t, dtype, layout, mc):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=mc, mesh_mapper=rep)

    def rows(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(32, geo.hidden)

    def compare(case, s, f, shared_host):
        live_equal = bool(torch.equal(bits(s[:B]), bits(f[:B])))
        dead_is_shared = bool(torch.equal(bits(f[B:]), bits(shared_host.reshape(32, geo.hidden)[B:])))
        r = dict(
            ev="compare",
            case=case,
            live_bit_equal=live_equal,
            dead_rows_eq_shared=dead_is_shared,
            finite=bool(torch.isfinite(f).all()),
            max_abs_live=float((s[:B] - f[:B]).abs().max()),
        )
        SAVED[case] = dict(stock=bits(s).clone(), fold=bits(f).clone())
        if case in REF:  # the simulator's bits for the same deterministic inputs
            r["sim_fold_equal"] = bool(torch.equal(SAVED[case]["fold"], REF[case]["fold"]))
            r["sim_stock_equal"] = bool(torch.equal(SAVED[case]["stock"], REF[case]["stock"]))
            if not (r["sim_fold_equal"] and r["sim_stock_equal"]):
                MISMATCH.append(case)
        elif REF:
            r["sim_ref"] = "missing"
        rec(**r)
        assert live_equal and dead_is_shared and r["finite"], f"anomaly in {case}"

    g = torch.Generator().manual_seed(21)
    shared_host = (torch.randn(1, 1, 32, geo.hidden, generator=g) * 0.05).to(torch.bfloat16)
    sh = dev(shared_host, ttnn.bfloat16, ttnn.TILE_LAYOUT, L1)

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
        for name, (idx, sc) in (
            ("random", es.route_random(g, geo)),
            ("active20", es.route_active(g, geo, 20)),
            ("all_on_8", es.route_all_on(geo, g)),
            ("none_local", (torch.full((32, 8), 5, dtype=torch.int64) + torch.arange(8), torch.full((32, 8), 0.125))),
        ):
            for poison_dead in (False, True):
                clean = (torch.randn(geo.top_k * 32, geo.hidden, generator=g) * 3).to(torch.bfloat16)
                stack = clean.clone()
                if poison_dead:  # dead rows of every slot hold NaN in the buffer the fold reads: it must not touch them
                    for k in range(geo.top_k):
                        stack[k * 32 + B : (k + 1) * 32] = float("nan")
                t_idx = dev(idx.reshape(1, 32, 8).to(torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, rl1)
                t_sc = dev(sc.to(torch.bfloat16).reshape(1, 32, 8), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, rl1)
                out_fold = fold_tail(dev(stack, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, smem), t_idx, t_sc, sh)
                ttnn.synchronize_device(mesh)
                f = rows(out_fold).clone()  # read before the next launch: the output buffer is persistent
                t_clean = dev(clean, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, smem)  # the stock path reads the CLEAN copy
                t_tiled = ttnn.tilize(
                    ttnn.reshape(t_clean, (geo.top_k * 32, geo.hidden)), memory_config=smem, use_multicore=True
                )
                out_stock = stock_tail(t_tiled, t_idx, t_sc, sh)
                ttnn.synchronize_device(mesh)
                compare(f"{name}{'_nanpoison' if poison_dead else ''}", rows(out_stock), f, shared_host)
    elif (
        a.mode == "pieces"
    ):  # trace timing of each piece alone on the same persistent buffers (moe_compute once, outside the traces)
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
        se.mask_scores, se.score_trim = False, 1.0
        idx, sc = es.route_active(g, geo, 20)
        se.set_inputs(torch.randn(geo.tokens, geo.hidden).to(torch.bfloat16), idx, sc)
        combine = se._moe_compute(se._idx_l1, se._scores_l1)
        flat = ttnn.reshape(combine, (geo.top_k * geo.tokens, geo.hidden))
        tiled = ttnn.tilize(flat, memory_config=se.tile_mem, use_multicore=True)
        ttnn.synchronize_device(mesh)
        res = {}
        for label, fn in (
            ("tilize_only", lambda: ttnn.deallocate(ttnn.tilize(flat, memory_config=se.tile_mem, use_multicore=True))),
            ("stock_tail_only", lambda: stock_tail(tiled, se._idx_l1, se._scores_l1, sh)),
            ("fold_tail_only", lambda: fold_tail(flat, se._idx_l1, se._scores_l1, sh)),
            (
                "tilize_then_stock_tail",
                lambda: stock_tail(
                    ttnn.tilize(flat, memory_config=se.tile_mem, use_multicore=True), se._idx_l1, se._scores_l1, sh
                ),
            ),
        ):
            fn()  # eager warm-up: program cache must hold every program before trace capture
            ttnn.synchronize_device(mesh)
            _first, med, mn, mx = es.time_trace(mesh, fn, reps=10, windows=12)
            res[label] = dict(median_us=round(med, 2), min_us=round(mn, 2), max_us=round(mx, 2))
        rec(ev="pieces", live=B, **res)
    else:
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
        se.mask_scores, se.score_trim = False, 1.0

        def blocks():
            combine = se._moe_compute(se._idx_l1, se._scores_l1)
            flat = ttnn.reshape(combine, (geo.top_k * geo.tokens, geo.hidden))
            tiled = ttnn.tilize(flat, memory_config=se.tile_mem, use_multicore=True)
            return stock_tail(tiled, se._idx_l1, se._scores_l1, sh), fold_tail(flat, se._idx_l1, se._scores_l1, sh)

        for name, idx, sc in es.routing_cases(geo):
            x = torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16)
            se.set_inputs(x, idx, sc)
            o_stock, o_fold = blocks()
            ttnn.synchronize_device(mesh)
            compare(f"block_{name}", rows(o_stock), rows(o_fold), shared_host)

        def fold_block():
            return se.block_fused(fold_tail, sh)

        for act in [int(v) for v in a.actives.split(",") if v]:
            idx, sc = es.route_active(g, geo, act)
            se.set_inputs(torch.randn(geo.tokens, geo.hidden).to(torch.bfloat16), idx, sc)
            res = {}
            for label, fn in (
                ("moe_compute_tilize_tail", lambda: se.block_fused(stock_tail, sh)),
                ("moe_compute_fold_tail", fold_block),
            ):
                _first, med, mn, mx = es.time_trace(mesh, fn, reps=10, windows=12)
                res[label] = dict(median_us=round(med, 2), min_us=round(mn, 2), max_us=round(mx, 2))
            res["delta_us"] = round(
                res["moe_compute_fold_tail"]["median_us"] - res["moe_compute_tilize_tail"]["median_us"], 2
            )
            rec(ev="perf", active=act, live=B, **res)
finally:
    if a.save:
        torch.save(SAVED, a.save)
    rec(ev="closing", saved=a.save or None, cases=len(SAVED), sim_mismatch=MISMATCH)
    ttnn.close_mesh_device(mesh)

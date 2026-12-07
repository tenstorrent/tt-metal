# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-85 same-chip A/B (window3 rung 3): the STOCK routed-experts block as shipped (moe_compute rows + place, sharded tilize, R1 RoutedTail with the shared partial:
``StockExperts.block_fused``) against the K2a-1 stream path (gate|up + down, custom_mm, device-routed from the SAME persistent L1 routing shards), on the SAME real-text
routings, rows = ``--rows`` live (rows >= rows of the 32 repeat row 0, as the dead-row fold routes them), ONE process, ONE chip.  Trace replay only (``es.time_trace``,
K = ``--K`` calls per trace, 12 windows x ``--inner`` replays, median + min), each case ABBA (stock, stream, stream, stock); per case the saved us / layer = stock - stream
against the model 27.4 + 0.17 A.  The stream arm has NO shared add (K2a-1): the stock arm folds it into its tail, so the saving here is the K2a-1 saving; K2a-2 moves the add
into the down program.  ``--K 0`` (simulator, no trace): only the in-situ cross-check that both arms compute the same routed output.
  chips.sh run b2-moeblock -- timeout -s TERM 900 env PYTHONPATH=<wt> python bench_stream_ab.py --real_routing <pt> --routings 8 --K 20 --out f.jsonl
One JSON line per record; every exception is recorded verbatim (exit 1)."""

import argparse
import json
import os
import traceback

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cmm

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--real_routing", required=True)
ap.add_argument("--routings", type=int, default=8)
ap.add_argument("--K", type=int, default=20, help="calls per trace (0 = no timing: simulator)")
ap.add_argument("--windows", type=int, default=12)
ap.add_argument("--inner", type=int, default=5)
ap.add_argument("--trim", type=float, default=1 / 0.9910)
ap.add_argument(
    "--k2a2",
    action="store_true",
    help="arm B = the K2a-2 form: the score trim on device + the shared add in the down program (the full [1,1,32,H] block partial), i.e. the whole stock block replaced",
)
ap.add_argument("--out", required=True)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps({"rows": a.rows, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def real_cases(path, R, n, geo):
    """n real-text routings (random layer / step / R consecutive users; scores = softmax of sorted random logits), their ids remapped so that chip slice i % 4 of the
    256 experts becomes THIS chip's slice (same picks, same A), then the 4 edge cases of bench_cmm_pcc (nothing local, zero score, same 8, max distinct).
    """
    d = torch.load(path, mmap=True, weights_only=False)
    layers = sorted(d["route_idx"])
    g = torch.Generator().manual_seed(7)
    sc = lambda lg: torch.softmax(lg.sort(dim=-1, descending=True).values, dim=-1).to(torch.bfloat16)  # noqa: E731
    out, lo, E = [], geo.local_lo, geo.local_experts
    for i in range(n):
        ri = d["route_idx"][layers[int(torch.randint(len(layers), (1,), generator=g))]]
        step, u0 = int(torch.randint(ri.shape[0], (1,), generator=g)), int(
            torch.randint(ri.shape[1] - R + 1, (1,), generator=g)
        )
        idx = (ri[step, u0 : u0 + R].to(torch.int64) - 64 * (i % 4) + lo) % geo.global_experts
        out.append((f"real{i}", idx, sc(torch.randn(R, 8, generator=g) * 2)))
    nonlocal_ = (torch.arange(8) + lo + E) % geo.global_experts
    out.append(("edge_none_local", nonlocal_.repeat(R, 1), sc(torch.randn(R, 8, generator=g))))
    zs = sc(torch.randn(R, 8, generator=g))
    zs[0, 3] = 0.0
    zs[:, 5] = 0.0
    out.append(("edge_zero_score", (torch.arange(8).repeat(R, 1) + lo), zs))
    out.append(("edge_same8", (torch.arange(8) * 7 + lo).repeat(R, 1), sc(torch.randn(R, 8, generator=g))))
    perms = torch.cat([torch.randperm(E, generator=g) for _ in range(-(-R * 8 // E))])
    out.append(("edge_max_distinct", (perms[: R * 8] + lo).reshape(R, 8), sc(torch.randn(R, 8, generator=g))))
    return out


geo = es.ep4()
R, H, I = a.rows, geo.hidden, geo.inter
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(ev="open", K=a.K, loadavg=os.getloadavg())
rc = 0
try:
    dev = lambda t, dt, lay, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(  # noqa: E731
        t, dtype=dt, layout=lay, device=mesh, memory_config=mc, mesh_mapper=rep
    )
    g = torch.Generator().manual_seed(5)
    # arm A: the shipped stock block
    se = es.StockExperts(
        mesh,
        geo,
        math_fidelity=ttnn.MathFidelity.LoFi,
        fp32_dest_acc_en=True,
        tail="lean",
        route="pinned",
        sharded_out=True,
        ohsd=8,
        fill=False,
        mask_scores=True,
    )
    se.mask_scores, se.score_trim = False, 1.0
    tail = et.RoutedTail(mesh, geo, trim=a.trim, with_shared=True)
    sh_host = (torch.randn(32, H, generator=g) * 0.5).to(torch.bfloat16)
    sh = dev(sh_host.reshape(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    # arm B: the stream path (device-routed; same weights by construction: seed 0)
    w0, w1, w2 = es.slice_weights(geo, *es.make_weights(geo, seed=0))
    banks = mesh.dram_grid_size().x
    gu = cmm.GateUpStreamCmm(mesh, H, I, geo.local_experts, rows=R, trim=a.trim if a.k2a2 else 1.0)
    dn = cmm.DownStreamCmm(mesh, H, I, geo.local_experts, rows=R, gu=gu)
    w_gu = xs.to_stream_tensor(mesh, xs.gate_up_layout(w0[0], w1[0], banks))
    w_dn = xs.to_stream_tensor(mesh, xs.down_layout(w2[0], banks))
    ident = cmm.identity_tile(mesh)
    act_t = cmm.act_tensor(mesh, I, R)
    out_t = cmm.block_out_tensor(mesh, H) if a.k2a2 else cmm.out_tensor(mesh, H, R)
    x_t = dev(torch.zeros(1, 1, 32, H), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    ids_t = dev(torch.zeros(1, 128, dtype=torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
    sc_t = dev(torch.zeros(geo.local_experts, 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    rec(ev="ready", ring=se.ring, gu_cores=len(gu.assignments), dn_cores=len(dn.assignments))
    summ = []
    for name, idx, scores in real_cases(a.real_routing, R, a.routings, geo):
        x32 = (torch.randn(32, H, generator=g)).to(torch.bfloat16)
        idx32 = torch.cat([idx, idx[:1].repeat(32 - R, 1)]).to(
            torch.int32
        )  # dead rows route like row 0 (the dead-row fold)
        sc32 = torch.cat([scores, scores[:1].repeat(32 - R, 1)])
        se.set_inputs(x32, idx32, sc32)
        route = cmm.make_route(mesh, se._idx_l1, se._scores_l1, geo.local_lo)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(x32.reshape(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
            x_t,
        )
        A = int(xs.stream_routing(geo.local_lo, geo.local_experts, idx, scores)[0][0, 0])

        def fn_a():
            return se.block_fused(tail, sh)

        def fn_b():
            gu(x_t, ids_t, sc_t, w_gu, ident, act_t, route=route)
            return dn(act_t, ids_t, w_dn, out_t, route=route, **({"shared": sh} if a.k2a2 else {}))

        # in-situ cross-check: both arms compute the same routed output (stock = TRIM * routed + shared on rows < R)
        o_a = ttnn.to_torch(ttnn.get_device_tensors(fn_a())[0]).float().reshape(32, H)
        fn_b()
        ttnn.synchronize_device(mesh)
        extra = {}
        if (
            a.k2a2
        ):  # the block partial: rows < R = routed + shared, the others = the shared rows; compared on the routed part (stock: TRIM * routed + shared)
            full = ttnn.to_torch(out_t).float().reshape(32, H)
            got = full[:R] - sh_host[:R].float()
            stock_routed = o_a[:R] - sh_host[:R].float()
            extra = dict(
                dead_rows_equal_shared=bool(torch.equal(full[R:], sh_host[R:].float())),
                pcc_total=round(es.pcc(full[:R], o_a[:R]), 5),
            )
        else:
            got = cmm.short_pages_to_rows(ttnn.to_torch(out_t).float().reshape(H // 32, R * 32), R)
            stock_routed = (o_a[:R] - sh_host[:R].float()) / a.trim
        row = dict(
            **extra,
            ev="case",
            case=name,
            A=A,
            pcc_stream_vs_stock=round(es.pcc(got, stock_routed), 5),
            gain=round(float((got * stock_routed).sum() / (stock_routed * stock_routed).sum().clamp_min(1e-30)), 4),
        )
        if a.K:
            res = {"stock": [], "stream": []}
            for arm in ("stock", "stream", "stream", "stock"):  # ABBA
                _f, med, mn, mx = es.time_trace(
                    mesh, fn_a if arm == "stock" else fn_b, reps=a.K, windows=a.windows, inner=a.inner
                )
                res[arm].append((round(med, 2), round(mn, 2)))
            m = lambda arm, j: sum(v[j] for v in res[arm]) / 2  # noqa: E731
            row.update(
                runs=res,
                stock_med=round(m("stock", 0), 2),
                stream_med=round(m("stream", 0), 2),
                stock_min=round(m("stock", 1), 2),
                stream_min=round(m("stream", 1), 2),
            )
            row["saved_med"] = round(row["stock_med"] - row["stream_med"], 2)
            row["saved_min"] = round(row["stock_min"] - row["stream_min"], 2)
            row["model_saved"] = round(27.4 + 0.17 * A, 2)
            summ.append(row)
        rec(**row)
    if summ:
        n = len(summ)
        sm, mm = sum(r["saved_med"] for r in summ) / n, sum(r["model_saved"] for r in summ) / n
        rec(
            ev="summary",
            cases=n,
            mean_saved_med=round(sm, 2),
            mean_saved_min=round(sum(r["saved_min"] for r in summ) / n, 2),
            mean_model_saved=round(mm, 2),
            ratio_to_model=round(sm / mm, 3),
            ms_per_round_x40=round(sm * 40 / 1000, 3),
            loadavg_end=os.getloadavg(),
        )
except Exception as e:  # noqa: BLE001  a finding, verbatim
    rec(ev="exception", type=type(e).__name__, text=str(e)[:3000], tb=traceback.format_exc()[-1500:])
    rc = 1
finally:
    rec(ev="closing")
    ttnn.close_mesh_device(mesh)
raise SystemExit(rc)

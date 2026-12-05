# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""moe_front device bench: ONE variant per process (new-kernel rule: a lone smoke run first).  Run ONLY as
  chips.sh run b2-moeblock -- timeout -s TERM 120 env PYTHONPATH=<worktree> python bench_front.py --stage <s> --out <jsonl>
stages (each enables only what it checks; every stage with a device program launches it EAGERLY, once or a few times):
  probe  NoC map of the logical cores (no moe_front program)
  s1     router matmul + 64-way reduction only: the 8 logit tiles from the debug tensor vs x @ Wr^T (bf16)
  s2     s1 + router top-8 / softmax on the token workers: idx / scores (DRAM + drain L1 shards) vs the oracle router
  s3     router + shared expert: gate / up / scalar-gate tiles (debug) and the shared partial vs the oracle
  s4     x rows only (the RM activation of moe_compute)
  full   everything on: idx / scores / x_rows / shared all checked, plus the L1 shards
  fperf  the front alone in trace replay, no experts (quick perf loop)
  block  fused MoeBlock vs the stock MoeBlock and the oracle (PCC, output gain, top-8 agreement)   [needs the experts: heavy]
  perf   trace-replay time of the front alone and of the block overhead (experts skipped), stock vs fused
Every stage but probe needs --noc-json (written by the probe rung on the same chip): the Layout is built from the cores' OWN
coordinates, and the pre-launch check compares it with the host API.  After every launch the status tensor is read: a kernel that did
not finish or a wait that spent its poll budget ends the run (SystemExit) before any output is judged.
One JSON line per record into --out."""

import argparse
import json
import os
import subprocess
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import pcc as _pcc
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import trace_time
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_front as mf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_front import reference as ref

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["probe", "s1", "s2", "s3", "s4", "full", "fperf", "block", "perf"])
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="")
ap.add_argument("--chip", type=int, default=1)  # the chip role of the EP4 / TP4 layout (selects the shared slice)
ap.add_argument("--router-dtype", default="bf16")
ap.add_argument("--shared-dtype", default="bf8")
ap.add_argument("--partial-dtype", default="bf16")
ap.add_argument("--part-chunk", type=int, default=8)
ap.add_argument("--shared-fidelity", default="HiFi4")
ap.add_argument("--batches", type=int, default=2)  # x draws (s2 / full / block: 32 tokens each)
ap.add_argument(
    "--calls", type=int, default=1
)  # eager launches per draw (the ladder runs ONE: calls=1 before any trace)
ap.add_argument("--router-scale", type=float, default=1.0)
ap.add_argument(
    "--profile", action="store_true"
)  # ReadDeviceProfiler after every launch (needs TT_METAL_DEVICE_PROFILER=1)
ap.add_argument("--spin-limit", type=int, default=2_000_000)  # polls one wait may spend in total (ms, not seconds)
ap.add_argument("--part-delay-us", type=float, default=2.5)  # worker wait before its first partial send
ap.add_argument("--act-approx", action="store_true")  # reducers' silu / sigmoid in approximate mode
ap.add_argument("--empty", action="store_true")  # debug (with --noop): empty kernel sources
ap.add_argument("--nocb", action="store_true")  # debug (with --noop): no CBs
ap.add_argument("--noargs", action="store_true")  # debug (with --noop): no per-core runtime args
ap.add_argument("--noop", action="store_true")  # debug: kernels return at once (dispatch floor)
ap.add_argument("--end-delay-us", type=float, default=0.0)  # debug: spin at the end of every dm kernel
ap.add_argument("--shared-delay-us", type=float, default=3.0)  # shared / down weight reads start this late
ap.add_argument(
    "--noc-json", default=""
)  # probe: dump the logical -> NoC map here; s1..full: load it instead of probing
a = ap.parse_args()

fo = open(a.out, "a")
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)
).stdout.strip()
META = dict(commit=commit, chips=os.environ.get("TT_VISIBLE_DEVICES"), stage=a.stage, tag=a.tag, args=vars(a))


def rec(**k):
    s = json.dumps({**META, **k}, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


STAGE_OPTS = dict(
    s1=dict(do_xrm=False, do_shared=False, do_topk=False, do_dbg=True),
    s2=dict(do_xrm=False, do_shared=False, do_topk=True, do_dbg=True),
    s3=dict(do_xrm=False, do_shared=True, do_topk=False, do_dbg=True),
    s4=dict(do_xrm=True, do_shared=False, do_topk=False, do_dbg=False),
    full=dict(do_xrm=True, do_shared=True, do_topk=True, do_dbg=True),
    fperf=dict(do_xrm=True, do_shared=True, do_topk=True, do_dbg=False),
)


def pcc(a, b):
    """bench_util.pcc returns 1.0 when a vector is all zeros: an unwritten (all-zero) device output must not look perfect."""
    return -1.0 if float(a.abs().max()) == 0.0 and float(b.abs().max()) != 0.0 else _pcc(a, b)


def load_probed(path):
    """The probe rung's map (cores' own my_x / my_y) -> {(x, y): (nx, ny)}."""
    if not path or not os.path.isfile(path):
        raise SystemExit(f"--noc-json {path!r} missing: run the probe rung on this chip first (it writes the file)")
    return {tuple(int(v) for v in k.split(",")): tuple(v) for k, v in json.load(open(path)).items()}


def status_gate(front, where):
    """Read the status tensor of the launch just made; stop the run on a missing kernel or a spent wait budget."""
    st = front.read_status()
    rec(ev="status", where=where, **st)
    if not st["ok"] and not a.noop:
        raise SystemExit(f"ANOMALY: status of {where}: {st}")
    return st


def upload_x(mesh, x):
    return ttnn.from_torch(
        x.reshape(1, 1, *x.shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def bf(t):
    return t.to(torch.bfloat16).float()


mesh = open_dev(96)
rec(ev="open", cluster=str(ttnn.cluster.get_cluster_type()))
try:
    geo = es.Geo.from_config(es.load_config(), ep=4, chip=a.chip)
    cfg = geo.cfg
    if a.stage == "probe":
        # rung 1: the device's own answer (every core writes its my_x / my_y) must equal the host API map the program uses
        api = mf.api_noc_map(mesh)
        grid = mesh.compute_with_storage_grid_size()
        mf.check_layout_against(mf.Layout(api, (10, 9)), api, (grid.x, grid.y))  # host-only, before any program
        probed = mf.probe_noc_map(mesh)
        diff = {f"{k[0]},{k[1]}": (api[k], probed.get(k)) for k in api if probed.get(k) != api[k]}
        if a.noc_json:
            json.dump({f"{k[0]},{k[1]}": v for k, v in probed.items()}, open(a.noc_json, "w"))
        rec(
            ev="noc",
            cores=len(api),
            mismatches=len(diff),
            first=list(diff.items())[:5],
            origin=api[(0, 0)],
            x6y9=api[(6, 9)],
            x10y9=api[(10, 9)],
        )
        if diff:
            raise SystemExit("NoC map mismatch between the host API and the cores themselves: do NOT run moe_front")
    elif a.stage in ("block", "perf"):
        w = mb.BlockWeights.random(cfg, seed=3, router_scale=a.router_scale)
        se = es.StockExperts(
            mesh, geo, tail="lean", route="pinned", sharded_out=True, ohsd=8, fp32_dest_acc_en=True,
            math_fidelity=ttnn.MathFidelity.HiFi4,
        )  # fmt: skip
        common = dict(
            router_dtype=a.router_dtype,
            shared_dtype=a.shared_dtype,
            shared_fidelity=a.shared_fidelity,
            front_partial=a.partial_dtype,
            front_spin_limit=a.spin_limit,
            front_part_delay_us=a.part_delay_us,
        )
        assert load_probed(a.noc_json) == mf.api_noc_map(mesh), "probed NoC map != host API map: do NOT run moe_front"
        blk = mb.MoeBlock(mesh, se, w, a.chip, mb.BlockOpts(fused_front=True, **common))
        xt = upload_x(mesh, torch.zeros(32, 2048).bfloat16())

        def set_x(x):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(x.reshape(1, 1, *x.shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), xt
            )

        if a.stage == "block":
            wq = w.device_view(
                ttnn.bfloat8_b if a.shared_dtype == "bf8" else ttnn.bfloat16,
                ttnn.bfloat16 if a.router_dtype == "bf16" else ttnn.bfloat8_b,
            )
            q = [es.quantize_like_device(t, ttnn.bfloat4_b) for t in (se.w0, se.w1, se.w2)]
            tot = dict(tokens=0, exact_fused=0, tie_fused=0, real_fused=0, exact_stock=0, tie_stock=0, real_stock=0)
            for d in range(a.batches):
                x = torch.randn(32, 2048, generator=torch.Generator().manual_seed(40 + d)).bfloat16()
                set_x(x)
                outs = {}
                for mode in ("stock", "fused"):
                    blk.use_front = mode == "fused"
                    for _ in range(a.calls):
                        blk.front.reset_status()
                        o = blk.block(xt, keep_routing=True)
                        ttnn.synchronize_device(mesh)
                        if mode == "fused":
                            status_gate(blk.front, f"block draw {d}")
                        got = host(o).reshape(-1, 2048)[:32]
                        ttnn.deallocate(o)
                    outs[mode] = (got, blk.last_routing)
                lg16, sc16, i16 = mb.oracle_routing(x, w.router, 8, True)
                for mode in ("stock", "fused"):
                    got, (idx_d, sc_d) = outs[mode]
                    ref_q, _ = mb.oracle_partial(x, wq, geo, a.chip, *q, routing=mb.MoeRouting(None, sc_d, idx_d))
                    m = mb.match_top8(idx_d, lg16, i16)
                    for k, v in zip(("exact", "tie", "real"), m):
                        tot[f"{k}_{mode}"] += v
                    rec(
                        ev="block",
                        draw=d,
                        mode=mode,
                        pcc_vs_oracle_same_routing=pcc(got, ref_q),
                        gain=float((got * ref_q).sum() / (ref_q * ref_q).sum().clamp_min(1e-30)),
                        top8_exact=m[0],
                        top8_tie=m[1],
                        top8_real=m[2],
                        finite=bool(torch.isfinite(got).all()),
                    )
                rec(
                    ev="block_pair",
                    draw=d,
                    pcc_fused_vs_stock=pcc(outs["fused"][0], outs["stock"][0]),
                    gain_fused_vs_stock=float(
                        (outs["fused"][0] * outs["stock"][0]).sum() / (outs["stock"][0] ** 2).sum().clamp_min(1e-30)
                    ),
                )
                tot["tokens"] += 32
            rec(ev="block_total", **tot)
        else:  # perf
            x = torch.randn(32, 2048, generator=torch.Generator().manual_seed(7)).bfloat16()
            set_x(x)
            blk.use_front = True
            ttnn.deallocate(blk.block(xt))  # warm: compile
            red = blk.block(xt)  # a persistent routed partial stand-in (same shape / layout as the experts' output)
            ttnn.synchronize_device(mesh)
            for mode in ("stock", "fused"):
                blk.use_front = mode == "fused"
                rec(
                    ev="overhead",
                    mode=mode,
                    **trace_time(mesh, lambda: blk.block(xt, red=red), secs=1.0, min_windows=8),
                )
            blk.use_front = True
            rec(ev="front_alone", **trace_time(mesh, lambda: blk.front(xt), secs=1.0, min_windows=8))
            status_gate(blk.front, "perf (last replayed launch)")
    else:
        o = STAGE_OPTS[a.stage]
        fopts = mf.FrontOpts(
            router_dtype=a.router_dtype, shared_dtype=a.shared_dtype, partial_dtype=a.partial_dtype, part_chunk=a.part_chunk,
            shared_fidelity=a.shared_fidelity, spin_limit=a.spin_limit, part_delay_us=a.part_delay_us, shared_delay_us=a.shared_delay_us, end_delay_us=a.end_delay_us, noop=a.noop, noargs=a.noargs, empty=a.empty, nocb=a.nocb, act_approx=a.act_approx, **o,
        )  # fmt: skip
        w = mb.BlockWeights.random(cfg, seed=3, router_scale=a.router_scale)
        sh = (a.chip * 128, (a.chip + 1) * 128)
        wq = w.device_view(
            ttnn.bfloat8_b if a.shared_dtype == "bf8" else ttnn.bfloat16,
            ttnn.bfloat16 if a.router_dtype == "bf16" else ttnn.bfloat8_b,
        )
        weights = mf.upload_weights(
            mesh,
            w.router,
            w.sh_gate[sh[0] : sh[1]],
            w.sh_up[sh[0] : sh[1]],
            w.sh_sg,
            w.sh_down[:, sh[0] : sh[1]],
            fopts,
        )
        routing_l1 = mf.routing_l1_config(mesh)
        g0 = routing_l1.shard_spec.grid.ranges()[0].start
        grid = mesh.compute_with_storage_grid_size()
        layout = mf.Layout(load_probed(a.noc_json), (g0.x, g0.y), (grid.x, grid.y))  # the cores' own coordinates
        front = mf.MoeFront(
            mesh, weights, routing_l1, fopts, layout=layout
        )  # checks every NoC coordinate against the host API before a launch
        rec(
            ev="built",
            opts=fopts,
            layout_rect=front.layout.rect,
            drain=front.layout.drain,
            gather=front.layout.gather,
            reducers=front.layout.reducers,
        )
        if a.stage == "fperf":  # the front alone in trace replay (no experts): the quick perf loop
            xt = upload_x(mesh, torch.randn(32, 2048, generator=torch.Generator().manual_seed(7)).bfloat16())
            front.reset_status()
            front(xt)
            ttnn.synchronize_device(mesh)
            status_gate(front, "fperf eager warm-up")
            rec(ev="front_alone", **trace_time(mesh, lambda: front(xt), secs=1.0, min_windows=8))
            status_gate(front, "fperf (last replayed launch)")
            raise SystemExit(0)
        tot = dict(tokens=0, exact=0, tie=0, real=0)
        for d in range(a.batches):
            x = torch.randn(32, 2048, generator=torch.Generator().manual_seed(40 + d)).bfloat16()
            xt = upload_x(mesh, x)
            for call in range(a.calls):
                front.reset_status()
                t0 = time.perf_counter()
                res = front(xt)
                ttnn.synchronize_device(mesh)
                rec(ev="launch", draw=d, call=call, wall_ms=1e3 * (time.perf_counter() - t0))
                if a.profile:
                    ttnn.ReadDeviceProfiler(mesh)
                status_gate(front, f"{a.stage} draw {d} call {call}")
            xf = x.float()
            lg_ref = bf(xf @ wq.router.float().T)  # the router matmul on the device-format weights, bf16 logits
            r = dict(stage=a.stage, draw=d)
            if a.stage in ("s1", "s2", "s3", "full"):
                dbg = host(res["dbg"]).reshape(32, -1)
                lg_dev = dbg[:, : mf.NR * 32]
                r.update(
                    logits_pcc=pcc(lg_dev, lg_ref),
                    logits_maxabs=float((lg_dev - lg_ref).abs().max()),
                    logits_gain=float((lg_dev * lg_ref).sum() / (lg_ref * lg_ref).sum()),
                    finite=bool(torch.isfinite(lg_dev).all()),
                )
                if o["do_shared"]:
                    # the reducers apply silu to the gate tiles and sigmoid to the scalar gate (dbg holds the activated tiles)
                    g_ref = bf(torch.nn.functional.silu(xf @ wq.sh_gate[sh[0] : sh[1]].float().T))
                    u_ref = bf(xf @ wq.sh_up[sh[0] : sh[1]].float().T)
                    s_ref = bf(torch.sigmoid(xf @ wq.sh_sg.float().T))
                    base = mf.NR * 32
                    r.update(
                        gate_pcc=pcc(dbg[:, base : base + 128], g_ref),
                        up_pcc=pcc(dbg[:, base + 128 : base + 256], u_ref),
                        sg_pcc=pcc(dbg[:, base + 256 : base + 257], s_ref),
                    )
            if a.stage in ("s2", "full"):
                idx_d = host(res["idx"]).reshape(32, 8).to(torch.int64)
                sc_d = host(res["scores"]).reshape(32, 8)
                lg16, sc16, i16 = mb.oracle_routing(x, wq.router, 8, True)
                m = mb.match_top8(idx_d, lg16, i16)
                for k, v in zip(("exact", "tie", "real"), m):
                    tot[k] += v
                tot["tokens"] += 32
                # the exact reference of the device arithmetic on the DEVICE logits: ids must match it bit for bit
                dev_ids, dev_sc = ref.router_top8(lg_dev.to(torch.bfloat16))
                r.update(
                    top8_exact=m[0], top8_tie=m[1], top8_real=m[2],
                    ids_vs_device_logits_exact=int((torch.sort(idx_d, -1).values == torch.sort(dev_ids, -1).values).all(-1).sum()),
                    ids_in_order_vs_device_logits=int((idx_d == dev_ids).all(-1).sum()),
                    score_maxabs_vs_device_logits=float((sc_d - dev_sc.float()).abs().max()),
                    scores_sum_min=float(sc_d.sum(-1).min()),
                    scores_sum_max=float(sc_d.sum(-1).max()),
                )  # fmt: skip
                if a.stage == "full":
                    il1 = host(res["idx_l1"]).reshape(32, 8).to(torch.int64)
                    sl1 = host(res["scores_l1"]).reshape(32, 8)
                    r.update(l1_idx_equal=bool((il1 == idx_d).all()), l1_scores_equal=bool((sl1 == sc_d).all()))
            if a.stage in ("s3", "full"):
                gate_ref = torch.sigmoid(bf(xf @ wq.sh_sg.float().T))
                mid = bf(
                    torch.nn.functional.silu(bf(xf @ wq.sh_gate[sh[0] : sh[1]].float().T))
                    * bf(xf @ wq.sh_up[sh[0] : sh[1]].float().T)
                )
                sh_ref = bf(mid @ wq.sh_down[:, sh[0] : sh[1]].float().T) * gate_ref
                sh_dev = host(res["shared"]).reshape(-1, 2048)[:32]
                r.update(
                    shared_pcc=pcc(sh_dev, sh_ref),
                    shared_gain=float((sh_dev * sh_ref).sum() / (sh_ref * sh_ref).sum()),
                    shared_finite=bool(torch.isfinite(sh_dev).all()),
                )
            if a.stage in ("s4", "full"):
                xr = host(res["x_rows"]).reshape(32, 2048)
                r.update(x_rows_equal=bool((xr == x.float()).all()), x_rows_maxabs=float((xr - x.float()).abs().max()))
            rec(ev="check", **r)
        if tot["tokens"]:
            rec(ev="top8_total", **tot, exact_pct=100 * tot["exact"] / tot["tokens"])
finally:
    ttnn.close_mesh_device(mesh)

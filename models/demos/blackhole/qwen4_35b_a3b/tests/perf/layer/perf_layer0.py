# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B4-LAYER0 perf: the whole layer-0 chain (GDN sub-block + MoE sub-block, ONE chip = role ``--role`` of the TP4/EP4 design) in ONE
trace, trace replay, real converter weights and a real input: cumulative-prefix cost per op group, standalone times of the
GDN/HC pieces, launch-gap residue, program count (graph capture).  The all-reduces are NOT in the chain."""

import argparse
import collections
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests import layer_oracle as lo
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.layer.common import (  # isort: skip
    Rec,
    open_chip,
    trace_fit,
    trace_replay,
)

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--role", type=int, default=0)
ap.add_argument("--input", type=int, default=0, help="which embedding draw is the layer input")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--direct", type=int, default=1)
ap.add_argument("--experts-fidelity", default="HiFi4")
ap.add_argument("--secs", type=float, default=3.0)
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--standalone", type=int, default=1)
ap.add_argument("--phase", type=int, default=0, help="conv-ring phase P mod 4 of the traced step (one trace per phase)")
ap.add_argument(
    "--prefix",
    type=int,
    default=1,
    help="0 = skip the cumulative-prefix stages (fit + program count + routing probe only)",
)
args = ap.parse_args()
rec = Rec(args.label)
mesh = open_chip()
rec(ev="open", args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"))
d = bool(args.direct)


def free(x):
    for t in x if isinstance(x, (tuple, list)) else (x,):
        if isinstance(t, (tuple, list)):
            free(t)
        elif isinstance(t, dict):
            free(list(t.values()))
        elif t is not None and hasattr(t, "deallocate"):
            ttnn.deallocate(t)


def count_programs(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    out = fn()
    cap = ttnn.graph.end_graph_capture()
    free(out)
    names = [n["params"].get("name", "") for n in cap if n.get("node_type") == "function_start"]
    prim = [x for x in names if x.startswith("ttnn::prim::") or "DeviceOperation" in x]
    return len(prim), dict(collections.Counter(prim))


try:
    ck = Qwen4Checkpoint(SNAPSHOT)
    cfg = ck.config
    unit = L.Unit(0)
    layout = L.grr.Layout(mesh)
    hc_a, hc_m = L.Hc(mesh, unit, "attn", layout), L.Hc(mesh, unit, "mlp", layout)
    gdn = L.GdnShard(mesh, unit, args.role, proj_direct=d, out_direct=d)
    moe = L.MoeShard(mesh, unit, cfg, args.role, experts_fidelity=args.experts_fidelity)
    blk = moe.blk
    r4 = lo.embedding_inputs(ck, args.input + 1, args.seed)[args.input]
    R = L.upload_residual(mesh, r4)
    bmc = gdn.act_mc if d else None

    def gdn_part(level, R):
        b, c = hc_a.read(R, block_memory=bmc)
        if level == 1:
            return [b, c]
        proj = gdn.project(b, d)
        if not d:
            free(b)
        if level == 2:
            return [proj, c, b if d else None]
        gdn.step(proj, args.phase)
        if level == 3:
            return [c, b if d else None]
        p = gdn.out_project()
        if level == 4:
            return [p, c, b if d else None]
        R1 = hc_a.write(p, R, c, memory_config=L.DRAM)
        free([p, c, b if d else None])
        return R1

    def moe_part(upto, x):
        xs = blk.reshard_x(x)
        logits, g, u, s = blk.projections(xs)
        if upto == "proj":
            return [xs, logits, g, u, s]
        r = blk.route(logits)
        ttnn.deallocate(logits)
        if upto == "route":
            return [xs, g, u, s, r]
        sh = blk.shared_partial(g, u, s)
        if upto == "shared":
            return [xs, sh, r]
        x_rows = blk.x_rows(x)
        if upto == "xrows":
            return [xs, sh, r, x_rows]
        red = blk.routed(x_rows, r)
        if upto == "experts":
            return [xs, sh, r, x_rows, red]
        out = blk.combine(red, sh)
        free([xs, sh, r, x_rows, red])
        return out

    LEVELS = [
        ("hc_attn_read", 1), ("gdn_in_proj", 2), ("gdn_step", 3), ("gdn_out_proj", 4), ("hc_attn_write", 5),
    ]  # fmt: skip
    MLEVELS = [
        "hc_mlp_read",
        "moe_matmuls(router,shared g/u/sg)",
        "moe_route(topk,softmax,forms)",
        "moe_shared_expert",
        "moe_x_rows",
        "moe_experts(moe_compute+reduce)",
        "moe_combine",
        "hc_mlp_write",
    ]

    def chain(stage):
        """stage 1..5 = GDN prefix, 6.. = + hc_mlp_read, moe prefix pieces, combine, hc_mlp_write (8 more)."""
        if stage <= 5:
            return gdn_part(stage, R)
        R1 = gdn_part(5, R)
        xm, cm = hc_m.read(R1)
        if stage == 6:
            return [R1, xm, cm]
        upto = {7: "proj", 8: "route", 9: "shared", 10: "xrows", 11: "experts"}.get(stage)
        if upto:
            return [R1, xm, cm, moe_part(upto, xm)]
        pm = moe_part("all", xm)
        if stage == 12:
            return [R1, xm, cm, pm]
        R2 = hc_m.write(pm, R1, cm, memory_config=L.DRAM)
        free([R1, xm, cm, pm])
        return R2

    names = {1: "hc_attn_read", 2: "+gdn_in_proj", 3: "+gdn_step", 4: "+gdn_out_proj", 5: "+hc_attn_write", 6: "+hc_mlp_read",
             7: "+moe matmuls", 8: "+moe route", 9: "+moe shared", 10: "+moe x_rows", 11: "+moe experts", 12: "+moe combine", 13: "+hc_mlp_write"}  # fmt: skip
    if args.prefix:
        res = {}
        for st in range(1, 14):
            r = trace_replay(mesh, lambda s=st: free(chain(s)), reps=args.reps, secs=args.secs)
            res[st] = r["median_us"]
            rec(ev="prefix", stage=st, name=names[st], **r)
        groups = {names[i].lstrip("+"): round(res[i] - (res[i - 1] if i > 1 else 0), 2) for i in range(1, 14)}
        gdn_total = res[5]
        moe_total = res[13] - res[5]
        rec(
            ev="prefix_diff",
            groups=groups,
            gdn_subblock_us=gdn_total,
            moe_subblock_us=round(moe_total, 2),
            layer_us=res[13],
        )
    # the per-unit time free of the fixed per-replay launch cost: total(reps) = F + reps * T at reps 2 and 6, whole layer chain
    fit = trace_fit(mesh, lambda: free(chain(13)), reps=(2, 6), secs=args.secs)
    rec(ev="layer_fit", **fit)
    n, hist = count_programs(lambda: chain(13))
    rec(ev="programs", n=n, hist=hist)
    # active experts of THIS role in the steady replay state (the router runs on device inside the trace, so the routing follows the carried state)
    R1p = gdn_part(5, R)
    xm_p, cm_p = hc_m.read(R1p)
    o_p = blk.block(xm_p, keep_routing=True)
    ids = blk.last_routing[0]
    loc = ids[(ids >= moe.geo.local_lo) & (ids < moe.geo.local_lo + moe.geo.local_experts)]
    rec(
        ev="routing_probe",
        role=args.role,
        active_local=int(torch.unique(loc).numel()),
        routed_rows=int(loc.numel()),
        unique_all=int(torch.unique(ids).numel()),
    )
    free([R1p, xm_p, cm_p, o_p])
    # active experts of this role for this input (host router on the device x)
    x_t = None
    if args.standalone:
        # standalone: GDN / HC pieces as in perf_gdn_subblock (each op 10x in one trace)
        b, c = hc_a.read(R, block_memory=bmc)
        xs_in = gdn.w_in.shard(b) if not d else b
        y = gdn.w_in(xs_in)
        proj = ttnn.to_memory_config(y, L.L1) if not d else y
        gs = L.gs
        gs.run(
            proj,
            [gdn.ring[1], gdn.ring[2], gdn.ring[3]],
            gdn.ring[0],
            gdn.taps,
            gdn.constants,
            gdn.norm,
            gdn.state,
            gdn.out,
        )
        gated = ttnn.to_memory_config(gdn.out, gdn.w_out.act_mc) if not d else gdn.out
        o = gdn.w_out(gated)
        part = ttnn.to_memory_config(o, L.L1)
        R1 = hc_a.write(part, R, c, memory_config=L.DRAM)
        xm, cm = hc_m.read(R1)
        ops = {
            "hc_attn_read": lambda: free(hc_a.read(R, block_memory=bmc)),
            "gdn in_proj linear": lambda: free(gdn.w_in(xs_in)),
            "gdn_step": lambda: gs.run(
                proj,
                [gdn.ring[1], gdn.ring[2], gdn.ring[3]],
                gdn.ring[0],
                gdn.taps,
                gdn.constants,
                gdn.norm,
                gdn.state,
                gdn.out,
            ),
            "gdn out_proj linear": lambda: free(gdn.w_out(gated)),
            "gdn partial to L1": lambda: free(ttnn.to_memory_config(o, L.L1)),
            "hc_attn_write": lambda: free(hc_a.write(part, R, c, memory_config=L.DRAM)),
            "hc_mlp_read": lambda: free(hc_m.read(R1)),
            "moe block (whole, alone)": lambda: free(blk.block(xm)),
        }
        if not d:
            ops["gdn to_shard(in)"] = lambda: free(gdn.w_in.shard(b))
            ops["gdn proj to L1"] = lambda: free(ttnn.to_memory_config(y, L.L1))
            ops["gdn to_shard(out)"] = lambda: free(ttnn.to_memory_config(gdn.out, gdn.w_out.act_mc))
        ops["hc_mlp_write"] = lambda: free(hc_m.write(part, R1, cm, memory_config=L.DRAM))
        stand, total = {}, 0.0
        for name, fn in ops.items():
            moe_op = "moe" in name and "mlp" not in name
            r = trace_fit(mesh, fn, reps=(2, 4) if moe_op else (4, 12), secs=min(args.secs, 2.0))
            stand[name] = r["T_us"]
            total += r["T_us"]
            rec(ev="standalone", op=name, **r)
        rec(
            ev="standalone_sum",
            sum_us=round(total, 2),
            chain_T_us=fit["T_us"],
            launch_gap_residue_us=round(fit["T_us"] - total, 2),
            per_op=stand,
        )
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed")

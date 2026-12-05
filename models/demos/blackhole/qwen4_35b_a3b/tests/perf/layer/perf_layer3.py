# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B4-LAYER0 perf: the whole layer-3 chain (QSA sub-block + MoE sub-block, ONE chip = role ``--role`` = QSA chip (pair, kv head) +
expert slice of the TP4/EP4 design) in ONE trace, trace replay, real converter weights, real (planted) 8192-token context: cumulative-prefix
cost per op group (each QSA chain step separately), standalone times of the HC pieces / the QSA chain / the MoE block, launch-gap residue,
program count (graph capture).  The all-reduces are NOT in the chain."""

import argparse
import collections
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests import layer_oracle as lo
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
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
ap.add_argument("--hist", type=int, default=8192)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--experts-fidelity", default="HiFi4")
ap.add_argument("--secs", type=float, default=3.0)
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--standalone", type=int, default=1)
ap.add_argument(
    "--prefix",
    type=int,
    default=1,
    help="0 = skip the cumulative-prefix stages (fit + program count + routing probe only)",
)
args = ap.parse_args()
rec = Rec(args.label)
U, c = 16, args.role
ck = Qwen4Checkpoint(SNAPSHOT)
cfg = ck.config
unit = L.Unit(3)
# ---- host side (no device): the planted context from the layer's own step-0 block
inputs = lo.correlated_inputs(ck, 1, args.seed)
horc_a = lo.hc_oracle(ck, 3, "attn")
w_orig = lo.qsa_original_weights(ck, 3)
w_full = lo.qsa_full_weights_from_files(w_orig, unit)
ws = lo.qsa_shard_weights_from_files(w_orig, unit, c)
x0, _ = horc_a.read(lo.flat_residual(inputs[0]))
p, h = c // 2, c % 2
case = lo.qsa_layer_case(
    w_full, x0[U * p : U * (p + 1)].bfloat16(), hist=args.hist, steps=8, seed=args.seed + 10 * p + 1
)
cos, sin = case["cos"], case["sin"]
blocks = qd.pool_blocks(case["raw"], cos, sin, ws.index_k_norm, ws.eps)

mesh = open_chip()
rec(ev="open", args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"))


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
    layout = L.grr.Layout(mesh)
    hc_a, hc_m = L.Hc(mesh, unit, "attn", layout), L.Hc(mesh, unit, "mlp", layout)
    qsa = L.QsaShard(mesh, ws, unit, c)
    qsa.load_history(case["keys"][:, h : h + 1], case["values"][:, h : h + 1], blocks)
    pos = args.hist
    qsa.set_pos(pos, cos, sin)
    moe = L.MoeShard(mesh, unit, cfg, c, experts_fidelity=args.experts_fidelity)
    blk = moe.blk
    R = L.upload_residual(mesh, inputs[0])
    ch = qsa.chain
    STEPS = [n for n, _ in ch.steps()]
    NQ = len(STEPS)

    def qsa_part(level, R):
        """level 0 = hc read only; 1..NQ = + chain steps[:level]; NQ+1 = + hc_attn_write."""
        b, cf = hc_a.read(R)
        if level == 0:
            return [b, cf]
        ch.hidden = b
        for _, fn in ch.steps()[: min(level, NQ)]:
            fn()
        if level <= NQ:
            ch.free_all()
            return [b, cf]
        out = ch.t.pop("out")
        ch.free_all()
        R1 = hc_a.write(out, R, cf, memory_config=L.DRAM)
        free([out, cf, b])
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

    NQS = NQ + 2  # stages 1..NQS = qsa prefix (level = stage - 1)
    MST = {"proj": 1, "route": 2, "shared": 3, "xrows": 4, "experts": 5, "all": 6}

    def chain(stage):
        if stage <= NQS:
            return qsa_part(stage - 1, R)
        R1 = qsa_part(NQ + 1, R)
        xm, cm = hc_m.read(R1)
        k = stage - NQS  # 1 = hc_mlp_read only
        if k == 1:
            return [R1, xm, cm]
        upto = {2: "proj", 3: "route", 4: "shared", 5: "xrows", 6: "experts"}.get(k, "all")
        pm = moe_part(upto, xm)
        if k <= 7:
            return [R1, xm, cm, pm]
        R2 = hc_m.write(pm, R1, cm, memory_config=L.DRAM)
        free([R1, xm, cm, pm])
        return R2

    names = (
        ["hc_attn_read"]
        + [f"+qsa {n}" for n in STEPS]
        + [
            "+hc_attn_write",
            "+hc_mlp_read",
            "+moe matmuls",
            "+moe route",
            "+moe shared",
            "+moe x_rows",
            "+moe experts",
            "+moe combine",
            "+hc_mlp_write",
        ]
    )
    NST = len(names)
    assert NST == NQS + 8
    if args.prefix:
        res = {}
        for st in range(1, NST + 1):
            r = trace_replay(mesh, lambda s=st: free(chain(s)), reps=args.reps, secs=args.secs)
            res[st] = r["median_us"]
            rec(ev="prefix", stage=st, name=names[st - 1], **r)
        groups = {names[i - 1].lstrip("+"): round(res[i] - (res[i - 1] if i > 1 else 0), 2) for i in range(1, NST + 1)}
        qsa_total, total = res[NQS], res[NST]
        rec(
            ev="prefix_diff",
            groups=groups,
            qsa_subblock_us=qsa_total,
            moe_subblock_us=round(total - qsa_total, 2),
            layer_us=total,
        )
    fit = trace_fit(mesh, lambda: free(chain(NST)), reps=(2, 6), secs=args.secs)
    rec(ev="layer_fit", **fit)
    n, hist = count_programs(lambda: chain(NST))
    rec(ev="programs", n=n, hist=hist)
    # active experts of THIS role in the steady replay state (the router runs on device inside the trace, so the routing follows the carried state)
    R1p = qsa_part(NQ + 1, R)
    xm_p, cm_p = hc_m.read(R1p)
    o_p = blk.block(xm_p, keep_routing=True)
    ids = blk.last_routing[0]
    loc = ids[(ids >= moe.geo.local_lo) & (ids < moe.geo.local_lo + moe.geo.local_experts)]
    rec(
        ev="routing_probe",
        role=c,
        active_local=int(torch.unique(loc).numel()),
        routed_rows=int(loc.numel()),
        unique_all=int(torch.unique(ids).numel()),
    )
    free([R1p, xm_p, cm_p, o_p])
    if args.standalone:
        b, cf = hc_a.read(R)
        ch.hidden = b

        def qsa_alone():
            o = ch.run()
            return o

        o = qsa_alone()
        R1 = hc_a.write(o, R, cf, memory_config=L.DRAM)
        xm, cm = hc_m.read(R1)
        ops = {
            "hc_attn_read": lambda: free(hc_a.read(R)),
            "qsa chain (whole, alone)": lambda: free(qsa_alone()),
            "hc_attn_write": lambda: free(hc_a.write(o, R, cf, memory_config=L.DRAM)),
            "hc_mlp_read": lambda: free(hc_m.read(R1)),
            "moe block (whole, alone)": lambda: free(blk.block(xm)),
            "hc_mlp_write": lambda: free(hc_m.write(o, R1, cm, memory_config=L.DRAM)),
        }
        stand, tot = {}, 0.0
        for name, fn in ops.items():
            moe_op = "moe" in name and "mlp" not in name
            r = trace_fit(mesh, fn, reps=(2, 4) if moe_op else (2, 6), secs=min(args.secs, 2.0))
            stand[name] = r["T_us"]
            tot += r["T_us"]
            rec(ev="standalone", op=name, **r)
        rec(
            ev="standalone_sum",
            sum_us=round(tot, 2),
            chain_T_us=fit["T_us"],
            launch_gap_residue_us=round(fit["T_us"] - tot, 2),
            per_op=stand,
        )
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed")

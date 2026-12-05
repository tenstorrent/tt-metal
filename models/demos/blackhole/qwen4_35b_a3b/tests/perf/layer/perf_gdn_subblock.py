# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B4-LAYER0 perf of the GDN sub-block chain on ONE chip (shard 0, real layer-0 weights), trace replay:
in-situ cumulative-prefix costs per op group, standalone per-op times (the number the per-op agents measured), launch-gap residue
= chain total - sum of standalone op times, program count from a graph capture.  The all-reduce is NOT in the chain (added later).
"""

import argparse
import collections
import os

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests import layer_oracle as lo
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.layer.common import Rec, open_chip, trace_replay  # isort: skip


ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--proj-direct", type=int, default=0)
ap.add_argument("--out-direct", type=int, default=0)
ap.add_argument("--hc-direct", type=int, default=0)
ap.add_argument("--aux", choices=("l1", "dram"), default="l1")
ap.add_argument("--res", choices=("dram", "l1"), default="dram", help="residual / block placement")
ap.add_argument("--secs", type=float, default=3.0)
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--skip-standalone", type=int, default=0)
args = ap.parse_args()
rec = Rec(args.label)
mesh = open_chip()
rec(ev="open", args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"))
AUX = ttnn.L1_MEMORY_CONFIG if args.aux == "l1" else ttnn.DRAM_MEMORY_CONFIG
RES = ttnn.L1_MEMORY_CONFIG if args.res == "l1" else ttnn.DRAM_MEMORY_CONFIG


def free(x):
    for t in x if isinstance(x, (tuple, list)) else (x,):
        if isinstance(t, (tuple, list)):
            free(t)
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
    unit = L.Unit(0)
    layout = L.grr.Layout(mesh)
    hc = L.Hc(mesh, unit, "attn", layout)
    sh = L.GdnShard(mesh, unit, 0, proj_direct=bool(args.proj_direct), out_direct=bool(args.out_direct), aux=AUX)
    r4 = lo.embedding_inputs(ck, 1, 0)[0]
    R = L.upload_residual(mesh, r4, RES)
    block_mc = sh.act_mc if args.hc_direct else None
    bd = bool(args.hc_direct)
    if not bd and args.res == "l1":
        block_mc = L.L1

    def chain(level, R):
        blk, coef = hc.read(R, block_memory=block_mc)
        if level == 1:
            return [blk, coef]
        proj = sh.project(blk, bd)
        free(blk) if level > 1 else None
        if level == 2:
            return [proj, coef]
        sh.step(proj, 0)
        if level == 3:
            return [coef]
        p = sh.out_project()
        if level == 4:
            return [p, coef]
        new = hc.write(p, R, coef, memory_config=RES)
        free([p, coef])
        return [new]

    # NOTE: free(blk) above runs before step: gdn consumes proj only; coef needed by the write
    res = {}
    for level, name in ((1, "hc_read"), (2, "+in_proj"), (3, "+gdn_step"), (4, "+out_proj"), (5, "+hc_write")):
        r = trace_replay(mesh, lambda lv=level: free(chain(lv, R)), reps=args.reps, secs=args.secs)
        res[level] = r["median_us"]
        rec(ev="prefix", level=level, name=name, **r)
    rec(
        ev="prefix_diff",
        groups={
            n: round(res[i] - (res[i - 1] if i > 1 else 0), 2)
            for i, n in ((1, "hc_read"), (2, "in_proj"), (3, "gdn_step"), (4, "out_proj"), (5, "hc_write"))
        },
        total=res[5],
    )
    # dependent full chain (R carried through the units)
    hold = dict(R=R)

    def dep():
        new = chain(5, hold["R"])[0]
        old, hold["R"] = hold["R"], new
        if old is not R:
            ttnn.deallocate(old)

    rec(ev="chain_dependent", **trace_replay(mesh, dep, reps=args.reps, secs=args.secs))
    n, hist = count_programs(lambda: chain(5, R))
    rec(ev="programs", n=n, hist=hist)
    if not args.skip_standalone:
        # standalone ops, each repeated 10x in one trace (the per-op agents' method)
        blk, coef = hc.read(R, block_memory=block_mc)
        xs = sh.w_in.shard(blk) if not bd else blk
        y = sh.w_in(xs)
        proj = ttnn.to_memory_config(y, L.L1) if not args.proj_direct else y
        sh.step(L.ttnn.clone(proj) if False else proj, 0) if False else None
        gs.run(proj, [sh.ring[1], sh.ring[2], sh.ring[3]], sh.ring[0], sh.taps, sh.constants, sh.norm, sh.state, sh.out)
        gated = ttnn.to_memory_config(sh.out, sh.w_out.act_mc) if not args.out_direct else sh.out
        o = sh.w_out(gated)
        part = ttnn.to_memory_config(o, L.L1)
        ops = {
            "hc_read": lambda: free(hc.read(R, block_memory=block_mc)),
            "to_shard(in)": (lambda: free(sh.w_in.shard(blk))) if not bd else None,
            "in_proj linear": lambda: free(sh.w_in(xs)),
            "proj to L1": (lambda: free(ttnn.to_memory_config(y, L.L1))) if not args.proj_direct else None,
            "gdn_step": lambda: gs.run(
                proj, [sh.ring[1], sh.ring[2], sh.ring[3]], sh.ring[0], sh.taps, sh.constants, sh.norm, sh.state, sh.out
            ),
            "to_shard(out)": (
                (lambda: free(ttnn.to_memory_config(sh.out, sh.w_out.act_mc))) if not args.out_direct else None
            ),
            "out_proj linear": lambda: free(sh.w_out(gated)),
            "partial to L1": lambda: free(ttnn.to_memory_config(o, L.L1)),
            "hc_write": lambda: free(hc.write(part, R, coef, memory_config=RES)),
        }
        total = 0.0
        stand = {}
        for name, fn in ops.items():
            if fn is None:
                continue
            r = trace_replay(mesh, fn, reps=10, secs=min(args.secs, 2.0))
            stand[name] = r["median_us"]
            total += r["median_us"]
            rec(ev="standalone", op=name, **r)
        rec(
            ev="standalone_sum",
            sum_us=round(total, 2),
            chain_us=res[5],
            launch_gap_residue_us=round(res[5] - total, 2),
            per_op=stand,
        )
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed")

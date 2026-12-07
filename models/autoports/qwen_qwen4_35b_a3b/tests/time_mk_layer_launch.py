# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Back-to-back cost of a real fused layer program: N runs of one layer program in one trace, replayed; wall µs per
program vs the in-program time (probe: kernel start -> last stage end, chip 0). The difference is the exposed
program boundary (dispatch not hidden behind the previous program, plus the start skew).
--ranges rows: core ranges as row runs only (the builder before 2D rectangles), for an A/B of dispatch ranges.

  tools/devjob.sh qmk_llaunch 900 python models/autoports/qwen_qwen4_35b_a3b/tests/time_mk_layer_launch.py --layer 0 3
"""

from __future__ import annotations

import argparse
import time

import torch

import models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder as BM
import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, Layout
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import (
    PRODUCER,
    GdnLayerState,
    GdnLayerWeights,
    QsaLayerWeights,
    build_gdn_layer,
    build_qsa_layer,
    free_cores,
)
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

GROOT = "/home/ubuntu/bringup/ref/goldens"


def rows_only(cores) -> list:
    cores = sorted(set((int(x), int(y)) for x, y in cores), key=lambda c: (c[1], c[0]))
    out, i = [], 0
    while i < len(cores):
        x0, y = cores[i]
        x1 = x0
        while i + 1 < len(cores) and cores[i + 1] == (x1 + 1, y):
            i += 1
            x1 += 1
        out.append((x0, y, x1, y))
        i += 1
    return out


def time_trace(mesh, run, n, iters):
    run()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(n):
        run()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t0) / iters / n * 1e6
    ttnn.release_trace(mesh, tid)
    return dt


def main():
    from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_layer import qsa_tensors, stage_times

    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, nargs="+", default=[0, 3])
    p.add_argument("--B", type=int, default=1)
    p.add_argument("--n", type=int, nargs="+", default=[1, 8])
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--ranges", default="rects", choices=["rects", "rows"])
    args = p.parse_args()
    if args.ranges == "rows":
        BM.rects_of = rows_only
    ck = Checkpoint()
    mesh = open_mesh("torus")
    try:
        for L in args.layer:
            gdir = f"{GROOT}/decode_P200_T8"
            gold = torch.load(f"{gdir}/layer_{L:02d}.pt")
            gold = gold.get("decode", gold)
            cache = torch.load(f"{gdir}/cache_after_prefill/layer_{L:02d}.pt")
            qsa = "qsa.y" in gold
            lw = (QsaLayerWeights if qsa else GdnLayerWeights).load(ck, L)
            ids = sorted(set(torch.topk(gold["moe.router_logits"], 12, -1).indices.reshape(-1).tolist()))
            B = args.B
            probe = MkBuilder(mesh, batch=B)
            glue = free_cores(probe, [PRODUCER] + [tuple(c) for c in DEFAULT_LANES])
            stream = GrStream(mesh, B, glue[: Layout(B).NG])
            if qsa:
                _, qt, geo, _ = qsa_tensors(mesh, lw, cache, B, 4)
                h = build_qsa_layer(mesh, lw, B, stream, qt, **geo, moe_ids=ids, tiny=True)
            else:
                st = GdnLayerState.from_cache(mesh, lw.params, cache, B)
                h = build_gdn_layer(mesh, lw, B, stream, st, moe_ids=ids, tiny=True)
            stream.set(gold["stream_in"][0:1].expand(B, *gold["stream_in"].shape[1:]))
            h.prog.run()
            ttnn.synchronize_device(mesh)
            inprog = max(r[1] for r in stage_times(h))
            ds = getattr(h.b, "dispatch_stats", {})
            print(f"LLAUNCH L{L} B={B} ranges={args.ranges} stats {ds}", flush=True)
            for n in args.n:
                dt = time_trace(mesh, h.prog.run, n, args.iters)
                print(f"LLAUNCH L{L} B={B} ranges={args.ranges} N={n}: {dt:.1f} us/program wall, in-program "
                      f"{inprog:.1f} us, exposed {dt - inprog:.1f} us", flush=True)  # fmt: skip
            del h
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()

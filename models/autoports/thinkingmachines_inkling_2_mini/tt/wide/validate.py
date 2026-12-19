# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run the full wide prefill plan and isolated one-visit goldens against the identical graph."""

import argparse
import logging
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import ttnn

from ...reference.metrics import compare
from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.graph import Backbone, cache_pages
from ..decoder.variants import VARIANTS, float_history, paired_visits
from ..decoder.weights import put
from ..roofline import VISITS, fpu_s, prefill_macs
from .bounds import stage_bounds
from .graph import Prompt
from .routes import allocate_records, read_records

DATA = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts"


def isolated(plan, visits, opts):
    def golden(v):
        return torch.load(DATA / "micro_fp32" / f"layer_{v:02d}.pt", map_location="cpu", weights_only=True)

    mesh = plan.net.mesh
    out = plan.states[-1]
    for v in visits:
        g = golden(v)
        states = [put(mesh, t) for t in (*g["blocks"].unbind(1), g["input"])]
        prior = []
        if 18 <= v < 42:
            d = golden(17 if v < 30 else 29)
            prior = [put(mesh, t) for t in (d["blocks"][:, -1], d["output"])]
        w = plan.net.weights[VISITS[v]]
        print("isolate", v)
        plan.workspace.layer(
            v, w, states, prior, plan.cache[v], plan.pages, 0, 32, out, exact=opts.exact, grouped=opts.grouped
        )
        ttnn.synchronize_device(mesh)
        for name, dev in (("residual", plan.workspace.residual), ("output", out)):
            ranks = torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(dev)])
            torch.testing.assert_close(ranks, ranks[:1].expand_as(ranks), atol=0, rtol=0)
            delta = (ranks[0] - g[name]).norm() / g[name].norm()
            print("layer", v, name, "relative", float(delta))
            assert delta < (0.02 if name == "residual" else 0.1)


def point(net, cache, rows, opts):
    directory = DATA / ("micro_fp32" if rows == 32 else "short")

    def load(k):
        return torch.load(directory / (k + ".pt"), map_location="cpu", weights_only=True)

    raw = load("ids")
    ids = raw[torch.arange(rows) % len(raw)]
    plan = Prompt(net, cache, rows, 65536, variant=opts.variant, dynamic=opts.dynamic)
    table = torch.arange((rows + 127) // 128, dtype=torch.int32).flip(0)
    plan.update(ids, 0, table)
    if rows == 32 and opts.isolate:
        isolated(plan, range(48) if opts.all_visits else (0, 5, 18, 23, 47), opts)
    print("warming", rows)
    mesh = net.mesh

    def run():
        plan.run(grouped=opts.grouped, exact=opts.exact)
        ttnn.synchronize_device(mesh)

    run()
    last = net.tail.to_host(plan.logits)
    assert torch.isfinite(last).all()
    if rows <= len(raw):
        all_logits = []
        for begin in range(0, rows, 32):
            scores = net.tail.project(plan.final, 32, last_indices=list(range(begin, begin + 32)))
            all_logits.append(net.tail.to_host(scores))
        actual = torch.cat(all_logits)
        torch.testing.assert_close(actual[-1:], last, atol=0, rtol=0)
        print(
            "prompt scores", rows, compare(load("logits")[:rows], actual, load("positions")[:rows], load("mask")[:rows])
        )
    t = Counter()
    plan.run(profile=t, grouped=opts.grouped, exact=opts.exact)
    ttnn.synchronize_device(mesh)
    torch.testing.assert_close(last, net.tail.to_host(plan.logits), atol=0, rtol=0)
    print("synchronized_ms", rows, {k: round(v * 1000, 2) for k, v in t.items()})
    times = []
    for _ in range(3):
        start = perf_counter()
        run()
        times.append(perf_counter() - start)
    torch.testing.assert_close(last, net.tail.to_host(plan.logits), atol=0, rtol=0)
    floor = fpu_s(prefill_macs(rows).total(), 1350, 4)
    print("prefill", rows, "seconds", median(times), "FPU", floor / median(times), "trials", times)
    if opts.parts:
        records = allocate_records(mesh, rows)
        plan.run(grouped=opts.grouped, exact=opts.exact, records=records)
        ttnn.synchronize_device(mesh)
        torch.testing.assert_close(last, net.tail.to_host(plan.logits), atol=0, rtol=0)
        routes = read_records(records, rows)
        unions = [layer.unique().numel() for layer in routes]
        print("unions", rows, unions)
        bounds = stage_bounds(
            rows,
            unions=unions,
            scaled=net.scaled,
            paired_visits=paired_visits(opts.variant),
            float_ring=float_history(opts.variant),
            byte_kv="INK_BYTE_KV" in opts.variant,
            low_wo="INKLING_LOW_WO" in opts.variant,
            low_x="INK_MOE_LOW_X" in opts.variant,
            fused_output="project_tp_conv" in t,
        )
        print("bounds", rows, bounds, flush=True)
    if opts.trace or opts.parts:

        def capture(**kwargs):
            plan.capture(grouped=opts.grouped, exact=opts.exact, project_last=not opts.dynamic, **kwargs)

        def replay():
            plan.replay()
            if opts.dynamic:
                net.tail.project(plan.final, 1, out=plan.logits, last_indices=[rows - 1])
            ttnn.synchronize_device(mesh)

        try:
            print("capturing", rows, flush=True)
            capture()
            times = []
            for _ in range(5):
                t0 = perf_counter()
                replay()
                times.append(perf_counter() - t0)
            torch.testing.assert_close(last, net.tail.to_host(plan.logits), atol=0, rtol=0)
            print("traced", rows, "seconds", median(times), "FPU", floor / median(times), "trials", times)
        finally:
            plan.close()
        if opts.parts:
            base = median(times)
            parts = {}
            for stage in t:
                try:
                    capture(profile=stage)
                    samples = []
                    for _ in range(3):
                        start = perf_counter()
                        replay()
                        samples.append(perf_counter() - start)
                    torch.testing.assert_close(last, net.tail.to_host(plan.logits), atol=0, rtol=0)
                    parts[stage] = median(samples) - base
                    print("stage_s", rows, stage, round(parts[stage], 6), "samples", samples, flush=True)
                finally:
                    plan.close()
            print("unattributed_s", rows, round(base - sum(parts.values()), 6), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="+", type=int, default=[32, 128, 512, 2048])
    p.add_argument("--isolate", action="store_true")
    p.add_argument("--all-visits", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--grouped", action="store_true")
    mode.add_argument("--exact", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--parts", action="store_true")
    p.add_argument("--scaled", action="store_true")
    p.add_argument(
        "--variant",
        nargs="+",
        choices=(*VARIANTS, "INK_WIDE_FAST"),
        default=(),
    )
    args = p.parse_args()
    if args.scaled and not args.exact:
        p.error("--scaled needs --exact")
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=384 << 20
    )
    try:
        model = Backbone(
            mesh, Checkpoint(CHECKPOINT), scaled=args.scaled, direct=True, paired="INK_LOW_REL" in args.variant
        )
        kv = [
            cache_pages(mesh, (max(args.rows) + 127) // 128, variant=args.variant, visit=v) for v in range(len(VISITS))
        ]
        for rows in args.rows:
            point(model, kv, rows, args)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure full token-to-logits replay against actual expert unions on a synthetic shared prefix."""

import argparse
import logging
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import ttnn

from ...reference.weights import Checkpoint
from ..roofline import VISITS, decode
from .graph import Backbone, Plan, cache_pages


def telemetry(plan, batch, context, variant=()):
    # Timestamps come from the same clock on the 72 workers of one chip.
    data = torch.stack([ttnn.to_torch(ttnn.get_device_tensors(dst)[0]).long() for dst in plan.stats])
    directory = Path(os.environ["INKLING_LOCAL"]) / "timings"
    directory.mkdir(exist_ok=True)
    tag = Path.cwd().name[:10]
    torch.save(data, directory / f"{tag}_b{batch}_c{context}.pt")
    routes = data[:, 0, 256 : 256 + 16 * batch].reshape(48, batch, 16)[:, :, :8]
    assert routes.min() >= 0 and routes.max() < 128
    assert (routes.sort().values.diff(dim=-1) > 0).all()
    count = decode(
        batch,
        context,
        routes,
        scaled=plan.backbone.scaled,
        paired_visits=plan.paired_visits,
        float_ring=plan.float_ring,
        byte_kv=plan.byte_kv,
        expanded_prefix=plan.expanded_prefix,
    )
    stamps = data[:, :, 640:654]
    zero = stamps[:, :1, :1]

    def delta(x):
        return (((x - zero + (1 << 31)) % (1 << 32)) - (1 << 31)).float() / 1350

    timeline = delta(stamps)
    marks = timeline.max(dim=1).values
    marks[:, 0] = timeline[:, :, 0].min(dim=1).values
    spans = marks.diff(dim=1)
    names = (
        "front",
        "qkv",
        "kv_clip",
        "attention",
        "o",
        "submit",
        "sum_conv",
        "barrier",
        "mlp",
        "layout",
        "moe",
        "last_down",
        "sum_conv2",
    )
    for label, mask in (
        ("all", slice(None)),
        ("message", slice(18, 42)),
        ("plain", [i for i in range(48) if i < 18 or i >= 42]),
    ):
        print(
            "stages_ms",
            batch,
            context,
            label,
            dict(zip(names, [round(v, 4) for v in (spans[mask].sum(0) / 1000).tolist()])),
        )
    if "INK_TP_CLOCK" in variant:
        for phase in range(2):
            start = 740 + phase * 14
            points = delta(data[:, :, start : start + 10])
            # NC waits for complete rows in parallel with BR fetching the
            # convolution inputs. Join the two ordered timelines at PACK.
            for left, right in ((0, 1), (1, 2), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (2, 8), (8, 9)):
                if not (points[:, :, left] <= points[:, :, right]).all():
                    raise ValueError(("Out-of-order TP timestamps", phase, left, right))
            peak = points.max(dim=1).values
            issued = peak[:, 3]
            both = torch.maximum(peak[:, 7], peak[:, 2])
            chain = torch.stack([issued, peak[:, 4], peak[:, 1], peak[:, 2], both, peak[:, 8], peak[:, 9]], dim=1)
            names = ("publish", "peers", "gather", "remaining_input", "combine", "write")
            paths = torch.stack([issued, peak[:, 4], peak[:, 5], peak[:, 6], peak[:, 7]], dim=1)
            print(
                "tp_ms",
                batch,
                context,
                phase,
                dict(zip(names, [round(x, 4) for x in (chain.diff(dim=1).sum(0) / 1000).tolist()])),
                "parallel_writer",
                [round(x, 4) for x in (paths.diff(dim=1).sum(0) / 1000).tolist()],
                flush=True,
            )
    print("floor_ms", batch, context, {k: round(v / 512e6, 4) for k, v in count.items()})
    return sum(count.values()) / 512e6


def warm(net, cache, ids, variant):
    plan = Plan(net, cache, 16, 128, chunk=True, variant=variant)
    try:
        for i in range(0, 128, 16):
            plan.update(ids[i : i + 16], torch.arange(i, i + 16), torch.zeros((1, 1), dtype=torch.int32))
            if i == 0:
                plan.capture()
            plan.execute()
        logits = net.tail.to_host(plan.logits)
        assert torch.isfinite(logits).all()
        print("warm prefix final top1", logits[-1].argmax().item())
    finally:
        plan.close()


def point(net, cache, ids, batch, contexts, variant):
    plans = []
    checked = []
    try:
        for profile in (False, True):
            plans.append(Plan(net, cache, batch, max(contexts) + 1, profile=profile, variant=variant))
        for i, context in enumerate(contexts):
            if context % 128:
                raise ValueError("Expected a page-aligned context for immutable replay")
            print("begin point", batch, context)
            table = torch.zeros((batch, 1 + context // 128), dtype=torch.int32)
            table[:, -1] = torch.arange(1, batch + 1)
            for plan in plans:
                plan.update(ids[128 : 128 + batch], torch.full((batch,), context), table)
                if i == 0:
                    plan.eager()
            # The profiled program also needs its cache entry before either trace.
            for plan in plans:
                if i == 0:
                    plan.capture()
                plan.execute()
                ttnn.synchronize_device(net.mesh)
            reference = net.tail.to_host(plans[0].logits)
            assert torch.isfinite(reference).all()
            torch.testing.assert_close(net.tail.to_host(plans[1].logits), reference, rtol=0, atol=0)
            repeats = 1 if context > 65536 else 4
            times = []
            for _ in range(5):
                start = perf_counter()
                for _ in range(repeats):
                    plans[0].execute()
                ttnn.synchronize_device(net.mesh)
                times.append((perf_counter() - start) * 1000 / repeats)
            ms = median(times)
            torch.testing.assert_close(net.tail.to_host(plans[0].logits), reference, rtol=0, atol=0)
            checked.append(reference.clone())
            floor = telemetry(plans[1], batch, context, variant)
            print(
                "point",
                batch,
                context,
                "ms",
                round(ms, 4),
                "floor",
                round(floor, 4),
                "util",
                round(floor / ms, 6),
                "samples",
                [round(x, 4) for x in times],
            )
    finally:
        for plan in plans:
            plan.close()
    return checked


if __name__ == "__main__":
    from .variants import VARIANTS, schedule

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variant",
        nargs="+",
        choices=VARIANTS,
        default=(),
    )
    ap.add_argument(
        "--compare",
        action="append",
        nargs="+",
        choices=VARIANTS,
        default=[],
        help="One or more extra compile options to verify against the base",
    )
    ap.add_argument("--scheduled", action="store_true", help="Select the same transfers and tiling as the generator")
    ap.add_argument("--direct", action="store_true", help="Use cached, prepacked rank weights")
    ap.add_argument("--contexts", nargs="+", type=int, default=[32768, 4096, 128, 1048448])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 16])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(8)
    ckpt = Checkpoint(
        next(
            (Path(os.environ["TT_METAL_HOME"]).parent / "hf/hub").glob(
                "models--thinkingmachines--Inkling-2-Mini/snapshots/*"
            )
        )
    )
    ids = torch.load(Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/short/ids.pt", weights_only=True)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=128 << 20
    )
    try:
        start = perf_counter()
        net = Backbone(
            mesh, ckpt, scaled="INK_MOE_OUTER" in args.variant, direct=args.direct, paired="INK_LOW_REL" in args.variant
        )
        print("load_seconds", perf_counter() - start)
        cache = [cache_pages(mesh, 1 + max(args.batches), variant=args.variant, visit=v) for v in range(len(VISITS))]

        def select(rows, extra=()):
            flags = tuple(args.variant) + tuple(extra)
            return schedule(flags, rows) if args.scheduled else flags

        warm(net, cache, ids, select(16))
        for batch in args.batches:
            print("baseline", batch, select(batch), flush=True)
            reference = point(net, cache, ids, batch, args.contexts, select(batch))
            for extra in args.compare:
                print("candidate", batch, extra, flush=True)
                actual = point(net, cache, ids, batch, args.contexts, select(batch, extra))
                for ref, cand in zip(reference, actual, strict=True):
                    torch.testing.assert_close(cand, ref, rtol=0, atol=0)
                print("identical", batch, extra, flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

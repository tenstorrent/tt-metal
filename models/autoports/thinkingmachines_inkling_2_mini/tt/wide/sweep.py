# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure dynamic prompt replay, real history and the next teacher-forced suffix."""

import argparse
import logging
import os
from copy import copy
from pathlib import Path
from time import perf_counter

import torch

import ttnn

from ...reference.metrics import compare
from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.graph import Backbone, Plan, cache_pages
from ..decoder.planes import split_qkv
from ..decoder.variants import schedule, small_l1_bytes, worker_l1_bytes
from ..hybrid_layout import BLOCK, BUFFER_COUNT, GROUPS, WINDOW, check_pages
from ..moe.planes import configure
from ..roofline import VISITS, fpu_s, prefill_macs
from ..tail import LOCAL
from .routes import allocate_records, read_records
from .sequence import Sequence

CHUNK = 2048


TRANSITIONS = {
    "full": ("INK_PAIR_ALL",),
    **{
        f"{kind}{visits}": ("INK_PAIR_" + bank, "INK_LIGHT_POST") + extra
        for kind, extra in (("split", ()), ("dense", ("INK_DENSE_POST",)))
        for visits, bank in ((24, "FOUR"), (18, "THREE"), (12, "TWO"), (6, "FIRST"))
    },
    **{
        f"mixed{visits}": (
            "INK_PAIR_" + bank,
            "INK_MIXED_CACHE",
            "INK_BYTE_KV",
            "INK_NINTH_BIT",
            "INK_OFFSET_KV",
            "INK_PIPE_BYTES",
            "INK_WIDE_BYTES",
        )
        for visits, bank in ((18, "FIVE"), (12, "SIX"), (6, "SEVEN"))
    },
}
TRANSITIONS["mixed18_pass"] = (*TRANSITIONS["mixed18"], "INK_ORDERED_EXPERTS_18")
TRANSITIONS["mixed6_first"] = (*TRANSITIONS["mixed6"], "INK_ORDERED_EXPERTS_6")
for _base in ("mixed18", "mixed12", "split24"):
    TRANSITIONS[_base + "_first"] = (*TRANSITIONS[_base], "INK_ORDERED_EXPERTS_6")
    TRANSITIONS[_base + "_ordered"] = (*TRANSITIONS[_base], "INK_ORDERED_EXPERTS_12")


# Hold the early ordered visits, signed QKV and page layout constant
# while changing the precision of the final two banks.
TRANSITIONS["mixed12_project"] = (*TRANSITIONS["mixed12_ordered"], "INK_POST_CTRL", "INK_POST_WO")
TRANSITIONS["mixed12_project30"] = (*TRANSITIONS["mixed12_project"], "INK_PLAIN_EXPERTS_30")


def check(mesh, args, record=None):
    net = Backbone(
        mesh,
        Checkpoint(CHECKPOINT),
        scaled="INK_MOE_OUTER" in args.variant,
        direct=True,
        paired="INK_LOW_REL" in args.variant,
        signs="INK_TP_SIGNS" in args.variant,
    )
    configure(net, Checkpoint(CHECKPOINT), args.route_planes, signs="INK_ROUTE_SIGNS" in args.variant)
    if "INK_HALF_MLP" in args.variant:
        from ..moe.input_format import configure as configure_half

        configure_half(net, Checkpoint(CHECKPOINT))
    split_qkv(
        net,
        Checkpoint(CHECKPOINT),
        args.qkv_planes,
        full_depth=args.full_depth,
        half="INK_HALF_QKV" in args.variant,
        signs="INK_QKV_SIGNS" in args.variant,
        half_wo="INK_HALF_WO" in args.variant,
    )
    if args.dense_planes > 1:
        from ..controller.planes import configure as configure_dense

        configure_dense(net, Checkpoint(CHECKPOINT), args.dense_planes)
    if not getattr(args, "transition", None):
        _measure(mesh, args, record, net, "")
        return
    if not args.scheduled or not args.record_routing or args.compare_pipeline or record is not None:
        raise ValueError("Transition sweep requires scheduled, independent recorded prompts")
    required = {"INK_QKV_SIGNS", "INK_LANE_QKV", "INK_PAIR_ALL", "INK_LOCAL_QKV", "INK_LOW_QKV"}
    conflicts = {"INK_LIGHT_LATE", "INK_LIGHT_POST", "INK_BYTE_KV", "INK_HALF_WO", "INK_HALF_MLP"}
    if not required.issubset(args.variant) or conflicts.intersection(args.variant):
        raise ValueError("Start from a shared signed projection and all expanded visits")
    if len(set(args.transition)) != len(args.transition):
        raise ValueError("Duplicate transition")
    for label in args.transition:
        opts = copy(args)
        opts.variant = tuple(k for k in args.variant if k != "INK_PAIR_ALL") + TRANSITIONS[label]
        start = perf_counter()
        print("start transition", label, flush=True)
        _measure(mesh, opts, record, net, label)
        ttnn.synchronize_device(mesh)
        print("transition complete", label, perf_counter() - start, flush=True)


def _measure(mesh, args, record, net, label):
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts" / args.corpus

    def read(k):
        return torch.load(root / (k + ".pt"), map_location="cpu", weights_only=True)

    ids = read("ids").int()
    labels = read("positions").long()
    length = int(labels[0]) + 1
    assert torch.equal(labels, torch.arange(length - 1, len(ids)))
    pages = (args.context + BLOCK - 1) // BLOCK
    # In each sliding group, recycle only past the first query's local
    # window. The five rings and absolute global pages have disjoint IDs.
    slots = (WINDOW - 1 + CHUNK + BLOCK - 1) // BLOCK + 1
    count = 1 + pages + (GROUPS - 1) * slots
    store = [cache_pages(mesh, count, variant=args.variant, visit=i * GROUPS) for i in range(BUFFER_COUNT)]
    cache = [store[v // GROUPS] for v in range(len(VISITS))]
    order = torch.randperm(count - 1, generator=torch.Generator().manual_seed(537)).int() + 1

    def table(start, end):
        pos = torch.arange((end + BLOCK - 1) // BLOCK)
        t = torch.stack([*(pages + i * slots + pos % slots for i in range(GROUPS - 1)), pos])
        t = order[t]
        t[:-1, : max(0, start - WINDOW + 1) // BLOCK] = 0
        check_pages(t[None], torch.tensor([end - 1]), count, torch.tensor([start]))
        return t

    def options(batch):
        return dict(variant=schedule(args.variant, batch) if args.scheduled else args.variant, hybrid=True)

    kw = options(16)
    narrow = Plan(net, cache, 16, args.context, chunk=True, profile=record is not None, **kw)
    one = Plan(net, cache, 1, args.context, **options(1))
    sequence = Sequence(net, cache, args.context, widths=(128, 256, 512, 2048), **kw)
    out = net.tail.allocate(1, LOCAL)

    routes = []
    if args.record_routing and length % CHUNK:
        raise ValueError("Route recording requires full chunks")

    def prompt(start, end):
        begin = perf_counter()
        y = sequence.forward(ids[start:end], start, table(start, end), narrow, out)
        elapsed = perf_counter() - begin
        assert torch.isfinite(y).all()
        if args.record_routing and end - start == CHUNK:
            routes.append(read_records(records, CHUNK).clone())
            if args.compare_pipeline and (start == 0 or end == length):
                expected = y.clone()
                active = wide.workspace.variant
                assert "INK_WIDE_FLOAT_PIPE" in active

                # All residual-block outputs are replicated. Read each
                # rank separately to catch an error on a single link.
                def states():
                    return [ttnn.to_torch(t).clone() for state in wide.final for t in ttnn.get_device_tensors(state)]

                captured = states()
                try:
                    wide.workspace.variant = tuple(k for k in active if k != "INK_WIDE_FLOAT_PIPE")
                    wide.run(exact=True, project_last=False, records=records)
                    for before, after in zip(captured, states(), strict=True):
                        torch.testing.assert_close(after, before, atol=0, rtol=0)
                    torch.testing.assert_close(read_records(records, CHUNK), routes[-1], atol=0, rtol=0)
                    net.tail.project(wide.final, 1, out=out, last_indices=[CHUNK - 1])
                    torch.testing.assert_close(net.tail.to_host(out), expected, atol=0, rtol=0)
                    print("pipeline exact", start, end, len(captured), flush=True)
                finally:
                    wide.workspace.variant = active
        print("prefix", start, end, elapsed, flush=True)
        return y, elapsed

    try:
        for p in (one, narrow):
            p.update(ids[:1], torch.tensor([0]), table(0, 1)[None])
            p.eager(project=p is one or record is not None)
        sequence.warm(count)
        if args.record_routing:
            records = allocate_records(mesh, CHUNK)
            wide = sequence.prompts[CHUNK]
            wide.run(exact=True, project_last=False, records=records)
            if args.compare_pipeline:
                active = wide.workspace.variant
                try:
                    wide.workspace.variant = tuple(k for k in active if k != "INK_WIDE_FLOAT_PIPE")
                    wide.run(exact=True, project_last=False, records=records)
                finally:
                    wide.workspace.variant = active
        net.tail.project(narrow.final, 1, out=out, last_indices=[0])
        ttnn.synchronize_device(mesh)
        one.capture()
        narrow.capture(project=record is not None)
        if args.record_routing:
            wide.capture(exact=True, project_last=False, records=records)
        sequence.capture()
        print("captured", flush=True)

        def point(n, elapsed):
            fpu = fpu_s(prefill_macs(n).total(), 1350, 4)
            print(
                "prompt point",
                n,
                "s",
                elapsed,
                "FPU_s",
                fpu,
                "util",
                fpu / elapsed,
                "tokens_s",
                n / elapsed,
                flush=True,
            )

        y, t = prompt(0, 128)
        point(128, t)
        elapsed = 0
        for start in range(0, length, CHUNK):
            end = min(start + CHUNK, length)
            y, t = prompt(start, end)
            elapsed += t
            if end in (4096, 32768, length):
                point(end, elapsed)
        if args.record_routing:
            original = y.clone()
            ordinary = wide.run(exact=True)
            torch.testing.assert_close(net.tail.to_host(ordinary), original, rtol=0, atol=0)
            dest = Path(os.environ["INKLING_LOCAL"]) / "scores"
            dest.mkdir(exist_ok=True)
            assert len(routes) * CHUNK == length
            suffix = f"-{label}" if label else ""
            path = dest / (Path.cwd().name + suffix + "-routes.pt")
            torch.save(torch.cat(routes, dim=1), path)
            print("recorded routes", path, flush=True)
        results = [y]
        begin = perf_counter()
        for i in range(length, len(ids)):
            one.update(ids[i : i + 1], torch.tensor([i]), table(i, i + 1)[None])
            one.execute()
            results.append(net.tail.to_host(one.logits).clone())
            if i % 128 == 0:
                print("teacher", i, "elapsed", perf_counter() - begin, flush=True)
        got = torch.cat(results)
        print("long scores", compare(read("logits"), got, labels, read("mask")), flush=True)
        cold, _ = prompt(length, len(ids))
        torch.testing.assert_close(cold, got[-1:], atol=0, rtol=0)
        prompt(length, length + 17)
        resumed, _ = prompt(length + 17, len(ids))
        torch.testing.assert_close(resumed, cold, atol=0, rtol=0)
        print("teacher-forced and resumed suffix exact", flush=True)
        if record is not None:
            record(narrow, store, table, ids, length, got, args)
    finally:
        sequence.close()
        narrow.close()
        one.close()


def main(record=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-routing", action="store_true")
    parser.add_argument("--transition", choices=TRANSITIONS, nargs="+")
    parser.add_argument("--compare-pipeline", action="store_true")
    parser.add_argument(
        "--scheduled", action="store_true", help="Apply the serving row-dependent kernel selection to all three plans"
    )
    parser.add_argument("--qkv-planes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--route-planes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--dense-planes", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--full-depth", action="store_true", help="Apply the QKV planes to all physical layers")
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--corpus", choices=("long", "long131k", "long512k"), default="long")
    parser.add_argument("--variant", nargs="+", required=True)
    args = parser.parse_args()
    if args.compare_pipeline and not (args.record_routing and "INK_WIDE_FLOAT_PIPE" in args.variant):
        parser.error("Pipeline comparison requires --record-routing and INK_WIDE_FLOAT_PIPE")
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=small_l1_bytes(args.variant),
        worker_l1_size=worker_l1_bytes(args.variant),
        trace_region_size=512 << 20,
    )
    try:
        check(mesh, args, record)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()

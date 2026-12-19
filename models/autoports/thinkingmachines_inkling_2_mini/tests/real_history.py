# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Profile the TP4 graph on scattered text history, with private continuation pages."""

import argparse
import json
import logging
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import ttnn

from ..reference.metrics import compare
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.decoder.bench import telemetry
from ..tt.decoder.graph import Backbone, Plan, cache_pages
from ..tt.decoder.variants import VARIANTS, cache_planes, schedule, small_l1_bytes, worker_l1_bytes
from ..tt.hybrid_layout import BLOCK, BUFFER_COUNT, GROUPS, check_pages
from ..tt.layer import buffer, kernel, workers
from ..tt.roofline import GBPS, VISITS, fpu_s, prefill_macs, suffix_bytes
from ..tt.tail import LOCAL
from ..tt.wide.routes import allocate_records, read_records
from ..tt.wide.sequence import Sequence
from .chunk_trace import ChunkTrace
from .history import History

CONTEXT = 1048576
POOL = 9232
CHUNK = 2048


def measure(profile, plan, tokens, pos, table, pool=POOL):
    """Only replay the first position of a private page, preserving convolution history."""
    batch = len(tokens)
    if pos % BLOCK:
        raise ValueError("Replaying a rotating convolution state requires a fresh page")
    positions = torch.full((batch,), pos, dtype=torch.int32)
    check_pages(table, positions, pool)
    for item in (plan, profile):
        item.update(tokens, positions, table)
        item.execute()
    tail = plan.backbone.tail
    expected = tail.to_host(plan.logits).clone()
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(expected, tail.to_host(profile.logits), rtol=0, atol=0)
    repeats = 4 if pos <= 65536 else 1
    times = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(repeats):
            plan.execute()
        ttnn.synchronize_device(plan.mesh)
        times.append(1000 * (perf_counter() - start) / repeats)
    ms = median(times)
    torch.testing.assert_close(expected, tail.to_host(plan.logits), rtol=0, atol=0)
    floor = telemetry(profile, batch, pos)
    print(
        "point",
        batch,
        pos,
        "ms",
        round(ms, 4),
        "floor",
        round(floor, 4),
        "util",
        round(floor / ms, 6),
        "samples",
        [round(t, 4) for t in times],
        flush=True,
    )
    return expected


def copy_pages(store, source, private, pool=POOL, *, variant=()):
    """Clone the last page for each independently writable continuation."""
    ids = torch.cat([source[None], private])
    assert ids.shape == (17, GROUPS) and ids.unique().numel() == ids.numel()
    assert 0 < ids.min() and ids.max() < pool
    coords, cores = workers(GROUPS)
    for i, physical in enumerate(store):
        raw, kv, ah, mh = physical
        stride = 512 if raw.dtype == ttnn.float32 else 256
        planes = cache_planes(variant, i * GROUPS)
        assert kv.shape[0] == planes * pool and raw.shape[0] == 12 * pool
        tiles = planes * 16
        assert ah.shape[0] == mh.shape[0] == 3 * pool
        addrs = [t.buffer_address() for t in physical]
        args = [(coord, [*addrs, *col.tolist(), stride, tiles]) for coord, col in zip(coords, ids.T)]
        descriptor = ttnn.ProgramDescriptor(
            kernels=[kernel("../../tests/fork_page.cpp", cores, physical, ttnn.WriterConfigDescriptor(), args)],
            cbs=[buffer(cores, 0, ttnn.float32, 16)],
            semaphores=[],
        )
        ttnn.generic_op(list(physical), descriptor)


def terminal(profile, plan, tokens, pos, table, restore, pool=POOL):
    """Restore all rotating state outside each individual timed step."""
    batch = len(tokens)
    positions = torch.full((batch,), pos, dtype=torch.int32)
    check_pages(table, positions, pool)
    tail = plan.backbone.tail
    for item in (plan, profile):
        item.update(tokens, positions, table)
        restore()
        item.execute()
    expected = tail.to_host(plan.logits).clone()
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(expected, tail.to_host(profile.logits), rtol=0, atol=0)
    times = []
    for _ in range(5):
        restore()
        start = perf_counter()
        plan.execute()
        ttnn.synchronize_device(plan.mesh)
        times.append(1000 * (perf_counter() - start))
        torch.testing.assert_close(expected, tail.to_host(plan.logits), rtol=0, atol=0)
    ms = median(times)
    floor = telemetry(profile, batch, pos)
    print(
        "terminal",
        batch,
        pos,
        "ms",
        round(ms, 4),
        "floor",
        round(floor, 4),
        "util",
        round(floor / ms, 6),
        "samples",
        [round(t, 4) for t in times],
        flush=True,
    )
    return expected


def suffix(plan, start, elapsed, result, decoder, records):
    """Replay at a page boundary for route recording, outside the timed interval."""
    n = plan.valid
    assert n == CHUNK and start == plan.start and start % BLOCK == 0
    logits = plan.run(exact=True, records=records)
    torch.testing.assert_close(plan.net.tail.to_host(logits), result, rtol=0, atol=0)
    routes = read_records(records, n)
    counts = suffix_bytes(
        routes,
        start,
        scaled=plan.net.scaled,
        paired_visits=decoder.paired_visits,
        float_ring=decoder.float_ring,
        byte_kv=decoder.byte_kv,
        expanded_prefix=decoder.expanded_prefix,
    )
    unions = [layer.unique().numel() for layer in routes]
    read = counts.total() / GBPS / 1e9
    fpu = fpu_s(prefill_macs(n, start).total(), 1350, 4)
    print(
        "suffix",
        start,
        n,
        "s",
        elapsed,
        "FPU_s",
        fpu,
        "DRAM_s",
        read,
        "experts",
        sum(unions),
        "util",
        max(fpu, read) / elapsed,
        "bytes",
        dict(counts),
        flush=True,
    )


def run(mesh, options):
    context = options.capacity
    pool = POOL - (CONTEXT - context) // BLOCK
    if options.length > context:
        raise ValueError("History length exceeds configured capacity")
    print("capacity", context, "blocks", pool, flush=True)
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts"
    text = torch.load(root / "long" / "ids.pt", weights_only=True, map_location="cpu").int()
    net = Backbone(
        mesh,
        Checkpoint(CHECKPOINT),
        scaled="INK_MOE_OUTER" in options.variant,
        direct=True,
        paired="INK_LOW_REL" in options.variant,
        signs="INK_TP_SIGNS" in options.variant,
    )
    if (
        options.qkv_planes > 1
        or "INK_HALF_QKV" in options.variant
        or "INK_QKV_SIGNS" in options.variant
        or "INK_HALF_WO" in options.variant
    ):
        from ..tt.decoder.planes import split_qkv

        split_qkv(
            net,
            Checkpoint(CHECKPOINT),
            options.qkv_planes,
            full_depth=True,
            half="INK_HALF_QKV" in options.variant,
            signs="INK_QKV_SIGNS" in options.variant,
            half_wo="INK_HALF_WO" in options.variant,
        )
    if options.route_planes > 1:
        from ..tt.moe.planes import configure

        configure(net, Checkpoint(CHECKPOINT), options.route_planes, signs="INK_ROUTE_SIGNS" in options.variant)
    if "INK_HALF_MLP" in options.variant:
        from ..tt.moe.input_format import configure as configure_half

        configure_half(net, Checkpoint(CHECKPOINT))
    if options.dense_planes > 1:
        from ..tt.controller.planes import configure as configure_dense

        configure_dense(net, Checkpoint(CHECKPOINT), options.dense_planes)
    history = History(context, CHUNK, hybrid=True)
    # Every global page is unique. Five independently leased window
    # groups rotate on the same interval as in the adapter checks.
    order = torch.randperm(pool - 1, generator=torch.Generator().manual_seed(4017)).int() + 1
    assert history.count + 16 * GROUPS <= pool
    private = order[history.count - 1 : history.count - 1 + 16 * GROUPS].reshape(16, GROUPS)
    history.pages = order[history.pages - 1]
    assert not torch.isin(private, history.pages).any()
    store = [cache_pages(mesh, pool, variant=options.variant, visit=i * GROUPS) for i in range(BUFFER_COUNT)]
    cache = [store[v // GROUPS] for v in range(len(VISITS))]

    def pages(lo, hi):
        inputs = history.inputs([lo], [hi])
        return torch.stack(inputs["page_tables_per_layer"][:GROUPS], dim=1)

    def fork(pos):
        table = pages(pos, pos + 1).expand(16, -1, -1).clone()
        table[:, :, pos // BLOCK] = private
        return table

    def variant(rows):
        return schedule(options.variant, rows)

    plans = {
        b: [Plan(net, cache, b, context, profile=profile, variant=variant(b), hybrid=True) for profile in (False, True)]
        for b in ((1, 2, 4, 8, 16) if options.all_buckets else (1, 16))
    }
    seq = Sequence(net, cache, context, variant(16), hybrid=True, widths=(128, 2048))
    out = net.tail.allocate(1, LOCAL)
    records = allocate_records(mesh, CHUNK)
    observers = {n: ChunkTrace(p, plans[1][0]) for n, p in seq.prompts.items()} if options.chunk_trace else {}

    def prompt(start, n):
        # Longest prefill explicitly cycles the fixed text stream.
        ids = text[(torch.arange(n) + start) % len(text)]
        table = pages(start, start + n)[0]
        t = perf_counter()
        # Both request lengths hit a wide trace without a narrow tail.
        result = seq.forward(ids, start, table, None, out)
        elapsed = perf_counter() - t
        assert torch.isfinite(result).all()
        print("prefix", start, start + n, elapsed, flush=True)
        if n in observers:
            observers[n].check(result, elapsed)
        if start in (4096, 32768, context - CHUNK):
            suffix(seq.prompts[n], start, elapsed, result, plans[1][0], records)
        return elapsed

    def score_suffix():
        # Take the first logits directly from the measured prompt, before
        # the extra suffix profile touches the next page. No new weights,
        # physical leases or trace programs intervene between measurements.
        directory = root / "long"

        def load(name):
            return torch.load(directory / (name + ".pt"), weights_only=True, map_location="cpu")

        positions, mask = load("positions"), load("mask")
        start = options.length
        assert torch.equal(positions, torch.arange(start - 1, len(text)))
        plan = plans[1][0]
        outputs = [net.tail.to_host(out).clone()]
        t = perf_counter()
        for pos in range(start, len(text)):
            plan.update(text[pos : pos + 1], torch.tensor([pos], dtype=torch.int32), pages(pos, pos + 1))
            plan.execute()
            outputs.append(net.tail.to_host(plan.logits).clone())
        logits = torch.cat(outputs)
        assert torch.isfinite(logits).all()
        print("suffix decode s", perf_counter() - t, flush=True)
        scores = compare(load("logits"), logits, positions, mask)
        print("scored suffix", json.dumps(scores), flush=True)
        if options.match_suffix is not None:
            # Compare even the unscored rows. The adapter uses different
            # physical page IDs and its own narrow and wide trace plans.
            expected = torch.load(options.match_suffix, weights_only=True, map_location="cpu")
            assert expected.dtype == logits.dtype == torch.float32
            torch.testing.assert_close(expected.view(torch.int32), logits.view(torch.int32), rtol=0, atol=0)
            print("adapter suffix bitwise exact", *logits.shape, flush=True)
        # Re-enter the same suffix from its aligned boundary. A prompt
        # replay at each complete page must equal the original B1 decode.
        for lo in range(start, len(text) - BLOCK + 1, BLOCK):
            hi = lo + BLOCK
            batched = seq.forward(text[lo:hi], lo, pages(lo, hi)[0], None, out)
            torch.testing.assert_close(batched, outputs[hi - start], rtol=0, atol=0)
            print("suffix page exact", hi, flush=True)

    def shared_decode(pos):
        tokens = text[(torch.arange(16) + pos) % len(text)]
        table = fork(pos)
        results = []
        for b, (normal, profile) in plans.items():
            results.append(measure(profile, normal, tokens[:b], pos, table[:b], pool))
        for small in results[:-1]:
            torch.testing.assert_close(small, results[-1][: len(small)], rtol=0, atol=0)
        print("shared row exact", pos, flush=True)

    def point(n, duration):
        fpu = fpu_s(prefill_macs(n).total(), 1350, 4)
        print(
            "prompt point", n, "s", duration, "FPU_s", fpu, "util", fpu / duration, "tokens_s", n / duration, flush=True
        )
        # The final page at maximum length was filled by the prefill.
        # Fork immediately before it so none of that page is visible to
        # the queries. All earlier sliding-window inputs remain resident.
        pos = min(n, context - BLOCK)
        shared_decode(pos)
        if not options.last_row:
            return
        last = net.tail.to_host(out).clone()
        start = n - BLOCK
        table = pages(start, n)[0]
        ids = text[torch.arange(start, n) % len(text)]
        partial = seq.forward(ids[:-1], start, table, None, out)
        assert torch.isfinite(partial).all()

        def restore():
            copy_pages(store, table[:, start // BLOCK], private, pool, variant=options.variant)
            ttnn.synchronize_device(mesh)

        pos = n - 1
        tokens = text[(torch.arange(16) + pos) % len(text)]
        branches = fork(pos)
        results = [
            terminal(profile, normal, tokens[:b], pos, branches[:b], restore, pool)
            for b, (normal, profile) in plans.items()
        ]
        for small in results[:-1]:
            torch.testing.assert_close(small, results[-1][: len(small)], rtol=0, atol=0)
        torch.testing.assert_close(last, results[0], rtol=0, atol=0)
        restored = seq.forward(ids, start, table, None, out)
        torch.testing.assert_close(restored, last, rtol=0, atol=0)
        print("last row exact", pos, flush=True)

    try:
        for b, pair in plans.items():
            for p in pair:
                p.update(text[:b], torch.zeros(b, dtype=torch.int32), fork(0)[:b])
                p.eager()
        seq.warm(pool)
        for observer in observers.values():
            observer.run()
        if options.last_row:
            copy_pages(store, pages(0, 1)[0, :, 0], private, pool, variant=options.variant)
        # Recording routes adds a separate MoE program-cache entry.
        # Materialize that allocation before capturing any replay.
        seq.prompts[CHUNK].run(exact=True, records=records)
        net.tail.project(seq.prompts[128].final, 1, out=out, last_indices=[127])
        ttnn.synchronize_device(mesh)
        for pair in plans.values():
            for p in pair:
                p.capture()
        seq.capture()
        for observer in observers.values():
            observer.capture()
        ttnn.synchronize_device(mesh)
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        print(
            "capacity after capture free",
            view.num_banks * view.total_bytes_free_per_bank,
            "largest",
            view.num_banks * view.largest_contiguous_bytes_free_per_bank,
            flush=True,
        )
        point(128, prompt(0, 128))
        elapsed = 0
        for start in range(0, options.length, CHUNK):
            elapsed += prompt(start, CHUNK)
            if start + CHUNK in (4096, 32768, options.length, context):
                point(start + CHUNK, elapsed)
            elif options.calibrate and start + CHUNK in (65536, 131072, 262144):
                # Write only the private branch pages. The next prompt
                # chunk still sees the original history at this boundary.
                shared_decode(start + CHUNK)
        if options.score_suffix:
            score_suffix()
        if options.length < context:
            prompt(options.length, CHUNK)
    finally:
        for observer in observers.values():
            observer.close()
        seq.close()
        for pair in plans.values():
            for p in pair:
                p.close()


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-buckets", action="store_true")
    parser.add_argument(
        "--calibrate", action="store_true", help="Add intermediate decode measurements for long agent sessions"
    )
    parser.add_argument("--last-row", action="store_true")
    parser.add_argument("--chunk-trace", action="store_true")
    parser.add_argument("--score-suffix", action="store_true", help="Score the 32K teacher suffix on the timed plans")
    parser.add_argument("--match-suffix", type=Path, help="Compare all 32K suffix words to a saved adapter tensor")
    limits = (65536, 131072, 262144, 524288, 786432, CONTEXT)
    parser.add_argument("--length", type=int, choices=(4096, 32768, *limits), default=32768)
    parser.add_argument("--capacity", type=int, choices=limits, default=CONTEXT)
    for name in ("qkv", "route", "dense"):
        parser.add_argument(f"--{name}-planes", type=int, choices=(1, 2, 4, 8))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--variant", nargs="+", choices=(*VARIANTS, "INK_WIDE_FAST"))
    mode.add_argument("--serving", action="store_true", help="Use the deployed TP4 schedule and trace allocation.")
    args = parser.parse_args(argv)
    if args.serving:
        from ..tt.configuration import ROUTER_PLANES, SERVING_VARIANT, TRACE_BYTES

        if any(x is not None for x in (args.qkv_planes, args.dense_planes, args.route_planes)):
            parser.error("The serving configuration already specifies the projection and router formats")
        args.variant = SERVING_VARIANT
        args.route_planes = ROUTER_PLANES
        args.trace_bytes = TRACE_BYTES
    else:
        args.trace_bytes = 128 << 20
    args.qkv_planes = args.qkv_planes or 1
    args.dense_planes = args.dense_planes or 1
    args.route_planes = args.route_planes or 1
    if args.match_suffix is not None and (not args.score_suffix or not args.match_suffix.is_file()):
        parser.error("--match-suffix requires --score-suffix and an existing adapter tensor")
    if args.score_suffix and args.length != 32768:
        parser.error("The scored suffix follows exactly 32768 tokens")
    return args


if __name__ == "__main__":
    args = options()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=small_l1_bytes(args.variant),
        worker_l1_size=worker_l1_bytes(args.variant),
        trace_region_size=args.trace_bytes,
    )
    try:
        run(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

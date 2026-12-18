# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Profile the TP4 graph on scattered text history, with private continuation pages."""

import argparse
import logging
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.decoder.bench import telemetry
from ..tt.decoder.graph import Backbone, Plan, cache_pages
from ..tt.decoder.variants import VARIANTS, schedule
from ..tt.hybrid_layout import BLOCK, BUFFER_COUNT, GROUPS, check_pages
from ..tt.roofline import GBPS, VISITS, fpu_s, prefill_macs, suffix_bytes
from ..tt.tail import LOCAL
from ..tt.wide.sequence import Sequence
from .history import History

CONTEXT = 1048576
POOL = 9232
CHUNK = 2048


def measure(profile, plan, tokens, pos, table):
    """Only replay the first position of a private page, preserving convolution history."""
    batch = len(tokens)
    if pos % BLOCK:
        raise ValueError("Replaying a rotating convolution state requires a fresh page")
    positions = torch.full((batch,), pos, dtype=torch.int32)
    check_pages(table, positions, POOL)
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


def suffix(plan, start, elapsed, result, decoder, records):
    """Replay at a page boundary for route recording, outside the timed interval."""
    n = plan.valid
    assert n == CHUNK and start == plan.start and start % BLOCK == 0
    logits = plan.run(exact=True, records=records)
    torch.testing.assert_close(plan.net.tail.to_host(logits), result, rtol=0, atol=0)
    # One 32-bit tile per 32 tokens. Restore face order for the
    # 16-word assignment record of each row (first eight are IDs).
    data = torch.stack([ttnn.to_torch(ttnn.get_device_tensors(t)[0]).view(torch.int32) for t in records])
    routes = (
        data.reshape(len(VISITS), -1, 2, 16, 2, 16)
        .transpose(3, 4)
        .reshape(len(VISITS), -1, 64, 16)[:, :, :32, :8]
        .reshape(len(VISITS), n, 8)
    )
    counts = suffix_bytes(
        routes, start, scaled=plan.net.scaled, paired_visits=decoder.paired_visits, float_ring=decoder.float_ring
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
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts"
    text = torch.load(root / "long" / "ids.pt", weights_only=True, map_location="cpu").int()
    net = Backbone(
        mesh,
        Checkpoint(CHECKPOINT),
        scaled="INK_MOE_OUTER" in options.variant,
        direct=True,
        paired="INK_LOW_REL" in options.variant,
    )
    history = History(CONTEXT, CHUNK, hybrid=True)
    # Every global page is unique. Five independently leased window
    # groups rotate on the same interval as in the adapter checks.
    order = torch.randperm(POOL - 1, generator=torch.Generator().manual_seed(4017)).int() + 1
    private = order[history.count - 1 : history.count - 1 + 16 * GROUPS].reshape(16, GROUPS)
    history.pages = order[history.pages - 1]
    assert not torch.isin(private, history.pages).any()
    store = [cache_pages(mesh, POOL, variant=options.variant, visit=i * GROUPS) for i in range(BUFFER_COUNT)]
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
        b: [Plan(net, cache, b, CONTEXT, profile=profile, variant=variant(b), hybrid=True) for profile in (False, True)]
        for b in (1, 16)
    }
    seq = Sequence(net, cache, CONTEXT, variant(16), hybrid=True, widths=(128, 2048))
    out = net.tail.allocate(1, LOCAL)
    records = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([CHUNK // 32, 32, 32]), ttnn.uint32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in VISITS
    ]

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
        if start in (4096, 32768, CONTEXT - CHUNK):
            suffix(seq.prompts[n], start, elapsed, result, plans[1][0], records)
        return elapsed

    def point(n, duration):
        fpu = fpu_s(prefill_macs(n).total(), 1350, 4)
        print(
            "prompt point", n, "s", duration, "FPU_s", fpu, "util", fpu / duration, "tokens_s", n / duration, flush=True
        )
        # The final page at maximum length was filled by the prefill.
        # Fork immediately before it so none of that page is visible to
        # the queries. All earlier sliding-window inputs remain resident.
        pos = min(n, CONTEXT - BLOCK)
        tokens = text[(torch.arange(16) + pos) % len(text)]
        table = fork(pos)
        results = []
        for b, (normal, profile) in plans.items():
            results.append(measure(profile, normal, tokens[:b], pos, table[:b]))
        torch.testing.assert_close(results[0], results[1][:1], rtol=0, atol=0)
        print("shared row exact", pos, flush=True)

    try:
        for b, pair in plans.items():
            for p in pair:
                p.update(text[:b], torch.zeros(b, dtype=torch.int32), fork(0)[:b])
                p.eager()
        seq.warm(POOL)
        # Recording routes adds a separate MoE program-cache entry.
        # Materialize that allocation before capturing any replay.
        seq.prompts[CHUNK].run(exact=True, records=records)
        net.tail.project(seq.prompts[128].final, 1, out=out, last_indices=[127])
        ttnn.synchronize_device(mesh)
        for pair in plans.values():
            for p in pair:
                p.capture()
        seq.capture()
        point(128, prompt(0, 128))
        elapsed = 0
        for start in range(0, options.length, CHUNK):
            elapsed += prompt(start, CHUNK)
            if start + CHUNK in (4096, 32768, CONTEXT):
                point(start + CHUNK, elapsed)
        if options.length < CONTEXT:
            prompt(options.length, CHUNK)
    finally:
        seq.close()
        for pair in plans.values():
            for p in pair:
                p.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, choices=(4096, 32768, CONTEXT), default=32768)
    parser.add_argument("--variant", nargs="+", choices=(*VARIANTS, "INK_WIDE_FAST"), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=128 << 20
    )
    try:
        run(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

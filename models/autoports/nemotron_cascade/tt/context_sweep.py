# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One growing physical prompt. Branch the last page to measure real decode steps.

Save Mamba state just before each endpoint's final 128-token page. Replaying that
page outside each measured decode interval restores every state exactly. Measure
one separate instrumented step for routed identities, matching its logits to
the timed trace. Include all chunk transfers through final prompt logits.
"""

import argparse
import json
import statistics
import time

import torch

import ttnn

from ..roofline import DRAM, SPEC, decode, prefill
from .model import Model, host_tensor
from .sweep import counts


def prepare(m, batches, append_guard):
    # Physical 0..8191 hold the prompt, 8192..8207 are used *only* for
    # appending in the probe. 8208..8223 allow distinct final input pages.
    m.allocate_cache(8224, 128)
    routes = []
    for layer in m.layers:
        if layer["mode"] == "ATTENTION":
            layer["full_cache"] = append_guard
        if layer["mode"] == "MOE":
            routes.append(ttnn.to_device(host_tensor(m.mesh, torch.full((16, 16), -1, dtype=torch.int32)), m.mesh))

    def instrument(enable):
        i = 0
        for layer in m.layers:
            if layer["mode"] == "MOE":
                if enable:
                    layer["routes"] = routes[i]
                else:
                    del layer["routes"]
                i += 1

    for b in batches:
        m.warmup(b, sample=True)
    instrument(True)
    for b in batches:
        m.warmup(b)
    m.prompt.warmup()
    for b in batches:
        m._trace(b, True)
        m.traces["route", b] = m.traces.pop((b, True))
    instrument(False)
    for b in batches:
        m._trace(b, True)
    for p in (m.prompt, m.prompt.wide, m.prompt.bulk):
        if p:
            p.trace(False)
            p.trace(True)
    return routes


def branch(m, tokens, context, batch, routes, repeats):
    private = torch.arange(batch, dtype=torch.int32)
    table = torch.arange(8192, dtype=torch.int32).repeat(batch, 1)
    endpoint = context // 128
    table[:, endpoint - 1] = 8208 + private
    if endpoint < 8192:
        table[:, endpoint] = 8192 + private
    # Each final page and its immediately following decode token are
    # contiguous real tokens from the fixture. Row zero is the original.
    ends = [context] + [context - 128 * i for i in range(1, batch)]
    assert min(ends) >= 128
    ids = tokens[ends]
    positions = torch.full((batch,), context, dtype=torch.int32)
    samples = []
    for trial in range(repeats + 1):
        for row, end in enumerate(ends):
            m.prompt.prefill(tokens[end - 128 : end], context - 128, row, table[row], restore=18)
        m._table(table)
        m._inputs(ids, positions, list(range(batch)))
        trace = m.traces[("route", batch) if trial == 0 else (batch, True)]
        ttnn.synchronize_device(m.mesh)
        start = time.perf_counter()
        ttnn.execute_trace(m.mesh, trace, cq_id=0, blocking=True)
        ms = (time.perf_counter() - start) * 1000
        output = m.read(batch)
        assert output.isfinite().all()
        if trial == 0:
            reference = output
            union = counts(routes, batch)
        else:
            torch.testing.assert_close(output, reference, atol=0, rtol=0)
            samples.append(ms)
    parts = decode(batch, context, union, head_tile=1088 if m.head.dtype == ttnn.bfloat8_b else 2048)
    floor = sum(parts.values()) * 1000 / DRAM
    print(
        json.dumps(
            dict(
                batch=batch,
                context=context,
                real_prefix=True,
                ms=statistics.median(samples),
                samples=samples,
                unions=[union],
                bytes=parts,
                floor_ms=floor,
                util=floor / statistics.median(samples),
                host_samples=0,
            )
        ),
        flush=True,
    )


def run(mesh, options):
    tokens = torch.load(options.tokens, weights_only=True, mmap=True)["tokens"].int().flatten()
    assert tokens.numel() > options.length
    m = Model(mesh, 16, 1048576, prefix_slots=128)
    try:
        routes = prepare(m, options.batch, options.length == 1048576)
        base = torch.arange(8192, dtype=torch.int32)
        timings = []
        for _ in range(6):
            start = time.perf_counter()
            m.prefill(tokens[:128], 0, 0, base)
            timings.append(time.perf_counter() - start)
        print(json.dumps(dict(length=128, seconds=statistics.median(timings[1:]), samples=timings)), flush=True)
        elapsed = 0
        tick = time.monotonic()
        for pos in range(0, options.length, 1024):
            end = pos + 1024
            point = end in SPEC["prefill_lengths"]
            measure = point and end in SPEC["decode_contexts"]
            start = time.perf_counter()
            last = m.prompt.prefill(
                tokens[pos:end], pos, 0, base, save=18 if measure else 0, save_at=end - 128 if measure else 0
            )
            elapsed += time.perf_counter() - start
            assert last.isfinite().all()
            if point:
                tiles = prefill(end)
                floor = sum(tiles.values()) * 64 / (110 * options.mhz * 1e6)
                print(
                    json.dumps(
                        dict(
                            length=end,
                            seconds=elapsed,
                            tps=end / elapsed,
                            tiles=tiles,
                            fpu_seconds=floor,
                            util=floor / elapsed,
                        )
                    ),
                    flush=True,
                )
            if time.monotonic() - tick > 20:
                print("processed", end, "tokens in", elapsed, flush=True)
                tick = time.monotonic()
            if measure:
                for batch in options.batch:
                    branch(m, tokens, end, batch, routes, options.reps)
                # Restore the original session without including the probes
                # or the redundant last page in prefill latency.
                restored = m.prompt.prefill(tokens[end - 128 : end], end - 128, 0, base, restore=18)
                torch.testing.assert_close(last, restored, atol=0, rtol=0)
    finally:
        m.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, choices=SPEC["prefill_lengths"][1:], default=32768)
    p.add_argument("--tokens", default="/tmp/cascade-reference/long.pt")
    p.add_argument("--batch", nargs="+", type=int, default=SPEC["batch_sizes"])
    p.add_argument("--mhz", type=float, required=True)
    p.add_argument("--reps", type=int, default=5)
    options = p.parse_args()
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        run(dev, options)
    finally:
        ttnn.close_mesh_device(dev)

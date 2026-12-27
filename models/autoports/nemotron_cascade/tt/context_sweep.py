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
from pathlib import Path

import torch

import ttnn

from ..roofline import DRAM, SPEC, decode, prefill
from ..stages import prompt_bytes
from .model import Model, host_tensor
from .prefix import isolated_page
from .sweep import counts, weight_tiles
from .timeline import Timeline


def read_clocks():
    return [int(Path(f"/sys/class/tenstorrent/tenstorrent!{chip}/tt_aiclk").read_text()) for chip in range(4)]


def prepare(m, batches, append_guard, timeline=None, suffixes=False):
    # Physical 0..8191 hold the prompt, 8192..8207 are used *only* for
    # appending in the probe. 8208..8223 allow distinct final input pages.
    # Reserve one additional physical page to match the server pool.
    m.allocate_cache(8225, 128)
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
        print("warm decode", b, flush=True)
        m.warmup(b, sample=True)
    instrument(True)
    for b in batches:
        if timeline:
            print("warm marked decode", b, flush=True)
            timeline.decode_markers(lambda batch=b: m.warmup(batch))
        else:
            m.warmup(b)
    print("warm prompt", flush=True)
    m.prompt.warmup()
    if timeline:
        print("warm marked prompt", flush=True)
        timeline.warmup(m, suffixes)
    for b in batches:
        if timeline:
            print("capture marked decode", b, flush=True)
            m.traces["route", b] = timeline.capture(lambda batch=b: m._forward(batch), False)
        else:
            m._trace(b, True)
            m.traces["route", b] = m.traces.pop((b, True))
    instrument(False)
    for b in batches:
        print("capture decode", b, flush=True)
        m._trace(b, True)
    for p in (m.prompt, m.prompt.wide, m.prompt.bulk, *m.prompt.intermediate):
        if p:
            print("capture prompt", p.length, flush=True)
            p.trace(False)
            p.trace(True)
            if p.length == 128 and p.isolated:
                for head in (False, True):
                    p.trace(head, continuation=True)
                if timeline and suffixes:
                    m.traces["timed_continuation", 128] = timeline.capture(
                        lambda group=p: group.forward(True, partial=True, continuation=True), 128
                    )
            if timeline and (p.length in (128, 1024) or (suffixes and p.length in (256, 512))):
                print("capture marked prompt", p.length, flush=True)
                m.traces["timed", p.length] = timeline.capture(lambda group=p: group.forward(True), p.length)
    return routes


def branch(m, tokens, context, batch, routes, repeats, timeline=None):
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
        if m.id_pages > 1 and batch > 1:
            for shard in ttnn.get_device_tensors(m.ids):
                assert ttnn.to_torch(shard).view(24, 16)[1:, 0].tolist() == union
    if timeline:
        timeline.report(batch, context)
    parts = decode(batch, context, union, **weight_tiles(m))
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


def replay_point(m, timeline, path, table):
    from ..serving.measure import prompt
    from ..serving.summary import floors, point

    with open(path) as f:
        cases = [row for row in map(json.loads, f) if row["name"] == "128x128"]
    assert len(cases) == 5 and len({case["seed"] for case in cases}) == 1
    storage = weight_tiles(m)
    client = point(cases, storage, timeline.mhz)
    base = floors(128, storage, timeline.mhz)
    results = []
    for i, case in enumerate(cases):
        ids = torch.tensor(prompt(128, case["seed"] + 1 + i), dtype=torch.int32)
        logits = m.prefill(ids, 0, 0, table)
        record = timeline.prompt(m, ids, 0, 0, logits)
        compulsory, issued = prompt_bytes(record, storage)
        # Count all selected embedding rows, in addition to the model weights.
        embedding = 128 * decode(1, 128, [6] * 23, **storage)["embedding"]
        weight_ms = (compulsory + embedding) * 1e3 / DRAM
        packed_ms = (issued + embedding) * 1e3 / DRAM
        floor = max(base["fpu_ms"], weight_ms) + base["step_floor_ms"]
        results.append(
            dict(
                trial=i,
                ttft_floor_ms=floor,
                weight_ms=weight_ms,
                packed_ms=packed_ms,
                expert_mean=statistics.mean(record["experts"]),
            )
        )
    mean = statistics.mean(r["ttft_floor_ms"] for r in results)
    print(
        json.dumps(
            dict(
                served_point=path,
                seed=cases[0]["seed"],
                trials=results,
                mean_floor_ms=mean,
                ttft_ms=client["ttft_ms"],
                share=mean / client["ttft_ms"],
            )
        ),
        flush=True,
    )


def suffix_sweep(m, tokens, table, context, restore, timeline):
    storage = weight_tiles(m)
    widths = (128, 256, 512, 1024) if m.prompt.isolated else (256, 512, 1024)
    for width in widths:
        ids = tokens[context : context + width]
        assert len(ids) == width
        samples = []
        for trial in range(3):
            ttnn.synchronize_device(m.mesh)
            begin = time.perf_counter()
            logits = m.prompt.prefill(ids, context, 0, table, restore=restore)
            samples.append(time.perf_counter() - begin)
            if not trial:
                expected = logits.clone()
            torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        record = timeline.prompt(m, ids, context, restore, expected)
        compulsory, issued = prompt_bytes(record, storage)
        embed = width * decode(1, context, [6] * 23, **storage)["embedding"]
        fpu = sum(prefill(width, context).values()) * 64 / (110 * timeline.mhz * 1e6)
        seconds = statistics.median(samples)
        print(
            json.dumps(
                dict(
                    context=context,
                    restored_width=width,
                    samples=samples,
                    seconds=seconds,
                    fpu_seconds=fpu,
                    dram_seconds=(compulsory + embed) / DRAM,
                    packed_seconds=(issued + embed) / DRAM,
                    util=max(fpu, (compulsory + embed) / DRAM) / seconds,
                )
            ),
            flush=True,
        )


def through_logits(m, row):
    """Timestamp once the final projection has completed, then inspect that row."""
    ttnn.synchronize_device(m.mesh)
    ready = time.perf_counter()
    return ready, m.read(1, first=row)[0]


def short_readout(m, tokens, table, expected):
    # Keep the original measurement intact. In this second set of six
    # samples, fence before readback so transfer and conversion are visible.
    paired = []
    for _ in range(6):
        ttnn.synchronize_device(m.mesh)
        begin = time.perf_counter()
        ready, logits = m.prompt.prefill(tokens, 0, 0, table, readout=lambda row: through_logits(m, row))
        end = time.perf_counter()
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)
        paired.append([ready - begin, end - ready, end - begin])
    print(json.dumps(dict(readout_length=128, paired=paired)), flush=True)


def whole_prompts(m, tokens, table, expected, timeline):
    """Time cold prompts with one vocabulary read. Separately sum every marked program.

    Compare the final output of every 1024-token chunk of the instrumented
    pass with the corresponding unmarked prefix measurement. Earlier heads
    are independent of the recurrent and paged KV state and do not enter
    the sum for a longer endpoint.
    """
    lengths = [n for n in SPEC["prefill_lengths"] if 1024 <= n <= len(tokens)]
    for length in lengths:
        ttnn.synchronize_device(m.mesh)
        start = time.perf_counter()
        for pos in range(0, length, 16384):
            end = min(length, pos + 16384)
            final = end == length
            last = m.prompt.prefill(
                tokens[pos:end],
                pos,
                0,
                table,
                project=final,
                readout=(lambda row: through_logits(m, row)) if final else (lambda _: None),
            )
            if not final:
                # Bound the queue and report progress during the million-token run.
                ttnn.synchronize_device(m.mesh)
                print("whole prefill", end, "of", length, flush=True)
        end_time = time.perf_counter()
        elapsed = end_time - start
        ready, last = last
        torch.testing.assert_close(last, expected[length], rtol=0, atol=0)
        print(json.dumps(dict(readout_length=length, paired=[[ready - start, end_time - ready, elapsed]])), flush=True)
        floor = sum(prefill(length).values()) * 64 / (110 * timeline.mhz * 1e6)
        print(
            json.dumps(
                dict(
                    whole_length=length, seconds=elapsed, fpu_seconds=floor, util=floor / elapsed, tps=length / elapsed
                )
            ),
            flush=True,
        )

    totals = {}
    overhead = [0.0] * 4
    m._table(table.reshape(1, -1))
    for pos in range(0, len(tokens), 1024):
        end = pos + 1024
        m.prompt.bulk.inputs(tokens[pos:end], pos, 0)
        ttnn.execute_trace(m.mesh, m.traces["timed", 1024], cq_id=0, blocking=True)
        torch.testing.assert_close(m.read(32)[-1], expected[end], rtol=0, atol=0)
        parts, dispatch = timeline.report(1, pos, 1024, collect=True)
        for kind, us in parts.items():
            if kind == "vocabulary":
                totals[kind] = us
            else:
                totals[kind] = totals.get(kind, 0) + us
        overhead = [a + b for a, b in zip(overhead, dispatch, strict=True)]
        if end in lengths:
            print(
                json.dumps(
                    dict(
                        timeline_us=totals,
                        dispatch_us=[v * 1024 / end for v in overhead],
                        batch=1,
                        context=0,
                        length=end,
                        measured_chunks=end // 1024,
                    )
                ),
                flush=True,
            )
        elif end % 16384 == 0:
            print("timed through", end, flush=True)


def run(mesh, options):
    tokens = torch.load(options.tokens, weights_only=True, mmap=True)["tokens"].int().flatten()
    assert tokens.numel() > options.length
    m = Model(mesh, 16, 1048576, prefix_slots=128)
    try:
        timeline = Timeline(m, options.mhz, detail=options.detail) if options.breakdown or options.detail else None
        if timeline:
            assert m.bulk and m.grouped
        print(
            json.dumps(
                dict(mhz=options.mhz, storage=weight_tiles(m), breakdown=bool(timeline), counted_suffix=isolated_page())
            ),
            flush=True,
        )
        if options.suffixes:
            assert {p.length for p in m.prompt.intermediate} == {256, 512}
        routes = prepare(m, options.batch, options.length == 1048576, timeline, options.suffixes)
        base = torch.arange(8192, dtype=torch.int32)
        timings = []
        for _ in range(6):
            start = time.perf_counter()
            short = m.prefill(tokens[:128], 0, 0, base)
            timings.append(time.perf_counter() - start)
        print(json.dumps(dict(length=128, seconds=statistics.median(timings[1:]), samples=timings)), flush=True)
        if options.whole:
            short_readout(m, tokens[:128], base, short)
        if timeline:
            timeline.prompt(m, tokens[:128], 0, 0, short)
            if options.point:
                replay_point(m, timeline, options.point, base)
        clocks = []
        expected = {}
        elapsed = 0
        tick = time.monotonic()
        for pos in range(0, options.length, 1024):
            end = pos + 1024
            point = end in SPEC["prefill_lengths"]
            measure = point and end in SPEC["decode_contexts"]
            # In breakdown mode only, checkpoint the start of each profiled
            # chunk. Re-run this chunk with markers after the regular trace.
            previous = timeline and end + 1024 in SPEC["prefill_lengths"]
            save, through = (18, end - 128) if measure else ((19, end) if previous else (0, 0))
            start = time.perf_counter()
            last = m.prompt.prefill(tokens[pos:end], pos, 0, base, save=save, save_at=through)
            chunk_seconds = time.perf_counter() - start
            elapsed += chunk_seconds
            if point or not pos % 8192:
                clocks.append(read_clocks())
            if pos in (0, *SPEC["decode_contexts"]) or end == 1048576:
                print(json.dumps(dict(context=pos, suffix=1024, seconds=chunk_seconds)), flush=True)
            assert last.isfinite().all()
            if options.whole:
                expected[end] = last.clone()
            if point:
                if timeline:
                    timeline.prompt(m, tokens[pos:end], pos, 19, last)
                tiles = prefill(end)
                floor = sum(tiles.values()) * 64 / (110 * options.mhz * 1e6)
                print(
                    json.dumps(
                        dict(
                            length=end,
                            aiclk_mhz=dict(
                                minimum=list(map(min, zip(*clocks, strict=True))),
                                maximum=list(map(max, zip(*clocks, strict=True))),
                                median=list(map(statistics.median, zip(*clocks, strict=True))),
                                samples=len(clocks),
                            ),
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
                    branch(m, tokens, end, batch, routes, options.reps, timeline)
                # Restore the original session without including the probes
                # or the redundant last page in prefill latency.
                tail = tokens[end - 128 : end]
                if options.suffixes and end == 1048576:
                    # Slot 19 was saved at the start of the final bulk chunk.
                    suffix_sweep(m, tokens, base, end - 1024, 19, timeline)
                elif options.suffixes:
                    checkpoint = m.prompt.prefill(tail, end - 128, 0, base, restore=18, save=20, save_at=end)
                    torch.testing.assert_close(last, checkpoint, atol=0, rtol=0)
                    suffix_sweep(m, tokens, base, end, 20, timeline)
                restored = m.prompt.prefill(tail, end - 128, 0, base, restore=18)
                torch.testing.assert_close(last, restored, atol=0, rtol=0)
        if options.whole:
            whole_prompts(m, tokens[: options.length], base, expected, timeline)
    finally:
        m.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, choices=SPEC["prefill_lengths"][1:], default=32768)
    p.add_argument("--tokens", default="/tmp/cascade-reference/long.pt")
    p.add_argument("--batch", nargs="+", type=int, default=SPEC["batch_sizes"])
    p.add_argument("--mhz", type=float, required=True)
    p.add_argument("--breakdown", action="store_true")
    p.add_argument("--point", help="Replay the five measured server prompts from this point.jsonl")
    p.add_argument(
        "--suffixes", action="store_true", help="Time restored 128 (isolated)/256/512/1024 suffixes with physical KV"
    )
    p.add_argument("--whole", action="store_true", help="Repeat cold prompts, time every program and check every chunk")
    p.add_argument("--detail", action="store_true", help="Include writer milestones for all decode layers")
    p.add_argument("--reps", type=int, default=5)
    options = p.parse_args()
    if options.point or options.whole or options.suffixes:
        options.breakdown = True
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        # Keep both regular and counter-instrumented traces, including
        # the two intermediate prompt lengths and both decode batches.
        trace_region_size=320000000 if options.breakdown or options.detail else 192000000,
    )
    try:
        run(dev, options)
    finally:
        ttnn.close_mesh_device(dev)

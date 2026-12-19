# SPDX-License-Identifier: Apache-2.0
"""Measure TP4 trace replay at a fixed logical position and with device token feedback."""

import argparse
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn

from ..floors import BANDWIDTH, decode, expert_tile_size
from ..reference.fp32 import Checkpoint, snapshot_path
from ..reference.value_columns import reduced_columns
from ..serving.sampler.reference import VOCAB, pack
from . import compare_schedules
from .dense import flat, ring
from .dispatch import UNRESERVED, ring_option, worker_l1_size
from .dsa.check import seed_cache
from .model import Model
from .moe.check_multi import unpack
from .page_order import LAYOUTS, index_pages
from .runtime import Runtime


def measure(rt, trace, trials, steps):
    wall = []
    for _ in range(trials):
        start = time.perf_counter_ns()
        for _ in range(steps):
            rt.replay(trace)
        rt.sync()
        wall.append((time.perf_counter_ns() - start) * 1e-6 / steps)
    return statistics.median(wall), [round(t, 4) for t in wall]


def run(mesh, args):
    size = max(args.contexts) + args.trials * args.steps + 16
    ckpt = Checkpoint(snapshot_path())
    batch = args.batch
    pool = None
    if args.pool_context is not None or args.pool_tokens is not None:
        from .cache_size import seeded_pool

        if not args.server_weights or args.page_order:
            raise ValueError("Pool replay requires standard server weights and sequential pages")
        pool = seeded_pool(batch, args.capacity, args.pool_context, args.pool_tokens, size)
    if args.server_weights:
        from ..serving import adapter

        adapter.configure_weights()
    # Active rows determine seeded KV traffic. The worker arena must
    # still support the largest bucket configured by the server.
    model = Model(
        mesh,
        ckpt,
        args.capacity or batch,
        args.pool_context if pool else size,
        cache_dir=args.cache,
        stage_spares=args.compare_schedules in compare_schedules.GDP_SPARE,
    )
    if args.server_weights:
        adapter.verify_weights(model)
    for kind, layer in zip(model.pattern, model.layers):
        if kind == "E" and args.moe_retain is not None:
            layer.wide.moe_retain_mode = args.moe_retain
        if kind != "E" and args.wide_retain is not None:
            layer.wide.retain_mode = args.wide_retain
        if kind == "*":
            if args.schedule is not None:
                layer.stage.batch_mode = args.schedule
            if args.dsa_timing:
                layer.stage.index_timing = ttnn.empty(
                    [88, 16],
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                layer.stage.log_key_vc = True
            layer.stage.key_vc = args.key_vc
            if args.key_network is not None:
                layer.stage.key_network = args.key_network
            if args.batch_digits is not None:
                layer.stage.batch_digits = args.batch_digits
            if args.kv_pipeline is not None:
                layer.stage.kv_pipeline = args.kv_pipeline
            if args.histogram is not None:
                layer.stage.histogram = args.histogram
            if args.prefetch_keys is not None:
                layer.stage.prefetch_keys = args.prefetch_keys
            if args.key_wave is not None:
                assert batch == 1
                layer.stage.key_wave = args.key_wave
            if args.dsa_pull is not None:
                assert batch == 1
                layer.stage.pull_exchange = args.dsa_pull
            if args.projection_vc is not None:
                assert batch == 1
                layer.stage.projection_vc = args.projection_vc
            if args.dsa_projection is not None:
                assert batch == 1
                layer.stage.single_projection = args.dsa_projection
            if args.index_mode is not None:
                layer.stage.index_mode = args.index_mode
        if kind == "M":
            layer.stage.compact = args.compact
            if args.single_depth is not None:
                layer.stage.single_depth = args.single_depth
            if args.gdp_readout is not None:
                layer.stage.readout_mode = args.gdp_readout
            if args.defer_w2:
                layer.stage.defer_w2 = True
            if args.batch_readout is not None:
                layer.stage.batch_readout_mode = args.batch_readout
            if args.no_both_gates:
                layer.stage.both_gates = False
            if args.batch_rebalance:
                layer.stage.batch_rebalance = True
            if args.gdp_depth is not None:
                layer.stage.batch_depth = args.gdp_depth
            if args.gdp_state_vc is not None:
                layer.stage.state_vc = args.gdp_state_vc
            if args.gdp_reset_vc is not None:
                layer.stage.reset_vc = args.gdp_reset_vc
            if args.gdp_release is not None:
                layer.stage.direct_release = args.gdp_release
            if args.gdp_schedule is not None:
                assert batch == 16
                layer.stage.batch_schedule = args.gdp_schedule
            if args.gdp_gather is not None:
                layer.stage.batch_gather = args.gdp_gather
            if args.tiled_readout:
                layer.stage.tiled_readout = True
            if not args.compact:
                layer.stage.early_gate = layer.stage.pipelined = False
    bfp8_gdp_columns = sum(
        reduced_columns(layer.protect_v)
        for kind, layer in zip(model.pattern, model.layers)
        if kind == "M" and layer.bfp8
    )
    native_w1 = sum(
        layer.short_w1 is not None and (batch == 1 or getattr(layer, "batch_native_w1", False))
        for kind, layer in zip(model.pattern, model.layers)
        if kind == "E"
    )
    print("native W1 layers for this batch", native_w1, flush=True)
    expert_bytes = expert_tile_size(model)
    print("expert tile bytes", expert_bytes, flush=True)
    bfp8_vocab = 8 * 32 * sum(s.columns for s in model.head.stripes if s.bfp8)
    mem = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    print(
        "free per bank after weights",
        mem.total_bytes_free_per_bank,
        "largest",
        mem.largest_contiguous_bytes_free_per_bank,
    )
    pages = (size + 31) // 32
    # Logical rows stay compact and contiguous. Keep all unaddressed pages
    # resident as in the actual worker, including one guard per slot.
    blocks = pool.slots // 32 if pool else pages * batch + (batch if args.server_weights else 1)
    cache = model.allocate_kv_cache(blocks, 32)
    if args.server_weights and expert_bytes == 896:
        from .cache_size import CacheSize

        arena = pool or CacheSize(pages * batch * 32, batch, bf16_million=model.bf16_million)
        adapter.verify_split(model, cache, arena, blocks * 32)
    rt = Runtime(mesh)

    def replay(model, args, verify):
        measure_model(
            model, args, verify, mesh, rt, cache, ckpt, pages, expert_bytes, bfp8_gdp_columns, bfp8_vocab, native_w1
        )

    compare_schedules.run(model, args, replay, sampler=rt.sampler)


def measure_model(
    model, args, verify, mesh, rt, cache, ckpt, pages, expert_bytes, bfp8_gdp_columns, bfp8_vocab, native_w1
):
    batch = args.batch
    if verify is not None:
        print("expert tile bytes", expert_bytes, flush=True)
    compressed = cache[model.pattern.index("*")][0].shape[-1] == 272
    timeline = None
    if args.profile:
        timeline = flat(mesh, 2)
        for i, layer in enumerate(model.layers):
            layer.wide.substep = timeline.buffer_address() + i * 32
    mapping = None
    if args.page_order is not None:
        assert batch == 1 and max(args.contexts) == 1048576
        mapping = index_pages(args.page_order, pages + 1)
        print("Physical DSA page map", args.page_order, "blocks", len(mapping), flush=True)
    seed_cache(model, cache, ckpt, args.folder, rt, mapping=mapping)
    tokens = rt.zeros(1, 32, unsigned=True)
    pos = rt.zeros(1, 32)
    ids = rt.zeros(1, 32)
    width = ((args.pool_context + 1023) // 1024) * 32 if args.pool_context else (pages + 31) // 32 * 32
    if args.pool_context:
        print("Server pool replay", batch, args.capacity, args.pool_tokens, args.pool_context, width, flush=True)
    table = rt.zeros(batch, width)
    host = torch.zeros(batch, table.shape[-1], dtype=torch.int32)
    host[:, :pages] = torch.arange(1, batch * pages + 1, dtype=torch.int32).reshape(batch, pages)
    if mapping is not None:
        host[:, :pages] = mapping[1:].int()
    rt.put(table, host)
    lanes = torch.zeros(1, 32, dtype=torch.int32)
    lanes[0, :batch] = torch.arange(batch)
    rt.put(ids, lanes)
    rt.set_policy(
        pack(
            SimpleNamespace(
                seed=list(range(17, 17 + batch)),
                temperature=[0.8] * batch,
                top_p=[1.0] * batch,
                min_p=[0.005] * batch,
                top_k=[VOCAB] * batch,
            )
        )
    )
    step, logits = model.bind_decode(cache, tokens, pos, table, ids, batch)
    sample = rt.bind_sample(logits, tokens, pos, batch)
    initial = torch.zeros(1, 32, dtype=torch.int32)
    initial[0, :batch] = 1043 + torch.arange(batch) * 119

    active = None
    if args.active_mask is not None:
        active = torch.tensor([bool(args.active_mask & (1 << row)) for row in range(batch)])
        print("B16 active rows", active.nonzero().flatten().tolist(), flush=True)

    def reset(p):
        loc = torch.full((1, 32), -1, dtype=torch.int32)
        loc[0, :batch] = p
        if active is not None:
            loc[0, :batch][~active] = -1
        rt.put(pos, loc)
        rt.put(tokens, initial)

    def prepare(p):
        # An absolute start of zero clears all recurrent state. Also overwrite
        # KV[0] reproducibly so the route replay has identical inputs.
        reset(0)
        step()
        reset(p)
        rt.sync()

    def read(tensor):
        return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])[0, :batch].clone()

    def routes_for(p, feedback, expected):
        prepare(p)
        # At B1 ten distinct routes are guaranteed. Record the real IDs
        # anyway to detect precision differences across probe schedules.
        selected = model.moe_exchange._buffers[5, 1] if batch == 1 else model.boundary.scratch("selection", 1)
        # Re-run all programs with intervening readbacks only in this untimed
        # pass. The same selection buffer is reused by the next MoE layer.
        result = []
        trajectory = []
        for _ in range(args.trials * args.steps):
            rows = []
            for which, op in zip("I" + model.pattern + "O", step.programs, strict=True):
                op()
                if which == "E":
                    rows.append(unpack(selected, batch).view(torch.int32)[:, :10].clone())
            result.append(torch.stack(rows))
            if feedback:
                sample()
                if args.compare_schedules == "sampler":
                    trajectory.append(
                        torch.stack(
                            [ttnn.to_torch(t).view(torch.int32).clone() for t in ttnn.get_device_tensors(tokens)]
                        )
                    )
        if trajectory:
            verify.check(f"feedback_b{batch}_c{p}_all_ids", [torch.stack(trajectory)])
        assert torch.equal(read(tokens), expected)
        return torch.stack(result)

    reset(0)
    step()
    sample()
    rt.sync()
    traces = [rt.capture(step), rt.capture(lambda: (step(), sample()))]
    try:
        # A position written in one sweep must not seed a later prefix.
        # The opt-in diagnostic reproduces the old forward-only profiler's
        # terminal KV write for comparison with archived route IDs.
        contexts = args.contexts if args.legacy_tail else sorted(args.contexts, reverse=True)
        for context in contexts:
            for name, trace in zip(("forward", "feedback"), traces):
                prepare(context)
                timing, series = measure(rt, trace, args.trials, args.steps)
                end = read(pos)
                last = context + (0 if name == "forward" else args.trials * args.steps)
                if active is None:
                    assert (end == last).all()
                else:
                    assert (end[active] == last).all() and (end[~active] == -1).all()
                    assert torch.equal(read(tokens).to(torch.int32)[~active], initial[0, :batch][~active])
                assert all(torch.isfinite(ttnn.to_torch(t)).all() for t in ttnn.get_device_tensors(logits))
                label = f"{name}_b{batch}_c{context}"
                if active is not None:
                    label += f"_mask{args.active_mask:04x}"
                print(label, "timed", series, flush=True)
                expected = read(tokens)
                if verify is not None:
                    verify.check(label + "_tokens", [expected, end])
                    verify.check(label + "_logits", [ttnn.to_torch(t) for t in ttnn.get_device_tensors(logits)])
                if args.profile:
                    # Replay the actual timed trajectory. Repeating a forward
                    # call at its terminal token overweights a single route
                    # distribution and advances the GDP state at a fixed row.
                    samples = []
                    attention = []
                    count = args.trials * args.steps
                    while len(samples) < args.profile:
                        prepare(context)
                        selected_steps = min(count, args.profile - len(samples))
                        for j in range(count):
                            rt.replay(trace)
                            if (j + 1) * selected_steps // count > j * selected_steps // count:
                                rt.sync()
                                samples.append(substeps(timeline, len(model.layers)))
                                if args.dsa_timing:
                                    attention.append(index_marks(model))
                        rt.sync()
                        assert torch.equal(read(tokens), expected), label
                        assert torch.equal(read(pos), end), label
                    report_substeps(label, model.pattern, torch.stack(samples), residual=batch == 1)
                    if attention:
                        ticks = torch.stack(attention)
                        torch.save(ticks, label + "_index.pt")
                        rates = ticks[..., :64, :15].float() / 1350
                        print(label, "DSA worker means us", rates.mean((0, 1, 2, 3)).tolist(), flush=True)
                if args.legacy_tail and name == "feedback":
                    for _ in range(args.legacy_tail):
                        rt.replay(traces[0])
                    rt.sync()
                    assert torch.equal(read(tokens), expected) and torch.equal(read(pos), end)
                routes = routes_for(context, name == "feedback", expected)
                assert routes.shape == (args.trials * args.steps, 28, batch, 10)
                # Retain every row for equality checks. Only live rows count
                # toward the useful route union, state and KV traffic.
                live = routes
                if active is not None:
                    assert not routes[:, :, ~active].count_nonzero()
                    live = routes[:, :, active]
                assert (live >= 0).all() and (live < 512).all() and (live.sort().values.diff() > 0).all()
                filename = label + "_routes.pt"
                torch.save(routes, filename)
                if verify is not None:
                    verify.check(label + "_routes", [routes])
                if args.compare_routes:
                    previous = torch.load(args.compare_routes / filename, map_location="cpu", weights_only=True)
                    assert torch.equal(previous, routes), label
                    print(label, "identical route IDs", routes.numel(), flush=True)
                # All sparse layers use the mode captured for this batch.
                # Index ownership reduces key reads. Only full query ownership
                # also reduces KV reads, including below the top-k threshold.
                modes = {
                    layer.stage.active_index_mode or ""
                    for kind, layer in zip(model.pattern, model.layers)
                    if kind == "*"
                }
                assert len(modes) == 1
                mode = modes.pop()
                heads = mode in ("heads", "heads_filter", "heads_bins")
                partitioned = (
                    heads or mode in ("owners", "owners_filter") or (mode.startswith("tp") and context >= 65535)
                )
                parts = decode(
                    live,
                    context,
                    expert_bytes=expert_bytes / 1024,
                    cache_bytes=17 / 16 if compressed else 2,
                    index_shards=4 if partitioned else 1,
                    kv_shards=4 if heads else 1,
                    bfp8_gdp_columns=bfp8_gdp_columns,
                    bfp8_vocab=bfp8_vocab,
                    bfp8_shared_layers=native_w1,
                )
                floor = sum(parts.values()) * 1000 / BANDWIDTH
                print(
                    f"{name} B{batch} {context} floor={floor:.4f}ms step={timing:.4f}ms utilization={floor/timing:.3%} end={end.tolist()} samples={series}"
                )
                print("floor_us", {k: round(v * 1e6 / BANDWIDTH, 3) for k, v in parts.items()}, flush=True)
        if args.profile:
            # Last logits are resident. The standalone sample benchmark
            # touches no KV and consumes no sequence positions used later.
            for label, op in [("embed", step.programs[0]), ("head", step.programs[-1]), ("sample", sample)]:
                reset(0)
                rt.sync()
                traced = rt.capture(op)
                try:
                    print(label, "ms", measure(rt, traced, args.trials, 32))
                finally:
                    rt.release(traced)
    finally:
        for t in traces:
            rt.release(t)


def substeps(timeline, layers):
    # Subtract before converting to float, so 32-bit clock rollover works.
    times = []
    for t in ttnn.get_device_tensors(timeline):
        raw = ring.tile_rows_to_flat(ttnn.to_torch(t), 2048).view(torch.int32)[: layers * 8].reshape(layers, 8)
        jumps = raw[1:, 0] - raw[:-1, 0]
        assert (jumps > 0).all()
        delta = raw - raw[:, :1]
        elapsed = torch.cat([jumps, delta[-1:, 7]])
        times.append(torch.column_stack([elapsed, delta[:, 1:]]).float() / 1350)
    return torch.stack(times)


def index_marks(model):
    layers = [layer.stage for key, layer in zip(model.pattern, model.layers, strict=True) if key == "*"]
    data = torch.stack(
        [
            torch.stack([ttnn.to_torch(t).to(torch.int32).clone() for t in ttnn.get_device_tensors(stage.index_timing)])
            for stage in layers
        ]
    )
    assert data.shape == (8, 4, 88, 16)
    rows = data[:, :, :64]
    assert (rows[..., 15] >> 24 == 0x5A).all()
    assert (rows[..., :15] >= 0).all()
    assert torch.equal(rows[..., :6].sum(-1), rows[..., 6])
    return data


def report_substeps(label, pattern, samples, *, residual=False):
    """Mean start-to-start intervals. Final layer ends on its reader's last event."""
    torch.save(samples, label + "_events.pt")
    times = samples.mean((0, 1))
    for key in "M*-E":
        rows = times[[i for i, k in enumerate(pattern) if k == key]]
        if residual and key != "E":
            # Marker 5 follows the residual pack. Last layer lacks a next launch.
            interior = times[[i for i, k in enumerate(pattern[:-1]) if k == key]]
            print(
                label,
                key,
                "mean TP receipt to residual and residual to next program us",
                round(float((rows[:, 5] - rows[:, 4]).mean()), 3),
                round(float((interior[:, 0] - interior[:, 5]).mean()), 3),
            )
        events = [0, 1, 4, 7]
        if key in "M*":
            events = [0, 1, 2, 3, 4, 7]
        elif key == "E":
            events = [0, 1, 4, 5, 6, 7]
        print(
            label,
            key,
            len(rows),
            "mean program and cumulative event times us",
            [round(float(t), 2) for t in rows.mean(0)[events]],
            "total_ms",
            float(rows[:, 0].sum() / 1000),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--legacy-tail",
        type=int,
        default=0,
        choices=(0, 5),
        help="Restore the diagnostic terminal KV write from profiles before 20968ea2e45",
    )
    p.add_argument(
        "--dsa-timing", action="store_true", help="Collect 64 worker intervals per sparse layer during B1 profiling"
    )
    p.add_argument(
        "--key-vc", type=int, choices=range(6), help="Set B1 index read VC 0..3 or vary by worker (4) or group (5)"
    )
    p.add_argument("--server-weights", action="store_true", help="Apply and verify the HTTP worker's weight settings")
    p.add_argument("--trace-bytes", type=int, default=128000000)
    p.add_argument("--batch-digits", type=int, choices=range(3), help="B16 heads_bins digit table")
    p.add_argument("--kv-pipeline", type=int, choices=range(8), help="B16 heads_bins KV pipeline")
    p.add_argument("--histogram", type=int, choices=range(5), help="B16 heads_bins histogram schedule")
    p.add_argument("--prefetch-keys", type=int, choices=range(17), help="B16 heads_bins index prefetch")
    p.add_argument("--key-wave", type=int, choices=(1, 2, 4))
    p.add_argument("--key-network", type=int, choices=range(8))
    p.add_argument(
        "--dsa-pull", action=argparse.BooleanOptionalAction, help="B1 probability reads and six projection buffers"
    )
    p.add_argument("--projection-vc", type=int, choices=range(13), help="B1 DSA projection VC override")
    p.add_argument("--dsa-projection", type=int, choices=(0, 1, 2, 3), help="B1 DSA projection schedule override")
    p.add_argument("--schedule", type=int, choices=(0, 1, 2), help="Batched DSA projection schedule override")
    p.add_argument(
        "--index-mode",
        choices=(
            "dual",
            "dual_filter",
            "dual_prefix",
            "group_tags",
            "all_digits",
            "tp_filter_dual",
            "tp_digits",
            "tp_bitmap",
            "tp_bitmap_pad",
            "tp_ordinal",
            "tp_stream_bitmap",
            "owners",
            "owners_filter",
            "heads",
            "heads_filter",
            "heads_bins",
        ),
        help="Override DSA query ownership",
    )
    p.add_argument("--page-order", choices=LAYOUTS, help="Physical order of the seeded B1 million-token table")
    p.add_argument("--moe-retain", type=int, choices=(0, 1, 2, 3, 5), help="B1 expert residual schedule")
    p.add_argument("--wide-retain", type=int, choices=(0, 1, 2, 4, 6, 7), help="B1 residual update schedule")
    p.add_argument("--defer-w2", action="store_true", help="Delay B1 GDP W2 reads until W1 completes per bank")
    p.add_argument("--gdp-readout", type=int, choices=range(4), help="B1 compact readout mode")
    p.add_argument("--batch-readout", type=int, choices=range(4), help="Batched compact readout mode")
    p.add_argument("--single-depth", type=int, choices=range(3, 16), help="B1 GDP weight buffer depth")
    p.add_argument(
        "--no-both-gates", action="store_true", help="Only precompute gates for the first B16 user per worker"
    )
    p.add_argument("--batch-rebalance", action="store_true", help="Read GDP replica columns once at B2–16")
    p.add_argument("--gdp-depth", type=int, choices=range(3, 16), help="B16 GDP weight buffer depth")
    p.add_argument(
        "--gdp-state-vc",
        type=int,
        choices=range(-1, 6),
        help="B16 state VC, -1 inherited, 0–3 fixed, 4 by worker, 5 by row pair and head",
    )
    p.add_argument(
        "--gdp-reset-vc",
        action=argparse.BooleanOptionalAction,
        help="Restore VC 1 on B16 GDP state and projection readers at exit",
    )
    p.add_argument(
        "--gdp-release",
        type=int,
        choices=range(6),
        help="B16 W2 release, 0 baseline, 1 direct, 2 also retain all waves, 3 gather all, 4 push to senders, 5 push and replicate",
    )
    p.add_argument("--gdp-schedule", type=int, choices=(1, 17, 33, 49, 97), help="B16 GDP readout and state handoff")
    p.add_argument("--gdp-gather", type=int, choices=(*range(8), 13, 21, 29), help="Batched GDP gather mode")
    p.add_argument("--tiled-readout", action="store_true", help="Send B16 GDP readout directly to W2 workers")
    p.add_argument(
        "--compare-schedules",
        choices=compare_schedules.MODES,
        help="Replay memory schedules with identical dense and expert weights",
    )
    p.add_argument(
        "--active-mask", type=lambda x: int(x, 0), help="B16 idle-row trial, bit i keeps decode row i active"
    )
    p.add_argument("--compare-routes", type=Path, help="Require identical expert IDs to a recorded batch run")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16], default=1)
    p.add_argument("--pool-tokens", type=int, help="Physical KV allocation before per-user guards")
    p.add_argument("--pool-context", type=int, help="Worker maximum length for decode page tables")
    p.add_argument("--capacity", type=int, choices=(16,), help="Allocate the sixteen-user worker for sub-batch timing")
    p.add_argument("--profile", type=int, default=0, help="Number of untimed boundary timing samples")
    p.add_argument("--compact", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--contexts", type=int, nargs="+", default=[4096, 32768])
    ring_option(p)
    a = p.parse_args()
    if (a.histogram is not None or a.kv_pipeline is not None or a.batch_digits is not None) and (
        a.batch != 16 or a.index_mode not in (None, "heads_bins")
    ):
        p.error("KV pipeline, digit table and histogram controls require --batch 16 and heads_bins")
    if a.prefetch_keys is not None and (a.batch != 16 or a.index_mode not in (None, "heads_bins")):
        p.error("Index key prefetch requires --batch 16 and heads_bins")
    if a.active_mask is not None and (
        a.compare_schedules not in ("batch_idle", "batch_idle_unmarked")
        or a.batch != 16
        or not (0 < a.active_mask <= 0xFFFF and a.active_mask.bit_count() >= 9)
    ):
        p.error("--active-mask needs B16 batch_idle or batch_idle_unmarked with 9 to 16 active rows")
    if a.dsa_timing and not a.profile:
        p.error("DSA timing requires --profile")
    if a.batch != 1 and a.moe_retain is not None:
        p.error("--moe-retain requires B1")
    if a.batch != 1 and (a.dsa_timing or a.key_vc is not None):
        p.error("Index read channel controls require B1")
    if a.batch != 16 and any(v is not None for v in (a.gdp_depth, a.gdp_state_vc, a.gdp_reset_vc, a.gdp_release)):
        p.error("The GDP depth, VC and release controls require --batch 16")
    if (
        a.compare_schedules
        in (
            "instrumentation",
            "tp_unmarked",
            "tail_delays",
            "tail_early",
            "sparse_unmarked",
            "sparse_waves_unmarked",
            "index_lead_unmarked",
            "index_lead_waves_unmarked",
            "dsa_unmarked",
            "gdp_spare_unmarked",
            "parallel_gains_unmarked",
            "expert_tail_unmarked",
            "b1_input_unmarked",
            "b1_input_tail_unmarked",
            "early_qk_unmarked",
            "gdp_relay_unmarked",
            "sampler",
            "vocabulary",
            "shared_unmarked",
            "batch_idle_unmarked",
            "batch_startup_unmarked",
            "batch_front_unmarked",
            "batch_transfer_unmarked",
            "batch_rank_unmarked",
            "batch_lead_unmarked",
            "batch_lanes_unmarked",
            "gdp_sender_unmarked",
        )
        and a.dsa_timing
    ):
        p.error("Use the ordinary attention program when comparing timeline markers")
    if a.compare_schedules:
        if not a.server_weights or not a.profile or len(set(a.contexts)) != len(a.contexts):
            p.error("Paired runs need --server-weights, --profile and distinct contexts")
        try:
            compare_schedules.plan(a.compare_schedules, a.batch, a.contexts)
        except ValueError as exc:
            p.error(str(exc))
    if a.compare_routes:
        compare_schedules.check_route_shapes(a.compare_routes, a.batch, a.contexts, a.trials, a.steps)
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    assert ttnn.get_max_worker_l1_unreserved_size() == UNRESERVED
    worker = worker_l1_size(a.ring_kib)
    print("worker L1", worker, "config KiB", a.ring_kib, flush=True)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4), trace_region_size=a.trace_bytes, l1_small_size=24576, worker_l1_size=worker
    )
    try:
        run(mesh, a)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()

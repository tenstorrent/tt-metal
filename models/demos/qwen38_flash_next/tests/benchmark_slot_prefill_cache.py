"""serving slot-prefill trace replay benchmark.

Run with pytest -s. Measures steady-state eager and cached prefill
latency with synchronized device execution.
"""

import csv
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.test_galaxy_slots import (
    ON_SIMULATOR,
    TRACE_REGION_SIZE,
    _model,
    parametrize_galaxy,
)


@pytest.mark.parametrize("seq_len", [128])
@pytest.mark.parametrize("iterations", [30])
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="Galaxy hardware only")
@torch.no_grad()
def test_slot_prefill_cache_benchmark(
    mesh_device,
    seq_len,
    iterations,
):
    model, _, cfg = _model(mesh_device)

    slot = 0
    generator = torch.Generator().manual_seed(6402)

    prompts = [
        torch.randint(
            0,
            cfg.vocab_size,
            (seq_len,),
            generator=generator,
        )
        for _ in range(iterations + 1)
    ]
    prompt = prompts[0]

    def measure(cache_enabled):
        model.slot_prefill_cache_enabled = cache_enabled

        samples = []

        for i in range(iterations):
            ttnn.synchronize_device(model.mesh)
            start = time.perf_counter()

            model.prefill_slots({slot: prompts[i + 1]})

            ttnn.synchronize_device(model.mesh)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            samples.append(elapsed_ms)

            r, c = model.slots.chip(slot)
            if bool(model.slots.live[r, c]):
                model.slots.free(slot)

        return samples

    try:
        # Compile eager programs before enabling trace capture.
        model.slot_prefill_cache_enabled = False
        model.prefill_slots({slot: prompt})
        model.slots.free(slot)
        ttnn.synchronize_device(model.mesh)

        eager = measure(False)

        # Startup warmup/capture is outside the timed region.
        model.slot_prefill_cache_enabled = True

        model.warm_up_prefill()

        cache = model._slot_prefill_trace_cache
        assert cache is not None
        assert cache.entries
        assert all(e.ready for e in cache.entries.values())

        entries = dict(cache.entries)
        matches = [e for sig, e in entries.items() if sig.length == seq_len]
        assert len(matches) == 1
        entry = matches[0]

        trace_id = entry.controller.trace.trace_id
        assert trace_id is not None

        from unittest.mock import patch

        with patch.object(
            entry.controller,
            "replay",
            wraps=entry.controller.replay,
        ) as replay:
            cached = measure(True)
            assert replay.call_count == len(cached), (
                f"Expected {len(cached)} cached prefill replays, " f"observed {replay.call_count}"
            )

        assert cache.entries == entries
        assert cache.get(entry.signature) is entry
        assert entry.controller.trace.trace_id == trace_id

        def summarize(samples):
            return {
                "median": statistics.median(samples),
                "mean": statistics.mean(samples),
                "min": min(samples),
                "max": max(samples),
            }

        eager_stats = summarize(eager)
        cached_stats = summarize(cached)

        speedup = eager_stats["median"] / cached_stats["median"]

        print(f"\nSLOT PREFILL BENCH seq={seq_len} " f"iterations={iterations}")
        print(f"EAGER  {eager_stats}")
        print(f"CACHED {cached_stats}")
        print(f"SPEEDUP {speedup:.3f}x")

        def percentile(values, fraction):
            values = sorted(values)
            index = (len(values) - 1) * fraction
            lower = int(index)
            upper = min(lower + 1, len(values) - 1)
            return (
                (values[lower] * (upper - index) + values[upper] * (index - lower)) if upper != lower else values[lower]
            )

        csv_path = os.environ.get(
            "SLOT_PREFILL_BENCH_CSV",
            "/tmp/slot_prefill_benchmark_results.csv",
        )
        row = {
            "seq_len": seq_len,
            "iterations": iterations,
            "eager_median_ms": eager_stats["median"],
            "cached_median_ms": cached_stats["median"],
            "eager_p95_ms": percentile(eager, 0.95),
            "cached_p95_ms": percentile(cached, 0.95),
            "speedup": speedup,
            "reduction_pct": 100 * (1 - cached_stats["median"] / eager_stats["median"]),
        }

        exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            if not exists:
                writer.writeheader()
            writer.writerow(row)

        print(f"SLOT PREFILL CSV {row}", flush=True)

    finally:
        model.release_slot_prefill_trace_cache()

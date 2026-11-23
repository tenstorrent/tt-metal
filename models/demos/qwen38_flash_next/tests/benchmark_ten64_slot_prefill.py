"""TEN-64.2 slot-prefill trace replay benchmark.

Run with pytest -s. Measures steady-state eager and cached prefill
latency with synchronized device execution.
"""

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
@pytest.mark.parametrize("iterations", [10])
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="Galaxy hardware only")
@torch.no_grad()
def test_ten64_prefill_benchmark(
    mesh_device,
    monkeypatch,
    seq_len,
    iterations,
):
    model, _, cfg = _model(mesh_device)

    slot = 2
    generator = torch.Generator().manual_seed(6402)

    prompt = torch.randint(
        0,
        cfg.vocab_size,
        (seq_len,),
        generator=generator,
    )

    def measure(cache_enabled):
        model.slot_prefill_cache_enabled = cache_enabled

        monkeypatch.setenv(
            "QWEN38_SLOT_PREFILL_CACHE",
            "1" if cache_enabled else "0",
        )

        samples = []

        for i in range(iterations):
            ttnn.synchronize_device(model.mesh)
            start = time.perf_counter()

            model.prefill_slots({slot: prompt})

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
        monkeypatch.setenv("QWEN38_SLOT_PREFILL_CACHE", "0")
        model.prefill_slots({slot: prompt})
        model.slots.free(slot)
        ttnn.synchronize_device(model.mesh)

        eager = measure(False)

        # Startup warmup/capture is outside the timed region.
        model.slot_prefill_cache_enabled = True
        monkeypatch.setenv("QWEN38_SLOT_PREFILL_CACHE", "1")

        model.warm_up_prefill()

        cache = model._slot_prefill_trace_cache
        assert cache is not None
        assert cache.entries
        assert all(e.ready for e in cache.entries.values())

        trace_id = cache.entry.controller.trace.trace_id

        cached = measure(True)

        assert cache.entry.controller.trace.trace_id == trace_id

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

        print(f"\nTEN64 BENCH seq={seq_len} " f"iterations={iterations}")
        print(f"EAGER  {eager_stats}")
        print(f"CACHED {cached_stats}")
        print(f"SPEEDUP {speedup:.3f}x")

    finally:
        model.release_slot_prefill_trace_cache()

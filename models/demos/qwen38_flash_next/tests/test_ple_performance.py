# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TEN-51: PLE legacy versus tiled-convolution performance comparison."""

import csv
import statistics
import time
from pathlib import Path

import pytest

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_ple_optimization_parity import inputs, make_models

WARMUPS = 2
RUNS = 5
OUTPUT = Path("/tmp/ten51_ple_performance.csv")


def sync(mesh):
    ttnn.synchronize_device(mesh)


def benchmark(mesh, ple, cfg, h, e, use_history=False):
    samples = []

    for iteration in range(WARMUPS + RUNS):
        history = prepare_history(mesh, ple, cfg) if use_history else None

        sync(mesh)
        start = time.perf_counter_ns()

        out, next_history = ple.forward(h, e, history=history)

        sync(mesh)
        elapsed_us = (time.perf_counter_ns() - start) / 1000.0

        ttnn.deallocate(out)
        ttnn.deallocate(next_history)

        # The caller owns the supplied history; PLE does not consume it.
        if history is not None:
            ttnn.deallocate(history)

        if iteration >= WARMUPS:
            samples.append(elapsed_us)

    return statistics.median(samples), samples


def prepare_history(mesh, ple, cfg):
    h, e = inputs(mesh, cfg, 16, seed=999)
    out, history = ple.forward(h, e)

    sync(mesh)

    ttnn.deallocate(out)
    ttnn.deallocate(h)
    ttnn.deallocate(e)

    return history


def append_result(row):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "workload",
        "tokens",
        "legacy_median_us",
        "optimized_median_us",
        "speedup",
        "legacy_samples_us",
        "optimized_samples_us",
        "timing_type",
    ]

    exists = OUTPUT.exists()

    with OUTPUT.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)

        if not exists:
            writer.writeheader()

        writer.writerow(row)


@parametrize_galaxy()
@pytest.mark.parametrize(
    "workload,n",
    [
        ("decode1", 1),
        ("decode32", 32),
        ("prefill64", 64),
    ],
)
def test_ple_performance(mesh_device, workload, n):
    cfg, legacy, optimized = make_models(mesh_device)

    h, e = inputs(mesh_device, cfg, n, seed=1234 + n)

    try:
        use_history = workload.startswith("decode")

        old_us, old_samples = benchmark(mesh_device, legacy, cfg, h, e, use_history)

        new_us, new_samples = benchmark(mesh_device, optimized, cfg, h, e, use_history)

        speedup = old_us / new_us

        print(
            f"\\nTEN-51 {workload}: "
            f"legacy={old_us:.2f} us, "
            f"optimized={new_us:.2f} us, "
            f"speedup={speedup:.3f}x",
            flush=True,
        )

        append_result(
            {
                "workload": workload,
                "tokens": n,
                "legacy_median_us": round(old_us, 3),
                "optimized_median_us": round(new_us, 3),
                "speedup": round(speedup, 4),
                "legacy_samples_us": ";".join(map(str, old_samples)),
                "optimized_samples_us": ";".join(map(str, new_samples)),
                "timing_type": "synchronized_host_observed",
            }
        )

    finally:
        ttnn.deallocate(h)
        ttnn.deallocate(e)

# SPDX-License-Identifier: Apache-2.0
"""Timing utilities for eager and traced prefill benchmarks."""

import csv
import statistics
import time
from pathlib import Path


def measure_ms(run, synchronize, repeats=10, warmup=3):
    """Measure synchronized execution latency."""
    for _ in range(warmup):
        run()
        synchronize()

    samples = []
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        run()
        synchronize()
        samples.append((time.perf_counter() - start) * 1000)

    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


def throughput(tokens, latency_ms):
    return tokens * 1000.0 / latency_ms


def append_csv(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)

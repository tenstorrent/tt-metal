# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""PLE prefill optimization correctness and performance."""

import csv
import os
import statistics
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_ple_optimization_parity import assert_parity, inputs
from models.demos.qwen38_flash_next.tt.ple import PLEConfig, Qwen38PLE

FLAGS = (
    "QWEN38_PLE_BATCH_BCAST",
    "QWEN38_PLE_DIRECT_VALUE_REPEAT",
)

OUTPUT = Path("/tmp/ple_prefill_performance.csv")
WARMUPS = 2
RUNS = 5


def configure(monkeypatch, enabled):
    selected = {
        name.strip()
        for name in os.environ.get(
            "PLE_PREFILL_BENCHMARK_FLAGS",
            "BATCH_BCAST,DIRECT_VALUE_REPEAT",
        ).split(",")
        if name.strip()
    }

    for flag in FLAGS:
        short_name = flag.removeprefix("QWEN38_PLE_")
        monkeypatch.setenv(
            flag,
            "auto" if enabled and short_name in selected else "0",
        )


def make_ple(mesh):
    config = ref.text_config()
    cfg = PLEConfig.from_args(config)
    hf = ref.ple(config, seed=17, lightweight=True)
    weights = ref.state_dict(hf)
    return cfg, Qwen38PLE(mesh, cfg, weights, use_tiled_conv=True)


def run_once(mesh, ple, h, e):
    ttnn.synchronize_device(mesh)
    start = time.perf_counter_ns()

    out, history = ple.forward(h, e)

    ttnn.synchronize_device(mesh)
    elapsed_us = (time.perf_counter_ns() - start) / 1000

    return out, history, elapsed_us


def benchmark(mesh, ple, h, e):
    samples = []

    for i in range(WARMUPS + RUNS):
        out, history, elapsed_us = run_once(mesh, ple, h, e)

        ttnn.deallocate(out)
        ttnn.deallocate(history)

        if i >= WARMUPS:
            samples.append(elapsed_us)

    return statistics.median(samples), samples


def append_csv(row):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "tokens",
        "baseline_us",
        "optimized_us",
        "speedup",
        "baseline_samples",
        "optimized_samples",
    ]

    exists = OUTPUT.exists()

    with OUTPUT.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("n", [128, 512, 1024])
def test_ple_prefill_performance(mesh_device, monkeypatch, n):
    configure(monkeypatch, False)
    cfg, baseline = make_ple(mesh_device)

    configure(monkeypatch, True)
    _, optimized = make_ple(mesh_device)

    h, e = inputs(mesh_device, cfg, n, seed=1234 + n)

    try:
        configure(monkeypatch, False)
        out_base, hist_base, _ = run_once(mesh_device, baseline, h, e)

        configure(monkeypatch, True)
        out_opt, hist_opt, _ = run_once(mesh_device, optimized, h, e)

        assert_parity(mesh_device, out_base, out_opt, "PLE prefill output")
        assert_parity(mesh_device, hist_base, hist_opt, "PLE prefill history")

        ttnn.deallocate(out_base)
        ttnn.deallocate(hist_base)
        ttnn.deallocate(out_opt)
        ttnn.deallocate(hist_opt)

        configure(monkeypatch, False)
        base_us, base_samples = benchmark(mesh_device, baseline, h, e)

        configure(monkeypatch, True)
        opt_us, opt_samples = benchmark(mesh_device, optimized, h, e)

        speedup = base_us / opt_us

        print(
            f"\nPLE prefill{n}: "
            f"baseline={base_us:.2f} us, "
            f"optimized={opt_us:.2f} us, "
            f"speedup={speedup:.3f}x",
            flush=True,
        )

        append_csv(
            {
                "tokens": n,
                "baseline_us": round(base_us, 3),
                "optimized_us": round(opt_us, 3),
                "speedup": round(speedup, 4),
                "baseline_samples": ";".join(map(str, base_samples)),
                "optimized_samples": ";".join(map(str, opt_samples)),
            }
        )

    finally:
        configure(monkeypatch, False)
        ttnn.deallocate(h)
        ttnn.deallocate(e)

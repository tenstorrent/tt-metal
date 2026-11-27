import os

"""Sparse MoE: comparative dense vs padded sparse MoE benchmark."""

import gc
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_moe import _setup


def percentile(values, fraction):
    values = sorted(values)
    index = min(len(values) - 1, int((len(values) - 1) * fraction))
    return values[index]


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("n_experts", [64, 512])
@pytest.mark.parametrize("tokens", [1024, 1025, 1056, 1087, 1088, 1920, 2049])
def test_sparse_moe_compare_dense_sparse(mesh_device, n_experts, tokens, monkeypatch):
    """Compare warmed-up complete MoE forward latency."""

    warmup = 3
    iterations = 7

    _, _, moe, _, x_tt = _setup(
        mesh_device,
        n_experts,
        tokens,
        sparse_prefill=True,
    )

    assert moe.uses_sparse_experts(tokens)

    original_selection = moe.uses_sparse_experts

    def sync():
        ttnn.synchronize_device(mesh_device)

    def run_once():
        output = moe.forward(x_tt)
        sync()
        return output

    def measure(sparse):
        monkeypatch.setattr(
            moe,
            "uses_sparse_experts",
            lambda n: sparse,
        )

        for _ in range(warmup):
            output = run_once()
            del output

        gc.collect()
        sync()

        samples = []

        for _ in range(iterations):
            sync()
            start = time.perf_counter()

            output = run_once()

            elapsed_ms = (time.perf_counter() - start) * 1000
            samples.append(elapsed_ms)

            del output

        return {
            "median": statistics.median(samples),
            "p95": percentile(samples, 0.95),
            "min": min(samples),
            "max": max(samples),
        }

    phase = os.environ.get("SPARSE_MOE_PHASE", "both").lower()
    if phase not in ("dense", "sparse", "both"):
        raise ValueError(f"Invalid SPARSE_MOE_PHASE: {phase}")

    dense = None
    sparse = None

    try:
        if phase in ("dense", "both"):
            dense = measure(False)

        if phase in ("sparse", "both"):
            sparse = measure(True)
    finally:
        monkeypatch.setattr(
            moe,
            "uses_sparse_experts",
            original_selection,
        )

    padded = ((tokens + 63) // 64) * 64

    if phase != "both":
        result = dense if phase == "dense" else sparse
        print(
            f"SPARSE_MOE_RESULT E={n_experts} N={tokens} "
            f"padded={padded} phase={phase} "
            f"median_ms={result['median']:.3f} "
            f"p95_ms={result['p95']:.3f}",
            flush=True,
        )
        return

    speedup = dense["median"] / sparse["median"]

    print(
        f"\nSPARSE_MOE_RESULT "
        f"E={n_experts} "
        f"N={tokens} "
        f"padded={padded} "
        f"dense_ms={dense['median']:.3f} "
        f"sparse_ms={sparse['median']:.3f} "
        f"speedup={speedup:.3f} "
        f"dense_p95={dense['p95']:.3f} "
        f"sparse_p95={sparse['p95']:.3f}",
        flush=True,
    )

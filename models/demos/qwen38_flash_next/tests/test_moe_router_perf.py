"""Task 33: trace-replay timing for original and Gather-free MoE selection.

Run: pytest models/demos/qwen38_flash_next/tests/test_moe_router_perf.py -v -s

Times are host-observed synchronized trace-replay times, not individual kernel
cycle measurements. Run on an otherwise idle Blackhole chip.
"""

import statistics
import time

import pytest
import torch

import ttnn

E, K = 512, 10
REPLAYS = 100
REPEATS = 5


@pytest.fixture(scope="module")
def bh_device():
    device = ttnn.open_device(device_id=0)
    try:
        yield device
    finally:
        ttnn.close_device(device)


def _select(logits, optimized):
    if optimized == "l1_bf16":
        bf16 = ttnn.typecast(
            logits,
            ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        values, indices = ttnn.topk(
            bf16,
            k=K,
            dim=-1,
            largest=True,
            sorted=True,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        return indices, values

    bf16 = ttnn.typecast(logits, ttnn.bfloat16)
    values, indices = ttnn.topk(bf16, k=K, dim=-1, largest=True, sorted=True)
    if optimized:
        kept = ttnn.typecast(values, ttnn.float32)
    else:
        kept = ttnn.gather(logits, dim=-1, index=indices)
    return indices, kept


def _measure_trace(device, logits, optimized):
    # Compile kernels and populate program cache before capture.
    _select(logits, optimized)
    ttnn.synchronize_device(device)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    _outputs = _select(logits, optimized)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        for _ in range(10):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)

        samples = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            samples.append((time.perf_counter() - start) * 1e6 / REPLAYS)
        return statistics.median(samples)
    finally:
        ttnn.release_trace(device, trace_id)


@pytest.mark.parametrize("n", [32, 128])
def test_moe_router_selection_trace_perf(bh_device, n):
    torch.manual_seed(33 + n)
    host_logits = torch.randn((1, 1, n, E), dtype=torch.float32)
    logits = ttnn.from_torch(host_logits, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=bh_device)

    # Alternate measurement order to reduce systematic warm-cache bias.
    if n == 32:
        baseline = _measure_trace(bh_device, logits, optimized=False)
        optimized = _measure_trace(bh_device, logits, optimized=True)
    else:
        optimized = _measure_trace(bh_device, logits, optimized=True)
        baseline = _measure_trace(bh_device, logits, optimized=False)

    l1_bf16 = _measure_trace(bh_device, logits, optimized="l1_bf16")

    print(
        f"Task33 N={n} L1/BF16 selection: "
        f"{l1_bf16:.2f} us, "
        f"vs gather_free={optimized:.2f} us, "
        f"change={(optimized - l1_bf16) / optimized * 100:.1f}%"
    )

    speedup = baseline / optimized
    saving = (baseline - optimized) / baseline * 100
    print(
        f"\nTask33 N={n} E={E} K={K}: baseline={baseline:.2f} us, "
        f"gather_free={optimized:.2f} us, speedup={speedup:.3f}x, "
        f"saving={saving:.1f}%"
    )
    assert baseline > 0 and optimized > 0
    # Reporting-only: no speedup assertion until a target is agreed.


COMPUTE_SOFTMAX_FP32 = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)


def _select_and_softmax(logits, variant):
    """Benchmark equivalent router selection and normalization paths."""
    use_l1 = variant in ("l1_fp32", "l1_bf16")

    bf16 = ttnn.typecast(
        logits,
        ttnn.bfloat16,
        memory_config=(ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG),
    )

    values, indices = ttnn.topk(
        bf16,
        k=K,
        dim=-1,
        largest=True,
        sorted=True,
        memory_config=(ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG),
    )

    if variant == "baseline":
        kept = ttnn.gather(logits, dim=-1, index=indices)
    elif variant in ("gather_free", "l1_fp32"):
        kept = ttnn.typecast(values, ttnn.float32)
    elif variant == "l1_bf16":
        kept = values
    else:
        raise ValueError(f"Unknown variant: {variant}")

    weights = ttnn.softmax(
        kept,
        dim=-1,
        numeric_stable=True,
        compute_kernel_config=COMPUTE_SOFTMAX_FP32,
    )

    return indices, weights


def _measure_full_pipeline(device, logits, variant):
    # Compile before trace capture.
    _select_and_softmax(logits, variant)
    ttnn.synchronize_device(device)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    outputs = _select_and_softmax(logits, variant)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)

    try:
        for _ in range(10):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)

        samples = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            samples.append((time.perf_counter() - start) * 1e6 / REPLAYS)

        return statistics.median(samples)
    finally:
        ttnn.release_trace(device, trace_id)


@pytest.mark.parametrize("n", [32, 128])
def test_moe_router_full_pipeline_perf(bh_device, n):
    torch.manual_seed(33 + n)

    logits = ttnn.from_torch(
        torch.randn((1, 1, n, E), dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    results = {}
    variants = (
        "baseline",
        "gather_free",
        "l1_fp32",
        "l1_bf16",
    )

    for variant in variants:
        results[variant] = _measure_full_pipeline(bh_device, logits, variant)

    print(f"\\nTask33 full router N={n}, E={E}, K={K}")
    for variant, latency in results.items():
        print(f"  {variant:14s}: {latency:.2f} us")

    reference = results["baseline"]
    best = min(results, key=results.get)

    print(
        f"  Best: {best}, "
        f"speedup={reference / results[best]:.3f}x, "
        f"saving={(reference - results[best]) / reference * 100:.1f}%"
    )

    assert all(v > 0 for v in results.values())

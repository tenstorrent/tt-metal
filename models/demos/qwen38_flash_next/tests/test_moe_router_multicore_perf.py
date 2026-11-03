import statistics
import time

import pytest
import torch

import ttnn

E = 512
K = 10
REPLAYS = 100
REPEATS = 5


@pytest.fixture(scope="module")
def bh_device():
    device = ttnn.open_device(device_id=0)
    try:
        yield device
    finally:
        ttnn.close_device(device)


def _measure_trace(device, fn):
    # Compile and populate program cache.
    fn()
    ttnn.synchronize_device(device)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    outputs = fn()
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
def test_moe_router_multicore_topk_perf(bh_device, n):
    torch.manual_seed(33 + n)

    host = torch.randn(
        (1, 1, n, E),
        dtype=torch.float32,
    )

    logits = ttnn.from_torch(
        host,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    def standard():
        bf16 = ttnn.typecast(
            logits,
            ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        return ttnn.topk(
            bf16,
            k=K,
            dim=-1,
            largest=True,
            sorted=True,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

    def multicore():
        bf16 = ttnn.typecast(
            logits,
            ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

        row_major = ttnn.to_layout(
            bf16,
            ttnn.ROW_MAJOR_LAYOUT,
        )

        return ttnn.experimental.topk_large_indices(
            row_major,
            k=16,
        )

    standard_us = _measure_trace(bh_device, standard)
    multicore_us = _measure_trace(bh_device, multicore)

    print(
        f"\\nTask33 multicore TopK N={n}, E={E}: "
        f"standard={standard_us:.2f} us, "
        f"multicore={multicore_us:.2f} us, "
        f"ratio={standard_us / multicore_us:.3f}x"
    )

    assert standard_us > 0
    assert multicore_us > 0


@pytest.mark.parametrize("n", [32, 128])
def test_moe_router_multicore_recovery(bh_device, n):
    """Validate multicore index ordering and benchmark value recovery."""
    torch.manual_seed(330 + n)

    host = torch.randn((1, 1, n, E), dtype=torch.float32)

    logits = ttnn.from_torch(
        host,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    def multicore_indices():
        bf16 = ttnn.typecast(
            logits,
            ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

        row_major = ttnn.to_layout(
            bf16,
            ttnn.ROW_MAJOR_LAYOUT,
        )

        return ttnn.experimental.topk_large_indices(
            row_major,
            k=16,
        )

    # Correctness: compare multicore ordering with BF16 reference.
    indices16 = multicore_indices()
    host_indices16 = ttnn.to_torch(indices16).to(torch.int64)

    reference_bf16 = host.to(torch.bfloat16)
    reference_indices = torch.topk(
        reference_bf16.float(),
        k=K,
        dim=-1,
        largest=True,
        sorted=True,
    ).indices

    # Equal BF16 values can produce different valid tie orderings.
    # Compare selected scores as well as exact indices.
    selected = host_indices16[..., :K]

    exact_match = torch.equal(selected, reference_indices)

    recovered_scores = torch.gather(
        reference_bf16.float(),
        -1,
        selected,
    )
    reference_scores = torch.topk(
        reference_bf16.float(),
        k=K,
        dim=-1,
        sorted=True,
    ).values

    score_match = torch.equal(recovered_scores, reference_scores)

    print(f"\\nTask33 multicore N={n}: " f"exact_indices={exact_match}, " f"ordered_scores={score_match}")

    assert score_match, "Multicore indices are not ordered as expected; " "cannot safely take the first K entries."

    # Test device-side recovery using the returned K=16 indices.
    # This measures recovery of 16 logits; trimming to K=10
    # remains a separate integration requirement.
    def recover():
        idx = multicore_indices()

        # Gather expects an index tensor with a compatible layout.
        idx_tiled = ttnn.to_layout(idx, ttnn.TILE_LAYOUT)

        return ttnn.gather(
            logits,
            dim=-1,
            index=idx_tiled,
        )

    recovery_us = _measure_trace(bh_device, recover)

    print(f"Task33 multicore N={n}: " f"indices + recovery={recovery_us:.2f} us")

    assert recovery_us > 0


@pytest.mark.parametrize("n", [32, 128])
def test_moe_router_production_selection_perf(bh_device, n):
    """Benchmark actual Qwen38MoE standard and multicore selection."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt.moe import Qwen38MoE

    torch.manual_seed(330 + n)

    logits = ttnn.from_torch(
        torch.randn((1, 1, n, E), dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    # Selection methods require cfg.top_k.
    router = object.__new__(Qwen38MoE)
    router.cfg = SimpleNamespace(top_k=K)

    def standard():
        return router._select_router_logits_standard(logits)

    def multicore():
        return router._select_router_logits_multicore(logits)

    # Measure the standard production implementation.
    standard_us = _measure_trace(bh_device, standard)

    multicore_us = _measure_trace(bh_device, multicore)

    speedup = standard_us / multicore_us
    saving = (1.0 - multicore_us / standard_us) * 100

    print(
        f"\\nTask33 production selection N={n}, E={E}, K={K}: "
        f"standard={standard_us:.2f} us, "
        f"multicore={multicore_us:.2f} us, "
        f"speedup={speedup:.3f}x, "
        f"saving={saving:.1f}%"
    )

    assert standard_us > 0
    assert multicore_us > 0


@pytest.mark.parametrize("n", [32, 128])
@pytest.mark.parametrize(
    "scenario",
    ["unique", "ties", "boundary_ties"],
)
def test_moe_router_multicore_tie_breaking(bh_device, n, scenario):
    """Compare production TopK expert selection under BF16 ties."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt.moe import Qwen38MoE

    if scenario == "unique":
        # Construct 512 consecutive positive BF16 bit patterns.
        bits = torch.arange(0x3F80, 0x3F80 + E, dtype=torch.int16)
        row = bits.view(torch.bfloat16).float()

        assert torch.unique(row).numel() == E

    elif scenario == "ties":
        # Multiple ties, but a unique TopK membership boundary.
        row = torch.arange(E, dtype=torch.float32) // 4
    else:
        # 20 experts tied at the TopK membership boundary.
        row = torch.zeros(E, dtype=torch.float32)
        row[:20] = 10.0

    host = row.reshape(1, 1, 1, E).expand(1, 1, n, E).contiguous()

    logits = ttnn.from_torch(
        host,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    router = object.__new__(Qwen38MoE)
    router.cfg = SimpleNamespace(top_k=K)

    standard_indices, standard_values = router._select_router_logits_standard(logits)

    multicore_indices, multicore_values = router._select_router_logits_multicore(logits)

    standard = ttnn.to_torch(standard_indices).long()
    multicore = ttnn.to_torch(multicore_indices).long()

    assert standard.shape == multicore.shape

    exact = torch.equal(standard, multicore)

    # Compare expert membership independently of ordering.
    same_set = torch.equal(
        torch.sort(standard, dim=-1).values,
        torch.sort(multicore, dim=-1).values,
    )

    standard_scores = torch.gather(host, -1, standard)
    multicore_scores = torch.gather(host, -1, multicore)

    same_scores = torch.equal(
        standard_scores,
        multicore_scores,
    )

    print(
        f"\\nTask33 ties N={n}, scenario={scenario}: "
        f"exact={exact}, same_set={same_set}, "
        f"same_scores={same_scores}"
    )

    if not same_scores:
        print("\\n=== TEN-33 TOPK DIAGNOSTICS ===")
        print("Scenario:", scenario, "N:", n)
        print("Input first row, last 20:", host[0, 0, 0, -20:].tolist())
        print("Standard indices:", standard[0, 0, 0].tolist())
        print("Multicore indices:", multicore[0, 0, 0].tolist())
        print("Standard scores:", standard_scores[0, 0, 0].tolist())
        print("Multicore scores:", multicore_scores[0, 0, 0].tolist())

        mismatch = standard_scores != multicore_scores
        locations = mismatch.nonzero(as_tuple=False)
        print("Number of mismatched positions:", len(locations))
        print("First mismatches:", locations[:10].tolist())

        expected = torch.topk(
            host.to(torch.bfloat16).float(),
            k=K,
            dim=-1,
            sorted=True,
        )
        print("PyTorch indices:", expected.indices[0, 0, 0].tolist())
        print("PyTorch scores:", expected.values[0, 0, 0].tolist())
        print("================================\\n")

    assert same_scores, "Multicore TopK does not preserve sorted TopK scores."

    if scenario == "unique":
        assert exact, "Expert indices differ despite unique BF16 scores."

    if scenario == "ties":
        assert same_set, "Expert membership differs without boundary ties."

    # For boundary_ties, different expert membership is possible.
    # Report the difference rather than treating it as a failure.


# ---------------------------------------------------------------------------
# TEN-33: Three-way router selection benchmark
# A: Standard BF16 TopK
# B: Standard BF16 TopK + FP32 logit recovery
# C: Multicore TopK + FP32 logit recovery
# ---------------------------------------------------------------------------


def _ten33_select_variant(logits, variant):
    import ttnn

    bf16 = ttnn.typecast(
        logits,
        ttnn.bfloat16,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    if variant in ("standard_bf16", "standard_fp32"):
        values, indices = ttnn.topk(
            bf16,
            k=10,
            dim=-1,
            largest=True,
            sorted=True,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        ttnn.deallocate(bf16)

        if variant == "standard_bf16":
            return indices, values

        selected = ttnn.gather(
            logits,
            dim=-1,
            index=indices,
        )
        ttnn.deallocate(values)
        return indices, selected

    if variant == "multicore_fp32":
        row_major = ttnn.to_layout(bf16, ttnn.ROW_MAJOR_LAYOUT)
        indices16 = ttnn.experimental.topk_large_indices(
            row_major,
            k=16,
        )
        n = int(logits.shape[-2])
        indices10 = ttnn.slice(
            indices16,
            (0, 0, 0, 0),
            (1, 1, n, 10),
        )
        indices_tiled = ttnn.to_layout(
            indices10,
            ttnn.TILE_LAYOUT,
        )
        selected = ttnn.gather(
            logits,
            dim=-1,
            index=indices_tiled,
        )
        indices_u16 = ttnn.typecast(
            indices10,
            ttnn.uint16,
        )

        ttnn.deallocate(bf16)
        ttnn.deallocate(row_major)
        ttnn.deallocate(indices16)
        ttnn.deallocate(indices_tiled)
        ttnn.deallocate(indices10)
        return indices_u16, selected

    ttnn.deallocate(bf16)
    raise ValueError(f"Unknown variant: {variant}")


@pytest.mark.parametrize("n", [32, 128])
def test_three_way_router_selection_benchmark(bh_device, n):
    """
    TEN-33 fair three-way selection benchmark.

    A: Standard BF16 TopK
    B: Standard BF16 TopK + FP32 gather
    C: Multicore TopK + FP32 gather

    All variants use identical logits and TTNN trace replay.
    """

    import torch

    import ttnn

    torch.manual_seed(33)

    cpu_logits = torch.randn(
        (1, 1, n, 512),
        dtype=torch.float32,
    )

    logits = ttnn.from_torch(
        cpu_logits,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    variants = (
        "standard_bf16",
        "standard_fp32",
        "multicore_fp32",
    )

    results = {}

    for variant in variants:

        def select(variant=variant):
            return _ten33_select_variant(logits, variant)

        # Same trace replay timing used by existing TEN-33 tests.
        results[variant] = _measure_trace(bh_device, select)

    a = results["standard_bf16"]
    b = results["standard_fp32"]
    c = results["multicore_fp32"]

    print(f"\\nTEN-33 TRACE three-way benchmark: " f"N={n}, E=512, K=10")
    print(f"  standard_bf16  : {a:.2f} us")
    print(f"  standard_fp32  : {b:.2f} us")
    print(f"  multicore_fp32 : {c:.2f} us")
    print(f"  FP32 recovery overhead (B-A): {b-a:+.2f} us")
    print(f"  Multicore speedup (B/C): {b/c:.3f}x")
    print(f"  Practical speedup (A/C): {a/c:.3f}x")

    ttnn.deallocate(logits)


@pytest.mark.parametrize("n", [32, 128])
def test_moe_router_multicore_full_perf(bh_device, n):
    """Measure multicore TopK + Gather + softmax (K=16)."""
    from models.demos.qwen38_flash_next.tt.moe import COMPUTE_SOFTMAX_FP32

    torch.manual_seed(330 + n)
    logits = ttnn.from_torch(
        torch.randn((1, 1, n, E), dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    def multicore_full():
        bf16 = ttnn.typecast(
            logits,
            ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        row_major = ttnn.to_layout(
            bf16,
            ttnn.ROW_MAJOR_LAYOUT,
        )
        indices16 = ttnn.experimental.topk_large_indices(
            row_major,
            k=16,
        )
        indices_tiled = ttnn.to_layout(
            indices16,
            ttnn.TILE_LAYOUT,
        )
        selected16 = ttnn.gather(
            logits,
            dim=-1,
            index=indices_tiled,
        )
        weights16 = ttnn.softmax(
            selected16,
            dim=-1,
            numeric_stable=True,
            compute_kernel_config=COMPUTE_SOFTMAX_FP32,
        )
        return indices16, weights16

    latency = _measure_trace(bh_device, multicore_full)

    print(f"\\nTask33 N={n} multicore K=16 " f"TopK + Gather + softmax: {latency:.2f} us")
    assert latency > 0


@pytest.mark.parametrize("n", [32, 128])
def test_moe_router_multicore_k10(bh_device, n):
    """Multicore TopK16, extract TopK10, then Gather + softmax."""
    from models.demos.qwen38_flash_next.tt.moe import COMPUTE_SOFTMAX_FP32

    torch.manual_seed(330 + n)
    host = torch.randn((1, 1, n, E), dtype=torch.float32)

    logits = ttnn.from_torch(
        host,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    def multicore_k10():
        bf16 = ttnn.typecast(
            logits,
            ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

        row_major = ttnn.to_layout(
            bf16,
            ttnn.ROW_MAJOR_LAYOUT,
        )

        indices16 = ttnn.experimental.topk_large_indices(
            row_major,
            k=16,
        )

        indices10 = ttnn.slice(
            indices16,
            (0, 0, 0, 0),
            (1, 1, n, K),
        )

        indices_tiled = ttnn.to_layout(
            indices10,
            ttnn.TILE_LAYOUT,
        )

        selected10 = ttnn.gather(
            logits,
            dim=-1,
            index=indices_tiled,
        )

        weights10 = ttnn.softmax(
            selected10,
            dim=-1,
            numeric_stable=True,
            compute_kernel_config=COMPUTE_SOFTMAX_FP32,
        )

        return indices10, weights10

    indices10, weights10 = multicore_k10()

    assert tuple(ttnn.to_torch(indices10).shape) == (1, 1, n, K)
    assert tuple(ttnn.to_torch(weights10).shape) == (1, 1, n, K)

    latency = _measure_trace(bh_device, multicore_k10)

    print(f"\\nTask33 N={n} multicore K=10 " f"TopK + Gather + softmax: {latency:.2f} us")

    assert latency > 0


@pytest.mark.parametrize("n", [32, 128])
def test_moe_router_multicore_k10_correctness(bh_device, n):
    """Validate multicore TopK10 indices, scores, and softmax."""
    from models.demos.qwen38_flash_next.tt.moe import COMPUTE_SOFTMAX_FP32

    torch.manual_seed(330 + n)
    host = torch.randn((1, 1, n, E), dtype=torch.float32)

    logits = ttnn.from_torch(
        host,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    bf16 = ttnn.typecast(
        logits,
        ttnn.bfloat16,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    row_major = ttnn.to_layout(bf16, ttnn.ROW_MAJOR_LAYOUT)

    indices16 = ttnn.experimental.topk_large_indices(row_major, k=16)
    indices10 = ttnn.slice(
        indices16,
        (0, 0, 0, 0),
        (1, 1, n, K),
    )
    indices_tiled = ttnn.to_layout(indices10, ttnn.TILE_LAYOUT)

    selected10 = ttnn.gather(logits, dim=-1, index=indices_tiled)
    weights10 = ttnn.softmax(
        selected10,
        dim=-1,
        numeric_stable=True,
        compute_kernel_config=COMPUTE_SOFTMAX_FP32,
    )

    actual_indices = ttnn.to_torch(indices10).long()
    actual_weights = ttnn.to_torch(weights10).float()

    # Match the BF16 precision used for expert selection.
    bf16_host = host.to(torch.bfloat16).float()

    reference_scores, reference_indices = torch.topk(bf16_host, k=K, dim=-1, sorted=True)

    actual_scores = torch.gather(bf16_host, -1, actual_indices)

    # TopK may choose different indices for equal BF16 scores.
    assert torch.equal(actual_scores, reference_scores)

    # Routing weights are computed from the original FP32 logits.
    selected_fp32 = torch.gather(host, -1, actual_indices)
    expected_weights = torch.softmax(selected_fp32, dim=-1)

    max_error = (actual_weights - expected_weights).abs().max().item()

    exact_indices = torch.equal(actual_indices, reference_indices)

    print(
        f"\\nTask33 multicore correctness N={n}: "
        f"exact_indices={exact_indices}, "
        f"max_weight_error={max_error:.6g}"
    )

    assert torch.allclose(
        actual_weights,
        expected_weights,
        atol=2e-3,
        rtol=2e-3,
    )


@pytest.mark.parametrize("n", [32, 128])
def test_moe_router_production_selection_perf(bh_device, n):
    """Benchmark actual Qwen38MoE standard and multicore selection."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt.moe import Qwen38MoE

    torch.manual_seed(330 + n)

    logits = ttnn.from_torch(
        torch.randn((1, 1, n, E), dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    # Selection methods require cfg.top_k.
    router = object.__new__(Qwen38MoE)
    router.cfg = SimpleNamespace(top_k=K)

    def standard():
        return router._select_router_logits_standard(logits)

    def multicore():
        return router._select_router_logits_multicore(logits)

    # Measure the standard production implementation.
    standard_us = _measure_trace(bh_device, standard)

    multicore_us = _measure_trace(bh_device, multicore)

    speedup = standard_us / multicore_us
    saving = (1.0 - multicore_us / standard_us) * 100

    print(
        f"\\nTask33 production selection N={n}, E={E}, K={K}: "
        f"standard={standard_us:.2f} us, "
        f"multicore={multicore_us:.2f} us, "
        f"speedup={speedup:.3f}x, "
        f"saving={saving:.1f}%"
    )

    assert standard_us > 0
    assert multicore_us > 0


@pytest.mark.parametrize("n", [32, 128])
@pytest.mark.parametrize(
    "scenario",
    ["unique", "ties", "boundary_ties"],
)
def test_moe_router_multicore_tie_breaking(bh_device, n, scenario):
    """Compare production TopK expert selection under BF16 ties."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt.moe import Qwen38MoE

    if scenario == "unique":
        # Construct 512 consecutive positive BF16 bit patterns.
        bits = torch.arange(0x3F80, 0x3F80 + E, dtype=torch.int16)
        row = bits.view(torch.bfloat16).float()

        assert torch.unique(row).numel() == E

    elif scenario == "ties":
        # Multiple ties, but a unique TopK membership boundary.
        row = torch.arange(E, dtype=torch.float32) // 4
    else:
        # 20 experts tied at the TopK membership boundary.
        row = torch.zeros(E, dtype=torch.float32)
        row[:20] = 10.0

    host = row.reshape(1, 1, 1, E).expand(1, 1, n, E).contiguous()

    logits = ttnn.from_torch(
        host,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
    )

    router = object.__new__(Qwen38MoE)
    router.cfg = SimpleNamespace(top_k=K)

    standard_indices, standard_values = router._select_router_logits_standard(logits)

    multicore_indices, multicore_values = router._select_router_logits_multicore(logits)

    standard = ttnn.to_torch(standard_indices).long()
    multicore = ttnn.to_torch(multicore_indices).long()

    assert standard.shape == multicore.shape

    exact = torch.equal(standard, multicore)

    # Compare expert membership independently of ordering.
    same_set = torch.equal(
        torch.sort(standard, dim=-1).values,
        torch.sort(multicore, dim=-1).values,
    )

    standard_scores = torch.gather(host, -1, standard)
    multicore_scores = torch.gather(host, -1, multicore)

    same_scores = torch.equal(
        standard_scores,
        multicore_scores,
    )

    print(
        f"\\nTask33 ties N={n}, scenario={scenario}: "
        f"exact={exact}, same_set={same_set}, "
        f"same_scores={same_scores}"
    )

    if not same_scores:
        print("\\n=== TEN-33 TOPK DIAGNOSTICS ===")
        print("Scenario:", scenario, "N:", n)
        print("Input first row, last 20:", host[0, 0, 0, -20:].tolist())
        print("Standard indices:", standard[0, 0, 0].tolist())
        print("Multicore indices:", multicore[0, 0, 0].tolist())
        print("Standard scores:", standard_scores[0, 0, 0].tolist())
        print("Multicore scores:", multicore_scores[0, 0, 0].tolist())

        mismatch = standard_scores != multicore_scores
        locations = mismatch.nonzero(as_tuple=False)
        print("Number of mismatched positions:", len(locations))
        print("First mismatches:", locations[:10].tolist())

        expected = torch.topk(
            host.to(torch.bfloat16).float(),
            k=K,
            dim=-1,
            sorted=True,
        )
        print("PyTorch indices:", expected.indices[0, 0, 0].tolist())
        print("PyTorch scores:", expected.values[0, 0, 0].tolist())
        print("================================\\n")

    assert same_scores, "Multicore TopK does not preserve sorted TopK scores."

    if scenario == "unique":
        assert exact, "Expert indices differ despite unique BF16 scores."

    if scenario == "ties":
        assert same_set, "Expert membership differs without boundary ties."

    # For boundary_ties, different expert membership is possible.
    # Report the difference rather than treating it as a failure.


# ---------------------------------------------------------------------------
# TEN-33: Three-way router selection benchmark
# A: Standard BF16 TopK
# B: Standard BF16 TopK + FP32 logit recovery
# C: Multicore TopK + FP32 logit recovery
# ---------------------------------------------------------------------------


def _ten33_select_variant(logits, variant):
    import ttnn

    bf16 = ttnn.typecast(
        logits,
        ttnn.bfloat16,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    if variant in ("standard_bf16", "standard_fp32"):
        values, indices = ttnn.topk(
            bf16,
            k=10,
            dim=-1,
            largest=True,
            sorted=True,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        ttnn.deallocate(bf16)

        if variant == "standard_bf16":
            return indices, values

        selected = ttnn.gather(
            logits,
            dim=-1,
            index=indices,
        )
        ttnn.deallocate(values)
        return indices, selected

    if variant == "multicore_fp32":
        row_major = ttnn.to_layout(bf16, ttnn.ROW_MAJOR_LAYOUT)
        indices16 = ttnn.experimental.topk_large_indices(
            row_major,
            k=16,
        )
        n = int(logits.shape[-2])
        indices10 = ttnn.slice(
            indices16,
            (0, 0, 0, 0),
            (1, 1, n, 10),
        )
        indices_tiled = ttnn.to_layout(
            indices10,
            ttnn.TILE_LAYOUT,
        )
        selected = ttnn.gather(
            logits,
            dim=-1,
            index=indices_tiled,
        )
        indices_u16 = ttnn.typecast(
            indices10,
            ttnn.uint16,
        )

        ttnn.deallocate(bf16)
        ttnn.deallocate(row_major)
        ttnn.deallocate(indices16)
        ttnn.deallocate(indices_tiled)
        ttnn.deallocate(indices10)
        return indices_u16, selected

    ttnn.deallocate(bf16)
    raise ValueError(f"Unknown variant: {variant}")


@pytest.mark.parametrize("n", [32, 128])
def test_three_way_router_selection_benchmark(bh_device, n):
    """
    TEN-33 fair three-way selection benchmark.

    A: Standard BF16 TopK
    B: Standard BF16 TopK + FP32 gather
    C: Multicore TopK + FP32 gather

    All variants use identical logits and TTNN trace replay.
    """

    import torch

    import ttnn

    torch.manual_seed(33)

    cpu_logits = torch.randn(
        (1, 1, n, 512),
        dtype=torch.float32,
    )

    logits = ttnn.from_torch(
        cpu_logits,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=bh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    variants = (
        "standard_bf16",
        "standard_fp32",
        "multicore_fp32",
    )

    results = {}

    for variant in variants:

        def select(variant=variant):
            return _ten33_select_variant(logits, variant)

        # Same trace replay timing used by existing TEN-33 tests.
        results[variant] = _measure_trace(bh_device, select)

    a = results["standard_bf16"]
    b = results["standard_fp32"]
    c = results["multicore_fp32"]

    print(f"\\nTEN-33 TRACE three-way benchmark: " f"N={n}, E=512, K=10")
    print(f"  standard_bf16  : {a:.2f} us")
    print(f"  standard_fp32  : {b:.2f} us")
    print(f"  multicore_fp32 : {c:.2f} us")
    print(f"  FP32 recovery overhead (B-A): {b-a:+.2f} us")
    print(f"  Multicore speedup (B/C): {b/c:.3f}x")
    print(f"  Practical speedup (A/C): {a/c:.3f}x")

    ttnn.deallocate(logits)

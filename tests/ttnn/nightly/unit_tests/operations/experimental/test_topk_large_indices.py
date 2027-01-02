# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import numpy as np
import torch
import ttnn
from loguru import logger

from tt_py_test_utils_common.utility_functions import skip_with_llk_assert, skip_with_watcher
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program
from tests.ttnn.utils_for_testing import assert_equal
from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_score.topk_two_level_reference import (
    BLOCK,
    GENERATORS,
    K,
    assert_topk_exact,
    block_maxima,
    generate,
)

pytestmark = [
    pytest.mark.use_module_device,
    pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="topk_large_indices is Blackhole-only"),
]


def _make_bf16_exact_input(num_rows: int, n: int) -> torch.Tensor:
    rows = []
    for row in range(num_rows):
        hi16 = (0x3F80 + row * (n + 1) + np.arange(n, dtype=np.uint32)).astype(np.uint32)
        values = torch.from_numpy((hi16 << 16).view(np.float32).copy())
        rows.append(values.to(torch.bfloat16))
    return torch.stack(rows)


def _make_large_index_input(num_rows: int, n: int, k: int) -> torch.Tensor:
    values = torch.zeros((num_rows, n), dtype=torch.bfloat16)
    hi16 = (0x3F80 + np.arange(k, dtype=np.uint32)).astype(np.uint32)
    high_values = torch.from_numpy((hi16 << 16).view(np.float32).copy()).to(torch.bfloat16)
    values[:, -k:] = high_values
    return values


def _make_spread_large_index_input(n: int, k: int) -> torch.Tensor:
    """Place k unique winners across the row so index decoding is checked in every segment."""
    values = torch.zeros((1, n), dtype=torch.bfloat16)
    stride = n // k
    winner_indices = torch.arange(k, dtype=torch.int64) * stride + stride // 2
    hi16 = (0x3F80 + np.arange(k, dtype=np.uint32)).astype(np.uint32)
    winner_values = torch.from_numpy((hi16 << 16).view(np.float32).copy()).to(torch.bfloat16)
    values[0, winner_indices] = winner_values
    return values


def _to_device(torch_input: torch.Tensor, device) -> ttnn.Tensor:
    return ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def _assert_index_metadata(tt_indices: ttnn.Tensor, expected_shape: list[int]) -> None:
    assert list(tt_indices.shape) == expected_shape
    assert tt_indices.dtype == ttnn.uint32
    assert tt_indices.layout == ttnn.ROW_MAJOR_LAYOUT


def _assert_indices(tt_indices: ttnn.Tensor, expected: torch.Tensor, expected_shape: list[int]) -> None:
    _assert_index_metadata(tt_indices, expected_shape)

    indices = ttnn.to_torch(tt_indices, dtype=torch.uint32)
    assert_equal(indices.to(torch.int64), expected.to(torch.int64))


def _assert_topk_matches_torch(torch_input: torch.Tensor, tt_indices: ttnn.Tensor, k: int) -> None:
    _, ref_indices = torch.topk(torch_input.float(), k, dim=-1, largest=True, sorted=True)
    expected_shape = list(torch_input.shape)
    expected_shape[-1] = k
    _assert_indices(tt_indices, ref_indices, expected_shape)


@pytest.mark.parametrize(
    "k,num_rows,n",
    [
        (512, 1, 512),
        (512, 2, 512),
        (512, 1, 1024),
        (512, 2, 1024),
        (16, 1, 16),
        (256, 2, 513),
        (768, 2, 1537),
        (1024, 1, 1024),
        (1024, 2, 1024),
        (1024, 1, 2048),
        (1024, 2, 2048),
        (1536, 2, 3000),
        (2048, 1, 2048),
        (2048, 2, 2048),
        (2032, 2, 4095),
        (2048, 1, 4096),
        (2048, 2, 4096),
    ],
)
def test_topk_large_indices_row_major_bfloat16_uint32_indices(device, k, num_rows, n):
    torch_input = _make_bf16_exact_input(num_rows, n)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_topk_matches_torch(torch_input, tt_indices, k)


def test_topk_large_indices_random_bfloat16_ties_return_distinct_indices(device):
    torch.manual_seed(0)
    rows = 8
    n = 4096
    k = 2048
    torch_input = torch.randn(1, 1, rows, n, dtype=torch.bfloat16)

    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)
    indices = ttnn.to_torch(tt_indices, dtype=torch.uint32).to(torch.int64)[0, 0]

    assert indices.min() >= 0
    assert indices.max() < n
    for row_indices in indices:
        assert row_indices.unique().numel() == k

    actual_values = torch.gather(torch_input.float()[0, 0], dim=-1, index=indices)
    ref_values, _ = torch.topk(torch_input.float()[0, 0], k, dim=-1, largest=True, sorted=True)
    assert_equal(actual_values.sort(dim=-1).values, ref_values.sort(dim=-1).values)


@pytest.mark.parametrize(
    "k,num_chunks,tail_trim",
    [
        (512, 1, 0),
        (512, 2, 0),
        (512, 31, 0),
        (512, 32, 17),  # chunk id 31 and a partial final chunk
        (512, 33, 0),  # first width that keeps the classic body for small K
        (1024, 1, 0),
        (1024, 31, 0),
        (1024, 32, 0),
        (1024, 33, 0),
        (1024, 64, 0),
        (1024, 65, 0),
        (2048, 1, 0),
        (2048, 25, 0),  # GLM warm-context chunk count
        (2048, 31, 0),
        (2048, 32, 0),
        (2048, 33, 1),
        (2048, 64, 0),
        (2048, 65, 0),
        (2048, 250, 0),  # GLM long-context chunk count
    ],
)
def test_topk_large_indices_fused_segment_boundaries(device, k, num_chunks, tail_trim):
    # The input has num_chunks K-wide chunks; tail_trim shortens the final chunk.
    n = num_chunks * k - tail_trim
    torch_input = _make_large_index_input(num_rows=1, n=n, k=k)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_topk_matches_torch(torch_input, tt_indices, k)


@pytest.mark.parametrize(
    "k,llk_k,num_chunks,tail_trim",
    [
        (512, 512, 32, 7),  # fused end-to-end: winners span all chunk stamps
        (768, 1024, 40, 7),  # snapped K: segmented mode and a multi-chunk partial final segment
        (2048, 2048, 40, 7),  # direct segmented mode with winners in both segments
    ],
)
def test_topk_large_indices_spread_winners_decode_global_indices(device, k, llk_k, num_chunks, tail_trim):
    n = num_chunks * llk_k - tail_trim
    torch_input = _make_spread_large_index_input(n=n, k=k)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_topk_matches_torch(torch_input, tt_indices, k)


def test_topk_large_indices_program_cache_separates_compute_body_modes(device):
    k = 512
    fused_input = _make_large_index_input(num_rows=1, n=32 * k, k=k)
    classic_input = _make_large_index_input(num_rows=1, n=33 * k, k=k)

    device.enable_program_cache()
    device.clear_program_cache()
    try:
        fused = ttnn.experimental.topk_large_indices(_to_device(fused_input, device), k=k)
        entries_after_fused = device.num_program_cache_entries()
        classic = ttnn.experimental.topk_large_indices(_to_device(classic_input, device), k=k)
        entries_after_classic = device.num_program_cache_entries()

        assert entries_after_fused > 0
        assert entries_after_classic == entries_after_fused + 1
        _assert_topk_matches_torch(fused_input, fused, k)
        _assert_topk_matches_torch(classic_input, classic, k)
    finally:
        device.clear_program_cache()


@pytest.mark.parametrize(
    "shape,k",
    [
        ((512,), 512),
        ((2, 3, 512), 512),
        ((2, 2, 513), 256),
    ],
)
def test_topk_large_indices_supported_ranks(device, shape, k):
    n = shape[-1]
    num_rows = int(np.prod(shape[:-1], dtype=np.uint64)) if len(shape) > 1 else 1
    torch_input = _make_bf16_exact_input(num_rows, n).reshape(shape)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_topk_matches_torch(torch_input, tt_indices, k)


def test_topk_large_indices_requires_explicit_k(device):
    torch_input = _make_bf16_exact_input(num_rows=1, n=512)
    with pytest.raises(TypeError):  # allow-pytest.raises: host binding TypeError (missing kwarg), not a device fault
        ttnn.experimental.topk_large_indices(_to_device(torch_input, device))


@pytest.mark.parametrize(
    "k,n",
    [
        (512, 513),
        (512, 1023),
        (16, 17),
        (256, 511),
        (768, 1025),
        (1024, 1025),
        (1024, 2047),
        (1536, 2049),
        (2048, 2049),
        (2032, 4095),
        (2048, 4095),
    ],
)
def test_topk_large_indices_row_major_non_multiple_n(device, k, n):
    num_rows = 2
    torch_input = _make_bf16_exact_input(num_rows, n)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_topk_matches_torch(torch_input, tt_indices, k)


@pytest.mark.parametrize("k", [16, 512, 768, 1024, 1536, 2032, 2048])
def test_topk_large_indices_row_major_parallelizes_640_rows(device, k):
    num_rows = 640
    n = k
    torch_input = _make_large_index_input(num_rows=num_rows, n=n, k=k)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_topk_matches_torch(torch_input, tt_indices, k)


def test_topk_large_indices_row_major_640_rows_51200_k1536(device):
    num_rows = 640
    n = 51200
    k = 1536
    torch_input = _make_large_index_input(num_rows=num_rows, n=n, k=k)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_topk_matches_torch(torch_input, tt_indices, k)


TOPK_LARGE_INDICES_PERF_MARGIN = 0.01

# Real-time-profiler baselines measured on a Blackhole dev board. The symmetric band catches both
# regressions and unexpected speedups that should trigger baseline review.
TOPK_LARGE_INDICES_PRODUCTION_PERF_CONFIGS = [
    # (case_id, num_rows, allocated_length, valid_length, k, metadata_length, expected_duration_ns)
    ("glm_indexer", 160, 524288, None, 2048, False, 2_277_000),
    ("prefill", 640, 51200, None, 1536, False, 886_000),
    # bounded_cache rows are split across a core pair; joining the two halves fused (#63408) takes ~1.1 us
    # off both bounded_cache cases (p150b, median of 15: 111.5 -> 110.4 us and 112.9 -> 111.7 us).
    # The topk_xl SFPU cleanup brought them to ~109.0 us and ~110.1 us.
    ("bounded_cache", 2, 102400, 56320, 1536, False, 110_000),
    # Same shape and work as bounded_cache, with the length arriving in a tensor. The split point is then
    # derived on device; deriving it from the physical width instead halves 50 chunks at 25 while the device
    # has 28, leaving the halves at 25 and 3 and the duration far outside this band.
    ("bounded_cache_metadata", 2, 102400, 56320, 1536, True, 111_100),
]


@pytest.mark.parametrize(
    "case_id,num_rows,n,valid_length,k,metadata_length,expected_duration_ns",
    TOPK_LARGE_INDICES_PRODUCTION_PERF_CONFIGS,
    ids=[config[0] for config in TOPK_LARGE_INDICES_PRODUCTION_PERF_CONFIGS],
)
@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_topk_large_indices_production_perf_check(
    device,
    case_id,
    num_rows,
    n,
    valid_length,
    k,
    metadata_length,
    expected_duration_ns,
):
    """Check production-shape duration on the marker-selected host-IOMMU perf runner."""
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.fail("Real-time profiler must be active for topk_large_indices perf checks (needs IOMMU)")

    torch_input = _make_large_index_input(num_rows=num_rows, n=n, k=k)
    tt_input = _to_device(torch_input, device)
    metadata = _make_valid_length_metadata(device, valid_length if valid_length is not None else n)

    def run_topk_large_indices():
        if metadata_length:
            return ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=metadata)
        return ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length=valid_length)

    measured_out, perf_record = profile_realtime_program(device, run_topk_large_indices)
    duration_ns = perf_record["duration_ns"]
    lower = expected_duration_ns * (1 - TOPK_LARGE_INDICES_PERF_MARGIN)
    upper = expected_duration_ns * (1 + TOPK_LARGE_INDICES_PERF_MARGIN)

    logger.info(
        f"topk_large_indices perf check {case_id}: duration={duration_ns / 1e6:.3f} ms "
        f"(expected {expected_duration_ns / 1e6:.3f} ms, band [{lower / 1e6:.3f}, {upper / 1e6:.3f}]), "
        f"shape=({num_rows}, {n}), valid_length={valid_length}, metadata={metadata_length}, k={k}, "
        f"profiler_runtime_id={perf_record['runtime_id']}"
    )

    del measured_out

    assert lower <= duration_ns <= upper, (
        f"{case_id} duration {duration_ns / 1e6:.3f} ms outside band "
        f"[{lower / 1e6:.3f}, {upper / 1e6:.3f}] ms "
        f"(expected {expected_duration_ns / 1e6:.3f} ms, "
        f"margin +/- {TOPK_LARGE_INDICES_PERF_MARGIN * 100:.1f}%)"
    )


@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_topk_large_indices_metadata_trace_production_perf(device):
    """Compare traced scalar and metadata bounds for the production decode shape."""
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.fail("Real-time profiler must be active for topk_large_indices perf checks (needs IOMMU)")

    num_rows = 160
    n = 512 * 1024
    k = 2048
    torch_input = _make_large_index_input(num_rows=num_rows, n=n, k=k)
    tt_input = _to_device(torch_input, device)
    metadata = _make_valid_length_metadata(device, n)

    ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length=n)
    ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=metadata)
    ttnn.synchronize_device(device)

    def capture_and_measure(run_op):
        trace_id = None
        trace_capture_ended = False
        try:
            trace_id = ttnn.begin_trace_capture(device, cq_id=0)
            output = run_op()
            ttnn.end_trace_capture(device, trace_id, cq_id=0)
            trace_capture_ended = True
            ttnn.synchronize_device(device)
            _, record = profile_realtime_program(
                device, lambda: ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
            )
            _assert_index_metadata(output, [num_rows, k])
            return record
        finally:
            if trace_id is not None:
                try:
                    if not trace_capture_ended:
                        ttnn.end_trace_capture(device, trace_id, cq_id=0)
                finally:
                    ttnn.release_trace(device, trace_id)

    scalar_record = capture_and_measure(lambda: ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length=n))
    metadata_record = capture_and_measure(
        lambda: ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=metadata)
    )
    scalar_duration_ns = scalar_record["duration_ns"]
    metadata_duration_ns = metadata_record["duration_ns"]
    ratio = metadata_duration_ns / scalar_duration_ns
    logger.info(
        f"topk_large_indices trace perf: scalar={scalar_duration_ns / 1e6:.3f} ms, "
        f"metadata={metadata_duration_ns / 1e6:.3f} ms, ratio={ratio:.4f}, "
        f"shape=({num_rows}, {n}), valid_length={n}, k={k}"
    )
    assert abs(ratio - 1.0) <= TOPK_LARGE_INDICES_PERF_MARGIN, (
        f"metadata trace duration differs from scalar by {abs(ratio - 1.0) * 100:.2f}% "
        f"(allowed {TOPK_LARGE_INDICES_PERF_MARGIN * 100:.1f}%)"
    )


def test_topk_large_indices_program_cache_shares_programs_by_row_split_class(device):
    # Row counts whose leftover rows can split across core pairs share one program, the others share a second one.
    k = 1536
    num_cores = device.compute_with_storage_grid_size().x * device.compute_with_storage_grid_size().y
    cases = [(2, 3000), (5, 4097), (2, 51200), (num_cores, 3000), (2 * num_cores, 51200), (num_cores, 4097)]
    tt_inputs = []
    for num_rows, n in cases:
        torch_input = _make_large_index_input(num_rows=num_rows, n=n, k=k)
        tt_inputs.append(_to_device(torch_input, device))

    device.enable_program_cache()
    device.clear_program_cache()
    try:
        cache_entries = []
        for tt_input, (num_rows, _) in zip(tt_inputs, cases):
            tt_indices = ttnn.experimental.topk_large_indices(tt_input, k=k)
            cache_entries.append(device.num_program_cache_entries())
            _assert_index_metadata(tt_indices, [num_rows, k])

        assert cache_entries[0] > 0
        assert cache_entries[:3] == [cache_entries[0]] * 3
        assert cache_entries[3:] == [cache_entries[0] + 1] * 3
    finally:
        device.clear_program_cache()


@pytest.mark.parametrize(
    "k,num_chunks",
    [
        (512, 129),
        (512, 256),
        (512, 257),
        (1024, 65),
        (1024, 128),
        (1024, 129),
        (2048, 33),
        (2048, 64),
        (2048, 129),
    ],
)
def test_topk_large_indices_row_major_uint32_indices_above_uint16(device, k, num_chunks):
    n = num_chunks * k
    torch_input = _make_large_index_input(num_rows=1, n=n, k=k)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _, ref_indices = torch.topk(torch_input.float(), k, dim=-1, largest=True, sorted=True)

    assert int(ref_indices.min()) >= 65536
    _assert_indices(tt_indices, ref_indices, [1, k])


@pytest.mark.parametrize("k", [16, 512, 768, 1024, 1536, 2032, 2048])
def test_topk_large_indices_row_major_non_multiple_n_uint32_indices_above_uint16(device, k):
    n = 65536 + k + 1
    torch_input = _make_large_index_input(num_rows=1, n=n, k=k)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _, ref_indices = torch.topk(torch_input.float(), k, dim=-1, largest=True, sorted=True)

    assert int(ref_indices.min()) >= 65536
    _assert_indices(tt_indices, ref_indices, [1, k])


@pytest.mark.parametrize("k", [16, 512, 768, 1024, 1536, 2048])
def test_topk_large_indices_row_major_negative_infinity_indices_are_sentinel(device, k):
    sentinel = 0xFFFFFFFF
    n = k
    torch_input = torch.full((2, n), -float("inf"), dtype=torch.bfloat16)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_indices(tt_indices, torch.full((2, k), sentinel, dtype=torch.int64), [2, k])


@pytest.mark.parametrize("k", [512, 1024, 2048])
def test_topk_large_indices_row_major_non_multiple_n_negative_infinity_indices_are_sentinel(device, k):
    sentinel = 0xFFFFFFFF
    n = k + 1
    torch_input = torch.full((2, n), -float("inf"), dtype=torch.bfloat16)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_indices(tt_indices, torch.full((2, k), sentinel, dtype=torch.int64), [2, k])


@pytest.mark.parametrize("k", [16, 512, 768, 1024, 1536, 2048])
def test_topk_large_indices_row_major_mixed_negative_infinity_indices_are_sentinel(device, k):
    sentinel = 0xFFFFFFFF
    n = k + 17
    finite_count = 16
    torch_input = torch.full((2, n), -float("inf"), dtype=torch.bfloat16)
    finite_values = torch.arange(finite_count, dtype=torch.float32).to(torch.bfloat16)
    torch_input[:, :finite_count] = finite_values
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    expected_prefix = torch.arange(finite_count - 1, -1, -1, dtype=torch.int64)
    expected_suffix = torch.full((k - finite_count,), sentinel, dtype=torch.int64)
    expected_row = torch.cat([expected_prefix, expected_suffix])
    expected = expected_row.unsqueeze(0).repeat(2, 1)

    _assert_indices(tt_indices, expected, [2, k])


# ---------------------------------------------------------------------------
# valid_length: bound the search to the first N columns of each (wider) row.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "k,n,valid_length",
    [
        (512, 1024, 512),
        (256, 2048, 512),
        (16, 4096, 64),
        (512, 4096, 1024),
        (1024, 4096, 2048),
        (2048, 4096, 2048),
        (256, 2048, 600),  # valid_length not a multiple of the LLK window
        (512, 4096, 513),  # odd valid_length (partial tail chunk)
    ],
)
def test_topk_large_indices_valid_length_ignores_stale_tail(device, k, n, valid_length):
    # _make_bf16_exact_input rows are strictly increasing, so the LARGEST values of the full row live in the
    # tail [valid_length:n]. A correct valid_length must return only indices < valid_length (matching a top-k
    # over the prefix); if the tail leaked, indices >= valid_length would appear. This is the core guarantee.
    num_rows = 2
    torch_input = _make_bf16_exact_input(num_rows, n)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=valid_length)

    _, ref_indices = torch.topk(torch_input[:, :valid_length].float(), k, dim=-1, largest=True, sorted=True)
    assert int(ref_indices.max()) < valid_length
    _assert_indices(tt_indices, ref_indices, [num_rows, k])


@pytest.mark.parametrize(
    "k,num_rows,n,valid_length",
    [
        (512, 2, 1024, 512),
        (1536, 2, 3000, 2000),
        (2048, 2, 4096, 2049),
        (16, 1, 8192, 100),
        (1536, 2, 102400, 56320),  # the production case: 100K allocated, 50K+5K written
    ],
)
def test_topk_large_indices_valid_length_matches_sliced_input(device, k, num_rows, n, valid_length):
    # valid_length=L must be numerically identical to physically slicing the row to [0, L) and running the
    # full-width op. Both compute top-k over the exact same prefix, so the indices are bit-identical.
    torch.manual_seed(0)
    torch_input = torch.randn(num_rows, n, dtype=torch.bfloat16)

    bounded = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=valid_length)
    sliced = ttnn.experimental.topk_large_indices(_to_device(torch_input[:, :valid_length].contiguous(), device), k=k)

    bounded_t = ttnn.to_torch(bounded, dtype=torch.uint32).to(torch.int64)
    sliced_t = ttnn.to_torch(sliced, dtype=torch.uint32).to(torch.int64)
    _assert_index_metadata(bounded, [num_rows, k])
    assert_equal(bounded_t, sliced_t)


def test_topk_large_indices_valid_length_full_width_is_noop(device):
    # valid_length == n must behave exactly like omitting valid_length.
    num_rows, n, k = 2, 4096, 1024
    torch_input = _make_bf16_exact_input(num_rows, n)
    with_arg = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=n)
    without = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)
    assert_equal(
        ttnn.to_torch(with_arg, dtype=torch.uint32).to(torch.int64),
        ttnn.to_torch(without, dtype=torch.uint32).to(torch.int64),
    )


@pytest.mark.parametrize("k", [16, 512, 1024])
def test_topk_large_indices_valid_length_all_neginf_prefix_is_sentinel(device, k):
    # Prefix [0, k) is all -inf while the ignored tail holds large FINITE values. A correct bound returns
    # k sentinels (the tail must never be selected even though it is finite and larger).
    sentinel = 0xFFFFFFFF
    n = k + 64
    torch_input = torch.full((2, n), -float("inf"), dtype=torch.bfloat16)
    torch_input[:, k:] = 5.0  # large finite values living in the ignored tail
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=k)
    _assert_indices(tt_indices, torch.full((2, k), sentinel, dtype=torch.int64), [2, k])


@pytest.mark.parametrize("k", [16, 512, 1024])
def test_topk_large_indices_valid_length_mixed_prefix_ignores_finite_tail(device, k):
    # 16 finite values at the start of the valid prefix, the rest of the prefix -inf, and a large finite tail.
    # Expect the 16 real indices then sentinels -- never the tail.
    sentinel = 0xFFFFFFFF
    n = k + 64
    valid_length = k
    finite_count = 16
    torch_input = torch.full((2, n), -float("inf"), dtype=torch.bfloat16)
    torch_input[:, :finite_count] = torch.arange(finite_count, dtype=torch.float32).to(torch.bfloat16)
    torch_input[:, valid_length:] = 100.0  # large finite tail that must be ignored
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=valid_length)

    expected_prefix = torch.arange(finite_count - 1, -1, -1, dtype=torch.int64)
    expected_suffix = torch.full((k - finite_count,), sentinel, dtype=torch.int64)
    expected = torch.cat([expected_prefix, expected_suffix]).unsqueeze(0).repeat(2, 1)
    _assert_indices(tt_indices, expected, [2, k])


def test_topk_large_indices_valid_length_program_cache_reuse_while_growing(device):
    # A serving loop grows valid_length each step; because valid_length is a runtime arg (hash-excluded),
    # every step must reuse a single cached program. Exercise the exact fused-segment boundary and the
    # first partial chunk of the next segment while high-valued stale data remains at the physical row's end.
    k = 2048
    n = 65 * k
    torch_input = _make_large_index_input(num_rows=2, n=n, k=k)
    tt_input = _to_device(torch_input, device)

    device.enable_program_cache()
    device.clear_program_cache()
    try:
        entries = []
        for valid_length in (31 * k, 32 * k, 32 * k + 17, 33 * k, n, n, 32 * k, 31 * k):
            tt_indices = ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length=valid_length)
            entries.append(device.num_program_cache_entries())

            indices = ttnn.to_torch(tt_indices, dtype=torch.uint32).to(torch.int64)
            assert indices.min() >= 0
            assert indices.max() < valid_length
            for row_indices in indices:
                assert row_indices.unique().numel() == k

        assert entries[0] > 0
        assert max(entries) == min(entries)  # no recompile as valid_length grew
    finally:
        device.clear_program_cache()


@pytest.mark.parametrize("k", [512, 1024, 2048])
def test_topk_large_indices_cached_runtime_shape_changes(device, k):
    # Same rows with a new stride; shrinking/repeated prefixes; then changed row counts.
    cases = [(2, 3072, 2048), (2, 4096, 3072), (2, 4096, 2048), (2, 4096, 2048), (3, 3072, 2048), (2, 3072, None)]
    inputs = []
    for step, (rows, width, valid_length) in enumerate(cases):
        values = _make_bf16_exact_input(rows, width)
        # Fresh buffers and different winners expose stale address or schedule updates.
        values = torch.roll(values, shifts=137 * step, dims=-1)
        inputs.append((values, _to_device(values, device), valid_length))

    device.enable_program_cache()
    device.clear_program_cache()
    try:
        entries = []
        for values, tt_input, valid_length in inputs:
            tt_indices = ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length=valid_length)
            entries.append(device.num_program_cache_entries())
            _assert_topk_matches_torch(values[:, :valid_length], tt_indices, k)
        assert entries[0] > 0
        assert max(entries) == min(entries)
    finally:
        device.disable_and_clear_program_cache()


@pytest.mark.parametrize("k", [512, 1024, 2048])
def test_topk_large_indices_short_valid_length_emits_sentinels(device, k):
    # Sparse MLA keeps a fixed maximum top-k shape while its cache is shorter than k.  The valid
    # prefix supplies the real indices and the remaining output slots must be the sparse-SDPA sentinel.
    valid_length = 496
    # Keep one full output-width of finite stale data beyond the requested top-k, so every k exercises
    # that the runtime prefix bound—not just the sentinel padding—excludes the physical tail.
    n = 2 * k
    torch_input = _make_bf16_exact_input(num_rows=1, n=n)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=valid_length)
    _, valid_indices = torch.topk(
        torch_input[:, :valid_length].float(), valid_length, dim=-1, largest=True, sorted=True
    )
    expected = torch.cat(
        [
            valid_indices,
            torch.full((1, k - valid_length), 0xFFFFFFFF, dtype=torch.int64),
        ],
        dim=-1,
    )
    _assert_indices(tt_indices, expected, [1, k])


@pytest.mark.parametrize(
    "k,n,valid_length",
    [
        (512, 1024, 0),  # valid_length must be positive
        (512, 1024, 2048),  # valid_length > n
    ],
)
def test_topk_large_indices_valid_length_out_of_range_raises(device, expect_error, k, n, valid_length):
    torch_input = _make_bf16_exact_input(num_rows=1, n=n)
    with expect_error(RuntimeError, "valid_length"):
        ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=valid_length)


def _make_valid_length_metadata(device, value: int, *, on_device: bool = True):
    tensor = torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1)
    kwargs = dict(dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    if on_device:
        kwargs.update(device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.from_torch(tensor, **kwargs)


@pytest.mark.parametrize(
    "k,n,valid_length",
    [(1024, 4096, 1024), (256, 2048, 600), (512, 4096, 513)],
    ids=["k1024_n4096_v1024", "k256_n2048_v600", "k512_n4096_v513"],
)
@pytest.mark.parametrize("offset", [0, 128], ids=["off0", "off128"])
def test_topk_large_indices_metadata_matches_scalar(device, k, n, valid_length, offset):
    num_rows = 2
    torch_input = _make_bf16_exact_input(num_rows, n)

    scalar = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=valid_length)
    metadata = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device),
        k=k,
        valid_length_tensor=_make_valid_length_metadata(device, valid_length - offset),
        valid_length_offset=offset,
    )
    assert_equal(
        ttnn.to_torch(metadata, dtype=torch.uint32).to(torch.int64),
        ttnn.to_torch(scalar, dtype=torch.uint32).to(torch.int64),
    )

    _, expected = torch.topk(torch_input[:, :valid_length].float(), k, dim=-1, largest=True, sorted=True)
    _assert_indices(metadata, expected, [num_rows, k])


@skip_with_watcher("The reader asserts on malformed metadata under the watcher, which is the point of this case.")
def test_topk_large_indices_metadata_zero_length_does_not_hang(device):
    """A metadata tensor holding 0 with the default offset=0 must not hang the device.

    search_len = valid_length + offset is zero only when both are, and calculate_topk_bounds(0, K) yields
    num_chunks = 0 with a wrapped tail_elements ((0 - 1) * K underflows). The reader would then push zero
    chunks while the Classic / FusedEndToEnd compute bodies unconditionally cb_wait_front on the first one.
    Nothing on the host rejects it: the scalar path has TT_FATAL(valid_length > 0), the tensor path cannot
    see the value, and the reader's structural check is a watcher-gated ASSERT that compiles out.

    The reader therefore clamps search_len to input_width when the metadata is malformed, so this degrades
    to a full-row search instead of hanging. Asserting completion is the point -- a regression here shows up
    as a timeout, not a wrong answer, which is why no existing case covers it (they all use
    valid_length - offset >= 385).
    """
    k, n, num_rows = 256, 2048, 2
    torch_input = _make_bf16_exact_input(num_rows, n)

    out = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device),
        k=k,
        valid_length_tensor=_make_valid_length_metadata(device, 0),
    )
    ttnn.synchronize_device(device)

    # Clamped to the full row, so the result must match a scalar full-width search rather than be garbage.
    scalar = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=n)
    ttnn.synchronize_device(device)
    assert_equal(
        ttnn.to_torch(out, dtype=torch.uint32).to(torch.int64),
        ttnn.to_torch(scalar, dtype=torch.uint32).to(torch.int64),
    )


def test_topk_large_indices_metadata_rejects_scalar_alongside_tensor(device, expect_error):
    torch_input = _make_bf16_exact_input(2, 2048)
    with expect_error(RuntimeError, "mutually exclusive"):
        ttnn.experimental.topk_large_indices(
            _to_device(torch_input, device),
            k=256,
            valid_length=600,
            valid_length_tensor=_make_valid_length_metadata(device, 600),
        )


def test_topk_large_indices_rejects_offset_without_metadata(device, expect_error):
    torch_input = _make_bf16_exact_input(1, 2048)
    with expect_error(RuntimeError, "valid_length_offset requires valid_length_tensor"):
        ttnn.experimental.topk_large_indices(
            _to_device(torch_input, device),
            k=256,
            valid_length=1024,
            valid_length_offset=128,
        )


def test_topk_large_indices_metadata_trace_replay(device):
    # Earlier cache-reuse tests disable caching on this module-scoped device.
    device.enable_program_cache()
    num_rows, n, k = 2, 4096, 1024
    bounds = [1024, 2048, 1536, 4096]
    torch_input = _make_bf16_exact_input(num_rows, n)

    refs = {}
    for valid_length in bounds:
        output = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=valid_length)
        refs[valid_length] = ttnn.to_torch(output, dtype=torch.uint32).to(torch.int64)

    tt_input = _to_device(torch_input, device)
    metadata = _make_valid_length_metadata(device, bounds[0])
    host_metadata = {
        valid_length: _make_valid_length_metadata(device, valid_length, on_device=False) for valid_length in bounds
    }

    ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=metadata)
    ttnn.synchronize_device(device)

    trace_id = None
    trace_capture_ended = False
    try:
        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        traced_output = ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=metadata)
        ttnn.end_trace_capture(device, trace_id, cq_id=0)
        trace_capture_ended = True
        ttnn.synchronize_device(device)

        order = bounds + bounds[::-1] + [bounds[-1], bounds[0]]
        for replay, valid_length in enumerate(order):
            ttnn.copy_host_to_device_tensor(host_metadata[valid_length], metadata)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            actual = ttnn.to_torch(traced_output, dtype=torch.uint32).to(torch.int64)
            if not torch.equal(actual, refs[valid_length]):
                matches = [bound for bound in bounds if torch.equal(actual, refs[bound])]
                raise AssertionError(
                    f"replay {replay} (valid_length={valid_length}) does not match its eager reference; "
                    f"it matches bound(s) {matches or 'none'} instead -- "
                    f"{'stale metadata read' if matches else 'unrelated divergence'}"
                )
    finally:
        if trace_id is not None:
            try:
                if not trace_capture_ended:
                    ttnn.end_trace_capture(device, trace_id, cq_id=0)
            finally:
                ttnn.release_trace(device, trace_id)


def test_topk_large_indices_metadata_rejects_l1(device, expect_error):
    torch_input = _make_bf16_exact_input(1, 2048)
    tt_input = _to_device(torch_input, device)
    metadata = ttnn.to_memory_config(_make_valid_length_metadata(device, 1024), ttnn.L1_MEMORY_CONFIG)

    with expect_error(RuntimeError, "must be in DRAM"):
        ttnn.experimental.topk_large_indices(tt_input, k=512, valid_length_tensor=metadata)


def _rect_core_grid(start_x, end_x, end_y):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(start_x, 0), ttnn.CoreCoord(end_x, end_y))])


def _run_topk_on_manager(device, tt_input, torch_input, core_grid, k=512):
    manager = device.create_sub_device_manager([ttnn.SubDevice([core_grid])], 0)
    device.load_sub_device_manager(manager)
    try:
        result = ttnn.experimental.topk_large_indices(
            tt_input,
            k=k,
            subdevice_id=ttnn.SubDeviceId(0),
            sub_core_grids=core_grid,
        )
        ttnn.synchronize_device(device, sub_device_ids=[ttnn.SubDeviceId(0)])
        _assert_topk_matches_torch(torch_input, result, k)
    finally:
        ttnn.synchronize_device(device)
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


def test_topk_large_indices_explicit_full_grid_backward_compatibility(device):
    grid = device.compute_with_storage_grid_size()
    full_grid = _rect_core_grid(0, grid.x - 1, grid.y - 1)
    torch_input = _make_large_index_input(num_rows=127, n=1024, k=512)
    tt_input = _to_device(torch_input, device)

    device.enable_program_cache()
    device.clear_program_cache()
    try:
        implicit = ttnn.experimental.topk_large_indices(tt_input, k=512)
        ttnn.synchronize_device(device)
        entries_after_implicit = device.num_program_cache_entries()
        explicit = ttnn.experimental.topk_large_indices(
            tt_input,
            k=512,
            subdevice_id=ttnn.SubDeviceId(0),
            sub_core_grids=full_grid,
        )
        explicit_grid_only = ttnn.experimental.topk_large_indices(tt_input, k=512, sub_core_grids=full_grid)
        ttnn.synchronize_device(device)

        assert entries_after_implicit > 0
        assert device.num_program_cache_entries() == entries_after_implicit
        _assert_topk_matches_torch(torch_input, implicit, 512)
        _assert_topk_matches_torch(torch_input, explicit, 512)
        _assert_topk_matches_torch(torch_input, explicit_grid_only, 512)
    finally:
        device.disable_and_clear_program_cache()


def test_topk_large_indices_restricted_rectangular_and_discontiguous_grids(device):
    grid = device.compute_with_storage_grid_size()
    if grid.x < 11 or grid.y < 10:
        pytest.skip(f"production top-k core profiles require at least an 11x10 worker grid, got {grid}")

    origin_80 = _rect_core_grid(0, 7, 9)
    non_origin_80 = _rect_core_grid(grid.x - 8, grid.x - 1, 9)
    discontiguous_80 = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 9)),
            ttnn.CoreRange(ttnn.CoreCoord(grid.x - 4, 0), ttnn.CoreCoord(grid.x - 1, 9)),
        ]
    )
    assert origin_80.num_cores() == non_origin_80.num_cores() == discontiguous_80.num_cores() == 80

    # 163 rows force unequal row groups and exercise start-row accumulation across both
    # ranges in row-wise corerange_to_cores traversal order.
    base_row = _make_large_index_input(num_rows=1, n=1024, k=512)[0]
    torch_input = torch.stack([torch.roll(base_row, shifts=row) for row in range(163)])
    tt_input = _to_device(torch_input, device)
    for core_grid in (origin_80, non_origin_80, discontiguous_80):
        _run_topk_on_manager(device, tt_input, torch_input, core_grid)


def test_topk_large_indices_rejects_invalid_subdevice_core_selection(device, expect_error):
    grid = device.compute_with_storage_grid_size()
    if grid.x < 9:
        pytest.skip(f"subdevice split test requires at least nine worker columns, got {grid}")

    topk_grid = _rect_core_grid(0, 7, grid.y - 1)
    gather_grid = _rect_core_grid(8, grid.x - 1, grid.y - 1)
    manager = device.create_sub_device_manager(
        [ttnn.SubDevice([topk_grid]), ttnn.SubDevice([gather_grid])],
        0,
    )
    device.load_sub_device_manager(manager)
    torch_input = _make_large_index_input(num_rows=32, n=512, k=512)
    tt_input = _to_device(torch_input, device)
    try:
        escaped_grid = _rect_core_grid(7, 8, grid.y - 1)
        with expect_error(RuntimeError, "must be fully contained"):
            ttnn.experimental.topk_large_indices(
                tt_input,
                k=512,
                subdevice_id=ttnn.SubDeviceId(0),
                sub_core_grids=escaped_grid,
            )
        with expect_error(RuntimeError, "is not part of active subdevice manager"):
            ttnn.experimental.topk_large_indices(
                tt_input,
                k=512,
                subdevice_id=ttnn.SubDeviceId(2),
            )
        with expect_error(RuntimeError, "requires at least one TENSIX worker core"):
            ttnn.experimental.topk_large_indices(
                tt_input,
                k=512,
                subdevice_id=ttnn.SubDeviceId(0),
                sub_core_grids=ttnn.CoreRangeSet([]),
            )
    finally:
        ttnn.synchronize_device(device)
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)

    outside_device_grid = _rect_core_grid(grid.x, grid.x, 0)
    with expect_error(RuntimeError, "must be fully contained"):
        ttnn.experimental.topk_large_indices(tt_input, k=512, sub_core_grids=outside_device_grid)


def test_topk_large_indices_program_cache_separates_resolved_core_grids(device):
    grid = device.compute_with_storage_grid_size()
    if grid.x < 11 or grid.y < 10:
        pytest.skip(f"production cache profiles require at least an 11x10 worker grid, got {grid}")

    grid_80 = _rect_core_grid(0, 7, 9)
    grid_30 = _rect_core_grid(grid.x - 3, grid.x - 1, 9)
    manager_80 = device.create_sub_device_manager([ttnn.SubDevice([grid_80])], 0)
    manager_30 = device.create_sub_device_manager([ttnn.SubDevice([grid_30])], 0)
    torch_input = _make_large_index_input(num_rows=64, n=1024, k=512)
    tt_input = _to_device(torch_input, device)

    device.enable_program_cache()
    device.clear_program_cache()
    try:
        default_output = ttnn.experimental.topk_large_indices(tt_input, k=512)
        ttnn.synchronize_device(device)
        entries_after_default = device.num_program_cache_entries()

        device.load_sub_device_manager(manager_80)
        output_80 = ttnn.experimental.topk_large_indices(tt_input, k=512, subdevice_id=ttnn.SubDeviceId(0))
        ttnn.synchronize_device(device)
        entries_after_80 = device.num_program_cache_entries()
        assert entries_after_80 > entries_after_default

        device.load_sub_device_manager(manager_30)
        output_30 = ttnn.experimental.topk_large_indices(tt_input, k=512, subdevice_id=ttnn.SubDeviceId(0))
        ttnn.synchronize_device(device)
        assert device.num_program_cache_entries() > entries_after_80
        _assert_topk_matches_torch(torch_input, default_output, 512)
        _assert_topk_matches_torch(torch_input, output_80, 512)
        _assert_topk_matches_torch(torch_input, output_30, 512)
    finally:
        ttnn.synchronize_device(device)
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager_80)
        device.remove_sub_device_manager(manager_30)
        device.disable_and_clear_program_cache()


@pytest.mark.parametrize("dram_read_noc", [None, ttnn.NOC.NOC_0, ttnn.NOC.NOC_1], ids=["default", "noc0", "noc1"])
@pytest.mark.parametrize(
    "k, num_rows, n",
    [
        (512, 32, 1024),
        (2048, 4, 16384),
        # More rows than one whole round of cores: the leftover rows are split across core pairs, so the
        # writer's survivor hand-off runs on whichever NoC the reader leaves free.
        (2048, 160, 8192),
    ],
    ids=["short_rows", "multi_chunk_k2048", "row_split"],
)
def test_topk_large_indices_dram_read_noc_matches_torch(device, dram_read_noc, k, num_rows, n):
    base_row = _make_large_index_input(num_rows=1, n=n, k=k)[0]
    torch_input = torch.stack([torch.roll(base_row, shifts=row * 7) for row in range(num_rows)])
    tt_output = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, dram_read_noc=dram_read_noc)
    _assert_topk_matches_torch(torch_input, tt_output, k)


def test_topk_large_indices_program_cache_separates_dram_read_noc(device):
    torch_input = _make_large_index_input(num_rows=64, n=1024, k=512)
    tt_input = _to_device(torch_input, device)

    device.enable_program_cache()
    device.clear_program_cache()
    try:
        default_output = ttnn.experimental.topk_large_indices(tt_input, k=512)
        ttnn.synchronize_device(device)
        entries_after_default = device.num_program_cache_entries()

        # NOC_0 is Blackhole's preferred DRAM-read NoC, so naming it explicitly resolves to the default program.
        noc0_output = ttnn.experimental.topk_large_indices(tt_input, k=512, dram_read_noc=ttnn.NOC.NOC_0)
        ttnn.synchronize_device(device)
        assert device.num_program_cache_entries() == entries_after_default

        noc1_output = ttnn.experimental.topk_large_indices(tt_input, k=512, dram_read_noc=ttnn.NOC.NOC_1)
        ttnn.synchronize_device(device)
        assert device.num_program_cache_entries() > entries_after_default

        for output in (default_output, noc0_output, noc1_output):
            _assert_topk_matches_torch(torch_input, output, 512)
    finally:
        device.disable_and_clear_program_cache()


def test_topk_large_indices_restricted_grid_cache_hit_rebinds_shape_and_valid_length(device):
    grid = device.compute_with_storage_grid_size()
    if grid.x < 8 or grid.y < 10:
        pytest.skip(f"80-core top-k profile requires at least an 8x10 worker grid, got {grid}")

    grid_80 = _rect_core_grid(0, 7, 9)
    manager = device.create_sub_device_manager([ttnn.SubDevice([grid_80])], 0)
    cases = []
    # Row counts below 80 and at or above 80 select different programs, so the cache-hit path must cover both.
    for num_rows, n, valid_length in ((2, 1024, 512), (5, 8192, 4096), (163, 4096, 2048), (90, 2048, 1024)):
        torch_input = torch.zeros((num_rows, n), dtype=torch.bfloat16)
        torch_input[:, :valid_length] = _make_large_index_input(
            num_rows=num_rows,
            n=valid_length,
            k=512,
        )
        torch_input[:, valid_length:] = 100.0
        cases.append((torch_input, _to_device(torch_input, device), valid_length))

    device.enable_program_cache()
    device.clear_program_cache()
    device.load_sub_device_manager(manager)
    try:
        cache_entries = []
        for torch_input, tt_input, valid_length in cases:
            output = ttnn.experimental.topk_large_indices(
                tt_input,
                k=512,
                valid_length=valid_length,
                subdevice_id=ttnn.SubDeviceId(0),
                sub_core_grids=grid_80,
            )
            ttnn.synchronize_device(device, sub_device_ids=[ttnn.SubDeviceId(0)])
            cache_entries.append(device.num_program_cache_entries())
            _, expected = torch.topk(
                torch_input[:, :valid_length].float(),
                512,
                dim=-1,
                largest=True,
                sorted=True,
            )
            _assert_indices(output, expected, [torch_input.shape[0], 512])

        assert cache_entries[0] > 0
        assert cache_entries == [cache_entries[0]] * 2 + [cache_entries[0] + 1] * 2
    finally:
        ttnn.synchronize_device(device)
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)
        device.disable_and_clear_program_cache()


def _ceil32(x: int) -> int:
    return ((x + 31) // 32) * 32


@pytest.mark.parametrize(
    # k travels with the case: it must fit inside ceil32(valid_end), which the small ends do not leave
    # room for at a single shared k.
    "n,valid_end,k",
    [
        (2048, 1024, 256),  # already 32-aligned: ceil32 is a no-op
        (2048, 1000, 256),  # NOT 32-aligned -> rounds up to 1024
        (2048, 1025, 256),  # one past an alignment boundary -> rounds to the NEXT one, 1056
        (2048, 1023, 256),  # one short of it -> still 1024
        (4096, 100, 64),  # small and non-aligned -> 128
        (2048, 2048, 256),  # equals the row: the cap must not bite
    ],
    ids=["aligned1024", "unaligned1000", "unaligned1025", "unaligned1023", "small100", "full2048"],
)
def test_topk_large_indices_valid_end_matches_scalar_bound(device, n, valid_end, k):
    """valid_end must reproduce the SCALAR bound exactly: min(valid_length, ceil32(valid_end)).

    Parity is the whole point -- the score op and this op derive their extents from the same metadata
    word, and if the two disagree a looser score with a tighter top-k drops real keys while the reverse
    ranks a stale tail.
    """
    num_rows = 2
    torch_input = _make_bf16_exact_input(num_rows, n)
    expected_bound = min(n, _ceil32(valid_end))

    scalar = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=expected_bound)
    bounded = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device),
        k=k,
        valid_length_tensor=_make_valid_length_metadata(device, n),
        valid_end_tensor=_make_valid_length_metadata(device, valid_end),
    )
    assert_equal(
        ttnn.to_torch(bounded, dtype=torch.uint32).to(torch.int64),
        ttnn.to_torch(scalar, dtype=torch.uint32).to(torch.int64),
    )
    _, expected = torch.topk(torch_input[:, :expected_bound].float(), k, dim=-1, largest=True, sorted=True)
    _assert_indices(bounded, expected, [num_rows, k])


@pytest.mark.parametrize("valid_end", [1000, 1024], ids=["unaligned1000", "aligned1024"])
def test_topk_large_indices_valid_end_excludes_stale_tail(device, valid_end):
    """Entries past ceil32(valid_end) must never be selected, even when they are the largest in the row.

    This is the failure the bound exists to prevent, and it is invisible to a [0, real_len) golden
    comparison: the stale tail is exactly the region such a check does not look at.
    """
    num_rows, n, k = 2, 2048, 64
    bound = _ceil32(valid_end)
    torch_input = _make_bf16_exact_input(num_rows, n)
    # Plant values strictly larger than anything in [0, bound) in the region the bound must exclude.
    torch_input[:, bound:] = torch.finfo(torch.bfloat16).max

    tt_indices = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device),
        k=k,
        valid_length_tensor=_make_valid_length_metadata(device, n),
        valid_end_tensor=_make_valid_length_metadata(device, valid_end),
    )
    got = ttnn.to_torch(tt_indices, dtype=torch.uint32).to(torch.int64)
    assert int(got.max()) < bound, (
        f"top-k selected index {int(got.max())} at/beyond the bound {bound} "
        f"(valid_end={valid_end}) -- the stale tail was not excluded"
    )
    _, expected = torch.topk(torch_input[:, :bound].float(), k, dim=-1, largest=True, sorted=True)
    _assert_indices(tt_indices, expected, [num_rows, k])


def test_topk_large_indices_valid_end_omitted_is_unchanged(device):
    """Omitting valid_end_tensor must leave the metadata path byte-identical to what it was before.

    The bound is opt-in: absent, its common-arg slot is 0 and the reader skips the cap entirely, so the
    result must match a plain valid_length_tensor run.
    """
    num_rows, n, k = 2, 2048, 256
    torch_input = _make_bf16_exact_input(num_rows, n)

    without = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device), k=k, valid_length_tensor=_make_valid_length_metadata(device, n)
    )
    # Supplying a bound at/after the row end must be the same as not supplying one at all.
    with_noop_bound = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device),
        k=k,
        valid_length_tensor=_make_valid_length_metadata(device, n),
        valid_end_tensor=_make_valid_length_metadata(device, n),
    )
    assert_equal(
        ttnn.to_torch(with_noop_bound, dtype=torch.uint32).to(torch.int64),
        ttnn.to_torch(without, dtype=torch.uint32).to(torch.int64),
    )


def test_topk_large_indices_valid_end_varies_across_trace_replays(device):
    """One captured program must serve DIFFERENT real ends: the value is read on-device per dispatch.

    This is the property that makes the bound trace-safe. If the value were baked in at capture (a host
    runtime arg, or a compile-time flag), every replay would reuse the end that was live during capture
    and a multi-chunk traced prefill would score the wrong window with nothing failing.
    """
    device.enable_program_cache()
    num_rows, n, k = 2, 2048, 64
    torch_input = _make_bf16_exact_input(num_rows, n)
    tt_input = _to_device(torch_input, device)
    length_meta = _make_valid_length_metadata(device, n)
    vend_meta = _make_valid_length_metadata(device, 1024)

    def run():
        return ttnn.experimental.topk_large_indices(
            tt_input, k=k, valid_length_tensor=length_meta, valid_end_tensor=vend_meta
        )

    run()  # warm the program cache before capture
    ttnn.synchronize_device(device)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    output = run()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        for valid_end in (1024, 512, 1000, 2048):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    torch.tensor([valid_end], dtype=torch.int64).reshape(1, 1, 1, 1),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                ),
                vend_meta,
            )
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            bound = _ceil32(valid_end)
            _, expected = torch.topk(torch_input[:, :bound].float(), k, dim=-1, largest=True, sorted=True)
            got = ttnn.to_torch(output, dtype=torch.uint32).to(torch.int64)
            assert_equal(got, expected.to(torch.int64))
            assert int(got.max()) < bound, f"replay with valid_end={valid_end} ranked past its bound {bound}"
    finally:
        ttnn.release_trace(device, trace_id)


# ---------------------------------------------------------------------------
# Row split: with fewer rows than cores, the leftover rows are halved across core pairs and the second half's
# survivor is merged over the NoC by the first. The Classic body has no split form, so every case here picks a
# (k, n) whose snapped K' keeps it on a fused body.
# ---------------------------------------------------------------------------


def _assert_topk_values_match_torch(torch_input: torch.Tensor, tt_indices: ttnn.Tensor, k: int) -> None:
    """Random data has ties, so compare the values gathered by the returned indices, not the indices."""
    n = torch_input.shape[-1]
    _assert_index_metadata(tt_indices, list(torch_input.shape[:-1]) + [k])
    indices = ttnn.to_torch(tt_indices, dtype=torch.uint32).to(torch.int64).reshape(-1, k)
    assert indices.min() >= 0
    assert indices.max() < n
    for row_indices in indices:
        assert row_indices.unique().numel() == k

    flat_input = torch_input.float().reshape(-1, n)
    actual_values = torch.gather(flat_input, dim=-1, index=indices)
    ref_values, _ = torch.topk(flat_input, k, dim=-1, largest=True, sorted=True)
    assert_equal(actual_values, ref_values)


def _make_random_winner_rows(num_rows: int, n: int, k: int, seed: int) -> torch.Tensor:
    """k distinct winners at random positions of each row, in random order, zeros elsewhere: the top k indices have
    one answer at any width (bfloat16 has too few distinct values for a wide row of them)."""
    generator = torch.Generator().manual_seed(seed)
    hi16 = (0x3F80 + np.arange(k, dtype=np.uint32)).astype(np.uint32)
    winner_values = torch.from_numpy((hi16 << 16).view(np.float32).copy()).to(torch.bfloat16)
    values = torch.zeros((num_rows, n), dtype=torch.bfloat16)
    for row in range(num_rows):
        positions = torch.randperm(n, generator=generator)[:k]
        values[row, positions] = winner_values[torch.randperm(k, generator=generator)]
    return values


def _make_tie_saturated_rows(num_rows: int, n: int, distinct: int, seed: int) -> torch.Tensor:
    """Rows drawn from `distinct` values only, so almost every compare-exchange in the sort is a tie.

    bfloat16 already collides heavily at these widths; drawing from a tiny pool forces the tie path
    rather than leaving it to chance."""
    generator = torch.Generator().manual_seed(seed)
    pool = torch.arange(distinct, dtype=torch.float32).to(torch.bfloat16)
    return pool[torch.randint(0, distinct, (num_rows, n), generator=generator)]


@pytest.mark.parametrize("distinct", [2, 8, 64], ids=lambda v: f"distinct={v}")
@pytest.mark.parametrize("k,n", [(2048, 131072)], ids=lambda v: str(v))
def test_topk_large_indices_tie_saturated_is_deterministic(device, distinct, k, n):
    """Tie-break order is part of the op's observable behaviour, and the sort networks decide it.

    The other value tests gather through the returned indices precisely so ties cannot fail them, so
    nothing else here pins what the op does when operands compare equal. Draw from a tiny value pool
    so nearly every compare-exchange is a tie, then require that the returned indices are stable
    across runs and still select a correct top-k. A scheduling change that altered which of two equal
    operands survives, or that made the choice depend on timing, fails here and nowhere else."""
    torch_input = _make_tie_saturated_rows(num_rows=4, n=n, distinct=distinct, seed=11)
    tt_input = _to_device(torch_input, device)

    first_indices = ttnn.experimental.topk_large_indices(tt_input, k=k)
    first = ttnn.to_torch(first_indices, dtype=torch.uint32)
    second = ttnn.to_torch(ttnn.experimental.topk_large_indices(tt_input, k=k), dtype=torch.uint32)

    assert torch.equal(first, second), "tie-break order differed between two runs on identical input"
    _assert_topk_values_match_torch(torch_input, first_indices, k)


# (k, n) pairs that stay on a fused body: K' 512 only up to 32 chunks, K' 1024 and 2048 at any width.
ROW_SPLIT_SHAPES = [(512, 16384), (1024, 65536), (1024, 131072), (2048, 131072)]


@pytest.mark.parametrize("extra_rows", [1, 3])
@pytest.mark.parametrize(
    "k,n",
    [
        (1024, 32768 + 100),
        (2048, 65536),
        # K' 2048 rows past one 32-chunk segment, with leftover rows to halve: the production indexer's program
        # class (long_rows + row_split + split_whole_rows). Nothing else in this file builds it, and it is the
        # largest kernel the op produces, so it is the case that bounds the kernel config buffer.
        (2048, 34 * 2048),
    ],
)
def test_topk_large_indices_leftover_rows_split(device, k, n, extra_rows):
    grid = device.compute_with_storage_grid_size()
    num_rows = grid.x * grid.y + extra_rows
    torch.manual_seed(3)
    torch_input = torch.randn(num_rows, n, dtype=torch.bfloat16)
    # Near the row end, so it is past the cut whatever block boundary half_bounds picks: the top index can
    # only be right if the second half's survivor reached the first half over the NoC.
    winner = n - 3
    torch_input[-extra_rows:, winner] = 250.0
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_topk_values_match_torch(torch_input, tt_indices, k)
    indices = ttnn.to_torch(tt_indices, dtype=torch.uint32).to(torch.int64)
    assert (indices[-extra_rows:, 0] == winner).all()


@pytest.mark.parametrize(
    "k,n,valid_length",
    [
        # One valid chunk: the cut lands at 0, so the FIRST half is empty and folds in as one -inf chunk
        # instead of stalling the body on an empty stream.
        (2048, 131072, 2048),
        (1024, 131072, 1024),
        # Both halves non-empty, for contrast.
        (1024, 131072, 40000),
        (2048, 131072, 3000),
    ],
)
def test_topk_large_indices_row_split_metadata_empty_half(device, k, n, valid_length):
    # The length only reaches the device, so half_bounds cuts the row there. A half left with no valid chunk
    # reduces as one all -inf chunk.
    torch.manual_seed(3)
    torch_input = torch.randn(1, n, dtype=torch.bfloat16)
    torch_input[:, valid_length:] = 300.0
    tt_indices = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device),
        k=k,
        valid_length_tensor=_make_valid_length_metadata(device, valid_length),
    )

    indices = ttnn.to_torch(tt_indices, dtype=torch.uint32).to(torch.int64)
    assert int(indices.max()) < valid_length
    _assert_topk_values_match_torch(torch_input[:, :valid_length], tt_indices, k)


# Lengths replayed through one trace, per (n, k): one chunk of K' (the scalar form keeps the row whole), then two
# or more (both forms halve it), then back. At n=131072 the program is the long-row one (rows past 32 chunks:
# segmented split body, L1 accumulator, block-aligned cut), so the lengths also cover a halved row past one block
# and the full width.
METADATA_TIE_LENGTHS = {
    (5120, 1024): [896, 1024, 1025, 5120, 896],
    (5120, 2048): [896, 2049, 5120, 2048, 896],
    # 40 chunks: cut at block 32, an 8-chunk second half.
    (131072, 1024): [896, 1025, 40000, 131072, 896],
    # 34 chunks: cut at block 32, a 2-chunk second half; then 64 chunks, cut at 32.
    (131072, 2048): [896, 2049, 33 * 2048 + 5, 131072, 896],
}


@pytest.mark.parametrize("n,k", list(METADATA_TIE_LENGTHS), ids=lambda v: str(v))
@pytest.mark.parametrize("rows", ["leftover", "pairs_only"])
def test_topk_large_indices_metadata_trace_replay_matches_scalar_on_ties(device, n, k, rows):
    """A metadata length (the traced form) must give the scalar length's (the eager form's) indices bit for
    bit, ties included, across replays of one trace whose metadata changes between replays.

    GLM-5.3 prefill (#63408): a 5120-wide cache row and a partial-chunk prompt; 131072 for long rows. The host
    plans a metadata call from the physical width (halved) but a scalar one from the length (whole at one
    chunk), so the two forms reduce some rows on different core layouts. The lengths flip that both ways, as
    the model does between prefill chunks, and catch any decision left over from an earlier replay.

    Adapted from #63577 (Pavle Josipovic)."""
    # Earlier cache-reuse tests disable caching on this module-scoped device, and a trace needs a cached program.
    device.enable_program_cache()
    lengths = METADATA_TIE_LENGTHS[(n, k)]
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    # leftover: whole rows on every core plus paired leftovers, as in the 160-row-per-chip GLM-5.3 indexer.
    # pairs_only: fewer rows than cores, so some cores get only a split half.
    num_rows = num_cores + num_cores // 2 - 2 if rows == "leftover" else num_cores // 2 - 1
    torch_input = _make_tie_saturated_rows(num_rows=num_rows, n=n, distinct=8, seed=5)
    tt_input = _to_device(torch_input, device)

    refs = {}
    metadata = _make_valid_length_metadata(device, lengths[0])
    host_metadata = {}
    for valid_length in dict.fromkeys(lengths):
        refs[valid_length] = ttnn.to_torch(
            ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length=valid_length), dtype=torch.uint32
        )
        host_metadata[valid_length] = _make_valid_length_metadata(device, valid_length, on_device=False)
        ttnn.copy_host_to_device_tensor(host_metadata[valid_length], metadata)
        eager_metadata = ttnn.to_torch(
            ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=metadata), dtype=torch.uint32
        )
        assert torch.equal(
            eager_metadata, refs[valid_length]
        ), f"valid_length={valid_length}: metadata length ordered ties differently from the scalar length"

    ttnn.synchronize_device(device)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    traced_output = ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=metadata)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        for replay, valid_length in enumerate(lengths):
            ttnn.copy_host_to_device_tensor(host_metadata[valid_length], metadata)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            traced = ttnn.to_torch(traced_output, dtype=torch.uint32)
            assert torch.equal(
                traced, refs[valid_length]
            ), f"replay {replay} (valid_length={valid_length}) ordered ties differently from the eager call"
    finally:
        ttnn.release_trace(device, trace_id)


@pytest.mark.parametrize("k,n", ROW_SPLIT_SHAPES, ids=lambda v: str(v))
def test_topk_large_indices_row_split_matches_single_core(device, k, n):
    # One core cannot halve a row, so its result is the reference for the core-pair merge.
    torch_input = _make_spread_large_index_input(n=n, k=k)
    tt_input = _to_device(torch_input, device)

    split = ttnn.experimental.topk_large_indices(tt_input, k=k)
    single = ttnn.experimental.topk_large_indices(tt_input, k=k, sub_core_grids=_rect_core_grid(0, 0, 0))

    assert_equal(
        ttnn.to_torch(split, dtype=torch.uint32).to(torch.int64),
        ttnn.to_torch(single, dtype=torch.uint32).to(torch.int64),
    )
    _assert_topk_matches_torch(torch_input, split, k)


@pytest.mark.parametrize(
    "k,num_chunks,tail_trim",
    [
        # chunks % 32 == 1: a one-chunk last segment, the one case that cannot run across the threads.
        (1024, 33, 0),
        (2048, 33, 1),
        # A second 32-chunk block before the remainder, so the segment's block base has to decode past block 0.
        (2048, 65, 0),
    ],
)
def test_topk_large_indices_one_core_segmented_rows(device, k, num_chunks, tail_trim):
    # One core keeps the whole row, so its 32-chunk segments run in sequence and the K' 2048 ones round-trip the
    # accumulator through L1 while the next segment is split across the threads.
    n = num_chunks * k - tail_trim
    torch_input = _make_random_winner_rows(2, n, k, seed=num_chunks)
    tt_indices = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device), k=k, sub_core_grids=_rect_core_grid(0, 0, 0)
    )

    _assert_topk_matches_torch(torch_input, tt_indices, k)


@pytest.mark.parametrize(
    "num_rows,n,k,two_level",
    [
        ("cores", 36 * 2048 - 7, 2048, False),  # a later segment of four chunks round-trips the accumulator through L1
        (3, 102400, 2048, False),  # halves of a row merged over the NoC
        ("cores+1", 36 * 2048 - 7, 2048, False),  # a whole row, then a held half, on the split body
        (160, 131_072, 2048, True),  # two-level selection from block maxima, then also a single-level top-k
    ],
    ids=["seg_36_acc", "split_3", "whole_then_half", "two_level"],
)
def test_topk_large_indices_leaves_the_next_op_intact(device, num_rows, n, k, two_level):
    # The raw pack/unpack round trips (the L1 accumulator and the survivor transfer) must not leave unpacker state
    # that a later program's init fails to reset.
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    num_rows = {"cores": num_cores, "cores+1": num_cores + 1}.get(num_rows, num_rows)
    torch_input = _make_spread_large_index_input(n=n, k=k).repeat(num_rows, 1)
    tt_input = _to_device(torch_input, device)
    options = {}
    if two_level:
        options["block_max_tensor"] = _to_device(block_maxima(torch_input, n).to(torch.bfloat16), device)
    a = torch.randint(-8, 8, (1, 1, 32 * num_cores, 64)).to(torch.bfloat16)
    b = torch.randint(-8, 8, (1, 1, 32 * num_cores, 64)).to(torch.bfloat16)
    tt_a = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_b = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    for _ in range(3):
        tt_indices = ttnn.experimental.topk_large_indices(tt_input, k=k, **options)
        total = ttnn.to_torch(ttnn.add(tt_a, tt_b))
        assert_equal(total, a + b)
    _assert_topk_matches_torch(torch_input, tt_indices, k)
    if two_level:
        # A two-level program right before a single-level one on the same cores: the latter's init must reset the
        # state the former leaves.
        ttnn.experimental.topk_large_indices(tt_input, k=k, **options)
        _assert_topk_matches_torch(torch_input, ttnn.experimental.topk_large_indices(tt_input, k=k), k)


@pytest.mark.parametrize("k", [512, 2048])
def test_topk_large_indices_program_cache_separates_one_chunk_rows(device, k):
    # Rows of one chunk compile a kernel without the multi-chunk path; wider rows must not reuse it.
    one_chunk_input = _make_large_index_input(num_rows=1, n=k, k=k)
    two_chunk_input = _make_large_index_input(num_rows=1, n=2 * k, k=k)

    device.enable_program_cache()
    device.clear_program_cache()
    try:
        one_chunk = ttnn.experimental.topk_large_indices(_to_device(one_chunk_input, device), k=k)
        entries_after_one_chunk = device.num_program_cache_entries()
        two_chunk = ttnn.experimental.topk_large_indices(_to_device(two_chunk_input, device), k=k)
        entries_after_two_chunk = device.num_program_cache_entries()

        assert entries_after_one_chunk > 0
        assert entries_after_two_chunk == entries_after_one_chunk + 1
        _assert_topk_matches_torch(one_chunk_input, one_chunk, k)
        _assert_topk_matches_torch(two_chunk_input, two_chunk, k)
    finally:
        device.clear_program_cache()


@pytest.mark.parametrize("num_rows", [2, 5])
@pytest.mark.parametrize("num_chunks", [33, 40])
def test_topk_large_indices_classic_body_multi_row_covers_every_row(device, num_rows, num_chunks):
    # The Classic body (K' 512 past 32 chunks) has no halved form, so derive_core_row_assignments must fall back
    # to contiguous whole-row ranges. Producing the halved layout for a program without the transfer code makes
    # every core read start_row 0 and leaves the last rows unwritten -- which one row cannot detect, because the
    # duplicate writes all carry the same correct bytes.
    k = 512
    n = num_chunks * k
    torch_input = _make_random_winner_rows(num_rows, n, k, seed=num_chunks + num_rows)
    tt_indices = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k)

    _assert_topk_matches_torch(torch_input, tt_indices, k)


@pytest.mark.parametrize("valid_end", [256, 896, 2048, 5120], ids=["end256", "end896", "end2048", "end5120"])
def test_topk_large_indices_metadata_matches_scalar_split_rows(device, valid_end):
    """GLM-5.3's indexer call, metadata (traced) form vs scalar (eager) form, on more rows than cores.

    The metadata form reads its bound on device (valid_length_tensor + valid_length_offset, capped at
    ceil32(valid_end_tensor)), so the host derives the row-to-core assignment from the full width n. Rows past
    the core count are then halved across core pairs (num_chunks >= 2), while the scalar form, knowing a bound
    of <= one K chunk, keeps them whole. Every row must still get the same indices. Distinct values per row, so
    the order is unique.
    """
    k, n, num_rows = 2048, 5120, 160  # GLM-5.3: index top-k, chunk width, query rows per chip (8x4, TP-split)
    g = torch.Generator().manual_seed(896)
    hi16 = torch.stack([torch.randperm(n, generator=g) for _ in range(num_rows)]).numpy().astype(np.uint32) + 0x3F80
    torch_input = torch.from_numpy((hi16 << 16).view(np.float32).copy()).to(torch.bfloat16)
    valid = -(-valid_end // 32) * 32

    scalar = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=valid)
    metadata = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device),
        k=k,
        valid_length_tensor=_make_valid_length_metadata(device, 0),  # actual_start
        valid_length_offset=n,  # the indexer's chunk_global
        valid_end_tensor=_make_valid_length_metadata(device, valid_end),
    )
    s = ttnn.to_torch(scalar, dtype=torch.uint32).to(torch.int64).reshape(num_rows, k)
    m = ttnn.to_torch(metadata, dtype=torch.uint32).to(torch.int64).reshape(num_rows, k)
    differ = [r for r in range(num_rows) if not torch.equal(s[r], m[r])]
    set_differ = [r for r in differ if not torch.equal(s[r].sort().values, m[r].sort().values)]
    logger.info(
        f"end={valid_end}: {len(differ)} of {num_rows} rows differ (rows {differ[:3]}..{differ[-3:]}), "
        f"{len(set_differ)} as sets"
        + (
            f"; row {set_differ[0]}: scalar {s[set_differ[0], :8].tolist()} metadata {m[set_differ[0], :8].tolist()}"
            if set_differ
            else ""
        )
    )
    assert not differ, f"metadata top-k differs from scalar on {len(differ)} rows ({len(set_differ)} as sets)"


@pytest.mark.parametrize("grid", ["default", "topk108"], ids=["grid_default", "grid_topk108"])
@pytest.mark.parametrize("base", [0, 640], ids=["rows0", "rows640"])
@pytest.mark.parametrize("valid_end", [256, 896, 2048, 5120], ids=["end256", "end896", "end2048", "end5120"])
def test_topk_large_indices_metadata_matches_scalar_causal(device, valid_end, base, grid):
    """As test_topk_large_indices_metadata_matches_scalar_split_rows, with GLM-5.3 indexer-shaped logits: query row
    r sits at position base + r and scores only keys <= its position (the rest -inf, as the causal score writes).
    grid "topk108" is the sparse-MLA overlap's top-k sub-grid on a 12x10 device (rows 1-9)."""
    k, n, num_rows = 2048, 5120, 160
    g = torch.Generator().manual_seed(896)
    hi16 = torch.stack([torch.randperm(n, generator=g) for _ in range(num_rows)]).numpy().astype(np.uint32) + 0x3F80
    torch_input = torch.from_numpy((hi16 << 16).view(np.float32).copy())
    future = torch.arange(n)[None, :] > (base + torch.arange(num_rows))[:, None]
    torch_input = torch_input.masked_fill(future, float("-inf")).to(torch.bfloat16)
    valid = -(-valid_end // 32) * 32
    kwargs = {}
    if grid == "topk108":
        g_size = device.compute_with_storage_grid_size()
        if (g_size.x, g_size.y) != (12, 10):
            pytest.skip(f"the top-k overlap sub-grid is defined on a 12x10 grid, got {g_size.x}x{g_size.y}")
        kwargs["sub_core_grids"] = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(11, 9))])

    scalar = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, valid_length=valid, **kwargs)
    metadata = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device),
        k=k,
        valid_length_tensor=_make_valid_length_metadata(device, 0),
        valid_length_offset=n,
        valid_end_tensor=_make_valid_length_metadata(device, valid_end),
        **kwargs,
    )
    s = ttnn.to_torch(scalar, dtype=torch.uint32).to(torch.int64).reshape(num_rows, k)
    m = ttnn.to_torch(metadata, dtype=torch.uint32).to(torch.int64).reshape(num_rows, k)
    differ = [r for r in range(num_rows) if not torch.equal(s[r], m[r])]
    set_differ = [r for r in differ if not torch.equal(s[r].sort().values, m[r].sort().values)]
    msg = f"end={valid_end} base={base} grid={grid}: {len(differ)} of {num_rows} rows differ, {len(set_differ)} as sets"
    if differ:
        r = differ[0]
        pos = (s[r] != m[r]).nonzero().flatten()[:4].tolist()
        msg += f"; first row {r} at slots {pos}: scalar {s[r, pos].tolist()} metadata {m[r, pos].tolist()}"
    logger.info(msg)
    assert not differ, msg


@pytest.mark.parametrize("grid", ["default", "topk108"], ids=["grid_default", "grid_topk108"])
@pytest.mark.parametrize("valid_end", [256, 896, 2048, 5120], ids=["end256", "end896", "end2048", "end5120"])
def test_topk_large_indices_metadata_matches_scalar_ties(device, valid_end, grid):
    """Causal GLM-5.3-shaped logits with bf16 ties (randn rounded to bf16, as the indexer's scores are). The index
    ORDER of a row must not depend on the bound form (metadata vs scalar) or on the full-chunk bound, which decide
    whether the row is reduced on one core or split across two: sparse attention sums in index order, so a
    different order of tied keys changes its output (#63408)."""
    k, n, num_rows = 2048, 5120, 160
    g = torch.Generator().manual_seed(896)
    torch_input = torch.randn(num_rows, n, generator=g)
    future = torch.arange(n)[None, :] > torch.arange(num_rows)[:, None]
    torch_input = torch_input.masked_fill(future, float("-inf")).to(torch.bfloat16)
    valid = -(-valid_end // 32) * 32
    kwargs = {}
    if grid == "topk108":
        g_size = device.compute_with_storage_grid_size()
        if (g_size.x, g_size.y) != (12, 10):
            pytest.skip(f"the top-k overlap sub-grid is defined on a 12x10 grid, got {g_size.x}x{g_size.y}")
        kwargs["sub_core_grids"] = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(11, 9))])

    def run(**bound):
        out = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, **bound, **kwargs)
        return ttnn.to_torch(out, dtype=torch.uint32).to(torch.int64).reshape(num_rows, k)

    s = run(valid_length=valid)
    m = run(
        valid_length_tensor=_make_valid_length_metadata(device, 0),
        valid_length_offset=n,
        valid_end_tensor=_make_valid_length_metadata(device, valid_end),
    )
    full = run(valid_length=n)  # the full chunk's bound: what a token computed inside a full chunk gets
    failures = []
    for label, other in (("metadata", m), ("scalar-full", full)):
        differ = [r for r in range(num_rows) if not torch.equal(s[r], other[r])]
        set_differ = [r for r in differ if not torch.equal(s[r].sort().values, other[r].sort().values)]
        logger.info(
            f"end={valid_end} grid={grid} scalar vs {label}: {len(differ)} of {num_rows} rows differ "
            f"(first {differ[:1]}, rows >= 108: {sum(r >= 108 for r in differ)}), {len(set_differ)} as sets"
        )
        if differ:
            failures.append(
                f"scalar vs {label}: {len(differ)} rows differ, first {differ[0]}, {len(set_differ)} as sets"
            )
    assert not failures, f"end={valid_end} grid={grid}: " + "; ".join(failures)


@pytest.mark.parametrize("grid", ["default", "topk108"], ids=["grid_default", "grid_topk108"])
@pytest.mark.parametrize(
    "valid_end", [56320, 71680, 102400, 204800], ids=["end56320", "end71680", "end102400", "end204800"]
)
def test_topk_large_indices_long_rows_ties(device, valid_end, grid):
    """Long rows with bf16 ties: past 32 K' chunks a row is reduced in 32-chunk segments joined by the unfused
    (value-only) merge, so the fused cross-core join of #63408 does not cover it.

    33-64 chunks (two segments) still match a single-core reduction by construction: both run the same single
    s0 + s1 unfused merge. From 65 chunks (three or more segments) a split row associates the merges differently
    from a single core ((s0 + s1) + s2 vs s0 + (s1 + s2)), so its order and selected set can differ.

    Asserted: the scalar and metadata bounds (eager and traced) return the same order, since both plan the same
    segments and the same cut. Logged, not asserted: the order against a longer bound over the same real
    columns (the same tokens in a full chunk), which can differ once either bound passes 32 chunks. 28 chunks
    is fused; 35 and 50 are two segments; 100 is four."""
    k, num_rows = 2048, 160
    n = 131072 if valid_end <= 131072 else 262144
    torch_input = torch.randn(num_rows, n, generator=torch.Generator().manual_seed(56320))
    torch_input[:, valid_end:] = float("-inf")
    torch_input = torch_input.to(torch.bfloat16)
    kwargs = {}
    if grid == "topk108":
        g_size = device.compute_with_storage_grid_size()
        if (g_size.x, g_size.y) != (12, 10):
            pytest.skip(f"the top-k overlap sub-grid is defined on a 12x10 grid, got {g_size.x}x{g_size.y}")
        kwargs["sub_core_grids"] = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(11, 9))])

    def run(**bound):
        out = ttnn.experimental.topk_large_indices(_to_device(torch_input, device), k=k, **bound, **kwargs)
        return ttnn.to_torch(out, dtype=torch.uint32).to(torch.int64).reshape(num_rows, k)

    def compare(a, b):
        differ = [r for r in range(num_rows) if not torch.equal(a[r], b[r])]
        set_differ = [r for r in differ if not torch.equal(a[r].sort().values, b[r].sort().values)]
        return differ, set_differ

    s = run(valid_length=valid_end)
    m = run(
        valid_length_tensor=_make_valid_length_metadata(device, 0),
        valid_length_offset=n,
        valid_end_tensor=_make_valid_length_metadata(device, valid_end),
    )
    full = run(valid_length=n)
    chunks = -(-valid_end // k)
    for label, other in (("metadata", m), ("scalar-full", full)):
        differ, set_differ = compare(s, other)
        logger.info(
            f"long end={valid_end} ({chunks} chunks) grid={grid} scalar vs {label}: {len(differ)} of {num_rows} rows "
            f"differ (rows >= 108: {sum(r >= 108 for r in differ)}), {len(set_differ)} as sets"
        )
        if label == "metadata":
            assert not differ, f"end={valid_end} grid={grid}: scalar vs metadata: {len(differ)} rows differ"


def test_topk_large_indices_load_order_zero_class(device):
    """The load order two-level selection relies on: topk_large_indices ranks subnormals of either sign and -0 equal
    to +0, between -min_normal and +min_normal."""
    n = 4096
    words = torch.full((n,), 0xBF80, dtype=torch.int32)
    zero_class = {10: 0x0001, 20: 0x0040, 30: 0x007F, 40: 0x0000, 50: 0x8000, 60: 0x8001}
    for position, word in zero_class.items():
        words[position] = word
    words[70] = 0x0080
    words[80] = 0x8080
    # The control row holds +0 at every zero-class position: both rows must rank the same.
    control = words.clone()
    for position in zero_class:
        control[position] = 0x0000
    rows = (torch.stack([words, control]) << 16).view(torch.float32).to(torch.bfloat16)
    out = ttnn.experimental.topk_large_indices(
        _to_device(rows.reshape(1, 1, 2, n), device), k=16, sub_core_grids=_rect_core_grid(0, 0, 0)
    )
    indices, control_indices = ttnn.to_torch(out, dtype=torch.uint32).reshape(2, 16).to(torch.int64).tolist()
    assert indices[0] == 70
    assert set(indices[1:7]) == set(zero_class)
    assert indices[7] == 80
    # Equal values, so the same tie order as the control: not ranked by magnitude.
    assert indices[:8] == control_indices[:8]


# Two-level selection (block_max_tensor). A two-level program picks the top 2048 of the caller's 32-key block maxima,
# then the exact top 2048 among those blocks' keys, and decides at run time from the search length whether to run that
# way or single-level. Results are checked with the value oracle of topk_two_level_reference: the value multiset must
# equal the exact top-k; which of several tied keys comes back may differ from single-level selection.

FORCE_TWO_LEVEL = 0
FORCE_SINGLE_LEVEL = 0xFFFFFFFF


def _dev(tensor: torch.Tensor, device, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    return ttnn.from_torch(
        tensor, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _scalar_host(value: int) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1)


def _scalar(device, value: int) -> ttnn.Tensor:
    return _dev(_scalar_host(value), device, ttnn.uint32)


def _write_scalar(tensor: ttnn.Tensor, value: int) -> None:
    """Overwrite a device scalar in place, keeping its buffer (for trace replays)."""
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(_scalar_host(value), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), tensor
    )


def _indices(tt_out: ttnn.Tensor, rows: int, k: int = K) -> torch.Tensor:
    return ttnn.to_torch(tt_out, dtype=torch.uint32).reshape(rows, k).to(torch.int64)


def _maxima(device, torch_input: torch.Tensor) -> ttnn.Tensor:
    """The block maxima of every row's whole width, as the caller supplies them."""
    rows, width = torch_input.shape
    return _dev(block_maxima(torch_input, width).to(torch.bfloat16).reshape(1, 1, rows, -1), device)


def _topk(device, torch_input: torch.Tensor, k: int = K, **kwargs) -> ttnn.Tensor:
    """Two-level top-k of host rows, with their block maxima."""
    rows, width = torch_input.shape
    return ttnn.experimental.topk_large_indices(
        _dev(torch_input.reshape(1, 1, rows, width), device),
        k=k,
        block_max_tensor=_maxima(device, torch_input),
        **kwargs,
    )


GRID_ROWS = 9  # worker rows 1-9: the top-k grids


def _grid(device, columns: int | None, rows: int = GRID_ROWS):
    """`columns` x `rows` cores from worker row 1, or None for the default grid."""
    if columns is None:
        return None
    grid = device.compute_with_storage_grid_size()
    if grid.x < columns or grid.y < rows + 1:
        pytest.skip(f"needs a {columns}x{rows + 1} worker grid, got {grid}")
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(columns - 1, rows))])


def _edge_rows(rows: int, columns: int | None, grid_rows: int = GRID_ROWS):
    """Rows to check: the first and last two, and on a `columns` x `grid_rows` grid the rows at its last core and the
    first row past it."""
    edges = {0, 1, rows - 2, rows - 1}
    cores = columns * grid_rows if columns is not None else rows
    if cores < rows:
        edges |= {cores - 1, cores}
    return sorted(r for r in edges if 0 <= r < rows)


def _check_rows(torch_input: torch.Tensor, indices: torch.Tensor, n: int, rows, k: int = K) -> None:
    for row in rows:
        assert_topk_exact(torch_input[row], indices[row], n, k)


# (valid length, physical width, rows, core-grid columns): lengths across both sides of the block and chunk
# boundaries (65,536 = 2048 blocks), the narrowest two-level width (2049 blocks), the 1M capacity, and row counts with
# and without split rows. The production rows are in test_two_level_long_rows.
SHAPES = [
    (1, 65_568, 2, None),
    (K - 1, 65_568, 2, None),
    (5_000, 65_568, 3, None),
    (65_535, 65_568, 2, None),
    (65_536, 131_072, 2, None),
    (65_537, 131_072, 2, None),
    (70_000, 70_016, 2, None),
    (131_072, 131_072, 161, 12),
    (1_048_575, 1_049_600, 2, None),
]


@pytest.mark.parametrize("n,width,rows,columns", SHAPES)
def test_two_level_matches_oracle(device, n, width, rows, columns):
    torch_input = generate("iid", rows, width, 11, n=n)
    out = _topk(device, torch_input, valid_length=n, sub_core_grids=_grid(device, columns))
    check = range(rows) if rows <= 4 else _edge_rows(rows, columns)
    _check_rows(torch_input, _indices(out, rows), n, check)


@pytest.mark.parametrize("kind", GENERATORS)
def test_two_level_generators(device, kind):
    rows, width, n = 8, 131_104, 131_090
    torch_input = generate(kind, rows, width, 5, n=n)
    out = _topk(device, torch_input, valid_length=n)
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


# Stage 3 stages the selected blocks that share an aligned span (2 KB for rows of at most 8 x 2048 blocks, 1 KB for
# longer ones) and copies them to their slots. These inputs pin the 2048 winning blocks so every chunk is staged:
# - n = 524,272 (16 past a block boundary, 16,384 blocks, 2 KB spans): blocks 0, 10-13, 20, 21 and 31 of the last 256
#   spans, so each staged range is a whole span holding runs of 4 and 2 consecutive members (one local copy each);
#   the partial last block is a member of a staged group, and the keys past n in it are larger than every valid key;
# - n = 1,048,576 (32,768 blocks, 1 KB spans): blocks 0 and 15 of the first 1024 spans, 32 staged pairs per chunk.
# In both the last valid key is the row's maximum, next to stale keys larger still.
@pytest.mark.parametrize(
    "n,members,first_span", [(524_272, (0, 10, 11, 12, 13, 20, 21, 31), 256), (1_048_576, (0, 15), 0)]
)
def test_two_level_staged_gather_patterns(device, n, members, first_span):
    rows, width = 2, (n + BLOCK - 1) // BLOCK * BLOCK + BLOCK
    span_blocks = 32 if n <= 8 * 2048 * BLOCK else 16
    g = torch.Generator().manual_seed(21)
    x = torch.randn(rows, width, generator=g) * 0.1 - 5.0
    spans = range(first_span, first_span + 2048 // len(members))
    blocks = torch.tensor([s * span_blocks + m for s in spans for m in members])
    assert int(blocks.max()) < (n + BLOCK - 1) // BLOCK
    hot = 1.0 + torch.rand(rows, blocks.numel(), generator=g)
    for row in range(rows):
        # Each winning block's maximum sits at its own lane (below 16, inside the last block's valid prefix), so a
        # block copied to the wrong slot, or a slot left with an earlier chunk's data, maps to a background key.
        x[row, blocks * BLOCK + (blocks * 7) % 16] = hot[row]
    x[:, n:] = 100.0
    x[:, n - 1] = 50.0
    torch_input = x.to(torch.bfloat16)
    out = _topk(device, torch_input, valid_length=n)
    indices = _indices(out, rows)
    _check_rows(torch_input, indices, n, range(rows))
    assert (indices[:, 0] == n - 1).all()


@pytest.mark.parametrize("pattern", ["ties8", "exact_ties", "half_boundary"])
def test_two_level_split_row_ties_order_as_a_whole_row(device, pattern):
    """A row halved across a core pair returns the same ordered indices, ties included, as on one core. In
    exact_ties, exactly 2048 keys, one per block, tie for the top, so each candidate half holds 1024 of the winners
    and a join that kept one half would miss the other's. In half_boundary the row has 1025 live blocks: the partner's
    first table page holds one block, then sentinels."""
    width, n = 262_144, 262_144
    if pattern == "half_boundary":
        n = 1025 * BLOCK
        row = generate("iid", 1, width, 23, n=n)
        # The partner's only live block holds the row's maximum.
        top = 1024 * BLOCK + 5
        row[0, top] = 100.0
    elif pattern == "ties8":
        row = generate("ties8", 1, width, 22, n=n)
    else:
        g = torch.Generator().manual_seed(22)
        x = torch.rand(1, width, generator=g) - 2.0
        blocks = torch.randperm(n // BLOCK, generator=g)[:K]
        x[0, blocks * BLOCK + torch.randint(0, BLOCK, (K,), generator=g)] = 2.0
        row = x.to(torch.bfloat16)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(1, 1))])
    results = []
    for rows in (1, 2):  # one row on two cores is a split row; two rows on two cores are whole rows
        out = _topk(device, row.repeat(rows, 1), valid_length=n, sub_core_grids=grid)
        results.append(_indices(out, rows)[0])
    _check_rows(row, results[0].reshape(1, -1), n, range(1))
    assert torch.equal(results[0], results[1])
    if pattern == "half_boundary":
        assert int(results[0][0]) == top


@pytest.mark.parametrize("n", [150_016, 300_000], ids=["3-maxima-chunks", "5-maxima-chunks"])
def test_two_level_split_row_maxima_halves(device, n):
    """A split pair sorts half the row's maxima chunks each: 3 chunks are padded to 4 (two per core), 5 split 2 and 3.
    The split row returns the same ordered indices as on one core."""
    row = generate("iid", 1, n, 24, n=n)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(1, 1))])
    results = []
    for rows in (1, 2):  # one row on two cores is a split row; two rows on two cores are whole rows
        out = _topk(device, row.repeat(rows, 1), valid_length=n, sub_core_grids=grid)
        results.append(_indices(out, rows)[0])
    _check_rows(row, results[0].reshape(1, -1), n, range(1))
    assert torch.equal(results[0], results[1])


@pytest.mark.parametrize("cutover", [FORCE_TWO_LEVEL, FORCE_SINGLE_LEVEL], ids=["two_level", "single_level"])
def test_two_level_many_rows_per_core_and_new_buffers(device, cutover):
    """33 rows on one core, run in either mode. Entries past the valid blocks are larger than every real maximum, so
    reading past the bound picks wrong blocks. The second call hits the cache with new input and maxima tensors, which
    the program must take up."""
    rows, width, n = 33, 70_016, 69_000
    blocks = width // BLOCK
    kept = []
    entries = []
    for seed, kind in ((9, "sinks"), (19, "iid")):
        torch_input = generate(kind, rows, width, seed, n=n)
        maxima = torch.full((rows, blocks), 1e30)
        maxima[:, : (n + BLOCK - 1) // BLOCK] = block_maxima(torch_input, n)
        # Both calls' tensors stay allocated, so the second call's addresses differ from the first's.
        tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
        tt_maxima = _dev(maxima.to(torch.bfloat16).reshape(1, 1, rows, blocks), device)
        kept += [tt_input, tt_maxima]
        out = ttnn.experimental.topk_large_indices(
            tt_input,
            k=K,
            valid_length=n,
            block_max_tensor=tt_maxima,
            two_level_cutover=cutover,
            sub_core_grids=_grid(device, 1, rows=1),
        )
        entries.append(device.num_program_cache_entries())
        _check_rows(torch_input, _indices(out, rows), n, range(rows))
    assert entries[1] == entries[0], "the second call must reuse the cached program"


def test_two_level_supplied_maxima_partial_last_block(device):
    """The caller's maxima are of whole blocks. With 65,537 valid keys the last block holds one, below the 2048 winners
    (one per block), and a stale key above them: its supplied maximum must not select it over a winner's block."""
    rows, width, n = 2, 65_568, 65_537
    torch_input = torch.full((rows, width), -1.0, dtype=torch.bfloat16)
    torch_input[:, 3 : 2048 * BLOCK : BLOCK] = 2.0
    torch_input[:, n] = 5.0
    out = _topk(device, torch_input, valid_length=n)
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


@pytest.mark.parametrize("columns", [2, 4])
def test_two_level_empty_row_is_sentinels(device, columns):
    """A real-token end of 0 searches nothing, and runs two-level whatever the cutover: every index is the sentinel.
    Two rows on two cores are whole rows, on four split rows."""
    rows, width = 2, 65_568
    torch_input = generate("iid", rows, width, 1)
    out = _topk(
        device,
        torch_input,
        valid_length_tensor=_scalar(device, 1000),
        valid_end_tensor=_scalar(device, 0),
        two_level_cutover=FORCE_SINGLE_LEVEL,
        sub_core_grids=_grid(device, columns, rows=1),
    )
    assert (_indices(out, rows) == 0xFFFFFFFF).all()


def test_two_level_trace_crosses_cutover(device):
    """One captured program serves lengths on both sides of the cutover, in both directions, with both metadata
    words changing between replays. One row on two cores: a split row."""
    rows, width, cutover = 1, 70_016, 67_000
    torch_input = generate("iid", rows, width, 6)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    maxima = _maxima(device, torch_input)
    length = _scalar(device, 5_000)
    valid_end = _scalar(device, 5_000)

    def run():
        return ttnn.experimental.topk_large_indices(
            tt_input,
            k=K,
            valid_length_tensor=length,
            valid_end_tensor=valid_end,
            block_max_tensor=maxima,
            two_level_cutover=cutover,
            sub_core_grids=_grid(device, 2, rows=1),
        )

    run()
    ttnn.synchronize_device(device)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    output = run()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        for n, end in (
            (5_000, 5_000),
            (70_016, 70_016),
            (69_000, 66_000),
            (66_999, 66_999),
            (69_000, 68_000),
            (5_000, 5_000),
        ):
            _write_scalar(length, n)
            _write_scalar(valid_end, end)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            bound = min(n, (end + 31) // 32 * 32)
            _check_rows(torch_input, _indices(output, rows), bound, range(rows))
    finally:
        ttnn.release_trace(device, trace_id)


def test_two_level_and_single_level_programs_are_cached_apart(device):
    device.clear_program_cache()
    rows, width = 4, 131_072
    torch_input = generate("iid", rows, width, 2)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    maxima = _maxima(device, torch_input)
    ttnn.experimental.topk_large_indices(tt_input, k=K)
    single = device.num_program_cache_entries()
    for cutover in (FORCE_TWO_LEVEL, FORCE_SINGLE_LEVEL, 100_000, FORCE_TWO_LEVEL):
        out = ttnn.experimental.topk_large_indices(tt_input, k=K, block_max_tensor=maxima, two_level_cutover=cutover)
        _check_rows(torch_input, _indices(out, rows), width, range(rows))
    assert device.num_program_cache_entries() == single + 1, "the cutover is a runtime argument"


def _zeros(device, rows: int, width: int) -> ttnn.Tensor:
    return _dev(torch.zeros(1, 1, rows, width, dtype=torch.bfloat16), device)


def _with_maxima(device, rows: int, width: int, k: int = K, maxima_width: int | None = None):
    blocks = (width + BLOCK - 1) // BLOCK if maxima_width is None else maxima_width
    return ttnn.experimental.topk_large_indices(
        _zeros(device, rows, width), k=k, block_max_tensor=_zeros(device, rows, blocks)
    )


# id: (message, call)
REJECTED = {
    "cutover_without_maxima": (
        "two_level_cutover needs block_max_tensor",
        lambda d: ttnn.experimental.topk_large_indices(_zeros(d, 2, 131_072), k=K, two_level_cutover=100_000),
    ),
    "block_max_tensor_shape": ("block_max_tensor has shape", lambda d: _with_maxima(d, 2, 131_072, maxima_width=4064)),
    "k_1024": ("needs k in", lambda d: _with_maxima(d, 2, 131_072, k=1024)),
    "width_not_block_multiple": ("needs k in", lambda d: _with_maxima(d, 2, 131_088)),
    "width_of_2048_blocks": ("needs k in", lambda d: _with_maxima(d, 2, 65_536)),
    "width_past_largest": ("needs k in", lambda d: _with_maxima(d, 2, 2_097_184)),
}


@pytest.mark.parametrize("case", REJECTED)
def test_two_level_rejects(device, expect_error, case):
    message, call = REJECTED[case]
    with expect_error(RuntimeError, message):
        call(device)


def test_two_level_k_below_2048(device):
    """k in (1024, 2048) runs the two-level program, which keeps 2048 blocks and returns the first k ranks."""
    rows, width, n, k = 2, 131_072, 100_000, 1536
    torch_input = generate("iid", rows, width, 8, n=n)
    out = _topk(device, torch_input, k=k, valid_length=n)
    _check_rows(torch_input, _indices(out, rows, k), n, range(rows), k)


@pytest.mark.parametrize("rows", [100, 90])
def test_two_level_cores_with_several_rows(device, rows):
    """Several rows per core on 27 cores. 100 rows: 19 left over after three rounds, too many to pair, so four whole
    rows on some cores. 90 rows: 9 split rows on 9 pairs before three whole rows each; the first core of a pair joins
    its split row between its first whole row's stages."""
    width, n = 131_072, 120_000
    torch_input = generate("iid", rows, width, 17, n=n)
    out = _topk(device, torch_input, valid_length=n, sub_core_grids=_grid(device, 3))
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


def test_two_level_program_cache_keys_and_rebinding(device):
    """Widths sharing everything else get their own programs (the block flags and the maxima pitch follow the width);
    row counts of the same class share one. On a hit the program takes up the new input, output and maxima buffers:
    every call's tensors stay allocated, so a hit's addresses differ from those of the call that created its
    program."""
    device.clear_program_cache()
    kept = []
    for rows, width, n in (
        (2, 70_016, 70_000),
        (2, 131_072, 131_072),
        (2, 70_016, 65_000),
        (2, 131_072, 100_000),
        (3, 70_016, 70_000),
    ):
        torch_input = generate("iid", rows, width, n % 997, n=n)
        tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
        maxima = _maxima(device, torch_input)
        out = ttnn.experimental.topk_large_indices(
            tt_input, k=K, valid_length=n, block_max_tensor=maxima, sub_core_grids=_grid(device, 6, rows=1)
        )
        kept.append((tt_input, maxima, out))
        _check_rows(torch_input, _indices(out, rows), n, range(rows))
    assert device.num_program_cache_entries() == 2
    for created, hit in ((kept[0], kept[2]), (kept[1], kept[3]), (kept[0], kept[4])):
        for a, b in zip(created, hit):
            assert a.buffer_address() != b.buffer_address()


def test_two_level_largest_width(device):
    """The largest width, 2,097,152, searched whole: 32 maxima chunks, the largest block flags, and a winner in the
    last key."""
    rows, width = 2, 2_097_152
    n = width
    torch_input = generate("iid", rows, width, 12, n=n)
    torch_input[:, width - 1] = 100.0
    out = _topk(device, torch_input, valid_length=n)
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


@pytest.mark.parametrize("winning_blocks", [2047, 2049, 8192])
def test_two_level_winning_block_count_at_the_limit(device, winning_blocks):
    """The top value sits in exactly `winning_blocks` blocks: one fewer and one more than the 2048 blocks selected,
    and every block of the row."""
    rows, width = 2, 262_144
    torch_input = torch.full((rows, width), -2.0, dtype=torch.bfloat16)
    blocks = torch.randperm(width // BLOCK, generator=torch.Generator().manual_seed(winning_blocks))[:winning_blocks]
    torch_input[:, blocks * BLOCK + 7] = 3.0
    torch_input[:, 1::64] = torch.maximum(torch_input[:, 1::64], torch.tensor(1.0, dtype=torch.bfloat16))
    out = _topk(device, torch_input, valid_length=width)
    _check_rows(torch_input, _indices(out, rows), width, range(rows))


@pytest.mark.parametrize("offset", [-1, 0])
def test_two_level_cutover_scalar_and_metadata_bounds(device, offset):
    """Lengths either side of a cutover: a scalar bound and a metadata bound (an offset length capped by a valid end)
    return the same ordered indices, run after run."""
    rows, width, meta_offset, columns, cutover = 160, 262_144, 160, 12, 98_304
    n = cutover + offset
    torch_input = generate("ties64", rows, width, 14, n=n)
    tt_input = _dev(torch_input.reshape(1, 1, rows, width), device)
    maxima = _maxima(device, torch_input)
    results = []
    for bound in (
        {"valid_length": n},
        {
            "valid_length_tensor": _scalar(device, n - meta_offset),
            "valid_length_offset": meta_offset,
            "valid_end_tensor": _scalar(device, n),
        },
        {"valid_length": n},
    ):
        out = ttnn.experimental.topk_large_indices(
            tt_input,
            k=K,
            **bound,
            block_max_tensor=maxima,
            two_level_cutover=cutover,
            sub_core_grids=_grid(device, columns),
        )
        results.append(_indices(out, rows))
    assert torch.equal(results[0], results[1]), "scalar and metadata bounds returned different ordered indices"
    assert torch.equal(results[0], results[2]), "a repeated call returned different ordered indices"
    _check_rows(torch_input, results[0], n, _edge_rows(rows, columns))


@pytest.mark.parametrize(
    "n,columns,noc",
    [(1_048_576, 12, ttnn.NOC.NOC_0), (524_304, 11, ttnn.NOC.NOC_1)],
    ids=["1M-108", "524304-99-noc1"],
)
def test_two_level_long_rows(device, n, columns, noc):
    """The production long rows on the 108- and 99-core top-k grids, one a length 16 past a block boundary read over
    NoC 1."""
    rows, width = 160, 1_049_600
    torch_input = generate("iid", rows, width, 16, n=n)
    out = _topk(
        device,
        torch_input,
        valid_length_tensor=_scalar(device, n),
        sub_core_grids=_grid(device, columns),
        dram_read_noc=noc,
    )
    # On the 108-core grid the edge rows include the first and last split rows, 108 and 159.
    _check_rows(torch_input, _indices(out, rows), n, _edge_rows(rows, columns))


@pytest.mark.parametrize("rows,n", [(3, 1_500), (3, 3_000), (3, 9_000), (160, 3_000), (160, 5_000), (160, 65_537)])
def test_two_level_program_short_single_level_rows(device, rows, n):
    """Single-level fallback with short rows, a mid-block split, or a one-chunk half in block two."""
    # At 160 rows a core can process whole rows before its split half. With three chunks the
    # receiver handles one chunk while the sender processes two starting inside the block.
    width = 131_072
    torch_input = generate("iid", rows, width, 15, n=n)
    # Make the final position a required winner, including the first key of the second 32-chunk block.
    torch_input[:, n - 1] = 1000.0
    out = _topk(device, torch_input, valid_length=n, two_level_cutover=FORCE_SINGLE_LEVEL)
    _check_rows(torch_input, _indices(out, rows), n, range(rows))


# Host-only checks of the exact top-k check (no device).


def test_oracle_accepts_ties_neginf_and_short_rows():
    """Any order of tied keys, a sentinel per slot past the keys above -inf, and rows shorter than k."""
    row = torch.tensor([1.0, 3.0, 3.0, float("-inf"), 2.0, 3.0], dtype=torch.bfloat16)
    assert_topk_exact(row, [5, 1, 2, 4, 0, 0xFFFFFFFF], 6, k=6)
    assert_topk_exact(row, [2, 1, 4, 0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF], 5, k=8)


@pytest.mark.parametrize(
    "indices,message",
    [
        ([5, 1, 4, 2], "values differ"),  # a smaller key in place of a tied top key
        ([5, 1, 1, 4], "duplicate indices"),
        ([5, 1, 2, 6], "outside"),
        ([5, 1, 2, 4, 0, 3], "sentinels"),  # the -inf key where its sentinel belongs
    ],
)
def test_oracle_rejects_a_wrong_answer(expect_error, indices, message):
    row = torch.tensor([1.0, 3.0, 3.0, float("-inf"), 2.0, 3.0], dtype=torch.bfloat16)
    with expect_error(AssertionError, message):
        assert_topk_exact(row, indices, 6, k=len(indices))


# Per-row valid_length_tensor: one UINT32 length per input row, shape [1, 1, 1, rows], row r uses element r.
def _make_per_row_length_metadata(device, lengths: list[int]) -> ttnn.Tensor:
    tensor = torch.tensor(lengths, dtype=torch.int64).reshape(1, 1, 1, len(lengths))
    return ttnn.from_torch(
        tensor, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


@pytest.mark.parametrize("offset", [0, 32], ids=["off0", "off32"])
@pytest.mark.parametrize("num_rows", [2, 8, 32])
@pytest.mark.parametrize("k", [512, 1024])
def test_topk_large_indices_per_row_valid_length_matches_torch(device, k, num_rows, offset):
    n = 32768
    generator = torch.Generator().manual_seed(1234 + num_rows + offset)
    torch_input = torch.randn((num_rows, n), generator=generator).to(torch.bfloat16)
    # The tensor holds len, the op searches [0, len + offset); len + offset stays within the row.
    lengths = torch.randint(k, n - 32 + 1, (num_rows,), generator=generator).tolist()

    tt_indices = ttnn.experimental.topk_large_indices(
        _to_device(torch_input, device),
        k=k,
        valid_length_tensor=_make_per_row_length_metadata(device, lengths),
        valid_length_offset=offset,
    )
    _assert_index_metadata(tt_indices, [num_rows, k])
    indices = ttnn.to_torch(tt_indices, dtype=torch.uint32).to(torch.int64).reshape(num_rows, k)
    # Random data has ties, so compare the values gathered by the returned indices, not the indices.
    for row, length in enumerate(lengths):
        bound = length + offset
        row_indices = indices[row]
        assert row_indices.min() >= 0
        assert row_indices.max() < bound, f"row {row} returned an index outside its valid prefix [0, {bound})"
        assert row_indices.unique().numel() == k
        prefix = torch_input[row, :bound].float()
        ref_values, _ = torch.topk(prefix, k, dim=-1, largest=True, sorted=True)
        actual_values = torch.gather(prefix, dim=-1, index=row_indices)
        assert_equal(actual_values, ref_values)


def _assert_prefix_topk(torch_input, indices, lengths, k, offset=0, what=""):
    """Each row's indices lie in [0, length + offset), are distinct, and gather the torch top-k values."""
    for row, length in enumerate(lengths):
        bound = length + offset
        row_indices = indices[row]
        assert row_indices.min() >= 0, f"{what} row {row}: negative index"
        assert row_indices.max() < bound, f"{what} row {row} returned an index outside its valid prefix [0, {bound})"
        assert row_indices.unique().numel() == k, f"{what} row {row}: indices are not distinct"
        prefix = torch_input[row, :bound].float()
        ref_values, _ = torch.topk(prefix, k, dim=-1, largest=True, sorted=True)
        assert_equal(torch.gather(prefix, dim=-1, index=row_indices), ref_values)


def _per_row_host(lengths: list[int]) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor(lengths, dtype=torch.int64).reshape(1, 1, 1, len(lengths)),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )


def test_topk_large_indices_scalar_per_row_scalar_cache_transitions(device):
    """scalar A -> per-row B (unequal) -> scalar C (a NEW buffer, a different value). Each call matches torch, and
    call 3 reuses the program call 1 built. The program hash does not distinguish a one-element length tensor from a
    per-row one (the row count is a runtime property), so call 2 reuses it as well."""
    num_rows, n, k = 8, 32768, 512
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    generator = torch.Generator().manual_seed(77)
    torch_input = torch.randn((num_rows, n), generator=generator).to(torch.bfloat16)
    tt_input = _to_device(torch_input, device)

    def run(length_tensor):
        out = ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=length_tensor)
        return ttnn.to_torch(out, dtype=torch.uint32).to(torch.int64).reshape(num_rows, k)

    len_a, len_c = 20000, 9000
    row_lengths = [600, 5000, 32000, 1024, 12345, 700, 32768 - 32, 2222]
    assert len(set(row_lengths)) == num_rows

    entries = []
    _assert_prefix_topk(
        torch_input, run(_make_valid_length_metadata(device, len_a)), [len_a] * num_rows, k, what="call1"
    )
    entries.append(device.num_program_cache_entries())
    _assert_prefix_topk(
        torch_input, run(_make_per_row_length_metadata(device, row_lengths)), row_lengths, k, what="call2"
    )
    entries.append(device.num_program_cache_entries())
    _assert_prefix_topk(
        torch_input, run(_make_valid_length_metadata(device, len_c)), [len_c] * num_rows, k, what="call3"
    )
    entries.append(device.num_program_cache_entries())
    logger.info(f"program cache entries after scalar / per-row / scalar calls: {entries}")

    assert entries[2] == entries[0], f"call 3 (new scalar buffer) added program entries: {entries}"
    assert entries[1] == entries[0], f"scalar and per-row lengths hash apart (call 2 added an entry): {entries}"


@pytest.mark.parametrize("k", [512, 1024])
def test_topk_large_indices_per_row_trace_replay_updates_lengths(device, k):
    """A traced call reads its per-row lengths from a persistent device tensor, so overwriting that tensor in place
    must change every row's bound on the next replay."""
    device.enable_program_cache()  # earlier cache tests disable it, and a trace needs a cached program
    num_rows, n = 8, 32768
    generator = torch.Generator().manual_seed(4321 + k)
    torch_input = torch.randn((num_rows, n), generator=generator).to(torch.bfloat16)
    tt_input = _to_device(torch_input, device)

    lengths_first = [k, 5000, 32000, k + 7, 12345, 700 + k, n - 32, 2222 + k]
    lengths_second = [n - 32, k + 1, 9000, 20000, 1500 + k, 31000, k + 100, 4096 + k]
    assert all(k <= v <= n - 32 for v in lengths_first + lengths_second)
    assert all(a != b for a, b in zip(lengths_first, lengths_second))

    persistent = _make_per_row_length_metadata(device, lengths_first)
    ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=persistent)  # warm up (compile)
    ttnn.synchronize_device(device)

    trace_id = None
    trace_capture_ended = False
    try:
        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        traced_output = ttnn.experimental.topk_large_indices(tt_input, k=k, valid_length_tensor=persistent)
        ttnn.end_trace_capture(device, trace_id, cq_id=0)
        trace_capture_ended = True
        ttnn.synchronize_device(device)

        for step, lengths in enumerate([lengths_first, lengths_second, lengths_first]):
            ttnn.copy_host_to_device_tensor(_per_row_host(lengths), persistent)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            indices = ttnn.to_torch(traced_output, dtype=torch.uint32).to(torch.int64).reshape(num_rows, k)
            _assert_prefix_topk(torch_input, indices, lengths, k, what=f"replay {step}")
    finally:
        if trace_id is not None:
            try:
                if not trace_capture_ended:
                    ttnn.end_trace_capture(device, trace_id, cq_id=0)
            finally:
                ttnn.release_trace(device, trace_id)


def test_topk_large_indices_per_row_valid_length_rejects_block_max_tensor(device, expect_error):
    num_rows, n = 2, 32768
    torch_input = torch.randn((num_rows, n)).to(torch.bfloat16)
    with expect_error(RuntimeError, "single-level path only"):
        ttnn.experimental.topk_large_indices(
            _dev(torch_input.reshape(1, 1, num_rows, n), device),
            k=512,
            valid_length_tensor=_make_per_row_length_metadata(device, [1024, 2048]),
            block_max_tensor=_maxima(device, torch_input),
        )

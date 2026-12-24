# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import math
import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole, skip_for_slow_dispatch


def _rel_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    actual_fp64 = actual.to(torch.float64)
    reference_fp64 = reference.to(torch.float64)
    ref_norm = torch.linalg.norm(reference_fp64).item()
    diff_norm = torch.linalg.norm(actual_fp64 - reference_fp64).item()
    return diff_norm / max(ref_norm, 1e-30)


def _max_abs(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return (actual.to(torch.float64) - reference.to(torch.float64)).abs().max().item()


def _ref_fp64_matmul(
    input_tensor: torch.Tensor,
    weight_tensor: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    result = torch.matmul(input_tensor.to(torch.float64), weight_tensor.to(torch.float64))
    if bias is not None:
        result = result + bias.to(torch.float64)
    if activation == "gelu":
        result = torch.nn.functional.gelu(result, approximate="none")
    if residual is not None:
        result = result + residual.to(torch.float64)
    return result


def _to_tt_fp32(tensor: torch.Tensor, device) -> ttnn.Tensor:
    return ttnn.from_torch(tensor.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "shape,num_slices_b",
    [
        ((64, 64), 6),
        ((256, 512), 6),
        ((512, 256), 5),
        ((73, 100), 6),  # non-tile-aligned K and N
        ((2, 3, 128, 96), 6),  # batched 4D
        ((4608, 64), 6),  # tall K (k_tiles = 144, multi-chunk CB wraparound across cores)
    ],
)
def test_ozaki_slice_weight_reconstruction(device, shape, num_slices_b):
    torch.manual_seed(42)
    weight = torch.randn(*shape, dtype=torch.float32) * 3.0
    # Inject a zero column and a very small column to test power-of-2 scale edge cases.
    weight[..., 0] = 0.0
    weight[..., 1] = weight[..., 1] * 1e-12

    weight_tt = _to_tt_fp32(weight, device)
    sliced_weight_tt = ttnn.experimental.ozaki_slice_weight(weight_tt, num_slices_b=num_slices_b)
    assert sliced_weight_tt.dtype == ttnn.bfloat16

    K = shape[-2]
    N = shape[-1]
    k_tiles = math.ceil(K / 32)
    expected_shape = list(shape[:-2]) + [num_slices_b * k_tiles * 32, N]
    assert list(sliced_weight_tt.shape) == expected_shape

    sliced_weight = ttnn.to_torch(sliced_weight_tt).to(torch.float64)
    sliced_weight = sliced_weight.reshape(*shape[:-2], num_slices_b, k_tiles * 32, N)
    reconstructed = sliced_weight.sum(dim=-3)[..., :K, :]

    rel_l2_err = _rel_l2(reconstructed, weight)
    # 6 x 5-bit slices = 30 bits (> FP32 24-bit significand); 5 x 5-bit = 25 bits.
    tolerance = 2e-7 if num_slices_b >= 6 else 5e-7
    assert rel_l2_err < tolerance, f"slice reconstruction rel L2 {rel_l2_err:.3e} >= {tolerance}"
    assert torch.all(reconstructed[..., 0] == 0.0)


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "M,K,N,presliced",
    [
        (32, 32, 32, True),
        (64, 128, 96, True),
        (64, 128, 96, False),  # dynamic FP32 B auto-sliced on device
        (73, 100, 130, True),  # non-tile-aligned M, K, N
        (73, 100, 130, False),
        (256, 256, 512, True),  # L1 resident + KSPLIT candidate
        (256, 512, 256, True),
        (128, 192, 128, True),  # non-multiple-of-4 k_tiles (k_tiles=6) on L1-resident path
        (512, 512, 512, True),
        (128, 2048, 256, True),  # large K -> streaming path with multi-K accumulation
        (1024, 1024, 1024, True),  # large square -> streaming path
        (2048, 2048, 2048, True),  # streaming path with k_block_tiles % 4 != 0 + hardware FP32 L1-acc
    ],
)
def test_ozaki_matmul_accuracy(device, M, K, N, presliced):
    torch.manual_seed(123)
    input_tensor = torch.randn(M, K, dtype=torch.float32)
    weight_tensor = torch.randn(K, N, dtype=torch.float32)
    reference = _ref_fp64_matmul(input_tensor, weight_tensor)

    input_tt = _to_tt_fp32(input_tensor, device)
    weight_tt = _to_tt_fp32(weight_tensor, device)
    weight_arg_tt = ttnn.experimental.ozaki_slice_weight(weight_tt) if presliced else weight_tt

    output_tt = ttnn.experimental.ozaki_matmul(input_tt, weight_arg_tt)
    output = ttnn.to_torch(output_tt)

    assert list(output.shape) == [M, N]
    rel_l2_err = _rel_l2(output, reference)
    cpu_fp32_err = _rel_l2(torch.matmul(input_tensor, weight_tensor), reference)
    # Default 4x6 (thr=28, 16 pairs) achieves ~5e-8 rel L2 vs FP64 (comparable to or better than CPU FP32).
    assert (
        rel_l2_err < 2.5e-7
    ), f"M={M},K={K},N={N},presliced={presliced}: rel_l2={rel_l2_err:.3e} (cpu_fp32={cpu_fp32_err:.3e})"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "M,K,N,bias_kind,activation,has_residual",
    [
        (256, 256, 512, "1d", None, False),
        (256, 256, 512, "1row", "gelu", False),  # exercises LINOVL pack-thread GELU
        (256, 256, 512, "32row", "gelu", False),
        (256, 256, 512, "1row", None, True),
        (256, 256, 512, "1row", "gelu", True),
        (256, 256, 512, None, "gelu", False),  # LINOVL without bias
        (64, 128, 96, "1row", "gelu", False),  # small n_tiles -> non-LINOVL GELU
        (128, 2048, 256, "1row", "gelu", True),  # streaming path with bias + gelu + residual
        (128, 2048, 256, "1d", "gelu", False),  # streaming path with 1D bias + gelu
    ],
)
def test_ozaki_matmul_fused_epilogues(device, M, K, N, bias_kind, activation, has_residual):
    torch.manual_seed(7)
    input_tensor = torch.randn(M, K, dtype=torch.float32) * 0.25
    weight_tensor = torch.randn(K, N, dtype=torch.float32) * 0.25
    bias = None
    bias_ref = None
    if bias_kind == "1d":
        bias = torch.randn(N, dtype=torch.float32)
        bias_ref = bias
    elif bias_kind == "1row":
        bias = torch.randn(1, N, dtype=torch.float32)
        bias_ref = bias
    elif bias_kind == "32row":
        bias_row = torch.randn(1, N, dtype=torch.float32)
        bias = bias_row.expand(32, N).contiguous()
        bias_ref = bias_row

    residual = torch.randn(M, N, dtype=torch.float32) if has_residual else None
    reference = _ref_fp64_matmul(input_tensor, weight_tensor, bias=bias_ref, residual=residual, activation=activation)

    input_tt = _to_tt_fp32(input_tensor, device)
    sliced_weight_tt = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(weight_tensor, device))
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None
    residual_tt = _to_tt_fp32(residual, device) if residual is not None else None

    output_tt = ttnn.experimental.ozaki_matmul(
        input_tt,
        sliced_weight_tt,
        bias_tensor=bias_tt,
        residual_tensor=residual_tt,
        activation=activation,
    )
    output = ttnn.to_torch(output_tt)
    rel_l2_err = _rel_l2(output, reference)
    assert rel_l2_err < 3e-7, f"epilogue ({bias_kind}, {activation}, residual={has_residual}): rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "input_shape,weight_shape,bias_shape",
    [
        ((4, 64, 128), (128, 96), (1, 96)),  # batch_b == 1 -> L1 resident path
        ((2, 3, 64, 128), (1, 1, 128, 96), (1, 1, 1, 96)),  # 4D broadcast B=1
        ((4, 64, 128), (4, 128, 96), None),  # batched B -> L1-resident per-batch partition
        ((2, 3, 64, 128), (2, 1, 128, 96), (1, 3, 1, 96)),  # N-D broadcast A, B, and bias
        ((1, 3, 70, 100), (2, 1, 100, 80), None),  # asymmetric broadcast + non-32 dims
        ((1, 8, 512, 32), (32, 512), (1, 8, 1, 512)),  # 4D batched bias on L1-resident path
        ((1, 8, 512, 512), (1, 8, 512, 32), None),  # 4D batched weight on L1-resident path
        ((1, 8, 256, 256), (1, 8, 256, 512), (1, 8, 1, 512)),  # batched B + bias + KSPLIT on L1-resident
        ((1, 1, 128, 128), (1, 8, 128, 96), (1, 8, 1, 96)),  # broadcast A with batched B + bias on L1-resident
    ],
)
def test_ozaki_matmul_batched_broadcast(device, input_shape, weight_shape, bias_shape):
    torch.manual_seed(99)
    input_tensor = torch.randn(*input_shape, dtype=torch.float32) * 0.5
    weight_tensor = torch.randn(*weight_shape, dtype=torch.float32) * 0.5
    bias = torch.randn(*bias_shape, dtype=torch.float32) if bias_shape is not None else None
    reference = _ref_fp64_matmul(input_tensor, weight_tensor, bias=bias)

    input_tt = _to_tt_fp32(input_tensor, device)
    sliced_weight_tt = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(weight_tensor, device))
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None

    output_tt = ttnn.experimental.ozaki_matmul(input_tt, sliced_weight_tt, bias_tensor=bias_tt)
    output = ttnn.to_torch(output_tt)
    assert list(output.shape) == list(reference.shape)
    rel_l2_err = _rel_l2(output, reference)
    assert rel_l2_err < 3e-7, f"batched {input_shape} @ {weight_shape}: rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
def test_ozaki_matmul_batched_l1_resident_with_residual_and_gelu(device):
    # Exercises per-batch L1-resident partition with broadcast A, batched B, batched bias, GELU, and residual.
    torch.manual_seed(199)
    input_tensor = torch.randn(1, 1, 128, 128, dtype=torch.float32) * 0.25
    weight_tensor = torch.randn(1, 8, 128, 96, dtype=torch.float32) * 0.25
    bias = torch.randn(1, 8, 1, 96, dtype=torch.float32) * 0.1
    residual = torch.randn(1, 8, 128, 96, dtype=torch.float32) * 0.1
    reference = _ref_fp64_matmul(input_tensor, weight_tensor, bias=bias, residual=residual, activation="gelu")

    output_tt = ttnn.experimental.ozaki_matmul(
        _to_tt_fp32(input_tensor, device),
        ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(weight_tensor, device)),
        bias_tensor=_to_tt_fp32(bias, device),
        residual_tensor=_to_tt_fp32(residual, device),
        activation="gelu",
    )
    output = ttnn.to_torch(output_tt)
    assert list(output.shape) == list(reference.shape)
    rel_l2_err = _rel_l2(output, reference)
    assert rel_l2_err < 3e-7, f"batched L1-resident epilogue: rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "num_slices_a,num_slices_b,max_bit_sum,tolerance",
    [
        (4, 6, 28, 2.5e-7),  # default 16 pairs
        (4, 5, 23, 5.0e-7),  # fast 12 pairs
        (4, 6, 35, 2.0e-7),  # higher threshold
    ],
)
def test_ozaki_matmul_slice_configs(device, num_slices_a, num_slices_b, max_bit_sum, tolerance):
    torch.manual_seed(11)
    input_tensor = torch.randn(128, 256, dtype=torch.float32)
    weight_tensor = torch.randn(256, 256, dtype=torch.float32)
    reference = _ref_fp64_matmul(input_tensor, weight_tensor)

    input_tt = _to_tt_fp32(input_tensor, device)
    sliced_weight_tt = ttnn.experimental.ozaki_slice_weight(
        _to_tt_fp32(weight_tensor, device), num_slices_b=num_slices_b
    )
    output_tt = ttnn.experimental.ozaki_matmul(
        input_tt,
        sliced_weight_tt,
        num_slices_a=num_slices_a,
        num_slices_b=num_slices_b,
        max_bit_sum=max_bit_sum,
    )
    rel_l2_err = _rel_l2(ttnn.to_torch(output_tt), reference)
    assert (
        rel_l2_err < tolerance
    ), f"({num_slices_a}x{num_slices_b}, thr={max_bit_sum}): rel_l2={rel_l2_err:.3e} >= {tolerance}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize("M,K,N", [(256, 256, 512), (1024, 1024, 1024)])
def test_ozaki_matmul_program_cache_hit(device, M, K, N):
    torch.manual_seed(55)
    input_first = torch.randn(M, K, dtype=torch.float32) * 0.25
    weight_first = torch.randn(K, N, dtype=torch.float32) * 0.25
    input_second = torch.randn(M, K, dtype=torch.float32) * 0.25
    weight_second = torch.randn(K, N, dtype=torch.float32) * 0.25

    input_first_tt = _to_tt_fp32(input_first, device)
    input_second_tt = _to_tt_fp32(input_second, device)
    sliced_weight_first = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(weight_first, device))
    sliced_weight_second = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(weight_second, device))

    output_first = ttnn.experimental.ozaki_matmul(input_first_tt, sliced_weight_first)
    entries_after_first = device.num_program_cache_entries()

    output_second = ttnn.experimental.ozaki_matmul(input_second_tt, sliced_weight_second)
    assert (
        device.num_program_cache_entries() == entries_after_first
    ), f"expected program cache hit on second call ({entries_after_first} -> {device.num_program_cache_entries()})"

    # Allocate an unrelated L1 tensor (~192 KiB/bank) to shift live allocator L1 occupancy below
    # kMaxStreamingL1BudgetBytes; the selected plan is unchanged so the op must still hit the cache.
    num_l1_banks = device.compute_with_storage_grid_size().x * device.compute_with_storage_grid_size().y
    l1_dummy = ttnn.from_torch(
        torch.zeros(num_l1_banks * 32, 48 * 32, dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    entries_before_third = device.num_program_cache_entries()
    output_third = ttnn.experimental.ozaki_matmul(input_second_tt, sliced_weight_second)
    ttnn.deallocate(l1_dummy)
    assert (
        device.num_program_cache_entries() == entries_before_third
    ), f"expected program cache hit after unrelated L1 alloc ({entries_before_third} -> {device.num_program_cache_entries()})"

    assert _rel_l2(ttnn.to_torch(output_first), _ref_fp64_matmul(input_first, weight_first)) < 2.5e-7
    assert _rel_l2(ttnn.to_torch(output_second), _ref_fp64_matmul(input_second, weight_second)) < 2.5e-7
    assert _rel_l2(ttnn.to_torch(output_third), _ref_fp64_matmul(input_second, weight_second)) < 2.5e-7


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@skip_for_slow_dispatch("trace capture requires fast dispatch")
@pytest.mark.parametrize("device_params", [{"trace_region_size": 1024 * 1024}], indirect=True)
@pytest.mark.parametrize(
    "M,K,N,use_epilogue",
    [
        (256, 256, 512, True),
        (1024, 1024, 1024, False),
        (128, 2048, 256, True),
    ],
)
def test_ozaki_matmul_trace(device, M, K, N, use_epilogue):
    torch.manual_seed(77)
    input_tensor = torch.randn(M, K, dtype=torch.float32) * 0.25
    weight_tensor = torch.randn(K, N, dtype=torch.float32) * 0.25
    bias = torch.randn(1, N, dtype=torch.float32) * 0.1 if use_epilogue else None
    activation = "gelu" if use_epilogue else None
    reference = _ref_fp64_matmul(input_tensor, weight_tensor, bias=bias, activation=activation)

    input_tt = _to_tt_fp32(input_tensor, device)
    sliced_weight_tt = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(weight_tensor, device))
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None

    # Warm up program cache before trace capture.
    _ = ttnn.experimental.ozaki_matmul(input_tt, sliced_weight_tt, bias_tensor=bias_tt, activation=activation)
    ttnn.synchronize_device(device)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    output_tt = ttnn.experimental.ozaki_matmul(input_tt, sliced_weight_tt, bias_tensor=bias_tt, activation=activation)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)

    for _ in range(3):
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    ttnn.release_trace(device, trace_id)

    rel_l2_err = _rel_l2(ttnn.to_torch(output_tt), reference)
    assert rel_l2_err < 3e-7, f"trace ({M},{K},{N},epilogue={use_epilogue}): rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_slice_weight is implemented for Blackhole")
@pytest.mark.parametrize(
    "shape,transpose_b",
    [
        ((128, 64), True),  # 2D aligned transpose_b
        ((70, 100), True),  # 2D non-aligned transpose_b
        ((1, 4, 64, 128), True),  # 4D batched transpose_b
        ((1, 8, 4096, 32), False),  # tall-K batched (4096 x 32)
        ((1, 4, 8192, 32), False),  # very tall-K batched (8192 x 32)
        ((1, 4, 32, 4096), True),  # tall-K batched + transpose_b
    ],
)
def test_ozaki_slice_weight_transpose_and_tall_k(device, shape, transpose_b):
    torch.manual_seed(101)
    weight = torch.randn(*shape, dtype=torch.float32) * 1.5
    num_slices_b = 6

    weight_tt = _to_tt_fp32(weight, device)
    sliced_tt = ttnn.experimental.ozaki_slice_weight(weight_tt, num_slices_b=num_slices_b, transpose_b=transpose_b)
    sliced = ttnn.to_torch(sliced_tt)

    weight_logical = weight.transpose(-2, -1) if transpose_b else weight
    K, N = weight_logical.shape[-2], weight_logical.shape[-1]
    k_padded = ((K + 31) // 32) * 32
    expected_shape = list(weight_logical.shape[:-2]) + [num_slices_b * k_padded, N]
    assert list(sliced.shape) == expected_shape

    reconstructed = (
        sliced.float().reshape(*weight_logical.shape[:-2], num_slices_b, k_padded, N).sum(dim=-3)[..., :K, :]
    )
    rel_l2_err = _rel_l2(reconstructed, weight_logical)
    assert rel_l2_err < 1e-6, f"slice_weight {shape} transpose_b={transpose_b}: rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_slice_weight is implemented for Blackhole")
def test_ozaki_slice_weight_subgrid_cb_wraparound(device):
    # Exercises single-pass per-tile slicing on a 2-core subgrid with 417 tiles
    # (uneven tile distribution across cores + multiple 32-page input CB wraparounds).
    torch.manual_seed(102)
    weight = torch.randn(1, 1, 32 * 417, 32, dtype=torch.float32) * 1.5
    sub_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    weight_tt = _to_tt_fp32(weight, device)
    sliced_tt = ttnn.experimental.ozaki_slice_weight(weight_tt, num_slices_b=6, sub_core_grids=sub_grid)
    sliced = ttnn.to_torch(sliced_tt)

    assert torch.isfinite(sliced).all()
    reconstructed = sliced.float().reshape(1, 1, 6, 32 * 417, 32).sum(dim=-3)
    rel_l2_err = _rel_l2(reconstructed, weight)
    assert rel_l2_err < 1e-6, f"subgrid cb wraparound: rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "batch_shape,M,K,N,transpose_a,transpose_b,use_epilogue",
    [
        ((), 128, 256, 64, True, False, False),  # 2D transpose_a
        ((), 64, 128, 96, False, True, False),  # 2D transpose_b (dynamic FP32 B)
        ((), 96, 160, 64, True, True, False),  # 2D transpose_a + transpose_b
        ((), 70, 100, 50, True, True, True),  # non-aligned + both transposes + epilogue
        ((1, 8), 64, 128, 64, False, True, False),  # attention Q @ K^T pattern
        ((1, 8), 64, 256, 32, True, False, True),  # batched transpose_a + epilogue
    ],
)
def test_ozaki_matmul_transpose(device, batch_shape, M, K, N, transpose_a, transpose_b, use_epilogue):
    torch.manual_seed(202)
    a_shape = batch_shape + ((K, M) if transpose_a else (M, K))
    b_shape = batch_shape + ((N, K) if transpose_b else (K, N))

    input_tensor = torch.randn(*a_shape, dtype=torch.float32) * 0.25
    weight_tensor = torch.randn(*b_shape, dtype=torch.float32) * 0.25
    bias = torch.randn(1, N, dtype=torch.float32) * 0.1 if use_epilogue else None
    residual = torch.randn(*batch_shape, M, N, dtype=torch.float32) * 0.1 if use_epilogue else None
    activation = "gelu" if use_epilogue else None

    a_logical = input_tensor.transpose(-2, -1) if transpose_a else input_tensor
    b_logical = weight_tensor.transpose(-2, -1) if transpose_b else weight_tensor
    reference = _ref_fp64_matmul(a_logical, b_logical, bias=bias, residual=residual, activation=activation)

    input_tt = _to_tt_fp32(input_tensor, device)
    weight_tt = _to_tt_fp32(weight_tensor, device)
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None
    residual_tt = _to_tt_fp32(residual, device) if residual is not None else None

    output_tt = ttnn.experimental.ozaki_matmul(
        input_tt,
        weight_tt,
        bias_tensor=bias_tt,
        residual_tensor=residual_tt,
        activation=activation,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
    )
    output = ttnn.to_torch(output_tt)
    assert list(output.shape) == list(reference.shape)
    rel_l2_err = _rel_l2(output, reference)
    assert (
        rel_l2_err < 3e-7
    ), f"transpose ({batch_shape},{M},{K},{N},ta={transpose_a},tb={transpose_b},ep={use_epilogue}): {rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "batch_shape,M,K,N,transpose_a,use_epilogue",
    [
        ((1, 8), 512, 4096, 32, True, False),  # Transolver slice_agg pattern (split-K + transpose_a)
        ((1, 8), 128, 4096, 32, False, False),  # Tall-K batched split-K without transpose
        ((1, 8), 64, 4096, 64, True, True),  # Split-K + transpose_a + fused bias/gelu/residual
        ((1, 4), 256, 8192, 32, True, False),  # Deeper K split-K (256 k_tiles)
    ],
)
def test_ozaki_matmul_splitk(device, batch_shape, M, K, N, transpose_a, use_epilogue):
    torch.manual_seed(303)
    a_shape = batch_shape + ((K, M) if transpose_a else (M, K))
    b_shape = batch_shape + (K, N)

    input_tensor = torch.randn(*a_shape, dtype=torch.float32) * 0.1
    weight_tensor = torch.randn(*b_shape, dtype=torch.float32) * 0.1
    bias = torch.randn(1, N, dtype=torch.float32) * 0.1 if use_epilogue else None
    residual = torch.randn(*batch_shape, M, N, dtype=torch.float32) * 0.1 if use_epilogue else None
    activation = "gelu" if use_epilogue else None

    a_logical = input_tensor.transpose(-2, -1) if transpose_a else input_tensor
    reference = _ref_fp64_matmul(a_logical, weight_tensor, bias=bias, residual=residual, activation=activation)

    input_tt = _to_tt_fp32(input_tensor, device)
    weight_tt = _to_tt_fp32(weight_tensor, device)
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None
    residual_tt = _to_tt_fp32(residual, device) if residual is not None else None

    output_tt = ttnn.experimental.ozaki_matmul(
        input_tt,
        weight_tt,
        bias_tensor=bias_tt,
        residual_tensor=residual_tt,
        activation=activation,
        transpose_a=transpose_a,
    )
    output = ttnn.to_torch(output_tt)
    assert list(output.shape) == list(reference.shape)
    rel_l2_err = _rel_l2(output, reference)
    assert (
        rel_l2_err < 3e-7
    ), f"splitk ({batch_shape},{M},{K},{N},ta={transpose_a},ep={use_epilogue}): rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@skip_for_slow_dispatch("trace capture requires fast dispatch")
@pytest.mark.parametrize("device_params", [{"trace_region_size": 1024 * 1024}], indirect=True)
@pytest.mark.parametrize("use_epilogue", [False, True])
def test_ozaki_matmul_splitk_trace(device, use_epilogue):
    torch.manual_seed(404)
    batch_shape, M, K, N = (1, 8), 128, 4096, 32
    input_tensor = torch.randn(*batch_shape, K, M, dtype=torch.float32) * 0.1
    weight_tensor = torch.randn(*batch_shape, K, N, dtype=torch.float32) * 0.1
    bias = torch.randn(1, N, dtype=torch.float32) * 0.1 if use_epilogue else None
    activation = "gelu" if use_epilogue else None

    reference = _ref_fp64_matmul(input_tensor.transpose(-2, -1), weight_tensor, bias=bias, activation=activation)

    input_tt = _to_tt_fp32(input_tensor, device)
    weight_tt = _to_tt_fp32(weight_tensor, device)
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None

    # Warm up program cache for ozaki_slice_weight and split-K ozaki_matmul.
    _ = ttnn.experimental.ozaki_matmul(
        input_tt, weight_tt, bias_tensor=bias_tt, activation=activation, transpose_a=True
    )
    ttnn.synchronize_device(device)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    output_tt = ttnn.experimental.ozaki_matmul(
        input_tt, weight_tt, bias_tensor=bias_tt, activation=activation, transpose_a=True
    )
    ttnn.end_trace_capture(device, trace_id, cq_id=0)

    for _ in range(5):
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    ttnn.release_trace(device, trace_id)

    rel_l2_err = _rel_l2(ttnn.to_torch(output_tt), reference)
    assert rel_l2_err < 3e-7, f"splitk trace (epilogue={use_epilogue}): rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "batch_shape,M,K,N,epilogue_kind",
    [
        ((1, 8), 160, 32, 64, "bias_only"),  # m_tiles=5 (non-mult-of-4), k_tiles=1 -> DEST[4..7] bias cache
        ((1, 8), 224, 32, 128, "bias_only"),  # m_tiles=7, k_tiles=1 -> m_block_tiles > 1 + bias cache
        ((1, 8), 512, 32, 256, "bias_only"),  # Transolver slice_proj_mm pattern
        ((1, 8), 160, 64, 32, "none"),  # n_tiles=1 (deslice pattern), non-mult-of-4 m_tiles
        ((1, 8), 224, 96, 32, "full"),  # n_tiles=1 + bias + residual + gelu
        ((1, 8), 200, 32, 100, "full"),  # Unaligned M/N with m_block_tiles > 1 + full epilogue
    ],
)
def test_ozaki_matmul_l1_resident_multirow(device, batch_shape, M, K, N, epilogue_kind):
    torch.manual_seed(505)
    input_tensor = torch.randn(*batch_shape, M, K, dtype=torch.float32) * 0.1
    weight_tensor = torch.randn(*batch_shape, K, N, dtype=torch.float32) * 0.1
    bias = torch.randn(1, N, dtype=torch.float32) * 0.1 if epilogue_kind in ("bias_only", "full") else None
    residual = torch.randn(*batch_shape, M, N, dtype=torch.float32) * 0.1 if epilogue_kind == "full" else None
    activation = "gelu" if epilogue_kind == "full" else None

    reference = _ref_fp64_matmul(input_tensor, weight_tensor, bias=bias, residual=residual, activation=activation)

    input_tt = _to_tt_fp32(input_tensor, device)
    weight_tt = _to_tt_fp32(weight_tensor, device)
    sliced_b = ttnn.experimental.ozaki_slice_weight(weight_tt)
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None
    residual_tt = _to_tt_fp32(residual, device) if residual is not None else None

    output_tt = ttnn.experimental.ozaki_matmul(
        input_tt,
        sliced_b,
        bias_tensor=bias_tt,
        residual_tensor=residual_tt,
        activation=activation,
        b_is_presliced=True,
    )
    output = ttnn.to_torch(output_tt)
    assert list(output.shape) == list(reference.shape)
    rel_l2_err = _rel_l2(output, reference)
    assert rel_l2_err < 3e-7, f"l1_multirow ({batch_shape},{M},{K},{N},{epilogue_kind}): rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "batch_shape,M,K,N,transpose_a,transpose_b,use_epilogue",
    [
        ((1, 8), 256, 4096, 32, True, False, False),  # Split-K + transpose_a + inline B slicing
        ((1, 8), 64, 4096, 64, True, True, True),  # Split-K + transpose_a + transpose_b + epilogue
        ((), 512, 2048, 256, False, False, False),  # Non-transposed streaming (L1 infeasible) + inline B slicing
        ((), 256, 2048, 256, False, True, True),  # Non-transposed streaming + transpose_b + epilogue
        ((1, 4), 100, 1500, 70, True, True, True),  # Unaligned M/K/N + transpose_a + transpose_b + inline B
    ],
)
def test_ozaki_matmul_inline_slice_b(device, batch_shape, M, K, N, transpose_a, transpose_b, use_epilogue):
    torch.manual_seed(606)
    a_shape = batch_shape + ((K, M) if transpose_a else (M, K))
    b_shape = batch_shape + ((N, K) if transpose_b else (K, N))

    input_tensor = torch.randn(*a_shape, dtype=torch.float32) * 0.1
    weight_tensor = torch.randn(*b_shape, dtype=torch.float32) * 0.1
    bias = torch.randn(1, N, dtype=torch.float32) * 0.1 if use_epilogue else None
    residual = torch.randn(*batch_shape, M, N, dtype=torch.float32) * 0.1 if use_epilogue else None
    activation = "gelu" if use_epilogue else None

    a_logical = input_tensor.transpose(-2, -1) if transpose_a else input_tensor
    b_logical = weight_tensor.transpose(-2, -1) if transpose_b else weight_tensor
    reference = _ref_fp64_matmul(a_logical, b_logical, bias=bias, residual=residual, activation=activation)

    input_tt = _to_tt_fp32(input_tensor, device)
    weight_tt = _to_tt_fp32(weight_tensor, device)
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None
    residual_tt = _to_tt_fp32(residual, device) if residual is not None else None

    # Raw FP32 B -> fused INLINE_SLICE_B path in streaming ozaki_matmul
    output_inline_tt = ttnn.experimental.ozaki_matmul(
        input_tt,
        weight_tt,
        bias_tensor=bias_tt,
        residual_tensor=residual_tt,
        activation=activation,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        b_is_presliced=False,
    )
    output_inline = ttnn.to_torch(output_inline_tt)
    assert list(output_inline.shape) == list(reference.shape)
    rel_l2_err = _rel_l2(output_inline, reference)
    assert (
        rel_l2_err < 3e-7
    ), f"inline_slice_b ({batch_shape},{M},{K},{N},ta={transpose_a},tb={transpose_b},ep={use_epilogue}): {rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "batch_shape,M,K,N,has_bias,has_residual,activation",
    [
        ((1, 8), 544, 512, 32, False, False, None),  # deslice m_block=8 + a_read_rows=1 + odd tail rows
        ((), 544, 512, 256, True, True, None),  # mlp2 col_groups=2 KSPLIT + overlapped residual read
        ((), 544, 256, 512, True, False, "gelu"),  # mlp1 col_groups=2 KSPLIT + LINOVL + m_block=2 + odd tail
        ((), 544, 256, 256, True, True, None),  # out_proj col_groups=1 + m_block=2 + a_read_rows=1 + odd tail
        ((), 544, 256, 512, True, False, None),  # proj_xf col_groups=2 KSPLIT + m_block=2 + bias cache
    ],
)
def test_ozaki_matmul_l1_resident_tier_b_shapes(device, batch_shape, M, K, N, has_bias, has_residual, activation):
    torch.manual_seed(808)
    input_tensor = torch.randn(*batch_shape, M, K, dtype=torch.float32) * 0.1
    weight_tensor = torch.randn(*batch_shape, K, N, dtype=torch.float32) * 0.1
    bias = torch.randn(1, N, dtype=torch.float32) * 0.1 if has_bias else None
    residual = torch.randn(*batch_shape, M, N, dtype=torch.float32) * 0.1 if has_residual else None
    reference = _ref_fp64_matmul(input_tensor, weight_tensor, bias=bias, residual=residual, activation=activation)

    input_tt = _to_tt_fp32(input_tensor, device)
    weight_tt = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(weight_tensor, device))
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None
    residual_tt = _to_tt_fp32(residual, device) if residual is not None else None

    output_tt = ttnn.experimental.ozaki_matmul(
        input_tt,
        weight_tt,
        bias_tensor=bias_tt,
        residual_tensor=residual_tt,
        activation=activation,
        b_is_presliced=True,
    )
    output = ttnn.to_torch(output_tt)
    assert list(output.shape) == list(reference.shape)
    rel_l2_err = _rel_l2(output, reference)
    assert rel_l2_err < 3e-7, f"tier_b ({batch_shape},{M},{K},{N},act={activation}): {rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
def test_ozaki_matmul_l1_output_dynamic_budget(device):
    """Verify free-L1-aware CB budgeting prevents CB/L1 clashes when output is in L1."""
    torch.manual_seed(909)
    input_tensor = torch.randn(1, 8, 4000, 32, dtype=torch.float32) * 0.25
    weight_tensor = torch.randn(32, 512, dtype=torch.float32) * 0.25
    bias = torch.randn(1, 512, dtype=torch.float32) * 0.1
    reference = _ref_fp64_matmul(input_tensor, weight_tensor, bias=bias)

    input_tt = _to_tt_fp32(input_tensor, device)
    weight_tt = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(weight_tensor, device))
    bias_tt = _to_tt_fp32(bias, device)

    output_tt = ttnn.experimental.ozaki_matmul(
        input_tt,
        weight_tt,
        bias_tensor=bias_tt,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    output = ttnn.to_torch(output_tt)
    assert list(output.shape) == list(reference.shape)
    rel_l2_err = _rel_l2(output, reference)
    assert rel_l2_err < 3e-7, f"l1_output_budget rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
def test_ozaki_matmul_validation_mismatched_k_and_tile(device, expect_error):
    """Verify mismatched logical K with matching padded K and non-default tiles are rejected."""
    a_tt = _to_tt_fp32(torch.randn(32, 33, dtype=torch.float32), device)
    b_bad_k_tt = _to_tt_fp32(torch.randn(34, 32, dtype=torch.float32), device)
    with expect_error(RuntimeError, "raw weight K dimension"):
        ttnn.experimental.ozaki_matmul(a_tt, b_bad_k_tt)

    tiny_tile = ttnn.Tile((16, 32))
    b_tiny_tt = ttnn.from_torch(
        torch.randn(32, 32, dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        tile=tiny_tile,
    )
    with expect_error(RuntimeError, "standard non-transposed 32x32 tiles"):
        ttnn.experimental.ozaki_slice_weight(b_tiny_tt)
    a_ok_tt = _to_tt_fp32(torch.randn(32, 32, dtype=torch.float32), device)
    with expect_error(RuntimeError, "standard non-transposed 32x32 tiles"):
        ttnn.experimental.ozaki_matmul(a_ok_tt, b_tiny_tt)


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize("K", [33, 50])
@pytest.mark.parametrize("transpose_b", [False, True])
@pytest.mark.parametrize("preslice", [True, False])
def test_ozaki_matmul_nonzero_k_padding(device, K, transpose_b, preslice):
    """Verify non-zero tile padding in K tail lanes does not corrupt slicing or accumulation."""
    torch.manual_seed(1010)
    M = 64
    N = 64
    # transpose_a=True guarantees the inline streaming slice-B path (`INLINE_SLICE_B=1`) when preslice=False.
    transpose_a = not preslice
    a_shape = (K, M) if transpose_a else (M, K)
    b_shape = (N, K) if transpose_b else (K, N)
    a_host = torch.randn(*a_shape, dtype=torch.float32) * 0.1
    b_base = torch.randn(*b_shape, dtype=torch.float32) * 0.1

    # Elementwise scalar add populates all 32x32 tile lanes including K-padding lanes with 50.0.
    a_tt = ttnn.add(_to_tt_fp32(a_host, device), 1.0)
    b_tt = ttnn.add(_to_tt_fp32(b_base, device), 50.0)

    a_ref = (a_host + 1.0).transpose(-2, -1) if transpose_a else (a_host + 1.0)
    b_ref = (b_base + 50.0).transpose(-2, -1) if transpose_b else (b_base + 50.0)
    reference = _ref_fp64_matmul(a_ref, b_ref)

    if preslice:
        b_in = ttnn.experimental.ozaki_slice_weight(b_tt, transpose_b=transpose_b)
        output_tt = ttnn.experimental.ozaki_matmul(a_tt, b_in, b_is_presliced=True)
    else:
        output_tt = ttnn.experimental.ozaki_matmul(a_tt, b_tt, transpose_a=transpose_a, transpose_b=transpose_b)

    output = ttnn.to_torch(output_tt)
    assert list(output.shape) == list(reference.shape)
    rel_l2_err = _rel_l2(output, reference)
    assert rel_l2_err < 3e-7, f"nonzero_k_pad (K={K}, tb={transpose_b}, pre={preslice}): rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize("K", [33, 50])
@pytest.mark.parametrize("transpose_a", [False, True])  # True takes the streaming path
@pytest.mark.parametrize("a_pad_value", [1.0, 1.0e6, 3.1415927e9])
def test_ozaki_matmul_large_k_padding_in_a(device, K, transpose_a, a_pad_value):
    """The result must not depend on what A's K-tail padding lanes hold."""
    torch.manual_seed(1011)
    M = 64
    N = 64
    a_shape = (K, M) if transpose_a else (M, K)
    a_host = torch.randn(*a_shape, dtype=torch.float32)
    b_host = torch.randn(K, N, dtype=torch.float32)

    # pad_value fills A's implicit tile padding, which includes the K-tail lanes of its last K tile.
    a_tt = ttnn.from_torch(a_host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, pad_value=a_pad_value)
    b_tt = _to_tt_fp32(b_host, device)

    output = ttnn.to_torch(ttnn.experimental.ozaki_matmul(a_tt, b_tt, transpose_a=transpose_a))

    a_ref = a_host.transpose(-2, -1) if transpose_a else a_host
    rel_l2_err = _rel_l2(output, _ref_fp64_matmul(a_ref, b_host))
    assert rel_l2_err < 3e-7, f"K={K}, transpose_a={transpose_a}, A pad={a_pad_value}: rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "M,K,N,transpose_a",
    [
        (256, 165, 512, False),  # L1-resident with KSPLIT (k_tiles=6, k_tail=5)
        (256, 1050, 32, True),  # Streaming NEED_ACC + DUAL_NOC_A + TRANSPOSE_A (k_tail=26)
        (256, 2050, 256, False),  # Streaming NEED_ACC without TRANSPOSE_A (k_tail=2)
    ],
)
def test_ozaki_matmul_large_k_padding_in_a_all_paths(device, M, K, N, transpose_a):
    """Exercise large A K-tail padding across KSPLIT L1-resident, NEED_ACC, and DUAL_NOC_A paths."""
    torch.manual_seed(1012)
    a_shape = (K, M) if transpose_a else (M, K)
    a_host = torch.randn(*a_shape, dtype=torch.float32) * 0.25
    b_host = torch.randn(K, N, dtype=torch.float32) * 0.25

    a_tt = ttnn.from_torch(a_host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, pad_value=3.1415927e9)
    b_tt = _to_tt_fp32(b_host, device)

    output = ttnn.to_torch(ttnn.experimental.ozaki_matmul(a_tt, b_tt, transpose_a=transpose_a))

    a_ref = a_host.transpose(-2, -1) if transpose_a else a_host
    rel_l2_err = _rel_l2(output, _ref_fp64_matmul(a_ref, b_host))
    assert rel_l2_err < 3e-7, f"({M},{K},{N},ta={transpose_a}): rel_l2={rel_l2_err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
def test_ozaki_matmul_validation_slice_bounds_and_zero_volume(device, expect_error):
    """Verify slice count bounds ([1, 6]) and zero-volume tensors are rejected cleanly."""
    a_ok = _to_tt_fp32(torch.randn(32, 32, dtype=torch.float32), device)
    b_ok = _to_tt_fp32(torch.randn(32, 32, dtype=torch.float32), device)
    b_sliced = ttnn.experimental.ozaki_slice_weight(b_ok)

    with expect_error(RuntimeError, r"num_slices_a must be in \[1, 6\]"):
        ttnn.experimental.ozaki_matmul(a_ok, b_ok, num_slices_a=7)
    with expect_error(RuntimeError, r"num_slices_a must be in \[1, 6\]"):
        ttnn.experimental.ozaki_matmul(a_ok, b_sliced, num_slices_a=7, b_is_presliced=True)
    with expect_error(RuntimeError, r"num_slices_b must be in \[1, 6\]"):
        ttnn.experimental.ozaki_matmul(a_ok, b_ok, num_slices_b=7)
    with expect_error(RuntimeError, r"num_slices_b must be in \[1, 6\]"):
        ttnn.experimental.ozaki_matmul(a_ok, b_sliced, num_slices_b=7, b_is_presliced=True)
    with expect_error(RuntimeError, r"num_slices_b must be in \[1, 6\]"):
        ttnn.experimental.ozaki_slice_weight(b_ok, num_slices_b=7)

    empty_batch_a = _to_tt_fp32(torch.empty(0, 32, 32, dtype=torch.float32), device)
    empty_batch_b = _to_tt_fp32(torch.empty(0, 32, 32, dtype=torch.float32), device)
    with expect_error(RuntimeError, "zero-volume"):
        ttnn.experimental.ozaki_slice_weight(empty_batch_b)
    with expect_error(RuntimeError, "zero-volume"):
        ttnn.experimental.ozaki_matmul(empty_batch_a, empty_batch_b)

    empty_m = _to_tt_fp32(torch.empty(0, 32, dtype=torch.float32), device)
    with expect_error(RuntimeError, "zero-volume"):
        ttnn.experimental.ozaki_matmul(empty_m, b_ok)

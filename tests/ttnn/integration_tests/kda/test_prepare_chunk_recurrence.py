# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Direct contract coverage for experimental KDA chunk-recurrence preparation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import (
    make_actual_start,
    collect_accuracy_and_determinism_results,
)
from tt_py_test_utils_common.measure.accuracy import assert_accurate, assert_equal
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher
from tests.ttnn.integration_tests.kda import kda_performance_model_test_utils as perf_model
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program

pytestmark = [
    run_for_blackhole(),
    pytest.mark.use_module_device,
]

CHUNK_SIZE = 32
OUTPUT_NAMES = ("v_beta", "kd", "q_decay", "intra", "k_dec_t", "final_decay", "t_inv")


@dataclass(frozen=True)
class _TestCase:
    case_id: str
    num_heads: int
    num_chunks: int
    key_dim: int
    value_dim: int


_PERFORMANCE_MARGIN = 0.05
_PRODUCTION_OUTPUT_BF16_MASK = 0x26
_PRODUCTION_EXPECTED_DURATION_NS = 165_095
_T_INV_MAX_ABS = 0.01
_UNIT_TEST_CASE = _TestCase("unit-h2-n4-k32-v64", 2, 4, 32, 64)
# Kimi-K3 on Galaxy SP8xTP4: one device's 640 tokens of 24 heads.
_PRODUCTION_CASE = _TestCase("h24-n20-k128-v128", 24, 20, 128, 128)
# Keys wider than one FP32 DST acquire (four tiles), so the gate's prefix sum runs in column groups.
_WIDE_KEY_CASE = _TestCase("wide-h2-n2-k160-v32", 2, 2, 160, 32)


def _prepare_chunk_recurrence_ops(
    inputs: Sequence[torch.Tensor | ttnn.Tensor],
    outputs: Sequence[torch.Tensor | ttnn.Tensor],
) -> tuple[perf_model.FpuOps, perf_model.SfpuOps]:
    if len(inputs) != 5 or len(outputs) != 7:
        raise ValueError("chunk-recurrence preparation requires five inputs and seven outputs")
    tensors = (*inputs, *outputs)
    if any(any(dimension <= 0 for dimension in tensor.shape) for tensor in tensors):
        raise ValueError("chunk-recurrence preparation tensor shapes must be positive")

    q, k, v, g, beta = inputs
    if len(q.shape) != 3 or len(v.shape) != 3 or len(beta.shape) != 3:
        raise ValueError("chunk-recurrence preparation tensor shapes are inconsistent")
    _, rows, num_heads = beta.shape
    num_chunks = rows // CHUNK_SIZE
    if rows % CHUNK_SIZE or q.shape[-1] % num_heads or v.shape[-1] % num_heads:
        raise ValueError("chunk-recurrence preparation tensor shapes are inconsistent")
    key_dim = q.shape[-1] // num_heads
    value_dim = v.shape[-1] // num_heads
    if (
        q.shape != (1, num_chunks * CHUNK_SIZE, num_heads * key_dim)
        or k.shape != q.shape
        or g.shape != q.shape
        or v.shape != (1, num_chunks * CHUNK_SIZE, num_heads * value_dim)
    ):
        raise ValueError("chunk-recurrence preparation tensor shapes are inconsistent")
    expected_output_shapes = (
        (num_heads, num_chunks, CHUNK_SIZE, value_dim),
        (num_heads, num_chunks, CHUNK_SIZE, key_dim),
        (num_heads, num_chunks, CHUNK_SIZE, key_dim),
        (num_heads, num_chunks, CHUNK_SIZE, CHUNK_SIZE),
        (num_heads, num_chunks, key_dim, CHUNK_SIZE),
        (num_heads, num_chunks, key_dim, 1),
        (num_heads, num_chunks, CHUNK_SIZE, CHUNK_SIZE),
    )
    if any(output.shape != expected for output, expected in zip(outputs, expected_output_shapes, strict=True)):
        raise ValueError("chunk-recurrence preparation tensor shapes are inconsistent")

    instances = num_heads * num_chunks
    inverse_flops = CHUNK_SIZE * (CHUNK_SIZE - 1) * (CHUNK_SIZE + 1) // 3
    return (
        perf_model.FpuOps(
            matrix_flops=instances * (4 * CHUNK_SIZE**2 * key_dim + inverse_flops),
            multiply_ops=instances * (10 * CHUNK_SIZE * key_dim + CHUNK_SIZE * value_dim),
            add_ops=instances * (2 * CHUNK_SIZE + (CHUNK_SIZE - 1) * key_dim + CHUNK_SIZE * key_dim + CHUNK_SIZE**2),
            reduction_ops=instances * 2 * CHUNK_SIZE * (key_dim - 1),
        ),
        perf_model.SfpuOps(
            exp_ops=instances * (3 * CHUNK_SIZE * key_dim + key_dim),
            rsqrt_ops=instances * 2 * CHUNK_SIZE,
        ),
    )


def _prepare_chunk_recurrence_performance(
    inputs: Sequence[ttnn.Tensor],
    outputs: Sequence[ttnn.Tensor],
    *,
    measured_ns: float,
    math_fidelity: ttnn.MathFidelity,
) -> perf_model.KdaPerformance:
    fpu, sfpu = _prepare_chunk_recurrence_ops(inputs, outputs)
    return perf_model.performance(
        fpu=fpu,
        sfpu=sfpu,
        inputs=inputs,
        outputs=outputs,
        measured_ns=measured_ns,
        math_fidelity=math_fidelity,
    )


def test_prepare_chunk_recurrence_work_golden() -> None:
    inputs = (
        torch.empty((1, 32, 2)),
        torch.empty((1, 32, 2)),
        torch.empty((1, 32, 1)),
        torch.empty((1, 32, 2)),
        torch.empty((1, 32, 1)),
    )
    outputs = (
        torch.empty((1, 1, 32, 1)),
        torch.empty((1, 1, 32, 2)),
        torch.empty((1, 1, 32, 2)),
        torch.empty((1, 1, 32, 32)),
        torch.empty((1, 1, 2, 32)),
        torch.empty((1, 1, 2, 1)),
        torch.empty((1, 1, 32, 32)),
    )

    fpu, sfpu = _prepare_chunk_recurrence_ops(inputs, outputs)
    assert fpu == perf_model.FpuOps(
        matrix_flops=19104,
        multiply_ops=672,
        add_ops=1214,
        reduction_ops=64,
    )
    assert sfpu == perf_model.SfpuOps(exp_ops=194, rsqrt_ops=64)


def _host_inputs(
    num_heads: int,
    num_chunks: int,
    key_dim: int,
    value_dim: int,
    *,
    seed: int = 1731,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    sequence = num_chunks * CHUNK_SIZE
    q = (0.3 * torch.randn(1, sequence, num_heads * key_dim, generator=generator)).to(torch.bfloat16).float()
    k = (0.3 * torch.randn(1, sequence, num_heads * key_dim, generator=generator)).to(torch.bfloat16).float()
    v = (0.2 * torch.randn(1, sequence, num_heads * value_dim, generator=generator)).to(torch.bfloat16).float()
    g = (-0.001 - 0.05 * torch.rand(1, sequence, num_heads * key_dim, generator=generator)).to(torch.bfloat16).float()
    # Token-major pre-sigmoid beta logits [1, T, H], as the fused projection holds them.
    beta = torch.randn(1, sequence, num_heads, generator=generator).to(torch.bfloat16).float()
    return q, k, v, g, beta


def _reshape_flat(tensor: torch.Tensor, num_heads: int, num_chunks: int, dim: int) -> torch.Tensor:
    return (
        tensor.float()
        .reshape(num_chunks * CHUNK_SIZE, num_heads, dim)
        .permute(1, 0, 2)
        .reshape(num_heads, num_chunks, CHUNK_SIZE, dim)
    )


def _oracle(
    inputs: tuple[torch.Tensor, ...],
    num_heads: int,
    output_bf16_mask: int,
) -> tuple[torch.Tensor, ...]:
    q, k, v, g, beta_logits, *_ = inputs
    num_chunks = beta_logits.shape[1] // CHUNK_SIZE
    beta = _reshape_flat(torch.sigmoid(beta_logits.float()), num_heads, num_chunks, 1)
    key_dim = q.shape[-1] // num_heads
    value_dim = v.shape[-1] // num_heads
    q = _reshape_flat(q, num_heads, num_chunks, key_dim)
    k = _reshape_flat(k, num_heads, num_chunks, key_dim)
    v = _reshape_flat(v, num_heads, num_chunks, value_dim)
    g = _reshape_flat(g, num_heads, num_chunks, key_dim)
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6) * (key_dim**-0.5)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
    cumulative_g = torch.cumsum(g, dim=2)
    decay = torch.exp(cumulative_g)
    final_g = cumulative_g[:, :, -1]

    v_beta = beta * v
    kd = beta * k * decay
    q_decay = q * decay
    k_dec_t = (k * torch.exp(final_g.unsqueeze(2) - cumulative_g)).transpose(-1, -2)
    final_decay = torch.expm1(final_g).unsqueeze(-1)
    k_fp64 = k.double()
    cumulative_g_fp64 = cumulative_g.double()
    anchor_g = cumulative_g_fp64[:, :, -1:].mul(0.5)
    akk = torch.matmul(
        beta.double() * k_fp64 * torch.exp(cumulative_g_fp64 - anchor_g),
        (k_fp64 * torch.exp(anchor_g - cumulative_g_fp64)).transpose(-1, -2),
    )
    # The unused upper triangle can exceed FP32 range for real gates near -5.
    # Mask in FP64 before converting the causal reference to the output dtype.
    intra = (
        torch.matmul(
            q.double() * torch.exp(cumulative_g_fp64 - anchor_g),
            (k_fp64 * torch.exp(anchor_g - cumulative_g_fp64)).transpose(-1, -2),
        )
        .tril()
        .float()
    )
    identity = torch.eye(CHUNK_SIZE, dtype=torch.float64).reshape(1, 1, CHUNK_SIZE, CHUNK_SIZE)
    t_inv = torch.linalg.inv(identity + torch.tril(akk, diagonal=-1)).float()
    outputs = (v_beta, kd, q_decay, intra, k_dec_t, final_decay, t_inv)
    return tuple(
        output.to(torch.bfloat16) if output_bf16_mask & (1 << index) else output.float()
        for index, output in enumerate(outputs)
    )


def _to_device(
    tensor: torch.Tensor,
    device: ttnn.Device,
    dtype: ttnn.DataType,
    *,
    layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
) -> ttnn.Tensor:
    return ttnn.from_torch(tensor, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _device_inputs(inputs: tuple[torch.Tensor, ...], device: ttnn.Device) -> tuple[ttnn.Tensor, ...]:
    return tuple(_to_device(tensor, device, ttnn.bfloat16) for tensor in inputs)


def _run(
    inputs: tuple[ttnn.Tensor, ...],
    num_heads: int,
    *,
    output_bf16_mask: int = 0,
    memory_config: ttnn.MemoryConfig | None = None,
    compute_kernel_config: ttnn.DeviceComputeKernelConfig | None = None,
    beta_logits_column_offset: int = 0,
    output_l1_mask: int = 0,
) -> list[ttnn.Tensor]:
    with ttnn.manage_config("throw_exception_on_fallback", True):
        return ttnn.experimental.kda.prepare_chunk_recurrence(
            *inputs,
            num_heads,
            output_bf16_mask=output_bf16_mask,
            memory_config=memory_config,
            compute_kernel_config=compute_kernel_config,
            beta_logits_column_offset=beta_logits_column_offset,
            output_l1_mask=output_l1_mask,
        )


def _case_host_inputs(case: _TestCase, *, seed: int) -> tuple[torch.Tensor, ...]:
    return _host_inputs(case.num_heads, case.num_chunks, case.key_dim, case.value_dim, seed=seed)


def _t_inv_numerical_stress_inputs() -> tuple[torch.Tensor, ...]:
    """Reproduce the captured inverse instability without loading captured values."""
    inputs = list(_host_inputs(1, 1, 128, 128, seed=0))
    generator = torch.Generator().manual_seed(0)
    # Layer 13's failing chunk has cosine similarity around 0.997, key norm
    # around 0.36, and beta around 0.918. A shared Gaussian direction plus
    # small independent noise approximates that geometry; exact gate values
    # are unnecessary to expose the inverse's cancellation.
    direction = torch.randn(1, 1, 128, generator=generator)
    noise = torch.randn(1, CHUNK_SIZE, 128, generator=generator)
    inputs[1] = ((0.36 / 128**0.5) * (direction + 0.07 * noise)).to(torch.bfloat16).float()
    inputs[3] = torch.full_like(inputs[3], -0.05).to(torch.bfloat16).float()
    inputs[4] = torch.logit(0.90 + 0.03 * torch.rand(1, CHUNK_SIZE, 1, generator=generator)).to(torch.bfloat16).float()
    return tuple(inputs)


def _production_compute_config(device: ttnn.Device) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _assert_output_accurate(
    name: str,
    expected: torch.Tensor,
    actual: torch.Tensor,
    *,
    context: str,
    t_inv_max_abs_threshold: float = _T_INV_MAX_ABS,
) -> None:
    assert torch.isfinite(actual).all(), f"{context} {name} contains nonfinite values"
    assert_accurate(expected, actual, name=f"{context} {name}", pcc_threshold=0.999, nrmse_threshold=0.007)
    if name == "t_inv":
        _assert_t_inv_strict_lower_accurate(
            expected,
            actual,
            context=context,
            max_abs_threshold=t_inv_max_abs_threshold,
        )


def _assert_outputs_accurate(
    expected: Sequence[torch.Tensor],
    actual: Sequence[torch.Tensor],
    *,
    context: str,
    t_inv_max_abs_threshold: float = _T_INV_MAX_ABS,
) -> None:
    for name, expected_output, actual_output in zip(OUTPUT_NAMES, expected, actual, strict=True):
        _assert_output_accurate(
            name,
            expected_output,
            actual_output,
            context=context,
            t_inv_max_abs_threshold=t_inv_max_abs_threshold,
        )


def _assert_t_inv_strict_lower_accurate(
    expected: torch.Tensor,
    actual: torch.Tensor,
    *,
    context: str,
    max_abs_threshold: float,
) -> None:
    lower_rows, lower_columns = torch.tril_indices(CHUNK_SIZE, CHUNK_SIZE, offset=-1)
    expected_strict_lower = expected[..., lower_rows, lower_columns]
    actual_strict_lower = actual[..., lower_rows, lower_columns]

    assert_accurate(
        expected_strict_lower,
        actual_strict_lower,
        name=f"{context} t_inv strictly-lower",
        pcc_threshold=0.999,
        nrmse_threshold=0.01,
    )
    max_abs = float((expected_strict_lower - actual_strict_lower).abs().max())
    assert (
        max_abs <= max_abs_threshold
    ), f"{context} t_inv strictly-lower max abs error {max_abs:.6f} exceeds {max_abs_threshold:.6f}"


@pytest.mark.parametrize(
    "case",
    [_UNIT_TEST_CASE, _PRODUCTION_CASE, _WIDE_KEY_CASE],
    ids=lambda case: case.case_id,
)
def test_prepare_chunk_recurrence_contract_accuracy_and_determinism(
    device: ttnn.Device,
    case: _TestCase,
) -> None:
    output_bf16_mask = _PRODUCTION_OUTPUT_BF16_MASK
    compute_kernel_config = _production_compute_config(device)
    host_inputs = _case_host_inputs(case, seed=52797)
    expected = _oracle(host_inputs, case.num_heads, output_bf16_mask)
    inputs = _device_inputs(host_inputs, device)

    def run() -> tuple[ttnn.Tensor, ...]:
        return tuple(
            _run(
                inputs,
                case.num_heads,
                output_bf16_mask=output_bf16_mask,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=compute_kernel_config,
            )
        )

    reference_outputs, actual, mismatch_marker = collect_accuracy_and_determinism_results(device, run)
    assert_equal(
        torch.zeros_like(mismatch_marker),
        mismatch_marker,
        name=f"{case.case_id} outputs device-side exact-value determinism marker",
    )
    assert len(reference_outputs) == 7
    expected_shapes = (
        (case.num_heads, case.num_chunks, CHUNK_SIZE, case.value_dim),
        (case.num_heads, case.num_chunks, CHUNK_SIZE, case.key_dim),
        (case.num_heads, case.num_chunks, CHUNK_SIZE, case.key_dim),
        (case.num_heads, case.num_chunks, CHUNK_SIZE, CHUNK_SIZE),
        (case.num_heads, case.num_chunks, case.key_dim, CHUNK_SIZE),
        (case.num_heads, case.num_chunks, case.key_dim, 1),
        (case.num_heads, case.num_chunks, CHUNK_SIZE, CHUNK_SIZE),
    )
    input_addresses = {tensor.buffer_address() for tensor in inputs}
    output_addresses = set()
    for index, (output, shape) in enumerate(zip(reference_outputs, expected_shapes, strict=True)):
        expected_dtype = ttnn.bfloat16 if output_bf16_mask & (1 << index) else ttnn.float32
        assert output.dtype == expected_dtype
        assert output.layout == ttnn.TILE_LAYOUT
        assert output.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        assert tuple(output.shape) == shape
        assert output.buffer_address() not in input_addresses
        output_addresses.add(output.buffer_address())
    assert len(output_addresses) == 7

    _assert_outputs_accurate(expected, actual, context=f"{case.case_id} invocation 0")
    for output in reference_outputs:
        ttnn.deallocate(output)


def test_prepare_chunk_recurrence_t_inv_is_stable_for_correlated_keys(device: ttnn.Device) -> None:
    host_inputs = _t_inv_numerical_stress_inputs()
    num_heads = host_inputs[-1].shape[0]
    expected = _oracle(host_inputs, num_heads, 0)
    device_inputs = _device_inputs(host_inputs, device)

    reference, outputs, mismatch_marker = collect_accuracy_and_determinism_results(
        device,
        lambda: tuple(_run(device_inputs, num_heads)),
    )
    assert_equal(
        torch.zeros_like(mismatch_marker),
        mismatch_marker,
        name="correlated keys outputs device-side exact-value determinism marker",
    )
    _assert_output_accurate(
        "t_inv",
        expected[-1],
        outputs[-1],
        context="correlated keys",
    )
    for output in reference:
        ttnn.deallocate(output)


@pytest.mark.parametrize("output_bf16_mask", [0, 0x26])
def test_prepare_chunk_recurrence_unbounded_legacy_call_matches_explicit_bounds(device, output_bf16_mask):
    case = _UNIT_TEST_CASE
    inputs = _device_inputs(_case_host_inputs(case, seed=1912), device)
    start = make_actual_start(device, 0)
    end = make_actual_start(device, case.num_chunks * CHUNK_SIZE)
    legacy = _run(inputs, case.num_heads, output_bf16_mask=output_bf16_mask)
    for bound in (None, end):
        explicit = ttnn.experimental.kda.prepare_chunk_recurrence(
            *inputs, case.num_heads, actual_start=start, actual_end=bound, output_bf16_mask=output_bf16_mask
        )
        for name, unbounded, bounded in zip(OUTPUT_NAMES, legacy, explicit, strict=True):
            assert_equal(ttnn.to_torch(unbounded), ttnn.to_torch(bounded), name=name, bitwise=True)
        for tensor in explicit:
            ttnn.deallocate(tensor)
    for tensor in (*legacy, *inputs, start, end):
        ttnn.deallocate(tensor)


@pytest.mark.parametrize(
    "heads,chunks,key_dim,value_dim,scale,mask",
    [
        (3, 3, 128, 64, 1.0, 0),
        (35, 7, 64, 32, -5.0, _PRODUCTION_OUTPUT_BF16_MASK),
        (12, 60, 128, 128, 1.0, _PRODUCTION_OUTPUT_BF16_MASK),
    ],
)
def test_prepare_chunk_recurrence_scalar_gate(device, heads, chunks, key_dim, value_dim, scale, mask):
    """Compare the compact head gate against an independent full-width FP64 decay oracle."""
    q, k, v, g, beta = _host_inputs(heads, chunks, key_dim, value_dim, seed=1934)
    gate = g[..., ::key_dim].contiguous()
    if scale != 1:
        gate = torch.round(gate * -64) / 8
    # A Flash token decays at its first update only. Eleven -20 updates fit in one tile.
    gate[..., 1::2] = 0
    gate[:, ::3, 1::2] = -20 / scale
    expanded = (gate * scale).repeat_interleave(key_dim, dim=-1)
    expected = _oracle((q, k, v, expanded, beta), heads, mask)
    inputs = _device_inputs((q, k, v, gate, beta), device)
    config = _production_compute_config(device)

    def run():
        return tuple(
            ttnn.experimental.kda.prepare_chunk_recurrence(
                *inputs, heads, gate_scale=scale, output_bf16_mask=mask, compute_kernel_config=config
            )
        )

    outputs, actual, mismatch_marker = collect_accuracy_and_determinism_results(device, run)
    assert_equal(torch.zeros_like(mismatch_marker), mismatch_marker, name="scalar gate determinism")
    _assert_outputs_accurate(expected, actual, context=f"head gate {heads=} {scale=}")
    for tensor in (*outputs, *inputs):
        ttnn.deallocate(tensor)


@pytest.mark.parametrize("gate_scale", [-4.0, -5.0], ids=["power-of-two", "kimi-k3-lower-bound"])
def test_prepare_chunk_recurrence_gate_scale_matches_prescaled_gate(device: ttnn.Device, gate_scale: float) -> None:
    """gate_scale must equal scaling g on the host bit for bit when the host product is exact in BF16."""
    case = _UNIT_TEST_CASE
    host_inputs = _case_host_inputs(case, seed=1931)
    # Eighths in [-2, 2] times a scale of magnitude at most 5 need at most 7 mantissa bits, so both the unscaled
    # gate and its host-scaled copy are exact in BF16, and the device's FP32 product is exact for any BF16 scale.
    unscaled_g = torch.round((host_inputs[3] / gate_scale).clamp(-2.0, 2.0) * 8) / 8
    prescaled_inputs = _device_inputs(
        tuple(host_inputs[:3]) + (unscaled_g * gate_scale,) + tuple(host_inputs[4:]), device
    )
    unscaled_inputs = _device_inputs(tuple(host_inputs[:3]) + (unscaled_g,) + tuple(host_inputs[4:]), device)
    start = make_actual_start(device, 0)

    def run(inputs: tuple[ttnn.Tensor, ...], **kwargs) -> list[ttnn.Tensor]:
        with ttnn.manage_config("throw_exception_on_fallback", True):
            return ttnn.experimental.kda.prepare_chunk_recurrence(
                *inputs, case.num_heads, actual_start=start, output_bf16_mask=_PRODUCTION_OUTPUT_BF16_MASK, **kwargs
            )

    prescaled = run(prescaled_inputs)
    scaled = run(unscaled_inputs, gate_scale=gate_scale)
    for name, expected, actual in zip(OUTPUT_NAMES, prescaled, scaled, strict=True):
        assert_equal(
            ttnn.to_torch(expected), ttnn.to_torch(actual), name=f"{name} gate_scale {gate_scale}", bitwise=True
        )
    for tensor in (*prescaled, *scaled, *prescaled_inputs, *unscaled_inputs, start):
        ttnn.deallocate(tensor)


def test_prepare_chunk_recurrence_gate_exponent_error_is_one_anchor_rounding(device: ttnn.Device) -> None:
    """The decay factors' exponent error is the anchor's TF32 rounding, nothing from G or G - a.

    Gate: BF16 g_0 = -1.2578125 (= -(1 + 33/128), exact in BF16), g_1..31 = -1, in every key column; scale 1.
    Then every prefix sum G_i is a multiple of 2^-7 below 33 in magnitude, so the centered-mask product
    G - a = s/2 * (sum_{j<=i} g_j - sum_{j>i} g_j) is exact in FP32 DST, and its exponential carries only SFPU error.
    The anchor a = G_last / 2 = -16.12890625 = -(16 + 8.25 * 2^-6). The anchor's exponential still reads a from L1
    through SrcA, i.e. rounded to TF32 (10 explicit mantissa bits; ulp 2^-6 on [16, 32)). Rounding to nearest and
    truncation both give -(16 + 8 * 2^-6), so the anchor error is delta = 2^-8 exactly, whichever the unpacker does.
    kd, q_decay and k_dec_t are exp(+-(G - a)) * exp(+-a~) times the normalised q or k (and beta), so each carries a
    relative error of about delta. final_decay = expm1(2 * a~) is about -1 + 1e-14 here, so the anchor error moves it
    by far less than its own rounding; test_prepare_chunk_recurrence_final_decay_keeps_small_decay owns its precision.
    `budget` covers the SFPU exponential of an exact FP32 exponent and the TF32 rounding of FP32 operands in the
    downstream FPU products: four half-ulps, 4 * 2^-11 = 2^-9.
    Before the exponent was kept in DST, G and G - a were each rounded to TF32 (ulp up to 2^-5 at |G_last| = 32.26),
    which exceeds these bounds: kd, q_decay and k_dec_t err by 9.8e-3 to 1.5e-2 on this input.
    """
    key_dim = value_dim = CHUNK_SIZE
    g = torch.full((1, CHUNK_SIZE, key_dim), -1.0)
    g[:, 0, :] = -1.2578125
    q = torch.full((1, CHUNK_SIZE, key_dim), 0.5)
    k = torch.full((1, CHUNK_SIZE, key_dim), 0.5)
    v = torch.full((1, CHUNK_SIZE, value_dim), 0.25)
    beta_logits = torch.zeros((1, CHUNK_SIZE, 1))
    host_inputs = (q, k, v, g, beta_logits)
    for tensor in host_inputs:
        assert torch.equal(tensor, tensor.to(torch.bfloat16).float()), "inputs must be exact in BF16"
    anchor = float(g[0, :, 0].sum()) / 2
    assert anchor == -(16 + 8.25 * 2**-6)

    delta = 2**-8
    budget = 2**-9
    bounds = {
        "kd": delta + budget,
        "q_decay": delta + budget,
        "k_dec_t": delta + budget,
    }
    expected = _oracle(host_inputs, 1, 0)
    inputs = _device_inputs(host_inputs, device)
    outputs = _run(inputs, 1, compute_kernel_config=_production_compute_config(device))
    failures = []
    for name, bound in bounds.items():
        index = OUTPUT_NAMES.index(name)
        actual = ttnn.to_torch(outputs[index]).double()
        assert torch.isfinite(actual).all(), f"{name} contains nonfinite values"
        relative = (actual / expected[index].double() - 1).abs().max().item()
        logger.info(f"gate exponent {name}: max relative error {relative:.3e}, bound {bound:.3e}")
        if relative > bound:
            failures.append(f"{name} {relative:.3e} > {bound:.3e}")
    assert not failures, "decay factors exceed the anchor-rounding bound: " + ", ".join(failures)
    for tensor in (*outputs, *inputs):
        ttnn.deallocate(tensor)


@pytest.mark.parametrize("beta_offset", [32, 64])
@pytest.mark.parametrize("start_row", [0, 32, 48], ids=["start0", "chunk-aligned-start", "mid-chunk-start"])
def test_prepare_chunk_recurrence_beta_logits_column_window(
    device: ttnn.Device, start_row: int, beta_offset: int
) -> None:
    """The production combination: beta logits read in place from a column window of a wider tensor, a folded gate
    scale and a nonzero actual_start, bit-identical to the same logits as their own tensor."""
    case = _TestCase("h40-n2-k32-v32", 40, 2, 32, 32)
    host_inputs = _case_host_inputs(case, seed=1941)
    rows = case.num_chunks * CHUNK_SIZE
    logits = host_inputs[4]
    wide = torch.zeros(1, rows, beta_offset + 64)
    wide[..., beta_offset : beta_offset + case.num_heads] = logits
    inputs = _device_inputs(host_inputs, device)
    wide_tt = _to_device(wide, device, ttnn.bfloat16)
    start = make_actual_start(device, start_row)

    def run(beta: ttnn.Tensor, **kwargs) -> list[ttnn.Tensor]:
        with ttnn.manage_config("throw_exception_on_fallback", True):
            return ttnn.experimental.kda.prepare_chunk_recurrence(
                *inputs[:4],
                beta,
                case.num_heads,
                actual_start=start,
                output_bf16_mask=_PRODUCTION_OUTPUT_BF16_MASK,
                gate_scale=-5.0,
                **kwargs,
            )

    expected = run(inputs[4])
    actual = run(wide_tt, beta_logits_column_offset=beta_offset)
    for name, want, got in zip(OUTPUT_NAMES, expected, actual, strict=True):
        assert_equal(
            ttnn.to_torch(want), ttnn.to_torch(got), name=f"{name} beta window start {start_row}", bitwise=True
        )
    for tensor in (*expected, *actual, *inputs, wide_tt, start):
        ttnn.deallocate(tensor)


def test_prepare_chunk_recurrence_rejects_end_without_start(device, expect_error):
    inputs = _device_inputs(_host_inputs(2, 2, 32, 32), device)
    end = make_actual_start(device, 64)
    with expect_error(RuntimeError, "actual_end requires actual_start"):
        ttnn.experimental.kda.prepare_chunk_recurrence(*inputs, 2, actual_end=end)
    for tensor in (*inputs, end):
        ttnn.deallocate(tensor)


def test_prepare_chunk_recurrence_cache_hit_rebinds_fresh_tensors(device: ttnn.Device) -> None:
    case = _UNIT_TEST_CASE
    host_a = _case_host_inputs(case, seed=1911)
    host_b = _case_host_inputs(case, seed=1912)
    inputs_a = _device_inputs(host_a, device)
    inputs_b = _device_inputs(host_b, device)

    outputs_a = _run(inputs_a, case.num_heads)
    ttnn.synchronize_device(device)
    entries = device.num_program_cache_entries()
    outputs_b = _run(inputs_b, case.num_heads)
    ttnn.synchronize_device(device)

    assert device.num_program_cache_entries() == entries
    assert all(a.buffer_address() != b.buffer_address() for a, b in zip(inputs_a, inputs_b, strict=True))
    assert all(a.buffer_address() != b.buffer_address() for a, b in zip(outputs_a, outputs_b, strict=True))
    _assert_outputs_accurate(
        _oracle(host_a, case.num_heads, 0),
        tuple(ttnn.to_torch(output) for output in outputs_a),
        context="cache miss tensors",
    )
    _assert_outputs_accurate(
        _oracle(host_b, case.num_heads, 0),
        tuple(ttnn.to_torch(output) for output in outputs_b),
        context="cache hit fresh tensors",
    )
    assert not torch.equal(ttnn.to_torch(outputs_a[0]), ttnn.to_torch(outputs_b[0]))


def test_prepare_chunk_recurrence_default_compute_config_matches_explicit_defaults(device: ttnn.Device) -> None:
    case = _UNIT_TEST_CASE
    inputs = _device_inputs(_case_host_inputs(case, seed=817), device)
    implicit = _run(inputs, case.num_heads)
    entries = device.num_program_cache_entries()
    explicit_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
        dst_full_sync_en=False,
        throttle_level=ttnn.ThrottleLevel.NO_THROTTLE,
    )
    explicit = _run(inputs, case.num_heads, compute_kernel_config=explicit_config)
    assert device.num_program_cache_entries() == entries
    for name, implicit_tt, explicit_tt in zip(OUTPUT_NAMES, implicit, explicit, strict=True):
        assert_equal(
            ttnn.to_torch(implicit_tt),
            ttnn.to_torch(explicit_tt),
            name=f"{name} implicit vs explicit defaults",
            bitwise=True,
        )


def test_prepare_chunk_recurrence_precise_math_uses_distinct_accurate_program(device: ttnn.Device) -> None:
    case = _UNIT_TEST_CASE
    host_inputs = _case_host_inputs(case, seed=818)
    inputs = _device_inputs(host_inputs, device)
    approximate = _run(inputs, case.num_heads)
    entries = device.num_program_cache_entries()
    precise_config = _production_compute_config(device)
    precise = _run(inputs, case.num_heads, compute_kernel_config=precise_config)
    assert device.num_program_cache_entries() == entries + 1
    expected = _oracle(host_inputs, case.num_heads, 0)
    _assert_outputs_accurate(
        expected,
        tuple(ttnn.to_torch(output) for output in approximate),
        context="default approximate math",
    )
    _assert_outputs_accurate(
        expected,
        tuple(ttnn.to_torch(output) for output in precise),
        context="explicit precise math",
    )


@pytest.mark.parametrize(
    ("math_fidelity", "packer_l1_acc", "message"),
    [
        pytest.param(ttnn.MathFidelity.HiFi4, True, "packer_l1_acc=true is unsupported", id="packer-l1-acc"),
        pytest.param(ttnn.MathFidelity.HiFi3, False, "math_fidelity must be HiFi4", id="hifi3"),
    ],
)
def test_prepare_chunk_recurrence_rejects_unsupported_compute_config(
    device: ttnn.Device,
    expect_error: Callable,
    math_fidelity: ttnn.MathFidelity,
    packer_l1_acc: bool,
    message: str,
) -> None:
    case = _UNIT_TEST_CASE
    inputs = _device_inputs(_case_host_inputs(case, seed=819), device)
    unsupported_config = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=math_fidelity,
        packer_l1_acc=packer_l1_acc,
    )
    with expect_error(RuntimeError, message):
        _run(inputs, case.num_heads, compute_kernel_config=unsupported_config)


@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_prepare_chunk_recurrence_production_performance(device: ttnn.Device) -> None:
    case = _PRODUCTION_CASE
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.fail("Real-time profiler must be active for chunk-recurrence preparation performance checks")

    host_inputs = _case_host_inputs(case, seed=117)
    inputs = _device_inputs(host_inputs, device)

    def run() -> list[ttnn.Tensor]:
        return _run(
            inputs,
            case.num_heads,
            output_bf16_mask=_PRODUCTION_OUTPUT_BF16_MASK,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=_production_compute_config(device),
        )

    outputs, perf_record = profile_realtime_program(device, run)
    duration_ns = perf_record["duration_ns"]
    assert len(outputs) == 7
    assert tuple(outputs[0].shape) == (case.num_heads, case.num_chunks, CHUNK_SIZE, case.value_dim)
    performance = _prepare_chunk_recurrence_performance(
        inputs,
        outputs,
        measured_ns=duration_ns,
        math_fidelity=ttnn.MathFidelity.HiFi4,
    )
    logger.info(
        f"chunk-recurrence preparation {case.case_id}: measured_ns={duration_ns:.0f}, "
        f"runtime_id={perf_record['runtime_id']}, work={performance.work}, "
        f"ideal_fpu_ns={performance.ideal_fpu_ns:.2f}, ideal_dram_ns={performance.ideal_dram_ns:.2f}, "
        f"ideal_ns={performance.ideal_ns:.2f}, "
        f"fpu_utilization_pct={performance.fpu_utilization_pct:.2f}, "
        f"dram_utilization_pct={performance.dram_utilization_pct:.2f}, "
        f"utilization_pct={performance.utilization_pct:.2f}"
    )
    upper = _PRODUCTION_EXPECTED_DURATION_NS * (1 + _PERFORMANCE_MARGIN)
    assert duration_ns <= upper, (
        f"{case.case_id} duration {duration_ns:.0f} ns exceeds {upper:.0f} ns "
        f"(reference {_PRODUCTION_EXPECTED_DURATION_NS} ns, margin {_PERFORMANCE_MARGIN * 100:.0f}%)"
    )


@pytest.mark.parametrize("host_index", range(5))
def test_prepare_chunk_recurrence_rejects_host_inputs(
    device: ttnn.Device,
    expect_error: Callable,
    host_index: int,
) -> None:
    host_inputs = _host_inputs(2, 2, 32, 32)
    inputs = list(_device_inputs(host_inputs, device))
    inputs[host_index] = ttnn.from_torch(host_inputs[host_index], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    with expect_error(
        RuntimeError,
        f"{('q', 'k', 'v', 'g', 'beta')[host_index]} must be an allocated device tensor",
    ):
        _run(tuple(inputs), 2)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("g_dtype", "g must be BFLOAT16, got DataType::FLOAT32"),
        ("layout", "k must use TILE layout"),
        ("rank", "rank 3 production-flat"),
        ("leading", "leading dimension 1"),
        ("qkg_shape", "q and k must match and g needs one log gate per key channel or head"),
        ("scalar_length", "q and k must match"),
        ("sequence", "matching sequence lengths"),
        ("sequence_chunk", "sequence length must be positive and divisible by 32"),
        ("head_divisibility", "flat widths must be divisible by num_heads"),
        ("key_alignment", "K and V must be positive and tile aligned"),
        ("value_alignment", "K and V must be positive and tile aligned"),
        ("beta_rows", "beta logits must be token-major"),
        ("beta_dtype", "beta must be BFLOAT16, got DataType::FLOAT32"),
        ("beta_unaligned_offset", "beta logits must be token-major"),
        ("beta_fewer_columns_than_heads", "beta logits must be token-major"),
        ("sharded", "q must use interleaved memory"),
    ],
)
def test_prepare_chunk_recurrence_rejects_invalid_inputs(
    device: ttnn.Device,
    expect_error: Callable,
    case: str,
    message: str,
) -> None:
    host_inputs = list(_host_inputs(2, 2, 32, 32))
    inputs = list(_device_inputs(tuple(host_inputs), device))
    num_heads = 2
    beta_logits_column_offset = 0
    if case == "g_dtype":
        inputs[3] = _to_device(host_inputs[3], device, ttnn.float32)
    elif case == "layout":
        inputs[1] = _to_device(host_inputs[1], device, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    elif case == "rank":
        inputs[1] = _to_device(host_inputs[1].reshape(1, 2, 32, 64), device, ttnn.bfloat16)
    elif case == "leading":
        inputs[0] = _to_device(host_inputs[0].expand(2, -1, -1).clone(), device, ttnn.bfloat16)
    elif case == "scalar_length":
        inputs[3] = _to_device(host_inputs[3][:, :32, :2].contiguous(), device, ttnn.bfloat16)
    elif case == "qkg_shape":
        inputs[3] = _to_device(host_inputs[3][:, :, :32], device, ttnn.bfloat16)
    elif case == "sequence":
        inputs[2] = _to_device(host_inputs[2][:, :32], device, ttnn.bfloat16)
    elif case == "sequence_chunk":
        for index in range(4):
            inputs[index] = _to_device(host_inputs[index][:, :48], device, ttnn.bfloat16)
    elif case == "head_divisibility":
        num_heads = 3
    elif case == "key_alignment":
        num_heads = 2
        for index in (0, 1, 3):
            tensor = torch.randn(1, 64, 96).to(torch.bfloat16).float()
            inputs[index] = _to_device(tensor, device, ttnn.bfloat16)
    elif case == "value_alignment":
        inputs[2] = _to_device(torch.randn(1, 64, 96).to(torch.bfloat16).float(), device, ttnn.bfloat16)
    elif case == "beta_rows":
        inputs[4] = _to_device(host_inputs[4][:, :32], device, ttnn.bfloat16)
    elif case == "beta_dtype":
        inputs[4] = _to_device(host_inputs[4], device, ttnn.float32)
    elif case == "beta_unaligned_offset":
        inputs[4] = _to_device(torch.zeros(1, 64, 128), device, ttnn.bfloat16)
        beta_logits_column_offset = 16
    elif case == "beta_fewer_columns_than_heads":
        inputs[4] = _to_device(torch.zeros(1, 64, 33), device, ttnn.bfloat16)
        beta_logits_column_offset = 32
    elif case == "sharded":
        shard_spec = ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
            [64, 64],
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        sharded = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
        inputs[0] = _to_device(host_inputs[0], device, ttnn.bfloat16, memory_config=sharded)
    with expect_error(RuntimeError, message):
        _run(tuple(inputs), num_heads, beta_logits_column_offset=beta_logits_column_offset)


def test_prepare_chunk_recurrence_mixed_l1(device: ttnn.Device) -> None:
    """The scan may use the same terms with different placements on successive cache hits."""
    case = _UNIT_TEST_CASE
    inputs = _device_inputs(_case_host_inputs(case, seed=52797), device)
    precision = _PRODUCTION_OUTPUT_BF16_MASK
    baseline = _run(inputs, case.num_heads, output_bf16_mask=precision)
    for mask in (0x11, 0x26, 0x7F, 0, 0x11):
        outputs = _run(inputs, case.num_heads, output_bf16_mask=precision, output_l1_mask=mask)
        for i, (actual, expected) in enumerate(zip(outputs, baseline, strict=True)):
            assert actual.memory_config() == (ttnn.L1_MEMORY_CONFIG if mask & (1 << i) else ttnn.DRAM_MEMORY_CONFIG)
            assert actual.dtype == expected.dtype
            torch.testing.assert_close(ttnn.to_torch(actual), ttnn.to_torch(expected), rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,heads,group,updates,key_dim,value_dim",
    [
        pytest.param(640, 12, 3, 3, 128, 64, id="stage"),
        pytest.param(2560, 12, 3, 3, 128, 64, id="full"),
        pytest.param(64, 24, 4, 2, 64, 32, id="two-updates-both-faces"),
    ],
)
def test_prepare_chunk_recurrence_multi_update_terms(device, rows, heads, group, updates, key_dim, value_dim):
    """Compare every live term with expanded KDA, including partial tiles and both scalar faces."""
    generator = torch.Generator().manual_seed(2945)

    def rand(*shape):
        return torch.randn(rows, *shape, generator=generator).bfloat16()

    def owner_order(t):
        return t.reshape(rows, updates, heads // group, group, -1).transpose(1, 2)

    prepare = ttnn.experimental.kda.prepare_chunk_recurrence
    for live in (rows, 1, 11, 22, 31, 32, 33, 638, 639) if rows == 640 else (rows, 33) if rows == 64 else (rows,):
        q, k, v = rand(heads, key_dim), rand(updates, heads, key_dim), rand(updates, heads, value_dim)
        decay, beta = -rand(heads).abs() * 0.125, rand(updates, heads)
        # Slow, saturated, constant and alternating histories in one launch.
        n = heads // 4
        decay[:, :n] *= 0.08
        decay[:, n : 2 * n], decay[:, 2 * n : 3 * n] = -20, 0
        decay[:, 3 * n :] = (rand(n) > 0) * -20
        for x in (k, v, decay, beta):
            x[live:] = torch.nan
        # The first update applies the decay, and only the last emits a query.
        queries, gates = torch.zeros_like(k), torch.zeros_like(beta)
        queries[:, -1], gates[:, 0] = q, decay
        beta = torch.nn.functional.pad(beta, (0, CHUNK_SIZE - heads))
        expanded = (queries, k, torch.nn.functional.pad(v, (0, key_dim - value_dim)), gates, beta)
        compact = (q, owner_order(k), owner_order(v), torch.nn.functional.pad(decay, (0, CHUNK_SIZE - heads)), beta)
        inputs = _device_inputs(tuple(x.reshape(1, rows * updates, -1) for x in expanded), device)
        packed = tuple(
            _to_device(x.reshape(1, rows, -1), device, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
            for x in compact
        )
        opts = dict(
            actual_start=make_actual_start(device, 0),
            actual_end=make_actual_start(device, updates * live),
            output_bf16_mask=_PRODUCTION_OUTPUT_BF16_MASK,
            compute_kernel_config=_production_compute_config(device),
        )
        expected = prepare(*inputs, heads, **opts)
        actual = prepare(*packed, heads, updates_per_token=updates, heads_per_group=group, **opts)
        if live == rows:
            _check_multi_update_scan(device, actual, queries, k, v, gates, beta, opts)
        chunks = -(-(updates * live) // CHUNK_SIZE)
        for a, b in zip(actual, expected, strict=True):
            assert a.dtype == b.dtype and a.shape == b.shape
            torch.testing.assert_close(ttnn.to_torch(a)[:, :chunks], ttnn.to_torch(b)[:, :chunks], atol=0, rtol=0)


def _check_multi_update_scan(device, terms, q, k, v, gates, beta, opts):
    """Run the compact terms through the KDA scan and compare with three serial updates per token."""
    from models.demos.deepseek_v3_d_p.reference.kda.ops import kda_recurrent_reference

    rows, updates, heads, dim = q.shape
    value_dim = v.shape[-1]
    initial = torch.randn(1, heads, dim, dim, generator=torch.Generator().manual_seed(518))
    initial[..., value_dim:] = 0
    state = _to_device(initial[0], device, ttnn.float32)
    output, carry = ttnn.experimental.kda.recurrent_chunk_scan(
        *terms,
        state,
        groups_per_head=1,
        tail_entry_states=state,
        actual_start=opts["actual_start"],
        compute_kernel_config=opts["compute_kernel_config"],
        sequence_parallel_axis=0,
    )
    expected, final = kda_recurrent_reference(
        q.reshape(1, rows * updates, heads, dim),
        k.reshape(1, rows * updates, heads, dim),
        v.reshape(1, rows * updates, heads, value_dim),
        gates.reshape(1, rows * updates, heads, 1).expand(-1, -1, -1, dim),
        beta[:, :, :heads].float().sigmoid().reshape(1, rows * updates, heads),
        initial[..., :value_dim],
    )
    actual = ttnn.to_torch(output).reshape(heads, rows * updates, dim).transpose(0, 1)
    assert not actual.reshape(rows, updates, heads, dim)[:, :-1].count_nonzero()
    for got, want in (
        (actual.transpose(0, 1), expected[0].transpose(0, 1)),
        (ttnn.to_torch(carry).reshape(heads, dim, dim), final[0]),
    ):
        assert not got[..., value_dim:].count_nonzero()
        # Check each family of decay inputs independently.
        for actual_group, reference in zip(
            got[..., :value_dim].float().chunk(4, dim=-3), want.chunk(4, dim=-3), strict=True
        ):
            assert (actual_group - reference).norm() <= 0.02 * reference.norm()


def test_prepare_chunk_recurrence_multi_update_contract(device: ttnn.Device, expect_error: Callable) -> None:
    """Only the explicit compact layout can reinterpret three updates as one row."""
    prepare = ttnn.experimental.kda.prepare_chunk_recurrence
    inputs = _device_inputs(tuple(torch.zeros(1, 64, w) for w in (1536, 4608, 2304, 32, 96)), device)
    with expect_error(RuntimeError, "q and k must match"):
        prepare(*inputs, 12)
    options = dict(updates_per_token=3, heads_per_group=3)
    with expect_error(RuntimeError, "multi-update"):
        prepare(*inputs, 12, **options, beta_logits_column_offset=32)
    for i, width in enumerate((1152, 1536, 5760, 64, 128)):
        malformed = list(inputs)
        malformed[i] = _to_device(torch.zeros(1, 64, width), device, ttnn.bfloat16)
        with expect_error(RuntimeError, "multi-update"):
            prepare(*malformed, 12, **options)
    for updates, group in ((0, 1), (1, 3), (3, 0), (3, 5)):
        with expect_error(RuntimeError, "multi-update"):
            prepare(*inputs, 12, updates_per_token=updates, heads_per_group=group)
    with expect_error(RuntimeError, "whole width"):
        prepare(*inputs, 12, updates_per_token=5)
    with expect_error(RuntimeError, "unpadded 32x32"):
        gate = ttnn.from_torch(
            torch.zeros(1, 64, 32),
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile([16, 32]),
        )
        prepare(*inputs[:3], gate, inputs[4], 12, **options)
    for _ in range(2):
        terms = prepare(*inputs, 12, **options, output_bf16_mask=_PRODUCTION_OUTPUT_BF16_MASK)
        assert [tuple(t.shape) for t in terms] == [
            (12, 6, 32, 128),
            (12, 6, 32, 128),
            (12, 6, 32, 128),
            (12, 6, 32, 32),
            (12, 6, 128, 32),
            (12, 6, 128, 1),
            (12, 6, 32, 32),
        ]


def test_prepare_chunk_recurrence_rejects_invalid_options(device: ttnn.Device, expect_error: Callable) -> None:
    host_inputs = _host_inputs(2, 2, 32, 32)
    inputs = _device_inputs(host_inputs, device)
    with expect_error(RuntimeError, "L1 mask must name only the seven outputs"):
        _run(inputs, 2, output_l1_mask=0x80)
    with expect_error(RuntimeError, "num_heads must be positive"):
        _run(inputs, 0)
    for mask in (0x08, 0x40):
        with expect_error(RuntimeError, "unsupported KDA prep BF16 mask"):
            _run(inputs, 2, output_bf16_mask=mask)

    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
        [64, 64],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    sharded = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    with expect_error(RuntimeError, "output memory layout must be INTERLEAVED, got HEIGHT_SHARDED"):
        _run(inputs, 2, memory_config=sharded)


@pytest.mark.parametrize("output_bf16_mask", [0x00, 0x20, 0x26], ids=["all-fp32", "decay-bf16", "production"])
def test_prepare_chunk_recurrence_scratch_wrap(device: ttnn.Device, output_bf16_mask: int) -> None:
    """Keep row transactions contiguous after inverse scratch advances its DFB cursors."""
    grid = device.compute_with_storage_grid_size()
    work_items_per_core = 32
    chunks = grid.x * grid.y * work_items_per_core
    chunk = _t_inv_numerical_stress_inputs()
    inputs = tuple(x.repeat(1, chunks, 1) for x in chunk)
    key_dim = chunk[3].shape[-1]
    expected = torch.expm1(chunk[3].sum(dim=1)).reshape(1, 1, key_dim, 1).repeat(1, chunks, 1, 1)
    if output_bf16_mask & (1 << 5):
        expected = expected.to(torch.bfloat16).float()
    outputs = _run(
        _device_inputs(inputs, device),
        1,
        output_bf16_mask=output_bf16_mask,
        compute_kernel_config=_production_compute_config(device),
    )
    actual = ttnn.to_torch(outputs[5]).float()
    # final_decay does not depend on the inverse. The old inverse used single-tile
    # transactions in row-sized DFBs, leaving their cursors offset for the next
    # work item; the subsequent row reservation crossed the ring end and corrupted
    # adjacent storage, which surfaced here as a final_decay mismatch.
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.004)


@pytest.mark.parametrize("output_bf16_mask", [0x00, 0x20], ids=["fp32", "decay-bf16"])
def test_prepare_chunk_recurrence_final_decay_keeps_small_decay(device: ttnn.Device, output_bf16_mask: int) -> None:
    """A tiny G_last gives final_decay = expm1(G_last) to relative precision, not exp(G_last) - 1 or zero."""
    num_heads, num_chunks, key_dim, value_dim = 2, 2, 64, 32
    q, k, v, g, beta = _host_inputs(num_heads, num_chunks, key_dim, value_dim)
    # Per-token gates exact in BF16, whose 32 tokens sum exactly: G_last = -2^-12 on channels 0 mod 4 and
    # G_last = -2^-26 on channels 1 mod 4. The other channels keep their random gates.
    g = g.reshape(1, num_chunks * CHUNK_SIZE, num_heads, key_dim)
    g[..., 0::4] = -(2.0**-17)
    g[..., 1::4] = -(2.0**-31)
    g = g.reshape(1, num_chunks * CHUNK_SIZE, num_heads * key_dim)
    outputs = _run(
        _device_inputs((q, k, v, g, beta), device),
        num_heads,
        output_bf16_mask=output_bf16_mask,
        compute_kernel_config=_production_compute_config(device),
    )
    final_decay = ttnn.to_torch(outputs[5]).float()[..., 0]
    bf16 = bool(output_bf16_mask & (1 << 5))

    # expm1(-2^-26) is -2^-26 in FP32 and BF16, while exp(-2^-26) rounds to 1 in FP32, so exp - 1 would give 0.
    tiny = final_decay[:, :, 1::4]
    torch.testing.assert_close(tiny, torch.full_like(tiny, -(2.0**-26)), rtol=0, atol=0)

    # expm1(-2^-12) = -2.441108e-4. The kernel transposes final_decay from a row to a column through source A, which
    # truncates it to TF32 (a 10-bit mantissa) before it is stored, so FP32 output is within 2^-10 of it relatively.
    # In BF16 that truncated value still rounds to -2^-12, the BF16 rounding of expm1(-2^-12).
    small = final_decay[:, :, 0::4]
    expected = torch.expm1(torch.tensor(-(2.0**-12), dtype=torch.float64)).item()
    if bf16:
        torch.testing.assert_close(small, torch.full_like(small, -(2.0**-12)), rtol=0, atol=0)
    else:
        torch.testing.assert_close(small, torch.full_like(small, expected), rtol=2.0**-10, atol=0)


@pytest.mark.parametrize("work_items_per_core,short", [(4, 1), (8, 13), (32, 61)])
@pytest.mark.parametrize("output_bf16_mask", [0x00, 0x26], ids=["all-fp32", "production"])
def test_prepare_chunk_recurrence_uneven_split_inverse(
    device: ttnn.Device, work_items_per_core: int, short: int, output_bf16_mask: int
) -> None:
    """Cores with fewer work items than the largest share still invert in whole-buffer transactions."""
    grid = device.compute_with_storage_grid_size()
    chunks = grid.x * grid.y * work_items_per_core - short
    chunk = _t_inv_numerical_stress_inputs()
    outputs = _run(
        _device_inputs(tuple(x.repeat(1, chunks, 1) for x in chunk), device),
        1,
        output_bf16_mask=output_bf16_mask,
        compute_kernel_config=_production_compute_config(device),
    )
    # Every chunk has the same inputs, so every chunk's T_inv must match the first: an inverse transaction that
    # crossed a ring end corrupted the items of the cores with a smaller share.
    t_inv = ttnn.to_torch(outputs[6]).float().reshape(chunks, -1)
    assert torch.isfinite(t_inv).all()
    torch.testing.assert_close(t_inv, t_inv[:1].expand_as(t_inv), rtol=0, atol=0)

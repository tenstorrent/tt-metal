# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Direct contract coverage for experimental KDA sigmoid-gated RMSNorm."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.reference.kda.ops import sigmoid_gated_rms_norm_reference
from tests.ttnn.integration_tests.kda import kda_performance_model_test_utils as perf_model
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program
from models.demos.deepseek_v3_d_p.tests.measure.determinism import assert_deterministic
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal

pytestmark = [
    run_for_blackhole(),
    pytest.mark.use_module_device({"l1_small_size": 24576}),
]

_BATCH = 1
_SEQUENCE = 64
_NUM_HEADS = 12
_VALUE_DIM = 128
_EPSILON = 1e-5


@dataclass(frozen=True)
class _ProductionCase:
    case_id: str
    num_heads: int
    sequence: int
    expected_duration_ns: int


_PRODUCTION_BATCH = 1
_PRODUCTION_VALUE_DIM = 128
_PRODUCTION_INPUT_DTYPE = ttnn.bfloat16
_PRODUCTION_OUTPUT_DTYPE = ttnn.bfloat16
_PRODUCTION_PERF_MARGIN = 0.05

# Kimi-K3 on Galaxy SP8xTP4: one device's 640 tokens of 24 heads.
# Calibrated on a P150 with an 11x10 grid; the 5% symmetric margin
# covers board and thermal variance while still guarding regressions.
_PRODUCTION_CASES = (_ProductionCase("h24-s640-local", num_heads=24, sequence=640, expected_duration_ns=48_800),)


def _sigmoid_gated_rms_norm_ops(
    input_tensor: torch.Tensor | ttnn.Tensor,
    gate: torch.Tensor | ttnn.Tensor,
    weight: torch.Tensor | ttnn.Tensor,
    output: torch.Tensor | ttnn.Tensor,
) -> tuple[perf_model.FpuOps, perf_model.SfpuOps]:
    tensors = (input_tensor, gate, weight, output)
    if any(any(dimension <= 0 for dimension in tensor.shape) for tensor in tensors):
        raise ValueError("sigmoid-gated RMSNorm tensor shapes must be positive")
    if len(input_tensor.shape) != 3 or len(gate.shape) != 3 or len(weight.shape) != 1 or output.shape != gate.shape:
        raise ValueError("sigmoid-gated RMSNorm tensor shapes are inconsistent")

    batch, sequence, hidden = gate.shape
    value_dim = input_tensor.shape[-1]
    if hidden % value_dim or weight.shape != (value_dim,):
        raise ValueError("sigmoid-gated RMSNorm tensor shapes are inconsistent")
    num_heads = hidden // value_dim
    if input_tensor.shape != (batch * num_heads, sequence, value_dim):
        raise ValueError("sigmoid-gated RMSNorm tensor shapes are inconsistent")

    rows = batch * num_heads * sequence
    elements = rows * value_dim
    return (
        perf_model.FpuOps(
            multiply_ops=4 * elements,
            add_ops=rows,
            reduction_ops=rows * (value_dim - 1),
        ),
        perf_model.SfpuOps(rsqrt_ops=rows, sigmoid_ops=elements),
    )


def _sigmoid_gated_rms_norm_performance(
    input_tensor: ttnn.Tensor,
    gate: ttnn.Tensor,
    weight: ttnn.Tensor,
    output: ttnn.Tensor,
    *,
    measured_ns: float,
    math_fidelity: ttnn.MathFidelity,
) -> perf_model.KdaPerformance:
    fpu, sfpu = _sigmoid_gated_rms_norm_ops(input_tensor, gate, weight, output)
    return perf_model.performance(
        fpu=fpu,
        sfpu=sfpu,
        inputs=(input_tensor, gate, weight),
        outputs=(output,),
        measured_ns=measured_ns,
        math_fidelity=math_fidelity,
    )


def test_sigmoid_gated_rms_norm_work_golden() -> None:
    fpu, sfpu = _sigmoid_gated_rms_norm_ops(
        torch.empty((2, 1, 2)),
        torch.empty((1, 1, 4)),
        torch.empty((2,)),
        torch.empty((1, 1, 4)),
    )

    assert fpu == perf_model.FpuOps(multiply_ops=16, add_ops=2, reduction_ops=2)
    assert sfpu == perf_model.SfpuOps(rsqrt_ops=2, sigmoid_ops=4)


def _torch_dtype(dtype: ttnn.DataType) -> torch.dtype:
    return torch.float32 if dtype == ttnn.float32 else torch.bfloat16


def _host_inputs(
    *,
    batch: int = _BATCH,
    sequence: int = _SEQUENCE,
    num_heads: int = _NUM_HEADS,
    value_dim: int = _VALUE_DIM,
    input_dtype: ttnn.DataType = ttnn.float32,
    seed: int = 319,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(
        batch * num_heads,
        sequence,
        value_dim,
        generator=generator,
        dtype=_torch_dtype(input_dtype),
    )
    gate = torch.randn(batch, sequence, num_heads * value_dim, generator=generator, dtype=torch.bfloat16)
    weight = torch.randn(value_dim, generator=generator, dtype=torch.bfloat16)
    return inputs, gate, weight


def _to_device(
    tensor: torch.Tensor,
    device: ttnn.Device,
    *,
    dtype: ttnn.DataType,
    layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
) -> ttnn.Tensor:
    return ttnn.from_torch(tensor, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _device_inputs(
    device: ttnn.Device,
    *,
    batch: int = _BATCH,
    sequence: int = _SEQUENCE,
    num_heads: int = _NUM_HEADS,
    value_dim: int = _VALUE_DIM,
    input_dtype: ttnn.DataType = ttnn.float32,
    seed: int = 319,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]]:
    host = _host_inputs(
        batch=batch,
        sequence=sequence,
        num_heads=num_heads,
        value_dim=value_dim,
        input_dtype=input_dtype,
        seed=seed,
    )
    inputs, gate, weight = host
    device_tensors = (
        _to_device(inputs, device, dtype=input_dtype),
        _to_device(gate, device, dtype=ttnn.bfloat16),
        _to_device(weight, device, dtype=ttnn.bfloat16),
    )
    return host, device_tensors


def _run(
    input_tt: ttnn.Tensor,
    gate_tt: ttnn.Tensor,
    weight_tt: ttnn.Tensor,
    *,
    num_heads: int = _NUM_HEADS,
    epsilon: float = _EPSILON,
    memory_config: ttnn.MemoryConfig | None = None,
    compute_kernel_config: ttnn.DeviceComputeKernelConfig | None = None,
    output_dtype: ttnn.DataType = ttnn.float32,
    gate_column_offset: int = 0,
    silu_gate: bool = False,
) -> ttnn.Tensor:
    return ttnn.experimental.kda.sigmoid_gated_rms_norm(
        input_tt,
        gate_tt,
        weight_tt,
        num_heads,
        epsilon=epsilon,
        memory_config=memory_config,
        compute_kernel_config=compute_kernel_config,
        output_dtype=output_dtype,
        gate_column_offset=gate_column_offset,
        silu_gate=silu_gate,
    )


def _production_compute_kernel_config(device: ttnn.Device) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _reference(
    host: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    batch: int,
    sequence: int,
    num_heads: int,
    value_dim: int,
    output_dtype: ttnn.DataType,
    silu_gate: bool = False,
) -> torch.Tensor:
    inputs, gate, weight = host
    inputs = inputs.reshape(batch, num_heads, sequence, value_dim).permute(0, 2, 1, 3)
    gate = gate.reshape(batch, sequence, num_heads, value_dim)
    if silu_gate:
        # rms_norm(x) * w * silu(gate) in fp32: the sigmoid reference with its gate factor swapped for silu.
        inputs = inputs.float()
        normalized = inputs * torch.rsqrt(inputs.square().mean(dim=-1, keepdim=True) + _EPSILON)
        gate = gate.float()
        reference = normalized * weight.float() * torch.nn.functional.silu(gate)
    else:
        reference = sigmoid_gated_rms_norm_reference(inputs, gate, weight, eps=_EPSILON)
    return reference.reshape(batch, sequence, num_heads * value_dim).to(_torch_dtype(output_dtype))


def _assert_output_contract(
    output_tt: ttnn.Tensor,
    output: torch.Tensor,
    device_inputs: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor],
    *,
    batch: int,
    sequence: int,
    num_heads: int,
    value_dim: int,
    output_dtype: ttnn.DataType,
) -> None:
    assert output_tt.dtype == output_dtype
    assert output_tt.layout == ttnn.TILE_LAYOUT
    assert output_tt.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    assert tuple(output.shape) == (batch, sequence, num_heads * value_dim)
    assert all(output_tt.buffer_address() != tensor.buffer_address() for tensor in device_inputs)


def _assert_output_accurate(expected: torch.Tensor, actual: torch.Tensor, *, name: str) -> None:
    assert_accurate(expected, actual, name=name, pcc_threshold=0.999, nrmse_threshold=0.004)


def _assert_inputs_unchanged(
    before: tuple[torch.Tensor, ...],
    device_inputs: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor],
) -> None:
    for name, snapshot, tensor in zip(("input", "gate", "weight"), before, device_inputs, strict=True):
        assert_equal(snapshot, ttnn.to_torch(tensor), name=f"{name} immutability", bitwise=True)


@pytest.mark.parametrize(
    "case",
    [
        *(
            pytest.param((input_dtype, output_dtype), id=f"{input_id}-{output_id}")
            for output_dtype, output_id in ((ttnn.float32, "fp32-output"), (ttnn.bfloat16, "bf16-output"))
            for input_dtype, input_id in ((ttnn.float32, "fp32-input"), (ttnn.bfloat16, "bf16-input"))
        ),
        *(pytest.param(case, id=case.case_id) for case in _PRODUCTION_CASES),
    ],
)
def test_sigmoid_gated_rms_norm_is_deterministic(
    device: ttnn.Device, case: tuple[ttnn.DataType, ttnn.DataType] | _ProductionCase
) -> None:
    """The accuracy test's dtype pairs at the small shape, and the production cases."""
    if isinstance(case, _ProductionCase):
        _, (input_tt, gate_tt, weight_tt) = _device_inputs(
            device,
            batch=_PRODUCTION_BATCH,
            sequence=case.sequence,
            num_heads=case.num_heads,
            value_dim=_PRODUCTION_VALUE_DIM,
            input_dtype=_PRODUCTION_INPUT_DTYPE,
        )
        options = dict(
            num_heads=case.num_heads,
            compute_kernel_config=_production_compute_kernel_config(device),
            output_dtype=_PRODUCTION_OUTPUT_DTYPE,
        )
        name = case.case_id
    else:
        input_dtype, output_dtype = case
        _, (input_tt, gate_tt, weight_tt) = _device_inputs(device, input_dtype=input_dtype)
        options, name = dict(output_dtype=output_dtype), f"{input_dtype} to {output_dtype}"

    def run() -> ttnn.Tensor:
        with ttnn.manage_config("throw_exception_on_fallback", True):
            return _run(input_tt, gate_tt, weight_tt, **options)

    assert_deterministic(device, run, name=name, outputs=["output"])


@pytest.mark.parametrize("input_dtype", [ttnn.float32, ttnn.bfloat16], ids=["fp32-input", "bf16-input"])
@pytest.mark.parametrize("output_dtype", [ttnn.float32, ttnn.bfloat16], ids=["fp32-output", "bf16-output"])
def test_sigmoid_gated_rms_norm_is_accurate(
    device: ttnn.Device, input_dtype: ttnn.DataType, output_dtype: ttnn.DataType
) -> None:
    host, device_inputs = _device_inputs(device, input_dtype=input_dtype)
    input_tt, gate_tt, weight_tt = device_inputs
    expected = _reference(
        host,
        batch=_BATCH,
        sequence=_SEQUENCE,
        num_heads=_NUM_HEADS,
        value_dim=_VALUE_DIM,
        output_dtype=output_dtype,
    )
    input_snapshots = tuple(ttnn.to_torch(tensor).clone() for tensor in device_inputs)

    name = f"{input_dtype} to {output_dtype}"
    with ttnn.manage_config("throw_exception_on_fallback", True):
        output_tt = _run(input_tt, gate_tt, weight_tt, output_dtype=output_dtype)
    output = ttnn.to_torch(output_tt)
    _assert_output_contract(
        output_tt,
        output,
        device_inputs,
        batch=_BATCH,
        sequence=_SEQUENCE,
        num_heads=_NUM_HEADS,
        value_dim=_VALUE_DIM,
        output_dtype=output_dtype,
    )
    _assert_output_accurate(expected, output, name=name)
    _assert_inputs_unchanged(input_snapshots, device_inputs)
    ttnn.deallocate(output_tt)


@pytest.mark.parametrize("case", _PRODUCTION_CASES, ids=lambda case: case.case_id)
def test_sigmoid_gated_rms_norm_production_is_accurate(device: ttnn.Device, case: _ProductionCase) -> None:
    host, device_inputs = _device_inputs(
        device,
        batch=_PRODUCTION_BATCH,
        sequence=case.sequence,
        num_heads=case.num_heads,
        value_dim=_PRODUCTION_VALUE_DIM,
        input_dtype=_PRODUCTION_INPUT_DTYPE,
    )
    input_tt, gate_tt, weight_tt = device_inputs
    expected = _reference(
        host,
        batch=_PRODUCTION_BATCH,
        sequence=case.sequence,
        num_heads=case.num_heads,
        value_dim=_PRODUCTION_VALUE_DIM,
        output_dtype=_PRODUCTION_OUTPUT_DTYPE,
    )
    compute_kernel_config = _production_compute_kernel_config(device)

    with ttnn.manage_config("throw_exception_on_fallback", True):
        output_tt = _run(
            input_tt,
            gate_tt,
            weight_tt,
            num_heads=case.num_heads,
            compute_kernel_config=compute_kernel_config,
            output_dtype=_PRODUCTION_OUTPUT_DTYPE,
        )
    output = ttnn.to_torch(output_tt)
    _assert_output_contract(
        output_tt,
        output,
        device_inputs,
        batch=_PRODUCTION_BATCH,
        sequence=case.sequence,
        num_heads=case.num_heads,
        value_dim=_PRODUCTION_VALUE_DIM,
        output_dtype=_PRODUCTION_OUTPUT_DTYPE,
    )
    _assert_output_accurate(expected, output, name=case.case_id)
    ttnn.deallocate(output_tt)


@pytest.mark.requires_host_iommu
@pytest.mark.parametrize("case", _PRODUCTION_CASES, ids=lambda case: case.case_id)
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_sigmoid_gated_rms_norm_production_performance(device: ttnn.Device, case: _ProductionCase) -> None:
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.fail("Real-time profiler must be active for sigmoid-gated RMSNorm performance checks")

    _, (input_tt, gate_tt, weight_tt) = _device_inputs(
        device,
        batch=_PRODUCTION_BATCH,
        sequence=case.sequence,
        num_heads=case.num_heads,
        value_dim=_PRODUCTION_VALUE_DIM,
        input_dtype=_PRODUCTION_INPUT_DTYPE,
    )
    compute_kernel_config = _production_compute_kernel_config(device)

    def run() -> ttnn.Tensor:
        return _run(
            input_tt,
            gate_tt,
            weight_tt,
            num_heads=case.num_heads,
            compute_kernel_config=compute_kernel_config,
            output_dtype=_PRODUCTION_OUTPUT_DTYPE,
        )

    output_tt, perf_record = profile_realtime_program(device, run)
    duration_ns = perf_record["duration_ns"]
    lower = case.expected_duration_ns * (1 - _PRODUCTION_PERF_MARGIN)
    upper = case.expected_duration_ns * (1 + _PRODUCTION_PERF_MARGIN)
    assert output_tt.dtype == _PRODUCTION_OUTPUT_DTYPE
    assert tuple(output_tt.shape) == (
        _PRODUCTION_BATCH,
        case.sequence,
        case.num_heads * _PRODUCTION_VALUE_DIM,
    )
    performance = _sigmoid_gated_rms_norm_performance(
        input_tt,
        gate_tt,
        weight_tt,
        output_tt,
        measured_ns=duration_ns,
        math_fidelity=ttnn.MathFidelity.HiFi4,
    )
    logger.info(
        f"sigmoid-gated RMSNorm {case.case_id}: measured_ns={duration_ns:.0f}, "
        f"reference={case.expected_duration_ns} ns, band=[{lower:.0f}, {upper:.0f}] ns, "
        f"runtime_id={perf_record['runtime_id']}, work={performance.work}, "
        f"ideal_fpu_ns={performance.ideal_fpu_ns:.2f}, ideal_dram_ns={performance.ideal_dram_ns:.2f}, "
        f"ideal_ns={performance.ideal_ns:.2f}, "
        f"fpu_utilization_pct={performance.fpu_utilization_pct:.2f}, "
        f"dram_utilization_pct={performance.dram_utilization_pct:.2f}, "
        f"utilization_pct={performance.utilization_pct:.2f}"
    )
    assert lower <= duration_ns <= upper, (
        f"{case.case_id} duration {duration_ns:.0f} ns outside [{lower:.0f}, {upper:.0f}] ns "
        f"(reference {case.expected_duration_ns} ns, margin +/- {_PRODUCTION_PERF_MARGIN * 100:.0f}%)"
    )


def test_sigmoid_gated_rms_norm_program_key_includes_epsilon(device: ttnn.Device, isolated_program_cache: None) -> None:
    _, (input_tt, gate_tt, weight_tt) = _device_inputs(
        device, batch=1, sequence=32, num_heads=2, value_dim=64, seed=1321
    )
    _run(input_tt, gate_tt, weight_tt, num_heads=2, epsilon=1e-5)
    entries = device.num_program_cache_entries()
    _run(input_tt, gate_tt, weight_tt, num_heads=2, epsilon=2e-5)
    assert device.num_program_cache_entries() == entries + 1
    _run(input_tt, gate_tt, weight_tt, num_heads=2, epsilon=2e-5)
    assert device.num_program_cache_entries() == entries + 1


def test_sigmoid_gated_rms_norm_cache_hit_rebinds_fresh_tensors(
    device: ttnn.Device, isolated_program_cache: None
) -> None:
    host_a, device_inputs_a = _device_inputs(device, batch=1, sequence=32, num_heads=2, value_dim=64, seed=1911)
    host_b, device_inputs_b = _device_inputs(device, batch=1, sequence=32, num_heads=2, value_dim=64, seed=1912)

    output_a = _run(*device_inputs_a, num_heads=2)
    ttnn.synchronize_device(device)
    entries = device.num_program_cache_entries()
    output_b = _run(*device_inputs_b, num_heads=2)
    ttnn.synchronize_device(device)

    assert device.num_program_cache_entries() == entries
    assert all(
        tensor_a.buffer_address() != tensor_b.buffer_address()
        for tensor_a, tensor_b in zip(device_inputs_a, device_inputs_b, strict=True)
    )
    assert output_a.buffer_address() != output_b.buffer_address()

    expected_a = _reference(
        host_a,
        batch=1,
        sequence=32,
        num_heads=2,
        value_dim=64,
        output_dtype=ttnn.float32,
    )
    expected_b = _reference(
        host_b,
        batch=1,
        sequence=32,
        num_heads=2,
        value_dim=64,
        output_dtype=ttnn.float32,
    )
    actual_a = ttnn.to_torch(output_a)
    actual_b = ttnn.to_torch(output_b)
    assert_accurate(expected_a, actual_a, name="cache miss tensors", pcc_threshold=0.999, nrmse_threshold=0.0025)
    assert_accurate(expected_b, actual_b, name="cache hit fresh tensors", pcc_threshold=0.999, nrmse_threshold=0.002)
    assert not torch.equal(actual_a, actual_b)


def test_sigmoid_gated_rms_norm_default_compute_config_matches_explicit_defaults(
    device: ttnn.Device, isolated_program_cache: None
) -> None:
    _, (input_tt, gate_tt, weight_tt) = _device_inputs(device, seed=817)
    implicit = ttnn.to_torch(_run(input_tt, gate_tt, weight_tt))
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
    explicit = ttnn.to_torch(_run(input_tt, gate_tt, weight_tt, compute_kernel_config=explicit_config))
    assert device.num_program_cache_entries() == entries
    assert_equal(implicit, explicit, name="implicit vs explicit production compute defaults", bitwise=True)


def test_sigmoid_gated_rms_norm_exact_math_changes_program_and_output(
    device: ttnn.Device, isolated_program_cache: None
) -> None:
    _, (input_tt, gate_tt, weight_tt) = _device_inputs(device, seed=818)
    approximate = ttnn.to_torch(_run(input_tt, gate_tt, weight_tt))
    entries = device.num_program_cache_entries()
    exact_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    exact = ttnn.to_torch(_run(input_tt, gate_tt, weight_tt, compute_kernel_config=exact_config))
    assert device.num_program_cache_entries() == entries + 1
    assert not torch.equal(approximate, exact)


@pytest.mark.parametrize(
    ("compute_kernel_config", "message"),
    [
        (
            ttnn.types.BlackholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                packer_l1_acc=True,
            ),
            "packer_l1_acc=true is unsupported",
        ),
    ],
    ids=["packer-l1-acc"],
)
def test_sigmoid_gated_rms_norm_rejects_unsupported_compute_config(
    device: ttnn.Device,
    expect_error: Callable,
    compute_kernel_config: ttnn.DeviceComputeKernelConfig,
    message: str,
) -> None:
    _, (input_tt, gate_tt, weight_tt) = _device_inputs(device)
    with expect_error(RuntimeError, message):
        _run(input_tt, gate_tt, weight_tt, compute_kernel_config=compute_kernel_config)


@pytest.mark.parametrize("gate_column_offset", [0, 64], ids=["leading", "offset"])
def test_sigmoid_gated_rms_norm_gate_column_offset_matches_sliced_gate(
    device: ttnn.Device, gate_column_offset: int
) -> None:
    """Reading the gate columns of a wider tensor in place matches passing those columns alone."""
    host, (input_tt, gate_tt, weight_tt) = _device_inputs(device, batch=2, seed=4211)
    gate = host[1]
    batch, sequence, width = gate.shape
    generator = torch.Generator().manual_seed(4212)
    wide = torch.cat(
        (
            torch.randn(batch, sequence, gate_column_offset, generator=generator, dtype=torch.bfloat16),
            gate,
            torch.randn(batch, sequence, 96, generator=generator, dtype=torch.bfloat16),
        ),
        dim=-1,
    )
    wide_tt = _to_device(wide, device, dtype=ttnn.bfloat16)
    expected = _run(input_tt, gate_tt, weight_tt)
    actual = _run(input_tt, wide_tt, weight_tt, gate_column_offset=gate_column_offset)
    assert_equal(ttnn.to_torch(expected), ttnn.to_torch(actual), name="gate_column_offset", bitwise=True)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("host_input", "allocated device tensor"),
        ("input_dtype", "input has unsupported dtype"),
        ("gate_dtype", "gate has unsupported dtype"),
        ("weight_dtype", "weight has unsupported dtype"),
        ("input_layout", "input must use TILE layout"),
        ("gate_shape", "columns at gate_column_offset"),
        ("weight_shape", r"weight must be \[V\]"),
        ("sequence_alignment", "sequence must be positive and tile aligned"),
        ("value_alignment", "value_dim must be positive and tile aligned"),
        ("sharded_input", "input must use interleaved memory"),
    ],
)
def test_sigmoid_gated_rms_norm_rejects_invalid_tensors(
    device: ttnn.Device, expect_error: Callable, case: str, message: str
) -> None:
    input_dtype = ttnn.float32
    sequence = 33 if case == "sequence_alignment" else 32
    value_dim = 100 if case == "value_alignment" else 128
    host = _host_inputs(sequence=sequence, value_dim=value_dim, input_dtype=input_dtype, seed=9321)
    inputs, gate, weight = host
    input_tt = _to_device(inputs, device, dtype=input_dtype)
    gate_tt = _to_device(gate, device, dtype=ttnn.bfloat16)
    weight_tt = _to_device(weight, device, dtype=ttnn.bfloat16)

    if case == "host_input":
        input_tt = ttnn.from_torch(inputs, dtype=input_dtype, layout=ttnn.TILE_LAYOUT)
    elif case == "input_dtype":
        input_tt = _to_device(inputs, device, dtype=ttnn.bfloat8_b)
    elif case == "gate_dtype":
        gate_tt = _to_device(gate.float(), device, dtype=ttnn.float32)
    elif case == "weight_dtype":
        weight_tt = _to_device(weight.float(), device, dtype=ttnn.float32)
    elif case == "input_layout":
        input_tt = _to_device(inputs, device, dtype=input_dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
    elif case == "gate_shape":
        bad_gate = gate[..., :-32]
        gate_tt = _to_device(bad_gate, device, dtype=ttnn.bfloat16)
    elif case == "weight_shape":
        weight_tt = _to_device(weight.reshape(2, -1), device, dtype=ttnn.bfloat16)
    elif case == "sharded_input":
        shard_spec = ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
            [inputs.shape[0] * inputs.shape[1], inputs.shape[2]],
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        sharded_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
        input_tt = _to_device(inputs, device, dtype=input_dtype, memory_config=sharded_config)

    with expect_error(RuntimeError, message):
        _run(input_tt, gate_tt, weight_tt)


@pytest.mark.parametrize(
    ("num_heads", "epsilon", "output_dtype", "gate_column_offset", "message"),
    [
        (0, 1e-5, ttnn.float32, 0, "num_heads must be positive"),
        (5, 1e-5, ttnn.float32, 0, "leading dimension must be divisible"),
        (12, 0.0, ttnn.float32, 0, "epsilon must be finite and positive"),
        (12, float("nan"), ttnn.float32, 0, "epsilon must be finite and positive"),
        (12, 1e-5, ttnn.uint32, 0, "output_dtype must be FLOAT32 or BFLOAT16"),
        (12, 1e-5, ttnn.float32, 16, "gate_column_offset must be tile aligned"),
        (12, 1e-5, ttnn.float32, 64, "columns at gate_column_offset"),
    ],
)
def test_sigmoid_gated_rms_norm_rejects_invalid_options(
    device: ttnn.Device,
    expect_error: Callable,
    num_heads: int,
    epsilon: float,
    output_dtype: ttnn.DataType,
    gate_column_offset: int,
    message: str,
) -> None:
    _, (input_tt, gate_tt, weight_tt) = _device_inputs(device)
    with expect_error(RuntimeError, message):
        _run(
            input_tt,
            gate_tt,
            weight_tt,
            num_heads=num_heads,
            epsilon=epsilon,
            output_dtype=output_dtype,
            gate_column_offset=gate_column_offset,
        )


def test_sigmoid_gated_rms_norm_rejects_sharded_output(device: ttnn.Device, expect_error: Callable) -> None:
    _, (input_tt, gate_tt, weight_tt) = _device_inputs(device)
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
        [_SEQUENCE, _NUM_HEADS * _VALUE_DIM],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    sharded_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    with expect_error(RuntimeError, "output memory configuration must be interleaved"):
        _run(input_tt, gate_tt, weight_tt, memory_config=sharded_config)


_SILU_CASE = dict(batch=2, sequence=256, num_heads=16, value_dim=128)


def _silu_reference(host, output_dtype, silu_gate=True):
    return _reference(host, output_dtype=output_dtype, silu_gate=silu_gate, **_SILU_CASE)


def _silu_inputs(device, gate: torch.Tensor | None = None):
    host, (input_tt, gate_tt, weight_tt) = _device_inputs(device, input_dtype=ttnn.float32, seed=7301, **_SILU_CASE)
    if gate is not None:
        host = (host[0], gate, host[2])
        gate_tt = _to_device(gate, device, dtype=ttnn.bfloat16)
    return host, (input_tt, gate_tt, weight_tt)


def test_sigmoid_gated_rms_norm_silu_gate_is_accurate(device: ttnn.Device) -> None:
    host, (input_tt, gate_tt, weight_tt) = _silu_inputs(device)
    expected = _silu_reference(host, ttnn.bfloat16)
    actual = ttnn.to_torch(_run(input_tt, gate_tt, weight_tt, num_heads=16, output_dtype=ttnn.bfloat16, silu_gate=True))
    assert_accurate(expected, actual, name="silu_gate", pcc_threshold=0.999, nrmse_threshold=0.004)


def test_sigmoid_gated_rms_norm_silu_gate_large_gate_is_finite(device: ttnn.Device) -> None:
    generator = torch.Generator().manual_seed(7302)
    gate = (torch.randn(2, 256, 2048, generator=generator) * 20.0).to(torch.bfloat16)
    flat = gate.view(-1)
    positions = torch.randperm(flat.numel(), generator=generator)[:8]
    flat[positions[:4]] = 100.0
    flat[positions[4:]] = -100.0
    host, (input_tt, gate_tt, weight_tt) = _silu_inputs(device, gate)
    expected = _silu_reference(host, ttnn.bfloat16)
    actual = ttnn.to_torch(_run(input_tt, gate_tt, weight_tt, num_heads=16, output_dtype=ttnn.bfloat16, silu_gate=True))
    assert torch.isfinite(actual.float()).all(), "silu_gate output has NaN/inf for large gate values"
    assert_accurate(expected, actual, name="silu_gate large", pcc_threshold=0.999, nrmse_threshold=0.004)


def test_sigmoid_gated_rms_norm_silu_gate_column_offset_matches_sliced_gate(device: ttnn.Device) -> None:
    offset, width = 6208, 2048
    host, (input_tt, gate_tt, weight_tt) = _silu_inputs(device)
    generator = torch.Generator().manual_seed(7303)
    wide = torch.cat((torch.randn(2, 256, offset, generator=generator, dtype=torch.bfloat16), host[1]), dim=-1)
    assert wide.shape[-1] == offset + width == 8256
    wide_tt = _to_device(wide, device, dtype=ttnn.bfloat16)
    expected = _run(input_tt, gate_tt, weight_tt, num_heads=16, output_dtype=ttnn.bfloat16, silu_gate=True)
    actual = _run(
        input_tt,
        wide_tt,
        weight_tt,
        num_heads=16,
        output_dtype=ttnn.bfloat16,
        gate_column_offset=offset,
        silu_gate=True,
    )
    assert_equal(ttnn.to_torch(expected), ttnn.to_torch(actual), name="silu gate_column_offset", bitwise=True)


def test_sigmoid_gated_rms_norm_silu_gate_program_cache_does_not_alias(
    device: ttnn.Device, isolated_program_cache: None
) -> None:
    host, (input_tt, gate_tt, weight_tt) = _silu_inputs(device)
    results = []
    for silu in (False, True, False):
        expected = _silu_reference(host, ttnn.bfloat16, silu_gate=silu)
        actual = ttnn.to_torch(
            _run(input_tt, gate_tt, weight_tt, num_heads=16, output_dtype=ttnn.bfloat16, silu_gate=silu)
        )
        assert_accurate(expected, actual, name=f"cache silu={silu}", pcc_threshold=0.999, nrmse_threshold=0.004)
        results.append(actual)
    assert not torch.equal(results[0], results[1]), "silu and sigmoid outputs must differ"
    assert torch.equal(results[0], results[2]), "sigmoid output changed after the silu run"

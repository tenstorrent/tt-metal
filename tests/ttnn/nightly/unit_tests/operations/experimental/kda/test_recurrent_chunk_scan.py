# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Direct contract coverage for experimental KDA recurrent chunk scan."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher
from tests.ttnn.nightly.unit_tests.operations.experimental.kda import kda_performance_model_test_utils as perf_model
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.recurrent_chunk_scan_test_utils import (
    BF16_ALLOWED,
    CHUNK_SIZE,
    PROTOCOL_NAMES,
    assert_outputs_accurate,
    assert_runtime_contract,
    device_protocol,
    host_protocol,
    initial_state,
    one_core_height_sharded,
    recurrent_oracle,
    run_recurrent,
    to_device,
)
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import (
    make_actual_start,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.determinism import assert_deterministic

pytestmark = [
    run_for_blackhole(),
    pytest.mark.use_module_device({"l1_small_size": 24576}),
]


@dataclass(frozen=True)
class _PerformanceCase:
    case_id: str
    batch_heads: int
    num_chunks: int
    key_dim: int
    value_dim: int
    expected_duration_ns: int


_PERF_REGRESSION_MARGIN = 0.05
_REGRESSION_CASE = _PerformanceCase(
    "bh2-n4-k32-v64",
    batch_heads=2,
    num_chunks=4,
    key_dim=32,
    value_dim=64,
    expected_duration_ns=13_299,
)
# TODO: Switch to Galaxy SP8xTP4's per-device shape (24 heads, 20 chunks) once the scan's time at that shape is
# deterministic; on an 11x10 grid each head gets 2 value blocks and single calls vary by tens of percent.
_PRODUCTION_CASE = _PerformanceCase(
    "pr7-leaf-bh96-n20-k128-v128",
    batch_heads=96,
    num_chunks=20,
    key_dim=128,
    value_dim=128,
    expected_duration_ns=368_665,
)
_PRODUCTION_BF16 = frozenset({"kd", "q_decay", "final_decay"})


def _recurrent_chunk_scan_ops(
    inputs: Sequence[torch.Tensor | ttnn.Tensor],
    state: torch.Tensor | ttnn.Tensor,
    outputs: Sequence[torch.Tensor | ttnn.Tensor],
) -> tuple[perf_model.FpuOps, perf_model.SfpuOps]:
    if len(inputs) != 7 or len(outputs) != 2:
        raise ValueError("recurrent chunk scan requires seven protocol inputs and two outputs")
    tensors = (*inputs, state, *outputs)
    if any(any(dimension <= 0 for dimension in tensor.shape) for tensor in tensors):
        raise ValueError("recurrent chunk-scan tensor shapes must be positive")
    if any(len(tensor.shape) != 4 for tensor in inputs) or len(state.shape) != 3:
        raise ValueError("recurrent chunk-scan tensor shapes are inconsistent")

    batch_heads, num_chunks, chunk_size, value_dim = inputs[0].shape
    key_dim = inputs[1].shape[-1]
    expected_input_shapes = (
        (batch_heads, num_chunks, CHUNK_SIZE, value_dim),
        (batch_heads, num_chunks, CHUNK_SIZE, key_dim),
        (batch_heads, num_chunks, CHUNK_SIZE, key_dim),
        (batch_heads, num_chunks, CHUNK_SIZE, CHUNK_SIZE),
        (batch_heads, num_chunks, key_dim, CHUNK_SIZE),
        (batch_heads, num_chunks, key_dim, 1),
        (batch_heads, num_chunks, CHUNK_SIZE, CHUNK_SIZE),
    )
    if (
        chunk_size != CHUNK_SIZE
        or any(tensor.shape != expected for tensor, expected in zip(inputs, expected_input_shapes, strict=True))
        or state.shape != (batch_heads, key_dim, value_dim)
        or outputs[0].shape != (batch_heads, num_chunks * CHUNK_SIZE, value_dim)
        or outputs[1].shape != state.shape
    ):
        raise ValueError("recurrent chunk-scan tensor shapes are inconsistent")

    instances = batch_heads * num_chunks
    return (
        perf_model.FpuOps(
            matrix_flops=instances * (6 * CHUNK_SIZE * key_dim * value_dim + 4 * CHUNK_SIZE**2 * value_dim),
            multiply_ops=instances * key_dim * value_dim,
            add_ops=instances * 2 * CHUNK_SIZE * value_dim,
        ),
        perf_model.SfpuOps(),
    )


def _recurrent_chunk_scan_performance(
    inputs: Sequence[ttnn.Tensor],
    state: ttnn.Tensor,
    outputs: Sequence[ttnn.Tensor],
    *,
    measured_ns: float,
    math_fidelity: ttnn.MathFidelity,
) -> perf_model.KdaPerformance:
    fpu, sfpu = _recurrent_chunk_scan_ops(inputs, state, outputs)
    return perf_model.performance(
        fpu=fpu,
        sfpu=sfpu,
        inputs=(*inputs, state),
        outputs=outputs,
        measured_ns=measured_ns,
        math_fidelity=math_fidelity,
    )


def test_recurrent_chunk_scan_work_golden() -> None:
    inputs = (
        torch.empty((1, 1, 32, 1)),
        torch.empty((1, 1, 32, 2)),
        torch.empty((1, 1, 32, 2)),
        torch.empty((1, 1, 32, 32)),
        torch.empty((1, 1, 2, 32)),
        torch.empty((1, 1, 2, 1)),
        torch.empty((1, 1, 32, 32)),
    )
    fpu, sfpu = _recurrent_chunk_scan_ops(
        inputs,
        torch.empty((1, 2, 1)),
        (torch.empty((1, 32, 1)), torch.empty((1, 2, 1))),
    )

    assert fpu == perf_model.FpuOps(matrix_flops=4480, multiply_ops=2, add_ops=64)
    assert sfpu == perf_model.SfpuOps()


# (batch_heads, num_chunks, key_dim, value_dim, bf16 outputs, input memory, output memory): the contract cases, which the
# determinism test checks too.
_CONTRACT_CASES = {
    "single-chunk-fp32": (2, 1, 32, 32, frozenset(), ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    "three-chunk-all-allowed-bf16": (2, 3, 32, 64, BF16_ALLOWED, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    "production-four-chunk": (
        2,
        4,
        32,
        64,
        frozenset({"kd", "q_decay", "final_decay"}),
        ttnn.DRAM_MEMORY_CONFIG,
        ttnn.DRAM_MEMORY_CONFIG,
    ),
    "grouped-batch-heads": (6, 2, 64, 32, frozenset(), ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    # Five key tiles: the state update's DST blocks must divide them (one row of one column with FP32 DST).
    "wide-key": (2, 2, 160, 32, frozenset(), ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    # Six key rows: the state update's DST blocks must divide them (three rows of one column with FP32 DST).
    "six-key-tiles": (1, 2, 192, 32, frozenset(), ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    "value-sharding-above-eight-heads": (9, 2, 32, 64, frozenset(), ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
}


@pytest.mark.parametrize(
    ("batch_heads", "num_chunks", "key_dim", "value_dim", "bf16_names", "input_memory", "output_memory"),
    [pytest.param(*values, id=case_id) for case_id, values in _CONTRACT_CASES.items()],
)
def test_recurrent_chunk_scan_contract(
    zero_actual_start,
    device: ttnn.Device,
    batch_heads: int,
    num_chunks: int,
    key_dim: int,
    value_dim: int,
    bf16_names: frozenset[str],
    output_memory: ttnn.MemoryConfig,
    input_memory: ttnn.MemoryConfig,
) -> None:
    host_inputs = host_protocol(batch_heads, num_chunks, key_dim, value_dim, bf16_names=bf16_names)
    host_state = initial_state(batch_heads, key_dim, value_dim)
    expected = recurrent_oracle(host_inputs, host_state)
    inputs = tuple(to_device(tensor, device, memory_config=input_memory) for tensor in host_inputs)
    state = to_device(host_state, device, memory_config=input_memory)

    assert_runtime_contract(
        (*inputs, state),
        lambda: run_recurrent(inputs, state, memory_config=output_memory, actual_start=zero_actual_start),
        expected,
        names=("token_output", "final_state"),
        dtypes=(ttnn.bfloat16, ttnn.float32),
        shapes=((batch_heads, num_chunks * CHUNK_SIZE, value_dim), (batch_heads, key_dim, value_dim)),
        expected_memory_config=output_memory,
        nrmse_threshold=0.004,
    )


def _regression_inputs(
    device: ttnn.Device,
    *,
    protocol_seed: int,
    state_seed: int,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, tuple[ttnn.Tensor, ...], ttnn.Tensor]:
    case = _REGRESSION_CASE
    host_inputs = host_protocol(
        case.batch_heads,
        case.num_chunks,
        case.key_dim,
        case.value_dim,
        seed=protocol_seed,
    )
    host_state = initial_state(case.batch_heads, case.key_dim, case.value_dim, seed=state_seed)
    return host_inputs, host_state, device_protocol(host_inputs, device), to_device(host_state, device)


def _production_inputs(
    device: ttnn.Device,
    *,
    protocol_seed: int,
    state_seed: int,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, tuple[ttnn.Tensor, ...], ttnn.Tensor]:
    case = _PRODUCTION_CASE
    host_inputs = host_protocol(
        case.batch_heads,
        case.num_chunks,
        case.key_dim,
        case.value_dim,
        bf16_names=_PRODUCTION_BF16,
        seed=protocol_seed,
    )
    host_state = initial_state(case.batch_heads, case.key_dim, case.value_dim, seed=state_seed)
    return host_inputs, host_state, device_protocol(host_inputs, device), to_device(host_state, device)


def _production_compute_config(device: ttnn.Device) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


@pytest.mark.parametrize("case", ["regression", *_CONTRACT_CASES])
def test_recurrent_chunk_scan_is_deterministic(zero_actual_start, device: ttnn.Device, case: str) -> None:
    if case == "regression":
        _, _, inputs, state = _regression_inputs(device, protocol_seed=1441, state_seed=1442)
        output_memory = None
    else:
        batch_heads, num_chunks, key_dim, value_dim, bf16_names, input_memory, output_memory = _CONTRACT_CASES[case]
        host_inputs = host_protocol(batch_heads, num_chunks, key_dim, value_dim, bf16_names=bf16_names)
        inputs = tuple(to_device(tensor, device, memory_config=input_memory) for tensor in host_inputs)
        state = to_device(initial_state(batch_heads, key_dim, value_dim), device, memory_config=input_memory)
    assert_deterministic(
        device,
        lambda: run_recurrent(inputs, state, memory_config=output_memory, actual_start=zero_actual_start),
        name=f"recurrent {case}",
        outputs=["token_output", "final_state"],
    )


def test_recurrent_chunk_scan_regression_is_accurate(zero_actual_start, device: ttnn.Device) -> None:
    case = _REGRESSION_CASE
    host_inputs, host_state, inputs, state = _regression_inputs(device, protocol_seed=1441, state_seed=1442)
    expected = recurrent_oracle(host_inputs, host_state)
    reference = run_recurrent(inputs, state, actual_start=zero_actual_start)
    for name, golden, output in zip(("token_output", "final_state"), expected, reference, strict=True):
        assert_accurate(
            golden,
            ttnn.to_torch(output),
            name=f"regression recurrent {name}",
            pcc_threshold=0.999,
            nrmse_threshold=0.006,
        )
    assert tuple(reference[0].shape) == (
        case.batch_heads,
        case.num_chunks * CHUNK_SIZE,
        case.value_dim,
    )
    for output in reference:
        ttnn.deallocate(output)


def test_recurrent_chunk_scan_cache_hit_rebinds_fresh_tensors(
    zero_actual_start, device: ttnn.Device, isolated_program_cache: None
) -> None:
    host_a, state_a_host, inputs_a, state_a = _regression_inputs(device, protocol_seed=1911, state_seed=1913)
    host_b, state_b_host, inputs_b, state_b = _regression_inputs(device, protocol_seed=1912, state_seed=1914)
    outputs_a = run_recurrent(inputs_a, state_a, actual_start=zero_actual_start)
    ttnn.synchronize_device(device)
    entries = device.num_program_cache_entries()
    outputs_b = run_recurrent(inputs_b, state_b, actual_start=zero_actual_start)
    ttnn.synchronize_device(device)

    assert device.num_program_cache_entries() == entries
    assert all(a.buffer_address() != b.buffer_address() for a, b in zip(inputs_a, inputs_b, strict=True))
    assert state_a.buffer_address() != state_b.buffer_address()
    assert all(a.buffer_address() != b.buffer_address() for a, b in zip(outputs_a, outputs_b, strict=True))
    assert_outputs_accurate(
        recurrent_oracle(host_a, state_a_host),
        outputs_a,
        names=("token_output", "final_state"),
        context="cache miss tensors",
        nrmse_threshold=0.006,
    )
    assert_outputs_accurate(
        recurrent_oracle(host_b, state_b_host),
        outputs_b,
        names=("token_output", "final_state"),
        context="cache hit fresh tensors",
        nrmse_threshold=0.006,
    )


def test_recurrent_chunk_scan_default_compute_config_matches_explicit_defaults(
    zero_actual_start, device: ttnn.Device, isolated_program_cache: None
) -> None:
    _, _, inputs, state = _regression_inputs(device, protocol_seed=817, state_seed=817)
    implicit = run_recurrent(inputs, state, actual_start=zero_actual_start)
    entries = device.num_program_cache_entries()
    explicit_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
        dst_full_sync_en=False,
        throttle_level=ttnn.ThrottleLevel.NO_THROTTLE,
    )
    explicit = run_recurrent(inputs, state, compute_kernel_config=explicit_config, actual_start=zero_actual_start)
    assert device.num_program_cache_entries() == entries
    for name, implicit_tt, explicit_tt in zip(("token_output", "final_state"), implicit, explicit, strict=True):
        assert_equal(
            ttnn.to_torch(implicit_tt), ttnn.to_torch(explicit_tt), name=f"{name} explicit defaults", bitwise=True
        )


def test_recurrent_chunk_scan_approximate_math_uses_distinct_accurate_program(
    zero_actual_start, device: ttnn.Device, isolated_program_cache: None
) -> None:
    host_inputs, host_state, inputs, state = _regression_inputs(device, protocol_seed=818, state_seed=818)
    exact = run_recurrent(inputs, state, actual_start=zero_actual_start)
    entries = device.num_program_cache_entries()
    approximate_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    approximate = run_recurrent(inputs, state, compute_kernel_config=approximate_config, actual_start=zero_actual_start)
    assert device.num_program_cache_entries() == entries + 1
    expected = recurrent_oracle(host_inputs, host_state)
    assert_outputs_accurate(
        expected, exact, names=("token_output", "final_state"), context="exact recurrent math", nrmse_threshold=0.006
    )
    assert_outputs_accurate(
        expected,
        approximate,
        names=("token_output", "final_state"),
        context="approximate recurrent math",
        nrmse_threshold=0.006,
    )


@pytest.mark.parametrize(
    ("packer_l1_acc", "fp32_dest_acc_en", "message"),
    [
        pytest.param(True, True, "packer_l1_acc=true is unsupported", id="packer-l1-acc"),
        pytest.param(False, False, "fp32_dest_acc_en=false is unsupported", id="bf16-dst"),
    ],
)
def test_recurrent_chunk_scan_rejects_unsupported_compute_config(
    zero_actual_start,
    device: ttnn.Device,
    expect_error: Callable,
    packer_l1_acc: bool,
    fp32_dest_acc_en: bool,
    message: str,
) -> None:
    _, _, inputs, state = _regression_inputs(device, protocol_seed=819, state_seed=819)
    unsupported_config = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=packer_l1_acc,
    )
    with expect_error(RuntimeError, message):
        run_recurrent(inputs, state, compute_kernel_config=unsupported_config, actual_start=zero_actual_start)


def _state_only_protocol(final_decay: float) -> tuple[torch.Tensor, ...]:
    """One K=V=32 chunk whose only state change is final_decay * S: zero values, keys and update."""
    zeros = torch.zeros(1, 1, CHUNK_SIZE, 32)
    identity = torch.eye(CHUNK_SIZE).reshape(1, 1, CHUNK_SIZE, CHUNK_SIZE)
    return (
        zeros,  # v_beta
        zeros,  # kd
        zeros,  # q_decay
        torch.zeros(1, 1, CHUNK_SIZE, CHUNK_SIZE),  # intra
        torch.zeros(1, 1, 32, CHUNK_SIZE),  # k_dec_t
        torch.full((1, 1, 32, 1), final_decay),  # final_decay
        identity,  # t_inv
    )


@pytest.mark.parametrize(
    ("seed_value", "final_decay", "expected_value"),
    [
        # 1 + 2^-20 is not representable in a TF32 source register: the seed and the final state copy through FP32.
        pytest.param(1.0 + 2.0**-20, 0.0, 1.0 + 2.0**-20, id="exact-seed-and-final-state"),
        # A forgotten fraction of 2^-12 next to 1: exp(-2^-12) rounds to 1 in BF16, its complement is exact.
        pytest.param(1.0, -(2.0**-12), 1.0 - 2.0**-12, id="small-change-near-one"),
    ],
)
def test_recurrent_chunk_scan_keeps_fp32_state(
    zero_actual_start, device: ttnn.Device, seed_value: float, final_decay: float, expected_value: float
) -> None:
    """The state is seeded, updated by S + (final_decay * S + k_dec_t @ U), and returned without a source register."""
    inputs = device_protocol(_state_only_protocol(final_decay), device)
    state = to_device(torch.full((1, 32, 32), seed_value), device)
    _, final_state = run_recurrent(inputs, state, actual_start=zero_actual_start)
    assert_equal(torch.full((1, 32, 32), expected_value), ttnn.to_torch(final_state), name="final state", bitwise=True)


def test_recurrent_chunk_scan_updates_state_in_multi_row_partial_width_blocks(
    zero_actual_start, device: ttnn.Device
) -> None:
    """Two key tiles by five value tiles on one core: with FP32 DST the state update's DST blocks are two key rows
    of one value column, so each block's tiles are not consecutive in the state and must be packed by index."""
    key_dim, value_dim = 64, 160
    value_tiles = value_dim // 32
    grid = device.compute_with_storage_grid_size()
    # Five value tiles split only into five blocks; with more heads than fit five to a grid line, no core shares a
    # head and each core holds all five value tiles.
    batch_heads = max((grid.x // value_tiles) * grid.y, (grid.y // value_tiles) * grid.x) + 1
    assert batch_heads <= grid.x * grid.y
    host_inputs = host_protocol(batch_heads, 2, key_dim, value_dim, bf16_names=frozenset())
    host_state = initial_state(batch_heads, key_dim, value_dim)
    expected = recurrent_oracle(host_inputs, host_state)
    inputs = device_protocol(host_inputs, device)
    state = to_device(host_state, device)
    actual = run_recurrent(inputs, state, actual_start=zero_actual_start)
    assert_outputs_accurate(
        expected,
        actual,
        names=("token_output", "final_state"),
        context=f"{batch_heads} heads, K={key_dim}, V={value_dim}",
        nrmse_threshold=0.004,
    )


@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_recurrent_chunk_scan_regression_performance(zero_actual_start, device: ttnn.Device) -> None:
    case = _REGRESSION_CASE
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.fail("Real-time profiler must be active for recurrent chunk-scan performance checks")
    _, _, inputs, state = _regression_inputs(device, protocol_seed=117, state_seed=117)

    def run() -> list[ttnn.Tensor]:
        return run_recurrent(inputs, state, actual_start=zero_actual_start)

    outputs, perf_record = profile_realtime_program(device, run)
    duration_ns = perf_record["duration_ns"]
    assert tuple(outputs[0].shape) == (
        case.batch_heads,
        case.num_chunks * CHUNK_SIZE,
        case.value_dim,
    )
    performance = _recurrent_chunk_scan_performance(
        inputs,
        state,
        outputs,
        measured_ns=duration_ns,
        math_fidelity=ttnn.MathFidelity.HiFi4,
    )
    logger.info(
        f"recurrent chunk scan regression {case.case_id}: measured_ns={duration_ns:.0f}, "
        f"runtime_id={perf_record['runtime_id']}, work={performance.work}, "
        f"ideal_fpu_ns={performance.ideal_fpu_ns:.2f}, ideal_dram_ns={performance.ideal_dram_ns:.2f}, "
        f"ideal_ns={performance.ideal_ns:.2f}, "
        f"fpu_utilization_pct={performance.fpu_utilization_pct:.2f}, "
        f"dram_utilization_pct={performance.dram_utilization_pct:.2f}, "
        f"utilization_pct={performance.utilization_pct:.2f}"
    )
    upper = case.expected_duration_ns * (1 + _PERF_REGRESSION_MARGIN)
    assert duration_ns <= upper, (
        f"{case.case_id} duration {duration_ns:.0f} ns exceeds {upper:.0f} ns "
        f"(reference {case.expected_duration_ns} ns, upper margin {_PERF_REGRESSION_MARGIN * 100:.0f}%)"
    )


@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_recurrent_chunk_scan_production_performance(zero_actual_start, device: ttnn.Device) -> None:
    case = _PRODUCTION_CASE
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.fail("Real-time profiler must be active for recurrent chunk-scan performance checks")
    _, _, inputs, state = _production_inputs(device, protocol_seed=117, state_seed=117)
    compute_config = _production_compute_config(device)

    def run() -> list[ttnn.Tensor]:
        return run_recurrent(
            inputs,
            state,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=compute_config,
            actual_start=zero_actual_start,
        )

    outputs, perf_record = profile_realtime_program(device, run)
    duration_ns = perf_record["duration_ns"]
    assert tuple(outputs[0].shape) == (
        case.batch_heads,
        case.num_chunks * CHUNK_SIZE,
        case.value_dim,
    )
    assert outputs[0].memory_config() == ttnn.DRAM_MEMORY_CONFIG
    performance = _recurrent_chunk_scan_performance(
        inputs,
        state,
        outputs,
        measured_ns=duration_ns,
        math_fidelity=ttnn.MathFidelity.HiFi2,
    )
    logger.info(
        f"recurrent chunk scan production {case.case_id}: measured_ns={duration_ns:.0f}, "
        f"runtime_id={perf_record['runtime_id']}, work={performance.work}, "
        f"ideal_fpu_ns={performance.ideal_fpu_ns:.2f}, ideal_dram_ns={performance.ideal_dram_ns:.2f}, "
        f"ideal_ns={performance.ideal_ns:.2f}, "
        f"fpu_utilization_pct={performance.fpu_utilization_pct:.2f}, "
        f"dram_utilization_pct={performance.dram_utilization_pct:.2f}, "
        f"utilization_pct={performance.utilization_pct:.2f}"
    )
    upper = case.expected_duration_ns * (1 + _PERF_REGRESSION_MARGIN)
    assert duration_ns <= upper, (
        f"{case.case_id} duration {duration_ns:.0f} ns exceeds {upper:.0f} ns "
        f"(reference {case.expected_duration_ns} ns, upper margin {_PERF_REGRESSION_MARGIN * 100:.0f}%)"
    )


@pytest.mark.parametrize("host_index", range(7))
def test_recurrent_chunk_scan_rejects_host_protocol_inputs(
    zero_actual_start, device: ttnn.Device, expect_error: Callable, host_index: int
) -> None:
    host_inputs = host_protocol(2, 2, 32, 32)
    inputs = list(device_protocol(host_inputs, device))
    host = host_inputs[host_index]
    dtype = ttnn.bfloat16 if host.dtype == torch.bfloat16 else ttnn.float32
    inputs[host_index] = ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    state = to_device(initial_state(2, 32, 32), device)
    with expect_error(RuntimeError, f"{PROTOCOL_NAMES[host_index]} must be an allocated device tensor"):
        run_recurrent(tuple(inputs), state, actual_start=zero_actual_start)


def test_recurrent_chunk_scan_rejects_host_group_entry_states(
    zero_actual_start, device: ttnn.Device, expect_error: Callable
) -> None:
    inputs = device_protocol(host_protocol(2, 2, 32, 32), device)
    state = ttnn.from_torch(initial_state(2, 32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    with expect_error(RuntimeError, "group_entry_states must be an allocated device tensor"):
        run_recurrent(inputs, state, actual_start=zero_actual_start)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("v_beta_dtype", "v_beta must be FLOAT32 or BFLOAT16"),
        ("intra_dtype", "intra must be FLOAT32"),
        ("t_inv_dtype", "t_inv must be FLOAT32"),
        ("layout", "kd must use TILE layout"),
        ("rank", "v_beta must be rank 4"),
        ("shape", "kd shape mismatch"),
        ("chunk", "v_beta shape mismatch"),
        ("key_alignment", "K and V must be positive and tile aligned"),
        ("value_alignment", "K and V must be positive and tile aligned"),
        ("sharded", "v_beta must use interleaved memory"),
        ("state_dtype", "group_entry_states must be FLOAT32"),
        ("state_rank", "group_entry_states must be rank 3"),
        ("state_shape", "group_entry_states shape mismatch"),
        ("output_sharded", "output memory layout must be INTERLEAVED, got HEIGHT_SHARDED"),
    ],
)
def test_recurrent_chunk_scan_rejects_invalid_inputs(
    zero_actual_start, device: ttnn.Device, expect_error: Callable, case: str, message: str
) -> None:
    host_inputs = list(host_protocol(2, 2, 32, 32))
    inputs = list(device_protocol(host_inputs, device))
    host_state = initial_state(2, 32, 32)
    state = to_device(host_state, device)
    memory_config = None
    if case == "v_beta_dtype":
        inputs[0] = to_device(host_inputs[0], device, dtype=ttnn.bfloat8_b)
    elif case == "intra_dtype":
        inputs[3] = to_device(host_inputs[3], device, dtype=ttnn.bfloat16)
    elif case == "t_inv_dtype":
        inputs[6] = to_device(host_inputs[6], device, dtype=ttnn.bfloat16)
    elif case == "layout":
        inputs[1] = to_device(host_inputs[1], device, layout=ttnn.ROW_MAJOR_LAYOUT)
    elif case == "rank":
        inputs[0] = to_device(host_inputs[0].reshape(2, 64, 32), device)
    elif case == "shape":
        inputs[1] = to_device(host_inputs[1][:, :1], device)
    elif case == "chunk":
        inputs[0] = to_device(torch.randn(2, 2, 64, 32), device)
    elif case == "key_alignment":
        inputs[1] = to_device(torch.randn(2, 2, 32, 48), device)
    elif case == "value_alignment":
        inputs[0] = to_device(torch.randn(2, 2, 32, 48), device)
    elif case == "sharded":
        inputs[0] = to_device(host_inputs[0], device, memory_config=one_core_height_sharded((128, 32)))
    elif case == "state_dtype":
        state = to_device(host_state, device, dtype=ttnn.bfloat16)
    elif case == "state_rank":
        state = to_device(host_state.reshape(2, 1, 32, 32), device)
    elif case == "state_shape":
        state = to_device(host_state[:, :, :16], device)
    elif case == "output_sharded":
        memory_config = one_core_height_sharded((128, 32))
    with expect_error(RuntimeError, message):
        run_recurrent(tuple(inputs), state, memory_config=memory_config, actual_start=zero_actual_start)


def test_recurrent_chunk_scan_requires_group_entry_states(
    zero_actual_start, device: ttnn.Device, expect_error: Callable
) -> None:
    inputs = device_protocol(host_protocol(2, 2, 32, 32), device)
    with expect_error(TypeError, "incompatible function arguments"):
        ttnn.experimental.kda.recurrent_chunk_scan(
            *inputs, actual_start=zero_actual_start, tail_entry_states=to_device(initial_state(2, 32, 32), device)
        )


@pytest.mark.parametrize(
    "removed_keyword", ["chunk_size", "state_only", "identity_tile", "summary_pair", "output_bf16"]
)
def test_recurrent_chunk_scan_does_not_expose_prototype_modes(
    zero_actual_start, device: ttnn.Device, expect_error: Callable, removed_keyword: str
) -> None:
    inputs = device_protocol(host_protocol(2, 2, 32, 32), device)
    state = to_device(initial_state(2, 32, 32), device)
    with expect_error(TypeError, "incompatible function arguments"):
        ttnn.experimental.kda.recurrent_chunk_scan(
            *inputs, state, actual_start=zero_actual_start, tail_entry_states=state, **{removed_keyword: True}
        )


@pytest.mark.parametrize("width", [32, 128])
def test_padding_scan_preserves_valid_group_states(device, width):
    """Shortening one trace preserves group indices and the fixed-slot final carry."""
    from tests.ttnn.nightly.unit_tests.operations.experimental.kda.test_prepare_chunk_recurrence import (
        _device_inputs,
        _host_inputs,
        _run,
    )

    heads, groups, chunks_per_group = 2, 4, 2
    inputs = _device_inputs(_host_inputs(heads, groups * chunks_per_group, width, width, seed=1912), device)
    prepared = _run(inputs, heads)
    prepared_host = [ttnn.to_torch(t) for t in prepared]
    grouped = [ttnn.reshape(t, (heads * groups, chunks_per_group, *tuple(t.shape)[2:])) for t in prepared]
    initial_host = torch.randn(heads, groups, width, width, generator=torch.Generator().manual_seed(219)) * 0.1

    def upload(host, dtype=ttnn.float32):
        return ttnn.from_torch(host.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    initial = upload(initial_host.reshape(heads * groups, width, width))
    tail = upload(initial_host[:, 0])
    start, end = make_actual_start(device, 0), make_actual_start(device, 256)

    def run():
        return ttnn.experimental.kda.recurrent_chunk_scan(
            *grouped, initial, groups_per_head=groups, actual_start=start, actual_end=end, tail_entry_states=tail
        )

    for _ in range(2):
        for tensor in run():
            ttnn.deallocate(tensor)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    output, states = run()
    ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        for length in (256, 32, 96, 160, 224, 128, 32, 256):
            source = make_actual_start(device, length)
            ttnn.copy(source, end)
            ttnn.deallocate(source)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            observed = ttnn.to_torch(states).reshape(heads, groups, width, width)
            active_groups = (length + 63) // 64
            for group in range(active_groups):
                begin = group * chunks_per_group
                count = min(chunks_per_group, length // 32 - begin)
                terms = [
                    upload(host[:, begin : begin + count], tensor.dtype)
                    for host, tensor in zip(prepared_host, prepared, strict=True)
                ]
                seed = upload(initial_host[:, group])
                expected_output, expected_state = ttnn.experimental.kda.recurrent_chunk_scan(
                    *terms, seed, actual_start=start, tail_entry_states=seed
                )
                expected = ttnn.to_torch(expected_state)
                torch.testing.assert_close(observed[:, group], expected, rtol=0, atol=0)
                if group == active_groups - 1:
                    torch.testing.assert_close(observed[:, -1], expected, rtol=0, atol=0)
                for tensor in (*terms, seed, expected_output, expected_state):
                    ttnn.deallocate(tensor)
    finally:
        ttnn.release_trace(device, trace)
        for tensor in (output, states, initial, tail, start, end, *grouped, *inputs):
            ttnn.deallocate(tensor)


def test_sp_payload_contracts(device, expect_error):
    """Missing and stray SP payloads fail at the owning operation boundary."""
    inputs = device_protocol(host_protocol(2, 4, 32, 32), device)
    seed = to_device(initial_state(2, 32, 32), device)
    actual_start = make_actual_start(device, 32)
    for kwargs in ({"actual_start": actual_start}, {"tail_entry_states": seed}):
        with expect_error(TypeError, "incompatible function arguments"):
            ttnn.experimental.kda.recurrent_chunk_scan(*inputs, seed, **kwargs)

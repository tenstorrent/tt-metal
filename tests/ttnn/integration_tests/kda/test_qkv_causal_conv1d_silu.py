# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""KDA QKV convolution with carry on a single rank."""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.config import KDA_HISTORY_EXCHANGE_ROWS, KDA_HISTORY_EXCHANGE_SEMAPHORES
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program_merged
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import (
    decode_tail,
    qkv_to_device,
    qkv_device_inputs,
    qkv_reference,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal

pytestmark = [
    run_for_blackhole(),
    pytest.mark.use_module_device({"l1_small_size": 24576}),
]

_PRODUCTION_PERF_MARGIN = 0.05


def _production_compute_config(device: ttnn.Device) -> ttnn.DeviceComputeKernelConfig:
    """The KDA layer's compute config (FP32 DST), which its QKV convolution call runs."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


# Kimi-K3's per-device convolution on Galaxy SP8xTP4: 640 rows of Q, K and V (24 heads of 128) read in place from the
# TILE input projection in L1, whose decay-rank, output-gate and beta columns follow them, with 64-channel blocks, L1
# outputs and the history exchange, which a single rank runs without the fabric.
_K3_ROWS = 640
_K3_WIDTHS = (3072, 3072, 3072)
_K3_TRAILING_COLUMNS = 128 + 3072 + 32
_K3_CHANNEL_CHUNK_SIZE = 64
_K3_EXPECTED_DURATION_NS = 54_200
# Kimi-K3's channel-paged convolution tail: half a 128-channel head per page.
_K3_PAGE_CHANNELS = 64


@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_with_carry_kimi_k3_performance(zero_actual_start, device: ttnn.Device) -> None:
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.fail("Real-time profiler must be active for QKV causal Conv1D plus SiLU performance checks")

    (inputs, history, taps), (_, history_tt, taps_tt) = qkv_device_inputs(
        device, sequence=_K3_ROWS, widths=_K3_WIDTHS, page_channels=_K3_PAGE_CHANNELS
    )
    projected = torch.cat((inputs, torch.randn(1, _K3_ROWS, _K3_TRAILING_COLUMNS, dtype=inputs.dtype)), dim=-1)
    projected_tt = qkv_to_device(projected, device, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
    exchange_core = ttnn._ttnn.operations.experimental.kda.qkv_causal_conv1d_silu_exchange_core(
        device.compute_with_storage_grid_size()
    )
    exchange_cores = ttnn.CoreRangeSet({ttnn.CoreRange(exchange_core, exchange_core)})
    exchange_buffer = ttnn.zeros(
        (1, KDA_HISTORY_EXCHANGE_ROWS, sum(_K3_WIDTHS)),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    exchange_semaphores = [
        ttnn.create_global_semaphore(device, exchange_cores, 0, ttnn.BufferType.L1_SMALL)
        for _ in range(KDA_HISTORY_EXCHANGE_SEMAPHORES)
    ]

    compute_kernel_config = _production_compute_config(device)

    def run() -> tuple[ttnn.Tensor, ...]:
        return ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry(
            projected_tt,
            history_tt,
            *taps_tt,
            *_K3_WIDTHS,
            program_config=ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=_K3_CHANNEL_CHUNK_SIZE),
            compute_kernel_config=compute_kernel_config,
            actual_start=zero_actual_start,
            exchange_buffer=exchange_buffer,
            exchange_semaphores=exchange_semaphores,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            page_channels=_K3_PAGE_CHANNELS,
        )

    # Warm the program cache so the profiled call measures the cached program.
    for output in run():
        ttnn.deallocate(output)
    outputs, programs = profile_realtime_program_merged(device, run)
    # The profiler's window may also hold the warm-up call; the measured call is the last convolution program.
    *_, (runtime_id, perf_record) = [
        (runtime_id, program)
        for runtime_id, program in programs.items()
        if any("reader_qkv_causal_conv1d_silu.cpp" in source for source in program["kernel_sources"])
    ]
    duration_ns = perf_record["duration_ns"]
    q, k, v, carry = outputs
    for name, golden, output in zip(("q", "k", "v"), qkv_reference(inputs, history, taps, _K3_WIDTHS), (q, k, v)):
        assert output.memory_config().buffer_type == ttnn.BufferType.L1
        assert_accurate(
            golden, ttnn.to_torch(output), name=f"Kimi-K3 {name}", pcc_threshold=0.999, nrmse_threshold=0.008
        )
    assert_equal(
        inputs[:, -3:, :],
        decode_tail(ttnn.to_torch(carry), _K3_PAGE_CHANNELS),
        name="Kimi-K3 replacement carry",
        bitwise=True,
    )
    logger.info(f"QKV causal Conv1D plus SiLU kimi-k3: measured_ns={duration_ns:.0f}, runtime_id={runtime_id}")
    lower = _K3_EXPECTED_DURATION_NS * (1 - _PRODUCTION_PERF_MARGIN)
    upper = _K3_EXPECTED_DURATION_NS * (1 + _PRODUCTION_PERF_MARGIN)
    assert lower <= duration_ns <= upper, (
        f"kimi-k3 duration {duration_ns:.0f} ns outside [{lower:.0f}, {upper:.0f}] ns "
        f"(reference {_K3_EXPECTED_DURATION_NS} ns, margin +/- {_PRODUCTION_PERF_MARGIN * 100:.0f}%)"
    )


@pytest.mark.parametrize(
    ("widths", "channel_chunk_size", "column_offset", "trailing_columns", "sequence", "page_channels"),
    [
        pytest.param((512, 512, 512), 64, 0, 0, 64, None, id="exact-width"),
        pytest.param((256, 128, 128), 128, 32, 96, 96, None, id="column-window"),
        pytest.param((128, 128, 128), 384, 64, 32, 32, None, id="one-tile-row"),
        # The replacement carry is written back in history's channel-paged layout.
        pytest.param((256, 128, 128), 128, 32, 96, 96, 64, id="column-window-channel-paged-64"),
        pytest.param((64, 64, 128), 256, 0, 0, 32, 32, id="one-tile-row-channel-paged-32"),
    ],
)
@pytest.mark.parametrize("mapped", [False, True], ids=("contiguous", "mapped"))
def test_with_carry_tiled_input(
    zero_actual_start,
    device: ttnn.Device,
    widths: tuple[int, int, int],
    channel_chunk_size: int,
    column_offset: int,
    trailing_columns: int,
    sequence: int,
    page_channels: int | None,
    mapped: bool,
) -> None:
    """Check the projected TILE input and replacement carry against the reference."""
    host, device_inputs = qkv_device_inputs(device, widths=widths, sequence=sequence, page_channels=page_channels)
    inputs, history, taps = host
    _, history_tt, taps_tt = device_inputs
    rows = inputs.shape[1]
    channels = sum(widths)
    projected = inputs
    columns = []
    if mapped:
        # Repeated, non-monotonic source tiles. Include column offsets and
        # paged history to exercise both readers of the projection.
        source_tiles = channels // 64
        projected = inputs[..., : source_tiles * 32]
        columns = [(3 * i + 1) % source_tiles for i in range(channels // 32)]
        inputs = projected.reshape(1, rows, source_tiles, 32)[:, :, columns].reshape(1, rows, channels)
    torch.manual_seed(17)
    wide = torch.cat(
        (
            torch.randn(1, rows, column_offset, dtype=inputs.dtype),
            projected,
            torch.randn(1, rows, trailing_columns, dtype=inputs.dtype),
        ),
        dim=-1,
    )
    wide_tt = qkv_to_device(wide, device, layout=ttnn.TILE_LAYOUT)
    program_config = ttnn.QkvCausalConv1dSiluProgramConfig(
        channel_chunk_size=channel_chunk_size, input_tile_indices=columns
    )
    expected = qkv_reference(inputs, history, taps, widths)

    exchange_core = ttnn._ttnn.operations.experimental.kda.qkv_causal_conv1d_silu_exchange_core(
        device.compute_with_storage_grid_size()
    )
    exchange_cores = ttnn.CoreRangeSet({ttnn.CoreRange(exchange_core, exchange_core)})
    exchange_buffer = ttnn.zeros(
        (1, KDA_HISTORY_EXCHANGE_ROWS, channels), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    q, k, v, carry = ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry(
        wide_tt,
        history_tt,
        *taps_tt,
        *widths,
        program_config=program_config,
        actual_start=zero_actual_start,
        exchange_buffer=exchange_buffer,
        exchange_semaphores=[
            ttnn.create_global_semaphore(device, exchange_cores, 0) for _ in range(KDA_HISTORY_EXCHANGE_SEMAPHORES)
        ],
        input_column_offset=column_offset,
        page_channels=page_channels,
    )
    for name, golden, output in zip(("q", "k", "v"), expected, (q, k, v), strict=True):
        assert_accurate(
            golden, ttnn.to_torch(output), name=f"with-carry {name}", pcc_threshold=0.999, nrmse_threshold=0.008
        )
    # One rank: the carry is the last three tokens.
    last_rows = inputs[:, -3:, :]
    assert_equal(last_rows, decode_tail(ttnn.to_torch(carry), page_channels), name="replacement carry", bitwise=True)


def test_input_tile_indices(zero_actual_start, device: ttnn.Device, expect_error) -> None:
    """An equal-sized change to the tile order must survive program caching."""
    widths = (64, 64, 128)
    (inputs, history, taps), (_, history_tt, taps_tt) = qkv_device_inputs(device, widths=widths, sequence=64)
    inputs_tt = qkv_to_device(inputs, device, layout=ttnn.TILE_LAYOUT)

    def run(indices, offset=0):
        config = ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=64, input_tile_indices=indices)
        return ttnn.experimental.kda.qkv_causal_conv1d_silu(
            inputs_tt,
            history_tt,
            *taps_tt,
            *widths,
            program_config=config,
            actual_start=zero_actual_start,
            predecessor_carry=history_tt,
            input_column_offset=offset,
        )

    for indices in (list(range(8)), list(reversed(range(8))), list(range(8))):
        reordered = inputs.reshape(1, 64, 8, 32)[:, :, indices].reshape_as(inputs)
        golden = qkv_reference(reordered, history, taps, widths)
        for name, ref, result in zip(("q", "k", "v"), golden, run(indices), strict=True):
            assert_accurate(ref, ttnn.to_torch(result), name=name, pcc_threshold=0.999, nrmse_threshold=0.008)

    with expect_error(RuntimeError, "one input tile index"):
        run([0] * 7)
    with expect_error(RuntimeError, "input tile index out of range"):
        run(list(range(8)), offset=32)

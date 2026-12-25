# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device characteristics of one Flash per-chip attention call over a window and striped history."""

import statistics
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import to_dev
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher

pytestmark = pytest.mark.use_module_device

# Five isolated RT dispatches at 1.35 GHz. Galaxy (12x10 workers, 2026-12-23)
# spanned 364.7–377.0 us. P150b CI (11x10, 2026-12-24, job 159486151768)
# spanned 340.39–344.07 us. Each calibrated board has its own two-sided band.
MEASURED_MEDIAN_US = {
    "galaxy-blackhole": 374.0,
    "p150b": 342.392,
}
TIMING_MARGIN_FRACTION = 0.05


def flash_step(device):
    # 160 queries per chip, 64 heads. Each query reads 128 window rows and 512 distinct history rows.
    rng = torch.Generator().manual_seed(70775)

    def bf16(shape):
        return to_dev(torch.randn(shape, generator=rng, dtype=torch.bfloat16), device, ttnn.bfloat16)

    q = bf16((1, 64, 160, 512))
    window = bf16((1, 1, 10496, 512))
    history = bf16((1, 1, 10240, 512))
    windows = torch.arange(160)[:, None] + torch.arange(128)
    picked = torch.stack([torch.randperm(10240, generator=rng)[:512].sort().values for _ in range(160)])
    host_ids = torch.cat((windows, picked + window.shape[2]), dim=1)
    indices = to_dev(host_ids[None, None], device, ttnn.uint32)
    sink = bf16((1, 1, 1, 64))

    def step():
        return ttnn.transformer.sparse_sdpa_two_source(
            q,
            window,
            history,
            indices,
            q.shape[-1],
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            attention_sink=sink,
            k_chunk_size=128,
            compute_kernel_config=ttnn.types.BlackholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            ),
        )

    return step, q.shape, host_ids


@run_for_blackhole()
def test_sparse_sdpa_two_source_is_deterministic(device):
    run, _, _ = flash_step(device)

    def step():
        # The comparison helpers consume tiled outputs for their device-side reductions.
        return ttnn.to_layout(run(), ttnn.TILE_LAYOUT)

    error = check_determinism(device, step, lambda: TracedStep(device, step))
    assert error is None, error


def report_flash_roofline(q_shape, host_ids, grid, median_us):
    """Single-chip fixture, DRAM row-major BF16, K and V alias the same rows, V width equals Q width."""
    _, heads, queries, width = q_shape
    rows = host_ids.numel()
    unique_rows = host_ids.unique().numel()
    # QK and PV each perform one width-wide multiply-add per selected row and head.
    dense_flops = 4 * heads * rows * width
    row_bytes = 2 * width
    # Q read and output write; uint32 row IDs; one BF16 sink per head. All rows are aligned.
    fixed_bytes = 2 * queries * heads * row_bytes + 4 * rows + 2 * heads
    minimum_bytes = fixed_bytes + unique_rows * row_bytes
    # Every row is distinct within a query. Without inter-query reuse, read one KV row per selection.
    gather_bytes = fixed_bytes + rows * row_bytes

    # Blackhole HiFi4: tech_reports/matrix_engine/matrix_engine.md (4096 / 4 FLOP/cycle/core).
    # Nominal 1.35 GHz as in the KDA realtime model; ttnn/core/operation.cpp specifies 512 decimal GB/s.
    fpu_us = dense_flops / (grid.x * grid.y * 1024 * 1350)
    dram_us = minimum_bytes / 512_000
    gather_us = gather_bytes / 512_000
    # Perfect compute/DRAM overlap. Softmax, reductions and on-chip transfers have no modeled time.
    ideal_us = max(fpu_us, dram_us)
    logger.info(
        "Flash roofline ({}x{} workers, measured {:.2f} us): QK+PV {} FLOP, dense FPU {:.2f} us ({:.1%}); "
        "minimum DRAM {} B ({} unique KV rows), {:.2f} us ({:.1%}); ideal {:.2f} us ({:.1%}); "
        "per-query gather scenario {} B, {:.2f} us ({:.1%} of peak DRAM); CCL 0 B",
        grid.x,
        grid.y,
        median_us,
        dense_flops,
        fpu_us,
        fpu_us / median_us,
        minimum_bytes,
        unique_rows,
        dram_us,
        dram_us / median_us,
        ideal_us,
        ideal_us / median_us,
        gather_bytes,
        gather_us,
        gather_us / median_us,
    )


def _measured_median_us(sysfs=Path("/sys/class/tenstorrent")):
    # KMD tt_card_type distinguishes P150 revisions. Require a homogeneous host
    # so an unrelated card cannot supply the target for the device under test.
    try:
        card_types = {(card / "tt_card_type").read_text().strip() for card in sysfs.glob("tenstorrent!*")}
    except OSError:
        return None
    return MEASURED_MEDIAN_US.get(next(iter(card_types))) if len(card_types) == 1 else None


@pytest.mark.requires_host_iommu
def test_sparse_sdpa_performance_board_selection(tmp_path):
    card = tmp_path / "tenstorrent!0"
    card.mkdir()
    for name, expected in (("p150a", None), ("p150b", 342.392), ("galaxy-blackhole", 374.0)):
        (card / "tt_card_type").write_text(name)
        assert _measured_median_us(tmp_path) == expected
    other = tmp_path / "tenstorrent!1"
    other.mkdir()
    assert _measured_median_us(tmp_path) is None  # second card has no telemetry attribute
    (other / "tt_card_type").mkdir()
    assert _measured_median_us(tmp_path) is None  # read failure
    (other / "tt_card_type").rmdir()
    (other / "tt_card_type").write_text("p150a")
    assert _measured_median_us(tmp_path) is None


@run_for_blackhole()
@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes kernel time.")
@skip_with_llk_assert("LLK instrumentation changes kernel time.")
def test_sparse_sdpa_two_source_performance(device):
    expected_us = _measured_median_us()
    if expected_us is None:
        pytest.skip("No two-source sparse SDPA timing calibration for this board")
    require_realtime_profiler("two-source sparse SDPA")
    step, q_shape, host_ids = flash_step(device)
    step()
    ttnn.synchronize_device(device)
    samples_us = [profile_realtime_program(device, step)[1]["duration_ns"] / 1000 for _ in range(5)]
    median_us = statistics.median(samples_us)
    report_flash_roofline(q_shape, host_ids, device.compute_with_storage_grid_size(), median_us)
    lower_us = expected_us * (1 - TIMING_MARGIN_FRACTION)
    upper_us = expected_us * (1 + TIMING_MARGIN_FRACTION)
    result = f"Two-source sparse SDPA median {median_us:.2f} us, expected [{lower_us:.2f}, {upper_us:.2f}] us, samples {samples_us}"
    logger.info(result)
    assert lower_us <= median_us <= upper_us, result

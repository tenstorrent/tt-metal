# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device characteristics of one Flash per-chip attention call over a window and striped history."""

import statistics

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
    indices = to_dev(torch.cat((windows, picked + 10496), dim=1).reshape(1, 1, 160, 640), device, ttnn.uint32)
    sink = bf16((1, 1, 1, 64))

    def step():
        return ttnn.transformer.sparse_sdpa_two_source(
            q,
            window,
            history,
            indices,
            512,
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

    return step


@run_for_blackhole()
def test_sparse_sdpa_two_source_is_deterministic(device):
    run = flash_step(device)

    def step():
        # The comparison helpers consume tiled outputs for their device-side reductions.
        return ttnn.to_layout(run(), ttnn.TILE_LAYOUT)

    error = check_determinism(device, step, lambda: TracedStep(device, step))
    assert error is None, error


@run_for_blackhole()
@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes kernel time.")
@skip_with_llk_assert("LLK instrumentation changes kernel time.")
def test_sparse_sdpa_two_source_performance(device):
    require_realtime_profiler("two-source sparse SDPA")
    step = flash_step(device)
    step()
    ttnn.synchronize_device(device)
    samples_us = [profile_realtime_program(device, step)[1]["duration_ns"] / 1000 for _ in range(5)]
    median_us = statistics.median(samples_us)
    logger.info("Two-source sparse SDPA median {} us, samples {}", median_us, samples_us)
    # 2026-12-23, eight-bank Blackhole (12 x 10 workers, 1.35 GHz): five dispatches
    # spanned 364.7–377.0 us, median 374.0 us. Allow 5% for timing and board variation.
    expected_us = 374.0
    assert 0.95 * expected_us <= median_us <= 1.05 * expected_us, f"median {median_us:.1f} us, samples {samples_us}"

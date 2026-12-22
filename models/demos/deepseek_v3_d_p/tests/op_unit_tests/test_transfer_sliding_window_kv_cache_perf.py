# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gate one paired sliding window cache transfer on device time."""

import statistics

import pytest

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.tests.glm54.sliding_window_cache_test_utils import (
    CHUNK,
    seed_cache,
    transfer_inputs,
    transfer_metadata,
)
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import two_bank_mesh_params
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler


@pytest.mark.requires_host_iommu
@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_transfer_sliding_window_kv_cache_performance(mesh_device):
    """One rotated SAVE_RESTORE. The saved tail and restored prefix are disjoint, as are the two owners."""
    require_high_power("GLM-5.4 paired transfer")
    require_realtime_profiler("GLM-5.4 paired transfer")
    mesh = mesh_device
    inputs = transfer_inputs(mesh)
    seed_cache(inputs["history"], 41)
    seed_cache(inputs["workspace"], 42)
    inputs.update(transfer_metadata(mesh, 32, CHUNK + 224, 2 * CHUNK + 224))

    def run(count):
        for _ in range(count):
            ttnn.experimental.transfer_sliding_window_kv_cache(
                **inputs, layer=13, mode=ttnn.experimental.WindowTransfer.SAVE_RESTORE
            )

    run(3)
    ttnn.synchronize_device(mesh)
    _, programs = profile_realtime_program_merged(mesh, lambda: run(20))
    samples = [
        p["duration_ns"]
        for p in programs.values()
        if any("transfer_sliding_window_kv_cache" in s for s in p["kernel_sources"])
    ]
    assert len(samples) == 20
    median_ns = statistics.median(samples)
    print(f"Paired transfer median {median_ns:.0f} ns, samples {samples}")
    # 14 kW Blackhole Galaxy, 8x4 torus XY, 20 samples each. Two local medians
    # were 43,735 and 43,680 ns. Leave room for variability between hosts.
    target_ns = 43_700
    assert_perf_gate(
        0.90 * target_ns <= median_ns <= 1.10 * target_ns,
        f"paired transfer {median_ns:.0f} ns outside ±10% of {target_ns} ns",
    )

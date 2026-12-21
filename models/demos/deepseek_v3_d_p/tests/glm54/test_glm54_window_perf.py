# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check window allocation savings and gate one paired transfer on device time."""

import statistics

import pytest

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import two_bank_mesh_params
from models.demos.deepseek_v3_d_p.tests.glm54.window_test_utils import (
    CHUNK,
    LIMIT,
    replicated_uint32_scalar,
    reset_rows,
    seeded_rows,
    window_config,
    window_state,
)
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import WINDOW_FORMATS
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import get_num_dram_banks, init_mla_kv_cache
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler


def _usage(mesh):
    ttnn.synchronize_device(mesh)
    return {
        name: ttnn.get_memory_view(mesh, getattr(ttnn.BufferType, name)).total_bytes_allocated_per_bank
        for name in ("DRAM", "L1", "L1_SMALL")
    }


def _allocate(mesh, capacity):
    return init_mla_kv_cache(
        cache_format=WINDOW_FORMATS["scaled_fp8"],
        hf_config=window_config("scaled_fp8"),
        mesh_device=mesh,
        seq_len=capacity,
        mesh_shape=list(mesh.shape),
        sp_axis=0,
        tp_axis=1,
        num_kvpe_cache_layers=28,
        num_users=33,
    ).storage


@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(600)
def test_window_allocation(mesh_device):
    mesh = mesh_device
    banks = get_num_dram_banks(mesh)
    # Both stages own the same communication buffers before choosing a layout.
    get_tt_ccl(mesh)
    cache = _allocate(mesh, LIMIT + 4 * CHUNK)
    baseline = _usage(mesh)
    stride = cache.buffer_aligned_page_size()
    ttnn.deallocate(cache)
    cache = _allocate(mesh, LIMIT)
    state = window_state(mesh)
    candidate = _usage(mesh)
    assert (
        stride
        == cache.buffer_aligned_page_size()
        == state.workspace.buffer_aligned_page_size()
        == state.history.buffer_aligned_page_size()
    )
    saving = (baseline["DRAM"] - candidate["DRAM"]) * banks
    assert saving > 0
    assert candidate["L1"] == baseline["L1"] and candidate["L1_SMALL"] == baseline["L1_SMALL"]


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_window_transfer_perf(mesh_device):
    """One rotated SAVE_RESTORE. The saved tail and restored prefix are disjoint, as are the two owners."""
    require_high_power("GLM-5.4 paired transfer")
    require_realtime_profiler("GLM-5.4 paired transfer")
    mesh = mesh_device
    state = window_state(mesh)
    reset_rows(state.history, seeded_rows(state.history, 41))
    reset_rows(state.workspace, seeded_rows(state.workspace, 42))
    meta = [replicated_uint32_scalar(mesh, v) for v in (32, CHUNK + 224, 2 * CHUNK + 224)]

    def run(count):
        for _ in range(count):
            state.save(meta, 13, prepare_next=True)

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

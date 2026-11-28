# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENT stats_round_v2: TRACED zone profile of the target (spin + AGRN_TZ_CALLS calls in one trace, executed
once, then one device-profiler read), so the chips launch together as in the eval harness. Run with
TT_METAL_DEVICE_PROFILER=1 AGRN_PROFILE_ZONES=1; read with tz.py. Asserts nothing."""

from __future__ import annotations

import os

import pytest
import ttnn

from eval import ccl_perf
from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm
from tests.ttnn.unit_tests.operations.all_gather_rms_norm.perf_experiments.stats_round_v2.perf_v2 import (
    _selected,
    all_gather_rms_norm,
    perf_mesh,  # noqa: F401
)


@pytest.mark.parametrize("inputs,axes,extras", _selected())
def test_trace_zones(inputs, axes, extras, perf_mesh):
    call, check = prepare_all_gather_rms_norm(
        inputs, mesh_device=perf_mesh, extras=extras, op=all_gather_rms_norm, **axes
    )
    spin = ccl_perf.spin_op(perf_mesh)
    spin()
    call()
    ttnn.synchronize_device(perf_mesh)
    ttnn.ReadDeviceProfiler(perf_mesh)  # drop the warm-up
    tid = ttnn.begin_trace_capture(perf_mesh, cq_id=0)
    spin()
    for _ in range(int(os.environ.get("AGRN_TZ_CALLS", 3))):
        call()
    ttnn.end_trace_capture(perf_mesh, tid, cq_id=0)
    ttnn.execute_trace(perf_mesh, tid, cq_id=0, blocking=True)
    ttnn.synchronize_device(perf_mesh)
    ttnn.ReadDeviceProfiler(perf_mesh)
    ttnn.release_trace(perf_mesh, tid)

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Steady-state per-stage zones of the perf-focus case (Perf 1 breakdown).

A trace of (spin, AGRMS_ZONE_CALLS op calls), executed once, profiled to the CSV log; read the LAST call per chip
with zone_breakdown.py (its default picks the last run host id). The spin lines the chips up as eval/ccl_perf does.

    AGRMS_ZONES=1 [AGRMS_ABLATE=...] scripts/run_safe_pytest.sh --profile --no-py-zones \
        tests/ttnn/unit_tests/operations/all_gather_rms_norm/zone_steady.py
    python3 tests/ttnn/unit_tests/operations/all_gather_rms_norm/zone_breakdown.py
"""
import os

import pytest
import ttnn

from eval import ccl_perf
from eval.golden_tests.all_gather_rms_norm.feature_spec import LOOSE_CASES
from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm
from ttnn.operations.all_gather_rms_norm import INPUT_TAGGERS
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _load import load  # noqa: E402

if os.environ.get("AGRMS_VARIANT", "striped") == "striped":
    all_gather_rms_norm = load().all_gather_rms_norm
else:
    from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm

CASE = next(c for c in LOOSE_CASES if c.get("extras", {}).get("perf_focus"))
CALLS = int(os.environ.get("AGRMS_ZONE_CALLS", "3"))


def _router():
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = 14 * 1024 + 64
    return cfg


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
            "fabric_router_config": _router(),
            "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
            "trace_region_size": ccl_perf.TRACE_REGION_SIZE,
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_zone_steady(mesh_device):
    axes = {k: v for k, v in CASE.items() if k not in ("inputs", "extras")}
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(CASE["inputs"], axes)
    call, _ = prepare_all_gather_rms_norm(
        CASE["inputs"], mesh_device=mesh_device, extras=CASE["extras"], op=all_gather_rms_norm, epsilon=1e-5, **axes
    )
    spin = ccl_perf.spin_op(mesh_device)
    spin()
    call()
    ttnn.synchronize_device(mesh_device)
    ttnn.ReadDeviceProfiler(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    spin()
    for _ in range(CALLS):
        call()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    ttnn.release_trace(mesh_device, tid)
    ttnn.ReadDeviceProfiler(mesh_device)

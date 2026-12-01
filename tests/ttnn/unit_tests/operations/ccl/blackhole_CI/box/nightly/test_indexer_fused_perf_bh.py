# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-time perf gates for ttnn.experimental.indexer_fused on a Blackhole QuietBox 2.

The sparse MLA indexer stem of Kimi K3.1 (NoPE) and GLM-5.3 (interleaved RoPE + Hadamard) at production precision
(bfloat8_b wk / wq_b, HiFi2, fp32 DEST), 640 rows per device, the whole box as the production TP ring of 4 (1x4 under
FABRIC_2D_TORUS_XY, 2 links), the fabric opened at each model's production packet payload. Each case: an eager call (compile; outputs and cache write checked), one traced call, one
discarded replay, then REPLAYS back-to-back replays in one real-time profiler window; the gate is the median device
time of the op's program (the slowest device per replay) within +/- MARGIN of the case's expected time. A case faster
than the band fails too: update its number, so the gate stays tight.
"""

import statistics

import pytest
from loguru import logger

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_fused.indexer_fused_test_utils import IndexerCase
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher

REPLAYS = 10
MARGIN = 0.05
TRACE_REGION_BYTES = 1 << 20
MESH = (1, 4)
KERNELS = "experimental/indexer_fused/device/kernels/"

# name: (per-device (hidden_states, wq_b) shapes, variant, model)
PERF_CASES = {
    "kimi_k31": (((1, 1, 640, 1792), (1536, 4096)), "nope", "kimi_k3_1"),
    "glm_53": (((1, 1, 640, 1536), (2048, 4096)), "rope_hadamard", "glm_5_3"),
}

# Expected device time [ns] per case: CI QuietBox 2 (BH ccl nightly tests), medians of back-to-back traced replays.
EXPECTED_NS = {
    "kimi_k31": 29_500,
    "glm_53": 50_900,
}


def perf_device_params(model):
    router = ttnn._ttnn.fabric.FabricRouterConfig()
    router.max_packet_payload_size_bytes = model_fabric_payload(model)
    return {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "fabric_router_config": router,
        "require_exact_physical_num_devices": True,
        "trace_region_size": TRACE_REGION_BYTES,
    }


def traced_device_ns(mesh_device, run_once):
    """Median over REPLAYS back-to-back replays of the op's program time (the slowest device per replay)."""
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = run_once()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:

        def replay():
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)

        replay()  # first-replay jitter
        ttnn.synchronize_device(mesh_device)

        def replays():
            for _ in range(REPLAYS):
                replay()

        # Every replay of a trace reports the same program id, so the replays are told apart per device by arrival
        # order: replay i is the i-th of each device's last REPLAYS records, its time the slowest device's.
        _, records = profile_realtime_program(mesh_device, replays, collect_all=True)
        per_chip = {}
        for record in records:
            if any(KERNELS in source.replace("\\", "/") for source in record["kernel_sources"]):
                per_chip.setdefault(record["chip_id"], []).append(record["duration_ns"])
        num_chips = mesh_device.get_num_devices()
        assert len(per_chip) == num_chips and all(REPLAYS <= len(d) <= REPLAYS + 1 for d in per_chip.values()), (
            f"expected {REPLAYS} indexer_fused records on each of {num_chips} devices, got "
            f"{ {chip: len(d) for chip, d in per_chip.items()} }"
        )
        durations = [max(d[len(d) - REPLAYS + i] for d in per_chip.values()) for i in range(REPLAYS)]
    finally:
        ttnn.release_trace(mesh_device, trace_id)
    return statistics.median(durations), durations, traced


@run_for_blackhole("indexer_fused perf gates are Blackhole numbers")
@pytest.mark.requires_host_iommu
@skip_with_llk_assert("LLK asserts perturb kernel timing; perf checks are not meaningful with them.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
@pytest.mark.parametrize(
    "case_name, device_params",
    [pytest.param(name, perf_device_params(case[2]), id=name) for name, case in PERF_CASES.items()],
    indirect=["device_params"],
)
def test_indexer_fused_perf(mesh_device, case_name):
    require_realtime_profiler("indexer_fused perf checks")
    inputs, variant, model = PERF_CASES[case_name]
    payload = ttnn._ttnn.fabric.get_tt_fabric_max_payload_size_bytes()
    assert payload == model_fabric_payload(
        model
    ), f"fabric opened at {payload} B, {model} runs at {model_fabric_payload(model)} B"
    case = IndexerCase(
        inputs,
        dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        variant=variant,
        fp32_dest_acc_en=True,
        sp_axis=0,
        topology=ttnn.Topology.Ring,
        num_links=2,
        mesh_device=mesh_device,
    )
    cache_before = case.read_cache()

    def check(output, tag):
        try:
            case.check(output, 0, cache_before)
        except AssertionError as e:
            raise AssertionError(f"{tag}: {e}") from e
        for t in output:
            ttnn.deallocate(t)

    check(case.call(), "eager")  # compile + program cache

    label = f"qb2 ring {case_name}"
    median_ns, durations, traced = traced_device_ns(mesh_device, case.call)
    check(traced, "traced")

    expected_ns = EXPECTED_NS[case_name]
    logger.info(
        f"INDEXER-FUSED-PERF {label}: median {median_ns / 1e3:.2f} us over {REPLAYS} replays "
        f"(min {min(durations) / 1e3:.2f}, max {max(durations) / 1e3:.2f}), expected "
        f"{'none' if expected_ns is None else f'{expected_ns / 1e3:.2f} us'}, fabric payload {payload} B"
    )
    assert expected_ns is not None, f"{label}: no expected device time yet; measured {median_ns:.0f} ns"
    lower, upper = expected_ns * (1 - MARGIN), expected_ns * (1 + MARGIN)
    assert_perf_gate(
        lower <= median_ns <= upper,
        f"{label}: device time {median_ns:.0f} ns outside [{lower:.0f}, {upper:.0f}] ns "
        f"(expected {expected_ns} ns +/- {MARGIN:.0%}); a faster op needs its expected time updated",
    )

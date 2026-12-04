# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-time perf gates for ttnn.experimental.indexer_fused on a Blackhole QuietBox 2.

The sparse MLA indexer stem of Kimi K3.1 (NoPE) and GLM-5.3 (interleaved RoPE + Hadamard) at production precision
(bfloat8_b wk / wq_b, HiFi2, fp32 DEST), the whole box as a TP group of 4 (1x4, 2 links), the fabric opened at each
model's production packet payload. At the rows per SP chip of five 4x4-stage chunks: 2560 tokens (640 rows, also the
8x4 at 5120), 10240 (_10k: 2560 rows), 512 (_512: 128 rows), and in the row blocks the op picks, 20480 (_20k: 5120
rows; one block for Kimi K3.1, more for GLM-5.3) and 40960 (_40k: 10240 rows, more than one block for both). On the TP ring (FABRIC_2D_TORUS_XY, topology=Ring) and on
the TP line (FABRIC_2D, topology=Linear: the 4x4 prefill stage's TP axis). Each case: an eager call (compile; outputs
and cache write checked), one traced call, one discarded replay, then REPLAYS back-to-back replays in one real-time
profiler window; the gate is the median device time of the op's program (the slowest device per replay) at most
MARGIN above the case's expected time. It fails only on a regression: a box faster than the one the numbers come from
passes, and a case more than MARGIN faster is logged so its number can be tightened.
"""

import statistics

import pytest
from loguru import logger

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from tests.ttnn.unit_tests.operations.experimental.indexer_fused.indexer_fused_test_utils import IndexerCase
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher

REPLAYS = 10
MARGIN = 0.05
TRACE_REGION_BYTES = 1 << 20
MESH = (1, 4)
KERNELS = "experimental/indexer_fused/device/kernels/"

MODELS = {
    "kimi_k31": ((1792, 1536, 4096), "nope", "kimi_k3_1"),
    "glm_53": ((1536, 2048, 4096), "rope_hadamard", "glm_5_3"),
}
CHUNK_ROWS = {"": 640, "_10k": 2560, "_512": 128, "_20k": 5120, "_40k": 10240}  # rows per SP chip of each chunk
# name: (per-device (hidden_states, wq_b) shapes, variant, model)
PERF_CASES = {
    f"{name}{suffix}": (((1, 1, rows, hs), (q, n)), variant, model)
    for name, ((hs, q, n), variant, model) in MODELS.items()
    for suffix, rows in CHUNK_ROWS.items()
}
TOPOLOGIES = {
    "ring": (ttnn.FabricConfig.FABRIC_2D_TORUS_XY, ttnn.Topology.Ring),
    "line": (ttnn.FabricConfig.FABRIC_2D, ttnn.Topology.Linear),
}

# Expected device time [ns] per (topology, case): medians of back-to-back traced replays on a QuietBox 2. The 640-row
# ring cases from the CI QuietBox 2; the others the slowest median of three runs on another QuietBox 2 (the 640-row ring
# cases matched CI there within 1%). Cases without an entry measure and skip.
EXPECTED_NS = {
    ("ring", "kimi_k31"): 29_500,
    ("ring", "glm_53"): 50_900,
    ("ring", "kimi_k31_10k"): 84_800,
    ("ring", "glm_53_10k"): 170_100,
    ("ring", "kimi_k31_512"): 24_600,
    ("ring", "glm_53_512"): 35_200,
    ("line", "kimi_k31"): 33_900,
    ("line", "glm_53"): 51_100,
    ("line", "kimi_k31_10k"): 86_400,
    ("line", "glm_53_10k"): 170_100,
    ("line", "kimi_k31_512"): 27_500,
    ("line", "glm_53_512"): 35_200,
    ("ring", "kimi_k31_20k"): 160_800,
    ("ring", "glm_53_20k"): 330_900,
    ("ring", "kimi_k31_40k"): 310_200,
    ("ring", "glm_53_40k"): 648_200,
    ("line", "kimi_k31_20k"): 161_600,
    ("line", "glm_53_20k"): 331_000,
    ("line", "kimi_k31_40k"): 313_000,
    ("line", "glm_53_40k"): 649_000,
}


def perf_device_params(model, fabric_config):
    router = ttnn._ttnn.fabric.FabricRouterConfig()
    router.max_packet_payload_size_bytes = model_fabric_payload(model)
    return {
        "fabric_config": fabric_config,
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
        # The chips this process drives: all of them, except on a mesh two hosts share.
        num_chips = sum(1 for _ in mesh_device.get_view().get_local_mesh_coord_range())
        assert len(per_chip) == num_chips and all(REPLAYS <= len(d) <= REPLAYS + 1 for d in per_chip.values()), (
            f"expected {REPLAYS} indexer_fused records on each of {num_chips} devices, got "
            f"{ {chip: len(d) for chip, d in per_chip.items()} }"
        )
        durations = [max(d[len(d) - REPLAYS + i] for d in per_chip.values()) for i in range(REPLAYS)]
    finally:
        ttnn.release_trace(mesh_device, trace_id)
    return statistics.median(durations), durations, traced


def gate(label, median_ns, durations, expected_ns):
    logger.info(
        f"INDEXER-FUSED-PERF {label}: median {median_ns / 1e3:.2f} us over {REPLAYS} replays "
        f"(min {min(durations) / 1e3:.2f}, max {max(durations) / 1e3:.2f}), expected "
        f"{'none' if expected_ns is None else f'{expected_ns / 1e3:.2f} us'}"
    )
    if expected_ns is None:
        pytest.skip(f"{label}: no expected device time yet; measured {median_ns:.0f} ns")
    upper = expected_ns * (1 + MARGIN)
    assert_perf_gate(
        median_ns <= upper,
        f"{label}: device time {median_ns:.0f} ns above {upper:.0f} ns (expected {expected_ns} ns + {MARGIN:.0%}): "
        "a regression",
    )
    if median_ns < expected_ns * (1 - MARGIN):
        logger.warning(
            f"{label}: device time {median_ns:.0f} ns is more than {MARGIN:.0%} below the expected {expected_ns} ns; "
            "update the expected time if this box is the reference"
        )


@run_for_blackhole("indexer_fused perf gates are Blackhole numbers")
@pytest.mark.requires_host_iommu
@skip_with_llk_assert("LLK asserts perturb kernel timing; perf checks are not meaningful with them.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
@pytest.mark.parametrize(
    "topology, case_name, device_params",
    [
        pytest.param(topology, name, perf_device_params(case[2], fabric), id=f"{topology}-{name}")
        for topology, (fabric, _) in TOPOLOGIES.items()
        for name, case in PERF_CASES.items()
    ],
    indirect=["device_params"],
)
def test_indexer_fused_perf(mesh_device, topology, case_name):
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
        topology=TOPOLOGIES[topology][1],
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

    label = f"qb2 {topology} {case_name} (fabric payload {payload} B)"
    median_ns, durations, traced = traced_device_ns(mesh_device, case.call)
    check(traced, "traced")
    gate(label, median_ns, durations, EXPECTED_NS.get((topology, case_name)))

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ttnn.experimental.moe_block.routed_experts_combine (the flat routed experts + the sparse combine, one op) on a
Galaxy: accuracy, determinism and device time, each its own test, plus a re-routing test. Every run has the combine's
snap on (q 2^-14).

The op's inputs are the real MoE head's and dispatch's outputs (the routing steered through the router's bias), run
once ahead of the op and kept: the tests run and time the op alone. Cases, routings, weights and the upstream ops:
block_stages.py.

* test_experts_combine_accuracy: SAMPLE tokens a chip against torch (each token's K experts on its own dispatched row,
  bfp4 weights, weighted by the head's gate weights), PCC over all of them and per chip.
* test_experts_combine_determinism: CALLS calls on the same inputs, bit-identical on the device.
* test_experts_combine_reroute: routing A, then B, then A again on the same op and buffers - each right, and the second
  A bit-identical to the first (nothing of a call's routing left in the next).
* test_experts_combine_perf: PERF_RUNS (5) traced replays (a barrier ahead of the op in the trace: every chip starts
  it together), the op's slowest chip, median, against its baseline in COMBINE_US.
"""

import os

import pytest
import torch
from loguru import logger
from tt_py_test_utils_common.utility_functions import comp_pcc

import ttnn
from tests.ttnn.integration_tests.deepseek_moe.block_stages import (
    ARGS,
    CALLS,
    CASE_PARAMS,
    INDIRECT,
    LARGE_PARAMS,
    PARAMS,
    SNAP,
    BlockStages,
    Case,
    _params,
    host_weights,  # noqa: F401 (the module's host weight cache fixture)
    skip_unless_galaxy,
)
from tt_py_test_utils_common.moe_block_op_checks import (
    BLOCK_OPS,
    DeterminismMarker,
    PERF_RUNS,
    MeshBarrier,
    check_perf,
    median_us,
    traced_op_device_times,
)

OPS = {"routed_experts_combine": BLOCK_OPS["routed_experts_combine"]}
# The op's traced device time (us; the slowest chip, median of PERF_RUNS replays) by case id and routing, on a
# Blackhole Galaxy. The 8x4 rows: the moe_block CI leg on a 14 kW Galaxy (bh_sc1_high_power), the mean of two runs,
# re-centred where a routing moved 1% or more.
COMBINE_US = {
    "dsv41_flash-8x4-5120": {"uniform": 618.9, "zipf": 720.5, "hotchip": 953.3},
    "glm53-4x4-y-5120": {"uniform": 1207.4, "zipf": 1462.8, "hotchip": 2828.7},
    "glm53-8x4-5120": {"uniform": 671.9, "zipf": 989.8, "hotchip": 1787.3},
    "kimi_k3-4x4-y-2560": {"uniform": 2724.4, "zipf": 2760.0, "hotchip": 3148.6},
    "kimi_k3-8x4-5120": {"uniform": 1255.1, "zipf": 1444.6, "hotchip": 2669.4},
    "minimax_m3-2x4-2048": {"uniform": 1344.7, "zipf": 1434.4, "hotchip": 1965.2},
    "minimax_m3-2x4-4096": {"uniform": 1422.0, "zipf": 1802.9, "hotchip": 3070.9},
    "minimax_m3-2x4-5120": {"uniform": 1496.9, "zipf": 2109.6, "hotchip": 3686.9},
}


# The per-core expert backend (routed_experts_combine_per_core) against the flat one on the same routing
PER_CORE_PARAMS = pytest.mark.parametrize(
    ARGS, _params(("uniform", "zipf"), [Case("narrow512", "8x4", 5120)]), indirect=INDIRECT
)


# ---------------------------------------------------------------------------------------------------- the tests
@PARAMS
@pytest.mark.timeout(1800)
def test_experts_combine_accuracy(case, routing, mesh_device, device_params, host_weights):
    skip_unless_galaxy()
    op = BlockStages(mesh_device, case, host_weights)
    try:
        op.route(routing)
        op.check(op(), f"{case.id} {routing}")
    finally:
        op.close()


@PARAMS
@pytest.mark.timeout(1800)
def test_experts_combine_determinism(case, routing, mesh_device, device_params, host_weights):
    skip_unless_galaxy()
    op = BlockStages(mesh_device, case, host_weights)
    try:
        op.route(routing)
        det = DeterminismMarker(mesh_device)
        for _ in range(CALLS):
            det.add({"y_own": op()})  # (y_own: one persistent buffer, the marker cloned the first call's)
        det.assert_identical(f"experts + combine {case.id} {routing}")
    finally:
        op.close()


@LARGE_PARAMS
@pytest.mark.timeout(1800)
def test_experts_combine_large_terms(case, routing, mesh_device, device_params, host_weights):
    """Large weighted rows (the down weights x 2^10): right against torch and bit-identical over CALLS calls - the
    snap's counts from 2^23 up (|term| >= 2^23 q) are exact like the small ones."""
    skip_unless_galaxy()
    op = BlockStages(mesh_device, case, host_weights)
    try:
        op.route(routing)
        det = DeterminismMarker(mesh_device)
        for _ in range(CALLS):
            det.add({"y_own": op()})
        det.assert_identical(f"experts + combine {case.id} {routing}")
        got = op.check(op(), f"{case.id} {routing}")
        # (a sum past K x 2^23 q has a term past 2^23 q: the large range was exercised)
        big = (got.abs() >= op.K * 2**23 * SNAP).sum().item()
        logger.info(f"LARGE {case.id}: {big} outputs past K x 2^23 q = {op.K * 2**23 * SNAP:g}")
        assert big > 0, f"{case.id}: no output past K x 2^23 q - the test did not reach the snap's large range"
    finally:
        op.close()


@CASE_PARAMS
@pytest.mark.timeout(1800)
def test_experts_combine_reroute(case, routing, mesh_device, device_params, host_weights):
    skip_unless_galaxy()
    op = BlockStages(mesh_device, case, host_weights)
    try:
        seen = []
        for r in ("uniform", "zipf", "uniform"):
            op.route(r)
            seen.append(op.check(op(), f"{case.id} reroute {len(seen)}: {r}"))
        assert torch.equal(seen[0], seen[2]), f"{case.id}: uniform after zipf differs from the first uniform"
        logger.info(f"{case.id}: uniform -> zipf -> uniform, the second uniform bit-identical to the first")
    finally:
        op.close()


@PARAMS
@pytest.mark.timeout(1800)
def test_experts_combine_perf(case, routing, mesh_device, device_params, host_weights):
    skip_unless_galaxy()
    op = BlockStages(mesh_device, case, host_weights)
    barrier = MeshBarrier(mesh_device)
    try:
        op.route(routing)
        op()  # (warm: program build)
        barrier()
        ttnn.synchronize_device(mesh_device)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        barrier()
        op()
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)  # (a warm replay)
        t = traced_op_device_times(mesh_device, tid, PERF_RUNS, OPS)["routed_experts_combine"]
        ttnn.release_trace(mesh_device, tid)
    finally:
        barrier.close()
        op.close()
    us = median_us(t)
    label = f"experts + combine {case.id} {routing}"
    logger.info(f"PERF {label}: median {us:.1f} us (min {min(t) / 1e3:.1f}, max {max(t) / 1e3:.1f}) x{len(t)}")
    baseline = COMBINE_US.get(case.id, {}).get(routing)
    check_perf(label, us, baseline, case.perf_margin, where=f'COMBINE_US["{case.id}"]["{routing}"]')


@PER_CORE_PARAMS
@pytest.mark.timeout(1800)
def test_experts_combine_per_core(case, routing, mesh_device, device_params, host_weights):
    """The per-core backend (bf16 weights) and the flat one (bfp4) on one routing, each against torch on its own
    weights; the per-core output deterministic over calls. MOE_LAYER_DUMP: the flat output (uniform) saved there
    (bit-identity against another build)."""
    skip_unless_galaxy()
    op = BlockStages(mesh_device, case, host_weights, per_core=True)
    try:
        op.route(routing)
        label = f"{case.id} {routing}"
        flat = op.check(op(), f"flat {label}")
        if os.environ.get("MOE_LAYER_DUMP") and routing == "uniform":
            torch.save(flat, os.environ["MOE_LAYER_DUMP"])
        per_core = op.check(op.per_core_call(), f"per_core {label}", bf16=True)
        for _ in range(CALLS - 1):
            again = op.y_on_host(op.per_core_call())
            assert torch.equal(again, per_core), f"per_core {label}: not deterministic over calls"
        _, pcc = comp_pcc(flat, per_core, 0.99)
        logger.info(f"ACCURACY per_core vs flat {label}: pcc {pcc}")
    finally:
        op.close()

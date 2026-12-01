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

import sys
import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from block_stages import (  # noqa: E402
    CALLS,
    CASE_PARAMS,
    PARAMS,
    BlockStages,
    host_weights,  # noqa: F401 (the module's host weight cache fixture)
    skip_unless_galaxy,
    _params,
    ARGS,
    INDIRECT,
)
from op_checks import (  # noqa: E402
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
# Blackhole Galaxy. The 8x4 hotchip rows are a capped (8 kW) CI Galaxy's: one chip runs most of the experts and
# throttles there (2043.1 / 2890.3 us uncapped).
COMBINE_US = {
    "dsv41_flash-8x4-5120": {"uniform": 692.5, "zipf": 908.3, "hotchip": 1181.0},
    "glm53-4x4-y-5120": {"uniform": 1207.4, "zipf": 1462.8, "hotchip": 2828.7},
    "glm53-8x4-5120": {"uniform": 673.5, "zipf": 1123.9, "hotchip": 2166.5},
    "kimi_k3-4x4-y-2560": {"uniform": 2724.4, "zipf": 2760.0, "hotchip": 3148.6},
    "kimi_k3-8x4-5120": {"uniform": 1447.1, "zipf": 1614.7, "hotchip": 3237.5},
    "minimax_m3-2x4-2048": {"uniform": 1344.7, "zipf": 1434.4, "hotchip": 1965.2},
    "minimax_m3-2x4-4096": {"uniform": 1422.0, "zipf": 1802.9, "hotchip": 3070.9},
    "minimax_m3-2x4-5120": {"uniform": 1496.9, "zipf": 2109.6, "hotchip": 3686.9},
}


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


@pytest.mark.parametrize(ARGS, [p for p in _params(("uniform", "zipf"))
                              if p.values[0].id == "glm53-8x4-5120"], indirect=INDIRECT)
def test_glm_matched_experts_rec(case, routing, mesh_device, device_params, host_weights):
    """Same dispatch, counts, token indices and packed weights in both paths.

    Different output handoffs are intentional and logged. Excess REC time is not
    labeled interference: expert completion, weight/credit waits and final drain
    must discriminate it. Actual factory plans must be checked before attribution.
    """
    from models.demos.deepseek_v3_d_p.utils.glm_profile import HostLedger, profile_context, write_json
    skip_unless_galaxy()
    output = Path(os.environ["GLM_PROFILE_OUT"])
    op = BlockStages(mesh_device, case, host_weights)
    traces = []
    flat_output = None
    ledger = HostLedger(output / "host.jsonl")
    try:
        op.route(routing)
        h = op.head
        assert op.Hr % op.xg.shape[-1] == 0
        pages = op.Hr // op.xg.shape[-1]
        def experts():
            return op.experts(op.xg, h.counts, h.regions, token_index=h.token_index,
                              x_pages_per_row=pages, y_row_major=True, down_fp32=True, output=flat_output)
        flat_output = experts()
        op.check(op(), f"matched REC {case.id} {routing}")
        ttnn.synchronize_device(mesh_device)
        write_json(output / "matched-inputs.json", dict(
            routing=routing, seed=case.seed, weights="synthetic; identical packed weights for both paths",
            input_addresses=dict(x=op.xg.buffer_address(), counts=h.counts.buffer_address(),
                                 regions=h.regions.buffer_address(), token_index=h.token_index.buffer_address(),
                                 gate_up=op.experts.w_gu.buffer_address(), down=op.experts.w_d.buffer_address()),
            flat_plan=op.experts.plan.as_dict(), accumulators=op.block.accumulators,
            splits=op.block.splits, row_blocks=op.head.row_blocks, x_pages_per_row=pages,
            down_fp32=True, standalone_output="BF16 row-major DRAM",
            fused_output="weighted snapped combine via production handoff",
            plan_match="requires comparison with actual GLM_PROFILE_REC_PLAN and flat factory records",
            real_routes=False, inference="REC minus standalone is not evidence of interference"))
        for label, fn in (("experts",experts),("rec",op)):
            with profile_context(-1, "matched_"+label):
                tid = ttnn.begin_trace_capture(mesh_device,cq_id=0)
                fn()
                ttnn.end_trace_capture(mesh_device,tid,cq_id=0)
            traces.append((label,tid))
        # Alternate paths in one process on the same Galaxy. No production ack timing here.
        for replay in range(3):
            for label,tid in traces:
                ledger.replay(lambda: ttnn.execute_trace(mesh_device,tid,cq_id=0,blocking=False),
                              lambda: ttnn.synchronize_device(mesh_device), path=label,
                              routing=routing, replay=replay)
        op.check(op(), f"matched REC after replay {case.id} {routing}")
    finally:
        ledger.close()
        for _,tid in traces:
            ttnn.release_trace(mesh_device,tid)
        if flat_output is not None:
            ttnn.deallocate(flat_output)
        op.close()

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check the intermediate precision of routed_experts_combine with packed BFP8 inputs
from the real head and dispatch (block_stages.py, uniform routing).

* test_experts_combine_xh_accuracy: SAMPLE tokens a chip against torch - PCC and the largest absolute difference
  (XH_ACCURACY lines).
* test_experts_combine_xh_perf: the op's device time on a traced replay (a barrier ahead of the op), WARMUP replays
  first, then the median of RUNS replays (XH_PERF lines; the op's slowest chip). No baseline."""

import pytest
import torch
from loguru import logger

import ttnn
from tests.ttnn.integration_tests.deepseek_moe.block_stages import (
    MESHES,
    MODELS,
    PCC,
    SAMPLE,
    BlockStages,
    Case,
    host_weights,  # noqa: F401 (the module's host weight cache fixture)
    skip_unless_galaxy,
)
from tt_py_test_utils_common.moe_block_op_checks import (
    BLOCK_OPS,
    MeshBarrier,
    median_us,
    traced_op_device_times,
)
from tt_py_test_utils_common.utility_functions import comp_pcc

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

OPS = {"routed_experts_combine": BLOCK_OPS["routed_experts_combine"]}
WARMUP = 25  # (at least 20 warm-up replays before any measured one)
RUNS = 10
# Dispatch delivers packed BFP8 inputs. Only the intermediate format varies.
CASES = [Case("glm53", "8x4", 5120), Case("kimi_k3", "8x4", 5120), Case("dsv41_flash", "8x4", 5120)]


def _xh_id(h):
    return f"xbfp8-h{'bf16' if h else 'bfp8'}"


def _params():
    out = []
    for c in CASES:
        shape, make_params, topology = MESHES[c.mesh]
        dp = make_params(**MODELS[c.model].mesh_params())
        mark = pytest.mark.requires_mesh_topology(mesh_shape=shape, topology=topology)
        for h_bf16 in (False, True):
            out.append(pytest.param(c, h_bf16, shape, dp, marks=mark, id=f"{c.id}-{_xh_id(h_bf16)}"))
    return out


PARAMS = pytest.mark.parametrize(
    "case, h_bf16, mesh_device, device_params", _params(), indirect=["mesh_device", "device_params"]
)


def _stages(mesh_device, case, h_bf16, host_weights):
    layout = moe_block_utils.FlatLayoutOptions(h_bf16=h_bf16, down_projection_k_split=0)
    op = BlockStages(mesh_device, case, host_weights, layout=layout)
    op.route("uniform")
    return op


@PARAMS
@pytest.mark.timeout(1800)
def test_experts_combine_xh_accuracy(case, h_bf16, mesh_device, device_params, host_weights):
    skip_unless_galaxy()
    op = _stages(mesh_device, case, h_bf16, host_weights)
    try:
        y = op()
        ids, ws, xin = op.routing_on_host()
        got = op.y_on_host(y)
        assert torch.isfinite(got).all(), f"{case.id} {_xh_id(h_bf16)}: non-finite outputs"
        g = torch.Generator().manual_seed(77)
        pick = torch.cat([me * op.S + torch.randperm(op.S, generator=g)[:SAMPLE] for me in range(op.N)])
        want = op.reference(ids[pick], ws[pick], xin[pick])
        ok, pcc = comp_pcc(want, got[pick], PCC)
        diff = (want - got[pick]).abs()
        logger.info(
            f"XH_ACCURACY experts+combine {case.id} {_xh_id(h_bf16)}: pcc {float(pcc):.6f}, max abs diff "
            f"{diff.max().item():.5f}, mean abs diff {diff.mean().item():.6f} over {len(pick)} tokens"
        )
        assert ok, f"{case.id} {_xh_id(h_bf16)}: pcc {pcc} < {PCC}"
    finally:
        op.close()


@PARAMS
@pytest.mark.timeout(1800)
def test_experts_combine_xh_perf(case, h_bf16, mesh_device, device_params, host_weights):
    skip_unless_galaxy()
    op = _stages(mesh_device, case, h_bf16, host_weights)
    barrier = MeshBarrier(mesh_device)
    try:
        op()  # (program build)
        barrier()
        ttnn.synchronize_device(mesh_device)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        barrier()
        op()
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        for _ in range(WARMUP):  # (warm-up replays)
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        t = traced_op_device_times(mesh_device, tid, RUNS, OPS)["routed_experts_combine"]
        ttnn.release_trace(mesh_device, tid)
    finally:
        barrier.close()
        op.close()
    us = median_us(t)
    logger.info(
        f"XH_PERF experts+combine {case.id} {_xh_id(h_bf16)}: median {us:.1f} us (min {min(t) / 1e3:.1f}, "
        f"max {max(t) / 1e3:.1f}) over {len(t)} replays after {WARMUP} warm-up"
    )

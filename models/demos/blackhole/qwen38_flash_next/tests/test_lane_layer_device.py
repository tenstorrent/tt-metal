# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""One GDN layer of the pass of two users (QWEN38_LANE_LAYER_USERS: or four) (``mtp_lanes._forward_layer_lanes_spanned``: boundary, solve, boundary, MoE) on
checkpoint weights, following itself: the traced time of a layer, and the residual rows after a few of them from a fixed
start, against a file an earlier run of this test wrote. Env: QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT;
QWEN38_LANE_LAYER (default 20); QWEN38_LANE_LAYER_REFERENCE: the file, written when it does not exist. Prints RESULT lines."""

import contextlib
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import fused, mtp_lanes
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import EMBEDDING_NAME

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or os.environ.get("QWEN38_LANES_SPAN") != "1",
    reason="requires held four-chip mesh and QWEN38_LANES_SPAN=1",
)

LANES, ROWS, TP = int(os.environ.get("QWEN38_LANE_LAYER_USERS", "2")), 4, 4
TOTAL = LANES * ROWS
LAYERS = int(os.environ.get("QWEN38_LANE_LAYER_LOOP", "24"))
REPEATS = int(os.environ.get("QWEN38_LANE_LAYER_REPEATS", "12"))


def _bits(tensor):
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_lane_layer(tp_harness):
    mesh = tp_harness.mesh_device
    _, layer = tp_harness.build_layer(int(os.environ.get("QWEN38_LANE_LAYER", "20")))
    gdn = layer.attention
    group = fused.transient_l1.group(mesh)
    fused.lane_ccl.prepare(mesh, group)
    span = fused.gr_span.resources(mesh, TOTAL)
    span.reserve_preload(fused.split_routed.ROUTER_RUN_BYTES)
    fused.expert_rows.Prediction.prepare(mesh, fused.gdn_rows_solve.lane_resources(mesh, LANES).idle)
    constants = gdn.allocate_rows_constants(ROWS), gdn.allocate_lane_rows_constants(LANES, ROWS)
    state = mtp_lanes._allocate_layer_lane_state(layer, LANES, ROWS, *constants, moe_rows=TOTAL, spanned=True)

    def upload(host, dtype, dim=None, layout=ttnn.TILE_LAYOUT):
        mapper = ttnn.ReplicateTensorToMesh(mesh) if dim is None else ttnn.ShardTensorToMesh(mesh, dim=dim)
        return ttnn.from_torch(
            host, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
        )

    counts = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
    counts[..., :LANES] = torch.tensor([3, 2, 4, 1][:LANES])
    state.attention_rows.lane_buffers.counts = upload(counts, ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    ids = torch.tensor(
        [785, 3974, 13876, 38835, 16, 488, 220, 17, 641, 279, 7167, 315, 32, 4285, 2272, 374][:TOTAL]
    )  # short texts' tokens
    rows = torch.zeros(1, 4, 32, 2560)
    rows[0, :, :TOTAL] = tp_harness.checkpoint.tensor_rows(EMBEDDING_NAME, ids).float()
    residual, start = (upload(rows.to(torch.bfloat16), ttnn.bfloat16, 3) for _ in range(2))
    residual.update_tensor_topology(start.tensor_topology())
    group.allocate()
    # the layer streams its experts at every call; here they stay
    streamer = layer.expert_streamer
    streamed = streamer.layer(layer.layer_index, namespace=layer.namespace.value)
    experts = streamed.__enter__()
    streamer.layer = lambda *_, **__: contextlib.nullcontext(experts)
    verify = SimpleNamespace(span=span, lanes=LANES, rows=ROWS)

    def looped(count):
        whole = mtp_lanes.Qwen38TTNNGatedResidualState(residual=residual, injection=None)
        carry = mtp_lanes._lane_span_into(span, verify, layer, state, None, whole, residual)
        for _ in range(count):
            carry = mtp_lanes._forward_layer_lanes_spanned(
                layer,
                carry,
                state,
                verify,
                prepared_ple_rows=None,
                rope_rows=None,
                qsa_inputs=None,
                following=(layer, state),
            )
        if carry.ahead is not None:
            carry.ahead.deallocate()
        ttnn.deallocate(carry.projected)
        ttnn.deallocate(carry.injection)

    looped(3)
    got = torch.cat(_bits(residual), dim=3)[0, :, :TOTAL].float()
    assert torch.isfinite(got).all()
    moved = float((got - rows[0, :, :TOTAL]).norm() / rows[0, :, :TOTAL].norm())
    logger.info(f"RESULT residual moved by {moved:.4f} of its start")
    path = os.environ.get("QWEN38_LANE_LAYER_REFERENCE")
    if path and not Path(path).exists():
        torch.save(got, path)
    elif path:
        want = torch.load(path)  # of the same users or fewer
        by_row = [(got[:, r] - want[:, r]).norm() / (want[:, r] - rows[0, :, r]).norm() for r in range(want.shape[1])]
        logger.info(f"RESULT against the reference, by row, of the move: {[round(float(e), 5) for e in by_row]}")
        assert max(by_row) < 0.05  # four users' partials are summed in dest, two users' by the packer

    def timed(count):
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        ttnn.copy(start, residual)
        looped(count)
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        for _ in range(REPEATS):
            begin = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - begin) * 1e6)
        if os.environ.get("TT_METAL_DEVICE_PROFILER") == "1":
            ttnn.ReadDeviceProfiler(mesh)
        ttnn.release_trace(mesh, trace)
        return statistics.median(times[REPEATS // 4 :])

    ttnn.copy(start, residual)
    short, long = timed(4), timed(4 + LAYERS)
    logger.info(f"RESULT layer: {(long - short) / LAYERS:.2f} us")
    streamed.__exit__(None, None, None)

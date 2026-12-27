# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""GDN layers of one user's pass (``mtp_v2._forward_layer_verify_spanned``: boundary, solve, boundary, MoE) on checkpoint
weights, one after another from a short text's embeddings: the traced time of a layer, and the residual rows after them
against a file an earlier run of this test wrote. Env: QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT; QWEN38_VERIFY_LAYERS
(their indices); QWEN38_VERIFY_LAYERS_REFERENCE: the file, written when it does not exist. Prints RESULT lines."""

import contextlib
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import fused, mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import EMBEDDING_NAME

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or not os.environ.get("QWEN38_CACHE_ROOT"),
    reason="requires held four-chip mesh and QWEN38_CACHE_ROOT",
)

ROWS = 4
LAYERS = [int(i) for i in os.environ.get("QWEN38_VERIFY_LAYERS", "4,5,6,8,9,10,12,13,14").split(",")]
REPEATS = 40


def _bits(tensor):
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_verify_layer(tp_harness):
    mesh = tp_harness.mesh_device
    builder, first = tp_harness.build_layer(LAYERS[0])
    layers = [first, *(builder.build_backbone_layer(index) for index in LAYERS[1:])]
    group = fused.transient_l1.group(mesh)
    fused.lane_ccl.prepare(mesh, group)
    span = fused.gr_span.resources(mesh)
    span.reserve_preload(fused.split_routed.ROUTER_RUN_BYTES, transient=True)
    solve = fused.gdn_rows_solve.lane_resources(mesh, 1)
    fused.expert_rows.Prediction.prepare(mesh, solve.idle)
    span.pack_in_l1()
    constants = first.attention.allocate_rows_constants(ROWS)
    chain = [
        (
            layer,
            mtp_v2._allocate_layer_verify_state(layer, ROWS, constants, moe_rows=ROWS),
            layer.allocate_generic_state(),
        )
        for layer in layers
    ]

    def upload(host, dtype, dim=None, layout=ttnn.TILE_LAYOUT):
        mapper = ttnn.ReplicateTensorToMesh(mesh) if dim is None else ttnn.ShardTensorToMesh(mesh, dim=dim)
        return ttnn.from_torch(
            host, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
        )

    accepted = upload(torch.full((1, 1, 1, 1), 2.0), ttnn.float32)
    for _, verify, _ in chain:
        fused.gdn_rows_scan.buffers_of(verify.attention).accepted = accepted
    ids = torch.tensor([785, 3974, 13876, 38835])
    rows = torch.zeros(1, 4, 32, 2560)
    rows[0, :, :ROWS] = tp_harness.checkpoint.tensor_rows(EMBEDDING_NAME, ids).float()
    residual, start = (upload(rows.to(torch.bfloat16), ttnn.bfloat16, 3) for _ in range(2))
    residual.update_tensor_topology(start.tensor_topology())
    group.allocate()
    # a layer streams its experts at every call; here they stay
    streamer = first.expert_streamer
    experts = {i: streamer.cache.load_layer(mesh, layer_index=i, namespace=first.namespace.value) for i in LAYERS}
    for layer in layers:
        layer.expert_streamer.layer = lambda index, **_: contextlib.nullcontext(experts[index])
    _run(mesh, chain, solve, residual, start, rows)


def _run(mesh, chain, solve, residual, start, rows):
    rows_of = mtp_v2._LaneRows(solve, None, None)

    def looped(rounds):
        carry = None
        for _ in range(rounds):
            ttnn.copy(start, residual)
            whole = mtp_v2.Qwen38TTNNGatedResidualState(residual=residual, injection=None)
            carry = mtp_v2._rows_span_into(solve, *chain[0][:2], None, whole, None)
            for i, (layer, verify, state) in enumerate(chain):
                carry = mtp_v2._forward_layer_verify_spanned(
                    layer,
                    carry,
                    state,
                    verify,
                    prepared_ple_rows=None,
                    rope_rows=None,
                    qsa_verify=rows_of,
                    qsa_chunk_constants=None,
                    selectors=None,
                    following=chain[(i + 1) % len(chain)],
                )
            if carry.ahead is not None:
                carry.ahead.deallocate()
            ttnn.deallocate(carry.projected)
            ttnn.deallocate(carry.injection)

    looped(1)
    got = torch.cat(_bits(residual), dim=3)[0, :, :ROWS].float()
    assert torch.isfinite(got).all()
    moved = float((got - rows[0, :, :ROWS]).norm() / rows[0, :, :ROWS].norm())
    logger.info(f"RESULT residual moved by {moved:.4f} of its start")
    path = os.environ.get("QWEN38_VERIFY_LAYERS_REFERENCE")
    if path and not Path(path).exists():
        torch.save(got, path)
    elif path:
        want = torch.load(path)
        by_row = [(got[:, r] - want[:, r]).norm() / (want[:, r] - rows[0, :, r]).norm() for r in range(ROWS)]
        logger.info(f"RESULT against the reference, by row, of the move: {[round(float(e), 5) for e in by_row]}")
        assert max(by_row) < 0.03

    def timed(count):
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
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

    short, long = timed(1), timed(5)
    logger.info(f"RESULT layer: {(long - short) / 4 / len(chain):.2f} us")

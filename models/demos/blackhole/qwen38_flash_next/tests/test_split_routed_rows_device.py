# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""split_routed on the MTP verify's rows (layer 0's real weights): the leader's expert union by the bitmap
(QWEN38_SPLIT_UNION_NET=1) against the insertion (=0), bitwise on every row's partial at 2, 4, 5 and 8 rows from
distinct routings, then both timed at 4 rows (traced slope, µs per call). Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

LAYER_INDEX = 0
SHORT, LONG, REPS = 8, 40, 5


def _replay_ms(mesh, op, n: int) -> float:
    op()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(n):
            op()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    times = []
    for _ in range(REPS):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        times.append((time.perf_counter() - start) * 1e3)
    ttnn.release_trace(mesh, trace)
    return statistics.median(times)


@run_for_blackhole()
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 64 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
def test_split_routed_union(tp_harness, monkeypatch):
    harness = tp_harness
    mesh = harness.mesh_device
    builder, layer = harness.build_layer(LAYER_INDEX)
    moe = layer.mlp
    weights = moe.weights
    generator = torch.Generator().manual_seed(4700)
    with builder.expert_streamer.layer(LAYER_INDEX) as (packed_w0_w1, packed_w2):

        def split(full):
            return fused.split_routed.split_routed(
                full,
                weights.split_router,
                packed_w0_w1,
                packed_w2,
                weights.split_shared_gate_up,
                weights.split_shared_down,
                banks=moe.split_banks,
                router_plan=weights.split_router_plan,
            )

        def upload(rows, distinct):
            vectors = torch.randn((distinct, HIDDEN_SIZE), generator=generator)
            host = torch.stack([vectors[r % distinct] for r in range(rows)]).reshape(1, 1, rows, HIDDEN_SIZE)
            return ttnn.from_torch(
                host.to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        def partials(full, rows, knob):
            monkeypatch.setenv("QWEN38_SPLIT_UNION_NET", knob)
            out = split(full)
            host = [ttnn.to_torch(t).reshape(-1, HIDDEN_SIZE)[:rows].clone() for t in ttnn.get_device_tensors(out)]
            ttnn.deallocate(out)
            return host

        for rows, distinct in ((2, 2), (4, 4), (4, 2), (5, 5), (8, 8), (1, 1)):
            for trial in range(2):
                full = upload(rows, distinct)
                base, bitmap = partials(full, rows, "0"), partials(full, rows, "1")
                for device, (b, m) in enumerate(zip(base, bitmap)):
                    assert torch.equal(b, m), f"{rows} rows / {distinct} routings, device {device}: partials differ"
                ttnn.deallocate(full)
            logger.info(f"RESULT union bitmap vs insertion, {rows} rows from {distinct} routings: bitwise")
        for distinct in (1, 3):
            full = upload(4, distinct)
            for round_ in range(3):
                for knob in ("0", "1"):
                    monkeypatch.setenv("QWEN38_SPLIT_UNION_NET", knob)
                    op = lambda: ttnn.deallocate(split(full))
                    us = (_replay_ms(mesh, op, LONG) - _replay_ms(mesh, op, SHORT)) / (LONG - SHORT) * 1e3
                    logger.info(
                        f"RESULT split_routed 4 rows {distinct} routings QWEN38_SPLIT_UNION_NET={knob} "
                        f"(round {round_}): {us:.2f} us per call"
                    )
            ttnn.deallocate(full)

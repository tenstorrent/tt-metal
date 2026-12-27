# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""split_routed alone on layer 0's real weights at 1 row and at R rows built from 1..R distinct row vectors: the
traced time per call (slope between two trace lengths) and the stage stamps (kernels/stamps.h) from device 0, with the
union of the rows' top-k experts counted on the host from the router weight, per form. Measurement, not a gate. Env:
QWEN38_FUSED_DEVICE_TEST=1; QWEN38_MRT_CASES (default 1x1,4x1,4x2,4x3,4x4 = rows x distinct); QWEN38_MRT_FORMS
(default 100,110,101,111 = QWEN38_SPLIT_ROW_SPLIT, QWEN38_SPLIT_GU_RUN_POP, QWEN38_SPLIT_ROUND_PIPE)."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.tests.test_moe_half_stamps_device import (
    LAYER_INDEX,
    _per_iteration_us,
    _stamp_lines,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

CASES = [
    tuple(int(v) for v in c.split("x")) for c in os.environ.get("QWEN38_MRT_CASES", "1x1,4x1,4x2,4x3,4x4").split(",")
]
FORMS = [v for v in os.environ.get("QWEN38_MRT_FORMS", "100,110,101,111").split(",") if v]
TOP_K = 10
CHUNK = 180
ROUTED_EXPERTS = 512


def _router_host(weights):
    """The [HIDDEN_SIZE, 512] router weight on the host, or None when its device layout is not that."""

    router = getattr(weights, "router", None)
    if router is None:
        return None
    try:
        host = ttnn.to_torch(ttnn.get_device_tensors(router)[0]).float()
    except Exception as error:  # measurement aid only
        logger.info(f"RESULT mrt router read failed: {error}")
        return None
    host = host.reshape(-1, host.shape[-1])
    if host.shape == (HIDDEN_SIZE, ROUTED_EXPERTS):
        return host
    if host.shape == (ROUTED_EXPERTS, HIDDEN_SIZE):
        return host.t()
    logger.info(f"RESULT mrt router host shape {tuple(host.shape)}: no union count")
    return None


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 64 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
def test_moe_rows_timeline(tp_harness, monkeypatch):
    harness = tp_harness
    mesh = harness.mesh_device
    builder, layer = harness.build_layer(LAYER_INDEX)
    moe = layer.mlp
    weights = moe.weights
    stamps = fused.split_routed.stamps_tensor(mesh)
    router = _router_host(weights)
    generator = torch.Generator().manual_seed(4200)
    vectors = torch.randn((4, HIDDEN_SIZE), generator=generator)

    with builder.expert_streamer.layer(LAYER_INDEX) as (packed_w0_w1, packed_w2):

        def split(full, with_stamps=False):
            return fused.split_routed.split_routed(
                full,
                weights.split_router,
                packed_w0_w1,
                packed_w2,
                weights.split_shared_gate_up,
                weights.split_shared_down,
                banks=moe.split_banks,
                router_plan=weights.split_router_plan,
                stamps=stamps if with_stamps else None,
            )

        for form in FORMS:
            monkeypatch.setenv("QWEN38_SPLIT_ROW_SPLIT", form[0])
            monkeypatch.setenv("QWEN38_SPLIT_GU_RUN_POP", form[1])
            monkeypatch.setenv("QWEN38_SPLIT_ROUND_PIPE", form[2])
            for rows, distinct in CASES:
                host = vectors[[r % distinct for r in range(rows)]]
                union = "-"
                if router is not None:
                    ids = torch.topk(host.to(torch.bfloat16).float() @ router, TOP_K, dim=-1).indices
                    union = len(set(ids.reshape(-1).tolist()))
                full = ttnn.from_torch(
                    host[None, None].to(torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                )

                def step():
                    ttnn.deallocate(split(full))

                case = f"split,pop,pipe={form} rows={rows} distinct={distinct}"
                us = _per_iteration_us(mesh, step)
                logger.info(f"RESULT mrt {case} union~{union}: split_routed {us:.2f} us per call")
                ttnn.deallocate(split(full, with_stamps=True))
                ttnn.synchronize_device(mesh)
                lines = _stamp_lines(mesh, stamps)
                for index, line in enumerate(lines if (rows, distinct) in ((1, 1), (4, 4)) else lines[:1]):
                    for start in range(0, len(line), CHUNK):
                        logger.info(f"RESULT mrt stamps {case} {index}.{start // CHUNK}: {line[start:start + CHUNK]}")
                ttnn.deallocate(full)
    ttnn.deallocate(stamps)

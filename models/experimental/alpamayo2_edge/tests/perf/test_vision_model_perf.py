# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Perf harness for the vision tower on one driving observation.

The first forward compiles the kernels and is the PCC gate. The forward is then
captured as a trace: the capture fails on any host transfer inside it, so it also
checks that the tower runs on device end to end. One replay runs between Tracy's
``start`` and ``stop`` signposts for the device-time report, and timed replays give
the end-to-end latency. Input preparation on the host is timed apart from it.
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    observation,
    projector_state_dict,
    reference_tower,
    to_host,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower

NUM_TIMED_REPLAYS = 10


@torch.no_grad()
@pytest.mark.timeout(1500)
# Headroom for the tower's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 64 << 20}], indirect=True)
def test_vision_model_perf(device):
    from tracy import signpost

    pixel_values, grid_thw = observation()
    expected = reference_tower()(pixel_values, grid_thw)
    tt_model = TtVisionTower(device, vision_config(), visual_state_dict(), projector_state_dict())

    start = time.perf_counter()
    inputs = tt_model.prepare_inputs(pixel_values, grid_thw)
    ttnn.synchronize_device(device)
    logger.info(f"Host input preparation and upload: {(time.perf_counter() - start) * 1e3:.1f} ms")

    out = tt_model(inputs)
    assert_pcc(expected, to_host(out, inputs.num_tokens))
    ttnn.deallocate(out)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    out = tt_model(inputs)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        ttnn.synchronize_device(device)
        # Empties the device profiler buffers so the signposted replay starts from a clean budget.
        ttnn.ReadDeviceProfiler(device)
        signpost("start")
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        signpost("stop")
        assert_pcc(expected, to_host(out, inputs.num_tokens))

        start = time.perf_counter()
        for _ in range(NUM_TIMED_REPLAYS):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)
        latency_ms = (time.perf_counter() - start) * 1e3 / NUM_TIMED_REPLAYS
        logger.info(
            f"Vision tower, {grid_thw.shape[0]} frames, {vision_config().num_hidden_layers} layers: "
            f"{latency_ms:.2f} ms per traced forward"
        )
    finally:
        ttnn.release_trace(device, trace_id)

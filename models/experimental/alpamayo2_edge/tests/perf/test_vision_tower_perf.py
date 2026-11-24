# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Tracy harness for the vision tower on one driving observation.

The first forward compiles the kernels and is the PCC gate. The forward is then
captured as a trace and replayed once between Tracy's ``start`` and ``stop``
signposts, so the ops report covers already-compiled programs with no host
dispatch in between. The capture fails on any host transfer inside it, which also
checks that the tower runs on device end to end. The replay's output is checked
against the reference after the signposted region.

Run under ``python -m tracy -p -r -v -m pytest ...`` and report the ops CSV with
``tt-perf-report --tracing-mode``.
"""

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.tests.common import assert_pcc, vision_config
from models.experimental.alpamayo2_edge.tests.vision_common import (
    VISION_TOKENS_PCC,
    vision_inputs,
    projector_state_dict,
    reference_tower,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower


@torch.no_grad()
@pytest.mark.timeout(1500)
# Headroom for the tower's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 64 << 20}], indirect=True)
def test_vision_tower_perf(device):
    # Imported here: only the perf harness runs under Tracy.
    from tracy import signpost

    pixel_values, grid_thw = vision_inputs()
    expected = reference_tower()(pixel_values, grid_thw)
    tt_model = TtVisionTower(device, vision_config(), visual_state_dict(), projector_state_dict())
    groups = tt_model.prepare_inputs(pixel_values, grid_thw)

    outputs = tt_model(groups)
    assert_pcc(expected, tt_model.tokens_to_torch(outputs, grid_thw), VISION_TOKENS_PCC)
    for out in outputs:
        ttnn.deallocate(out)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    outputs = tt_model(groups)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        ttnn.synchronize_device(device)
        # Empties the device profiler buffers so the signposted replay starts from a clean budget.
        ttnn.ReadDeviceProfiler(device)
        signpost("start")
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        signpost("stop")
        assert_pcc(expected, tt_model.tokens_to_torch(outputs, grid_thw), VISION_TOKENS_PCC)
    finally:
        ttnn.release_trace(device, trace_id)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measurement helper (not for merge): one experts + combine call on a block case, its output saved to
$MOE_LAYER_DUMP (compared across builds by the job's COMPARE)."""

import os

import pytest
import torch

import ttnn
from tests.ttnn.integration_tests.deepseek_moe.block_stages import (
    PARAMS,
    BlockStages,
    host_weights,  # noqa: F401
    skip_unless_galaxy,
)


@PARAMS
@pytest.mark.timeout(900)
def test_experts_combine_dump(case, routing, mesh_device, device_params, host_weights):  # noqa: F811
    skip_unless_galaxy()
    op = BlockStages(mesh_device, case, host_weights)
    try:
        op.route(routing)
        y = op()
        ttnn.synchronize_device(mesh_device)
        out = torch.cat([ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(y)])
        if os.environ.get("MOE_LAYER_DUMP"):
            torch.save(out, os.environ["MOE_LAYER_DUMP"])
    finally:
        op.close()

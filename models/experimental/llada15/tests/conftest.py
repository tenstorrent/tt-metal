# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.utils.tensor import from_torch


@pytest.fixture(autouse=True)
def axis_topology_for_the_wheel(request, monkeypatch):
    """The ttnn 0.85.0 wheel lacks ``get_axis_topology``, which CCLManager asks whether a Ring axis wraps.

    ``get_usable_topology`` makes the same check, so an axis that does not wrap still makes CCLManager raise.
    """
    if hasattr(ttnn, "get_axis_topology") or "mesh_device" not in request.fixturenames:
        return
    logger.warning("ttnn has no get_axis_topology: asking get_usable_topology instead")
    mesh_device = request.getfixturevalue("mesh_device")
    chips = mesh_device.get_num_devices()
    probe = from_torch(torch.zeros(chips, 1, 32, 32), device=mesh_device, mesh_axes=[1, None, None, None])

    def get_axis_topology(mesh_device, fabric_config, axis):
        if fabric_config != ttnn.FabricConfig.FABRIC_1D_RING:
            return ttnn.Topology.Linear
        return ttnn.get_usable_topology(probe, ttnn.Topology.Ring, axis)

    monkeypatch.setattr(ttnn, "get_axis_topology", get_axis_topology, raising=False)

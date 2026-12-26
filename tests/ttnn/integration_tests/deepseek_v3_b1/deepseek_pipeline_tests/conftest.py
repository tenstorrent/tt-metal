# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Mesh device fixture for the deepseek pipeline smoke test.

The pipeline tests pass ``fabric_router_config`` (and on other configs,
``worker_l1_size``) through ``device_params``. The top-level
``conftest.bh_2d_mesh_device_context`` threads those kwargs through
``set_fabric`` before opening the mesh.
"""

from __future__ import annotations

import os

import pytest

from conftest import bh_2d_mesh_device_context, fixture_metal_env
from tests.ttnn.requires_device import skip_items_unless_mesh_device


def pytest_collection_modifyitems(config, items):
    skip_items_unless_mesh_device(
        items,
        os.path.dirname(os.path.abspath(__file__)),
        "Deepseek pipeline tests require MESH_DEVICE to be set",
    )


@pytest.fixture(scope="function")
def deepseek_pipeline_mesh_device(request, device_params):
    try:
        param = request.param
    except (ValueError, AttributeError):
        param = (4, 2)
    assert param == (4, 2), f"deepseek pipeline tests expect deepseek_pipeline_mesh_device=(4, 2) per rank, got {param}"

    with bh_2d_mesh_device_context(device_params, fixture_metal_env(request, device_params)) as md:
        yield md

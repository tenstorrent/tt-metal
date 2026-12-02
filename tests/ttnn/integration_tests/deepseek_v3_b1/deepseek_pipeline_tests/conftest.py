# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Folder-local mesh device fixture for the deepseek pipeline smoke test.

Named ``deepseek_pipeline_mesh_device`` (not ``mesh_device``) so it does
not shadow ``exabox/conftest.py``'s ``mesh_device`` or the
root ``mesh_device`` — shadowed fixtures are awkward to work around when
running adjacent tests locally.

Why this fixture exists at all: ``exabox/conftest.py``'s
``mesh_device`` pops only ``fabric_config`` from ``device_params`` before
calling ``ttnn.open_mesh_device(**device_params)``. The deepseek
pipeline tests pass ``fabric_router_config`` (and on other configs,
``worker_l1_size``) through ``device_params``, which would leak into
``open_mesh_device`` as an unknown kwarg and fail with::

  TypeError: open_mesh_device() got an unexpected keyword argument
  'fabric_router_config'

The top-level ``conftest.bh_2d_mesh_device_context`` knows how to thread
all the BH fabric-config kwargs through ``set_fabric`` before opening
the mesh, so we wrap it here.
"""

from __future__ import annotations

import os

import pytest

from conftest import bh_2d_mesh_device_context


def pytest_configure(config):
    # The exabox conftest registers the same marker; skip a second registration when both are loaded.
    markers = config.getini("markers")
    if any(str(line).lstrip().startswith("requires_device") for line in markers):
        return
    config.addinivalue_line(
        "markers",
        "requires_device(device_types): mark test to run only on specified device types. "
        "device_types is a list of strings, e.g. ['QUAD_BH']. "
        "Checked against the MESH_DEVICE environment variable.",
    )


def pytest_collection_modifyitems(config, items):
    # The exabox hook only skips tests under its own directory.
    mesh_device_env = os.getenv("MESH_DEVICE", "").upper()
    pipeline_dir = os.path.dirname(os.path.abspath(__file__)) + os.sep

    for item in items:
        if not str(item.path).startswith(pipeline_dir):
            continue

        if not mesh_device_env:
            item.add_marker(pytest.mark.skip(reason="Deepseek pipeline tests require MESH_DEVICE to be set"))
            continue

        marker = item.get_closest_marker("requires_device")
        if marker is None:
            continue
        device_types = marker.args[0] if marker.args else []
        if isinstance(device_types, str):
            device_types = [device_types]
        if mesh_device_env not in device_types:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"Test requires device type(s) {device_types}, but MESH_DEVICE={mesh_device_env}"
                )
            )


@pytest.fixture(scope="function")
def deepseek_pipeline_mesh_device(request, device_params):
    try:
        param = request.param
    except (ValueError, AttributeError):
        param = (4, 2)
    assert param == (4, 2), f"deepseek pipeline tests expect deepseek_pipeline_mesh_device=(4, 2) per rank, got {param}"

    with bh_2d_mesh_device_context(device_params) as md:
        yield md

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Skip tests marked requires_device unless MESH_DEVICE names one of those types."""

import os

import pytest


def skip_items_unless_mesh_device(items, directory, unset_reason):
    mesh_device_env = os.getenv("MESH_DEVICE", "").upper()
    prefix = os.path.abspath(directory) + os.sep
    for item in items:
        if not str(item.path).startswith(prefix):
            continue
        if not mesh_device_env:
            item.add_marker(pytest.mark.skip(reason=unset_reason))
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

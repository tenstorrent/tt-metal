# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""line_all_gather unit tests: a multi-device op, so there is no single `device` fixture. `mesh_device` comes from the
golden suite's cached fabric mesh (FABRIC_2D, production router payload); a test picks its mesh shape with the
`mesh_shape` parameter (default: the system mesh). Items are sorted by mesh shape so each mesh opens once."""

import pytest

from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests._ccl.topology import system_mesh_shape
import ttnn

_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache


def _shape_of(item):
    cs = getattr(item, "callspec", None)
    shape = cs.params.get("mesh_shape") if cs is not None else None
    return tuple(shape) if shape else tuple(system_mesh_shape())


def pytest_collection_modifyitems(items):
    items.sort(key=lambda item: (str(item.path), _shape_of(item)))


@pytest.fixture(name="mesh_device")
def mesh_device(request, _fabric_mesh_cache):
    shape = _shape_of(request.node)
    return _fabric_mesh_cache.get(ttnn.FabricConfig.FABRIC_2D, shape)

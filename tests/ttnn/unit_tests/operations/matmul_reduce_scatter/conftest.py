# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter unit tests: a multi-device op, so instead of the single-device `use_module_device` hook this
directory provides a fabric `mesh_device` (default (1, 4), FABRIC_2D, the production 14 KiB router payload), cached
across the session and reopened only when a test asks for another shape / fabric config via indirect parametrization:

    @pytest.mark.parametrize("mesh_device", [((4, 1), ttnn.FabricConfig.FABRIC_2D)], indirect=True)
"""

import pytest
import ttnn

from eval.golden_tests._ccl.mesh_fixtures import FabricMeshCache


@pytest.fixture(scope="session")
def _mrs_mesh_cache():
    cache = FabricMeshCache()
    yield cache
    cache.close()


@pytest.fixture
def mesh_device(request, _mrs_mesh_cache):
    shape, fabric = getattr(request, "param", ((1, 4), ttnn.FabricConfig.FABRIC_2D))
    return _mrs_mesh_cache.get(fabric, shape)

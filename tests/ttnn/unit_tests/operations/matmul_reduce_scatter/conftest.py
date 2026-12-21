# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter unit tests: the golden suite's shared fabric-mesh fixtures (a fused CCL op has no
single-device module fixture). Tests take `mesh_device` and pin their mesh with `mesh_shape` / `fabric_config`
parameters; the mesh is opened once per (fabric config, mesh shape) and cached for the session."""

from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for

pytest_configure = mesh_fixtures.pytest_configure
pytest_collection_modifyitems = mesh_fixtures.collection_hook(__file__, fabric_config_for)
_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)

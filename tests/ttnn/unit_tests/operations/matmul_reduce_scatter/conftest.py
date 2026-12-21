# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter unit tests: the golden suite's shared fused-CCL fabric-mesh fixtures
(eval/golden_tests/_ccl/mesh_fixtures.py). Tests take `mesh_device` and pick their mesh with the `mesh_shape` and
`fabric_config` parameters; no test opens a device itself."""

from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests._ccl.mesh_fixtures import production_router_config  # noqa: F401 — re-exported
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for

pytest_configure = mesh_fixtures.pytest_configure
pytest_collection_modifyitems = mesh_fixtures.collection_hook(__file__, fabric_config_for)
_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)

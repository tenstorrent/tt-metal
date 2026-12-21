# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter unit tests: the golden suite's shared fused-CCL mesh fixtures
(eval/golden_tests/_ccl/mesh_fixtures.py). A test picks its mesh with `mesh_shape` / `fabric_config` parameters (or
`topology` + `cluster_axis`); the mesh is opened once per (fabric config, mesh shape) and reused."""

from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for

pytest_configure = mesh_fixtures.pytest_configure
pytest_collection_modifyitems = mesh_fixtures.collection_hook(__file__, fabric_config_for)
_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Open each fabric mesh once per session for this op's unit tests.

The golden suite's shared mesh fixtures (eval/golden_tests/_ccl/mesh_fixtures.py): `mesh_device` is the
system mesh, opened with the fabric config a test asks for and KEPT OPEN across tests; it is reopened only
when the fabric config or the mesh shape changes, and the collection hook orders the tests so each mesh
opens once. A test picks its mesh by its parameters: `mesh_shape` (default: the system mesh) and
`fabric_config` (default: the suite's config for the test's `topology` / `cluster_axis` parameters, or for
an `axes` dict). Tests take `mesh_device` by name; do not define another `mesh_device` or `device` fixture,
pass `device_params`, or open a mesh in a test.
"""
from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for

pytest_configure = mesh_fixtures.pytest_configure
pytest_collection_modifyitems = mesh_fixtures.collection_hook(__file__, fabric_config_for)
_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)

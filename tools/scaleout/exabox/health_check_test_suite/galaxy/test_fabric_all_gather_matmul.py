# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""fabric_all_gather_matmul_galaxy: the ccl Galaxy test's fused all-gather + matmul on the plain (8, 4) 2D mesh, which
needs no wrap-around cables, along each axis as a line: the TP axis of 4 and the SP axis of 8. Each call is checked on
every device. diag/device_tests.py runs it from the tt-metal root (PYTHONPATH = the root)."""

import pytest

import ttnn
from tests.ttnn.unit_tests.operations.ccl.blackhole_CI.galaxy.galaxy_nightly.test_all_gather_minimal_matmul_fabric2d_bh import (
    _LINEAR,
    _galaxy,
    _run,
)

_CASES = [
    # The ccl test's linear_tp kda_input_projection case.
    pytest.param(_LINEAR, id="linear_tp"),
    # Its linear_sp case: the SP axis (0) is not wrapped on a plain 2D mesh.
    pytest.param(
        dict(_LINEAR, gather_axis=0, rows_per_device=320, n_per_device=11 * 20 * 32, N_block=20), id="linear_sp"
    ),
]


@pytest.mark.parametrize(
    "mesh_device, device_params", [_galaxy(ttnn.FabricConfig.FABRIC_2D, "SP8xTP4-mesh")], indirect=True
)
@pytest.mark.parametrize("case", _CASES)
def test_all_gather_matmul(mesh_device, case):
    _run(mesh_device, **case)

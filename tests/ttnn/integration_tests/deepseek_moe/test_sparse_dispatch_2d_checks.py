# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Repeated dispatch of the same local rows and routes must reproduce the packed bytes.

BlockStages runs the head once with seeded inputs and routing bias. The test compares
every chip's packed output on the host after each subsequent dispatch.
"""

import pytest

from tests.ttnn.integration_tests.deepseek_moe.block_stages import (
    CALLS,
    PARAMS,
    BlockStages,
    host_weights,  # noqa: F401 (the module's host weight cache fixture)
    skip_unless_galaxy,
)
from tt_py_test_utils_common.moe_block_op_checks import DeterminismMarker


@PARAMS
@pytest.mark.timeout(1800)
def test_sparse_dispatch_2d_determinism(case, routing, mesh_device, device_params, host_weights):  # noqa: F811
    skip_unless_galaxy()
    st = BlockStages(mesh_device, case, host_weights)
    try:
        st.route(routing)  # (the head, then a first dispatch)
        det = DeterminismMarker(mesh_device)
        det.add({"xbuf": st.xg.storage})  # (the route's dispatch: the baseline the later calls must match)
        for _ in range(CALLS):
            det.add({"xbuf": st.dispatch()})  # (the same buffer, filled again)
        det.assert_identical(f"sparse_dispatch_2d {case.id} {routing}")
    finally:
        st.close()

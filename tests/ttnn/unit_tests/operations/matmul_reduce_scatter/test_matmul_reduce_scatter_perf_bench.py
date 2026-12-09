# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Zone-profile bench (not a correctness gate): runs one LOOSE_CASES entry on its pinned mesh a few times so
`run_safe_pytest.sh --profile` (device profiler) captures the kernels' MaybeDeviceZoneScope zones.
MRS_BENCH_CASE = index into LOOSE_CASES (default 0); MRS_BENCH_ITERS (default 3)."""

import os

import pytest
import ttnn

from eval.golden_tests.matmul_reduce_scatter.feature_spec import LOOSE_CASES
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter

CASE = LOOSE_CASES[int(os.environ.get("MRS_BENCH_CASE", "0"))]
ITERS = int(os.environ.get("MRS_BENCH_ITERS", "3"))
AXES = {k: v for k, v in CASE.items() if k not in ("inputs", "extras")}


@pytest.mark.parametrize("mesh_shape,fabric_config", [(CASE["extras"]["mesh_shape"], CASE["extras"]["fabric_config"])])
def test_bench(mesh_shape, fabric_config, mesh_device):
    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

    call, check = prepare_matmul_reduce_scatter(
        CASE["inputs"], mesh_device=mesh_device, extras=CASE["extras"], op=matmul_reduce_scatter, **AXES
    )
    out = None
    for _ in range(ITERS):
        out = call()
    ttnn.synchronize_device(mesh_device)
    check(out)

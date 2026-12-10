# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""eval/ccl_perf protocol on the split_line_senders COPY of matmul_reduce_scatter (mrs/).

Variant knobs (env): TT_SLS_W_SPLIT=0 (baseline: one diagonal sender per W-line) | 1 (every W-line member reads and
multicasts a k-row slice of the window, rotating sender); TT_SLS_W_ROWS = k-rows per rotating round (default 8);
TT_SLS_A_SPLIT=0|1 same for the A lines. Usage: as eval/golden_tests/matmul_reduce_scatter/perf_measure.py with
CCL_PERF_NODEIDS.
"""

from eval.golden_tests._ccl import perf_measure  # noqa: I001 — sets the profiler env before any mesh opens
from eval.golden_tests.matmul_reduce_scatter.feature_spec import LOOSE_CASES
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from eval.golden_tests.matmul_reduce_scatter.test_golden import _loose_cases, _parametrize_cases
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for
from ttnn.operations.matmul_reduce_scatter.perf_experiments.split_line_senders.mrs import matmul_reduce_scatter  # type: ignore
from eval.golden_tests._ccl import mesh_fixtures

# mesh fixtures of the golden conftest, defined here (a conftest under ttnn/ttnn imports ttnn twice); run with
# --import-mode=prepend (run.sh)
_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)

perf_mesh, test_perf_measure = perf_measure.build(
    "matmul_reduce_scatter_sls",
    op=matmul_reduce_scatter,
    prepare=prepare_matmul_reduce_scatter,
    loose_cases=_loose_cases,
    parametrize_cases=_parametrize_cases,
    fabric_config_for=fabric_config_for,
    loose_count=len(LOOSE_CASES),
)

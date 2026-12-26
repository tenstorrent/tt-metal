# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stock ttnn.all_gather(x, dim, cluster_axis, topology=Linear, DRAM) on line_all_gather's perf cases, by the same
eval/ccl_perf.py protocol as eval/golden_tests/line_all_gather/perf_measure.py (the baseline the task asks for: stock
was not measured on the box at G = 4). Not collected by default (name); run as

    CCL_PERF_CASES=all CCL_PERF_OUT=<dir> scripts/run_safe_pytest.sh --no-precompile \\
        tests/ttnn/unit_tests/operations/line_all_gather/perf_stock_measure.py -s
"""

from eval.golden_tests._ccl import perf_measure  # noqa: I001 — sets the profiler env before any mesh opens
import ttnn

from eval.golden_tests.line_all_gather.feature_spec import LOOSE_CASES
from eval.golden_tests.line_all_gather.helpers import prepare_line_all_gather
from eval.golden_tests.line_all_gather.test_golden import _loose_cases, _parametrize_cases
from eval.golden_tests.line_all_gather.topology import fabric_config_for, fabric_config_of, mesh_shape_of
from eval import ccl_perf
import pytest


def stock_all_gather(x, *, dim, cluster_axis, topology=ttnn.Topology.Linear, num_links=None, **_):
    return ttnn.all_gather(
        x, dim=dim, cluster_axis=cluster_axis, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


test_perf_measure = perf_measure.build(
    "line_all_gather_stock",
    op=stock_all_gather,
    prepare=prepare_line_all_gather,
    loose_cases=_loose_cases,
    parametrize_cases=_parametrize_cases,
    fabric_config_for=fabric_config_for,
    loose_count=len(LOOSE_CASES),
)[1]


@pytest.fixture(name="perf_mesh")
def perf_mesh(request, _fabric_mesh_cache):  # the suite's resolver: opens the pinned (1, 4) line on the 4x1 box
    return _fabric_mesh_cache.get(
        fabric_config_of(request), mesh_shape_of(request), trace_region_size=ccl_perf.TRACE_REGION_SIZE
    )

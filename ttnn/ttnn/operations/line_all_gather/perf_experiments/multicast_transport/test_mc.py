# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Multicast-transport variant of line_all_gather (experiment). test_correct: bit-exact on every chip, 3 repeated
calls. test_perf_measure: eval/ccl_perf.py protocol on LOOSE_CASES (CCL_PERF_CASES=4 focus, 0 biggest)."""

from eval.golden_tests._ccl import perf_measure  # noqa: I001 — sets the profiler env before any mesh opens
import pytest
import ttnn

from eval import ccl_perf
from eval.golden_tests.line_all_gather.feature_spec import LOOSE_CASES
from eval.golden_tests.line_all_gather.helpers import prepare_line_all_gather
from eval.golden_tests.line_all_gather.test_golden import _loose_cases, _parametrize_cases
from eval.golden_tests.line_all_gather.topology import fabric_config_for, fabric_config_of, mesh_shape_of
import os
from mc_line_all_gather import line_all_gather as mc_line_all_gather
from ru_line_all_gather import line_all_gather as ru_line_all_gather

_PERF_OP = ru_line_all_gather if os.environ.get("LAG_VARIANT") == "relay_uniform" else mc_line_all_gather

test_perf_measure = perf_measure.build(
    "line_all_gather_" + os.environ.get("LAG_VARIANT", "mcast"),
    op=_PERF_OP,
    prepare=prepare_line_all_gather,
    loose_cases=_loose_cases,
    parametrize_cases=_parametrize_cases,
    fabric_config_for=fabric_config_for,
    loose_count=len(LOOSE_CASES),
)[1]


@pytest.fixture(name="perf_mesh")
def perf_mesh(request, _fabric_mesh_cache):
    return _fabric_mesh_cache.get(
        fabric_config_of(request), mesh_shape_of(request), trace_region_size=ccl_perf.TRACE_REGION_SIZE
    )


CASES = [
    ("focus_d2_l2", (1, 1, 1408, 1536), ttnn.bfloat8_b, 2, 2),
    ("d3_l2", (1, 1, 448, 1408), ttnn.bfloat8_b, 3, 2),
    ("d2_l1", (1, 1, 1408, 1536), ttnn.bfloat8_b, 2, 1),
    ("d3_l1_bf16", (1, 1, 256, 512), ttnn.bfloat16, 3, 1),
    ("d2_l2_bf16_small", (1, 1, 64, 96), ttnn.bfloat16, 2, 2),
]


@pytest.mark.parametrize("name,shape,dtype,dim,links", CASES, ids=[c[0] for c in CASES])
def test_correct(name, shape, dtype, dim, links, _fabric_mesh_cache):
    mesh = _fabric_mesh_cache.get(ttnn.FabricConfig.FABRIC_2D, (1, 4))
    call, check = prepare_line_all_gather(
        (shape,),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
        dim=dim,
        cluster_axis=1,
        topology=ttnn.Topology.Linear,
        num_links=links,
        mesh_device=mesh,
        op=mc_line_all_gather,
    )
    for _ in range(3):
        check(call())


@pytest.mark.parametrize("name,shape,dtype,dim,links", CASES[1:3], ids=[c[0] for c in CASES[1:3]])
def test_correct_1d(name, shape, dtype, dim, links, _fabric_mesh_cache):
    mesh = _fabric_mesh_cache.get(ttnn.FabricConfig.FABRIC_1D, (1, 4))
    call, check = prepare_line_all_gather(
        (shape,),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
        dim=dim,
        cluster_axis=1,
        topology=ttnn.Topology.Linear,
        num_links=links,
        mesh_device=mesh,
        op=mc_line_all_gather,
    )
    for _ in range(3):
        check(call())

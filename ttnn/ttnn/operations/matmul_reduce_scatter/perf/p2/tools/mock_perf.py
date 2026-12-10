"""Perf 2: eval/ccl_perf on one test_ring_mock cell of the REAL op (golden check first).
MOCK_ID = '&'-joined substrings of the ring-mock case id; MOCK_OUT = result dir."""
import os
from pathlib import Path

from eval.golden_tests._ccl import perf_measure  # noqa: F401 — sets the profiler env before any mesh opens
from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from eval.golden_tests.matmul_reduce_scatter.test_ring_mock import _cases as _ring_mock_cases
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter
from eval import ccl_perf
import pytest

_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache


def _cases():
    want = os.environ.get("MOCK_ID", "TORUS_XY&640x2048&num_links=2&topology=Ring")
    return [c for c in _ring_mock_cases() if all(w in c.id for w in want.split("&"))]


@pytest.mark.parametrize("mesh_shape,fabric_config,inputs,axes", _cases())
def test_mock_perf(mesh_shape, fabric_config, inputs, axes, _fabric_mesh_cache):
    mesh = _fabric_mesh_cache.get(fabric_config, mesh_shape, trace_region_size=ccl_perf.TRACE_REGION_SIZE)
    call, check = prepare_matmul_reduce_scatter(inputs, mesh_device=mesh, op=matmul_reduce_scatter, **axes)
    check(call())
    out = Path(os.environ.get("MOCK_OUT", "ttnn/ttnn/operations/matmul_reduce_scatter/perf/p2/mock")) / (
        f"mock_{mesh_shape[0]}x{mesh_shape[1]}.json"
    )
    ccl_perf.run(mesh, call, experiments=5, out_path=out, label="mock", meta={}, dispatch=False)

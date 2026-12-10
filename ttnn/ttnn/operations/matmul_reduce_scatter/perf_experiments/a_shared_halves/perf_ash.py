"""eval/ccl_perf protocol on the a_shared_halves COPY of matmul_reduce_scatter (mrs/).
Variant by env MRS_A_SHARED = off (the op today) | <s> (one A sender per full column, Staggered index s).
Mirror of eval/golden_tests/matmul_reduce_scatter/perf_measure.py with op= the copy. Run with --import-mode=prepend."""
import json
import os
from pathlib import Path

from eval.golden_tests._ccl import perf_measure  # noqa: I001 — sets the profiler env before any mesh opens
from eval.golden_tests.matmul_reduce_scatter.feature_spec import LOOSE_CASES
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from eval.golden_tests.matmul_reduce_scatter.test_golden import _loose_cases, _parametrize_cases
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for
from eval.golden_tests._ccl import mesh_fixtures
from ttnn.operations.matmul_reduce_scatter.perf_experiments.a_shared_halves.mrs import matmul_reduce_scatter

import pytest
from eval import ccl_perf

_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache

perf_mesh, test_perf_measure = perf_measure.build(
    "matmul_reduce_scatter",
    op=matmul_reduce_scatter,
    prepare=prepare_matmul_reduce_scatter,
    loose_cases=_loose_cases,
    parametrize_cases=_parametrize_cases,
    fabric_config_for=fabric_config_for,
    loose_count=len(LOOSE_CASES),
)


def _once_params():
    params = ccl_perf.golden_params({"test_op": _parametrize_cases(), "test_op_loose": _loose_cases()})
    wanted = json.loads(Path(os.environ["CCL_PERF_NODEIDS"]).read_text())
    return [pytest.param(*v, id=f"golden{i:05d}") for i, (_, v) in enumerate(ccl_perf.select_nodeids(params, wanted))]


# bit-exactness: candidate (MRS_A_SHARED as set, default 5) vs the same copy with MRS_A_SHARED=off, every device,
# candidate run twice; golden check on the candidate
@pytest.mark.parametrize("inputs,axes,extras", _once_params() if os.environ.get("CCL_PERF_NODEIDS") else [])
def test_bitexact_vs_base(inputs, axes, extras, perf_mesh):
    import torch
    import ttnn

    cand = os.environ.get("MRS_A_SHARED", "5")
    os.environ["MRS_A_SHARED"] = cand
    call, check = prepare_matmul_reduce_scatter(
        inputs, mesh_device=perf_mesh, extras=extras, op=matmul_reduce_scatter, **axes
    )
    to = lambda t: [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]
    out_c1 = call()
    check(out_c1)
    c1 = to(out_c1)
    c2 = to(call())
    os.environ["MRS_A_SHARED"] = "off"
    b = to(call())
    os.environ["MRS_A_SHARED"] = cand
    for i, (x1, x2, y) in enumerate(zip(c1, c2, b)):
        assert torch.equal(x1, x2), f"device {i}: candidate repeats differ"
        assert torch.equal(x1, y), f"device {i}: candidate != base ({(x1.float() - y.float()).abs().max()})"
    print(f"BITEXACT ok on {len(b)} devices (MRS_A_SHARED={cand})")


# test_ring_mock.py cells on the copy (correctness; MRS_A_SHARED as set)
from eval.golden_tests.matmul_reduce_scatter.test_ring_mock import _cases as _ring_mock_cases  # noqa: E402

mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)


@pytest.mark.parametrize("mesh_shape,fabric_config,inputs,axes", _ring_mock_cases())
def test_ring_mock_copy(mesh_shape, fabric_config, inputs, axes, mesh_device):
    assert tuple(mesh_device.shape) == tuple(mesh_shape)
    call, check = prepare_matmul_reduce_scatter(inputs, mesh_device=mesh_device, op=matmul_reduce_scatter, **axes)
    check(call())


# one profiled call for the zone breakdown (TT_MRS_ZONES=1 scripts/run_safe_pytest.sh --profile --no-py-zones
# perf_ash.py::test_once); golden check skipped under TT_MRS_ABLATE (ablated results are wrong by design)
@pytest.mark.parametrize("inputs,axes,extras", _once_params() if os.environ.get("CCL_PERF_NODEIDS") else [])
def test_once(inputs, axes, extras, perf_mesh):
    import ttnn

    call, check = prepare_matmul_reduce_scatter(
        inputs, mesh_device=perf_mesh, extras=extras, op=matmul_reduce_scatter, **axes
    )
    out = call()
    if not os.environ.get("TT_MRS_ABLATE"):
        check(out)
    ttnn.ReadDeviceProfiler(perf_mesh)  # drop the first (compile / check) call's markers
    out = call()
    ttnn.synchronize_device(perf_mesh)
    ttnn.ReadDeviceProfiler(perf_mesh)


def _mock_perf_cases():
    want = os.environ.get("ASH_MOCK_ID", "TORUS_XY&640x2048&num_links=2&topology=Ring")  # '&'-joined substrings
    return [c for c in _ring_mock_cases() if all(w in c.id for w in want.split("&"))]


@pytest.mark.parametrize("mesh_shape,fabric_config,inputs,axes", _mock_perf_cases())
def test_mock_perf(mesh_shape, fabric_config, inputs, axes, _fabric_mesh_cache):
    """eval/ccl_perf on one ring-mock cell (golden check first). Out: results/mock/<MRS_A_SHARED>/mock_<mesh>.json"""
    mesh = _fabric_mesh_cache.get(fabric_config, mesh_shape, trace_region_size=ccl_perf.TRACE_REGION_SIZE)
    call, check = prepare_matmul_reduce_scatter(inputs, mesh_device=mesh, op=matmul_reduce_scatter, **axes)
    check(call())
    v = os.environ.get("MRS_A_SHARED", "off")
    out = Path(__file__).parent / "results" / "mock" / v / f"mock_{mesh_shape[0]}x{mesh_shape[1]}.json"
    ccl_perf.run(mesh, call, experiments=5, out_path=out, label=f"mock_{v}", meta={}, dispatch=False)

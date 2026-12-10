"""eval/ccl_perf protocol on a COPY of matmul_reduce_scatter (MRS_VARIANT=opcopy | opcopy_base).
Mirror of eval/golden_tests/matmul_reduce_scatter/perf_measure.py with op= the copy."""
import importlib
import os

from eval.golden_tests._ccl import perf_measure  # noqa: I001 — sets the profiler env before any mesh opens
from eval.golden_tests.matmul_reduce_scatter.feature_spec import LOOSE_CASES
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from eval.golden_tests.matmul_reduce_scatter.test_golden import _loose_cases, _parametrize_cases
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for
from eval.golden_tests._ccl import mesh_fixtures

# fixtures of eval/golden_tests/matmul_reduce_scatter/conftest.py, here (a conftest.py under ttnn/ttnn double-imports
# ttnn under pytest's importlib mode): run with --import-mode=prepend
_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache

_V = os.environ.get("MRS_VARIANT", "opcopy")
_mod = importlib.import_module(f"ttnn.operations.matmul_reduce_scatter.perf_experiments.overlap_first_send.{_V}")

perf_mesh, test_perf_measure = perf_measure.build(
    "matmul_reduce_scatter",
    op=_mod.matmul_reduce_scatter,
    prepare=prepare_matmul_reduce_scatter,
    loose_cases=_loose_cases,
    parametrize_cases=_parametrize_cases,
    fabric_config_for=fabric_config_for,
    loose_count=len(LOOSE_CASES),
)


# ---- single-call entry for the zone profile (scripts/run_safe_pytest.sh --profile --no-py-zones perf_entry.py::test_once)
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from eval import ccl_perf  # noqa: E402


def _once_params():
    params = ccl_perf.golden_params({"test_op": _parametrize_cases(), "test_op_loose": _loose_cases()})
    wanted = json.loads(Path(os.environ["CCL_PERF_NODEIDS"]).read_text())
    return [pytest.param(*v, id=f"golden{i:05d}") for i, (_, v) in enumerate(ccl_perf.select_nodeids(params, wanted))]


@pytest.mark.parametrize("inputs,axes,extras", _once_params() if os.environ.get("CCL_PERF_NODEIDS") else [])
def test_once(inputs, axes, extras, perf_mesh):
    call, check = prepare_matmul_reduce_scatter(
        inputs, mesh_device=perf_mesh, extras=extras, op=_mod.matmul_reduce_scatter, **axes
    )
    check(call())  # golden check (and program compile)
    import ttnn

    for _ in range(int(os.environ.get("MRS_ONCE_CALLS", "1"))):
        out = call()
    ttnn.synchronize_device(perf_mesh)
    check(out)


# ---- test_ring_mock.py cells on the copy (correctness only)
from eval.golden_tests.matmul_reduce_scatter.test_ring_mock import _cases as _ring_mock_cases  # noqa: E402

mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)


@pytest.mark.parametrize("mesh_shape,fabric_config,inputs,axes", _ring_mock_cases())
def test_ring_mock_copy(mesh_shape, fabric_config, inputs, axes, mesh_device):
    assert tuple(mesh_device.shape) == tuple(mesh_shape)
    call, check = prepare_matmul_reduce_scatter(inputs, mesh_device=mesh_device, op=_mod.matmul_reduce_scatter, **axes)
    check(call())


# ---- bit-exactness of the candidate copy against the unmodified copy (same inputs, every device, two repeats)
@pytest.mark.parametrize("inputs,axes,extras", _once_params() if os.environ.get("CCL_PERF_NODEIDS") else [])
def test_bitexact_vs_base(inputs, axes, extras, perf_mesh):
    import torch
    import ttnn

    base = importlib.import_module(
        "ttnn.operations.matmul_reduce_scatter.perf_experiments.overlap_first_send.opcopy_base"
    )
    call_c, check = prepare_matmul_reduce_scatter(
        inputs, mesh_device=perf_mesh, extras=extras, op=_mod.matmul_reduce_scatter, **axes
    )
    out_c1 = call_c()
    check(out_c1)
    out_c2 = call_c()
    # same tensors through the base copy: rebuild the call with op=base (prepare is seeded: identical inputs)
    call_b, _ = prepare_matmul_reduce_scatter(
        inputs, mesh_device=perf_mesh, extras=extras, op=base.matmul_reduce_scatter, **axes
    )
    out_b = call_b()
    to = lambda t: [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]
    c1, c2, b = to(out_c1), to(out_c2), to(out_b)
    for i, (x1, x2, y) in enumerate(zip(c1, c2, b)):
        assert torch.equal(x1, x2), f"device {i}: candidate repeats differ"
        assert torch.equal(x1, y), f"device {i}: candidate != base ({(x1.float() - y.float()).abs().max()})"
    print(f"BITEXACT ok on {len(b)} devices")

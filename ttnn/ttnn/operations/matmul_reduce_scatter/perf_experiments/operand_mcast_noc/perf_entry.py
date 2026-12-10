"""eval/ccl_perf protocol on the operand_mcast_noc COPY of matmul_reduce_scatter (mrs_copy/).
Mirror of eval/golden_tests/matmul_reduce_scatter/perf_measure.py with op= the copy.
Variant: MRS_MCAST_NOC = base | dyn0 | both1 | a1 | w1 (mrs_copy/matmul_reduce_scatter_program_descriptor.py
_mcast_nocs). Ablations: TT_MRS_ABLATE (with CCL_PERF_QUICK=1). Case list: CCL_PERF_NODEIDS=<json>."""
from eval.golden_tests._ccl import perf_measure  # noqa: I001 — sets the profiler env before any mesh opens
from eval.golden_tests.matmul_reduce_scatter.feature_spec import LOOSE_CASES
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from eval.golden_tests.matmul_reduce_scatter.test_golden import _loose_cases, _parametrize_cases
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for
from ttnn.operations.matmul_reduce_scatter.perf_experiments.operand_mcast_noc.mrs_copy import matmul_reduce_scatter
from eval.golden_tests._ccl import mesh_fixtures

# The mesh fixtures of eval/golden_tests/matmul_reduce_scatter/conftest.py, defined here (no conftest.py in this dir:
# under the repo's --import-mode=importlib a conftest below ttnn/ttnn imports ttnn twice). Run with
# --import-mode=prepend (run.sh).
_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)

perf_mesh, test_perf_measure = perf_measure.build(
    "matmul_reduce_scatter",
    op=matmul_reduce_scatter,
    prepare=prepare_matmul_reduce_scatter,
    loose_cases=_loose_cases,
    parametrize_cases=_parametrize_cases,
    fabric_config_for=fabric_config_for,
    loose_count=len(LOOSE_CASES),
)


# ---- correctness-only entry: perf_entry.py::test_once (golden check of MRS_ONCE_CALLS calls; run.sh ... once)
import json  # noqa: E402
import os  # noqa: E402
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
        inputs, mesh_device=perf_mesh, extras=extras, op=matmul_reduce_scatter, **axes
    )
    import ttnn

    out = None
    for _ in range(int(os.environ.get("MRS_ONCE_CALLS", "3"))):
        out = call()
        check(out)
    ttnn.synchronize_device(perf_mesh)

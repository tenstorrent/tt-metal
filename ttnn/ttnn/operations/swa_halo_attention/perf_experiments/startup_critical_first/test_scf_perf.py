# Perf harness for the startup_critical_first bake-off (run with run_safe_pytest.sh --profile --no-py-zones):
# the golden perf chunk on the swa_scf copy, variant from env SCF_VARIANT. Same protocol as the op's perf harness:
# 1 compile call + N_CALLS measured calls; correctness-checked on the last call.
import sys
from pathlib import Path

import pytest
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
from scf_loader import load  # noqa: E402

from eval.golden_tests.swa_halo_attention.feature_spec import GOLDEN_CHUNK  # noqa: E402
from eval.golden_tests.swa_halo_attention.helpers import TOLERANCES, Case, Tolerance, call, run_case  # noqa: E402

N_CALLS = 5
op = load().swa_halo_attention

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


def test_scf_perf(mesh_device):
    case = Case(mesh_device, seed=0, **GOLDEN_CHUNK)
    for _ in range(N_CALLS):
        out = call(op, case)
        ttnn.deallocate(out)
    # the last measured call is gated: PCC 0.99999 + ring rows (same inputs: the golden chunk reads no ring it wrote)
    out = run_case(op, case, tolerance=Tolerance(pcc=TOLERANCES[(ttnn.bfloat8_b, True)]))
    ttnn.deallocate(out)
    ttnn.synchronize_device(mesh_device)

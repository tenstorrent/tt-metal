# Perf harness for setup_burst_shrink (run with run_safe_pytest.sh --profile --no-py-zones): the coordinator's chunk
# sweep (focus chunk first) on the package chosen by SBS_PKG / SBS_VARIANT. Per chunk: 1 warm-up + CALLS measured calls.
import sys
from pathlib import Path

import pytest
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
from sbs_loader import load  # noqa: E402

from eval.golden_tests.swa_halo_attention.helpers import Case, call  # noqa: E402

CHUNKS = [(1, 5120, 10240), (1, 0, 5120), (0, 1280, 6400), (1, 5120, 9120)]
CALLS = 4
op = load().swa_halo_attention

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


def test_sbs_perf(mesh_device):
    for slot, start, end in CHUNKS:
        case = Case(mesh_device, seed=0, slot=slot, start=start, end=end)
        for _ in range(CALLS + 1):
            out = call(op, case)
            ttnn.deallocate(out)
        ttnn.synchronize_device(mesh_device)

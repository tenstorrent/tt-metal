# Correctness of the setup_burst_shrink variants (env SBS_PKG / SBS_VARIANT): the golden chunk (focus case, PCC 0.99999 +
# ring checks) and the regression chunk sequence (first chunk, ring follow-on, partial last chunk, SP-wrapped start,
# two slots), on the chosen copy.
import sys
from pathlib import Path

import pytest
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
from sbs_loader import load  # noqa: E402

from eval.golden_tests.swa_halo_attention.feature_spec import GOLDEN_CHUNK  # noqa: E402
from eval.golden_tests.swa_halo_attention.helpers import (  # noqa: E402
    TOLERANCES,
    Case,
    Tolerance,
    call,
    read_back,
    run_case,
)

op = load().swa_halo_attention
PCC = Tolerance(pcc=TOLERANCES[(ttnn.bfloat8_b, True)])
SEQUENCE = [(1, 0, 5120), (1, 5120, 9120), (0, 0, 1280), (0, 1280, 6400), (0, 6400, 11520)]

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


def test_golden_chunk(mesh_device):
    case = Case(mesh_device, seed=0, **GOLDEN_CHUNK)
    out = run_case(op, case, tolerance=PCC)
    ttnn.deallocate(out)


def test_chunk_sequence(mesh_device):
    case = Case(mesh_device, seed=11, **dict(zip(("slot", "start", "end"), SEQUENCE[0])))
    for i, (slot, start, end) in enumerate(SEQUENCE):
        if i:
            case.stage(slot=slot, start=start, end=end)
        out = run_case(op, case, tolerance=PCC)
        ttnn.deallocate(out)


def test_back_to_back_bit_identical(mesh_device):
    import torch

    case = Case(mesh_device, seed=21, slot=0, start=0, end=5120)
    out = run_case(op, case, tolerance=PCC)
    first = read_back(out)
    ttnn.deallocate(out)
    for _ in range(4):
        out = call(op, case)
        got = read_back(out)
        ttnn.deallocate(out)
        for a, b in zip(got, first):
            assert torch.equal(a, b)

# r5_dram_overlap: the p2 A/B bench (tests/.../probes/test_probe_p2_ab.py) on a NON-production RM -> TILE shape,
# to probe a regime no golden INPUTS entry covers. Same variants (G6_VARIANTS), same gate (the suite's
# helpers.run_g6_to_layout check on a cartesian cell built exactly like an INPUTS entry), stock last.
#   R5O_SHAPE   e.g. 1,32,128,256      R5O_BUFFER  DRAM | L1 (input; the output follows the input)
import importlib.util
import os
import random
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[6]
_spec = importlib.util.spec_from_file_location(
    "g6_p2_ab", ROOT / "tests/ttnn/unit_tests/operations/g6_to_layout/probes/test_probe_p2_ab.py"
)
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)
bench = ab.bench
ttnn = bench.ttnn
torch = bench.torch

SHAPE = tuple(int(v) for v in os.environ.get("R5O_SHAPE", "1,32,128,256").split(","))
BUFFER = os.environ.get("R5O_BUFFER", "DRAM")


def _cases():
    S = bench.SPEC
    scenario = S._case(0, "probe", SHAPE, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, getattr(S, BUFFER), ttnn.TILE_LAYOUT)
    (row,) = bench.HARNESS.parametrize_cases(
        S.TARGET,
        [(scenario,)],
        bench.OP_PACKAGE.INPUT_TAGGERS,
        bench.OP_PACKAGE.SUPPORTED,
        bench.OP_PACKAGE.EXCLUSIONS,
        getattr(S, "INVALID", []),
        shape_id=lambda _inputs: "bench",
    )
    inputs, axes = row.values
    case_id = "s" + "x".join(map(str, SHAPE)) + BUFFER
    return [pytest.param(case_id, 0, inputs, axes, None, [], id=case_id)]


pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(bench.TIMEOUT_S)]


@pytest.mark.parametrize("case_id,loose_index,inputs,axes,extras,notes", _cases())
def test_ab_shape(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch):
    ab.test_ab(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch)

"""big_units probe: golden runner with the perf_experiments/big_units descriptor copy swapped in
(BU_HEAD=1 keeps the op's own descriptor)."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

import ttnn  # noqa: F401
import ttnn.operations.gen_conv2d.gen_conv2d  # noqa: F401
from eval.golden_tests.gen_conv2d.feature_spec import LOOSE_CASES
import eval.golden_tests.gen_conv2d.helpers as _h
from eval.golden_tests.gen_conv2d.helpers import run_gen_conv2d

_orig_check = _h.check_output


def _check(*a, **k):
    m = _orig_check(*a, **k)
    print(f"BU_METRICS {m}")
    return m


_h.check_output = _check

_NAME = "ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor"
if not os.environ.get("BU_HEAD"):
    _root = Path(__file__).resolve().parents[7]
    _path = _root / "ttnn/ttnn/operations/gen_conv2d/perf_experiments/big_units/gen_conv2d_program_descriptor.py"
    _spec = importlib.util.spec_from_file_location(_NAME, _path)
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_NAME] = _mod
    _spec.loader.exec_module(_mod)

_AXES = (
    "dtype",
    "weight_dtype",
    "output_dtype",
    "layout",
    "output_layout",
    "memory_layout",
    "fp32_dest_acc_en",
    "bias_mode",
    "padding_mode",
    "activation",
)
_BY_ID = {c["extras"]["case_id"]: c for c in LOOSE_CASES}


@pytest.mark.parametrize("case_id", sorted(_BY_ID), ids=sorted(_BY_ID))
def test_bu(device, case_id):
    case = _BY_ID[case_id]
    run_gen_conv2d(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})

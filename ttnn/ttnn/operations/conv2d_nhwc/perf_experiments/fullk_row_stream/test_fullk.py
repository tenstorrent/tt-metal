"""fullk_row_stream bake-off: runs a private copy of conv2d_nhwc through the golden runner.

VARIANT env: base (HEAD op copy) | op (candidate copy). CASES: case ids. Prints PCC / rel-RMS.
"""
import importlib
import os

import pytest

import eval.golden_tests.conv2d_nhwc.helpers as H
from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES
from eval.metrics import compute_metrics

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
_PKG = "ttnn.operations.conv2d_nhwc.perf_experiments.fullk_row_stream."


def _patch(variant):
    mod = importlib.import_module(_PKG + variant)
    H.conv2d_nhwc = mod.conv2d_nhwc
    H.prepare_conv2d_weights = mod.prepare_conv2d_weights
    H.prepare_conv2d_bias = mod.prepare_conv2d_bias
    orig = H.check_output if not hasattr(H.check_output, "_orig") else H.check_output._orig

    def check(out, expected, **kw):
        m = compute_metrics(out, expected)
        print(f"\nFULLK_METRICS variant={variant} {m}")
        return orig(out, expected, **kw)

    check._orig = orig
    H.check_output = check


@pytest.mark.parametrize("variant", os.environ.get("VARIANTS", "op").split(","))
@pytest.mark.parametrize("case_id", os.environ.get("CASES", "conv2d-009").split(","))
def test_fullk(device, case_id, variant):
    _patch(variant)
    case = _BY_ID[case_id]
    H.run_conv2d_nhwc(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})

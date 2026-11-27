"""kcol_dedup bake-off: a private copy of conv2d_nhwc (./op) run through the golden runner.

REAL=1 -> baseline = HEAD op (ttnn.operations.conv2d_nhwc); default = this port (./op).
KCOL=0/1/... selects the port's variant (read by ./op's descriptor). CASES: comma-separated LOOSE_CASES ids.
Prints PCC / rel-RMS per case; golden accuracy is asserted by the runner.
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
_CASE = [None]


def _patch():
    pkg = (
        "ttnn.operations.conv2d_nhwc"
        if os.environ.get("REAL") == "1"
        else "ttnn.operations.conv2d_nhwc.perf_experiments.kcol_dedup.op"
    )
    mod = importlib.import_module(pkg)
    H.conv2d_nhwc = mod.conv2d_nhwc
    H.prepare_conv2d_weights = mod.prepare_conv2d_weights
    H.prepare_conv2d_bias = mod.prepare_conv2d_bias
    orig = getattr(H.check_output, "_orig", H.check_output)

    def check(out, expected, **kw):
        if os.environ.get("DUMP"):
            import torch, ttnn

            os.makedirs(os.environ["DUMP"], exist_ok=True)
            torch.save(
                ttnn.to_torch(out),
                os.path.join(
                    os.environ["DUMP"],
                    f"{_CASE[0]}_kcol{os.environ.get('KCOL', '1')}_real{os.environ.get('REAL', '0')}.pt",
                ),
            )
        print(
            f"\nKCOL_METRICS case={_CASE[0]} kcol={os.environ.get('KCOL', '1')} real={os.environ.get('REAL', '0')} {compute_metrics(out, expected)}"
        )
        return orig(out, expected, **kw)

    check._orig = orig
    H.check_output = check


@pytest.mark.parametrize("case_id", os.environ.get("CASES", "conv2d-008").split(","))
def test_kcol(device, case_id):
    _patch()
    _CASE[0] = case_id
    import torch

    torch.manual_seed(1234)
    case = _BY_ID[case_id]
    H.run_conv2d_nhwc(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})

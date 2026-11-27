"""rowstream_fullk bake-off: runs a private copy of conv2d_nhwc through the golden runner.

VARIANT env: base (HEAD op copy) | op (candidate copy). CASES: case ids. Prints PCC / rel-RMS.
"""
import importlib
import os

import hashlib

import pytest

import ttnn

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
_PKG = "ttnn.operations.conv2d_nhwc.perf_experiments.rowstream_fullk."


# variant "base" = HEAD copy; "op" = candidate (TT_RS_MODE unset); "opN" = candidate with TT_RS_MODE=N


def _patch(variant):
    if variant.startswith("op") and len(variant) > 2:
        os.environ["TT_RS_MODE"] = variant[2:]
    else:
        os.environ.pop("TT_RS_MODE", None)
    mod = importlib.import_module(_PKG + ("base" if variant == "base" else "op"))
    H.conv2d_nhwc = mod.conv2d_nhwc
    H.prepare_conv2d_weights = mod.prepare_conv2d_weights
    H.prepare_conv2d_bias = mod.prepare_conv2d_bias
    orig = H.check_output if not hasattr(H.check_output, "_orig") else H.check_output._orig

    def check(out, expected, **kw):
        import torch

        m = compute_metrics(out, expected)
        t = out if isinstance(out, torch.Tensor) else ttnn.to_torch(out)
        h = hashlib.sha1(t.to(torch.float32).contiguous().numpy().tobytes()).hexdigest()[:12]
        print(f"\nRS_METRICS variant={variant} {m} out_sha1={h}")
        return orig(out, expected, **kw)

    check._orig = orig
    H.check_output = check


@pytest.mark.parametrize("variant", os.environ.get("VARIANTS", "op").split(","))
@pytest.mark.parametrize("case_id", os.environ.get("CASES", "conv2d-009").split(","))
def test_rs(device, case_id, variant):
    import torch

    _patch(variant)
    case = _BY_ID[case_id]
    torch.manual_seed(1234)  # identical inputs across variants: outputs compared bit-for-bit (out_sha1)
    H.run_conv2d_nhwc(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})

"""weight_pipeline bake-off: runs a private copy of conv2d_nhwc through the golden runner.

VARIANTS: comma list of  base | op[:KEY=VAL;KEY=VAL]  where KEYs are the op copy's env knobs without the
TT_WP_ prefix (BN, DEPTH, PREFETCH, ROTATE). CASES: case ids. Prints PCC / rel-RMS / output sha.
Golden tolerances are enforced by the runner's check_output (same as the golden suite).
"""
import hashlib
import importlib
import os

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
_PKG = "ttnn.operations.conv2d_nhwc.perf_experiments.weight_pipeline."
_KNOBS = ("BN", "DEPTH", "PREFETCH", "ROTATE", "RECT", "WL", "EA", "BK", "AUTO")


def _patch(variant):
    for k in _KNOBS:
        os.environ.pop("TT_WP_" + k, None)
    name, _, knobs = variant.partition(":")
    for kv in filter(None, knobs.split(";")):
        k, v = kv.split("=")
        os.environ["TT_WP_" + k] = v
    mod = importlib.import_module(_PKG + name)
    H.conv2d_nhwc = mod.conv2d_nhwc
    H.prepare_conv2d_weights = mod.prepare_conv2d_weights
    H.prepare_conv2d_bias = mod.prepare_conv2d_bias
    orig = H.check_output if not hasattr(H.check_output, "_orig") else H.check_output._orig

    def check(out, expected, **kw):
        import torch

        m = compute_metrics(out, expected)
        t = out if isinstance(out, torch.Tensor) else ttnn.to_torch(out)
        h = hashlib.sha1(t.to(torch.float32).contiguous().numpy().tobytes()).hexdigest()[:12]
        print(f"\nWP_METRICS variant={variant} {m} out_sha1={h}")
        return orig(out, expected, **kw)

    check._orig = orig
    H.check_output = check


@pytest.mark.parametrize("variant", os.environ.get("VARIANTS", "base").split(","))
@pytest.mark.parametrize("case_id", os.environ.get("CASES", "conv2d-017").split(","))
def test_wp(device, case_id, variant):
    import torch

    _patch(variant)
    case = _BY_ID[case_id]
    torch.manual_seed(1234)  # identical inputs across variants: outputs compared bit-for-bit (out_sha1)
    H.run_conv2d_nhwc(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""block2d bake-off. Each test runs ONE conv on device (so the profiler CSV has one row per test, in order).

variant:
  baseline  the real op (conv2d_nhwc, tile-direct 1D split + weight mcast), via the golden runner
  rr / rm / mr / mm   block2d with A {r=gather, m=row mcast} x W {r=per-core DRAM read, m=column mcast}
  mm_local  mm with a BLOCK-sharded output whose shard backs cb_out (not what the golden runner allocates)
Correctness: golden tolerance (helpers._tolerance_for) for every variant.
"""

import os

import pytest

torch = pytest.importorskip("torch")  # no global torch import under ttnn (pre-commit)
import ttnn

from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES
from eval.golden_tests.conv2d_nhwc.helpers import (
    _TORCH_DTYPE,
    _tolerance_for,
    check_output,
    create_ttnn_input_tensor,
    make_weight,
    pytorch_conv2d_nhwc,
    run_conv2d_nhwc,
)
from ttnn.operations.conv2d_nhwc import prepare_conv2d_weights
import eval.golden_tests.conv2d_nhwc.helpers as H
from eval.metrics import compute_metrics

_orig_check = check_output


def _check_and_log(out, expected, **kw):
    m = compute_metrics(out, expected)
    print(f"\nB2D_METRICS pcc={m.pcc:.6f} rms={getattr(m, 'rms', float('nan'))}")
    return _orig_check(out, expected, **kw)


H.check_output = _check_and_log

from .block2d_op import block2d_conv1x1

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
# (a_mcast, w_mcast, out_local, a_staged); "s" suffix = A staged per peer shard (one transfer per peer, raw-LLK in0 index)
VARIANTS = {
    "rr": (0, 0, 0, 0),
    "rm": (0, 1, 0, 0),
    "mr": (1, 0, 0, 0),
    "mm": (1, 1, 0, 0),
    "mm_local": (1, 1, 1, 0),
    "rrs": (0, 0, 0, 1),
    "rms": (0, 1, 0, 1),
    "mrs": (1, 0, 0, 1),
    "mms": (1, 1, 0, 1),
    "rms_local": (0, 1, 1, 1),
    "mms_local": (1, 1, 1, 1),
    # "2" = staged A gather split over both RISCs / NoCs by direction (a_split)
    "rrs2": (0, 0, 0, 1, 1),
    "rms2": (0, 1, 0, 1, 1),
    "rms2_local": (0, 1, 1, 1, 1),
}

CASES = os.environ.get("B2D_CASES", "conv2d-017,conv2d-014").split(",")
VARS = os.environ.get("B2D_VARIANTS", "baseline,rr,rm,mr,mm,mm_local").split(",")


def _run_block2d(case, device, a_mcast, w_mcast, out_local, a_staged, a_split=0):
    inputs = case["inputs"]
    input_shape, C_out, kernel_size, stride, padding, dilation, groups = inputs
    assert tuple(kernel_size) == (1, 1) and tuple(stride) == (1, 1) and groups == 1
    dtype, wdt, odt = case["dtype"], case["weight_dtype"], case["output_dtype"]
    torch.manual_seed(0)
    x = torch.randn(input_shape, dtype=torch.float32).to(_TORCH_DTYPE[dtype])
    w = make_weight(C_out, input_shape[3], kernel_size, groups=groups, dtype=_TORCH_DTYPE[wdt])
    expected = pytorch_conv2d_nhwc(
        x,
        w,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        padding_mode="zeros",
        activation=case["activation"],
        out_dtype=_TORCH_DTYPE[odt],
    )
    tin = create_ttnn_input_tensor(x, device, dtype=dtype, layout=case["layout"], memory_layout=case["memory_layout"])
    tw = prepare_conv2d_weights(
        w,
        input_shape=tuple(input_shape),
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        input_dtype=dtype,
        input_layout=case["layout"],
        input_memory_config=tin.memory_config(),
        weight_dtype=wdt,
        device=device,
    )
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = case["extras"]["math_fidelity"]
    cfg.fp32_dest_acc_en = case["fp32_dest_acc_en"]
    cfg.math_approx_mode = False
    out = block2d_conv1x1(
        tin,
        tw,
        C_out,
        out_dtype=odt,
        compute_cfg=cfg,
        fuse_relu=case["activation"] == "relu",
        a_mcast=a_mcast,
        w_mcast=w_mcast,
        out_local=out_local,
        a_staged=a_staged,
        a_split=a_split,
    )
    tol = _tolerance_for(dtype, wdt, odt, case["fp32_dest_acc_en"], cfg.math_fidelity)
    N, H, W, _ = input_shape
    _check_and_log(out, expected, shape=[N, H, W, C_out], dtype=odt, expected_layout=ttnn.TILE_LAYOUT, tolerance=tol)


@pytest.mark.parametrize("variant", VARS)
@pytest.mark.parametrize("case_id", CASES)
def test_block2d(device, case_id, variant):
    case = _BY_ID[case_id]
    if variant == "baseline":
        run_conv2d_nhwc(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})
    else:
        _run_block2d(case, device, *VARIANTS[variant])

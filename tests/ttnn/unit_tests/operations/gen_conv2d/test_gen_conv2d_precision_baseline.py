# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_conv2d precision baseline (verifier, Phase 0).

Measures PCC (comp_pcc), max abs error (comp_allclose), mean abs error, relative
RMS error (RMS error / reference std, as eval.metrics.check_output) and the p99
ULP distance on 4 shapes x 3 precision configs inside Phase 0 SUPPORTED. It also
reports the got/true ratio spread (median, p5, p95 over finite elements with
|ref| above a floor), which detects scale bugs: a tight cluster away from 1.0
means a uniform scale error rather than rounding noise.

Gates on the golden suite's own limits (helpers._tolerance_for), PCC and
relative RMS together. Run with `-s` to see the measured table.
"""

import re

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.gen_conv2d import gen_conv2d_impl as gen_conv2d, prepare_conv2d_bias, prepare_conv2d_weights
from eval.golden_tests.gen_conv2d.helpers import _tolerance_for, pytorch_gen_conv2d
from eval.metrics import check_output, compute_metrics_torch

_TORCH = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16}

# (id, input_shape, C_out, kernel, stride, padding (t,b,l,r), with_bias)
SHAPES = [
    ("small_3x3", (1, 8, 16, 32), 32, (3, 3), (1, 1), (1, 1, 1, 1), True),
    ("medium_3x3", (1, 32, 64, 64), 128, (3, 3), (1, 1), (1, 1, 1, 1), True),
    ("pointwise_1x1", (1, 64, 128, 256), 128, (1, 1), (1, 1), (0, 0, 0, 0), False),
    ("large_3x3", (1, 130, 256, 128), 256, (3, 3), (1, 1), (0, 0, 1, 1), False),
]

PRECISIONS = [
    ("bf16_fp32acc_hifi4", ttnn.bfloat16, True, ttnn.MathFidelity.HiFi4),
    ("bf16_bf16acc_hifi2", ttnn.bfloat16, False, ttnn.MathFidelity.HiFi2),
    ("fp32_fp32acc_hifi4", ttnn.float32, True, ttnn.MathFidelity.HiFi4),
]


def _ratio_spread(actual, expected):
    ref = expected.double().flatten()
    got = actual.double().flatten()
    floor = 0.1 * ref.abs().mean().item()
    mask = torch.isfinite(got) & torch.isfinite(ref) & (ref.abs() > floor)
    r = got[mask] / ref[mask]
    q = torch.quantile(r[: 1 << 20], torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))
    return q[1].item(), q[0].item(), q[2].item()


@pytest.mark.parametrize("precision", PRECISIONS, ids=[p[0] for p in PRECISIONS])
@pytest.mark.parametrize("shape", SHAPES, ids=[s[0] for s in SHAPES])
def test_gen_conv2d_precision_baseline(device, shape, precision):
    _, input_shape, C_out, kernel, stride, padding, with_bias = shape
    _, dtype, fp32_acc, fidelity = precision
    N, H, W, C_in = input_shape

    torch.manual_seed(0)
    x = torch.randn(input_shape).to(_TORCH[dtype])
    w = torch.randn(C_out, C_in, *kernel).to(_TORCH[dtype])
    b = torch.randn(C_out).to(_TORCH[dtype]) if with_bias else None
    expected = pytorch_gen_conv2d(x, w, bias=b, stride=stride, padding=padding, out_dtype=torch.float32)

    tx = ttnn.from_torch(
        x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    prep = dict(
        input_shape=input_shape,
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        input_dtype=dtype,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        input_memory_config=tx.memory_config(),
        weight_dtype=dtype,
        device=device,
    )
    tw = prepare_conv2d_weights(w, **prep)
    tb = prepare_conv2d_bias(b, **prep) if with_bias else None
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fidelity
    cfg.fp32_dest_acc_en = fp32_acc
    cfg.math_approx_mode = False
    out = gen_conv2d(
        tx, tw, kernel, out_channels=C_out, bias=tb, stride=stride, padding=padding, compute_kernel_config=cfg
    )
    actual = ttnn.to_torch(out).float()

    _, pcc = comp_pcc(expected, actual)
    _, allclose_msg = comp_allclose(expected, actual)
    max_abs = float(re.search(r"Max ATOL Delta: ([0-9.eE+-]+|nan|inf)", allclose_msg).group(1))
    mean_abs = (actual - expected).abs().mean().item()
    m = compute_metrics_torch(actual, expected, readback_dtype=_TORCH[dtype])
    med, p5, p95 = _ratio_spread(actual, expected)
    print(
        f"\nPRECISION {shape[0]:14s} {precision[0]:20s} pcc={pcc:.6f} max_abs={max_abs:.4f} "
        f"mean_abs={mean_abs:.5f} rel_rms={m.rms:.5f} ulp_p99={m.ulp_p99} "
        f"ratio_med={med:.4f} ratio_p5={p5:.4f} ratio_p95={p95:.4f}"
    )
    # Scale-bug detector: rounding noise is centred on 1.0. With a 16-bit DEST the K-sum itself
    # drifts upward by ~1-2% at K ~ 1k (measured identically on stock ttnn.matmul: median 1.017,
    # rel-RMS 0.026 at K = 1152), so that config gets the looser bound.
    max_dev = 0.01 if fp32_acc else 0.03
    assert abs(med - 1.0) < max_dev, f"got/true ratio median {med} != 1 (uniform scale bug?)"

    tol = _tolerance_for(dtype, dtype, dtype, fp32_acc, fidelity)
    check_output(
        out,
        expected.to(_TORCH[dtype]),
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.ROW_MAJOR_LAYOUT,
        tolerance=tol,
    )

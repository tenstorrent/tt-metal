# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for gen_conv2d (immutable spec — do not modify).

Covers the Phase 0 support rectangle from op_design.md: ROW_MAJOR in/out,
DRAM interleaved, float32 / bfloat16, zero padding, no activation, with and
without bias. It sweeps every geometry form the op must handle (pointwise,
windowed, strided, uneven padding, per-axis stride, dilation, patchify,
grouped, depthwise, channel-unaligned, wide-image streaming, large-C_in K
chunking) and pins both built regimes (R1 window-cache, R2 direct gather,
including the R2 overlap fallback via the TT_GEN_CONV2D_FORCE_REGIME
environment hook read by the regime selector on every call).

Every case calls all three entry points: prepare_conv2d_weights,
prepare_conv2d_bias and gen_conv2d. Accuracy is gated with the golden
suite's own limits (helpers._tolerance_for -> helpers.TOLERANCES /
eval.metrics.DEFAULT_TOLERANCES), PCC and relative RMS together.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_conv2d import (
    gen_conv2d_impl as gen_conv2d,
    default_compute_kernel_config,
    prepare_conv2d_bias,
    prepare_conv2d_weights,
)
from eval.golden_tests.gen_conv2d.helpers import (
    _tolerance_for,
    output_hw,
    pytorch_gen_conv2d,
)
from eval.metrics import check_output

_TORCH = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16}

# (id, input_shape (N,H,W,C_in), C_out, kernel, stride, padding (t,b,l,r), dilation, groups, with_bias)
GEOMETRIES = [
    ("single_tile_3x3", (1, 4, 8, 32), 32, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True),
    ("multi_tile_3x3", (1, 16, 32, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, False),
    ("non_square_unaligned", (1, 10, 24, 48), 40, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True),
    ("multi_batch", (2, 8, 16, 32), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True),
    ("pointwise", (1, 16, 16, 96), 64, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1, True),
    ("strided", (1, 17, 23, 32), 32, (3, 3), (2, 2), (1, 1, 1, 1), (1, 1), 1, False),
    ("uneven_padding", (1, 16, 16, 32), 32, (3, 3), (2, 2), (0, 1, 0, 1), (1, 1), 1, True),
    ("per_axis_stride", (1, 14, 14, 64), 32, (1, 1), (2, 1), (1, 1, 0, 0), (1, 1), 1, False),
    ("rect_depthwise", (1, 8, 32, 64), 64, (1, 5), (1, 1), (0, 0, 2, 2), (1, 1), 64, True),
    ("depthwise_mult2", (1, 8, 8, 32), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 32, False),
    ("grouped", (1, 8, 8, 72), 72, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 3, True),
    ("atrous", (1, 24, 24, 32), 32, (3, 3), (1, 1), (6, 6, 6, 6), (6, 6), 1, False),
    ("patchify", (1, 32, 48, 3), 32, (16, 16), (16, 16), (0, 0, 0, 0), (1, 1), 1, True),
    ("large_cin_k_chunked", (1, 6, 6, 1152), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True),
    ("wide_image_stream", (1, 10, 1024, 32), 32, (3, 3), (1, 1), (0, 0, 1, 1), (1, 1), 1, False),
    ("narrow_cin_7x7_s2", (1, 9, 13, 3), 8, (7, 7), (2, 2), (3, 3, 3, 3), (1, 1), 1, True),
]

# (id, dtype (= weight_dtype = output_dtype), fp32_dest_acc_en, math_fidelity)
PRECISIONS = [
    ("bf16_fp32acc_hifi4", ttnn.bfloat16, True, ttnn.MathFidelity.HiFi4),
    ("bf16_bf16acc_hifi2", ttnn.bfloat16, False, ttnn.MathFidelity.HiFi2),
    ("fp32_fp32acc_hifi4", ttnn.float32, True, ttnn.MathFidelity.HiFi4),
]


def _compute_config(fp32_dest_acc_en, math_fidelity):
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = math_fidelity
    cfg.fp32_dest_acc_en = fp32_dest_acc_en
    cfg.math_approx_mode = False
    return cfg


def _run_case(
    device, geometry, dtype, fp32_dest_acc_en, math_fidelity, *, weight_dtype=None, output_dtype=None, pass_config=True
):
    input_shape, C_out, kernel, stride, padding, dilation, groups, with_bias = geometry
    weight_dtype = weight_dtype or dtype
    out_dtype = output_dtype or dtype
    N, H, W, C_in = input_shape
    H_out, W_out = output_hw(input_shape, kernel, stride, padding, dilation)

    torch.manual_seed(42)
    torch_input = torch.randn(input_shape, dtype=torch.float32).to(_TORCH[dtype])
    torch_weight = torch.randn(C_out, C_in // groups, *kernel, dtype=torch.float32).to(_TORCH[weight_dtype])
    torch_bias = torch.randn(C_out, dtype=torch.float32).to(_TORCH[weight_dtype]) if with_bias else None

    expected = pytorch_gen_conv2d(
        torch_input,
        torch_weight,
        bias=torch_bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        padding_mode="zeros",
        activation="none",
        out_dtype=_TORCH[out_dtype],
    )

    ttnn_input = ttnn.from_torch(
        torch_input,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    prep = dict(
        input_shape=tuple(input_shape),
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        input_dtype=dtype,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        input_memory_config=ttnn_input.memory_config(),
        weight_dtype=weight_dtype,
        device=device,
    )
    ttnn_weight = prepare_conv2d_weights(torch_weight, **prep)
    ttnn_bias = prepare_conv2d_bias(torch_bias, **prep) if with_bias else None

    kwargs = dict(
        out_channels=C_out,
        bias=ttnn_bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
    )
    if pass_config:
        kwargs["compute_kernel_config"] = _compute_config(fp32_dest_acc_en, math_fidelity)
        kwargs["output_dtype"] = out_dtype
        kwargs["output_layout"] = ttnn.ROW_MAJOR_LAYOUT
    ttnn_output = gen_conv2d(ttnn_input, ttnn_weight, kernel, **kwargs)

    tol = _tolerance_for(dtype, weight_dtype, out_dtype, fp32_dest_acc_en, math_fidelity)
    check_output(
        ttnn_output,
        expected,
        shape=[N, H_out, W_out, C_out],
        dtype=out_dtype,
        expected_layout=ttnn.ROW_MAJOR_LAYOUT,
        tolerance=tol,
    )


@pytest.mark.parametrize("precision", PRECISIONS, ids=[p[0] for p in PRECISIONS])
@pytest.mark.parametrize("geometry", GEOMETRIES, ids=[g[0] for g in GEOMETRIES])
def test_gen_conv2d(device, geometry, precision):
    _, dtype, fp32_dest_acc_en, math_fidelity = precision
    _run_case(device, geometry[1:], dtype, fp32_dest_acc_en, math_fidelity)


# Regime pin: the R2 direct-gather fallback for OVERLAPPING windows (normally
# selected only when the R1 window does not fit L1) is forced here so it runs
# on every device. R1 / R2-non-overlap are pinned by the geometries above
# (3x3 s1 -> R1; pointwise / patchify / 1x1 strided -> R2).
@pytest.mark.parametrize(
    "geometry",
    [g for g in GEOMETRIES if g[0] in ("multi_tile_3x3", "atrous", "grouped", "non_square_unaligned")],
    ids=lambda g: g[0],
)
def test_gen_conv2d_forced_direct_regime(device, geometry, monkeypatch):
    monkeypatch.setenv("TT_GEN_CONV2D_FORCE_REGIME", "direct")
    _run_case(device, geometry[1:], ttnn.bfloat16, True, ttnn.MathFidelity.HiFi4)


def test_gen_conv2d_defaults(device):
    """compute_kernel_config / output_dtype / output_layout = None resolve to
    default_compute_kernel_config() and the input's dtype and layout."""
    cfg = default_compute_kernel_config()
    geometry = ((1, 8, 16, 32), 32, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True)
    _run_case(device, geometry, ttnn.bfloat16, cfg.fp32_dest_acc_en, cfg.math_fidelity, pass_config=False)


def test_gen_conv2d_float32_requires_fp32_dest(device, expect_error):
    """{dtype: float32, fp32_dest_acc_en: False} is a permanent op-side EXCLUSION.
    The refusal (ExcludedCell, a NotImplementedError) has free-form text, so any
    message is accepted."""
    geometry = ((1, 8, 8, 32), 32, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, False)
    with expect_error(NotImplementedError, ""):
        _run_case(device, geometry, ttnn.float32, False, ttnn.MathFidelity.HiFi4)

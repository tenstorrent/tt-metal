# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_conv2d: every value of every SUPPORTED axis in at least one case, the smallest and the
largest golden shapes, and the golden shapes that do the most work per call.

This run has no golden suite on disk (the run's tests.yaml lists none; eval/golden_tests/aten_conv2d is not in this
checkout), so the cut is built from what op_requirements.md says the golden suite carries: torch's OpInfo
nn.functional.conv2d samples (tiny, values uniform in [-9, 9], bfloat16 and float32), the float32 cells, a non-aligned
45x77 plane and the SDXL UNet / VAE convolutions at 1024x1024. The reference is the golden one
(torch.nn.functional.conv2d on the CPU) and so are the tolerances (eval/metrics.py DEFAULT_TOLERANCES, as the golden
helpers gate them since 2026-12-04), plus the structural checks (shape, dtype, TILE, DRAM interleaved, zeros in the
output's tile padding), on inputs with NaN in their tile padding.

SUPPORTED axis -> case(s):
    io_format nchw            every case (the entry's only form)
    dtype bfloat16 / float32  most / opinfo_defaults_f32, opinfo_s2_p2_f32, f32_s2_33x33
    layout TILE               every case
    bias_mode                 with_bias: opinfo_s2_p2 ...; no_bias: opinfo_defaults_f32, opinfo_wide_kernel
    kernel_mode               pointwise: unet_shortcut_1x1; windowed: the rest
    stride_mode               unit: unet_l0_3x3 ...; strided: opinfo_s2_p2, opinfo_groups2_dilated, f32_s2_33x33
    conv_padding              none: opinfo_defaults_f32, opinfo_depthwise_strided; padded: opinfo_s2_p2 ...
    dilation_mode             unit: most; dilated: opinfo_groups2_dilated
    groups_mode               dense: most; grouped: opinfo_groups2_dilated, opinfo_depthwise_strided
    channel_alignment         aligned: unet_l0_3x3 ...; unaligned: the OpInfo cases, unet_conv_in, unet_conv_out
    spatial_alignment         tile_aligned: unet_l0_3x3 ...; non_aligned: the OpInfo cases, nonaligned_45x77
Smallest: opinfo_defaults_f32. Largest (inputs, outputs and MACs): vae_128_1024 (1, 128, 1024, 1024) 3x3. Most work per
call besides it: unet_up0_cat2560_3x3, unet_l2_3x3, unet_l0_3x3 (the golden suite's PERF FOCUS cases).
"""

import pytest

import ttnn
from tests.ttnn.unit_tests.operations.aten_conv2d.pre_migration import conv2d_support as cs
from tests.ttnn.unit_tests.operations.aten_conv2d.pre_migration.test_acceptance import aten_conv2d_op  # noqa: F401

BF16, F32 = ttnn.bfloat16, ttnn.float32

CUT = [
    # x_shape, w_shape, bias, stride, padding, dilation, groups, dtype, values
    pytest.param((1, 4, 5, 5), (3, 4, 3, 3), False, 1, 0, 1, 1, F32, "opinfo", id="opinfo_defaults_f32"),
    pytest.param((1, 3, 4, 4), (3, 3, 3, 3), True, 2, 2, 1, 1, BF16, "opinfo", id="opinfo_s2_p2"),
    pytest.param((1, 3, 4, 4), (3, 3, 3, 3), True, 2, 2, 1, 1, F32, "opinfo", id="opinfo_s2_p2_f32"),
    pytest.param(
        (2, 4, 8, 8), (2, 2, 3, 3), True, (3, 2), (2, 1), (4, 4), 2, BF16, "opinfo", id="opinfo_groups2_dilated"
    ),
    pytest.param((1, 2, 4, 3), (4, 2, 3, 4), False, 2, 1, 1, 1, BF16, "opinfo", id="opinfo_wide_kernel"),
    pytest.param((2, 4, 6, 6), (4, 1, 3, 3), True, (3, 2), 0, 1, 4, BF16, "opinfo", id="opinfo_depthwise_strided"),
    pytest.param((1, 16, 33, 33), (32, 16, 3, 3), True, 2, 1, 1, 1, F32, "randn", id="f32_s2_33x33"),
    pytest.param((1, 64, 45, 77), (64, 64, 3, 3), True, 1, 1, 1, 1, BF16, "randn", id="nonaligned_45x77"),
    pytest.param((2, 4, 128, 128), (320, 4, 3, 3), True, 1, 1, 1, 1, BF16, "randn", id="unet_conv_in"),
    pytest.param((2, 320, 128, 128), (4, 320, 3, 3), True, 1, 1, 1, 1, BF16, "randn", id="unet_conv_out"),
    pytest.param((2, 320, 64, 64), (640, 320, 1, 1), True, 1, 0, 1, 1, BF16, "randn", id="unet_shortcut_1x1"),
    pytest.param((2, 320, 128, 128), (320, 320, 3, 3), True, 1, 1, 1, 1, BF16, "randn", id="unet_l0_3x3"),
    pytest.param((2, 1280, 32, 32), (1280, 1280, 3, 3), True, 1, 1, 1, 1, BF16, "randn", id="unet_l2_3x3"),
    pytest.param((2, 2560, 32, 32), (1280, 2560, 3, 3), True, 1, 1, 1, 1, BF16, "randn", id="unet_up0_cat2560_3x3"),
    pytest.param((1, 128, 1024, 1024), (128, 128, 3, 3), True, 1, 1, 1, 1, BF16, "randn", id="vae_128_1024"),
]


@pytest.mark.parametrize(
    ("x_shape", "w_shape", "bias", "stride", "padding", "dilation", "groups", "dtype", "kind"), CUT
)
def test_golden_cut(aten_conv2d_op, device, x_shape, w_shape, bias, stride, padding, dilation, groups, dtype, kind):
    c = cs.Call(
        device,
        x_shape,
        w_shape,
        dtype=dtype,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        kind=kind,
    )
    out = c.run(aten_conv2d_op)
    cs.assert_one_program(aten_conv2d_op)
    cs.check_output(out, c.expected, dtype, device=device)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of ``aten_conv2d``: every value of every SUPPORTED axis at least once, the smallest and the
largest golden shapes, and the shapes that do the most work per call.

This run names no golden suite (``eval/golden_tests/aten_conv2d`` is not in this checkout), so the cut takes its cells
from the golden labels of ``op_requirements.md``: torch-tt's OpInfo samples (values in [-9, 9]), the float32 cells, the
SDXL UNet (1024x1024, batch 2) and VAE decoder shapes, the small-plane cells and Panoptic-DeepLab's dilated convs. Each
is checked as the golden helper does: torch's conv2d on the CPU, the pipeline's default tolerances
(``eval/metrics.py``), the output contract (shape, dtype, TILE, DRAM interleaved, zeros in the tile padding), inputs
with NaN in their tile padding. Calls go through the acceptance suite's ``aten_conv2d_op`` route.
"""

import pytest
import ttnn

from tests.ttnn.unit_tests.operations.aten_conv2d.pre_migration.conv2d_cases import (
    check_conv,
    conv,
    device_inputs,
    make_data,
    reference,
)
from tests.ttnn.unit_tests.operations.aten_conv2d.pre_migration.test_acceptance import (  # noqa: F401 (fixture)
    aten_conv2d_op,
)

pytestmark = pytest.mark.use_module_device

BF16, F32 = ttnn.bfloat16, ttnn.float32

GOLDEN_CUT = [
    # torch-tt's OpInfo samples: the smallest golden shapes.
    pytest.param(conv((1, 3, 4, 4), 3, 3, s=2, p=2, dist="opinfo"), id="opinfo_s2_p2"),
    pytest.param(conv((2, 4, 8, 8), 2, 3, s=(3, 2), p=(2, 1), d=(4, 4), g=2, dist="opinfo"), id="opinfo_groups2"),
    pytest.param(conv((1, 4, 5, 5), 1, (2, 3), s=2, p=1, d=(2, 3), dist="opinfo"), id="opinfo_dilated"),
    pytest.param(conv((1, 2, 4, 3), 4, (3, 4), s=2, p=1, bias=False, dist="opinfo"), id="opinfo_wide_kernel"),
    pytest.param(conv((1, 3, 4, 4), 3, 3, s=2, p=2, dtype=F32, dist="opinfo"), id="opinfo_s2_p2_f32"),
    pytest.param(conv((1, 4, 5, 5), 3, 3, bias=False, dtype=F32, dist="opinfo"), id="opinfo_defaults_f32"),
    # float32 at K = 2880, and stride 2 on a non-aligned plane (16 -> 32 channels).
    pytest.param(conv((1, 320, 32, 32), 320, 3, p=1, dtype=F32), id="f32_k2880"),
    pytest.param(conv((1, 16, 33, 33), 32, 3, s=2, p=1, dtype=F32), id="f32_s2_33x33"),
    # SDXL UNet at 1024x1024, batch 2.
    pytest.param(conv((2, 320, 128, 128), 320, 3, p=1), id="unet_l0_3x3"),
    pytest.param(conv((2, 1280, 32, 32), 1280, 3, p=1), id="unet_l2_3x3"),
    pytest.param(conv((2, 2560, 32, 32), 1280, 3, p=1), id="unet_up0_cat2560_3x3"),
    pytest.param(conv((2, 2560, 32, 32), 1280, 1), id="unet_up0_shortcut_1x1"),
    pytest.param(conv((2, 320, 128, 128), 320, 3, s=2, p=1), id="unet_down0_s2"),
    pytest.param(conv((2, 4, 128, 128), 320, 3, p=1), id="unet_conv_in"),
    pytest.param(conv((2, 320, 128, 128), 4, 3, p=1), id="unet_conv_out"),
    pytest.param(conv((2, 1280, 28, 36), 1280, 3, p=1), id="unet_l2_896x1152"),
    # SDXL VAE decoder at 1024x1024: the largest input (134 M elements) and the most MACs per call (155 G).
    pytest.param(conv((1, 128, 1024, 1024), 128, 3, p=1), id="vae_128_1024"),
    pytest.param(conv((1, 128, 1024, 1024), 3, 3, p=1), id="vae_conv_out"),
    # Small planes (ResNet's downsampling into 14x14) and Panoptic-DeepLab's dilated convs.
    pytest.param(conv((1, 256, 28, 28), 512, 3, s=2, p=1), id="small_plane_s2_to_14x14"),
    pytest.param(conv((1, 2048, 32, 64), 256, 3, p=12, d=12), id="pdl_aspp_d12"),
    pytest.param(conv((1, 512, 32, 64), 512, 3, p=4, d=4), id="pdl_res5_d4"),
    # Depthwise (MobileNet's first block).
    pytest.param(conv((1, 32, 112, 112), 32, 3, p=1, g=32), id="depthwise_112"),
]

# The op's SUPPORTED at the untouched commit (aten_conv2d.py), the axes this cut must cover.
SUPPORTED_AXES = {
    "io_format": ["nchw"],
    "dtype": [BF16, F32],
    "layout": [ttnn.TILE_LAYOUT],
    "bias_mode": ["with_bias", "no_bias"],
    "kernel_mode": ["pointwise", "windowed"],
    "stride_mode": ["unit", "strided"],
    "conv_padding": ["none", "padded"],
    "dilation_mode": ["unit", "dilated"],
    "groups_mode": ["dense", "grouped"],
    "channel_alignment": ["aligned", "unaligned"],
    "spatial_alignment": ["tile_aligned", "non_aligned"],
}


def _axes(case):
    """A call's value of each SUPPORTED axis, by the op's documented tagging rules."""
    _, c, h, w = case.x
    _, o, ho, wo = case.out
    return {
        "io_format": "nchw",
        "dtype": case.dtype,
        "layout": ttnn.TILE_LAYOUT,
        "bias_mode": "with_bias" if case.bias else "no_bias",
        "kernel_mode": "pointwise" if case.k == (1, 1) else "windowed",
        "stride_mode": "unit" if case.stride == (1, 1) else "strided",
        "conv_padding": "none" if case.padding == (0, 0) else "padded",
        "dilation_mode": "unit" if case.dilation == (1, 1) else "dilated",
        "groups_mode": "dense" if case.groups == 1 else "grouped",
        "channel_alignment": "aligned" if c % 32 == 0 and o % 32 == 0 else "unaligned",
        "spatial_alignment": "tile_aligned" if all(v % 32 == 0 for v in (h, w, ho, wo)) else "non_aligned",
    }


def test_cut_covers_every_supported_axis_value():
    seen = [_axes(p.values[0]) for p in GOLDEN_CUT]
    missing = [(axis, v) for axis, values in SUPPORTED_AXES.items() for v in values if all(s[axis] != v for s in seen)]
    assert not missing, f"axis values no cut case covers: {missing}"


@pytest.mark.parametrize("case", GOLDEN_CUT)
def test_golden_cut(device, aten_conv2d_op, case):
    data = make_data(case, 1000)
    expected = reference(case, data)
    x, weight, bias = device_inputs(case, data, device)
    out = aten_conv2d_op(x, weight, bias, **case.kwargs())
    if aten_conv2d_op.mode == "source":
        assert aten_conv2d_op.last_dispatches == 1, f"one program per call, got {aten_conv2d_op.last_dispatches}"
    check_conv(out, expected, case.dtype)
    for t in (x, bias, out):  # the module's device is shared: give the large cells' DRAM back
        if t is not None:
            ttnn.deallocate(t)
    weight.deallocate()

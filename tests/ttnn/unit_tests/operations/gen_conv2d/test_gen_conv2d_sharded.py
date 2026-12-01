# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 1: channel-sliced shard placements (BLOCK_SHARDED, WIDTH_SHARDED).

The activation is placed with the golden suite's own shard builder
(eval.sharding.auto_shard_config via helpers.create_ttnn_input_tensor), so
shard heights are pixel counts that do not align to image rows (3x3 halos
cross grid-row boundaries) and shard widths are 8 (bf16) / 4 (fp32)
channel multiples, i.e. C_in slices that are not multiples of 32.
"""

import os

import pytest
import torch
import ttnn

from ttnn.operations.gen_conv2d import gen_conv2d_impl as gen_conv2d, prepare_conv2d_bias, prepare_conv2d_weights
from eval.golden_tests.gen_conv2d.helpers import (
    _tolerance_for,
    create_ttnn_input_tensor,
    output_hw,
    pytorch_gen_conv2d,
)
from eval.metrics import check_output

_TORCH = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16}
_ML = ttnn.TensorMemoryLayout

# (id, input_shape, C_out, kernel, stride, padding, dilation, groups, with_bias)
GEOMETRIES = [
    ("halo_3x3", (1, 16, 32, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True),
    ("pointwise", (1, 16, 16, 96), 64, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1, False),
    ("unaligned_slices", (2, 10, 12, 40), 24, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True),
    ("grouped", (1, 8, 8, 72), 72, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 3, True),
    ("depthwise", (1, 10, 10, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 64, False),
    ("strided_dilated", (1, 20, 20, 48), 56, (3, 3), (2, 2), (2, 2, 2, 2), (2, 2), 1, False),
    ("wide_cin", (1, 16, 16, 384), 96, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True),
]

PRECISIONS = [
    ("bf16_fp32acc", ttnn.bfloat16, True),
    ("fp32_fp32acc", ttnn.float32, True),
]

PLACEMENTS = [("block", _ML.BLOCK_SHARDED), ("width", _ML.WIDTH_SHARDED)]


def _run(device, geometry, dtype, fp32_dest_acc_en, memory_layout, output_dtype=None):
    input_shape, C_out, kernel, stride, padding, dilation, groups, with_bias = geometry
    out_dtype = output_dtype or dtype
    N, H, W, C_in = input_shape
    H_out, W_out = output_hw(input_shape, kernel, stride, padding, dilation)

    torch.manual_seed(7)
    torch_input = torch.randn(input_shape, dtype=torch.float32).to(_TORCH[dtype])
    torch_weight = torch.randn(C_out, C_in // groups, *kernel, dtype=torch.float32).to(_TORCH[dtype])
    torch_bias = torch.randn(C_out, dtype=torch.float32).to(_TORCH[dtype]) if with_bias else None
    expected = pytorch_gen_conv2d(
        torch_input,
        torch_weight,
        bias=torch_bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        out_dtype=_TORCH[out_dtype],
    )

    ttnn_input = create_ttnn_input_tensor(
        torch_input, device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_layout=memory_layout
    )
    assert ttnn_input.memory_config().memory_layout == memory_layout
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
        weight_dtype=dtype,
        device=device,
    )
    ttnn_weight = prepare_conv2d_weights(torch_weight, **prep)
    ttnn_bias = prepare_conv2d_bias(torch_bias, **prep) if with_bias else None

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = fp32_dest_acc_en
    cfg.math_approx_mode = False
    out = gen_conv2d(
        ttnn_input,
        ttnn_weight,
        kernel,
        out_channels=C_out,
        bias=ttnn_bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        output_dtype=out_dtype,
        compute_kernel_config=cfg,
    )
    check_output(
        out,
        expected,
        shape=[N, H_out, W_out, C_out],
        dtype=out_dtype,
        expected_layout=ttnn.ROW_MAJOR_LAYOUT,
        tolerance=_tolerance_for(dtype, dtype, out_dtype, fp32_dest_acc_en, ttnn.MathFidelity.HiFi4),
    )


@pytest.mark.parametrize("placement", PLACEMENTS, ids=[p[0] for p in PLACEMENTS])
@pytest.mark.parametrize("precision", PRECISIONS, ids=[p[0] for p in PRECISIONS])
@pytest.mark.parametrize("geometry", GEOMETRIES, ids=[g[0] for g in GEOMETRIES])
def test_gen_conv2d_sharded(device, geometry, precision, placement):
    _, dtype, fp32_dest = precision
    _run(device, geometry[1:], dtype, fp32_dest, placement[1])


def test_gen_conv2d_block_sharded_fp32_output(device):
    """conv2d-028 form at a reduced image: BLOCK, bf16 in, fp32 out, with bias."""
    geometry = ((1, 32, 32, 384), 384, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True)
    _run(device, geometry, ttnn.bfloat16, True, _ML.BLOCK_SHARDED, output_dtype=ttnn.float32)


# Golden BLOCK / WIDTH geometries whose other axes (bf8 weights, ...) land in later
# refinements, pinned here with bf16 weights so the placement path is covered now.
GOLDEN_GEOMETRIES = [
    ("conv042_width_dilated", _ML.WIDTH_SHARDED, (1, 120, 120, 48), 56, (3, 3), (1, 1), (0, 0, 0, 0), (4, 4), 1, False),
    ("conv046_width", _ML.WIDTH_SHARDED, (1, 16, 64, 32), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, False),
    ("conv021_block_wide", _ML.BLOCK_SHARDED, (2, 16, 16, 1920), 1280, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True),
]


@pytest.mark.parametrize("geometry", GOLDEN_GEOMETRIES, ids=[g[0] for g in GOLDEN_GEOMETRIES])
def test_gen_conv2d_sharded_golden_geometry(device, geometry):
    _run(device, geometry[2:], ttnn.bfloat16, True, geometry[1])


@pytest.mark.skipif(not os.environ.get("GEN_CONV2D_PERF_PROBE"), reason="manual perf probe (run with --profile)")
@pytest.mark.parametrize(
    "ml", [_ML.INTERLEAVED, _ML.BLOCK_SHARDED, _ML.WIDTH_SHARDED], ids=["interleaved", "block", "width"]
)
def test_gen_conv2d_perf_probe_conv028(device, ml):
    """conv2d-028's geometry on each placement: compares the shard gather against the DRAM path."""
    geometry = ((1, 128, 128, 384), 384, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1, True)
    _run(device, geometry, ttnn.bfloat16, True, ml, output_dtype=ttnn.float32)

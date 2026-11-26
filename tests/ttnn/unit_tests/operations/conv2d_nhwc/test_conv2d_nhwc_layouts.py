# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2: TILE layout (in / out), block-float dtypes and fused ReLU.

Every case goes through the golden suite's own runner (eval/golden_tests/conv2d_nhwc/helpers.py
run_conv2d_nhwc): same tensor construction (auto_shard_config for shards), same reference and
the same tolerance table, so a pass here means the cell form is golden-ready.

Axes covered across interleaved (R1 window / R2 direct) and BLOCK / WIDTH placements:
  - layout pairs RM->RM, RM->TILE, TILE->RM, TILE->TILE
  - activation / weight / output dtypes bf16, fp32, bfloat8_b, bfloat4_b
  - activation none / relu (TILE out: packer ReLU on the final pack; RM out: around the untilize)
  - W not a multiple of 32 (TILE padding per image row) and C_out not a multiple of 32
"""

import pytest
import ttnn

from eval.golden_tests.conv2d_nhwc.helpers import run_conv2d_nhwc

_F32, _BF16, _BF8, _BF4 = ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b
_RM, _TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_ML = ttnn.TensorMemoryLayout
_MF = ttnn.MathFidelity

# geometry: (input_shape, C_out, kernel, stride, padding, dilation, groups)
_G3 = ((1, 16, 40, 64), 48, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1)  # W, C_out unaligned
_G3W = ((1, 8, 64, 96), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1)  # 2 input tile-rows per row
_G1 = ((2, 8, 20, 96), 40, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1)  # pointwise
_GS = ((1, 20, 24, 40), 32, (3, 3), (2, 2), (1, 1, 1, 1), (1, 1), 1)  # strided, C_in unaligned
_GDW = ((1, 12, 12, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 64)  # depthwise (bands)
_GP = ((1, 64, 96, 3), 32, (16, 16), (16, 16), (0, 0, 0, 0), (1, 1), 1)  # conv-043-like patchify

# (id, geometry, dtype, weight_dtype, output_dtype, layout, output_layout, memory_layout,
#  fp32_dest_acc_en, bias_mode, activation, math_fidelity)
CASES = [
    # weight-only block float (conv-027 / 042 / 021 form)
    ("w_bf8_rm", _G3, _BF16, _BF8, _BF16, _RM, _RM, _ML.INTERLEAVED, True, "no_bias", "none", _MF.HiFi2),
    ("w_bf4_rm_bias", _G1, _BF16, _BF4, _BF16, _RM, _RM, _ML.INTERLEAVED, True, "with_bias", "none", _MF.HiFi4),
    ("w_bf8_direct", _GS, _BF16, _BF8, _BF16, _RM, _RM, _ML.INTERLEAVED, False, "with_bias", "none", _MF.HiFi2),
    # relu, RM out
    ("relu_rm", _G3, _BF16, _BF16, _BF16, _RM, _RM, _ML.INTERLEAVED, True, "with_bias", "relu", _MF.HiFi4),
    ("relu_rm_block", _G3, _BF16, _BF16, _BF16, _RM, _RM, _ML.BLOCK_SHARDED, False, "with_bias", "relu", _MF.HiFi4),
    # TILE out
    ("rm_to_tile", _G3, _BF16, _BF16, _BF16, _RM, _TILE, _ML.INTERLEAVED, True, "with_bias", "none", _MF.HiFi4),
    ("rm_to_tile_f32", _GS, _F32, _F32, _F32, _RM, _TILE, _ML.INTERLEAVED, True, "no_bias", "none", _MF.HiFi4),
    ("rm_to_tile_bf8_relu", _G1, _BF16, _BF16, _BF8, _RM, _TILE, _ML.INTERLEAVED, True, "no_bias", "relu", _MF.HiFi4),
    (
        "rm_to_tile_bf8_bf16acc",
        _G3,
        _BF16,
        _BF16,
        _BF8,
        _RM,
        _TILE,
        _ML.INTERLEAVED,
        False,
        "with_bias",
        "none",
        _MF.HiFi2,
    ),
    # TILE in
    ("tile_to_rm", _G3, _BF16, _BF16, _BF16, _TILE, _RM, _ML.INTERLEAVED, True, "with_bias", "none", _MF.HiFi4),
    ("tile_to_tile", _G3W, _BF16, _BF16, _BF16, _TILE, _TILE, _ML.INTERLEAVED, True, "no_bias", "none", _MF.HiFi4),
    ("tile_f32", _GS, _F32, _F32, _F32, _TILE, _TILE, _ML.INTERLEAVED, True, "with_bias", "none", _MF.HiFi4),
    ("tile_bf8_relu", _G3, _BF8, _BF8, _BF8, _TILE, _TILE, _ML.INTERLEAVED, True, "no_bias", "relu", _MF.LoFi),
    ("tile_bf8_pointwise", _G1, _BF8, _BF8, _BF8, _TILE, _TILE, _ML.INTERLEAVED, True, "no_bias", "relu", _MF.LoFi),
    ("tile_bf4_dw", _GDW, _BF4, _F32, _F32, _TILE, _TILE, _ML.INTERLEAVED, True, "with_bias", "none", _MF.HiFi4),
    ("tile_bf8_patchify", _GP, _BF8, _BF16, _BF8, _TILE, _TILE, _ML.INTERLEAVED, True, "with_bias", "none", _MF.HiFi2),
    # sharded TILE (conv-014..017 / 041 form)
    ("block_tile_bf8_relu", _G3, _BF8, _BF8, _BF8, _TILE, _TILE, _ML.BLOCK_SHARDED, True, "no_bias", "relu", _MF.LoFi),
    ("block_tile_pointwise", _G1, _BF8, _BF8, _BF8, _TILE, _TILE, _ML.BLOCK_SHARDED, True, "no_bias", "relu", _MF.LoFi),
    (
        "block_tile_bf4_dw",
        _GDW,
        _BF4,
        _F32,
        _F32,
        _TILE,
        _TILE,
        _ML.BLOCK_SHARDED,
        True,
        "with_bias",
        "none",
        _MF.HiFi4,
    ),
    ("width_tile_bf16", _G3W, _BF16, _BF8, _BF16, _TILE, _RM, _ML.WIDTH_SHARDED, True, "no_bias", "relu", _MF.HiFi2),
]


@pytest.mark.parametrize(
    "geometry,dtype,weight_dtype,output_dtype,layout,output_layout,memory_layout,fp32,bias_mode,activation,fidelity",
    [pytest.param(*c[1:], id=c[0]) for c in CASES],
)
def test_conv2d_nhwc_layouts(
    device,
    geometry,
    dtype,
    weight_dtype,
    output_dtype,
    layout,
    output_layout,
    memory_layout,
    fp32,
    bias_mode,
    activation,
    fidelity,
):
    import torch

    torch.manual_seed(11)
    run_conv2d_nhwc(
        geometry,
        dtype=dtype,
        weight_dtype=weight_dtype,
        output_dtype=output_dtype,
        layout=layout,
        output_layout=output_layout,
        memory_layout=memory_layout,
        fp32_dest_acc_en=fp32,
        bias_mode=bias_mode,
        padding_mode="zeros",
        activation=activation,
        device=device,
        extras={"math_fidelity": fidelity},
    )

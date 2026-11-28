# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 7: tile-direct regime ("tiles") for pointwise convs on TILE input.

The reader copies the input tiles straight into the matmul's A CB (no window fill / untilize /
gather / tilize). Pins it on interleaved and on every sharded placement (BLOCK shards split the
channel tiles of one K-block over several cores, so a K-block row is several shard runs), with
ragged blocks (H not a multiple of the block, C_out not 32-aligned), bf16 and bf8 inputs, relu,
and asserts the regime was actually selected. Every case goes through the golden runner.
"""

import pytest
import torch
import ttnn

import ttnn.operations.conv2d_nhwc.conv2d_nhwc_program_descriptor as pd
from eval.golden_tests.conv2d_nhwc.helpers import run_conv2d_nhwc

_BF16, _BF8 = ttnn.bfloat16, ttnn.bfloat8_b
_ML = ttnn.TensorMemoryLayout
_MF = ttnn.MathFidelity

# (id, geometry, dtype, memory_layout, activation, fp32_dest_acc_en, fidelity)
CASES = [
    (
        "interleaved_bf16_ragged",
        ((2, 9, 64, 96), 40, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF16,
        _ML.INTERLEAVED,
        "none",
        True,
        _MF.HiFi4,
    ),
    (
        "interleaved_bf8_relu",
        ((1, 16, 96, 256), 64, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF8,
        _ML.INTERLEAVED,
        "relu",
        True,
        _MF.LoFi,
    ),
    (
        "height_bf8_relu",
        ((1, 32, 128, 128), 96, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF8,
        _ML.HEIGHT_SHARDED,
        "relu",
        True,
        _MF.LoFi,
    ),
    (
        "block_bf8_wide_k",
        ((1, 32, 64, 640), 128, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF8,
        _ML.BLOCK_SHARDED,
        "relu",
        True,
        _MF.LoFi,
    ),
    # Perf 1 (tournament 3): BLOCK_SHARDED tile-direct cells run the block2d regime (2D shard-grid split).
    (
        "block_bf16_cout_unaligned",
        ((1, 16, 64, 256), 100, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF16,
        _ML.BLOCK_SHARDED,
        "none",
        False,
        _MF.HiFi2,
    ),
    (
        "block_bf8_ragged_grid",
        ((1, 24, 64, 192), 352, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF8,
        _ML.BLOCK_SHARDED,
        "relu",
        True,
        _MF.LoFi,
    ),
    (
        "width_bf16",
        ((1, 4, 64, 256), 64, (1, 1), (1, 1), (0, 0, 0, 0), (1, 1), 1),
        _BF16,
        _ML.WIDTH_SHARDED,
        "none",
        False,
        _MF.HiFi2,
    ),
]


@pytest.mark.parametrize(
    "geometry,dtype,memory_layout,activation,fp32,fidelity", [pytest.param(*c[1:], id=c[0]) for c in CASES]
)
def test_conv2d_nhwc_tile_direct(device, geometry, dtype, memory_layout, activation, fp32, fidelity, monkeypatch):
    regimes = []
    real = pd.select_plan

    def spy(*args, **kwargs):
        plan = real(*args, **kwargs)
        regimes.append(plan.regime)
        return plan

    real_b2d = pd._block2d_plan

    def spy_b2d(*args, **kwargs):
        bp = real_b2d(*args, **kwargs)
        if bp is not None:
            regimes.append("block2d")
        return bp

    monkeypatch.setattr(pd, "select_plan", spy)
    monkeypatch.setattr(pd, "_block2d_plan", spy_b2d)
    torch.manual_seed(7)
    run_conv2d_nhwc(
        geometry,
        dtype=dtype,
        weight_dtype=dtype,
        output_dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        output_layout=ttnn.TILE_LAYOUT,
        memory_layout=memory_layout,
        fp32_dest_acc_en=fp32,
        bias_mode="no_bias",
        padding_mode="zeros",
        activation=activation,
        device=device,
        extras={"math_fidelity": fidelity},
    )
    expected = ["block2d"] if memory_layout == _ML.BLOCK_SHARDED else ["tiles"]
    assert regimes == expected, f"tile-direct regime not selected: {regimes} (expected {expected})"

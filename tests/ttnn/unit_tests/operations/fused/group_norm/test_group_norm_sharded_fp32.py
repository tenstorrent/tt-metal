# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
L1 HEIGHT_SHARDED / BLOCK_SHARDED Float32 input, ROW_MAJOR and TILE, out of place and in place, with Float32 and bf16
ROW_MAJOR gamma / beta.

The shapes are native's GN_SHARDED_SHAPES (test_group_norm_sharded_all_config), (N, C, H, W) -> (N, 1, H*W, C), with
native's grid: shard = (N*H*W / grid_x, C / grid_y), height-sharded when grid_y = 1. Native's grid_x splits the rows
and grid_y splits C, which is this suite's "COL" placement (grid_x rows, grid_y channels).

The sharded kernels run the interleaved Float32 path on the shard: the SFPU shift (x - k in fp32, the pilot k with 9
explicit mantissa bits), the exact hi / lo moments, a lossless ROW_MAJOR tilize (UnpackToDestFp32, staged rows too)
and the centred normalize. The planner must pick that path for every sharded Float32 input (sfpu_shift).

Reference: GroupNorm in fp64 of the quantized input and gamma / beta; bar TOLERANCES[float32] as for the interleaved
Float32 tests. The large-mean bar is in test_group_norm_large_mean.py (fp32_sharded_* ids).
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    EPS,
    TOLERANCES,
    check_output,
    check_placement,
    group_norm_plan,
    shard_memory_config,
)

pytestmark = pytest.mark.use_module_device

F32, BF16 = ttnn.float32, ttnn.bfloat16
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# (inputs, layouts): inputs as in group_norm_test_utils, (shape, num_groups, (grid_x, grid_y), kind).
# fmt: off
SHAPES = [
    # (1, 320, 32, 32) G16, 8 cores: shard 128 x 320, a unit of 8 cores per image.
    pytest.param(((1, 1, 1024, 320), 16, (8, 1), "HS"), (RM, TILE), id="hs_1024x320_g16_8"),
    # (1, 256, 1, 256) G16, 1 core: shard 256 x 256 (256 KB).
    pytest.param(((1, 1, 256, 256), 16, (1, 1), "HS"), (RM, TILE), id="hs_256x256_g16_1"),
    # (1, 128, 1, 512) G16, 4 cores: shard 128 x 128.
    pytest.param(((1, 1, 512, 128), 16, (4, 1), "HS"), (RM, TILE), id="hs_512x128_g16_4"),
    # (1, 1280, 1, 512) G32, 8 x 8: shard 64 x 160 (W = 5, 4 groups per column).
    pytest.param(((1, 1, 512, 1280), 32, (8, 8), "COL"), (RM, TILE), id="bs_512x1280_g32_8x8"),
    # (2, 512, 32, 32) G32, 8 x 8: shard 256 x 64, 4 cores per image.
    pytest.param(((2, 1, 1024, 512), 32, (8, 8), "COL"), (RM, TILE), id="bs_2x1024x512_g32_8x8"),
    # (1, 1280, 16, 16) G32, 8 x 4: shard 32 x 320 (one tile row per core).
    pytest.param(((1, 1, 256, 1280), 32, (8, 4), "COL"), (RM, TILE), id="bs_256x1280_g32_8x4"),
    # (2, 64, 1, 32) G2, 1 core: shard 64 x 64, two images on one core.
    pytest.param(((2, 1, 32, 64), 2, (1, 1), "HS"), (RM, TILE), id="hs_2x32x64_g2_1"),
    # (1, 800, 16, 32) G16, 8 cores: shard 64 x 800, C % 32 != 0 (ROW_MAJOR only; W = 25, 50 channels per group).
    pytest.param(((1, 1, 512, 800), 16, (8, 1), "HS"), (RM,), id="hs_512x800_g16_8"),
]
# fmt: on


def _cases():
    for p in SHAPES:
        inputs, layouts = p.values
        for layout in layouts:
            yield pytest.param(inputs, layout, id=f"{p.id}-{'rm' if layout == RM else 'tile'}")


# Ragged ROW_MAJOR block shards (test_group_norm_ragged.py's geometry): the staged k-filled tile rows (tilized from
# RM_STAGE_IN, copied back by the writer in Float32 sticks) and the COL_MASK lane select of a padded last column,
# whose Float32 pilot lanes are unspecified. The planned feature is asserted so the case cannot drift off it.
# fmt: off
RAGGED = [
    pytest.param(((1, 1, 1024, 1280), 32, (8, 7)), "stage_pages", id="rm_1024x1280_8x7_padrow"),
    pytest.param(((2, 1, 256, 1280), 32, (8, 3)), "stage_pages", id="rm_2x256x1280_8x3_straddle"),
    pytest.param(((1, 1, 4096, 640), 32, (6, 8)), "col_mask", id="rm_4096x640_6x8_padcol"),
]
# fmt: on


def _reference(x, G, gamma, beta):
    out = torch.nn.functional.group_norm(
        x.double().squeeze(1).permute(0, 2, 1), G, weight=gamma.double(), bias=beta.double(), eps=EPS
    )
    return out.permute(0, 2, 1).unsqueeze(1)


def _run(device, inputs, layout, inplace, affine_dtype, feature=None):
    shape, G = inputs[0], inputs[1]
    C = shape[-1]
    torch_affine = torch.float32 if affine_dtype == F32 else torch.bfloat16
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32)
    gamma = torch.randn(C, dtype=torch.float32).to(torch_affine)
    beta = torch.randn(C, dtype=torch.float32).to(torch_affine)
    expected = _reference(x, G, gamma, beta)

    cfg = shard_memory_config(inputs, layout=layout, dtype=F32, device=device)
    x_tt = ttnn.from_torch(x, dtype=F32, layout=layout, device=device, memory_config=cfg)
    tg = ttnn.from_torch(
        gamma.reshape(1, 1, 1, C), dtype=affine_dtype, layout=RM, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tb = ttnn.from_torch(
        beta.reshape(1, 1, 1, C), dtype=affine_dtype, layout=RM, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    plan = group_norm_plan(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=inplace)
    assert not plan["sharded_fallback"], f"sharded Float32 must run the sharded kernels: {plan}"
    assert plan["exact_moments"] and plan["sfpu_shift"], f"sharded Float32 must plan the SFPU shift: {plan}"
    if feature is not None:
        assert plan[feature], f"the case must plan {feature}: {plan}"

    address = x_tt.buffer_address()
    out = ttnn.group_norm(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=inplace)
    check_placement(cfg, address, out, sharded=True, inplace=inplace)
    check_output(out, expected, shape=shape, dtype=F32, expected_layout=layout, tolerance=TOLERANCES[F32])


@pytest.mark.parametrize("affine_dtype", [F32, BF16], ids=["gb_fp32", "gb_bf16"])
@pytest.mark.parametrize("inplace", [False, True], ids=["oop", "inplace"])
@pytest.mark.parametrize("inputs, layout", list(_cases()))
def test_sharded_fp32(device, inputs, layout, inplace, affine_dtype):
    _run(device, inputs, layout, inplace, affine_dtype)


@pytest.mark.parametrize("inplace", [False, True], ids=["oop", "inplace"])
@pytest.mark.parametrize("inputs, feature", RAGGED)
def test_sharded_fp32_ragged_rm(device, inputs, feature, inplace):
    _run(device, inputs, RM, inplace, F32, feature)

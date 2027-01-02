# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from tests.ttnn.unit_tests.operations.fused.sdxl_group_norm_cases import (
    run_sdxl_base_group_norm,
    run_sdxl_base_group_norm_negative_mask,
    run_sdxl_base_group_norm_test,
)

import pytest

import torch

from loguru import logger

import ttnn

from tt_py_test_utils_common.utility_functions import run_for_blackhole, is_wormhole_b0
from tests.ttnn.unit_tests.base_functionality.test_bh_20_cores_sharding import skip_if_not_blackhole_20_cores
from tests.ttnn.utils_for_testing import assert_numeric_metrics

statistics_backend_values, statistics_backend_ids = (True, False), ("two_pass", "tile_reduction")

TEST_PADDING_VALUE = -42

DEVICE_PARAMS_L1_SMALL_SIZE = [{"l1_small_size": 0}]
DEVICE_PARAMS_L1_SMALL_SIZE_SDXL_BG_N_MASK = [{"l1_small_size": 47000}]


HEIGHT_SHARDED_SHAPES = [
    (1, 320, 32, 32, 16),
]

# Non-tile-aligned N*H*W with the stable-statistics backend requested (#50682). This falls back to
# tile reduction so padding rows can be masked. Single-core height sharding keeps the whole padded
# height, and its padding tail, on one core.
# (N, C, H, W, num_groups)
HEIGHT_SHARDED_NON_TILE_ALIGNED_SHAPES = [
    (1, 128, 1, 200, 32),  # H*W=200 -> padded 224 (10.7% padding)
    (1, 256, 1, 100, 32),  # H*W=100 -> padded 128 (21.9% padding)
]

# Block-sharded (v2) non-tile-aligned cases. grid_x splits the padded H*W tile count and
# must divide it; grid_y splits channels. H*W=100 -> padded 128 = 4 tiles, so grid_x in {1, 2, 4}
# keeps each M-shard tile-aligned. grid_x > 1 exercises the multi-core M-split, where the padding
# tail lands on the last M-core only.
# (N, C, H, W, num_groups, grid_y, grid_x)
BLOCK_SHARDED_NON_TILE_ALIGNED_CASES = [
    (1, 256, 1, 100, 32, 2, 1),  # channel split only, single M-core
    (1, 256, 1, 100, 32, 2, 2),  # multi-core M-split: 4 tiles across 2 x-cores, padding on last
]

# GroupNorm coverage shapes for the fp32/bf16 sharded all-config tests. Shapes are
# (N, C, H, W, num_groups, grid_y, grid_x) where grid_y == 1 is height-sharded and grid_y > 1 is
# block-sharded. Chosen to cover single-core, sub-tile group widths, and batch > 1.
# (Interleaved/DRAM coverage lives in test_group_norm_DRAM.py::GN_INTERLEAVED_SHAPES.)
GN_SHARDED_SHAPES = [
    (1, 320, 32, 32, 16, 1, 8),  # base config (original single-shape test), height-sharded
    (1, 256, 1, 256, 16, 1, 1),  # single core height-sharded, sub-tile group width (16 ch/group)
    (1, 128, 1, 512, 16, 1, 4),  # height-sharded, groups on core fit in less than one tile
    #   (num_groups <= 16 per core is required by the welford sharded path)
    (1, 1280, 1, 512, 32, 8, 8),  # block-sharded 8x8
    (2, 512, 32, 32, 32, 8, 8),  # block-sharded 8x8, batch 2 (C/grid_y = 64, tile-aligned)
    (1, 1280, 16, 16, 32, 4, 8),  # block-sharded 8x4
    (2, 64, 1, 32, 2, 1, 1),  # single core height-sharded, 2 batches and 2 groups per core: tests
    #   the case where the per-batch tile stride (block_ht * per_core_Nt) exceeds one group's tile
    #   span (block_ht * block_wt), to validate batches are located by the stride.
    (1, 800, 16, 32, 16, 1, 8),  # last group narrower than block_wt, 2 tile-rows per core (#51231)
]

BLOCK_SHARDED_V2_8X4_SHAPES = [
    (1, 1280, 16, 16, 32),
    (1, 320, 1, 8192, 32),
    (1, 960, 1, 1024, 32),
    # not fit in L1 for GS
    # (1, 960, 1, 4096, 32),
]

BLOCK_SHARDED_V2_8X8_SHAPES = [
    (2, 320, 64, 64, 32),
    (1, 640, 1, 2048, 32),
    (1, 640, 1, 4096, 32),
    (1, 960, 1, 2048, 32),
    (1, 960, 1, 4096, 32),
    (1, 1280, 1, 512, 32),
    (1, 1280, 1, 2048, 32),
    (1, 1920, 1, 512, 32),
    (1, 1920, 1, 2048, 32),
    (1, 2560, 1, 512, 32),
    # not fit in L1 for GS
    # (2, 960, 64, 64, 32),
    # (1, 640, 1, 8192, 32),
]

BLOCK_SHARDED_V2_8X8_SANITY_SHAPES = [
    (2, 320, 64, 64, 32),
    (1, 640, 1, 2048, 32),
    (1, 1280, 1, 512, 32),
    (1, 1920, 1, 512, 32),
    (1, 2560, 1, 512, 32),
]

BLOCK_SHARDED_V2_8X8_TILE_LAYOUT_SHAPES = [
    (1, 1280, 1, 512, 32),
    (1, 1280, 1, 2048, 32),
    (1, 2560, 1, 512, 32),
]

SDXL_BASE_GROUP_NORM_BH_SHAPES = [
    # UNet
    (1, 1280, 64, 64),
    (1, 1280, 32, 32),
    (1, 1920, 64, 64),
    (1, 1920, 32, 32),
    (1, 2560, 32, 32),
    (1, 320, 128, 128),
    (1, 320, 64, 64),
    (1, 640, 64, 64),
    (1, 640, 32, 32),
    (1, 960, 64, 64),
    # VAE
    (1, 512, 128, 128),
]

# Sanity runs one small UNet shape of the list above; the rest run nightly only (#62486).
SDXL_BASE_GROUP_NORM_BH_SANITY_SHAPES = [
    (1, 640, 32, 32),
]

COMPUTE_CONFIG_SHAPES = [
    (1, 1920, 64, 64, 32),
]

GROUP_NORM_OFT_PARAMS = [
    (1, 256, 12, 40, 16, "BS", 1e-5, False),
    (1, 256, 24, 80, 16, "HS", 1e-5, False),
    (1, 256, 48, 160, 16, "HS", 1e-5, False),
    (1, 512, 12, 40, 16, "BS", 1e-5, False),
    (1, 64, 96, 320, 16, "HS", 1e-5, False),
    (1, 32, 192, 640, 8, "HS", 1e-5, True),  # half of (1, 64, 192, 640, 16, 10, 2, 4, 1e-5),
]

NO_INPUT_MASK_SHAPES = [
    (1, 256, 64, 64, 32),
]

NO_INPUT_MASK_SANITY_SHAPES = [
    (1, 256, 64, 32, 32),
]

DRAM_GRID_SIZE_SHAPES = [
    (1, 480, 8, 8, 16),
    (1, 320, 32, 32, 32),
    (1, 1280, 16, 16, 32),
]

OPTIONAL_WEIGHT_BIAS_SHAPES = [
    (1, 128, 64, 1, 32),
]

OPTIONAL_WEIGHT_BIAS_AFFINE_PARAMS = [
    (False, False),
    (True, False),
    (False, True),
]
OPTIONAL_WEIGHT_BIAS_AFFINE_IDS = ["no_affine", "weight_only", "bias_only"]

# ttnn.empty produces a ROW_MAJOR interleaved input. On Blackhole the non-sharded path
# rejects that up front; on Wormhole ROW_MAJOR is allowed, so the same shape reaches
# the device-op tile-height check instead.
_NEGATIVE_TEST_MSG = (
    "must be a multiple of the tile height"
    if is_wormhole_b0()
    else "interleaved \\(non-sharded\\) input must be in TILE layout"
)

NEGATIVE_TESTS_PARAMS = [
    ((2, 1, 16, 32), 8, _NEGATIVE_TEST_MSG),
]


# for debug purpose
def manual_group_norm(input_tensor, num_groups, eps=1e-2):
    N, C, H, W = input_tensor.shape
    assert C % num_groups == 0, "Number of channels must be divisible by number of groups"

    # Reshape into groups
    group_channels = C // num_groups
    input_tensor = input_tensor.view(N, num_groups, group_channels, H, W)

    # Calculate mean and variance
    mean = input_tensor.mean(dim=(2, 3, 4), keepdim=True)
    var = input_tensor.var(dim=(2, 3, 4), keepdim=True)

    # Normalize
    input_tensor = (input_tensor - mean) / torch.sqrt(var + eps)

    # Reshape back to original dimensions
    input_tensor = input_tensor.view(N, C, H, W)
    return input_tensor


@pytest.mark.requires_grid_size((8, 5))
@pytest.mark.parametrize(
    "use_welford",
    [pytest.param(True, marks=pytest.mark.merge_gate), pytest.param(False)],
    ids=statistics_backend_ids,
)
@pytest.mark.parametrize("n,w", [(10, 128), (20, 64)], ids=["four_cores", "sender_only_mid"])
def test_group_norm_height_sharded_batch_ends_mid_column(device, use_welford, n, w):
    torch.manual_seed(0)
    c, h, groups = 64, 1, 2
    grid = ttnn.CoreGrid(x=8, y=5)
    x = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    ref = torch.nn.functional.group_norm(x, groups).permute(0, 2, 3, 1).reshape(n, 1, h * w, c)
    xt = ttnn.from_torch(
        x.permute(0, 2, 3, 1).reshape(n, 1, h * w, c),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 4))})
    spec = ttnn.ShardSpec(shard_grid, (32, c), ttnn.ShardOrientation.COL_MAJOR)
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    xt = ttnn.to_memory_config(xt, mem)
    # Two or four cores per batch straddle columns of five in COL_MAJOR order.
    out = ttnn.group_norm(
        xt, num_groups=groups, memory_config=mem, core_grid=grid, inplace=False, use_welford=use_welford
    )
    out = ttnn.to_torch(ttnn.from_device(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)))
    assert_numeric_metrics(
        ref,
        out,
        pcc_threshold=0.999,
        rtol=0.01,
        atol=0.06 if use_welford else 0.09,
        frobenius_threshold=0.015 if use_welford else 0.035,
    )


# Legacy group cursor for groups wider than a tile whose group_size % 32 is not a power of 2.
@pytest.mark.parametrize(
    "path, N, C, HW, num_groups",
    [
        ("sharded", 1, 448, 32, 8),  # 56: group 4 starts on a tile edge
        ("interleaved_no_mcast", 1, 448, 32, 8),
        ("interleaved_mcast", 1, 448, 128, 8),
        ("sharded", 1, 88, 32, 2),  # 44: widest group spans 2 tiles, not 3
        ("sharded", 2, 88, 32, 2),  # 44: two batches on one shard, non-multiple of 32
        ("sharded", 2, 224, 32, 4),  # 56: two batches on one shard
    ],
    ids=["448_sharded", "448_no_mcast", "448_mcast", "88_sharded", "88_two_batches", "224_two_batches"],
)
def test_group_norm_legacy_cursor_wide_groups(device, path, N, C, HW, num_groups):
    torch.manual_seed(0)
    # A distinct scale per group, so statistics taken from the wrong tile cannot pass.
    group_scale = torch.arange(1, num_groups + 1, dtype=torch.float32).repeat_interleave(C // num_groups)
    x = (torch.rand(N, C, 1, HW) * group_scale.view(1, C, 1, 1)).bfloat16()
    ref = torch.nn.functional.group_norm(x.float(), num_groups).permute(0, 2, 3, 1).reshape(N, 1, HW, C)
    x = x.permute(0, 2, 3, 1).reshape(N, 1, HW, C)

    if path == "sharded":
        grid = ttnn.CoreGrid(y=1, x=1)
        tt_input = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
        shard_spec = ttnn.ShardSpec(shard_grid, (N * HW, C), ttnn.ShardOrientation.COL_MAJOR)
        memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
        tt_input = ttnn.to_memory_config(tt_input, memory_config)
        input_mask = ttnn.create_group_norm_input_mask(C, num_groups, grid.y, ttnn.DataType.BFLOAT8_B)
        input_mask = ttnn.to_device(input_mask, device)
    else:
        # One sample on one core is the no-mcast factory; on 4 rows of cores it is the mcast factory.
        grid = ttnn.CoreGrid(y=1, x=1) if path == "interleaved_no_mcast" else ttnn.CoreGrid(y=4, x=1)
        memory_config = ttnn.DRAM_MEMORY_CONFIG
        tt_input = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
        )
        input_mask = None

    out = ttnn.group_norm(
        tt_input,
        num_groups=num_groups,
        input_mask=input_mask,
        memory_config=memory_config,
        core_grid=grid,
        inplace=False,
        use_welford=False,
    )
    out = ttnn.to_torch(ttnn.from_device(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)))
    assert_numeric_metrics(ref, out, pcc_threshold=0.9999, rtol=0.065, atol=0.065, frobenius_threshold=0.015)


@pytest.mark.merge_gate
@pytest.mark.parametrize("N, C, H, W, num_groups", HEIGHT_SHARDED_SHAPES)
@pytest.mark.parametrize("use_welford", statistics_backend_values, ids=statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [True])
def test_group_norm_with_height_sharded(device, N, C, H, W, num_groups, use_welford, specify_grid):
    torch.manual_seed(0)

    grid_size = ttnn.CoreGrid(y=1, x=8)

    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # input mask
    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.y, ttnn.DataType.BFLOAT8_B)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.y)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.y)

    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, sharded_mem_config)

    output_tensor = ttnn.group_norm(
        input_tensor,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        weight=gamma_t,
        bias=beta_t,
        memory_config=sharded_mem_config,
        core_grid=grid_size if specify_grid else None,
        use_welford=use_welford,
    )

    output_tensor = ttnn.to_memory_config(output_tensor, ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    if use_welford:
        pcc_threshold = 0.99975
        rtol = 0.14
        atol = 0.085
        frobenius_threshold = 0.02
    else:
        pcc_threshold = 0.9999
        rtol = 0.065
        atol = 0.065
        frobenius_threshold = 0.015
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


@pytest.mark.parametrize("N, C, H, W, num_groups", HEIGHT_SHARDED_SHAPES)
@pytest.mark.parametrize(
    "has_weight, has_bias", OPTIONAL_WEIGHT_BIAS_AFFINE_PARAMS, ids=OPTIONAL_WEIGHT_BIAS_AFFINE_IDS
)
def test_group_norm_with_height_sharded_optional_weight_bias(device, N, C, H, W, num_groups, has_weight, has_bias):
    """Verify height-sharded Welford group_norm with optional weight/bias (ROW_MAJOR in/out)."""
    torch.manual_seed(0)

    grid_size = ttnn.CoreGrid(y=1, x=8)

    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16) if has_weight else None
    torch_bias = torch.rand((C,), dtype=torch.bfloat16) if has_bias else None
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # input mask
    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.y, ttnn.DataType.BFLOAT8_B)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    gamma_t, beta_t = None, None
    if has_weight:
        gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.y)
        gamma_t = ttnn.from_torch(
            gamma,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    if has_bias:
        beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.y)
        beta_t = ttnn.from_torch(
            beta,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    # shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, sharded_mem_config)

    output_tensor = ttnn.group_norm(
        input_tensor,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        weight=gamma_t,
        bias=beta_t,
        memory_config=sharded_mem_config,
        core_grid=grid_size,
        use_welford=True,
    )

    output_tensor = ttnn.to_memory_config(output_tensor, ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.99975,
        rtol=0.14,
        atol=0.085,
        frobenius_threshold=0.02,
    )


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", HEIGHT_SHARDED_NON_TILE_ALIGNED_SHAPES)
def test_group_norm_height_sharded_non_tile_aligned(device, N, C, H, W, num_groups):
    # Single-core height-sharded group_norm with a non-tile-aligned flattened height must match
    # torch within bf16 tolerance.
    torch.manual_seed(0)

    assert (N * H * W) % 32 != 0, "shape must be non-tile-aligned to exercise the fix"
    grid_size = ttnn.CoreGrid(y=1, x=1)

    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias, eps=1e-12
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    # Tile-pad the flattened height to the tile boundary (logical H*W stays non-aligned; the
    # padded height is a multiple of 32), matching how a non-aligned tensor reaches the op.
    padded_hw = ((N * H * W + 31) // 32) * 32
    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    input_tensor = ttnn.tilize_with_zero_padding(input_tensor, use_multicore=True)

    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.y, ttnn.DataType.BFLOAT8_B)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.y)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.y)
    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = padded_hw // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, sharded_mem_config)

    # Twice, like run_group_norm_DRAM: the sharded path ships the corrected reduce scaler and K as
    # RUNTIME args, so a program-cache hit on the second call must not lose or stale them.
    for _ in range(2):
        output_tensor = ttnn.group_norm(
            input_tensor,
            num_groups=num_groups,
            input_mask=input_mask_tensor,
            weight=gamma_t,
            bias=beta_t,
            memory_config=sharded_mem_config,
            core_grid=grid_size,
            output_layout=ttnn.TILE_LAYOUT,
            inplace=False,
            use_welford=False,
        )
        ttnn.synchronize_device(device)
    output_tensor = ttnn.to_memory_config(output_tensor, ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(ttnn.from_device(output_tensor))

    # rtol is left at its default: this bug was a per-group affine drift, which PCC cannot see and
    # a value-proportional tolerance would partly absorb, so atol is the discriminator.
    assert_numeric_metrics(torch_output_tensor, output_tensor, atol=0.08, frobenius_threshold=0.03)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups, grid_y, grid_x", BLOCK_SHARDED_NON_TILE_ALIGNED_CASES)
@pytest.mark.parametrize(
    "use_welford, out_row_major",
    [(False, False), (True, False), (False, True)],
    ids=["tile_reduction", "welford_requested_falls_back", "row_major_out"],
)
def test_group_norm_block_sharded_non_tile_aligned(
    device, N, C, H, W, num_groups, grid_y, grid_x, use_welford, out_row_major
):
    # Block-sharded tile-reduction fallback. grid_x > 1 splits the padded H*W across M-cores
    # (padding tail on the last), exercising the multi-core correction; use_welford=True requests
    # stable statistics but must fall back so the padding rows can be masked. out_row_major selects
    # UNTILIZE_OUT, which runs after the corrected rsqrt and so must not change the result.
    # negative_mask is not covered: it requires ROW_MAJOR, where padded_shape[2] == logical_shape[2],
    # so the correction never engages.
    torch.manual_seed(0)
    if device.core_grid.x < grid_x or device.core_grid.y < grid_y:
        pytest.skip(f"device grid too small for {grid_x}x{grid_y}")

    assert (N * H * W) % 32 != 0, "shape must be non-tile-aligned to exercise the fix"
    padded_hw = ((N * H * W + 31) // 32) * 32
    assert (padded_hw // 32) % grid_x == 0, "padded H*W tiles must be divisible by grid_x"
    grid_size = ttnn.CoreGrid(y=grid_y, x=grid_x)

    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias, eps=1e-12
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    input_tensor = ttnn.tilize_with_zero_padding(input_tensor, use_multicore=True)

    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.y, ttnn.DataType.BFLOAT8_B)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.y)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.y)
    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = padded_hw // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, sharded_mem_config)

    # Twice: the sharded path ships the corrected reduce scaler and K as RUNTIME args, so a
    # program-cache hit on the second call must not lose or stale them. use_welford=True only on the
    # second call: it falls back to the first call's program, so it adds no cache entry and gives the same bits.
    outputs, cache_entries = [], []
    for call_use_welford in (False, use_welford):
        output_tensor = ttnn.group_norm(
            input_tensor,
            num_groups=num_groups,
            input_mask=input_mask_tensor,
            weight=gamma_t,
            bias=beta_t,
            memory_config=sharded_mem_config,
            core_grid=grid_size,
            output_layout=ttnn.ROW_MAJOR_LAYOUT if out_row_major else ttnn.TILE_LAYOUT,
            inplace=False,
            use_welford=call_use_welford,
        )
        ttnn.synchronize_device(device)
        output_tensor = ttnn.to_memory_config(output_tensor, ttnn.DRAM_MEMORY_CONFIG)
        outputs.append(ttnn.to_torch(ttnn.from_device(output_tensor)))
        cache_entries.append(device.num_program_cache_entries())
    if use_welford:
        assert cache_entries[1] == cache_entries[0]
        assert torch.equal(outputs[1], outputs[0])
    output_tensor = outputs[1].reshape(N, 1, -1, C)[:, :, : W * H, :]

    assert_numeric_metrics(torch_output_tensor, output_tensor, atol=0.08, frobenius_threshold=0.03)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", BLOCK_SHARDED_V2_8X4_SHAPES)
@pytest.mark.parametrize("use_welford", statistics_backend_values, ids=statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [True])
def test_group_norm_with_block_sharded_v2_8x4_grid(device, N, C, H, W, num_groups, use_welford, specify_grid):
    torch.manual_seed(0)

    grid_size = ttnn.CoreGrid(y=4, x=8)

    # torch input tensor
    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    # input tensor
    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    # input mask
    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.y, ttnn.DataType.BFLOAT8_B)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    # gamma/beta
    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.y)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.y)

    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, sharded_mem_config)

    # groupnorm
    output_tensor = ttnn.group_norm(
        input_tensor,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        weight=gamma_t,
        bias=beta_t,
        memory_config=sharded_mem_config,
        core_grid=grid_size if specify_grid else None,
        use_welford=use_welford,
    )

    # output tensor
    output_tensor = ttnn.to_memory_config(output_tensor, ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    if use_welford:
        pcc_threshold = 0.99975
        rtol = 0.14
        atol = 0.085
        frobenius_threshold = 0.02
    else:
        pcc_threshold = 0.9999
        rtol = 0.065
        atol = 0.065
        frobenius_threshold = 0.015
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


OFFSET_SHARD_GRID_SHAPE_CASES = [
    # (N, C, H, W, num_groups), (core_grid_x, core_grid_y)
    ((1, 1280, 16, 16, 32), (4, 4)),
    ((1, 960, 1, 1024, 32), (8, 4)),
]
OFFSET_SHARD_GRID_OFFSETS = [
    ttnn.CoreCoord(0, 0),
    ttnn.CoreCoord(2, 0),
    ttnn.CoreCoord(0, 2),
    ttnn.CoreCoord(1, 1),
    ttnn.CoreCoord(4, 4),
]
OFFSET_SHARD_GRID_ORIENTATIONS = [ttnn.ShardOrientation.COL_MAJOR, ttnn.ShardOrientation.ROW_MAJOR]


def _offset_grid_fits_device(device, core_grid, offset):
    dev = device.compute_with_storage_grid_size()
    return offset.x + core_grid[0] <= dev.x and offset.y + core_grid[1] <= dev.y


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("shape, core_grid", OFFSET_SHARD_GRID_SHAPE_CASES)
@pytest.mark.parametrize("grid_offset", OFFSET_SHARD_GRID_OFFSETS)
@pytest.mark.parametrize("orientation", OFFSET_SHARD_GRID_ORIENTATIONS)
@pytest.mark.parametrize("use_welford", statistics_backend_values, ids=statistics_backend_ids)
def test_group_norm_with_offset_shard_grid(device, shape, core_grid, grid_offset, orientation, use_welford):
    """Sharded groupnorm must work when the shard grid does not start at core (0, 0), for both orientations."""
    if not _offset_grid_fits_device(device, core_grid, grid_offset):
        pytest.skip(f"core grid {core_grid} at offset ({grid_offset.x}, {grid_offset.y}) does not fit on this device")

    N, C, H, W, num_groups = shape
    torch.manual_seed(0)

    grid_size = ttnn.CoreGrid(y=core_grid[1], x=core_grid[0])

    # For BLOCK sharding the channel dim C is split across grid.y for COL_MAJOR and across
    # grid.x for ROW_MAJOR; the input mask / gamma / beta are laid out per that core count.
    col_major = orientation == ttnn.ShardOrientation.COL_MAJOR
    channel_cores = grid_size.y if col_major else grid_size.x

    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, channel_cores, ttnn.DataType.BFLOAT8_B)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, channel_cores)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, channel_cores)

    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    shard_end = ttnn.CoreCoord(core_grid[0] + grid_offset.x - 1, core_grid[1] + grid_offset.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(grid_offset, shard_end)})
    # COL_MAJOR splits height across grid.x and C across grid.y; ROW_MAJOR is transposed.
    if col_major:
        shard_shape = N * H * W // grid_size.x, C // grid_size.y
    else:
        shard_shape = N * H * W // grid_size.y, C // grid_size.x
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, orientation)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, sharded_mem_config)

    output_tensor = ttnn.group_norm(
        input_tensor,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        weight=gamma_t,
        bias=beta_t,
        memory_config=sharded_mem_config,
        core_grid=grid_size,
        use_welford=use_welford,
    )

    output_tensor = ttnn.to_memory_config(output_tensor, ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=0.9999,
        rtol=0.05,
        atol=0.065,
        frobenius_threshold=0.015,
    )


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", BLOCK_SHARDED_V2_8X8_SANITY_SHAPES)
@pytest.mark.parametrize("use_welford", statistics_backend_values, ids=statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [True])
def test_group_norm_with_block_sharded_v2_8x8_grid(device, N, C, H, W, num_groups, use_welford, specify_grid):
    torch.manual_seed(0)
    if device.core_grid.y == 7:
        pytest.skip()

    grid_size = ttnn.CoreGrid(y=8, x=8)

    # torch input tensor
    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    # input tensor
    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # input mask
    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.y, ttnn.DataType.BFLOAT8_B)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    # gamma/beta
    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.y)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.y)

    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.interleaved_to_sharded(input_tensor, sharded_mem_config, keep_l1_aligned=True)

    # groupnorm
    output_tensor = ttnn.group_norm(
        input_tensor,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        weight=gamma_t,
        bias=beta_t,
        memory_config=sharded_mem_config,
        core_grid=grid_size if specify_grid else None,
        use_welford=use_welford,
    )

    # output tensor
    output_tensor = ttnn.sharded_to_interleaved(output_tensor, ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    if use_welford:
        pcc_threshold = 0.99975
        rtol = 0.14
        atol = 0.085
        frobenius_threshold = 0.02
    else:
        pcc_threshold = 0.9999
        rtol = 0.065
        atol = 0.065
        frobenius_threshold = 0.02

    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", BLOCK_SHARDED_V2_8X8_TILE_LAYOUT_SHAPES)
@pytest.mark.parametrize("use_welford", statistics_backend_values, ids=statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [True])
def test_group_norm_with_block_sharded_v2_8x8_grid_tile_layout(
    device, N, C, H, W, num_groups, use_welford, specify_grid
):
    torch.manual_seed(0)
    if device.core_grid.y == 7:
        pytest.skip()

    grid_size = ttnn.CoreGrid(y=8, x=8)

    # torch input tensor
    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    # input tensor
    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # input mask
    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.y, ttnn.DataType.BFLOAT8_B)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    # gamma/beta
    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.y)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.y)

    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, sharded_mem_config)

    # groupnorm
    output_tensor = ttnn.group_norm(
        input_tensor,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        weight=gamma_t,
        bias=beta_t,
        memory_config=sharded_mem_config,
        core_grid=grid_size if specify_grid else None,
        inplace=False,
        use_welford=use_welford,
    )

    # output tensor
    output_tensor = ttnn.to_memory_config(output_tensor, ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    if use_welford:
        pcc_threshold = 0.99975
        rtol = 0.14
        atol = 0.085
        frobenius_threshold = 0.02
    else:
        pcc_threshold = 0.9999
        rtol = 0.065
        atol = 0.065
        frobenius_threshold = 0.015
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


def generate_sdxl_test_inputs():
    inputs = []

    ##### START: 1024x1024 resolution #####
    # UNet inputs
    inputs.append((1, 1280, 64, 64))
    inputs.append((1, 1280, 32, 32))
    inputs.append((1, 1920, 64, 64))
    inputs.append((1, 1920, 32, 32))
    inputs.append((1, 2560, 32, 32))
    inputs.append((1, 320, 128, 128))
    inputs.append((1, 320, 64, 64))
    inputs.append((1, 640, 64, 64))
    inputs.append((1, 640, 32, 32))
    inputs.append((1, 960, 64, 64))

    # VAE inputs
    inputs.append((1, 512, 128, 128))

    # Refiner UNet inputs
    inputs.append((1, 1152, 64, 64))
    inputs.append((1, 1536, 16, 16))
    inputs.append((1, 1536, 32, 32))
    inputs.append((1, 1536, 64, 64))
    inputs.append((1, 2304, 32, 32))
    inputs.append((1, 2304, 64, 64))
    inputs.append((1, 3072, 16, 16))
    inputs.append((1, 3072, 32, 32))
    inputs.append((1, 384, 128, 128))
    inputs.append((1, 384, 64, 64))
    inputs.append((1, 768, 32, 32))
    inputs.append((1, 768, 64, 64))
    ###### END: 1024x1024 resolution ######

    ##### START: 512x512 resolution #####
    # UNet inputs
    inputs.append((1, 320, 64, 64))
    inputs.append((1, 320, 32, 32))
    inputs.append((1, 640, 32, 32))
    inputs.append((1, 640, 16, 16))
    inputs.append((1, 1280, 16, 16))
    inputs.append((1, 2560, 16, 16))
    inputs.append((1, 1920, 16, 16))
    inputs.append((1, 1920, 32, 32))
    inputs.append((1, 1280, 32, 32))
    inputs.append((1, 960, 32, 32))
    inputs.append((1, 960, 64, 64))
    inputs.append((1, 640, 64, 64))
    ###### END: 512x512 resolution ######

    return inputs


SDXL_SANITY_INPUTS = [
    (1, 320, 32, 32),
    (1, 512, 32, 32),
]


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("input_shape", SDXL_SANITY_INPUTS)
@pytest.mark.parametrize("use_welford", statistics_backend_values, ids=statistics_backend_ids)
# Paramemeters need to stay consistent with usage in
# models/demos/stable_diffusion_xl_base/tests/test_sdxl_op_unit_test_perf.py::test_block_sharded_group_norm_sdxl_performance
def test_sdxl_base_group_norm(device, input_shape, use_welford, specify_grid=True, perf_test_mode=False):
    # Only one test case has C == 512, which has TILE_LAYOUT and inplace False
    # ALL other inputs have ROW_MAJOR_LAYOUT and inplace True
    return run_sdxl_base_group_norm(device, input_shape, use_welford, specify_grid, perf_test_mode)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("input_shape", SDXL_SANITY_INPUTS)
@pytest.mark.parametrize("use_welford", statistics_backend_values, ids=statistics_backend_ids)
@pytest.mark.parametrize("specify_grid", [True])
# Oppositive of previous test in terms of inplace, for full coverage purposes.
def test_sdxl_group_norm_reverse_inplace(device, input_shape, use_welford, specify_grid, perf_test_mode=False):
    # Only one test case has C == 512, which has TILE_LAYOUT and inplace True
    # ALL other inputs have ROW_MAJOR_LAYOUT and inplace False
    N, C, H, W = input_shape
    layout = ttnn.TILE_LAYOUT if C == 512 else ttnn.ROW_MAJOR_LAYOUT
    inplace = layout != ttnn.TILE_LAYOUT
    run_sdxl_base_group_norm_test(device, N, C, H, W, use_welford, layout, inplace, specify_grid, perf_test_mode)


@pytest.mark.parametrize("input_shape", SDXL_BASE_GROUP_NORM_BH_SANITY_SHAPES)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("specify_grid", [True])
@run_for_blackhole("blackhole specific tests")
def test_sdxl_base_group_norm_bh(device, input_shape, specify_grid, perf_test_mode=False):
    torch.manual_seed(0)

    num_groups = 32  #  always 32 for SDXL Base
    N, C, H, W = input_shape

    core_grid = ttnn.CoreGrid(y=8, x=8)
    layout = ttnn.TILE_LAYOUT if C == 512 else ttnn.ROW_MAJOR_LAYOUT
    inplace = layout != ttnn.TILE_LAYOUT

    # Generate torch tensor
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)

    if not perf_test_mode:
        # Execute torch group_norm
        torch_output_tensor = torch.nn.functional.group_norm(torch_input_tensor, num_groups)
        torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    # Generate ttnn tensor
    dummy_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    tt_input_tensor = ttnn.from_torch(
        dummy_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=layout,
        memory_config=ttnn.create_sharded_memory_config(
            shape=dummy_tensor.shape,
            core_grid=core_grid,
            strategy=ttnn.ShardStrategy.BLOCK,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
        ),
        device=device,
    )

    # Generate input mask
    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, core_grid.x, ttnn.DataType.BFLOAT8_B)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    # Execute ttnn group_norm
    tt_output_tensor = ttnn.group_norm(
        tt_input_tensor,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        memory_config=tt_input_tensor.memory_config(),
        core_grid=core_grid if specify_grid else None,
        inplace=inplace,
        use_welford=False,
    )
    ttnn.synchronize_device(device)

    if not perf_test_mode:
        tt_output_tensor = ttnn.from_device(tt_output_tensor)
        tt_output_tensor = ttnn.to_torch(tt_output_tensor)

        pcc_threshold = 0.9999
        rtol = 0.065
        atol = 0.065
        frobenius_threshold = 0.036
        assert_numeric_metrics(
            torch_output_tensor,
            tt_output_tensor,
            pcc_threshold=pcc_threshold,
            rtol=rtol,
            atol=atol,
            frobenius_threshold=frobenius_threshold,
        )


def generate_sdxl_test_inputs_neg_mask():
    inputs = []
    inputs.append((1, 640, 128, 128))
    inputs.append((1, 960, 128, 128))
    inputs.append((1, 768, 128, 128))
    return inputs


SDXL_NEG_MASK_SANITY_INPUTS = [
    (1, 640, 32, 32),
]


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE_SDXL_BG_N_MASK, indirect=True)
@pytest.mark.parametrize("input_shape", SDXL_NEG_MASK_SANITY_INPUTS)
def test_sdxl_base_group_norm_negative_mask(device, input_shape, specify_grid=True, perf_test_mode=False):
    return run_sdxl_base_group_norm_negative_mask(device, input_shape, specify_grid, perf_test_mode)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", COMPUTE_CONFIG_SHAPES)
@pytest.mark.parametrize("specify_grid", [True])
def test_group_norm_compute_config(device, N, C, H, W, num_groups, specify_grid):
    """
    Test that a high-accuracy compute kernel config produces a higher PCC with torch
    than a lower-accuracy compute kernel config.
    """

    if device.core_grid.y == 7:
        pytest.skip()

    torch.manual_seed(0)
    input_shape = (N, C, H, W)
    grid_size = ttnn.CoreGrid(y=8, x=8)

    # Execute torch group_norm
    torch_input_tensor = torch.rand(input_shape, dtype=torch.float32)
    torch_output_tensor = torch.nn.functional.group_norm(torch_input_tensor, num_groups)
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    # Generate input mask
    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.y, ttnn.DataType.BFLOAT16)
    tt_input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    # Generate shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )

    # Helper function to execute group_norm for a given compute config
    def do_group_norm_for_config(compute_config):
        tt_input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
        tt_input_tensor = ttnn.from_torch(
            tt_input_tensor,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=sharded_mem_config,
        )

        tt_output_tensor = ttnn.group_norm(
            tt_input_tensor,
            num_groups=num_groups,
            input_mask=tt_input_mask_tensor,
            memory_config=sharded_mem_config,
            core_grid=grid_size if specify_grid else None,
            compute_kernel_config=compute_config,
        )
        tt_output_tensor_host = ttnn.from_device(tt_output_tensor)
        tt_output_tensor_host = ttnn.to_torch(tt_output_tensor_host)

        ttnn.deallocate(tt_input_tensor)
        ttnn.deallocate(tt_output_tensor)

        return tt_output_tensor_host

    # Execute low-accuracy groupnorm
    config_low = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=True,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    tt_output_low = do_group_norm_for_config(config_low)
    ref_f = torch_output_tensor.float()
    frobenius_low = (ref_f - tt_output_low.float()).norm() / (ref_f.norm() + 1e-8)

    # Execute high-accuracy groupnorm
    config_high = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    tt_output_high = do_group_norm_for_config(config_high)
    frobenius_high = (ref_f - tt_output_high.float()).norm() / (ref_f.norm() + 1e-8)

    # Verify that the higher-accuracy config is closer to torch
    assert (
        frobenius_high <= frobenius_low
    ), "High-accuracy config should have lower Frobenius error than low-accuracy config"


@pytest.mark.parametrize("N, C, H, W, num_groups, shard, eps, use_negative_mask", GROUP_NORM_OFT_PARAMS)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("specify_grid", [True])
@run_for_blackhole("blackhole specific tests")
def test_group_norm_oft(device, N, C, H, W, num_groups, shard, eps, use_negative_mask, specify_grid):
    assert C % num_groups == 0, "Number of channels must be divisible by number of groups"

    skip_if_not_blackhole_20_cores(device)
    compute_grid = device.compute_with_storage_grid_size()
    grid_size = ttnn.CoreGrid(y=compute_grid.y, x=compute_grid.x)
    # Generate torch tensor
    torch.manual_seed(0)
    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    # Execute torch group_norm
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias, eps=eps
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    # Generate input mask
    if shard == "HS":
        grid_x = grid_size.x * grid_size.y
        grid_y = 1
    else:
        grid_x = grid_size.x
        grid_y = grid_size.y
    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_y, ttnn.DataType.BFLOAT16)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)
    if use_negative_mask:
        input_nmask_tensor = ttnn.create_group_norm_input_negative_mask(C, num_groups, grid_y, ttnn.DataType.BFLOAT16)
        input_nmask_tensor = ttnn.to_device(input_nmask_tensor, device)
    else:
        input_nmask_tensor = None
    # Generate gamma/beta tensors
    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_y)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_y)

    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Generate shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = (H * W) // grid_x, C // grid_y
    if shard == "HS":
        shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
        sharded_mem_config = ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
        )
    elif shard == "BS":
        shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
        sharded_mem_config = ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
        )
    input_tensor = ttnn.to_memory_config(input_tensor, memory_config=sharded_mem_config)

    output_tensor = ttnn.group_norm(
        input_tensor,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        negative_mask=input_nmask_tensor,
        weight=gamma_t,
        bias=beta_t,
        memory_config=sharded_mem_config,
        core_grid=grid_size if specify_grid else None,
        epsilon=eps,
    )
    output_tensor = ttnn.to_torch(output_tensor)
    pcc_threshold = 0.9999
    rtol = 0.065
    atol = 0.065
    frobenius_threshold = 0.014
    assert_numeric_metrics(
        torch_output_tensor,
        output_tensor,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", NO_INPUT_MASK_SANITY_SHAPES)
@pytest.mark.parametrize("specify_grid", [True])
@pytest.mark.parametrize("use_welford", statistics_backend_values, ids=statistics_backend_ids)
def test_group_norm_no_input_mask(device, N, C, H, W, num_groups, use_welford, specify_grid):
    """
    Test that a group norm without an input mask produces the same result as torch.

    Exercises the writer-kernel mask-synthesis path on the sharded factory.
    """
    torch.manual_seed(0)
    input_shape = (N, C, H, W)
    grid_size = ttnn.CoreGrid(y=4, x=4)

    # Execute torch group_norm
    torch_input_tensor = torch.rand(input_shape, dtype=torch.float32)
    torch_output_tensor = torch.nn.functional.group_norm(torch_input_tensor, num_groups)
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    # Generate shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.x, C // grid_size.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )

    # Helper function to execute group_norm for a given compute config
    def do_group_norm_for_config(compute_config):
        tt_input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
        tt_input_tensor = ttnn.from_torch(
            tt_input_tensor,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=sharded_mem_config,
        )

        tt_output_tensor = ttnn.group_norm(
            tt_input_tensor,
            num_groups=num_groups,
            memory_config=sharded_mem_config,
            core_grid=grid_size if specify_grid else None,
            compute_kernel_config=compute_config,
            use_welford=use_welford,
        )
        tt_output_tensor_host = ttnn.from_device(tt_output_tensor)
        tt_output_tensor_host = ttnn.to_torch(tt_output_tensor_host)

        ttnn.deallocate(tt_input_tensor)
        ttnn.deallocate(tt_output_tensor)

        return tt_output_tensor_host

    # Execute low-accuracy groupnorm
    config_low = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=True,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    tt_output_low = do_group_norm_for_config(config_low)
    ref_f2 = torch_output_tensor.float()
    frobenius_low2 = (ref_f2 - tt_output_low.float()).norm() / (ref_f2.norm() + 1e-8)

    # Execute high-accuracy groupnorm
    config_high = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    tt_output_high = do_group_norm_for_config(config_high)
    frobenius_high2 = (ref_f2 - tt_output_high.float()).norm() / (ref_f2.norm() + 1e-8)

    assert_numeric_metrics(
        torch_output_tensor,
        tt_output_high,
        pcc_threshold=0.9999,
        rtol=0.065,
        atol=0.075,
        frobenius_threshold=0.015,
    )

    assert_numeric_metrics(
        torch_output_tensor,
        tt_output_low,
        pcc_threshold=0.999,
        rtol=0.15,
        atol=0.30,
        frobenius_threshold=0.12,
    )

    # Verify that the higher-accuracy config is closer to torch
    assert (
        frobenius_high2 <= frobenius_low2
    ), "High-accuracy config should have lower Frobenius error than low-accuracy config"


# The bf16 mask read path does not depend on the spatial size. Sanity runs a 32x32 input; the SDXL
# 128x128 input runs nightly (#62486).
BF16_NEGATIVE_MASK_SHAPES = [(1, 640, 32, 32, 32), (1, 640, 128, 128, 32)]
BF16_NEGATIVE_MASK_SANITY_SHAPES = [(1, 640, 32, 32, 32)]


@pytest.mark.merge_gate
@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE_SDXL_BG_N_MASK, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", BF16_NEGATIVE_MASK_SANITY_SHAPES)
def test_group_norm_bf16_negative_mask(device, N, C, H, W, num_groups):
    """
    Caller-supplied bf16 positive + negative masks on the sharded factory.
    The existing SDXL negative-mask coverage passes BFP8 masks, so this is the
    only exercise of the bf16 mask dtype through the writer's DRAM read path.
    """
    torch.manual_seed(0)
    grid_size = ttnn.CoreGrid(y=8, x=8)

    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)

    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    tt_input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    tt_input_tensor = ttnn.from_torch(
        tt_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.x, ttnn.DataType.BFLOAT16)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    input_negative_mask_tensor = ttnn.create_group_norm_input_negative_mask(
        C, num_groups, grid_size.x, ttnn.DataType.BFLOAT16
    )
    input_negative_mask_tensor = ttnn.to_device(input_negative_mask_tensor, device)

    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.x)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.x)

    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.y, C // grid_size.x
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    tt_input_tensor = ttnn.to_device(tt_input_tensor, device, memory_config=sharded_mem_config)

    tt_output_tensor = ttnn.group_norm(
        tt_input_tensor,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        negative_mask=input_negative_mask_tensor,
        memory_config=sharded_mem_config,
        core_grid=grid_size,
        weight=gamma_t,
        bias=beta_t,
    )
    ttnn.synchronize_device(device)

    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        tt_output_tensor,
        pcc_threshold=0.9999,
        rtol=0.065,
        atol=0.065,
        frobenius_threshold=0.016,
    )


@pytest.mark.parametrize("grid_y, grid_x", [(1, 1), (8, 8)], ids=["1_core", "8x8_cores"])
@pytest.mark.parametrize("rows_per_core", [32, 64, 96], ids=lambda r: f"rows_per_core={r}")
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_dest", "fp32_dest"])
def test_group_norm_negative_mask_short_shard(device, grid_y, grid_x, rows_per_core, fp32_dest_acc_en):
    """
    Height-sharded group_norm with a caller-supplied negative mask, where each core holds only 1-3
    tile rows. The negative-mask path rewrites the tilized input in place for every group, so a
    tile read back before its pack lands shows up here as output = reference + input.
    """
    if device.core_grid.y < grid_y or device.core_grid.x < grid_x:
        pytest.skip(f"device grid is smaller than {grid_x}x{grid_y}")
    torch.manual_seed(0)
    N, C, G = 1, 128, 8
    num_cores = grid_y * grid_x
    HW = rows_per_core * num_cores

    torch_input = torch.rand((N, C, 1, HW), dtype=torch.bfloat16)
    torch_output = torch.nn.functional.group_norm(torch_input.float(), G).permute(0, 2, 3, 1).reshape(N, 1, HW, C)

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    shard_spec = ttnn.ShardSpec(shard_grid, (N * HW // num_cores, C), ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    tt_input = ttnn.from_torch(
        torch_input.permute(0, 2, 3, 1).reshape(N, 1, HW, C),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=sharded_mem_config,
    )
    input_mask = ttnn.to_device(ttnn.create_group_norm_input_mask(C, G, 1, ttnn.bfloat8_b), device)
    negative_mask = ttnn.to_device(ttnn.create_group_norm_input_negative_mask(C, G, 1, ttnn.bfloat8_b), device)
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest_acc_en
    )

    tt_output = ttnn.group_norm(
        tt_input,
        num_groups=G,
        input_mask=input_mask,
        negative_mask=negative_mask,
        memory_config=sharded_mem_config,
        core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
        inplace=False,
        compute_kernel_config=compute_config,
    )
    tt_output = ttnn.to_torch(ttnn.from_device(tt_output)).float()

    # PCC alone misses the race: output = reference + input still correlates above 0.999.
    assert_numeric_metrics(
        torch_output, tt_output, pcc_threshold=0.999, rtol=0.05, atol=0.05, frobenius_threshold=0.025
    )


# Stays in sanity at full size (#62486): it is the only test that builds the writer's
# NEGATIVE_MASK_SYNTHESIZE branch. The op synthesizes the negative mask only when L1 is too tight for
# the normal layout, and the ballast below is sized for this 128x128 input, so the shape cannot shrink.
@pytest.mark.merge_gate
@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE_SDXL_BG_N_MASK, indirect=True)
@pytest.mark.parametrize("N, C, H, W, num_groups", [(1, 640, 128, 128, 32)])
def test_group_norm_auto_negative_mask_synthesis(device, N, C, H, W, num_groups):
    """
    Exercises NEGATIVE_MASK_SYNTHESIZE with no mask tensors passed at all. The L1 ballast
    below leaves the overlap as the only layout that fits, so the call completing is the
    proof that the op enabled it by itself. Compared against the caller-supplied bf16
    mask path for bit-equivalence.
    """
    torch.manual_seed(0)
    grid_size = ttnn.CoreGrid(y=8, x=8)

    torch_input_tensor = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)

    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_tensor, num_groups, weight=torch_weight, bias=torch_bias
    )
    torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)

    tt_input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    tt_input_tensor = ttnn.from_torch(
        tt_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    gamma = ttnn.create_group_norm_weight_bias_rm(torch_weight, C, grid_size.x)
    beta = ttnn.create_group_norm_weight_bias_rm(torch_bias, C, grid_size.x)
    gamma_t = ttnn.from_torch(
        gamma,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    beta_t = ttnn.from_torch(
        beta,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_shape = N * H * W // grid_size.y, C // grid_size.x
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    # Each path gets its own freshly uploaded copy of the identical input: the op writes
    # its output over the input's L1 shard, so reusing one device tensor would feed the
    # second run already-normalized data.
    tt_input_synth = ttnn.to_device(tt_input_tensor, device, memory_config=sharded_mem_config)

    # 64 KB/core: more than the margin by which the non-overlapping layout fits, less
    # than the ~385 KB the overlap frees. Held live across the call below.
    ballast_rows_per_core, ballast_cols_per_core = 64, 512
    ballast_shard = ttnn.ShardSpec(
        shard_grid, (ballast_rows_per_core, ballast_cols_per_core), ttnn.ShardOrientation.ROW_MAJOR
    )
    ballast = ttnn.from_torch(
        torch.zeros(
            (1, 1, ballast_rows_per_core * grid_size.y, ballast_cols_per_core * grid_size.x), dtype=torch.bfloat16
        ),
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, ballast_shard
        ),
    )

    tt_output_tensor = ttnn.group_norm(
        tt_input_synth,
        num_groups=num_groups,
        memory_config=sharded_mem_config,
        core_grid=grid_size,
        weight=gamma_t,
        bias=beta_t,
    )
    ttnn.synchronize_device(device)
    ttnn.deallocate(ballast)

    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)

    assert_numeric_metrics(
        torch_output_tensor,
        tt_output_tensor,
        pcc_threshold=0.9999,
        rtol=0.065,
        atol=0.065,
        frobenius_threshold=0.016,
    )

    # Holding tt_input_synth leaves two 320 KB/core shards across the second call,
    # which does not fit on Wormhole's L1.
    ttnn.deallocate(tt_input_synth)

    # The path this replaces: the same computation driven by caller-supplied bf16
    # positive and negative mask tensors read from DRAM. Run it from the identical
    # input and compare the two device outputs directly, since agreeing with torch
    # to within a tolerance does not by itself establish that the two paths agree
    # with each other.
    input_mask_tensor = ttnn.create_group_norm_input_mask(C, num_groups, grid_size.x, ttnn.DataType.BFLOAT16)
    input_mask_tensor = ttnn.to_device(input_mask_tensor, device)

    input_negative_mask_tensor = ttnn.create_group_norm_input_negative_mask(
        C, num_groups, grid_size.x, ttnn.DataType.BFLOAT16
    )
    input_negative_mask_tensor = ttnn.to_device(input_negative_mask_tensor, device)

    tt_input_supplied = ttnn.to_device(tt_input_tensor, device, memory_config=sharded_mem_config)

    tt_output_supplied_mask = ttnn.group_norm(
        tt_input_supplied,
        num_groups=num_groups,
        input_mask=input_mask_tensor,
        negative_mask=input_negative_mask_tensor,
        memory_config=sharded_mem_config,
        core_grid=grid_size,
        weight=gamma_t,
        bias=beta_t,
    )
    ttnn.synchronize_device(device)

    tt_output_supplied_mask = ttnn.from_device(tt_output_supplied_mask)
    tt_output_supplied_mask = ttnn.to_torch(tt_output_supplied_mask)

    assert torch.equal(tt_output_tensor, tt_output_supplied_mask), (
        "Synthesized masks must reproduce the caller-supplied bf16 mask path bit-exactly; "
        f"max abs difference {(tt_output_tensor.float() - tt_output_supplied_mask.float()).abs().max()}"
    )


@pytest.mark.parametrize("input_shape, num_groups, msg_pattern", NEGATIVE_TESTS_PARAMS)
def test_group_norm_negative_tests(
    input_shape,
    num_groups,
    msg_pattern,
    device,
    expect_error,
):
    input_tensor = ttnn.empty(input_shape, device=device)
    with expect_error(RuntimeError, msg_pattern):
        ttnn.group_norm(
            input_tensor,
            num_groups=num_groups,
            core_grid=ttnn.CoreGrid(y=1, x=1),
            inplace=False,
        )


@pytest.mark.parametrize("use_welford", [True, False])
@pytest.mark.parametrize("tile_shape", [(16, 32), (32, 16)])
def test_group_norm_rejects_off_default_tile(device, use_welford, tile_shape, expect_error):
    input_tensor = ttnn.from_torch(
        torch.randn((1, 1, 32, 64), dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile(tile_shape),
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    with expect_error(RuntimeError, "GroupNorm TILE input requires tile shape 32x32"):
        ttnn.group_norm(
            input_tensor,
            num_groups=2,
            core_grid=ttnn.CoreGrid(y=1, x=1),
            inplace=False,
            use_welford=use_welford,
        )


def test_group_norm_rejects_non_tile_aligned_spatial(device, expect_error):
    # group_norm reduces over the flattened spatial dimension (N*H*W) in 32-row
    # tiles, so that dimension must be a whole number of tiles -- otherwise the
    # trailing partial tile would be silently dropped from the mean/variance,
    # producing wrong results. Here N*H*W = 16, which is not a multiple of 32.
    #
    # A TILE input cannot exercise this (TILE pads the row dim up to 32), and a
    # ROW_MAJOR interleaved input is rejected earlier as unsupported on the
    # non-sharded path. A sharded input keeps the unpadded row dim and reaches the
    # invariant check, so use that to cover it.
    C, HW, num_groups = 320, 16, 32
    torch_input_tensor = torch.rand((1, 1, HW, C), dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    shard_spec = ttnn.ShardSpec(shard_grid, (HW, C), ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, memory_config=sharded_mem_config)

    with expect_error(RuntimeError, "must be divisible by the tile size"):
        ttnn.group_norm(
            input_tensor,
            num_groups=num_groups,
            memory_config=sharded_mem_config,
            core_grid=ttnn.CoreGrid(y=1, x=1),
        )


def test_group_norm_rejects_per_sample_non_tile_aligned_spatial(device, expect_error):
    # Scope boundary for #50682, which only engages for TILE inputs with logical_shape[2] <
    # padded_shape[2]. The N*H*W check above misses a PER-SAMPLE H*W that is not a whole number of
    # tiles -- N=2, H*W=80 gives N*H*W=160, a multiple of 32 -- so the device op's own H*W check is
    # what rejects it, and such shapes fail loudly rather than reducing over a partial tile.
    N, C, HW, num_groups = 2, 320, 80, 32
    assert (N * HW) % 32 == 0, "N*H*W must look aligned, so only the per-sample check can reject"
    assert HW % 32 != 0, "per-sample H*W must not be tile-aligned"

    torch_input_tensor = torch.rand((N, 1, HW, C), dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    shard_spec = ttnn.ShardSpec(shard_grid, (N * HW, C), ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, memory_config=sharded_mem_config)

    with expect_error(RuntimeError, "must be a multiple of the tile height"):
        ttnn.group_norm(
            input_tensor,
            num_groups=num_groups,
            memory_config=sharded_mem_config,
            core_grid=ttnn.CoreGrid(y=1, x=1),
        )


def test_group_norm_rejects_tile_input_with_inplace(device, expect_error):
    # Scope boundary, same argument as negative_mask above: inplace is only
    # allowed for ROW_MAJOR inputs, and a ROW_MAJOR tensor has padded_shape[2] == logical_shape[2],
    # so inplace and the tile-padding correction can never be active at the same time. Note the
    # binding defaults inplace to True, which is why every TILE-input test passes inplace=False.
    C, HW, num_groups = 320, 128, 32
    input_tensor = ttnn.from_torch(
        torch.rand((1, 1, HW, C), dtype=torch.bfloat16),
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    with expect_error(RuntimeError, "Tile layout requires non-inplace tensors"):
        ttnn.group_norm(input_tensor, num_groups=num_groups, inplace=True)


@pytest.mark.parametrize("input_type", ["tile", "row_major", "row_major_sharded"])
@pytest.mark.parametrize("C, num_groups", [(4, 1), (40, 5)])
def test_group_norm_channels_not_multiple_of_32(device, input_type, C, num_groups):
    if input_type == "row_major" and not is_wormhole_b0():
        pytest.skip("interleaved ROW_MAJOR group_norm is Wormhole-only, see #52279")
    torch.manual_seed(0)
    x = torch.randn(1, 1, 1024, C, dtype=torch.bfloat16)

    if input_type == "row_major":
        tt_x = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        out = ttnn.group_norm(tt_x, num_groups=num_groups, inplace=False)
    elif input_type == "tile":
        tt_x = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.group_norm(tt_x, num_groups=num_groups, inplace=False)
    else:
        core_grid = ttnn.CoreGrid(y=1, x=8)
        sharded = ttnn.create_sharded_memory_config(
            (1024 // 8, C), core_grid, ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
        )
        tt_x = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded)
        out = ttnn.group_norm(tt_x, num_groups=num_groups, memory_config=sharded, core_grid=core_grid, inplace=False)

    expected = torch.nn.functional.group_norm(x.float().permute(0, 3, 1, 2), num_groups).permute(0, 2, 3, 1)
    assert_numeric_metrics(
        expected, ttnn.to_torch(out).float(), pcc_threshold=0.999, rtol=0.02, atol=0.06, frobenius_threshold=0.015
    )


@pytest.mark.parametrize("use_mask", [False, True], ids=["no_mask", "mask"])
@pytest.mark.parametrize("use_welford", [False, True], ids=["tile_reduction", "welford"])
@pytest.mark.parametrize(
    "N, C, num_groups",
    [
        (1, 40, 5),  # group size 8 divides the tile: padded 64 splits into 2 slices of 32
        (1, 72, 9),  # 3 slices
        (1, 100, 25),  # group size 4, 4 slices, the last slice has padding-only groups
        (1, 168, 7),  # group size 24: slices of 96 hold 4 whole groups
        (1, 48, 3),
        (2, 40, 5),  # batch 2
    ],
)
def test_group_norm_tile_non_aligned_channels_dram_params(device, N, C, num_groups, use_welford, use_mask):
    # Gamma/beta/mask come from the public helper, as a model would build them. Each group gets its own
    # scale and offset so that mixing groups, or counting tile padding, changes the numbers.
    torch.manual_seed(0)
    HW = 1024
    x = torch.randn(N, C, HW, 1)
    group_size = C // num_groups
    for g in range(num_groups):
        x[:, g * group_size : (g + 1) * group_size] = x[:, g * group_size : (g + 1) * group_size] * (g + 1) + 2 * g
    gamma = torch.rand(C) + 0.5
    beta = torch.randn(C)
    expected = torch.nn.functional.group_norm(x, num_groups, weight=gamma, bias=beta, eps=1e-5)
    expected = expected.permute(0, 2, 3, 1).reshape(N, 1, HW, C)

    [gamma_t, beta_t], mask_t = ttnn.dram_group_norm_params_from_torch(
        [gamma, beta], C, num_groups, device, core_grid=device.core_grid
    )
    tt_x = ttnn.from_torch(
        x.permute(0, 2, 3, 1).reshape(N, 1, HW, C),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.group_norm(
        tt_x,
        num_groups=num_groups,
        weight=gamma_t,
        bias=beta_t,
        input_mask=mask_t if use_mask else None,
        inplace=False,
        use_welford=use_welford,
    )
    out = ttnn.to_torch(ttnn.from_device(out)).float()
    assert out.shape == expected.shape
    assert (out - expected.float()).abs().max().item() < 0.15


@pytest.mark.parametrize(
    "C, num_groups",
    [
        (120, 8),  # groups of 15 straddle tile edges
        (100, 5),  # groups of 20: no slice of the padded 128 is whole tiles and whole groups
        (48, 16),  # groups of 3
    ],
)
def test_group_norm_rejects_tile_non_aligned_groups_straddling_tiles(device, C, num_groups, expect_error):
    # Interleaved TILE input whose groups cannot be split across cores is rejected until #40280.
    x = torch.randn(1, 1, 1024, C, dtype=torch.bfloat16)
    tt_x = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    with expect_error(RuntimeError, "straddle tile edges"):
        ttnn.group_norm(tt_x, num_groups=num_groups, inplace=False)


def test_group_norm_rejects_host_input_mask(device, expect_error):
    # TILE layout: a ROW_MAJOR interleaved input is rejected earlier (it is unsupported
    # on the non-sharded path), which would pre-empt the host-input-mask check this test
    # targets.
    input_tensor = ttnn.empty((1, 1, 32, 320), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    input_mask = ttnn.create_group_norm_input_mask(320, 32, 1, ttnn.DataType.BFLOAT16)

    with expect_error(RuntimeError, "Input mask must be on device"):
        ttnn.group_norm(
            input_tensor,
            num_groups=32,
            input_mask=input_mask,
            core_grid=ttnn.CoreGrid(y=1, x=1),
            inplace=False,
        )


def test_group_norm_rejects_host_negative_mask(device, expect_error):
    grid_size = ttnn.CoreGrid(y=1, x=1)
    torch_input_tensor = torch.rand((1, 320, 32, 32), dtype=torch.bfloat16)
    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(1, 1, 32 * 32, 320)
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    input_mask = ttnn.create_group_norm_input_mask(320, 32, grid_size.x, ttnn.DataType.BFLOAT16)
    input_mask = ttnn.to_device(input_mask, device)
    negative_mask = ttnn.create_group_norm_input_negative_mask(320, 32, grid_size.x, ttnn.DataType.BFLOAT16)

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    shard_spec = ttnn.ShardSpec(shard_grid, (32 * 32, 320), ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.to_memory_config(input_tensor, memory_config=sharded_mem_config)

    with expect_error(RuntimeError, "Negative mask must be on device"):
        ttnn.group_norm(
            input_tensor,
            num_groups=32,
            input_mask=input_mask,
            negative_mask=negative_mask,
            memory_config=sharded_mem_config,
            core_grid=grid_size,
        )


def _block_sharded_320ch_input(device, grid_size, layout, spatial=32):
    # Single core, so `spatial` sets how much L1 the program needs. The default is too big
    # to fit; pass a smaller one when the op is expected to run to completion.
    hw = spatial * spatial
    torch_input_tensor = torch.rand((1, 320, spatial, spatial), dtype=torch.bfloat16)
    input_tensor = torch_input_tensor.permute(0, 2, 3, 1).view(1, 1, hw, 320)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    shard_spec = ttnn.ShardSpec(shard_grid, (hw, 320), ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    input_tensor = ttnn.from_torch(
        input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=layout,
        device=device,
        memory_config=sharded_mem_config,
    )
    return torch_input_tensor, input_tensor, sharded_mem_config


def test_group_norm_rejects_negative_mask_with_welford(device, expect_error):
    # Only a caller-supplied negative mask can reach the Welford kernels; the op's own
    # decision declines for use_welford=True.
    grid_size = ttnn.CoreGrid(y=1, x=1)
    _, input_tensor, sharded_mem_config = _block_sharded_320ch_input(device, grid_size, ttnn.ROW_MAJOR_LAYOUT)

    input_mask = ttnn.to_device(ttnn.create_group_norm_input_mask(320, 32, grid_size.x, ttnn.DataType.BFLOAT16), device)
    negative_mask = ttnn.to_device(
        ttnn.create_group_norm_input_negative_mask(320, 32, grid_size.x, ttnn.DataType.BFLOAT16), device
    )
    with expect_error(RuntimeError, "Negative mask is not supported with use_welford=True"):
        ttnn.group_norm(
            input_tensor,
            num_groups=32,
            input_mask=input_mask,
            negative_mask=negative_mask,
            memory_config=sharded_mem_config,
            core_grid=grid_size,
            use_welford=True,
        )


def test_group_norm_tile_layout_declines_negative_mask(device):
    # A TILE input has no negative-mask code path, so the op must decline the overlap.
    # Guards the layout check in needs_negative_mask_overlap.
    grid_size = ttnn.CoreGrid(y=1, x=1)
    torch.manual_seed(0)
    torch_input, input_tensor, sharded_mem_config = _block_sharded_320ch_input(
        device, grid_size, ttnn.TILE_LAYOUT, spatial=8
    )

    output = ttnn.group_norm(
        input_tensor,
        num_groups=32,
        memory_config=sharded_mem_config,
        core_grid=grid_size,
        inplace=False,
    )
    ttnn.synchronize_device(device)
    assert output.layout == ttnn.TILE_LAYOUT

    torch_output = torch.nn.functional.group_norm(torch_input, 32)
    torch_output = torch_output.permute(0, 2, 3, 1).view(1, 1, 8 * 8, 320)
    assert_numeric_metrics(
        torch_output,
        ttnn.to_torch(ttnn.from_device(output)),
        pcc_threshold=0.9999,
        rtol=0.065,
        atol=0.065,
        frobenius_threshold=0.016,
    )


@pytest.mark.parametrize("N, C, H, W, num_groups", DRAM_GRID_SIZE_SHAPES)
@pytest.mark.parametrize("specify_grid", [True])
def test_group_norm_dram_grid_size(device, N, C, H, W, num_groups, specify_grid):
    """Use determine_expected_group_norm_dram_grid_size to pick a grid, then
    run DRAM-interleaved group norm and compare against torch."""
    torch.manual_seed(0)

    grid_size = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device,
        num_channels=C,
        num_groups=num_groups,
        input_nhw=N * H * W,
    )

    torch_input = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)

    torch_output = torch.nn.functional.group_norm(torch_input, num_groups, weight=torch_weight, bias=torch_bias)
    torch_output = torch_output.permute(0, 2, 3, 1).view(N, 1, H * W, C)

    [gamma_t, beta_t], input_mask = ttnn.dram_group_norm_params_from_torch(
        [torch_weight.float(), torch_bias.float()],
        C,
        num_groups,
        device,
        core_grid=grid_size,
        return_mask=True,
    )

    tt_input = torch_input.permute(0, 2, 3, 1).view(N, 1, H * W, C)
    tt_input = ttnn.from_torch(
        tt_input,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_input = ttnn.fill_implicit_tile_padding(tt_input, TEST_PADDING_VALUE)

    tt_output = ttnn.group_norm(
        tt_input,
        num_groups=num_groups,
        input_mask=input_mask,
        weight=gamma_t,
        bias=beta_t,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        core_grid=grid_size if specify_grid else None,
        inplace=False,
        num_out_blocks=1 if specify_grid else None,
        use_welford=True,
    )

    tt_output = ttnn.from_device(tt_output)
    tt_output = ttnn.to_torch(tt_output)

    pcc_threshold = 0.99975
    rtol = 0.14
    atol = 0.085
    frobenius_threshold = 0.02
    assert_numeric_metrics(
        torch_output,
        tt_output,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize("N, C, H, W, num_groups", OPTIONAL_WEIGHT_BIAS_SHAPES)
@pytest.mark.parametrize("use_welford", statistics_backend_values, ids=statistics_backend_ids)
@pytest.mark.parametrize(
    "has_weight, has_bias", OPTIONAL_WEIGHT_BIAS_AFFINE_PARAMS, ids=OPTIONAL_WEIGHT_BIAS_AFFINE_IDS
)
@pytest.mark.parametrize("specify_grid", [True])
def test_group_norm_optional_weight_bias(
    device, N, C, H, W, num_groups, use_welford, has_weight, has_bias, specify_grid
):
    """Verify group_norm with all optional weight/bias combinations for both statistics backends."""
    torch.manual_seed(0)

    grid_size = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device,
        num_channels=C,
        num_groups=num_groups,
        input_nhw=N * H * W,
    )

    num_virtual_cols = ttnn.operations.normalization.dram_group_norm_virtual_columns(grid_size, C, num_groups)
    input_mask = ttnn.create_group_norm_input_mask(C, num_groups, num_virtual_cols, ttnn.bfloat16)
    input_mask = ttnn.to_device(input_mask, device)

    torch_input = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16) if has_weight else None
    torch_bias = torch.rand((C,), dtype=torch.bfloat16) if has_bias else None
    epsilon = 1e-5

    torch_output = torch.nn.functional.group_norm(
        torch_input.float(),
        num_groups,
        weight=torch_weight.float() if torch_weight is not None else None,
        bias=torch_bias.float() if torch_bias is not None else None,
        eps=epsilon,
    )
    torch_output = torch_output.to(torch.bfloat16)
    torch_output = torch_output.permute(0, 2, 3, 1).view(N, 1, H * W, C)

    gamma_t, beta_t = None, None
    if has_weight or has_bias:
        params_list = []
        if has_weight:
            params_list.append(torch_weight.float())
        if has_bias:
            params_list.append(torch_bias.float())

        tt_params = ttnn.dram_group_norm_params_from_torch(
            params_list if len(params_list) > 1 else params_list[0],
            C,
            num_groups,
            device,
            core_grid=grid_size,
            return_mask=False,
        )
        if has_weight and has_bias:
            gamma_t, beta_t = tt_params
        elif has_weight:
            gamma_t = tt_params
        else:
            beta_t = tt_params

    tt_input = torch_input.permute(0, 2, 3, 1).view(N, 1, H * W, C)
    tt_input = ttnn.from_torch(
        tt_input,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    tt_output = ttnn.group_norm(
        tt_input,
        num_groups=num_groups,
        epsilon=epsilon,
        input_mask=input_mask,
        weight=gamma_t,
        bias=beta_t,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        core_grid=grid_size if specify_grid else None,
        inplace=False,
        use_welford=use_welford,
    )

    tt_output = ttnn.from_device(tt_output)
    tt_output = ttnn.to_torch(tt_output)

    if use_welford:
        pcc_threshold = 0.99
        rtol = 0.14
        atol = 0.3
        if specify_grid:
            frobenius_threshold = 0.06
        else:
            # Automatically chosen grid results in a slightly higher overall error.
            frobenius_threshold = 0.065
    else:
        pcc_threshold = 0.9999
        rtol = 0.065
        atol = 0.065
        frobenius_threshold = 0.016
    assert_numeric_metrics(
        torch_output,
        tt_output,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


def _gn_sharded_config_id(use_welford, layout, in_dtype, gb_dtype):
    return "-".join(
        [
            "two_pass" if use_welford else "tile_reduction",
            "tile" if layout == ttnn.TILE_LAYOUT else "row_major",
            "fp32" if in_dtype == ttnn.float32 else "bf16",
            "gb_fp32" if gb_dtype == ttnn.float32 else "gb_bf16",
        ]
    )


# (use_welford, layout, in_dtype, gb_dtype): all 16 combinations.
GN_SHARDED_CONFIGS = [
    (use_welford, layout, in_dtype, gb_dtype)
    for use_welford in (True, False)
    for layout in (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT)
    for in_dtype in (ttnn.float32, ttnn.bfloat16)
    for gb_dtype in (ttnn.bfloat16, ttnn.float32)
]


def _gn_sharded_case_id(shape, config):
    N, C, H, W, num_groups, grid_y, grid_x = shape
    return (
        f"{_gn_sharded_config_id(*config)}-N={N}-C={C}-H={H}-W={W}-num_groups={num_groups}"
        f"-grid_y={grid_y}-grid_x={grid_x}"
    )


def _gn_sharded_case_in_sanity(shape_index, config):
    use_welford, layout, in_dtype, gb_dtype = config
    flips = use_welford + (layout == ttnn.TILE_LAYOUT) + (in_dtype == ttnn.float32) + (gb_dtype == ttnn.float32)
    return (shape_index + flips) % 2 == 0


# Every (shape, config) pair: 8 shapes x 16 configs. Sanity runs half of them (#62486). Each shape runs
# every statistics backend x layout x input dtype once, and the gamma/beta dtype each one gets flips from
# one shape to the next. So all 16 configs still run in sanity, each on 4 of the 8 shapes. That includes
# every mixed input/gamma-beta dtype pair, the only case where the gamma multiply and beta add take
# operands of two formats; the gamma/beta dtype also sets the gamma/beta CB format and the writer's
# gamma/beta stick size. The other half runs nightly.
GN_SHARDED_CASES = [(shape, config) for shape in GN_SHARDED_SHAPES for config in GN_SHARDED_CONFIGS]
GN_SHARDED_SANITY_CASES = [
    (shape, config)
    for i, shape in enumerate(GN_SHARDED_SHAPES)
    for config in GN_SHARDED_CONFIGS
    if _gn_sharded_case_in_sanity(i, config)
]


@pytest.mark.parametrize(
    "use_welford, layout, in_dtype, gb_dtype, N, C, H, W, num_groups, grid_y, grid_x",
    [(*config, *shape) for shape, config in GN_SHARDED_SANITY_CASES],
    ids=[_gn_sharded_case_id(shape, config) for shape, config in GN_SHARDED_SANITY_CASES],
)
def test_group_norm_sharded_all_config(
    device, use_welford, layout, in_dtype, gb_dtype, N, C, H, W, num_groups, grid_y, grid_x
):
    # Cover the two-pass and tile-reduction paths across the fp32/bf16 input x fp32/bf16 gamma-beta
    # matrix. Sharded GroupNorm supports ROW_MAJOR and TILE layouts on both paths.
    grid = ttnn.CoreGrid(y=grid_y, x=grid_x)
    torch.manual_seed(0)
    x = torch.rand((N, C, H, W), dtype=torch.float32)
    w = torch.rand((C,), dtype=torch.float32)
    b = torch.rand((C,), dtype=torch.float32)
    ref = torch.nn.functional.group_norm(x, num_groups, weight=w, bias=b).permute(0, 2, 3, 1).view(N, 1, W * H, C)

    ck = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,  # Required for FP32 accumulation in either statistics backend.
        packer_l1_acc=False,
    )

    xt = x.permute(0, 2, 3, 1).view(N, 1, W * H, C)
    xt = ttnn.from_torch(xt, dtype=in_dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    mask = ttnn.to_device(ttnn.create_group_norm_input_mask(C, num_groups, grid.y, ttnn.DataType.BFLOAT8_B), device)
    gamma = ttnn.create_group_norm_weight_bias_rm(w, C, grid.y)
    beta = ttnn.create_group_norm_weight_bias_rm(b, C, grid.y)
    gt = ttnn.from_torch(
        gamma, dtype=gb_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    bt = ttnn.from_torch(
        beta, dtype=gb_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    shard_shape = N * H * W // grid.x, C // grid.y
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
    tensor_memory_layout = (
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED if grid.y == 1 else ttnn.types.TensorMemoryLayout.BLOCK_SHARDED
    )
    mem = ttnn.MemoryConfig(tensor_memory_layout, ttnn.types.BufferType.L1, shard_spec)
    xt = ttnn.to_memory_config(xt, mem)

    out = ttnn.group_norm(
        xt,
        num_groups=num_groups,
        input_mask=mask,
        weight=gt,
        bias=bt,
        memory_config=mem,
        core_grid=grid,
        dtype=in_dtype,
        compute_kernel_config=ck,
        use_welford=use_welford,
        output_layout=layout,
        inplace=(layout == ttnn.ROW_MAJOR_LAYOUT),  # in-place only valid for sharded ROW_MAJOR
    )
    out = (
        ttnn.to_torch(ttnn.from_device(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG))).float().reshape(ref.shape)
    )

    # Thresholds branch on the reduction path and the input dtype (bf16 input is the dominant error
    # source); each bound sits ~1.4x above the worst observed value across the shape/gamma-beta/layout matrix.
    if use_welford:
        if in_dtype == ttnn.bfloat16:
            pcc_threshold, rtol, atol, frobenius_threshold = 0.999, 0.01, 0.06, 0.015
        else:
            pcc_threshold, rtol, atol, frobenius_threshold = 0.999, 0.008, 0.02, 0.004
    else:
        if in_dtype == ttnn.bfloat16:
            pcc_threshold, rtol, atol, frobenius_threshold = 0.999, 0.01, 0.09, 0.035
        else:
            pcc_threshold, rtol, atol, frobenius_threshold = 0.999, 0.008, 0.08, 0.035
    assert_numeric_metrics(
        ref,
        out,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize(
    # 1.0 is the exp() case, and the worst case for the back-correction this replaced (it drove the
    # variance negative there, and rsqrt to 786430).
    "padding_value",
    [7.0, 1.0, -3.5, 0.5],
)
@pytest.mark.parametrize(
    # grid_x is the M split. With grid_x=2 the batch spans two cores and only the second holds the
    # padding row-tile; with grid_x=1 every core holds its own batch tail.
    "grid_y, grid_x",
    [(2, 1), (2, 2), (2, 4), (4, 2)],
)
@pytest.mark.parametrize(
    # How the {0,1} column selector reaches the kernel, for each way group_norm accepts it:
    #   "doubled"     -- caller ships both mask sets (create_group_norm_input_mask with
    #                    rows_in_last_tile).
    #   "single_set"  -- caller ships the column selector only.
    #   "synthesized" -- no mask at all; the writer builds one row-0-only selector set directly
    #                    in L1, and compute composes the row-masked final row-tile on device.
    "mask_mode",
    ["doubled", "single_set", "synthesized"],
)
def test_group_norm_sharded_dirty_padding(device, grid_y, grid_x, padding_value, mask_mode):
    # Mirror of test_group_norm_non_tile_aligned_garbage_padding_DRAM for the BLOCK-SHARDED path:
    # supply non-zero tile padding and require the result to be independent of it.
    #
    # A host-side zero-fill of the input only worked interleaved, since fill_implicit_tile_padding
    # corrupts a block-sharded tensor whose padding tail sits on the last M-core. In-kernel masking
    # never touches the input, so it covers block-sharded too.
    if device.core_grid.x < grid_x or device.core_grid.y < grid_y:
        pytest.skip(f"device grid too small for {grid_x}x{grid_y}")

    torch.manual_seed(0)
    N, C, HW, G, padded = 1, 256, 100, 32, 128
    grid_size = ttnn.CoreGrid(y=grid_y, x=grid_x)

    real = torch.rand((N, 1, HW, C), dtype=torch.bfloat16)
    ref = torch.nn.functional.group_norm(real.view(N, HW, C).permute(0, 2, 1).reshape(N, C, 1, HW).float(), G)
    ref = ref.permute(0, 2, 3, 1).reshape(N, 1, HW, C)

    buf = torch.zeros((N, 1, padded, C), dtype=torch.bfloat16)
    buf[:, :, :HW, :] = real
    buf[:, :, HW:, :] = padding_value  # dirty padding, as reshape / slice / exp would leave

    tt = ttnn.from_torch(
        buf, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt = ttnn.reshape(tt, ttnn.Shape([N, 1, HW, C]), ttnn.Shape([N, 1, padded, C]))

    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_spec = ttnn.ShardSpec(shard_grid, (padded // grid_size.x, C // grid_size.y), ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    tt = ttnn.to_memory_config(tt, sharded_mem_config)

    if mask_mode == "synthesized":
        mask = None
    else:
        mask = ttnn.to_device(
            ttnn.create_group_norm_input_mask(
                C,
                G,
                grid_size.y,
                ttnn.DataType.BFLOAT8_B,
                rows_in_last_tile=(HW % 32) if mask_mode == "doubled" else 0,
            ),
            device,
        )
    out = ttnn.group_norm(
        tt,
        num_groups=G,
        input_mask=mask,
        memory_config=sharded_mem_config,
        core_grid=grid_size,
        inplace=False,
    )
    out = ttnn.to_torch(ttnn.from_device(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG))).float()[:, :, :HW, :]

    max_abs_err = (out - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([out.flatten(), ref.flatten()]))[0, 1].item()
    logger.info(
        f"block-sharded dirty padding grid={grid_x}x{grid_y} padding={padding_value} "
        f"mask_mode={mask_mode}: max_abs_err={max_abs_err} pcc={pcc}"
    )
    assert max_abs_err < 0.08, (
        f"max abs error {max_abs_err} with tile padding = {padding_value} on a {grid_x}x{grid_y} "
        f"block-sharded grid; group_norm must be independent of its padding (see #52685)"
    )
    assert pcc > 0.999, f"pcc {pcc} with tile padding = {padding_value} (see #52685)"


# Group sizes that are a WHOLE number of tiles. On grid_y=8, C=1024 gives 128 channels
# (4 tiles) per core:
#   G=32 -> group 32 ch = 1 tile   (block_wt == 1)
#   G=16 -> group 64 ch = 2 tiles  (block_wt == 2)
#   G=64 -> group 16 ch, sub-tile  (control, matches the regime already covered)
TILE_ALIGNED_GROUP_CASES = [(1024, 32, True), (1024, 16, True), (1024, 64, False)]
TILE_ALIGNED_GROUP_IDS = ["blockwt1", "blockwt2", "subtile_control"]
# The padding value is only the data written into the padding rows; any value that leaks shows up as
# error. Sanity runs one value, the other runs nightly (#62486).
TILE_ALIGNED_GROUPS_PADDING_VALUES = [7.0, -3.5]
TILE_ALIGNED_GROUPS_SANITY_PADDING_VALUES = [7.0]


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("padding_value", TILE_ALIGNED_GROUPS_SANITY_PADDING_VALUES)
@pytest.mark.parametrize("grid_x", [1, 2, 4])
@pytest.mark.parametrize("C, G, whole_tile_groups", TILE_ALIGNED_GROUP_CASES, ids=TILE_ALIGNED_GROUP_IDS)
@pytest.mark.parametrize("mask_mode", ["doubled", "single_set", "synthesized"])
def test_group_norm_sharded_dirty_padding_tile_aligned_groups(
    device, grid_x, C, G, whole_tile_groups, padding_value, mask_mode
):
    # Same contract as test_group_norm_sharded_dirty_padding -- the result must not depend on what
    # sits in the tile padding -- but at group sizes that are a whole number of tiles, where the
    # per-group column selector is all-ones and only the composed row exclusion does any work.
    grid_y = 8
    if device.core_grid.x < grid_x or device.core_grid.y < grid_y:
        pytest.skip(f"device grid too small for {grid_x}x{grid_y}")

    torch.manual_seed(0)
    N, HW, padded = 1, 100, 128
    assert (padded // 32) % grid_x == 0, "padded H*W tiles must split evenly across the M cores"
    grid_size = ttnn.CoreGrid(y=grid_y, x=grid_x)

    real = torch.rand((N, 1, HW, C), dtype=torch.bfloat16)
    ref = torch.nn.functional.group_norm(real.view(N, HW, C).permute(0, 2, 1).reshape(N, C, 1, HW).float(), G)
    ref = ref.permute(0, 2, 3, 1).reshape(N, 1, HW, C)

    buf = torch.zeros((N, 1, padded, C), dtype=torch.bfloat16)
    buf[:, :, :HW, :] = real
    buf[:, :, HW:, :] = padding_value

    tt = ttnn.from_torch(
        buf, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt = ttnn.reshape(tt, ttnn.Shape([N, 1, HW, C]), ttnn.Shape([N, 1, padded, C]))

    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_spec = ttnn.ShardSpec(shard_grid, (padded // grid_size.x, C // grid_size.y), ttnn.ShardOrientation.COL_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    tt = ttnn.to_memory_config(tt, sharded_mem_config)

    if mask_mode == "synthesized":
        mask = None
    else:
        mask = ttnn.to_device(
            ttnn.create_group_norm_input_mask(
                C,
                G,
                grid_size.y,
                ttnn.DataType.BFLOAT8_B,
                rows_in_last_tile=(HW % 32) if mask_mode == "doubled" else 0,
            ),
            device,
        )
    out = ttnn.group_norm(
        tt,
        num_groups=G,
        input_mask=mask,
        memory_config=sharded_mem_config,
        core_grid=grid_size,
        inplace=False,
    )
    out = ttnn.to_torch(ttnn.from_device(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG))).float()[:, :, :HW, :]

    max_abs_err = (out - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([out.flatten(), ref.flatten()]))[0, 1].item()
    logger.info(
        f"whole-tile groups={whole_tile_groups} C={C} G={G} grid={grid_x}x{grid_y} "
        f"padding={padding_value} mask_mode={mask_mode}: max_abs_err={max_abs_err} pcc={pcc}"
    )
    assert max_abs_err < 0.08, (
        f"max abs error {max_abs_err} with tile padding = {padding_value} at C={C} G={G} "
        f"(whole-tile groups={whole_tile_groups}); the composed row mask must still apply"
    )
    assert pcc > 0.999, f"pcc {pcc} at C={C} G={G} with tile padding = {padding_value}"


# Grid for the fp32 accuracy tests below (wide groups with fp32 DEST, FLOAT32 input with narrow groups, and the user
# compute_kernel_config's fp32_dest_acc_en). 4x4 fits the smaller worker grids some devices have, such as the 5x4
# Blackhole configuration and the harvested Wormhole n300 board (7x8, or 8x7 with dispatch on a row), and still reaches
# both the mcast and no-mcast factories. skip_if_grid_too_small skips the tests on any smaller grid.
SMALL_DEVICE_GRID = ttnn.CoreGrid(y=4, x=4)


def skip_if_grid_too_small(device, grid):
    if device.core_grid.x < grid.x or device.core_grid.y < grid.y:
        pytest.skip(f"device grid too small for {grid.x}x{grid.y}")


# The interleaved factories used to pick channel subblocks of up to 8 tiles. The statistics loops fill a whole
# subblock in one DEST acquire, and an fp32 DEST in half-sync mode only holds 4 tiles, so groups of 5 or more
# channel tiles got wrong statistics. The sharded factory already caps the subblock at 4 in that case.
@pytest.mark.parametrize("C", [512, 640, 768, 1024], ids=["4_tiles", "5_tiles", "6_tiles", "8_tiles"])
@pytest.mark.parametrize(
    "dtype, fp32_dest_acc_en",
    [(ttnn.float32, True), (ttnn.bfloat16, True), (ttnn.bfloat16, False)],
    ids=["fp32", "bf16_fp32_dest", "bf16"],
)
@pytest.mark.parametrize("dst_full_sync_en", [False, True], ids=["half_sync", "full_sync"])
# On the 4x4 grid each group gets one core column (4 virtual rows). One sample takes the mcast factory; four samples
# fill all virtual rows, which selects the no-mcast factory. HW keeps 2 (mcast) and 4 (no-mcast) tile rows per core:
# more rows per core overflow L1 for fp32 at 8 channel tiles and push the bf16 DEST error past the tolerance.
@pytest.mark.parametrize("N, HW", [(1, 256), (4, 128)], ids=["mcast", "no_mcast"])
def test_group_norm_interleaved_wide_groups_fp32_dest(device, C, dtype, fp32_dest_acc_en, dst_full_sync_en, N, HW):
    torch.manual_seed(0)
    G = 4
    grid = SMALL_DEVICE_GRID
    skip_if_grid_too_small(device, grid)
    x = torch.randn(N, 1, HW, C)
    if dtype == ttnn.bfloat16:
        x = x.bfloat16().float()
    ref = torch.nn.functional.group_norm(x.double().permute(0, 3, 1, 2), G, eps=1e-5).permute(0, 2, 3, 1)

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        # HiFi4 with fp32_dest_acc_en is avoided on Wormhole (#38306).
        math_fidelity=ttnn.MathFidelity.HiFi3 if is_wormhole_b0() else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32_dest_acc_en,
        dst_full_sync_en=dst_full_sync_en,
    )
    tt_input = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = ttnn.group_norm(
        tt_input,
        num_groups=G,
        epsilon=1e-5,
        core_grid=grid,
        inplace=False,
        compute_kernel_config=compute_kernel_config,
    )
    out = ttnn.to_torch(tt_output).double()

    max_abs_err = (out - ref).abs().max().item()
    tolerance = 0.03 if dtype == ttnn.float32 else 0.08
    assert max_abs_err < tolerance, f"max abs error {max_abs_err} at C={C} ({C // G // 32} channel tiles per group)"


# Mean abs error bound for FLOAT32 input with groups narrower than a tile: between the fixed error and the error
# when SrcB truncated those groups to bf16 (#29960). Over seeds 0-9, the fixed kernels give 8.4e-4 to 9.1e-4 and the
# truncating kernels 1.68e-3 to 1.76e-3. The values are the same on Wormhole (HiFi3) and Blackhole (HiFi4), on 4x4 and
# 8x8 grids, and on both the mcast and sharded factories.
FP32_INPUT_NARROW_GROUPS_MEAN_ERR_LIMIT = 1.2e-3


# With 16 channels per group, every group after the first in a tile goes through the accumulate that truncated it to
# bf16 for FLOAT32 input (#29960). This test checks that the error stays below that truncation level.
@pytest.mark.parametrize("path", ["mcast", "sharded"])
def test_group_norm_welford_fp32_input_narrow_groups_accuracy(device, path):
    torch.manual_seed(0)
    N, HW, C, G = 1, 1024, 512, 32
    x = 3.0 * torch.randn(N, 1, HW, C) + 16.0
    ref = torch.nn.functional.group_norm(x.double().permute(0, 3, 1, 2), G, eps=1e-5).permute(0, 2, 3, 1)
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        # HiFi4 with fp32_dest_acc_en is avoided on Wormhole (#38306).
        math_fidelity=ttnn.MathFidelity.HiFi3 if is_wormhole_b0() else ttnn.MathFidelity.HiFi4,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
    )
    grid = SMALL_DEVICE_GRID
    skip_if_grid_too_small(device, grid)
    tt_input = ttnn.from_torch(
        x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT if path == "sharded" else ttnn.TILE_LAYOUT, device=device
    )
    if path == "sharded":
        shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        # COL_MAJOR splits the channels (C) across grid.y and the rows (N * HW) across grid.x.
        shard_spec = ttnn.ShardSpec(shard_grid, (N * HW // grid.x, C // grid.y), ttnn.ShardOrientation.COL_MAJOR)
        memory_config = ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
        )
        tt_input = ttnn.interleaved_to_sharded(tt_input, memory_config, keep_l1_aligned=True)
        kwargs = {"memory_config": memory_config, "inplace": True}
    else:
        kwargs = {"inplace": False}
    tt_output = ttnn.group_norm(
        tt_input,
        num_groups=G,
        epsilon=1e-5,
        core_grid=grid,
        compute_kernel_config=compute_kernel_config,
        use_welford=True,
        **kwargs,
    )
    if path == "sharded":
        tt_output = ttnn.sharded_to_interleaved(tt_output, ttnn.L1_MEMORY_CONFIG)
    out = ttnn.to_torch(tt_output).double()
    err = (out - ref).abs().mean().item()
    assert err < FP32_INPUT_NARROW_GROUPS_MEAN_ERR_LIMIT, f"mean abs error {err}"


# Helper for the user compute_kernel_config tests below: runs group_norm on x (N, 1, HW, C) on one factory, all on
# the 4x4 grid (4 virtual rows for C=512, G=4):
#   - "mcast": interleaved TILE input; one sample selects the mcast factory.
#   - "no_mcast": interleaved TILE input; with N=4 every virtual row is filled, which selects the no-mcast factory.
#   - "sharded": block-sharded ROW_MAJOR input, with no caller-supplied input mask.
def _run_group_norm_user_kernel_config(device, x, G, path, dtype, compute_kernel_config, use_welford):
    N, _, HW, C = x.shape
    grid = SMALL_DEVICE_GRID
    skip_if_grid_too_small(device, grid)
    if path == "sharded":
        shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        shard_spec = ttnn.ShardSpec(shard_grid, (N * HW // grid.y, C // grid.x), ttnn.ShardOrientation.ROW_MAJOR)
        memory_config = ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
        )
        tt_input = ttnn.from_torch(
            x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
        )
        kwargs = {"core_grid": grid, "memory_config": memory_config}
    else:
        tt_input = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        kwargs = {"core_grid": grid, "inplace": False}
    tt_output = ttnn.group_norm(
        tt_input,
        num_groups=G,
        epsilon=1e-5,
        compute_kernel_config=compute_kernel_config,
        use_welford=use_welford,
        **kwargs,
    )
    return ttnn.to_torch(tt_output).double()


# (N, HW) per factory for the user compute_kernel_config tests; see _run_group_norm_user_kernel_config.
USER_KERNEL_CONFIG_PATHS = [("mcast", 1, 1024), ("no_mcast", 4, 128), ("sharded", 1, 1024)]


# The two helpers below mirror group_norm's default compute_kernel_config, set in groupnorm.cpp (math_fidelity,
# approx_mode and fp32_acc). Tests that compare a user config against the op's default build it with these helpers, so
# if the default changes, those tests fail and point here. Update both helpers to match the new default.
#
# The default uses HiFi4, except HiFi3 on Wormhole with fp32_dest_acc_en: there HiFi4 can give rare wrong outputs from a
# hardware bug (#38306), as in the other ops (matmul, softmax, batch norm, reductions).
def group_norm_default_kernel_config(device, fp32_dest_acc_en):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi3 if fp32_dest_acc_en and is_wormhole_b0() else ttnn.MathFidelity.HiFi4,
        math_approx_mode=True,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )


# The default's fp32_dest_acc_en: on for welford (which requires it) and for FLOAT32 input, off otherwise.
def group_norm_default_fp32_dest_acc_en(dtype, use_welford):
    return use_welford or dtype == ttnn.float32


# A user compute_kernel_config replaces the op's default config wholesale, so its fp32_dest_acc_en must reach the
# kernels unchanged. Float32 input defaults to fp32 DEST, so an explicit fp32_dest_acc_en=False is only rejected if
# the user's value is actually the one in effect.
@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("use_welford", [False, True], ids=["legacy", "welford"])
@pytest.mark.parametrize("path, N, HW", USER_KERNEL_CONFIG_PATHS, ids=[p[0] for p in USER_KERNEL_CONFIG_PATHS])
def test_group_norm_user_fp32_dest_acc_en_off_rejected_for_fp32_input(device, use_welford, path, N, HW, expect_error):
    C, G = 512, 4
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi3 if is_wormhole_b0() else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=False,
    )
    with expect_error(RuntimeError, "requires fp32_dest_acc_en=true"):
        _run_group_norm_user_kernel_config(
            device, torch.randn(N, 1, HW, C), G, path, ttnn.float32, compute_kernel_config, use_welford
        )


# With bf16 input the op's default is fp32 DEST for welford and bf16 DEST for legacy. Only fp32_dest_acc_en differs
# between the two user configs, so matching outputs would mean the flag was dropped. Only welford is checked for an
# accuracy gain: legacy packs its statistics to bf16 intermediate CBs between steps, so fp32 DEST can round the mean
# to a worse bf16 value.
@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("use_welford", [False, True], ids=["legacy", "welford"])
@pytest.mark.parametrize("path, N, HW", USER_KERNEL_CONFIG_PATHS, ids=[p[0] for p in USER_KERNEL_CONFIG_PATHS])
def test_group_norm_user_fp32_dest_acc_en_honored_for_bf16_input(device, use_welford, path, N, HW):
    torch.manual_seed(0)
    C, G = 512, 4
    # A nonzero mean makes bf16 rounding of the statistics visible.
    x = (torch.randn(N, 1, HW, C) + 4.0).bfloat16().float()
    ref = torch.nn.functional.group_norm(x.double().permute(0, 3, 1, 2), G, eps=1e-5).permute(0, 2, 3, 1)

    def run(fp32_dest_acc_en):
        compute_kernel_config = None
        if fp32_dest_acc_en is not None:
            # The op's default config for this input with only fp32_dest_acc_en changed, so the fidelity stays fixed.
            compute_kernel_config = group_norm_default_kernel_config(
                device, group_norm_default_fp32_dest_acc_en(ttnn.bfloat16, use_welford)
            )
            compute_kernel_config.fp32_dest_acc_en = fp32_dest_acc_en
        return _run_group_norm_user_kernel_config(device, x, G, path, ttnn.bfloat16, compute_kernel_config, use_welford)

    out_default = run(None)
    out_off = run(False)
    out_on = run(True)

    assert not torch.equal(out_on, out_off), "fp32_dest_acc_en in the user compute_kernel_config had no effect"
    default_fp32_dest = group_norm_default_fp32_dest_acc_en(ttnn.bfloat16, use_welford)
    assert torch.equal(out_default, out_on if default_fp32_dest else out_off), (
        "a user compute_kernel_config that matches the op's default gave a different output. If group_norm's default "
        "compute config in groupnorm.cpp changed, update group_norm_default_kernel_config and "
        "group_norm_default_fp32_dest_acc_en to match."
    )

    if use_welford:
        err_on = (out_on - ref).abs().mean().item()
        err_off = (out_off - ref).abs().mean().item()
        assert err_on < err_off, f"fp32 DEST mean abs error {err_on} is not below bf16 DEST {err_off}"


@pytest.mark.parametrize("input_memory", ["dram", "l1", "height_sharded", "block_sharded"])
def test_group_norm_output_defaults_to_input_memory_config(device, input_memory):
    # With memory_config omitted, the output takes the input's memory config, as documented.
    torch.manual_seed(0)
    N, HW, C, G = 1, 1024, 64, 8
    x = torch.randn((N, 1, HW, C), dtype=torch.bfloat16)
    ref = torch.nn.functional.group_norm(x.float().permute(0, 3, 1, 2), G, eps=1e-5).permute(0, 2, 3, 1)

    core_grid = None
    memory_config = ttnn.DRAM_MEMORY_CONFIG if input_memory == "dram" else ttnn.L1_MEMORY_CONFIG

    if input_memory == "height_sharded":
        core_grid = ttnn.CoreGrid(y=1, x=8)
        memory_config = ttnn.create_sharded_memory_config(
            (N * HW // 8, C), core_grid, ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
        )
    elif input_memory == "block_sharded":
        core_grid = ttnn.CoreGrid(y=4, x=2)
        memory_config = ttnn.create_sharded_memory_config(
            (N * HW // 4, C // 2), core_grid, ttnn.ShardStrategy.BLOCK, use_height_and_width_as_shard_shape=True
        )

    if core_grid is not None:
        device_grid = device.compute_with_storage_grid_size()
        if device_grid.x < core_grid.x or device_grid.y < core_grid.y:
            pytest.skip(f"device grid too small for {core_grid.x}x{core_grid.y}")

    tt_input = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    tt_output = ttnn.group_norm(tt_input, num_groups=G, epsilon=1e-5, core_grid=core_grid, inplace=False)

    assert tt_output.memory_config() == tt_input.memory_config()
    assert_numeric_metrics(
        ref, ttnn.to_torch(tt_output).float(), pcc_threshold=0.999, rtol=0.02, atol=0.05, frobenius_threshold=0.01
    )


# The DRAM grid helper must count each batch's H*W padded to whole tiles, as group_norm does, so its grid is accepted.
def test_group_norm_accepts_dram_grid_from_helper(device):
    N, C, H, W, G = 8, 256, 28, 28, 32
    tt_input = ttnn.from_torch(torch.rand(N, 1, H * W, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    grid = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device, num_channels=C, num_groups=G, input_nhw=N * H * W, num_batches=N
    )
    ttnn.group_norm(tt_input, num_groups=G, core_grid=grid, inplace=False)


# Row-major gamma/beta must have one row per 32 channels; any other row count is rejected.
@pytest.mark.parametrize("affine", ["gamma", "beta"])
@pytest.mark.parametrize("num_rows", [2, 6], ids=["narrower", "wider"])
@pytest.mark.parametrize(
    "shard_strategy",
    [None, ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.BLOCK],
    ids=["interleaved", "height_sharded", "block_sharded"],
)
def test_group_norm_rejects_gamma_beta_row_count_mismatch(device, shard_strategy, num_rows, affine, expect_error):
    HW, C = 1024, 128  # C=128 needs 4 rows
    skip_if_grid_too_small(device, SMALL_DEVICE_GRID)
    memory_config = ttnn.DRAM_MEMORY_CONFIG
    if shard_strategy is not None:
        memory_config = ttnn.create_sharded_memory_config((1, 1, HW, C), SMALL_DEVICE_GRID, shard_strategy)
    tt_input = ttnn.from_torch(
        torch.rand(1, 1, HW, C),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    rows = {"gamma": C // 32, "beta": C // 32, affine: num_rows}
    weight, bias = (
        ttnn.from_torch(
            torch.rand(1, 1, rows[name], 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
        for name in ("gamma", "beta")
    )

    with expect_error(RuntimeError, f"{affine.capitalize()} tensor has {num_rows} rows"):
        ttnn.group_norm(tt_input, num_groups=4, weight=weight, bias=bias, memory_config=memory_config, inplace=False)


# Block sharding whose channel cores do not split num_groups evenly, so some groups span two neighbouring
# channel cores (#40280). (C, num_groups, grid_x, grid_y); grid_x is the number of channel cores.
SPLIT_GROUPS_SHAPES = [
    pytest.param(320, 32, 5, 8, marks=[pytest.mark.requires_grid_size((5, 8)), pytest.mark.merge_gate]),
    pytest.param(640, 32, 5, 8, marks=pytest.mark.requires_grid_size((5, 8))),
    pytest.param(1280, 32, 5, 8, marks=pytest.mark.requires_grid_size((5, 8))),
    pytest.param(320, 32, 10, 8, marks=pytest.mark.requires_grid_size((10, 8))),  # SDXL widths on 10x8
    pytest.param(640, 32, 10, 8, marks=pytest.mark.requires_grid_size((10, 8))),
    pytest.param(1280, 32, 10, 8, marks=pytest.mark.requires_grid_size((10, 8))),
    pytest.param(256, 4, 8, 8, marks=pytest.mark.requires_grid_size((8, 8))),  # each group spans exactly 2 cores
    # Groups of 80 on 64-channel cores: the segments are narrower than a group laid out from the core's left edge, so
    # the circular buffers must be sized from the segments, not from that wider span.
    pytest.param(320, 4, 5, 8, marks=pytest.mark.requires_grid_size((5, 8))),
    # 32 channels/core, groups of 48: core 2 holds only the tail of group 1 and core 3 only the head of group 2, so the
    # same-step order needs an empty segment at step 0 there.
    pytest.param(192, 4, 6, 8, marks=pytest.mark.requires_grid_size((6, 8))),
    # 80 channels/core: not tile-aligned, so ROW_MAJOR goes through the reader repack (TILE variants are skipped).
    pytest.param(480, 32, 6, 8, marks=pytest.mark.requires_grid_size((6, 8))),
]
# (N, affine, layout, inplace); in-place needs ROW_MAJOR input.
SPLIT_GROUPS_VARIANTS = [
    pytest.param(1, False, ttnn.ROW_MAJOR_LAYOUT, True, id="rm_inplace"),
    pytest.param(2, True, ttnn.ROW_MAJOR_LAYOUT, False, id="rm_affine_n2"),
    pytest.param(1, True, ttnn.TILE_LAYOUT, False, id="tile_affine"),
    pytest.param(2, False, ttnn.TILE_LAYOUT, False, id="tile_n2"),
]


def _split_groups_torch_input(N, C, H, W, num_groups, seed=0):
    """NCHW bf16 input where every group has its own mean and scale, so a channel normalized with a neighbour
    group's statistics shows up in the output."""
    torch.manual_seed(seed)
    torch_input = torch.randn((N, C, H, W))
    group_size = C // num_groups
    for g in range(num_groups):
        torch_input[:, g * group_size : (g + 1) * group_size] *= 1 + g / 8
        torch_input[:, g * group_size : (g + 1) * group_size] += g / 4
    return torch_input.to(torch.bfloat16)


def _split_groups_sharded_mem_config(rows, C, grid_x, grid_y):
    """BLOCK_SHARDED, ROW_MAJOR-orientation L1 config over a grid_x (channel cores) by grid_y (row cores) grid."""
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    shard_spec = ttnn.ShardSpec(shard_grid, (rows // grid_y, C // grid_x), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
@pytest.mark.parametrize("C, num_groups, grid_x, grid_y", SPLIT_GROUPS_SHAPES)
@pytest.mark.parametrize("N, affine, layout, inplace", SPLIT_GROUPS_VARIANTS)
def test_group_norm_sharded_split_groups(device, C, num_groups, grid_x, grid_y, N, affine, layout, inplace):
    """Block-sharded group_norm where the channel cores do not split num_groups evenly, so some groups span two
    cores. Output must match torch for ROW_MAJOR and TILE input, with and without gamma/beta, in place or not."""
    if layout == ttnn.TILE_LAYOUT and (C // grid_x) % 32 != 0:
        pytest.skip("TILE block shards need a tile-aligned shard width")
    H, W = 32, 32
    torch_input = _split_groups_torch_input(N, C, H, W, num_groups)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16) if affine else None
    torch_bias = torch.rand((C,), dtype=torch.bfloat16) if affine else None
    torch_output = torch.nn.functional.group_norm(
        torch_input.float(),
        num_groups,
        weight=torch_weight.float() if affine else None,
        bias=torch_bias.float() if affine else None,
    )
    torch_output = torch_output.permute(0, 2, 3, 1).reshape(N, 1, H * W, C)

    sharded_mem_config = _split_groups_sharded_mem_config(N * H * W, C, grid_x, grid_y)
    tt_input = ttnn.from_torch(
        torch_input.permute(0, 2, 3, 1).reshape(N, 1, H * W, C),
        dtype=ttnn.DataType.BFLOAT16,
        layout=layout,
        device=device,
        memory_config=sharded_mem_config,
    )

    def to_device_rm(parameter):
        return ttnn.from_torch(
            ttnn.create_group_norm_weight_bias_rm(parameter, C, grid_x),
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    tt_output = ttnn.group_norm(
        tt_input,
        num_groups=num_groups,
        weight=to_device_rm(torch_weight) if affine else None,
        bias=to_device_rm(torch_bias) if affine else None,
        memory_config=sharded_mem_config,
        core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
        inplace=inplace,
        use_welford=False,
    )

    assert_numeric_metrics(
        torch_output,
        ttnn.to_torch(tt_output).float(),
        pcc_threshold=0.9999,
        rtol=0.065,
        atol=0.065,
        frobenius_threshold=0.015,
    )


# Layouts with groups spanning channel cores that the kernels do not handle yet are rejected up front.
@pytest.mark.merge_gate
@pytest.mark.requires_grid_size((8, 8))
@pytest.mark.parametrize(
    "C, num_groups, grid_x, grid_y, orientation, use_welford, with_mask, message",
    [
        (320, 32, 5, 8, ttnn.ShardOrientation.ROW_MAJOR, True, False, "not supported with use_welford=True"),
        (320, 32, 8, 5, ttnn.ShardOrientation.COL_MAJOR, False, False, "need a ROW_MAJOR shard orientation"),
        (320, 32, 5, 8, ttnn.ShardOrientation.ROW_MAJOR, False, True, "need input_mask=None"),
        # One row core per batch: no gather loop in the sender, so no neighbour swap.
        (320, 32, 5, 1, ttnn.ShardOrientation.ROW_MAJOR, False, False, "at least 2 cores per batch"),
        # Groups of 96 on 32-channel cores: group 0 covers cores 0, 1 and 2.
        (192, 2, 6, 8, ttnn.ShardOrientation.ROW_MAJOR, False, False, "spans more than 2 channel cores"),
        # A 3-core group together with each setting above: that setting is reported, as it is for TILE input. ROW_MAJOR
        # input sizes the CBs in ttnn.group_norm before the factory runs, and that sizing used to build the split layout
        # first and fail on the 3-core group instead.
        (192, 2, 8, 6, ttnn.ShardOrientation.COL_MAJOR, False, False, "need a ROW_MAJOR shard orientation"),
        (192, 2, 6, 8, ttnn.ShardOrientation.ROW_MAJOR, False, True, "need input_mask=None"),
        (192, 2, 6, 1, ttnn.ShardOrientation.ROW_MAJOR, False, False, "at least 2 cores per batch"),
    ],
    ids=[
        "welford",
        "col_major",
        "input_mask",
        "one_core_column",
        "group_on_3_cores",
        "col_major_group_on_3_cores",
        "input_mask_group_on_3_cores",
        "one_core_column_group_on_3_cores",
    ],
)
def test_group_norm_sharded_split_groups_rejects(
    device, expect_error, C, num_groups, grid_x, grid_y, orientation, use_welford, with_mask, message
):
    HW = 1024
    # The channel axis runs along grid_x for ROW_MAJOR shards and along grid_y for COL_MAJOR ones.
    channel_cores, row_cores = (grid_x, grid_y) if orientation == ttnn.ShardOrientation.ROW_MAJOR else (grid_y, grid_x)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    shard_spec = ttnn.ShardSpec(shard_grid, (HW // row_cores, C // channel_cores), orientation)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    tt_input = ttnn.from_torch(
        torch.rand((1, 1, HW, C), dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=sharded_mem_config,
    )
    input_mask = None
    if with_mask:
        # A single-channel-core mask passes the shape checks; the split layout still has to refuse it.
        input_mask = ttnn.to_device(
            ttnn.create_group_norm_input_mask(C, num_groups, 1, ttnn.DataType.BFLOAT8_B), device
        )

    with expect_error(RuntimeError, message):
        ttnn.group_norm(
            tt_input,
            num_groups=num_groups,
            input_mask=input_mask,
            memory_config=sharded_mem_config,
            core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
            use_welford=use_welford,
        )


# H*W that is not a multiple of 32 needs the padding-row correction, which the split kernels do not have yet.
@pytest.mark.requires_grid_size((5, 8))
def test_group_norm_sharded_split_groups_rejects_unaligned_hw(device, expect_error):
    C, num_groups, grid_x, grid_y = 320, 32, 5, 8
    hw, padded_hw = 1000, 1024
    tt_input = ttnn.from_torch(
        torch.rand((1, 1, hw, C), dtype=torch.bfloat16),
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_input = ttnn.tilize_with_zero_padding(tt_input, use_multicore=True)
    sharded_mem_config = _split_groups_sharded_mem_config(padded_hw, C, grid_x, grid_y)
    tt_input = ttnn.to_memory_config(tt_input, sharded_mem_config)

    with expect_error(RuntimeError, "span channel cores need H.W to be a multiple of the tile height"):
        ttnn.group_norm(
            tt_input,
            num_groups=num_groups,
            memory_config=sharded_mem_config,
            core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
            inplace=False,
            use_welford=False,
        )


# The same split program twice with different data (#40280). The neighbour-swap semaphores only count up inside a run,
# so a program-cache hit must start them from zero again; a stale count would let a sender read the old partials.
@pytest.mark.requires_grid_size((5, 8))
@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE, indirect=True)
def test_group_norm_sharded_split_groups_program_cache(device):
    N, C, H, W, num_groups, grid_x, grid_y = 1, 320, 32, 32, 32, 5, 8
    sharded_mem_config = _split_groups_sharded_mem_config(N * H * W, C, grid_x, grid_y)
    cache_entries = []
    for seed in (0, 1):
        torch_input = _split_groups_torch_input(N, C, H, W, num_groups, seed=seed)
        torch_output = torch.nn.functional.group_norm(torch_input.float(), num_groups)
        torch_output = torch_output.permute(0, 2, 3, 1).reshape(N, 1, H * W, C)
        tt_input = ttnn.from_torch(
            torch_input.permute(0, 2, 3, 1).reshape(N, 1, H * W, C),
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=sharded_mem_config,
        )
        tt_output = ttnn.group_norm(
            tt_input,
            num_groups=num_groups,
            memory_config=sharded_mem_config,
            core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
            inplace=False,
            use_welford=False,
        )
        assert_numeric_metrics(
            torch_output,
            ttnn.to_torch(tt_output).float(),
            pcc_threshold=0.9999,
            rtol=0.065,
            atol=0.065,
            frobenius_threshold=0.015,
        )
        cache_entries.append(device.num_program_cache_entries())
    assert cache_entries[1] == cache_entries[0], f"second call did not hit the program cache: {cache_entries}"


# Groups that span channel cores with the op's own negative-mask overlap (#40280). ttnn.group_norm takes the overlap only
# when the normal layout's circular buffers do not fit in the free L1. The test measures what the normal layout needs
# (a dry run) and the free L1 (from the allocator), fills L1 with a ballast tensor until the free space sits between
# what the two layouts need, and checks with a second dry run that the op now picks the smaller layout.
@pytest.mark.requires_grid_size((10, 8))
@pytest.mark.parametrize("device_params", DEVICE_PARAMS_L1_SMALL_SIZE_SDXL_BG_N_MASK, indirect=True)
def test_group_norm_sharded_split_groups_negative_mask(device):
    torch.manual_seed(0)
    N, C, H, W, num_groups, grid_x, grid_y = 1, 640, 128, 128, 32, 10, 8
    torch_input = torch.rand((N, C, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((C,), dtype=torch.bfloat16)
    torch_bias = torch.rand((C,), dtype=torch.bfloat16)
    torch_output = torch.nn.functional.group_norm(torch_input, num_groups, weight=torch_weight, bias=torch_bias)
    torch_output = torch_output.permute(0, 2, 3, 1).reshape(N, 1, H * W, C)

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    shard_shape = (N * H * W // grid_y, C // grid_x)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.types.BufferType.L1,
        ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    gamma_t, beta_t = (
        ttnn.from_torch(
            ttnn.create_group_norm_weight_bias_rm(parameter, C, grid_x),
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for parameter in (torch_weight, torch_bias)
    )
    # Program circular buffers start here; L1 tensors grow down from the top of L1 towards them.
    cb_base = ttnn._ttnn.reports.get_device_info(device).address_at_first_l1_cb_buffer

    def upload_input():
        # A fresh input per call: the op writes its output over the input's L1 shard.
        return ttnn.from_torch(
            torch_input.permute(0, 2, 3, 1).reshape(N, 1, H * W, C),
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=sharded_mem_config,
        )

    def group_norm(tt_input):
        return ttnn.group_norm(
            tt_input,
            num_groups=num_groups,
            weight=gamma_t,
            bias=beta_t,
            memory_config=sharded_mem_config,
            core_grid=ttnn.CoreGrid(y=grid_y, x=grid_x),
        )

    def cb_bytes(tt_input):
        """Per-core L1 of the circular buffers group_norm picks for tt_input with L1 as it is now. A NO_DISPATCH
        capture builds that program without running it, so the input is left as it is."""
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
        try:
            group_norm(tt_input)
        finally:
            graph = ttnn.graph.end_graph_capture()
        return ttnn.graph.extract_resource_usage_per_core(graph).peak_dataflow_buffer

    def run(tt_input):
        tt_output = group_norm(tt_input)
        ttnn.synchronize_device(device)
        output = ttnn.to_torch(tt_output)
        ttnn.deallocate(tt_output)
        return output

    tt_input = upload_input()
    normal_cb_bytes = cb_bytes(tt_input)
    normal_output = run(tt_input)

    # The overlap swaps the full-shard untilize CB for a negative-mask CB of a few tiles, so it needs almost one input
    # shard less. Aim the free L1 half a shard below what the normal layout needs: the normal layout no longer fits,
    # the overlap does, with over 100 KB to spare either way on this shape. The ballast goes below the live input and
    # lowers the free L1 by its own size.
    tt_input = upload_input()
    free_l1 = device.lowest_occupied_compute_l1_address() - cb_base
    shard_bytes = shard_shape[0] * shard_shape[1] * 2  # bf16
    ballast_cols = 512  # bf16, so rows of 1 KB per core
    ballast_rows = -(-(free_l1 - (normal_cb_bytes - shard_bytes // 2)) // (ballast_cols * 2))
    assert ballast_rows > 0, f"only {free_l1} B of L1 free, the normal layout needs {normal_cb_bytes} B"
    ballast = ttnn.from_torch(
        torch.zeros((1, 1, ballast_rows * grid_y, ballast_cols * grid_x), dtype=torch.bfloat16),
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.types.BufferType.L1,
            ttnn.ShardSpec(shard_grid, (ballast_rows, ballast_cols), ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )
    try:
        overlap_cb_bytes = cb_bytes(tt_input)
        # Only the overlap needs less than the normal layout.
        assert overlap_cb_bytes < normal_cb_bytes, (
            f"ballast did not force the negative-mask overlap: {overlap_cb_bytes} B of CBs with {ballast_rows} KB of "
            f"ballast, {normal_cb_bytes} B without"
        )
        overlap_output = run(tt_input)
    finally:
        ttnn.deallocate(ballast)

    assert_numeric_metrics(
        torch_output, overlap_output, pcc_threshold=0.9999, rtol=0.065, atol=0.065, frobenius_threshold=0.016
    )
    assert torch.equal(overlap_output, normal_output), "negative-mask and normal split paths differ"

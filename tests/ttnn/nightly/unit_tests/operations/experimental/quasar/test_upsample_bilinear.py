# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Retargeted from tests/ttnn/unit_tests/operations/pool/test_upsample.py at the Quasar copy (ttnn.experimental.quasar.upsample).

import pytest
import math
from loguru import logger
from typing import Union, Tuple

import torch
import ttnn
from tests.ttnn.utils_for_testing import check_with_pcc_without_tensor_printout

from ttnn.operations.pool import golden_upsample

TILE_WIDTH = 32


def get_shard_grid_from_num_cores(device, ncores: Union[int, Tuple[int, int]]) -> ttnn.CoreRangeSet:
    device_grid = device.compute_with_storage_grid_size()
    max_grid_size = (device_grid.y, device_grid.x)
    if isinstance(ncores, int):
        if ncores % max_grid_size[1] == 0:
            core_grid = ttnn.CoreGrid(y=ncores // max_grid_size[1], x=max_grid_size[1])
            grid_coord = ttnn.CoreCoord(core_grid.x - 1, core_grid.y - 1)
            return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
        else:
            if ncores < max_grid_size[1]:
                core_grid = ttnn.CoreGrid(y=1, x=ncores)
                grid_coord = ttnn.CoreCoord(core_grid.x - 1, 0)
                return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
            else:
                core_grid_1 = ttnn.CoreGrid(y=ncores // max_grid_size[1], x=max_grid_size[1])
                core_grid_2 = ttnn.CoreGrid(y=ncores // max_grid_size[1] + 1, x=ncores % max_grid_size[1])
                grid_coord_1 = ttnn.CoreCoord(core_grid_1.x - 1, core_grid_1.y - 1)
                grid_coord_2 = ttnn.CoreCoord(core_grid_2.x - 1, core_grid_2.y - 1)
                return ttnn.CoreRangeSet(
                    {
                        ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord_1),
                        ttnn.CoreRange(ttnn.CoreCoord(0, grid_coord_2.y), grid_coord_2),
                    }
                )
    elif isinstance(ncores, tuple):
        ncores_h, ncores_w = ncores
        assert ncores_h <= max_grid_size[0]
        assert ncores_w <= max_grid_size[1]
        return ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(ncores_w - 1, ncores_h - 1),
                )
            }
        )
    else:
        raise ValueError("Invalid ncores")


def upsample_multicore_common(
    device,
    input_shape,
    scale_h,
    scale_w,
    shard_strategy,
    shard_orientation,
    mode="nearest",
    core_range=None,
    math_fidelity=None,
    math_approx_mode=None,
    run_twice=False,
):
    ## input shape is N C H W
    batch_size, num_channels, height, width = input_shape
    torch.manual_seed(0)

    from ttnn.operations.pool import golden_upsample

    torch_input_nhwc = torch.randn((batch_size, height, width, num_channels), dtype=torch.bfloat16)

    ## golden reference using golden function
    scale_factor = (scale_h, scale_w)

    torch_result = golden_upsample(
        input_tensor=torch_input_nhwc,
        scale_factor=scale_factor,
        mode=mode,
    )

    tt_input = torch_input_nhwc

    num_bytes = 2  ## only BFLOAT16 is supported

    ## calculate ncores, corresponding grid_size and in_shard_shape based on the input_shape
    ncores = None
    shard_grid = None
    device_grid = device.compute_with_storage_grid_size()
    max_grid_size = (device_grid.y, device_grid.x)
    if core_range != None:
        shard_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(core[0][0], core[0][1]), ttnn.CoreCoord(core[1][0], core[1][1]))
                for core in core_range
            }
        )
        if shard_strategy == ttnn.ShardStrategy.BLOCK:
            if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
                ncores = (core_range[0][1][1] - core_range[0][0][1] + 1, core_range[0][1][0] - core_range[0][0][0] + 1)
            elif shard_orientation == ttnn.ShardOrientation.COL_MAJOR:
                ncores = (core_range[0][1][0] - core_range[0][0][0] + 1, core_range[0][1][1] - core_range[0][0][1] + 1)
        elif shard_strategy == ttnn.ShardStrategy.HEIGHT:
            ncores = shard_grid.num_cores()
        else:
            raise ValueError("Invalid shard strategy")

    else:
        if shard_strategy == ttnn.ShardStrategy.HEIGHT:
            max_nshards = min(batch_size * height * width, max_grid_size[0] * max_grid_size[1])
            nshards = max_nshards
            while nshards > 0:
                if batch_size * height * width % nshards == 0:
                    break
                nshards -= 1
            ncores = nshards
        elif shard_strategy == ttnn.ShardStrategy.BLOCK:
            max_nshards_h = min(batch_size * height * width, max_grid_size[0])  ## height along NHW
            max_nshards_w = min(num_channels, max_grid_size[1])  ## width along C
            ## find nshards_h along NHW
            nshards_h = max_nshards_h
            while nshards_h > 0:
                if batch_size * height % nshards_h == 0:
                    break
                nshards_h -= 1
            ## find nshards_w along C
            nshards_w = max_nshards_w
            while nshards_w > 0:
                ## make sure: 1. nshards_w divides num_channels, and 2. shard_shape[1] is aligned to 32B
                if num_channels % nshards_w == 0 and math.ceil(num_channels * num_bytes / nshards_w) % TILE_WIDTH == 0:
                    break
                nshards_w -= 1
            if nshards_w == 0 or nshards_h == 0:
                pytest.skip("nshards_h or nshards_w is 0")

            ncores = (nshards_h, nshards_w)
        shard_grid = get_shard_grid_from_num_cores(device, ncores)

    if shard_strategy == ttnn.ShardStrategy.BLOCK:
        tensor_memory_layout = ttnn.types.TensorMemoryLayout.BLOCK_SHARDED
    elif shard_strategy == ttnn.ShardStrategy.HEIGHT:
        tensor_memory_layout = ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED

    ## input shard
    if shard_strategy == ttnn.ShardStrategy.BLOCK:
        shard_height = math.ceil(batch_size * height * width / ncores[0])
        shard_width = math.ceil(num_channels / ncores[1])
    elif shard_strategy == ttnn.ShardStrategy.HEIGHT:
        shard_height = math.ceil(batch_size * height * width / ncores)
        shard_width = num_channels
    shard_shape = (shard_height, shard_width)
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, shard_orientation)
    in_sharded_mem_config = ttnn.MemoryConfig(tensor_memory_layout, ttnn.types.BufferType.L1, shard_spec)

    scale_factor = (scale_h, scale_w)
    input_tensor = ttnn.from_torch(tt_input, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    input_tensor = ttnn.experimental.quasar.to_memory_config(input_tensor, memory_config=in_sharded_mem_config)
    if mode == "bilinear":
        compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=math_fidelity,
            math_approx_mode=math_approx_mode,
            fp32_dest_acc_en=False,
        )
        output_tensor = ttnn.experimental.quasar.upsample(
            input_tensor,
            scale_factor,
            mode="bilinear",
            compute_kernel_config=compute_kernel_config,
        )
        if run_twice:
            ttnn.deallocate(output_tensor, True)
            output_tensor = ttnn.experimental.quasar.upsample(
                input_tensor,
                scale_factor,
                mode="bilinear",
                compute_kernel_config=compute_kernel_config,
            )
    else:
        output_tensor = ttnn.experimental.quasar.upsample(input_tensor, scale_factor)
        if run_twice:
            ttnn.deallocate(output_tensor, True)
            output_tensor = ttnn.experimental.quasar.upsample(input_tensor, scale_factor)
    output_tensor = ttnn.experimental.quasar.to_memory_config(output_tensor, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    return (torch_result, output_tensor)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize(
    "batch_size, num_channels, height, width, scale_h, scale_w",
    (
        (1, 1280, 8, 8, 2, 2),
        (1, 1280, 8, 8, 3, 3),
        (7, 32, 7, 13, 5, 3),
        (1, 256, 4, 4, 3, 5),
        (1, 256, 32, 32, 4, 4),
        (2, 32, 128, 128, 2, 2),
        (7, 64, 64, 64, 2, 2),
        (1, 32, 24, 11, 2, 2),
        (3, 32, 43, 17, 3, 7),
        (4, 64, 13, 65, 3, 5),
        (1, 192, 33, 33, 3, 4),
        (1, 288, 33, 33, 4, 3),
        (1, 32, 10, 11, 2, 2),
        (1, 256, 2, 2, 2, 2),
        (1, 256, 2, 2, 3, 3),
        (1, 256, 32, 32, 5, 4),
        (1, 256, 128, 128, 3, 1),
        (1, 72, 8, 8, 5, 7),
        (1, 288, 8, 8, 2, 4),
        (1, 1024, 8, 8, 2, 2),
        (1, 256, 28, 28, 3, 2),
        (1, 512, 14, 14, 2, 2),
        (2, 32, 16, 16, 2, 2),
        (4, 64, 48, 48, 3, 3),
        (64, 32, 4, 4, 2, 2),
    ),
)
@pytest.mark.parametrize("shard_strategy", [ttnn.ShardStrategy.HEIGHT])
@pytest.mark.parametrize("math_fidelity", [ttnn.MathFidelity.LoFi])
@pytest.mark.parametrize("math_approx_mode", [False])
@pytest.mark.parametrize("run_twice", [False])
def test_bilinear_multi_core(
    device,
    batch_size,
    num_channels,
    height,
    width,
    scale_h,
    scale_w,
    shard_strategy,
    math_fidelity,
    math_approx_mode,
    run_twice,
):
    TILE_WIDTH = 32

    num_channels_padded = num_channels
    if num_channels % TILE_WIDTH != 0:
        num_channels_padded = num_channels + (TILE_WIDTH - num_channels % TILE_WIDTH)

    input_shape = [batch_size, num_channels_padded, height, width]
    shard_orientation = ttnn.ShardOrientation.ROW_MAJOR

    torch_result, output_tensor = upsample_multicore_common(
        device,
        input_shape,
        scale_h,
        scale_w,
        shard_strategy,
        shard_orientation,
        mode="bilinear",
        math_fidelity=math_fidelity,
        math_approx_mode=math_approx_mode,
        run_twice=run_twice,
    )

    torch_result = torch_result[:, :, :, 0:num_channels]
    output_tensor = output_tensor[:, :, :, 0:num_channels]
    passing, pcc_msg = check_with_pcc_without_tensor_printout(torch_result, output_tensor, pcc=0.999)
    allclose = torch.allclose(output_tensor, torch_result, atol=1e-1, rtol=5e-2)

    logger.info(pcc_msg)

    assert allclose
    assert passing


# Bilinear mode builds a halo from the scale factors before the device operation validates them.
@pytest.mark.parametrize(
    "scale_factor, message",
    [
        (0, "scale_factor_h must be positive"),
        (-1, "scale_factor_h must be positive"),
        ((2, 0), "scale_factor_w must be positive"),
        ([0.5, 1.0], "bilinear mode requires integer scale factors"),
    ],
    ids=["zero", "negative", "zero_w", "fractional"],
)
def test_upsample_bilinear_rejects_invalid_scale(device, expect_error, scale_factor, message):
    input_tensor = ttnn.from_torch(
        torch.randn(1, 4, 4, 32, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, message):
        ttnn.experimental.quasar.upsample(input_tensor, scale_factor, mode="bilinear")

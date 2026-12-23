# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.pool.test_maxpool2d import run_max_pool2d
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_sharded_params,
    interleaved_memory_config,
)
from tests.ttnn.utils_for_testing import assert_allclose, assert_equal, assert_with_pcc


# Cache map used for torch tensor reuse - the tensor will not be generated if a tensor of the same dimensions has already been generated
@pytest.fixture(scope="module")
def tensor_map(request):
    tensor_map = {}

    return tensor_map


HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
BS = ttnn.TensorMemoryLayout.BLOCK_SHARDED
WS = ttnn.TensorMemoryLayout.WIDTH_SHARDED
SliceWidth = ttnn.Op2DDRAMSliceWidth
SliceHeight = ttnn.Op2DDRAMSliceHeight

parameters = {
    "dram_slice_tests": {
        "in_specs": [[ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT], [ttnn.bfloat8_b, ttnn.TILE_LAYOUT]],
        "input_specs": [
            # Contains following parameters
            # [in_n, in_c, in_h, in_w, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, ceil_mode, num_slices, shard_layout, slice_type, skip_for_block_formats]
            # Manual num_slices tests
            [1, 128, 1024, 1024, 2, 2, 2, 2, 0, 0, 1, 1, False, 8, HS, SliceWidth, False],
            [1, 480, 256, 256, 3, 3, 2, 2, 1, 1, 1, 1, False, 8, BS, SliceWidth, True],
            [1, 32768, 32, 32, 2, 2, 1, 1, 0, 0, 1, 1, False, 4, WS, SliceHeight, True],
            [1, 128, 1024, 1024, 2, 2, 2, 2, 0, 0, 1, 1, True, 8, HS, SliceWidth, False],
            [1, 480, 256, 256, 3, 3, 2, 2, 1, 1, 1, 1, True, 8, BS, SliceWidth, True],
            [1, 256, 81, 81, 2, 2, 2, 2, 0, 0, 1, 1, True, 2, HS, SliceHeight, False],
            # Pooling dimension has been changed from width to height. Otherwise, with tile layout, the output width of 1 gets rounded up to 32.
            [1, 256, 64, 1024, 64, 1, 1, 1, 0, 0, 1, 1, False, 8, BS, SliceWidth, False],
            [1, 256, 32, 1024, 32, 1, 1, 1, 0, 0, 1, 1, False, 8, BS, SliceWidth, False],
            [1, 256, 64, 2048, 64, 1, 1, 1, 0, 0, 1, 1, False, 8, BS, SliceWidth, False],
            # Non-tile multiples
            [1, 90, 120, 120, 2, 2, 2, 2, 0, 0, 1, 1, False, 4, WS, SliceHeight, True],
            [1, 90, 900, 900, 2, 2, 2, 2, 0, 0, 1, 1, False, 0, HS, SliceHeight, False],
            [1, 90, 120, 120, 2, 2, 2, 2, 0, 0, 1, 1, False, 4, WS, SliceWidth, True],
            [1, 90, 900, 900, 2, 2, 2, 2, 0, 0, 1, 1, False, 0, HS, SliceWidth, False],
            # Autosharded
            [1, 128, 600, 600, 2, 2, 2, 2, 0, 0, 1, 1, False, 0, None, SliceHeight, False],
            [1, 128, 600, 600, 2, 2, 2, 2, 0, 0, 1, 1, False, 0, None, SliceWidth, False],
            [1, 128, 600, 600, 2, 2, 2, 2, 0, 0, 1, 1, False, 0, None, None, False],
            # large kernel tests
            [1, 700, 400, 70, 7, 7, 3, 3, 0, 0, 1, 1, False, 0, WS, None, False],
            [1, 700, 70, 400, 7, 7, 3, 3, 0, 0, 1, 1, False, 0, WS, None, False],
            [1, 70, 700, 700, 7, 7, 3, 3, 0, 0, 1, 1, False, 0, HS, None, False],
            # large kernel wide tests
            [1, 20480, 100, 50, 9, 9, 4, 4, 0, 0, 1, 1, False, 0, WS, None, True],
            [1, 20480, 50, 100, 9, 9, 4, 4, 0, 0, 1, 1, False, 0, WS, None, True],
            [1, 384, 500, 500, 9, 9, 4, 4, 0, 0, 1, 1, False, 0, HS, None, True],
            # model tests
            [1, 64, 608, 784, 3, 3, 2, 2, 1, 1, 1, 1, False, 0, None, None, True],  # SMP Unet failure from #35223
            [6, 64, 464, 800, 3, 3, 2, 2, 1, 1, 1, 1, False, 0, None, None, True],  # DETR3D failure from #35115
            [1, 256, 2048, 32, 1, 32, 1, 1, 0, 0, 1, 1, False, 0, None, None, True],  # DETR3D failure from #22920
            [1, 256, 2048, 64, 1, 64, 1, 1, 0, 0, 1, 1, False, 0, None, None, True],  # DETR3D failure from #22920
        ],
    },
    "height_shard_tests": {
        "in_dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
        "input_specs": [
            # Contains following parameters
            # [in_n, in_c, in_h, in_w, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, ceil_mode]
            [1, 128, 150, 150, 2, 2, 2, 2, 0, 0, 1, 1, False],
            [1, 16, 25, 23, 2, 2, 2, 2, 0, 0, 1, 1, False],  # C=16
            [1, 480, 28, 28, 3, 3, 2, 2, 1, 1, 1, 1, True],
            [1, 7, 24, 24, 3, 3, 1, 1, 0, 0, 2, 2, False],  # dilation, C = 7
            [1, 1, 59, 59, 3, 5, 4, 2, 1, 1, 5, 4, True],  # dilation with ceil mode, C = 1
            [1, 64, 400, 544, 3, 3, 2, 2, 1, 1, 1, 1, False],  # massive NHW
            [1, 832, 14, 14, 4, 4, 2, 2, 0, 0, 1, 1, True],  # > 800 channels, 16 kernel
            [1, 160, 30, 30, 15, 15, 1, 1, 7, 5, 1, 1, False],  # 15x15 kernel, uneven padding
            [1, 224, 20, 20, 8, 8, 6, 6, 2, 4, 1, 1, False],  # 8x8 kernel, uneven padding
            [1, 320, 48, 48, 36, 36, 1, 1, 0, 0, 1, 1, False],  # massive kernel, wide
            [1, 290, 47, 47, 36, 36, 1, 1, 0, 0, 1, 1, False],  # non-tile multiple NHW
            [1, 320, 48, 48, 36, 36, 2, 2, 0, 0, 1, 1, True],  # massive kernel, wide, ceil mode
            [1, 290, 47, 47, 36, 36, 2, 2, 0, 0, 1, 1, True],  # non-tile multiple NHW, ceil mode
            [1, 32, 6, 6, 3, 3, 1, 1, 1, 1, 1, 1, False],  # partial grid on WH to use noop cores
            [1, 32, 13, 8, 4, 3, 6, 5, 2, 1, 1, 1, True],  # ceil mode output shape adjustment edge case
            # requires reversed local reads on some cores, and forward reads on others
            [8, 64, 112, 112, 3, 3, 2, 2, 1, 1, 1, 1, True],
            # requires reversed local reads on some cores, and forward reads on others, large kernel
            [32, 32, 264, 40, 5, 5, 2, 2, 2, 2, 1, 1, True],
        ],
    },
    "width_shard_tests": {
        "in_dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
        "input_specs": [
            [1, 32768, 6, 6, 2, 2, 1, 1, 0, 0, 1, 1, False],  # wide in place untilize
            [1, 16384, 8, 8, 2, 2, 1, 1, 0, 0, 1, 1, False],  # normal in place untilize
            [1, 6144, 20, 20, 11, 11, 1, 1, 5, 5, 1, 1, False],  # 11x11 kernel
        ],
    },
    "block_shard_tests": {
        "in_dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
        "input_specs": [
            [1, 4096, 16, 16, 2, 2, 1, 1, 0, 0, 1, 1, False],  # wide in place untilize
            [1, 2048, 16, 16, 2, 2, 1, 1, 0, 0, 1, 1, False],  # normal in place untilize
            # requires reversed local reads on some cores, and forward reads on others, wide in place untilize, large kernel
            [1, 4096, 16, 16, 5, 5, 2, 2, 2, 2, 1, 1, True],
            # requires reversed local reads on some cores, and forward reads on others, normal in place untilize, large kernel
            [1, 2048, 16, 16, 5, 5, 2, 2, 2, 2, 1, 1, True],
            [1, 512, 25, 25, 12, 12, 1, 1, 6, 6, 1, 1, False],  # 12x12 kernel
        ],
    },
    "in_mem_config_tests": {
        "cores": [[8, 7]],  # N300 core grid
        "input_specs": [
            # trace from openpdn_mnist test, no work on core 47 for 8x7 N300 grid
            [2, 32, 78, 78, 3, 3, 3, 3, 0, 0, 1, 1, False],
        ],
    },
    "out_mem_config_tests": {
        "in_dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
        "input_specs": [
            [1, 32, 224, 224, 3, 3, 2, 2, 1, 1, 1, 1, False],
        ],
    },
    "tiled_out_tests": {
        "in_dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
        "out_dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b],
        "input_specs": [
            [1, 320, 224, 224, 3, 3, 1, 1, 1, 1, 1, 1, False],
        ],
    },
}


@pytest.mark.parametrize("input_spec", parameters["dram_slice_tests"]["input_specs"])
@pytest.mark.parametrize("in_specs", parameters["dram_slice_tests"]["in_specs"])
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_max_pool2d_dram_slice(device, in_specs, input_spec):
    (
        in_n,
        in_c,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        ceil_mode,
        num_slices,
        shard_scheme,
        slice_type,
        skip_for_block_formats,
    ) = input_spec
    [in_dtype, output_layout] = in_specs

    if skip_for_block_formats and output_layout == ttnn.TILE_LAYOUT:
        pytest.skip("DRAM slicing cannot find a valid auto-config for this case")

    # Handle three cases:
    # 1. slice_type=None -> fully automatic (dram_slice_config=None)
    # 2. num_slices=0 -> semi-automatic (framework determines num_slices)
    # 3. num_slices>0 -> manual (explicit num_slices and slice_type)
    if slice_type is None:
        dram_slice_config = None  # Fully automatic
    else:
        dram_slice_config = ttnn.Op2DSliceConfig(num_slices=num_slices, slice_type=slice_type)
    torch_tensor_map = {}
    run_max_pool2d(
        [in_n, in_c, in_h, in_w],
        [kernel_h, kernel_w],
        [pad_h, pad_w],
        [stride_h, stride_w],
        [dilation_h, dilation_w],
        device,
        torch_tensor_map,
        in_dtype,
        shard_scheme=shard_scheme,
        ceil_mode=ceil_mode,
        nightly_skips=False,
        dram_slice_config=dram_slice_config,
        output_layout=output_layout,
        config_tensor_in_dram=False,
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
def test_max_pool2d_dram_slice_ceil_pad_program_cache(device):
    # Both calls give a 37-wide output, but the full config's ceil_pad_w is 1 for the first and 0 for the second.
    # Their last width slice differs only in that ceil padding, so each needs its own Pool2D program.
    in_n, in_c, in_h, in_w = 1, 64, 32, 74
    kernel_size, stride = [3, 3], [2, 2]
    torch.manual_seed(0)
    torch_input = torch.randn(in_n, in_c, in_h, in_w, dtype=torch.bfloat16)
    for pad_t, pad_b, pad_l, pad_r in ([0, 0, 0, 0], [0, 0, 0, 1]):
        ttnn_input = ttnn.from_torch(
            torch_input.permute(0, 2, 3, 1).reshape(1, 1, in_n * in_h * in_w, in_c),
            ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        ttnn_output = ttnn.max_pool2d(
            input_tensor=ttnn_input,
            batch_size=in_n,
            input_h=in_h,
            input_w=in_w,
            channels=in_c,
            kernel_size=kernel_size,
            stride=stride,
            padding=[pad_t, pad_b, pad_l, pad_r],
            dilation=[1, 1],
            ceil_mode=True,
            output_layout=ttnn.TILE_LAYOUT,
            dram_slice_config=ttnn.Op2DSliceConfig(num_slices=2, slice_type=SliceWidth),
        )
        padded_input = torch.nn.functional.pad(torch_input.float(), (pad_l, pad_r, pad_t, pad_b), value=-math.inf)
        torch_output = torch.nn.functional.max_pool2d(padded_input, kernel_size, stride, ceil_mode=True)
        out_h, out_w = torch_output.shape[-2:]
        ttnn_output = ttnn.to_torch(ttnn_output).float().reshape(in_n, out_h, out_w, in_c).permute(0, 3, 1, 2)
        assert torch.equal(ttnn_output, torch_output), f"padding={[pad_t, pad_b, pad_l, pad_r]}"


@pytest.mark.parametrize("input_spec", parameters["height_shard_tests"]["input_specs"])
@pytest.mark.parametrize("in_dtype", parameters["height_shard_tests"]["in_dtype"])
def test_max_pool2d_height_shard(device, in_dtype, input_spec, tensor_map):
    (
        in_n,
        in_c,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        ceil_mode,
    ) = input_spec

    run_max_pool2d(
        [in_n, in_c, in_h, in_w],
        (kernel_h, kernel_w),
        (pad_h, pad_w),
        (stride_h, stride_w),
        (dilation_h, dilation_w),
        device,
        tensor_map,
        in_dtype,
        shard_scheme=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ceil_mode=ceil_mode,
        nightly_skips=False,
        config_tensor_in_dram=True,
    )


@pytest.mark.parametrize("input_spec", parameters["width_shard_tests"]["input_specs"])
@pytest.mark.parametrize("in_dtype", parameters["width_shard_tests"]["in_dtype"])
def test_max_pool2d_width_shard(device, in_dtype, input_spec, tensor_map):
    (
        in_n,
        in_c,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        ceil_mode,
    ) = input_spec

    run_max_pool2d(
        [in_n, in_c, in_h, in_w],
        (kernel_h, kernel_w),
        (pad_h, pad_w),
        (stride_h, stride_w),
        (dilation_h, dilation_w),
        device,
        tensor_map,
        in_dtype,
        shard_scheme=ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ceil_mode=ceil_mode,
        nightly_skips=False,
        config_tensor_in_dram=True,
    )


@pytest.mark.parametrize("input_spec", parameters["block_shard_tests"]["input_specs"])
@pytest.mark.parametrize("in_dtype", parameters["block_shard_tests"]["in_dtype"])
def test_max_pool2d_block_shard(device, in_dtype, input_spec, tensor_map):
    (
        in_n,
        in_c,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        ceil_mode,
    ) = input_spec

    run_max_pool2d(
        [in_n, in_c, in_h, in_w],
        (kernel_h, kernel_w),
        (pad_h, pad_w),
        (stride_h, stride_w),
        (dilation_h, dilation_w),
        device,
        tensor_map,
        in_dtype,
        shard_scheme=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ceil_mode=ceil_mode,
        nightly_skips=False,
        config_tensor_in_dram=True,
    )


@pytest.mark.parametrize("input_spec", parameters["out_mem_config_tests"]["input_specs"])
@pytest.mark.parametrize("in_dtype", parameters["out_mem_config_tests"]["in_dtype"])
@pytest.mark.parametrize("out_memory_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG])
def test_max_pool2d_mem_config(device, in_dtype, input_spec, out_memory_config, tensor_map):
    (
        in_n,
        in_c,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        ceil_mode,
    ) = input_spec

    run_max_pool2d(
        [in_n, in_c, in_h, in_w],
        (kernel_h, kernel_w),
        (pad_h, pad_w),
        (stride_h, stride_w),
        (dilation_h, dilation_w),
        device,
        tensor_map,
        in_dtype,
        out_memory_config=out_memory_config,
        shard_scheme=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ceil_mode=ceil_mode,
        nightly_skips=False,
        config_tensor_in_dram=True,
    )


@pytest.mark.parametrize("input_spec", parameters["tiled_out_tests"]["input_specs"])
@pytest.mark.parametrize("in_dtype", parameters["tiled_out_tests"]["in_dtype"])
@pytest.mark.parametrize("out_dtype", parameters["tiled_out_tests"]["out_dtype"])
def test_max_pool2d_tiled_out(device, in_dtype, input_spec, out_dtype, tensor_map):
    output_layout = ttnn.TILE_LAYOUT

    (
        in_n,
        in_c,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        ceil_mode,
    ) = input_spec

    run_max_pool2d(
        [in_n, in_c, in_h, in_w],
        (kernel_h, kernel_w),
        (pad_h, pad_w),
        (stride_h, stride_w),
        (dilation_h, dilation_w),
        device,
        tensor_map,
        in_dtype,
        shard_scheme=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ceil_mode=ceil_mode,
        output_layout=output_layout,
        out_dtype=out_dtype,
        nightly_skips=False,
        config_tensor_in_dram=True,
    )


@pytest.mark.parametrize("input_spec", parameters["in_mem_config_tests"]["input_specs"])
@pytest.mark.parametrize("cores", parameters["in_mem_config_tests"]["cores"])
def test_max_pool2d_in_mem_config(device, input_spec, cores, tensor_map):
    (
        in_n,
        in_c,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        ceil_mode,
    ) = input_spec

    (cores_x, cores_y) = cores

    # shard shape calculations are only accurate for height sharded tensors
    shard_scheme = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    shard_orientation = ttnn.ShardOrientation.ROW_MAJOR
    in_nhw = in_n * in_h * in_w
    num_cores = cores_x * cores_y
    # we use tile shape to mimic tile based tensors passed from other ops like conv2d
    shard_height = math.ceil(math.ceil(in_nhw / num_cores) / 32) * 32
    shard_width = math.ceil(in_c / 32) * 32

    in_memory_config = ttnn.MemoryConfig(
        memory_layout=shard_scheme,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores_x - 1, cores_y - 1))}),
            [shard_height, shard_width],
            shard_orientation,
        ),
    )

    run_max_pool2d(
        [in_n, in_c, in_h, in_w],
        (kernel_h, kernel_w),
        (pad_h, pad_w),
        (stride_h, stride_w),
        (dilation_h, dilation_w),
        device,
        tensor_map,
        ttnn.bfloat16,
        in_memory_config=in_memory_config,
        ceil_mode=ceil_mode,
        nightly_skips=False,
        config_tensor_in_dram=True,
    )


def test_max_pool2d_dram_slice_rejects_zero_stride(device, expect_error):
    in_n, in_c, in_h, in_w = 1, 64, 32, 32
    ttnn_input = ttnn.from_torch(
        torch.randn(1, 1, in_n * in_h * in_w, in_c, dtype=torch.bfloat16),
        ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    with expect_error(RuntimeError, "Stride must be greater than 0"):
        ttnn.max_pool2d(
            input_tensor=ttnn_input,
            batch_size=in_n,
            input_h=in_h,
            input_w=in_w,
            channels=in_c,
            kernel_size=[3, 3],
            stride=[0, 2],
            padding=[1, 1],
            dilation=[1, 1],
            dram_slice_config=ttnn.Op2DSliceConfig(num_slices=2, slice_type=SliceWidth),
        )


# Docstring-driven tests: run ttnn.max_pool2d on every input and output case the tables and the Memory Support list of
# its docstring name, and compare with torch on the values the input tensor holds.
def _docstring_max_pool2d(
    device,
    *,
    input_dtype=ttnn.bfloat16,
    input_layout=ttnn.ROW_MAJOR_LAYOUT,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
    shard_layout=None,
    dtype=ttnn.bfloat16,
    output_layout=ttnn.ROW_MAJOR_LAYOUT,
):
    """Pools a [1, 1, N * H * W, C] input with a 3x3 kernel, stride 2 and padding 1, and checks every output value."""
    torch.manual_seed(0)
    n, h, w, c = 2, 16, 16, 64
    input_tensor = ttnn.from_torch(
        torch.randn(1, 1, n * h * w, c),
        dtype=input_dtype,
        layout=input_layout,
        device=device,
        memory_config=memory_config,
    )
    if shard_layout is not None:
        strategy = {
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ttnn.ShardStrategy.HEIGHT,
            ttnn.TensorMemoryLayout.WIDTH_SHARDED: ttnn.ShardStrategy.WIDTH,
            ttnn.TensorMemoryLayout.BLOCK_SHARDED: ttnn.ShardStrategy.BLOCK,
        }[shard_layout]
        core_grid = (
            ttnn.CoreGrid(y=2, x=2)
            if shard_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
            else ttnn.CoreGrid(y=1, x=2)
        )
        input_tensor = ttnn.to_memory_config(
            input_tensor,
            ttnn.create_sharded_memory_config(
                input_tensor.padded_shape,
                core_grid=core_grid,
                strategy=strategy,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        assert input_tensor.memory_config().buffer_type == memory_config.buffer_type
    held = ttnn.to_torch(input_tensor).float().reshape(n, h, w, c).permute(0, 3, 1, 2)

    output = ttnn.max_pool2d(
        input_tensor, n, h, w, c, [3, 3], [2, 2], [1, 1], [1, 1], dtype=dtype, output_layout=output_layout
    )
    assert (output.dtype, output.layout) == (dtype, output_layout)
    # Pooled in L1: the output is in [1, 1, N * output_h * output_w, C] format, sharded in L1.
    assert output.memory_config().is_sharded() and output.memory_config().buffer_type == ttnn.BufferType.L1
    assert list(output.shape) == [1, 1, n * 8 * 8, c]

    expected = torch.nn.functional.max_pool2d(held, 3, 2, 1).permute(0, 2, 3, 1).reshape(-1, c)
    actual = ttnn.to_torch(output).float().reshape(-1, c)[: expected.shape[0]]
    if dtype == ttnn.bfloat16:
        # The largest of the values the input holds, so every output value must match exactly.
        assert_equal(expected, actual)
    else:
        # A block-float output rounds the maximum to its format: 8-bit or 4-bit mantissas with a shared exponent.
        pcc, tolerance = {ttnn.bfloat8_b: (0.999, 0.03), ttnn.bfloat4_b: (0.96, 0.3)}[dtype]
        assert_with_pcc(expected, actual, pcc)
        assert_allclose(expected, actual, rtol=0, atol=tolerance * expected.abs().max().item())


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout", docstring_dtype_layout_params(ttnn.max_pool2d, "Supported input dtypes and layouts")
)
def test_max_pool2d_docstring_input_dtypes(device, dtype, layout):
    """Pools an input in every dtype and layout the docstring lists."""
    check_readable(dtype, layout)
    _docstring_max_pool2d(device, input_dtype=dtype, input_layout=layout)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout", docstring_dtype_layout_params(ttnn.max_pool2d, "Supported output dtypes and layouts")
)
def test_max_pool2d_docstring_output_dtypes(device, dtype, layout):
    """Gives an output in every dtype and layout the docstring lists."""
    check_readable(dtype, layout)
    _docstring_max_pool2d(device, dtype=dtype, output_layout=layout)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.max_pool2d))
def test_max_pool2d_docstring_interleaved_input(device, buffer_type):
    """Pools an interleaved input in every buffer type the docstring lists."""
    _docstring_max_pool2d(device, memory_config=interleaved_memory_config(buffer_type))


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("shard_layout, buffer_type", docstring_sharded_params(ttnn.max_pool2d, "Sharded"))
def test_max_pool2d_docstring_sharded_input(device, shard_layout, buffer_type):
    """Pools a sharded input in every shard layout and buffer type the docstring lists."""
    check_readable(shard_layout, buffer_type)
    _docstring_max_pool2d(device, memory_config=interleaved_memory_config(buffer_type), shard_layout=shard_layout)

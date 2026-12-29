# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from loguru import logger
import torch
import pytest
import ttnn
import torch.nn as nn
from tests.ttnn.utils_for_testing import check_with_pcc
from tt_py_test_utils_common.utility_functions import skip_for_blackhole, skip_with_watcher

from tests.ttnn.unit_tests.operations.conv.test_conv3d import (
    setup_conv3d_test,
    create_conv3d_config,
    reshape_output,
    run_conv3d_test,
    prepare_input_tensor,
    _out_size,
    apply_logical_pad_mask,
    ALIGNMENT,
    test_conv3d_fp32_operand_split as run_conv3d_fp32_operand_split,
    test_conv3d_cache_address as run_conv3d_cache_address,
    test_conv3d_cache_hash as run_conv3d_cache_hash,
)

# Test configuration constants
PCC_TOLERANCE = 0.99
HIGH_PRECISION_PCC = 0.9999


@pytest.mark.parametrize(
    "expected_arch,input_shape,out_channels,grid_size,blocking",
    [
        # 8x8 Wormhole: H is split as 2+2+1+0 for each (C_out, T) pair, leaving 15 interleaved
        # H-partition assignments with no work. The 45 active assignments use Chain placement.
        pytest.param(
            ttnn.device.Arch.WORMHOLE_B0,
            (1, 64, 5, 5, 5),
            160,
            (8, 8),
            (64, 32, 1, 1, 1),
        ),
        # Compacting away idle H partitions fits three strips in nine rows, switching Chain to Mcast.
        pytest.param(
            ttnn.device.Arch.BLACKHOLE,
            (1, 64, 7, 12, 5),
            96,
            (11, 10),
            (64, 32, 1, 1, 1),
            id="blackhole_chain_to_mcast",
        ),
    ],
)
def test_conv3d_core_placement_with_idle_partitions(
    device, expected_arch, input_shape, out_channels, grid_size, blocking
):
    if device.arch() != expected_arch:
        pytest.skip(f"Case targets {expected_arch}, running on {device.arch()}")

    C_in_block, C_out_block, T_out_block, H_out_block, W_out_block = blocking
    config = create_conv3d_config(
        T_out_block=T_out_block,
        H_out_block=H_out_block,
        W_out_block=W_out_block,
        C_out_block=C_out_block,
        C_in_block=C_in_block,
        compute_with_storage_grid_size=grid_size,
    )
    run_conv3d_test(
        device,
        input_shape,
        out_channels,
        kernel_size=(3, 3, 3),
        stride=(1, 1, 1),
        groups=1,
        padding=(0, 1, 1),
        padding_mode="zeros",
        grid_size=grid_size,
        config=config,
    )


def compute_conv3d_tensor_2d_shape(input_shape):
    """Compute the 2D physical shape of a Conv3D input tensor.

    Conv3D input is (B, C, T, H, W) in PyTorch format.
    On device after permute, it becomes (B, T, H, W, C_aligned) in ROW_MAJOR.
    Physical 2D shape is (B*T*H*W, C_aligned).

    Returns:
        tuple: (height, width) where height = B*T*H*W, width = C_aligned
    """
    B, C, T, H, W = input_shape
    # Channel dimension is aligned to ALIGNMENT (32)
    C_aligned = C if C % ALIGNMENT == 0 else C + (ALIGNMENT - C % ALIGNMENT)
    height = B * T * H * W
    width = C_aligned
    return height, width


def create_sharded_memory_config(layout_type, grid_size, input_shape, min_shard_width=ALIGNMENT):
    """Create a sharded memory configuration for Conv3D testing.

    Args:
        layout_type: "height_sharded", "width_sharded", or "block_sharded"
        grid_size: Device grid size
        input_shape: Conv3D input shape (B, C, T, H, W)

    Returns:
        ttnn.MemoryConfig for the specified sharding layout
    """
    height, width = compute_conv3d_tensor_2d_shape(input_shape)

    logger.debug(f"Creating {layout_type} config for tensor 2D shape: ({height}, {width})")

    if layout_type == "height_sharded":
        # Shard along height (B*T*H*W dimension)
        # Use as many cores as possible while ensuring even division
        max_cores = grid_size.x * grid_size.y
        num_cores = 1
        for n in range(1, min(max_cores, height) + 1):
            if height % n == 0:
                num_cores = n

        shard_height = height // num_cores
        shard_width = width

        # Create core grid - distribute cores row-wise
        cores_x = min(num_cores, grid_size.x)
        cores_y = (num_cores + cores_x - 1) // cores_x
        shard_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(cores_x - 1, cores_y - 1),
                )
            }
        )
        memory_layout = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        orientation = ttnn.ShardOrientation.ROW_MAJOR

        logger.debug(f"HEIGHT_SHARDED: {num_cores} cores, shard shape: ({shard_height}, {shard_width})")

    elif layout_type == "width_sharded":
        # Shard along width (C_aligned dimension)
        # Use as many cores as possible while ensuring even division
        max_cores = grid_size.x * grid_size.y
        num_cores = 1
        for n in range(1, min(max_cores, width) + 1):
            if width % n == 0:
                num_cores = n

        shard_height = height
        shard_width = width // num_cores

        # Create core grid - distribute cores column-wise
        cores_y = min(num_cores, grid_size.y)
        cores_x = (num_cores + cores_y - 1) // cores_y
        shard_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(cores_x - 1, cores_y - 1),
                )
            }
        )
        memory_layout = ttnn.TensorMemoryLayout.WIDTH_SHARDED
        orientation = ttnn.ShardOrientation.ROW_MAJOR

        logger.debug(f"WIDTH_SHARDED: {num_cores} cores, shard shape: ({shard_height}, {shard_width})")

    elif layout_type == "block_sharded":
        # Block sharding: shard along both height and width
        # Find factors that evenly divide both dimensions
        max_cores_x = min(grid_size.x, 8)
        max_cores_y = min(grid_size.y, 8)

        # Find best core grid that evenly divides both dimensions
        # For BLOCK_SHARDED: cores_x divides width, cores_y divides height.
        # Also keep shard_width aligned to ALIGNMENT to avoid invalid layouts.
        cores_x = 1
        cores_y = 1
        for cy in range(1, max_cores_y + 1):
            for cx in range(1, max_cores_x + 1):
                if height % cy == 0 and width % cx == 0:
                    shard_width_candidate = width // cx
                    if shard_width_candidate < min_shard_width or shard_width_candidate % min_shard_width != 0:
                        continue
                    if cx * cy > cores_x * cores_y:
                        cores_x = cx
                        cores_y = cy

        if cores_x == 1 and cores_y == 1:
            raise ValueError(
                f"Cannot create BLOCK_SHARDED config: no valid core grid found for "
                f"tensor shape ({height}, {width}) with grid_size ({grid_size.x}, {grid_size.y})"
            )

        shard_height = height // cores_y
        shard_width = width // cores_x

        shard_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(cores_x - 1, cores_y - 1),
                )
            }
        )
        memory_layout = ttnn.TensorMemoryLayout.BLOCK_SHARDED
        orientation = ttnn.ShardOrientation.ROW_MAJOR

        logger.debug(f"BLOCK_SHARDED: grid ({cores_x}, {cores_y}), shard: ({shard_height}, {shard_width})")

    else:
        raise ValueError(f"Unsupported layout_type: {layout_type}")

    shard_spec = ttnn.ShardSpec(shard_grid, [shard_height, shard_width], orientation)
    return ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, shard_spec)


def run_conv3d_with_memory_config(
    device,
    input_shape,
    out_channels,
    kernel_size,
    stride,
    padding,
    padding_mode,
    groups=1,
    input_mem_config=None,
    output_mem_config=None,
    C_in_block=0,
):
    """Run conv3d test with specified memory configurations.

    Returns:
        Tuple of (tt_output, gt_output) for comparison
    """
    # Setup test
    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape,
        out_channels,
        kernel_size,
        stride,
        groups,
        padding,
        padding_mode,
        device,
    )
    N, D_out, H_out, W_out = output_dims

    # Keep the default path aligned with the unit tests: unprepared weights when auto-blocking,
    # prepared weights only when an explicit input blocking is requested.
    tt_weight = ttnn.from_torch(conv3d_module.weight.data, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
    if C_in_block > 0:
        tt_weight = ttnn.experimental.prepare_conv3d_weights(
            weight_tensor=tt_weight, groups=groups, C_in_block=C_in_block, alignment=ALIGNMENT, device=device
        )
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )

    # Convert input to specified memory config if provided
    if input_mem_config is not None:
        try:
            tt_input = ttnn.to_memory_config(tt_input, input_mem_config)
        except Exception as e:
            pytest.skip(f"Incompatible input memory configuration: {e}")

    # Create config
    grid_size = device.compute_with_storage_grid_size()
    config = create_conv3d_config(C_in_block=C_in_block, compute_with_storage_grid_size=grid_size)

    # Run conv3d
    conv3d_kwargs = {
        "input_tensor": tt_input,
        "weight_tensor": tt_weight,
        "device": device,
        "bias_tensor": tt_bias,
        "dtype": ttnn.bfloat16,
        "output_channels": out_channels,
        "kernel_size": kernel_size,
        "stride": stride,
        "padding": padding,
        "padding_mode": padding_mode,
        "groups": groups,
        "config": config,
        "compute_kernel_config": kernel_config,
    }

    # Add output memory config if specified
    if output_mem_config is not None:
        conv3d_kwargs["memory_config"] = output_mem_config

    try:
        tt_output = ttnn.experimental.conv3d(**conv3d_kwargs)
    except Exception as e:
        if "shard width" in str(e).lower() and "aligned" in str(e):
            pytest.xfail(f"Sharded input has unaligned shard width: {e}")
        elif output_mem_config is not None:
            pytest.skip(f"Output memory configuration not supported: {e}")
        else:
            raise

    # Convert output to interleaved for comparison if needed
    if output_mem_config is not None:
        tt_output = ttnn.to_memory_config(tt_output, ttnn.DRAM_MEMORY_CONFIG)

    # Reshape output
    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    return tt_output, gt_output


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("C_in", [12, 64])
@pytest.mark.parametrize("C_out", [32, 64])
@pytest.mark.parametrize("T", [3, 5])
@pytest.mark.parametrize("H", [4, 6])
@pytest.mark.parametrize("W", [5, 7])
@pytest.mark.parametrize("kernel_size", [(3, 3, 3)], ids=["kernel_333"])
@pytest.mark.parametrize(
    "stride",
    [
        (1, 1, 1),
        (1, 3, 5),
    ],
    ids=["stride_111", "stride_135"],
)
@pytest.mark.parametrize("groups", [1, 2, 4], ids=["groups_1", "groups_2", "groups_4"])
@pytest.mark.parametrize("padding", [(0, 1, 1), (1, 1, 1)], ids=["padding_011", "padding_111"])
@pytest.mark.parametrize("padding_mode", ["zeros", "replicate"])
def test_conv3d_sweep_shapes(
    device,
    B,
    C_in,
    C_out,
    T,
    H,
    W,
    kernel_size,
    stride,
    groups,
    padding,
    padding_mode,
):
    input_shape = (B, C_in, T, H, W)
    out_channels = C_out
    kernel_size = kernel_size
    stride = stride
    groups = groups
    padding = padding
    padding_mode = padding_mode
    grid_size = device.compute_with_storage_grid_size()
    run_conv3d_test(
        device, input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, grid_size=grid_size
    )


@pytest.mark.parametrize("B", [1])
@pytest.mark.parametrize("C_in", [64])
@pytest.mark.parametrize("C_out", [64])
@pytest.mark.parametrize("T", [5])
@pytest.mark.parametrize("H", [6])
@pytest.mark.parametrize("W", [7])
@pytest.mark.parametrize("kernel_size", [(3, 3, 3)], ids=["kernel_333"])
@pytest.mark.parametrize(
    "stride",
    [
        (1, 1, 1),
    ],
    ids=["stride_111"],
)
@pytest.mark.parametrize("groups", [1, 2, 4], ids=["groups_1", "groups_2", "groups_4"])
@pytest.mark.parametrize(
    "padding",
    [
        (0, 0, 0),
        (1, 1, 1),
        (1, 0, 0),
        (1, 1, 1),
        (2, 0, 1),
        (3, 2, 1),
        (3, 3, 3),
    ],
    ids=[
        "padding_000",
        "padding_011",
        "padding_100",
        "padding_111",
        "padding_201",
        "padding_321",
        "padding_333",
    ],
)
@pytest.mark.parametrize("padding_mode", ["zeros", "replicate"])
def test_conv3d_sweep_padding(device, B, C_in, C_out, T, H, W, kernel_size, stride, groups, padding, padding_mode):
    if padding == (0, 0, 0) and padding_mode == "replicate":
        pytest.skip("Skipping padding (0, 0, 0) and padding_mode replicate because it's duplicate")
    input_shape = (B, C_in, T, H, W)
    out_channels = C_out
    kernel_size = kernel_size
    stride = stride
    groups = groups
    padding = padding
    padding_mode = padding_mode
    grid_size = device.compute_with_storage_grid_size()
    run_conv3d_test(
        device,
        input_shape,
        out_channels,
        kernel_size,
        stride,
        groups,
        padding,
        padding_mode,
        grid_size=grid_size,
    )


@pytest.mark.parametrize(
    "dilation", [(1, 1, 1), (2, 2, 2), (1, 2, 3)], ids=["dilation_111", "dilation_222", "dilation_123"]
)
@pytest.mark.parametrize("padding_mode", ["zeros", "replicate"])
def test_conv3d_dilation(device, dilation, padding_mode):
    input_shape = (1, 16, 5, 8, 9)
    out_channels = 32
    kernel_size = (3, 3, 3)
    stride = (1, 1, 1)
    padding = (0, 1, 1)
    groups = 1
    grid_size = device.compute_with_storage_grid_size()
    run_conv3d_test(
        device,
        input_shape,
        out_channels,
        kernel_size,
        stride,
        groups,
        padding,
        padding_mode,
        grid_size=grid_size,
        dilation=dilation,
    )


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode",
    [
        [(1, 128, 16, 16, 16), 128, (3, 3, 3), (1, 1, 1), 2, (0, 1, 1), "replicate"],
        [(3, 64, 8, 8, 8), 64, (3, 3, 3), (1, 1, 1), 2, (0, 1, 1), "zeros"],
    ],
)
@pytest.mark.timeout(1000)
def test_conv3d_sweep_blocks(
    device,
    input_shape,
    out_channels,
    kernel_size,
    stride,
    groups,
    padding,
    padding_mode,
):
    """
    For a specific shape, sweep through different block sizes.
    Constrain the sweep such that the num_patches in a block doesn't exceed 64
    """
    import math

    grid_size = device.compute_with_storage_grid_size()
    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, device
    )
    N, D_out, H_out, W_out = output_dims
    C = input_shape[1]
    C_in_blocks = filter(lambda x: C % x == 0, range(32, C + 1, 32))
    C_out_blocks = filter(lambda x: out_channels % x == 0, range(32, out_channels + 1, 32))
    T_out_blocks = [2**i for i in range(int(math.log2(D_out)))]
    H_out_blocks = [2**i for i in range(int(math.log2(H_out)))]
    W_out_blocks = [2**i for i in range(int(math.log2(W_out)))]

    MAX_NUM_PATCHES_IN_BLOCK = 64
    prev_C_in_block = None

    import itertools

    for C_in_block, C_out_block, T_out_block, H_out_block, W_out_block in itertools.product(
        C_in_blocks, C_out_blocks, T_out_blocks, H_out_blocks, W_out_blocks
    ):
        num_patches_in_block = T_out_block * H_out_block * W_out_block
        if num_patches_in_block > MAX_NUM_PATCHES_IN_BLOCK:
            continue
        if (C_in_block == 128 or C_out_block == 128) and num_patches_in_block > 32:
            continue

        logger.info(f"Testing {C_in_block}, {C_out_block}, {T_out_block}, {H_out_block}, {W_out_block}")
        # Prepare weights with specified C_in_block
        if prev_C_in_block != C_in_block:
            # Only prepare if changing C_in_block
            w = conv3d_module.weight.data
            tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
            tt_weight = ttnn.experimental.prepare_conv3d_weights(
                weight_tensor=tt_weight, groups=groups, C_in_block=C_in_block, alignment=32, device=device
            )
            tt_bias = ttnn.from_torch(
                conv3d_module.bias.data.reshape(1, -1),
                device=device,
                dtype=ttnn.DataType.BFLOAT16,
                layout=ttnn.TILE_LAYOUT,
                pad_value=0,
            )
            prev_C_in_block = C_in_block

        config = create_conv3d_config(
            T_out_block=T_out_block,
            H_out_block=H_out_block,
            W_out_block=W_out_block,
            C_out_block=C_out_block,
            C_in_block=C_in_block,
            compute_with_storage_grid_size=grid_size,
        )

        tt_output = ttnn.experimental.conv3d(
            input_tensor=tt_input,
            weight_tensor=tt_weight,
            device=device,
            bias_tensor=tt_bias,
            dtype=ttnn.bfloat16,
            output_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode=padding_mode,
            groups=groups,
            config=config,
            compute_kernel_config=kernel_config,
        )
        # Reshape output and verify results
        tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

        assert tt_output.shape == gt_output.shape
        pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.99)
        assert pcc_passed, (
            f"{pcc_message} on "
            f"C_out_block={C_out_block}, T_out_block={T_out_block}, "
            f"W_out_block={W_out_block}, H_out_block={H_out_block}, "
            f"C_in_block={C_in_block}"
        )


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, blocking",
    [
        [(1, 96, 3, 16, 16), 3, (3, 3, 3), (1, 1, 1), 1, (1, 1, 1), "zeros", (96, 32, 2, 8, 8)],
    ],
    ids=["c_out_3_t_leftover"],
)
def test_conv3d_streaming_output_t_leftover(
    device, input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, blocking
):
    """Regression test for issue #44792: streaming output with a partial T block."""
    C_in_block, C_out_block, T_out_block, H_out_block, W_out_block = blocking

    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, device
    )
    N, D_out, H_out, W_out = output_dims

    w = conv3d_module.weight.data
    tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )

    config = create_conv3d_config(
        T_out_block=T_out_block,
        H_out_block=H_out_block,
        W_out_block=W_out_block,
        C_out_block=C_out_block,
        C_in_block=C_in_block,
        # Keep sequential spatial blocks on one core so the partial T block is followed by another CB read.
        compute_with_storage_grid_size=(1, 1),
    )

    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=ttnn.bfloat16,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        padding_mode=padding_mode,
        groups=groups,
        config=config,
        compute_kernel_config=kernel_config,
    )

    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    max_abs_diff = (tt_output - gt_output).abs().max().item()
    logger.info(f"Conv3d streaming T-leftover: {pcc_message}, max_abs_diff={max_abs_diff:.4f}")
    assert pcc_passed, pcc_message
    assert max_abs_diff < 0.1, f"Expected aligned output, got max_abs_diff={max_abs_diff}"


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode",
    [
        # C_in=4, kernel=3x3x3 → patch_size=3*3*3*32=864 (C_in padded to 32)
        [(1, 4, 8, 28, 28), 16, (3, 3, 3), (1, 1, 1), 1, (0, 0, 0), "zeros"],
        # C_in=3, kernel=3x3x3 → patch_size=3*3*3*32=864 (C_in padded to 32)
        [(1, 3, 8, 14, 14), 32, (3, 3, 3), (1, 1, 1), 1, (1, 1, 1), "zeros"],
        # C_in=12, kernel=3x3x3 → patch_size=3*3*3*12=324 (not multiple of 32)
        [(1, 12, 8, 10, 10), 32, (3, 3, 3), (1, 1, 1), 1, (0, 1, 1), "zeros"],
        # C_in=12, kernel=1x1x1 → patch_size=1*1*1*12=12 (not multiple of 32)
        [(1, 12, 8, 10, 10), 32, (1, 1, 1), (1, 1, 1), 1, (0, 0, 0), "zeros"],
    ],
    ids=[
        "issue_39103_C4_k333",
        "C3_k333_pad",
        "C12_k333_non_aligned_patch",
        "C12_k111_non_aligned_patch",
    ],
)
def test_conv3d_non_aligned_patch_size(
    device, input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode
):
    """Regression test for issue #39103: conv3d with non tile-aligned patch_size (kD*kH*kW*C_in_block)."""
    grid_size = device.compute_with_storage_grid_size()
    run_conv3d_test(
        device, input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, grid_size=grid_size
    )


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, blocking",
    [
        [
            (1, 768, 4, 60, 106),
            768,
            (3, 3, 3),
            (1, 1, 1),
            1,
            (0, 1, 1),
            "replicate",
            (128, 96, 1, 2, 16),
        ],  # Best blocking found so far
        [
            (1, 768, 4, 60, 106),
            768,
            (3, 3, 3),
            (1, 1, 1),
            2,
            (0, 1, 1),
            "replicate",
            (128, 96, 1, 2, 16),
        ],  # Best blocking found so far
        [
            (1, 512, 11, 120, 212),
            512,
            (3, 3, 3),
            (1, 1, 1),
            1,
            (0, 1, 1),
            "replicate",
            (128, 128, 1, 8, 4),
        ],  # Best blocking found so far
        [
            (1, 512, 11, 120, 212),
            512,
            (3, 3, 3),
            (1, 1, 1),
            2,
            (0, 1, 1),
            "replicate",
            (128, 128, 1, 8, 4),
        ],  # Best blocking found so far
        [
            (1, 256, 21, 240, 424),
            256,
            (3, 3, 3),
            (1, 1, 1),
            1,
            (0, 1, 1),
            "replicate",
            (128, 128, 4, 4, 2),
        ],  # Best blocking found so far
        [
            (1, 128, 21, 480, 848),
            128,
            (3, 3, 3),
            (1, 1, 1),
            1,
            (0, 1, 1),
            "replicate",
            (128, 128, 1, 2, 16),
        ],  # Best blocking found so far
    ],
    ids=["variant1", "variant2", "variant3", "variant4", "variant5", "variant6"],
)
def test_conv3d_mochi_shapes(
    device,
    input_shape,
    out_channels,
    kernel_size,
    stride,
    groups,
    padding,
    padding_mode,
    blocking,
    is_ci_env,
):
    if out_channels == 128 or out_channels == 256:
        pytest.skip("Skipping test for 128 out channels on CI due to host OOM")

    C_in_block, C_out_block, T_out_block, H_out_block, W_out_block = blocking
    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, device
    )
    N, D_out, H_out, W_out = output_dims
    C = input_shape[1]

    # Prepare weights with specified C_in_block
    config = create_conv3d_config(
        T_out_block=T_out_block,
        H_out_block=H_out_block,
        W_out_block=W_out_block,
        C_out_block=C_out_block,
        C_in_block=C_in_block,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
    )
    w = conv3d_module.weight.data
    tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=tt_weight, groups=groups, C_in_block=C_in_block, alignment=32, device=device
    )
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )

    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=ttnn.bfloat16,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        padding_mode=padding_mode,
        groups=groups,
        config=config,
        compute_kernel_config=kernel_config,
    )
    # Reshape output and verify results
    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    logger.info(f"{pcc_message}")
    assert pcc_passed, pcc_message


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, padding, padding_mode",
    [
        # Use shapes where dimensions divide evenly for sharding
        # B*T*H*W must be divisible, C must be aligned to 32
        [(1, 64, 4, 8, 8), 64, (3, 3, 3), (1, 1, 1), (0, 1, 1), "zeros"],
        [(2, 32, 4, 4, 4), 32, (3, 3, 3), (1, 1, 1), (0, 1, 1), "replicate"],
    ],
)
@pytest.mark.parametrize(
    "input_layout",
    ["interleaved", "height_sharded", "width_sharded", "block_sharded"],
)
def test_conv3d_sharded_layouts(
    device,
    input_shape,
    out_channels,
    kernel_size,
    stride,
    padding,
    padding_mode,
    input_layout,
):
    """Test Conv3d with various input memory layouts.

    This test validates that Conv3d works correctly with different memory layouts,
    leveraging TensorAccessor's unified memory access for sharded tensors.
    """
    torch.manual_seed(42)

    grid_size = device.compute_with_storage_grid_size()

    # Create input memory config
    C_in_block = 0
    min_shard_width = ALIGNMENT
    if input_layout == "interleaved":
        input_mem_config = None  # Use default interleaved
    else:
        try:
            if input_layout == "block_sharded":
                # Ensure shard width can hold a full C_in_block row
                C_in_block = ALIGNMENT
                min_shard_width = C_in_block
            input_mem_config = create_sharded_memory_config(
                input_layout, grid_size, input_shape, min_shard_width=min_shard_width
            )
        except Exception as e:
            pytest.skip(f"Cannot create {input_layout} config for shape {input_shape}: {e}")

    # Run test
    tt_output, gt_output = run_conv3d_with_memory_config(
        device,
        input_shape,
        out_channels,
        kernel_size,
        stride,
        padding,
        padding_mode,
        input_mem_config=input_mem_config,
        C_in_block=C_in_block,
    )

    # Validate results
    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=PCC_TOLERANCE)
    logger.info(f"Conv3d with {input_layout} input: {pcc_message}")
    assert pcc_passed, f"{pcc_message} - {input_layout} input failed"


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, padding, padding_mode",
    [
        [(1, 64, 4, 8, 8), 64, (3, 3, 3), (1, 1, 1), (0, 1, 1), "zeros"],
    ],
)
def test_conv3d_sharded_output(device, input_shape, out_channels, kernel_size, stride, padding, padding_mode):
    """Test Conv3d with sharded output memory configuration.

    This test validates that Conv3d can produce output directly in sharded layout,
    which is important for chaining operations without intermediate conversions.
    """
    torch.manual_seed(42)

    grid_size = device.compute_with_storage_grid_size()

    try:
        output_mem_config = create_sharded_memory_config("height_sharded", grid_size, input_shape)
    except Exception as e:
        pytest.skip(f"Cannot create sharded output config: {e}")

    # Run test
    tt_output, gt_output = run_conv3d_with_memory_config(
        device,
        input_shape,
        out_channels,
        kernel_size,
        stride,
        padding,
        padding_mode,
        output_mem_config=output_mem_config,
    )

    # Validate results
    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=PCC_TOLERANCE)
    logger.info(f"Conv3d with sharded output: {pcc_message}")
    assert pcc_passed, f"{pcc_message} - sharded output failed"


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, padding, padding_mode",
    [
        [(1, 64, 4, 8, 8), 64, (3, 3, 3), (1, 1, 1), (0, 1, 1), "zeros"],
        [(1, 32, 4, 4, 4), 32, (3, 3, 3), (1, 1, 1), (0, 1, 1), "replicate"],
    ],
)
def test_conv3d_interleaved_vs_sharded_equivalence(
    device, input_shape, out_channels, kernel_size, stride, padding, padding_mode
):
    """Test numerical equivalence between interleaved and sharded layouts.

    This test validates that TensorAccessor provides correct unified access
    by comparing results from interleaved and sharded inputs.
    """
    torch.manual_seed(42)

    grid_size = device.compute_with_storage_grid_size()

    # Run with interleaved input
    tt_output_interleaved, gt_output = run_conv3d_with_memory_config(
        device, input_shape, out_channels, kernel_size, stride, padding, padding_mode
    )

    # Run with sharded input
    try:
        sharded_mem_config = create_sharded_memory_config("height_sharded", grid_size, input_shape)
    except Exception as e:
        pytest.skip(f"Cannot create sharded config: {e}")

    tt_output_sharded, _ = run_conv3d_with_memory_config(
        device,
        input_shape,
        out_channels,
        kernel_size,
        stride,
        padding,
        padding_mode,
        input_mem_config=sharded_mem_config,
    )

    # Compare outputs (should be nearly identical)
    pcc_passed, pcc_message = check_with_pcc(tt_output_interleaved, tt_output_sharded, pcc=HIGH_PRECISION_PCC)
    logger.info(f"Interleaved vs Sharded equivalence: {pcc_message}")
    assert pcc_passed, f"{pcc_message} - Layouts produce different results"

    # Also verify against PyTorch ground truth
    pcc_passed_gt, pcc_message_gt = check_with_pcc(gt_output, tt_output_sharded, pcc=PCC_TOLERANCE)
    logger.info(f"Sharded vs PyTorch: {pcc_message_gt}")
    assert pcc_passed_gt, f"{pcc_message_gt} - Sharded output differs from PyTorch"


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, padding, padding_mode",
    [
        # Issue #35436: large C_in with default config caused L1 OOM because C_in_block
        # defaulted to full C_in, making patch_size = 3*3*3*768 = 20736 elements (648 tiles).
        # Fixed by defaulting C_in_block to TILE_WIDTH (32).
        # Using small spatial dims to keep runtime reasonable; the bug is in C_in blocking, not spatial size.
        [(1, 768, 4, 8, 8), 768, (3, 3, 3), (1, 1, 1), (0, 1, 1), "zeros"],
    ],
    ids=["issue_35436_large_c_in"],
)
def test_conv3d_auto_blocking_large_c_in(device, input_shape, out_channels, kernel_size, stride, padding, padding_mode):
    """Regression test for issue #35436: default conv3d config L1 OOM with large C_in.

    When C_in is large (768) and no config is provided, auto-blocking must pick a
    C_in_block small enough to fit circular buffers in L1.
    """
    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, 1, padding, padding_mode, device
    )
    N, D_out, H_out, W_out = output_dims

    w = conv3d_module.weight.data
    tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )

    # No config — relies on auto-blocking defaults
    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=ttnn.bfloat16,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        padding_mode=padding_mode,
        groups=1,
        compute_kernel_config=kernel_config,
    )

    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    logger.info(f"Conv3d auto-blocking large C_in (issue #35436): {pcc_message}")
    assert pcc_passed, pcc_message


@skip_with_watcher("Skipping test with watcher enabled due to failure, see github issue #37184")
def test_conv3d_program_cache_batch_size(device):
    """Regression for issue #44565: B=1 then B=2 on the same device used to produce garbage output for B=2."""
    grid_size = device.compute_with_storage_grid_size()
    out_channels = 64
    kernel_size = (3, 3, 3)
    stride = (1, 1, 1)
    groups = 1
    padding = (0, 1, 1)
    padding_mode = "zeros"

    for B in (1, 2):
        input_shape = (B, 12, 8, 10, 9)
        run_conv3d_test(
            device,
            input_shape,
            out_channels,
            kernel_size,
            stride,
            groups,
            padding,
            padding_mode,
            grid_size=grid_size,
        )


# C_in=64 (aligns to 64 > 32): the old fixed prepare default (32) split the weight into 2 blocks
# while the conv default (0 = full) used 1, so the matmul contracted mismatched rows. C_in=32 hid it.
@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, padding",
    [[(1, 64, 8, 10, 9), 64, (3, 3, 3), (1, 1, 1), (0, 1, 1)]],
    ids=["c64_k333"],
)
def test_conv3d_prepare_default_blocking(device, input_shape, out_channels, kernel_size, stride, padding):
    """prepare_conv3d_weights and conv3d must agree on C_in_block when both use defaults (issue #47316)."""
    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, 1, padding, "zeros", device
    )
    N, D_out, H_out, W_out = output_dims

    # Default config (C_in_block unset == 0) and default prepare blocking (C_in_block omitted).
    config = create_conv3d_config(compute_with_storage_grid_size=device.compute_with_storage_grid_size())

    w = conv3d_module.weight.data
    tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=tt_weight, groups=1, alignment=ALIGNMENT, device=device
    )
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )

    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=ttnn.bfloat16,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        padding_mode="zeros",
        groups=1,
        config=config,
        compute_kernel_config=kernel_config,
    )

    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    logger.info(f"Compare conv3d (default blocking) torch vs ttnn: {pcc_message}")
    assert pcc_passed, pcc_message


def test_conv3d_preprepared_weight_no_config(device):
    """Pre-prepared (rank-2) weight + no config: conv3d's fallback C_in_block must match
    prepare's default, since it does not re-block the weight (issue #47316). C_in=64."""
    input_shape, out_channels, kernel_size, stride, padding = (1, 64, 8, 10, 9), 64, (3, 3, 3), (1, 1, 1), (0, 1, 1)
    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, 1, padding, "zeros", device
    )
    N, D_out, H_out, W_out = output_dims

    # Prepare the weight separately with default blocking, yielding a rank-2 tensor.
    w = conv3d_module.weight.data
    tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=tt_weight, groups=1, alignment=ALIGNMENT, device=device
    )
    assert len(tt_weight.shape) == 2
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )

    # No config -> the op's fallback default blocking must match the prepared weight.
    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=ttnn.bfloat16,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        padding_mode="zeros",
        groups=1,
        compute_kernel_config=kernel_config,
    )

    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)
    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    logger.info(f"Compare conv3d (pre-prepared weight, no config) torch vs ttnn: {pcc_message}")
    assert pcc_passed, pcc_message


def test_conv3d_preprepared_large_kernel_no_config(device):
    """Pre-prepared (rank-2) weight + no config for the Qwen2.5-VL patch-embed shape
    (C_in=3, kernel=stride=(2,14,14), out=1280). A full-channel default block put the
    whole K reduction in one matmul block and overflowed L1; the minimal-block default
    (shared by prepare and conv3d) both fits L1 and matches the prepared weight (#42146)."""
    input_shape, out_channels, kernel_size, stride, padding = (
        (8, 3, 2, 14, 14),
        1280,
        (2, 14, 14),
        (2, 14, 14),
        (0, 0, 0),
    )
    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, 1, padding, "zeros", device
    )
    N, D_out, H_out, W_out = output_dims

    # Prepare with default blocking -> rank-2 weight.
    w = conv3d_module.weight.data
    tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=tt_weight, groups=1, alignment=ALIGNMENT, device=device
    )
    assert len(tt_weight.shape) == 2
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )

    # No config -> default minimal block; must fit L1 and match the prepared weight.
    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=ttnn.bfloat16,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        padding_mode="zeros",
        groups=1,
        compute_kernel_config=kernel_config,
    )

    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)
    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    logger.info(f"Compare conv3d (pre-prepared large kernel, no config) torch vs ttnn: {pcc_message}")
    assert pcc_passed, pcc_message


def test_conv3d_fp32_exact_tail(device):
    """Gate for the fp32-exact tail (use_fp32_exact): SFPU reduction/bias + UnpackToDestFp32.

    True fp32 end to end, HiFi4, bias on, scored against a float64 golden. Two assertions,
    each catching a return of the tail's TF32 roundings:
      1. rel RMSE <= 1.35e-3 per blocking. Measured with the exact tail: 1.155e-3 at both
         blockings (the matmul's own Src-truncation floor). Measured without it: 1.507e-3
         single-block, 1.638e-3 at C_in_block=32.
      2. Blocking invariance: error at C_in_block=32 (multi-block, reduction branch) within
         5% of full-C (single block, bias/untilize only). Measured spread: 0.0% with the
         exact tail, 8.7% without (the per-block partial reload).
    """
    torch.manual_seed(42)
    input_shape = (1, 128, 4, 6, 6)
    out_channels = 32
    kernel_size = (3, 3, 3)
    padding = (0, 1, 1)
    N, C, D, H, W = input_shape

    input_tensor = torch.randn(input_shape, dtype=torch.float32)
    conv3d_module = nn.Conv3d(C, out_channels, kernel_size=kernel_size, padding=padding, bias=True)
    with torch.no_grad():
        golden = (
            torch.nn.functional.conv3d(
                input_tensor.double(),
                conv3d_module.weight.data.double(),
                conv3d_module.bias.data.double(),
                padding=padding,
            )
        ).float()
    D_out = _out_size(D, padding[0], 1, kernel_size[0], 1)
    H_out = _out_size(H, padding[1], 1, kernel_size[1], 1)
    W_out = _out_size(W, padding[2], 1, kernel_size[2], 1)

    kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    tt_input = prepare_input_tensor(input_tensor, C, device, dtype=ttnn.DataType.FLOAT32)

    errors = {}
    grid_size = device.compute_with_storage_grid_size()
    for c_in_block in (C, 32):  # full-C: single block (bias/untilize); 32: 4 blocks (reduction too)
        config = create_conv3d_config(
            C_in_block=c_in_block, weights_dtype=ttnn.DataType.FLOAT32, compute_with_storage_grid_size=grid_size
        )
        tt_weight = ttnn.from_torch(conv3d_module.weight.data, dtype=ttnn.DataType.FLOAT32, pad_value=0)
        tt_weight = ttnn.experimental.prepare_conv3d_weights(
            weight_tensor=tt_weight, groups=1, C_in_block=config.C_in_block, alignment=ALIGNMENT, device=device
        )
        tt_bias = ttnn.from_torch(
            conv3d_module.bias.data.reshape(1, -1),
            device=device,
            dtype=ttnn.DataType.FLOAT32,
            layout=ttnn.TILE_LAYOUT,
            pad_value=0,
        )
        tt_output = ttnn.experimental.conv3d(
            input_tensor=tt_input,
            weight_tensor=tt_weight,
            device=device,
            bias_tensor=tt_bias,
            dtype=ttnn.DataType.FLOAT32,
            output_channels=out_channels,
            kernel_size=kernel_size,
            stride=(1, 1, 1),
            groups=1,
            padding=padding,
            padding_mode="zeros",
            config=config,
            compute_kernel_config=kernel_config,
        )
        out = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)
        rel = ((out.double() - golden.double()).pow(2).mean().sqrt() / golden.double().std()).item()
        errors[c_in_block] = rel
        logger.info(f"conv3d fp32-exact tail, C_in_block={c_in_block}: rel RMSE vs float64 = {rel:.3e}")

    for c_in_block, rel in errors.items():
        assert rel <= 1.35e-3, f"C_in_block={c_in_block}: rel RMSE {rel:.3e} > 1.35e-3 vs float64 golden"
    spread = abs(errors[32] - errors[C]) / max(errors[C], 1e-12)
    assert spread <= 0.05, (
        f"error depends on C_in blocking (full-C {errors[C]:.3e} vs 32 {errors[32]:.3e}, spread {spread:.1%}): "
        "the reduction path is re-rounding partials"
    )


def test_conv3d_fp32_exact_tail_streaming(device):
    """Same gate for the streaming-output variant of the fp32-exact tail.

    The config forces enable_streaming_output on (single C_in block; C_out_block=32 so fp32
    writes are 128B <= TILE_WIDTH*4; W_out_block=40 so num_patches=40 -> matmul_M_t=2), which
    runs the per-row SFPU bias + untilize branch instead of the whole-block one. C_in=64 keeps
    the static CBs (vol2col/weights scale with C_in) inside Wormhole's smaller L1. Measured
    with the exact tail: 1.172e-3; without it: 1.526e-3 (bound 1.35e-3).
    """
    torch.manual_seed(42)
    C, C_out, W = 64, 32, 40
    input_shape = (1, C, 4, 6, W)
    kernel_size, padding = (3, 3, 3), (0, 1, 1)
    N = 1

    input_tensor = torch.randn(input_shape, dtype=torch.float32)
    conv3d_module = nn.Conv3d(C, C_out, kernel_size=kernel_size, padding=padding, bias=True)
    with torch.no_grad():
        golden = (
            torch.nn.functional.conv3d(
                input_tensor.double(),
                conv3d_module.weight.data.double(),
                conv3d_module.bias.data.double(),
                padding=padding,
            )
        ).float()
    D_out = _out_size(input_shape[2], padding[0], 1, kernel_size[0], 1)
    H_out = _out_size(input_shape[3], padding[1], 1, kernel_size[1], 1)
    W_out = _out_size(input_shape[4], padding[2], 1, kernel_size[2], 1)

    kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    tt_input = prepare_input_tensor(input_tensor, C, device, dtype=ttnn.DataType.FLOAT32)
    config = create_conv3d_config(
        C_in_block=C,
        C_out_block=32,
        W_out_block=W,
        weights_dtype=ttnn.DataType.FLOAT32,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
    )
    tt_weight = ttnn.from_torch(conv3d_module.weight.data, dtype=ttnn.DataType.FLOAT32, pad_value=0)
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=tt_weight, groups=1, C_in_block=config.C_in_block, alignment=ALIGNMENT, device=device
    )
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=ttnn.DataType.FLOAT32,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )
    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=ttnn.DataType.FLOAT32,
        output_channels=C_out,
        kernel_size=kernel_size,
        stride=(1, 1, 1),
        groups=1,
        padding=padding,
        padding_mode="zeros",
        config=config,
        compute_kernel_config=kernel_config,
    )
    out = reshape_output(tt_output, N, D_out, H_out, W_out, C_out, device)
    rel = ((out.double() - golden.double()).pow(2).mean().sqrt() / golden.double().std()).item()
    logger.info(f"conv3d fp32-exact tail (streaming): rel RMSE vs float64 = {rel:.3e}")
    assert rel <= 1.35e-3, f"streaming-output path: rel RMSE {rel:.3e} > 1.35e-3 vs float64 golden"


@pytest.mark.parametrize(
    "optional_tensor",
    ["bias", "halo_buffer", "pad_offset"],
)
def test_conv3d_optional_tensor_memory_config_is_hashed(device, optional_tensor):
    """Moving an optional tensor between DRAM and L1 must miss the program cache (#55831).

    The bias, halo and pad-offset buffers are baked into the kernels as compile-time
    TensorAccessorArgs (DRAM or L1, page size, sharding), which override_runtime_arguments cannot patch.
    Before the fix the hash keyed only on has_value(), so the second call below hit the entry
    compiled for the other memory space and read the tensor through the wrong accessor. Everything
    but the optional tensor's placement is held fixed (same input/weight tensors, same values) so a
    second entry can only come from the memory config.
    """
    input_shape = (1, 32, 4, 16, 16)
    out_channels = 32
    kernel_size = (3, 3, 3)
    stride = (1, 1, 1)
    padding = (0, 1, 1)
    dtype = ttnn.DataType.BFLOAT16
    # Non-zero masks are what enable mask mode; the pad-offset accessor is only compiled in then.
    logical_h_mask, logical_w_mask = (12, 10) if optional_tensor == "pad_offset" else (0, 0)

    torch.manual_seed(42)
    N, C, D, H, W = input_shape
    D_out = _out_size(D, padding[0], stride[0], kernel_size[0], 1)
    H_out = _out_size(H, padding[1], stride[1], kernel_size[1], 1)
    W_out = _out_size(W, padding[2], stride[2], kernel_size[2], 1)

    input_tensor = torch.randn(N, C, D, H, W, dtype=torch.float32)
    conv3d_module = nn.Conv3d(
        C, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=True, padding_mode="zeros"
    )
    # A zero-filled halo buffer reproduces zero padding, so the same torch reference serves all cases.
    reference_input = apply_logical_pad_mask(input_tensor, 0, 0, logical_h_mask, logical_w_mask)
    gt_output = conv3d_module(reference_input)

    tt_input = prepare_input_tensor(input_tensor, C, device, dtype=dtype)
    kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    config = create_conv3d_config(C_in_block=32, weights_dtype=dtype)
    tt_weight = ttnn.from_torch(conv3d_module.weight.data, dtype=dtype, pad_value=0)
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=tt_weight, groups=1, C_in_block=config.C_in_block, alignment=ALIGNMENT, device=device
    )
    torch_bias = conv3d_module.bias.data.reshape(1, -1)

    def make_optional_tensor(memory_config):
        if optional_tensor == "bias":
            return ttnn.from_torch(
                torch_bias,
                device=device,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                pad_value=0,
                memory_config=memory_config,
            )
        if optional_tensor == "halo_buffer":
            # 512 pages covers the [Htop|Hbot|Wleft|Wright] sections this shape needs (2*N*D*(pad_h*W + pad_w*(H+2*pad_h))).
            return ttnn.from_torch(
                torch.zeros(512, C).bfloat16(),
                device=device,
                dtype=dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=memory_config,
            )
        return ttnn.from_torch(
            torch.tensor([[0, 0]], dtype=torch.int32),
            device=device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=memory_config,
        )

    # Bias is always present so the writer's bias accessor is compiled in for every case; for the
    # bias case it is the tensor under test, otherwise it stays in DRAM.
    dram_bias = ttnn.from_torch(torch_bias, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, pad_value=0)

    def run(tensor_under_test):
        kwargs = {"bias_tensor": dram_bias}
        if optional_tensor == "bias":
            kwargs["bias_tensor"] = tensor_under_test
        elif optional_tensor == "halo_buffer":
            kwargs["halo_buffer"] = tensor_under_test
        else:
            kwargs["pad_offset_tensor"] = tensor_under_test
        tt_output = ttnn.experimental.conv3d(
            input_tensor=tt_input,
            weight_tensor=tt_weight,
            device=device,
            dtype=dtype,
            output_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=1,
            padding=padding,
            dilation=(1, 1, 1),
            padding_mode="zeros",
            config=config,
            compute_kernel_config=kernel_config,
            logical_h_mask=logical_h_mask,
            logical_w_mask=logical_w_mask,
            **kwargs,
        )
        return reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    def run_checked(memory_config):
        tensor_under_test = make_optional_tensor(memory_config)
        assert tensor_under_test.memory_config().buffer_type == memory_config.buffer_type
        tt_output = run(tensor_under_test)
        pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
        logger.info(f"{optional_tensor} in {memory_config.buffer_type}: {pcc_message}")
        assert pcc_passed, f"{optional_tensor} in {memory_config.buffer_type}: {pcc_message}"

    # Warm-up in DRAM compiles conv3d (DRAM accessor for the tensor under test) plus any helper ops the
    # loop below also dispatches, so from here on new entries can only come from conv3d itself.
    run_checked(ttnn.DRAM_MEMORY_CONFIG)
    entries_after_warmup = device.num_program_cache_entries()

    # Same placement with a freshly allocated buffer must be a hit: the address is not in the key.
    run_checked(ttnn.DRAM_MEMORY_CONFIG)
    assert device.num_program_cache_entries() == entries_after_warmup, "re-running in DRAM must hit the cache"

    # Moving the tensor to L1 must miss and compile a second conv3d program.
    run_checked(ttnn.L1_MEMORY_CONFIG)
    assert device.num_program_cache_entries() == entries_after_warmup + 1, (
        f"{optional_tensor} in DRAM and in L1 must compile distinct programs; "
        f"got {device.num_program_cache_entries() - entries_after_warmup} new entries for the L1 call"
    )


@pytest.mark.parametrize(
    "stride, groups, message",
    [((0, 1, 1), 1, "stride must be greater than 0"), ((1, 1, 1), 0, "groups must be greater than 0")],
    ids=["stride", "groups"],
)
def test_conv3d_zero_divisor_args_raise(device, expect_error, stride, groups, message):
    x = ttnn.from_torch(torch.randn(1, 4, 8, 8, 32).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    w = ttnn.from_torch(torch.randn(32 * 27, 32).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, message):
        ttnn.experimental.conv3d(
            input_tensor=x,
            weight_tensor=w,
            device=device,
            dtype=ttnn.bfloat16,
            output_channels=32,
            kernel_size=[3, 3, 3],
            stride=list(stride),
            padding=[0, 1, 1],
            groups=groups,
        )


@pytest.mark.use_module_device
@skip_for_blackhole("C_in blocking not supported on Blackhole - reduction path produces incorrect results")
@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, blocking",
    [
        # Exact Qwen2.5-VL-3B parameters from oct19_conv3d_xla.log (issue #35201)
        # Input: (2204, 3, 2, 14, 14) -> Output: (2204, 1280, 1, 1, 1)
        # Kernel=(2, 14, 14), Stride=(2, 14, 14), full-spatial convolution to 1x1x1
        # Using C_in_block=16, C_out_block=32 to fit large kernel in L1 memory
        # Patch size = 2*14*14*16 = 6,272 elements → 196 tiles
        [(2204, 3, 2, 14, 14), 1280, (2, 14, 14), (2, 14, 14), 1, (0, 0, 0), "zeros", (16, 32, 1, 1, 1)],
    ],
    ids=["qwen_exact_with_blocking"],
)
@skip_with_watcher("Skipping test with watcher enabled due to failure, see github issue #29024")
def test_conv3d_qwen_shapes(
    device,
    input_shape,
    out_channels,
    kernel_size,
    stride,
    groups,
    padding,
    padding_mode,
    blocking,
):
    """Test Conv3d with exact Qwen2.5-VL-3B parameters (issue #35201).

    Uses custom blocking (C_in_block=16, C_out_block=32, spatial_blocks=1) to fit
    the large kernel=(2, 14, 14) in L1 memory. This is a full-spatial convolution
    that reduces 2×14×14 input to 1×1×1 output with 1280 output channels.
    """
    C_in_block, C_out_block, T_out_block, H_out_block, W_out_block = blocking

    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, device
    )
    N, D_out, H_out, W_out = output_dims
    C = input_shape[1]

    # Prepare weights with specified C_in_block
    w = conv3d_module.weight.data
    tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )

    config = create_conv3d_config(
        T_out_block=T_out_block,
        H_out_block=H_out_block,
        W_out_block=W_out_block,
        C_out_block=C_out_block,
        C_in_block=C_in_block,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
    )

    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=ttnn.bfloat16,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        padding_mode=padding_mode,
        groups=groups,
        config=config,
        compute_kernel_config=kernel_config,
    )

    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    logger.info(f"Compare conv3d torch vs ttnn (qwen): {pcc_message}")
    assert pcc_passed, pcc_message


@pytest.mark.use_module_device
@pytest.mark.parametrize(
    "C_in, C_out, kernel, T",
    [(512, 512, 11, 400), (2048, 1024, 7, 80)],
    ids=["cin512_cout512_k11_t400", "cin2048_cout1024_k7_t80"],
)
def test_conv3d_fp32_operand_split_full_length(device, C_in, C_out, kernel, T):
    run_conv3d_fp32_operand_split(device, C_in, C_out, kernel, T)


# The original 64-channel 16^3 shapes; the unit tests run a 32-channel 6x8x8 one.
CACHE_SHAPES = [
    [(1, 64, 16, 16, 16), 64, (3, 3, 3), (1, 1, 1), 1, (0, 1, 1), "replicate"],
    [(1, 64, 16, 16, 16), 64, (3, 3, 3), (1, 1, 1), 2, (0, 1, 1), "replicate"],
]


@pytest.mark.use_module_device
@pytest.mark.parametrize("input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode", CACHE_SHAPES)
@skip_with_watcher("Skipping test with watcher enabled due to failure, see github issue #37184")
def test_conv3d_cache_address_large(
    device, input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode
):
    run_conv3d_cache_address(device, input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode)


@pytest.mark.use_module_device
@pytest.mark.parametrize("input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode", CACHE_SHAPES)
@skip_with_watcher("Skipping test with watcher enabled due to failure, see github issue #37184")
def test_conv3d_cache_hash_large(device, input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode):
    run_conv3d_cache_hash(device, input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode)

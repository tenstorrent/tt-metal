# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from loguru import logger
from tests.ttnn.utils_for_testing import assert_with_pcc


def get_rotate_tolerances(input_shape, angle, interpolation_mode):
    """
    Get appropriate tolerances for rotate operation based on tensor size, angle, and interpolation mode.

    The tolerances are calibrated to match the numerical accuracy of the rotate operation,
    which uses fixed-point arithmetic (Q16.16) for coordinate calculations. Bilinear mode
    uses the same tolerance as grid_sample operation.

    Args:
        input_shape (tuple): The shape of the input tensor (N, H, W, C).
        angle (float): The rotation angle in degrees.
        interpolation_mode (str): Either "nearest" or "bilinear".

    Returns:
        tuple: A tuple containing (atol, rtol) tolerances for torch.allclose comparison.
    """
    is_diagonal_rotation = angle in [45, 135, -45, -135]

    if interpolation_mode == "nearest":
        if is_diagonal_rotation:
            return 6.0, 0.01
        else:
            return 5.0, 0.01
    else:
        return 1.0, 0.01


# ============================================================================
# Basic Functionality Tests
# ============================================================================


@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_identity_rotation(device, interpolation_mode):
    """Test that 0-degree rotation preserves the input."""
    torch.manual_seed(0)

    input_shape = (1, 16, 16, 64)
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=0.0, interpolation_mode=interpolation_mode)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    if interpolation_mode == "nearest":
        assert torch.equal(torch_input_nhwc, ttnn_output_torch), "Nearest identity rotation should be exact"
    else:
        pcc_passed, pcc_message = assert_with_pcc(torch_input_nhwc, ttnn_output_torch, pcc=0.999)
        logger.info(f"Bilinear identity transform: {pcc_message}")
        max_diff = (torch_input_nhwc - ttnn_output_torch).abs().max().item()
        assert pcc_passed, "Bilinear identity rotation (0°) should preserve input"
        assert max_diff < 0.01, f"Bilinear identity rotation differs too much: {max_diff}"


@pytest.mark.parametrize(
    "angle",
    [0, 15, 30, 45, 60, 90, 135, 180, 270, -30, -90, 360],
)
@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_various_angles(device, angle, interpolation_mode):
    """Test various rotation angles."""
    torch.manual_seed(0)

    input_shape = (1, 16, 16, 64)
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=float(angle), interpolation_mode=interpolation_mode)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=float(angle), interpolation_mode=interpolation_mode)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    assert ttnn_output_torch.shape == torch_output_nhwc.shape

    atol, rtol = get_rotate_tolerances(input_shape, angle, interpolation_mode)

    if interpolation_mode == "nearest" and angle % 360 == 0:
        assert torch.equal(
            torch_output_nhwc, ttnn_output_torch
        ), f"Identity rotation should be exact for angle {angle}°"
    else:
        comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
        assert comparison_passed, f"Test failed (mode={interpolation_mode}, angle={angle}°, atol={atol}, rtol={rtol})"


@pytest.mark.parametrize(
    "center",
    [
        (8.0, 8.0),
        (0.0, 0.0),
        (15.0, 15.0),
    ],
)
@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_custom_center(device, center, interpolation_mode):
    """Test rotation with custom center points."""
    torch.manual_seed(0)

    input_shape = (1, 16, 16, 64)
    angle = 45.0
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(
        torch_input_nhwc, angle=angle, center=center, interpolation_mode=interpolation_mode
    )

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(
        ttnn_input, angle=angle, center=(float(center[0]), float(center[1])), interpolation_mode=interpolation_mode
    )
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    atol, rtol = get_rotate_tolerances(input_shape, angle, interpolation_mode)
    comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
    assert comparison_passed, f"Custom center rotation failed for center {center}, mode={interpolation_mode}"


@pytest.mark.parametrize("fill", [0.0, 1.0, -1.0, 0.5])
@pytest.mark.parametrize(
    "interpolation_mode,dtype",
    [
        ("nearest", ttnn.bfloat16),
        ("nearest", ttnn.float32),
        ("bilinear", ttnn.bfloat16),
    ],
)
def test_custom_fill_values(device, fill, interpolation_mode, dtype):
    """Test different fill values for out-of-bounds pixels."""
    torch.manual_seed(0)

    input_shape = (1, 16, 16, 64)
    angle = 45.0
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch_input_nhwc = torch.randn(input_shape, dtype=torch_dtype)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle, fill=fill, interpolation_mode=interpolation_mode)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, dtype=dtype)
    ttnn_output = ttnn.rotate(ttnn_input, angle=angle, fill=fill, interpolation_mode=interpolation_mode)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    # Nearest OOB fill must be tight; whole-image atol=6 hides the FLOAT32 packing bug.
    # Bilinear interpolates near the edge, so those pixels are not exact fill.
    if interpolation_mode == "nearest":
        fill_mask = torch.all(torch_output_nhwc == fill, dim=-1)
        assert torch.any(fill_mask), "45° rotation should produce out-of-bounds fill pixels"
        fill_close = torch.allclose(ttnn_output_torch[fill_mask], torch_output_nhwc[fill_mask], atol=1e-5, rtol=0)
        assert fill_close, f"OOB fill mismatch for fill={fill}, dtype={dtype}"

    atol, rtol = get_rotate_tolerances(input_shape, angle, interpolation_mode)
    comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
    assert comparison_passed, f"Fill value test failed for fill={fill}, mode={interpolation_mode}, dtype={dtype}"


@pytest.mark.parametrize(
    "angle",
    [90, 180, 270, -90, -180],
)
@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_exact_multiples_of_90(device, angle, interpolation_mode):
    """Test 90-degree multiples which should be exact or near-exact."""
    torch.manual_seed(0)

    input_shape = (1, 16, 16, 64)
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=float(angle), interpolation_mode=interpolation_mode)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=float(angle), interpolation_mode=interpolation_mode)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    if interpolation_mode == "nearest":
        assert torch.equal(torch_output_nhwc, ttnn_output_torch), f"{angle}° rotation should be exact for nearest"
    else:
        pcc_passed, pcc_message = assert_with_pcc(torch_output_nhwc, ttnn_output_torch, pcc=0.995)
        logger.info(f"Bilinear 90° multiple rotation ({angle}°): {pcc_message}")
        max_diff = (torch_output_nhwc - ttnn_output_torch).abs().max().item()
        assert pcc_passed, f"Bilinear 90-degree rotation ({angle}°) failed PCC check"
        assert max_diff < 0.05, f"Bilinear 90-degree rotation differs too much: {max_diff}"


# ============================================================================
# Shape and Size Tests
# ============================================================================


@pytest.mark.parametrize(
    "input_shape",
    [
        (1, 8, 8, 32),
        (1, 16, 16, 64),
        (2, 16, 16, 32),
        (1, 32, 32, 96),
        (2, 24, 24, 64),
        (4, 16, 16, 32),
    ],
)
@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_various_tensor_sizes(device, input_shape, interpolation_mode):
    """Test various tensor shapes and sizes."""
    torch.manual_seed(0)

    angle = 45.0
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle, interpolation_mode=interpolation_mode)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=angle, interpolation_mode=interpolation_mode)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    atol, rtol = get_rotate_tolerances(input_shape, angle, interpolation_mode)
    comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
    assert comparison_passed, f"Tensor size test failed for shape {input_shape}, mode={interpolation_mode}"


@pytest.mark.parametrize("channels", [16, 32, 48, 64, 96, 128])
def test_channel_alignment(device, channels):
    """Test different channel sizes that meet alignment requirements."""
    torch.manual_seed(0)

    input_shape = (1, 32, 32, channels)
    angle = 90.0
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=angle)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    assert torch.equal(
        torch_output_nhwc, ttnn_output_torch
    ), f"90-degree rotation should be exact for {channels} channels"


@pytest.mark.parametrize("channels", [16, 48])
def test_bilinear_rejects_non_tile_width_channels(device, channels, expect_error):
    ttnn_input = ttnn.from_torch(
        torch.randn(1, 32, 32, channels, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "divisible by TILE_WIDTH"):
        ttnn.rotate(ttnn_input, angle=45.0, interpolation_mode="bilinear")


# ============================================================================
# Memory Configuration Tests
# ============================================================================


@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
@pytest.mark.parametrize(
    "input_shape, angle, center, message",
    [
        ((1, 16, 16, 32), float("nan"), None, "angle must be finite"),
        ((1, 16, 16, 32), float("inf"), None, "angle must be finite"),
        ((1, 16, 16, 32), 30.0, (float("nan"), 8.0), "Q16.16 range"),
        ((1, 16, 16, 32), 30.0, (8.0, float("-inf")), "Q16.16 range"),
        ((1, 16, 16, 32), 0.0, (40000.0, 8.0), "Q16.16 range"),
        ((1, 16, 16, 32), 0.0, (8.0, -40000.0), "Q16.16 range"),
        # The center fits, the source coordinates do not
        ((1, 16, 16, 32), 180.0, (-32766.5, 8.0), "Q16.16 range"),
        ((1, 16, 16, 32), 180.0, (16384.5, 8.0), "Q16.16 range"),
        ((1, 16, 16, 32), 180.0, (8.0, 16384.5), "Q16.16 range"),
        # Only the output coordinates do not fit
        ((1, 1, 32769, 32), 90.0, None, "Q16.16 range"),
        ((1, 32769, 1, 32), 90.0, None, "Q16.16 range"),
    ],
)
def test_rejects_fixed_point_overflow(device, input_shape, angle, center, message, interpolation_mode, expect_error):
    """Test that angles, centers and shapes outside the Q16.16 range of the kernels are rejected."""
    ttnn_input = ttnn.from_torch(
        torch.ones(input_shape, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    with expect_error(RuntimeError, message):
        ttnn.rotate(ttnn_input, angle=angle, center=center, interpolation_mode=interpolation_mode)


@pytest.mark.parametrize("center", [(32700.5, 32700.5), (-32700.5, 32700.5)])
def test_rotated_offset_overflow_rejected_for_bilinear_only(device, center, expect_error):
    """Test that a rotated offset outside Q16.16 is rejected for bilinear, whose reader narrows it to int32."""
    ttnn_input = ttnn.from_torch(
        torch.ones((1, 16, 16, 32), dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    with expect_error(RuntimeError, "Q16.16 range"):
        ttnn.rotate(ttnn_input, angle=45.0, center=center, interpolation_mode="bilinear")

    output = ttnn.to_torch(ttnn.rotate(ttnn_input, angle=45.0, center=center, interpolation_mode="nearest"))
    assert torch.all(output == 0), "Every source pixel is outside the input, expected only fill"


@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
@pytest.mark.parametrize("center", [(16384.0, 8.0), (8.0, 16384.0), (-16375.0, 8.0)])
def test_far_center_within_fixed_point_range(device, center, interpolation_mode):
    """Test that far centers whose coordinates still fit Q16.16 are accepted and give only fill."""
    ttnn_input = ttnn.from_torch(
        torch.ones((1, 16, 16, 32), dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    output = ttnn.to_torch(ttnn.rotate(ttnn_input, angle=180.0, center=center, interpolation_mode=interpolation_mode))
    assert torch.all(output == 0), "Every source pixel is outside the input, expected only fill"


@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
def test_memory_configs(device, memory_config):
    """Test different memory configurations."""
    torch.manual_seed(0)

    input_shape = (1, 32, 32, 32)
    angle = 45.0
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle)

    ttnn_input = ttnn.from_torch(
        torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    ttnn_output = ttnn.rotate(ttnn_input, angle=angle)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    atol, rtol = get_rotate_tolerances(input_shape, angle, "nearest")
    comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
    assert comparison_passed, f"Memory config test failed for {memory_config}"


@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_height_sharded_memory(device, interpolation_mode):
    """Test rotation with height and block sharded memory configurations using full grid."""
    torch.manual_seed(0)

    grid_size = device.compute_with_storage_grid_size()
    num_cores_x = grid_size.x
    num_cores_y = grid_size.y
    num_cores = num_cores_x * num_cores_y
    angle = 45.0

    total_sticks = num_cores * 4
    input_shape = (1, total_sticks, 1, 64)
    shard_height = (total_sticks + num_cores - 1) // num_cores
    shard_width = input_shape[3]
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))}),
        (shard_height, shard_width),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    sharded_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)
    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle, interpolation_mode=interpolation_mode)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_input_sharded = ttnn.to_memory_config(ttnn_input, sharded_memory_config)
    ttnn_output = ttnn.rotate(ttnn_input_sharded, angle=angle, interpolation_mode=interpolation_mode)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    atol, rtol = get_rotate_tolerances(input_shape, angle, interpolation_mode)
    comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
    assert comparison_passed, f"{interpolation_mode} height sharded memory test failed"


@pytest.mark.parametrize(
    "interpolation_mode, input_shape, num_cores, shard_height",
    [
        ("nearest", (1, 7, 7, 64), 7, 8),
        ("nearest", (1, 100, 1, 32), 4, 32),
        ("bilinear", (1, 10, 10, 64), 2, 64),
    ],
)
@pytest.mark.parametrize("angle", [0.0, 45.0])
def test_uneven_height_sharded_memory(device, interpolation_mode, input_shape, num_cores, shard_height, angle):
    """The last shard is only partly backed by real sticks; padding sticks must not be read or written."""
    torch.manual_seed(0)

    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))}),
        (shard_height, input_shape[3]),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    sharded_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)
    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle, interpolation_mode=interpolation_mode)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_input_sharded = ttnn.to_memory_config(ttnn_input, sharded_memory_config)
    ttnn_output = ttnn.rotate(ttnn_input_sharded, angle=angle, interpolation_mode=interpolation_mode)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    atol, rtol = get_rotate_tolerances(input_shape, angle, interpolation_mode)
    comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
    assert comparison_passed, f"{interpolation_mode} uneven height sharded test failed"


# ============================================================================
# Data Type Tests
# ============================================================================


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_data_types(device, dtype):
    """Test different data types."""
    torch.manual_seed(0)

    input_shape = (1, 32, 32, 32)
    angle = 45.0

    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch_input_nhwc = torch.randn(input_shape, dtype=torch_dtype)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, dtype=dtype)
    ttnn_output = ttnn.rotate(ttnn_input, angle=angle)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    atol, rtol = get_rotate_tolerances(input_shape, angle, "nearest")
    comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
    assert comparison_passed, f"Data type test failed for {dtype}"


@pytest.mark.parametrize("angle", [0.0, 90.0])
@pytest.mark.parametrize(
    "dtype, max_mean_rel_err",
    [
        # fp32 must be computed with a 32-bit Dest; a 16-bit Dest gives about 2.8e-3 here.
        (ttnn.float32, 1.5e-3),
        # bf16 control
        (ttnn.bfloat16, 1e-2),
    ],
)
@pytest.mark.parametrize(
    "input_shape",
    [
        (1, 32, 32, 32),
        # 256 channels are 8 tiles: more than the 4 an fp32 half-sync Dest holds, so this needs dst_full_sync_en.
        (1, 16, 16, 256),
    ],
)
def test_bilinear_float32_precision(device, angle, dtype, max_mean_rel_err, input_shape):
    """Bilinear rotation by multiples of 90 degrees selects exact pixels, so only the math precision is measured."""
    torch.manual_seed(0)

    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    torch_input_nhwc = torch.rand(input_shape, dtype=torch_dtype) + 0.5

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle, interpolation_mode="bilinear")

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, dtype=dtype)
    ttnn_output = ttnn.rotate(ttnn_input, angle=angle, interpolation_mode="bilinear")
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    ref = torch_output_nhwc.double()
    mean_rel_err = ((ttnn_output_torch.double() - ref).abs().mean() / ref.abs().mean()).item()
    logger.info(f"mean relative error {mean_rel_err}")
    assert mean_rel_err < max_mean_rel_err, f"mean relative error {mean_rel_err} for {dtype} angle {angle}"


# ============================================================================
# Edge Cases
# ============================================================================


@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_full_rotation(device, interpolation_mode):
    """Test 360-degree rotation should be equivalent to 0-degree."""
    torch.manual_seed(0)

    input_shape = (1, 16, 16, 32)
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output_360 = ttnn.rotate(ttnn_input, angle=360.0, interpolation_mode=interpolation_mode)
    ttnn_output_360_torch = ttnn.to_torch(ttnn_output_360)

    ttnn_output_0 = ttnn.rotate(ttnn_input, angle=0.0, interpolation_mode=interpolation_mode)
    ttnn_output_0_torch = ttnn.to_torch(ttnn_output_0)

    assert torch.equal(
        ttnn_output_0_torch, ttnn_output_360_torch
    ), f"360° rotation should be equivalent to 0° for {interpolation_mode}"


@pytest.mark.parametrize("angle", [-45, -90, -180, -270])
def test_negative_angles(device, angle):
    """Test negative rotation angles."""
    torch.manual_seed(0)

    input_shape = (1, 32, 32, 32)
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=float(angle))

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=float(angle))
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    if angle % 90 == 0:
        assert torch.equal(torch_output_nhwc, ttnn_output_torch), f"{angle}° rotation should be exact"
    else:
        atol, rtol = get_rotate_tolerances(input_shape, angle, "nearest")
        comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
        assert comparison_passed, f"Negative angle test failed for {angle}°"


@pytest.mark.parametrize("angle", [405.0, 720.0, -450.0])
def test_large_angles(device, angle):
    """Test angles greater than 360 degrees."""
    torch.manual_seed(0)

    input_shape = (1, 32, 32, 32)
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=angle)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    atol, rtol = get_rotate_tolerances(input_shape, angle, "nearest")
    comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
    assert comparison_passed, f"Large angle test failed for {angle}°"


def test_small_tensor(device):
    """Test minimal tensor size."""
    torch.manual_seed(0)

    input_shape = (1, 32, 32, 16)
    angle = 45.0
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)

    golden_function = ttnn.get_golden_function(ttnn.rotate)
    torch_output_nhwc = golden_function(torch_input_nhwc, angle=angle)

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=angle)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    atol, rtol = get_rotate_tolerances(input_shape, angle, "nearest")
    comparison_passed = torch.allclose(torch_output_nhwc, ttnn_output_torch, atol=atol, rtol=rtol)
    assert comparison_passed, "Small tensor test failed"


@pytest.mark.parametrize(
    "angle_pair",
    [
        (90, -90),
    ],
)
@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_opposite_angles(device, angle_pair, interpolation_mode):
    """Test that rotating by +theta then -theta returns near-original."""
    torch.manual_seed(0)

    input_shape = (1, 16, 16, 32)
    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)
    angle_pos, angle_neg = angle_pair

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    ttnn_rotated = ttnn.rotate(ttnn_input, angle=float(angle_pos), interpolation_mode=interpolation_mode)
    ttnn_restored = ttnn.rotate(ttnn_rotated, angle=float(angle_neg), interpolation_mode=interpolation_mode)
    ttnn_restored_torch = ttnn.to_torch(ttnn_restored)

    assert torch.equal(
        torch_input_nhwc, ttnn_restored_torch
    ), f"Round-trip rotation failed for angles {angle_pos}° and {angle_neg}°, mode={interpolation_mode}"


# ============================================================================
# Batch and Channel Consistency Tests
# ============================================================================


@pytest.mark.parametrize(
    "input_shape",
    [
        (1, 8, 8, 32),
        (2, 16, 16, 32),
        (4, 16, 16, 32),
    ],
)
@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_batch_consistency(device, input_shape, interpolation_mode):
    """Test that rotation processes each batch item consistently."""
    torch.manual_seed(0)

    torch_input_nhwc = torch.randn(input_shape, dtype=torch.bfloat16)
    angle = 30.0
    batch_size = input_shape[0]

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=angle, interpolation_mode=interpolation_mode)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    for b in range(batch_size):
        single_input = torch_input_nhwc[b : b + 1]
        ttnn_single = ttnn.from_torch(single_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        ttnn_single_output = ttnn.rotate(ttnn_single, angle=angle, interpolation_mode=interpolation_mode)
        ttnn_single_torch = ttnn.to_torch(ttnn_single_output)

        if interpolation_mode == "nearest":
            assert torch.equal(
                ttnn_output_torch[b : b + 1], ttnn_single_torch
            ), f"Nearest batch {b} should be equal to single rotation"
        else:
            max_diff = (ttnn_output_torch[b : b + 1] - ttnn_single_torch).abs().max().item()
            logger.info(f"Bilinear batch {b} consistency: max_diff={max_diff:.6f}")
            assert max_diff < 1e-5, f"Bilinear batch {b} differs from single rotation: {max_diff}"


@pytest.mark.parametrize(
    "input_shape",
    [
        (1, 8, 8, 32),
        (1, 16, 16, 64),
    ],
)
@pytest.mark.parametrize(
    "angle",
    [10, 45, 90],
)
@pytest.mark.parametrize("interpolation_mode", ["nearest", "bilinear"])
def test_multichannel_consistency(device, input_shape, angle, interpolation_mode):
    """Test that rotation treats all channels identically."""
    torch.manual_seed(0)

    torch_input_nhwc = torch.zeros(input_shape, dtype=torch.bfloat16)
    pattern = torch.randn(input_shape[0], input_shape[1], input_shape[2], 1, dtype=torch.bfloat16)
    torch_input_nhwc[..., 0:1] = pattern
    torch_input_nhwc[..., 1:2] = pattern

    ttnn_input = ttnn.from_torch(torch_input_nhwc, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ttnn_output = ttnn.rotate(ttnn_input, angle=float(angle), interpolation_mode=interpolation_mode)
    ttnn_output_torch = ttnn.to_torch(ttnn_output)

    channel_0 = ttnn_output_torch[..., 0]
    channel_1 = ttnn_output_torch[..., 1]

    if interpolation_mode == "nearest":
        assert torch.equal(channel_0, channel_1), f"Nearest channels should be equal after rotation"
    else:
        max_diff = (channel_0 - channel_1).abs().max().item()
        logger.info(f"Bilinear multi-channel consistency (angle={angle}°): max_diff={max_diff:.6f}")
        assert max_diff < 1e-5, f"Bilinear channels rotated differently: {max_diff}"


@pytest.mark.parametrize("input_buffer, output_buffer", [("DRAM", "L1"), ("L1", "DRAM")])
@pytest.mark.parametrize("input_shape", [(1, 64, 64, 24), (2, 32, 32, 40)])
def test_nearest_rotate_across_buffer_types(device, input_shape, input_buffer, output_buffer):
    # Regression: across DRAM and L1 the reader and writer strode the CB by different stick sizes.
    memory_config = {"DRAM": ttnn.DRAM_MEMORY_CONFIG, "L1": ttnn.L1_MEMORY_CONFIG}
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(
        torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config[input_buffer]
    )

    ttnn_output = ttnn.rotate(
        ttnn_input, angle=0.0, interpolation_mode="nearest", memory_config=memory_config[output_buffer]
    )

    assert torch.equal(ttnn.to_torch(ttnn_output), torch_input)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

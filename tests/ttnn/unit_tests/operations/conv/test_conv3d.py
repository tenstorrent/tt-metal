# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from loguru import logger
import torch
import pytest
import ttnn
import torch.nn as nn
from tests.ttnn.utils_for_testing import check_with_pcc
from tt_py_test_utils_common.utility_functions import skip_for_blackhole, skip_with_watcher

pytestmark = pytest.mark.use_module_device


def _out_size(in_size, pad, stride, k, dilation):
    effective_k = (dilation * (k - 1)) + 1
    return (in_size + 2 * pad - effective_k) // stride + 1


ALIGNMENT = 32  # Valid L1 alignment for Wormhole and Blackhole


def prepare_input_tensor(input_tensor, C, device, alignment=ALIGNMENT, dtype=ttnn.DataType.BFLOAT16):
    """Prepare input tensor for TTNN by permuting and padding."""
    tt_input = input_tensor.permute(0, 2, 3, 4, 1)
    ALIGN_PAD = alignment - C % alignment
    if C % alignment != 0:
        tt_input = torch.nn.functional.pad(tt_input, (0, ALIGN_PAD))
    return ttnn.from_torch(tt_input, device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)


def reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device):
    """Reshape and permute TTNN output to match PyTorch format."""
    tt_output = ttnn.to_torch(tt_output, device=device, dtype=torch.float32)
    tt_output = tt_output.reshape(N, D_out, H_out, W_out, out_channels)
    return tt_output.permute(0, 4, 1, 2, 3)


def create_conv3d_config(
    T_out_block=1,
    W_out_block=1,
    H_out_block=1,
    C_out_block=0,
    C_in_block=0,
    dilation=(1, 1, 1),
    compute_with_storage_grid_size=(1, 1),
    weights_dtype=ttnn.bfloat16,
):
    """Create Conv3d configuration."""
    return ttnn.Conv3dConfig(
        weights_dtype=weights_dtype,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
        T_out_block=T_out_block,
        W_out_block=W_out_block,
        H_out_block=H_out_block,
        C_out_block=C_out_block,
        C_in_block=C_in_block,
        dilation=dilation,
        compute_with_storage_grid_size=compute_with_storage_grid_size,
    )


def setup_conv3d_test(
    input_shape,
    out_channels,
    kernel_size,
    stride,
    groups,
    padding,
    padding_mode,
    device,
    dilation=(1, 1, 1),
    dtype=ttnn.DataType.BFLOAT16,
):
    """Common setup for Conv3D tests, preparing inputs and ground truth."""
    torch.manual_seed(42)

    # Define input dimensions
    N, C, D, H, W = input_shape
    D_out = _out_size(D, padding[0], stride[0], kernel_size[0], dilation[0])
    H_out = _out_size(H, padding[1], stride[1], kernel_size[1], dilation[1])
    W_out = _out_size(W, padding[2], stride[2], kernel_size[2], dilation[2])

    # Create input tensor and PyTorch Conv3d module
    input_tensor = torch.randn(N, C, D, H, W, dtype=torch.float32)

    conv3d_module = nn.Conv3d(
        C,
        out_channels,
        groups=groups,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        bias=True,
        padding_mode=padding_mode,
    )

    gt_output = conv3d_module(input_tensor)

    # Prepare input for TTNN
    tt_input = prepare_input_tensor(input_tensor, C, device, dtype=dtype)

    kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )

    return tt_input, conv3d_module, gt_output, kernel_config, (N, D_out, H_out, W_out)


def run_conv3d_test(
    device,
    input_shape,
    out_channels,
    kernel_size,
    stride,
    groups,
    padding,
    padding_mode,
    grid_size=(1, 1),
    dilation=(1, 1, 1),
    dtype=ttnn.DataType.BFLOAT16,
    config=None,
):
    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape,
        out_channels,
        kernel_size,
        stride,
        groups,
        padding,
        padding_mode,
        device,
        dilation=dilation,
        dtype=dtype,
    )
    N, D_out, H_out, W_out = output_dims
    C = input_shape[1]

    # Prepare weights and bias for TTNN
    if config is None:
        config = create_conv3d_config(
            compute_with_storage_grid_size=grid_size, C_in_block=32, dilation=dilation, weights_dtype=dtype
        )

    w = conv3d_module.weight.data
    tt_weight = ttnn.from_torch(w, dtype=dtype, pad_value=0)
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=tt_weight, groups=groups, C_in_block=config.C_in_block, alignment=ALIGNMENT, device=device
    )
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1),
        device=device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        pad_value=0,
    )

    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=dtype,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        groups=groups,
        padding=padding,
        dilation=dilation,
        padding_mode=padding_mode,
        config=config,
        compute_kernel_config=kernel_config,
    )

    # Reshape output and verify results
    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    print(f"gt output shape = {gt_output.shape}")
    print(f"tt output shape = {tt_output.shape}")
    assert tt_output.shape == gt_output.shape

    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    logger.info(f"Compare conv3d torch vs ttnn: {pcc_message}")
    assert pcc_passed, pcc_message


# Cover the Conv3D weight-sharing layouts that differ in how destination cores are packed:
# one compact chain, multiple compact groups, and a partial row with non-participating cores.
@pytest.mark.parametrize(
    "batch,out_channels,c_in_block",
    [(1, 160, 64), (2, 320, 32), (2, 64, 32)],
    ids=["compact-chain", "compact-mixed", "rectangular-passive"],
)
def test_conv3d_weight_sharing_groups(device, batch, out_channels, c_in_block):
    size = device.compute_with_storage_grid_size()
    if size.x < 8 or size.y < 8:
        pytest.skip("requires an 8x8 worker grid")
    config = create_conv3d_config(
        compute_with_storage_grid_size=(8, 8),
        C_in_block=c_in_block,
        C_out_block=32,
        T_out_block=1,
        H_out_block=1,
        W_out_block=1,
    )
    # Repeat with fresh tensors to exercise cached programs, including idle row-tail
    # destinations whose readiness semaphores are not consumed between executions.
    for _ in range(2):
        run_conv3d_test(
            device,
            (batch, 64, 5, 5, 5),
            out_channels,
            (3, 3, 3),
            (1, 1, 1),
            1,
            (0, 1, 1),
            "zeros",
            grid_size=(8, 8),
            config=config,
        )


@pytest.mark.parametrize(
    "B, C_in, C_out, T, H, W, kernel_size, stride, groups, padding, padding_mode",
    [
        # fmt: off
        # 1. baseline: k333, s111, g1, zeros, aligned Cin/Cout
        (1, 64, 64, 8, 10, 9, (3, 3, 3), (1, 1, 1), 1, (0, 1, 1), "zeros"),
        # 2. grouped conv + replicate padding
        (1, 64, 64, 8, 10, 9, (3, 3, 3), (1, 1, 1), 4, (0, 1, 1), "replicate"),
        # 3. kernel 1×1×1 + non-aligned Cout
        (1, 64, 48, 8, 10, 9, (1, 1, 1), (1, 1, 1), 1, (0, 1, 1), "zeros"),
        # 4. stride 2×2×2
        (1, 64, 64, 8, 10, 9, (3, 3, 3), (2, 2, 2), 1, (0, 1, 1), "zeros"),
        # 5. stride 2×2×2 + groups + replicate + non-aligned Cout
        (1, 64, 48, 8, 10, 9, (3, 3, 3), (2, 2, 2), 4, (0, 1, 1), "replicate"),
        # 6. kernel 1×1×1 + stride 2×2×2
        (1, 64, 64, 8, 10, 9, (1, 1, 1), (2, 2, 2), 1, (0, 1, 1), "zeros"),
        # 7. non-aligned Cin (12), k333, s111
        (1, 12, 64, 8, 10, 9, (3, 3, 3), (1, 1, 1), 1, (0, 1, 1), "zeros"),
        # 8. non-aligned Cin + kernel 1×1×1 + stride 2×2×2 + non-aligned Cout
        (1, 12, 48, 8, 10, 9, (1, 1, 1), (2, 2, 2), 1, (0, 1, 1), "zeros"),
        # 9. non-aligned Cin + groups + replicate + non-aligned Cout
        (1, 12, 48, 8, 10, 9, (3, 3, 3), (1, 1, 1), 4, (0, 1, 1), "replicate"),
        # 10. batch > 1
        (2, 64, 64, 8, 10, 9, (3, 3, 3), (1, 1, 1), 1, (0, 1, 1), "zeros"),
        # 11. kernel 1×1×1 + groups + zeros
        (1, 64, 64, 8, 10, 9, (1, 1, 1), (1, 1, 1), 4, (0, 1, 1), "zeros"),
        # 12. stride 2×2×2 + replicate + non-aligned Cin
        (1, 12, 64, 8, 10, 9, (3, 3, 3), (2, 2, 2), 1, (0, 1, 1), "replicate"),
        # fmt: on
    ],
    ids=[
        "k333_s111_g1_zeros_c64_c64",
        "k333_s111_g4_replicate_c64_c64",
        "k111_s111_g1_zeros_c64_c48",
        "k333_s222_g1_zeros_c64_c64",
        "k333_s222_g4_replicate_c64_c48",
        "k111_s222_g1_zeros_c64_c64",
        "k333_s111_g1_zeros_c12_c64",
        "k111_s222_g1_zeros_c12_c48",
        "k333_s111_g4_replicate_c12_c48",
        "k333_s111_g1_zeros_c64_c64_B2",
        "k111_s111_g4_zeros_c64_c64",
        "k333_s222_g1_replicate_c12_c64",
    ],
)
@skip_with_watcher("Skipping test with watcher enabled due to failure, see github issue #37184")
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
    grid_size = device.compute_with_storage_grid_size()
    run_conv3d_test(
        device,
        input_shape,
        C_out,
        kernel_size,
        stride,
        groups,
        padding,
        padding_mode,
        grid_size=grid_size,
    )


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode",
    [
        [(1, 64, 16, 16, 16), 64, (3, 3, 3), (1, 1, 1), 1, (0, 1, 1), "replicate"],
        [(1, 64, 16, 16, 16), 64, (3, 3, 3), (1, 1, 1), 2, (0, 1, 1), "replicate"],
    ],
)
@skip_with_watcher("Skipping test with watcher enabled due to failure, see github issue #37184")
def test_conv3d_cache_address(
    device,
    input_shape,
    out_channels,
    kernel_size,
    stride,
    groups,
    padding,
    padding_mode,
):
    # Test that program cache updates the addresses of the inputs
    grid_size = device.compute_with_storage_grid_size()
    dummy = []
    for _ in range(3):
        dummy.append(ttnn.from_torch(torch.randn(input_shape), device=device, layout=ttnn.TILE_LAYOUT))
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
    "input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode",
    [
        [(1, 64, 16, 16, 16), 64, (3, 3, 3), (1, 1, 1), 1, (0, 1, 1), "replicate"],
        [(1, 64, 16, 16, 16), 64, (3, 3, 3), (1, 1, 1), 2, (0, 1, 1), "replicate"],
    ],
)
@skip_with_watcher("Skipping test with watcher enabled due to failure, see github issue #37184")
def test_conv3d_cache_hash(
    device,
    input_shape,
    out_channels,
    kernel_size,
    stride,
    groups,
    padding,
    padding_mode,
):
    # Test that program cache does not re-use the same program for different inputs
    grid_size = device.compute_with_storage_grid_size()
    dummy = []
    for _ in range(3):
        for i in range(2):
            new_shape = (input_shape[0], input_shape[1] * (i + 1), input_shape[2], input_shape[3], input_shape[4])
            dummy.append(ttnn.from_torch(torch.randn(new_shape), device=device, layout=ttnn.TILE_LAYOUT))
            run_conv3d_test(
                device,
                new_shape,
                out_channels,
                kernel_size,
                stride,
                groups,
                padding,
                padding_mode,
                grid_size=grid_size,
            )

    # assert device.num_program_cache_entries() == 2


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


@pytest.mark.parametrize(
    "input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode",
    [
        [(1, 64, 8, 10, 9), 64, (3, 3, 3), (1, 1, 1), 1, (0, 1, 1), "zeros"],
        [(1, 64, 8, 10, 9), 64, (1, 1, 1), (1, 1, 1), 1, (0, 1, 1), "zeros"],
        [(1, 32, 4, 8, 8), 32, (3, 3, 3), (2, 2, 2), 1, (0, 1, 1), "zeros"],
        [(2, 3, 2, 14, 14), 1280, (2, 14, 14), (2, 14, 14), 1, (0, 0, 0), "zeros"],
    ],
    ids=["auto_block_k333", "auto_block_k111", "auto_block_stride222", "auto_block_large_kernel"],
)
def test_conv3d_no_config(device, input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode):
    """Test Conv3d with no config (auto-blocking with conservative defaults)."""
    tt_input, conv3d_module, gt_output, kernel_config, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, groups, padding, padding_mode, device
    )
    N, D_out, H_out, W_out = output_dims
    C = input_shape[1]

    # Prepare weights with C_in_block=0 (full C_in), matching the auto-blocking default
    w = conv3d_module.weight.data
    tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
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
        compute_kernel_config=kernel_config,
    )

    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    assert tt_output.shape == gt_output.shape
    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    logger.info(f"Compare conv3d (auto-blocking) torch vs ttnn: {pcc_message}")
    assert pcc_passed, pcc_message


@pytest.mark.parametrize("C_out", [48, 80, 112, 33])
def test_conv3d_non_aligned_output_channels(device, C_out):
    """Test Conv3d with output channels that are not a multiple of 32 (issue #38126)."""
    input_shape = (1, 32, 8, 10, 9)
    grid_size = device.compute_with_storage_grid_size()
    run_conv3d_test(
        device,
        input_shape,
        C_out,
        kernel_size=(3, 3, 3),
        stride=(1, 1, 1),
        padding=(0, 1, 1),
        padding_mode="zeros",
        groups=1,
        grid_size=grid_size,
    )


def test_conv3d_float32(device):
    """Test Conv3d end-to-end with FLOAT32 dtype."""
    input_shape = (1, 64, 8, 10, 9)
    grid_size = device.compute_with_storage_grid_size()
    run_conv3d_test(
        device,
        input_shape,
        out_channels=64,
        kernel_size=(3, 3, 3),
        stride=(1, 1, 1),
        groups=1,
        padding=(0, 1, 1),
        padding_mode="zeros",
        grid_size=grid_size,
        dtype=ttnn.DataType.FLOAT32,
    )


@pytest.mark.parametrize(
    "C_in_block",
    [32, 64],
    ids=["block32_8x_reduction", "block64_4x_reduction"],
)
def test_conv3d_fp32_reduction_c_in_blocking(device, C_in_block):
    """Test that fp32 intermediate CB prevents bf16 truncation in multi-block reduction.

    Uses C_in=256 with kernel_size=(3,3,3) to maximize the accumulation range.
    The baseline (C_in_block=256, single block, no reduction) establishes the
    "correct" output. Then runs the same conv with smaller C_in_block using both
    fp32 partials and bf16 partials, comparing mean absolute error vs baseline.

    The fp32 path should have significantly lower error than bf16 (typically 5-10x),
    confirming that fp32 intermediate CBs prevent truncation between partial sums.
    """
    input_shape = (1, 256, 4, 5, 5)
    out_channels = 32
    kernel_size = (3, 3, 3)
    stride = (1, 1, 1)
    padding = (0, 1, 1)
    padding_mode = "zeros"

    tt_input, conv3d_module, gt_output, _, output_dims = setup_conv3d_test(
        input_shape, out_channels, kernel_size, stride, 1, padding, padding_mode, device
    )
    N, D_out, H_out, W_out = output_dims
    C = input_shape[1]

    results = {}
    for label, c_in_blk, fp32_acc in [
        ("baseline", C, True),
        ("fp32", C_in_block, True),
        ("bf16", C_in_block, False),
    ]:
        tt_input = prepare_input_tensor(
            torch.randn(input_shape, dtype=torch.float32, generator=torch.manual_seed(42)), C, device
        )

        kernel_config = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=False,
        )
        config = create_conv3d_config(
            C_in_block=c_in_blk,
            compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        )

        w = conv3d_module.weight.data
        tt_weight = ttnn.from_torch(w, dtype=ttnn.DataType.BFLOAT16, pad_value=0)
        tt_weight = ttnn.experimental.prepare_conv3d_weights(
            weight_tensor=tt_weight, groups=1, C_in_block=config.C_in_block, alignment=ALIGNMENT, device=device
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
            groups=1,
            config=config,
            compute_kernel_config=kernel_config,
        )

        results[label] = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)

    baseline_output = results["baseline"]
    _, baseline_pcc_msg = check_with_pcc(gt_output, baseline_output, pcc=0.999)
    logger.info(f"Baseline (C_in_block={C}, no reduction) vs torch: {baseline_pcc_msg}")

    fp32_match, fp32_vs_baseline = check_with_pcc(baseline_output, results["fp32"], pcc=0.9999)
    fp32_mean_err = (results["fp32"] - baseline_output).abs().mean().item()
    logger.info(
        f"fp32 partials (C_in_block={C_in_block}) vs baseline: {fp32_vs_baseline}, mean_err={fp32_mean_err:.6f}"
    )

    _, bf16_vs_baseline = check_with_pcc(baseline_output, results["bf16"], pcc=0.99)
    bf16_mean_err = (results["bf16"] - baseline_output).abs().mean().item()
    logger.info(
        f"bf16 partials (C_in_block={C_in_block}) vs baseline: {bf16_vs_baseline}, mean_err={bf16_mean_err:.6f}"
    )

    assert fp32_match, f"fp32 partials (C_in_block={C_in_block}) diverged from baseline: {fp32_vs_baseline}"

    if fp32_mean_err == 0:
        error_ratio = float("inf")
    else:
        error_ratio = bf16_mean_err / fp32_mean_err
    logger.info(
        f"Error ratio bf16/fp32: {error_ratio:.1f}x (bf16 mean_err={bf16_mean_err:.6f}, fp32 mean_err={fp32_mean_err:.6f})"
    )
    assert error_ratio > 3.0, (
        f"fp32 reduction should have significantly lower error than bf16, "
        f"but ratio is only {error_ratio:.1f}x (fp32={fp32_mean_err:.6f}, bf16={bf16_mean_err:.6f})"
    )


def apply_logical_pad_mask(input_tensor, h_start, w_start, logical_h_mask, logical_w_mask):
    """Zero the [N, C, D, H, W] positions conv3d's logical-pad mask drops.

    The kernel masks on the GLOBAL spatial index (this device's origin + the local index), so the
    reference offsets the same way. A zero mask means that axis is unmasked.
    """
    masked = input_tensor.clone()
    _, _, _, H, W = masked.shape
    if logical_h_mask != 0:
        masked[:, :, :, (torch.arange(H) + h_start) >= logical_h_mask, :] = 0.0
    if logical_w_mask != 0:
        masked[:, :, :, :, (torch.arange(W) + w_start) >= logical_w_mask] = 0.0
    return masked


@pytest.mark.parametrize(
    "h_start, w_start, logical_h_mask, logical_w_mask",
    [
        (0, 0, 12, 0),
        (0, 0, 0, 10),
        (0, 0, 12, 10),
        (4, 2, 12, 10),
        (0, 0, 0, 0),
    ],
    ids=["h_only", "w_only", "h_and_w", "offset_origin", "mask_disabled"],
)
def test_conv3d_logical_pad_mask(device, h_start, w_start, logical_h_mask, logical_w_mask):
    """Masking an input position must match convolving over that position pre-zeroed.

    No halo buffer is passed, so this covers masking standalone: the plain persistent-padded path
    where the reader masks a padded input in-kernel rather than reading neighbor pixels. The
    mask_disabled case pins the opt-out — a pad offset alone must not change the result.
    """
    input_shape = (1, 32, 4, 16, 16)
    out_channels = 32
    kernel_size = (3, 3, 3)
    stride = (1, 1, 1)
    padding = (0, 1, 1)
    groups = 1
    dtype = ttnn.DataType.BFLOAT16

    torch.manual_seed(42)
    N, C, D, H, W = input_shape
    D_out = _out_size(D, padding[0], stride[0], kernel_size[0], 1)
    H_out = _out_size(H, padding[1], stride[1], kernel_size[1], 1)
    W_out = _out_size(W, padding[2], stride[2], kernel_size[2], 1)

    input_tensor = torch.randn(N, C, D, H, W, dtype=torch.float32)
    conv3d_module = nn.Conv3d(
        C,
        out_channels,
        groups=groups,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        bias=True,
        padding_mode="zeros",
    )

    masked_input = apply_logical_pad_mask(input_tensor, h_start, w_start, logical_h_mask, logical_w_mask)
    gt_output = conv3d_module(masked_input)

    if logical_h_mask != 0 or logical_w_mask != 0:
        # Without this the test would still pass if masking silently did nothing.
        assert not torch.allclose(gt_output, conv3d_module(input_tensor)), "mask does not affect this shape"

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
        weight_tensor=tt_weight, groups=groups, C_in_block=config.C_in_block, alignment=ALIGNMENT, device=device
    )
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1), device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, pad_value=0
    )
    # One page holding this device's [h_start, w_start] spatial origin.
    pad_offset_tensor = ttnn.from_torch(
        torch.tensor([[h_start, w_start]], dtype=torch.int32),
        device=device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    tt_output = ttnn.experimental.conv3d(
        input_tensor=tt_input,
        weight_tensor=tt_weight,
        device=device,
        bias_tensor=tt_bias,
        dtype=dtype,
        output_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        groups=groups,
        padding=padding,
        dilation=(1, 1, 1),
        padding_mode="zeros",
        config=config,
        compute_kernel_config=kernel_config,
        logical_h_mask=logical_h_mask,
        logical_w_mask=logical_w_mask,
        pad_offset_tensor=pad_offset_tensor,
    )

    tt_output = reshape_output(tt_output, N, D_out, H_out, W_out, out_channels, device)
    assert tt_output.shape == gt_output.shape

    pcc_passed, pcc_message = check_with_pcc(gt_output, tt_output, pcc=0.999)
    logger.info(
        f"logical-pad mask (start=({h_start},{w_start}), logical=({logical_h_mask},{logical_w_mask})): {pcc_message}"
    )
    assert pcc_passed, pcc_message


@pytest.mark.parametrize(
    "padding_mode, dilation, halo_pages, expected",
    [
        ("replicate", (1, 1, 1), 512, "padding_mode"),
        ("zeros", (1, 2, 2), 512, "spatial reuse and no dilation"),
        ("zeros", (1, 1, 1), 1, "sections need"),
    ],
    ids=["rejects_replicate", "rejects_dilation", "rejects_undersized_halo"],
)
def test_conv3d_halo_buffer_rejects_unsupported(device, expect_error, padding_mode, dilation, halo_pages, expected):
    """A halo buffer the reader cannot honor must fail on the host, not silently degrade.

    Each case selects a path with no halo support: replicate clamping, the direct reader (dilated),
    and a buffer too small for the [Htop|Hbot|Wleft|Wright] sections.
    """
    input_shape = (1, 32, 4, 16, 16)
    out_channels = 32
    kernel_size = (3, 3, 3)
    dtype = ttnn.DataType.BFLOAT16

    torch.manual_seed(42)
    N, C, D, H, W = input_shape
    input_tensor = torch.randn(N, C, D, H, W, dtype=torch.float32)
    conv3d_module = nn.Conv3d(C, out_channels, kernel_size=kernel_size, padding=(0, 1, 1), bias=True)

    tt_input = prepare_input_tensor(input_tensor, C, device, dtype=dtype)
    config = create_conv3d_config(C_in_block=32, dilation=dilation, weights_dtype=dtype)
    tt_weight = ttnn.from_torch(conv3d_module.weight.data, dtype=dtype, pad_value=0)
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=tt_weight, groups=1, C_in_block=config.C_in_block, alignment=ALIGNMENT, device=device
    )
    tt_bias = ttnn.from_torch(
        conv3d_module.bias.data.reshape(1, -1), device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, pad_value=0
    )
    halo_buffer = ttnn.from_torch(
        torch.zeros(halo_pages, C).bfloat16(), device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT
    )

    with expect_error(RuntimeError, expected):
        ttnn.experimental.conv3d(
            input_tensor=tt_input,
            weight_tensor=tt_weight,
            device=device,
            bias_tensor=tt_bias,
            dtype=dtype,
            output_channels=out_channels,
            kernel_size=kernel_size,
            stride=(1, 1, 1),
            groups=1,
            padding=(0, 1, 1),
            dilation=dilation,
            padding_mode=padding_mode,
            config=config,
            halo_buffer=halo_buffer,
        )


def _prepare_fp32_conv3d_weight(weight, C_in_block, device):
    tt_weight = ttnn.from_torch(weight, dtype=ttnn.float32, pad_value=0)
    return ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=tt_weight, groups=1, C_in_block=C_in_block, alignment=ALIGNMENT, device=device
    )


@pytest.mark.parametrize(
    "C_in, C_out, kernel, T",
    [(512, 512, 11, 400), (128, 128, 3, 1900), (2048, 1024, 7, 80)],
    ids=["cin512_cout512_k11_t400", "cin128_cout128_k3_t1900", "cin2048_cout1024_k7_t80"],
)
def test_conv3d_fp32_operand_split(device, C_in, C_out, kernel, T):
    """In-kernel hi/lo operand split vs the three-pass host split and the unsplit fp32 conv, 1-D convs along T."""
    torch.manual_seed(0)
    N = 2
    kernel_size = (kernel, 1, 1)
    padding = (kernel // 2, 0, 0)
    conv3d_module = nn.Conv3d(C_in, C_out, kernel_size=kernel_size, padding=padding, bias=True)
    weight = conv3d_module.weight.detach().clone()
    bias = conv3d_module.bias.detach().clone()
    input_tensor = torch.randn(N, C_in, T, 1, 1) * 0.1
    with torch.no_grad():
        golden = conv3d_module.double()(input_tensor.double())

    # The fp32 multiply keeps ~11 significand bits per operand; hi = bf16(W) plus the exact residual
    # lo = W - hi carries the rest, and the op expects the weight in that hi form.
    weight_hi = weight.bfloat16().float()
    weight_lo = weight - weight_hi

    grid_size = device.compute_with_storage_grid_size()
    config, split_config = (
        create_conv3d_config(
            T_out_block=8,
            C_out_block=32,
            C_in_block=128,
            compute_with_storage_grid_size=grid_size,
            weights_dtype=ttnn.float32,
        )
        for _ in range(2)
    )
    split_config.enable_fp32_operand_split = True
    kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    tt_input = prepare_input_tensor(input_tensor, C_in, device, dtype=ttnn.float32)
    tt_weight_hi = _prepare_fp32_conv3d_weight(weight_hi, config.C_in_block, device)
    tt_weight_lo = _prepare_fp32_conv3d_weight(weight_lo, config.C_in_block, device)
    tt_bias = ttnn.from_torch(
        bias.reshape(1, -1), device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, pad_value=0
    )

    def conv(x, w, bias_tensor=None, weight_lo_tensor=None):
        return ttnn.experimental.conv3d(
            input_tensor=x,
            weight_tensor=w,
            device=device,
            bias_tensor=bias_tensor,
            dtype=ttnn.float32,
            output_channels=C_out,
            kernel_size=kernel_size,
            padding=padding,
            config=split_config if weight_lo_tensor is not None else config,
            compute_kernel_config=kernel_config,
            weight_lo_tensor=weight_lo_tensor,
        )

    plain = conv(tt_input, tt_weight_hi, tt_bias)
    x_hi = ttnn.typecast(ttnn.typecast(tt_input, ttnn.bfloat16), ttnn.float32)
    x_lo = ttnn.subtract(tt_input, x_hi)
    host_split = ttnn.add(
        ttnn.add(conv(x_hi, tt_weight_hi, tt_bias), conv(x_hi, tt_weight_lo)), conv(x_lo, tt_weight_hi)
    )
    kernel_split = conv(tt_input, tt_weight_hi, tt_bias, weight_lo_tensor=tt_weight_lo)

    outputs = {
        name: reshape_output(t, N, T, 1, 1, C_out, device).double()
        for name, t in (("plain", plain), ("host", host_split), ("kernel", kernel_split))
    }
    rel_rmse = {name: ((out - golden).pow(2).mean().sqrt() / golden.std()).item() for name, out in outputs.items()}
    kernel_vs_host = (outputs["kernel"] - outputs["host"]).abs().max().item()
    logger.info(
        f"C_in={C_in} C_out={C_out} k={kernel} T={T}: rel_rmse {rel_rmse}, kernel vs host max |diff| {kernel_vs_host:.3e}"
    )

    assert (
        rel_rmse["kernel"] <= 1.05 * rel_rmse["host"]
    ), f"kernel split is less accurate than the host split: {rel_rmse}"
    assert rel_rmse["kernel"] <= 0.70 * rel_rmse["plain"], f"kernel split did not beat the unsplit conv: {rel_rmse}"


def test_conv3d_fp32_operand_split_raw_weights(device):
    """Raw rank-5 W_hi / W_lo passed straight to conv3d: the op prepares weight_lo_tensor itself, and the result
    matches the pre-prepared split exactly (split first, then prepare both with the same arguments)."""
    torch.manual_seed(0)
    N, C_in, C_out, kernel, T = 1, 128, 64, 3, 64
    kernel_size = (kernel, 1, 1)
    padding = (kernel // 2, 0, 0)
    weight = torch.randn(C_out, C_in, *kernel_size) * 0.05
    weight_hi = weight.bfloat16().float()
    weight_lo = weight - weight_hi
    input_tensor = torch.randn(N, C_in, T, 1, 1) * 0.1

    config = create_conv3d_config(
        T_out_block=8,
        C_out_block=32,
        C_in_block=128,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        weights_dtype=ttnn.float32,
    )
    config.enable_fp32_operand_split = True
    kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    tt_input = prepare_input_tensor(input_tensor, C_in, device, dtype=ttnn.float32)

    def conv(w, w_lo):
        return ttnn.experimental.conv3d(
            input_tensor=tt_input,
            weight_tensor=w,
            device=device,
            dtype=ttnn.float32,
            output_channels=C_out,
            kernel_size=kernel_size,
            padding=padding,
            config=config,
            compute_kernel_config=kernel_config,
            weight_lo_tensor=w_lo,
        )

    raw = conv(
        ttnn.from_torch(weight_hi, dtype=ttnn.float32, pad_value=0),
        ttnn.from_torch(weight_lo, dtype=ttnn.float32, pad_value=0),
    )
    prepared = conv(
        _prepare_fp32_conv3d_weight(weight_hi, config.C_in_block, device),
        _prepare_fp32_conv3d_weight(weight_lo, config.C_in_block, device),
    )
    raw_out = reshape_output(raw, N, T, 1, 1, C_out, device)
    prepared_out = reshape_output(prepared, N, T, 1, 1, C_out, device)
    assert torch.equal(raw_out, prepared_out), "raw rank-5 weights and pre-prepared weights disagree"


def test_conv3d_rejects_c_in_block_not_tile_aligned_with_kernel(device, expect_error):
    """kernel_volume * C_in_block must be tile aligned when C_in is split into several blocks."""
    config = create_conv3d_config(C_in_block=16)
    with expect_error(RuntimeError, "must be a multiple of 32 when C_in is split into multiple blocks"):
        run_conv3d_test(
            device,
            (1, 32, 3, 6, 6),
            32,
            (3, 3, 3),
            (1, 1, 1),
            1,
            (0, 0, 0),
            "zeros",
            config=config,
        )


@pytest.mark.parametrize("block", ["T_out_block", "H_out_block", "W_out_block"])
def test_conv3d_rejects_zero_out_block(device, block, expect_error):
    C, out_channels, kernel_size = 32, 32, (3, 3, 3)
    torch.manual_seed(0)
    input_tensor = torch.randn(1, C, 4, 8, 8, dtype=torch.float32)
    conv3d_module = nn.Conv3d(C, out_channels, kernel_size=kernel_size, padding=(0, 1, 1), bias=False)
    tt_input = prepare_input_tensor(input_tensor, C, device)
    config = create_conv3d_config(C_in_block=32, **{block: 0})
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=ttnn.from_torch(conv3d_module.weight.data, dtype=ttnn.bfloat16, pad_value=0),
        groups=1,
        C_in_block=config.C_in_block,
        alignment=ALIGNMENT,
        device=device,
    )
    with expect_error(RuntimeError, f"{block} .* must be greater than 0"):
        ttnn.experimental.conv3d(
            input_tensor=tt_input,
            weight_tensor=tt_weight,
            device=device,
            dtype=ttnn.bfloat16,
            output_channels=out_channels,
            kernel_size=kernel_size,
            stride=(1, 1, 1),
            padding=(0, 1, 1),
            padding_mode="zeros",
            config=config,
        )


def test_prepare_conv3d_weights_rejects_zero_alignment(device, expect_error):
    weight = ttnn.from_torch(torch.randn(32, 32, 3, 3, 3), dtype=ttnn.bfloat16, pad_value=0)
    with expect_error(RuntimeError, "alignment must be greater than 0"):
        ttnn.experimental.prepare_conv3d_weights(
            weight_tensor=weight, groups=1, C_in_block=32, alignment=0, device=device
        )


def _conv3d_halo_pages(x, pad_h, pad_w):
    """The halo buffer of an interior [N, T, H, W, C] block cut from x = [N, T, H + 2 pad_h, W + 2 pad_w, C]:
    pages [H-top | H-bot | W-left | W-right], each section ordered by frame (n, t), row, column."""
    C = x.shape[-1]
    H = x.shape[2] - 2 * pad_h
    W = x.shape[3] - 2 * pad_w
    sections = [
        x[:, :, :pad_h, pad_w : pad_w + W],
        x[:, :, pad_h + H :, pad_w : pad_w + W],
        x[:, :, :, :pad_w],
        x[:, :, :, pad_w + W :],
    ]
    return torch.cat([s.reshape(-1, C) for s in sections])


@pytest.mark.parametrize("use_halo", [False, True], ids=["plain", "halo"])
@pytest.mark.parametrize("use_bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("c_in_block", [32, 64], ids=["c_in_split", "c_in_whole"])
def test_conv3d_one_program_for_every_input_size(device, c_in_block, use_bias, use_halo):
    """One conv3d layer at several input sizes compiles one program: the input's N, T, H and W are runtime
    arguments. The sizes differ in T, H and W output blocks and in batch, and the first has fewer output blocks
    than the program has spatial slots. Each output is checked against torch, and a program built for that size
    alone must give the same bits as the cached one."""
    C_in, C_out = 64, 64
    kernel_size, stride, padding = (3, 3, 3), (1, 1, 1), (0, 1, 1)
    pad_h, pad_w = padding[1], padding[2]
    sizes = [(1, 3, 4, 8), (1, 3, 10, 36), (2, 5, 6, 20)]  # N, T, H, W

    torch.manual_seed(0)
    module = nn.Conv3d(C_in, C_out, kernel_size=kernel_size, stride=stride, padding=0, bias=use_bias)
    config = create_conv3d_config(
        T_out_block=1,
        H_out_block=2,
        W_out_block=4,
        C_out_block=32,
        C_in_block=c_in_block,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
    )
    kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    tt_weight = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=ttnn.from_torch(module.weight.data, dtype=ttnn.bfloat16, pad_value=0),
        groups=1,
        C_in_block=c_in_block,
        alignment=ALIGNMENT,
        device=device,
    )
    # Tiled once here: conv3d tilizes a row-major weight on every call, which is a program of its own.
    tt_weight = ttnn.to_layout(tt_weight, ttnn.TILE_LAYOUT)
    tt_bias = (
        ttnn.from_torch(
            module.bias.data.reshape(1, -1), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, pad_value=0
        )
        if use_bias
        else None
    )

    # x holds the input with its spatial border: zeros without a halo, neighbour data with one.
    inputs = []
    for N, T, H, W in sizes:
        x = torch.randn(N, T, H + 2 * pad_h, W + 2 * pad_w, C_in).bfloat16().float()
        if not use_halo:
            x[:, :, :pad_h] = 0
            x[:, :, H + pad_h :] = 0
            x[:, :, :, :pad_w] = 0
            x[:, :, :, W + pad_w :] = 0
        inputs.append(x)

    def run(x):
        """The output, and the program-cache entries the conv3d call added."""
        interior = x[:, :, pad_h:-pad_h, pad_w:-pad_w].contiguous()
        tt_input = ttnn.from_torch(interior, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        halo = None
        if use_halo:
            halo = ttnn.from_torch(
                _conv3d_halo_pages(x, pad_h, pad_w), device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
            )
        entries = device.num_program_cache_entries()
        out = ttnn.experimental.conv3d(
            input_tensor=tt_input,
            weight_tensor=tt_weight,
            bias_tensor=tt_bias,
            device=device,
            dtype=ttnn.bfloat16,
            output_channels=C_out,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            padding_mode="zeros",
            groups=1,
            config=config,
            compute_kernel_config=kernel_config,
            halo_buffer=halo,
        )
        growth = device.num_program_cache_entries() - entries
        return ttnn.to_torch(out).float(), growth

    outputs = []
    for i, x in enumerate(inputs):
        out, growth = run(x)
        assert growth == (1 if i == 0 else 0), f"size {sizes[i]}: program cache grew by {growth}"
        expected = module(x.permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)
        assert out.shape == expected.shape
        pcc_passed, pcc_message = check_with_pcc(expected, out, pcc=0.999)
        logger.info(f"size {sizes[i]}: conv3d vs torch {pcc_message}")
        assert pcc_passed, pcc_message
        outputs.append(out)

    for i in range(1, len(inputs)):
        device.clear_program_cache()
        assert torch.equal(run(inputs[i])[0], outputs[i]), f"size {sizes[i]}: cached program differs from a fresh one"

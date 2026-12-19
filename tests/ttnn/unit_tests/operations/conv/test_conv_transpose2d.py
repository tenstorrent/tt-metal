# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from loguru import logger

import torch
import pytest
from tt_py_test_utils_common.utility_functions import (
    is_wormhole_b0,
    is_blackhole,
)
import ttnn
from tests.ttnn.utils_for_testing import assert_allclose, assert_with_pcc
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_sharded_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.conv.conv_test_utils import (
    check_docstring_says,
    docstring_sharded_input_config,
    placement,
)

from tests.ttnn.nightly.unit_tests.operations.conv.test_conv_transpose2d import (
    run_conv_transpose2d,
    SliceHeight,
    SliceWidth,
    L1Full,
)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 64 * 1024}], indirect=True)
@pytest.mark.parametrize(
    "batch_size, input_height, input_width, input_channels, output_channels, filter_height, filter_width, stride_h, stride_w, pad_h, pad_w, out_pad_h, out_pad_w, config, shard_layout",
    (
        # Stride = 1
        (1, 8, 8, 256, 256, 3, 3, 1, 1, 1, 1, 0, 0, None, ttnn.TensorMemoryLayout.BLOCK_SHARDED),
        (1, 16, 16, 256, 256, 3, 3, 1, 1, 1, 1, 0, 0, None, ttnn.TensorMemoryLayout.BLOCK_SHARDED),
        (1, 256, 256, 32, 32, 3, 3, 1, 1, 1, 1, 0, 0, {"act_block_h": 64}, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        (1, 256, 256, 32, 32, 1, 1, 1, 1, 0, 0, 0, 0, {"act_block_h": 64}, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        # Stride = 2
        (1, 8, 8, 32, 64, 3, 3, 2, 2, 1, 1, 1, 1, None, ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        (1, 128, 128, 32, 64, 3, 3, 2, 2, 1, 1, 1, 1, {"act_block_h": 64}, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        (1, 16, 16, 256, 256, 3, 3, 2, 2, 1, 1, 1, 1, None, ttnn.TensorMemoryLayout.BLOCK_SHARDED),
        (1, 16, 16, 32, 32, 3, 3, 2, 2, 1, 1, 0, 0, None, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        # Vanilla Unet
        # Filter Size = 2 not supported in Block sharded
        (1, 30, 40, 512, 256, 3, 3, 2, 2, 1, 1, 1, 1, {"act_block_h": 64}, ttnn.TensorMemoryLayout.BLOCK_SHARDED),
    ),
)
# Pairwise subset of weights_dtype x activations_dtype x preprocess_weights x mirror_kernel;
# the full grid is in tests/ttnn/nightly/unit_tests/operations/conv/test_conv_transpose2d.py.
@pytest.mark.parametrize(
    "weights_dtype, activations_dtype, preprocess_weights, mirror_kernel",
    [
        (ttnn.bfloat16, ttnn.bfloat16, False, False),
        (ttnn.bfloat16, ttnn.bfloat8_b, True, True),
        (ttnn.bfloat8_b, ttnn.bfloat16, True, True),
        (ttnn.bfloat8_b, ttnn.bfloat8_b, False, True),
        (ttnn.bfloat8_b, ttnn.bfloat8_b, True, False),
    ],
)
def test_simple_conv_t2d(
    device,
    activations_dtype,
    weights_dtype,
    batch_size,
    output_channels,
    input_channels,
    input_height,
    input_width,
    filter_height,
    filter_width,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    out_pad_h,
    out_pad_w,
    config,
    shard_layout,
    mirror_kernel,
    preprocess_weights,
):
    if device.core_grid.y != 8 and is_wormhole_b0():
        pytest.skip("Needs 8x8 Grid for Wormhole_b0")
    run_conv_transpose2d(
        device,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        activations_dtype=activations_dtype,
        weights_dtype=weights_dtype,
        batch_size=batch_size,
        output_channels=output_channels,
        input_channels=input_channels,
        input_height=input_height,
        input_width=input_width,
        filter_height=filter_height,
        filter_width=filter_width,
        stride_h=stride_h,
        stride_w=stride_w,
        pad_h=pad_h,
        pad_w=pad_w,
        out_pad_h=out_pad_h,
        out_pad_w=out_pad_w,
        config_override=config,
        shard_layout=shard_layout,
        auto_shard=True,
        mirror_kernel=mirror_kernel,
        preprocess_weights_bias=preprocess_weights,
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 64 * 1024}], indirect=True)
@pytest.mark.parametrize(
    "batch_size, input_height, input_width, input_channels, output_channels, filter_height, filter_width, stride_h, stride_w, pad_h, pad_w, out_pad_h, out_pad_w, config, shard_layout, num_slices, slice_type",
    (
        # fmt: off
        # num_slices=0 lets the op choose. At these sizes it picks one slice (the L1 path), so the last row forces 4.
        (1,  128, 512,  64, 64,  3, 3, 1, 1, 1, 1, 0, 0, None, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 0, SliceWidth ),
        (1,   32,  32,  64, 64,  8, 8, 4, 4, 2, 2, 2, 2, None, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 0, SliceWidth ),
        (16,  16,  16, 256, 128, 2, 2, 2, 2, 0, 0, 0, 0, None, ttnn.TensorMemoryLayout.BLOCK_SHARDED,  0, SliceWidth ),
        (1,  128, 512,  64, 64,  3, 3, 1, 1, 1, 1, 0, 0, None, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 4, SliceWidth ),
        # fmt: on
    ),
)
@pytest.mark.parametrize(
    "weights_dtype",
    [
        ttnn.bfloat16,
    ],
)
@pytest.mark.parametrize(
    "activations_dtype, layout",
    [
        (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
    ],
)
@pytest.mark.parametrize("preprocess_weights", [False])
@pytest.mark.parametrize("mirror_kernel", [False])
def test_convt2d_dram(
    device,
    activations_dtype,
    weights_dtype,
    batch_size,
    output_channels,
    input_channels,
    input_height,
    input_width,
    filter_height,
    filter_width,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    out_pad_h,
    out_pad_w,
    config,
    shard_layout,
    layout,
    mirror_kernel,
    preprocess_weights,
    num_slices,
    slice_type,
):
    if device.core_grid.y != 8 and is_wormhole_b0():
        pytest.skip("Needs 8x8 Grid for Wormhole_b0")
    dram_slice_config = ttnn.Conv2dSliceConfig(
        slice_type=slice_type,
        num_slices=num_slices,
    )
    if is_blackhole() and config is not None:
        # Blackhole requires different act_block_h to be divisble
        config["act_block_h"] = 32
    run_conv_transpose2d(
        device,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        activations_dtype=activations_dtype,
        weights_dtype=weights_dtype,
        batch_size=batch_size,
        output_channels=output_channels,
        input_channels=input_channels,
        input_height=input_height,
        input_width=input_width,
        filter_height=filter_height,
        filter_width=filter_width,
        stride_h=stride_h,
        stride_w=stride_w,
        pad_h=pad_h,
        pad_w=pad_w,
        out_pad_h=out_pad_h,
        out_pad_w=out_pad_w,
        config_override=config,
        shard_layout=shard_layout,
        layout=layout,
        auto_shard=True,
        mirror_kernel=mirror_kernel,
        preprocess_weights_bias=preprocess_weights,
        dram_slice_config=dram_slice_config,
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 64 * 1024}], indirect=True)
@pytest.mark.parametrize(
    "batch_size, input_height, input_width, input_channels, output_channels, filter_height, filter_width, stride_h, stride_w, pad_h, pad_w, out_pad_h, out_pad_w, config, shard_layout",
    (
        # Stride = 1
        (1, 8, 8, 256, 256, 3, 3, 1, 1, 1, 1, 0, 0, None, ttnn.TensorMemoryLayout.BLOCK_SHARDED),
        (1, 16, 16, 256, 256, 3, 3, 1, 1, 1, 1, 0, 0, None, ttnn.TensorMemoryLayout.BLOCK_SHARDED),
        (1, 256, 256, 32, 32, 3, 3, 1, 1, 1, 1, 0, 0, {"act_block_h": 64}, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        # Stride = 2
        (1, 8, 8, 32, 64, 3, 3, 2, 2, 1, 1, 1, 1, None, ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        (1, 128, 128, 32, 64, 3, 3, 2, 2, 1, 1, 1, 1, {"act_block_h": 64}, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
    ),
)
@pytest.mark.parametrize(
    "weights_dtype",
    [
        ttnn.bfloat16,
        ttnn.bfloat8_b,
    ],
)
@pytest.mark.parametrize(
    "activations_dtype",
    [
        ttnn.bfloat16,
        ttnn.bfloat8_b,
    ],
)
@pytest.mark.parametrize("mirror_kernel", [True, False])
def test_simple_conv_t2d_weights_bias_match(
    device,
    activations_dtype,
    weights_dtype,
    batch_size,
    output_channels,
    input_channels,
    input_height,
    input_width,
    filter_height,
    filter_width,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    out_pad_h,
    out_pad_w,
    config,
    shard_layout,
    mirror_kernel,
):
    """
    Test that verifies weights and bias returned by conv_transpose2d (with preprocess_weights=False)
    match exactly with weights and bias from prepare_conv_transpose2d_weights/bias functions.
    """
    if device.core_grid.y != 8 and is_wormhole_b0():
        pytest.skip("Needs 8x8 Grid for Wormhole_b0")

    torch.manual_seed(0)
    conv_input_shape = [batch_size, input_channels, input_height, input_width]
    conv_weight_shape = [input_channels, output_channels, filter_height, filter_width]
    conv_bias_shape = [1, 1, 1, output_channels]

    torch_input_tensor_nchw = torch.randn(conv_input_shape, dtype=torch.bfloat16).float()
    torch_input_tensor = torch.permute(torch_input_tensor_nchw, (0, 2, 3, 1))
    torch_weight_tensor = torch.randn(conv_weight_shape, dtype=torch.bfloat16).float()
    torch_bias_tensor = torch.randn(conv_bias_shape, dtype=torch.bfloat16).float()

    # Create ttnn tensors
    tt_weight_tensor = ttnn.from_torch(
        torch_weight_tensor, weights_dtype if weights_dtype != ttnn.bfloat8_b else ttnn.float32
    )
    if not mirror_kernel:
        torch_flipped_weights = torch.flip(torch_weight_tensor, [2, 3])
        tt_weight_tensor = ttnn.from_torch(
            torch_flipped_weights, weights_dtype if weights_dtype != ttnn.bfloat8_b else ttnn.float32
        )

    tt_bias_tensor = ttnn.from_torch(
        torch_bias_tensor, weights_dtype if weights_dtype != ttnn.bfloat8_b else ttnn.float32
    )
    tt_input_tensor = ttnn.from_torch(torch_input_tensor, ttnn.bfloat16, device=device)

    # Setup configs
    conv_config = ttnn.Conv2dConfig(
        weights_dtype=weights_dtype,
        shard_layout=None,  # auto_shard
        deallocate_activation=False,
        enable_act_double_buffer=False,
        output_layout=ttnn.TILE_LAYOUT,
        config_tensors_in_dram=False,
    )
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    if config and "act_block_h" in config:
        conv_config.act_block_h_override = config["act_block_h"]
    if config and "act_block_w_div" in config:
        conv_config.act_block_w_div = config["act_block_w_div"]

    # Run conv_transpose2d with preprocess_weights_bias=False (weights on host)
    dilation = 1
    [tt_output_tensor_on_device, [out_height, out_width], [weights_from_conv, bias_from_conv]] = ttnn.conv_transpose2d(
        input_tensor=tt_input_tensor,
        weight_tensor=tt_weight_tensor,
        in_channels=input_channels,
        out_channels=output_channels,
        device=device,
        bias_tensor=tt_bias_tensor,
        kernel_size=(filter_height, filter_width),
        stride=(stride_h, stride_w),
        padding=(pad_h, pad_w),
        output_padding=(out_pad_h, out_pad_w),
        dilation=(dilation, dilation),
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        conv_config=conv_config,
        compute_config=compute_config,
        groups=1,
        mirror_kernel=mirror_kernel,
        return_output_dim=True,
        return_weights_and_bias=True,
        dtype=activations_dtype,
    )

    # Now call prepare functions separately
    tt_weight_tensor_host = ttnn.from_torch(
        torch_weight_tensor, weights_dtype if weights_dtype != ttnn.bfloat8_b else ttnn.float32
    )
    if not mirror_kernel:
        torch_flipped_weights = torch.flip(torch_weight_tensor, [2, 3])
        tt_weight_tensor_host = ttnn.from_torch(
            torch_flipped_weights, weights_dtype if weights_dtype != ttnn.bfloat8_b else ttnn.float32
        )

    tt_bias_tensor_host = ttnn.from_torch(
        torch_bias_tensor, weights_dtype if weights_dtype != ttnn.bfloat8_b else ttnn.float32
    )

    weights_from_prepare = ttnn.prepare_conv_transpose2d_weights(
        weight_tensor=tt_weight_tensor_host,
        input_memory_config=ttnn.L1_MEMORY_CONFIG,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        weights_format="IOHW",
        in_channels=input_channels,
        out_channels=output_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=(filter_height, filter_width),
        stride=(stride_h, stride_w),
        padding=(pad_h, pad_w),
        dilation=(dilation, dilation),
        has_bias=True,
        groups=1,
        device=device,
        conv_config=conv_config,
        compute_config=compute_config,
        mirror_kernel=mirror_kernel,
        input_dtype=activations_dtype,
    )

    bias_from_prepare = ttnn.prepare_conv_transpose2d_bias(
        bias_tensor=tt_bias_tensor_host,
        input_memory_config=ttnn.L1_MEMORY_CONFIG,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        in_channels=input_channels,
        out_channels=output_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        device=device,
        kernel_size=(filter_height, filter_width),
        stride=(stride_h, stride_w),
        padding=(pad_h, pad_w),
        dilation=(dilation, dilation),
        groups=1,
        conv_config=conv_config,
        compute_config=compute_config,
        input_dtype=activations_dtype,
    )

    # Convert to torch tensors for comparison
    weights_conv_torch = ttnn.to_torch(weights_from_conv.cpu())
    weights_prepare_torch = ttnn.to_torch(weights_from_prepare.cpu())
    bias_conv_torch = ttnn.to_torch(bias_from_conv.cpu())
    bias_prepare_torch = ttnn.to_torch(bias_from_prepare.cpu())

    # Verify that weights and bias match exactly
    logger.info(f"Weights shape from conv: {weights_conv_torch.shape}, from prepare: {weights_prepare_torch.shape}")
    logger.info(f"Bias shape from conv: {bias_conv_torch.shape}, from prepare: {bias_prepare_torch.shape}")

    assert torch.equal(
        weights_conv_torch, weights_prepare_torch
    ), "Weights from conv_transpose2d don't match weights from prepare_conv_transpose2d_weights"
    assert torch.equal(
        bias_conv_torch, bias_prepare_torch
    ), "Bias from conv_transpose2d don't match bias from prepare_conv_transpose2d_bias"

    logger.info("Weights and bias from conv_transpose2d match prepare functions exactly!")


@pytest.mark.parametrize("device_params", [{"l1_small_size": 64 * 1024}], indirect=True)
# fmt: off
@pytest.mark.parametrize(
    "batch_size, input_height, input_width, input_channels, output_channels, filter_height, filter_width, stride_h, stride_w, pad_h, pad_w, out_pad_h, out_pad_w, config, enable_act_double_buffer",
    (
        (1, 64, 8, 64, 64, 4, 4, 2, 2, 1, 1, 0, 0, {"act_block_h": 32*2}, True),
        (1, 128, 16, 128, 64, 4, 4, 2, 2, 1, 1, 0, 0, {"act_block_h": 32*2}, True),
        (1, 256, 32, 128, 64, 4, 4, 2, 2, 1, 1, 0, 0, {"act_block_h": 32*2}, True),
        (1, 512, 64, 128, 2, 4, 4, 2, 2, 1, 1, 0, 0, {"act_block_h": 32*2}, True),
    ),
)
# fmt: on
@pytest.mark.parametrize(
    "weights_dtype",
    [
        ttnn.bfloat8_b,
    ],
)
@pytest.mark.parametrize(
    "activations_dtype",
    [
        ttnn.bfloat8_b,
    ],
)
def test_conv_transpose2d_model_fruit(
    device,
    activations_dtype,
    weights_dtype,
    batch_size,
    output_channels,
    input_channels,
    input_height,
    input_width,
    filter_height,
    filter_width,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    out_pad_h,
    out_pad_w,
    config,
    enable_act_double_buffer,
    mirror_kernel=False,
):
    if device.core_grid.y != 8 and is_wormhole_b0():
        pytest.skip("Needs 8x8 Grid for Wormhole_b0")
    run_conv_transpose2d(
        device,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        activations_dtype=activations_dtype,
        weights_dtype=weights_dtype,
        batch_size=batch_size,
        output_channels=output_channels,
        input_channels=input_channels,
        input_height=input_height,
        input_width=input_width,
        filter_height=filter_height,
        filter_width=filter_width,
        stride_h=stride_h,
        stride_w=stride_w,
        pad_h=pad_h,
        pad_w=pad_w,
        out_pad_h=out_pad_h,
        out_pad_w=out_pad_w,
        config_override=config,
        auto_shard=True,
        enable_act_double_buffer=enable_act_double_buffer,
        mirror_kernel=mirror_kernel,
    )


@pytest.mark.parametrize(
    "batch_size, input_height, input_width, input_channels, output_channels, filter_height, filter_width, stride_h, stride_w, pad_h, pad_w, out_pad_h, out_pad_w",
    (
        # Test config_tensors_in_dram parameter with various configurations
        # No l1_small_size fixture - the point is to test DRAM storage to avoid L1_SMALL usage
        (1, 16, 16, 256, 256, 3, 3, 2, 2, 1, 1, 0, 0),
        (1, 8, 8, 256, 256, 3, 3, 1, 1, 1, 1, 0, 0),
        (1, 256, 256, 32, 32, 3, 3, 1, 1, 1, 1, 0, 0),
    ),
)
def test_conv_transpose2d_config_tensors_in_dram(
    device,
    batch_size,
    output_channels,
    input_channels,
    input_height,
    input_width,
    filter_height,
    filter_width,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    out_pad_h,
    out_pad_w,
):
    run_conv_transpose2d(
        device,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        activations_dtype=ttnn.bfloat16,
        weights_dtype=ttnn.bfloat16,
        batch_size=batch_size,
        output_channels=output_channels,
        input_channels=input_channels,
        input_height=input_height,
        input_width=input_width,
        filter_height=filter_height,
        filter_width=filter_width,
        stride_h=stride_h,
        stride_w=stride_w,
        pad_h=pad_h,
        pad_w=pad_w,
        out_pad_h=out_pad_h,
        out_pad_w=out_pad_w,
        config_tensors_in_dram=True,
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 1024}], indirect=True)
@pytest.mark.parametrize(
    "batch_size, input_height, input_width, input_channels, output_channels, filter_height, filter_width, stride_h, stride_w, pad_h, pad_w, out_pad_h, out_pad_w, groups",
    (
        # Grouped transposed convolution tests (Issue #34497)
        # Test 1: Original issue with C_in=1088, C_out=1088, groups=17
        (1, 7, 7, 1088, 1088, 3, 3, 2, 2, 1, 1, 1, 1, 17),
        # Test 2: Secondary issue with C_in=119, C_out=119, groups=17 (divisible by 7)
        (1, 7, 7, 119, 119, 3, 3, 2, 2, 1, 1, 1, 1, 17),
        # Test 3: From comment - C_in=160, C_out=80, groups=2 (numerical accuracy issue)
        (1, 14, 14, 160, 80, 3, 3, 2, 2, 0, 0, 0, 0, 2),
    ),
)
def test_conv_transpose2d_with_groups(
    device,
    batch_size,
    input_height,
    input_width,
    input_channels,
    output_channels,
    filter_height,
    filter_width,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    out_pad_h,
    out_pad_w,
    groups,
):
    """
    Test grouped transposed convolution.
    Reproduces and validates fix for issue #34497.
    """
    if device.core_grid.y != 8 and is_wormhole_b0():
        pytest.skip("Needs 8x8 Grid for Wormhole_b0")
    run_conv_transpose2d(
        device,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        activations_dtype=ttnn.bfloat16,
        weights_dtype=ttnn.bfloat8_b,
        batch_size=batch_size,
        output_channels=output_channels,
        input_channels=input_channels,
        input_height=input_height,
        input_width=input_width,
        filter_height=filter_height,
        filter_width=filter_width,
        stride_h=stride_h,
        stride_w=stride_w,
        pad_h=pad_h,
        pad_w=pad_w,
        out_pad_h=out_pad_h,
        out_pad_w=out_pad_w,
        groups=groups,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        auto_shard=True,
    )


_CONV_T_ZERO_PARAM_CASES = [
    ({"in_channels": 0}, "in_channels"),
    ({"batch_size": 0}, "batch_size"),
    ({"kernel_size": (3, 0)}, "kernel_size"),
    ({"stride": (0, 2)}, "stride"),
    ({"groups": 0}, "groups"),
]
_CONV_T_ZERO_PARAM_IDS = ["in_channels", "batch_size", "kernel_size", "stride", "groups"]


def _conv_transpose2d_zero_param_kwargs(device, override):
    kwargs = dict(
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=8,
        input_width=8,
        kernel_size=(3, 3),
        stride=(2, 2),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
    )
    kwargs.update(override)
    return kwargs


@pytest.mark.parametrize("override, field", _CONV_T_ZERO_PARAM_CASES, ids=_CONV_T_ZERO_PARAM_IDS)
def test_conv_transpose2d_rejects_zero_params(device, override, field, expect_error):
    tt_input = ttnn.from_torch(torch.randn(1, 1, 64, 32, dtype=torch.bfloat16), dtype=ttnn.bfloat16, device=device)
    tt_weight = ttnn.from_torch(torch.randn(32, 32, 3, 3, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    with expect_error(RuntimeError, f"{field}.*must be greater than 0"):
        ttnn.conv_transpose2d(
            input_tensor=tt_input,
            weight_tensor=tt_weight,
            output_padding=(0, 0),
            **_conv_transpose2d_zero_param_kwargs(device, override),
        )


@pytest.mark.parametrize("override, field", _CONV_T_ZERO_PARAM_CASES, ids=_CONV_T_ZERO_PARAM_IDS)
def test_prepare_conv_transpose2d_weights_rejects_zero_params(device, override, field, expect_error):
    tt_weight = ttnn.from_torch(torch.randn(32, 32, 3, 3, dtype=torch.bfloat16), dtype=ttnn.bfloat16)
    with expect_error(RuntimeError, f"{field}.*must be greater than 0"):
        ttnn.prepare_conv_transpose2d_weights(
            weight_tensor=tt_weight,
            input_memory_config=ttnn.L1_MEMORY_CONFIG,
            input_layout=ttnn.ROW_MAJOR_LAYOUT,
            weights_format="IOHW",
            has_bias=False,
            input_dtype=ttnn.bfloat16,
            **_conv_transpose2d_zero_param_kwargs(device, override),
        )


# Docstring-driven tests: each one runs ttnn.conv_transpose2d on every case a table or Memory Support item of its docstring lists,
# checks the output's dtype and layout, and compares the result with torch.
_DOC_BATCH, _DOC_OUT_CHANNELS, _DOC_HEIGHT, _DOC_WIDTH = 1, 64, 8, 8


def _torch_conv_transpose2d(x, w, b, stride, padding, output_padding):
    """The transposed convolution for [pad_height, pad_width] or [pad_top, pad_bottom, pad_left, pad_right] padding: the
    unpadded result with `output_padding` rows and columns added at the bottom and the right, cropped by the padding."""
    pad_top, pad_bottom, pad_left, pad_right = (
        padding if len(padding) == 4 else (padding[0], padding[0], padding[1], padding[1])
    )
    full = torch.nn.functional.conv_transpose2d(x, w, stride=stride)
    full = torch.nn.functional.pad(full, (0, output_padding[1], 0, output_padding[0]))
    height, width = full.shape[2] - pad_top - pad_bottom, full.shape[3] - pad_left - pad_right
    return full[:, :, pad_top : pad_top + height, pad_left : pad_left + width] + b.reshape(1, -1, 1, 1)


def _docstring_conv_transpose2d(
    device,
    *,
    in_channels=32,
    input_dtype=ttnn.bfloat16,
    input_layout=ttnn.ROW_MAJOR_LAYOUT,
    input_memory_config=ttnn.DRAM_MEMORY_CONFIG,
    host_weights_dtype=ttnn.bfloat16,
    host_weights_layout=ttnn.ROW_MAJOR_LAYOUT,
    weights_dtype=None,
    output_dtype=ttnn.bfloat16,
    output_layout=ttnn.TILE_LAYOUT,
    prepared=None,
    kernel_size=4,
    stride=2,
    padding=(1, 1),
    output_padding=(0, 0),
    mirror_kernel=True,
    shard_layout=None,
    dram_slice_config=None,
    memory_config=None,
):
    """Runs a ttnn.conv_transpose2d with a square kernel and a bias, given on the host or as `prepared` device tensors,
    and returns its output, output height and width, and the weights and bias it prepared. With `mirror_kernel` False,
    it passes host weights that are already flipped."""
    torch.manual_seed(0)
    x = torch.randn(_DOC_BATCH, in_channels, _DOC_HEIGHT, _DOC_WIDTH)
    w = torch.randn(in_channels, _DOC_OUT_CHANNELS, kernel_size, kernel_size)
    b = torch.randn(_DOC_OUT_CHANNELS)
    nhwc = x.permute(0, 2, 3, 1)
    if input_memory_config.is_sharded():
        nhwc = nhwc.reshape(1, 1, -1, in_channels)
    input_tensor = ttnn.from_torch(
        nhwc, dtype=input_dtype, layout=input_layout, device=device, memory_config=input_memory_config
    )
    output, (output_height, output_width), (weights, bias) = ttnn.conv_transpose2d(
        input_tensor=input_tensor,
        weight_tensor=prepared[0]
        if prepared
        else ttnn.from_torch(
            w if mirror_kernel else torch.flip(w, [2, 3]), dtype=host_weights_dtype, layout=host_weights_layout
        ),
        bias_tensor=prepared[1]
        if prepared
        else ttnn.from_torch(b.reshape(1, 1, 1, -1), dtype=host_weights_dtype, layout=host_weights_layout),
        device=device,
        in_channels=in_channels,
        out_channels=_DOC_OUT_CHANNELS,
        batch_size=_DOC_BATCH,
        input_height=_DOC_HEIGHT,
        input_width=_DOC_WIDTH,
        kernel_size=(kernel_size, kernel_size),
        stride=(stride, stride),
        padding=padding,
        output_padding=output_padding,
        dtype=output_dtype,
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=weights_dtype, output_layout=output_layout, shard_layout=shard_layout
        ),
        memory_config=memory_config,
        dram_slice_config=dram_slice_config,
        mirror_kernel=mirror_kernel,
        return_output_dim=True,
        return_weights_and_bias=True,
    )

    assert output.dtype == output_dtype
    assert output.layout == output_layout
    result = ttnn.to_torch(output).float().reshape(_DOC_BATCH, output_height, output_width, _DOC_OUT_CHANNELS)
    expected = _torch_conv_transpose2d(x, w, b, stride, padding, output_padding)
    actual = result.permute(0, 3, 1, 2)
    # Check each output channel on its own, so an error in a few channels can't hide behind the rest, and bound the
    # largest error by a fraction of the largest output.
    pcc, tolerance = (0.995, 0.1) if ttnn.bfloat8_b in (input_dtype, weights_dtype, output_dtype) else (0.999, 0.04)
    for channel in range(expected.shape[1]):
        assert_with_pcc(expected[:, channel], actual[:, channel], pcc)
    assert_allclose(expected, actual, rtol=0, atol=tolerance * expected.abs().max().item())
    return output, (output_height, output_width), (weights, bias)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.conv_transpose2d))
@pytest.mark.parametrize(
    "dtype, layout", docstring_dtype_layout_params(ttnn.conv_transpose2d, "Supported input dtypes and layouts")
)
def test_conv_transpose2d_docstring_supported_inputs(device, dtype, layout, buffer_type):
    """Runs every input dtype and layout, in every interleaved buffer type, that the ttnn.conv_transpose2d docstring lists."""
    check_readable(dtype, layout, buffer_type)
    _docstring_conv_transpose2d(
        device, input_dtype=dtype, input_layout=layout, input_memory_config=interleaved_memory_config(buffer_type)
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("memory_layout, buffer_type", docstring_sharded_params(ttnn.conv_transpose2d, "Sharded"))
def test_conv_transpose2d_docstring_sharded_inputs(device, memory_layout, buffer_type):
    """Runs every input shard layout the ttnn.conv_transpose2d docstring lists."""
    check_readable(memory_layout, buffer_type)
    rows = _DOC_BATCH * _DOC_HEIGHT * _DOC_WIDTH
    memory_config = docstring_sharded_input_config(memory_layout, buffer_type, rows, 64)
    _docstring_conv_transpose2d(device, in_channels=64, input_memory_config=memory_config)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout", docstring_dtype_layout_params(ttnn.conv_transpose2d, "Supported output dtypes and layouts")
)
def test_conv_transpose2d_docstring_supported_outputs(device, dtype, layout):
    """Gives the output every dtype and layout the ttnn.conv_transpose2d docstring lists. The input is in L1, so the convolution
    runs in L1, which a ROW_MAJOR output needs."""
    check_readable(dtype, layout)
    _docstring_conv_transpose2d(
        device, input_memory_config=ttnn.L1_MEMORY_CONFIG, output_dtype=dtype, output_layout=layout
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout",
    docstring_dtype_layout_params(ttnn.conv_transpose2d, "Supported weight dtypes and layouts, on the host"),
)
def test_conv_transpose2d_docstring_host_weights(device, dtype, layout):
    """Passes host weights and a host bias in every dtype and layout the ttnn.conv_transpose2d docstring lists. Without
    conv_config.weights_dtype, they are prepared in their own dtype."""
    check_readable(dtype, layout)
    _, _, (weights, bias) = _docstring_conv_transpose2d(device, host_weights_dtype=dtype, host_weights_layout=layout)
    assert weights.dtype == dtype
    assert bias.dtype == dtype


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout",
    docstring_dtype_layout_params(ttnn.conv_transpose2d, "Supported prepared weight dtypes and layouts"),
)
def test_conv_transpose2d_docstring_prepared_weights(device, dtype, layout):
    """Prepares the weights and bias in every conv_config.weights_dtype the ttnn.conv_transpose2d docstring lists."""
    check_readable(dtype, layout)
    _, _, (weights, bias) = _docstring_conv_transpose2d(device, weights_dtype=dtype)
    assert (weights.dtype, weights.layout) == (dtype, layout)
    assert (bias.dtype, bias.layout) == (dtype, layout)
    # The prepared weights and bias work as inputs to a later call with the same arguments.
    _docstring_conv_transpose2d(device, weights_dtype=dtype, prepared=(weights, bias))


# Where the output goes on each path, as the ttnn.conv_transpose2d docstring describes it. Each case names the docstring
# sentence it checks, so it fails once that sentence changes.
_RUNS_IN_L1 = (
    "With `dram_slice_config` ``ttnn.Conv2dL1FullSliceConfig`` or a DRAM slice config with `num_slices` 1, or with no "
    "`dram_slice_config` and an input in L1, the convolution runs in L1"
)
_ZERO_SLICES = "A DRAM slice config with `num_slices` 0 chooses the count, and runs in L1 when one slice is enough"
_MATMUL = "runs as a matmul instead, whatever the slice config, unless `conv_config.shard_layout` is WIDTH_SHARDED"
_OUTPUT = "L1 sharded when the convolution runs in L1, and DRAM interleaved when it slices through DRAM"
_MATMUL_OUTPUT = (
    "As a matmul, L1 sharded when the input is sharded or `conv_config.shard_layout` is set, and DRAM interleaved "
    "otherwise"
)
_MEMORY_CONFIG = "`memory_config` sets it when the convolution runs in L1 or as a matmul"
_HS, _WS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.TensorMemoryLayout.WIDTH_SHARDED
_ONE_SLICE = ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=1)
_ZERO_SLICE_COUNT = ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=0)
# A 1x1 transposed convolution with stride 1, no padding and dilation 1 runs as a matmul.
_MATMUL_KERNEL = dict(kernel_size=1, stride=1, padding=(0, 0))
_DOC_PLACEMENT_CASES = {
    # case: (docstring sentence, input placement, other arguments, expected output placement)
    "l1_input": (_OUTPUT, "L1", {}, "L1 sharded"),
    "dram_input": (_OUTPUT, "DRAM", {}, "DRAM interleaved"),
    "dram_input_l1_full": (_RUNS_IN_L1, "DRAM", dict(dram_slice_config=ttnn.Conv2dL1FullSliceConfig), "L1 sharded"),
    "dram_input_one_slice": (_RUNS_IN_L1, "DRAM", dict(dram_slice_config=_ONE_SLICE), "L1 sharded"),
    # One slice is enough for this convolution. Choosing the count needs conv_config.weights_dtype.
    "dram_input_zero_slices": (
        _ZERO_SLICES,
        "DRAM",
        dict(dram_slice_config=_ZERO_SLICE_COUNT, weights_dtype=ttnn.bfloat16),
        "L1 sharded",
    ),
    "matmul_dram_input": (_MATMUL_OUTPUT, "DRAM", _MATMUL_KERNEL, "DRAM interleaved"),
    "matmul_l1_input": (_MATMUL_OUTPUT, "L1", _MATMUL_KERNEL, "DRAM interleaved"),
    "matmul_sharded_input": (_MATMUL_OUTPUT, "HEIGHT_SHARDED", _MATMUL_KERNEL, "L1 sharded"),
    "matmul_shard_layout": (_MATMUL_OUTPUT, "DRAM", dict(**_MATMUL_KERNEL, shard_layout=_HS), "L1 sharded"),
    # A matmul, so the L1 slice config doesn't give an L1 sharded output.
    "matmul_l1_full": (
        _MATMUL,
        "DRAM",
        dict(**_MATMUL_KERNEL, dram_slice_config=ttnn.Conv2dL1FullSliceConfig),
        "DRAM interleaved",
    ),
    # Not a matmul, so the DRAM input slices through DRAM instead of giving an L1 sharded output.
    "width_sharded_not_matmul": (_MATMUL, "DRAM", dict(**_MATMUL_KERNEL, shard_layout=_WS), "DRAM interleaved"),
    "l1_memory_config": (_MEMORY_CONFIG, "L1", dict(memory_config=ttnn.DRAM_MEMORY_CONFIG), "DRAM interleaved"),
    "matmul_memory_config": (
        _MEMORY_CONFIG,
        "DRAM",
        dict(**_MATMUL_KERNEL, memory_config=ttnn.L1_MEMORY_CONFIG),
        "L1 interleaved",
    ),
}


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "sentence, input_placement, arguments, expected",
    list(_DOC_PLACEMENT_CASES.values()),
    ids=list(_DOC_PLACEMENT_CASES),
)
def test_conv_transpose2d_docstring_output_placement(device, sentence, input_placement, arguments, expected):
    """Runs each path the ttnn.conv_transpose2d docstring describes and checks where the output goes."""
    check_docstring_says(ttnn.conv_transpose2d, sentence)
    if input_placement == "HEIGHT_SHARDED":
        rows = _DOC_BATCH * _DOC_HEIGHT * _DOC_WIDTH
        input_memory_config = docstring_sharded_input_config(_HS, ttnn.BufferType.L1, rows, 32)
    else:
        input_memory_config = interleaved_memory_config(getattr(ttnn.BufferType, input_placement))
    output, _, _ = _docstring_conv_transpose2d(device, input_memory_config=input_memory_config, **arguments)
    assert placement(output) == expected


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.conv_transpose2d))
@pytest.mark.parametrize(
    "padding, output_padding",
    [((1, 1), (1, 1)), ((1, 2, 0, 1), (1, 1)), ((2, 0, 1, 1), (1, 0))],
    ids=["two_values", "four_values", "four_values_output_padding_height"],
)
def test_conv_transpose2d_docstring_padding(device, buffer_type, padding, output_padding):
    """Runs both padding forms the ttnn.conv_transpose2d docstring lists, with output_padding, and checks the output
    height and width against the docstring's formulas."""
    check_readable(buffer_type)
    check_docstring_says(
        ttnn.conv_transpose2d,
        "output_height = (input_height - 1) * stride[0] - (pad_top + pad_bottom) + dilation[0] * (kernel_size[0] - 1) "
        "+ output_padding[0] + 1",
    )
    check_docstring_says(
        ttnn.conv_transpose2d,
        "output_width = (input_width - 1) * stride[1] - (pad_left + pad_right) + dilation[1] * (kernel_size[1] - 1) "
        "+ output_padding[1] + 1",
    )
    _, output_size, _ = _docstring_conv_transpose2d(
        device,
        input_memory_config=interleaved_memory_config(buffer_type),
        padding=padding,
        output_padding=output_padding,
    )
    pad_top, pad_bottom, pad_left, pad_right = (
        padding if len(padding) == 4 else (padding[0], padding[0], padding[1], padding[1])
    )
    # The formulas with the helper's kernel_size 4, stride 2 and dilation 1.
    assert output_size == (
        (_DOC_HEIGHT - 1) * 2 - (pad_top + pad_bottom) + 1 * (4 - 1) + output_padding[0] + 1,
        (_DOC_WIDTH - 1) * 2 - (pad_left + pad_right) + 1 * (4 - 1) + output_padding[1] + 1,
    )


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.conv_transpose2d))
def test_conv_transpose2d_docstring_mirror_kernel(device, buffer_type):
    """Passes host weights already flipped along their height and width, with mirror_kernel False."""
    check_readable(buffer_type)
    check_docstring_says(ttnn.conv_transpose2d, "Pass `False` for host weights that are already flipped")
    _docstring_conv_transpose2d(device, input_memory_config=interleaved_memory_config(buffer_type), mirror_kernel=False)

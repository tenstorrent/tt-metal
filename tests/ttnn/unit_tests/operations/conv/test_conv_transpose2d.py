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
from tests.ttnn.utils_for_testing import check_with_pcc_without_tensor_printout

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
        output_padding=(out_pad_h, out_pad_w),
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
        output_padding=(out_pad_h, out_pad_w),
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
@pytest.mark.parametrize(
    "input_channels, output_channels, input_height, input_width",
    [(32, 288, 3, 3), (32, 352, 3, 3), (64, 288, 16, 16)],
)
def test_conv_t2d_prepared_bias_output_padding(
    device, expect_error, input_channels, output_channels, input_height, input_width
):
    """
    Bias pre-prepared with output_padding != 0 must be laid out for the same auto-shard decision as
    conv_transpose2d itself; for the 3x3 inputs output_padding changes the padded bias width.
    """
    if device.core_grid.y != 8 and is_wormhole_b0():
        pytest.skip("Needs 8x8 Grid for Wormhole_b0")

    batch_size = 1
    kernel_size = (3, 3)
    stride = (2, 2)
    padding = (1, 1)
    output_padding = (1, 1)
    dilation = (1, 1)
    dtype = ttnn.bfloat16

    torch.manual_seed(0)
    torch_input_tensor_nchw = torch.randn(
        [batch_size, input_channels, input_height, input_width], dtype=torch.bfloat16
    ).float()
    torch_weight_tensor = torch.randn([input_channels, output_channels, *kernel_size], dtype=torch.bfloat16).float()
    torch_bias_tensor = torch.randn([1, 1, 1, output_channels], dtype=torch.bfloat16).float()
    torch_out_golden_tensor = torch.nn.functional.conv_transpose2d(
        torch_input_tensor_nchw,
        torch_weight_tensor,
        bias=torch_bias_tensor.reshape(-1),
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=dilation,
    )

    tt_input_tensor = ttnn.from_torch(
        torch.permute(torch_input_tensor_nchw, (0, 2, 3, 1)),
        dtype,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    conv_config = ttnn.Conv2dConfig(weights_dtype=dtype, shard_layout=None, output_layout=ttnn.TILE_LAYOUT)
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    common_args = dict(
        input_memory_config=ttnn.L1_MEMORY_CONFIG,
        input_layout=ttnn.ROW_MAJOR_LAYOUT,
        in_channels=input_channels,
        out_channels=output_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=dilation,
        groups=1,
        device=device,
        conv_config=conv_config,
        compute_config=compute_config,
        input_dtype=dtype,
    )
    tt_weight_tensor = ttnn.prepare_conv_transpose2d_weights(
        weight_tensor=ttnn.from_torch(torch_weight_tensor, dtype),
        weights_format="IOHW",
        has_bias=True,
        **common_args,
    )
    tt_bias_tensor = ttnn.prepare_conv_transpose2d_bias(
        bias_tensor=ttnn.from_torch(torch_bias_tensor, dtype),
        **common_args,
    )

    conv_args = dict(
        input_tensor=tt_input_tensor,
        in_channels=input_channels,
        out_channels=output_channels,
        device=device,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=dilation,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        conv_config=conv_config,
        compute_config=compute_config,
        groups=1,
        return_output_dim=True,
        return_weights_and_bias=True,
        dtype=dtype,
    )

    # Let the op prepare its own bias from host so it can be compared against the pre-prepared one.
    [_, _, [_, bias_from_conv]] = ttnn.conv_transpose2d(
        weight_tensor=ttnn.from_torch(torch_weight_tensor, dtype),
        bias_tensor=ttnn.from_torch(torch_bias_tensor, dtype),
        **conv_args,
    )
    assert torch.equal(
        ttnn.to_torch(bias_from_conv.cpu()), ttnn.to_torch(tt_bias_tensor.cpu())
    ), "Bias from prepare_conv_transpose2d_bias doesn't match the bias prepared by conv_transpose2d"

    [tt_output_tensor_on_device, [out_height, out_width], _] = ttnn.conv_transpose2d(
        weight_tensor=tt_weight_tensor,
        bias_tensor=tt_bias_tensor,
        **conv_args,
    )

    out = ttnn.to_torch(tt_output_tensor_on_device.cpu())
    out = out.reshape(batch_size, out_height, out_width, out.shape[-1])[:, :, :, :output_channels]
    out = torch.permute(out, (0, 3, 1, 2))

    passing, pcc_msg = check_with_pcc_without_tensor_printout(out, torch_out_golden_tensor, pcc=0.99)
    logger.info(f"PCC = {pcc_msg}")
    assert passing, pcc_msg

    # A bias prepared without the output_padding the weights were prepared with can be narrower than the weights for
    # the 3x3 inputs, depending on how the grid pads the output channels; only a narrower one must be rejected.
    if input_height == 3:
        stale_bias = ttnn.prepare_conv_transpose2d_bias(
            bias_tensor=ttnn.from_torch(torch_bias_tensor, dtype), **{**common_args, "output_padding": (0, 0)}
        )
        if stale_bias.padded_shape[-1] < tt_weight_tensor.padded_shape[-1]:
            with expect_error(RuntimeError, "Prepare the bias with the same arguments as the weights"):
                ttnn.conv_transpose2d(weight_tensor=tt_weight_tensor, bias_tensor=stale_bias, **conv_args)
        else:
            ttnn.conv_transpose2d(weight_tensor=tt_weight_tensor, bias_tensor=stale_bias, **conv_args)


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


_DIRTY_MARKER = 776.0


def _dirty_dram(device, num_elements):
    # Leave a recognisable value in freed DRAM so rows the op never writes cannot pass by reading back as zero.
    rows = max(1, num_elements // 32)
    for layout in (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT):
        dirty = ttnn.from_torch(
            torch.full((1, 1, rows, 32), _DIRTY_MARKER, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=layout,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(dirty)


# Stride larger than the kernel leaves output rows (or columns) with no input; slices covering only such lines must
# still be computed, and every later slice must still be written.
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("output_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm", "tile"])
@pytest.mark.parametrize(
    "height, width, kernel, stride, slice_type, num_slices",
    [
        (3, 8, (2, 2), (4, 1), ttnn.Conv2dDRAMSliceHeight, 10),
        (3, 8, (2, 2), (4, 1), ttnn.Conv2dDRAMSliceHeight, 5),
        (8, 3, (2, 2), (1, 4), ttnn.Conv2dDRAMSliceWidth, 10),
        (6, 8, (3, 3), (5, 1), ttnn.Conv2dDRAMSliceHeight, 26),
        # controls: no slice is empty
        (3, 8, (2, 2), (4, 1), ttnn.Conv2dDRAMSliceHeight, 2),
        (3, 8, (2, 2), (2, 1), ttnn.Conv2dDRAMSliceHeight, 6),
    ],
    ids=["s4k2_h10", "s4k2_h5", "s4k2_w10", "s5k3_h26", "ctrl_s4k2_h2", "ctrl_s2k2_h6"],
)
def test_conv_transpose2d_dram_slice_rows_without_input(
    device, height, width, kernel, stride, slice_type, num_slices, output_layout
):
    if slice_type == ttnn.Conv2dDRAMSliceWidth and output_layout == ttnn.TILE_LAYOUT:
        pytest.skip("width slicing a TILE output allows only one slice")
    cin = cout = 32
    torch.manual_seed(0)
    torch_input = torch.randn(1, cin, height, width).bfloat16().float()
    torch_weight = torch.randn(cin, cout, *kernel).bfloat16().float()
    torch_bias = torch.randn(1, 1, 1, cout).bfloat16().float()
    torch_out = torch.nn.functional.conv_transpose2d(torch_input, torch_weight, torch_bias.reshape(-1), stride=stride)
    out_h, out_w = torch_out.shape[2], torch_out.shape[3]

    _dirty_dram(device, 4 * out_h * out_w * cout * 2)
    tt_input = ttnn.from_torch(
        torch_input.permute(0, 2, 3, 1).contiguous(),
        ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_out, (got_h, got_w) = ttnn.conv_transpose2d(
        input_tensor=tt_input,
        weight_tensor=ttnn.from_torch(torch_weight, ttnn.bfloat16),
        bias_tensor=ttnn.from_torch(torch_bias, ttnn.bfloat16),
        in_channels=cin,
        out_channels=cout,
        device=device,
        kernel_size=kernel,
        stride=stride,
        padding=(0, 0),
        output_padding=(0, 0),
        dilation=(1, 1),
        batch_size=1,
        input_height=height,
        input_width=width,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16, output_layout=output_layout),
        compute_config=ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4),
        dram_slice_config=ttnn.Conv2dSliceConfig(slice_type=slice_type, num_slices=num_slices),
        groups=1,
        mirror_kernel=True,
        return_output_dim=True,
        dtype=ttnn.bfloat16,
    )
    assert (got_h, got_w) == (out_h, out_w)
    result = ttnn.to_torch(tt_out.cpu()).float().reshape(1, got_h, got_w, -1)[..., :cout].permute(0, 3, 1, 2)
    assert not (result == _DIRTY_MARKER).any(), "output holds values the op never wrote"
    torch.testing.assert_close(result, torch_out, atol=0.1 + 0.05 * torch_out.abs().max().item(), rtol=0.05)

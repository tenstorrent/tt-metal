# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from loguru import logger


@pytest.mark.parametrize("device_params", [dict(l1_small_size=16384)], indirect=True)
def test_conv2d(device):
    # An [N, H, W, C] input and [out_channels, in_channels, kernel_height, kernel_width] weights
    batch_size, in_channels, out_channels, input_height, input_width = 1, 32, 64, 16, 16
    input_tensor = ttnn.from_torch(torch.randn(batch_size, input_height, input_width, in_channels), dtype=ttnn.bfloat16)
    weight_tensor = ttnn.from_torch(torch.randn(out_channels, in_channels, 3, 3), dtype=ttnn.bfloat16)
    bias_tensor = ttnn.from_torch(torch.randn(1, 1, 1, out_channels), dtype=ttnn.bfloat16)

    output, (output_height, output_width) = ttnn.conv2d(
        input_tensor=input_tensor,
        weight_tensor=weight_tensor,
        bias_tensor=bias_tensor,
        device=device,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        return_output_dim=True,
    )
    logger.debug(f"Output shape: {output.shape}, output height and width: {output_height}, {output_width}")


@pytest.mark.parametrize("device_params", [dict(l1_small_size=16384)], indirect=True)
def test_conv_transpose2d(device):
    # An [N, H, W, C] input and [in_channels, out_channels, kernel_height, kernel_width] weights,
    # as in torch.nn.ConvTranspose2d
    batch_size, in_channels, out_channels, input_height, input_width = 1, 32, 32, 8, 8
    input_tensor = ttnn.from_torch(torch.randn(batch_size, input_height, input_width, in_channels), dtype=ttnn.bfloat16)
    weight_tensor = ttnn.from_torch(torch.randn(in_channels, out_channels, 4, 4), dtype=ttnn.bfloat16)
    bias_tensor = ttnn.from_torch(torch.randn(1, 1, 1, out_channels), dtype=ttnn.bfloat16)

    output, (output_height, output_width) = ttnn.conv_transpose2d(
        input_tensor=input_tensor,
        weight_tensor=weight_tensor,
        bias_tensor=bias_tensor,
        device=device,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=(4, 4),
        stride=(2, 2),
        padding=(1, 1),
        return_output_dim=True,
    )
    logger.debug(f"Output shape: {output.shape}, output height and width: {output_height}, {output_width}")


@pytest.mark.parametrize("device_params", [dict(l1_small_size=16384)], indirect=True)
def test_prepare_conv_weights(device):
    # Prepare the weights once for this input and these arguments, then pass them to each ttnn.conv2d call with them
    input_tensor = ttnn.from_torch(
        torch.randn(1, 16, 16, 32), dtype=ttnn.bfloat16, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    conv_args = dict(
        in_channels=32,
        out_channels=64,
        batch_size=1,
        input_height=16,
        input_width=16,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16),
    )
    weight_tensor = ttnn.prepare_conv_weights(
        weight_tensor=ttnn.from_torch(torch.randn(64, 32, 3, 3), dtype=ttnn.bfloat16),
        weights_format="OIHW",
        has_bias=False,
        input_memory_config=input_tensor.memory_config(),
        input_layout=input_tensor.layout,
        input_dtype=input_tensor.dtype,
        **conv_args,
    )

    output = ttnn.conv2d(input_tensor=input_tensor, weight_tensor=weight_tensor, **conv_args)
    logger.debug(f"Output shape: {output.shape}")


@pytest.mark.parametrize("device_params", [dict(l1_small_size=16384)], indirect=True)
def test_prepare_conv_bias(device):
    # Prepare the weights and the bias once for this input and these arguments, then pass them to each ttnn.conv2d call
    # with them. conv_config.weights_dtype sets the data type of both.
    input_tensor = ttnn.from_torch(
        torch.randn(1, 16, 16, 32), dtype=ttnn.bfloat16, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    conv_args = dict(
        in_channels=32,
        out_channels=64,
        batch_size=1,
        input_height=16,
        input_width=16,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16),
    )
    input_args = dict(
        input_memory_config=input_tensor.memory_config(),
        input_layout=input_tensor.layout,
        input_dtype=input_tensor.dtype,
    )
    weight_tensor = ttnn.prepare_conv_weights(
        weight_tensor=ttnn.from_torch(torch.randn(64, 32, 3, 3), dtype=ttnn.bfloat16),
        weights_format="OIHW",
        has_bias=True,
        **input_args,
        **conv_args,
    )
    bias_tensor = ttnn.prepare_conv_bias(
        bias_tensor=ttnn.from_torch(torch.randn(1, 1, 1, 64), dtype=ttnn.bfloat16), **input_args, **conv_args
    )

    output = ttnn.conv2d(input_tensor=input_tensor, weight_tensor=weight_tensor, bias_tensor=bias_tensor, **conv_args)
    logger.debug(f"Output shape: {output.shape}")


@pytest.mark.parametrize("device_params", [dict(l1_small_size=16384)], indirect=True)
def test_prepare_conv_transpose2d_weights(device):
    # Prepare the weights once for this input and these arguments, then pass them to each ttnn.conv_transpose2d call
    # with them. The weights are in [in_channels, out_channels, kernel_height, kernel_width] format.
    input_tensor = ttnn.from_torch(
        torch.randn(1, 8, 8, 32), dtype=ttnn.bfloat16, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    conv_args = dict(
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=8,
        input_width=8,
        kernel_size=(4, 4),
        stride=(2, 2),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16),
    )
    weight_tensor = ttnn.prepare_conv_transpose2d_weights(
        weight_tensor=ttnn.from_torch(torch.randn(32, 32, 4, 4), dtype=ttnn.bfloat16),
        weights_format="IOHW",
        has_bias=False,
        input_memory_config=input_tensor.memory_config(),
        input_layout=input_tensor.layout,
        input_dtype=input_tensor.dtype,
        **conv_args,
    )

    output = ttnn.conv_transpose2d(input_tensor=input_tensor, weight_tensor=weight_tensor, **conv_args)
    logger.debug(f"Output shape: {output.shape}")


@pytest.mark.parametrize("device_params", [dict(l1_small_size=16384)], indirect=True)
def test_prepare_conv_transpose2d_bias(device):
    # Prepare the weights and the bias once for this input and these arguments, then pass them to each
    # ttnn.conv_transpose2d call with them. conv_config.weights_dtype sets the data type of both.
    input_tensor = ttnn.from_torch(
        torch.randn(1, 8, 8, 32), dtype=ttnn.bfloat16, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    conv_args = dict(
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=8,
        input_width=8,
        kernel_size=(4, 4),
        stride=(2, 2),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16),
    )
    input_args = dict(
        input_memory_config=input_tensor.memory_config(),
        input_layout=input_tensor.layout,
        input_dtype=input_tensor.dtype,
    )
    weight_tensor = ttnn.prepare_conv_transpose2d_weights(
        weight_tensor=ttnn.from_torch(torch.randn(32, 32, 4, 4), dtype=ttnn.bfloat16),
        weights_format="IOHW",
        has_bias=True,
        **input_args,
        **conv_args,
    )
    bias_tensor = ttnn.prepare_conv_transpose2d_bias(
        bias_tensor=ttnn.from_torch(torch.randn(1, 1, 1, 32), dtype=ttnn.bfloat16), **input_args, **conv_args
    )

    output = ttnn.conv_transpose2d(
        input_tensor=input_tensor, weight_tensor=weight_tensor, bias_tensor=bias_tensor, **conv_args
    )
    logger.debug(f"Output shape: {output.shape}")

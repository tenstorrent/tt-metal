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


def test_conv3d(device):
    # An [N, D, H, W, C] input on the device, with C a multiple of 32, and weights in the torch.nn.Conv3d format
    # [out_channels, in_channels, kernel_depth, kernel_height, kernel_width] on the host, which the op prepares
    batch_size, in_channels, out_channels, depth, height, width = 1, 32, 32, 4, 8, 8
    input_tensor = ttnn.from_torch(
        torch.randn(batch_size, depth, height, width, in_channels), dtype=ttnn.bfloat16, device=device
    )
    weight_tensor = ttnn.from_torch(torch.randn(out_channels, in_channels, 3, 3, 3), dtype=ttnn.bfloat16)
    bias_tensor = ttnn.from_torch(
        torch.randn(1, out_channels), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    output = ttnn.experimental.conv3d(
        input_tensor=input_tensor,
        weight_tensor=weight_tensor,
        bias_tensor=bias_tensor,
        device=device,
        dtype=ttnn.bfloat16,
        output_channels=out_channels,
        kernel_size=(3, 3, 3),
        padding=(1, 1, 1),
    )
    logger.debug(f"Output shape: {output.shape}")

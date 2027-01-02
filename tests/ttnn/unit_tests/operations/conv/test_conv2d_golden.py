# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


def _reference_conv2d(input_nchw, weight, padding, padding_mode):
    padded = torch.nn.functional.pad(input_nchw, (padding, padding, padding, padding), mode=padding_mode)
    output = torch.nn.functional.conv2d(padded, weight, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
    batch, channels, height, width = output.shape
    return output.permute(0, 2, 3, 1).reshape(1, 1, batch * height * width, channels)


@pytest.mark.parametrize(
    "padding_mode, torch_mode",
    [
        (ttnn.PaddingMode.Zeros, "constant"),
        (ttnn.PaddingMode.Replicate, "replicate"),
    ],
)
def test_conv2d_golden_padding_mode(padding_mode, torch_mode):
    torch.manual_seed(0)
    batch_size, channels, height, width, out_channels, kernel_size = 1, 1, 4, 4, 2, 3
    input_nchw = torch.arange(batch_size * channels * height * width, dtype=torch.float32).reshape(
        batch_size, channels, height, width
    )
    input_nchw[:, :, 0, :] = 10.0
    input_nchw[:, :, -1, :] = -10.0
    input_nchw[:, :, :, 0] = 8.0
    input_nchw[:, :, :, -1] = -8.0
    weight = (
        torch.arange(out_channels * channels * kernel_size * kernel_size, dtype=torch.float32).reshape(
            out_channels, channels, kernel_size, kernel_size
        )
        + 1.0
    ) / 10.0
    input_nhwc = input_nchw.permute(0, 2, 3, 1).reshape(1, 1, batch_size * height * width, channels)

    conv_config = ttnn.Conv2dConfig(padding_mode=padding_mode)
    golden = ttnn.get_golden_function(ttnn.conv2d)
    actual = golden(
        input_nhwc,
        weight,
        channels,
        out_channels,
        batch_size,
        height,
        width,
        (kernel_size, kernel_size),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        bias_tensor=None,
        conv_config=conv_config,
    )
    expected = _reference_conv2d(input_nchw, weight, 1, torch_mode)
    torch.testing.assert_close(actual, expected)

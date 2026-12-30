# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_allclose, assert_equal, assert_with_pcc
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
)


# Docstring-driven tests: prepare the bias for every case a table of the ttnn.prepare_conv_transpose2d_bias docstring lists, run
# ttnn.conv_transpose2d with it and weights prepared in the same dtype, and compare the result with torch.
def _docstring_prepare_conv_transpose2d_bias(device, *, host_dtype, host_layout, weights_dtype):
    """Prepares 4x4, stride-2 weights and a bias for an input in L1, then runs ttnn.conv_transpose2d with the same
    arguments."""
    torch.manual_seed(0)
    x = torch.randn(1, 32, 8, 8)
    w = torch.randn(32, 64, 4, 4)
    b = torch.randn(64)
    input_tensor = ttnn.from_torch(
        x.permute(0, 2, 3, 1), dtype=ttnn.bfloat16, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    conv_args = dict(
        in_channels=32,
        out_channels=64,
        batch_size=1,
        input_height=8,
        input_width=8,
        kernel_size=(4, 4),
        stride=(2, 2),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        device=device,
        conv_config=ttnn.Conv2dConfig(weights_dtype=weights_dtype),
    )
    input_args = dict(
        input_memory_config=input_tensor.memory_config(),
        input_layout=input_tensor.layout,
        input_dtype=input_tensor.dtype,
    )
    weights = ttnn.prepare_conv_transpose2d_weights(
        weight_tensor=ttnn.from_torch(w, dtype=ttnn.float32),
        weights_format="IOHW",
        has_bias=True,
        **input_args,
        **conv_args,
    )
    host_bias = ttnn.from_torch(b.reshape(1, 1, 1, -1), dtype=host_dtype, layout=host_layout)
    bias = ttnn.prepare_conv_transpose2d_bias(bias_tensor=host_bias, **input_args, **conv_args)
    assert ttnn.is_tensor_storage_on_device(bias)
    assert (bias.dtype, bias.layout) == (weights_dtype, ttnn.TILE_LAYOUT)
    # The prepared bias holds the host bias in conv_config.weights_dtype: compare each value with the same conversion
    # on the host, since the convolution checks below can miss an offset that is constant within a channel.
    expected_bias = ttnn.from_torch(ttnn.to_torch(host_bias), dtype=weights_dtype, layout=ttnn.TILE_LAYOUT)
    assert_equal(ttnn.to_torch(expected_bias), ttnn.to_torch(bias))

    output, (output_height, output_width) = ttnn.conv_transpose2d(
        input_tensor=input_tensor, weight_tensor=weights, bias_tensor=bias, return_output_dim=True, **conv_args
    )
    expected = torch.nn.functional.conv_transpose2d(x, w, b, stride=2, padding=1)
    actual = ttnn.to_torch(output).float().reshape(1, output_height, output_width, 64).permute(0, 3, 1, 2)
    # Check each output channel on its own, so an error in a few channels can't hide behind the rest, and bound the
    # largest error by a fraction of the largest output.
    pcc, tolerance = (0.995, 0.1) if weights_dtype == ttnn.bfloat8_b else (0.999, 0.04)
    for channel in range(expected.shape[1]):
        assert_with_pcc(expected[:, channel], actual[:, channel], pcc)
    assert_allclose(expected, actual, rtol=0, atol=tolerance * expected.abs().max().item())


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout",
    docstring_dtype_layout_params(ttnn.prepare_conv_transpose2d_bias, "Supported bias dtypes and layouts, on the host"),
)
def test_prepare_conv_transpose2d_bias_docstring_host_bias(device, dtype, layout):
    """Prepares a host bias in every dtype and layout the docstring lists, in conv_config.weights_dtype BFLOAT16."""
    check_readable(dtype, layout)
    _docstring_prepare_conv_transpose2d_bias(device, host_dtype=dtype, host_layout=layout, weights_dtype=ttnn.bfloat16)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout",
    docstring_dtype_layout_params(ttnn.prepare_conv_transpose2d_bias, "Supported prepared bias dtypes and layouts"),
)
def test_prepare_conv_transpose2d_bias_docstring_prepared_bias(device, dtype, layout):
    """Prepares the bias, and the weights with it, in every conv_config.weights_dtype the docstring lists."""
    check_readable(dtype, layout)
    assert layout == ttnn.TILE_LAYOUT
    _docstring_prepare_conv_transpose2d_bias(
        device, host_dtype=ttnn.bfloat16, host_layout=ttnn.ROW_MAJOR_LAYOUT, weights_dtype=dtype
    )

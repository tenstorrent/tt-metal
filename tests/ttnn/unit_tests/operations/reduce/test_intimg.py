# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn
import pytest
from tests.ttnn.utils_for_testing import assert_numeric_metrics

TEST_PADDING_VALUE = -42


def ttnn_integral_image_cumsum_channel_last(features_nhwc):
    assert len(features_nhwc.shape) == 4, "Input tensor must be 4D"
    assert features_nhwc.shape[0] == 1, "Batch size must be 1"
    tmp = ttnn.cumsum(features_nhwc, dim=1, dtype=features_nhwc.dtype)
    ttnn.deallocate(features_nhwc)
    tmp = ttnn.move(tmp)
    return ttnn.cumsum(tmp, dim=2, dtype=features_nhwc.dtype)


def ttnn_integral_image_channel_last(features_nhwc):
    assert len(features_nhwc.shape) == 4, "Input tensor must be 4D"
    assert features_nhwc.shape[0] == 1, "Batch size must be 1"
    return ttnn.experimental.intimg(features_nhwc)


@pytest.mark.parametrize(
    "input_shape_nhwc",
    [
        # fmt: off
        ([1, 12, 40, 256]),
        ([1, 24, 80, 256]),
        # Depth 60 is not a multiple of block depth 48.
        ([1, 60, 64, 256]),
    ],
    ids=["OFT32", "OFT16", "partial_depth"],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bfloat16", "float32"])
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG], ids=["DRAM"])
def test_cumsum_channel_last(device, input_shape_nhwc, dtype, memory_config):
    torch.manual_seed(0)

    if dtype != ttnn.bfloat16 and dtype != ttnn.float32:
        pytest.skip("Unsupported dtype")

    torch_input_tensor = torch.relu(torch.rand(input_shape_nhwc, dtype=torch.bfloat16))
    # golden
    torch_output_tensor = torch.cumsum(torch.cumsum(torch_input_tensor, dim=1), dim=2)

    # reference
    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype, memory_config=memory_config
    )
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor = ttnn_integral_image_cumsum_channel_last(input_tensor)
    ttnn_output_tensor = ttnn.to_torch(output_tensor)
    if dtype == ttnn.bfloat16:
        pcc_threshold = 0.998
        rtol = 0.156
        atol = 1175.040
        frobenius_threshold = 0.050
    else:
        pcc_threshold = 0.999
        rtol = 0.015
        atol = 65.280
        frobenius_threshold = 0.004
    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        ttnn_output_tensor,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )

    # experimental intimg
    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype, memory_config=memory_config
    )
    input_tensor = ttnn.fill_implicit_tile_padding(input_tensor, TEST_PADDING_VALUE)
    output_tensor_2 = ttnn_integral_image_channel_last(input_tensor)
    ttnn_output_tensor_2 = ttnn.to_torch(output_tensor_2)
    if dtype == ttnn.bfloat16:
        pcc_threshold = 0.999
        rtol = 0.039
        atol = 130.560
        frobenius_threshold = 0.011
    else:
        pcc_threshold = 0.999
        rtol = 0.012
        atol = 32.640
        # Deeper sum than the other shapes.
        frobenius_threshold = 0.004 if input_shape_nhwc[1] > 48 else 0.003
    # test for equivalance
    assert_numeric_metrics(
        torch_output_tensor,
        ttnn_output_tensor_2,
        pcc_threshold=pcc_threshold,
        rtol=rtol,
        atol=atol,
        frobenius_threshold=frobenius_threshold,
    )


@pytest.mark.parametrize(
    "input_shape_nhwc",
    [
        ([1, 12, 40, 512]),
        ([1, 12, 40, 128]),
    ],
    ids=["C512", "C128"],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bfloat16", "float32"])
def test_intimg_rejects_unsupported_channel_count(device, input_shape_nhwc, dtype, expect_error):
    torch.manual_seed(0)
    torch_input_tensor = torch.relu(torch.rand(input_shape_nhwc, dtype=torch.bfloat16))
    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    with expect_error(RuntimeError, "channel dimension must be 256"):
        ttnn.experimental.intimg(input_tensor)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bfloat16", "float32"])
def test_intimg_rejects_non_32x32_tiles(device, dtype, expect_error):
    torch.manual_seed(0)
    torch_input_tensor = torch.relu(torch.rand([1, 12, 40, 256], dtype=torch.bfloat16))
    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile((16, 32)),
        device=device,
        dtype=dtype,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "intimg supports only 32x32 tiles"):
        ttnn.experimental.intimg(input_tensor)

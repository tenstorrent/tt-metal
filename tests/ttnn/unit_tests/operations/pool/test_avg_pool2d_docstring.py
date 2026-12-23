# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_sharded_params,
    interleaved_memory_config,
)
from tests.ttnn.utils_for_testing import assert_allclose, assert_with_pcc


# Docstring-driven tests: run ttnn.avg_pool2d on every input and output case the tables and the Memory Support list of
# its docstring name, and compare with torch on the values the input tensor holds.
def _docstring_avg_pool2d(
    device,
    *,
    input_dtype=ttnn.bfloat16,
    input_layout=ttnn.ROW_MAJOR_LAYOUT,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
    shard_layout=None,
    dtype=ttnn.bfloat16,
    output_layout=ttnn.ROW_MAJOR_LAYOUT,
):
    """Pools a [1, 1, N * H * W, C] input with a 3x3 kernel, stride 2 and padding 1, and checks every output value."""
    torch.manual_seed(0)
    n, h, w, c = 2, 16, 16, 64
    input_tensor = ttnn.from_torch(
        torch.randn(1, 1, n * h * w, c),
        dtype=input_dtype,
        layout=input_layout,
        device=device,
        memory_config=memory_config,
    )
    if shard_layout is not None:
        strategy = {
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ttnn.ShardStrategy.HEIGHT,
            ttnn.TensorMemoryLayout.WIDTH_SHARDED: ttnn.ShardStrategy.WIDTH,
            ttnn.TensorMemoryLayout.BLOCK_SHARDED: ttnn.ShardStrategy.BLOCK,
        }[shard_layout]
        core_grid = (
            ttnn.CoreGrid(y=2, x=2)
            if shard_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
            else ttnn.CoreGrid(y=1, x=2)
        )
        input_tensor = ttnn.to_memory_config(
            input_tensor,
            ttnn.create_sharded_memory_config(
                input_tensor.padded_shape,
                core_grid=core_grid,
                strategy=strategy,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        assert input_tensor.memory_config().buffer_type == memory_config.buffer_type
    held = ttnn.to_torch(input_tensor).float().reshape(n, h, w, c).permute(0, 3, 1, 2)

    output = ttnn.avg_pool2d(input_tensor, n, h, w, c, [3, 3], [2, 2], [1, 1], dtype=dtype, output_layout=output_layout)
    assert (output.dtype, output.layout) == (dtype, output_layout)
    # Pooled in L1: the output is in [1, 1, N * output_h * output_w, C] format, sharded in L1.
    assert output.memory_config().is_sharded() and output.memory_config().buffer_type == ttnn.BufferType.L1
    assert list(output.shape) == [1, 1, n * 8 * 8, c]

    expected = torch.nn.functional.avg_pool2d(held, 3, 2, 1).permute(0, 2, 3, 1).reshape(-1, c)
    actual = ttnn.to_torch(output).float().reshape(-1, c)[: expected.shape[0]]
    # A block-float output rounds the average to its format: 8-bit or 4-bit mantissas with a shared exponent.
    pcc, tolerance = {ttnn.bfloat8_b: (0.999, 0.03), ttnn.bfloat4_b: (0.96, 0.3)}.get(dtype, (0.9999, 0.02))
    assert_with_pcc(expected, actual, pcc)
    assert_allclose(expected, actual, rtol=0, atol=tolerance * expected.abs().max().item())


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout", docstring_dtype_layout_params(ttnn.avg_pool2d, "Supported input dtypes and layouts")
)
def test_avg_pool2d_docstring_input_dtypes(device, dtype, layout):
    """Pools an input in every dtype and layout the docstring lists."""
    check_readable(dtype, layout)
    _docstring_avg_pool2d(device, input_dtype=dtype, input_layout=layout)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout", docstring_dtype_layout_params(ttnn.avg_pool2d, "Supported output dtypes and layouts")
)
def test_avg_pool2d_docstring_output_dtypes(device, dtype, layout):
    """Gives an output in every dtype and layout the docstring lists."""
    check_readable(dtype, layout)
    _docstring_avg_pool2d(device, dtype=dtype, output_layout=layout)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.avg_pool2d))
def test_avg_pool2d_docstring_interleaved_input(device, buffer_type):
    """Pools an interleaved input in every buffer type the docstring lists."""
    _docstring_avg_pool2d(device, memory_config=interleaved_memory_config(buffer_type))


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("shard_layout, buffer_type", docstring_sharded_params(ttnn.avg_pool2d, "Sharded"))
def test_avg_pool2d_docstring_sharded_input(device, shard_layout, buffer_type):
    """Pools a sharded input in every shard layout and buffer type the docstring lists."""
    check_readable(shard_layout, buffer_type)
    _docstring_avg_pool2d(device, memory_config=interleaved_memory_config(buffer_type), shard_layout=shard_layout)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.avg_pool2d))
def test_avg_pool2d_docstring_whole_input_kernel(device, buffer_type):
    """A kernel covering the whole input averages it in one step: the output is in [1, 1, N, C] format, interleaved in
    the input's buffer type."""
    torch.manual_seed(0)
    n, h, w, c = 2, 8, 8, 64
    input_tensor = ttnn.from_torch(
        torch.randn(n, h, w, c),
        dtype=ttnn.bfloat16,
        device=device,
        memory_config=interleaved_memory_config(buffer_type),
    )
    held = ttnn.to_torch(input_tensor).float()

    output = ttnn.avg_pool2d(input_tensor, n, h, w, c, [h, w], [1, 1], [0, 0])
    assert list(output.shape) == [1, 1, n, c]
    assert not output.memory_config().is_sharded()
    assert output.memory_config().buffer_type == buffer_type

    expected = held.mean(dim=(1, 2)).reshape(1, 1, n, c)
    actual = ttnn.to_torch(output).float()
    assert_with_pcc(expected, actual, 0.9999)
    assert_allclose(expected, actual, rtol=0, atol=0.02 * expected.abs().max().item())

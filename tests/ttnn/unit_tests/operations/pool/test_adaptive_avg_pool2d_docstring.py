# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Docstring-driven tests: run ttnn.adaptive_avg_pool2d on every input the table and the Memory Support list of its
# docstring name, and compare with torch on the values the input tensor holds.

import re

import pytest
import torch

import ttnn
from tests.ttnn.utils.docstring_support import (
    UnreadableDocstring,
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_sharded_params,
    interleaved_memory_config,
)
from tests.ttnn.utils_for_testing import assert_allclose, assert_with_pcc


def _docstring_adaptive_avg_pool2d(
    device,
    *,
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
    shard_layout=None,
    output_size=(4, 4),
    input_hw=(16, 16),
    n=2,
    c=64,
):
    """Pools a [1, 1, N * H * W, C] input to `output_size` and checks the output's format and every value."""
    torch.manual_seed(0)
    h, w = input_hw
    input_tensor = ttnn.from_torch(
        torch.randn(1, 1, n * h * w, c), dtype=dtype, layout=layout, device=device, memory_config=memory_config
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

    output = ttnn.adaptive_avg_pool2d(input_tensor, n, h, w, c, list(output_size))
    assert (output.dtype, output.layout) == (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    # Pooled in L1: the output is in [1, 1, N * output_h * output_w, C] format, sharded in L1.
    assert output.memory_config().is_sharded() and output.memory_config().buffer_type == ttnn.BufferType.L1
    assert list(output.shape) == [1, 1, n * output_size[0] * output_size[1], c]

    expected = torch.nn.functional.adaptive_avg_pool2d(held, output_size).permute(0, 2, 3, 1).reshape(-1, c)
    actual = ttnn.to_torch(output).float().reshape(-1, c)[: expected.shape[0]]
    assert_with_pcc(expected, actual, 0.999)
    assert_allclose(expected, actual, rtol=0, atol=0.02 * expected.abs().max().item())


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout", docstring_dtype_layout_params(ttnn.adaptive_avg_pool2d, "Supported input dtypes and layouts")
)
def test_adaptive_avg_pool2d_docstring_input_dtypes(device, dtype, layout):
    """Pools an input in every dtype and layout the docstring lists."""
    check_readable(dtype, layout)
    _docstring_adaptive_avg_pool2d(device, dtype=dtype, layout=layout)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.adaptive_avg_pool2d))
def test_adaptive_avg_pool2d_docstring_interleaved_input(device, buffer_type):
    """Pools an interleaved input in every buffer type the docstring lists."""
    _docstring_adaptive_avg_pool2d(device, memory_config=interleaved_memory_config(buffer_type))


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("shard_layout, buffer_type", docstring_sharded_params(ttnn.adaptive_avg_pool2d, "Sharded"))
def test_adaptive_avg_pool2d_docstring_sharded_input(device, shard_layout, buffer_type):
    """Pools a sharded input in every shard layout and buffer type the docstring lists."""
    check_readable(shard_layout, buffer_type)
    _docstring_adaptive_avg_pool2d(
        device, memory_config=interleaved_memory_config(buffer_type), shard_layout=shard_layout
    )


def _docstring_example_sizes(op):
    """One ``pytest.param(input_size, output_size)`` per "<in> to <out>" pair in the docstring's "such as ..." list of
    uneven sizes; if the docstring can't be read, one case that fails with the reason."""
    try:
        doc = " ".join(op.__doc__.split())
        listed = re.search(r"for some other sizes, such as (.+?)\.", doc).group(1)
        pairs = re.findall(r"(\d+) to (\d+)", listed)
        assert pairs and len(pairs) == len(re.split(r", | or ", listed)), f"unreadable size list: {listed!r}"
        return [pytest.param(int(a), int(b), id=f"{a}-to-{b}") for a, b in pairs]
    except Exception as error:
        reason = UnreadableDocstring(f"could not read the example sizes from the {op} docstring: {error}")
        return [pytest.param(reason, reason, id="docstring-unreadable")]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("input_size, output_size", _docstring_example_sizes(ttnn.adaptive_avg_pool2d))
def test_adaptive_avg_pool2d_docstring_example_sizes(device, input_size, output_size):
    """Pools to each uneven output size the docstring names as an example, along both the height and the width."""
    check_readable(input_size, output_size)
    _docstring_adaptive_avg_pool2d(
        device, input_hw=(input_size, input_size), output_size=(output_size, output_size), n=1, c=32
    )

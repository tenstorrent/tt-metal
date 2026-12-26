# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from functools import reduce
from math import prod

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc, assert_equal
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_dram_sharded_on_banks,
    assert_exact,
    full_range_input,
    one_exponent_input,
)

layouts = [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]

dtypes = [
    (torch.float32, ttnn.float32),
    (torch.bfloat16, ttnn.bfloat16),
    (torch.bfloat16, ttnn.bfloat8_b),
    (torch.int32, ttnn.int32),
    (torch.int32, ttnn.uint32),
    (torch.int16, ttnn.uint16),
]
shapes = [(1,), (2,), (2, 3), (4, 16, 3, 1), (4, 3, 1, 2, 2)]
repeat_shapes = [
    (1,),
    (1, 1),
    (1, 2),
    (4, 3, 2, 1),
    (2, 3, 4, 5, 2),
    (2048,),
]


def _get_size(larger, smaller) -> int:
    return prod([a * b for a, b in zip(((1,) * (len(larger) - len(smaller)) + smaller), larger)])


def _get_final_size(shape, reshape):
    if len(shape) > len(reshape):
        return _get_size(shape, reshape)
    else:
        return _get_size(reshape, shape)


@pytest.mark.parametrize("layout", layouts)
@pytest.mark.parametrize("dtype", dtypes)
@pytest.mark.parametrize("shape", shapes)
@pytest.mark.parametrize("repeat_shape", repeat_shapes)
def test_repeat(device, layout, dtype, shape, repeat_shape):
    torch_dtype, ttnn_dtype = dtype

    # trying to avoid the `buffer not divisible by page size` error. Does this make sense?
    if layout == ttnn.TILE_LAYOUT and (
        prod(shape) % ttnn.TILE_SIZE != 0 or _get_final_size(shape, repeat_shape) % ttnn.TILE_SIZE != 0
    ):
        pytest.skip("Tensor not suitable for tile layout")

    if len(repeat_shape) < len(shape):
        pytest.skip("PyTorch repeat dim must be >= tensor dim (although we can handle this).")

    if layout == ttnn.ROW_MAJOR_LAYOUT and ttnn_dtype == ttnn.bfloat8_b:
        pytest.skip("Illegal config")

    if layout == ttnn.TILE_LAYOUT and ttnn_dtype == ttnn.uint16:
        pytest.skip("UINT16 tensors cannot be tilized - only bfloat16/float32/int32/uint32 supported")

    mul = lambda x, y: x * y
    torch_input_tensor = torch.arange(0, reduce(mul, shape, 1), dtype=torch_dtype).reshape(shape)

    torch_result = torch_input_tensor.repeat(repeat_shape)
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device, dtype=ttnn_dtype)

    output = ttnn.repeat(input_tensor, ttnn.Shape(repeat_shape))
    output = ttnn.to_torch(output)
    assert (
        output.shape == torch_result.shape
    ), f"Output shape {output.shape} does not match torch shape {torch_result.shape}"

    if ttnn_dtype == ttnn.bfloat8_b:
        assert_with_pcc(torch_result, output, 0.9999)
    else:
        assert_equal(torch_result, output)


@pytest.mark.parametrize("layout", layouts)
@pytest.mark.parametrize("shape", shapes)
@pytest.mark.parametrize("repeat_shape", repeat_shapes)
def test_pc_repeat(device, layout, shape, repeat_shape):
    # trying to avoid the `buffer not divisible by page size` error. Does this make sense?
    if layout == ttnn.TILE_LAYOUT and (
        prod(shape) % ttnn.TILE_SIZE != 0 or _get_final_size(shape, repeat_shape) % ttnn.TILE_SIZE != 0
    ):
        pytest.skip("Tensor not suitable for tile layout")

    if len(repeat_shape) < len(shape):
        pytest.skip("PyTorch repeat dim must be >= tensor dim (although we can handle this).")
    num_iters = 3
    input_tensors = []
    torch_results = []
    for i in range(num_iters):
        torch_tensor = torch.rand(shape, dtype=torch.bfloat16)
        torch_results.append(torch_tensor.repeat(repeat_shape))
        input_tensors.append(ttnn.from_torch(torch_tensor, layout=layout, device=device, dtype=ttnn.bfloat16))
    for i in range(num_iters):
        with device.cache_entries_counter.measure():
            output = ttnn.repeat(input_tensors[i], ttnn.Shape(repeat_shape))
        output = ttnn.to_torch(output)
        assert (
            output.shape == torch_results[i].shape
        ), f"Output shape {output.shape} does not match torch shape {torch_results[i].shape}"

        assert_equal(torch_results[i], output)
        if i == 0:
            base_count = device.cache_entries_counter.total
        else:
            assert device.cache_entries_counter.total == base_count, "program cache entries differ on same configs"


# 17975 test cases


# --- Codegen-path coverage ---
#
# ttnn.repeat routes gate-supported cases to codegen and the rest to native, and offers no way to
# ask for one: the verification-only entries below live in the private module for that reason (see
# repeat_force.hpp). These duplicate the correctness / program-cache checks above but pin the
# codegen path so the suite exercises it regardless of the gate's verdict.
#
# Every shape below satisfies the codegen gate (repeat_codegen_supported.cpp), so the forced entry resolves.
# Random inputs (not arange) keep bf16 exact: repeat copies values verbatim.
codegen_supported_cases = [
    # (shape, repeat_shape, layout) -- TILE
    ((1, 1, 32, 32), (2, 1, 1, 1), ttnn.TILE_LAYOUT),  # N (batch) repeat
    ((1, 1, 32, 32), (1, 3, 1, 1), ttnn.TILE_LAYOUT),  # C repeat
    ((1, 1, 32, 32), (1, 1, 2, 1), ttnn.TILE_LAYOUT),  # H repeat (tile-aligned)
    ((1, 1, 32, 64), (1, 1, 1, 2), ttnn.TILE_LAYOUT),  # W repeat (tile-aligned)
    ((32, 64), (2, 1), ttnn.TILE_LAYOUT),  # rank-2 TILE
    # ROW_MAJOR
    ((2, 3, 4, 8), (2, 1, 1, 1), ttnn.ROW_MAJOR_LAYOUT),  # N repeat (higher-dim)
    ((1, 2, 4, 8), (1, 1, 2, 1), ttnn.ROW_MAJOR_LAYOUT),  # H repeat (higher-dim)
    ((1, 1, 4, 8), (1, 1, 1, 2), ttnn.ROW_MAJOR_LAYOUT),  # last-dim (within-stick), width >= 2
]

codegen_dtypes = [
    (torch.bfloat16, ttnn.bfloat16),
    (torch.float32, ttnn.float32),
]


_force_codegen = ttnn._ttnn.operations.data_movement.repeat_force_codegen


@pytest.mark.parametrize("shape, repeat_shape, layout", codegen_supported_cases)
@pytest.mark.parametrize("dtype", codegen_dtypes)
def test_repeat_codegen(device, shape, repeat_shape, layout, dtype):
    torch_dtype, ttnn_dtype = dtype

    torch_input_tensor = torch.rand(shape, dtype=torch_dtype)
    torch_result = torch_input_tensor.repeat(repeat_shape)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device, dtype=ttnn_dtype)
    output = _force_codegen(input_tensor, ttnn.Shape(repeat_shape))
    output = ttnn.to_torch(output)

    assert (
        output.shape == torch_result.shape
    ), f"Output shape {output.shape} does not match torch shape {torch_result.shape}"
    assert_equal(torch_result, output)


@pytest.mark.parametrize(
    "shape, repeat_shape, layout",
    [
        ((1, 1, 32, 32), (2, 1, 1, 1), ttnn.TILE_LAYOUT),
        ((1, 1, 4, 8), (1, 1, 1, 2), ttnn.ROW_MAJOR_LAYOUT),
    ],
)
def test_pc_repeat_codegen(device, shape, repeat_shape, layout):
    num_iters = 3
    input_tensors = []
    torch_results = []
    for i in range(num_iters):
        torch_tensor = torch.rand(shape, dtype=torch.bfloat16)
        torch_results.append(torch_tensor.repeat(repeat_shape))
        input_tensors.append(ttnn.from_torch(torch_tensor, layout=layout, device=device, dtype=ttnn.bfloat16))
    for i in range(num_iters):
        with device.cache_entries_counter.measure():
            output = _force_codegen(input_tensors[i], ttnn.Shape(repeat_shape))
        output = ttnn.to_torch(output)
        assert (
            output.shape == torch_results[i].shape
        ), f"Output shape {output.shape} does not match torch shape {torch_results[i].shape}"

        assert_equal(torch_results[i], output)
        if i == 0:
            base_count = device.cache_entries_counter.total
        else:
            assert device.cache_entries_counter.total == base_count, "program cache entries differ on same configs"


def test_pc_with_different_shapes_in_sequence(device):
    y = torch.rand((1, 1, 256, 384), dtype=torch.bfloat16)
    y_tt = ttnn.from_torch(y, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    x = torch.zeros((64, 1, 256, 384), dtype=torch.bfloat16)
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    num_iters = 4
    z_tt = x_tt + y_tt

    y = torch.rand((1, 1, 32, 32), dtype=torch.bfloat16)
    y_tt = ttnn.from_torch(y, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    x = torch.zeros((4, 1, 32, 32), dtype=torch.bfloat16)
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # codegen-supported (interleaved, tile-aligned N-axis repeat) -> exercise the codegen path
    _force_codegen(y_tt, [4, 1, 1, 1])
    z_tt = ttnn.add(x_tt, y_tt)
    z_tt = x_tt + y_tt

    for i in range(num_iters):
        z_torch = ttnn.to_torch(z_tt[i : i + 1])
        assert torch.allclose(z_torch, y, atol=1e-2), f"z_torch[{i}] != y"
    for _ in range(num_iters):
        y_tt = ttnn.from_torch(y, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

        x = torch.zeros((4, 1, 32, 32), dtype=torch.bfloat16)
        x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

        base_count = device.cache_entries_counter.total
        with device.cache_entries_counter.measure():
            _force_codegen(y_tt, [4, 1, 1, 1])
        assert device.cache_entries_counter.total == base_count, "program cache entries differ on same configs"
        z_tt = ttnn.add(x_tt, y_tt)
        z_tt = x_tt + y_tt

        for i in range(num_iters):
            z_torch = ttnn.to_torch(z_tt[i : i + 1])
            assert torch.allclose(z_torch, y, atol=1e-2), f"z_torch[{i}] != y"
    y = torch.rand((1, 1, 256, 384), dtype=torch.bfloat16)

    y_tt = ttnn.from_torch(y, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    z_tt = ttnn.repeat(y_tt, ttnn.Shape([64, 1, 1, 1]))
    for i in range(64):
        z_torch = ttnn.to_torch(z_tt[i : i + 1])
        assert torch.allclose(z_torch, y, atol=1e-2), f"z_torch[{i}] != y"

    for _ in range(num_iters):
        y = torch.rand((1, 1, 256, 384), dtype=torch.bfloat16)
        y_tt = ttnn.from_torch(y, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

        base_count = device.cache_entries_counter.total
        with device.cache_entries_counter.measure():
            z_tt = ttnn.repeat(y_tt, ttnn.Shape([64, 1, 1, 1]))

        assert device.cache_entries_counter.total == base_count, "program cache entries differ on same configs"

        for i in range(64):
            z_torch = ttnn.to_torch(z_tt[i : i + 1])
            assert torch.allclose(z_torch, y, atol=1e-2), f"z_torch[{i}] != y"


_BLOCK_FLOATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.repeat))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.repeat))
def test_repeat_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every dtype, layout and interleaved buffer type the ttnn.repeat docstring lists.

    Each one also checks the other ``repeat_dims`` rules the docstring states and the default ``memory_config``.
    """
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input((1, 1, 32, 32), dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    expected = ttnn.to_torch(input_tensor)
    output = ttnn.repeat(input_tensor, [1, 2, 1, 2], memory_config=memory_config)

    assert output.dtype == dtype
    assert output.layout == layout
    assert output.memory_config().buffer_type == buffer_type
    assert_exact(expected.repeat(1, 2, 1, 2), ttnn.to_torch(output))

    # A shorter repeat_dims is padded with 1s at the front, and a longer one adds leading dimensions.
    assert_exact(expected.repeat(1, 1, 1, 2), ttnn.to_torch(ttnn.repeat(input_tensor, [2])))
    assert_exact(expected.repeat(2, 1, 1, 1, 3), ttnn.to_torch(ttnn.repeat(input_tensor, [2, 1, 1, 1, 3])))
    # A 0 in repeat_dims returns an empty tensor.
    assert list(ttnn.repeat(input_tensor, [1, 0, 1, 1]).shape) == [1, 0, 32, 32]
    # With memory_config=None, an interleaved input keeps its memory configuration.
    assert ttnn.repeat(input_tensor, [1, 2, 1, 1]).memory_config() == memory_config

    # A shape that is not tile-aligned. A BFLOAT16 TILE input leaves out NaN and -0.0, as the docstring requires.
    # Values also move into new blocks, so block floats get values with one exponent.
    bfloat16_tile = dtype == ttnn.bfloat16 and layout == ttnn.TILE_LAYOUT
    if dtype in _BLOCK_FLOATS:
        x = one_exponent_input((1, 1, 30, 30))
    else:
        x = full_range_input((1, 1, 30, 30), dtype, nan=not bfloat16_tile, negative_zero=not bfloat16_tile)
    unaligned = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    output = ttnn.repeat(unaligned, [1, 2, 1, 2], memory_config=memory_config)
    expected = ttnn.to_torch(unaligned).repeat(1, 2, 1, 2)
    assert_exact(expected, ttnn.to_torch(output))


def test_repeat_rm_width_sharded_subaligned_shard_rows(device):
    # [4, 12] shards: 24-byte shard rows, not a multiple of the 16-byte L1 alignment, so each row spans two shard
    # rows that the sharded reads and writes cannot split. repeat stages the tensor through interleaved memory.
    x = ((torch.arange(4 * 24) % 97 - 48) / 8).reshape(1, 1, 4, 24).to(torch.bfloat16)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [4, 12], ttnn.ShardOrientation.ROW_MAJOR),
    )
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)

    output = ttnn.repeat(t, ttnn.Shape([1, 1, 2, 1]))

    assert output.memory_config().shard_spec.shape[1] == 12, output.memory_config()
    assert_equal(x.repeat(1, 1, 2, 1), ttnn.to_torch(output))


# A specless DRAM-sharded repeat output synthesizes its shard grid via generate_repeat_shard_spec;
# it must land on DRAM banks (row 0), not compute cores.
def test_repeat_tile_into_specless_dram_block_shards(device):
    shape = [1, 1, 32, 320]
    repeats = [1, 1, 10, 1]
    x = ((torch.arange(torch.Size(shape).numel()) % 97 - 48) / 8).reshape(shape).to(torch.bfloat16)
    t = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)

    out = ttnn.repeat(
        t,
        ttnn.Shape(repeats),
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.DRAM),
    )

    assert_dram_sharded_on_banks(out, device)
    assert_exact(x.repeat(*repeats), ttnn.to_torch(out))


def test_repeat_nd_sharded_memory_config_matches_preallocated_output(device):
    x = ((torch.arange(32 * 32) % 97 - 48) / 8).reshape(1, 1, 32, 32).to(torch.bfloat16)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    memory_config = ttnn.MemoryConfig(
        ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([1, 1, 32, 32]), grid, ttnn.ShardOrientation.ROW_MAJOR)
    )
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    prealloc = ttnn.empty([1, 1, 64, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config)
    # The preallocated output's config derives HEIGHT_SHARDED from the ND spec it was created with; the requested
    # config is ND_SHARDED, and still matches.
    assert prealloc.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED

    output = ttnn.repeat(t, ttnn.Shape([1, 1, 2, 1]), memory_config=memory_config, optional_output_tensor=prealloc)

    assert output.buffer_address() == prealloc.buffer_address()
    assert_equal(x.repeat(1, 1, 2, 1), ttnn.to_torch(output))


@pytest.mark.parametrize("layout", layouts)
@pytest.mark.parametrize("width, repeats", [(8, 3), (8, 5), (1, 24), (1, 40)])
def test_repeat_last_dim_dram_to_l1(device, width, repeats, layout):
    """Rows whose repeated size is a multiple of the L1 alignment but not of the DRAM alignment."""
    x = (torch.arange(300 * width) % 251).reshape(300, width).to(torch.bfloat16)
    t = ttnn.from_torch(x, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    output = ttnn.repeat(t, [1, repeats], memory_config=ttnn.L1_MEMORY_CONFIG)

    assert_equal(x.repeat(1, repeats), ttnn.to_torch(output))


def test_expand_last_dim_dram_to_l1(device):
    x = (torch.arange(300) % 251).reshape(300, 1).to(torch.bfloat16)
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    output = ttnn.expand(t, [300, 40], memory_config=ttnn.L1_MEMORY_CONFIG)

    assert_equal(x.expand(300, 40), ttnn.to_torch(output))

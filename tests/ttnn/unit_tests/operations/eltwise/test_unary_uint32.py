# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import ttnn


def create_full_range_tensor(input_shape, dtype, value_ranges):
    num_elements = torch.prod(torch.tensor(input_shape)).item()

    num_ranges = len(value_ranges)
    elements_per_range = num_elements // num_ranges
    remainder = num_elements % num_ranges

    segments = []
    for i, (low, high) in enumerate(value_ranges):
        range_elements = elements_per_range + (1 if i < remainder else 0)

        segment = torch.linspace(low, high, steps=range_elements, dtype=dtype)
        segments.append(segment)

    in_data = torch.cat(segments)
    in_data = in_data.reshape(input_shape)
    return in_data


@pytest.mark.parametrize(
    "ttnn_op, value_ranges",
    [
        (
            ttnn.logical_not,
            [
                (0, 1e3),
                (1e3, 1e5),
                (1e5, 1e8),
                (1e8, 2e9),
                (2e9, 4e9),
                (4e9, 4294967295),
            ],
        ),
        (
            ttnn.square,
            [(0, 100), (100, 1e3), (1e3, 5e3), (5e3, 1e4), (1e4, 46340)],
        ),
    ],
)
@pytest.mark.parametrize(
    "input_shape",
    [
        torch.Size([1, 2, 32, 128]),
    ],
)
def test_unary_uint32(ttnn_op, value_ranges, input_shape, device):
    torch_input_tensor = create_full_range_tensor(input_shape=input_shape, dtype=torch.int64, value_ranges=value_ranges)
    if ttnn_op == ttnn.logical_not:
        torch_input_tensor[..., ::5] = 0  # every 5th element is zero
        corner_case = torch.tensor([4294967295], dtype=torch.int64)
        torch_input_tensor = torch_input_tensor.flatten()
        torch_input_tensor[-len(corner_case) :] = corner_case
        torch_input_tensor = torch_input_tensor.reshape(input_shape)

    golden_function = ttnn.get_golden_function(ttnn_op)
    torch_output_tensor = golden_function(torch_input_tensor, device=device)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output_tensor = ttnn_op(input_tensor)
    output_tensor = ttnn.to_torch(output_tensor, dtype=torch.int64)

    assert torch.equal(output_tensor, torch_output_tensor)


UINT32_EDGE_VALUES = [0, 1, 2, 2147483646, 2147483647, 2147483648, 2147483649, 3000000000, 4294967294, 4294967295]


@pytest.mark.parametrize(
    "ttnn_op, reference",
    [
        (ttnn.gtz, lambda x: x > 0),
        (ttnn.gez, lambda x: x >= 0),
        (ttnn.ltz, lambda x: x < 0),
        (ttnn.lez, lambda x: x <= 0),
    ],
)
@pytest.mark.parametrize("input_shape", [torch.Size([2, 64, 64]), torch.Size([3, 33, 47])])
def test_unary_zero_comp_uint32(ttnn_op, reference, input_shape, device):
    # int64 holds the full uint32 range exactly, so the reference compares are exact.
    torch.manual_seed(0)
    num_elements = input_shape.numel()
    torch_input_tensor = torch.randint(0, 2**32, (num_elements,), dtype=torch.int64)
    torch_input_tensor[::3] = 0
    torch_input_tensor[1 : 1 + len(UINT32_EDGE_VALUES)] = torch.tensor(UINT32_EDGE_VALUES, dtype=torch.int64)
    torch_input_tensor = torch_input_tensor.reshape(input_shape)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.to_torch(ttnn_op(input_tensor), dtype=torch.int64)

    assert torch.equal(output_tensor, reference(torch_input_tensor).to(torch.int64))


height_sharded_memory_config = ttnn.create_sharded_memory_config(
    [128, 160],
    core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (1, 6)), ttnn.CoreRange((3, 0), (3, 6))}),
    strategy=ttnn.ShardStrategy.HEIGHT,
    orientation=ttnn.ShardOrientation.COL_MAJOR,
    use_height_and_width_as_shard_shape=True,
)

width_sharded_memory_config = ttnn.create_sharded_memory_config(
    [2240, 32],
    core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((2, 2), (2, 3)), ttnn.CoreRange((0, 0), (0, 1))}),
    strategy=ttnn.ShardStrategy.WIDTH,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
    use_height_and_width_as_shard_shape=True,
)

block_sharded_memory_config = ttnn.create_sharded_memory_config(
    [320, 32],
    core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (4, 6))}),
    strategy=ttnn.ShardStrategy.BLOCK,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
    use_height_and_width_as_shard_shape=True,
)


@pytest.mark.parametrize(
    "a_shape",
    [(torch.Size([5, 7, 64, 128]))],
)
@pytest.mark.parametrize(
    "sharded_config",
    [
        height_sharded_memory_config,
        width_sharded_memory_config,
        block_sharded_memory_config,
    ],
)
@pytest.mark.parametrize(
    "ttnn_op",
    [
        ttnn.square,
        ttnn.logical_not,
    ],
)
def test_unary_uint32_sharded(a_shape, sharded_config, ttnn_op, device):
    num_elements = max(int(torch.prod(torch.tensor(a_shape)).item()), 1)
    torch_input_tensor = torch.linspace(0, 4000, num_elements, dtype=torch.int32)
    if ttnn_op == ttnn.logical_not:
        torch_input_tensor[::7] = 0  # every 7th element is zero
    torch_input_tensor = torch_input_tensor[:num_elements].reshape(a_shape)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=sharded_config,
    )

    golden_function = ttnn.get_golden_function(ttnn_op)
    torch_output_tensor = golden_function(torch_input_tensor, device=device)

    output_tensor = ttnn_op(input_tensor, memory_config=sharded_config)
    output_tensor = ttnn.to_torch(output_tensor, dtype=torch.int32)

    assert torch.equal(output_tensor, torch_output_tensor)


# Inputs beyond 65535 will give an output > 2^32-1 when squared, causing overflow.
# This test checks that overflow is handled correctly.
def test_unary_square_uint32_overflow(device):
    torch_input_tensor = torch.tensor([0, 1, 46340, 65535, 65536, 70000])
    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output_tensor = ttnn.square(input_tensor)
    golden_function = ttnn.get_golden_function(ttnn.square)
    torch_output_tensor = golden_function(torch_input_tensor, device=device)
    torch_output_tensor = ttnn.from_torch(
        torch_output_tensor,
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    comparison_result = ttnn.eq(output_tensor, torch_output_tensor)
    comparison_torch = ttnn.to_torch(comparison_result)

    assert torch.all(comparison_torch), f"Mismatch found in uint32 square results"
    # square of 65536 and 70000 should overflow to 0 and 4900000000 - 4294967296 = 605032704, respectively
    # output_tensor = ttnn.Tensor([0, 1, 2147395600, 4294836225, 0, 605032704], shape=Shape([6]), dtype=DataType::UINT32, layout=Layout::TILE)


@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.bitwise_and,
        ttnn.bitwise_or,
        ttnn.bitwise_xor,
    ],
)
@pytest.mark.parametrize("scalar", [0, 1, 0xFF, 0x7FFFFFFF])
def test_bitwise_scalar_uint32(device, ttnn_function, scalar):
    x_torch = torch.tensor([[0, 1, 4294967295, 4294967293, 2147483648, 4294967294, 1234567890]], dtype=torch.uint32)

    golden_fn = ttnn.get_golden_function(ttnn_function)
    z_torch = golden_fn(x_torch, scalar)

    x_tt = ttnn.from_torch(x_torch, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    z_tt_out = ttnn_function(x_tt, scalar)
    tt_out = ttnn.to_torch(z_tt_out, dtype=torch.uint32)

    assert torch.equal(z_torch, tt_out)


@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.bitwise_and,
        ttnn.bitwise_or,
        ttnn.bitwise_xor,
    ],
)
@pytest.mark.parametrize("scalar", [0, 1, 0xABCD, 0x7FFFFFFF])
def test_bitwise_scalar_uint32_full_range(device, ttnn_function, scalar):
    # torch.linspace is not implemented for uint32, so we use float64 and cast to uint32
    x_values = torch.linspace(0, 4294967295, 1024, dtype=torch.float64)
    x_torch = x_values.to(dtype=torch.uint32)

    golden_fn = ttnn.get_golden_function(ttnn_function)
    z_torch = golden_fn(x_torch, scalar)

    x_tt = ttnn.from_torch(x_torch, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    z_tt_out = ttnn_function(x_tt, scalar)
    tt_out = ttnn.to_torch(z_tt_out, dtype=torch.uint32)

    assert torch.equal(z_torch, tt_out)


@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.bitwise_left_shift,
        ttnn.bitwise_right_shift,
    ],
)
@pytest.mark.parametrize("shift", [0, 1, 4, 31, 32])
def test_bitwise_shift_scalar_uint32(device, ttnn_function, shift):
    x_torch = torch.tensor(
        [[1, 2, 255, 4096, 0x80000000, 0xDEADBEEF, 0xFFFFFFFE, 0xFFFFFFFF, 0x80000001, 1234567890, 0]],
        dtype=torch.uint32,
    )

    golden_fn = ttnn.get_golden_function(ttnn_function)
    z_torch = golden_fn(x_torch, shift)

    x_tt = ttnn.from_torch(x_torch, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    z_tt_out = ttnn_function(x_tt, shift)

    tt_out = ttnn.to_torch(z_tt_out, dtype=torch.uint32)
    assert torch.equal(tt_out, z_torch)


@pytest.mark.parametrize(
    "ttnn_function",
    [
        ttnn.bitwise_left_shift,
        ttnn.bitwise_right_shift,
    ],
)
@pytest.mark.parametrize("shift", [0, 1, 4, 31, 32])
def test_bitwise_shift_scalar_uint32_full_range(device, ttnn_function, shift):
    # torch.linspace is not implemented for uint32, so generate in float64 and
    # cast before invoking the registered golden.
    x_values = torch.linspace(0, 4294967295, 1024, dtype=torch.float64)
    x_torch = x_values.to(torch.uint32)

    golden_fn = ttnn.get_golden_function(ttnn_function)
    z_torch = golden_fn(x_torch, shift)

    x_tt = ttnn.from_torch(x_torch, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    z_tt_out = ttnn_function(x_tt, shift)

    tt_out = ttnn.to_torch(z_tt_out, dtype=torch.uint32)
    assert torch.equal(tt_out, z_torch)


# UnaryWithParam stores its scalar as a float, so the scalars are integers float32 holds exactly.
# 2^32 - 256 is 256 * (2^24 - 1), so its reference stays within int64.
@pytest.mark.parametrize(
    "ops_chain, reference",
    [
        ([(ttnn.UnaryOpType.MUL_UNARY_SFPU, 3)], lambda x: x * 3),
        ([(ttnn.UnaryOpType.MUL_UNARY_SFPU, 2**32 - 256)], lambda x: (x * (2**24 - 1) % 2**32) * 256),
        (
            [(ttnn.UnaryOpType.ADD_UNARY_SFPU, 2**31), (ttnn.UnaryOpType.MUL_UNARY_SFPU, 65537)],
            lambda x: (x + 2**31) * 65537,
        ),
        ([(ttnn.UnaryOpType.MUL_UNARY_SFPU, 7), (ttnn.UnaryOpType.SUB_UNARY_SFPU, 10)], lambda x: x * 7 - 10),
        # 2^32 - 5 is beyond float32; EltwiseUnaryWithParam keeps it exact (#68863). x * (2^32 - 5) = -5x mod 2^32.
        ([ttnn.EltwiseUnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, 2**32 - 5)], lambda x: -5 * x),
    ],
    ids=["mul", "mul_large", "add_mul", "mul_sub", "mul_exact"],
)
def test_unary_chain_scalar_ops_golden_uint32(device, ops_chain, reference):
    # The golden must wrap mod 2^32 like the device, not promote to float32.
    ops_chain = [ttnn.UnaryWithParam(op[0], float(op[1])) if isinstance(op, tuple) else op for op in ops_chain]
    x_int64 = torch.linspace(0, 4294967295, 32 * 64, dtype=torch.float64).to(torch.int64)
    x_int64[:4] = torch.tensor([2**31 - 1, 2**31, 4294967294, 4294967295])
    x_int64 = x_int64.reshape(32, 64)
    x_torch = x_int64.to(torch.uint32)

    golden = ttnn.get_golden_function(ttnn.unary_chain)(x_torch, ops_chain)
    assert golden.dtype == torch.uint32, f"expected a uint32 golden, got {golden.dtype}"
    assert torch.equal(golden.to(torch.int64), reference(x_int64) % 2**32)

    x_tt = ttnn.from_torch(x_torch, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    tt_out = ttnn.to_torch(ttnn.unary_chain(x_tt, ops_chain), dtype=torch.uint32)
    assert torch.equal(golden, tt_out)

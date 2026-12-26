# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import itertools
import re
import math

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole, is_quasar, run_for_blackhole
from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    _core_grid,
    _nd_shards,
    _ramp_bf16,
    assert_exact,
    assert_output_memory_config,
    bfloat16_with_special_bits,
    block_shards,
    contiguous_1d_shards,
    convertible_input,
    full_range_input,
    int8_with_min_value,
    one_exponent_input,
    run_padded_width_height_sharded,
    run_prim_path_permute,
    run_ragged_nd_shard_transpose,
)


def random_torch_tensor(dtype, shape):
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    if dtype == ttnn.uint32:
        return torch.randint(0, 2**31, shape, dtype=torch.int32)
    if dtype == ttnn.float32:
        return torch.rand(shape, dtype=torch.float32)
    if dtype == ttnn.bfloat16:
        return torch.rand(shape, dtype=torch.bfloat16)


@pytest.mark.parametrize("h", [32])
@pytest.mark.parametrize("w", [64])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute(device, h, w, dtype):
    torch.manual_seed(2005)
    shape = (1, 1, h, w)
    torch_input_tensor = random_torch_tensor(dtype, shape)
    torch_output_tensor = torch.permute(torch_input_tensor, (0, 1, 3, 2))

    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_device(input_tensor, device)
    output_tensor = ttnn.permute(input_tensor, (0, 1, 3, 2))
    output_tensor = ttnn.to_layout(output_tensor, ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("h", [32])
@pytest.mark.parametrize("w", [64])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_transpose(device, h, w, dtype):
    torch.manual_seed(2005)
    shape = (1, 1, h, w)
    torch_input_tensor = random_torch_tensor(dtype, shape)
    torch_output_tensor = torch_input_tensor.transpose(2, 3)

    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_device(input_tensor, device)
    output_tensor = ttnn.permute(input_tensor, (0, 1, 3, 2))
    output_tensor = ttnn.to_layout(output_tensor, ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert torch.allclose(torch_output_tensor, output_tensor, atol=1e-1, rtol=1e-2)


@pytest.mark.parametrize("h", [32])
@pytest.mark.parametrize("w", [64])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_on_4D_tensor_with_smaller_tuple_size(device, h, w, dtype, expect_error):
    torch.manual_seed(2005)
    shape = (1, 1, h, w)
    torch_input_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_device(input_tensor, device)
    with expect_error(
        RuntimeError,
        "The number of dimensions in the tensor input does not match the length of the desired ordering",
    ):
        ttnn.permute(input_tensor, (0, 1, 2))


@pytest.mark.parametrize(
    "perm", [(0,), (0, 1), (1, 0), (0, 1, 2), (0, 2, 1), (1, 2, 0), (1, 0, 2), (2, 0, 1), (2, 1, 0)]
)
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.int32,
    ],
)
def test_permute_on_less_than_4D(device, perm, dtype):
    torch.manual_seed(2005)
    shape = tuple([32 * (value + 1) for value in perm])
    torch_input_tensor = random_torch_tensor(dtype, shape)
    torch_output_tensor = torch.permute(torch_input_tensor, perm)

    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_device(input_tensor, device)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert torch.allclose(torch_output_tensor, output_tensor, atol=1e-1, rtol=1e-2)


@pytest.mark.parametrize("b", [1])
@pytest.mark.parametrize("s", [8])
@pytest.mark.parametrize("h", [1500])
@pytest.mark.parametrize("w", [64])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_for_specific_case(device, b, s, h, w, dtype):
    torch.manual_seed(2005)
    shape = (b, s, h, w)
    torch_input_tensor = random_torch_tensor(dtype, shape)
    torch_output_tensor = torch.permute(torch_input_tensor, (0, 1, 3, 2))
    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_layout(input_tensor, ttnn.TILE_LAYOUT)
    input_tensor = ttnn.to_device(input_tensor, device)
    output_tensor = ttnn.permute(input_tensor, (0, 1, 3, 2))
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.to_torch(output_tensor)
    assert torch.allclose(torch_output_tensor, output_tensor, atol=1e-1, rtol=1e-2)


def test_add_after_permute(device):
    torch.manual_seed(2005)
    torch_a = torch.randn(2, 1280, 8, 8)
    torch_b = torch.randn(1, 1, 2, 1280)
    torch_b_permuted = torch.permute(torch_b, (2, 3, 0, 1))
    torch_output = torch_a + torch_b_permuted

    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.bfloat16)
    b = ttnn.from_torch(torch_b, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.bfloat16)
    b = ttnn.permute(b, (2, 3, 0, 1))
    output = a + b
    output = ttnn.to_torch(output)
    assert_with_pcc(torch_output, output, 0.9999)


@pytest.mark.parametrize("h", [32])
@pytest.mark.parametrize("w", [64])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_negative_dim(device, h, w, dtype):
    torch.manual_seed(2005)
    shape = (1, 1, h, w)
    torch_input_tensor = random_torch_tensor(dtype, shape)
    torch_output_tensor = torch.permute(torch_input_tensor, (0, -3, -1, -2))

    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_device(input_tensor, device)
    output_tensor = ttnn.permute(input_tensor, (0, -3, -1, -2))
    output_tensor = ttnn.to_layout(output_tensor, ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


def _one_exponent_input(shape, seed=0):
    """Values in +-[1, 2) for a block float. They share one exponent, so values an op moves into another block of the
    tile come back exactly."""
    torch.manual_seed(seed)
    magnitude = 1 + torch.rand(shape)
    return torch.where(torch.rand(shape) < 0.5, -magnitude, magnitude)


def _mixed_exponent_input(shape, seed=0):
    """Integers whose range (+-1, +-3 or +-7) changes every 16 values of the last dim, so block-float blocks get
    different shared exponents. Integers up to 7 in magnitude are exact under any of those exponents, so values an op
    moves into another block still come back exactly."""
    torch.manual_seed(seed)
    groups = (*shape[:-1], -(-shape[-1] // 16))
    limit = torch.tensor([1.0, 3.0, 7.0])[torch.randint(0, 3, groups)].repeat_interleave(16, dim=-1)[..., : shape[-1]]
    return torch.round((torch.rand(shape) * 2 - 1) * limit)


@pytest.mark.parametrize(
    "shape, dims",
    [(shape, dims) for shape in [(2, 3, 32, 64), (2, 3, 32, 60)] for dims in itertools.permutations(range(4))]
    + [((1, 160, 32, 32), (0, 2, 3, 1))],
)
@pytest.mark.parametrize("make_input", [_one_exponent_input, _mixed_exponent_input], ids=["one_exp", "mixed_exp"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_permute_block_float(device, dtype, make_input, dims, shape):
    tt_input = ttnn.from_torch(make_input(shape, seed=2005), device=device, layout=ttnn.TILE_LAYOUT, dtype=dtype)
    expected = ttnn.to_torch(tt_input).permute(dims).contiguous()
    tt_output = ttnn.permute(tt_input, dims)
    assert tt_output.dtype == dtype, f"Unexpected dtype: {tt_output.dtype}"
    assert_equal(expected, ttnn.to_torch(tt_output))


@pytest.mark.parametrize(
    "shape", [(8, 2, 2, 3, 4), [1, 1370, 1, 3, 1280], [1, 197, 1, 3, 1024], [1, 197, 1, 3, 768], [1, 50, 1, 3, 1024]]
)
@pytest.mark.parametrize("perm", [(0, 3, 2, 1, 4), (3, 1, 2, 0, 4), (0, 3, 2, 1, 4), (1, 3, 2, 0, 4), (0, 3, 1, 2, 4)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_5d(device, shape, perm, dtype):
    torch.manual_seed(2005)
    input_a = random_torch_tensor(dtype, shape)
    torch_output = torch.permute(input_a, perm)

    tt_input = ttnn.from_torch(input_a, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=dtype)

    tt_output = ttnn.permute(tt_input, perm)
    tt_output = ttnn.to_torch(tt_output)
    assert_equal(torch_output, tt_output)


@pytest.mark.parametrize("pad_value", [float("-inf"), 0.0])
def test_permute_pad_value(device, pad_value):
    if pad_value != 0.0 and is_blackhole():
        pytest.skip("Blackhole reduce is needed for the full test to work")
    torch.manual_seed(2005)
    input_a = torch.randn((2, 11, 33, 17), dtype=torch.bfloat16)
    torch_output = torch.permute(input_a, (3, 2, 1, 0))

    tt_input = ttnn.from_torch(input_a, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    tt_output = ttnn.permute(tt_input, (3, 2, 1, 0), pad_value=pad_value)
    tt_output = ttnn.to_torch(tt_output)
    assert_equal(torch_output, tt_output)


def generate_permutations(N):
    """
    Generator function that yields all permutations of tuples with values 0 to N-1.

    :param N: The number defining the range of values (0 to N-1).
    :yield: Tuples representing each permutation.
    """
    for perm in itertools.permutations(range(N)):
        yield perm


@pytest.mark.parametrize("shape", [(7, 7, 7, 7, 7)])
@pytest.mark.parametrize("perm", generate_permutations(5))
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
def test_permute_5d_width(device, shape, perm, memory_config, dtype):
    torch.manual_seed(2005)
    input_a = random_torch_tensor(dtype, shape)
    torch_output = torch.permute(input_a, perm)

    tt_input = ttnn.from_torch(
        input_a, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=dtype, memory_config=memory_config
    )

    tt_output = ttnn.permute(tt_input, perm)
    tt_output = ttnn.to_torch(tt_output)
    assert_equal(torch_output, tt_output)


@pytest.mark.parametrize("shape", [(3, 65, 3, 3, 65), (1, 6, 256, 20, 50), (6, 20, 50, 1, 256)])
@pytest.mark.parametrize("perm", [(4, 0, 3, 2, 1), (1, 3, 4, 0, 2), (3, 0, 4, 1, 2)])
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.int32,
    ],
)
def test_permute_5d_blocked(device, shape, perm, memory_config, dtype):
    torch.manual_seed(520)
    input_a = random_torch_tensor(dtype, shape)
    torch_output = torch.permute(input_a, perm)

    tt_input = ttnn.from_torch(
        input_a, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=dtype, memory_config=memory_config
    )

    tt_output = ttnn.permute(tt_input, perm)
    tt_output = ttnn.to_torch(tt_output)

    assert_equal(torch_output, tt_output)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
def test_permute_nd(device, dtype):
    torch.manual_seed(2005)
    shape = (1, 3, 16, 16, 16, 16)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, (0, 2, 4, 3, 5, 1))
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, (0, 2, 4, 3, 5, 1))
    assert_equal(torch_output, output_tensor)


def mantissa_probe_tensor(shape):
    """float32 `1 + 2**-k`, k cycling 1..23: element k exercises exactly mantissa bit k."""
    k = torch.arange(math.prod(shape), dtype=torch.int64) % 23 + 1
    return (1.0 + torch.pow(2.0, -k.to(torch.float64))).to(torch.float32).reshape(shape)


@pytest.mark.parametrize(
    "shape, perm, layout",
    [
        # RM + last dim moved -> MultiCoreBlockedGeneric, the factory that truncated to tf32.
        ((1, 1, 32, 32), (0, 3, 2, 1), ttnn.ROW_MAJOR_LAYOUT),
        ((2, 3, 4, 5), (0, 3, 2, 1), ttnn.ROW_MAJOR_LAYOUT),
        ((2, 3, 4, 5), (3, 2, 1, 0), ttnn.ROW_MAJOR_LAYOUT),
        ((1, 3, 16, 16, 16, 16), (0, 2, 4, 3, 5, 1), ttnn.ROW_MAJOR_LAYOUT),
        # ttnn.transpose(-2, -1) on interleaved RM delegates here, so this covers it too.
        ((2, 3, 4, 5), (0, 1, 3, 2), ttnn.ROW_MAJOR_LAYOUT),
        # Controls: RowInvariant (plain row copy) and the tiled factories, always exact.
        ((2, 3, 4, 5), (0, 2, 1, 3), ttnn.ROW_MAJOR_LAYOUT),
        ((1, 1, 32, 32), (0, 3, 2, 1), ttnn.TILE_LAYOUT),
        ((1, 1, 32, 32), (0, 1, 3, 2), ttnn.TILE_LAYOUT),
    ],
)
def test_permute_fp32_mantissa_not_truncated(device, shape, perm, layout):
    torch_tensor = mantissa_probe_tensor(shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=layout, device=device, dtype=ttnn.float32)
    output_tensor = ttnn.permute(input_tensor, perm)
    assert output_tensor.dtype == ttnn.float32
    assert_equal(torch.permute(torch_tensor, perm), ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "shape, perm, layout",
    [
        ((2, 3, 4, 5), (0, 3, 2, 1), ttnn.ROW_MAJOR_LAYOUT),
        ((1, 1, 32, 32), (0, 3, 2, 1), ttnn.TILE_LAYOUT),
    ],
)
def test_permute_fp32_exact_values(device, shape, perm, layout):
    """Exact FP32 values needing >11 significand bits; TF32 truncation changes them."""
    values = [2049.0, 4097.0, 65537.0, float(2**24 - 1), 1.0 + 2**-23]
    numel = math.prod(shape)
    torch_tensor = torch.tensor(values * (numel // len(values) + 1), dtype=torch.float32)[:numel].reshape(shape)

    input_tensor = ttnn.from_torch(torch_tensor, layout=layout, device=device, dtype=ttnn.float32)
    output_tensor = ttnn.permute(input_tensor, perm)
    assert_equal(torch.permute(torch_tensor, perm), ttnn.to_torch(output_tensor))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_squeeze(device, dtype):
    torch.manual_seed(2005)
    shape = (1, 1, 3)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, (0, 1, 2))
    output_tensor = ttnn.to_torch(output_tensor)
    assert_equal(output_tensor, ttnn.to_torch(input_tensor))


@pytest.mark.parametrize("shape", [(1, 49, 768)])
@pytest.mark.parametrize("perm", generate_permutations(3))
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.int32,
    ],
)
def test_permute_3D(device, shape, perm, layout, memory_config, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=layout, device=device, dtype=dtype, memory_config=memory_config)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_nil_volume_permute(device, dtype):
    torch.manual_seed(2005)
    shape = (1, 0, 30, 32)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, (0, 1, 3, 2))
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, (0, 1, 3, 2))
    assert torch_output.shape == output_tensor.shape


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_5d_tiled_basic(device, dtype):
    torch.manual_seed(2005)
    shape = (10, 10, 10, 100, 100)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, (2, 1, 0, 3, 4))
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, (2, 1, 0, 3, 4))
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_5d_tiled_swap(device, dtype):
    torch.manual_seed(2005)
    shape = (10, 10, 10, 100, 100)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, (2, 1, 0, 4, 3))
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, (2, 1, 0, 4, 3))
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize(
    "shape", [[1, 1, 32, 32], [2, 2, 32, 32], [32, 32, 32, 32], [1, 1, 64, 64], [2, 2, 64, 64], [32, 32, 64, 64]]
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_4d_cn(device, shape, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, (1, 0, 2, 3))
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, (1, 0, 2, 3))
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize(
    "shape", [[1, 1, 32, 32], [2, 2, 32, 32], [32, 32, 32, 32], [1, 1, 64, 64], [2, 2, 64, 64], [32, 32, 64, 64]]
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32])
def test_permute_4d_wh(device, shape, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, (0, 1, 3, 2))
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, (0, 1, 3, 2))
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize(
    "shape", [[1, 1, 32, 32], [2, 2, 32, 32], [32, 32, 32, 32], [1, 1, 64, 64], [2, 2, 64, 64], [32, 32, 64, 64]]
)
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.int32,
    ],
)
def test_permute_4d_cnwh(device, shape, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, (1, 0, 3, 2))
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, (1, 0, 3, 2))
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("shape", [[2, 2, 2, 2, 2, 2, 32, 32]])
@pytest.mark.parametrize("dims", [(5, 4, 3, 2, 1, 0, 7, 6), (5, 4, 3, 2, 1, 0, 6, 7)])
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.int32,
    ],
)
def test_permute_8d_swapped(device, shape, dims, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, dims)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, dims)
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("shape", [[1, 1, 32, 32]])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_identity(device, shape, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.permute(input_tensor, (0, 1, 2, 3))
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, (0, 1, 2, 3))
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("shape", [[2, 2, 67, 67, 65]])
@pytest.mark.parametrize("perm", [(0, 1, 3, 2, 4)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
def test_permute_5d_xh_pad(device, shape, perm, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


def generate_fixed_w_permutations(N):
    perms_Nd = generate_permutations(N - 1)
    for perm in perms_Nd:
        yield perm + (N - 1,)


@pytest.mark.parametrize("shape", [[7, 7, 7, 33, 33]])
@pytest.mark.parametrize("perm", generate_fixed_w_permutations(5))
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
def test_permutations_5d_fixed_w(device, shape, perm, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("shape", [[1, 9, 91, 7, 9]])
@pytest.mark.parametrize("perm", [[0, 3, 4, 1, 2]])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_permute_adversarial(device, shape, perm, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize(
    "shape", [[1, 1, 32, 32], [2, 2, 32, 32], [1, 1, 64, 64], [2, 2, 64, 64], [32, 32, 32, 32], [32, 32, 64, 64]]
)
@pytest.mark.parametrize("perm", generate_fixed_w_permutations(4))
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32])
def test_permute_4d_fixed_w(device, shape, perm, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


def generate_fixed_no_dim0_dim1_transpose_permutations(N, dim0, dim1):
    perms_Nd = generate_permutations(N)
    for perm in perms_Nd:
        if perm[dim0] != dim1:
            yield perm


@pytest.mark.parametrize("shape", [[7, 7, 7, 17, 17]])
@pytest.mark.parametrize("perm", [[0, 1, 4, 3, 2]])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("pad_value", [35.0, float("-inf"), 0.0])
def test_permute_5d_yw_padded(device, shape, perm, dtype, pad_value):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    ttnn_output = ttnn.permute(input_tensor, perm, pad_value=pad_value)
    output_tensor = ttnn.to_torch(ttnn_output)
    torch_output = torch.permute(torch_tensor, perm)

    assert_equal(torch_output, output_tensor)

    if pad_value != 0.0:
        logical_shape = torch_output.shape
        output_padded = ttnn.from_device(ttnn_output).to_torch()
        padded_shape = output_padded.shape
        num_padded_values = torch.prod(torch.tensor(padded_shape)) - torch.prod(torch.tensor(logical_shape))
        assert torch.sum(output_padded == pad_value) == num_padded_values


@pytest.mark.parametrize("shape", [[33, 1, 17, 33, 33]])
@pytest.mark.parametrize("perm", generate_fixed_no_dim0_dim1_transpose_permutations(5, 4, 3))
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.int32,
    ],
)
def test_permute_5d_yw_permutations(device, shape, perm, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("shape", [[1, 1, 32, 32], [1, 1, 128, 128], [32, 32, 32, 32], [96, 96, 96, 96]])
@pytest.mark.parametrize("perm", [[0, 3, 2, 1], [3, 1, 2, 0], [1, 3, 2, 0], [3, 0, 2, 1]])
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.uint32,
    ],
)
def test_permute_4d_yw_permutations(device, shape, perm, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("shape", [[1, 1, 32, 32], [1, 1, 128, 128], [32, 32, 32, 32], [96, 96, 96, 96]])
@pytest.mark.parametrize("perm", [[2, 3, 0, 1], [3, 2, 1, 0], [2, 3, 1, 0], [3, 2, 0, 1]])
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.uint32,
    ],
)
def test_permute_4d_whyx_permutations(device, shape, perm, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("shape", [[1, 1, 32, 32], [1, 1, 128, 128], [32, 32, 32, 32], [96, 96, 96, 96]])
@pytest.mark.parametrize("perm", [[0, 2, 3, 1], [0, 3, 1, 2], [1, 2, 3, 0], [2, 1, 3, 0], [2, 0, 3, 1]])
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.int32,
    ],
)
def test_permute_4d_other_permutations(device, shape, perm, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    output_tensor = ttnn.permute(input_tensor, perm)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("shape", [[33, 1, 17, 33, 33]])
@pytest.mark.parametrize("perm", [[0, 1, 4, 2, 3], [0, 4, 1, 2, 3], [2, 4, 1, 0, 3], [4, 2, 1, 0, 3]])
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.int32,
    ],
)
def test_permute_5d_wyh(device, shape, perm, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    output_tensor = ttnn.permute(input_tensor, perm, pad_value=0.0)
    output_tensor = ttnn.to_torch(output_tensor)
    torch_output = torch.permute(torch_tensor, perm)
    assert_equal(torch_output, output_tensor)


@pytest.mark.parametrize("shape", [[1, 1, 32, 64], [2, 3, 32, 32], [1, 1, 64, 96], [1, 8, 96, 32]])
def test_transpose_wh_tiled_uint32(device, shape):
    # ttnn.transpose(-2,-1) on TILE_LAYOUT → prim::TransposeWH → transpose_wh_program_factory
    # compute/transpose_wh.cpp → transpose_tile() → MOVD2B dest_32b_lo=1
    # Unlike ttnn.permute({0,1,3,2}), ttnn.transpose dispatches to transpose_wh_program_factory
    # directly (not permute_tiled_program_factory), so a dedicated test is needed.
    torch.manual_seed(2005)
    t = random_torch_tensor(ttnn.uint32, shape)
    tt = ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.uint32, device=device)
    out = ttnn.transpose(tt, -2, -1)
    assert_equal(t.permute(0, 1, 3, 2), ttnn.to_torch(out))


# Output (n, n, 1, 5) tile-pads to (n, n, 32, 32): exactly 2^32 elements at n=2048.
# The element count is dtype independent: bfloat16 (~8.6 GB output) fits Wormhole n150, fp32 (~16 GB) needs Blackhole.
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(ttnn.bfloat16, id="bfloat16"),
        pytest.param(ttnn.float32, id="float32", marks=run_for_blackhole("needs ~16 GB DRAM for 2^32 padded elements")),
    ],
)
@pytest.mark.parametrize("n", [2047, 2048])
def test_permute_tiled_padded_volume_uint32_overflow(device, n, dtype):
    torch.manual_seed(0)
    x = torch.randn(n, 5, n, 1)
    if dtype == ttnn.bfloat16:
        x = x.to(torch.bfloat16)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    y = ttnn.to_torch(ttnn.permute(t, [2, 0, 3, 1]))
    assert torch.equal(y, x.permute(2, 0, 3, 1))


# TODO: Fix sharded permute bugs for width and block shard strategies
@pytest.mark.parametrize("shape", [[16, 8, 224, 224]])
@pytest.mark.parametrize("perm", [[0, 2, 3, 1], [0, 3, 2, 1], [1, 2, 3, 0], [1, 3, 2, 0]])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("input_sharding", [None, ttnn.ShardStrategy.HEIGHT])
@pytest.mark.parametrize("output_sharding", [ttnn.ShardStrategy.HEIGHT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
def test_permute_sharded(device, shape, perm, dtype, layout, input_sharding, output_sharding):
    torch.manual_seed(2005)
    if input_sharding is None and output_sharding is None:
        pytest.skip("both sharding strategies are None")

    output_shape = [shape[dim] for dim in perm]
    if input_sharding:
        input_shard_memory_config = ttnn.create_sharded_memory_config(
            shape, core_grid=ttnn.CoreGrid(x=8, y=8), strategy=input_sharding
        )
    else:
        input_shard_memory_config = ttnn.DRAM_MEMORY_CONFIG

    if output_sharding:
        output_shard_memory_config = ttnn.create_sharded_memory_config(
            output_shape, core_grid=ttnn.CoreGrid(x=8, y=8), strategy=output_sharding
        )
    else:
        output_shard_memory_config = ttnn.DRAM_MEMORY_CONFIG

    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(
        torch_tensor, layout=layout, dtype=dtype, device=device, memory_config=input_shard_memory_config
    )
    output_tensor = ttnn.permute(input_tensor, perm, memory_config=output_shard_memory_config)

    output_tensor = ttnn.from_device(output_tensor).to(ttnn.ROW_MAJOR_LAYOUT).to_torch()
    torch_output = torch.permute(torch_tensor, perm)

    assert_equal(torch_output, output_tensor)


# =============================================================================
# Program-cache regression tests for ttnn.permute (PermuteDeviceOperation)
#
# Pin the program-cache keying granularity so it can be verified BEFORE and AFTER
# removing PermuteDeviceOperation::compute_program_hash and falling back to the
# framework default hash. The default hashes the full operation_attributes (dims,
# output_mem_config, pad_value) plus each input tensor's TensorSpec (logical_shape
# + tensor_layout), so it must produce exactly the same number of cache entries:
#   - Same config -> reuse (1 entry). Different data alone must NOT re-key.
#   - Different dims / shape / dtype -> distinct entries.
#   - Two permutations selecting DIFFERENT program factories -> distinct entries,
#     even though the default hash does NOT fold factory.index() (the custom hash
#     did): select_program_factory is a pure function of dims + layout, which the
#     default already hashes.
# =============================================================================


@pytest.fixture
def isolate_program_cache(device):
    """Ensure each test starts with an empty program cache and cleans up after."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    yield
    device.disable_and_clear_program_cache()


def run_permute(device, shape, dims, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, seed=0):
    """Run ttnn.permute inside the cache counter; return (torch_ref, tt_out)."""
    torch.manual_seed(seed)
    torch_input = torch.rand(shape, dtype=torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)
    torch_ref = torch.permute(torch_input, dims)

    tt_input = ttnn.from_torch(torch_input, layout=layout, dtype=dtype, device=device)
    with device.cache_entries_counter.measure():
        tt_out = ttnn.permute(tt_input, dims)
    tt_out = ttnn.to_torch(tt_out)
    return torch_ref, tt_out


# =============================================================================
# Cache reuse (fields correctly NOT keyed)
# =============================================================================


def test_permute_cache_reuse_same_config(device, isolate_program_cache):
    """Same shape/dims/dtype run twice with different data -> 1 entry, different outputs."""
    shape = (1, 1, 32, 64)
    dims = (0, 1, 3, 2)

    ref1, out1 = run_permute(device, shape, dims, seed=0)
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_permute(device, shape, dims, seed=42)
    assert_with_pcc(ref2, out2, 0.9999)

    assert device.cache_entries_counter.total == 1
    assert not torch.equal(out1, out2)


# =============================================================================
# Cache miss (fields correctly keyed)
# =============================================================================


def test_permute_cache_miss_different_dims(device, isolate_program_cache):
    """Different permutations (different program factories) -> 2 entries.

    (0,1,3,2) selects MultiCoreTileInvariant; (0,2,1,3) selects
    MultiCoreTileRowInvariant. Distinct despite no factory.index() in the hash.
    """
    shape = (1, 1, 32, 64)

    ref1, out1 = run_permute(device, shape, (0, 1, 3, 2))
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_permute(device, shape, (0, 2, 1, 3))
    assert_with_pcc(ref2, out2, 0.9999)

    assert device.cache_entries_counter.total == 2


def test_permute_cache_miss_different_shape(device, isolate_program_cache):
    """Same dims, different input shape -> 2 entries."""
    dims = (0, 1, 3, 2)

    ref1, out1 = run_permute(device, (1, 1, 32, 64), dims)
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_permute(device, (1, 1, 64, 96), dims)
    assert_with_pcc(ref2, out2, 0.9999)

    assert device.cache_entries_counter.total == 2


def test_permute_cache_miss_different_dtype(device, isolate_program_cache):
    """Same dims/shape, different dtype -> 2 entries."""
    shape = (1, 1, 32, 64)
    dims = (0, 1, 3, 2)

    ref1, out1 = run_permute(device, shape, dims, dtype=ttnn.bfloat16)
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_permute(device, shape, dims, dtype=ttnn.float32)
    assert_with_pcc(ref2, out2, 0.9999)

    assert device.cache_entries_counter.total == 2


def test_permute_cache_miss_different_factory_row_major(device, isolate_program_cache):
    """Row-major permutations selecting different factories -> 2 entries.

    (1,0,2,3) keeps the last dim (MultiCoreRowInvariant); (0,1,3,2) moves it
    (MultiCoreBlockedGeneric). The default hash distinguishes them via dims.
    """
    shape = (2, 3, 32, 64)

    ref1, out1 = run_permute(device, shape, (1, 0, 2, 3), layout=ttnn.ROW_MAJOR_LAYOUT)
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_permute(device, shape, (0, 1, 3, 2), layout=ttnn.ROW_MAJOR_LAYOUT)
    assert_with_pcc(ref2, out2, 0.9999)

    assert device.cache_entries_counter.total == 2


@pytest.mark.parametrize(
    "orientation",
    [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR],
    ids=["row_major", "col_major"],
)
@pytest.mark.parametrize(
    "origin, grid_dims",
    [
        ((0, 0), (2, 2)),
        ((1, 1), (2, 2)),
        ((2, 0), (1, 4)),
        ((0, 2), (4, 1)),
        ((1, 2), (2, 4)),
        ((3, 0), (1, 1)),
    ],
    ids=["origin_2x2", "off11_2x2", "off20_1x4", "off02_4x1", "off12_2x4", "off30_1x1"],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bfloat16", "float32"])
def test_transpose_wh_height_sharded_offset_shard_grid(device, dtype, origin, grid_dims, orientation):
    device_grid = device.compute_with_storage_grid_size()
    if origin[0] + grid_dims[0] > device_grid.x or origin[1] + grid_dims[1] > device_grid.y:
        pytest.skip("shard grid does not fit the device compute grid")

    torch.manual_seed(0)
    num_cores = grid_dims[0] * grid_dims[1]
    shard_shape = [32, 64]
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    torch_input = torch.rand((num_cores, 1, 32, 64), dtype=torch_dtype)

    start = ttnn.CoreCoord(origin[0], origin[1])
    end = ttnn.CoreCoord(origin[0] + grid_dims[0] - 1, origin[1] + grid_dims[1] - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(start, end)})
    mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, shard_shape, orientation),
    )
    tt_input = ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
    )
    tt_output = ttnn.transpose(tt_input, -2, -1)
    result = ttnn.to_torch(ttnn.to_memory_config(tt_output, ttnn.DRAM_MEMORY_CONFIG))

    assert_with_pcc(torch_input.transpose(-2, -1).float(), result.float(), 0.9999)


@pytest.mark.parametrize("shape", [(1, 16, 160, 400), (1, 16, 64, 96), (1, 48, 40, 72), (2, 24, 20, 33)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
@pytest.mark.parametrize("memory_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG])
def test_permute_row_major_channels_last_exact(device, shape, dtype, memory_config):
    torch.manual_seed(0)
    torch_input = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    output_tensor = ttnn.permute(input_tensor, (0, 2, 3, 1))
    assert_equal(torch.permute(torch_input, (0, 2, 3, 1)), ttnn.to_torch(output_tensor))


def _height_sharded_l1(shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )


# A zero-height height-sharded input took `% 0` while choosing the transpose factory and `Hts / Ht` in it.
def test_transpose_empty_height_sharded(device, expect_error):
    x = ttnn.from_torch(
        torch.zeros(1, 1, 0, 32).bfloat16(),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_height_sharded_l1((32, 32)),
    )
    with expect_error(RuntimeError, "Sharded WH transpose requires non-zero H and W"):
        ttnn.transpose(x, -2, -1)


# A sharded output config on an interleaved input reaches the same sharded-transpose shape math.
def test_transpose_empty_to_sharded_output(device, expect_error):
    x = ttnn.from_torch(torch.zeros(1, 1, 0, 32).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (32, 32), ttnn.ShardOrientation.ROW_MAJOR),
    )
    with expect_error(RuntimeError, "Sharded WH transpose requires non-zero H and W"):
        ttnn.transpose(x, -2, -1, memory_config=mem)


# transpose(1, 2) on interleaved TILE bfloat16 / float32 with C >= 32 moves whole tiles (untilize a 32-channel row of
# tiles, tilize each line); the generic path below one channel tile moves face lines. Both must be exact and fill the
# channel rows past C with pad_value.
@pytest.mark.parametrize(
    "shape",
    [[1, 32, 32, 32], [1, 64, 64, 64], [2, 96, 40, 72], [1, 48, 33, 32], [3, 40, 100, 64], [1, 16, 64, 64]],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("pad_value", [0.0, 7.0])
def test_transpose_hc_tiled_exact(device, shape, dtype, pad_value):
    torch.manual_seed(0)
    torch_input = random_torch_tensor(dtype, shape)
    torch_output = torch_input.transpose(1, 2)

    tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    tt_output = ttnn.transpose(tt_input, 1, 2, pad_value=pad_value)

    assert list(tt_output.shape) == list(torch_output.shape)
    assert torch.equal(ttnn.to_torch(tt_output), torch_output)

    C, W = shape[1], shape[3]
    padded = ttnn.from_device(tt_output).to_torch_with_padded_shape()
    if C % 32 != 0:
        assert torch.all(padded[:, :, C:, :W] == pad_value)


@pytest.mark.parametrize("shape", [[1, 32, 32, 32], [2, 64, 40, 72], [1, 48, 33, 100], [1, 16, 64, 64]])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_permute_nchw_to_nhwc_tiled_exact(device, shape, dtype):
    torch.manual_seed(0)
    torch_input = random_torch_tensor(dtype, shape)
    torch_output = torch.permute(torch_input, (0, 2, 3, 1))

    tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device)
    tt_output = ttnn.permute(tt_input, (0, 2, 3, 1))

    assert list(tt_output.shape) == list(torch_output.shape)
    assert torch.equal(ttnn.to_torch(tt_output), torch_output)


@pytest.mark.parametrize(
    "channels, dtype, expected_programs", [(64, ttnn.float32, 2), (16, ttnn.float32, 1), (64, ttnn.bfloat16, 1)]
)
def test_permute_nchw_to_nhwc_tiled_route(device, isolate_program_cache, channels, dtype, expected_programs):
    shape = (1, channels, 64, 64)
    ref, out = run_permute(device, shape, (0, 2, 3, 1), dtype=dtype)
    assert torch.equal(out, ref)
    assert device.cache_entries_counter.total == expected_programs


_BLOCK_FLOATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)


def _docstring_pad_value_dtypes():
    """Dtypes the ``pad_value`` line of the ttnn.permute docstring says it fills."""
    line = next(line for line in ttnn.permute.__doc__.splitlines() if line.strip().startswith("pad_value ("))
    return {getattr(ttnn.DataType, name) for name in re.findall(r"``(\w+)``", line)}


@pytest.mark.parametrize("dims", [(2, 1, 0, 3), (0, 2, 3, 1)])
def test_permute_bfloat4_round_trip(device, dims):
    """bfloat4_b permutes that reach the primitive go through bfloat16 and come back as bfloat4_b."""
    input_tensor = ttnn.from_torch(
        one_exponent_input((2, 3, 32, 64)),
        dtype=ttnn.bfloat4_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    expected = ttnn.to_torch(input_tensor).permute(dims).contiguous()
    output_tensor = ttnn.permute(input_tensor, dims, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert output_tensor.dtype == ttnn.bfloat4_b, f"Unexpected dtype: {output_tensor.dtype}"
    output = ttnn.to_torch(output_tensor)
    assert output.shape == expected.shape, f"Expected {expected.shape}, got {output.shape}"
    assert_equal(expected, output)


@pytest.mark.parametrize("output_memory_config", [ttnn.L1_MEMORY_CONFIG, None], ids=["l1_output", "default_output"])
@pytest.mark.parametrize(
    "dims",
    [(2, 0, 1, 3), (3, 0, 1, 2), (1, 2, 0, 3), (2, 3, 1, 0), (1, 0, 2, 3), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2)],
)
@pytest.mark.parametrize(
    "strategy, core_grid",
    [
        (ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=1, x=4)),
        (ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=1, x=2)),
        (ttnn.ShardStrategy.BLOCK, ttnn.CoreGrid(y=2, x=2)),
    ],
    ids=["height", "width", "block"],
)
@pytest.mark.parametrize("dtype", _BLOCK_FLOATS)
def test_permute_sharded_block_float(device, dtype, strategy, core_grid, dims, output_memory_config):
    """Sharded bfloat8_b / bfloat4_b permute (#67720)."""
    shape = (4, 1, 64, 64)
    sharded = ttnn.create_sharded_memory_config(shape=shape, core_grid=core_grid, strategy=strategy)
    input_tensor = ttnn.from_torch(
        convertible_input(shape, dtype, dtype),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=sharded,
    )
    expected = ttnn.to_torch(input_tensor).permute(dims).contiguous()
    if output_memory_config is None:
        if dims == (2, 3, 1, 0):
            pytest.skip("The padded sharded output of this permute needs 8 MB of L1 per core, for any dtype")
        output_tensor = ttnn.permute(input_tensor, dims)
        bfloat16_output = ttnn.permute(ttnn.typecast(input_tensor, ttnn.bfloat16), dims)
        assert output_tensor.memory_config() == bfloat16_output.memory_config()
    else:
        output_tensor = ttnn.permute(input_tensor, dims, memory_config=output_memory_config)
    assert output_tensor.dtype == dtype, f"Unexpected dtype: {output_tensor.dtype}"
    output = ttnn.to_torch(output_tensor)
    assert output.shape == expected.shape, f"Expected {expected.shape}, got {output.shape}"
    assert_equal(expected, output)


def _height_sharded_on_four_cores(buffer_type):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        buffer_type,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            (64, 64),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


@pytest.mark.parametrize("dims", [(1, 2, 3, 0), (1, 2, 0, 3), (0, 2, 1, 3)])
@pytest.mark.parametrize("dtype", _BLOCK_FLOATS)
def test_permute_sharded_block_float_unaligned_width(device, dtype, dims, expect_error):
    """A last dim that is not a multiple of 16 makes the conversion back from bfloat16 zero the tile padding first.
    The primitive path converts in DRAM, so it works with a sharded output. The HC transpose converts on the sharded
    tensor and hits the Memory Support limit in the ttnn.permute docstring, while an interleaved output works."""
    shape = (4, 1, 64, 50)
    input_tensor = ttnn.from_torch(
        convertible_input(shape, dtype, dtype),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_height_sharded_on_four_cores(ttnn.BufferType.L1),
    )
    expected = ttnn.to_torch(input_tensor).permute(dims).contiguous()
    if dims == (0, 2, 1, 3):
        with expect_error(RuntimeError, "N_slices > 1 not yet supported"):
            ttnn.permute(input_tensor, dims)
        output = ttnn.permute(input_tensor, dims, memory_config=ttnn.L1_MEMORY_CONFIG)
    else:
        output = ttnn.permute(input_tensor, dims)
        bfloat16_output = ttnn.permute(ttnn.typecast(input_tensor, ttnn.bfloat16), dims)
        assert output.memory_config() == bfloat16_output.memory_config()
    assert output.dtype == dtype, f"Unexpected dtype: {output.dtype}"
    assert_equal(expected, ttnn.to_torch(output))


@pytest.mark.parametrize("output_memory_config", [ttnn.L1_MEMORY_CONFIG, None], ids=["l1_output", "default_output"])
@pytest.mark.parametrize("dims", [(2, 0, 1, 3), (1, 2, 3, 0)])
@pytest.mark.parametrize("dtype", _BLOCK_FLOATS)
def test_permute_dram_sharded_block_float(device, dtype, dims, output_memory_config):
    """A DRAM-sharded bfloat8_b / bfloat4_b input on the primitive path."""
    shape = (4, 1, 64, 64)
    input_tensor = ttnn.from_torch(
        convertible_input(shape, dtype, dtype),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_height_sharded_on_four_cores(ttnn.BufferType.DRAM),
    )
    expected = ttnn.to_torch(input_tensor).permute(dims).contiguous()
    if output_memory_config is None:
        output = ttnn.permute(input_tensor, dims)
        bfloat16_output = ttnn.permute(ttnn.typecast(input_tensor, ttnn.bfloat16), dims)
        assert output.memory_config() == bfloat16_output.memory_config()
    else:
        output = ttnn.permute(input_tensor, dims, memory_config=output_memory_config)
    assert output.dtype == dtype, f"Unexpected dtype: {output.dtype}"
    assert_equal(expected, ttnn.to_torch(output))


@pytest.mark.parametrize("sharded_input", [False, True], ids=["interleaved", "sharded"])
@pytest.mark.parametrize("dtype", _BLOCK_FLOATS)
def test_permute_block_float_swap_nc_and_wh_unaligned_width(device, dtype, sharded_input):
    """(1, 0, 3, 2) on a width that is not a multiple of 32 pads the output, which block floats must handle."""
    shape = (4, 1, 64, 50)
    memory_config = ttnn.DRAM_MEMORY_CONFIG
    if sharded_input:
        memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
                (64, 64),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
    input_tensor = ttnn.from_torch(
        convertible_input(shape, dtype, dtype),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    expected = ttnn.to_torch(input_tensor).permute(1, 0, 3, 2).contiguous()
    output_tensor = ttnn.permute(input_tensor, (1, 0, 3, 2), memory_config=ttnn.L1_MEMORY_CONFIG)
    assert output_tensor.dtype == dtype, f"Unexpected dtype: {output_tensor.dtype}"
    assert_equal(expected, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.permute))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.permute))
def test_permute_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every dtype, layout and interleaved buffer type the ttnn.permute docstring lists.

    Each one also permutes with negative dims and with a permutation that moves the last dimension, and checks
    ``pad_value``: a TILE output fills the tile padding the permute exposes for the dtypes the docstring's
    ``pad_value`` line names, and a ROW_MAJOR output has no padding.
    """
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input((2, 3, 32, 64), dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    # (0, 2, 1, 3) keeps the last dimension in place, so block-float values come back unchanged.
    expected = ttnn.to_torch(input_tensor).permute(0, 2, 1, 3)
    output = ttnn.permute(input_tensor, (0, 2, 1, 3), memory_config=memory_config)

    assert output.dtype == dtype
    assert output.layout == layout
    assert output.memory_config().buffer_type == buffer_type
    assert_exact(expected, ttnn.to_torch(output))

    assert_exact(expected, ttnn.to_torch(ttnn.permute(input_tensor, (0, -2, 1, -1), memory_config=memory_config)))

    # The output's second-to-last dim is 3, so a TILE output has 29 rows of tile padding to fill.
    output = ttnn.permute(input_tensor, (0, 2, 1, 3), memory_config=memory_config, pad_value=7.0)
    assert_exact(expected, ttnn.to_torch(output))
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        assert list(output.padded_shape) == list(output.shape)
    elif dtype in _docstring_pad_value_dtypes():
        padded = ttnn.from_device(output).to_torch_with_padded_shape()
        assert torch.all(padded[..., 3:, :] == 7)

    # (0, 1, 3, 2) moves the last dimension, so values move into new blocks: block floats get values with one exponent.
    # Quasar keeps BFLOAT16 on SrcA there, so its BFLOAT16 input leaves out NaN and its zeros are compared by value.
    quasar_bfloat16 = dtype == ttnn.bfloat16 and is_quasar()
    if dtype in _BLOCK_FLOATS:
        x = one_exponent_input((2, 3, 32, 64))
    else:
        x = full_range_input((2, 3, 32, 64), dtype, nan=not quasar_bfloat16)
    input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    output = ttnn.permute(input_tensor, (0, 1, 3, 2), memory_config=memory_config)
    expected = ttnn.to_torch(input_tensor).permute(0, 1, 3, 2)
    assert_exact(expected, ttnn.to_torch(output), signed_zeros=not quasar_bfloat16)


# Row-major tensors whose rows span several shards, with a shard row that is not a multiple of the buffer alignment
# (L1: 16 B; DRAM: 32 B on Wormhole, 64 B on Blackhole). The sharded reads and writes cannot split such rows, so
# permute stages these tensors through interleaved memory.
def _width_shards(buffer_type, num_shards, shard_shape):
    # Shards in rows of 8 cores, or on DRAM banks 0 .. num_shards - 1.
    if buffer_type == ttnn.BufferType.L1 and num_shards > 8:
        cores = _core_grid(((0, 0), (7, num_shards // 8 - 1)))
    else:
        cores = _core_grid(((0, 0), (num_shards - 1, 0)))
    spec = ttnn.ShardSpec(cores, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, buffer_type, spec)


def _assert_subaligned_nd_rows(memory_config):
    # The case only covers the staging if the derived output's ND shard rows are not 16-byte aligned.
    nd_spec = memory_config.nd_shard_spec
    assert nd_spec is not None and (nd_spec.shard_shape[-1] * 2) % 16 != 0, memory_config


def test_permute_rm_nd_sharded_subaligned_output_rows(device):
    x = _ramp_bf16([1, 1, 24, 160])
    config = _nd_shards([1, 1, 2, 80], _core_grid(((0, 0), (6, 5)), ((0, 6), (5, 6))))
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=config)

    output = ttnn.permute(t, [0, 1, 3, 2])

    _assert_subaligned_nd_rows(output.memory_config())
    assert_equal(x.permute(0, 1, 3, 2), ttnn.to_torch(output))


def test_permute_rm_nd_height_input_subaligned_output_rows(device):
    # The ND input is HEIGHT sharding ([2, 8] shards of 8-value rows); permute reindexes its ND shard shape into
    # [8, 2] shards of the output, whose 4-byte rows are split.
    x = _ramp_bf16([1, 1, 4, 8])
    t = ttnn.from_torch(
        x,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_nd_shards([1, 1, 2, 8], _core_grid(((0, 0), (1, 0)))),
    )

    output = ttnn.permute(t, (1, 0, 3, 2), memory_config=t.memory_config())

    _assert_subaligned_nd_rows(output.memory_config())
    assert_equal(x.permute(1, 0, 3, 2), ttnn.to_torch(output))


def test_permute_rm_width_sharded_subaligned_input(device):
    x = _ramp_bf16([2, 2, 32, 64])
    t = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=_width_shards(ttnn.BufferType.L1, 16, [128, 4])
    )

    output = ttnn.permute(t, (2, 0, 1, 3))

    assert_equal(x.permute(2, 0, 1, 3), ttnn.to_torch(output))


def test_permute_rm_subaligned_input_into_aligned_width_shards(device):
    # The input moves to interleaved memory; the output keeps its sharded config, with aligned 32-byte shard rows.
    x = _ramp_bf16([1, 2, 32, 64])
    t = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=_width_shards(ttnn.BufferType.L1, 16, [64, 4])
    )
    out_config = _width_shards(ttnn.BufferType.L1, 4, [64, 16])

    output = ttnn.permute(t, (1, 0, 2, 3), memory_config=out_config)

    assert output.memory_config() == out_config
    assert_equal(x.permute(1, 0, 2, 3), ttnn.to_torch(output))


@pytest.mark.parametrize("buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM], ids=["l1", "dram"])
def test_permute_rm_into_width_shards_with_subaligned_rows(device, buffer_type):
    # 8-byte L1 shard rows, or DRAM shard rows that are 16-byte multiples but not multiples of the DRAM alignment.
    # ttnn.permute used to reject the L1 config before the device operation could stage it.
    if buffer_type == ttnn.BufferType.L1:
        x, dims = _ramp_bf16([1, 2, 32, 64]), (1, 0, 2, 3)
        out_config = _width_shards(ttnn.BufferType.L1, 16, [64, 4])
    else:
        e = 8 if device.arch() == ttnn.device.Arch.WORMHOLE_B0 else 16
        x, dims = _ramp_bf16([1, 1, 64, 33]).permute(3, 0, 1, 2).contiguous(), (1, 2, 3, 0)
        out_config = _width_shards(ttnn.BufferType.DRAM, -(-33 // e), [64, e])
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    output = ttnn.permute(t, dims, memory_config=out_config)

    assert output.memory_config() == out_config
    assert_equal(x.permute(*dims), ttnn.to_torch(output))


def test_permute_rm_into_height_shards_with_unaligned_rows(device):
    # A HEIGHT-sharded output never splits a row, so 8-byte rows are fine; ttnn.permute used to reject them.
    config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_core_grid(((0, 0), (3, 0))), [16, 4], ttnn.ShardOrientation.ROW_MAJOR),
    )
    x = _ramp_bf16([1, 2, 32, 4])
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    output = ttnn.permute(t, (1, 0, 2, 3), memory_config=config)

    assert output.memory_config() == config
    assert_equal(x.permute(1, 0, 2, 3), ttnn.to_torch(output))


def _quasar_bfloat16(dtype):
    """Quasar keeps BFLOAT16 on SrcA in these kernels, which loses NaN and -0.0 (#67719)."""
    return dtype == ttnn.bfloat16 and is_quasar()


# ROW_MAJOR block shards one row high on two or more shard columns: transpose stages them through interleaved memory
# (#67023).
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("shard_cols", [2, 4])
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("shard_h", [1, 2], ids=["one_row_shard", "two_row_shard"])
def test_transpose_wh_rm_into_block_shard_rows(device, shard_h, rows, shard_cols, dtype):
    special = not _quasar_bfloat16(dtype)
    out_rows = rows * shard_h
    x = full_range_input([1, 1, 16 * shard_cols, out_rows], dtype, nan=special)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output = ttnn.transpose(t, -2, -1, memory_config=block_shards((shard_h, 16), rows, shard_cols))

    assert_exact(x.transpose(-2, -1), ttnn.to_torch(output), signed_zeros=special)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
def test_transpose_wh_rm_into_folded_nd_shard_rows(device, dtype):
    special = not _quasar_bfloat16(dtype)
    # [1, 1, 1, 16] ND shards of 64-wide rows fold the same way as a one-row BLOCK shard.
    config = contiguous_1d_shards([1, 1, 1, 16], num_cores=4)
    x = full_range_input([1, 1, 64, 16], dtype, nan=special)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output = ttnn.transpose(t, -2, -1, memory_config=config)

    assert output.memory_config() == config, "transpose changed the requested output configuration"
    assert_exact(x.transpose(-2, -1), ttnn.to_torch(output), signed_zeros=special)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
def test_permute_rm_from_folded_nd_shard_rows(device, dtype):
    special = not _quasar_bfloat16(dtype)
    x = full_range_input([1, 1, 16, 64], dtype, nan=special)
    t = ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 1, 16], num_cores=4),
    )

    output = ttnn.permute(t, (0, 1, 3, 2), memory_config=ttnn.DRAM_MEMORY_CONFIG)

    assert_exact(x.permute(0, 1, 3, 2), ttnn.to_torch(output), signed_zeros=special)


# ROW_MAJOR ND shards that don't divide the tensor leave padded rows or columns in the input; with more than one
# batch the transposed output must not inherit them. A sharded (0, 1, 3, 2) permute is decomposed into
# ttnn::transpose, so the "permute" case runs the transpose path. This is the smoke subset; the full matrix is in
# tests/ttnn/nightly/unit_tests/operations/data_movement/test_permute_rm_ragged_nd_shards.py.
@pytest.mark.parametrize("op", ["transpose", "permute"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("out_config", [None], ids=["default"])
@pytest.mark.parametrize(
    "shape, shard_shape, grid",
    [
        ([2, 1, 64, 50], [1, 1, 64, 16], ((0, 0), (0, 0))),
        ([2, 2, 70, 50], [1, 1, 8, 50], ((0, 0), (0, 0))),
        ([2, 2, 70, 50], [1, 1, 8, 16], ((0, 0), (2, 1))),
        ([2, 2, 64, 48], [1, 1, 64, 16], ((0, 0), (0, 0))),
    ],
    ids=["w_ragged", "h_ragged_full_width", "both_ragged_grid", "even"],
)
def test_transpose_permute_rm_ragged_nd_shards(device, op, dtype, out_config, shape, shard_shape, grid):
    run_ragged_nd_shard_transpose(device, op, dtype, out_config, shape, shard_shape, grid)


# Sharded permutes that ttnn::permute does not decompose into transposes reach prim::permute, whose readers and
# writers use noc_async_*_sharded and so depend on the same staging gate.
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("out_config", [None], ids=["default"])
@pytest.mark.parametrize("dims", [(1, 0, 3, 2), (2, 1, 0, 3), (3, 2, 1, 0)])
@pytest.mark.parametrize(
    "shape, shard_shape, grid",
    [([2, 2, 70, 50], [1, 1, 8, 50], ((0, 0), (0, 0)))],
    ids=["h_ragged_full_width"],
)
def test_permute_rm_ragged_nd_shards_prim_path(device, dims, dtype, out_config, shape, shard_shape, grid):
    run_prim_path_permute(device, dims, dtype, out_config, shape, shard_shape, grid)


# A legacy HEIGHT_SHARDED input whose rows are padded to the shard width, with an output shard whose height divides
# the logical output height, must not take the native sharded RM factory: its reader steps by logical row bytes.
@pytest.mark.parametrize("op, dtype", [("transpose", ttnn.bfloat16)])
@pytest.mark.parametrize("explicit_output_shard", [True, False], ids=["output_shard", "default_output"])
@pytest.mark.parametrize("shape, in_shard, out_shard", [([2, 1, 64, 48], [128, 64], [96, 64])], ids=["b2_h64"])
def test_transpose_rm_padded_width_height_sharded(device, op, dtype, shape, in_shard, out_shard, explicit_output_shard):
    run_padded_width_height_sharded(device, op, dtype, shape, in_shard, out_shard, explicit_output_shard)


# The output, not the input, is the ragged ND tensor.
def test_transpose_rm_interleaved_to_ragged_nd_output(device):
    shape = [2, 2, 70, 50]
    x = (torch.arange(torch.Size(shape).numel()) % 97).reshape(shape).to(torch.int32)
    t = ttnn.from_torch(x, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    out_config = _nd_shards([1, 1, 50, 8], _core_grid(((0, 0), (0, 0))))
    output = ttnn.transpose(t, -2, -1, memory_config=out_config)

    assert_equal(x.transpose(-2, -1), ttnn.to_torch(output))
    assert_output_memory_config(output, out_config)


# Permutations that reach each compute kernel of permute.
# Tile routing (interleaved): the last-two swap (0,1,3,2) goes to ttnn::transpose, which reaches
# TransposeWHProgramFactory; the other tile cases reach prim::permute.
#   (0,3,1,2) moves one tile dim, so it selects MultiCoreTileRowInvariant with its transpose_wh compute kernel.
#   (3,2,1,0) moves both, so it selects MultiCoreTiledGeneric (transpose_xw_tiled compute kernel).
#   A rank 5 last-two swap is not decomposed to transpose, so it reaches MultiCoreTileInvariant with swap_hw
#   (transpose_wh).
# Row-major routing (interleaved): (0,1,3,2) and the 2D swap go through ttnn::transpose -> prim::permute ->
# MultiCoreBlockedGeneric on Wormhole and Blackhole. Blackhole stages 8-bit row-major input through UINT32 only when
# it is sharded (#61827), so these interleaved cases run the factory itself on both architectures. The 50x70 cases
# leave partial 32x32 blocks in both dims.
_COMPUTE_KERNEL_ROUTES = [
    pytest.param(ttnn.TILE_LAYOUT, [1, 1, 64, 64], (0, 1, 3, 2), id="tile_wh"),
    pytest.param(ttnn.TILE_LAYOUT, [1, 2, 2, 64, 64], (0, 1, 2, 4, 3), id="tile_invariant_rank5"),
    pytest.param(ttnn.TILE_LAYOUT, [2, 32, 64, 64], (0, 3, 1, 2), id="tile_row_invariant"),
    pytest.param(ttnn.TILE_LAYOUT, [32, 32, 32, 32], (3, 2, 1, 0), id="tile_generic"),
    pytest.param(ttnn.ROW_MAJOR_LAYOUT, [1, 1, 64, 64], (0, 1, 3, 2), id="row_major_4d"),
    pytest.param(ttnn.ROW_MAJOR_LAYOUT, [64, 64], (1, 0), id="row_major_2d"),
    pytest.param(ttnn.ROW_MAJOR_LAYOUT, [2, 3, 50, 70], (0, 1, 3, 2), id="row_major_4d_partial_blocks"),
    pytest.param(ttnn.ROW_MAJOR_LAYOUT, [50, 70], (1, 0), id="row_major_2d_partial_blocks"),
]


# INT8 -128 regression (#67429): the Int8 CB format is sign-magnitude, so unpack/pack turned -128 into 0.
@pytest.mark.parametrize("layout, shape, dims", _COMPUTE_KERNEL_ROUTES)
def test_permute_int8_min_value(device, layout, shape, dims):
    x = int8_with_min_value(shape)
    t = ttnn.from_torch(x, dtype=ttnn.int8, layout=layout, device=device)

    got = ttnn.to_torch(ttnn.from_device(ttnn.permute(t, dims)).to(ttnn.ROW_MAJOR_LAYOUT))

    assert torch.equal(got, x.permute(*dims))


# The bh_8bit staging path defaulted the intermediate transpose's DRAM output onto compute cores,
# landing a height shard on a core with no DRAM bank.
@run_for_blackhole("bh_8bit RM sharded transpose staging is Blackhole-only")
def test_permute_rm_dram_height_sharded_uint8(device):
    shape, dims, num_cores = (2, 64, 32), (2, 1, 0), 4
    shard_grid = ttnn.num_cores_to_corerangeset(num_cores, device.compute_with_storage_grid_size(), True)
    rows = shape[0] * shape[1]
    spec = ttnn.ShardSpec(shard_grid, (-(-rows // num_cores), shape[-1]), ttnn.ShardOrientation.ROW_MAJOR)
    in_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, spec)
    x = torch.randint(0, 256, shape, dtype=torch.uint8)
    t = ttnn.from_torch(x, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_config)

    out = ttnn.permute(t, dims, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    assert_equal(x.permute(*dims), ttnn.to_torch(out))


# BFLOAT16 NaN and -0.0 regression (#67719): the compute kernels turned NaN into inf and -0.0 into +0.0. The output
# is converted to ROW_MAJOR on the host, since a device untilize would change them again.
@pytest.mark.skipif(
    is_quasar(), reason="Quasar keeps BFLOAT16 on SrcA in these kernels; NaN and -0.0 there are unverified (#67719)"
)
@pytest.mark.parametrize("layout, shape, dims", _COMPUTE_KERNEL_ROUTES)
def test_permute_bfloat16_keeps_bits(device, layout, shape, dims):
    x = bfloat16_with_special_bits(shape)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device)

    got = ttnn.to_torch(ttnn.from_device(ttnn.permute(t, dims)).to(ttnn.ROW_MAJOR_LAYOUT))

    assert torch.equal(got.view(torch.int16), x.permute(*dims).contiguous().view(torch.int16))


def test_permute_nchw_to_nhwc_replaces_input_width_padding(device):
    x = torch.zeros((1, 32, 32, 33))
    tt_x = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.permute(tt_x, (0, 2, 3, 1), pad_value=7.0)
    padded = ttnn.from_device(result).to_torch_with_padded_shape()
    assert torch.all(padded[:, :, 33:, :] == 7.0)


def test_transpose_hc_tiled_preserves_bfloat16_nans(device):
    x = torch.zeros((1, 33, 32, 32), dtype=torch.bfloat16)
    x[0, 0, 0, 0] = float("nan")
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    result = ttnn.transpose(tt_x, 1, 2, pad_value=float("nan"))
    torch.testing.assert_close(ttnn.to_torch(result), x.transpose(1, 2), equal_nan=True)
    padded = ttnn.from_device(result).to_torch_with_padded_shape()
    assert torch.isnan(padded[:, :, 33:, :]).all()


def test_transpose_hc_tiled_replans_when_l1_fills(device, isolate_program_cache):
    x = torch.arange(32 * 32 * 32, dtype=torch.float32).reshape(1, 32, 32, 32)
    tt_x = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    torch.testing.assert_close(ttnn.to_torch(ttnn.transpose(tt_x, 1, 2)), x.transpose(1, 2))
    entries_before = device.num_program_cache_entries()

    # Reserve L1 evenly so the generic path still fits and the cached 320 KiB block path does not.
    grid = device.compute_with_storage_grid_size()
    cb_limit = ttnn._ttnn.reports.get_device_info(device).cb_limit
    tile_bytes = 4096
    tiles_per_core = (cb_limit - 128 * 1024) // tile_bytes
    resident = ttnn.empty(
        (1, 1, 32, 32 * grid.x * grid.y * tiles_per_core),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    try:
        torch.testing.assert_close(ttnn.to_torch(ttnn.transpose(tt_x, 1, 2)), x.transpose(1, 2))
        assert device.num_program_cache_entries() > entries_before
    finally:
        ttnn.deallocate(resident)

# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
import numpy as np

import ttnn

from loguru import logger
from models.common.utility_functions import is_blackhole, torch_random
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc, comp_equal
from models.common.utility_functions import skip_for_blackhole, run_for_blackhole, skip_for_wormhole_b0
from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc


def random_torch_tensor(dtype, shape):
    if dtype == ttnn.uint16:
        return torch.randint(0, 100, shape).to(torch.int16)
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    return torch.rand(shape).bfloat16().float()


def transpose(
    input_shape,
    device,
    dim0,
    dim1,
    input_mem_config=ttnn.MemoryConfig(),
    output_mem_config=None,
    input_dtype=ttnn.bfloat16,
    expected_program_cache_size=None,
    layout=ttnn.TILE_LAYOUT,
):
    torch.manual_seed(2005)
    output_shape = list(input_shape)
    output_shape[dim0], output_shape[dim1] = input_shape[dim1], input_shape[dim0]
    x = random_torch_tensor(input_dtype, input_shape)

    ttnn_input = ttnn.from_torch(x, layout=layout, dtype=input_dtype, device=device, memory_config=input_mem_config)
    xtt = ttnn.transpose(ttnn_input, dim0, dim1, memory_config=output_mem_config)

    xtt_mem_config = xtt.memory_config()
    assert (
        output_mem_config is None or xtt_mem_config == output_mem_config
    ), "Output memory config does not match expected"
    assert list(xtt.shape) == output_shape
    transposed_ref = x.transpose(dim0, dim1)

    tt_got_back = ttnn.to_torch(xtt.cpu().to(ttnn.ROW_MAJOR_LAYOUT))

    if input_dtype == ttnn.bfloat16:
        passing, output = comp_equal(transposed_ref, tt_got_back)
    else:
        target_pcc = 0.95 if input_dtype == ttnn.bfloat4_b else 0.99
        passing, output = comp_pcc(transposed_ref, tt_got_back, target_pcc)
    logger.info(output)
    assert passing

    if expected_program_cache_size != None:
        assert device.num_program_cache_entries() == expected_program_cache_size


def test_fold_transpose(device):
    N = 16
    C = 4
    H = 256
    W = 224
    input_shape = (N, C, H, W)
    ## 64

    compute_grid_size = device.compute_with_storage_grid_size()
    num_cores = min(N, compute_grid_size.x * compute_grid_size.y)
    shard_grid = ttnn.num_cores_to_corerangeset(num_cores, compute_grid_size, True)

    sharded_config = ttnn.create_sharded_memory_config_(
        input_shape,
        shard_grid,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    transpose(input_shape, device, dim0=2, dim1=3, input_mem_config=sharded_config, output_mem_config=None)


@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.float32,
    ),
    ids=[
        "bfloat16",
        "int32",
        "float",
    ],
)
def test_transpose_hc_unit(dtype, device):
    logger.info("transpose on C H dim")

    N = 3
    C = 32 * 2
    H = 32 * 4
    W = 32 * 3
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=1, dim1=-2, input_dtype=dtype)


def test_transpose_wh_uint16(device):
    N = 3
    C = 32 * 2
    H = 32 * 4
    W = 32 * 3
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=-2, dim1=-1, input_dtype=ttnn.uint16)


def test_transpose_wh_bfp4(device):
    N = 1
    C = 32
    H = 32 * 2
    W = 32 * 3
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=-2, dim1=-1, input_dtype=ttnn.bfloat4_b)


@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.float32,
    ),
    ids=[
        "bfloat16",
        "int32",
        "float",
    ],
)
def test_transpose_hc_program_cache(dtype, device):
    N = 3
    C = 32 * 2
    H = 32 * 4
    W = 32 * 3
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=1, dim1=-2, expected_program_cache_size=1, input_dtype=dtype)

    # changing shape
    N = 1
    C = C * 2
    H = H * 3
    W = W
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=1, dim1=-2, expected_program_cache_size=2, input_dtype=dtype)

    # changing shape, single core
    N = 1
    C = 1
    H = 32
    W = 32
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=1, dim1=-2, expected_program_cache_size=3, input_dtype=dtype)


@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.float32,
    ),
    ids=[
        "bfloat16",
        "int32",
        "float",
    ],
)
def test_transpose_cn_program_cache(dtype, device):
    N = 3
    C = 32 * 2
    H = 32 * 4
    W = 32 * 3
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=0, dim1=1, expected_program_cache_size=1, input_dtype=dtype)

    N = 1
    C = 32
    H = 32 * 4
    W = 32 * 3
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=0, dim1=1, expected_program_cache_size=2, input_dtype=dtype)


@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.float32,
        ttnn.bfloat8_b,
    ),
    ids=[
        "bfloat16",
        "int32",
        "float",
        "bfloat8_b",
    ],
)
def test_transpose_wh_program_cache(dtype, device):
    N = 3
    C = 32 * 2
    H = 32 * 4
    W = 32 * 3
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=-2, dim1=-1, expected_program_cache_size=1, input_dtype=dtype)

    # changing shape
    N = 1
    C = C * 2
    H = H * 3
    W = W
    input_shape = (N, C, H, W)
    transpose(input_shape, device, dim0=-2, dim1=-1, expected_program_cache_size=2, input_dtype=dtype)

    # changing shape, single core
    N = 1
    C = 1
    H = 32
    W = 32
    input_shape = (N, C, H, W)
    # CACHE MISS since its single core
    transpose(input_shape, device, dim0=-2, dim1=-1, expected_program_cache_size=3, input_dtype=dtype)


@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat8_b,
        ttnn.int32,
        ttnn.float32,
    ),
    ids=[
        "bfloat8_b",
        "int32",
        "float",
    ],
)
def test_transpose_wh_sharded_program_cache(dtype, device):
    compute_grid_size = device.compute_with_storage_grid_size()
    input_dtype = dtype

    N = 32
    C = 2
    H = 32 * 4
    W = 64
    input_shape = torch.Size([N, C, H, W])

    num_cores = min(N, compute_grid_size.x * compute_grid_size.y)
    shard_grid = ttnn.num_cores_to_corerangeset(num_cores, compute_grid_size, True)
    input_shard_spec = ttnn.ShardSpec(
        shard_grid,
        [
            input_shape.numel() // input_shape[-1] // num_cores,
            input_shape[-1],
        ],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    output_shard_spec = ttnn.ShardSpec(
        shard_grid,
        [
            input_shape.numel() // input_shape[-2] // num_cores,
            input_shape[-2],
        ],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    input_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, input_shard_spec)
    output_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, output_shard_spec)

    transpose(
        input_shape,
        device,
        dim0=-2,
        dim1=-1,
        input_mem_config=input_mem_config,
        output_mem_config=output_mem_config,
        input_dtype=input_dtype,
        expected_program_cache_size=1,
    )

    # changing shape
    N = 32
    C = 8
    H = 32 * 4
    W = 64

    input_shape = torch.Size([N, C, H, W])

    num_cores = min(N, compute_grid_size.x * compute_grid_size.y)
    shard_grid = ttnn.num_cores_to_corerangeset(num_cores, compute_grid_size, True)
    input_shard_spec = ttnn.ShardSpec(
        shard_grid,
        [
            input_shape.numel() // input_shape[-1] // num_cores,
            input_shape[-1],
        ],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    output_shard_spec = ttnn.ShardSpec(
        shard_grid,
        [
            input_shape.numel() // input_shape[-2] // num_cores,
            input_shape[-2],
        ],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    input_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, input_shard_spec)
    output_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, output_shard_spec)

    # shape change also changes shard_spec as shard_shape is dependent on input_shape (resulting in CACHE MISS)
    transpose(
        input_shape,
        device,
        dim0=-2,
        dim1=-1,
        input_mem_config=input_mem_config,
        output_mem_config=output_mem_config,
        input_dtype=input_dtype,
        expected_program_cache_size=2,
    )

    # changing shape
    N = 32
    C = 2
    H = 2048
    W = 64

    input_shape = torch.Size([N, C, H, W])

    num_cores = min(N, compute_grid_size.x * compute_grid_size.y)
    shard_grid = ttnn.num_cores_to_corerangeset(num_cores, compute_grid_size, True)
    input_shard_spec = ttnn.ShardSpec(
        shard_grid,
        [
            input_shape.numel() // input_shape[-1] // num_cores,
            input_shape[-1],
        ],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    output_shard_spec = ttnn.ShardSpec(
        shard_grid,
        [
            input_shape.numel() // input_shape[-2] // num_cores,
            input_shape[-2],
        ],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    input_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, input_shard_spec)
    output_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, output_shard_spec)

    # shape change also changes shard_spec as shard_shape is dependent on input_shape (resulting in CACHE MISS)
    # tensor cannot fit in L1 for fp32
    if input_dtype not in [ttnn.float32, ttnn.int32]:
        transpose(
            input_shape,
            device,
            dim0=-2,
            dim1=-1,
            input_mem_config=input_mem_config,
            output_mem_config=output_mem_config,
            input_dtype=input_dtype,
            expected_program_cache_size=3,
        )


@pytest.mark.parametrize("n", [1])
@pytest.mark.parametrize("c", [1])
@pytest.mark.parametrize("h", [230])
@pytest.mark.parametrize("w", [256])
def test_transpose_hw_rm_with_padding(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(2, 3)
    activation_pyt_padded = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    activation_pyt_padded = ttnn.pad(
        activation_pyt_padded,
        padding=(
            (0, 0),
            (0, 26),
            (0, 0),
        ),
        value=0,
    )
    activation_pyt_padded = ttnn.transpose(activation_pyt_padded, 2, 3, memory_config=ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.to_memory_config(activation_pyt_padded, ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.from_device(activation_pyt_padded_out)
    activation_pyt_padded_out = ttnn.to_torch(activation_pyt_padded_out)
    activation_pyt_padded_out = activation_pyt_padded_out[:n, :c, :w, :h]
    assert_with_pcc(torch_output_tensor, activation_pyt_padded_out, 0.9999)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [8])
@pytest.mark.parametrize("w", [256])
def test_transpose_hw_rm_no_padding(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(2, 3)
    activation_pyt_padded = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    activation_pyt_padded = ttnn.transpose(activation_pyt_padded, 2, 3, memory_config=ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.to_memory_config(activation_pyt_padded, ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.from_device(activation_pyt_padded_out)
    activation_pyt_padded_out = ttnn.to_torch(activation_pyt_padded_out)
    assert_with_pcc(torch_output_tensor, activation_pyt_padded_out, 0.9999)


def run_transpose_hw_rm_program_cache(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(2, 3)
    activation_pyt_padded = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    activation_pyt_padded = ttnn.transpose(activation_pyt_padded, 2, 3, memory_config=ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.to_torch(activation_pyt_padded)
    assert_with_pcc(torch_output_tensor, activation_pyt_padded_out, 0.9999)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [8])
@pytest.mark.parametrize("w", [256])
def test_transpose_hw_rm_with_program_cache(device, n, c, h, w):
    for _ in range(2):
        run_transpose_hw_rm_program_cache(device, n, c, h, w)
        # dummy tensor to change tensor alloc
        dummy_shape = [1, 1, 32, 32]
        py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.from_torch(
            py_dummy_tensor,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    assert device.num_program_cache_entries() == 1


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [224])
@pytest.mark.parametrize("h", [16])
@pytest.mark.parametrize("w", [112])
def test_transpose_hw_sharded_rm(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(2, 3)
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    # shard config
    num_cores_x = 8
    num_cores_y = 8
    if num_cores_y > device.core_grid.y:
        num_cores_y = device.core_grid.y
    grid_size = ttnn.CoreGrid(y=num_cores_y, x=num_cores_x)

    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_spec = ttnn.ShardSpec(
        shard_grid, (n * h * c // (grid_size.x * grid_size.y), w), ttnn.ShardOrientation.COL_MAJOR
    )
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    tt_input_tensor = ttnn.to_memory_config(tt_input_tensor, sharded_mem_config)

    tt_output_tensor = ttnn.transpose(tt_input_tensor, 2, 3)
    tt_output_tensor = ttnn.to_memory_config(tt_output_tensor, ttnn.L1_MEMORY_CONFIG)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)

    assert_with_pcc(torch_output_tensor, tt_output_tensor, 0.9999)


def run_transpose_hw_sharded_rm_with_program_cache(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(2, 3)
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    # shard config
    grid_size = ttnn.CoreGrid(y=4, x=8)
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_spec = ttnn.ShardSpec(
        shard_grid, (n * h * c // (grid_size.x * grid_size.y), w), ttnn.ShardOrientation.COL_MAJOR
    )
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    tt_input_tensor = ttnn.to_memory_config(tt_input_tensor, sharded_mem_config)

    tt_output_tensor = ttnn.transpose(tt_input_tensor, 2, 3)
    tt_output_tensor = ttnn.to_memory_config(tt_output_tensor, ttnn.L1_MEMORY_CONFIG)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)

    assert_with_pcc(torch_output_tensor, tt_output_tensor, 0.9999)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_transpose_hw_sharded_rm_with_program_cache(device, n, c, h, w):
    for _ in range(2):
        run_transpose_hw_sharded_rm_with_program_cache(device, n, c, h, w)
        # dummy tensor to change tensor alloc
        dummy_shape = [1, 1, 32, 32]
        py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.from_torch(
            py_dummy_tensor,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    assert device.num_program_cache_entries() == 3


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_transpose_hc_rm(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(1, 2)
    activation_pyt_padded = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    activation_pyt_padded = ttnn.transpose(activation_pyt_padded, 1, 2, memory_config=ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.to_memory_config(activation_pyt_padded, ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.from_device(activation_pyt_padded_out)
    activation_pyt_padded_out = ttnn.to_torch(activation_pyt_padded_out)

    assert_with_pcc(torch_output_tensor, activation_pyt_padded_out, 0.9999)


def run_transpose_hc_rm_with_program_cache(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(1, 2)
    activation_pyt_padded = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    activation_pyt_padded = ttnn.transpose(activation_pyt_padded, 1, 2, memory_config=ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.to_memory_config(activation_pyt_padded, ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.from_device(activation_pyt_padded_out)
    activation_pyt_padded_out = ttnn.to_torch(activation_pyt_padded_out)
    assert_with_pcc(torch_output_tensor, activation_pyt_padded_out, 0.9999)


@pytest.mark.parametrize("n", [20])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [256])
@pytest.mark.parametrize("w", [16])
def test_transpose_hc_rm_with_program_cache(device, n, c, h, w):
    for _ in range(2):
        run_transpose_hc_rm_with_program_cache(device, n, c, h, w)
        # dummy tensor to change tensor alloc
        dummy_shape = [1, 1, 32, 32]
        py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.from_torch(
            py_dummy_tensor,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    assert device.num_program_cache_entries() == 1


def run_transpose_hc_sharded(device, n, c, h, w, grid_size):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(1, 2)
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    # shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_spec = ttnn.ShardSpec(
        shard_grid, (n * h * c // (grid_size.x * grid_size.y), w), ttnn.ShardOrientation.ROW_MAJOR
    )
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    tt_input_tensor = ttnn.to_memory_config(tt_input_tensor, sharded_mem_config)

    tt_output_tensor = ttnn.transpose(tt_input_tensor, 1, 2, memory_config=sharded_mem_config)
    tt_output_tensor = ttnn.to_memory_config(tt_output_tensor, ttnn.L1_MEMORY_CONFIG)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)

    assert_with_pcc(torch_output_tensor, tt_output_tensor, 0.9999)


@pytest.mark.parametrize(
    "n, c, h, w, grid_size",
    [
        (1, 8, 4, 16, ttnn.CoreGrid(y=4, x=1)),
        (4, 3, 3, 16, ttnn.CoreGrid(y=2, x=1)),
        (2, 8, 4, 32, ttnn.CoreGrid(y=8, x=4)),
        (2, 2, 8, 64, ttnn.CoreGrid(y=8, x=1)),
        (16, 4, 224, 224, ttnn.CoreGrid(y=8, x=8)),
        (20, 4, 224, 224, ttnn.CoreGrid(y=8, x=7)),
        (24, 3, 224, 224, ttnn.CoreGrid(y=8, x=7)),
        (16, 128, 256, 16, ttnn.CoreGrid(y=8, x=8)),
        (16, 128, 128, 16, ttnn.CoreGrid(y=8, x=8)),
    ],
)
def test_transpose_hc_sharded_with_program_cache(device, n, c, h, w, grid_size):
    if grid_size.y > device.core_grid.y:
        pytest.skip("grid size not for N300")
    for _ in range(2):
        run_transpose_hc_sharded(device, n, c, h, w, grid_size)
        # dummy tensor to change tensor alloc
        dummy_shape = [1, 1, 32, 32]
        py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.from_torch(
            py_dummy_tensor,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    assert device.num_program_cache_entries() == 3


def run_transpose_hc_sharded_from_torch(device, torch_input_tensor, grid_size):
    n, c, h, w = torch_input_tensor.shape
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    # shard config
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_spec = ttnn.ShardSpec(
        shard_grid, (n * h * c // (grid_size.x * grid_size.y), w), ttnn.ShardOrientation.ROW_MAJOR
    )
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    tt_input_tensor = ttnn.to_memory_config(tt_input_tensor, sharded_mem_config)

    tt_output_tensor = ttnn.transpose(tt_input_tensor, 1, 2, memory_config=sharded_mem_config)
    tt_output_tensor = ttnn.to_memory_config(tt_output_tensor, ttnn.L1_MEMORY_CONFIG)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    return ttnn.to_torch(tt_output_tensor)


@pytest.mark.parametrize(
    "n, c, h, w, grid_size",
    [
        # generic path: shard height 288 is neither a multiple nor a divisor of H=224
        (24, 3, 224, 224, ttnn.CoreGrid(y=8, x=7)),
        # special case path, one H block per core: shard height 224 == H
        (16, 4, 224, 224, ttnn.CoreGrid(y=8, x=8)),
        # special case path, multiple H blocks per core: shard height 4096 == 32 * H
        (16, 128, 128, 16, ttnn.CoreGrid(y=8, x=8)),
    ],
    ids=["generic", "special_case_single_h_block", "special_case_multi_h_block"],
)
def test_transpose_hc_sharded_cache_hit_new_input(device, n, c, h, w, grid_size):
    # #48928: a cache hit rebuilds reader arg0 in closed form, so validate fresh data on every dispatch
    if grid_size.y > device.core_grid.y:
        pytest.skip("grid size not for N300")
    torch.manual_seed(2005)
    # retain prior tensors so each iteration allocates its input at a new address
    keep_alive = []
    expected_cache_entries = None
    for _ in range(3):
        torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
        tt_output_tensor = run_transpose_hc_sharded_from_torch(device, torch_input_tensor, grid_size)
        assert_with_pcc(torch_input_tensor.transpose(1, 2), tt_output_tensor, 0.9999)

        dummy_shape = [1, 1, 32, 32]
        keep_alive.append(
            ttnn.from_torch(
                torch.randn(dummy_shape),
                dtype=ttnn.DataType.BFLOAT16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        )
        if expected_cache_entries is None:
            expected_cache_entries = device.num_program_cache_entries()
        else:
            assert (
                device.num_program_cache_entries() == expected_cache_entries
            ), "transpose must reuse the cached program on a hit"


# The sharded HC factory used to place its runtime args, and find each input shard's core, by an
# origin-anchored walk of the shard grid's bounding box. Where the walk left the grid, program build hit a
# TT_FATAL (runtime args for a core the kernel does not run on). Where it stayed inside the grid but in
# another order (two_row_ranges_col), the output values were wrong.
# Each grid reaches the special case with one H block per shard, with several, and the generic path.
@pytest.mark.parametrize(
    "grid_ranges, orientation, layout",
    [
        ([((1, 1), (1, 1))], ttnn.ShardOrientation.ROW_MAJOR, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ([((1, 1), (1, 1))], ttnn.ShardOrientation.ROW_MAJOR, ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        ([((1, 1), (2, 1))], ttnn.ShardOrientation.ROW_MAJOR, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ([((0, 0), (0, 0)), ((2, 1), (2, 1))], ttnn.ShardOrientation.ROW_MAJOR, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ([((1, 1), (2, 2))], ttnn.ShardOrientation.ROW_MAJOR, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ([((1, 1), (2, 2))], ttnn.ShardOrientation.COL_MAJOR, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        # Every core of the bounding-box walk is in this grid, but COL_MAJOR walks each one-row range in
        # turn: shard 1 is on (1, 0), not (0, 1).
        ([((0, 0), (1, 0)), ((0, 1), (1, 1))], ttnn.ShardOrientation.COL_MAJOR, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
    ],
    ids=[
        "core_1_1_height",
        "core_1_1_width",
        "offset_row",
        "two_ranges",
        "offset_2x2_row",
        "offset_2x2_col",
        "two_row_ranges_col",
    ],
)
@pytest.mark.parametrize("path", ["special_single_h", "special_multi_h", "generic"])
def test_transpose_hc_sharded_non_origin_grid(device, grid_ranges, orientation, layout, path):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*s), ttnn.CoreCoord(*e)) for s, e in grid_ranges})
    num_cores = grid.num_cores()
    # Shard heights H, 2 * H, and (C = 3) 96 / num_cores, which neither divides nor is a multiple of H = 32.
    # Every shard holds a multiple of 1024 values and H, W are tile multiples, or transpose would not
    # pick the sharded HC factory.
    shape = {
        "special_single_h": [1, num_cores, 32, 32],
        "special_multi_h": [1, 2 * num_cores, 32, 32],
        "generic": [1, 3, 32, 128],
    }[path]
    n, c, h, w = shape
    shard_spec = ttnn.ShardSpec(grid, (n * c * h // num_cores, w), orientation)
    mem_config = ttnn.MemoryConfig(layout, ttnn.BufferType.L1, shard_spec)

    torch.manual_seed(0)
    # The second run hits the program cache with a new input at another address, so it relies on the
    # NoC table and runtime args from the first run staying in place.
    tt_inputs = []
    for run in range(2):
        torch_input = torch.rand(shape, dtype=torch.bfloat16)
        tt_inputs.append(
            ttnn.from_torch(
                torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config
            )
        )
        tt_output = ttnn.transpose(tt_inputs[-1], 1, 2)
        assert tt_output.memory_config() == mem_config
        wrong = int((ttnn.to_torch(tt_output) != torch_input.transpose(1, 2)).sum())
        assert wrong == 0, f"run {run}: {wrong} of {torch_input.numel()} values wrong"
        if run == 0:
            num_cache_entries = device.num_program_cache_entries()
    assert device.num_program_cache_entries() == num_cache_entries, "the second transpose must hit the program cache"


_SENTINEL = 0x3A3A


def _check_transpose_hc_sharded_spare_cores(device, grid_ranges, orientation, shape, shard_height):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*s), ttnn.CoreCoord(*e)) for s, e in grid_ranges})
    num_cores = grid.num_cores()
    w = shape[-1]
    shard_spec = ttnn.ShardSpec(grid, (shard_height, w), orientation)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    torch.manual_seed(0)
    torch_input = torch.rand(shape, dtype=torch.bfloat16)
    num_shards = torch_input.numel() // (shard_height * w)
    assert num_shards < num_cores
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config)

    # Fill one output-sized slot on every core of the grid with a sentinel, then free it for the output to take.
    slots_shape = [1, 1, num_cores * shard_height, w]
    sentinel = torch.full(slots_shape, _SENTINEL, dtype=torch.int16).view(torch.bfloat16)
    slots = ttnn.from_torch(sentinel, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config)
    slot_address = slots.buffer_address()
    ttnn.deallocate(slots)

    tt_output = ttnn.transpose(tt_input, 1, 2)
    assert tt_output.buffer_address() == slot_address, "the output did not take the sentinel slots"
    wrong = int((ttnn.to_torch(tt_output) != torch_input.transpose(1, 2)).sum())
    assert wrong == 0, f"{wrong} of {torch_input.numel()} values wrong"
    ttnn.deallocate(tt_output)

    slots = ttnn.allocate_tensor_on_device(
        ttnn.Shape(slots_shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, mem_config
    )
    assert slots.buffer_address() == slot_address, "the slots did not land where the output was"
    spare = ttnn.to_torch(slots).contiguous().view(torch.int16).reshape(num_cores, shard_height, w)[num_shards:]
    overwritten = int((spare != _SENTINEL).sum())
    assert overwritten == 0, f"cores without a shard wrote {overwritten} of {spare.numel()} words of their output slots"


# A grid with more cores than shards: only the cores that hold a shard may run. A core without one read
# sticks past the end of the tensor: it wrote its own unused output slot, and on ttsim it read from a
# NoC coordinate that is no core.
_L_SHAPE = [((0, 0), (1, 0)), ((0, 1), (0, 2))]


@pytest.mark.parametrize(
    "grid_ranges, orientation",
    [
        ([((0, 0), (1, 1))], ttnn.ShardOrientation.ROW_MAJOR),
        ([((0, 0), (1, 1))], ttnn.ShardOrientation.COL_MAJOR),
        ([((1, 1), (2, 2))], ttnn.ShardOrientation.ROW_MAJOR),
        ([((1, 1), (2, 2))], ttnn.ShardOrientation.COL_MAJOR),
        (_L_SHAPE, ttnn.ShardOrientation.ROW_MAJOR),
        (_L_SHAPE, ttnn.ShardOrientation.COL_MAJOR),
    ],
    ids=["origin_2x2_row", "origin_2x2_col", "offset_2x2_row", "offset_2x2_col", "l_shape_row", "l_shape_col"],
)
@pytest.mark.parametrize(
    "shape, shard_height",
    [([1, 2, 32, 32], 32), ([1, 4, 32, 32], 64), ([1, 3, 32, 128], 32)],
    ids=["special_single_h", "special_multi_h", "generic"],
)
def test_transpose_hc_sharded_spare_cores(device, grid_ranges, orientation, shape, shard_height):
    _check_transpose_hc_sharded_spare_cores(device, grid_ranges, orientation, shape, shard_height)


# One-row shards: with 4 shards on 6 cores, a core without a shard got no sticks and the host divided by zero.
def test_transpose_hc_sharded_spare_cores_one_row_shards(device):
    _check_transpose_hc_sharded_spare_cores(
        device, [((0, 0), (2, 1))], ttnn.ShardOrientation.ROW_MAJOR, [1, 2, 2, 1024], 1
    )


# The sharded HC factory writes output shard i on the core that holds input shard i. An output on the same grid
# with another shard orientation or shard height must take another factory.
@pytest.mark.parametrize(
    "grid_ranges, shape, input_shard, output_shard",
    [
        (
            [((0, 0), (1, 1))],
            [1, 3, 128, 32],
            (96, ttnn.ShardOrientation.ROW_MAJOR),
            (96, ttnn.ShardOrientation.COL_MAJOR),
        ),
        (
            [((1, 1), (2, 2))],
            [1, 3, 128, 32],
            (96, ttnn.ShardOrientation.ROW_MAJOR),
            (96, ttnn.ShardOrientation.COL_MAJOR),
        ),
        (
            [((1, 1), (2, 2))],
            [1, 3, 128, 32],
            (96, ttnn.ShardOrientation.COL_MAJOR),
            (96, ttnn.ShardOrientation.ROW_MAJOR),
        ),
        (
            [((0, 0), (1, 1))],
            [1, 4, 32, 32],
            (32, ttnn.ShardOrientation.ROW_MAJOR),
            (32, ttnn.ShardOrientation.COL_MAJOR),
        ),
        (
            [((0, 0), (1, 1))],
            [1, 2, 64, 32],
            (32, ttnn.ShardOrientation.ROW_MAJOR),
            (64, ttnn.ShardOrientation.ROW_MAJOR),
        ),
    ],
    ids=[
        "generic_row_to_col",
        "offset_generic_row_to_col",
        "offset_generic_col_to_row",
        "special_row_to_col",
        "shard_height",
    ],
)
def test_transpose_hc_sharded_output_sharded_differently(device, grid_ranges, shape, input_shard, output_shard):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*s), ttnn.CoreCoord(*e)) for s, e in grid_ranges})
    w = shape[-1]

    def config(shard_height, orientation):
        shard_spec = ttnn.ShardSpec(grid, (shard_height, w), orientation)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    torch.manual_seed(0)
    torch_input = torch.rand(shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=config(*input_shard)
    )
    output_config = config(*output_shard)
    tt_output = ttnn.transpose(tt_input, 1, 2, memory_config=output_config)
    assert tt_output.memory_config() == output_config
    wrong = int((ttnn.to_torch(tt_output) != torch_input.transpose(1, 2)).sum())
    assert wrong == 0, f"{wrong} of {torch_input.numel()} values wrong"


def _run_transpose_sharded_override_addr_change(
    device, dim0, dim1, n, c, h, w, grid_size, orientation, pass_output_mem_config
):
    """Buffer addresses are excluded from the transpose hash, so a second identical-shape transpose at
    DIFFERENT addresses must hit the cache and still be correct (override re-patches the sharded CB bases)."""
    torch.manual_seed(47828)
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_spec = ttnn.ShardSpec(shard_grid, (n * c * h // (grid_size.x * grid_size.y), w), orientation)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )

    def _make():
        torch_input = torch.rand((n, c, h, w), dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(
            torch_input,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return torch_input, ttnn.to_memory_config(tt_input, sharded_mem_config)

    def _to_torch(tt_tensor):
        return ttnn.to_torch(ttnn.from_device(ttnn.to_memory_config(tt_tensor, ttnn.L1_MEMORY_CONFIG)))

    out_mem_config = sharded_mem_config if pass_output_mem_config else None

    torch_a, tt_a = _make()
    out_a = ttnn.transpose(tt_a, dim0, dim1, memory_config=out_mem_config)
    assert_with_pcc(torch_a.transpose(dim0, dim1), _to_torch(out_a), 0.9999)

    # Keep A alive so B is forced to a different buffer address; the second transpose must be a cache HIT.
    torch_b, tt_b = _make()
    assert tt_b.buffer_address() != tt_a.buffer_address(), "second input must land at a different address"
    entries_before_second = device.num_program_cache_entries()
    out_b = ttnn.transpose(tt_b, dim0, dim1, memory_config=out_mem_config)
    assert device.num_program_cache_entries() == entries_before_second, "identical-shape transpose must be a cache hit"
    assert out_b.buffer_address() != out_a.buffer_address(), "second output must land at a different address"
    assert_with_pcc(torch_b.transpose(dim0, dim1), _to_torch(out_b), 0.9999)


@pytest.mark.parametrize(
    "n, c, h, w, grid_size",
    [
        # generic path: shard height 288 is neither a multiple nor a divisor of H=224
        (24, 3, 224, 224, ttnn.CoreGrid(y=8, x=7)),
        # special case path, one H block per core: shard height 224 == H
        (16, 4, 224, 224, ttnn.CoreGrid(y=8, x=8)),
        # special case path, multiple H blocks per core: shard height 4096 == 32 * H
        (16, 128, 128, 16, ttnn.CoreGrid(y=8, x=8)),
    ],
    ids=["generic", "special_case_single_h_block", "special_case_multi_h_block"],
)
def test_transpose_hc_sharded_override_addr_change(device, n, c, h, w, grid_size):
    if grid_size.y > device.core_grid.y:
        pytest.skip("grid size not for N300")
    _run_transpose_sharded_override_addr_change(
        device, 1, 2, n, c, h, w, grid_size, ttnn.ShardOrientation.ROW_MAJOR, pass_output_mem_config=True
    )


@pytest.mark.parametrize("n, c, h, w, grid_size", [(2, 128, 128, 16, ttnn.CoreGrid(y=4, x=8))])
def test_transpose_wh_sharded_rm_override_addr_change(device, n, c, h, w, grid_size):
    if grid_size.y > device.core_grid.y:
        pytest.skip("grid size not for N300")
    _run_transpose_sharded_override_addr_change(
        device, 2, 3, n, c, h, w, grid_size, ttnn.ShardOrientation.COL_MAJOR, pass_output_mem_config=False
    )


@pytest.mark.parametrize(
    "shape, swap_dims",
    [
        ((32, 32, 32, 32), (0, 2)),
        ((32, 32, 32, 32), (1, 2)),
        ((32, 32, 32, 32), (0, 3)),
        ((32, 32, 32, 32), (1, 3)),
        ((32, 32, 32, 32), (2, 3)),
        ((32, 32, 32, 32), (0, 1)),
    ],
)
def test_transpose_bfloat8_b(device, shape, swap_dims):
    torch.manual_seed(2005)
    input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = input.transpose(*swap_dims)

    tt_input = ttnn.from_torch(input, dtype=ttnn.DataType.BFLOAT8_B, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = ttnn.transpose(tt_input, *swap_dims)
    tt_output = ttnn.to_torch(tt_output)

    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.float32,
    ),
    ids=[
        "bfloat16",
        "int32",
        "float",
    ],
)
@pytest.mark.parametrize(
    "shape",
    [(1, 32, 12, 100), (1, 12, 32, 100), (1, 35, 7, 7), (1, 1, 1, 1), (1, 12, 32, 100)],
)
def test_transpose_hc(dtype, shape, device):
    logger.info("transpose on C H dim")

    transpose(shape, device, dim0=1, dim1=-2, input_dtype=dtype)


@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.float32,
    ),
    ids=[
        "bfloat16",
        "int32",
        "float",
    ],
)
@pytest.mark.parametrize(
    "shape",
    [(9216, 128), (1, 32), (1, 12), (1, 35), (16, 32), (34, 8), [21843, 768]],
)
@pytest.mark.parametrize(
    "layout",
    [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
)
def test_transpose_2D(dtype, shape, layout, device):
    torch.manual_seed(2005)
    torch_input = random_torch_tensor(dtype, shape)
    torch_output = torch_input.transpose(0, 1)

    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device)
    tt_output = ttnn.transpose(tt_input, 0, 1)
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.float32,
    ),
    ids=[
        "bfloat16",
        "int32",
        "float",
    ],
)
@pytest.mark.parametrize(
    "shape",
    [[32, 1, 32], [32, 1, 12], [1, 1, 35], [1, 16, 32], [2, 34, 8], (32, 12, 100), (6, 33, 34)],
)
@pytest.mark.parametrize(
    "layout",
    [ttnn.TILE_LAYOUT],
)
@pytest.mark.parametrize(
    "dims",
    [
        [0, 1],
        [0, 2],
        [2, 1],
        [-3, -2],
        [-3, -1],
        [-2, -1],
    ],
)
def test_transpose_3D(dtype, shape, layout, dims, device):
    torch.manual_seed(2005)
    if layout == ttnn.ROW_MAJOR_LAYOUT and dtype == ttnn.bfloat16 and (shape[-1] % 2 or shape[dims[-1]] % 2):
        pytest.skip("Skipping RM odd inner dim test cases")

    torch_input = random_torch_tensor(dtype, shape)
    torch_output = torch_input.transpose(dims[0], dims[1])

    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device)
    tt_output = ttnn.transpose(tt_input, dims[0], dims[1])
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "shape",
    [[4, 3, 1280, 40], [1, 4096, 4096]],
)
def test_transpose_4d_wh_rm(shape, device):
    torch.manual_seed(2005)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = torch_input.transpose(-1, -2)

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.DataType.BFLOAT16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_output = ttnn.transpose(tt_input, -1, -2)
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "shape",
    [[4, 3, 1280, 40], [1, 1, 1200, 1280], [1, 1, 4096, 4096]],
)
def test_transpose_4d_wh_tile(shape, device):
    torch.manual_seed(2005)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = torch_input.transpose(-1, -2)

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.DataType.BFLOAT16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = ttnn.transpose(tt_input, -1, -2)
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "config",
    [
        [[1, 1370, 1, 3, 1280], [0, -2], ttnn.TILE_LAYOUT],
        [[1, 50, 1, 3, 768], [0, -2], ttnn.TILE_LAYOUT],
        [[1, 50, 1, 3, 1024], [0, -2], ttnn.TILE_LAYOUT],
        [[1, 197, 1, 3, 768], [0, -2], ttnn.TILE_LAYOUT],
        [[1, 197, 1, 3, 1024], [0, -2], ttnn.TILE_LAYOUT],
        [[2, 7, 2, 7, 384], [-4, -3], ttnn.TILE_LAYOUT],
    ],
)
@pytest.mark.parametrize("memory_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG])
def test_transpose_rank5_tile(config, memory_config, device):
    if memory_config == ttnn.L1_MEMORY_CONFIG and config[0] == [1, 1370, 1, 3, 1280]:
        pytest.skip("Tile-padded input (about 112 MB) does not fit in L1")
    torch.manual_seed(2005)
    torch_input = torch.randn(config[0], dtype=torch.bfloat16)
    torch_output = torch_input.transpose(config[1][0], config[1][1])

    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.DataType.BFLOAT16, layout=config[2], device=device, memory_config=memory_config
    )
    tt_output = ttnn.transpose(tt_input, config[1][0], config[1][1])
    tt_output = ttnn.to_torch(tt_output)

    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "config",
    [
        [
            [1, 16, 6, 64],
            [-1, -2],
            ttnn.ROW_MAJOR_LAYOUT,
        ],
        [
            [1, 16, 64, 6],
            [-1, -2],
            ttnn.ROW_MAJOR_LAYOUT,
        ],
        [
            [1, 16, 64, 6],
            [1, 2],
            ttnn.ROW_MAJOR_LAYOUT,
        ],
        [[1, 9, 8, 18], [1, 2], ttnn.ROW_MAJOR_LAYOUT],
        [[1, 9, 8, 14], [1, 2], ttnn.ROW_MAJOR_LAYOUT],
        [[1, 9, 8, 2], [1, 2], ttnn.ROW_MAJOR_LAYOUT],
        [[1, 2, 8, 2], [1, 2], ttnn.ROW_MAJOR_LAYOUT],
        [[64, 4, 49, 32], [-2, -1], ttnn.ROW_MAJOR_LAYOUT],
        [[12, 3], [0, 1], ttnn.ROW_MAJOR_LAYOUT],
        [
            [1, 8, 4096, 40],
            [1, 2],
            ttnn.ROW_MAJOR_LAYOUT,
        ],
        [[1, 9, 8, 40], [1, 2], ttnn.ROW_MAJOR_LAYOUT],
        [[1, 8, 8, 8], [1, 2], ttnn.ROW_MAJOR_LAYOUT],
    ],
)
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_transpose_former_failures(config, memory_config, device):
    torch.manual_seed(2005)
    # this will convert to tiled for now
    torch_input = torch.randn(config[0], dtype=torch.bfloat16)
    torch_output = torch_input.transpose(config[1][0], config[1][1])
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.DataType.BFLOAT16, layout=config[2], device=device, memory_config=memory_config
    )
    tt_output = ttnn.transpose(tt_input, config[1][0], config[1][1])
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "shape",
    [(1, 2, 32, 100), (1, 35, 7, 7), (1, 1, 1, 1)],
)
def test_transpose_hc_padded_c(shape, device):
    # this will convert to tiled for now
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = torch_input.transpose(1, 2)
    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.DataType.BFLOAT16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = ttnn.transpose(tt_input, 1, 2)
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "shape",
    [[1, 197, 1, 3, 1024], [1, 197, 1, 3, 768], [1, 50, 1, 3, 1024], [1, 50, 1, 3, 768], [1, 1370, 1, 3, 1280]],
)
@pytest.mark.parametrize(
    "dims",
    [
        (0, -2),
    ],
)
@pytest.mark.parametrize(
    "layout",
    [ttnn.ROW_MAJOR_LAYOUT],
)
def test_transpose_5d(shape, dims, layout, device):
    torch.manual_seed(2005)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = torch_input.transpose(dims[0], dims[1])

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.DataType.BFLOAT16, layout=layout, device=device)
    tt_output = ttnn.transpose(tt_input, dims[0], dims[1])
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "shape",
    [
        [1, 5, 10, 15],
        [1, 1, 1, 2],
        [1, 3, 2, 1],
        [1, 17, 1, 1],
        [1, 1, 16, 1],
        [1, 1, 17, 1],
        [1, 1, 1, 17],
        [2, 1, 1, 1],
        [2, 33, 33, 33],
    ],
)
@pytest.mark.parametrize(
    "dims",
    [
        (1, 2),
        (0, 2),
    ],
)
@pytest.mark.parametrize(
    "layout",
    [ttnn.TILE_LAYOUT],
)
@pytest.mark.parametrize(
    "dtype",
    [ttnn.float32, ttnn.bfloat16],
)
def test_transpose_issue_11650_10350(shape, dims, layout, dtype, device):
    torch.manual_seed(2005)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = torch_input.transpose(dims[0], dims[1])

    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device)
    tt_output = ttnn.transpose(tt_input, dims[0], dims[1])
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize(
    "shape",
    [
        [1, 17, 1, 1],
        [1, 1, 16, 1],
        [1, 1, 17, 1],
        [1, 1, 1, 17],
        [2, 1, 1, 1],
        [2, 33, 33, 33],
    ],
)
@pytest.mark.parametrize(
    "dims",
    [
        (1, 2),
        (0, 2),
    ],
)
@pytest.mark.parametrize(
    "layout",
    [ttnn.TILE_LAYOUT],
)
@pytest.mark.parametrize(
    "dtype",
    [ttnn.float32, ttnn.bfloat16],
)
@pytest.mark.parametrize(
    "pad_value",
    [0.0, float("-inf")],
)
def test_transpose_unpadded(shape, dims, layout, dtype, pad_value, device):
    torch.manual_seed(2005)
    if pad_value is not None and is_blackhole():
        pytest.skip("Blackhole reduce is needed for the full test to work")
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = torch_input.transpose(dims[0], dims[1])

    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device)
    tt_output = ttnn.transpose(tt_input, dims[0], dims[1], pad_value=pad_value)
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


@pytest.mark.parametrize("b", [1])
@pytest.mark.parametrize("h", [18])
@pytest.mark.parametrize("w", [65])
@pytest.mark.parametrize("dim0", [1])
@pytest.mark.parametrize("dim1", [2])
def test_transpose_forge_llama(device, b, h, w, dim0, dim1):
    torch.manual_seed(2005)

    torch_input_tensor = torch_random((b, h, w), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(dim0, dim1)

    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    input_tensor = ttnn.to_layout(input_tensor, layout=ttnn.TILE_LAYOUT)
    output_tensor = ttnn.transpose(input_tensor, dim0, dim1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_layout(output_tensor, layout=ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("b", [1])
@pytest.mark.parametrize("h", [2])
@pytest.mark.parametrize("w", [3])
@pytest.mark.parametrize("dim0", [-1])
@pytest.mark.parametrize("dim1", [-2])
def test_transpose_forge_basic(device, b, h, w, dim0, dim1):
    torch.manual_seed(2005)
    torch_input_tensor = torch_random((1, b, h, w), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(dim0, dim1)
    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    input_tensor = ttnn.to_layout(input_tensor, layout=ttnn.TILE_LAYOUT)
    output_tensor = ttnn.transpose(input_tensor, dim0, dim1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_layout(output_tensor, layout=ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("b", [6])
@pytest.mark.parametrize("h", [33])
@pytest.mark.parametrize("w", [34])
@pytest.mark.parametrize("dim0", [1])
@pytest.mark.parametrize("dim1", [0])
def test_transpose_forge_hc(device, b, h, w, dim0, dim1):
    torch.manual_seed(2005)
    torch_input_tensor = torch_random((1, b, h, w), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(dim0, dim1)
    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    input_tensor = ttnn.to_layout(input_tensor, layout=ttnn.TILE_LAYOUT)
    output_tensor = ttnn.transpose(input_tensor, dim0, dim1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_layout(output_tensor, layout=ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("n", [1])
@pytest.mark.parametrize("c", [1])
@pytest.mark.parametrize("h", [256])
@pytest.mark.parametrize("w", [32])
def test_transpose_hw_sharded_tiled_8_cores(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(2, 3)
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    sharded_mem_config = ttnn.create_sharded_memory_config(
        (32, 32),
        core_grid=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0)),
            }
        ),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    output_sharded_mem_config = ttnn.create_sharded_memory_config(
        (32, 32),
        core_grid=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0)),
            }
        ),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    tt_input_tensor = ttnn.to_memory_config(tt_input_tensor, sharded_mem_config)

    tt_output_tensor = ttnn.transpose(tt_input_tensor, 2, 3, memory_config=output_sharded_mem_config)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)

    assert_with_pcc(torch_output_tensor, tt_output_tensor, 0.9999)


@pytest.mark.parametrize("n", [1])
@pytest.mark.parametrize("c", [1])
@pytest.mark.parametrize("h", [224])
@pytest.mark.parametrize("w", [32])
def test_transpose_hw_sharded_tiled_n_cores(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(2, 3)
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    sharded_mem_config = ttnn.create_sharded_memory_config(
        (32, 32),
        core_grid=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, h // 32 - 1)),
            }
        ),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    output_sharded_mem_config = ttnn.create_sharded_memory_config(
        (32, 32),
        core_grid=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, h // 32 - 1)),
            }
        ),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    tt_input_tensor = ttnn.to_memory_config(tt_input_tensor, sharded_mem_config)

    tt_output_tensor = ttnn.transpose(tt_input_tensor, 2, 3, memory_config=output_sharded_mem_config)
    tt_output_tensor = ttnn.to_memory_config(tt_output_tensor, ttnn.L1_MEMORY_CONFIG)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)

    assert_with_pcc(torch_output_tensor, tt_output_tensor, 0.9999)


@pytest.mark.parametrize("shape", [[16, 4, 256, 256], [16, 128, 8, 256], [1, 1, 32, 32]])
def test_transpose_hw_rm(shape, device):
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_output = torch_input.transpose(2, 3)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    tt_output = ttnn.transpose(tt_input, 2, 3)
    tt_output = ttnn.to_torch(tt_output)
    assert_with_pcc(torch_output, tt_output, 0.9999)


def test_transpose_16411(device):
    torch.manual_seed(2005)
    input_shape = (5, 3, 1, 1, 12, 8)
    a = torch.rand(input_shape, dtype=torch.bfloat16)
    p_b2 = torch.transpose(a, 1, 3)
    p_b3 = torch.transpose(a, 1, 5)
    p_c = torch.transpose(a, 0, 4)
    p_c2 = torch.transpose(a, 1, 4)
    p_c3 = torch.transpose(a, 2, 4)
    p_c4 = torch.transpose(a, 3, 4)

    b = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    b2 = ttnn.transpose(b, 1, 3)
    b3 = ttnn.transpose(b, 1, 5)
    c = ttnn.transpose(b, 0, 4)
    c2 = ttnn.transpose(b, 1, 4)
    c3 = ttnn.transpose(b, 2, 4)
    c4 = ttnn.transpose(b, 3, 4)

    assert_with_pcc(p_b2, ttnn.to_torch(b2), 0.9999)
    assert_with_pcc(p_b3, ttnn.to_torch(b3), 0.9999)
    assert_with_pcc(p_c, ttnn.to_torch(c), 0.9999)
    assert_with_pcc(p_c2, ttnn.to_torch(c2), 0.9999)
    assert_with_pcc(p_c3, ttnn.to_torch(c3), 0.9999)
    assert_with_pcc(p_c4, ttnn.to_torch(c4), 0.9999)


@pytest.mark.parametrize("rank", [5])
@pytest.mark.parametrize("indices", [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_transpose_high_rank(*, device: ttnn.Device, rank: int, indices, layout):
    torch.manual_seed(2005)
    device.disable_and_clear_program_cache()
    device.enable_program_cache()

    shape = [2] * rank

    a = torch.randn(shape, dtype=torch.bfloat16)
    b = torch.randn(shape, dtype=torch.bfloat16)

    tt_a = ttnn.from_torch(a, device=device, layout=layout)
    tt_b = ttnn.from_torch(b, device=device, layout=layout)

    a = a.transpose(*indices)
    b = b.transpose(*indices)

    tt_a = ttnn.transpose(tt_a, *indices)
    tt_b = ttnn.transpose(tt_b, *indices)

    output_a = ttnn.to_torch(tt_a)
    output_b = ttnn.to_torch(tt_b)

    assert torch.allclose(a, output_a)
    assert torch.allclose(b, output_b)


@pytest.mark.parametrize(
    "n, c, h, w, dim0, dim1",
    [(16, 128, 128, 16, 1, 2)],
)
def test_resnet50_fold(device, n, c, h, w, dim0, dim1):
    core_grid = ttnn.CoreGrid(y=8, x=8)
    compute_grid_size = device.compute_with_storage_grid_size()
    if core_grid.x > compute_grid_size.x or core_grid.y > compute_grid_size.y:
        pytest.skip(f"Need {core_grid} grid size to run this test but core grid is {compute_grid_size}")

    torch.manual_seed(0)
    input_shape = (n, c, h, w)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)

    ## WH -> HW
    torch_output = torch_input.transpose(dim0, dim1)

    mem_config = ttnn.create_sharded_memory_config(
        input_shape,
        core_grid=core_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )

    tt_input = ttnn.from_torch(
        torch_input,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=mem_config,
    )
    tt_output = ttnn.transpose(tt_input, dim0, dim1)
    tt_output = ttnn.to_torch(tt_output.cpu())

    assert_with_pcc(torch_output, tt_output, 0.9999)


def test_transpose_21803(device):
    torch.manual_seed(2005)
    # Test parameters
    dim1, dim2, dim3, dim4, dim5 = 1, 1, 8, 64, 256
    dtype = ttnn.bfloat8_b

    for i in range(100):
        torch_input = torch.randn(dim1, dim2, dim3, dim4, dim5, dtype=torch.bfloat16)
        ttnn_input = ttnn.from_torch(torch_input, dtype, layout=ttnn.Layout.TILE, device=device)
        ttnn_output = ttnn.permute(ttnn_input, [0, 1, 2, 4, 3])

        torch_output = ttnn.to_torch(ttnn_output, dtype=torch.bfloat16)

        if torch.any(torch.isnan(torch_input)) or torch.any(torch.isinf(torch_input)):
            continue

        if torch.any(torch.isinf(torch_output)) or (torch.any(torch.isnan(torch_output))):
            assert False, f"Found infinity values at iteration {i} in ttnn but not in pytorch"


def test_transpose_29126(device):
    # Test DRAM sharding, which uses the same code path as DRAM interleaved
    dram_cores = device.dram_grid_size().x  # WH has 12 dram cores, P150 has 8, P100 has 7
    dram_weight_grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(dram_cores - 1, 0),
            )
        }
    )

    h = 1024 * dram_cores
    w = 2048

    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            dram_weight_grid,
            (ttnn.core.roundup(ttnn.core.divup(h, dram_cores), ttnn.TILE_SIZE), w),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )

    output_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            dram_weight_grid,
            (ttnn.core.roundup(ttnn.core.divup(w, dram_cores), ttnn.TILE_SIZE), h),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )

    torch_input = torch.randn(h, w)
    torch_output = torch_input.transpose(-1, -2)

    ttnn_input = ttnn.as_tensor(
        torch_input,
        dtype=ttnn.float32,
        device=device,
        mesh_mapper=ttnn.ShardTensor2dMesh(device, dims=(-1, -2), mesh_shape=(1, 1)),
        layout=ttnn.TILE_LAYOUT,
        memory_config=memory_config,
    )
    ttnn_output = ttnn.transpose(ttnn_input, -1, -2, memory_config=output_memory_config)
    ttnn_output = ttnn.to_torch(ttnn_output.cpu())

    assert_with_pcc(torch_output, ttnn_output, 0.9999)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [256])
@pytest.mark.parametrize("w", [16])
def test_transpose_hc_mem_config(device, n, c, h, w):
    torch.manual_seed(2005)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.transpose(1, 2)
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    # shard config
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
    shard_spec = ttnn.ShardSpec(shard_grid, (8192, 16), ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )
    tt_output_tensor = ttnn.transpose(tt_input_tensor, 1, 2, memory_config=sharded_mem_config)
    tt_output_tensor_mem_config = tt_output_tensor.memory_config()
    assert tt_output_tensor_mem_config == sharded_mem_config, "Output memory config does not match expected"

    tt_output_tensor = ttnn.to_memory_config(tt_output_tensor, ttnn.L1_MEMORY_CONFIG)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)

    assert_with_pcc(torch_output_tensor, tt_output_tensor, 0.9999)


@pytest.mark.parametrize(["dim0", "dim1"], [(2, 3), (2, 1), (0, 1)], ids=["wh", "hc", "cn"])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm", "tile"])
@pytest.mark.parametrize(
    "output_sharding",
    [ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.BLOCK],
    ids=["output_height", "output_block"],
)
@pytest.mark.parametrize(
    "input_sharding",
    [ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.BLOCK],
    ids=["input_height", "input_block"],
)
@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.bfloat8_b],
    ids=["bfloat16", "float32", "int32", "bfloat8_b"],
)
def test_transpose_sharded(device, dim0, dim1, layout, input_sharding, output_sharding, dtype):
    if dtype == ttnn.bfloat8_b and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("bfloat8_b is only supported for TILE layout")

    if dtype == ttnn.bfloat8_b and dim0 == 2 and dim1 == 1:
        pytest.skip("sharded bfloat8_b is not supported for HC transpose")

    N = 1
    C = 2
    H = 256
    W = 256

    input_shape = (N, C, H, W)
    output_shape = list(input_shape)
    output_shape[dim0], output_shape[dim1] = input_shape[dim1], input_shape[dim0]

    # if layout tile
    if layout == ttnn.TILE_LAYOUT:
        output_shape[3] = ttnn.core.roundup(output_shape[3], ttnn.TILE_SIZE)
        output_shape[2] = ttnn.core.roundup(output_shape[2], ttnn.TILE_SIZE)

    if input_sharding:
        input_memory_config = ttnn.create_sharded_memory_config(
            input_shape, core_grid=ttnn.CoreGrid(x=2, y=4), strategy=input_sharding
        )
    else:
        input_memory_config = ttnn.DRAM_MEMORY_CONFIG
    if output_sharding:
        output_memory_config = ttnn.create_sharded_memory_config(
            output_shape, core_grid=ttnn.CoreGrid(x=2, y=4), strategy=output_sharding
        )
    else:
        output_memory_config = None
    transpose(
        input_shape,
        device,
        dim0=dim0,
        dim1=dim1,
        input_mem_config=input_memory_config,
        output_mem_config=output_memory_config,
        layout=layout,
        input_dtype=dtype,
    )


# RM + WIDTH-sharded coverage. `test_transpose_sharded` above only parametrizes
# the input/output strategies over {HEIGHT, BLOCK}, so the WIDTH-sharded path is
# entirely uncovered for ROW_MAJOR layout. WIDTH-sharded RM buffers have
# `pages_per_shard_width > 1`, i.e. a single logical row spans multiple sub-row
# pages on potentially distinct banks, which is the exact code path that
# requires the multi-page split in `tt::data_movement::common::noc_async_*_sharded`
# (dropped during PR #42130 / device 2.0 port and tracked as a follow-up).
_RM_WIDTH_SHARDED_COMBOS = [
    pytest.param(ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, id="input_height-output_width"),
    pytest.param(ttnn.ShardStrategy.BLOCK, ttnn.ShardStrategy.WIDTH, id="input_block-output_width"),
    pytest.param(ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.HEIGHT, id="input_width-output_height"),
    pytest.param(ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK, id="input_width-output_block"),
    pytest.param(ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.WIDTH, id="input_width-output_width"),
]


@pytest.mark.parametrize(["dim0", "dim1"], [(2, 3), (2, 1), (0, 1)], ids=["wh", "hc", "cn"])
@pytest.mark.parametrize(("input_sharding", "output_sharding"), _RM_WIDTH_SHARDED_COMBOS)
@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat16, ttnn.float32, ttnn.int32],
    ids=["bfloat16", "float32", "int32"],
)
def test_transpose_sharded_rm_width(device, dim0, dim1, input_sharding, output_sharding, dtype):
    N = 1
    C = 2
    H = 256
    W = 256

    input_shape = (N, C, H, W)
    output_shape = list(input_shape)
    output_shape[dim0], output_shape[dim1] = input_shape[dim1], input_shape[dim0]

    core_grid = ttnn.CoreGrid(x=2, y=4)
    input_memory_config = ttnn.create_sharded_memory_config(input_shape, core_grid=core_grid, strategy=input_sharding)
    output_memory_config = ttnn.create_sharded_memory_config(
        output_shape, core_grid=core_grid, strategy=output_sharding
    )

    transpose(
        input_shape,
        device,
        dim0=dim0,
        dim1=dim1,
        input_mem_config=input_memory_config,
        output_mem_config=output_memory_config,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        input_dtype=dtype,
    )


# Row-major tensors whose rows span several shards, with a shard row that is not a multiple of the buffer alignment
# (L1: 16 B; DRAM: 32 B on Wormhole, 64 B on Blackhole). The sharded reads and writes cannot split such rows, so
# transpose stages these tensors through interleaved memory.
def _ramp_bf16(shape):
    # Multiples of 1/8 in [-6, 6], exact in bfloat16, with a period that does not divide the row lengths used here.
    return ((torch.arange(torch.Size(shape).numel()) % 97 - 48) / 8).reshape(shape).to(torch.bfloat16)


def _width_shards(buffer_type, num_shards, shard_shape):
    # Shards in rows of 8 cores, or on DRAM banks 0 .. num_shards - 1.
    if buffer_type == ttnn.BufferType.L1 and num_shards > 8:
        end = ttnn.CoreCoord(7, num_shards // 8 - 1)
    else:
        end = ttnn.CoreCoord(num_shards - 1, 0)
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), end)})
    spec = ttnn.ShardSpec(cores, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, buffer_type, spec)


def test_transpose_rm_width_sharded_subaligned_input(device):
    x = _ramp_bf16([1, 1, 32, 64])
    t = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=_width_shards(ttnn.BufferType.L1, 16, [32, 4])
    )

    output = ttnn.transpose(t, 2, 3)

    assert_equal(x.transpose(2, 3), ttnn.to_torch(output))


def test_transpose_rm_subaligned_input_into_aligned_width_shards(device):
    # The input moves to interleaved memory; the output keeps its sharded config, with aligned 16-byte shard rows.
    x = _ramp_bf16([1, 1, 32, 64])
    t = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=_width_shards(ttnn.BufferType.L1, 16, [32, 4])
    )
    out_config = _width_shards(ttnn.BufferType.L1, 4, [64, 8])

    output = ttnn.transpose(t, 2, 3, memory_config=out_config)

    assert output.memory_config() == out_config
    assert_equal(x.transpose(2, 3), ttnn.to_torch(output))


def test_transpose_rm_height_input_promoted_to_subaligned_width_shards(device):
    # transpose gives an N = C = 1 HEIGHT-sharded input a WIDTH-sharded output: [256, 4] shards of 8-byte rows.
    config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))}),
            [4, 256],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    x = _ramp_bf16([1, 1, 64, 256])
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=config)

    output = ttnn.transpose(t, 2, 3)

    out_config = output.memory_config()
    assert out_config.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED, out_config
    assert (out_config.shard_spec.shape[1] * 2) % 16 != 0, out_config
    assert_equal(x.transpose(2, 3), ttnn.to_torch(output))


def test_transpose_rm_dram_width_sharded_subaligned_input(device):
    # DRAM shard rows that are 16-byte multiples but not multiples of the DRAM alignment.
    e = 8 if device.arch() == ttnn.device.Arch.WORMHOLE_B0 else 16
    x = _ramp_bf16([1, 1, 32, 32])
    t = ttnn.from_torch(
        x,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_width_shards(ttnn.BufferType.DRAM, 32 // e, [32, e]),
    )

    output = ttnn.transpose(t, 2, 3)

    assert_equal(x.transpose(2, 3), ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bfloat16", "float32"])
@pytest.mark.parametrize("w", [32, 40, 64])
@pytest.mark.parametrize("h", [4, 8, 12, 16, 17, 20, 24, 28, 31, 32, 40, 50])
def test_transpose_hw_sharded_rm_output_row_widths(device, h, w, dtype):
    """Row-major height-sharded WH transpose with whole HxW planes in each shard, for output rows of
    every width class: H % 32 up to one face, wider than one face (#24095), above one tile, and W % 32
    both zero and nonzero."""
    # The sharded row-major factory needs shard elements to be a multiple of a tile.
    planes_per_shard = 1024 // math.gcd(h * w, 1024)
    torch.manual_seed(0)
    torch_input = torch.randn((1, 2 * planes_per_shard, h, w), dtype=torch.float32).to(
        torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    )
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (planes_per_shard * h, w), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_input = ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded_mem_config
    )

    tt_output = ttnn.transpose(tt_input, 2, 3)

    assert tt_output.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    expected = torch_input.transpose(2, 3)
    actual = ttnn.to_torch(tt_output)
    mismatches = int((actual != expected).sum())
    assert mismatches == 0, f"{mismatches} of {expected.numel()} values differ"


@pytest.mark.parametrize(
    "h, dtype", [(2304, ttnn.float32), (4608, ttnn.bfloat16)], ids=["float32-2304", "bfloat16-4608"]
)
def test_transpose_hw_sharded_rm_output_rows_longer_than_a_noc_burst(device, h, dtype):
    """Row-major WH transpose of one [h, 8] plane, height sharded on one core, into a WIDTH_SHARDED output on the
    same core. Each output row of h datums is 9216 B, more than one NoC burst on Wormhole (8192 B)."""
    torch.manual_seed(0)
    torch_input = torch.randn((1, 1, h, 8), dtype=torch.float32).to(
        torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    )
    core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    input_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core, (h, 8), ttnn.ShardOrientation.ROW_MAJOR),
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core, (8, h), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_input = ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_mem_config
    )

    tt_output = ttnn.transpose(tt_input, 2, 3, memory_config=output_mem_config)

    assert tt_output.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    expected = torch_input.transpose(2, 3)
    actual = ttnn.to_torch(tt_output)
    mismatches = int((actual != expected).sum())
    assert mismatches == 0, f"{mismatches} of {expected.numel()} values differ"

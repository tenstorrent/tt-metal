# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math
import re

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import is_quasar, torch_random

from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc, assert_with_ulp
from tests.ttnn.utils.docstring_support import (
    UnreadableDocstring,
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_quasar_dtypes,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_exact,
    full_range_input,
    int_values,
)


def assert_quality(expected_tensor, actual_tensor):
    # fill_implicit_tile_padding is bit-exact for integer dtypes and deterministic for float paths.
    # For float outputs we use tight ULP checks (with nonfinite support); for integers we require equality.
    if actual_tensor.dtype == torch.float32 or actual_tensor.dtype == torch.bfloat16:
        assert_with_ulp(
            expected_result=expected_tensor, actual_result=actual_tensor, ulp_threshold=1, allow_nonfinite=True
        )
    else:
        assert_equal(expected_tensor, actual_tensor)


def create_nd_padded_tiled_tensor(shape, tile_size, fill_value, dtype):
    """
    Creates a tensor with shape `shape` with random values, and another tensor with the same values,
    but with the last 2 dimensions padded to the nearest multiple of tile_size using fill_value.

    Args:
        shape (tuple): Shape of the original tensor.
        tile_size (int): Size to which the last two dimensions will be padded.
        fill_value (float or int): Value used for padding.
        dtype (torch.dtype): Data type of the tensors.

    Returns:
        tuple: A tuple containing the original tensor and the padded tensor.
    """
    # Create a tensor with random values
    if dtype == torch.float32:
        tensor = torch_random(shape, -15.0, 15.0, dtype=dtype)
    else:
        tensor = torch.randint(0, 10, shape, dtype=dtype)

    # Calculate the padded sizes for the last two dimensions
    padded_shape = list(shape)
    padded_shape[-2] = (padded_shape[-2] + tile_size - 1) // tile_size * tile_size
    padded_shape[-1] = (padded_shape[-1] + tile_size - 1) // tile_size * tile_size

    # Create a padded tensor filled with fill_value
    padded_tensor = torch.full(padded_shape, fill_value, dtype=dtype)

    # Copy the original tensor into the padded tensor
    padded_tensor[..., : shape[-2], : shape[-1]] = tensor

    return tensor, padded_tensor


ttnn_dtype_to_torch_dtype = {
    ttnn.uint16: torch.int16,
    ttnn.uint32: torch.int32,
    ttnn.int32: torch.int32,
    ttnn.bfloat16: torch.float32,
    ttnn.bfloat8_b: torch.bfloat16,
    ttnn.bfloat4_b: torch.bfloat16,
    ttnn.float32: torch.float32,
}


@pytest.mark.parametrize(
    "shape",
    [
        (1, 16),
        (16, 1),
        (1, 17),
        (17, 1),
        (16, 16),
        (17, 17),
        (31, 31),
        (33, 33),
        (65, 65),
        (97, 97),
        (1, 2, 3, 2, 1, 2, 97, 97),
    ],
)
@pytest.mark.parametrize("fill_value", [1.5, float("inf"), float("-inf")])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_fill_pad_float(
    device,
    shape,
    fill_value,
    dtype,
    input_mem_config,
    output_mem_config,
):
    torch.manual_seed(1234)
    torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(
        shape, 32, fill_value, ttnn_dtype_to_torch_dtype[dtype]
    )
    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=input_mem_config,
    )

    output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, memory_config=output_mem_config)
    padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()

    assert_quality(padded_torch_tensor, padded_torch_output_tensor)


# Two ranges away from core (0, 0), like a sub-device partition. 8 cores give an uneven work split.
SUB_CORE_GRIDS = ttnn.CoreRangeSet(
    [
        ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(2, 3)),
        ttnn.CoreRange(ttnn.CoreCoord(4, 0), ttnn.CoreCoord(4, 1)),
    ]
)


@pytest.mark.parametrize("shape", [(17, 17), (97, 97), (1, 2, 3, 97, 97)])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_fill_pad_sub_core_grids(device, shape, dtype):
    torch.manual_seed(1234)
    fill_value = 1.5
    torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(
        shape, 32, fill_value, ttnn_dtype_to_torch_dtype[dtype]
    )
    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, sub_core_grids=SUB_CORE_GRIDS)
    padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()

    assert_quality(padded_torch_tensor, padded_torch_output_tensor)


BLOCK_FLOAT_FILL_PAD = {
    ttnn.bfloat8_b: {"pcc": 0.9999, "fill_values": (1.5, float("inf"), float("-inf"))},
    ttnn.bfloat4_b: {"pcc": 0.95, "fill_values": (1.5,)},
}
BLOCK_FLOAT_FILL_PAD_CASES = [
    (dtype, fill_value) for dtype, cfg in BLOCK_FLOAT_FILL_PAD.items() for fill_value in cfg["fill_values"]
]


@pytest.mark.parametrize(
    "shape",
    [
        (1, 32),
        (16, 32),
        (1, 32),
        (17, 32),
        (16, 32),
        (17, 32),
        (31, 32),
        (33, 32),
        (65, 64),
        (97, 96),
        (1, 2, 3, 2, 1, 2, 97, 96),
    ],
)
@pytest.mark.parametrize("dtype, fill_value", BLOCK_FLOAT_FILL_PAD_CASES)
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_fill_pad_block_float(
    device,
    shape,
    fill_value,
    dtype,
    input_mem_config,
    output_mem_config,
):
    torch.manual_seed(1234)
    torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(
        shape, 32, fill_value, ttnn_dtype_to_torch_dtype[dtype]
    )
    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=input_mem_config,
    )

    output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, memory_config=output_mem_config)
    # Guard against the rank>3 dtype leak: block-float inputs typecast through BFLOAT16 internally,
    # but the helper must cast back to the input dtype on every return path (incl. the rank>3 reshape branch).
    assert (
        output_tensor.dtype == dtype
    ), f"fill_implicit_tile_padding leaked dtype: expected {dtype}, got {output_tensor.dtype}"
    padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()

    # Block-float (bfp8/bfp4) is a reduced-precision format; keep PCC-based validation for stability,
    # with the per-dtype bound from BLOCK_FLOAT_FILL_PAD.
    assert_with_pcc(padded_torch_tensor, padded_torch_output_tensor, BLOCK_FLOAT_FILL_PAD[dtype]["pcc"])


@pytest.mark.parametrize(
    "shape",
    [
        (1, 16),
        (16, 1),
        (1, 17),
        (17, 1),
        (16, 16),
        (17, 17),
        (31, 31),
        (33, 33),
        (65, 65),
        (97, 97),
        (1, 2, 3, 2, 1, 2, 97, 97),
    ],
)
@pytest.mark.parametrize("fill_value", [1, 0])
@pytest.mark.parametrize("dtype", [ttnn.uint32, ttnn.int32, ttnn.uint16])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_fill_pad_int(
    device,
    shape,
    fill_value,
    dtype,
    input_mem_config,
    output_mem_config,
):
    torch.manual_seed(1234)
    torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(
        shape, 32, fill_value, ttnn_dtype_to_torch_dtype[dtype]
    )
    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=input_mem_config,
    )

    output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, memory_config=output_mem_config)
    padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()

    assert_equal(padded_torch_tensor, padded_torch_output_tensor)


# An INT32 or UINT32 fill value is truncated toward zero and saturated, and NaN gives 0. A plain float-to-integer
# cast is undefined for these values, so the padding depended on the host.
@pytest.mark.parametrize(
    "dtype, fill_value, expected",
    [(ttnn.uint32, -1.0, 0), (ttnn.int32, float("nan"), 0), (ttnn.int32, 3.0e9, 2**31 - 1)],
    ids=["uint32_minus_1", "int32_nan", "int32_3e9"],
)
def test_fill_pad_int_float_fill_value(device, dtype, fill_value, expected):
    torch_input = torch.arange(30 * 16, dtype=torch.int32).reshape(1, 30, 16)
    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.fill_implicit_tile_padding(input_tensor, fill_value)
    output = ttnn.from_device(output).to_torch_with_padded_shape()

    assert int_values(output[..., :30, :16], dtype) == list(range(30 * 16))
    assert int_values(output[..., 30:, :], dtype) == [expected]
    assert int_values(output[..., 16:], dtype) == [expected]


@pytest.mark.parametrize("fill_value", [1])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 16),
        (97, 97),
    ],
)
@pytest.mark.parametrize(
    "shard_scheme",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint32])
def test_fill_pad_complex_sharding(device, fill_value, shape, shard_scheme, dtype):
    torch.manual_seed(1234)
    torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(
        shape, 32, fill_value, ttnn_dtype_to_torch_dtype[dtype]
    )
    num_cores_xblock = 2
    num_cores_yblock = 4
    num_cores = num_cores_xblock * num_cores_yblock

    # Add complex shard grid with 2 X 4 = 8 cores
    shard_grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1)),
            ttnn.CoreRange(ttnn.CoreCoord(2, 0), ttnn.CoreCoord(3, 1)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 4), ttnn.CoreCoord(0, 5)),
        ]
    )

    tiles_per_2d = padded_torch_tensor.shape[-2] * padded_torch_tensor.shape[-1] / (32 * 32)
    dims_b4_last_dim = 1
    for i in range(len(padded_torch_tensor.shape) - 1):
        dims_b4_last_dim *= padded_torch_tensor.shape[i]

    shard_shape = [32, 32]
    if shard_scheme == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        shard_shape = (dims_b4_last_dim, 32 * math.ceil((math.ceil(padded_torch_tensor.shape[-1] / 32) / num_cores)))
    elif shard_scheme == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        tile_widths_per_core = math.ceil(dims_b4_last_dim / num_cores)
        shard_shape = (32 * tile_widths_per_core, padded_torch_tensor.shape[-1])
    else:
        shard_shape = (math.ceil(math.sqrt(tiles_per_core)), math.ceil(math.sqrt(tiles_per_core)))

    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(
        shard_scheme,
        ttnn.BufferType.L1,
        shard_spec,
    )

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=output_mem_config,
    )

    output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()

    assert_quality(padded_torch_tensor, padded_torch_output_tensor)


@pytest.mark.parametrize("fill_value", [1])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 16),
        (16, 1),
        (17, 17),
        (17, 1),
        (16, 16),
        (31, 31),
        (33, 33),
        (97, 97),
    ],
)
@pytest.mark.parametrize(
    "shard_scheme",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.uint32, ttnn.int32])
def test_fill_pad_sharded(device, fill_value, shape, shard_scheme, dtype):
    torch.manual_seed(1234)
    torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(
        shape, 32, fill_value, ttnn_dtype_to_torch_dtype[dtype]
    )

    num_cores_x = 8
    num_cores_y = 7
    num_cores = num_cores_x * num_cores_y
    shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))]
    )

    tiles_per_2d = padded_torch_tensor.shape[-2] * padded_torch_tensor.shape[-1] / (32 * 32)
    dims_b4_last_dim = 1
    for i in range(len(padded_torch_tensor.shape) - 1):
        dims_b4_last_dim *= padded_torch_tensor.shape[i]

    shard_shape = [32, 32]
    if shard_scheme == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        shard_shape = (dims_b4_last_dim, 32 * math.ceil((math.ceil(padded_torch_tensor.shape[-1] / 32) / num_cores)))
    elif shard_scheme == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        tile_widths_per_core = math.ceil(dims_b4_last_dim / num_cores)
        shard_shape = (32 * tile_widths_per_core, padded_torch_tensor.shape[-1])
    elif shard_scheme == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        tile_widths_per_core = math.ceil(dims_b4_last_dim / num_cores_x)
        shard_shape = (32 * tile_widths_per_core, 32 * math.ceil((padded_torch_tensor.shape[-1] / 32 / num_cores_y)))
    else:
        shard_shape = (math.ceil(math.sqrt(tiles_per_core)), math.ceil(math.sqrt(tiles_per_core)))

    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(
        shard_scheme,
        ttnn.BufferType.L1,
        shard_spec,
    )

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=output_mem_config,
    )

    output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()

    assert_quality(padded_torch_tensor, padded_torch_output_tensor)


def _make_interior_core_block_shard_memory_config(shape, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    """2×2 block shards (64×64 elements = 2×2 tiles) over a 128×128-padded tensor.

    Exercises interior-core skip (rp=0, bp=0 → no kernels placed) and all four
    (has_right_pad, has_bottom_pad) writer KernelSpec combos. Requires shape whose
    padded extent is 128×128 (e.g. (97, 97)) so the 2×2 grid of 2×2-tile shards
    covers the full 4×4 tile tensor with one pure-interior core at (0, 0).
    """
    padded_shape = list(shape)
    padded_shape[-2] = (padded_shape[-2] + 31) // 32 * 32
    padded_shape[-1] = (padded_shape[-1] + 31) // 32 * 32
    assert (
        padded_shape[-2] == 128 and padded_shape[-1] == 128
    ), f"interior-core block shard fixture expects 128×128 padded tensor, got {padded_shape[-2]}×{padded_shape[-1]}"

    shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))])
    shard_spec = ttnn.ShardSpec(shard_grid, (64, 64), orientation)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, shard_spec)


SHARD_ORIENTATIONS = pytest.mark.parametrize(
    "orientation",
    [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR],
    ids=["row_major", "col_major"],
)


@pytest.mark.parametrize("fill_value", [1])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint32])
@SHARD_ORIENTATIONS
def test_fill_pad_sharded_interior_block_core(device, fill_value, dtype, orientation):
    """Cover interior-core skip and all four sharded writer (rp, bp) KernelSpec combos.

    (97, 97) pads to 128×128 (4×4 tiles). 2×2 block shards of 64×64 elements (2×2 tiles)
    give one interior core (0, 0) with rp=0, bp=0 and edge cores for (0,1), (1,0), (1,1).
    """
    shape = (97, 97)
    torch.manual_seed(1234)
    torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(
        shape, 32, fill_value, ttnn_dtype_to_torch_dtype[dtype]
    )
    input_mem_config = _make_interior_core_block_shard_memory_config(shape, orientation)

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=input_mem_config,
    )

    output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()

    assert_quality(padded_torch_tensor, padded_torch_output_tensor)


def _block_shard_grid(shard_counts, orientation, extra_cores=(0, 0)):
    """The core grid for (shard rows, shard columns) block shards: COL_MAJOR places shard (row r, column c) on core
    (r, c), ROW_MAJOR on core (c, r). extra_cores widens the grid by that many cores holding no shard."""
    rows, cols = shard_counts
    x, y = (rows, cols) if orientation == ttnn.ShardOrientation.COL_MAJOR else (cols, rows)
    return x + extra_cores[0], y + extra_cores[1]


@pytest.mark.parametrize(
    "shape, shard_shape, extra_cores",
    [
        ((1, 1, 100, 256), (64, 128), (0, 0)),
        ((1, 1, 100, 288), (64, 96), (0, 0)),
        ((1, 1, 33, 17), (32, 32), (0, 0)),
        ((1, 1, 1, 33), (32, 32), (1, 1)),
    ],
    ids=["100x256_2x2_shards", "100x288_2x3_shards", "33x17_2x1_shards", "1x33_1x2_shards_with_empty_cores"],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint32])
@SHARD_ORIENTATIONS
def test_fill_pad_block_sharded_orientations(device, shape, shard_shape, extra_cores, dtype, orientation):
    """Each core fills the padding of the block shard the buffer places on it, in both shard orientations, including
    on a grid with cores that hold no shard."""
    padded_h, padded_w = math.ceil(shape[-2] / 32) * 32, math.ceil(shape[-1] / 32) * 32
    shard_counts = (math.ceil(padded_h / shard_shape[0]), math.ceil(padded_w / shard_shape[1]))
    grid_x, grid_y = _block_shard_grid(shard_counts, orientation, extra_cores)
    grid_size = device.compute_with_storage_grid_size()
    if grid_size.x < grid_x or grid_size.y < grid_y:
        pytest.skip(f"needs a worker grid of at least {grid_x}x{grid_y}")
    fill_value = 1
    torch.manual_seed(0)
    torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(
        shape, 32, fill_value, ttnn_dtype_to_torch_dtype[dtype]
    )
    shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))])
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, orientation)
    input_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, shard_spec)

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=input_mem_config,
    )

    output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()

    assert_quality(padded_torch_tensor, padded_torch_output_tensor)


def _make_l1_sharded_memory_config(shape, shard_scheme):
    """Build an L1-sharded memory config for fill_pad cache-hit tests."""
    padded_shape = list(shape)
    padded_shape[-2] = (padded_shape[-2] + 31) // 32 * 32
    padded_shape[-1] = (padded_shape[-1] + 31) // 32 * 32

    num_cores_x = 8
    num_cores_y = 7
    num_cores = num_cores_x * num_cores_y
    shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))]
    )

    tiles_per_2d = padded_shape[-2] * padded_shape[-1] / (32 * 32)
    dims_b4_last_dim = 1
    for dim in shape[:-2]:
        dims_b4_last_dim *= dim

    if shard_scheme == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        shard_shape = (dims_b4_last_dim, 32 * math.ceil((math.ceil(padded_shape[-1] / 32) / num_cores)))
    elif shard_scheme == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        tile_widths_per_core = math.ceil(dims_b4_last_dim / num_cores)
        shard_shape = (32 * tile_widths_per_core, padded_shape[-1])
    elif shard_scheme == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        tile_widths_per_core = math.ceil(dims_b4_last_dim / num_cores_x)
        shard_shape = (32 * tile_widths_per_core, 32 * math.ceil((padded_shape[-1] / 32 / num_cores_y)))
    else:
        shard_shape = (math.ceil(math.sqrt(tiles_per_2d)), math.ceil(math.sqrt(tiles_per_2d)))

    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(shard_scheme, ttnn.BufferType.L1, shard_spec)


@pytest.mark.parametrize(
    "factory_case",
    [
        "dram_interleaved",
        "l1_height_sharded",
        "l1_block_sharded",
    ],
)
def test_fill_pad_program_cache_addr_change(device, factory_case):
    """Program-cache hit path: re-running fill_implicit_tile_padding on freshly allocated
    inputs (different buffer addresses) must hit the same cached program and stay correct.

    Guards Metal 2.0 TensorBinding CRTA re-resolution for both factories:
    FillPadProgramFactory (DRAM interleaved) and FillPadL1ShardedProgramFactory (L1 sharded).
    """
    fill_value = 1.5
    dtype = ttnn.bfloat16
    torch_dtype = ttnn_dtype_to_torch_dtype[dtype]
    output_mem_config = ttnn.DRAM_MEMORY_CONFIG

    if factory_case == "dram_interleaved":
        shape = (17, 17)  # single tile with both right and bottom implicit padding
        input_mem_config = ttnn.DRAM_MEMORY_CONFIG
    elif factory_case == "l1_height_sharded":
        shape = (17, 17)
        input_mem_config = _make_l1_sharded_memory_config(shape, ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
    else:
        # Reuse interior-block fixture: all four writer specs + interior-core skip
        shape = (97, 97)
        input_mem_config = _make_interior_core_block_shard_memory_config(shape)

    device.enable_program_cache()
    device.clear_program_cache()

    keep_alive = []
    input_addrs = set()
    entries = None
    for i in range(4):
        torch.manual_seed(1000 + i)
        torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(shape, 32, fill_value, torch_dtype)
        input_tensor = ttnn.to_device(
            ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT),
            device,
            memory_config=input_mem_config,
        )
        input_addrs.add(input_tensor.buffer_address())

        output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, memory_config=output_mem_config)
        padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()
        keep_alive += [input_tensor, output_tensor]

        assert_quality(padded_torch_tensor, padded_torch_output_tensor)
        if i == 0:
            entries = device.num_program_cache_entries()
        else:
            assert device.num_program_cache_entries() == entries, "fill_pad must reuse the cached program on a hit"

    assert entries == 1, "fill_pad should build exactly one program for a fixed config"
    assert len(input_addrs) == 4, "each dispatch must land on a distinct input buffer address"
    device.disable_and_clear_program_cache()


@pytest.mark.parametrize("fill_value", [1])
@pytest.mark.parametrize(
    "shape, shard_shape",
    [
        # rank-4 logical shape with a rank-4 ND shard spec. fill_implicit_tile_padding must NOT
        # collapse a sharded tensor to rank 3 -- if it did, the logical rank (3) would desync from
        # the shard rank (4) and the Metal 2.0 tensor binding's distribution-spec build would assert
        # (tensor rank < shard rank). Leading (1, 1) keeps the L1 factory's N_slices == 1.
        ((1, 1, 18, 26), (1, 1, 32, 160)),  # degenerate shard wider than the tensor (reduce-on-batch repro)
        ((1, 1, 97, 97), (1, 1, 128, 128)),  # rank-4, multi-tile single shard covering the padded tensor
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint32])
def test_fill_pad_rank_gt3_sharded(device, fill_value, shape, shard_shape, dtype):
    torch.manual_seed(1234)
    torch_input_tensor, padded_torch_tensor = create_nd_padded_tiled_tensor(
        shape, 32, fill_value, ttnn_dtype_to_torch_dtype[dtype]
    )

    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    input_mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape(shard_shape), grid))
    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=input_mem_config, device=device
    )

    output_tensor = ttnn.fill_implicit_tile_padding(input_tensor, fill_value)
    padded_torch_output_tensor = ttnn.from_device(output_tensor).to_torch_with_padded_shape()

    assert_quality(padded_torch_tensor, padded_torch_output_tensor)


# Fill values each dtype holds exactly, including the smallest negative INT32 value the docstring allows.
_DOCSTRING_FILL_VALUES = {
    ttnn.bfloat16: (float("-inf"), 1.5),
    ttnn.float32: (float("-inf"), 1.5),
    ttnn.bfloat8_b: (1.5, -2.0),
    ttnn.bfloat4_b: (1.5, -2.0),
    ttnn.int32: (-(2**24), 2**31 - 1),
    ttnn.uint32: (2**32 - 1, 7),
    ttnn.uint16: (2**16 - 1, 7),
}


def _docstring_fill_values(dtype):
    if dtype not in _DOCSTRING_FILL_VALUES:
        pytest.fail(f"no fill values for {dtype}, which the ttnn.fill_implicit_tile_padding docstring lists")
    return _DOCSTRING_FILL_VALUES[dtype]


def _docstring_multiple_of_16_dtypes():
    """Dtypes the ttnn.fill_implicit_tile_padding docstring says need a last dim that is a multiple of 16, or a fill
    value of 0."""
    match = re.search(
        r"((?:``\w+``(?:,|\s+and|\s+or)?\s*)+)tensors\s+need\s+a\s+last\s+dimension\s+that\s+is\s+a\s+"
        r"multiple\s+of\s+16",
        ttnn.fill_implicit_tile_padding.__doc__,
    )
    return {getattr(ttnn.DataType, name) for name in re.findall(r"``(\w+)``", match.group(1))} if match else set()


def _check_fill(input_tensor, fill_value, signed_zeros=True, **kwargs):
    """Fills the tile padding of ``input_tensor`` and compares the padded output exactly: ``fill_value`` in the tile
    padding and the input's values everywhere else."""
    before = ttnn.from_device(input_tensor).to_torch_with_padded_shape().to(torch.float64)
    height, width = input_tensor.shape[-2], input_tensor.shape[-1]

    output = ttnn.fill_implicit_tile_padding(input_tensor, fill_value, **kwargs)

    assert output.shape == input_tensor.shape
    assert output.dtype == input_tensor.dtype
    assert output.layout == ttnn.TILE_LAYOUT
    assert output.memory_config().memory_layout == input_tensor.memory_config().memory_layout
    assert output.memory_config().buffer_type == input_tensor.memory_config().buffer_type
    expected = before.clone()
    expected[..., height:, :] = fill_value
    expected[..., :, width:] = fill_value
    assert_exact(expected, ttnn.from_device(output).to_torch_with_padded_shape(), signed_zeros=signed_zeros)


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.fill_implicit_tile_padding))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.fill_implicit_tile_padding))
def test_fill_implicit_tile_padding_docstring_supported_inputs(dtype, layout, buffer_type, device, expect_error):
    """Runs every dtype, layout and interleaved buffer type the ttnn.fill_implicit_tile_padding docstring lists on
    inputs of rank 2, 3 and 4, also with ``memory_config`` and ``sub_core_grids``, and compares the padded output
    exactly. On Quasar, a dtype that the docstring's Quasar sentence leaves out must raise."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    fill_values = _docstring_fill_values(dtype)
    if is_quasar() and dtype not in docstring_quasar_dtypes(ttnn.fill_implicit_tile_padding, "input"):
        input_tensor = ttnn.from_torch(
            full_range_input((40, 16), dtype, nan=False),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=memory_config,
        )
        with expect_error(RuntimeError, "(?i)quasar"):
            ttnn.fill_implicit_tile_padding(input_tensor, fill_values[0])
        return
    # The rank-2 and rank-3 inputs are one tile wide, so every value, full_range_input's special values included,
    # passes through the fill. The rank-4 input also has inner tiles, and tiles with only right or only bottom padding.
    for shape in ((40, 16), (3, 40, 20), (1, 2, 70, 80)):
        # preserve_nan_values keeps full_range_input's NaN in the input: a BFLOAT16 input built on device can lose it.
        # A BFLOAT16 input leaves out NaN, as the docstring requires, and its zeros are compared by value.
        input_tensor = ttnn.from_torch(
            full_range_input(shape, dtype, nan=dtype != ttnn.bfloat16),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=memory_config,
            preserve_nan_values=True,
        )
        signed_zeros = dtype != ttnn.bfloat16
        if dtype in _docstring_multiple_of_16_dtypes() and shape[-1] % 16 != 0:
            # A last dim that is not a multiple of 16 needs a fill value of 0, as the docstring says.
            _check_fill(input_tensor, 0.0, signed_zeros=signed_zeros)
            continue
        for fill_value in fill_values:
            _check_fill(input_tensor, fill_value, signed_zeros=signed_zeros)
    # SUB_CORE_GRIDS needs a grid of at least 5x4 cores; a smaller grid, such as a 2-core simulator's, runs the rest.
    grid = device.compute_with_storage_grid_size()
    if all(r.end.x < grid.x and r.end.y < grid.y for r in SUB_CORE_GRIDS.ranges()):
        _check_fill(
            input_tensor,
            fill_values[0],
            signed_zeros=signed_zeros,
            memory_config=memory_config,
            sub_core_grids=SUB_CORE_GRIDS,
        )


def _docstring_sharded_line():
    return next(
        line.strip()
        for line in ttnn.fill_implicit_tile_padding.__doc__.splitlines()
        if line.strip().startswith("- Sharded:")
    )


def _docstring_shard_orientations(memory_layout):
    """The shard orientations the docstring's Sharded item allows for ``memory_layout``: both, unless the item names
    one for that layout ("<LAYOUT> in L1 with a <ORIENTATION> shard orientation")."""
    name = str(memory_layout).split(".")[-1]
    match = re.search(rf"\b{name} in \w+ with a (ROW_MAJOR|COL_MAJOR) shard orientation", _docstring_sharded_line())
    if match:
        return (getattr(ttnn.ShardOrientation, match.group(1)),)
    return (ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR)


def _docstring_sharded_params():
    """One ``pytest.param(memory_layout, buffer_type)`` per shard layout on the docstring's Sharded Memory Support
    item."""
    try:
        line = _docstring_sharded_line()
        names = re.findall(r"\b((?:HEIGHT|WIDTH|BLOCK)_SHARDED)\b", line)
        buffer_type = re.search(r"\bin (L1|DRAM)\b", line).group(1)
        assert names, f"no shard layouts named on: {line!r}"
        return [
            pytest.param(
                getattr(ttnn.TensorMemoryLayout, name),
                getattr(ttnn.BufferType, buffer_type),
                id=f"{name}-{buffer_type}",
            )
            for name in names
        ]
    except Exception as error:
        reason = UnreadableDocstring(f"could not read the Sharded line from the docstring: {error}")
        return [pytest.param(reason, reason, id="docstring-unreadable")]


# A [1, 70, 80] input pads to 3x3 tiles. Each shard layout spreads it over a 2x2 core grid: height and width
# sharding leave one core without a shard, and block sharding gives partial shards on the right and bottom.
_DOCSTRING_SHARD_SHAPES = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: (32, 96),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: (96, 32),
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: (64, 64),
}


@pytest.mark.parametrize("memory_layout, buffer_type", _docstring_sharded_params())
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.fill_implicit_tile_padding))
def test_fill_implicit_tile_padding_docstring_sharded_inputs(dtype, layout, memory_layout, buffer_type, device):
    """Runs every dtype and layout the ttnn.fill_implicit_tile_padding docstring lists on each shard layout of its
    Sharded item, in each shard orientation the item allows, and compares the padded output exactly."""
    check_readable(dtype, layout, memory_layout, buffer_type)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))])
    for orientation in _docstring_shard_orientations(memory_layout):
        shard_spec = ttnn.ShardSpec(grid, _DOCSTRING_SHARD_SHAPES[memory_layout], orientation)
        memory_config = ttnn.MemoryConfig(memory_layout, buffer_type, shard_spec)
        # The leading dim is 1, as the docstring requires for a sharded input.
        input_tensor = ttnn.from_torch(
            full_range_input((1, 70, 80), dtype, nan=dtype != ttnn.bfloat16),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=memory_config,
            preserve_nan_values=True,
        )
        _check_fill(input_tensor, _docstring_fill_values(dtype)[0], signed_zeros=dtype != ttnn.bfloat16)

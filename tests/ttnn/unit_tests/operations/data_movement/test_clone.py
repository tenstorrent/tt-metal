# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose_and_pcc, run_for_wormhole_b0, skip_for_blackhole
from loguru import logger

from tests.ttnn.unit_tests.operations.test_utils import (
    get_compute_kernel_options,
    compute_kernel_options,
    compute_kernel_ids,
    get_lib_dtype,
)
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_conversion_params,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_exact,
    convertible_input,
    full_range_input,
)


def run_clone(
    shape,
    input_memory_config,
    output_memory_config,
    input_dtype,
    output_dtype,
    tilized,
    compute_kernel_options,
    device,
):
    """
    Function to test the clone operation on NPU. Generates random input data, clones it on NPU,
    and compares the output with the CPU clone for correctness.

    Parameters:
    shape: tuple
        Shape of the input tensor.
    input_memory_config: MemoryConfig
        Memory configuration for the input tensor on NPU.
    output_memory_config: MemoryConfig
        Memory configuration for the output tensor on NPU.
    input_dtype: str
        Data type of the input tensor ('int32' or other).
    output_dtype: str or None
        Data type of the output tensor (must be None or match input_dtype when not tilized).
    tilized: bool
        Whether to use TILE_LAYOUT or ROW_MAJOR_LAYOUT for NPU tensor.
    compute_kernel_options:
        Configuration options for the compute kernel.
    device: ttnn.device
        Device where the operation is performed (e.g., NPU device).

    Raises:
    pytest.skip: When certain conditions on dtype mismatch or layout are not met.
    """
    if input_dtype == "int32":
        torch_input = torch.randint(low=-10, high=11, size=shape, dtype=get_lib_dtype(torch, input_dtype))
    else:
        torch_input = 2 * torch.rand(size=shape, dtype=get_lib_dtype(torch, input_dtype)) - 1

    if input_dtype == "int32":
        if output_dtype and output_dtype != "int32":
            pytest.skip("For int32 input, output_dtype must be None or int32.")
    if output_dtype == "int32" and input_dtype != "int32":
        pytest.skip("For int32 output, input_dtype must also be int32.")
    if output_dtype != input_dtype and output_dtype and not tilized:
        pytest.skip("When not tilized, dtype conversion is not supported.")
    if not tilized and shape and shape[-1] % 2 == 1:
        pytest.skip("TTNN failed to create a ROW_MAJOR_LAYOUT tensor from a PyTorch tensor with an odd last dimension.")

    ttnn_input = ttnn.from_torch(
        torch_input,
        device=device,
        dtype=get_lib_dtype(ttnn, input_dtype),
        layout=ttnn.TILE_LAYOUT if tilized else ttnn.ROW_MAJOR_LAYOUT,
        memory_config=input_memory_config,
    )

    with device.cache_entries_counter.measure():
        ttnn_output = ttnn.clone(
            ttnn_input,
            dtype=get_lib_dtype(ttnn, output_dtype),
            memory_config=output_memory_config,
            compute_kernel_config=get_compute_kernel_options(compute_kernel_options),
        )

    torch_output = ttnn.to_torch(ttnn_output).reshape(shape)

    passing, out = comp_allclose_and_pcc(torch.ops.aten.clone(torch_input), torch_output, rtol=0.01, atol=0.01)
    logger.info(out)
    assert passing


memory_config_list = [
    ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
    ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
]


@pytest.mark.parametrize(
    "shape",
    [
        [10],  # 1d
        [10, 10],  # 2d
        [10, 10, 10],  # 3d
        [10, 10, 10, 10],  # 4d
        [1, 1, 1, 30],  # Single core
        [1, 1, 300, 380],  # Multi core
        [1, 3, 320, 380],  # Multi core
        [1, 1, 32, 32],  # Single core
        [1, 1, 320, 384],  # Multi core
        [1, 3, 320, 384],  # Multi core
        [38, 2, 99, 181],  # Odd last Dim
        [5, 33, 319, 381],  # Odd last Dim
    ],
)
@pytest.mark.parametrize(
    "tilized",
    [True, False],
)
@pytest.mark.parametrize(
    "input_dtype",
    [
        "bfloat16",
        "int32",
    ],
)
def test_clone_shape(
    shape,
    tilized,
    input_dtype,
    device,
):
    """
    Test case to verify the clone operation on different tensor shapes and layouts (tilized or not).
    """
    torch.manual_seed(2024)
    run_clone(
        shape,
        memory_config_list[0],
        memory_config_list[0],
        input_dtype,
        None,
        tilized,
        None,
        device,
    )


@pytest.mark.parametrize(
    "input_memory_config",
    memory_config_list,
)
@pytest.mark.parametrize(
    "output_memory_config",
    [*memory_config_list, None],
)
@pytest.mark.parametrize(
    "tilized",
    [True, False],
)
@pytest.mark.parametrize(
    "input_dtype",
    [
        "bfloat16",
        "int32",
    ],
)
def test_clone_memory_config(
    input_memory_config,
    output_memory_config,
    tilized,
    input_dtype,
    device,
):
    """
    Test case to verify the clone operation with different memory configurations (input/output)
    and layout configurations (tilized or not).
    """
    torch.manual_seed(2024)
    run_clone(
        [1, 3, 320, 384],
        input_memory_config,
        output_memory_config,
        input_dtype,
        None,
        tilized,
        None,
        device,
    )


@pytest.mark.parametrize(
    "input_dtype",
    [
        "bfloat16",
        "float32",
        "int32",
    ],
)
@pytest.mark.parametrize(
    "output_dtype",
    [
        "bfloat16",
        "float32",
        "int32",
        None,
    ],
)
@pytest.mark.parametrize(
    "tilized",
    [True, False],
)
@pytest.mark.parametrize("compute_kernel_options", compute_kernel_options, ids=compute_kernel_ids)
def test_clone_dtype_conversion(
    input_dtype,
    output_dtype,
    tilized,
    compute_kernel_options,
    device,
):
    """
    Test case to verify the clone operation with various input/output dtype combinations and compute kernel configs.
    """
    torch.manual_seed(2024)
    run_clone(
        [1, 3, 320, 384],
        memory_config_list[0],
        memory_config_list[0],
        input_dtype,
        output_dtype,
        tilized,
        compute_kernel_options,
        device,
    )


@pytest.mark.parametrize(
    "tilized",
    [True, False],
)
@pytest.mark.parametrize(
    "input_dtype",
    [
        "bfloat16",
        "int32",
    ],
)
def test_clone_callback(
    tilized,
    input_dtype,
    device,
):
    """
    Test case to verify the clone operation with various input/output dtype combinations.
    """
    torch.manual_seed(2024)
    for i in range(2):
        run_clone(
            [1, 3, 320, 384],
            memory_config_list[0],
            memory_config_list[0],
            input_dtype,
            None,
            tilized,
            None,
            device,
        )
        torch_dummy = torch.randn([32, 32])
        ttnn_dummy = ttnn.from_torch(torch_dummy, device=device)
        if i == 0:
            first_count = device.cache_entries_counter.total
        else:
            assert device.cache_entries_counter.total == first_count
    logger.info(f"cache_entries_counter.total={device.cache_entries_counter.total}")
    assert device.cache_entries_counter.total > 0


@pytest.mark.parametrize(
    "shape",
    [
        [1, 1, 64 * 32, 64 * 32],
    ],
)
@pytest.mark.parametrize(
    "shard_strategy",
    [
        ttnn.ShardStrategy.HEIGHT,
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardStrategy.BLOCK,
    ],
)
@pytest.mark.parametrize(
    "shard_orientation",
    [
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardOrientation.COL_MAJOR,
    ],
)
@pytest.mark.parametrize(
    "input_dtype",
    [
        "bfloat16",
        "float32",
    ],
)
def test_clone_sharded_tilized(
    shape,
    shard_strategy,
    shard_orientation,
    input_dtype,
    device,
):
    """
    Test case to verify the clone operation with tilized sharded tensors.
    Tests various sharding strategies (HEIGHT, WIDTH, BLOCK) with identical input/output shard specs.
    """
    torch.manual_seed(2024)

    compute_grid_size = device.compute_with_storage_grid_size()
    x_grid_size = compute_grid_size.x
    y_grid_size = compute_grid_size.y
    while shape[-1] % x_grid_size != 0:
        x_grid_size = x_grid_size - 1
    while shape[-2] % y_grid_size != 0:
        y_grid_size = y_grid_size - 1
    shard_grid = ttnn.CoreGrid(y=y_grid_size, x=x_grid_size)

    shard_memory_config = ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=shard_grid,
        strategy=shard_strategy,
        orientation=shard_orientation,
    )

    run_clone(
        shape=shape,
        input_memory_config=shard_memory_config,
        output_memory_config=shard_memory_config,
        input_dtype=input_dtype,
        output_dtype=None,
        tilized=True,
        compute_kernel_options=None,
        device=device,
    )


def test_clone_sharded_tilized_non_rectangular_grid(device):
    # Regression: sharded runtime args used a (0,0)-anchored bbox rectangle instead of the shard's real
    # CoreRangeSet; this is the issue's 10-core L-shaped grid (8 cores along y=0, 2 more along y=1).
    shard_grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(1, 1)),
        }
    )
    shape = [1, 1, 320, 64]  # 10 shards of (32, 64) over the 10-core grid above.

    shard_memory_config = ttnn.create_sharded_memory_config(
        shape=(32, 64),
        core_grid=shard_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    run_clone(
        shape=shape,
        input_memory_config=shard_memory_config,
        output_memory_config=shard_memory_config,
        input_dtype="bfloat16",
        output_dtype=None,
        tilized=True,
        compute_kernel_options=None,
        device=device,
    )


@pytest.mark.parametrize("tile_shape", [(16, 32), (8, 32), (4, 32)], ids=lambda s: f"tile_{s[0]}x{s[1]}")
def test_clone_rejects_non_default_tile(device, expect_error, tile_shape):
    tensor = ttnn.from_torch(
        torch.rand((1, 1, 64, 64), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile(tile_shape),
        device=device,
    )
    with expect_error(RuntimeError, "supports only 32x32 tiles"):
        ttnn.clone(tensor, dtype=ttnn.bfloat8_b)


@pytest.mark.parametrize(
    "shape",
    [
        [1, 1, 128, 64],
    ],
)
@pytest.mark.parametrize(
    "shard_strategy",
    [
        ttnn.ShardStrategy.HEIGHT,
        ttnn.ShardStrategy.BLOCK,
    ],
)
@pytest.mark.parametrize(
    "input_dtype",
    [
        "bfloat16",
        "float32",
    ],
)
def test_clone_sharded_row_major(
    shape,
    shard_strategy,
    input_dtype,
    device,
):
    """
    Test case to verify the clone operation with sharded tensors in ROW_MAJOR layout.
    """
    torch.manual_seed(2024)

    compute_grid_size = device.compute_with_storage_grid_size()
    x_grid_size = compute_grid_size.x
    y_grid_size = compute_grid_size.y
    while shape[-1] % x_grid_size != 0:
        x_grid_size = x_grid_size - 1
    while shape[-2] % y_grid_size != 0:
        y_grid_size = y_grid_size - 1

    shard_grid = ttnn.CoreGrid(y=y_grid_size, x=x_grid_size)

    shard_memory_config = ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=shard_grid,
        strategy=shard_strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )

    run_clone(
        shape=shape,
        input_memory_config=shard_memory_config,
        output_memory_config=shard_memory_config,
        input_dtype=input_dtype,
        output_dtype=None,
        tilized=False,
        compute_kernel_options=None,
        device=device,
    )


@pytest.mark.parametrize(
    "input_dtype, output_dtype",
    [
        ("bfloat16", "float32"),
        ("float32", "bfloat16"),
    ],
)
def test_clone_sharded_dtype_conversion(
    input_dtype,
    output_dtype,
    device,
):
    """
    Test case to verify the clone operation with sharded tensors and dtype conversion.
    Dtype conversion is only supported with TILE layout.
    """
    torch.manual_seed(2024)

    shape = [1, 1, 64 * 32, 32]

    compute_grid_size = device.compute_with_storage_grid_size()

    x_grid_size = compute_grid_size.x
    y_grid_size = compute_grid_size.y
    while shape[-1] % x_grid_size != 0:
        x_grid_size = x_grid_size - 1
    while shape[-2] % y_grid_size != 0:
        y_grid_size = y_grid_size - 1

    shard_grid = ttnn.CoreGrid(y=y_grid_size, x=x_grid_size)

    shard_memory_config = ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=shard_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )

    run_clone(
        shape=shape,
        input_memory_config=shard_memory_config,
        output_memory_config=shard_memory_config,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        tilized=True,
        compute_kernel_options=None,
        device=device,
    )


@pytest.mark.parametrize(
    "layout, dtype",
    [(ttnn.TILE_LAYOUT, None), (ttnn.TILE_LAYOUT, ttnn.float32), (ttnn.ROW_MAJOR_LAYOUT, None)],
)
def test_clone_sub_core_grids(device, layout, dtype):
    """
    Clone restricted to two core ranges away from core (0, 0), like a sub-device partition.
    8 cores give an uneven work split, so both core groups run.
    """
    torch.manual_seed(2024)
    torch_input = torch.randn((3, 97, 160), dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, layout=layout, device=device)
    sub_core_grids = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(2, 3)),
            ttnn.CoreRange(ttnn.CoreCoord(4, 0), ttnn.CoreCoord(4, 1)),
        ]
    )
    output = ttnn.clone(input_tensor, dtype=dtype, sub_core_grids=sub_core_grids)
    assert torch.equal(ttnn.to_torch(output).to(torch.bfloat16), torch_input)


def _two_shard_memory_config(shard_layout, buffer_type, shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    return ttnn.MemoryConfig(
        shard_layout, buffer_type, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


@pytest.mark.parametrize(
    "tilized, input_dtype, output_dtype",
    [
        (True, "bfloat16", None),
        (True, "float32", None),
        (True, "bfloat16", "float32"),
        (True, "uint32", None),
        (True, "bfloat8_b", None),
        (False, "bfloat16", None),
        (False, "float32", None),
        (False, "uint32", None),
    ],
)
@pytest.mark.parametrize(
    "shape, shard_layout, shard_shape",
    [
        ([1, 1, 256, 512], ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [128, 512]),
        ([2, 2, 64, 256], ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [128, 256]),
        ([1, 1, 128, 256], ttnn.TensorMemoryLayout.WIDTH_SHARDED, [128, 128]),
        ([1, 1, 128, 256], ttnn.TensorMemoryLayout.BLOCK_SHARDED, [128, 128]),
        ([1, 1, 96, 96], ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [64, 96]),
        ([1, 1, 64, 96], ttnn.TensorMemoryLayout.WIDTH_SHARDED, [64, 64]),
    ],
)
@pytest.mark.parametrize(
    "input_buffer_type, output_buffer_type",
    [
        (ttnn.BufferType.DRAM, ttnn.BufferType.DRAM),
        (ttnn.BufferType.DRAM, ttnn.BufferType.L1),
        (ttnn.BufferType.L1, ttnn.BufferType.DRAM),
    ],
)
def test_clone_dram_sharded(
    tilized,
    shape,
    shard_layout,
    shard_shape,
    input_buffer_type,
    output_buffer_type,
    input_dtype,
    output_dtype,
    device,
):
    """
    Clone with the input and/or output sharded in DRAM (same shard spec on both sides),
    including uneven last shards.
    """
    torch.manual_seed(0)
    out_memory_config = _two_shard_memory_config(shard_layout, output_buffer_type, shard_shape)

    def run_once():
        if input_dtype == "uint32":
            # torch has no uint32; non-negative int32 values are the same bits.
            torch_input = torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
            ttnn_in_dtype = ttnn.uint32
        elif input_dtype == "bfloat8_b":
            torch_input = torch.randn(shape, dtype=torch.float32)
            ttnn_in_dtype = ttnn.bfloat8_b
        else:
            torch_input = torch.randn(shape, dtype=get_lib_dtype(torch, input_dtype))
            ttnn_in_dtype = get_lib_dtype(ttnn, input_dtype)
        ttnn_input = ttnn.from_torch(
            torch_input,
            device=device,
            dtype=ttnn_in_dtype,
            layout=ttnn.TILE_LAYOUT if tilized else ttnn.ROW_MAJOR_LAYOUT,
            memory_config=_two_shard_memory_config(shard_layout, input_buffer_type, shard_shape),
        )
        with device.cache_entries_counter.measure():
            ttnn_output = ttnn.clone(
                ttnn_input, dtype=get_lib_dtype(ttnn, output_dtype), memory_config=out_memory_config
            )
        if input_dtype == "bfloat8_b":
            # Block-float quantizes on upload, so compare against what the input tensor holds.
            expected = ttnn.to_torch(ttnn_input)
        elif input_dtype == "uint32":
            expected = torch_input
        else:
            expected = torch_input.to(get_lib_dtype(torch, output_dtype or input_dtype))
        assert torch.equal(ttnn.to_torch(ttnn_output).to(expected.dtype), expected)

    for i in range(2):
        run_once()
        # Allocate a dummy tensor so the second iteration's buffers land at different addresses.
        torch_dummy = torch.randn([32, 32])
        ttnn_dummy = ttnn.from_torch(torch_dummy, device=device)
        if i == 0:
            first_count = device.cache_entries_counter.total
        else:
            assert device.cache_entries_counter.total == first_count
    logger.info(f"cache_entries_counter.total={device.cache_entries_counter.total}")
    assert device.cache_entries_counter.total > 0


@pytest.mark.parametrize("output_buffer_type", docstring_interleaved_buffer_type_params(ttnn.clone))
@pytest.mark.parametrize("input_buffer_type", docstring_interleaved_buffer_type_params(ttnn.clone))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.clone))
def test_clone_docstring_supported_inputs(dtype, layout, input_buffer_type, output_buffer_type, device):
    """Every dtype, layout and interleaved buffer pair the ttnn.clone docstring lists gives an exact copy, NaN,
    infinity and -0.0 included, in a new buffer with the input's shapes. A block float stores -0.0 as 0.0."""
    check_readable(dtype, layout, input_buffer_type, output_buffer_type)
    x = full_range_input((2, 30, 40), dtype)
    is_block_float = dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)
    if is_block_float:
        x.view(-1)[:4] = torch.tensor([math.nan, math.inf, -math.inf, -0.0])
    input_tensor = ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=interleaved_memory_config(input_buffer_type),
    )
    expected = ttnn.to_torch(input_tensor)
    if is_block_float:
        assert_exact(torch.tensor([math.nan, math.inf, -math.inf, 0.0]), expected.view(-1)[:4])
    for memory_config in (interleaved_memory_config(output_buffer_type), None):
        output = ttnn.clone(input_tensor, memory_config=memory_config)

        expected_memory_config = input_tensor.memory_config() if memory_config is None else memory_config
        assert output.dtype == dtype
        assert output.layout == layout
        assert output.shape == input_tensor.shape
        assert output.padded_shape == input_tensor.padded_shape
        assert output.memory_config() == expected_memory_config
        if output.memory_config().buffer_type == input_buffer_type:
            assert output.buffer_address() != input_tensor.buffer_address()
        assert_exact(expected, ttnn.to_torch(output))


_CLONE_FLOATS = (ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b)


@pytest.mark.parametrize("input_dtype, output_dtype", docstring_dtype_conversion_params(ttnn.clone, "input", "output"))
def test_clone_docstring_dtype_conversion(input_dtype, output_dtype, device):
    """Every dtype change the ttnn.clone docstring lists keeps values the output dtype holds. Integers cover their
    whole range, and INT32/UINT32 values wrap modulo 2**32. Float zeros compare by value."""
    check_readable(input_dtype, output_dtype)
    is_float = input_dtype in _CLONE_FLOATS
    if is_float:
        x = convertible_input((2, 30, 40), input_dtype, output_dtype)
    else:
        x = full_range_input((2, 30, 40), input_dtype)
    input_tensor = ttnn.from_torch(x, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    expected = ttnn.to_torch(input_tensor)
    if not is_float:
        expected = expected.to(torch.int64) & 0xFFFFFFFF
        if output_dtype == ttnn.int32:
            expected = torch.where(expected >= 2**31, expected - 2**32, expected)

    output = ttnn.clone(input_tensor, dtype=output_dtype)

    assert output.dtype == output_dtype
    assert_exact(expected, ttnn.to_torch(output), signed_zeros=not is_float)


@run_for_wormhole_b0()
@pytest.mark.parametrize("input_dtype, output_dtype", [(ttnn.bfloat16, ttnn.float32), (ttnn.float32, ttnn.bfloat16)])
def test_clone_docstring_float_conversion_nan_and_negative_zero(input_dtype, output_dtype, device):
    """The ttnn.clone docstring says a float conversion turns NaN into infinity and -0.0 into 0.0 on Wormhole
    (#51557)."""
    x = torch.ones(1, 1, 32, 32)
    x[0, 0, 0, :2] = torch.tensor([math.nan, -0.0])
    input_tensor = ttnn.from_torch(x, dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.to_torch(ttnn.clone(input_tensor, dtype=output_dtype)).to(torch.float32)

    expected = x.clone()
    expected[0, 0, 0, :2] = torch.tensor([math.inf, 0.0])
    assert_exact(expected, output)


@pytest.mark.parametrize("output_dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_clone_docstring_block_float_shared_exponent(output_dtype, device):
    """The ttnn.clone docstring says a conversion to a block float rounds each group of 16 values to the exponent of
    its largest value: 1.0 next to 2**20 becomes 0.0, and 1.0 in another group is kept."""
    x = torch.ones(1, 1, 32, 32)
    x[0, 0, 0, 0] = 2.0**20
    input_tensor = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.to_torch(ttnn.clone(input_tensor, dtype=output_dtype))

    assert output[0, 0, 0, 0] == 2.0**20
    assert (output[0, 0, 0, 1:16] == 0).all()
    assert output[0, 0, 1, 0] == 1.0


def test_clone_rejects_row_major_dtype_conversion(device, expect_error):
    """Converting the data type needs a TILE input."""
    input_tensor = ttnn.from_torch(torch.rand(2, 30, 40), dtype=ttnn.bfloat16, device=device)
    with expect_error(RuntimeError, "only supported with tile layout"):
        ttnn.clone(input_tensor, dtype=ttnn.float32)


def _clone_unlisted_dtype_conversion_params():
    """One ``pytest.param(input_dtype, output_dtype)`` per pair of TILE dtypes in the ttnn.clone docstring table that
    the docstring does not list as a dtype change."""
    table = docstring_dtype_layout_params(ttnn.clone)
    listed = docstring_dtype_conversion_params(ttnn.clone, "input", "output")
    unreadable = [p for p in table + listed if p.id == "docstring-unreadable"]
    if unreadable:
        return unreadable[:1]
    dtypes = dict.fromkeys(p.values[0] for p in table if p.values[1] == ttnn.TILE_LAYOUT)
    pairs = {tuple(p.values) for p in listed}
    return [
        pytest.param(source, target, id=f"{source.name}-to-{target.name}")
        for source in dtypes
        for target in dtypes
        if source != target and (source, target) not in pairs
    ]


@pytest.mark.parametrize("input_dtype, output_dtype", _clone_unlisted_dtype_conversion_params())
def test_clone_rejects_dtype_conversion_not_in_docstring(input_dtype, output_dtype, device, expect_error):
    """Every dtype change the ttnn.clone docstring does not list is rejected, pointing to ttnn.typecast."""
    check_readable(input_dtype, output_dtype)
    input_tensor = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "reinterprets bits"):
        ttnn.clone(input_tensor, dtype=output_dtype)


@pytest.mark.parametrize("input_sharded", [True, False], ids=["sharded_to_interleaved", "interleaved_to_sharded"])
def test_clone_rejects_mixed_sharded_and_interleaved(input_sharded, device, expect_error):
    """A sharded input with an interleaved output, or the reverse, is not supported."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [32, 64], ttnn.ShardOrientation.ROW_MAJOR),
    )
    input_config, output_config = (
        (sharded, ttnn.DRAM_MEMORY_CONFIG) if input_sharded else (ttnn.DRAM_MEMORY_CONFIG, sharded)
    )
    input_tensor = ttnn.from_torch(
        torch.rand(1, 1, 64, 64),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=input_config,
    )
    with expect_error(RuntimeError, "mixed sharded/interleaved"):
        ttnn.clone(input_tensor, memory_config=output_config)

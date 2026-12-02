# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc
from tests.ttnn.unit_tests.base_functionality.test_narrow import assert_quality
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.unit_tests.operations.data_movement.docstring_support import (
    check_readable,
    docstring_blackhole_dtype_layout_params,
    docstring_dtype_conversion_params,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_sharded_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_exact,
    convertible_input,
    full_range_input,
)


@pytest.mark.parametrize(
    "first_dtype, second_dtype",
    [
        (ttnn.bfloat8_b, ttnn.bfloat16),
        (ttnn.bfloat8_b, ttnn.float32),
        (ttnn.bfloat16, ttnn.bfloat8_b),
        (ttnn.bfloat16, ttnn.float32),
        (ttnn.float32, ttnn.bfloat8_b),
        (ttnn.float32, ttnn.bfloat16),
    ],
)
@pytest.mark.parametrize("input_in_l1", [True, False])
@pytest.mark.parametrize("keep_l1_aligned", [True, False])
def test_interleaved_to_sharded_hash(device, first_dtype, second_dtype, input_in_l1, keep_l1_aligned):
    # Sample tensor size and shard config
    input_tensor_shape = (1, 1, 512, 512)
    input_memory_config = ttnn.L1_MEMORY_CONFIG if input_in_l1 else ttnn.DRAM_MEMORY_CONFIG

    # L1 grid and calculations
    l1_core_grid_x = 4
    l1_core_grid_y = 4
    l1_shard_grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(l1_core_grid_x - 1, l1_core_grid_y - 1))}
    )
    l1_h, l1_w = input_tensor_shape[2] // l1_core_grid_x, input_tensor_shape[3] // l1_core_grid_y

    # Shard spec and mem config
    shard_spec = ttnn.ShardSpec(l1_shard_grid, [l1_h, l1_w], ttnn.ShardOrientation.ROW_MAJOR)

    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )

    # Create input tensors and send to device
    input_tensor_torch = torch.randn(input_tensor_shape)
    input_tensor = ttnn.from_torch(input_tensor_torch, first_dtype, layout=ttnn.TILE_LAYOUT)
    input_tensor_device = ttnn.allocate_tensor_on_device(
        input_tensor.shape, input_tensor.dtype, input_tensor.layout, device, input_memory_config
    )
    ttnn.copy_host_to_device_tensor(input_tensor, input_tensor_device)

    # Do interleaved to sharded op on device several times to load the program from cache
    for iter in range(0, 5):
        output_tensor = ttnn.interleaved_to_sharded(
            input_tensor_device, sharded_mem_config, first_dtype, keep_l1_aligned=keep_l1_aligned
        )
        pcc_passed_a, pcc_message_a = assert_with_pcc(input_tensor_torch, ttnn.to_torch(output_tensor), pcc=0.9999)

        output_tensor = ttnn.interleaved_to_sharded(
            input_tensor_device, sharded_mem_config, second_dtype, keep_l1_aligned=keep_l1_aligned
        )
        pcc_passed_b, pcc_message_b = assert_with_pcc(input_tensor_torch, ttnn.to_torch(output_tensor), pcc=0.9999)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize(
    "tensor_shape, shard_shape, shard_grid",
    [
        [
            [2, 2, 128, 64],
            (128, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            [1, 1, 416, 64],
            (128, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_interleaved_to_dram_height_sharded(
    device, dtype, layout, tensor_shape, shard_shape, shard_grid, shard_orientation
):
    if dtype == ttnn.bfloat8_b and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("bfloat8_b not supported for i2s row-major")

    # Output memory config
    output_shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, shard_orientation)
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, output_shard_spec
    )

    # Test
    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=layout)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)
    ttnn_output_tensor = ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config)

    assert_quality(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize(
    "tensor_shape, shard_shape, shard_grid",
    [
        [
            [2, 1, 32, 512],
            (64, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            [1, 1, 64, 416],
            (64, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_interleaved_to_dram_width_sharded(
    device, dtype, layout, tensor_shape, shard_shape, shard_grid, shard_orientation
):
    if dtype == ttnn.bfloat8_b and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("bfloat8_b not supported for i2s row-major")

    # Output memory config
    output_shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, shard_orientation)
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, output_shard_spec
    )

    # Test
    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=layout)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)
    ttnn_output_tensor = ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config)

    assert_quality(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor), dtype)


@pytest.mark.parametrize(
    "in_dtype, out_dtype",
    [
        [ttnn.bfloat8_b, ttnn.float32],
        [ttnn.float32, ttnn.bfloat8_b],
    ],
)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "tensor_shape, shard_type, shard_shape, shard_grid",
    [
        [
            [1, 1, 416, 64],
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            [1, 1, 64, 416],
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (64, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_interleaved_to_dram_sharded_convert_dtype(
    device, in_dtype, out_dtype, layout, tensor_shape, shard_type, shard_shape, shard_grid, shard_orientation
):
    # Output memory config
    output_shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, shard_orientation)
    output_mem_config = ttnn.MemoryConfig(shard_type, ttnn.BufferType.DRAM, output_shard_spec)

    # Test
    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=in_dtype, layout=layout)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)
    ttnn_output_tensor = ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config, out_dtype)

    effective_dtype = ttnn.bfloat8_b if (in_dtype == ttnn.bfloat8_b or out_dtype == ttnn.bfloat8_b) else out_dtype
    assert_quality(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor), effective_dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.float32])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
@pytest.mark.parametrize(
    "tensor_shape, shard_type, shard_shape, shard_grid",
    [
        [
            [1, 1, 416, 64],
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            [1, 1, 64, 416],
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (64, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_interleaved_to_dram_sharded_via_to_memory_layout(
    device, dtype, layout, input_mem_config, tensor_shape, shard_type, shard_shape, shard_grid, shard_orientation
):
    if dtype == ttnn.bfloat8_b and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("bfloat8_b not supported for i2s row-major")

    # Output memory config
    output_shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, shard_orientation)
    output_mem_config = ttnn.MemoryConfig(shard_type, ttnn.BufferType.DRAM, output_shard_spec)

    # Test
    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=dtype, layout=layout, device=device, memory_config=input_mem_config
    )
    ttnn_output_tensor = ttnn.to_memory_config(ttnn_input_tensor, output_mem_config)

    assert_quality(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor), dtype)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize(
    "tensor_shape, nd_shard_shape, shard_grid",
    [
        # HEIGHT_SHARDED equivalent: shard covers full width, 4 shards along height
        [
            [1, 1, 128, 64],
            [1, 1, 32, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        # WIDTH_SHARDED equivalent: shard covers full height, 4 shards along width
        [
            [1, 1, 64, 256],
            [1, 1, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        # BLOCK_SHARDED equivalent: shard splits both dims, 2x2 grid
        [
            [1, 1, 128, 128],
            [1, 1, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        # 3D ND shard folding into HEIGHT_SHARDED: batch dim folds into shard height
        [
            [4, 32, 64],
            [2, 32, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
def test_interleaved_to_sharded_nd_with_equivalent_2d(
    device, layout, tensor_shape, nd_shard_shape, shard_grid, shard_orientation
):
    nd_shard_spec = ttnn.NdShardSpec(nd_shard_shape, shard_grid, orientation=shard_orientation)
    output_mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, nd_shard_spec)

    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.bfloat16, layout=layout)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)
    ttnn_output_tensor = ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config)

    assert_equal(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize(
    "tensor_shape, nd_shard_shape, shard_grid",
    [
        # Sharding across non-adjacent dims: volume mismatch prevents 2D flattening
        [
            [6, 32, 64],
            [3, 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        # Sharding batch and spatial with non-trivial batch shard: can't fold to 2D
        [
            [4, 3, 32, 64],
            [2, 1, 32, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 0))}),
        ],
    ],
)
def test_interleaved_to_sharded_rejects_pure_nd(device, tensor_shape, nd_shard_shape, shard_grid, expect_error):
    nd_shard_spec = ttnn.NdShardSpec(nd_shard_shape, shard_grid, orientation=ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, nd_shard_spec)

    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)

    with expect_error(RuntimeError, r"interleaved_to_sharded does not support ND sharding"):
        ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config)


@pytest.mark.parametrize(
    "tensor_shape, nd_shard_shape, nd_shard_grid, output_shard_shape, output_shard_grid",
    [
        # Same pure-ND config as above, paired with a legal 2D-sharded pre-allocated output:
        # 6*32 = 192 rows of 64, height-sharded 32 rows per core across 6 cores.
        [
            [6, 32, 64],
            [3, 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            (32, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 0))}),
        ],
    ],
)
def test_interleaved_to_sharded_rejects_pure_nd_with_preallocated_output(
    device, tensor_shape, nd_shard_shape, nd_shard_grid, output_shard_shape, output_shard_grid, expect_error
):
    """A pure-ND output config must be rejected even when a pre-allocated output is supplied.

    validate_inputs used to read the ND check off the caller's own spec, so this was wrongly accepted.
    """
    nd_shard_spec = ttnn.NdShardSpec(nd_shard_shape, nd_shard_grid, orientation=ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, nd_shard_spec)

    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)

    # Valid on its own terms, so the ND output config is the only thing left to object to.
    preallocated_output = ttnn.allocate_tensor_on_device(
        ttnn_input_tensor.shape,
        ttnn_input_tensor.dtype,
        ttnn_input_tensor.layout,
        device,
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(output_shard_grid, output_shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )

    with expect_error(RuntimeError, r"interleaved_to_sharded does not support ND sharding"):
        ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config, preallocated_output=preallocated_output)


# _I2S_SHAPE has 2 * 2 * 64 = 256 rows of width 128. Shard shape and core grid size (x, y) of each shard layout; the
# grid sizes also fit the DRAM banks of a DRAM-sharded output.
_I2S_SHAPE = (2, 2, 64, 128)
_I2S_SHARDS = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ((64, 128), (4, 1)),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: ((256, 64), (2, 1)),
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: ((128, 64), (2, 2)),
}


def _i2s_sharded_memory_config(memory_layout, buffer_type):
    shard_shape, (grid_x, grid_y) = _I2S_SHARDS[memory_layout]
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    shard_spec = ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(memory_layout, buffer_type, shard_spec)


def _check_i2s_every_form(dtype, layout, buffer_type, memory_layout, output_buffer_type, device, read=ttnn.to_torch):
    """Shards a ``full_range_input`` of ``dtype`` and ``layout`` in an interleaved ``buffer_type`` tensor into the
    ``memory_layout`` output in ``output_buffer_type``: with a memory config, into a pre-allocated output and, in L1,
    from a CoreRangeSet grid and from a CoreCoord grid size. Every output must hold the input's values, read with
    ``read``."""
    input_tensor = ttnn.from_torch(
        full_range_input(_I2S_SHAPE, dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=interleaved_memory_config(buffer_type),
    )
    memory_config = _i2s_sharded_memory_config(memory_layout, output_buffer_type)
    preallocated_output = ttnn.allocate_tensor_on_device(input_tensor.shape, dtype, layout, device, memory_config)
    outputs = [
        ttnn.interleaved_to_sharded(input_tensor, memory_config),
        ttnn.interleaved_to_sharded(input_tensor, memory_config, preallocated_output=preallocated_output),
        preallocated_output,
    ]
    if output_buffer_type == ttnn.BufferType.L1:
        shard_shape, grid_size = _I2S_SHARDS[memory_layout]
        for grid in (memory_config.shard_spec.grid, ttnn.CoreCoord(*grid_size)):
            outputs.append(
                ttnn.interleaved_to_sharded(
                    input_tensor, grid, shard_shape, memory_layout, ttnn.ShardOrientation.ROW_MAJOR
                )
            )

    expected = read(input_tensor)
    for output in outputs:
        assert output.dtype == dtype
        assert output.layout == layout
        assert output.memory_config() == memory_config
        assert_exact(expected, read(output))


@pytest.mark.parametrize(
    "memory_layout, output_buffer_type", docstring_sharded_params(ttnn.interleaved_to_sharded, "Output")
)
@pytest.mark.parametrize(
    "buffer_type", docstring_interleaved_buffer_type_params(ttnn.interleaved_to_sharded, label="Input")
)
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.interleaved_to_sharded))
def test_interleaved_to_sharded_docstring_supported_inputs(
    dtype, layout, buffer_type, memory_layout, output_buffer_type, device
):
    """Shards an input of every dtype, layout and interleaved buffer type the ttnn.interleaved_to_sharded docstring
    lists into every sharded output it lists: with a memory config, into a pre-allocated output and, in L1, from a
    CoreRangeSet grid and from a CoreCoord grid size."""
    check_readable(dtype, layout, buffer_type, memory_layout, output_buffer_type)
    _check_i2s_every_form(dtype, layout, buffer_type, memory_layout, output_buffer_type, device)


@pytest.mark.parametrize(
    "memory_layout, output_buffer_type", docstring_sharded_params(ttnn.interleaved_to_sharded, "Output")
)
@pytest.mark.parametrize(
    "buffer_type", docstring_interleaved_buffer_type_params(ttnn.interleaved_to_sharded, label="Input")
)
@pytest.mark.parametrize("dtype, layout", docstring_blackhole_dtype_layout_params(ttnn.interleaved_to_sharded))
def test_interleaved_to_sharded_docstring_blackhole_inputs(
    dtype, layout, buffer_type, memory_layout, output_buffer_type, device
):
    """Shards an input of each dtype the ttnn.interleaved_to_sharded docstring lists for Blackhole, from every
    interleaved buffer type it lists into every sharded output it lists: with a memory config, into a pre-allocated
    output and, in L1, from a CoreRangeSet grid and from a CoreCoord grid size. Values are compared after a conversion
    to FLOAT32 on host, which holds every FP8_E4M3 value."""
    check_readable(dtype, layout, buffer_type, memory_layout, output_buffer_type)
    if not is_blackhole():
        pytest.skip("the docstring lists these dtypes for Blackhole")

    def read(tensor):
        return ttnn.to_torch(ttnn.to_dtype(tensor.cpu(), ttnn.float32))

    _check_i2s_every_form(dtype, layout, buffer_type, memory_layout, output_buffer_type, device, read)


@pytest.mark.parametrize(
    "buffer_type", docstring_interleaved_buffer_type_params(ttnn.interleaved_to_sharded, label="Input")
)
@pytest.mark.parametrize(
    "input_dtype, output_dtype", docstring_dtype_conversion_params(ttnn.interleaved_to_sharded, "input", "output")
)
def test_interleaved_to_sharded_docstring_output_dtype(input_dtype, output_dtype, buffer_type, device):
    """Converts a TILE input to each output dtype the ttnn.interleaved_to_sharded docstring lists for an input of
    another dtype: with a memory config, into a preallocated output of the output dtype and from a core grid. The input
    values are exact in both dtypes and hold no NaN, so the output keeps them. Zeros are compared by value."""
    check_readable(input_dtype, output_dtype, buffer_type)
    input_tensor = ttnn.from_torch(
        convertible_input(_I2S_SHAPE, input_dtype, output_dtype),
        dtype=input_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=interleaved_memory_config(buffer_type),
    )
    memory_layout = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    shard_shape, grid_size = _I2S_SHARDS[memory_layout]
    memory_config = _i2s_sharded_memory_config(memory_layout, ttnn.BufferType.L1)
    outputs = [
        ttnn.interleaved_to_sharded(input_tensor, memory_config, output_dtype),
        ttnn.interleaved_to_sharded(
            input_tensor,
            ttnn.CoreCoord(*grid_size),
            shard_shape,
            memory_layout,
            ttnn.ShardOrientation.ROW_MAJOR,
            output_dtype,
        ),
    ]
    preallocated_output = ttnn.allocate_tensor_on_device(
        input_tensor.shape, output_dtype, ttnn.TILE_LAYOUT, device, memory_config
    )
    outputs.append(
        ttnn.interleaved_to_sharded(input_tensor, memory_config, output_dtype, preallocated_output=preallocated_output)
    )
    outputs.append(preallocated_output)

    expected = ttnn.to_torch(input_tensor)
    for output in outputs:
        assert output.dtype == output_dtype
        assert output.memory_config() == memory_config
        assert_exact(expected, ttnn.to_torch(output), signed_zeros=False)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_interleaved_to_sharded_docstring_block_sharded_core_coord_grid(layout, device, expect_error):
    """The BLOCK_SHARDED rule for a ttnn.CoreCoord grid in the ttnn.interleaved_to_sharded docstring: the cores taken
    must form a rectangle whose x size (ROW_MAJOR) or y size (COL_MAJOR) equals the number of shards across the width.
    A grid with that x or y size gives one, and so does a wider (ROW_MAJOR) or taller (COL_MAJOR) grid when the shards
    form a single row. Grids whose cores form no such rectangle raise."""
    row_major, col_major = ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR

    def shard(shape, grid_size, orientation):
        input_tensor = ttnn.from_torch(
            full_range_input(shape, ttnn.bfloat16),
            dtype=ttnn.bfloat16,
            layout=layout,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        output = ttnn.interleaved_to_sharded(
            input_tensor, ttnn.CoreCoord(*grid_size), (32, 64), ttnn.TensorMemoryLayout.BLOCK_SHARDED, orientation
        )
        return input_tensor, output

    # 2 shards across the width of each input, in 2 rows or in 1. (shape, grid size, orientation, last core taken)
    for shape, grid_size, orientation, last_core in [
        # a grid with that x or y size
        ((1, 1, 64, 128), (2, 2), row_major, (1, 1)),
        ((1, 1, 64, 128), (2, 4), row_major, (1, 1)),
        ((1, 1, 64, 128), (4, 2), col_major, (1, 1)),
        # a wider or taller grid, with the shards in a single row
        ((1, 1, 32, 128), (4, 1), row_major, (1, 0)),
        ((1, 1, 32, 128), (4, 4), row_major, (1, 0)),
        ((1, 1, 32, 128), (1, 4), col_major, (0, 1)),
        ((1, 1, 32, 128), (4, 4), col_major, (0, 1)),
    ]:
        input_tensor, output = shard(shape, grid_size, orientation)
        taken = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*last_core))})
        assert output.memory_config().shard_spec.grid == taken, (shape, grid_size, orientation)
        assert_exact(ttnn.to_torch(input_tensor), ttnn.to_torch(output))

    # 2 rows of shards: 4 cores in one row or column of a wider or taller grid, or 3 cores and then 1
    for grid_size, orientation in [((4, 1), row_major), ((3, 2), row_major), ((1, 4), col_major), ((2, 3), col_major)]:
        with expect_error(RuntimeError, r"Number of shards along|Shard grid must be one full rectangular grid"):
            shard((1, 1, 64, 128), grid_size, orientation)


def _single_core_l1(layout, shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


def _zero_width_tile(device):
    return ttnn.from_torch(torch.zeros(1, 1, 32, 0).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)


# Each of these used to reach an integer division by the input width (or a truncated num_slices) on the host.
@pytest.mark.parametrize(
    "run, message",
    [
        (
            lambda device: ttnn.interleaved_to_sharded(
                _zero_width_tile(device),
                ttnn.CoreCoord(1, 1),
                [32, 32],
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
            "Input tensor width must be greater than 0",
        ),
        (
            lambda device: ttnn.interleaved_to_sharded(
                _zero_width_tile(device), _single_core_l1(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (32, 32))
            ),
            "Input tensor width must be greater than 0",
        ),
        (
            lambda device: ttnn.interleaved_to_sharded_partial(
                _zero_width_tile(device),
                ttnn.CoreCoord(1, 1),
                [32, 32],
                1,
                0,
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
            "Input tensor width must be greater than 0",
        ),
        (
            lambda device: ttnn.interleaved_to_sharded_partial(
                ttnn.from_torch(torch.randn(1, 1, 64, 64).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device),
                ttnn.CoreCoord(1, 1),
                [32, 64],
                2**32,
                0,
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
            "num_slices must be at most UINT32_MAX",
        ),
        (
            lambda device: ttnn.sharded_to_interleaved_partial(
                ttnn.from_torch(
                    torch.randn(1, 1, 32, 32).bfloat16(),
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=_single_core_l1(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 32)),
                ),
                _zero_width_tile(device),
                1,
                0,
            ),
            "Cache tensor width must be greater than 0",
        ),
    ],
    ids=[
        "i2s_zero_width",
        "i2s_memory_config_zero_width",
        "i2s_partial_zero_width",
        "i2s_partial_num_slices_wraps",
        "s2i_partial_zero_width_cache",
    ],
)
def test_sharding_rejects_zero_width_and_wrapping_slices(device, expect_error, run, message):
    with expect_error(RuntimeError, message):
        run(device)


@pytest.mark.parametrize(
    "shape, grid, shard_shape, num_slices, shard_scheme",
    [
        # Unaligned widths: the output used to report the padded width (128 / 96) as its logical width.
        ((1, 1, 64, 100), (1, 1), (64, 128), 1, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ((1, 1, 64, 100), (1, 1), (32, 128), 2, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ((1, 1, 128, 70), (2, 1), (32, 96), 2, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ((1, 1, 64, 100), (2, 1), (32, 64), 2, ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        # Control: aligned width.
        ((1, 1, 64, 96), (1, 1), (32, 96), 2, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
    ],
    ids=["w100_one_slice", "w100_two_slices", "w70_two_cores", "w100_width_sharded", "w96_aligned"],
)
def test_interleaved_to_sharded_partial_keeps_logical_width(device, shape, grid, shard_shape, num_slices, shard_scheme):
    torch.manual_seed(0)
    torch_input = torch.randn(shape).bfloat16()
    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    rows = shape[-2] // num_slices
    for slice_index in range(num_slices):
        output = ttnn.interleaved_to_sharded_partial(
            input_tensor,
            ttnn.CoreCoord(*grid),
            list(shard_shape),
            num_slices,
            slice_index,
            shard_scheme,
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        assert list(output.shape) == [1, 1, rows, shape[-1]]
        expected = torch_input[:, :, slice_index * rows : (slice_index + 1) * rows, :]
        assert_equal(expected, ttnn.to_torch(output))


# _I2S_PARTIAL_SHAPE has 2 * 3 * 64 = 384 rows of width 128, copied in 3 slices of 128 rows that cross the batch and
# channel boundaries. Shard shape and core grid size (x, y) of each shard layout, for one 128 x 128 slice.
_I2S_PARTIAL_SHAPE = (2, 3, 64, 128)
_I2S_PARTIAL_NUM_SLICES = 3
_I2S_PARTIAL_SHARDS = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ((32, 128), {"ROW_MAJOR": (2, 2), "COL_MAJOR": (2, 2)}),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: ((128, 64), {"ROW_MAJOR": (2, 1), "COL_MAJOR": (1, 2)}),
    # Shards of 64 x 32 on a non-square grid: 4 across the width in a ROW_MAJOR grid row, 4 down a COL_MAJOR column.
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: ((64, 32), {"ROW_MAJOR": (4, 2), "COL_MAJOR": (2, 4)}),
}
_SHARD_ORIENTATIONS = [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR]


def _i2s_partial_slices(
    input_tensor, memory_layout, buffer_type, output_dtype=None, orientation=ttnn.ShardOrientation.ROW_MAJOR
):
    """Copies every slice of ``input_tensor`` with ttnn.interleaved_to_sharded_partial, checks each against its rows of
    the input, and returns the slices."""
    shard_shape, grids = _I2S_PARTIAL_SHARDS[memory_layout]
    grid_x, grid_y = grids[orientation.name]
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    memory_config = ttnn.MemoryConfig(memory_layout, buffer_type, ttnn.ShardSpec(grid, shard_shape, orientation))
    rows = ttnn.to_torch(input_tensor).reshape(-1, input_tensor.shape[-1])
    slice_height = rows.shape[0] // _I2S_PARTIAL_NUM_SLICES
    slices = []
    for slice_index in range(_I2S_PARTIAL_NUM_SLICES):
        output = ttnn.interleaved_to_sharded_partial(
            input_tensor,
            ttnn.CoreCoord(grid_x, grid_y),
            shard_shape,
            _I2S_PARTIAL_NUM_SLICES,
            slice_index,
            memory_layout,
            orientation,
            output_dtype=output_dtype,
        )

        assert output.dtype == (input_tensor.dtype if output_dtype is None else output_dtype)
        assert output.layout == ttnn.TILE_LAYOUT
        assert output.memory_config() == memory_config
        expected = rows[slice_index * slice_height : (slice_index + 1) * slice_height]
        assert_exact(expected.reshape(1, 1, slice_height, -1), ttnn.to_torch(output))
        slices.append(output)
    return slices


@pytest.mark.parametrize(
    "memory_layout, output_buffer_type", docstring_sharded_params(ttnn.interleaved_to_sharded_partial, "Output")
)
@pytest.mark.parametrize(
    "buffer_type", docstring_interleaved_buffer_type_params(ttnn.interleaved_to_sharded_partial, label="Input")
)
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.interleaved_to_sharded_partial))
@pytest.mark.parametrize("orientation", _SHARD_ORIENTATIONS, ids=lambda o: o.name)
def test_interleaved_to_sharded_partial_docstring_supported_inputs(
    orientation, dtype, layout, buffer_type, memory_layout, output_buffer_type, device
):
    """Copies every slice of an input of each dtype, layout and interleaved buffer type the
    ttnn.interleaved_to_sharded_partial docstring lists into each sharded output it lists, then writes the slices back
    into a tensor of the input's shape with ttnn.sharded_to_interleaved_partial, in both shard orientations."""
    check_readable(dtype, layout, buffer_type, memory_layout, output_buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input(_I2S_PARTIAL_SHAPE, dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
    )
    output_tensor = ttnn.from_torch(
        full_range_input(_I2S_PARTIAL_SHAPE, dtype, seed=1),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
    )
    slices = _i2s_partial_slices(input_tensor, memory_layout, output_buffer_type, orientation=orientation)
    for slice_index, sharded_slice in enumerate(slices):
        ttnn.sharded_to_interleaved_partial(sharded_slice, output_tensor, _I2S_PARTIAL_NUM_SLICES, slice_index)

    assert_exact(ttnn.to_torch(input_tensor), ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "buffer_type", docstring_interleaved_buffer_type_params(ttnn.interleaved_to_sharded_partial, label="Input")
)
@pytest.mark.parametrize(
    "input_dtype, output_dtype",
    docstring_dtype_conversion_params(ttnn.interleaved_to_sharded_partial, "input", "output"),
)
def test_interleaved_to_sharded_partial_docstring_output_dtype(input_dtype, output_dtype, buffer_type, device):
    """Copies every slice of a TILE input into each output dtype the ttnn.interleaved_to_sharded_partial docstring
    lists for an input of another dtype. The input values are exact in both dtypes and hold no NaN or -0.0, as the
    docstring requires, so every slice keeps them."""
    check_readable(input_dtype, output_dtype, buffer_type)
    input_tensor = ttnn.from_torch(
        convertible_input(_I2S_PARTIAL_SHAPE, input_dtype, output_dtype),
        dtype=input_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=interleaved_memory_config(buffer_type),
    )
    _i2s_partial_slices(input_tensor, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, output_dtype)


@pytest.mark.parametrize(
    "memory_layout, output_buffer_type", docstring_sharded_params(ttnn.interleaved_to_sharded_partial, "Output")
)
@pytest.mark.parametrize("orientation", _SHARD_ORIENTATIONS, ids=lambda o: o.name)
def test_interleaved_to_sharded_partial_docstring_any_width(orientation, memory_layout, output_buffer_type, device):
    """The ttnn.interleaved_to_sharded_partial docstring's width rule: ``W`` can be any width and the output keeps it.
    Every slice of a 100-wide input, in shards of the padded width 128, keeps the input's rows in each shard layout
    and orientation it lists."""
    check_readable(memory_layout, output_buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input((*_I2S_PARTIAL_SHAPE[:-1], 100), ttnn.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for sharded_slice in _i2s_partial_slices(input_tensor, memory_layout, output_buffer_type, orientation=orientation):
        assert sharded_slice.shape[-1] == 100


def test_interleaved_to_sharded_partial_rejects_slices_of_partial_tile_rows(device, expect_error):
    """96 rows in 2 slices give slices of 48 rows, against the ttnn.interleaved_to_sharded_partial docstring rule that
    a slice has a multiple of 32 rows. The op raises instead of starting slice 1 in the middle of a tile row."""
    input_tensor = ttnn.from_torch(
        torch.ones(1, 1, 96, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "multiple of 32 rows"):
        ttnn.interleaved_to_sharded_partial(
            input_tensor,
            ttnn.CoreCoord(2, 1),
            [32, 64],
            2,
            0,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.ShardOrientation.ROW_MAJOR,
        )

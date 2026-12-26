# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import (
    assert_allclose,
    assert_equal,
    assert_with_pcc,
    tt_dtype_to_torch_dtype,
)
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input


def assert_quality(
    expected_result,
    actual_result,
    ttnn_dtype,
    bf4_pcc=0.95,
    bf8_rtol=0.05,
    bf8_atol=0.025,
):
    """
     Performs dtype-aware assertions

    For bfloat8_b, performs assert_allclose with rtol + atol.
    For bfloat4_b, PCC assertion is done.
    All other dtypes are checked with assert_equal.

    Args:
        expected_result: reference tensor (ttnn or torch).
        actual_result:   tensor to compare against the reference (ttnn or torch).
        ttnn_dtype:      the ttnn dtype that determines comparison strategy.
        bf4_pcc:         PCC threshold for bfloat4_b (default 0.95).
        bf8_rtol:        relative tolerance for bfloat8_b (default 0.05).
        bf8_atol:        absolute tolerance floor for bfloat8_b (default 0.025).

    Note: assert_quality is NOT appropriate for cross-precision dtype conversions

    Returns:
        tuple: A tuple containing:
            - quality_passed (bool): True if the check passes, False otherwise
            - quality_message (str): A message describing the comparison result
    """
    if ttnn_dtype == ttnn.bfloat8_b:
        return assert_allclose(expected_result, actual_result, rtol=bf8_rtol, atol=bf8_atol)
    elif ttnn_dtype == ttnn.bfloat4_b:
        return assert_with_pcc(expected_result, actual_result, bf4_pcc)
    else:
        return assert_equal(expected_result, actual_result)


@pytest.mark.parametrize(
    "dtype",
    [ttnn.uint8, ttnn.uint16, ttnn.int32, ttnn.uint32, ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b],
)
@pytest.mark.parametrize(
    "input_shape, dim, start, length, memory_config, layout",
    [
        ((256, 32, 17, 32), 0, 168, 16, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM), ttnn.TILE_LAYOUT),
        ((1, 32, 168, 16), 1, 5, 8, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM), ttnn.ROW_MAJOR_LAYOUT),
        (
            (1, 8, 64, 128),
            1,
            4,
            4,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
                    (32, 128),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            ),
            ttnn.TILE_LAYOUT,
        ),
        (
            (1, 8, 64, 128),
            3,
            32,
            32,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
                    (32, 128),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            ),
            ttnn.TILE_LAYOUT,
        ),
        (
            (1, 8, 128, 128),
            2,
            96,
            32,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
                    (64, 128),
                    ttnn.ShardOrientation.COL_MAJOR,
                ),
            ),
            ttnn.ROW_MAJOR_LAYOUT,
        ),
        (
            (1, 1, 32, 576),
            -1,
            512,
            64,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(3, 3))}),
                    (32, 64),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            ),
            ttnn.TILE_LAYOUT,
        ),
        (
            (1, 1, 8, 576),
            3,
            512,
            64,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(3, 3))}),
                    (8, 64),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            ),
            ttnn.ROW_MAJOR_LAYOUT,
        ),
        (
            (1, 32, 16, 192),
            3,
            128,
            64,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(6, 7))}),
                    (128, 32),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            ),
            ttnn.TILE_LAYOUT,
        ),
        # Regression for #58523: block-sharded COL_MAJOR produced a non-rectangular output grid
        (
            (1, 1, 128, 256),
            3,
            64,
            64,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
                    (32, 64),
                    ttnn.ShardOrientation.COL_MAJOR,
                ),
            ),
            ttnn.TILE_LAYOUT,
        ),
        (
            (1, 1, 128, 256),
            2,
            32,
            32,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
                    (32, 64),
                    ttnn.ShardOrientation.COL_MAJOR,
                ),
            ),
            ttnn.TILE_LAYOUT,
        ),
        (
            (1, 1, 128, 256),
            3,
            128,
            128,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 3))}),
                    (64, 64),
                    ttnn.ShardOrientation.COL_MAJOR,
                ),
            ),
            ttnn.TILE_LAYOUT,
        ),
    ],
    ids=[
        "dram_dim0_tile",
        "dram_dim1_rm",
        "l1_height_sharded_dim1_tile",
        "l1_height_sharded_dim3_tile",
        "l1_height_sharded_dim2_rm",
        "l1_width_sharded_dim3_tile",
        "l1_width_sharded_dim3_rm",
        "l1_block_sharded_dim3_tile",
        "l1_block_sharded_col_major_dim3_tile",
        "l1_block_sharded_col_major_dim2_tile",
        "l1_block_sharded_col_major_non_square_grid_dim3_tile",
    ],
)
def test_narrow(input_shape, dim, start, length, memory_config, layout, dtype, device):
    if (dtype == ttnn.bfloat8_b or dtype == ttnn.bfloat4_b) and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("Skipping test for bfloat8_b or bfloat4_b with ROW_MAJOR_LAYOUT")

    if dtype in [ttnn.uint8, ttnn.uint16, ttnn.int32, ttnn.uint32]:
        torch_input_tensor = torch.randint(0, 128, input_shape, dtype=tt_dtype_to_torch_dtype[dtype])
    else:
        torch_input_tensor = torch.randn(input_shape, dtype=tt_dtype_to_torch_dtype[dtype])
    torch_result = torch.narrow(torch_input_tensor, dim, start, length)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=layout, dtype=dtype, device=device, memory_config=memory_config
    )
    ttnn_output = ttnn.narrow(input_tensor, dim, start, length)

    assert layout == ttnn_output.layout
    assert memory_config.buffer_type == ttnn_output.memory_config().buffer_type
    assert memory_config.memory_layout == ttnn_output.memory_config().memory_layout
    if memory_config.shard_spec is not None:
        assert memory_config.shard_spec.orientation == ttnn_output.memory_config().shard_spec.orientation
    if memory_config.shard_spec is not None:
        # Consume the narrowed tensor through its shard spec, so a grid/orientation mismatch is caught
        ttnn_output = ttnn.to_memory_config(ttnn_output, ttnn.DRAM_MEMORY_CONFIG)
    output = ttnn.to_torch(ttnn_output)
    # bf8_atol=0.05: unseeded randn input; worst observed bf8 delta across runs is ~0.047
    assert_quality(torch_result, output, dtype, bf8_atol=0.05)


@pytest.mark.parametrize(
    "input_shape, dim, start, length, memory_config, layout",
    [
        (
            (8, 4, 128, 128),
            3,
            32,
            32,
            ttnn.MemoryConfig(
                buffer_type=ttnn.BufferType.L1,
                memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                shard_spec=ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
                    (32, 128),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            ),
            ttnn.TILE_LAYOUT,
        ),
    ],
    ids=["l1_height_sharded"],
)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
def test_narrow_mesh(input_shape, dim, start, length, memory_config, layout, mesh_device):
    torch_input_tensor = torch.randn(input_shape, dtype=torch.bfloat16)
    torch_result = torch.narrow(torch_input_tensor, dim, start, length)
    mesh_config = ttnn.MeshMapperConfig([ttnn.PlacementShard(0), ttnn.PlacementShard(1)], mesh_device.shape)

    input_tensor_mesh = ttnn.from_torch(
        torch_input_tensor,
        device=mesh_device,
        layout=layout,
        dtype=ttnn.bfloat16,
        memory_config=memory_config,
        mesh_mapper=ttnn.create_mesh_mapper(mesh_device, mesh_config),
    )
    ttnn_output = ttnn.narrow(input_tensor_mesh, dim, start, length)

    output = ttnn.to_torch(
        ttnn_output, mesh_composer=ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(dims=[0, 1]))
    )
    assert_equal(torch_result, output)


@pytest.mark.parametrize(
    "input_shape, dim, start, length",
    [
        ((1, 1, 40, 64), 2, 32, 32),
        ((1, 1, 40, 64), 2, 0, 64),
        ((1, 1, 32, 40), 3, 32, 32),
        ((1, 1, 32, 40), 3, 0, 64),
        # negative start below -logical (but within -padded) must be rejected, not underflow
        ((1, 1, 40, 64), 2, -64, 32),
    ],
    ids=[
        "height_ends_in_pad",
        "height_full_padded",
        "width_ends_in_pad",
        "width_full_padded",
        "height_negative_start_below_logical",
    ],
)
def test_narrow_rejects_window_into_tile_padding(input_shape, dim, start, length, device, expect_error):
    # Regression for #55310: bounds are checked against the logical shape, not the tile-padded shape.
    # torch.narrow rejects all of these windows too, since start + length exceeds the logical size.
    torch_input_tensor = torch.ones(input_shape, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    with expect_error(RuntimeError, "out of bounds"):
        ttnn.narrow(input_tensor, dim, start, length)


@pytest.mark.parametrize(
    "dtype, shard_width",
    [
        (ttnn.uint8, 16),
        (ttnn.bfloat16, 8),
        (ttnn.float32, 4),
        # shards narrower than the 16-byte L1 alignment
        (ttnn.uint8, 8),
        (ttnn.bfloat16, 4),
        (ttnn.float32, 2),
    ],
    ids=["uint8", "bfloat16", "float32", "uint8_8b_shard", "bfloat16_8b_shard", "float32_8b_shard"],
)
@pytest.mark.parametrize("start_shard, num_shards", [(1, 1), (2, 1), (4, 2)])
def test_narrow_row_major_width_sharded_full_shards(dtype, shard_width, start_shard, num_shards, device):
    # Regression for #68326: a window of whole shards works for any dtype, including shards narrower than the
    # 16-byte L1 alignment. The base address is unchanged, so start * element_size is never used as an address offset.
    input_shape = (1, 1, 32, 8 * shard_width)
    start = start_shard * shard_width
    length = num_shards * shard_width
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))}),
            (32, shard_width),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    torch_input_tensor = torch.randint(0, 128, input_shape, dtype=tt_dtype_to_torch_dtype[dtype])
    torch_result = torch.narrow(torch_input_tensor, 3, start, length)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, device=device, memory_config=memory_config)
    ttnn_output = ttnn.narrow(input_tensor, 3, start, length)

    output = ttnn.to_torch(ttnn.to_memory_config(ttnn_output, ttnn.DRAM_MEMORY_CONFIG))
    assert_equal(torch_result, output)


def _l1_sharded_memory_config(memory_layout, shard_shape):
    return ttnn.MemoryConfig(
        memory_layout,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))}),
            shard_shape,
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


@pytest.mark.parametrize(
    "input_shape, dim, start, length, layout, memory_config, message",
    [
        (
            (1, 64),
            -1,
            32,
            32,
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.DRAM_MEMORY_CONFIG,
            "not supported for ROW_MAJOR DRAM INTERLEAVED",
        ),
        (
            (64,),
            0,
            32,
            32,
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.DRAM_MEMORY_CONFIG,
            "not supported for ROW_MAJOR DRAM INTERLEAVED",
        ),
        (
            (1, 64),
            -1,
            1,
            32,
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.DRAM_MEMORY_CONFIG,
            "not supported for ROW_MAJOR DRAM INTERLEAVED",
        ),
        (
            (192,),
            0,
            64,
            32,
            ttnn.TILE_LAYOUT,
            ttnn.DRAM_MEMORY_CONFIG,
            "padded rank",
        ),
        (
            (64,),
            0,
            32,
            32,
            ttnn.TILE_LAYOUT,
            ttnn.DRAM_MEMORY_CONFIG,
            "padded rank",
        ),
        (
            (4, 64, 64),
            0,
            0,
            2,
            ttnn.TILE_LAYOUT,
            ttnn.MemoryConfig(
                ttnn.BufferType.L1,
                ttnn.NdShardSpec(
                    ttnn.Shape([1, 32, 32]),
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))}),
                ),
            ),
            "not supported for ND-sharded",
        ),
        (
            (1, 1, 8, 64),
            -1,
            0,
            32,
            ttnn.ROW_MAJOR_LAYOUT,
            _l1_sharded_memory_config(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (1, 64)),
            "ROW_MAJOR L1 sharded tensor only supports full shards",
        ),
        (
            (1, 1, 32, 64),
            -1,
            4,
            8,
            ttnn.ROW_MAJOR_LAYOUT,
            _l1_sharded_memory_config(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (32, 8)),
            "ROW_MAJOR L1 sharded tensor only supports full shards",
        ),
    ],
    ids=[
        "dram_rm_last_dim",
        "dram_rm_rank1",
        "dram_rm_last_dim_unaligned_start",
        "dram_tile_rank1_wrapping_bank_check",
        "dram_tile_rank1",
        "l1_nd_sharded",
        "l1_height_sharded_rm_width_inside_shard",
        "l1_width_sharded_rm_partial_shard",
    ],
)
def test_narrow_rejects_unsupported_input(
    input_shape, dim, start, length, layout, memory_config, message, device, expect_error
):
    # Regression for #68326: these used to fail with low-level buffer/tensor-spec errors instead of a narrow error.
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device, memory_config=memory_config)
    with expect_error(RuntimeError, message):
        ttnn.narrow(input_tensor, dim, start, length)


@pytest.mark.parametrize(
    "input_shape, dim, start, length",
    [
        ((1, 1, 40, 64), 2, 0, 32),
        # negative start that wraps to 0 against the logical size (40), not the padded size (64)
        ((1, 1, 40, 64), 2, -40, 32),
        # full logical extent takes the early return, before the tile-alignment checks
        ((1, 1, 40, 64), 2, 0, 40),
    ],
    ids=["height_within_logical", "height_negative_start_wraps_to_zero", "height_full_logical"],
)
def test_narrow_non_tile_aligned_logical_shape_in_bounds(input_shape, dim, start, length, device):
    torch_input_tensor = torch.randn(input_shape, dtype=torch.bfloat16)
    torch_result = torch.narrow(torch_input_tensor, dim, start, length)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ttnn_output = ttnn.narrow(input_tensor, dim, start, length)

    assert list(ttnn_output.shape) == list(torch_result.shape)
    assert_equal(torch_result, ttnn.to_torch(ttnn_output))


@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat8_b],
)
@pytest.mark.parametrize(
    "input_shape, dim, start, length, memory_config, layout",
    [((14336, 7168), 0, 0, 96, ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM), ttnn.TILE_LAYOUT)],
)
def test_narrow_regression(input_shape, dim, start, length, memory_config, layout, dtype, device):
    torch_input_tensor = torch.randn(input_shape, dtype=tt_dtype_to_torch_dtype[dtype])
    torch_result = torch.narrow(torch_input_tensor, dim, start, length)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=layout, dtype=dtype, device=device, memory_config=memory_config
    )
    ttnn_output = ttnn.narrow(input_tensor, dim, start, length)

    assert layout == ttnn_output.layout
    assert memory_config.buffer_type == ttnn_output.memory_config().buffer_type
    assert memory_config.memory_layout == ttnn_output.memory_config().memory_layout
    output = ttnn.to_torch(ttnn_output)
    # bf8_atol=0.05: unseeded randn input; worst observed bf8 delta across runs is ~0.047
    assert_quality(torch_result, output, dtype, bf8_atol=0.05)


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.narrow))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.narrow))
def test_narrow_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Every dtype and layout the ttnn.narrow docstring lists narrows in DRAM, with ``start`` on the first bank, to a
    view that shares the input's buffer."""
    check_readable(dtype, layout, buffer_type)
    num_banks = ttnn.get_memory_view(device, buffer_type).num_banks
    memory_config = interleaved_memory_config(buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input((2 * num_banks, 30, 40), dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
    )
    expected = ttnn.to_torch(input_tensor)

    output = ttnn.narrow(input_tensor, 0, 0, num_banks)
    assert output.dtype == dtype
    assert output.layout == layout
    assert output.memory_config() == memory_config
    assert output.buffer_address() == input_tensor.buffer_address()
    assert_exact(expected[:num_banks], ttnn.to_torch(output))

    # Each index of dim 0 holds a whole number of pages, so start = num_banks falls on the first bank. A negative
    # dim and start count from the end.
    assert_exact(expected[num_banks:], ttnn.to_torch(ttnn.narrow(input_tensor, 0, num_banks, num_banks)))
    assert_exact(expected[num_banks:], ttnn.to_torch(ttnn.narrow(input_tensor, -3, -num_banks, num_banks)))

    output = ttnn.narrow(input_tensor, 0, 0, 2 * num_banks)
    assert output.buffer_address() == input_tensor.buffer_address()
    assert output.shape == input_tensor.shape

    # With all leading dims 1, the second-to-last dim can be narrowed: TILE in whole tiles, with a row of num_banks
    # tiles so every tile row starts on the first bank, and ROW_MAJOR from a row that is a multiple of num_banks.
    height_shape, start, length = (1, 64, 32 * num_banks), 32, 32
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        height_shape, start, length = (1, 2 * num_banks, 40), num_banks, num_banks
    input_tensor = ttnn.from_torch(
        full_range_input(height_shape, dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    expected = ttnn.to_torch(input_tensor)
    assert_exact(expected[:, start : start + length], ttnn.to_torch(ttnn.narrow(input_tensor, -2, start, length)))


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_narrow_docstring_writes_through_view(layout, device):
    """A write into the view shows in the input, as the ttnn.narrow docstring says."""
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    input_tensor = ttnn.from_torch(
        torch.zeros(2 * num_banks, 30, 40), dtype=ttnn.bfloat16, layout=layout, device=device
    )
    view = ttnn.narrow(input_tensor, 0, num_banks, num_banks)
    ones = ttnn.from_torch(torch.ones(num_banks, 30, 40), dtype=ttnn.bfloat16, layout=layout, device=device)

    ttnn.copy(ones, view)

    expected = torch.cat([torch.zeros(num_banks, 30, 40), torch.ones(num_banks, 30, 40)])
    assert_exact(expected, ttnn.to_torch(input_tensor))


def _l1_sharded(memory_layout, num_cores, shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    return ttnn.MemoryConfig(
        memory_layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


@pytest.mark.parametrize(
    "shape, memory_layout, num_cores, shard_shape, dim, start, length, narrowed_shard_shape, narrowed_cores",
    [
        ((1, 1, 256, 64), ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 8, [32, 64], -2, 64, 96, [32, 64], 3),
        ((1, 1, 32, 256), ttnn.TensorMemoryLayout.WIDTH_SHARDED, 4, [32, 64], -1, 64, 128, [32, 64], 2),
        ((1, 1, 32, 256), ttnn.TensorMemoryLayout.WIDTH_SHARDED, 4, [32, 64], -1, 96, 32, [32, 32], 1),
    ],
    ids=["complete_height_shards", "complete_width_shards", "inside_one_tile_tall_shard"],
)
def test_narrow_docstring_l1_sharded(
    shape, memory_layout, num_cores, shard_shape, dim, start, length, narrowed_shard_shape, narrowed_cores, device
):
    """L1 sharded TILE windows the ttnn.narrow docstring allows: complete shards keep the shard shape on fewer cores,
    and a window inside a one-tile-tall shard shrinks the shard shape too."""
    memory_config = _l1_sharded(memory_layout, num_cores, shard_shape)
    x = full_range_input(shape, ttnn.bfloat16)
    input_tensor = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )

    output = ttnn.narrow(input_tensor, dim, start, length)

    shard_spec = output.memory_config().shard_spec
    assert output.memory_config().memory_layout == memory_layout
    assert list(shard_spec.shape) == narrowed_shard_shape
    assert shard_spec.grid.num_cores() == narrowed_cores
    expected = torch.narrow(ttnn.to_torch(input_tensor), dim, start, length)
    assert_exact(expected, ttnn.to_torch(ttnn.to_memory_config(output, ttnn.DRAM_MEMORY_CONFIG)))


@pytest.mark.parametrize(
    "dim, start, length, narrowed_cores",
    [(-2, 64, 64, 2), (-1, 64, 64, 2), (-2, 0, 64, 2), (-1, 0, 64, 2)],
    ids=["bottom_shard_row", "right_shard_column", "top_shard_row", "left_shard_column"],
)
def test_narrow_docstring_l1_block_sharded(dim, start, length, narrowed_cores, device):
    """L1 BLOCK_SHARDED TILE windows over complete shards on a 2x2 core grid keep the shard shape on the cores that
    hold the window."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [64, 64], ttnn.ShardOrientation.ROW_MAJOR),
    )
    input_tensor = ttnn.from_torch(
        full_range_input((1, 1, 128, 128), ttnn.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )

    output = ttnn.narrow(input_tensor, dim, start, length)

    shard_spec = output.memory_config().shard_spec
    assert output.memory_config().memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
    assert list(shard_spec.shape) == [64, 64]
    assert shard_spec.grid.num_cores() == narrowed_cores
    expected = torch.narrow(ttnn.to_torch(input_tensor), dim, start, length)
    assert_exact(expected, ttnn.to_torch(ttnn.to_memory_config(output, ttnn.DRAM_MEMORY_CONFIG)))


def test_narrow_docstring_rejects_last_dim_inside_taller_tile_shard(device, expect_error):
    """Narrowing the last dim inside a shard needs shards one tile (32 rows) tall."""
    memory_config = _l1_sharded(ttnn.TensorMemoryLayout.WIDTH_SHARDED, 4, [64, 64])
    input_tensor = ttnn.from_torch(
        torch.ones(1, 1, 64, 256),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    with expect_error(RuntimeError, "only supports full shards or splitting"):
        ttnn.narrow(input_tensor, -1, 96, 32)


@pytest.mark.parametrize(
    "input_shape, layout, dim, start, length, message",
    [
        ((2, 64, 64), ttnn.TILE_LAYOUT, 1, 0, 32, "preceding dimensions to be trivial"),
        ((1, 64, 64), ttnn.TILE_LAYOUT, -1, 0, 32, "preceding dimensions to be trivial"),
        ((1, 64, 64), ttnn.TILE_LAYOUT, 1, 16, 32, "multiples of TILE_HEIGHT"),
        # Tile row 1 of a 2-tile-wide input starts on page 2, and dim 0 index 1 of a 30-row input on page 30. Neither
        # is a multiple of the 12, 8 or 7 DRAM banks of Wormhole and Blackhole.
        ((1, 64, 64), ttnn.TILE_LAYOUT, 1, 32, 32, "aligned with number of banks"),
        ((4, 30, 40), ttnn.ROW_MAJOR_LAYOUT, 0, 1, 2, "aligned with number of banks"),
        # A ROW_MAJOR DRAM interleaved input cannot be narrowed on its last dim, since each page holds a full row.
        ((1, 128), ttnn.ROW_MAJOR_LAYOUT, -1, 64, 64, "not supported for ROW_MAJOR DRAM INTERLEAVED"),
    ],
    ids=[
        "dim_after_nontrivial",
        "tile_last_dim",
        "tile_unaligned_height",
        "start_off_first_bank",
        "rm_start_off_first_bank",
        "rm_last_dim",
    ],
)
def test_narrow_docstring_rejects_dram_interleaved(
    input_shape, layout, dim, start, length, message, device, expect_error
):
    """DRAM interleaved windows the ttnn.narrow docstring excludes."""
    input_tensor = ttnn.from_torch(
        torch.ones(input_shape),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, message):
        ttnn.narrow(input_tensor, dim, start, length)


def test_narrow_docstring_rejects_l1_interleaved(device, expect_error):
    """L1 interleaved inputs are not supported."""
    input_tensor = ttnn.from_torch(
        torch.ones(4, 64, 64),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "not yet implemented"):
        ttnn.narrow(input_tensor, 0, 0, 2)


@pytest.mark.parametrize("start", [8, 16])
def test_narrow_docstring_row_major_width_sharded_complete_shards(start, device):
    """A ROW_MAJOR input can be narrowed on its last dim in complete shards, from any shard: a BFLOAT16 input with
    8-element shards narrows from element 8 and from element 16."""
    memory_config = _l1_sharded(ttnn.TensorMemoryLayout.WIDTH_SHARDED, 8, [32, 8])
    x = full_range_input((1, 1, 32, 64), ttnn.bfloat16)
    input_tensor = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )

    output = ttnn.narrow(input_tensor, -1, start, 8)

    assert_exact(x[..., start : start + 8], ttnn.to_torch(ttnn.to_memory_config(output, ttnn.DRAM_MEMORY_CONFIG)))

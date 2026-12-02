# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.data_movement.docstring_support import (
    check_readable,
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


# The cache tensor has 2 * 3 * 64 = 384 rows of width 128, written in 3 slices of 128 rows that cross the batch and
# channel boundaries. Shard shape and core grid size (x, y) of each shard layout, for one [1, 1, 128, 128] slice.
_CACHE_SHAPE = (2, 3, 64, 128)
_NUM_SLICES = 3
_SLICE_SHARDS = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: ((32, 128), {"ROW_MAJOR": (2, 2), "COL_MAJOR": (2, 2)}),
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: ((128, 64), {"ROW_MAJOR": (2, 1), "COL_MAJOR": (1, 2)}),
    # Shards of 64 x 32 on a non-square grid: 4 across the width in a ROW_MAJOR grid row, 4 down a COL_MAJOR column.
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: ((64, 32), {"ROW_MAJOR": (4, 2), "COL_MAJOR": (2, 4)}),
}
_SHARD_ORIENTATIONS = [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR]


def _write_every_slice(
    device,
    values,
    dtype,
    layout,
    memory_layout,
    buffer_type,
    cache_dtype,
    cache_buffer_type,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
):
    """Shards each slice of ``values`` (``_CACHE_SHAPE``) in ``dtype`` and writes it with
    ttnn.sharded_to_interleaved_partial into a cache tensor of ``cache_dtype`` whose values all differ from the slices'.
    After each write, the slice's rows must hold the slice and every other row must be unchanged. When the dtypes
    differ, zeros are compared by value."""
    width = _CACHE_SHAPE[-1]
    slice_height = values.numel() // width // _NUM_SLICES
    shard_shape, grids = _SLICE_SHARDS[memory_layout]
    grid_x, grid_y = grids[orientation.name]
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    slice_memory_config = ttnn.MemoryConfig(memory_layout, buffer_type, ttnn.ShardSpec(grid, shard_shape, orientation))
    slices = [
        ttnn.from_torch(
            slice_values.reshape(1, 1, slice_height, width),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=slice_memory_config,
        )
        for slice_values in values.reshape(-1, width).split(slice_height)
    ]
    slice_rows = torch.cat([ttnn.to_torch(sharded_slice).reshape(-1, width) for sharded_slice in slices])
    # Every value of the cache differs from the slices', so the test sees each one written.
    cache_memory_config = interleaved_memory_config(cache_buffer_type)
    cache_tensor = ttnn.from_torch(
        torch.where(slice_rows == 1, 2, 1).to(slice_rows.dtype).reshape(_CACHE_SHAPE),
        dtype=cache_dtype,
        layout=layout,
        device=device,
        memory_config=cache_memory_config,
    )
    expected = ttnn.to_torch(cache_tensor).reshape(-1, width).to(torch.float64)

    for slice_index, sharded_slice in enumerate(slices):
        output = ttnn.sharded_to_interleaved_partial(sharded_slice, cache_tensor, _NUM_SLICES, slice_index)

        assert output.buffer_address() == cache_tensor.buffer_address()
        assert output.dtype == cache_dtype
        assert output.layout == layout
        assert output.memory_config() == cache_memory_config
        rows = slice(slice_index * slice_height, (slice_index + 1) * slice_height)
        expected[rows] = slice_rows[rows].to(torch.float64)
        assert_exact(expected.reshape(_CACHE_SHAPE), ttnn.to_torch(cache_tensor), signed_zeros=cache_dtype == dtype)


@pytest.mark.parametrize(
    "cache_buffer_type",
    docstring_interleaved_buffer_type_params(ttnn.sharded_to_interleaved_partial, label="Output"),
)
@pytest.mark.parametrize(
    "memory_layout, buffer_type", docstring_sharded_params(ttnn.sharded_to_interleaved_partial, "Input")
)
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.sharded_to_interleaved_partial))
@pytest.mark.parametrize("orientation", _SHARD_ORIENTATIONS, ids=lambda o: o.name)
def test_sharded_to_interleaved_partial_docstring_supported_inputs(
    orientation, dtype, layout, memory_layout, buffer_type, cache_buffer_type, device
):
    """Writes every slice of a sharded input of each dtype, layout and shard layout the
    ttnn.sharded_to_interleaved_partial docstring lists into a cache tensor in each interleaved buffer type it lists,
    in both shard orientations."""
    check_readable(dtype, layout, memory_layout, buffer_type, cache_buffer_type)
    _write_every_slice(
        device,
        full_range_input(_CACHE_SHAPE, dtype),
        dtype,
        layout,
        memory_layout,
        buffer_type,
        dtype,
        cache_buffer_type,
        orientation,
    )


@pytest.mark.parametrize(
    "cache_buffer_type",
    docstring_interleaved_buffer_type_params(ttnn.sharded_to_interleaved_partial, label="Output"),
)
@pytest.mark.parametrize(
    "input_dtype, cache_dtype",
    docstring_dtype_conversion_params(ttnn.sharded_to_interleaved_partial, "`input_tensor`", "`cache_tensor`"),
)
def test_sharded_to_interleaved_partial_docstring_cache_dtype(input_dtype, cache_dtype, cache_buffer_type, device):
    """Writes every slice of a HEIGHT_SHARDED TILE input into a cache tensor of each dtype the
    ttnn.sharded_to_interleaved_partial docstring lists for an input of another dtype. The input values are exact in
    both dtypes and hold no NaN, so the cache tensor holds them."""
    check_readable(input_dtype, cache_dtype, cache_buffer_type)
    _write_every_slice(
        device,
        convertible_input(_CACHE_SHAPE, input_dtype, cache_dtype),
        input_dtype,
        ttnn.TILE_LAYOUT,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        cache_dtype,
        cache_buffer_type,
    )


@pytest.mark.parametrize(
    "memory_layout, buffer_type", docstring_sharded_params(ttnn.sharded_to_interleaved_partial, "Input")
)
def test_sharded_to_interleaved_partial_docstring_round_trip(memory_layout, buffer_type, device):
    """Copies every slice of a tensor with ttnn.interleaved_to_sharded_partial into each shard layout the
    ttnn.sharded_to_interleaved_partial docstring lists, and writes it back with the same num_slices and slice_index
    into a cache tensor whose values all differ from the input's: the cache tensor ends up equal to the input."""
    check_readable(memory_layout, buffer_type)
    if buffer_type != ttnn.BufferType.L1:
        pytest.skip("ttnn.interleaved_to_sharded_partial copies slices into L1")
    input_tensor = ttnn.from_torch(
        full_range_input(_CACHE_SHAPE, ttnn.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    expected = ttnn.to_torch(input_tensor)
    cache_tensor = ttnn.from_torch(
        torch.where(expected == 1, 2, 1).to(expected.dtype), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    shard_shape, grids = _SLICE_SHARDS[memory_layout]
    grid_size = grids["ROW_MAJOR"]
    for slice_index in range(_NUM_SLICES):
        sharded_slice = ttnn.interleaved_to_sharded_partial(
            input_tensor,
            ttnn.CoreCoord(*grid_size),
            shard_shape,
            _NUM_SLICES,
            slice_index,
            memory_layout,
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        ttnn.sharded_to_interleaved_partial(sharded_slice, cache_tensor, _NUM_SLICES, slice_index)

    assert_exact(expected, ttnn.to_torch(cache_tensor))


def _height_sharded_slice(device, rows, dtype=ttnn.bfloat16):
    """A [1, 1, rows, 64] TILE slice, HEIGHT_SHARDED on one L1 core."""
    padded_rows = -(-rows // 32) * 32
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (padded_rows, 64), ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        torch.ones(1, 1, rows, 64), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )


def _cache(device, rows, dtype=ttnn.bfloat16):
    return ttnn.from_torch(torch.zeros(1, 1, rows, 64), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def test_sharded_to_interleaved_partial_rejects_slices_of_partial_tile_rows(device, expect_error):
    """A cache of 96 rows in 2 slices gives slices of 48 rows, against the docstring rule that a slice has a multiple
    of 32 rows. The op raises instead of writing slice 1 from the middle of a tile row."""
    with expect_error(RuntimeError, "multiple of 32 rows"):
        ttnn.sharded_to_interleaved_partial(_height_sharded_slice(device, 32), _cache(device, 96), 2, 0)


def test_sharded_to_interleaved_partial_rejects_a_slice_of_another_size(device, expect_error):
    """A slice of 48 rows (2 tile rows) for a cache of 96 rows in 3 slices of 32 rows is not the ``[1, 1, R, W]`` slice
    the docstring asks for. The op raises instead of writing past the slice, and past the cache for the last one."""
    with expect_error(RuntimeError, "one slice of the cache tensor"):
        ttnn.sharded_to_interleaved_partial(_height_sharded_slice(device, 48), _cache(device, 96), 3, 2)


def test_sharded_to_interleaved_partial_rejects_another_output_dtype(device, expect_error):
    """The docstring asks for an ``output_dtype`` of `None` or the cache tensor's dtype; another one raises."""
    with expect_error(RuntimeError, "output_dtype must be None"):
        ttnn.sharded_to_interleaved_partial(
            _height_sharded_slice(device, 32), _cache(device, 64), 2, 0, output_dtype=ttnn.float32
        )

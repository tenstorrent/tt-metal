# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math
import re

import torch
import pytest
import ttnn
from tests.ttnn.utils_for_testing import assert_equal
from tests.ttnn.unit_tests.operations.data_movement.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input


def run_nonzero_and_validate(torch_input, ttnn_input, device):
    """Run ttnn.nonzero, extract count + indices, compare to torch.nonzero() reference."""
    output = ttnn.nonzero(ttnn_input)

    # output_0: count tensor [1, 1, 1, 8]
    count_tensor = ttnn.to_torch(ttnn.from_device(output[0]))
    count = int(count_tensor[0, 0, 0, 0].item())

    # output_1: [1, 1, 1, N*4] where each non-zero has a (b,n,h,c) 4-tuple of uint32 values
    indices_tensor = ttnn.to_torch(ttnn.from_device(output[1]))
    tt_indices = indices_tensor[0, 0, 0, : count * 4].reshape(count, 4).int()

    ref_indices = torch.nonzero(torch_input, as_tuple=False).int()

    assert count == ref_indices.shape[0], f"Count mismatch: got {count}, expected {ref_indices.shape[0]}"
    assert_equal(tt_indices, ref_indices)


def make_row_distinct_zero_pattern(shape):
    """Dense data whose zero pattern is unique to each row.

    The other sharded tests zero every 2nd or 3rd flat element of an even-width
    tensor, which gives every row an identical zero pattern.  That is invariant
    under a row mix-up, so a reader that fetches the right column-shard of the
    wrong row still produces the expected indices.

    Row r zeroes the columns given by the set bits of r, which is unique per row
    for any row count up to 2**width.  Row 0 is left zero-free.  The assertion
    below is the helper's contract: pairwise-distinct patterns are what make a
    row mix-up — including a whole-batch swap — change the emitted (b, n, h, c)
    tuples, so a shape that cannot satisfy it must fail loudly rather than
    silently weaken every case built on it.
    """
    torch_input = torch.arange(1, math.prod(shape) + 1, dtype=torch.bfloat16).reshape(shape)
    rows = torch_input.reshape(-1, shape[-1])
    num_rows, width = rows.shape
    for r in range(num_rows):
        for k in range(width):
            if (r >> k) & 1:
                rows[r, k] = 0

    patterns = {tuple((rows[r] == 0).tolist()) for r in range(num_rows)}
    assert len(patterns) == num_rows, f"zero pattern repeats: {len(patterns)} distinct across {num_rows} rows"
    return torch_input


def make_ttnn_tensor(torch_tensor, layout, device, mem_config=None):
    dtype = ttnn.bfloat16
    if mem_config is None:
        return ttnn.from_torch(torch_tensor, dtype=dtype, layout=layout, device=device)
    return ttnn.from_torch(torch_tensor, dtype=dtype, layout=layout, device=device, memory_config=mem_config)


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 1, 32])),
        (torch.Size([1, 1, 1, 64])),
    ),
)
def test_non_zero_indices_ttnn(input_shapes, device):
    torch.manual_seed(0)

    torch_input_tensor = torch.ones(input_shapes)
    torch_input_tensor[..., ::2] = 0

    ref_indices = torch.nonzero(torch_input_tensor, as_tuple=False).int()  # [K, 4]

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output_tensor = ttnn.nonzero(input_tensor, queue_id=0)

    output_tensor1 = ttnn.to_layout(output_tensor[0], ttnn.ROW_MAJOR_LAYOUT)
    output_tensor1 = ttnn.from_device(output_tensor1)
    output_tensor1 = ttnn.to_torch(output_tensor1)
    no_of_non_zero_indices = int(output_tensor1[..., 0].item())

    output_tensor2 = ttnn.to_layout(output_tensor[1], ttnn.ROW_MAJOR_LAYOUT)
    output_tensor2 = ttnn.from_device(output_tensor2)
    output_tensor2 = ttnn.to_torch(output_tensor2)
    tt_indices = output_tensor2[0, 0, 0, : no_of_non_zero_indices * 4].reshape(no_of_non_zero_indices, 4).int()

    assert_equal(ref_indices, tt_indices)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768}], indirect=True)
def test_nonzero(
    device,
    reset_seeds,
):
    torch_input = torch.tensor([[[[0, 4, 0, 2, 4, 0, 3]]]])

    ttnn_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device)
    for i in range(6):
        output_indices, output_tensor = ttnn.nonzero(ttnn_input)
        ttnn.deallocate(output_indices)
        ttnn.deallocate(output_tensor)


@pytest.mark.parametrize(
    "shape",
    [
        [1, 1, 4, 8],
        [1, 2, 4, 8],
        [2, 1, 4, 8],
        [2, 3, 4, 5],
    ],
)
def test_nonzero_multi_dim_row_major(shape, device):
    torch.manual_seed(42)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input.flatten()[::3] = 0

    ttnn_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape",
    [
        [1, 1, 1, 32],
        [1, 1, 1, 64],
        [1, 1, 32, 32],
        [1, 1, 32, 64],
        [2, 1, 32, 64],
    ],
)
def test_nonzero_tile_layout(shape, device):
    torch.manual_seed(7)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input.flatten()[::4] = 0

    ttnn_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape,num_cores",
    [
        ([1, 1, 4, 8], 4),  # 4 rows sharded across 4 cores
        ([1, 1, 8, 16], 4),  # 8 rows across 4 cores (2 rows each)
    ],
)
def test_nonzero_height_sharded_row_major(shape, num_cores, device):
    torch.manual_seed(1)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input.flatten()[::2] = 0

    total_rows = shape[0] * shape[1] * shape[2]
    shard_height = total_rows // num_cores
    shard_width = shape[-1]

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    shard_spec = ttnn.ShardSpec(grid, [shard_height, shard_width], ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.ROW_MAJOR_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "memory_layout, grid_end, shard_shape, width, orientation",
    [
        (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (3, 0), [2, 8], 8, ttnn.ShardOrientation.ROW_MAJOR),
        (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (1, 1), [4, 8], 16, ttnn.ShardOrientation.ROW_MAJOR),
        (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (1, 1), [4, 8], 16, ttnn.ShardOrientation.COL_MAJOR),
    ],
    ids=["height", "block_row_major", "block_col_major"],
)
def test_nonzero_sharded_row_major_uneven_shard(memory_layout, grid_end, shard_shape, width, orientation, device):
    # Regression: the shard padding row was scanned and reported as extra indices. 7 rows, last shard padded.
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))})
    shard_spec = ttnn.ShardSpec(grid, shard_shape, orientation)
    mem_config = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, shard_spec)

    # Put non-zero data where the padding row will land.
    filler = make_ttnn_tensor(
        torch.ones([1, 1, 8, width], dtype=torch.bfloat16), ttnn.ROW_MAJOR_LAYOUT, device, mem_config
    )
    filler.deallocate()

    torch.manual_seed(3)
    torch_input = torch.randn([1, 1, 7, width], dtype=torch.bfloat16)
    torch_input[torch_input == 0] = 1.0
    torch_input.flatten()[::2] = 0
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.ROW_MAJOR_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape,num_cores",
    [
        ([1, 1, 64, 32], 2),  # 64 rows → 2 tile-rows per shard (32 rows each)
        ([1, 1, 64, 64], 2),
    ],
)
def test_nonzero_height_sharded_tile(shape, num_cores, device):
    torch.manual_seed(2)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input.flatten()[::3] = 0

    shard_height = shape[-2] // num_cores
    shard_width = shape[-1]

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    shard_spec = ttnn.ShardSpec(grid, [shard_height, shard_width], ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.TILE_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape,num_cores",
    [
        ([1, 1, 1, 32], 2),
        ([1, 1, 1, 64], 4),
    ],
)
def test_nonzero_width_sharded_row_major(shape, num_cores, device):
    torch.manual_seed(3)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input.flatten()[::2] = 0

    total_rows = shape[0] * shape[1] * shape[2]
    shard_height = total_rows
    shard_width = shape[-1] // num_cores

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    shard_spec = ttnn.ShardSpec(grid, [shard_height, shard_width], ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.ROW_MAJOR_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape,num_cores",
    [
        ([1, 1, 32, 64], 2),
        ([1, 1, 32, 128], 4),
    ],
)
def test_nonzero_width_sharded_tile(shape, num_cores, device):
    torch.manual_seed(4)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input.flatten()[::3] = 0

    shard_height = shape[-2]
    shard_width = shape[-1] // num_cores

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    shard_spec = ttnn.ShardSpec(grid, [shard_height, shard_width], ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.TILE_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape,grid_shape",
    [
        ([1, 1, 4, 8], (2, 2)),  # 4 rows × 8 cols → 2×2 grid, shard [2, 4]
        ([1, 1, 8, 16], (2, 2)),  # shard [4, 8]
    ],
)
def test_nonzero_block_sharded_row_major(shape, grid_shape, device):
    torch.manual_seed(5)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input.flatten()[::2] = 0

    grid_h, grid_w = grid_shape
    total_rows = shape[0] * shape[1] * shape[2]
    shard_height = total_rows // grid_h
    shard_width = shape[-1] // grid_w

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_w - 1, grid_h - 1))})
    shard_spec = ttnn.ShardSpec(grid, [shard_height, shard_width], ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.ROW_MAJOR_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape,grid_shape",
    [
        ([1, 1, 64, 64], (2, 2)),  # shard [32, 32] (one tile per core)
        ([1, 1, 64, 128], (2, 2)),  # shard [32, 64]
    ],
)
def test_nonzero_block_sharded_tile(shape, grid_shape, device):
    torch.manual_seed(6)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input.flatten()[::4] = 0

    grid_h, grid_w = grid_shape
    shard_height = shape[-2] // grid_h
    shard_width = shape[-1] // grid_w

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_w - 1, grid_h - 1))})
    shard_spec = ttnn.ShardSpec(grid, [shard_height, shard_width], ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.TILE_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape,grid_shape",
    [
        ([1, 1, 4, 8], (2, 2)),
        ([1, 1, 8, 16], (2, 2)),
    ],
)
def test_nonzero_block_sharded_col_major_row_major(shape, grid_shape, device):
    torch.manual_seed(7)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    # bfloat16 -0.0 (0x8000) is mathematically zero so torch.nonzero skips it,
    # but the kernel's bitwise != 0 would count it. Remove all exact zeros from
    # the random data so only the explicitly masked positions are zero.
    torch_input[torch_input == 0] = 1.0
    torch_input.flatten()[::2] = 0

    grid_h, grid_w = grid_shape
    total_rows = shape[0] * shape[1] * shape[2]
    shard_height = total_rows // grid_h
    shard_width = shape[-1] // grid_w

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_w - 1, grid_h - 1))})
    shard_spec = ttnn.ShardSpec(grid, [shard_height, shard_width], ttnn.ShardOrientation.COL_MAJOR)
    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.ROW_MAJOR_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape,num_cores",
    [
        ([1, 1, 1, 32], 2),
        ([1, 1, 1, 64], 4),
    ],
)
def test_nonzero_width_sharded_col_major_row_major(shape, num_cores, device):
    torch.manual_seed(8)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input[torch_input == 0] = 1.0
    torch_input.flatten()[::2] = 0

    total_rows = shape[0] * shape[1] * shape[2]
    shard_height = total_rows
    shard_width = shape[-1] // num_cores

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    shard_spec = ttnn.ShardSpec(grid, [shard_height, shard_width], ttnn.ShardOrientation.COL_MAJOR)
    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.ROW_MAJOR_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize(
    "shape,grid_shape",
    [
        ([1, 1, 64, 64], (2, 2)),
        ([1, 1, 64, 128], (2, 2)),
    ],
)
def test_nonzero_block_sharded_col_major_tile_layout(shape, grid_shape, device):
    torch.manual_seed(9)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    torch_input[torch_input == 0] = 1.0
    torch_input.flatten()[::3] = 0

    grid_h, grid_w = grid_shape
    shard_height = shape[-2] // grid_h
    shard_width = shape[-1] // grid_w

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_w - 1, grid_h - 1))})
    shard_spec = ttnn.ShardSpec(grid, [shard_height, shard_width], ttnn.ShardOrientation.COL_MAJOR)
    mem_config = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.TILE_LAYOUT, device, mem_config)
    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize("size", [32, 64, 128])
def test_nonzero_backward_compat_1d(size, device):
    """1D-like [1, 1, 1, X] ROW_MAJOR INTERLEAVED: output matches torch.nonzero() [K, 4] format."""
    torch.manual_seed(0)
    torch_input = torch.ones([1, 1, 1, size], dtype=torch.bfloat16)
    torch_input[..., ::2] = 0

    ttnn_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output = ttnn.nonzero(ttnn_input)
    count_tensor = ttnn.to_torch(ttnn.from_device(output[0]))
    count = int(count_tensor[0, 0, 0, 0].item())
    indices_tensor = ttnn.to_torch(ttnn.from_device(output[1]))
    tt_indices = indices_tensor[0, 0, 0, : count * 4].reshape(count, 4).int()

    ref_indices = torch.nonzero(torch_input, as_tuple=False).int()
    assert count == ref_indices.shape[0]
    assert_equal(tt_indices, ref_indices)


def test_nonzero_l1_check_counts_every_buffer(device, expect_error):
    """The L1 check counts the input page next to the indices buffer, not the indices buffer alone.

    The indices buffer (16 bytes per element) is sized to 90% of the unreserved L1, so it fits on its
    own, but the one-row input page the reader also stages there (2 bytes per element) pushes the
    total past what is free. The op must reject the input itself rather than fail later when the
    buffers are allocated.
    """
    l1_unreserved = ttnn.get_max_worker_l1_unreserved_size()
    volume = int(l1_unreserved * 0.9) // 16
    torch_input = torch.ones([1, 1, 1, volume], dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    with expect_error(RuntimeError, "bytes are free") as exc_info:
        ttnn.nonzero(ttnn_input)

    # Check the sizing did what this test is about: the indices buffer fits on its own, the total does not.
    sizes = re.search(r"needs (\d+) bytes .* indices (\d+) .* only (\d+) bytes are free", str(exc_info.value))
    assert sizes is not None, str(exc_info.value)
    needed, indices, free = (int(v) for v in sizes.groups())
    assert indices <= free < needed, f"indices {indices}, needed {needed}, free {free}"


def test_nonzero_l1_output_near_limit_is_accepted(device):
    """The L1 check does not count L1 outputs twice.

    The outputs are allocated before the check runs, so the free L1 it reads already excludes them.
    The input (one 2-byte-per-element row in DRAM) is sized so that the reader's buffers (about 18
    bytes per element) plus the L1 indices output (16 bytes per element) fit, but would not fit if
    the output were subtracted a second time (16 + 16 + 18 = 50 bytes per element).
    """
    l1_unreserved = ttnn.get_max_worker_l1_unreserved_size()
    volume = (l1_unreserved // 40) // 32 * 32
    torch_input = torch.ones([1, 1, 1, volume], dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    count_out, indices_out = ttnn.nonzero(ttnn_input, memory_config=ttnn.L1_MEMORY_CONFIG)

    count = int(ttnn.to_torch(count_out)[0, 0, 0, 0].item())
    assert count == volume
    tt_indices = ttnn.to_torch(indices_out)[0, 0, 0, : count * 4].reshape(count, 4).int()
    assert_equal(tt_indices, torch.nonzero(torch_input, as_tuple=False).int())


@pytest.mark.parametrize(
    "shape,grid_shape,shard,memory_layout,orientation",
    [
        # Shard shapes are given explicitly rather than derived: under COL_MAJOR the shard grid
        # is transposed onto the core grid (TensorSpec requires shards_h <= grid_w and
        # shards_w <= grid_h), so the same core grid needs a different shard than ROW_MAJOR.
        #
        # [1, 1, 4, 8] on 2x2 / shard [2, 4]: the configuration from the bug report. grid_h,
        # grid_w, shard_height and pages-per-shard-row are all 2 here, so it pins the reported
        # case but cannot tell those four quantities apart.
        ([1, 1, 4, 8], (2, 2), [2, 4], ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.ShardOrientation.ROW_MAJOR),
        ([1, 1, 4, 8], (2, 2), [2, 4], ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.ShardOrientation.COL_MAJOR),
        # Non-square core grids in both aspect ratios, so a transposed row/column index changes
        # the answer instead of cancelling out.
        ([1, 1, 8, 16], (4, 2), [2, 8], ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.ShardOrientation.ROW_MAJOR),
        ([1, 1, 8, 16], (2, 4), [4, 4], ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.ShardOrientation.ROW_MAJOR),
        # Non-square grid with grid_h > 1 under COL_MAJOR: 4x2 shards tiling a 2-row x 4-col
        # grid. Here the orientation genuinely decides which bank holds each page, which is
        # what substantiates keeping shard orientation out of the page-id computation.
        ([1, 1, 8, 16], (2, 4), [2, 8], ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.ShardOrientation.COL_MAJOR),
        # WIDTH_SHARDED with H > 1: one core row, but still several page-rows per shard.
        # ROW_MAJOR only — with grid_h == 1 both orientations enumerate the single core row
        # identically, so a COL_MAJOR case here would be a duplicate.
        ([1, 1, 4, 8], (1, 2), [4, 4], ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.ShardOrientation.ROW_MAJOR),
        # Multi-batch: exercises the (b, n) decomposition alongside the sharded page walk.
        ([2, 2, 4, 8], (2, 2), [8, 4], ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.ShardOrientation.ROW_MAJOR),
    ],
)
def test_nonzero_sharded_row_major_row_distinct_pattern(shape, grid_shape, shard, memory_layout, orientation, device):
    """Row-major-layout WIDTH/BLOCK-sharded input, both shard orientations, with more than
    one page-row per shard.

    Note the two senses of "row major" here: the tensor layout is always ttnn.ROW_MAJOR_LAYOUT,
    while `orientation` is the shard orientation and is COL_MAJOR in some cases below.

    Regression test for the reader computing a bank-major device page index instead of the
    logical row-major page index that TensorAccessor expects.  Both formulas agree only when
    there is one column shard per row or one page-row per shard, so this needs H > 1 and more
    than one shard per row.
    """
    torch_input = make_row_distinct_zero_pattern(shape)

    grid_h, grid_w = grid_shape
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_w - 1, grid_h - 1))})
    shard_spec = ttnn.ShardSpec(grid, shard, orientation)
    mem_config = ttnn.MemoryConfig(
        memory_layout=memory_layout,
        buffer_type=ttnn.BufferType.L1,
        shard_spec=shard_spec,
    )
    ttnn_input = make_ttnn_tensor(torch_input, ttnn.ROW_MAJOR_LAYOUT, device, mem_config)

    # Guard the guard: if the input ever lands interleaved, shards_per_row collapses to 1 and
    # page_id == r, so every case here would pass while exercising none of the sharded path.
    # Shape and orientation are checked too: shards_per_row is derived from the shard width,
    # and a normalised orientation would silently turn the COL_MAJOR cases into duplicates of
    # their ROW_MAJOR twins — those cases are the whole justification for keeping orientation
    # out of the page-id computation.
    actual = ttnn_input.memory_config()
    assert actual.memory_layout == memory_layout, f"input landed as {actual.memory_layout}, expected {memory_layout}"
    assert actual.shard_spec is not None, "input landed without a shard spec"
    assert actual.shard_spec.shape == shard, f"shard landed as {actual.shard_spec.shape}, expected {shard}"
    assert (
        actual.shard_spec.orientation == orientation
    ), f"orientation landed as {actual.shard_spec.orientation}, expected {orientation}"

    run_nonzero_and_validate(torch_input, ttnn_input, device)


@pytest.mark.parametrize("output_buffer_type", docstring_interleaved_buffer_type_params(ttnn.nonzero, label="Output"))
@pytest.mark.parametrize("input_buffer_type", docstring_interleaved_buffer_type_params(ttnn.nonzero, label="Input"))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.nonzero))
def test_nonzero_docstring_supported_inputs(dtype, layout, input_buffer_type, output_buffer_type, device):
    """Runs every dtype, layout and interleaved input and output buffer type the ttnn.nonzero docstring lists."""
    check_readable(dtype, layout, input_buffer_type, output_buffer_type)
    x = full_range_input((1, 2, 32, 64), dtype)
    # Zero every third value after the first five, which hold full_range_input's special values.
    x.view(-1)[5::3] = 0
    input_tensor = ttnn.from_torch(
        x, dtype=dtype, layout=layout, device=device, memory_config=interleaved_memory_config(input_buffer_type)
    )
    count_tensor, indices_tensor = ttnn.nonzero(
        input_tensor, memory_config=interleaved_memory_config(output_buffer_type)
    )

    for output in (count_tensor, indices_tensor):
        assert output.memory_config().buffer_type == output_buffer_type
    # torch.nonzero has no UINT32 kernel, so search a float64 copy.
    expected = torch.nonzero(ttnn.to_torch(input_tensor).to(torch.float64), as_tuple=False)
    count = int(ttnn.to_torch(count_tensor)[0, 0, 0, 0].item())
    assert count == expected.shape[0]
    indices = ttnn.to_torch(indices_tensor)[0, 0, 0, : count * 4].reshape(count, 4)
    assert_exact(expected, indices)


def _read_nonzero_outputs(output):
    count = int(ttnn.to_torch(ttnn.from_device(output[0]))[0, 0, 0, 0].item())
    indices = ttnn.to_torch(ttnn.from_device(output[1]))[0, 0, 0, : count * 4].reshape(count, 4).int()
    return count, indices


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_nonzero_program_cache_rebinds_tensors(layout, device):
    """A second call with the same specs reuses the cached program, so it must pick up the new input
    and output buffers. Keep the first call's tensors alive so the second call's land elsewhere, use a
    different zero pattern, and check both calls' results."""
    shape = [1, 2, 32, 64]
    torch.manual_seed(0)
    torch_inputs = []
    for keep_prob in (0.3, 0.7):
        values = torch.randint(1, 100, shape).to(torch.bfloat16)
        torch_inputs.append(torch.where(torch.rand(shape) < keep_prob, values, torch.zeros_like(values)))
    assert not torch.equal(torch_inputs[0], torch_inputs[1])

    ttnn_inputs = []
    outputs = []
    for i, torch_input in enumerate(torch_inputs):
        ttnn_inputs.append(ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=layout, device=device))
        outputs.append(ttnn.nonzero(ttnn_inputs[-1]))
        if i == 0:
            entries_after_first = device.num_program_cache_entries()

    assert device.num_program_cache_entries() == entries_after_first, "second call should hit the program cache"
    assert outputs[0][1].buffer_address() != outputs[1][1].buffer_address()

    for torch_input, output in zip(torch_inputs, outputs):
        count, tt_indices = _read_nonzero_outputs(output)
        ref_indices = torch.nonzero(torch_input, as_tuple=False).int()
        assert count == ref_indices.shape[0], f"Count mismatch: got {count}, expected {ref_indices.shape[0]}"
        assert_equal(tt_indices, ref_indices)

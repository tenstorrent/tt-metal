# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import ttnn
import torch
from loguru import logger

from tests.ttnn.utils_for_testing import assert_with_pcc, assert_equal
from tests.ttnn.unit_tests.operations.data_movement.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_exact,
    convertible_input,
    full_range_input,
)


def golden_indexed_fill(input_a, input_b, batch_id, dim):
    # Reference for ttnn.indexed_fill: replace slice `batch_id[k]` of input_a along `dim`
    # with slice k of input_b. Applied sequentially so that on duplicate indices the
    # last-listed value wins, matching the kernel's full-scan (no early break) semantics.
    # An index outside [0, input_a.shape[dim]) names no slice and is skipped, as in the kernel.
    if input_a.dtype in (torch.uint32, torch.uint16):  # index_copy_ has no unsigned kernels for these
        return golden_indexed_fill(input_a.to(torch.int64), input_b.to(torch.int64), batch_id, dim).to(input_a.dtype)
    out = input_a.clone()
    for k, v in enumerate(batch_id.flatten().tolist()):
        if 0 <= v < input_a.shape[dim]:
            out.index_copy_(dim, torch.tensor([v]), input_b.index_select(dim, torch.tensor([k])))
    return out


@pytest.mark.parametrize(
    "input_a_shape, input_b_shape",
    [
        ((32, 1, 20, 24), (6, 1, 20, 24)),
        ((29, 1, 32, 56), (14, 1, 32, 56)),
        ((22, 1, 55, 29), (17, 1, 55, 29)),
        ((25, 1, 67, 83), (14, 1, 67, 83)),
        ((17, 1, 10, 12), (18, 1, 10, 12)),
    ],
)
def test_indexed_fill_tile_layout(device, input_a_shape, input_b_shape):
    # The runtime pads the last two dimensions to the next tile boundary (32) automatically,
    # so the logical shape is preserved while the padded shape satisfies tile alignment.
    B = input_a_shape[0]  # number of batches in input_a
    b = input_b_shape[0]  # number of replacement slabs; batch_id must have exactly b indices

    # batch_id: b indices, each in [0, B) — tells the op which input_a batch to replace.
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    # Both data inputs are in TILE layout.
    torch_a = torch.rand(input_a_shape, dtype=torch.bfloat16)
    torch_b = torch.rand(input_b_shape, dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Perform indexed fill - output preserves TILE layout.
    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b)
    logger.info("Indexed Fill (TILE) Output Tensor Shape:", output_tensor.shape)
    logger.info("Indexed Fill (TILE) Output Tensor Layout:", output_tensor.layout)

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


def test_indexed_fill_row_major_mixed_buffer_types(device):
    # Regression: a DRAM input_b made the writer write 32 B into 16 B L1 output pages, overwriting the
    # next page. Needs several pages per L1 bank (288 here) for the overrun to hit real data.
    B, b, H, D = 8, 3, 36, 8
    l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)

    batch_id = torch.randperm(B)[:b].reshape(1, 1, 1, b)
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(device, l1)
    torch_a = torch.rand((B, 1, H, D), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, D), dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=l1
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram
    )

    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=l1)

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_equal(golden, ttnn.to_torch(output_tensor))
    # The last page in each bank can overrun into the next L1 allocation, so check input_a too.
    assert_equal(torch_a, ttnn.to_torch(input_tensor_a))


@pytest.mark.parametrize(
    "B, b, D",
    [
        (8, 3, 64),
        (4, 2, 32),
        (6, 4, 128),
        (2, 1, 64),
    ],
    ids=["B8-b3-D64", "B4-b2-D32", "B6-b4-D128", "B2-b1-D64"],
)
def test_indexed_fill_sharded(device, B, b, D):
    # HEIGHT_SHARDED L1 example using the native CB-aliased fast path: input_a and the
    # output share the same shard geometry (one batch slab per core) so the kernel writes
    # the result directly into the output's per-core L1 shard with zero copy.
    input_a_shape = (B, 1, 1, D)
    input_b_shape = (b, 1, 1, D)

    # Batch-id tensor (must remain ROW_MAJOR, interleaved L1).
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    # HEIGHT_SHARDED L1 memory config: B cores in a 1xB grid, one (1, D) shard per core.
    sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=(B, 1, 1, D),
        core_grid=ttnn.CoreGrid(y=1, x=B),
        strategy=ttnn.ShardStrategy.HEIGHT,
    )
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    # Build input_a sharded; input_b stays interleaved (its buffer type is unrestricted).
    torch_a = torch.rand(input_a_shape, dtype=torch.bfloat16)
    torch_b = torch.rand(input_b_shape, dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=sharded_mem_config
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=interleaved_l1
    )

    # Request a sharded output with the same geometry to enable the native fast path.
    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=sharded_mem_config)
    logger.info("Indexed Fill (sharded) Output Tensor Shape:", output_tensor.shape)
    logger.info("Indexed Fill (sharded) Output Memory Layout:", output_tensor.memory_config().memory_layout)

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "B, H, W, b, core_grid_y, core_grid_x",
    [
        (4, 64, 64, 2, 2, 2),
        (8, 64, 128, 3, 2, 4),
        (4, 128, 64, 1, 2, 2),
        (4, 64, 128, 2, 2, 2),
    ],
    ids=["B4-H64-W64-b2-2x2", "B8-H64-W128-b3-2x4", "B4-H128-W64-b1-2x2", "B4-H64-W128-b2-2x2"],
)
def test_indexed_fill_block_sharded_tile(device, B, H, W, b, core_grid_y, core_grid_x):
    # BLOCK_SHARDED + TILE layout exercises the SHARD_LOCAL_INTERLEAVED_B path with
    # 2D shard geometry: each core owns a (shard_H × shard_W) tile block of input_a
    # and reads its replacement rows from interleaved input_b.
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    block_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=(B, 1, H, W),
        core_grid=ttnn.CoreGrid(y=core_grid_y, x=core_grid_x),
        strategy=ttnn.ShardStrategy.BLOCK,
    )
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=block_sharded_mem_config
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=interleaved_l1
    )

    output_tensor = ttnn.indexed_fill(
        batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=block_sharded_mem_config
    )
    assert tuple(output_tensor.shape) == (B, 1, H, W)
    assert output_tensor.layout == ttnn.TILE_LAYOUT
    logger.info(
        f"Indexed Fill (BLOCK_SHARDED+TILE) Output Shape: {output_tensor.shape}, "
        f"Memory Layout: {output_tensor.memory_config().memory_layout}"
    )

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "B, H, W, b, core_grid_y, core_grid_x",
    [
        (4, 64, 128, 2, 2, 2),
        (8, 64, 256, 3, 2, 4),
        (4, 128, 128, 1, 2, 2),
        (4, 64, 256, 2, 2, 2),
    ],
    ids=["B4-H64-W128-b2-2x2", "B8-H64-W256-b3-2x4", "B4-H128-W128-b1-2x2", "B4-H64-W256-b2-2x2"],
)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "row_major"])
def test_indexed_fill_width_sharded_multi_row_grid(device, B, H, W, b, core_grid_y, core_grid_x, layout):
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    width_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=(B, 1, H, W),
        core_grid=ttnn.CoreGrid(y=core_grid_y, x=core_grid_x),
        strategy=ttnn.ShardStrategy.WIDTH,
    )
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=width_sharded_mem_config
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=interleaved_l1
    )

    output_tensor = ttnn.indexed_fill(
        batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=width_sharded_mem_config
    )
    assert tuple(output_tensor.shape) == (B, 1, H, W)
    assert output_tensor.layout == layout
    # is_shard_local_indexed_fill requires exactly this match, so asserting it keeps the test
    # pinned to the shard-local kernel rather than silently drifting onto the generic path.
    # For ROW_MAJOR this is also the only accepted configuration, so it guards the validation
    # carve-out from being narrowed away.
    assert output_tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    assert output_tensor.memory_config().shard_spec.grid == input_tensor_a.memory_config().shard_spec.grid
    assert output_tensor.memory_config().shard_spec.shape == input_tensor_a.memory_config().shard_spec.shape
    logger.info(
        f"Indexed Fill (WIDTH_SHARDED+{layout}, {core_grid_y}x{core_grid_x} grid) Output Shape: "
        f"{output_tensor.shape}, Memory Layout: {output_tensor.memory_config().memory_layout}"
    )

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    # indexed_fill copies elements verbatim, so exact comparison is available here.
    assert_equal(golden, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "B, H, W, b, core_grid_y, core_grid_x",
    [
        (4, 64, 128, 2, 1, 4),
        (8, 64, 256, 4, 2, 4),
    ],
    ids=["B4-H64-W128-b2-1x4", "B8-H64-W256-b4-2x4"],
)
def test_indexed_fill_row_major_width_sharded_input_b(device, B, H, W, b, core_grid_y, core_grid_x):
    # ROW_MAJOR WIDTH_SHARDED input_b is only legal on the shard-local path (the generic path pages
    # it at the wrong stride), so this pins the allow-side of that restriction.
    core_grid = ttnn.CoreGrid(y=core_grid_y, x=core_grid_x)
    width_sharded_a = ttnn.create_sharded_memory_config(
        shape=(B, 1, H, W), core_grid=core_grid, strategy=ttnn.ShardStrategy.WIDTH
    )
    width_sharded_b = ttnn.create_sharded_memory_config(
        shape=(b, 1, H, W), core_grid=core_grid, strategy=ttnn.ShardStrategy.WIDTH
    )

    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=width_sharded_a
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=width_sharded_b
    )

    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=width_sharded_a)
    assert tuple(output_tensor.shape) == (B, 1, H, W)
    assert output_tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_equal(golden, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize(
    "B, H, W, b, core_grid_y, core_grid_x",
    [
        (4, 64, 128, 2, 2, 2),
        (8, 64, 256, 3, 2, 4),
    ],
    ids=["B4-H64-W128-b2-2x2", "B8-H64-W256-b3-2x4"],
)
def test_indexed_fill_width_sharded_col_major_orientation(device, B, H, W, b, core_grid_y, core_grid_x):
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(core_grid_x - 1, core_grid_y - 1))])
    shard_width = W // (core_grid_x * core_grid_y)
    width_sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        # WIDTH_SHARDED shard height spans the whole flattened non-width volume (B * H), not just H.
        ttnn.ShardSpec(grid, (B * H, shard_width), ttnn.ShardOrientation.COL_MAJOR),
    )
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=width_sharded_mem_config
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=interleaved_l1
    )

    output_tensor = ttnn.indexed_fill(
        batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=width_sharded_mem_config
    )
    assert tuple(output_tensor.shape) == (B, 1, H, W)

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "B, H, W, b, core_grid_y, core_grid_x",
    [
        (4, 64, 128, 2, 2, 2),
        (8, 64, 256, 3, 2, 4),
    ],
    ids=["B4-H64-W128-b2-2x2", "B8-H64-W256-b3-2x4"],
)
def test_indexed_fill_block_sharded_col_major_orientation(device, B, H, W, b, core_grid_y, core_grid_x):
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    block_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=(B, 1, H, W),
        core_grid=ttnn.CoreGrid(y=core_grid_y, x=core_grid_x),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
    )
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=block_sharded_mem_config
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=interleaved_l1
    )

    output_tensor = ttnn.indexed_fill(
        batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=block_sharded_mem_config
    )
    assert tuple(output_tensor.shape) == (B, 1, H, W)

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "B, H, W, b, core_grid_y, core_grid_x",
    [
        (4, 64, 128, 2, 2, 2),
        (8, 64, 256, 3, 2, 4),
    ],
    ids=["B4-H64-W128-b2-2x2", "B8-H64-W256-b3-2x4"],
)
def test_indexed_fill_width_sharded_input_b_col_major_orientation(device, B, H, W, b, core_grid_y, core_grid_x):
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    core_grid = ttnn.CoreGrid(y=core_grid_y, x=core_grid_x)
    width_sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=(B, 1, H, W), core_grid=core_grid, strategy=ttnn.ShardStrategy.WIDTH
    )
    width_sharded_input_b_mem_config = ttnn.create_sharded_memory_config(
        shape=(b, 1, H, W),
        core_grid=core_grid,
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
    )

    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=width_sharded_mem_config
    )
    input_tensor_b = ttnn.from_torch(
        torch_b,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=width_sharded_input_b_mem_config,
    )

    output_tensor = ttnn.indexed_fill(
        batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=width_sharded_mem_config
    )
    assert tuple(output_tensor.shape) == (B, 1, H, W)

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "B, core_grid_y, core_grid_x",
    [
        (4, 2, 2),
        (8, 2, 4),
    ],
    ids=["B4-2x2", "B8-2x4"],
)
def test_indexed_fill_height_sharded_col_major_native_fallback(device, B, core_grid_y, core_grid_x):
    D = 32
    b = 2
    input_a_shape = (B, 1, 1, D)
    input_b_shape = (b, 1, 1, D)

    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(core_grid_x - 1, core_grid_y - 1))])
    height_sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (1, D), ttnn.ShardOrientation.COL_MAJOR),
    )
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    torch_a = torch.rand(input_a_shape, dtype=torch.bfloat16)
    torch_b = torch.rand(input_b_shape, dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=height_sharded_mem_config,
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=interleaved_l1
    )

    output_tensor = ttnn.indexed_fill(
        batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=height_sharded_mem_config
    )
    assert tuple(output_tensor.shape) == (B, 1, 1, D)

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "strategy, core_grid",
    [
        (ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=1, x=4)),
        (ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=1, x=4)),
        (ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=2, x=2)),
        (ttnn.ShardStrategy.BLOCK, ttnn.CoreGrid(y=2, x=2)),
    ],
    ids=["HEIGHT-1x4", "WIDTH-1x4", "WIDTH-2x2", "BLOCK-2x2"],
)
def test_indexed_fill_sharded_in_interleaved_out(device, strategy, core_grid):
    B, H, W, b = 4, 64, 128, 2
    sharded_cfg = ttnn.create_sharded_memory_config(shape=(B, 1, H, W), core_grid=core_grid, strategy=strategy)
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(device, interleaved_l1)

    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=sharded_cfg
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=interleaved_l1
    )

    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=interleaved_l1)
    assert not output_tensor.memory_config().is_sharded()

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "B, n_y",
    [
        (6, 2),  # 6 % 2 == 0: shard-local path
        (5, 2),  # 5 % 2 != 0: must fall back to the generic path, not hard-reject
    ],
    ids=["divisible-B6-ny2", "non_divisible-B5-ny2"],
)
def test_indexed_fill_block_sharded_batch_divisibility(device, B, n_y):
    H, W, b = 64, 128, 2
    core_grid = ttnn.CoreGrid(y=n_y, x=2)
    sharded_cfg = ttnn.create_sharded_memory_config(
        shape=(B, 1, H, W), core_grid=core_grid, strategy=ttnn.ShardStrategy.BLOCK
    )
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(device, interleaved_l1)

    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=sharded_cfg
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT, memory_config=interleaved_l1
    )

    # B % n_y != 0 makes the shard-local kernel ineligible, so it must fall back to the generic
    # path and still produce correct results rather than being hard-rejected.
    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=interleaved_l1)
    assert not output_tensor.memory_config().is_sharded()

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "B, b, D",
    [
        (8, 3, 64),
        (4, 2, 32),
    ],
    ids=["B8-b3-D64", "B4-b2-D32"],
)
def test_indexed_fill_dram_sharded(device, B, b, D):
    input_a_shape = (B, 1, 1, D)
    input_b_shape = (b, 1, 1, D)

    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    dram_grid_size = device.dram_grid_size()
    num_dram_cores = min(B, dram_grid_size.x * dram_grid_size.y)
    dram_shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_dram_cores - 1, 0))])
    shard_height = (B + num_dram_cores - 1) // num_dram_cores
    dram_sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_shard_grid, (shard_height, D), ttnn.ShardOrientation.ROW_MAJOR),
    )
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    torch_a = torch.rand(input_a_shape, dtype=torch.bfloat16)
    torch_b = torch.rand(input_b_shape, dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=dram_sharded_mem_config,
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=interleaved_l1
    )

    output_tensor = ttnn.indexed_fill(
        batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=dram_sharded_mem_config
    )
    logger.info(
        f"Indexed Fill (DRAM HEIGHT_SHARDED) Output Shape: {output_tensor.shape}, "
        f"Memory Layout: {output_tensor.memory_config().memory_layout}, "
        f"Buffer Type: {output_tensor.memory_config().buffer_type}"
    )

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "B, H, W, b",
    [
        (4, 32, 32, 2),
        (8, 32, 64, 3),
    ],
    ids=["B4-H32-W32-b2", "B8-H32-W64-b3"],
)
def test_indexed_fill_nd_sharded(device, B, H, W, b):
    input_a_shape = (B, 1, H, W)
    input_b_shape = (b, 1, H, W)

    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    grid_size = device.compute_with_storage_grid_size()
    core_range = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1))
    grid = ttnn.CoreRangeSet([core_range])
    nd_shard_spec = ttnn.NdShardSpec(ttnn.Shape([1, 1, H, W]), grid)
    nd_sharded_mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, nd_shard_spec)
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    torch_a = torch.rand(input_a_shape, dtype=torch.bfloat16)
    torch_b = torch.rand(input_b_shape, dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=nd_sharded_mem_config
    )
    input_tensor_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=interleaved_l1
    )

    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, memory_config=interleaved_l1)
    logger.info(
        f"Indexed Fill (ND_SHARDED in, interleaved out) Output Shape: {output_tensor.shape}, "
        f"Memory Layout: {output_tensor.memory_config().memory_layout}"
    )

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


@pytest.mark.parametrize(
    "shape_a, b, dim",
    [
        # Replace whole batches along dim=0 (the default).
        ((8, 1, 32, 32), 3, 0),
        # Replace 2 channel slices (dim=1).
        ((4, 6, 32, 32), 2, 1),
        # Replace 4 height slices (dim=2).
        ((4, 3, 8, 32), 4, 2),
        # Replace 8 columns (dim=3).
        ((2, 3, 4, 64), 8, 3),
        # Negative dim: -1 == rank-1 == 3.
        ((4, 3, 8, 32), 5, -1),
        # Negative dim: -2 == rank-2 == 2.
        ((4, 3, 8, 32), 3, -2),
    ],
    ids=["dim=0", "dim=1", "dim=2", "dim=3", "dim=-1", "dim=-2"],
)
@pytest.mark.parametrize(
    "layout",
    [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
    ids=["row_major", "tile"],
)
def test_indexed_fill_dim(device, shape_a, b, dim, layout):
    # input_b has the same shape as input_a except along `dim`, where its size
    # equals the number of indices (b).
    shape_b = list(shape_a)
    shape_b[dim] = b

    # batch_id selects which slices along `dim` of input_a get overwritten.
    batch_id = torch.randint(0, shape_a[dim], (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    torch_a = torch.rand(shape_a, dtype=torch.bfloat16)
    torch_b = torch.rand(tuple(shape_b), dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, layout=layout, device=device)
    input_tensor_b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, layout=layout, device=device)

    # Indexed fill along the requested dim.
    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, dim=dim)

    # Output preserves input_a's shape and layout.
    assert tuple(output_tensor.shape) == shape_a
    assert output_tensor.layout == layout

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=dim)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)

    logger.info(
        f"Indexed Fill (dim={dim}, layout={layout}) Output Shape: {output_tensor.shape}, "
        f"Layout: {output_tensor.layout}"
    )


@pytest.mark.parametrize(
    "variant",
    ["interleaved_tile", "height_sharded"],
)
def test_indexed_fill_program_cache(device, variant):
    # Run the op twice with freshly allocated tensors (kept alive in `held` so the allocator
    # gives different addresses the second time) and check both runs are correct and that the
    # second run reuses the cached program instead of building a new one.
    B, b, D, dim = 8, 3, 32, 0
    shape_a = (B, 1, 1, D)
    shape_b = (b, 1, 1, D)
    sharded = variant == "height_sharded"
    interleaved_l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    sharded_mem_config = (
        ttnn.create_sharded_memory_config(
            shape=shape_a, core_grid=ttnn.CoreGrid(y=1, x=B), strategy=ttnn.ShardStrategy.HEIGHT
        )
        if sharded
        else None
    )
    layout = ttnn.ROW_MAJOR_LAYOUT if sharded else ttnn.TILE_LAYOUT

    held = []  # keep prior-iteration tensors alive so the cache-hit run gets new addresses
    entries = None
    for i in range(2):
        batch_id = torch.randint(0, B, (1, 1, 1, b))
        batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(device, interleaved_l1)
        torch_a = torch.rand(shape_a, dtype=torch.bfloat16)
        torch_b = torch.rand(shape_b, dtype=torch.bfloat16)
        if sharded:
            input_a = ttnn.from_torch(
                torch_a, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=sharded_mem_config
            )
            input_b = ttnn.from_torch(
                torch_b, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=interleaved_l1
            )
            output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_a, input_b, memory_config=sharded_mem_config)
        else:
            input_a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, device=device, layout=layout)
            input_b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, device=device, layout=layout)
            output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_a, input_b)

        golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=dim)
        assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)
        held.extend([batch_id_ttnn, input_a, input_b, output_tensor])

        if i == 0:
            entries = device.num_program_cache_entries()
            assert entries == 1, f"indexed_fill should cache exactly one program, got {entries}"
        else:
            assert (
                device.num_program_cache_entries() == entries
            ), "cache-hit run created a new program entry instead of reusing the cached one"


@pytest.mark.parametrize(
    "dim",
    [0, 3],
    ids=["dim=0-native", "dim=3-fallback"],
)
def test_indexed_fill_nd_sharded_output_preserves_nd_shard_spec(device, dim):
    B, C, H, W = 8, 1, 64, 64
    b = 3
    shape_a = (B, C, H, W)
    shape_b = list(shape_a)
    shape_b[dim] = b

    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 3))})
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=ttnn.Shape([1, 1, 32, 32]), grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    spec_a = ttnn.TensorSpec(
        shape=shape_a,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        nd_shard_spec=nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )
    assert (
        spec_a.memory_config.nd_shard_spec is not None
    ), f"input_a spec lost its ND shard spec at construction: {spec_a.memory_config}"

    batch_id = torch.randint(0, shape_a[dim], (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    torch_a = torch.rand(shape_a, dtype=torch.bfloat16)
    torch_b = torch.rand(tuple(shape_b), dtype=torch.bfloat16)
    input_tensor_a = ttnn.from_torch(torch_a, spec=spec_a, device=device)
    input_tensor_b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, dim=dim)

    output_mem_config = output_tensor.memory_config()
    input_mem_config = input_tensor_a.memory_config()
    assert output_mem_config.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED, (
        f"dim={dim}: output memory layout is {output_mem_config.memory_layout}, "
        f"expected ND_SHARDED; full output config: {output_mem_config}"
    )
    assert output_mem_config.nd_shard_spec == input_mem_config.nd_shard_spec, (
        f"dim={dim}: output ND shard spec was rebuilt.\n"
        f"  expected (input_a): {input_mem_config.nd_shard_spec}\n"
        f"  actual   (output) : {output_mem_config.nd_shard_spec}\n"
        f"  full output config: {output_mem_config}"
    )
    logger.info(f"Indexed Fill (ND_SHARDED, dim={dim}) Output Memory Config: {output_mem_config}")

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=dim)
    assert_with_pcc(golden, ttnn.to_torch(output_tensor), 0.9999)


def test_indexed_fill_dim_out_of_bounds(device, expect_error):
    # Verify that a dim outside [-rank, rank) raises a fatal error.
    input_tensor_a = ttnn.rand((4, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    input_tensor_b = ttnn.rand((2, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    batch_id = torch.randint(0, 4, (1, 1, 1, 2))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    with expect_error(RuntimeError, "is out of bounds for rank"):
        ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, dim=4)  # rank=4, so dim=4 is out of bounds

    with expect_error(RuntimeError, "is out of bounds for rank"):
        ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b, dim=-5)  # -5 < -rank=-4


# Specless sharded output must shrink CoreRangeSet to populated shard count.


@pytest.mark.parametrize(
    "shape, out_layout, expected_cores",
    [
        # HEIGHT_SHARDED: (B=2, ..., H=32, W=64) tiled → tensor_h=64, shard_h=32 → 2 populated cores.
        pytest.param((2, 1, 32, 64), ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 2, id="H_shrinks"),
        # WIDTH_SHARDED: W=64 tiled → shard_w=32 → 2 populated cores.
        pytest.param((2, 1, 32, 64), ttnn.TensorMemoryLayout.WIDTH_SHARDED, 2, id="W_shrinks"),
        # BLOCK_SHARDED: tensor_h=64, tensor_w=64 on 8x8 grid → 2x2 rectangle = 4 populated cores.
        pytest.param((2, 1, 32, 64), ttnn.TensorMemoryLayout.BLOCK_SHARDED, 4, id="B_shrinks"),
    ],
)
def test_indexed_fill_specless_sharded_output_grid_shrinks(device, shape, out_layout, expected_cores):
    """No-spec sharded output MC must synthesise a CoreRangeSet sized to populated shards, not full compute grid."""
    compute_grid = device.compute_with_storage_grid_size()
    if compute_grid.x * compute_grid.y <= expected_cores:
        pytest.skip(f"Device grid too small to observe shrink (need > {expected_cores} cores)")
    if out_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED and (compute_grid.x < 2 or compute_grid.y < 2):
        pytest.skip("BLOCK case needs at least a 2x2 compute grid")

    B = shape[0]
    b = 1
    batch_id = torch.randint(0, B, (1, 1, 1, b))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )

    torch_a = torch.rand(shape, dtype=torch.bfloat16)
    torch_b = torch.rand((b, *shape[1:]), dtype=torch.bfloat16)
    input_a = ttnn.from_torch(
        torch_a,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    input_b = ttnn.from_torch(
        torch_b,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )

    out_mc = ttnn.MemoryConfig(out_layout, ttnn.BufferType.L1)
    output = ttnn.indexed_fill(batch_id_ttnn, input_a, input_b, memory_config=out_mc)
    grid = output.memory_config().shard_spec.grid
    assert grid.num_cores() == expected_cores, f"Expected {expected_cores} populated cores, got {grid.num_cores()}"
    if out_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        # BLOCK: rectangular (0,0)-(nx-1, ny-1); shape=(2,1,32,64) on tile-aligned 8x8 → 2×2.
        expected_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))])
    else:
        expected_crs = ttnn.num_cores_to_corerangeset(expected_cores, compute_grid, True)
    assert grid == expected_crs, f"Expected CoreRangeSet {expected_crs}, got {grid}"

    golden = golden_indexed_fill(torch_a, torch_b, batch_id, dim=0)
    assert_with_pcc(golden, ttnn.to_torch(output), 0.9999)


def test_indexed_fill_rm_dram_width_sharded_subaligned_rows(device):
    # indexed_fill along W ends with a permute into input_a's memory config, whose DRAM shard rows are 16-byte
    # multiples but not multiples of the DRAM alignment. The permute stages that output through interleaved memory.
    e = 8 if device.arch() == ttnn.device.Arch.WORMHOLE_B0 else 16
    x = ((torch.arange(64 * 33) % 97 - 48) / 8).reshape(1, 1, 64, 33).to(torch.bfloat16)
    b_host = -(torch.arange(64) + 1).reshape(1, 1, 64, 1).to(torch.bfloat16)
    num_shards = -(-33 // e)
    a_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_shards - 1, 0))}),
            [64, e],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    a = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=a_config)
    b = ttnn.from_torch(b_host, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    index = ttnn.from_torch(
        torch.tensor([3], dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    output = ttnn.indexed_fill(index, a, b, dim=3)

    want = x.clone()
    want[..., 3:4] = b_host
    assert_equal(want, ttnn.to_torch(output))


def _batch_id(device, ids, dtype=ttnn.uint32, memory_config=ttnn.L1_MEMORY_CONFIG):
    torch_dtype = torch.int32 if dtype == ttnn.int32 else torch.int64
    return ttnn.from_torch(
        torch.tensor(ids, dtype=torch_dtype).reshape(1, 1, 1, -1),
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=memory_config,
    )


@pytest.mark.parametrize("dim", [0, 1, 2, 3, -1])
@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.indexed_fill))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.indexed_fill))
def test_indexed_fill_docstring_supported_inputs(dtype, layout, buffer_type, dim, device):
    """Fills every dtype, layout and interleaved buffer type the ttnn.indexed_fill docstring lists, along each dim.
    Dims 2 and 3 of a TILE input and dim 3 of a ROW_MAJOR input take the permute path. The logical shape is not a
    multiple of 32, so a TILE input is padded. The output is a new buffer with input_a's shape, padded shape, dtype,
    layout and memory config, and holds input_a with the indexed slices of input_b, exactly."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    shape_a = [4, 3, 40, 72]
    shape_b = list(shape_a)
    shape_b[dim] = 2
    last_dim = dim in (3, -1)
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and last_dim:
        # On the last dim the permute regroups values into new blocks, so only values that share one exponent and
        # fit the block's fraction bits survive it, as the docstring states.
        make_input = lambda shape, seed: convertible_input(shape, dtype, dtype, seed=seed)
    else:
        # On the last dim the permute turns BFLOAT16 NaN into infinity, as the docstring states.
        nan = not (dtype == ttnn.bfloat16 and last_dim)
        make_input = lambda shape, seed: full_range_input(shape, dtype, seed=seed, nan=nan)
    input_a = ttnn.from_torch(
        make_input(shape_a, 1), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    input_b = ttnn.from_torch(
        make_input(shape_b, 2), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    ids = [2, 0]

    output = ttnn.indexed_fill(_batch_id(device, ids), input_a, input_b, dim=dim)

    assert list(output.shape) == shape_a
    assert output.padded_shape == input_a.padded_shape
    assert output.dtype == dtype
    assert output.layout == layout
    assert output.memory_config() == memory_config
    assert output.buffer_address() != input_a.buffer_address()
    expected = golden_indexed_fill(ttnn.to_torch(input_a), ttnn.to_torch(input_b), torch.tensor(ids), dim)
    # On the last dim the permute turns BFLOAT16 -0.0 into 0.0, as the docstring states.
    assert_exact(expected, ttnn.to_torch(output), signed_zeros=not (dtype == ttnn.bfloat16 and last_dim))


@pytest.mark.parametrize(
    "ids, ids_dtype",
    [
        ([1, 7], ttnn.uint32),
        ([1, -1], ttnn.int32),
        ([1, 1, 1], ttnn.uint32),
        ([3, 0], ttnn.int32),
    ],
    ids=["out_of_range_skipped", "negative_skipped", "duplicate_last_wins", "int32"],
)
def test_indexed_fill_docstring_indices(ids, ids_dtype, device):
    """An index outside [0, shape[dim]) is skipped, and on a duplicate index the slice listed last wins, as the
    ttnn.indexed_fill docstring states."""
    torch_a = full_range_input((4, 1, 32, 32), ttnn.bfloat16, seed=1)
    torch_b = full_range_input((len(ids), 1, 32, 32), ttnn.bfloat16, seed=2)
    input_a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.indexed_fill(_batch_id(device, ids, ids_dtype), input_a, input_b)

    assert_exact(golden_indexed_fill(torch_a, torch_b, torch.tensor(ids), 0), ttnn.to_torch(output))


def test_indexed_fill_docstring_batch_id_placement(device):
    """batch_id can be 1-D, and can sit in DRAM, as the ttnn.indexed_fill docstring states. The output memory
    config defaults to input_a's, whatever the buffer types of input_b and batch_id."""
    torch_a = full_range_input((4, 1, 32, 32), ttnn.bfloat16, seed=1)
    torch_b = full_range_input((2, 1, 32, 32), ttnn.bfloat16, seed=2)
    input_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    input_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    expected = golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 0]), 0)

    batch_id_1d = ttnn.from_torch(
        torch.tensor([3, 0], dtype=torch.int32), dtype=ttnn.uint32, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    output = ttnn.indexed_fill(batch_id_1d, input_a, input_b)
    assert output.memory_config() == ttnn.L1_MEMORY_CONFIG
    assert_exact(expected, ttnn.to_torch(output))

    output = ttnn.indexed_fill(_batch_id(device, [3, 0], memory_config=ttnn.DRAM_MEMORY_CONFIG), input_a, input_b)
    assert_exact(expected, ttnn.to_torch(output))


@pytest.mark.parametrize(
    "strategy, core_grid",
    [
        (ttnn.ShardStrategy.HEIGHT, (1, 4)),
        (ttnn.ShardStrategy.WIDTH, (1, 4)),
        (ttnn.ShardStrategy.BLOCK, (1, 4)),
    ],
    ids=["HEIGHT", "WIDTH", "BLOCK"],
)
def test_indexed_fill_docstring_dram_sharded(strategy, core_grid, device):
    """A DRAM-sharded TILE input_a and output, which the Memory Support section of the ttnn.indexed_fill docstring
    lists. A DRAM shard grid is one row of DRAM cores."""
    B, H, W = 4, 64, 128
    grid_y, grid_x = core_grid
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    shard_shape, memory_layout = {
        ttnn.ShardStrategy.HEIGHT: ((B * H // 4, W), ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ttnn.ShardStrategy.WIDTH: ((B * H, W // 4), ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        ttnn.ShardStrategy.BLOCK: ((B * H, W // 4), ttnn.TensorMemoryLayout.BLOCK_SHARDED),
    }[strategy]
    memory_config = ttnn.MemoryConfig(
        memory_layout, ttnn.BufferType.DRAM, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )
    torch_a = full_range_input((B, 1, H, W), ttnn.bfloat16, seed=1)
    torch_b = full_range_input((2, 1, H, W), ttnn.bfloat16, seed=2)
    input_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )
    input_b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b)

    assert output.memory_config() == memory_config
    assert_exact(golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), 0), ttnn.to_torch(output))


def test_indexed_fill_docstring_nd_sharded_dram(device):
    """An ND-sharded DRAM input_a and output, which the Memory Support section of the ttnn.indexed_fill docstring
    lists."""
    B, H, W = 4, 64, 64
    dram_grid = device.dram_grid_size()
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid.x - 1, 0))})
    memory_config = ttnn.MemoryConfig(ttnn.BufferType.DRAM, ttnn.NdShardSpec(ttnn.Shape([1, 1, 32, 32]), grid))
    torch_a = full_range_input((B, 1, H, W), ttnn.bfloat16, seed=1)
    torch_b = full_range_input((2, 1, H, W), ttnn.bfloat16, seed=2)
    input_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )
    input_b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b)

    assert output.memory_config().memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    assert output.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert_exact(golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), 0), ttnn.to_torch(output))


def _rank_input(device, shape, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(torch.ones(shape), dtype=ttnn.bfloat16, layout=layout, device=device)


@pytest.mark.parametrize(
    "shape_a, shape_b, layout_b, dim, message",
    [
        ((4, 32, 32), (2, 32, 32), ttnn.TILE_LAYOUT, 0, "only rank-4 tensors are supported"),
        ((4, 32, 32), (4, 32, 2), ttnn.TILE_LAYOUT, 2, "only rank-4 tensors are supported"),
        ((4, 1, 1, 32, 32), (2, 1, 1, 32, 32), ttnn.TILE_LAYOUT, 0, "only rank-4 tensors are supported"),
        ((4, 1, 32, 32), (2, 32, 32), ttnn.TILE_LAYOUT, 0, "must have the same rank"),
        ((4, 1, 32, 32), (2, 1, 32, 64), ttnn.TILE_LAYOUT, 0, "same size along every dimension except dim"),
        ((4, 1, 32, 32), (3, 1, 32, 32), ttnn.TILE_LAYOUT, 0, "must equal the number of indices"),
        ((4, 1, 32, 32), (2, 1, 32, 32), ttnn.ROW_MAJOR_LAYOUT, 0, "Inputs must be same layout"),
    ],
    ids=[
        "rank3",
        "rank3_permute_path",
        "rank5",
        "rank_mismatch",
        "shape_mismatch",
        "count_mismatch",
        "layout_mismatch",
    ],
)
def test_indexed_fill_docstring_rejects_inputs(shape_a, shape_b, layout_b, dim, message, device, expect_error):
    """Inputs the Args of the ttnn.indexed_fill docstring exclude: a rank other than 4, input_b with another rank,
    shape or layout than input_a, and a size along dim other than the number of indices."""
    input_a = _rank_input(device, shape_a)
    input_b = _rank_input(device, shape_b, layout_b)
    with expect_error(RuntimeError, message):
        ttnn.indexed_fill(_batch_id(device, [0, 1]), input_a, input_b, dim=dim)


@pytest.mark.parametrize(
    "ids_dtype, ids_layout, message",
    [
        (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "batch_id must be UINT32 or INT32"),
        (ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, "batch_id must be UINT32 or INT32"),
        # A TILE batch_id pads its last dim to 32, so its index count no longer matches input_b.
        (ttnn.uint32, ttnn.TILE_LAYOUT, "must equal the number of indices"),
    ],
    ids=["bfloat16", "uint16", "tile"],
)
def test_indexed_fill_docstring_rejects_batch_id(ids_dtype, ids_layout, message, device, expect_error):
    """A batch_id that is not a ROW_MAJOR UINT32 or INT32 tensor, as the ttnn.indexed_fill docstring requires."""
    batch_id = ttnn.from_torch(
        torch.tensor([[[[0, 1]]]], dtype=torch.int32), dtype=ids_dtype, layout=ids_layout, device=device
    )
    input_a = _rank_input(device, (4, 1, 32, 32))
    input_b = _rank_input(device, (2, 1, 32, 32))
    with expect_error(RuntimeError, message):
        ttnn.indexed_fill(batch_id, input_a, input_b)


@pytest.mark.parametrize(
    "dim, output_sharded, message",
    [
        (1, True, "only supported for dim=0"),
        (2, True, "only supported for dim=0"),
        (0, False, "only supported via the shard-local path"),
    ],
    ids=["dim1", "dim2", "interleaved_output"],
)
def test_indexed_fill_docstring_rejects_row_major_width_sharded(dim, output_sharded, message, device, expect_error):
    """A ROW_MAJOR WIDTH_SHARDED input_a is supported only for dim 0 with an output sharded the same way, as the
    Memory Support section of the ttnn.indexed_fill docstring states."""
    B, H, W = 4, 64, 128
    sharded = ttnn.create_sharded_memory_config(
        shape=(B, 1, H, W), core_grid=ttnn.CoreGrid(y=1, x=4), strategy=ttnn.ShardStrategy.WIDTH
    )
    shape_b = [B, 1, H, W]
    shape_b[dim] = 2
    input_a = ttnn.from_torch(
        torch.ones(B, 1, H, W), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded
    )
    input_b = _rank_input(device, shape_b, ttnn.ROW_MAJOR_LAYOUT)
    with expect_error(RuntimeError, message):
        ttnn.indexed_fill(
            _batch_id(device, [0, 1]),
            input_a,
            input_b,
            dim=dim,
            memory_config=sharded if output_sharded else ttnn.L1_MEMORY_CONFIG,
        )

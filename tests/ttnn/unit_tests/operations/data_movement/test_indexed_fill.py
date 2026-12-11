# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import ttnn
import torch
from loguru import logger

from tt_py_test_utils_common.utility_functions import is_quasar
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


@pytest.mark.parametrize("host_arg", ["batch_id", "input_a", "input_b"])
def test_indexed_fill_host_input_raises(device, expect_error, host_arg):
    # A host tensor must raise an error rather than segfault on a null device().
    def make(tensor, dtype, layout, name):
        return ttnn.from_torch(tensor, dtype=dtype, layout=layout, device=device if host_arg != name else None)

    batch_id = make(torch.tensor([[[[0, 1]]]]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "batch_id")
    input_a = make(torch.ones(4, 1, 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, "input_a")
    input_b = make(torch.ones(2, 1, 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, "input_b")

    with expect_error(RuntimeError, "must all be on device"):
        ttnn.indexed_fill(batch_id, input_a, input_b)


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


@pytest.mark.parametrize("dim", [0, 2, -1])
@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.indexed_fill))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.indexed_fill))
def test_indexed_fill_docstring_supported_inputs(dtype, layout, buffer_type, dim, device):
    """Fills every dtype, layout and interleaved buffer type the ttnn.indexed_fill docstring lists, along dims 0, 2
    and -1. Dim 2 takes the permute path for a TILE input and the native path for a ROW_MAJOR one, and dim -1, the
    last dim, takes the permute path for both. The logical shape is not a multiple of 32, so a TILE input is padded.
    The output is a new buffer with input_a's shape, padded shape, dtype, layout and memory config, and holds input_a
    with the indexed slices of input_b, exactly."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    shape_a = [4, 3, 40, 72]
    shape_b = list(shape_a)
    shape_b[dim] = 2
    last_dim = dim in (3, -1)
    # On Quasar the last-dim permute loses BFLOAT16 NaN and -0.0, as the docstring states (#67719).
    quasar_bfloat16_last_dim = dtype == ttnn.bfloat16 and last_dim and is_quasar()
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and last_dim:
        # On the last dim the permute regroups values into new blocks, so only values that share one exponent and
        # fit the block's fraction bits survive it, as the docstring states.
        make_input = lambda shape, seed: convertible_input(shape, dtype, dtype, seed=seed)
    else:
        make_input = lambda shape, seed: full_range_input(shape, dtype, seed=seed, nan=not quasar_bfloat16_last_dim)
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
    assert_exact(expected, ttnn.to_torch(output), signed_zeros=not quasar_bfloat16_last_dim)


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
    registered_golden = ttnn.get_golden_function(ttnn.indexed_fill)
    assert_exact(registered_golden(torch.tensor(ids), torch_a, torch_b, dim=0), ttnn.to_torch(output))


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


def _row_major_height_sharded_padded(shape, num_cores, shard_width):
    """L1 HEIGHT_SHARDED config over ``num_cores`` cores whose shards are ``shard_width`` wide. A ``shard_width`` wider
    than the tensor pads its width."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    rows = shape[0] * shape[1] * shape[2] // num_cores
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (rows, shard_width), ttnn.ShardOrientation.ROW_MAJOR),
    )


def test_indexed_fill_docstring_padded_shape(device, expect_error):
    """ROW_MAJOR shards wider than the tensor pad its width. Without a permute, input_b must then have input_a's
    padded width, not just its logical width. The output's padded shape is the one its memory config gives: it keeps
    the padding when sharded the same way, and drops it when interleaved. The ttnn.indexed_fill docstring states
    both."""
    shape_a, shape_b = (4, 1, 32, 33), (2, 1, 32, 33)
    sharded_a = _row_major_height_sharded_padded(shape_a, 4, 48)
    torch_a = full_range_input(shape_a, ttnn.bfloat16, seed=1)
    torch_b = full_range_input(shape_b, ttnn.bfloat16, seed=2)
    input_a = ttnn.from_torch(torch_a, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded_a)
    padded_b = ttnn.from_torch(
        torch_b,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_row_major_height_sharded_padded(shape_b, 2, 48),
    )
    assert list(input_a.padded_shape) == [4, 1, 32, 48]
    expected = golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), 0)

    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, padded_b)
    assert output.padded_shape == input_a.padded_shape
    assert_exact(expected, ttnn.to_torch(output))

    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, padded_b, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert list(output.padded_shape) == list(shape_a)
    assert_exact(expected, ttnn.to_torch(output))

    unpadded_b = ttnn.from_torch(torch_b, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "must match on every dim except dim"):
        ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, unpadded_b)


@pytest.mark.parametrize("input_b_buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM], ids=["b_L1", "b_DRAM"])
@pytest.mark.parametrize(
    "dtype, width",
    [
        pytest.param(ttnn.bfloat16, 10, id="bf16_20B_rows"),
        pytest.param(ttnn.bfloat16, 12, id="bf16_24B_rows"),
        pytest.param(ttnn.bfloat16, 24, id="bf16_48B_rows"),
        pytest.param(ttnn.bfloat16, 40, id="bf16_80B_rows"),
        pytest.param(ttnn.bfloat16, 44, id="bf16_88B_rows"),
        pytest.param(ttnn.float32, 12, id="fp32_48B_rows"),
        pytest.param(ttnn.bfloat16, 48, id="bf16_96B_rows_native"),
    ],
)
def test_indexed_fill_height_sharded_one_batch_per_core_unaligned_rows(device, dtype, width, input_b_buffer_type):
    """Regression for #67722: an L1 HEIGHT_SHARDED ROW_MAJOR input with one batch per core, the output sharded the
    same way and batch_id in L1 took the native path even when its rows were not a multiple of 32 bytes. Rows of
    48 or 80 bytes overflowed the output shard (TT_FATAL); rows of 20, 24 or 88 bytes gave wrong output with no
    error, since the single bulk copy per batch stopped short of the 16-byte-aligned shard rows. Rows the native
    path can read packed (a multiple of the L1 alignment, and of the DRAM alignment with a DRAM input_b) now run
    on it; the rest take the generic path.

    #69315: with input_b in DRAM, the generic path read input_a's L1 shard rows with input_b's larger DRAM-aligned
    page size, running past the end of L1 for the shard at the top of L1. On hardware the extra bytes only reach row
    padding, so the output stays exact; the overrun shows up only on the simulator or with TT_METAL_WATCHER=1."""
    shape_a, shape_b = (4, 1, 32, width), (2, 1, 32, width)
    sharded = _row_major_height_sharded_padded(shape_a, 4, width)
    torch_a = full_range_input(shape_a, dtype, seed=1)
    torch_b = full_range_input(shape_b, dtype, seed=2)
    input_a = ttnn.from_torch(torch_a, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded)
    input_b = ttnn.from_torch(
        torch_b,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, input_b_buffer_type),
    )

    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=sharded)

    assert output.memory_config() == sharded
    assert_exact(golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), 0), ttnn.to_torch(output))
    assert_exact(torch_a, ttnn.to_torch(input_a))


@pytest.mark.parametrize(
    "dtype, width",
    [
        pytest.param(ttnn.bfloat16, 10, id="bf16_20B_rows"),
        pytest.param(ttnn.bfloat16, 24, id="bf16_48B_rows"),
        pytest.param(ttnn.bfloat16, 40, id="bf16_80B_rows"),
        pytest.param(ttnn.float32, 12, id="fp32_48B_rows"),
    ],
)
def test_indexed_fill_dram_a_height_sharded_b_unaligned_rows(device, dtype, width):
    """Regression for #69315, the reverse of the case above: a DRAM input_a with an L1 HEIGHT_SHARDED input_b whose
    rows are smaller than the DRAM alignment. The generic path read input_b's shard rows with input_a's DRAM-aligned
    page size, running past the end of L1 for the shard at the top of L1. Like the case above, this is only caught
    on the simulator or with TT_METAL_WATCHER=1."""
    shape_a, shape_b = (4, 1, 32, width), (2, 1, 32, width)
    torch_a = full_range_input(shape_a, dtype, seed=1)
    torch_b = full_range_input(shape_b, dtype, seed=2)
    # Allocate input_b first so its shards sit at the top of L1.
    input_b = ttnn.from_torch(
        torch_b,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_row_major_height_sharded_padded(shape_b, 2, width),
    )
    input_a = ttnn.from_torch(
        torch_a, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b)

    assert_exact(golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), 0), ttnn.to_torch(output))
    assert_exact(torch_b, ttnn.to_torch(input_b))


@pytest.mark.parametrize("dim, input_b_shard_shape", [(2, (64, 64)), (3, (128, 32))], ids=["dim2", "dim3"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_indexed_fill_sharded_block_float(dtype, dim, input_b_shard_shape, device):
    """A sharded BFLOAT8_B or BFLOAT4_B input_a or input_b works for dims 2 and 3, and so does a sharded output."""
    shape_a = (4, 1, 64, 64)
    shape_b = list(shape_a)
    shape_b[dim] = 2
    sharded = ttnn.create_sharded_memory_config(
        shape=shape_a, core_grid=ttnn.CoreGrid(y=1, x=4), strategy=ttnn.ShardStrategy.HEIGHT
    )
    sharded_b_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
            input_b_shard_shape,
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    # Values that share one exponent, so regrouping them into new blocks on the permute path keeps them.
    torch_a = convertible_input(shape_a, dtype, dtype, seed=1)
    torch_b = convertible_input(tuple(shape_b), dtype, dtype, seed=2)
    input_a = ttnn.from_torch(torch_a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.from_torch(torch_b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    expected = golden_indexed_fill(ttnn.to_torch(input_a), ttnn.to_torch(input_b), torch.tensor([3, 0]), dim)

    sharded_a = ttnn.from_torch(torch_a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=sharded)
    output = ttnn.indexed_fill(_batch_id(device, [3, 0]), sharded_a, input_b, dim=dim)
    assert_exact(expected, ttnn.to_torch(output))

    sharded_b = ttnn.from_torch(
        torch_b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=sharded_b_config
    )
    output = ttnn.indexed_fill(_batch_id(device, [3, 0]), input_a, sharded_b, dim=dim)
    assert_exact(expected, ttnn.to_torch(output))

    output = ttnn.indexed_fill(_batch_id(device, [3, 0]), input_a, input_b, dim=dim, memory_config=sharded)
    assert output.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert_exact(expected, ttnn.to_torch(output))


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


@pytest.mark.parametrize("dim", [0, -1], ids=["dim0", "last_dim_permute_path"])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "row_major"])
@pytest.mark.parametrize(
    "dtype_a, dtype_b", [(ttnn.bfloat16, ttnn.float32), (ttnn.int32, ttnn.uint32)], ids=["bf16_f32", "int32_uint32"]
)
def test_indexed_fill_docstring_rejects_dtype_mismatch(dtype_a, dtype_b, layout, dim, device, expect_error):
    """input_b must have input_a's dtype, as the Args of the ttnn.indexed_fill docstring require, on the native path
    and on the permute path."""
    shape_b = [4, 1, 32, 32]
    shape_b[dim] = 2
    input_a = ttnn.from_torch(torch.ones(4, 1, 32, 32), dtype=dtype_a, layout=layout, device=device)
    input_b = ttnn.from_torch(torch.ones(shape_b), dtype=dtype_b, layout=layout, device=device)
    with expect_error(RuntimeError, "must have the same dtype"):
        ttnn.indexed_fill(_batch_id(device, [0, 1]), input_a, input_b, dim=dim)


@pytest.mark.parametrize(
    "ids, ids_dtype, ids_layout, message",
    [
        ([[[[0, 1]]]], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "batch_id must be UINT32 or INT32"),
        ([[[[0, 1]]]], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, "batch_id must be UINT32 or INT32"),
        # A TILE batch_id pads its last dim to 32, so its index count no longer matches input_b.
        ([[[[0, 1]]]], ttnn.uint32, ttnn.TILE_LAYOUT, "must equal the number of indices"),
        # Two rows of two indices: only the first row would be read.
        ([[[[0, 1]]], [[[2, 3]]]], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "every other dim of size 1"),
    ],
    ids=["bfloat16", "uint16", "tile", "leading_dim_not_1"],
)
def test_indexed_fill_docstring_rejects_batch_id(ids, ids_dtype, ids_layout, message, device, expect_error):
    """A batch_id that is not a ROW_MAJOR UINT32 or INT32 tensor with its indices along its last dim, as the
    ttnn.indexed_fill docstring requires."""
    batch_id = ttnn.from_torch(torch.tensor(ids, dtype=torch.int32), dtype=ids_dtype, layout=ids_layout, device=device)
    input_a = _rank_input(device, (4, 1, 32, 32))
    input_b = _rank_input(device, (2, 1, 32, 32))
    with expect_error(RuntimeError, message):
        ttnn.indexed_fill(batch_id, input_a, input_b)


def _row_major_sharded(strategy, shape, grid):
    return ttnn.create_sharded_memory_config(
        shape=shape, core_grid=ttnn.CoreGrid(y=grid[0], x=grid[1]), strategy=strategy
    )


@pytest.mark.parametrize("output_sharded", [True, False], ids=["sharded_output", "interleaved_output"])
@pytest.mark.parametrize(
    "strategy, grid",
    [(ttnn.ShardStrategy.WIDTH, (1, 4)), (ttnn.ShardStrategy.BLOCK, (2, 2))],
    ids=["WIDTH", "BLOCK"],
)
def test_indexed_fill_docstring_row_major_sharded_last_dim(strategy, grid, output_sharded, device):
    """A ROW_MAJOR WIDTH_SHARDED or BLOCK_SHARDED input_a is supported along the last dim, with a sharded or
    interleaved output, as the Memory Support section of the ttnn.indexed_fill docstring states."""
    B, H, W = 4, 64, 128
    sharded = _row_major_sharded(strategy, (B, 1, H, W), grid)
    memory_config = sharded if output_sharded else ttnn.L1_MEMORY_CONFIG
    # On Quasar BFLOAT16 NaN and -0.0 do not survive the last-dim permute, as the docstring states (#67719).
    quasar = is_quasar()
    torch_a = full_range_input((B, 1, H, W), ttnn.bfloat16, seed=1, nan=not quasar)
    torch_b = full_range_input((B, 1, H, 2), ttnn.bfloat16, seed=2, nan=not quasar)
    input_a = ttnn.from_torch(torch_a, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded)
    input_b = ttnn.from_torch(torch_b, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output = ttnn.indexed_fill(_batch_id(device, [5, 64]), input_a, input_b, dim=-1, memory_config=memory_config)

    assert output.memory_config() == memory_config
    expected = golden_indexed_fill(torch_a, torch_b, torch.tensor([5, 64]), 3)
    assert_exact(expected, ttnn.to_torch(output), signed_zeros=not quasar)


@pytest.mark.parametrize(
    "strategy, grid, dim, input_b_strategy, output_sharded, message",
    [
        (ttnn.ShardStrategy.WIDTH, (1, 4), 1, None, True, "only supported for dim=0"),
        (ttnn.ShardStrategy.WIDTH, (1, 4), 2, None, True, "only supported for dim=0"),
        (ttnn.ShardStrategy.WIDTH, (1, 4), 0, None, False, "only supported via the shard-local path"),
        (
            ttnn.ShardStrategy.BLOCK,
            (2, 2),
            0,
            ttnn.ShardStrategy.WIDTH,
            True,
            "only supported via the shard-local path",
        ),
    ],
    ids=["dim1", "dim2", "interleaved_output", "block_with_width_sharded_input_b"],
)
def test_indexed_fill_docstring_rejects_row_major_sharded(
    strategy, grid, dim, input_b_strategy, output_sharded, message, device, expect_error
):
    """A ROW_MAJOR WIDTH_SHARDED or BLOCK_SHARDED input_a is not supported for dims 1 and 2, nor for dim 0 with an
    interleaved output. A BLOCK_SHARDED input_a also needs an interleaved input_b. The Memory Support section of the
    ttnn.indexed_fill docstring states these limits."""
    B, H, W = 4, 64, 128
    sharded = _row_major_sharded(strategy, (B, 1, H, W), grid)
    shape_b = [B, 1, H, W]
    shape_b[dim] = 2
    input_a = ttnn.from_torch(
        torch.ones(B, 1, H, W), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded
    )
    input_b_memory_config = (
        _row_major_sharded(input_b_strategy, tuple(shape_b), grid) if input_b_strategy else ttnn.DRAM_MEMORY_CONFIG
    )
    input_b = ttnn.from_torch(
        torch.ones(shape_b),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=input_b_memory_config,
    )
    with expect_error(RuntimeError, message):
        ttnn.indexed_fill(
            _batch_id(device, [0, 1]),
            input_a,
            input_b,
            dim=dim,
            memory_config=sharded if output_sharded else ttnn.L1_MEMORY_CONFIG,
        )


def _packed_rows_config(strategy, shape, shard_width, cores):
    """L1 ROW_MAJOR WIDTH or BLOCK sharded config with an explicit shard width (and so shard row size)."""
    height = shape[0] * shape[1] * shape[2]
    if strategy == ttnn.ShardStrategy.WIDTH:
        shard_shape = (height, shard_width)
        layout = ttnn.TensorMemoryLayout.WIDTH_SHARDED
        core_range = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))})
    else:
        shard_shape = (height // cores, shard_width)
        layout = ttnn.TensorMemoryLayout.BLOCK_SHARDED
        core_range = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, cores - 1))})
    spec = ttnn.ShardSpec(core_range, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, spec)


@pytest.mark.parametrize("input_b_sharded", [False, True], ids=["b_interleaved", "b_width_sharded"])
@pytest.mark.parametrize(
    "shard_width",
    [24, 40],
    ids=["48B_rows", "80B_rows"],
)
def test_indexed_fill_row_major_width_sharded_packed_shard_rows(device, shard_width, input_b_sharded):
    """Shard rows that are a multiple of 16 but not 32 bytes: the shard stores rows packed, so the shard-local
    path must not pad them (#68165)."""
    cores = 2
    B, b, H, W = 4, 2, 32, shard_width * cores
    config_a = _packed_rows_config(ttnn.ShardStrategy.WIDTH, (B, 1, H, W), shard_width, cores)
    config_b = _packed_rows_config(ttnn.ShardStrategy.WIDTH, (b, 1, H, W), shard_width, cores)

    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    batch_id = torch.tensor([3, 1])
    input_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=config_a
    )
    input_b = ttnn.from_torch(
        torch_b,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=config_b if input_b_sharded else ttnn.L1_MEMORY_CONFIG,
    )
    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config_a)
    assert_equal(golden_indexed_fill(torch_a, torch_b, batch_id, dim=0), ttnn.to_torch(output))


@pytest.mark.parametrize("shard_width", [24, 40], ids=["48B_rows", "80B_rows"])
def test_indexed_fill_row_major_block_sharded_packed_shard_rows(device, shard_width):
    cores = 2
    B, b, H = 4, 2, 32
    W = shard_width  # one column of shards, two rows of cores
    config = _packed_rows_config(ttnn.ShardStrategy.BLOCK, (B, 1, H, W), shard_width, cores)
    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=config
    )
    input_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config)
    assert_equal(golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), dim=0), ttnn.to_torch(output))


def test_indexed_fill_row_major_width_sharded_unaligned_shard_rows_rejected(device, expect_error):
    """A 40-byte shard row is not 16-byte aligned, so it is not eligible for the shard-local path."""
    cores, shard_width = 2, 20
    B, b, H, W = 4, 2, 32, shard_width * cores
    config = _packed_rows_config(ttnn.ShardStrategy.WIDTH, (B, 1, H, W), shard_width, cores)
    input_a = ttnn.from_torch(
        torch.ones(B, 1, H, W), dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=config
    )
    input_b = ttnn.from_torch(
        torch.ones(b, 1, H, W),
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "not a multiple of the L1 alignment"):
        ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config)


@pytest.mark.parametrize("shard_width", [24, 40], ids=["48B_rows", "80B_rows"])
def test_indexed_fill_row_major_width_sharded_packed_shard_rows_dram_input_b_rejected(
    device, shard_width, expect_error
):
    """A DRAM input_b cannot be read into packed rows that are not a multiple of the DRAM alignment, so the
    combination is not eligible for the shard-local path (#68165)."""
    cores = 2
    B, b, H, W = 4, 2, 32, shard_width * cores
    config = _packed_rows_config(ttnn.ShardStrategy.WIDTH, (B, 1, H, W), shard_width, cores)
    input_a = ttnn.from_torch(
        torch.ones(B, 1, H, W), dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=config
    )
    input_b = ttnn.from_torch(
        torch.ones(b, 1, H, W),
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "move input_b to L1"):
        ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config)


@pytest.mark.parametrize("shard_width", [16, 48], ids=["32B_rows", "96B_rows"])
def test_indexed_fill_row_major_width_sharded_dram_input_b_dram_aligned_rows(device, shard_width, expect_error):
    """Shard rows that are a multiple of 32 but not 64 bytes with a DRAM input_b. They run where the DRAM alignment
    divides them (32 on Wormhole) and are rejected where it doesn't (64 on Blackhole)."""
    cores = 2
    B, b, H, W = 4, 2, 32, shard_width * cores
    config = _packed_rows_config(ttnn.ShardStrategy.WIDTH, (B, 1, H, W), shard_width, cores)
    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=config
    )
    input_b = ttnn.from_torch(
        torch_b,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if (shard_width * 2) % ttnn.get_dram_alignment() != 0:
        with expect_error(RuntimeError, "move input_b to L1"):
            ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config)
        return
    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config)
    assert_equal(golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), dim=0), ttnn.to_torch(output))


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["row_major", "tile"])
def test_indexed_fill_block_sharded_grid_taller_than_shard_rows(device, layout, expect_error):
    """A BLOCK_SHARDED grid with more rows than input_a has shard rows (4 grid rows, 2 shard rows) is not eligible
    for the shard-local path: TILE takes the generic path and ROW_MAJOR, which has no generic path, is rejected."""
    B, b, H, W = 4, 2, 32, 64
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
    config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (B * H // 2, W), ttnn.ShardOrientation.ROW_MAJOR),
    )
    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=config)
    input_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        with expect_error(RuntimeError, "not eligible"):
            ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config)
        return
    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config)
    assert_equal(golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), dim=0), ttnn.to_torch(output))


@pytest.mark.parametrize(
    "input_b_memory_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["b_l1", "b_dram"]
)
@pytest.mark.parametrize("W", [24, 40, 20], ids=["48B_rows", "80B_rows", "40B_rows"])
def test_indexed_fill_row_major_height_sharded_one_batch_per_core_packed_rows(device, W, input_b_memory_config):
    """ROW_MAJOR HEIGHT_SHARDED, one batch per core, batch_id in L1: rows that are not a multiple of 32 bytes. The
    one-batch-per-core path reads them packed when it can, and the generic path takes the rest (#67722)."""
    B, b, H = 4, 2, 32
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(B - 1, 0))})
    config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (H, W), ttnn.ShardOrientation.ROW_MAJOR),
    )
    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_a = ttnn.from_torch(
        torch_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=config
    )
    input_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=input_b_memory_config
    )
    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config)
    assert_equal(golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), dim=0), ttnn.to_torch(output))


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["row_major", "tile"])
@pytest.mark.parametrize(
    "memory_layout, grid_end, shard_shape",
    [
        (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (3, 1), (64, 32)),
        (ttnn.TensorMemoryLayout.WIDTH_SHARDED, (3, 0), (128, 32)),
    ],
    ids=["block_4x2", "width_4"],
)
def test_indexed_fill_shard_grid_wider_than_shard_columns(device, layout, memory_layout, grid_end, shard_shape):
    """A grid with more columns (4) than input_a has shard columns (2): the extra cores hold no data and get no
    work on the shard-local path."""
    B, b, H, W = 4, 2, 32, 64
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))})
    config = ttnn.MemoryConfig(
        memory_layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )
    torch_a = torch.rand((B, 1, H, W), dtype=torch.bfloat16)
    torch_b = torch.rand((b, 1, H, W), dtype=torch.bfloat16)
    input_a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=config)
    input_b = ttnn.from_torch(
        torch_b, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    output = ttnn.indexed_fill(_batch_id(device, [3, 1]), input_a, input_b, memory_config=config)
    assert_equal(golden_indexed_fill(torch_a, torch_b, torch.tensor([3, 1]), dim=0), ttnn.to_torch(output))

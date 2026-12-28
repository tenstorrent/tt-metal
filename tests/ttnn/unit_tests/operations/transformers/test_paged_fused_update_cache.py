# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from tt_py_test_utils_common.paged_fused_update_cache import run_test_paged_fused_update_cache_decode

import torch
import pytest
import ttnn
from loguru import logger
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc, comp_equal


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("paged_update", [True, False])
@pytest.mark.parametrize("block_size", [64, 128], ids=["block64", "block128"])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("max_seq_len", [2048])
@pytest.mark.parametrize("num_users", [8])
@pytest.mark.parametrize("num_heads", [1, 8])
@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("cache_idx", [0, 1, 127, 1057])
@pytest.mark.parametrize("cache_dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
@pytest.mark.parametrize("pcc", [0.9995])
def test_paged_fused_update_cache_decode(
    paged_update,
    cache_idx,
    block_size,
    head_dim,
    max_seq_len,
    num_users,
    num_heads,
    input_dtype,
    cache_dtype,
    device,
    pcc,
):
    run_test_paged_fused_update_cache_decode(
        paged_update,
        cache_idx,
        block_size,
        head_dim,
        max_seq_len,
        num_users,
        num_heads,
        input_dtype,
        cache_dtype,
        device,
        pcc,
    )


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("paged_update", [True, False])
@pytest.mark.parametrize("block_size", [64, 128], ids=["block64", "block128"])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("max_seq_len", [2048])
@pytest.mark.parametrize("num_users", [8])
@pytest.mark.parametrize("num_heads", [1])
@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("cache_idx", [127, 1057])
@pytest.mark.parametrize("cache_dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
@pytest.mark.parametrize("pcc", [0.9995])
def test_paged_fused_update_cache_decode_program_caching(
    paged_update,
    cache_idx,
    block_size,
    head_dim,
    max_seq_len,
    num_users,
    num_heads,
    input_dtype,
    cache_dtype,
    device,
    pcc,
):
    dummy_tensors = []
    for i in range(2):
        # Create dram tensors to check for overflow
        cache_shape = [num_users, num_heads, max_seq_len, head_dim]
        dram_low = ttnn.Tensor(torch.zeros(cache_shape), cache_dtype).to(ttnn.TILE_LAYOUT).to(device)
        dummy_tensors.append(dram_low)

        # Create sharded tensors to check for overflow
        input_shape = [1, num_users, num_heads, head_dim]
        x = torch.zeros(input_shape)
        x_pad = torch.nn.functional.pad(x, (0, 0, 0, 32 - num_heads), "constant", 0)

        xt = ttnn.Tensor(x_pad, input_dtype).to(ttnn.TILE_LAYOUT)
        # Input is sharded
        compute_grid_size = device.compute_with_storage_grid_size()
        num_cores = num_users
        shard_grid = ttnn.num_cores_to_corerangeset(num_cores, compute_grid_size, True)
        input_shard_spec = ttnn.ShardSpec(
            shard_grid,
            [
                xt.volume() // xt.padded_shape[-1] // num_cores,
                xt.padded_shape[-1],
            ],
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        input_mem_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, input_shard_spec
        )
        sharded_low = xt.to(device, input_mem_config)
        dummy_tensors.append(sharded_low)

        run_test_paged_fused_update_cache_decode(
            paged_update,
            cache_idx,
            block_size,
            head_dim,
            max_seq_len,
            num_users,
            num_heads,
            input_dtype,
            cache_dtype,
            device,
            pcc,
        )

        run_test_paged_fused_update_cache_decode(
            paged_update,
            cache_idx + 10,
            block_size,
            head_dim,
            max_seq_len,
            num_users,
            num_heads,
            input_dtype,
            cache_dtype,
            device,
            pcc,
        )

    assert device.num_program_cache_entries() == 1


@pytest.mark.timeout(1200)
# Non-paged only: the paged fused-update path validates that update positions arrive via an index
# TENSOR (which is Buffer-bound and re-patched anyway), so the frozen-attr bug only applies here.
@pytest.mark.parametrize("paged_update", [False])
@pytest.mark.parametrize("block_size", [128], ids=["block128"])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("max_seq_len", [2048])
@pytest.mark.parametrize("num_users", [8])
@pytest.mark.parametrize("num_heads", [1, 8])
@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("cache_dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("pcc", [0.9995])
def test_paged_fused_update_cache_decode_attr_idxs_program_caching(
    paged_update, block_size, head_dim, max_seq_len, num_users, num_heads, input_dtype, cache_dtype, device, pcc
):
    """Regression for override_runtime_arguments on the NON-index-tensor (update_idxs list) path. The two
    cached calls below differ only in their positions, which are excluded from the program hash — so they
    must share ONE cache entry, and the second call must write at its OWN positions (cache_start_id /
    tile_update_offset_B re-derived on the cache hit, not frozen at the first call's values)."""
    # Cache miss, then a HIT at different positions, same shapes.
    run_test_paged_fused_update_cache_decode(
        paged_update,
        127,
        block_size,
        head_dim,
        max_seq_len,
        num_users,
        num_heads,
        input_dtype,
        cache_dtype,
        device,
        pcc,
        use_attr_idxs=True,
    )
    run_test_paged_fused_update_cache_decode(
        paged_update,
        1057,
        block_size,
        head_dim,
        max_seq_len,
        num_users,
        num_heads,
        input_dtype,
        cache_dtype,
        device,
        pcc,
        use_attr_idxs=True,
    )
    assert device.num_program_cache_entries() == 1


@pytest.mark.parametrize("input_dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("use_index_tensor", [False, True])
def test_paged_fused_update_cache_preserves_fp32_neighbors(input_dtype, use_index_tensor, device):
    """Tiled fused update must retain untouched FLOAT32 cache rows exactly."""
    seq_len, head_dim, update_idx = 64, 64, 5
    exponent = torch.arange(seq_len * head_dim) % 23 + 1
    cache = (1.0 + torch.pow(2.0, -exponent.double())).float().reshape(1, 1, seq_len, head_dim)
    cache1_tt = ttnn.from_torch(cache, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    cache2_tt = ttnn.from_torch(cache, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    padded_heads = 32
    inputs = []
    for core, value in enumerate((3.0, 5.0)):
        update = torch.full((1, 1, padded_heads, head_dim), value, dtype=torch.float32)
        update_tt = ttnn.Tensor(update, input_dtype).to(ttnn.TILE_LAYOUT)
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(core, 0), ttnn.CoreCoord(core, 0))})
        shard_spec = ttnn.ShardSpec(grid, [padded_heads, head_dim], ttnn.ShardOrientation.ROW_MAJOR)
        memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
        inputs.append(update_tt.to(device, memory_config))

    expected1, expected2 = cache.clone(), cache.clone()
    entries_before = device.num_program_cache_entries()
    for index in (update_idx, update_idx + 32):
        kwargs = (
            {"update_idxs_tensor": ttnn.Tensor(torch.tensor([index]), ttnn.int32).to(device)}
            if use_index_tensor
            else {"update_idxs": [index]}
        )
        ttnn.experimental.paged_fused_update_cache(cache1_tt, inputs[0], cache2_tt, inputs[1], **kwargs)
        expected1[0, 0, index, :] = 3.0
        expected2[0, 0, index, :] = 5.0
        assert torch.equal(ttnn.to_torch(cache1_tt), expected1)
        assert torch.equal(ttnn.to_torch(cache2_tt), expected2)
    assert device.num_program_cache_entries() - entries_before == 1


@pytest.mark.parametrize(
    "cache_dtypes,input_dtypes,error",
    [
        ((ttnn.bfloat16, ttnn.float32), (ttnn.bfloat16, ttnn.bfloat16), "matching cache tensor dtypes"),
        ((ttnn.bfloat16, ttnn.bfloat16), (ttnn.bfloat16, ttnn.float32), "matching input tensor dtypes"),
    ],
)
def test_paged_fused_update_cache_rejects_mixed_dtypes(cache_dtypes, input_dtypes, error, device, expect_error):
    """The fused program shares buffer formats between its two tensor pairs."""
    cache = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    update = torch.ones((1, 1, 32, 64), dtype=torch.float32)
    caches = [ttnn.from_torch(cache, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device) for dtype in cache_dtypes]
    inputs = []
    for core, dtype in enumerate(input_dtypes):
        update_tt = ttnn.Tensor(update, dtype).to(ttnn.TILE_LAYOUT)
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(core, 0), ttnn.CoreCoord(core, 0))})
        shard_spec = ttnn.ShardSpec(grid, [32, 64], ttnn.ShardOrientation.ROW_MAJOR)
        memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
        inputs.append(update_tt.to(device, memory_config))

    with expect_error(RuntimeError, error):
        ttnn.experimental.paged_fused_update_cache(caches[0], inputs[0], caches[1], inputs[1], update_idxs=[5])


@pytest.mark.parametrize(
    "idx_grid, idx_rows, covered",
    [
        (((0, 0), (3, 1)), 8, True),
        (((0, 0), (3, 0)), 4, False),
        (((0, 2), (3, 3)), 8, False),
    ],
    ids=["all_input_cores", "input1_cores_only", "other_cores"],
)
def test_paged_fused_update_cache_sharded_update_idxs_coverage(idx_grid, idx_rows, covered, device, expect_error):
    """A sharded update_idxs is read in place on every input core, so every input core must hold a shard of it."""
    num_users, seq_len, head_dim = 4, 128, 64
    positions = [5, 40, 77, 100]

    def height_sharded(start, end, shard_shape):
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*start), ttnn.CoreCoord(*end))})
        shard_spec = ttnn.ShardSpec(grid, list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    caches = [
        ttnn.from_torch(
            torch.zeros(num_users, 1, seq_len, head_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        for _ in range(2)
    ]
    values = [[3.0 + user for user in range(num_users)], [10.0 + user for user in range(num_users)]]
    inputs = [
        ttnn.from_torch(
            torch.tensor(row_values).reshape(1, num_users, 1, 1).expand(1, num_users, 32, head_dim).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=height_sharded((0, row), (num_users - 1, row), (32, head_dim)),
        )
        for row, row_values in enumerate(values)
    ]

    def int32_rows(rows, memory_config):
        return ttnn.from_torch(
            torch.tensor(rows, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=memory_config,
        )

    # Leave another position in free L1, where a core without a shard would read it.
    grid_size = device.compute_with_storage_grid_size()
    num_cores = grid_size.x * grid_size.y
    stale = int32_rows(
        [[3] * num_users] * num_cores, height_sharded((0, 0), (grid_size.x - 1, grid_size.y - 1), (1, num_users))
    )
    ttnn.deallocate(stale)
    update_idxs = int32_rows([positions] * idx_rows, height_sharded(*idx_grid, (1, num_users)))

    def update():
        ttnn.experimental.paged_fused_update_cache(
            caches[0], inputs[0], caches[1], inputs[1], update_idxs_tensor=update_idxs
        )

    if not covered:
        with expect_error(RuntimeError, "must hold a shard on every input core"):
            update()
        return
    update()
    for cache, row_values in zip(caches, values):
        expected = torch.zeros(num_users, 1, seq_len, head_dim)
        for user in range(num_users):
            expected[user, 0, positions[user]] = row_values[user]
        assert torch.equal(ttnn.to_torch(cache).float(), expected)


@pytest.mark.parametrize(
    "input_grids, covered",
    [
        ((((0, 0), (0, 3)), ((0, 4), (0, 7))), True),
        ((((0, 0), (3, 0)), ((4, 0), (7, 0))), False),
    ],
    ids=["block_page_table_on_input_cores", "block_page_table_off_input_cores"],
)
def test_paged_fused_update_cache_block_sharded_page_table_coverage(input_grids, covered, device, expect_error):
    """
    A sharded page_table is read in place on every input core. Block shards [32, 16] of a [256, 16] page table on an
    8x8 grid sit down column 0, so input cores in column 0 hold them and input cores on row 0 do not.
    """
    num_users, head_dim, block_size, blocks_per_seq = 4, 64, 32, 16
    num_blocks = num_users * blocks_per_seq
    positions = [5, 40, 77, 100]
    torch.manual_seed(0)
    page_table = torch.randperm(num_blocks).reshape(num_users, blocks_per_seq)

    def sharded(layout, start, end, shard_shape):
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*start), ttnn.CoreCoord(*end))})
        shard_spec = ttnn.ShardSpec(grid, list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, shard_spec)

    def uint16_rows(rows, memory_config):
        return ttnn.as_tensor(
            rows, device=device, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config
        )

    # Leave another block id in free L1, where a core without a shard would read it.
    grid_size = device.compute_with_storage_grid_size()
    num_cores = grid_size.x * grid_size.y
    stale = uint16_rows(
        torch.full((num_cores * 32, blocks_per_seq), num_blocks - 1, dtype=torch.int64),
        sharded(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (0, 0), (grid_size.x - 1, grid_size.y - 1), (32, blocks_per_seq)
        ),
    )
    ttnn.deallocate(stale)
    # Each input core reads the page table from the first rows of its own shard.
    rows = torch.zeros(256, blocks_per_seq, dtype=torch.int64)
    for shard in range(8):
        rows[32 * shard : 32 * shard + num_users] = page_table
    tt_page_table = uint16_rows(
        rows, sharded(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (0, 0), (7, 7), (32, blocks_per_seq))
    )

    values = [[3.0 + user for user in range(num_users)], [10.0 + user for user in range(num_users)]]
    inputs = [
        ttnn.from_torch(
            torch.tensor(row_values).reshape(1, num_users, 1, 1).expand(1, num_users, 32, head_dim).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, *grid, (32, head_dim)),
        )
        for grid, row_values in zip(input_grids, values)
    ]
    caches = [
        ttnn.from_torch(
            torch.zeros(num_blocks, 1, block_size, head_dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        for _ in range(2)
    ]
    update_idxs = ttnn.Tensor(torch.tensor(positions), ttnn.int32).to(device)

    def update():
        ttnn.experimental.paged_fused_update_cache(
            caches[0], inputs[0], caches[1], inputs[1], update_idxs_tensor=update_idxs, page_table=tt_page_table
        )

    if not covered:
        with expect_error(RuntimeError, "must hold a shard on every input core"):
            update()
        return
    update()
    for cache, row_values in zip(caches, values):
        expected = torch.zeros(num_blocks, 1, block_size, head_dim)
        for user in range(num_users):
            expected[page_table[user, positions[user] // block_size], 0, positions[user] % block_size] = row_values[
                user
            ]
        assert torch.equal(ttnn.to_torch(cache).float(), expected)

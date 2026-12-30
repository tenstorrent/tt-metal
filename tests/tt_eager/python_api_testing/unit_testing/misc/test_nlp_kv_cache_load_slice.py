# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
from loguru import logger

import numpy as np
import torch

import ttnn
from models.common.utility_functions import comp_pcc


def unpadding_test(
    kv_cache_shape,
    seq_len_start,
    seq_len_end,
    device,
    dtype,
):
    if dtype == ttnn.float32:
        inp = torch.rand(*kv_cache_shape, dtype=torch.float)
    else:
        inp = torch.rand(*kv_cache_shape, dtype=torch.bfloat16)

    test_tensor = ttnn.from_torch(inp, dtype=dtype, layout=ttnn.TILE_LAYOUT).to(device)
    test_tensor_tt = ttnn.experimental.nlp_kv_cache_load_slice(
        test_tensor, seq_len_start=seq_len_start, seq_len_end=seq_len_end
    )

    test_tensor_pt = test_tensor_tt.cpu().to(ttnn.ROW_MAJOR_LAYOUT).to_torch()

    # Pytorch reference
    test_tensor_ref = inp[:, :, seq_len_start:seq_len_end]

    return test_tensor_pt, test_tensor_ref, test_tensor_tt.memory_config(), device.num_program_cache_entries()


@pytest.mark.parametrize(
    "dtype",
    (ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32),
    ids=["bfloat8_b", "bfloat16", "float"],
)
@pytest.mark.parametrize(
    "kv_cache_shape, seq_len_start, seq_len_end",
    (
        ((9, 1, 64, 64), 0, 32),
        ((9, 2, 64, 64), 0, 32),
        ((9, 3, 64, 64), 32, 64),
        ((3, 2, 64, 64), 32, 64),
        ((1, 1, 64, 64), 32, 64),
        ((1, 1, 128, 96), 32, 64),
        ((1, 1, 128, 96), 64, 96),
        ((1, 3, 32, 32), 0, 32),
        ((1, 6, 32, 32), 0, 32),
        ((1, 6, 128, 64), 32, 128),
        ((4, 6, 128, 64), 96, 128),
        ((1, 32, 2048, 64), 0, 1024),
        ((1, 32, 2048, 64), 128, 1024),
        ((32, 1, 2048, 64), 1024, 1056),
        ((32, 1, 2048, 64), 0, 2016),
        ((32, 1, 2048, 64), 0, 2048),
        ((32, 1, 2048 + 128, 128), 0, 2048),  # llama2 70B use case
        ((1, 32, 2048 + 128, 128), 0, 2048),  # llama2 70B use case
    ),
)
def test_run_unpadding_test(
    kv_cache_shape,
    seq_len_start,
    seq_len_end,
    device,
    dtype,
):
    for i in range(3):
        # shift input/output tensor by creating very small tensor between loop
        inp = torch.rand(1, 1, 32, 32)
        test_tensor = ttnn.from_torch(inp, dtype=dtype, layout=ttnn.TILE_LAYOUT).to(device)
        shard_spec_1_cores_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(0, 0),
                ),
            }
        )
        test_mem_cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                shard_spec_1_cores_grid,  # Volume must match # of attn heads
                [
                    32,  # Each core has 32 users
                    32,  # head dim
                ],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        test_tensor = ttnn.interleaved_to_sharded(test_tensor, test_mem_cfg)

        a_pt, a_ref, memory_config, num_cache_entries = unpadding_test(
            kv_cache_shape,
            seq_len_start,
            seq_len_end,
            device,
            dtype,
        )
        assert a_pt.shape == a_ref.shape
        assert num_cache_entries == 2
        if dtype == ttnn.bfloat8_b:
            # inevitable precision loss for bfloat8_b
            eq, pcc = comp_pcc(a_pt, a_ref, 0.999)
            logger.info(f"comp_pcc: {pcc}")
        else:
            eq = torch.equal(a_pt, a_ref)
        assert eq

        logger.info(memory_config)
        assert memory_config.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        assert memory_config.buffer_type == ttnn.BufferType.L1
        assert memory_config.shard_spec.shape[0] == a_ref.shape[-2]
        assert memory_config.shard_spec.shape[1] == a_ref.shape[-1]

    # hardcoded test 2 to check program caching
    kv_cache_shape = (2, 2, 128, 32)
    seq_len_start = 0
    seq_len_end = 64
    for i in range(2):
        a_pt, a_ref, memory_config, num_cache_entries = unpadding_test(
            kv_cache_shape,
            seq_len_start,
            seq_len_end,
            device,
            dtype,
        )
        assert a_pt.shape == a_ref.shape
        assert num_cache_entries == 3
        if dtype == ttnn.bfloat8_b:
            # inevitable precision loss for bfloat8_b
            eq, pcc = comp_pcc(a_pt, a_ref, 0.999)
            logger.info(f"comp_pcc: {pcc}")
        else:
            eq = torch.equal(a_pt, a_ref)
        assert eq

        logger.info(memory_config)
        assert memory_config.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        assert memory_config.buffer_type == ttnn.BufferType.L1
        assert memory_config.shard_spec.shape[0] == a_ref.shape[-2]
        assert memory_config.shard_spec.shape[1] == a_ref.shape[-1]

        # shift input/output tensor by creating very small tensor between loop
        inp = torch.rand(1, 1, 32, 32)
        test_tensor = ttnn.from_torch(inp, dtype=dtype, layout=ttnn.TILE_LAYOUT).to(device)


def _make_core_range_set(ranges):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*start), ttnn.CoreCoord(*end)) for start, end in ranges])


def _skip_if_grid_too_small(device, ranges):
    dev_grid = device.compute_with_storage_grid_size()
    max_x = max(end[0] for _, end in ranges)
    max_y = max(end[1] for _, end in ranges)
    if max_x >= dev_grid.x or max_y >= dev_grid.y:
        pytest.skip(f"Device grid ({dev_grid.x}, {dev_grid.y}) too small for required max coord ({max_x}, {max_y})")


def _eighths_bfloat16(shape, seed):
    torch.manual_seed(seed)
    return (torch.randint(-16, 17, shape) / 8.0).to(torch.bfloat16)


@pytest.mark.parametrize(
    "case_name, shape, seq_start, seq_end, ranges, orientation",
    [
        ("origin_row_major", (1, 4, 64, 64), 0, 32, [((0, 0), (3, 0))], ttnn.ShardOrientation.ROW_MAJOR),
        ("offset_x_row_major", (1, 4, 64, 64), 0, 32, [((1, 0), (4, 0))], ttnn.ShardOrientation.ROW_MAJOR),
        ("offset_y_row_major", (1, 4, 64, 64), 0, 32, [((0, 1), (3, 1))], ttnn.ShardOrientation.ROW_MAJOR),
        ("2x2_col_major", (1, 4, 64, 64), 0, 32, [((0, 0), (1, 1))], ttnn.ShardOrientation.COL_MAJOR),
        (
            "2x2_per_row_col_major",
            (1, 4, 64, 64),
            0,
            32,
            [((0, 0), (1, 0)), ((0, 1), (1, 1))],
            ttnn.ShardOrientation.COL_MAJOR,
        ),
        (
            "reordered_2range_row_major",
            (1, 4, 64, 64),
            0,
            32,
            [((0, 1), (1, 1)), ((0, 0), (1, 0))],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
        (
            "L_shape_6heads_nonzero_start",
            (2, 3, 64, 64),
            32,
            64,
            [((0, 0), (1, 1)), ((2, 0), (3, 0))],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
        ("spare_cores_origin", (1, 4, 64, 64), 0, 32, [((0, 0), (5, 0))], ttnn.ShardOrientation.ROW_MAJOR),
        ("spare_cores_offset", (1, 4, 64, 64), 0, 32, [((1, 0), (6, 0))], ttnn.ShardOrientation.ROW_MAJOR),
    ],
)
def test_nlp_kv_cache_load_slice_preallocated_output_grids(
    device, case_name, shape, seq_start, seq_end, ranges, orientation
):
    _skip_if_grid_too_small(device, ranges)
    inp_torch = _eighths_bfloat16(shape, seed=abs(hash(case_name)) % 10000)
    want = inp_torch[:, :, seq_start:seq_end, :]

    x = ttnn.from_torch(inp_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    grid = _make_core_range_set(ranges)
    mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [seq_end - seq_start, shape[3]], orientation),
    )
    out = ttnn.from_torch(
        torch.full(tuple(want.shape), 100.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mem_config,
    )

    y = ttnn.experimental.nlp_kv_cache_load_slice(x, seq_len_start=seq_start, seq_len_end=seq_end, output_tensor=out)
    got = y.cpu().to(ttnn.ROW_MAJOR_LAYOUT).to_torch()

    assert got.shape == want.shape
    for b in range(shape[0]):
        for h in range(shape[1]):
            assert torch.equal(got[b, h], want[b, h]), f"{case_name}: mismatch at batch={b}, head={h}"


@pytest.mark.parametrize("grid_kind", ["offset_x_row_major", "2x2_col_major"])
def test_nlp_kv_cache_load_slice_preallocated_program_cache(device, grid_kind):
    shape = (1, 4, 64, 64)
    seq_start, seq_end = 0, 32
    if grid_kind == "offset_x_row_major":
        ranges = [((1, 0), (4, 0))]
        orientation = ttnn.ShardOrientation.ROW_MAJOR
    else:
        ranges = [((0, 0), (1, 1))]
        orientation = ttnn.ShardOrientation.COL_MAJOR

    _skip_if_grid_too_small(device, ranges)
    grid = _make_core_range_set(ranges)
    mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [seq_end - seq_start, shape[3]], orientation),
    )

    entries = []
    for run_idx in range(2):
        inp_torch = _eighths_bfloat16(shape, seed=100 + run_idx)
        want = inp_torch[:, :, seq_start:seq_end, :]
        x = ttnn.from_torch(inp_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.from_torch(
            torch.full(tuple(want.shape), 100.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mem_config,
        )
        y = ttnn.experimental.nlp_kv_cache_load_slice(
            x, seq_len_start=seq_start, seq_len_end=seq_end, output_tensor=out
        )
        got = y.cpu().to(ttnn.ROW_MAJOR_LAYOUT).to_torch()
        assert torch.equal(got, want), f"{grid_kind} run {run_idx}: output mismatch"
        entries.append(device.num_program_cache_entries())

    assert entries[1] == entries[0], f"{grid_kind}: expected cache hit, got entries {entries}"


@pytest.mark.parametrize(
    "bad_case",
    [
        "interleaved_dram",
        "width_sharded_l1",
        "wrong_shard_shape",
        "wrong_logical_shape",
        "wrong_dtype",
    ],
)
def test_nlp_kv_cache_load_slice_preallocated_invalid_output(device, bad_case):
    shape = (1, 4, 64, 64)
    seq_start, seq_end = 0, 32
    inp_torch = _eighths_bfloat16(shape, seed=200)
    x = ttnn.from_torch(inp_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    if bad_case == "interleaved_dram":
        mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
        out = ttnn.from_torch(
            torch.full((1, 4, 32, 64), 100.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mem_config,
        )
    elif bad_case == "width_sharded_l1":
        mem_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_make_core_range_set([((0, 0), (1, 0))]), [128, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        out = ttnn.from_torch(
            torch.full((1, 4, 32, 64), 100.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mem_config,
        )
    elif bad_case == "wrong_shard_shape":
        mem_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_make_core_range_set([((0, 0), (1, 0))]), [64, 64], ttnn.ShardOrientation.ROW_MAJOR),
        )
        out = ttnn.from_torch(
            torch.full((1, 4, 32, 64), 100.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mem_config,
        )
    elif bad_case == "wrong_logical_shape":
        mem_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_make_core_range_set([((0, 0), (3, 0))]), [64, 64], ttnn.ShardOrientation.ROW_MAJOR),
        )
        out = ttnn.from_torch(
            torch.full((1, 4, 64, 64), 100.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mem_config,
        )
    elif bad_case == "wrong_dtype":
        mem_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_make_core_range_set([((0, 0), (3, 0))]), [32, 64], ttnn.ShardOrientation.ROW_MAJOR),
        )
        out = ttnn.from_torch(
            torch.full((1, 4, 32, 64), 100.0, dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mem_config,
        )
    else:
        raise AssertionError(f"Unknown bad_case: {bad_case}")

    with pytest.raises(RuntimeError) as exc_info:
        ttnn.experimental.nlp_kv_cache_load_slice(x, seq_len_start=seq_start, seq_len_end=seq_end, output_tensor=out)
    assert "bad optional access" not in str(exc_info.value).lower()

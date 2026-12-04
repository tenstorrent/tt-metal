# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: every call form ttnn's own unit tests make to ``ttnn.sharded_to_interleaved``
(ttnn_unit_test_refusals.md: ROW_MAJOR, FLOAT32, BLOCK_SHARDED; plus the argument forms
``memory_config`` omitted / keyword, ``output_dtype`` positional / keyword), replayed through
``g6_sharded_to_interleaved`` and compared with ``ttnn.sharded_to_interleaved`` on the same input:
values bit for bit, shape, padded shape, dtype, layout and memory config.

Sources of the forms: data_movement/test_core.py::test_bh_alignment_i2s,
data_movement/test_sharded_to_interleaved_oob.py, matmul/test_matmul_fp32_partials_reload.py,
transformers/test_concatenate_heads.py, fused/test_group_norm.py (block-sharded v2 8x8),
matmul/test_experimental.py::test_ttnn_linear, data_movement/test_tilize_with_val_padding.py,
base_functionality/test_comparison_mode_context.py.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_sharded_to_interleaved import g6_sharded_to_interleaved

_BITS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


def _meta(t):
    mc = t.memory_config()
    return (tuple(t.shape), tuple(t.padded_shape), t.dtype, t.layout, mc.memory_layout, mc.buffer_type, mc.shard_spec)


def _bits(t):
    x = ttnn.to_torch(t)
    return x.view(_BITS[x.dtype]) if x.dtype in _BITS else x


def _check_against_native(x, *args, **kwargs):
    expected = ttnn.sharded_to_interleaved(x, *args, **kwargs)
    actual = g6_sharded_to_interleaved(x, *args, **kwargs)
    assert _meta(actual) == _meta(expected)
    assert torch.equal(_bits(actual), _bits(expected))
    return actual


def _grid(x1, y1, x0=0, y0=0):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


# --- test_core.py::test_bh_alignment_i2s: ROW_MAJOR, keep_l1_aligned, width / height ----------------


@pytest.mark.parametrize(
    "shape, shard_shape, strategy, core_grid",
    [
        ([1, 1, 2, 16], None, ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=1, x=1)),
        ([1, 1, 2, 16], None, ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=2, x=1)),
        ([1, 1, 32, 16], None, ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=2, x=1)),
        ([1, 1, 64, 16], None, ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=2, x=1)),
        ([1, 1, 2, 16], [2, 16], ttnn.ShardStrategy.HEIGHT, _grid(0, 0)),
        ([1, 1, 5280, 16], [5280, 16], ttnn.ShardStrategy.HEIGHT, _grid(0, 0)),
    ],
)
@pytest.mark.parametrize("output_memory_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["l1", "dram"])
def test_bh_alignment_row_major(device, shape, shard_shape, strategy, core_grid, output_memory_config):
    torch.manual_seed(0)
    data = torch.randn(shape, dtype=torch.bfloat16)
    shard_config = ttnn.create_sharded_memory_config(
        shape=shape if shard_shape is None else shard_shape,
        core_grid=core_grid,
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=shard_shape is not None,
    )
    x = ttnn.from_torch(data, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
    x = ttnn.interleaved_to_sharded(x, shard_config, keep_l1_aligned=True)
    out = _check_against_native(x, output_memory_config)
    assert torch.equal(ttnn.to_torch(out), data)


# --- test_sharded_to_interleaved_oob.py: output into a freed hole, guard tensor behind it -----------


def test_oob_dram_height_sharded_row_major(device):
    torch.manual_seed(0)
    weight = torch.rand([1, 1, 32, 32], dtype=torch.bfloat16)
    data = torch.rand([1, 1, 320, 32], dtype=torch.bfloat16)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(1, 7), (32, 32), ttnn.ShardOrientation.ROW_MAJOR),
    )
    x = ttnn.from_torch(data, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=mc)
    hole = ttnn.from_torch(data, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    guard = ttnn.from_torch(weight, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(hole)
    out = g6_sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG)
    assert torch.equal(ttnn.to_torch(out), data)
    assert torch.equal(ttnn.to_torch(guard), weight)
    _check_against_native(x, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize(
    "memory_layout, shard_shape, grid",
    [
        (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 96), (1, 2)),
        (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (32, 32), (6, 2)),
    ],
    ids=["height_sharded_wider_than_row", "block_sharded_spare_columns"],
)
def test_oob_row_major_shard_wider_than_row(device, memory_layout, shard_shape, grid):
    torch.manual_seed(0)
    shape = [1, 1, 64, 90]
    data = torch.rand(shape, dtype=torch.bfloat16)
    mc = ttnn.MemoryConfig(
        memory_layout,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(grid[0] - 1, grid[1] - 1), shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    x = ttnn.from_torch(data, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=mc)
    hole = ttnn.from_torch(data, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    guard_data = torch.full(shape, -1.0, dtype=torch.bfloat16)
    guard = ttnn.from_torch(
        guard_data, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ttnn.deallocate(hole)
    out = g6_sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG)
    assert list(out.padded_shape) == shape
    assert torch.equal(ttnn.to_torch(out), data)
    assert torch.equal(ttnn.to_torch(guard), guard_data)
    _check_against_native(x, ttnn.DRAM_MEMORY_CONFIG)


# --- test_matmul_fp32_partials_reload.py: FLOAT32 TILE width / height sharded --------------------


def test_fp32_width_sharded(device):
    torch.manual_seed(0)
    shape = (1, 1, 32, 8 * 32 * 5)
    mc = ttnn.create_sharded_memory_config(shape, core_grid=ttnn.CoreGrid(y=1, x=8), strategy=ttnn.ShardStrategy.WIDTH)
    x = ttnn.from_torch(
        torch.randn(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )
    _check_against_native(x, ttnn.DRAM_MEMORY_CONFIG)


def test_fp32_height_sharded_on_dram_bank_workers(device):
    torch.manual_seed(0)
    workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in workers])
    shape = (1, len(workers), 32, 64)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (32, 64), ttnn.ShardOrientation.ROW_MAJOR),
    )
    x = ttnn.from_torch(
        torch.randn(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )
    _check_against_native(x, ttnn.DRAM_MEMORY_CONFIG)


# --- test_concatenate_heads.py: BLOCK_SHARDED TILE output of nlp_concat_heads ----------------------


@pytest.mark.parametrize("rows", [32, 64])
def test_block_sharded_concat_heads_output(device, rows):
    torch.manual_seed(0)
    heads, head_dim = 32, 64
    cores = _grid(0, 3)
    data = torch.rand((1, heads, rows, head_dim), dtype=torch.bfloat16)
    x = ttnn.from_torch(
        data,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, [heads * rows // 4, head_dim], ttnn.ShardOrientation.COL_MAJOR),
        ),
    )
    y = ttnn.experimental.nlp_concat_heads(
        x, memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1)
    )
    assert y.memory_config().memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
    out = _check_against_native(y, ttnn.DRAM_MEMORY_CONFIG)
    assert torch.equal(ttnn.to_torch(out), data.transpose(1, 2).reshape(1, 1, rows, heads * head_dim))


@pytest.mark.parametrize("orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_block_sharded_tile(device, orientation):
    torch.manual_seed(0)
    shape = (1, 1, 128, 1024)
    mc = ttnn.create_sharded_memory_config(
        shape, core_grid=ttnn.CoreGrid(y=2, x=4), strategy=ttnn.ShardStrategy.BLOCK, orientation=orientation
    )
    x = ttnn.from_torch(
        torch.rand(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )
    _check_against_native(x, ttnn.DRAM_MEMORY_CONFIG)


# --- test_group_norm.py: BLOCK_SHARDED ROW_MAJOR, COL_MAJOR 8x8 grid -> L1 ------------------------


@pytest.mark.parametrize(
    "N, C, H, W",
    [(2, 320, 64, 64), (1, 640, 1, 2048), (1, 1280, 1, 512), (1, 1920, 1, 512), (1, 2560, 1, 512)],
)
def test_group_norm_block_sharded_row_major(device, N, C, H, W):
    torch.manual_seed(0)
    if device.core_grid.y < 8:
        pytest.skip("needs an 8x8 grid")
    data = torch.randn((N, 1, W * H, C), dtype=torch.bfloat16)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(7, 7), (N * H * W // 8, C // 8), ttnn.ShardOrientation.COL_MAJOR),
    )
    x = ttnn.from_torch(data, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    _check_against_native(x, ttnn.L1_MEMORY_CONFIG)


# --- test_experimental.py::test_ttnn_linear: HEIGHT_SHARDED TILE on a 6x4 grid (22 cores) --------


@pytest.mark.parametrize("n_size", [64, 256])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
def test_height_sharded_linear_output(device, n_size, dtype):
    torch.manual_seed(0)
    m_size, num_cores = 5632, 22
    x = ttnn.from_torch(torch.randn((1, 1, m_size, n_size)), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    x = ttnn.interleaved_to_sharded(
        x,
        (6, 4),
        [m_size // num_cores, n_size],
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    _check_against_native(x, ttnn.DRAM_MEMORY_CONFIG)


# --- test_tilize_with_val_padding.py: WIDTH_SHARDED TILE -> MemoryConfig(INTERLEAVED, L1) ----------


def test_width_sharded_tile_to_l1_memory_config(device):
    torch.manual_seed(0)
    shape = (64, 256)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(3, 0), [64, 64], ttnn.ShardOrientation.ROW_MAJOR),
    )
    x = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )
    _check_against_native(x, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1))


# --- argument forms: memory_config omitted / keyword; output_dtype positional / keyword ----------


def _single_core_fp32(device, shape=(1, 1, 64, 64)):
    torch.manual_seed(0)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(0, 0), (shape[-2], shape[-1]), ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        torch.randn(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )


def test_memory_config_forms(device):
    x = _single_core_fp32(device)
    _check_against_native(x)
    _check_against_native(x, memory_config=ttnn.L1_MEMORY_CONFIG)


@pytest.mark.parametrize("output_dtype", [ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
def test_output_dtype_fp32_input(device, output_dtype, keyword):
    x = _single_core_fp32(device)
    if keyword:
        _check_against_native(x, ttnn.L1_MEMORY_CONFIG, output_dtype=output_dtype)
    else:
        _check_against_native(x, ttnn.L1_MEMORY_CONFIG, output_dtype)


@pytest.mark.parametrize("output_dtype", [ttnn.bfloat8_b, ttnn.float32])
def test_output_dtype_bf16_input_multi_core(device, output_dtype):
    torch.manual_seed(0)
    shape = (1, 1, 128, 256)
    mc = ttnn.create_sharded_memory_config(shape, core_grid=ttnn.CoreGrid(y=2, x=2), strategy=ttnn.ShardStrategy.BLOCK)
    x = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )
    _check_against_native(x, ttnn.DRAM_MEMORY_CONFIG, output_dtype=output_dtype)

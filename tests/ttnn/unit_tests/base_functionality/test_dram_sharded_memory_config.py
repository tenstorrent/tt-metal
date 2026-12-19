# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

import ttnn


def dram_grid(device):
    size = device.dram_grid_size()
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(size.x - 1, size.y - 1))})


@pytest.mark.parametrize(
    "shape",
    [
        (64, 1000),  # A weight whose width does not split evenly across the banks.
        (2, 3, 40, 200),  # Neither the height of each batch nor the width is a whole number of tiles.
    ],
)
def test_tensor_round_trips(device, shape):
    torch_tensor = torch.rand(shape, dtype=torch.bfloat16)
    memory_config = ttnn.dram_sharded_memory_config(device, torch_tensor.shape)
    tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    assert tensor.memory_config() == memory_config
    assert torch.equal(ttnn.to_torch(tensor), torch_tensor)


def test_one_width_shard_per_dram_bank(device):
    # The config the copies of create_dram_sharded_mem_config in models/ built for a k x n weight.
    k, n = 64, 1000
    num_banks = device.dram_grid_size().x
    memory_config = ttnn.dram_sharded_memory_config(device, (k, n))
    assert memory_config.buffer_type == ttnn.BufferType.DRAM
    assert memory_config.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    assert memory_config.shard_spec.grid == dram_grid(device)
    assert memory_config.shard_spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
    assert memory_config.shard_spec.shape == [k, math.ceil(n / (ttnn.TILE_SIZE * num_banks)) * ttnn.TILE_SIZE]


def test_shards_cover_whole_tiles(device):
    num_banks = device.dram_grid_size().x
    memory_config = ttnn.dram_sharded_memory_config(device, (2, 3, 40, 200))
    # Each batch's 40 rows are padded to 64, and the 200 columns to whole tiles per bank.
    assert memory_config.shard_spec.shape == [
        2 * 3 * 64,
        math.ceil(200 / (ttnn.TILE_SIZE * num_banks)) * ttnn.TILE_SIZE,
    ]

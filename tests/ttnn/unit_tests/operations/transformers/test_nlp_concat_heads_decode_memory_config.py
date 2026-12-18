# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


@pytest.mark.parametrize("num_heads", [1, 4])
@pytest.mark.parametrize("use_sub_core_grids", [False, True], ids=["default-grid", "offset-grid"])
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_nlp_concat_heads_decode_honours_memory_config(device, num_heads, use_sub_core_grids, memory_config):
    num_users = 32
    head_dim = 64
    start_row = 1 if use_sub_core_grids else 0
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, start_row), ttnn.CoreCoord(7, start_row + 3))})
    sub_core_grids = grid if use_sub_core_grids else None
    shard_spec = ttnn.ShardSpec(grid, [32, head_dim], ttnn.ShardOrientation.ROW_MAJOR)
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    torch_input = torch.rand(1, num_users, 32, head_dim, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=input_memory_config
    )

    default_output = ttnn.experimental.nlp_concat_heads_decode(
        input_tensor, num_heads=num_heads, sub_core_grids=sub_core_grids
    )
    output = ttnn.experimental.nlp_concat_heads_decode(
        input_tensor, num_heads=num_heads, memory_config=memory_config, sub_core_grids=sub_core_grids
    )

    expected = torch_input[:, :, :num_heads, :].reshape(1, 1, num_users, -1)
    assert default_output.memory_config().is_sharded()
    assert output.memory_config() == memory_config
    assert torch.equal(ttnn.to_torch(default_output), expected)
    assert torch.equal(ttnn.to_torch(output), expected)


def test_nlp_concat_heads_decode_memory_config_must_match_output_tensor(device, expect_error):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))})
    shard_spec = ttnn.ShardSpec(grid, [32, 64], ttnn.ShardOrientation.ROW_MAJOR)
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    torch_input = torch.rand(1, 32, 32, 64, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=input_memory_config
    )
    output_tensor = ttnn.experimental.nlp_concat_heads_decode(input_tensor, num_heads=4)

    with expect_error(RuntimeError, "differs from the memory config of output_tensor"):
        ttnn.experimental.nlp_concat_heads_decode(
            input_tensor, num_heads=4, memory_config=ttnn.DRAM_MEMORY_CONFIG, output_tensor=output_tensor
        )
    ttnn.experimental.nlp_concat_heads_decode(
        input_tensor, num_heads=4, memory_config=output_tensor.memory_config(), output_tensor=output_tensor
    )
    assert torch.equal(ttnn.to_torch(output_tensor), torch_input[:, :, :4, :].reshape(1, 1, 32, -1))

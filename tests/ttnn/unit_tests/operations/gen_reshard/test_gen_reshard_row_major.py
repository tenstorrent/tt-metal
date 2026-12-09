# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: ROW_MAJOR reshard call forms of ttnn's test_reshard.py, replayed against
ttnn.reshard on the same input (output values bit-exact, memory config and shape equal)."""

import pytest
import torch

import ttnn

from ttnn.operations.gen_reshard import gen_reshard


def _grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _compare(device, torch_tensor, dtype, in_mc, out_mc):
    input_tensor = ttnn.Tensor(torch_tensor, dtype, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, mem_config=in_mc)
    expected = ttnn.reshard(input_tensor, out_mc)
    got = gen_reshard(input_tensor, out_mc)
    assert got.memory_config() == expected.memory_config()
    assert list(got.shape) == list(expected.shape)
    assert list(got.padded_shape) == list(expected.padded_shape)
    assert got.dtype == expected.dtype and got.layout == expected.layout
    assert torch.equal(ttnn.to_torch(got), ttnn.to_torch(expected))
    assert torch.equal(ttnn.to_torch(got), torch_tensor.to(ttnn.to_torch(got).dtype))


# test_reshard.py::test_reshard_unaligned_height_sharded_scratch_race (the 24 pinned failures).
@pytest.mark.parametrize("channels", [1, 2, 3, 4, 5, 6, 7, 9, 10, 17, 33, 65])
@pytest.mark.parametrize("input_buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM])
def test_unaligned_height_sharded(device, channels, input_buffer_type):
    in_spec = ttnn.ShardSpec(_grid(0, 0, 3, 0), (32, channels), ttnn.ShardOrientation.ROW_MAJOR)
    out_spec = ttnn.ShardSpec(_grid(0, 0, 1, 0), (64, channels), ttnn.ShardOrientation.ROW_MAJOR)
    in_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, input_buffer_type, in_spec)
    out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, out_spec)
    torch_tensor = torch.rand([1, 1, 128, channels]).bfloat16().float()
    _compare(device, torch_tensor, ttnn.bfloat16, in_mc, out_mc)


# Wider ROW_MAJOR forms: width/block sharding, column cuts, COL_MAJOR, float32, DRAM.
CASES = {
    "height_to_block": (
        (1, 1, 128, 64),
        ("height", ttnn.BufferType.L1, _grid(0, 0, 3, 0), (32, 64)),
        ("block", _grid(0, 0, 1, 1), (64, 32)),
    ),
    "block_to_width": (
        (1, 1, 64, 128),
        ("block", ttnn.BufferType.L1, _grid(0, 0, 3, 1), (32, 32)),
        ("width", _grid(0, 0, 1, 0), (64, 64)),
    ),
    "width_8_to_16": (
        (1, 1, 32, 32),
        ("width", ttnn.BufferType.L1, _grid(0, 0, 3, 0), (32, 8)),
        ("width", _grid(0, 0, 1, 0), (32, 16)),
    ),
    "height_odd_rows": (
        (1, 1, 100, 7),
        ("height", ttnn.BufferType.L1, _grid(0, 0, 3, 0), (25, 7)),
        ("height", _grid(0, 0, 1, 0), (50, 7)),
    ),
    "dram_height": (
        (1, 1, 256, 48),
        ("height", ttnn.BufferType.DRAM, _grid(0, 0, 3, 0), (64, 48)),
        ("height", _grid(0, 0, 7, 0), (32, 48)),
    ),
    "dram_width": (
        (1, 1, 32, 256),
        ("width", ttnn.BufferType.DRAM, _grid(0, 0, 3, 0), (32, 64)),
        ("width", _grid(0, 0, 1, 0), (32, 128)),
    ),
}


def test_width_cut_misaligned_scratch(device):
    """Column cuts at byte offsets that disagree modulo 16 (scratch + RISC copy). Stock refuses
    this form, so it is checked against torch only."""
    in_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(0, 0, 2, 0), (32, 20), ttnn.ShardOrientation.ROW_MAJOR),
    )
    out_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_grid(0, 0, 1, 0), (32, 30), ttnn.ShardOrientation.ROW_MAJOR),
    )
    torch_tensor = torch.rand([1, 1, 32, 60]).bfloat16().float()
    input_tensor = ttnn.Tensor(
        torch_tensor, ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, mem_config=in_mc
    )
    got = gen_reshard(input_tensor, out_mc)
    assert got.memory_config() == out_mc
    assert torch.equal(ttnn.to_torch(got).float(), torch_tensor)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("case", list(CASES))
def test_row_major_forms(device, case, dtype):
    shape, (in_kind, in_bt, in_grid, in_shard), (out_kind, out_grid, out_shard) = CASES[case]
    kinds = {
        "height": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        "width": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "block": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    }
    in_mc = ttnn.MemoryConfig(kinds[in_kind], in_bt, ttnn.ShardSpec(in_grid, in_shard, ttnn.ShardOrientation.ROW_MAJOR))
    out_mc = ttnn.MemoryConfig(
        kinds[out_kind], ttnn.BufferType.L1, ttnn.ShardSpec(out_grid, out_shard, ttnn.ShardOrientation.ROW_MAJOR)
    )
    torch_tensor = torch.rand(list(shape)).bfloat16().float()
    _compare(device, torch_tensor, dtype, in_mc, out_mc)

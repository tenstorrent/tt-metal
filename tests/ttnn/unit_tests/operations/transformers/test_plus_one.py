# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import torch

import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc


@pytest.mark.parametrize("w", [1, 4, 8, 32])
@pytest.mark.parametrize(
    "dtype",
    [
        ttnn.int32,
        ttnn.uint32,
    ],
)
def test_plus_one(device, w, dtype):
    torch_input_tensor = torch.randint(32000, (w,))
    torch_output_tensor = torch_input_tensor + 1

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, device=device)
    ttnn.plus_one(input_tensor)
    output_tensor = ttnn.to_torch(input_tensor)
    assert_with_pcc(torch_output_tensor, output_tensor, 0.9999)


@pytest.mark.parametrize("w", [1, 4, 8, 32])
def test_plus_one_subdevice(device, w):
    torch_input_tensor = torch.randint(32000, (w,))
    torch_output_tensor = torch_input_tensor + 1
    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.int32, device=device)
    ttnn.plus_one(
        input_tensor, sub_core_grids=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(1, 1))])
    )
    output_tensor = ttnn.to_torch(input_tensor)
    assert_with_pcc(torch_output_tensor, output_tensor, 0.9999)


@pytest.mark.parametrize("input_shape", [(16, 32), (32, 32), (4, 16, 32), (4, 8, 16, 32)])
def test_plus_one_subdevice_nd(device, input_shape):
    torch_input_tensor = torch.randint(32000, input_shape)
    torch_output_tensor = torch_input_tensor + 1
    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.int32, device=device)
    ttnn.plus_one(
        input_tensor,
        sub_core_grids=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(1, 1))]),
    )
    output_tensor = ttnn.to_torch(input_tensor)
    assert_with_pcc(torch_output_tensor, output_tensor, 0.9999)


@pytest.mark.parametrize("w", [1, 4, 8, 32])
@pytest.mark.parametrize("val", [-1, -100])
def test_plus_one_with_neg_entries(device, w, val):
    torch_input_tensor = torch.randint(32000, (w,))
    mask = torch.rand(w) < 0.3
    torch_input_tensor[mask] = val
    torch_output_tensor = torch.where(torch_input_tensor < 0, torch_input_tensor, torch_input_tensor + 1)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.int32, device=device)
    ttnn.plus_one(input_tensor, skip_negative_entries=True)
    output_tensor = ttnn.to_torch(input_tensor)
    assert_with_pcc(torch_output_tensor, output_tensor, 0.9999)


@pytest.mark.parametrize("input_shape", [(16, 32), (32, 32), (4, 16, 32), (4, 8, 16, 32)])
@pytest.mark.parametrize("val", [-1, -100])
def test_plus_one_with_neg_entries_nd(device, input_shape, val):
    torch_input_tensor = torch.randint(32000, input_shape)
    mask = torch.rand(input_shape) < 0.3
    torch_input_tensor[mask] = val
    torch_output_tensor = torch.where(torch_input_tensor < 0, torch_input_tensor, torch_input_tensor + 1)

    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.int32, device=device)
    ttnn.plus_one(input_tensor, skip_negative_entries=True)
    output_tensor = ttnn.to_torch(input_tensor)
    assert_with_pcc(torch_output_tensor, output_tensor, 0.9999)


@pytest.mark.parametrize("w", [4, 8, 32])
def test_plus_one_program_cache(device, w):
    """Two distinct same-spec DRAM tensors: the second call is a program-cache hit, so the
    cached program must be re-bound to the second tensor's buffer. A stale binding would
    increment the first tensor again and leave the second untouched — validating both
    tensors catches either failure."""
    torch_a = torch.randint(32000, (w,))
    torch_b = torch.randint(32000, (w,))

    tensor_a = ttnn.from_torch(torch_a, dtype=ttnn.int32, device=device)
    tensor_b = ttnn.from_torch(torch_b, dtype=ttnn.int32, device=device)

    ttnn.plus_one(tensor_a)
    ttnn.plus_one(tensor_b)
    assert device.num_program_cache_entries() == 1

    assert_with_pcc(torch_a + 1, ttnn.to_torch(tensor_a), 0.9999)
    assert_with_pcc(torch_b + 1, ttnn.to_torch(tensor_b), 0.9999)


@pytest.mark.parametrize("w", [4, 8, 32])
def test_plus_one_sharded_program_cache(device, w):
    """L1-sharded inputs: the program's working buffer is the input shard itself, so on a
    program-cache hit the framework must re-apply the second tensor's shard address.
    Validating both tensors catches a stale rebinding in either direction."""
    shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (1, w), ttnn.ShardOrientation.ROW_MAJOR),
    )

    torch_a = torch.randint(32000, (1, w))
    torch_b = torch.randint(32000, (1, w))

    tensor_a = ttnn.from_torch(torch_a, dtype=ttnn.int32, device=device, memory_config=memory_config)
    tensor_b = ttnn.from_torch(torch_b, dtype=ttnn.int32, device=device, memory_config=memory_config)

    ttnn.plus_one(tensor_a)
    ttnn.plus_one(tensor_b)
    assert device.num_program_cache_entries() == 1

    assert_with_pcc(torch_a + 1, ttnn.to_torch(tensor_a), 0.9999)
    assert_with_pcc(torch_b + 1, ttnn.to_torch(tensor_b), 0.9999)


@pytest.mark.parametrize("input_shape", [(32,), (4, 32), (2, 8, 32)])
def test_plus_one_l1_interleaved(device, input_shape):
    """L1-interleaved input is incremented in place, like DRAM input."""
    torch_input_tensor = torch.randint(32000, input_shape)
    input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.int32, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    ttnn.plus_one(input_tensor)
    assert torch.equal(ttnn.to_torch(input_tensor), torch_input_tensor + 1)


@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_plus_one_multi_core_sub_core_grids(device, memory_config):
    """Interleaved input on a multi-core sub_core_grids is incremented exactly once."""
    torch_input_tensor = torch.randint(32000, (4, 32))
    input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.int32, device=device, memory_config=memory_config)
    ttnn.plus_one(
        input_tensor, sub_core_grids=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
    )
    assert torch.equal(ttnn.to_torch(input_tensor), torch_input_tensor + 1)


def _sharded_memory_config(shard_grid, rows, w):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (rows, w), ttnn.ShardOrientation.ROW_MAJOR),
    )


@pytest.mark.parametrize("grid_coords", [(0, 0, 3, 0), (2, 2, 5, 2)], ids=["origin", "offset"])
def test_plus_one_sharded_multi_shard_default_grid(device, grid_coords):
    """Every shard of a multi-shard input is incremented, not just the shard on the default core (0,0)."""
    w = 32
    x0, y0, x1, y1 = grid_coords
    shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])
    torch_input_tensor = torch.randint(32000, (4, w))
    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_sharded_memory_config(shard_grid, 1, w),
    )
    ttnn.plus_one(input_tensor)
    assert torch.equal(ttnn.to_torch(input_tensor), torch_input_tensor + 1)


def test_plus_one_sharded_matching_sub_core_grid(device):
    """A sub_core_grids equal to the shard grid still increments every shard."""
    w = 32
    shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
    torch_input_tensor = torch.randint(32000, (4, w))
    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_sharded_memory_config(shard_grid, 1, w),
    )
    ttnn.plus_one(input_tensor, sub_core_grids=shard_grid)
    assert torch.equal(ttnn.to_torch(input_tensor), torch_input_tensor + 1)


def test_plus_one_sharded_sub_core_grid_mismatch_raises(device, expect_error):
    """A sub_core_grids that is not the shard grid cannot reach every shard, so it is rejected."""
    w = 32
    shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
    sub_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(2, 0))])
    input_tensor = ttnn.from_torch(
        torch.randint(32000, (4, w)),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_sharded_memory_config(shard_grid, 1, w),
    )
    with expect_error(RuntimeError, "shard grid"):
        ttnn.plus_one(input_tensor, sub_core_grids=sub_grid)


def test_plus_one_empty_sub_core_grids(device, expect_error):
    input_tensor = ttnn.from_torch(torch.randint(32000, (8,)), dtype=ttnn.int32, device=device)
    with expect_error(RuntimeError, "sub_core_grids must contain at least one core"):
        ttnn.plus_one(input_tensor, sub_core_grids=ttnn.CoreRangeSet([]))


@pytest.mark.parametrize(
    "memory_layout, shard_shape, error",
    [
        (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (2, 32), "shard shape"),
        (ttnn.TensorMemoryLayout.WIDTH_SHARDED, (8, 8), "only HEIGHT_SHARDED"),
    ],
)
def test_plus_one_rejects_unsupported_shard_geometry(device, expect_error, memory_layout, shard_shape, error):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
    config = ttnn.MemoryConfig(
        memory_layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )
    tensor = ttnn.from_torch(
        torch.randint(32000, (8, 32)),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=config,
    )
    with expect_error(RuntimeError, error):
        ttnn.plus_one(tensor)
